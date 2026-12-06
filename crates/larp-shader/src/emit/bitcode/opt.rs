//! Clean-up of a finished module before it is written: the lowering emits
//! one instruction after another as the console code names them, and
//! nothing stands between it and the driver's compiler. Every pass here is
//! exact: the module computes the same values and has the same effects for
//! every input.
//!
//! - [`DEAD`]: instructions without an effect whose result nothing reads
//!   are left out (the lowering computes every dword of every register a
//!   console instruction writes; a guarded write reads the register's old
//!   value whether anything reads the new one or not).
//! - [`FOLD`]: integer arithmetic on constants is done here, and identities
//!   (`x + 0`, `x & -1`, a select between a value and itself, a cast there
//!   and back, a join of one value) give their operand. Float arithmetic is
//!   left alone: `x + 0.0` and `x * 1.0` are not `x` for every `x`.
//! - [`REUSE`]: an instruction without an effect whose operands are those
//!   of an earlier one that every path to it has run gives that one's
//!   result (a descriptor handle made again in each block, an index clamped
//!   again, a register read as a float again).
//! - [`FACTS`]: in the blocks only one side of a branch leads to, the
//!   branch's condition is that side's constant, and so is what the
//!   condition was made of (both terms of an `and` that held, the opposite
//!   comparison). The lowering branches on a lane's condition and then
//!   guards each instruction behind the branch with the same condition.
//! - [`LOADS`]: within a block, a read of the same place as an earlier read
//!   gives that one's result while no store, atomic, barrier or other call
//!   with an effect stands between them (another thread's unsynchronised
//!   store may fall between any two reads or before both: the title's code
//!   cannot tell which).
//! - [`FIXED`]: a read of a buffer the program cannot change gives the
//!   result of the same read in a block above it (one every path to it has
//!   run), as a value without an effect does: in a program that stores to
//!   no buffer, every buffer read; in any program, the reads of the host's
//!   own tables (the lists of view slots, the views' shifts and strides).
//!   The handles and bounds made from a slot so read are then one value
//!   for [`REUSE`]. A read whose first place is inside a branch or a loop
//!   stays there. Not by the view's kind alone: a program can hold a
//!   writable view of memory its read-only views lie in (one of the whole
//!   graphics heap, where its constants are).
//!
//! - `reuse::first_lanes`, `reuse::descriptors`, `reuse::raw_loads`: cross-block
//!   wave broadcast elimination and uniform heap-descriptor hoisting, plus
//!   dead-lane narrowing and contiguous coalescing for raw SRV buffer loads.
//! - `Module::sink`, outside those bits (`emit::shader_sink()`): reads of
//!   constant buffers, stage inputs, view dimensions, zero-arg sysvals, and
//!   (along write-free paths) buffers and images, moved down to the block
//!   that first needs them (unless feeding quad/derivative ops or loops),
//!   so fewer values are held at once.
//!
//! Which passes run is `emit::shader_opt()` (`LARP_SHADER_OPT`), part of
//! the translation and so of the shader cache's key.

use std::collections::HashMap;

use super::{
    Attr, Bin, Cast, Const, Func, MdDef, Module, Op, Term, Ty, TypeDef, V, for_each_operand, pred,
    successors,
};
use crate::emit::shader::{ROOT_CBV_SPACE, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES};

/// Dead-code elimination.
pub const DEAD: u32 = 1;
/// Constants folded, identities removed.
pub const FOLD: u32 = 2;
/// One instruction for one value.
pub const REUSE: u32 = 4;
/// What a branch taken says about its condition.
pub const FACTS: u32 = 8;
/// One read for one place within a block, while nothing is stored.
pub const LOADS: u32 = 16;
/// One read for one place of a buffer the program cannot change, over the
/// blocks above it.
pub const FIXED: u32 = 64;
/// Not a pass over the module: the lowering of a first-lane read in a
/// wave64 program run as two host waves skips the exchange that asks which
/// half has a lane where every lane is in EXEC (`lower.rs`,
/// `v_readfirstlane_b32`).
pub const FIRST: u32 = 32;
/// The passes over the module.
pub const MODULE: u32 = DEAD | FOLD | REUSE | FACTS | LOADS | FIXED;
/// Every pass.
pub const ALL: u32 = MODULE | FIRST;

/// What the instructions a module writes use, of the features a shader
/// declares by flag (the validator's "flags must match usage").
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Usage {
    /// A wave or quad operation.
    pub wave_ops: bool,
    /// A 64-bit integer, as a result or an operand.
    pub int64: bool,
    /// A typed load of several components from a UAV.
    pub typed_uav_loads: bool,
    /// A handle from the view heap.
    pub heap_views: bool,
    /// A handle from the sampler heap.
    pub heap_samplers: bool,
    /// A 64-bit atomic.
    pub atomic64: bool,
}

/// What makes two instructions without an effect the same value.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Key {
    Bin(u8, V, V),
    Cast(u8, Ty, V),
    Cmp(u8, V, V),
    Select(V, V, V),
    Extract(V, u32),
    Call(u32, Vec<V>),
    Gep(Ty, V, Vec<V>),
    Load(V),
}

/// The blocks reached from the entry, each after the blocks that dominate
/// it, and each block's children in the dominator tree.
pub(super) struct Tree {
    pub(super) order: Vec<usize>,
    pub(super) children: Vec<Vec<usize>>,
    /// Per block: the reached blocks that branch to it, once per edge.
    pub(super) preds: Vec<Vec<usize>>,
    /// Immediate dominator per block (`usize::MAX` for unreachable blocks).
    pub(super) idom: Vec<usize>,
}

fn dominates(idom: &[usize], a: usize, b: usize) -> bool {
    if a >= idom.len() || b >= idom.len() || idom[a] == usize::MAX || idom[b] == usize::MAX {
        return false;
    }
    let mut cur = b;
    loop {
        if cur == a {
            return true;
        }
        if cur == 0 {
            return false;
        }
        cur = idom[cur];
    }
}

/// The comparison that holds exactly when `p` does not (floats 0-15,
/// integers 32-41).
fn opposite(p: u8) -> u8 {
    match p {
        0..=15 => 15 - p,
        pred::EQ => pred::NE,
        pred::NE => pred::EQ,
        pred::IUGT => pred::IULE,
        pred::IULE => pred::IUGT,
        pred::IUGE => pred::IULT,
        pred::IULT => pred::IUGE,
        pred::SGT => pred::SLE,
        pred::SLE => pred::SGT,
        pred::SGE => pred::SLT,
        _ => pred::SGE,
    }
}

/// What holds in the block being walked: values that are a known bit there,
/// and comparisons (by their operands) with a known outcome.
#[derive(Default)]
struct Facts {
    bits: HashMap<V, bool>,
    compares: HashMap<(u8, V, V), bool>,
}

/// The facts a block added, to forget when its part of the tree is done.
#[derive(Default)]
struct Learned {
    bits: Vec<V>,
    compares: Vec<(u8, V, V)>,
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 { !0 } else { (1 << bits) - 1 }
}

/// `x` of `bits` bits as a signed number.
fn signed(bits: u32, x: u64) -> i64 {
    if bits < 64 && x >> (bits - 1) & 1 != 0 {
        (x | !mask(bits)) as i64
    } else {
        x as i64
    }
}

/// What `v` stands for after the replacements so far.
fn resolve(repl: &[Option<V>], mut v: V) -> V {
    while let V::Inst(i) = v {
        match repl[i as usize] {
            Some(r) => v = r,
            None => break,
        }
    }
    v
}

/// Replaces every value `op` reads by `f` of it.
pub(super) fn map_operands(op: &mut Op, mut f: impl FnMut(V) -> V) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            *a = f(*a);
            *b = f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => *v = f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            *a = f(*a);
            *b = f(*b);
            *c = f(*c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(|a| *a = f(*a)),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| x.0 = f(x.0)),
        Op::Gep(_, p, idx) => {
            *p = f(*p);
            idx.iter_mut().for_each(|i| *i = f(*i));
        }
    }
}

/// What a call does besides returning its result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Effect {
    /// Nothing, and the result depends on the arguments alone for the whole
    /// run of the shader (arithmetic, handles, inputs, constant buffers,
    /// resource sizes).
    Pure,
    /// Nothing, but the result depends on memory a store may change
    /// (buffer and texture reads).
    Reads,
    /// Nothing, but the result depends on which lanes run the instruction
    /// (wave and quad operations).
    Lanes,
    /// Stores, atomics, barriers, outputs, discards: always kept.
    Writes,
}

pub(super) fn effect(f: &Func) -> Effect {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    match f.attr {
        Some(Attr::ReadNone) => Effect::Pure,
        // A shader cannot write a constant buffer or resize a resource.
        Some(Attr::ReadOnly)
            if name.starts_with("cbufferLoadLegacy") || name.starts_with("getDimensions") =>
        {
            Effect::Pure
        }
        Some(Attr::ReadOnly) if name.starts_with("wave") => Effect::Lanes,
        Some(Attr::ReadOnly) => Effect::Reads,
        // Declared with the attribute of calls that have effects, and have
        // none: they read the other lanes' values.
        _ if name.starts_with("wave") || name.starts_with("quad") => Effect::Lanes,
        _ => Effect::Writes,
    }
}

impl Module {
    /// Runs the clean-up passes named in `passes` ([`ALL`]: every one).
    pub(crate) fn optimise(&mut self, passes: u32) {
        if passes & (FOLD | REUSE | FACTS | LOADS | FIXED) != 0 {
            // Values merged in one round can make two joins the same in
            // the next (a loop's registers that only go round), and a
            // branch that goes one way leaves blocks with one way in.
            for _ in 0..4 {
                let mut changed = self.merge(passes);
                if passes & FOLD != 0 {
                    changed |= self.prune();
                }
                if !changed {
                    break;
                }
            }
            if passes & FOLD != 0 && super::reuse::first_lanes(self) {
                self.merge(passes);
            }
            if passes & REUSE != 0 && super::reuse::descriptors(self) {
                self.merge(passes);
            }
            if passes & LOADS != 0 && passes & DEAD != 0 {
                super::reuse::raw_loads(self);
            }
        }
        if passes & DEAD != 0 {
            self.drop_dead();
        }
    }

    /// Per function: what a call of it does.
    pub(super) fn effects(&self) -> Vec<Effect> {
        self.funcs.iter().map(effect).collect()
    }

    /// The blocks reached from the entry.
    pub(super) fn reached(&self) -> Vec<bool> {
        let mut seen = vec![false; self.blocks.len()];
        if self.blocks.is_empty() {
            return seen;
        }
        let mut stack = vec![0usize];
        seen[0] = true;
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        seen
    }

    pub(super) fn dominator_tree(&self) -> Tree {
        let n = self.blocks.len();
        let succs = |b: usize| successors(self.blocks[b].term);
        // Reverse postorder, as `write` lays the blocks out.
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let order = post;
        let mut number = vec![usize::MAX; n];
        for (k, &b) in order.iter().enumerate() {
            number[b] = k;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &order {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        // Immediate dominators (Cooper, Harvey and Kennedy's iteration).
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &order[1..] {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    if new == usize::MAX {
                        new = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while number[x] > number[y] {
                            x = idom[x];
                        }
                        while number[y] > number[x] {
                            y = idom[y];
                        }
                    }
                    new = x;
                }
                if idom[b] != new {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        let mut children = vec![Vec::new(); n];
        for &b in &order[1..] {
            children[idom[b]].push(b);
        }
        Tree {
            order,
            children,
            preds,
            idom,
        }
    }

    /// Notes that `v` (an i1) is `holds` in the block being walked, and what
    /// follows from it for the values `v` was made of.
    fn learn(&self, v: V, holds: bool, facts: &mut Facts, learned: &mut Learned, depth: u32) {
        let V::Inst(i) = v else { return };
        if facts.bits.contains_key(&v) {
            return;
        }
        facts.bits.insert(v, holds);
        learned.bits.push(v);
        if depth == 0 {
            return;
        }
        match self.insts[i as usize].op {
            // Both terms of an `and` that holds hold; neither of an `or`
            // that does not.
            Op::Bin(Bin::And, a, b) if holds => {
                self.learn(a, true, facts, learned, depth - 1);
                self.learn(b, true, facts, learned, depth - 1);
            }
            Op::Bin(Bin::Or, a, b) if !holds => {
                self.learn(a, false, facts, learned, depth - 1);
                self.learn(b, false, facts, learned, depth - 1);
            }
            Op::Bin(Bin::Xor, a, b) => {
                let (x, k) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((1, k))) => (a, k),
                    (Some((1, k)), None) => (b, k),
                    _ => return,
                };
                self.learn(x, holds != (k != 0), facts, learned, depth - 1);
            }
            // The opposite comparison of the same operands.
            Op::Cmp(p, a, b) => {
                let key = (opposite(p), a, b);
                if let std::collections::hash_map::Entry::Vacant(e) = facts.compares.entry(key) {
                    e.insert(!holds);
                    learned.compares.push(key);
                }
            }
            _ => {}
        }
    }

    pub(super) fn int_bits(&self, ty: Ty) -> Option<u32> {
        match self.types.get(ty.0 as usize)? {
            TypeDef::Int(bits) => Some(*bits),
            _ => None,
        }
    }

    /// An integer constant's width and value (the bits of that width).
    pub(super) fn int_k(&self, v: V) -> Option<(u32, u64)> {
        let V::Const(i) = v else { return None };
        let (ty, Const::Int(x)) = self.consts.get(i as usize)? else {
            return None;
        };
        let bits = self.int_bits(*ty)?;
        Some((bits, *x as u64 & mask(bits)))
    }

    /// A sound unsigned `u32` upper bound on integer `v` (up to `depth` ops deep),
    /// returning `None` if unbounded.
    pub(crate) fn u32_max_bound(&self, v: V, depth: u8) -> Option<u32> {
        if let Some((bits, k)) = self.int_k(v) {
            return (bits > 0 && bits <= 32).then_some(k as u32);
        }
        let V::Inst(i) = v else { return None };
        let next = depth.checked_sub(1)?;
        let bits = self.int_bits(self.insts[i as usize].ty)?;
        if bits == 0 || bits > 32 {
            return None;
        }
        let ty_max = if bits == 32 { u32::MAX } else { (1u32 << bits) - 1 };
        match &self.insts[i as usize].op {
            Op::Cast(Cast::ZExt, x) => {
                let xb = self.int_bits(self.type_of(*x))?;
                if xb == 0 || xb > 32 {
                    return None;
                }
                let x_max = if xb == 32 { u32::MAX } else { (1u32 << xb) - 1 };
                Some(self.u32_max_bound(*x, next).unwrap_or(x_max).min(ty_max))
            }
            Op::Cast(Cast::Trunc, x) => {
                Some(self.u32_max_bound(*x, next).map_or(ty_max, |b| b.min(ty_max)))
            }
            Op::Bin(Bin::And, a, b) => {
                match (self.u32_max_bound(*a, next), self.u32_max_bound(*b, next)) {
                    (Some(x), Some(y)) => Some(x.min(y)),
                    (Some(x), None) | (None, Some(x)) => Some(x.min(ty_max)),
                    (None, None) => None,
                }
            }
            Op::Bin(Bin::Or | Bin::Xor, a, b) => {
                let ba = self.u32_max_bound(*a, next)?;
                let bb = self.u32_max_bound(*b, next)?;
                let union = ba | bb;
                let bound = if union == 0 {
                    0
                } else {
                    u32::MAX >> union.leading_zeros()
                };
                Some(bound.min(ty_max))
            }
            Op::Bin(Bin::LShr, a, b) => {
                if let Some((_, sh)) = self.int_k(*b) {
                    if sh >= u64::from(bits) {
                        return None;
                    }
                    let ba = self.u32_max_bound(*a, next).unwrap_or(ty_max);
                    Some(ba >> sh)
                } else {
                    self.u32_max_bound(*a, next)
                }
            }
            Op::Bin(Bin::URem, a, b) => {
                let rem_max = if let Some((_, k)) = self.int_k(*b) {
                    (k > 0).then_some((k as u32) - 1)
                } else {
                    self.u32_max_bound(*b, next).and_then(|bb| bb.checked_sub(1))
                };
                match (self.u32_max_bound(*a, next), rem_max) {
                    (Some(x), Some(y)) => Some(x.min(y)),
                    (Some(x), None) | (None, Some(x)) => Some(x.min(ty_max)),
                    (None, None) => None,
                }
            }
            Op::Bin(Bin::UDiv, a, b) => {
                if let Some((_, d)) = self.int_k(*b) {
                    if d == 0 {
                        return None;
                    }
                    let ba = self.u32_max_bound(*a, next).unwrap_or(ty_max);
                    Some(ba / (d as u32))
                } else {
                    self.u32_max_bound(*a, next)
                }
            }
            Op::Bin(Bin::Add, a, b) => {
                let ba = self.u32_max_bound(*a, next)?;
                let bb = self.u32_max_bound(*b, next)?;
                ba.checked_add(bb).filter(|&s| s <= ty_max)
            }
            Op::Bin(Bin::Mul, a, b) => {
                let ba = self.u32_max_bound(*a, next)?;
                let bb = self.u32_max_bound(*b, next)?;
                ba.checked_mul(bb).filter(|&s| s <= ty_max)
            }
            Op::Bin(Bin::Shl, a, b) => {
                let (_, sh) = self.int_k(*b)?;
                if sh >= u64::from(bits) {
                    return None;
                }
                let ba = self.u32_max_bound(*a, next)?;
                let shifted = u64::from(ba) << sh;
                (shifted <= u64::from(ty_max)).then_some(shifted as u32)
            }
            Op::Select(_, t, f) => {
                Some(self.u32_max_bound(*t, next)?.max(self.u32_max_bound(*f, next)?))
            }
            Op::Phi(inc) => {
                if inc.is_empty() {
                    return None;
                }
                let mut m = 0u32;
                for &(val, _) in inc {
                    m = m.max(self.u32_max_bound(val, next)?);
                }
                Some(m)
            }
            Op::Call(f, args) => {
                let fname = self.funcs[*f as usize].name.as_str();
                let fname = fname.strip_prefix("dx.op.").unwrap_or(fname);
                if fname.starts_with("threadIdInGroup") {
                    return Some(
                        if args
                            .get(1)
                            .and_then(|&c| self.int_k(c))
                            .is_some_and(|(_, k)| k == 2)
                        {
                            63
                        } else {
                            1023
                        },
                    );
                }
                if fname.starts_with("flattenedThreadIdInGroup") {
                    return Some(1023);
                }
                if fname == "waveGetLaneIndex" {
                    return Some(127);
                }
                if fname.starts_with("binary.") && args.len() == 3 {
                    match self.int_k(args[0]) {
                        Some((_, 40)) => {
                            return match (
                                self.u32_max_bound(args[1], next),
                                self.u32_max_bound(args[2], next),
                            ) {
                                (Some(x), Some(y)) => Some(x.min(y)),
                                (Some(x), None) | (None, Some(x)) => Some(x.min(ty_max)),
                                (None, None) => None,
                            };
                        }
                        Some((_, 39)) => {
                            return Some(
                                self.u32_max_bound(args[1], next)?
                                    .max(self.u32_max_bound(args[2], next)?),
                            );
                        }
                        _ => {}
                    }
                }
                if fname.starts_with("tertiary.")
                    && args.len() == 4
                    && self.int_k(args[0]).is_some_and(|(_, op)| op == 52)
                {
                    let width_bound = self.u32_max_bound(args[1], next).map(|wb| {
                        if wb >= 32 {
                            u32::MAX
                        } else {
                            (1u32 << wb) - 1
                        }
                    });
                    let val_bound = self.u32_max_bound(args[3], next).map(|vb| {
                        if let Some((_, ok)) = self.int_k(args[2])
                            && ok < 32
                        {
                            vb >> ok
                        } else {
                            vb
                        }
                    });
                    return match (width_bound, val_bound) {
                        (Some(a), Some(b)) => Some(a.min(b)),
                        (Some(a), None) | (None, Some(a)) => Some(a),
                        (None, None) => None,
                    };
                }
                None
            }
            _ => None,
        }
    }

    /// Number of guaranteed trailing zero bits on integer `v` (up to `depth` ops deep).
    pub(crate) fn even_low_bits(&self, v: V, depth: u8) -> u32 {
        if let Some((bits, k)) = self.int_k(v) {
            return if k == 0 {
                bits.min(32)
            } else {
                k.trailing_zeros().min(bits).min(32)
            };
        }
        let V::Inst(i) = v else { return 0 };
        let Some(next) = depth.checked_sub(1) else {
            return 0;
        };
        match &self.insts[i as usize].op {
            Op::Bin(Bin::Add | Bin::Sub | Bin::Or | Bin::Xor, a, b) => {
                self.even_low_bits(*a, next).min(self.even_low_bits(*b, next))
            }
            Op::Bin(Bin::And, a, b) => {
                self.even_low_bits(*a, next).max(self.even_low_bits(*b, next))
            }
            Op::Bin(Bin::Mul, a, b) => {
                (self.even_low_bits(*a, next) + self.even_low_bits(*b, next)).min(32)
            }
            Op::Bin(Bin::Shl, a, b) => {
                if let Some((_, sh)) = self.int_k(*b)
                    && sh < 32
                {
                    (self.even_low_bits(*a, next) + sh as u32).min(32)
                } else {
                    self.even_low_bits(*a, next)
                }
            }
            Op::Bin(Bin::LShr, a, b) => {
                if let Some((_, sh)) = self.int_k(*b)
                    && sh < 32
                {
                    self.even_low_bits(*a, next).saturating_sub(sh as u32)
                } else {
                    0
                }
            }
            Op::Select(_, t, f) => {
                self.even_low_bits(*t, next).min(self.even_low_bits(*f, next))
            }
            Op::Phi(inc) => inc
                .iter()
                .map(|&(val, _)| self.even_low_bits(val, next))
                .min()
                .unwrap_or(0),
            Op::Cast(Cast::ZExt | Cast::SExt, x) => self.even_low_bits(*x, next),
            Op::Call(f, args) => {
                let fname = self.funcs[*f as usize].name.as_str();
                let fname = fname.strip_prefix("dx.op.").unwrap_or(fname);
                if fname.starts_with("binary.")
                    && args.len() == 3
                    && self.int_k(args[0]).is_some_and(|(_, op)| (37..=40).contains(&op))
                {
                    self.even_low_bits(args[1], next)
                        .min(self.even_low_bits(args[2], next))
                } else {
                    0
                }
            }
            _ => 0,
        }
    }

    /// The constant `x` of the integer type `ty`, kept sign-extended as
    /// [`Module::i32`] and [`Module::bool`] keep theirs.
    fn k(&mut self, ty: Ty, bits: u32, x: u64) -> V {
        self.int_const(ty, signed(bits, x & mask(bits)))
    }

    /// The value instruction `i` is known to have without it, if any: a
    /// constant or an earlier value. May instead give `i` simpler operands
    /// (`changed` says so).
    fn simplify(&mut self, i: u32, changed: &mut bool) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        match self.insts[i as usize].op {
            Op::Bin(op, a, b) => {
                // Floats: `x + 0.0`, `x * 1.0` and the like are not `x` for
                // every `x` (a negative zero, a signalling NaN).
                let bits = self.int_bits(ty)?;
                let (ka, kb) = (self.int_k(a).map(|k| k.1), self.int_k(b).map(|k| k.1));
                let all = mask(bits);
                if let (Some(x), Some(y)) = (ka, kb) {
                    // A shift by the width or more and a division by zero
                    // have no defined result: left as they are.
                    let amount = u32::try_from(y).ok().filter(|&y| y < bits);
                    let r = match op {
                        Bin::Add => x.wrapping_add(y),
                        Bin::Sub => x.wrapping_sub(y),
                        Bin::Mul => x.wrapping_mul(y),
                        Bin::And => x & y,
                        Bin::Or => x | y,
                        Bin::Xor => x ^ y,
                        Bin::Shl => x << amount?,
                        Bin::LShr => x >> amount?,
                        Bin::AShr => (signed(bits, x) >> amount?) as u64,
                        Bin::UDiv if y != 0 => x / y,
                        Bin::URem if y != 0 => x % y,
                        _ => return None,
                    };
                    return Some(self.k(ty, bits, r));
                }
                match (op, ka, kb) {
                    (
                        Bin::Add | Bin::Sub | Bin::Or | Bin::Xor | Bin::Shl | Bin::LShr | Bin::AShr,
                        _,
                        Some(0),
                    ) => Some(a),
                    (Bin::Add | Bin::Or | Bin::Xor, Some(0), _) => Some(b),
                    (Bin::Mul | Bin::UDiv, _, Some(1)) => Some(a),
                    (Bin::Mul, Some(1), _) => Some(b),
                    (Bin::Mul | Bin::And, _, Some(0)) => Some(b),
                    (Bin::Mul | Bin::And, Some(0), _) => Some(a),
                    (Bin::And, _, Some(m)) if m == all => Some(a),
                    (Bin::And, Some(m), _) if m == all => Some(b),
                    (Bin::Or, _, Some(m)) if m == all => Some(b),
                    (Bin::Or, Some(m), _) if m == all => Some(a),
                    (Bin::And | Bin::Or, _, _) if a == b => Some(a),
                    _ => None,
                }
            }
            Op::Cmp(p, a, b) if p <= pred::TRUE => {
                // Two float constants compare one way (`v_mul_legacy` asks
                // whether its constant factor is zero).
                let (V::Const(x), V::Const(y)) = (a, b) else {
                    return None;
                };
                let (Const::Float(x), Const::Float(y)) =
                    (&self.consts[x as usize].1, &self.consts[y as usize].1)
                else {
                    return None;
                };
                let (x, y) = (f32::from_bits(*x), f32::from_bits(*y));
                let unordered = x.is_nan() || y.is_nan();
                // Bits 0-2 of a predicate: equal, greater, less; bit 3:
                // or unordered.
                let holds = if unordered {
                    p & 8 != 0
                } else {
                    (p & 1 != 0 && x == y) || (p & 2 != 0 && x > y) || (p & 4 != 0 && x < y)
                };
                Some(self.bool(holds))
            }
            Op::Cmp(p, a, b) => {
                if !(pred::EQ..=pred::SLE).contains(&p) {
                    return None;
                }
                let holds = |x: u64, y: u64, bits: u32| {
                    let (sx, sy) = (signed(bits, x), signed(bits, y));
                    match p {
                        pred::EQ => x == y,
                        pred::NE => x != y,
                        pred::IUGT => x > y,
                        pred::IUGE => x >= y,
                        pred::IULT => x < y,
                        pred::IULE => x <= y,
                        pred::SGT => sx > sy,
                        pred::SGE => sx >= sy,
                        pred::SLT => sx < sy,
                        _ => sx <= sy,
                    }
                };
                if let (Some((bits, x)), Some((_, y))) = (self.int_k(a), self.int_k(b)) {
                    return Some(self.bool(holds(x, y, bits)));
                }
                if a == b {
                    return Some(self.bool(holds(0, 0, 32)));
                }
                // A bit widened and tested again is the bit.
                if p == pred::NE
                    && self.int_k(b).is_some_and(|k| k.1 == 0)
                    && let V::Inst(z) = a
                    && let Op::Cast(Cast::ZExt, x) = self.insts[z as usize].op
                    && self.type_of(x) == ty
                {
                    return Some(x);
                }
                None
            }
            Op::Select(c, mut t, mut f) => {
                if let Some((_, c)) = self.int_k(c) {
                    return Some(if c != 0 { t } else { f });
                }
                // Under the same condition an inner select is one of its
                // operands (two guarded writes of one register in a row).
                let mut inner = false;
                while let V::Inst(x) = t
                    && let Op::Select(c2, t2, _) = self.insts[x as usize].op
                    && c2 == c
                {
                    (t, inner) = (t2, true);
                }
                while let V::Inst(x) = f
                    && let Op::Select(c2, _, f2) = self.insts[x as usize].op
                    && c2 == c
                {
                    (f, inner) = (f2, true);
                }
                if t == f {
                    return Some(t);
                }
                if self.int_bits(ty) == Some(1)
                    && self.int_k(t).is_some_and(|k| k.1 == 1)
                    && self.int_k(f).is_some_and(|k| k.1 == 0)
                {
                    return Some(c);
                }
                if inner {
                    self.insts[i as usize].op = Op::Select(c, t, f);
                    *changed = true;
                }
                None
            }
            Op::Cast(op, x) => {
                let from = self.type_of(x);
                let through = match x {
                    V::Inst(y) => match self.insts[y as usize].op {
                        Op::Cast(op2, z) => Some((op2, z)),
                        _ => None,
                    },
                    _ => None,
                };
                match op {
                    Cast::Bitcast => {
                        if from == ty {
                            return Some(x);
                        }
                        // There and back: the bits are the same.
                        if let Some((Cast::Bitcast, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        let V::Const(c) = x else { return None };
                        let to_float = matches!(self.types[ty.0 as usize], TypeDef::Float);
                        match self.consts[c as usize].1 {
                            Const::Int(bits) if to_float && self.int_bits(from) == Some(32) => {
                                Some(self.f32(bits as u32))
                            }
                            Const::Float(bits) if self.int_bits(ty) == Some(32) => {
                                Some(self.int_const(ty, i64::from(bits as i32)))
                            }
                            _ => None,
                        }
                    }
                    Cast::ZExt | Cast::SExt | Cast::Trunc => {
                        let to = self.int_bits(ty)?;
                        if let Some((bits, k)) = self.int_k(x) {
                            let k = if op == Cast::SExt {
                                signed(bits, k) as u64
                            } else {
                                k
                            };
                            return Some(self.k(ty, to, k));
                        }
                        // Widened and narrowed again.
                        if op == Cast::Trunc
                            && let Some((Cast::ZExt | Cast::SExt, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        None
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// What kind of instruction `i` is for merging.
    pub(super) fn class(&self, effects: &[Effect], i: u32) -> Effect {
        match &self.insts[i as usize].op {
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => Effect::Pure,
            Op::Load(p) => {
                // A constant table reads the same whatever is stored.
                let base = match *p {
                    V::Inst(g) => match &self.insts[g as usize].op {
                        Op::Gep(_, base, _) => *base,
                        _ => *p,
                    },
                    _ => *p,
                };
                match base {
                    V::Global(g) if self.globals[g as usize].init.is_some() => Effect::Pure,
                    _ => Effect::Reads,
                }
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => Effect::Writes,
            Op::Phi(_) => Effect::Lanes,
            Op::Call(f, _) => effects[*f as usize],
        }
    }

    /// Whether the program holds a store to a buffer or an atomic (texture
    /// stores change no buffer).
    fn stores_to_buffers(&self) -> bool {
        self.blocks.iter().flat_map(|blk| &blk.body).any(|&i| {
            let Op::Call(f, _) = &self.insts[i as usize].op else {
                return false;
            };
            let name = self.funcs[*f as usize].name.as_str();
            let name = name.strip_prefix("dx.op.").unwrap_or(name);
            name.starts_with("bufferStore") || name.starts_with("rawBufferStore") || name.starts_with("atomic")
        })
    }

    /// [`FIXED`]: whether `i` reads a buffer the program cannot change:
    /// any buffer read where the program stores to none (`every`), else a
    /// read of one of the host's own tables, which no view of the title's
    /// lies in.
    fn fixed_read(&self, i: u32, every: bool) -> bool {
        let call = |v: V, name: &str| -> Option<&[V]> {
            let V::Inst(a) = v else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            (self.funcs[*f as usize].name == name).then_some(&args[..])
        };
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return false;
        };
        let name = self.funcs[*f as usize].name.as_str();
        let name = name.strip_prefix("dx.op.").unwrap_or(name);
        if !(name.starts_with("rawBufferLoad") || name.starts_with("bufferLoad")) {
            return false;
        }
        if every {
            return true;
        }
        // The handle's binding: (first, last, space, class), class 0 an SRV.
        let binding = || -> Option<bool> {
            let annotated = call(*args.get(1)?, "dx.op.annotateHandle")?;
            let made = call(*annotated.get(1)?, "dx.op.createHandleFromBinding")?;
            let V::Const(bind) = *made.get(1)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
                return None;
            };
            let field = |n: usize| match self.consts[*fields.get(n)? as usize].1 {
                Const::Int(x) => Some(x as u64 & 0xffff_ffff),
                _ => None,
            };
            let tables = [SLOT_TABLES, SLOT_SHIFTS, SLOT_STRIDES].map(u64::from);
            Some(tables.contains(&field(0)?) && field(2)? == u64::from(ROOT_CBV_SPACE) && field(3)? == 0)
        };
        binding().unwrap_or(false)
    }

    fn key(&self, i: u32) -> Option<Key> {
        let inst = &self.insts[i as usize];
        Some(match &inst.op {
            Op::Bin(op, a, b) => {
                // Integer sums, products and bit operations whichever way
                // round; float ones as written (which NaN an operation of
                // two NaNs gives is the hardware's choice by operand).
                let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && self.int_bits(inst.ty).is_some();
                let (a, b) = if commutes && b < a {
                    (*b, *a)
                } else {
                    (*a, *b)
                };
                Key::Bin(*op as u8, a, b)
            }
            Op::Cast(op, v) => Key::Cast(*op as u8, inst.ty, *v),
            Op::Cmp(p, a, b) => Key::Cmp(*p, *a, *b),
            Op::Select(c, t, f) => Key::Select(*c, *t, *f),
            Op::Extract(a, n) => Key::Extract(*a, *n),
            Op::Call(f, args) => Key::Call(*f, args.clone()),
            Op::Gep(ty, p, idx) => Key::Gep(*ty, *p, idx.clone()),
            Op::Load(p) => Key::Load(*p),
            _ => return None,
        })
    }

    /// [`FOLD`], [`REUSE`], [`FACTS`], [`LOADS`] and [`FIXED`]: one walk over the
    /// dominator tree. Returns whether anything changed.
    fn merge(&mut self, passes: u32) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let tree = self.dominator_tree();
        let fixed = (passes & FIXED != 0).then(|| !self.stores_to_buffers());
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut changed = false;
        // Joins of one value: until none is left (one gone can leave
        // another with one value).
        if passes & FOLD != 0 {
            let mut again = true;
            while again {
                again = false;
                for &b in &tree.order {
                    for &p in &self.blocks[b].phis {
                        if repl[p as usize].is_some() {
                            continue;
                        }
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            continue;
                        };
                        let mut one = None;
                        let mut same = true;
                        for &(v, _) in incoming {
                            let v = resolve(&repl, v);
                            if v == V::Inst(p) {
                                continue;
                            }
                            match one {
                                None => one = Some(v),
                                Some(o) if o == v => {}
                                Some(_) => same = false,
                            }
                        }
                        if let (true, Some(v)) = (same, one) {
                            repl[p as usize] = Some(v);
                            again = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        // The values every path to the block being walked has computed
        // (those of the blocks above it in the tree, and its own so far).
        let mut known: HashMap<Key, V> = HashMap::new();
        // The reads of the block being walked since its last store.
        let mut read: HashMap<Key, V> = HashMap::new();
        let mut facts = Facts::default();
        let (yes, no) = (self.bool(true), self.bool(false));
        enum Step {
            Enter(usize),
            Leave(Vec<Key>, Learned),
        }
        let mut steps = vec![Step::Enter(0)];
        while let Some(step) = steps.pop() {
            let b = match step {
                Step::Enter(b) => b,
                Step::Leave(keys, learned) => {
                    for k in keys {
                        known.remove(&k);
                    }
                    for v in learned.bits {
                        facts.bits.remove(&v);
                    }
                    for k in learned.compares {
                        facts.compares.remove(&k);
                    }
                    continue;
                }
            };
            let mut added = Vec::new();
            // Reached from one block alone, by one side of its branch: the
            // condition is that side's, here and in every block below.
            let mut learned = Learned::default();
            if passes & FACTS != 0
                && let [p] = tree.preds[b][..]
                && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                && t != f
            {
                self.learn(resolve(&repl, c), b == t, &mut facts, &mut learned, 8);
            }
            let known_bit = |facts: &Facts, v: V| match facts.bits.get(&v) {
                Some(true) => yes,
                Some(false) => no,
                None => v,
            };
            read.clear();
            // Two joins of the same values from the same blocks are one.
            if passes & REUSE != 0 && self.blocks[b].phis.len() > 1 {
                let mut joins: HashMap<Vec<(usize, V)>, V> = HashMap::new();
                for &p in &self.blocks[b].phis {
                    if repl[p as usize].is_some() {
                        continue;
                    }
                    let ty = self.insts[p as usize].ty;
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        continue;
                    };
                    let mut key: Vec<(usize, V)> = incoming
                        .iter()
                        .map(|&(v, from)| (from, resolve(&repl, v)))
                        .collect();
                    key.sort();
                    // The type too: an undefined value of one type is not
                    // that of another.
                    key.push((ty.0 as usize, V::Global(u32::MAX)));
                    match joins.get(&key) {
                        Some(&first) => {
                            repl[p as usize] = Some(first);
                            changed = true;
                        }
                        None => {
                            joins.insert(key, V::Inst(p));
                        }
                    }
                }
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = Vec::with_capacity(body.len());
            for i in body {
                map_operands(&mut self.insts[i as usize].op, |v| {
                    let v = resolve(&repl, v);
                    let bit = known_bit(&facts, v);
                    changed |= bit != v;
                    bit
                });
                if let Op::Cmp(p, x, y) = self.insts[i as usize].op
                    && let Some(&holds) = facts.compares.get(&(p, x, y))
                {
                    repl[i as usize] = Some(if holds { yes } else { no });
                    changed = true;
                    continue;
                }
                if passes & FOLD != 0
                    && let Some(v) = self.simplify(i, &mut changed)
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                let class = self.class(&effects, i);
                let unchanging = match class {
                    Effect::Pure => passes & REUSE != 0,
                    Effect::Reads => fixed.is_some_and(|every| self.fixed_read(i, every)),
                    _ => false,
                };
                if unchanging && let Some(key) = self.key(i) {
                    if let Some(&first) = known.get(&key) {
                        repl[i as usize] = Some(first);
                        changed = true;
                        continue;
                    }
                    known.insert(key.clone(), V::Inst(i));
                    added.push(key);
                }
                // Reads of memory, and wave operations (the same lanes run
                // the whole block): the block's own earlier one.
                if passes & LOADS != 0
                    && matches!(class, Effect::Reads | Effect::Lanes)
                    && let Some(key) = self.key(i)
                {
                    if let Some(&first) = read.get(&key) {
                        repl[i as usize] = Some(first);
                        changed = true;
                        continue;
                    }
                    read.insert(key, V::Inst(i));
                }
                if class == Effect::Writes {
                    read.clear();
                }
                kept.push(i);
            }
            self.blocks[b].body = kept;
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                let c = known_bit(&facts, resolve(&repl, c));
                self.blocks[b].term = Some(Term::CondBr(c, t, f));
            }
            steps.push(Step::Leave(added, learned));
            for &c in tree.children[b].iter().rev() {
                steps.push(Step::Enter(c));
            }
        }
        if !changed {
            return false;
        }
        // Everything that read a replaced value reads its replacement
        // (joins read values from blocks walked after them).
        for blk in &mut self.blocks {
            blk.phis.retain(|&p| repl[p as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// [`FOLD`]: a branch on a constant goes one way. The side not taken
    /// loses the branching block's values at its joins, and so do the joins
    /// of blocks that nothing reaches any more. Returns whether a branch
    /// changed.
    fn prune(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let Some(Term::CondBr(c, t, f)) = self.blocks[b].term else {
                continue;
            };
            // Both sides one block: two edges into it, left as they are.
            if t == f {
                continue;
            }
            let Some((_, k)) = self.int_k(c) else {
                continue;
            };
            let (taken, not) = if k != 0 { (t, f) } else { (f, t) };
            self.blocks[b].term = Some(Term::Br(taken));
            changed = true;
            for n in 0..self.blocks[not].phis.len() {
                let p = self.blocks[not].phis[n];
                if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                    incoming.retain(|&(_, from)| from != b);
                }
            }
        }
        if !changed {
            return false;
        }
        let reached = self.reached();
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for (_, blk) in blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &p in &blk.phis {
                if let Op::Phi(incoming) = &mut insts[p as usize].op {
                    incoming.retain(|&(_, from)| reached[from]);
                }
            }
        }
        true
    }

    /// Whether instruction `i` must stay whatever reads it.
    fn has_effect(&self, effects: &[Effect], i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
            _ => false,
        }
    }

    /// [`DEAD`]: keeps the instructions with an effect, the branch
    /// conditions, and what they read, transitively; the rest leave their
    /// blocks. Blocks no branch reaches are emptied (they are not written).
    fn drop_dead(&mut self) {
        let effects = self.effects();
        let reached = self.reached();
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if self.has_effect(&effects, i) {
                    mark(&mut live, &mut work, V::Inst(i));
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            if reached[b] {
                blk.body.retain(|&i| live[i as usize]);
                blk.phis.retain(|&i| live[i as usize]);
            } else {
                blk.body.clear();
                blk.phis.clear();
            }
        }
        self.drop_unused_functions();
        self.drop_unused_tables();
    }

    /// See [`Usage`]: over the blocks reached from the entry.
    pub(crate) fn usage(&self) -> Usage {
        let mut u = Usage::default();
        let reached = self.reached();
        let wide = |ty: Ty| self.types[ty.0 as usize] == TypeDef::Int(64);
        // The first field of a handle's annotation: its kind, with the UAV
        // bit; the second: the component type and count.
        let annotation = |h: V| -> Option<(i64, i64)> {
            let V::Inst(a) = h else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            if self.funcs[*f as usize].name != "dx.op.annotateHandle" {
                return None;
            }
            let V::Const(props) = *args.get(2)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                return None;
            };
            match (
                &self.consts[fields[0] as usize].1,
                &self.consts[fields[1] as usize].1,
            ) {
                (Const::Int(kind), Const::Int(components)) => Some((*kind, *components)),
                _ => None,
            }
        };
        for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &i in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[i as usize];
                u.int64 |= wide(inst.ty);
                for_each_operand(&inst.op, |v| u.int64 |= wide(self.type_of(v)));
                let Op::Call(f, args) = &inst.op else {
                    continue;
                };
                let name = self.funcs[*f as usize].name.as_str();
                let name = name.strip_prefix("dx.op.").unwrap_or(name);
                if name.starts_with("wave") || name.starts_with("quad") {
                    u.wave_ops = true;
                } else if name == "createHandleFromHeap" {
                    match args.get(2).and_then(|&s| self.int_k(s)) {
                        Some((_, 0)) => u.heap_views = true,
                        _ => u.heap_samplers = true,
                    }
                } else if name.starts_with("atomic") && name.ends_with(".i64") {
                    u.atomic64 = true;
                } else if name.starts_with("textureLoad") || name.starts_with("bufferLoad") {
                    u.typed_uav_loads |= args.get(1).and_then(|&h| annotation(h)).is_none_or(
                        |(kind, components)| kind & 0x1000 != 0 && components >> 8 & 0xff > 1,
                    );
                }
            }
        }
        u
    }

    /// A constant table no remaining load reads leaves the module (the
    /// validator refuses an internal declaration nothing uses). Shared
    /// memory stays declared whether it is read or not.
    fn drop_unused_tables(&mut self) {
        let mut used: Vec<bool> = self.globals.iter().map(|g| g.init.is_none()).collect();
        if used.iter().all(|&u| u) {
            return;
        }
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Global(g) = v {
                        used[g as usize] = true;
                    }
                });
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Global(g)) = md {
                used[*g as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.globals.retain(|_| {
            old += 1;
            used[old - 1]
        });
        let renumber = |v: V| match v {
            V::Global(g) if used[g as usize] => V::Global(new[g as usize]),
            v => v,
        };
        for inst in &mut self.insts {
            map_operands(&mut inst.op, renumber);
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, v) = md {
                *v = renumber(*v);
            }
        }
    }

    /// Declarations no remaining call names leave the module (the validator
    /// refuses an external function nothing uses); the others keep their
    /// order, so `main` stays function 0.
    fn drop_unused_functions(&mut self) {
        let mut used: Vec<bool> = self.funcs.iter().map(|f| f.body).collect();
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if let Op::Call(f, _) = self.insts[i as usize].op {
                    used[f as usize] = true;
                }
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                used[*f as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.funcs.retain(|_| {
            old += 1;
            used[old - 1]
        });
        self.func_ids = self
            .funcs
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name.clone(), i as u32))
            .collect();
        // Instructions that left their block keep a stale number: nothing
        // reads them again.
        for inst in &mut self.insts {
            if let Op::Call(f, _) = &mut inst.op
                && used[*f as usize]
            {
                *f = new[*f as usize];
            }
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                *f = new[*f as usize];
            }
        }
    }
}

/// Where an instruction's result is read: by another instruction, or at
/// the end of a block (a join's value from that block, a branch's
/// condition).
#[derive(Clone, Copy)]
enum Reader {
    Inst(u32),
    End(usize),
}

/// The calls a sunk read may pass: outputs, which no read of memory sees.
const OUTPUTS: [&str; 6] = [
    "storeOutput",
    "storePatchConstant",
    "storeVertexOutput",
    "storePrimitiveOutput",
    "emitIndices",
    "setMeshOutputCounts",
];

/// The reads of memory a sunk read may be: none takes a derivative.
const SUNK_READS: [&str; 5] = [
    "rawBufferLoad",
    "bufferLoad",
    "textureLoad",
    "sampleLevel",
    "textureGather",
];

fn is_quad_or_deriv_name(n: &str) -> bool {
    n.starts_with("deriv")
        || n.starts_with("quad")
        || n.starts_with("wave")
        || n == "sample"
        || n.starts_with("sample.")
        || n == "sampleBias"
        || n.starts_with("sampleBias.")
        || n == "sampleCmp"
        || n.starts_with("sampleCmp.")
        || n == "calculateLOD"
        || n.starts_with("calculateLOD.")
        || n == "checkAccessFullyMapped"
        || n.starts_with("checkAccessFullyMapped.")
}

impl Module {
    /// Whether `p` traces through `Gep` chains to a private (`space == 0`) or
    /// LDS (`space == 3`) global variable.
    fn is_private_or_lds_ptr(&self, mut p: V) -> bool {
        for _ in 0..=self.insts.len() {
            match p {
                V::Global(g) => {
                    let g = &self.globals[g as usize];
                    return g.init.is_none() && matches!(g.space, 0 | 3);
                }
                V::Inst(i) => match self.insts[i as usize].op {
                    Op::Gep(_, base, _) => p = base,
                    _ => return false,
                },
                _ => return false,
            }
        }
        false
    }

    /// Moves reads of constant buffers, stage inputs, view dimensions,
    /// constant/zero-arg system values, and (along write-free paths) buffers
    /// and images, with the casts and fields taken of them, down to the block
    /// where their result is first needed: the nearest block every reader's
    /// block is dominated by, before its first reader there. Never into a loop
    /// the value was not computed in, and never across a memory write or a
    /// non-TGSM barrier on any path from a memory read to its destination.
    /// Cross-block sinking is blocked when the value transitively reaches a
    /// quad-derivative, wave, or implicit-LOD texture op.
    /// One walk, readers before what they read. Returns how many moved.
    pub(crate) fn sink(&mut self) -> usize {
        if self.blocks.is_empty() {
            return 0;
        }
        let effects = self.effects();
        let tree = self.dominator_tree();
        let n = self.blocks.len();
        // The blocks of each natural loop, one set per header.
        let mut loops: Vec<(usize, Vec<bool>)> = Vec::new();
        for &b in &tree.order {
            for &h in successors(self.blocks[b].term).iter() {
                if !dominates(&tree.idom, h, b) {
                    continue;
                }
                let at = match loops.iter().position(|l| l.0 == h) {
                    Some(at) => at,
                    None => {
                        let mut blocks = vec![false; n];
                        blocks[h] = true;
                        loops.push((h, blocks));
                        loops.len() - 1
                    }
                };
                let mut stack = vec![b];
                while let Some(x) = stack.pop() {
                    if !loops[at].1[x] {
                        loops[at].1[x] = true;
                        stack.extend(tree.preds[x].iter().copied());
                    }
                }
            }
        }
        let mut depth = vec![0usize; n];
        for &b in &tree.order[1..] {
            depth[b] = depth[tree.idom[b]] + 1;
        }
        let mut is_write = vec![false; self.insts.len()];
        let mut has_write = vec![false; n];
        let mut first_write_pos = vec![None::<usize>; n];
        let mut last_write_pos = vec![None::<usize>; n];
        let mut sunk = vec![false; self.funcs.len()];
        let mut is_sunk_read_fn = vec![false; self.funcs.len()];
        let mut is_sysval_fn = vec![false; self.funcs.len()];
        let mut is_quad_fn = vec![false; self.funcs.len()];
        let mut has_quad = false;
        {
            let name = |f: usize| {
                let name = &self.funcs[f].name;
                name.strip_prefix("dx.op.").unwrap_or(name)
            };
            for f in 0..self.funcs.len() {
                let n = name(f);
                let base = n.split('.').next().unwrap_or(n);
                if is_quad_or_deriv_name(n) {
                    is_quad_fn[f] = true;
                    has_quad = true;
                }
                match effects[f] {
                    Effect::Pure => {
                        if matches!(base, "cbufferLoadLegacy" | "getDimensions" | "loadInput") {
                            sunk[f] = true;
                        } else if matches!(
                            base,
                            "threadId"
                                | "threadIdInGroup"
                                | "groupId"
                                | "flattenedThreadIdInGroup"
                                | "coverage"
                                | "sampleIndex"
                                | "isFrontFace"
                        ) {
                            sunk[f] = true;
                            is_sysval_fn[f] = true;
                        }
                    }
                    Effect::Reads => {
                        if SUNK_READS.iter().any(|r| n.starts_with(r)) {
                            sunk[f] = true;
                            is_sunk_read_fn[f] = true;
                        }
                    }
                    _ => {}
                }
            }
            let is_write_inst = |i: u32| -> bool {
                match &self.insts[i as usize].op {
                    Op::Store(p, _) | Op::AtomicRmw(_, p, _) | Op::CmpXchg(p, _, _) => {
                        !self.is_private_or_lds_ptr(*p)
                    }
                    Op::Call(f, args) => {
                        let f = *f as usize;
                        if effects[f] != Effect::Writes {
                            return false;
                        }
                        let n = name(f);
                        if OUTPUTS.iter().any(|o| n.starts_with(o)) {
                            return false;
                        }
                        if n == "barrier"
                            && args.len() == 2
                            && self.int_k(args[0]).is_some_and(|(_, op)| op == 80)
                            && self.int_k(args[1]).is_some_and(|(_, m)| m == 8)
                        {
                            return false;
                        }
                        true
                    }
                    _ => false,
                }
            };
            for &b in &tree.order {
                for (pos, &i) in self.blocks[b].body.iter().enumerate() {
                    if is_write_inst(i) {
                        is_write[i as usize] = true;
                        has_write[b] = true;
                        first_write_pos[b].get_or_insert(pos);
                        last_write_pos[b] = Some(pos);
                    }
                }
            }
        }
        let movable = |op: &Op| match op {
            Op::Cast(..) | Op::Extract(..) => true,
            Op::Call(f, args) => {
                let f = *f as usize;
                sunk[f] && (!is_sysval_fn[f] || args.iter().all(|&a| matches!(a, V::Const(_))))
            }
            _ => false,
        };
        let mut home = vec![usize::MAX; self.insts.len()];
        let mut readers: Vec<Vec<Reader>> = vec![Vec::new(); self.insts.len()];
        // Read on an edge from a block the entry does not reach: stays.
        let mut pinned = vec![false; self.insts.len()];
        for &b in &tree.order {
            let blk = &self.blocks[b];
            for &i in blk.phis.iter().chain(&blk.body) {
                home[i as usize] = b;
            }
            for &i in &blk.phis {
                if let Op::Phi(inc) = &self.insts[i as usize].op {
                    for &(v, from) in inc {
                        if let V::Inst(j) = v {
                            readers[j as usize].push(Reader::End(from));
                            pinned[j as usize] |= tree.idom[from] == usize::MAX;
                        }
                    }
                }
            }
            for &i in &blk.body {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(j) = v {
                        readers[j as usize].push(Reader::Inst(i));
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(j), ..)) = blk.term {
                readers[j as usize].push(Reader::End(b));
            }
        }
        let feeds_quad = if has_quad {
            let mut feeds = vec![false; self.insts.len()];
            let mut q = Vec::new();
            for &blk_id in &tree.order {
                let blk = &self.blocks[blk_id];
                for &inst_id in blk.phis.iter().chain(&blk.body) {
                    if let Op::Call(f, _) = &self.insts[inst_id as usize].op
                        && is_quad_fn[*f as usize]
                        && !feeds[inst_id as usize]
                    {
                        feeds[inst_id as usize] = true;
                        q.push(inst_id);
                    }
                }
            }
            while let Some(u) = q.pop() {
                for_each_operand(&self.insts[u as usize].op, |v| {
                    if let V::Inst(j) = v
                        && !feeds[j as usize]
                    {
                        feeds[j as usize] = true;
                        q.push(j);
                    }
                });
            }
            feeds
        } else {
            Vec::new()
        };
        let common = |mut a: usize, mut b: usize| {
            while depth[a] > depth[b] {
                a = tree.idom[a];
            }
            while depth[b] > depth[a] {
                b = tree.idom[b];
            }
            while a != b {
                a = tree.idom[a];
                b = tree.idom[b];
            }
            a
        };
        let mut visit_mark = vec![0u32; n];
        let mut mark = 0u32;
        let mut stack = Vec::new();
        let mut moved = 0;
        for &b in tree.order.iter().rev() {
            for &i in self.blocks[b].body.clone().iter().rev() {
                if !movable(&self.insts[i as usize].op)
                    || readers[i as usize].is_empty()
                    || pinned[i as usize]
                {
                    continue;
                }
                let is_read = matches!(
                    &self.insts[i as usize].op,
                    Op::Call(f, _) if is_sunk_read_fn[*f as usize]
                );
                let at = |r: &Reader| match *r {
                    Reader::Inst(u) => home[u as usize],
                    Reader::End(e) => e,
                };
                let rs = &readers[i as usize];
                let mut to = rs[1..].iter().fold(at(&rs[0]), |t, r| common(t, at(r)));
                while loops.iter().any(|l| l.1[to] && !l.1[b]) {
                    to = tree.idom[to];
                }
                let first = |body: &[u32]| {
                    rs.iter()
                        .filter_map(|r| match *r {
                            Reader::Inst(u) if home[u as usize] == to => {
                                body.iter().position(|&x| x == u)
                            }
                            _ => None,
                        })
                        .min()
                        .unwrap_or(body.len())
                };
                let Some(cur) = self.blocks[b].body.iter().position(|&x| x == i) else {
                    continue;
                };
                if to == b {
                    let pos = first(self.blocks[b].body.as_slice());
                    if pos <= cur + 1 {
                        continue;
                    }
                    if is_read {
                        let clear = !has_write[b]
                            || first_write_pos[b].is_some_and(|w| w >= pos)
                            || last_write_pos[b].is_some_and(|w| w <= cur)
                            || !self.blocks[b].body[cur + 1..pos]
                                .iter()
                                .any(|&x| is_write[x as usize]);
                        if !clear {
                            continue;
                        }
                    }
                    let body = &mut self.blocks[b].body;
                    body.remove(cur);
                    body.insert(pos - 1, i);
                    if let Some(fw) = &mut first_write_pos[b]
                        && *fw > cur
                        && *fw < pos
                    {
                        *fw -= 1;
                    }
                    if let Some(lw) = &mut last_write_pos[b]
                        && *lw > cur
                        && *lw < pos
                    {
                        *lw -= 1;
                    }
                } else {
                    if feeds_quad.get(i as usize).copied().unwrap_or(false) {
                        continue;
                    }
                    let pos = first(self.blocks[to].body.as_slice());
                    if is_read {
                        if last_write_pos[b].is_some_and(|w| w > cur)
                            || first_write_pos[to].is_some_and(|w| w < pos)
                        {
                            continue;
                        }
                        if !tree.preds[to].iter().all(|&p| p == b) {
                            if mark == u32::MAX {
                                visit_mark.fill(0);
                                mark = 0;
                            }
                            mark += 1;
                            visit_mark[b] = mark;
                            visit_mark[to] = mark;
                            stack.clear();
                            for &p in &tree.preds[to] {
                                if visit_mark[p] != mark {
                                    visit_mark[p] = mark;
                                    stack.push(p);
                                }
                            }
                            let mut blocked = false;
                            while let Some(u) = stack.pop() {
                                if has_write[u] {
                                    blocked = true;
                                    break;
                                }
                                for &p in &tree.preds[u] {
                                    if visit_mark[p] != mark {
                                        visit_mark[p] = mark;
                                        stack.push(p);
                                    }
                                }
                            }
                            if blocked {
                                continue;
                            }
                        }
                    }
                    self.blocks[b].body.remove(cur);
                    if let Some(fw) = &mut first_write_pos[b]
                        && *fw > cur
                    {
                        *fw -= 1;
                    }
                    if let Some(lw) = &mut last_write_pos[b]
                        && *lw > cur
                    {
                        *lw -= 1;
                    }
                    self.blocks[to].body.insert(pos, i);
                    if let Some(fw) = &mut first_write_pos[to]
                        && *fw >= pos
                    {
                        *fw += 1;
                    }
                    if let Some(lw) = &mut last_write_pos[to]
                        && *lw >= pos
                    {
                        *lw += 1;
                    }
                    home[i as usize] = to;
                }
                moved += 1;
            }
        }
        moved
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Kit {
        m: Module,
        b: usize,
        reads: V,
        writes: V,
    }

    fn kit() -> Kit {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        Kit {
            m,
            b,
            reads,
            writes,
        }
    }

    fn home(m: &Module, v: V) -> Option<usize> {
        let V::Inst(i) = v else { return None };
        (0..m.blocks.len()).find(|&b| m.blocks[b].body.contains(&i))
    }

    fn counted(m: &mut Module, b: usize) -> (usize, usize, V) {
        let i32t = m.int(32);
        let (zero, one) = (m.i32(0), m.i32(1));
        let (head, exit) = (m.new_block(), m.new_block());
        m.terminate(b, Term::Br(head));
        let count = m.phi(head, i32t);
        let next = m.bin(head, Bin::Add, count, one);
        let eight = m.i32(8);
        let more = m.cmp(head, pred::IULT, next, eight);
        m.terminate(head, Term::CondBr(more, head, exit));
        m.set_phi(count, vec![(zero, b), (next, head)]);
        m.terminate(exit, Term::Ret);
        (head, exit, count)
    }

    fn sink_kit() -> (Kit, V, V) {
        let mut k = kit();
        let i32t = k.m.int(32);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
        let cb = k.m.function("dx.op.cbufferLoadLegacy.i32", fty, Some(Attr::ReadOnly), false);
        let out = k.m.function("dx.op.storeVertexOutput.i32", fty, Some(Attr::NoUnwind), false);
        (k, cb, out)
    }

    #[test]
    fn reads_go_down_to_the_block_that_needs_them() {
        let (Kit { mut m, b, reads, .. }, cb, out) = sink_kit();
        let (one, two) = (m.i32(1), m.i32(2));
        let (float, i32t) = (m.float(), m.int(32));
        let c = m.call(b, cb, vec![one, two]);
        let r = m.call(b, reads, vec![one, two]);
        let f = m.cast(b, Cast::UiToFp, r, float);
        let back = m.cast(b, Cast::FpToUi, f, i32t);
        let early = m.call(b, reads, vec![two, one]);
        let go = m.cmp(b, pred::NE, early, one);
        let (then, exit) = (m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(go, then, exit));
        let sum = m.bin(then, Bin::Add, c, back);
        m.call(then, out, vec![sum, one]);
        m.terminate(then, Term::Br(exit));
        m.terminate(exit, Term::Ret);
        assert_eq!(m.sink(), 4);
        for v in [c, r, f, back] {
            assert_eq!(home(&m, v), Some(then), "{v:?} is read where it is needed");
        }
        assert_eq!(home(&m, early), Some(b), "the branch reads it");
        let V::Inst(s) = sum else { unreachable!() };
        let order: Vec<u32> = m.blocks[then].body.clone();
        let at = |v: V| {
            let V::Inst(i) = v else { unreachable!() };
            order.iter().position(|&x| x == i).unwrap()
        };
        assert!(at(r) < at(f) && at(f) < at(back) && at(back) < at(sum));
        assert_eq!(order.iter().position(|&x| x == s), Some(order.len() - 2));
        m.write();
    }

    #[test]
    fn reads_stay_out_of_loops_and_where_memory_is_stored() {
        let (Kit { mut m, b, reads, writes }, cb, _) = sink_kit();
        let (one, two) = (m.i32(1), m.i32(2));
        let c = m.call(b, cb, vec![one, two]);
        let r = m.call(b, reads, vec![one, two]);
        let first = m.bin(b, Bin::Add, one, two);
        let (head, exit, count) = counted(&mut m, b);
        let sum = m.bin(head, Bin::Add, count, r);
        let sum = m.bin(head, Bin::Add, sum, c);
        m.call(head, writes, vec![sum, first]);
        let late = m.call(b, cb, vec![two, two]);
        let late_read = m.call(b, reads, vec![two, two]);
        let after = m.bin(exit, Bin::Add, late, late_read);
        m.call(exit, writes, vec![after, one]);
        assert_eq!(m.sink(), 3);
        assert_eq!(home(&m, r), Some(b));
        assert_eq!(home(&m, c), Some(b));
        assert_eq!(
            m.blocks[b].body.last(),
            Some(&match c {
                V::Inst(i) => i,
                _ => unreachable!(),
            })
        );
        assert_eq!(home(&m, late), Some(exit), "a constant buffer cannot change");
        assert_eq!(home(&m, late_read), Some(b), "the loop body stores to memory");
        m.write();
    }

    #[test]
    fn sink_allows_private_lds_and_tgsm_barrier_but_blocks_on_uav_writes() {
        use super::super::Rmw;
        let build = |blocker: Option<&str>| {
            let mut m = Module::default();
            let i32t = m.int(32);
            let f32t = m.float();
            let void = m.void();
            let main_ty = m.func_ty(void, vec![]);
            m.function("main", main_ty, None, true);
            let rty = m.func_ty(i32t, vec![i32t, i32t]);
            let fty = m.func_ty(f32t, vec![i32t, i32t]);
            let wty = m.func_ty(void, vec![i32t, i32t]);
            let bty = m.func_ty(void, vec![i32t, i32t]);
            let raw_ld = m.function("dx.op.rawBufferLoad.i32", rty, Some(Attr::ReadOnly), false);
            let tex_ld = m.function("dx.op.textureLoad.f32", fty, Some(Attr::ReadOnly), false);
            let smp_lv = m.function("dx.op.sampleLevel.f32", fty, Some(Attr::ReadOnly), false);
            let out = m.function("dx.op.storeOutput.f32", wty, Some(Attr::NoUnwind), false);
            let barrier = m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
            let blk_fn = blocker.map(|n| m.function(n, wty, Some(Attr::NoUnwind), false));

            let arr = m.array(4, i32t);
            let priv_g = m.global("priv", arr, 0);
            let lds_g = m.global("lds", arr, 3);
            let (entry, then, exit) = (m.new_block(), m.new_block(), m.new_block());
            let (zero, one, k8, k80) = (m.i32(0), m.i32(1), m.i32(8), m.i32(80));

            let r1 = m.call(entry, raw_ld, vec![zero, one]);
            let r2 = m.call(entry, tex_ld, vec![zero, one]);
            let r3 = m.call(entry, smp_lv, vec![one, zero]);

            // Private (space 0) and LDS (space 3) stores/atomics + TGSM barrier (mode 8).
            let pp = m.element(entry, priv_g, zero);
            m.store(entry, pp, one);
            m.atomic(entry, Rmw::Add, pp, one);
            let lp = m.element(entry, lds_g, zero);
            m.store(entry, lp, one);
            m.cmpxchg(entry, lp, zero, one);
            m.call(entry, barrier, vec![k80, k8]);

            if let Some(bf) = blk_fn {
                if blocker == Some("dx.op.barrier") {
                    let k3 = m.i32(1 | 2);
                    m.call(entry, bf, vec![k80, k3]);
                } else {
                    m.call(entry, bf, vec![zero, one]);
                }
            }

            let early = m.call(entry, raw_ld, vec![one, one]);
            let cond = m.cmp(entry, pred::NE, early, zero);
            m.terminate(entry, Term::CondBr(cond, then, exit));
            let r2i = m.cast(then, Cast::FpToUi, r2, i32t);
            let r3i = m.cast(then, Cast::FpToUi, r3, i32t);
            let s = m.bin(then, Bin::Add, r1, r2i);
            let s = m.bin(then, Bin::Add, s, r3i);
            m.call(then, out, vec![s, zero]);
            m.terminate(then, Term::Br(exit));
            m.terminate(exit, Term::Ret);
            (m, then, [r1, r2, r3])
        };

        let (mut m, then, reads) = build(None);
        assert!(m.sink() >= 3);
        for v in reads {
            assert_eq!(home(&m, v), Some(then), "{v:?} should sink past private/LDS/TGSM");
        }
        for blocker in ["dx.op.rawBufferStore.i32", "dx.op.textureStore.f32", "dx.op.barrier"] {
            let (mut m, then, reads) = build(Some(blocker));
            m.sink();
            for v in reads {
                assert_ne!(home(&m, v), Some(then), "{blocker} must prevent sinking {v:?}");
            }
        }
    }

    #[test]
    fn sink_blocks_reads_across_diamond_with_write_on_one_side() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let rty = m.func_ty(i32t, vec![i32t, i32t]);
        let wty = m.func_ty(void, vec![i32t, i32t]);
        let cb = m.function("dx.op.cbufferLoadLegacy.i32", rty, Some(Attr::ReadOnly), false);
        let raw_ld = m.function("dx.op.rawBufferLoad.i32", rty, Some(Attr::ReadOnly), false);
        let tex_ld = m.function("dx.op.textureLoad.i32", rty, Some(Attr::ReadOnly), false);
        let uav_store = m.function("dx.op.rawBufferStore.i32", wty, Some(Attr::NoUnwind), false);

        let (entry, left, right, merge) =
            (m.new_block(), m.new_block(), m.new_block(), m.new_block());
        let (zero, one) = (m.i32(0), m.i32(1));

        let cb_r = m.call(entry, cb, vec![zero, one]);
        let srv_r = m.call(entry, raw_ld, vec![zero, one]);
        let tex_r = m.call(entry, tex_ld, vec![one, zero]);
        let cond_ld = m.call(entry, raw_ld, vec![one, one]);
        let cond = m.cmp(entry, pred::NE, cond_ld, zero);
        m.terminate(entry, Term::CondBr(cond, left, right));

        m.terminate(left, Term::Br(merge));
        m.call(right, uav_store, vec![zero, one]);
        m.terminate(right, Term::Br(merge));

        let s1 = m.bin(merge, Bin::Add, srv_r, tex_r);
        let s2 = m.bin(merge, Bin::Add, s1, cb_r);
        m.call(merge, uav_store, vec![s2, zero]);
        m.terminate(merge, Term::Ret);

        assert_eq!(m.sink(), 1, "only the constant-buffer load may cross the diamond");
        assert_eq!(home(&m, cb_r), Some(merge));
        assert_eq!(home(&m, srv_r), Some(entry));
        assert_eq!(home(&m, tex_r), Some(entry));
        m.write();
    }

    #[test]
    fn sink_moves_safe_load_inputs_dims_and_sysvals_but_guards_quad_uses() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let i8t = k.m.int(8);
        let i1t = k.m.int(1);
        let f32t = k.m.float();
        let dims_ty = k.m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
        let res_ret = k.m.named_struct("dx.types.ResRet.f32", vec![f32t; 4]);

        let li_ty = k.m.func_ty(f32t, vec![i32t, i32t, i32t, i8t, i32t]);
        let li_fn = k.m.function("dx.op.loadInput.f32", li_ty, Some(Attr::ReadNone), false);
        let dims_fn_ty = k.m.func_ty(dims_ty, vec![i32t, i32t, i32t]);
        let dims_fn = k.m.function("dx.op.getDimensions", dims_fn_ty, Some(Attr::ReadOnly), false);
        let tid_ty = k.m.func_ty(i32t, vec![i32t, i32t]);
        let tid_fn = k.m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let tig_fn = k.m.function("dx.op.threadIdInGroup.i32", tid_ty, Some(Attr::ReadNone), false);
        let gid_fn = k.m.function("dx.op.groupId.i32", tid_ty, Some(Attr::ReadNone), false);
        let z_ty = k.m.func_ty(i32t, vec![i32t]);
        let flat_fn =
            k.m.function("dx.op.flattenedThreadIdInGroup.i32", z_ty, Some(Attr::ReadNone), false);
        let cov_fn = k.m.function("dx.op.coverage.i32", z_ty, Some(Attr::ReadNone), false);
        let sidx_fn = k.m.function("dx.op.sampleIndex.i32", z_ty, Some(Attr::ReadNone), false);
        let ff_ty = k.m.func_ty(i1t, vec![i32t]);
        let ff_fn = k.m.function("dx.op.isFrontFace.i1", ff_ty, Some(Attr::ReadNone), false);
        let deriv_ty = k.m.func_ty(f32t, vec![i32t, f32t]);
        let deriv_fn = k.m.function("dx.op.derivFineX.f32", deriv_ty, Some(Attr::ReadNone), false);
        let samp_ty = k.m.func_ty(res_ret, vec![i32t, i32t, f32t]);
        let samp_fn = k.m.function("dx.op.sample.f32", samp_ty, Some(Attr::ReadOnly), false);
        let samp_lvl_fn =
            k.m.function("dx.op.sampleLevel.f32", samp_ty, Some(Attr::ReadOnly), false);

        let entry = k.b;
        let (then, other, merge) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
        let (zero, one, two, three) = (k.m.i32(0), k.m.i32(1), k.m.i32(2), k.m.i32(3));
        let c0 = k.m.i8(0);
        let iu = k.m.undef(i32t);
        let (k4, k60, k62, k72, k83) = (k.m.i32(4), k.m.i32(60), k.m.i32(62), k.m.i32(72), k.m.i32(83));
        let (k89, k90, k91, k93, k94, k95, k96) = (
            k.m.i32(89),
            k.m.i32(90),
            k.m.i32(91),
            k.m.i32(93),
            k.m.i32(94),
            k.m.i32(95),
            k.m.i32(96),
        );

        let in_same = k.m.call(entry, li_fn, vec![k4, zero, zero, c0, iu]);
        let in_safe = k.m.call(entry, li_fn, vec![k4, one, zero, c0, iu]);
        let in_deriv = k.m.call(entry, li_fn, vec![k4, two, zero, c0, iu]);
        let in_sample = k.m.call(entry, li_fn, vec![k4, three, zero, c0, iu]);
        let dims = k.m.call(entry, dims_fn, vec![k72, zero, iu]);
        let tid = k.m.call(entry, tid_fn, vec![k93, zero]);
        let tig = k.m.call(entry, tig_fn, vec![k95, zero]);
        let gid = k.m.call(entry, gid_fn, vec![k94, zero]);
        let flat = k.m.call(entry, flat_fn, vec![k96]);
        let cov = k.m.call(entry, cov_fn, vec![k91]);
        let sidx = k.m.call(entry, sidx_fn, vec![k90]);
        let ff = k.m.call(entry, ff_fn, vec![k89]);

        let cond_src = k.m.call(entry, k.reads, vec![zero, one]);
        k.m.call(entry, k.writes, vec![cond_src, zero]);
        let d_same = k.m.call(entry, deriv_fn, vec![k83, in_same]);
        let d_same_i = k.m.cast(entry, Cast::Bitcast, d_same, i32t);
        let cond = k.m.cmp(entry, pred::NE, cond_src, d_same_i);
        k.m.terminate(entry, Term::CondBr(cond, then, other));

        let s_safe = k.m.call(then, samp_lvl_fn, vec![k62, zero, in_safe]);
        let s_safe_f = k.m.extract(then, s_safe, 0);
        let d_branch = k.m.call(then, deriv_fn, vec![k83, in_deriv]);
        let sum_f = k.m.bin(then, Bin::Add, s_safe_f, d_branch);
        let sum_i = k.m.cast(then, Cast::Bitcast, sum_f, i32t);
        let dim0 = k.m.extract(then, dims, 0);
        let ff_i = k.m.cast(then, Cast::ZExt, ff, i32t);
        let mut acc = k.m.bin(then, Bin::Add, sum_i, dim0);
        for sv in [tid, tig, gid, flat, cov, sidx, ff_i] {
            acc = k.m.bin(then, Bin::Add, acc, sv);
        }
        k.m.call(then, k.writes, vec![acc, zero]);
        k.m.terminate(then, Term::Br(merge));

        let s_imp = k.m.call(other, samp_fn, vec![k60, zero, in_sample]);
        let s_imp_f = k.m.extract(other, s_imp, 0);
        let s_imp_i = k.m.cast(other, Cast::Bitcast, s_imp_f, i32t);
        k.m.call(other, k.writes, vec![s_imp_i, one]);
        k.m.terminate(other, Term::Br(merge));

        let dims_loop = k.m.call(merge, dims_fn, vec![k72, one, iu]);
        let (head, exit, count) = counted(&mut k.m, merge);
        let dl0 = k.m.extract(head, dims_loop, 0);
        let lsum = k.m.bin(head, Bin::Add, count, dl0);
        k.m.call(head, k.writes, vec![lsum, two]);
        let _ = exit;

        k.m.sink();
        assert_eq!(home(&k.m, in_same), Some(entry));
        let (V::Inst(in_same_i), V::Inst(d_same_idx)) = (in_same, d_same) else {
            unreachable!()
        };
        let pos_in = k.m.blocks[entry].body.iter().position(|&x| x == in_same_i).unwrap();
        let pos_d = k.m.blocks[entry].body.iter().position(|&x| x == d_same_idx).unwrap();
        assert_eq!(pos_in + 1, pos_d);

        for v in [in_safe, dims, tid, tig, gid, flat, cov, sidx, ff] {
            assert_eq!(home(&k.m, v), Some(then), "{v:?} should sink to `then`");
        }
        assert_eq!(home(&k.m, in_deriv), Some(entry));
        assert_eq!(home(&k.m, in_sample), Some(entry));
        assert_eq!(home(&k.m, dims_loop), Some(merge));
        k.m.write();
    }

    #[test]
    fn sink_blocks_isbe_raw_buffer_loads_and_casts_feeding_quad_ops() {
        let mut k = kit();
        let (i32t, i8t, f32t) = (k.m.int(32), k.m.int(8), k.m.float());
        let res_ret = k.m.named_struct("dx.types.ResRet.f32", vec![f32t; 4]);
        let raw_ty = k.m.func_ty(res_ret, vec![i32t, i32t, i32t, i32t, i8t, i32t]);
        let deriv_ty = k.m.func_ty(f32t, vec![i32t, f32t]);
        let samp_ty = k.m.func_ty(res_ret, vec![i32t, i32t, f32t]);
        let raw_fn = k.m.function("dx.op.rawBufferLoad.f32", raw_ty, Some(Attr::ReadOnly), false);
        let deriv_fn = k.m.function("dx.op.derivFineX.f32", deriv_ty, Some(Attr::ReadNone), false);
        let samp_fn = k.m.function("dx.op.sample.f32", samp_ty, Some(Attr::ReadOnly), false);
        let samp_bias_fn =
            k.m.function("dx.op.sampleBias.f32", samp_ty, Some(Attr::ReadOnly), false);
        let samp_cmp_fn =
            k.m.function("dx.op.sampleCmp.f32", samp_ty, Some(Attr::ReadOnly), false);
        let calc_lod_fn =
            k.m.function("dx.op.calculateLOD.f32", deriv_ty, Some(Attr::ReadOnly), false);
        let samp_lvl_fn =
            k.m.function("dx.op.sampleLevel.f32", samp_ty, Some(Attr::ReadOnly), false);

        let entry = k.b;
        let (br_deriv, br_samp, br_bias, br_cmp, br_lod, br_safe, merge) = (
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
        );
        let (k0, k1, k4, k60, k61, k62, k64, k83, k139) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(4),
            k.m.i32(60),
            k.m.i32(61),
            k.m.i32(62),
            k.m.i32(64),
            k.m.i32(83),
            k.m.i32(139),
        );
        let mask1 = k.m.i8(1);
        let iu = k.m.undef(i32t);

        let r_deriv = k.m.call(entry, raw_fn, vec![k139, k0, k0, iu, mask1, k4]);
        let ex_deriv = k.m.extract(entry, r_deriv, 0);
        let r_samp = k.m.call(entry, raw_fn, vec![k139, k0, k4, iu, mask1, k4]);
        let ex_samp = k.m.extract(entry, r_samp, 0);
        let r_bias = k.m.call(entry, raw_fn, vec![k139, k0, k60, iu, mask1, k4]);
        let ex_bias = k.m.extract(entry, r_bias, 0);
        let r_cmp = k.m.call(entry, raw_fn, vec![k139, k0, k61, iu, mask1, k4]);
        let ex_cmp = k.m.extract(entry, r_cmp, 0);
        let r_lod = k.m.call(entry, raw_fn, vec![k139, k0, k62, iu, mask1, k4]);
        let ex_lod_f = k.m.extract(entry, r_lod, 0);
        let cast_lod_i = k.m.cast(entry, Cast::Bitcast, ex_lod_f, i32t);
        let cast_lod_f = k.m.cast(entry, Cast::SiToFp, cast_lod_i, f32t);
        let r_safe = k.m.call(entry, raw_fn, vec![k139, k0, k64, iu, mask1, k4]);
        let ex_safe = k.m.extract(entry, r_safe, 0);

        let cond_src = k.m.call(entry, k.reads, vec![k0, k1]);
        let c0 = k.m.cmp(entry, pred::EQ, cond_src, k0);
        let d1 = k.m.new_block();
        let d2 = k.m.new_block();
        let d3 = k.m.new_block();
        let d4 = k.m.new_block();
        k.m.terminate(entry, Term::CondBr(c0, br_deriv, d1));
        k.m.terminate(d1, Term::CondBr(c0, br_samp, d2));
        k.m.terminate(d2, Term::CondBr(c0, br_bias, d3));
        k.m.terminate(d3, Term::CondBr(c0, br_cmp, d4));
        k.m.terminate(d4, Term::CondBr(c0, br_lod, br_safe));

        let dv = k.m.call(br_deriv, deriv_fn, vec![k83, ex_deriv]);
        let dvi = k.m.cast(br_deriv, Cast::Bitcast, dv, i32t);
        k.m.call(br_deriv, k.writes, vec![dvi, k0]);
        k.m.terminate(br_deriv, Term::Br(merge));

        let sv = k.m.call(br_samp, samp_fn, vec![k60, k0, ex_samp]);
        let sv0 = k.m.extract(br_samp, sv, 0);
        let svi = k.m.cast(br_samp, Cast::Bitcast, sv0, i32t);
        k.m.call(br_samp, k.writes, vec![svi, k0]);
        k.m.terminate(br_samp, Term::Br(merge));

        let bv = k.m.call(br_bias, samp_bias_fn, vec![k61, k0, ex_bias]);
        let bv0 = k.m.extract(br_bias, bv, 0);
        let bvi = k.m.cast(br_bias, Cast::Bitcast, bv0, i32t);
        k.m.call(br_bias, k.writes, vec![bvi, k0]);
        k.m.terminate(br_bias, Term::Br(merge));

        let cv = k.m.call(br_cmp, samp_cmp_fn, vec![k64, k0, ex_cmp]);
        let cv0 = k.m.extract(br_cmp, cv, 0);
        let cvi = k.m.cast(br_cmp, Cast::Bitcast, cv0, i32t);
        k.m.call(br_cmp, k.writes, vec![cvi, k0]);
        k.m.terminate(br_cmp, Term::Br(merge));

        let lv = k.m.call(br_lod, calc_lod_fn, vec![k83, cast_lod_f]);
        let lvi = k.m.cast(br_lod, Cast::Bitcast, lv, i32t);
        k.m.call(br_lod, k.writes, vec![lvi, k0]);
        k.m.terminate(br_lod, Term::Br(merge));

        let sf = k.m.call(br_safe, samp_lvl_fn, vec![k62, k0, ex_safe]);
        let sf0 = k.m.extract(br_safe, sf, 0);
        let sfi = k.m.cast(br_safe, Cast::Bitcast, sf0, i32t);
        k.m.call(br_safe, k.writes, vec![sfi, k0]);
        k.m.terminate(br_safe, Term::Br(merge));

        k.m.terminate(merge, Term::Ret);

        k.m.sink();
        for blocked in [
            r_deriv, ex_deriv, r_samp, ex_samp, r_bias, ex_bias, r_cmp, ex_cmp, r_lod, ex_lod_f,
            cast_lod_i, cast_lod_f,
        ] {
            assert_eq!(home(&k.m, blocked), Some(entry), "quad-feeding op {blocked:?} must NOT sink");
        }
        assert_eq!(home(&k.m, r_safe), Some(br_safe), "sampleLevel rawBufferLoad may sink");
        assert_eq!(home(&k.m, ex_safe), Some(br_safe), "sampleLevel extract may sink");
        k.m.write();
    }

    #[test]
    fn u32_max_bound_and_even_low_bits_prove_bounds_and_alignment() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let ty0 = k.m.func_ty(i32t, vec![i32t]);
        let ty1 = k.m.func_ty(i32t, vec![i32t, i32t]);
        let ter_ty = k.m.func_ty(i32t, vec![i32t, i32t, i32t, i32t]);
        let flat_fn =
            k.m.function("dx.op.flattenedThreadIdInGroup.i32", ty0, Some(Attr::ReadNone), false);
        let lane_fn = k.m.function("dx.op.waveGetLaneIndex", ty0, Some(Attr::ReadOnly), false);
        let tid_fn = k.m.function("dx.op.threadIdInGroup.i32", ty1, Some(Attr::ReadNone), false);
        let ter_fn = k.m.function("dx.op.tertiary.i32", ter_ty, Some(Attr::ReadNone), false);

        let b = k.b;
        let (k0, k2, k4, k16, k52) = (k.m.i32(0), k.m.i32(2), k.m.i32(4), k.m.i32(16), k.m.i32(52));
        let (k95, k96, k111, knot3) = (k.m.i32(95), k.m.i32(96), k.m.i32(111), k.m.i32(!3));
        let flat = k.m.call(b, flat_fn, vec![k96]);
        let lane = k.m.call(b, lane_fn, vec![k111]);
        let tidz = k.m.call(b, tid_fn, vec![k95, k2]);
        assert_eq!(k.m.u32_max_bound(flat, 4), Some(1023));
        assert_eq!(k.m.u32_max_bound(lane, 4), Some(127));
        assert_eq!(k.m.u32_max_bound(tidz, 4), Some(63));

        let shifted = k.m.bin(b, Bin::Shl, lane, k4);
        assert_eq!(k.m.u32_max_bound(shifted, 4), Some(127 << 4));
        assert!(k.m.even_low_bits(shifted, 4) >= 4);
        let aligned = k.m.bin(b, Bin::Add, shifted, k16);
        assert!(k.m.even_low_bits(aligned, 4) >= 4);
        let masked_align = k.m.bin(b, Bin::And, aligned, knot3);
        assert!(k.m.even_low_bits(masked_align, 4) >= 4);

        let ubfe = k.m.call(b, ter_fn, vec![k52, k4, k0, flat]);
        assert_eq!(k.m.u32_max_bound(ubfe, 4), Some(15));
    }
}
