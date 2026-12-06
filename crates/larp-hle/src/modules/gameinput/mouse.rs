//! Full Mouse & Keyboard support for `larp` (`LARP_CONTROLS=auto|mnk|pad`).
//!
//! - Raw Input (`WM_INPUT`) mouse look mapped smoothly to the right analog stick
//! - Mouse buttons: LMB = Right Trigger (Shoot/Gas), RMB = Left Trigger (Aim/Brake),
//!   MMB = Right Stick Click, XButton1 = LB, XButton2 = RB
//! - Scroll wheel (`WM_MOUSEWHEEL`) for weapon/radio cycling (`LARP_WHEEL_SENS`, `LARP_WHEEL_SCROLL_INVERT`)
//! - Natural PC GTA keybinds + customizable `controls.ini` beside `larp`
//! - Auto cursor capture on window click (when in `mnk` mode or no controller used),
//!   auto release on focus loss, `F10` menu open, or `Alt+Tab`
//! - On the world map the mouse is let go and drives the map (`crate::mapmouse`:
//!   click = waypoint, drag = pan, wheel = zoom); it is taken back when the map closes

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::time::Instant;

use super::{
    A, B, DOWN, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, PadState, RIGHT, RIGHT_SHOULDER, RIGHT_STICK,
    UP, VIEW, X, Y, KeyState,
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ControlsMode {
    Auto,
    Mnk,
    Pad,
}

pub fn controls_mode() -> ControlsMode {
    static MODE: OnceLock<ControlsMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let v = std::env::var("LARP_CONTROLS")
            .or_else(|_| std::env::var("DARNER_CONTROLS"))
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();
        match v.as_str() {
            "mnk" | "kbm" | "kb" | "mouse" | "keyboard" => ControlsMode::Mnk,
            "pad" | "controller" | "gamepad" => ControlsMode::Pad,
            _ => ControlsMode::Auto,
        }
    })
}

pub fn mnk_enabled() -> bool {
    if controls_mode() == ControlsMode::Pad {
        return false;
    }
    if !STORE_INIT.load(Ordering::Acquire) {
        let _ = store();
    }
    MNK_LIVE_ENABLED.load(Ordering::Relaxed)
}

static RAW_DX: AtomicI32 = AtomicI32::new(0);
static RAW_DY: AtomicI32 = AtomicI32::new(0);
static MOUSE_BUTTONS: AtomicU32 = AtomicU32::new(0);
use super::gesture::{GestureKey, GestureTracker, Scene, SceneRule, TargetControl, TriggerMode};

static CAPTURED: AtomicBool = AtomicBool::new(false);
static REGISTERED: AtomicBool = AtomicBool::new(false);
static STORE_INIT: AtomicBool = AtomicBool::new(false);
static MNK_LIVE_ENABLED: AtomicBool = AtomicBool::new(true);
static REBIND_CAPTURING: AtomicBool = AtomicBool::new(false);
static REBIND_MOUSE_VK: AtomicU8 = AtomicU8::new(0);
static LIVE_CTX: AtomicU64 = AtomicU64::new(0);
static LAST_RELOAD_CHECK_MS: AtomicU64 = AtomicU64::new(0);
static LAST_FILE_MTIME: Mutex<Option<std::time::SystemTime>> = Mutex::new(None);
static CONFIG_REV: AtomicU64 = AtomicU64::new(0);
static SENS_BITS: AtomicU32 = AtomicU32::new(0);
static INVERT_Y: AtomicBool = AtomicBool::new(false);
static WHEEL_INVERT: AtomicBool = AtomicBool::new(false);
/// Vehicle camera auto-center mode (`vehicle_auto_center` / `LARP_VEHICLE_AUTO_CENTER`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum AutoCenterMode {
    /// Stock title behavior: auto-center vehicle camera normally.
    #[default]
    On = 0,
    /// Hold camera free for 1.5 s after mouse motion, then auto-center smoothly (GTA V PC feel).
    Auto = 1,
    /// Never auto-center vehicle camera while in a vehicle.
    Off = 2,
}

impl AutoCenterMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::On => "on",
            Self::Auto => "auto",
            Self::Off => "off",
        }
    }

    pub fn ini_value(self) -> &'static str {
        match self {
            Self::On => "1",
            Self::Auto => "auto",
            Self::Off => "0",
        }
    }

    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Auto,
            2 => Self::Off,
            _ => Self::On,
        }
    }

    pub fn parse(v: &str) -> Option<Self> {
        match v.trim().to_ascii_lowercase().as_str() {
            "auto" | "delay" | "pc" => Some(Self::Auto),
            "0" | "off" | "false" | "no" => Some(Self::Off),
            "1" | "on" | "true" | "yes" => Some(Self::On),
            _ => None,
        }
    }
}

static VEHICLE_AUTO_CENTER_MODE: AtomicU8 = AtomicU8::new(AutoCenterMode::On as u8);
/// `keyboard_driving` / `LARP_KEYBOARD_DRIVING` (off by default; `crate::vehicle`).
static KEYBOARD_DRIVING: AtomicBool = AtomicBool::new(false);
/// The capture was let go because the world map opened; taken back when it closes.
static MAP_RELEASED: AtomicBool = AtomicBool::new(false);
/// True while the player holds `right_stick_mouse` (default Alt) under
/// `LARP_MOUSE_CAMERA=direct` to steer the 360-degree Right Stick with the mouse.
static RIGHT_STICK_MOUSE_ACTIVE: AtomicBool = AtomicBool::new(false);
/// Cached map-open flag updated every 8 ms poll so high-rate `WM_INPUT` packets
/// avoid calling `mapmouse::is_map_active()` during live captured gameplay (with
/// a 50 ms staleness guard for hybrid `HOST_PAD_USED` sessions).
static MAP_OPEN_HINT: AtomicBool = AtomicBool::new(false);
static LAST_MAP_POLL_US: AtomicU64 = AtomicU64::new(0);
const MAP_HINT_MAX_AGE_US: u64 = 50_000;

pub fn right_stick_mouse_active() -> bool {
    RIGHT_STICK_MOUSE_ACTIVE.load(Ordering::Relaxed)
}

const MIN_SENS: f32 = 0.05;
const MAX_SENS: f32 = 10.0;

#[derive(Clone, Copy, Debug)]
pub(crate) struct ControlMeta {
    pub(crate) key: &'static str,
    pub(crate) aliases: &'static [&'static str],
    pub(crate) label: &'static str,
    pub(crate) about: &'static str,
    pub(crate) default_text: &'static str,
}

/// Ordered list of controls editable live in `F10 -> Controls`.
pub(crate) const CONTROLS: &[ControlMeta] = &[
    ControlMeta {
        key: "move_up",
        aliases: &["moveup"],
        label: "Move forward / Gas",
        about: "Move forward on foot, or accelerate in a vehicle.",
        default_text: "W",
    },
    ControlMeta {
        key: "move_down",
        aliases: &["movedown"],
        label: "Move backward / Brake",
        about: "Move backward on foot, or brake/reverse in a vehicle.",
        default_text: "S",
    },
    ControlMeta {
        key: "move_left",
        aliases: &["moveleft"],
        label: "Move left / Steer left",
        about: "Strafe left on foot, or steer left in a vehicle.",
        default_text: "A",
    },
    ControlMeta {
        key: "move_right",
        aliases: &["moveright"],
        label: "Move right / Steer right",
        about: "Strafe right on foot, or steer right in a vehicle.",
        default_text: "D",
    },
    ControlMeta {
        key: "sprint",
        aliases: &["a"],
        label: "Sprint / Handbrake (A)",
        about: "Xbox A: sprint on foot, handbrake in vehicles, confirm in menus.",
        default_text: "Shift",
    },
    ControlMeta {
        key: "jump",
        aliases: &["x"],
        label: "Jump / Melee (X)",
        about: "Xbox X: jump/climb/melee on foot, switch weapon in vehicles.",
        default_text: "Space",
    },
    ControlMeta {
        key: "reload",
        aliases: &["b"],
        label: "Reload / Cancel (B)",
        about: "Xbox B: reload weapon, melee/cancel, back in menus.",
        default_text: "R",
    },
    ControlMeta {
        key: "enter_vehicle",
        aliases: &["y"],
        label: "Enter / Hijack (Y)",
        about: "Xbox Y: enter, hijack, or exit vehicles.",
        default_text: "F",
    },
    ControlMeta {
        key: "interact",
        aliases: &[],
        label: "Interact (D-pad Right)",
        about: "Context interact action (also drives D-pad Right).",
        default_text: "E",
    },
    ControlMeta {
        key: "weapon_wheel",
        aliases: &["lb"],
        label: "Weapon wheel (LB)",
        about: "Left bumper: hold to open the weapon/item wheel.",
        default_text: "Tab",
    },
    ControlMeta {
        key: "cover",
        aliases: &["rb"],
        label: "Cover / Car fire (RB)",
        about: "Right bumper: take cover on foot, fire weapon from vehicle.",
        default_text: "Q",
    },
    ControlMeta {
        key: "crouch",
        aliases: &["ls"],
        label: "Crouch / Horn (LS)",
        about: "Left stick click: crouch/stealth on foot, horn in vehicles.",
        default_text: "Ctrl",
    },
    ControlMeta {
        key: "look_behind",
        aliases: &["rs"],
        label: "Look behind (RS)",
        about: "Right stick click: look behind you (MMB also triggers RS).",
        default_text: "C",
    },
    ControlMeta {
        key: "focus",
        aliases: &["ls+rs"],
        label: "Focus / Special (LS+RS)",
        about: "Presses LS + RS together in one button (CapsLock, Mouse4, Mouse5, or any key).",
        default_text: "CapsLock",
    },
    ControlMeta {
        key: "menu",
        aliases: &["start"],
        label: "Pause / Menu (Start)",
        about: "Open the pause menu.",
        default_text: "Esc",
    },
    ControlMeta {
        key: "view",
        aliases: &["back", "select"],
        label: "Camera / View (Back)",
        about: "Cycle camera distance or view mode.",
        default_text: "V",
    },
    ControlMeta {
        key: "dpad_up",
        aliases: &["dpadup"],
        label: "D-pad Up (Phone)",
        about: "D-pad Up: phone / menu up.",
        default_text: "Up",
    },
    ControlMeta {
        key: "dpad_down",
        aliases: &["dpaddown"],
        label: "D-pad Down",
        about: "D-pad Down: character switch / menu down.",
        default_text: "Down",
    },
    ControlMeta {
        key: "dpad_left",
        aliases: &["dpadleft"],
        label: "D-pad Left",
        about: "D-pad Left: context action / menu left.",
        default_text: "Left",
    },
    ControlMeta {
        key: "dpad_right",
        aliases: &["dpadright"],
        label: "D-pad Right",
        about: "D-pad Right: interact / menu right.",
        default_text: "Right",
    },
    ControlMeta {
        key: "shoot_key",
        aliases: &["rt"],
        label: "Shoot fallback (RT)",
        about: "Keyboard fallback for Right Trigger (LMB always fires/accelerates).",
        default_text: "X",
    },
    ControlMeta {
        key: "aim_key",
        aliases: &["lt"],
        label: "Aim fallback (LT)",
        about: "Keyboard fallback for Left Trigger (RMB always aims/brakes).",
        default_text: "Z",
    },
    ControlMeta {
        key: "handbrake",
        aliases: &[],
        label: "Driving handbrake (A)",
        about: "Vehicle handbrake when keyboard_driving=1 (yields to X in Cinematic Camera for Auto Drive).",
        default_text: "Space",
    },
    ControlMeta {
        key: "right_stick_mouse",
        aliases: &["rightstickmouse"],
        label: "Mouse -> Right stick",
        about: "Hold under LARP_MOUSE_CAMERA=direct to steer the 360-degree Right Stick with mouse (minigames).",
        default_text: "Alt",
    },
];

const MB_LEFT: u32 = 1 << 0;
const MB_RIGHT: u32 = 1 << 1;
const MB_MIDDLE: u32 = 1 << 2;
const MB_X1: u32 = 1 << 3;
const MB_X2: u32 = 1 << 4;

const WHEEL_UP: u8 = 0x0E;
const WHEEL_DOWN: u8 = 0x0F;
const WHEEL_DELTA: i32 = 120;
const WHEEL_PULSE_MS: u64 = 70;
const WHEEL_GAP_MS: u64 = 40;
const WHEEL_QUEUE_MAX: usize = 16;

#[derive(Default)]
struct WheelQueue {
    rest: i32,
    queue: std::collections::VecDeque<u8>,
    now: Option<(u8, u64)>,
    free_at: u64,
}

impl WheelQueue {
    fn scroll(&mut self, delta: i32) {
        if delta != 0 && self.rest != 0 && (delta < 0) != (self.rest < 0) {
            self.rest = 0;
        }
        self.rest = self.rest.saturating_add(delta);
        let key = if self.rest > 0 { WHEEL_UP } else { WHEEL_DOWN };
        let n = (self.rest / WHEEL_DELTA).unsigned_abs() as usize;
        self.rest %= WHEEL_DELTA;
        for _ in 0..n {
            if self.queue.len() < WHEEL_QUEUE_MAX {
                self.queue.push_back(key);
            }
        }
    }

    fn poll(&mut self, ms: u64) -> Option<u8> {
        if let Some((key, until)) = self.now {
            if ms < until {
                return Some(key);
            }
            self.now = None;
            self.free_at = until + WHEEL_GAP_MS;
        }
        if ms >= self.free_at
            && let Some(key) = self.queue.pop_front()
        {
            self.now = Some((key, ms + WHEEL_PULSE_MS));
            return Some(key);
        }
        None
    }
}

fn wheel_queue() -> std::sync::MutexGuard<'static, WheelQueue> {
    static WHEEL: OnceLock<Mutex<WheelQueue>> = OnceLock::new();
    WHEEL
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum DuckMode {
    #[default]
    Toggle,
    Hold,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ChordBinding {
    keys: Vec<u8>,
    buttons: u32,
    lt: bool,
    rt: bool,
    aim_lead_ms: u64,
    action_min_ms: u64,
}

#[derive(Default, Clone, Copy)]
struct ChordSlot {
    was_down: bool,
    started_ms: Option<u64>,
    started_while_aiming: bool,
}

#[derive(Default)]
struct DriverState {
    headlights_was_down: bool,
    headlights_until_ms: Option<u64>,
    duck_was_down: bool,
    duck_latched: bool,
    duck_started_ms: Option<u64>,
    duck_release_pending: bool,
    duck_hold_until_ms: Option<u64>,
    rmb_down_since_ms: Option<u64>,
    rmb_focus_until_ms: Option<u64>,
}

impl DriverState {
    fn clear(&mut self) {
        *self = Self::default();
    }

    #[allow(clippy::too_many_arguments)]
    fn step(
        &mut self,
        now_ms: u64,
        active: bool,
        allow_mouse: bool,
        horn_down: bool,
        headlights_down: bool,
        duck_down: bool,
        duck_mode: DuckMode,
        exit_down: bool,
        rmb_down: bool,
    ) -> u32 {
        if !active {
            self.clear();
            return 0;
        }
        let mut buttons = 0u32;
        if horn_down {
            buttons |= LEFT_STICK;
        }
        if exit_down {
            self.duck_latched = false;
            self.duck_release_pending = false;
            self.duck_started_ms = None;
            self.duck_hold_until_ms = None;
        }

        // Dedicated short-press headlights pulse (80 ms B, never triggers duck)
        if headlights_down && !self.headlights_was_down {
            self.duck_latched = false;
            self.duck_release_pending = false;
            self.duck_started_ms = None;
            self.duck_hold_until_ms = None;
            self.headlights_until_ms = Some(now_ms.saturating_add(80));
        }
        self.headlights_was_down = headlights_down;
        if let Some(until) = self.headlights_until_ms {
            if now_ms < until {
                buttons |= B;
            } else {
                self.headlights_until_ms = None;
            }
        }

        // Dedicated driver duck (toggle or hold, >= 420 ms floor so rapid taps never flash headlights)
        let duck_rising = duck_down && !self.duck_was_down;
        self.duck_was_down = duck_down;
        match duck_mode {
            DuckMode::Toggle => {
                if duck_rising {
                    if self.duck_latched && !self.duck_release_pending {
                        self.duck_release_pending = true;
                    } else {
                        self.duck_latched = true;
                        self.duck_release_pending = false;
                        self.duck_started_ms = Some(now_ms);
                    }
                }
                if self.duck_latched {
                    let held_long_enough = self
                        .duck_started_ms
                        .is_none_or(|start| now_ms.saturating_sub(start) >= 420);
                    if self.duck_release_pending && held_long_enough {
                        self.duck_latched = false;
                        self.duck_release_pending = false;
                        self.duck_started_ms = None;
                    } else {
                        buttons |= B;
                    }
                }
            }
            DuckMode::Hold => {
                if duck_rising {
                    self.duck_hold_until_ms = Some(now_ms.saturating_add(420));
                }
                let floor_active = self
                    .duck_hold_until_ms
                    .is_some_and(|until| now_ms < until);
                if duck_down || floor_active {
                    buttons |= B;
                } else {
                    self.duck_hold_until_ms = None;
                }
            }
        }

        // Driver held RMB -> DpadUp (in-car interact focus), 120 ms tap guard + 450 ms floor
        if allow_mouse && rmb_down {
            let since = *self.rmb_down_since_ms.get_or_insert(now_ms);
            if now_ms.saturating_sub(since) >= 120 {
                if self.rmb_focus_until_ms.is_none() {
                    self.rmb_focus_until_ms = Some(now_ms.saturating_add(450));
                }
                buttons |= UP;
            }
        } else {
            self.rmb_down_since_ms = None;
            if let Some(until) = self.rmb_focus_until_ms {
                if now_ms < until {
                    buttons |= UP;
                } else {
                    self.rmb_focus_until_ms = None;
                }
            }
        }

        buttons
    }
}

#[derive(Default)]
struct ChordTracker {
    slots: Vec<ChordSlot>,
    driver: DriverState,
    gesture: GestureTracker,
    prev_wheel_open: bool,
    tab_opened_wheel: bool,
}

impl ChordTracker {
    fn clear(&mut self) {
        for slot in &mut self.slots {
            *slot = ChordSlot::default();
        }
        self.driver.clear();
        self.gesture.clear();
        self.prev_wheel_open = false;
        self.tab_opened_wheel = false;
    }

    fn step(
        &mut self,
        chords: &[ChordBinding],
        now_ms: u64,
        seat: crate::vehicle::Seat,
        allow_chords: bool,
        already_aiming: bool,
        is_held: impl Fn(u8) -> bool,
    ) -> (u32, f32, f32) {
        if self.slots.len() != chords.len() {
            self.slots.resize(chords.len(), ChordSlot::default());
        }
        if !allow_chords {
            for slot in &mut self.slots {
                *slot = ChordSlot::default();
            }
            return (0, 0.0, 0.0);
        }
        let mut buttons = 0u32;
        let mut lt = 0.0f32;
        let mut rt = 0.0f32;
        for (slot, chord) in self.slots.iter_mut().zip(chords.iter()) {
            let allowed_in_seat = seat != crate::vehicle::Seat::AircraftPilot
                && !(chord.lt && seat == crate::vehicle::Seat::Driver);
            if !allowed_in_seat {
                *slot = ChordSlot::default();
                continue;
            }
            let physical_down = chord.keys.iter().any(|&vk| is_held(vk));
            if physical_down && !slot.was_down {
                slot.started_ms = Some(now_ms);
                slot.started_while_aiming = already_aiming;
            }
            slot.was_down = physical_down;
            let Some(start) = slot.started_ms else {
                continue;
            };
            let elapsed = now_ms.saturating_sub(start);
            let lead = if chord.lt && !slot.started_while_aiming {
                chord.aim_lead_ms
            } else {
                0
            };
            let min_total = lead.saturating_add(chord.action_min_ms);
            if !physical_down && elapsed >= min_total {
                slot.started_ms = None;
                continue;
            }
            if chord.lt {
                lt = 1.0;
            }
            if chord.rt {
                rt = 1.0;
            }
            if elapsed >= lead {
                buttons |= chord.buttons;
            }
        }
        (buttons, lt, rt)
    }
}

fn chords_state() -> std::sync::MutexGuard<'static, ChordTracker> {
    static STATE: OnceLock<Mutex<ChordTracker>> = OnceLock::new();
    STATE
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

struct Bindings {
    has_driver_overrides: bool,
    // Map of virtual key code -> button bit
    buttons: Vec<(u8, u32)>,
    /// Keys or side mouse buttons that press LS + RS simultaneously (Focus / Special).
    focus_vks: Vec<u8>,
    left_trigger_vk: u8,
    right_trigger_vk: u8,
    left_trigger_keys: Vec<u8>,
    right_trigger_keys: Vec<u8>,
    move_up: u8,
    move_down: u8,
    move_left: u8,
    move_right: u8,
    /// Vehicle handbrake key when `keyboard_driving = 1` (default Space -> Xbox A,
    /// yielding back to Xbox X in Cinematic Camera so holding Space enables Auto Drive).
    handbrake_vk: u8,
    /// Modifier held under `LARP_MOUSE_CAMERA=direct` to steer the analog Right Stick
    /// with the mouse (carjacking, lockpicking, fishing; default Alt).
    right_stick_mouse_vk: u8,
    look_up: u8,
    look_down: u8,
    look_left: u8,
    look_right: u8,
    chords: Vec<ChordBinding>,
    driver_horn: Vec<u8>,
    driver_headlights: Vec<u8>,
    driver_duck: Vec<u8>,
    driver_duck_mode: DuckMode,
    flight_pitch_down: Vec<u8>,
    flight_pitch_up: Vec<u8>,
    flight_yaw_left: Vec<u8>,
    flight_yaw_right: Vec<u8>,
    flight_roll_left: Vec<u8>,
    flight_roll_right: Vec<u8>,
    flight_throttle_up: Vec<u8>,
    flight_throttle_down: Vec<u8>,
    flight_fire: Vec<u8>,
    flight_gear: Vec<u8>,
    has_flight_overrides: bool,
    scene_rules: HashMap<Scene, Vec<SceneRule>>,
}

impl Bindings {
    fn has_explicit_wheel_in(&self, scene: Scene) -> bool {
        let is_wheel = |vk: &u8| matches!(*vk, WHEEL_UP | WHEEL_DOWN);
        self.buttons.iter().any(|(vk, _)| is_wheel(vk))
            || self.left_trigger_keys.iter().any(is_wheel)
            || self.right_trigger_keys.iter().any(is_wheel)
            || self.chords.iter().any(|c| c.keys.iter().any(is_wheel))
            || self.scene_rules.get(&scene).is_some_and(|rules| {
                rules
                    .iter()
                    .any(|r| r.bindings.iter().any(|(vk, _)| is_wheel(vk)))
            })
    }
}

fn parse_chord_target(out: &str) -> Option<(u32, bool, bool)> {
    let mut buttons = 0u32;
    let mut lt = false;
    let mut rt = false;
    let mut count = 0usize;
    for part in out.split('+') {
        let p = part.trim().to_ascii_lowercase();
        match p.as_str() {
            "lt" => lt = true,
            "rt" => rt = true,
            "a" => buttons |= A,
            "b" => buttons |= B,
            "x" => buttons |= X,
            "y" => buttons |= Y,
            "lb" => buttons |= LEFT_SHOULDER,
            "rb" => buttons |= RIGHT_SHOULDER,
            "ls" => buttons |= LEFT_STICK,
            "rs" => buttons |= RIGHT_STICK,
            "menu" => buttons |= MENU,
            "view" => buttons |= VIEW,
            "dpadup" | "dpad_up" => buttons |= UP,
            "dpaddown" | "dpad_down" => buttons |= DOWN,
            "dpadleft" | "dpad_left" => buttons |= LEFT,
            "dpadright" | "dpad_right" => buttons |= RIGHT,
            _ => return None,
        }
        count += 1;
    }
    (count >= 2).then_some((buttons, lt, rt))
}

fn parse_vk(name: &str) -> Option<u8> {
    let s = name.trim().to_ascii_uppercase();
    if s.len() == 1 {
        let b = s.as_bytes()[0];
        if b.is_ascii_alphanumeric() {
            return Some(b);
        }
    }
    if let Some(hex) = s.strip_prefix("0X") {
        if let Ok(v) = u8::from_str_radix(hex, 16) {
            return Some(v);
        }
    }
    match s.as_str() {
        "MOUSE1" | "LMB" | "LEFTMOUSE" => Some(0x01),
        "MOUSE2" | "RMB" | "RIGHTMOUSE" => Some(0x02),
        "MOUSE3" | "MMB" => Some(0x04),
        "MOUSE4" | "XBUTTON1" | "M4" => Some(0x05),
        "MOUSE5" | "XBUTTON2" | "M5" => Some(0x06),
        "WHEELUP" | "WHEEL_UP" => Some(WHEEL_UP),
        "WHEELDOWN" | "WHEEL_DOWN" => Some(WHEEL_DOWN),
        "SPACE" | "SPACEBAR" => Some(0x20),
        "SHIFT" => Some(0x10),
        "LSHIFT" | "LEFT_SHIFT" | "LEFTSHIFT" => Some(0xA0),
        "RSHIFT" | "RIGHT_SHIFT" | "RIGHTSHIFT" => Some(0xA1),
        "CTRL" | "CONTROL" => Some(0x11),
        "LCTRL" | "LCONTROL" | "LEFT_CTRL" | "LEFTCTRL" => Some(0xA2),
        "RCTRL" | "RCONTROL" | "RIGHT_CTRL" | "RIGHTCTRL" => Some(0xA3),
        "ALT" | "MENU" => Some(0x12),
        "LALT" | "LMENU" | "LEFT_ALT" | "LEFTALT" => Some(0xA4),
        "RALT" | "RMENU" | "RIGHT_ALT" | "RIGHTALT" => Some(0xA5),
        "TAB" => Some(0x09),
        "ENTER" | "RETURN" => Some(0x0D),
        "ESC" | "ESCAPE" => Some(0x1B),
        "BACKSPACE" | "BACK" => Some(0x08),
        "UP" | "ARROW_UP" => Some(0x26),
        "DOWN" | "ARROW_DOWN" => Some(0x28),
        "LEFT" | "ARROW_LEFT" => Some(0x25),
        "RIGHT" | "ARROW_RIGHT" => Some(0x27),
        "CAPSLOCK" | "CAPS" => Some(0x14),
        "INSERT" | "INS" => Some(0x2D),
        "DELETE" | "DEL" => Some(0x2E),
        "HOME" => Some(0x24),
        "END" => Some(0x23),
        "PAGEUP" | "PGUP" => Some(0x21),
        "PAGEDOWN" | "PGDN" => Some(0x22),
        "F1" => Some(0x70),
        "F2" => Some(0x71),
        "F3" => Some(0x72),
        "F4" => Some(0x73),
        "F5" => Some(0x74),
        "F6" => Some(0x75),
        "F7" => Some(0x76),
        "F8" => Some(0x77),
        "F9" => Some(0x78),
        "F10" => Some(0x79),
        "F11" => Some(0x7A),
        "F12" => Some(0x7B),
        "NUM0" | "NUMPAD0" => Some(0x60),
        "NUM1" | "NUMPAD1" => Some(0x61),
        "NUM2" | "NUMPAD2" => Some(0x62),
        "NUM3" | "NUMPAD3" => Some(0x63),
        "NUM4" | "NUMPAD4" => Some(0x64),
        "NUM5" | "NUMPAD5" => Some(0x65),
        "NUM6" | "NUMPAD6" => Some(0x66),
        "NUM7" | "NUMPAD7" => Some(0x67),
        "NUM8" | "NUMPAD8" => Some(0x68),
        "NUM9" | "NUMPAD9" => Some(0x69),
        "MINUS" | "-" => Some(0xBD),
        "EQUALS" | "PLUS" | "=" => Some(0xBB),
        "COMMA" | "," => Some(0xBC),
        "PERIOD" | "DOT" | "." => Some(0xBE),
        "SLASH" | "/" => Some(0xBF),
        "SEMICOLON" | ";" => Some(0xBA),
        "LBRACKET" | "[" => Some(0xDB),
        "RBRACKET" | "]" => Some(0xDD),
        "BACKSLASH" | "\\" => Some(0xDC),
        "GRAVE" | "TILDE" | "`" => Some(0xC0),
        "QUOTE" | "'" => Some(0xDE),
        _ => None,
    }
}

fn vk_name(vk: u8) -> String {
    if vk.is_ascii_uppercase() || vk.is_ascii_digit() {
        return (vk as char).to_string();
    }
    match vk {
        0x01 => "Mouse1".to_owned(),
        0x02 => "Mouse2".to_owned(),
        0x04 => "Mouse3".to_owned(),
        0x05 => "Mouse4".to_owned(),
        0x06 => "Mouse5".to_owned(),
        WHEEL_UP => "WheelUp".to_owned(),
        WHEEL_DOWN => "WheelDown".to_owned(),
        0x20 => "Space".to_owned(),
        0x10 => "Shift".to_owned(),
        0xA0 => "LShift".to_owned(),
        0xA1 => "RShift".to_owned(),
        0x11 => "Ctrl".to_owned(),
        0xA2 => "LCtrl".to_owned(),
        0xA3 => "RCtrl".to_owned(),
        0x12 => "Alt".to_owned(),
        0xA4 => "LAlt".to_owned(),
        0xA5 => "RAlt".to_owned(),
        0x09 => "Tab".to_owned(),
        0x0D => "Enter".to_owned(),
        0x1B => "Esc".to_owned(),
        0x08 => "Backspace".to_owned(),
        0x26 => "Up".to_owned(),
        0x28 => "Down".to_owned(),
        0x25 => "Left".to_owned(),
        0x27 => "Right".to_owned(),
        0x14 => "CapsLock".to_owned(),
        0x2D => "Insert".to_owned(),
        0x2E => "Delete".to_owned(),
        0x24 => "Home".to_owned(),
        0x23 => "End".to_owned(),
        0x21 => "PageUp".to_owned(),
        0x22 => "PageDown".to_owned(),
        0x70..=0x7B => format!("F{}", vk - 0x70 + 1),
        0x60..=0x69 => format!("Num{}", vk - 0x60),
        0xBD => "Minus".to_owned(),
        0xBB => "Equals".to_owned(),
        0xBC => "Comma".to_owned(),
        0xBE => "Period".to_owned(),
        0xBF => "Slash".to_owned(),
        0xBA => "Semicolon".to_owned(),
        0xDB => "LBracket".to_owned(),
        0xDD => "RBracket".to_owned(),
        0xDC => "Backslash".to_owned(),
        0xC0 => "Grave".to_owned(),
        0xDE => "Quote".to_owned(),
        other => format!("0x{other:02X}"),
    }
}

fn normalize_rebind_vk(vk: u8) -> u8 {
    match vk {
        0xA0 | 0xA1 => 0x10, // LShift / RShift -> Shift
        0xA2 | 0xA3 => 0x11, // LCtrl / RCtrl -> Ctrl
        0xA4 | 0xA5 => 0x12, // LAlt / RAlt -> Alt
        other => other,
    }
}

fn parse_ini_with_scenes(text: &str) -> (HashMap<String, String>, HashMap<Scene, Vec<SceneRule>>) {
    let mut custom = HashMap::new();
    let mut scenes: HashMap<Scene, Vec<SceneRule>> = HashMap::new();
    let mut current_scene: Option<Scene> = None;
    let mut ignore_section = false;

    for line in text.trim_start_matches('\u{FEFF}').lines() {
        let t = line.split([';', '#']).next().unwrap_or("").trim();
        if t.is_empty() {
            continue;
        }
        if t.starts_with('[') && t.ends_with(']') {
            let sec = t[1..t.len() - 1].trim();
            if sec.to_ascii_lowercase().starts_with("scene.") {
                current_scene = Scene::parse_section(sec);
                ignore_section = current_scene.is_none();
            } else {
                current_scene = None;
                ignore_section = false;
            }
            continue;
        }
        if let Some((k, v)) = t.split_once('=') {
            if ignore_section {
                continue;
            }
            let key = k.trim().trim_start_matches('\u{FEFF}').to_ascii_lowercase();
            let val = v.trim().to_owned();
            if let Some(scene) = current_scene {
                let Some(target) = TargetControl::parse(&key) else {
                    continue;
                };
                let mut bindings = Vec::new();
                let lower = val.to_ascii_lowercase();
                if !lower.is_empty() && lower != "none" && lower != "unbound" {
                    for part in val.split(',') {
                        let part = part.trim();
                        if part.is_empty() {
                            continue;
                        }
                        let (vk_str, mode_str) = part.split_once(':').unwrap_or((part, ""));
                        if let Some(vk) = parse_vk(vk_str.trim())
                            && let Some(mode) = TriggerMode::parse(mode_str)
                        {
                            bindings.push((vk, mode));
                        }
                    }
                }
                let list = scenes.entry(scene).or_default();
                if let Some(existing) = list.iter_mut().find(|r| r.target == target) {
                    existing.bindings = bindings;
                } else {
                    list.push(SceneRule { target, bindings });
                }
            } else if !key.is_empty() && !val.is_empty() {
                custom.insert(key, val);
            }
        }
    }
    (custom, scenes)
}

fn parse_ini_text(text: &str) -> HashMap<String, String> {
    parse_ini_with_scenes(text).0
}

fn key_held(keys: &[KeyState], vk: u8) -> bool {
    // `gameinput::host::keys()` intentionally omits generic VK_SHIFT/CONTROL/MENU
    // (0x10..=0x12) and reports left/right virtual keys (0xA0..=0xA5) instead.
    match vk {
        0x10 => keys.iter().any(|k| matches!(k.virtual_key, 0x10 | 0xA0 | 0xA1)),
        0x11 => keys.iter().any(|k| matches!(k.virtual_key, 0x11 | 0xA2 | 0xA3)),
        0x12 => keys.iter().any(|k| matches!(k.virtual_key, 0x12 | 0xA4 | 0xA5)),
        _ => keys.iter().any(|k| k.virtual_key == vk),
    }
}

struct LiveStore {
    path: PathBuf,
    raw_text: String,
    entries: HashMap<String, String>,
    scene_rules: HashMap<Scene, Vec<SceneRule>>,
    bindings: Arc<Bindings>,
    sens: f32,
    invert_y: bool,
    wheel_invert: bool,
    vehicle_auto_center: AutoCenterMode,
    keyboard_driving: bool,
    enabled: bool,
}

fn default_controls_save_path() -> PathBuf {
    if let Ok(explicit) = std::env::var("LARP_CONTROLS_INI") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(bin) = exe.parent() {
            if bin
                .file_name()
                .is_some_and(|n| n.eq_ignore_ascii_case("bin"))
                && let Some(root) = bin.parent()
            {
                return root.join("controls.ini");
            }
            return bin.join("controls.ini");
        }
    }
    PathBuf::from("controls.ini")
}

/// Updates `key = value` inside an INI text in place while preserving comments,
/// sections, and unrelated lines. Removes duplicate `aliases` so old alias keys
/// cannot shadow a newly edited value.
fn upsert_ini_key(text: &str, key: &str, aliases: &[&str], value: &str) -> String {
    let matches_target = |k: &str| -> bool {
        k.eq_ignore_ascii_case(key) || aliases.iter().any(|a| k.eq_ignore_ascii_case(a))
    };
    let eol = if text.contains("\r\n") { "\r\n" } else { "\n" };
    let mut out_lines: Vec<String> = Vec::new();
    let mut replaced = false;
    let mut in_scene_section = false;
    let mut first_scene_idx: Option<usize> = None;
    for raw_line in text.trim_start_matches('\u{FEFF}').lines() {
        let trimmed = raw_line.trim();
        let code = trimmed.split([';', '#']).next().unwrap_or("").trim();
        if code.starts_with('[') && code.ends_with(']') {
            let sec = code[1..code.len() - 1].trim();
            in_scene_section = sec.to_ascii_lowercase().starts_with("scene.");
            if in_scene_section && first_scene_idx.is_none() {
                first_scene_idx = Some(out_lines.len());
            }
        } else if !in_scene_section
            && !code.is_empty()
            && let Some((lhs, _)) = code.split_once('=')
            && matches_target(lhs.trim())
        {
            if !replaced {
                out_lines.push(format!("{key} = {value}"));
                replaced = true;
            }
            continue;
        }
        out_lines.push(raw_line.to_owned());
    }
    if !replaced {
        if out_lines.is_empty() {
            out_lines.push("# Mouse & Keyboard controls for larp (editable live via F10 -> Controls)".to_owned());
        }
        let line = format!("{key} = {value}");
        if let Some(idx) = first_scene_idx {
            out_lines.insert(idx, line);
        } else {
            out_lines.push(line);
        }
    }
    let mut joined = out_lines.join(eol);
    joined.push_str(eol);
    joined
}

fn save_atomic(path: &Path, text: &str) -> std::io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("ini.new");
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, path)
}

fn sync_atomics(s: &LiveStore) {
    SENS_BITS.store(s.sens.to_bits(), Ordering::Relaxed);
    INVERT_Y.store(s.invert_y, Ordering::Relaxed);
    WHEEL_INVERT.store(s.wheel_invert, Ordering::Relaxed);
    VEHICLE_AUTO_CENTER_MODE.store(s.vehicle_auto_center as u8, Ordering::Relaxed);
    crate::vehicle::set_auto_center_mode(s.vehicle_auto_center);
    KEYBOARD_DRIVING.store(s.keyboard_driving, Ordering::Relaxed);
    MNK_LIVE_ENABLED.store(s.enabled, Ordering::Relaxed);
    CONFIG_REV.fetch_add(1, Ordering::Release);
    STORE_INIT.store(true, Ordering::Release);
}

fn store() -> &'static Mutex<LiveStore> {
    static STORE: OnceLock<Mutex<LiveStore>> = OnceLock::new();
    STORE.get_or_init(|| {
        let mut sens = std::env::var("LARP_MOUSE_SENS")
            .or_else(|_| std::env::var("DARNER_MOUSE_SENS"))
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.05)
            .unwrap_or(1.0);
        let mut invert_y = std::env::var("LARP_MOUSE_INVERT_Y")
            .or_else(|_| std::env::var("DARNER_MOUSE_INVERT_Y"))
            .is_ok_and(|v| v.trim() == "1");
        let mut wheel_inv = std::env::var("LARP_WHEEL_SCROLL_INVERT")
            .or_else(|_| std::env::var("DARNER_WHEEL_SCROLL_INVERT"))
            .is_ok_and(|v| v.trim() == "1");
        let mut auto_center = std::env::var("LARP_VEHICLE_AUTO_CENTER")
            .or_else(|_| std::env::var("DARNER_VEHICLE_AUTO_CENTER"))
            .ok()
            .and_then(|v| AutoCenterMode::parse(&v))
            .unwrap_or(AutoCenterMode::On);
        let mut keyboard_driving =
            std::env::var("LARP_KEYBOARD_DRIVING").is_ok_and(|v| v.trim() == "1");
        let mut enabled = controls_mode() != ControlsMode::Pad;

        let mut custom: HashMap<String, String> = HashMap::new();
        let mut scene_rules: HashMap<Scene, Vec<SceneRule>> = HashMap::new();
        let mut raw_text = String::new();
        let mut loaded_path: Option<PathBuf> = None;
        let mut candidates: Vec<PathBuf> = Vec::new();
        if let Ok(explicit) = std::env::var("LARP_CONTROLS_INI") {
            let trimmed = explicit.trim();
            if !trimmed.is_empty() {
                candidates.push(PathBuf::from(trimmed));
            }
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(root) = exe.parent().and_then(|p| p.parent()) {
                candidates.push(root.join("controls.ini"));
                candidates.push(root.join("data").join("7952987A").join("controls.ini"));
            }
            if let Some(bin) = exe.parent() {
                candidates.push(bin.join("controls.ini"));
            }
        }
        if let Ok(cwd) = std::env::current_dir() {
            candidates.push(cwd.join("controls.ini"));
        }
        let mut tried: Vec<String> = Vec::new();
        for path in &candidates {
            tried.push(path.display().to_string());
            if let Ok(text) = std::fs::read_to_string(path) {
                let (parsed_custom, parsed_scenes) = parse_ini_with_scenes(&text);
                custom = parsed_custom;
                scene_rules = parsed_scenes;
                raw_text = text;
                loaded_path = Some(path.clone());
                if let Ok(meta) = std::fs::metadata(path)
                    && let Ok(mtime) = meta.modified()
                {
                    *LAST_FILE_MTIME.lock().unwrap_or_else(|e| e.into_inner()) = Some(mtime);
                }
                tracing::info!(
                    path = %path.display(),
                    entries = custom.len(),
                    scenes = scene_rules.len(),
                    "loaded custom controls.ini"
                );
                break;
            }
        }
        if custom.is_empty() {
            tracing::warn!(
                searched = %tried.join("; "),
                "no controls.ini found (default keybinds in use). To customise keys, copy controls.example.ini to controls.ini in your Larp folder (next to options.ini), or set LARP_CONTROLS_INI to its full path"
            );
        }

        if let Some(v) = custom
            .get("sensitivity")
            .or_else(|| custom.get("mouse_sensitivity"))
            .and_then(|s| s.parse::<f32>().ok())
        {
            if v.is_finite() && v >= 0.01 {
                sens = v;
            }
        }
        if let Some(v) = custom.get("invert_y") {
            invert_y = v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on");
        }
        if let Some(v) = custom.get("wheel_invert") {
            wheel_inv = v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on");
        }
        if let Some(v) = custom.get("vehicle_auto_center")
            && let Some(mode) = AutoCenterMode::parse(v)
        {
            auto_center = mode;
        }
        if controls_mode() == ControlsMode::Auto
            && let Some(v) = custom.get("enabled")
        {
            enabled = !(v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off"));
        }
        if let Some(v) = custom.get("keyboard_driving") {
            keyboard_driving = v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on");
        }

        let bindings = Arc::new(build_bindings_with_scenes(&custom, scene_rules.clone()));
        tracing::info!(
            sensitivity = sens,
            invert_y,
            wheel_invert = wheel_inv,
            binds = bindings.buttons.len(),
            chords = bindings.chords.len(),
            scenes = bindings.scene_rules.len(),
            flight = bindings.has_flight_overrides,
            "mouse & keyboard config ready"
        );

        let live = LiveStore {
            path: loaded_path.unwrap_or_else(default_controls_save_path),
            raw_text,
            entries: custom,
            scene_rules,
            bindings,
            sens,
            invert_y,
            wheel_invert: wheel_inv,
            vehicle_auto_center: auto_center,
            keyboard_driving,
            enabled,
        };
        sync_atomics(&live);
        Mutex::new(live)
    })
}

fn maybe_hot_reload_controls(now_ms: u64) {
    if !STORE_INIT.load(Ordering::Acquire) {
        return;
    }
    let last = LAST_RELOAD_CHECK_MS.load(Ordering::Relaxed);
    if now_ms.saturating_sub(last) < 250 {
        return;
    }
    LAST_RELOAD_CHECK_MS.store(now_ms, Ordering::Relaxed);

    let path = {
        let guard = store().lock().unwrap_or_else(|e| e.into_inner());
        guard.path.clone()
    };
    let Ok(meta) = std::fs::metadata(&path) else {
        return;
    };
    let Ok(mtime) = meta.modified() else {
        return;
    };
    {
        let prev = LAST_FILE_MTIME.lock().unwrap_or_else(|e| e.into_inner());
        if *prev == Some(mtime) {
            return;
        }
    }
    let Ok(text) = std::fs::read_to_string(&path) else {
        return;
    };
    let (custom, scenes) = parse_ini_with_scenes(&text);
    {
        let mut guard = store().lock().unwrap_or_else(|e| e.into_inner());
        guard.raw_text = text;
        guard.entries = custom;
        guard.scene_rules = scenes;
        if let Some(v) = guard
            .entries
            .get("sensitivity")
            .or_else(|| guard.entries.get("mouse_sensitivity"))
            .and_then(|s| s.parse::<f32>().ok())
            && v.is_finite()
            && v >= 0.01
        {
            guard.sens = v;
        }
        if let Some(v) = guard.entries.get("invert_y") {
            guard.invert_y =
                v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on");
        }
        if let Some(v) = guard.entries.get("wheel_invert") {
            guard.wheel_invert =
                v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on");
        }
        if let Some(v) = guard.entries.get("vehicle_auto_center")
            && let Some(mode) = AutoCenterMode::parse(v)
        {
            guard.vehicle_auto_center = mode;
        }
        if controls_mode() == ControlsMode::Auto
            && let Some(v) = guard.entries.get("enabled")
        {
            guard.enabled =
                !(v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off"));
        }
        if let Some(v) = guard.entries.get("keyboard_driving") {
            guard.keyboard_driving =
                v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on");
        }
        guard.bindings = Arc::new(build_bindings_with_scenes(
            &guard.entries,
            guard.scene_rules.clone(),
        ));
        sync_atomics(&guard);
    }
    *LAST_FILE_MTIME.lock().unwrap_or_else(|e| e.into_inner()) = Some(mtime);
    tracing::info!(path = %path.display(), "mouse: controls.ini hot-reloaded");
}

/// Returns the active bindings snapshot (cached per thread via `CONFIG_REV` so
/// the 8 ms poll never contends on `store()` unless settings were edited).
fn load_config() -> Arc<Bindings> {
    if !STORE_INIT.load(Ordering::Acquire) {
        let _ = store();
    }
    thread_local! {
        static CACHE: std::cell::RefCell<Option<(u64, Arc<Bindings>)>> = const { std::cell::RefCell::new(None) };
    }
    let rev = CONFIG_REV.load(Ordering::Acquire);
    CACHE.with(|cell| {
        if let Some((cached_rev, ref b)) = *cell.borrow()
            && cached_rev == rev
        {
            return Arc::clone(b);
        }
        let guard = store().lock().unwrap_or_else(|e| e.into_inner());
        let b = Arc::clone(&guard.bindings);
        let cur_rev = CONFIG_REV.load(Ordering::Acquire);
        drop(guard);
        *cell.borrow_mut() = Some((cur_rev, Arc::clone(&b)));
        b
    })
}

fn mutate_and_save(f: impl FnOnce(&mut LiveStore)) -> Result<PathBuf, String> {
    let (path, text) = {
        let mut guard = store().lock().unwrap_or_else(|e| e.into_inner());
        f(&mut guard);
        guard.bindings = Arc::new(build_bindings_with_scenes(
            &guard.entries,
            guard.scene_rules.clone(),
        ));
        sync_atomics(&guard);
        (guard.path.clone(), guard.raw_text.clone())
    };
    save_atomic(&path, &text)
        .map(|()| {
            if let Ok(mtime) = std::fs::metadata(&path).and_then(|m| m.modified()) {
                *LAST_FILE_MTIME.lock().unwrap_or_else(|e| e.into_inner()) = Some(mtime);
            }
            path
        })
        .map_err(|e| e.to_string())
}

pub(crate) fn controls_path() -> PathBuf {
    store().lock().unwrap_or_else(|e| e.into_inner()).path.clone()
}

pub(crate) fn set_capturing_rebind(capturing: bool) {
    REBIND_CAPTURING.store(capturing, Ordering::Relaxed);
    REBIND_MOUSE_VK.store(0, Ordering::Relaxed);
}

pub(crate) fn take_rebind_mouse_vk() -> Option<u8> {
    match REBIND_MOUSE_VK.swap(0, Ordering::Relaxed) {
        0 => None,
        vk => Some(vk),
    }
}

pub(crate) fn live_enabled() -> bool {
    mnk_enabled()
}

pub(crate) fn set_live_enabled(on: bool) -> Result<PathBuf, String> {
    if controls_mode() == ControlsMode::Pad {
        return Err("fixed by LARP_CONTROLS=pad".to_owned());
    }
    mutate_and_save(|s| {
        s.enabled = on;
        let val = if on { "1" } else { "0" };
        s.entries.insert("enabled".to_owned(), val.to_owned());
        s.raw_text = upsert_ini_key(&s.raw_text, "enabled", &[], val);
    })
}

pub(crate) fn set_sensitivity(sens: f32) -> Result<PathBuf, String> {
    let clamped = sens.clamp(MIN_SENS, MAX_SENS);
    mutate_and_save(|s| {
        s.sens = clamped;
        let val = format!("{clamped:.2}");
        s.entries.insert("sensitivity".to_owned(), val.clone());
        s.entries.remove("mouse_sensitivity");
        s.raw_text = upsert_ini_key(&s.raw_text, "sensitivity", &["mouse_sensitivity"], &val);
    })
}

pub(crate) fn adjust_sensitivity(factor: f32) -> f32 {
    let cur = look_sensitivity();
    let next = (cur * factor).clamp(MIN_SENS, MAX_SENS);
    let _ = set_sensitivity(next);
    next
}

pub(crate) fn set_invert_y(on: bool) -> Result<PathBuf, String> {
    mutate_and_save(|s| {
        s.invert_y = on;
        let val = if on { "1" } else { "0" };
        s.entries.insert("invert_y".to_owned(), val.to_owned());
        s.raw_text = upsert_ini_key(&s.raw_text, "invert_y", &[], val);
    })
}

pub(crate) fn wheel_invert() -> bool {
    let _ = load_config();
    WHEEL_INVERT.load(Ordering::Relaxed)
}

pub(crate) fn set_wheel_invert(on: bool) -> Result<PathBuf, String> {
    mutate_and_save(|s| {
        s.wheel_invert = on;
        let val = if on { "1" } else { "0" };
        s.entries.insert("wheel_invert".to_owned(), val.to_owned());
        s.raw_text = upsert_ini_key(&s.raw_text, "wheel_invert", &[], val);
    })
}

pub(crate) fn set_vehicle_auto_center_mode(mode: AutoCenterMode) -> Result<PathBuf, String> {
    mutate_and_save(|s| {
        s.vehicle_auto_center = mode;
        let val = mode.ini_value();
        s.entries
            .insert("vehicle_auto_center".to_owned(), val.to_owned());
        s.raw_text = upsert_ini_key(&s.raw_text, "vehicle_auto_center", &[], val);
    })
}

pub(crate) fn format_binding(control_key: &str) -> String {
    let guard = store().lock().unwrap_or_else(|e| e.into_inner());
    let Some(meta) = CONTROLS.iter().find(|m| m.key == control_key) else {
        return "(unknown)".to_owned();
    };
    let lookup = std::iter::once(meta.key)
        .chain(meta.aliases.iter().copied())
        .find_map(|k| guard.entries.get(k));
    match lookup {
        Some(raw) => {
            let trimmed = raw.trim();
            if trimmed.eq_ignore_ascii_case("none") || trimmed.eq_ignore_ascii_case("unbound") {
                "(unbound)".to_owned()
            } else {
                let names: Vec<String> = trimmed
                    .split(',')
                    .filter_map(|p| parse_vk(p.trim()).map(vk_name))
                    .collect();
                if names.is_empty() {
                    meta.default_text.to_owned()
                } else {
                    names.join(", ")
                }
            }
        }
        None => meta.default_text.to_owned(),
    }
}

pub(crate) fn rebind_control(control_key: &str, raw_vk: u8) -> Result<(String, PathBuf), String> {
    let meta = CONTROLS
        .iter()
        .find(|m| m.key == control_key)
        .ok_or_else(|| format!("unknown control: {control_key}"))?;
    let vk = normalize_rebind_vk(raw_vk);
    let name = vk_name(vk);
    let path = mutate_and_save(|s| {
        for &alias in meta.aliases {
            s.entries.remove(alias);
        }
        s.entries.insert(meta.key.to_owned(), name.clone());
        s.raw_text = upsert_ini_key(&s.raw_text, meta.key, meta.aliases, &name);
    })?;
    Ok((name, path))
}

pub(crate) fn clear_control(control_key: &str) -> Result<PathBuf, String> {
    let meta = CONTROLS
        .iter()
        .find(|m| m.key == control_key)
        .ok_or_else(|| format!("unknown control: {control_key}"))?;
    mutate_and_save(|s| {
        for &alias in meta.aliases {
            s.entries.remove(alias);
        }
        s.entries.insert(meta.key.to_owned(), "none".to_owned());
        s.raw_text = upsert_ini_key(&s.raw_text, meta.key, meta.aliases, "none");
    })
}

fn default_controls_ini_text() -> String {
    let mut lines = vec![
        "# Mouse & Keyboard controls for larp (editable live via F10 -> Controls)".to_owned(),
        "enabled = 1".to_owned(),
        "sensitivity = 1.00".to_owned(),
        "invert_y = 0".to_owned(),
        "wheel_invert = 0".to_owned(),
        "vehicle_auto_center = 1".to_owned(),
    ];
    for m in CONTROLS {
        lines.push(format!("{} = {}", m.key, m.default_text));
    }
    let mut text = lines.join("\n");
    text.push('\n');
    text
}

pub(crate) fn reset_defaults() -> Result<PathBuf, String> {
    mutate_and_save(|s| {
        let mut text = default_controls_ini_text();
        if s.keyboard_driving {
            text = upsert_ini_key(&text, "keyboard_driving", &[], "1");
        }
        s.raw_text = text;
        s.entries = parse_ini_text(&s.raw_text);
        s.scene_rules.clear();
        s.sens = 1.0;
        s.invert_y = false;
        s.wheel_invert = false;
        s.vehicle_auto_center = AutoCenterMode::On;
        s.enabled = controls_mode() != ControlsMode::Pad;
    })
}

pub(crate) fn reset_standard_fps() -> Result<PathBuf, String> {
    mutate_and_save(|s| {
        let mut text = default_controls_ini_text();
        if s.keyboard_driving {
            text = upsert_ini_key(&text, "keyboard_driving", &[], "1");
        }
        text = upsert_ini_key(&text, "crouch", &["ls"], "Shift");
        text = upsert_ini_key(&text, "sprint", &["a"], "Ctrl");
        s.raw_text = text;
        s.entries = parse_ini_text(&s.raw_text);
        s.scene_rules.clear();
        s.sens = 1.0;
        s.invert_y = false;
        s.wheel_invert = false;
        s.vehicle_auto_center = AutoCenterMode::On;
        s.enabled = controls_mode() != ControlsMode::Pad;
    })
}

#[cfg(test)]
fn build_bindings(custom: &HashMap<String, String>) -> Bindings {
    build_bindings_with_scenes(custom, HashMap::new())
}

#[cfg(test)]
fn build_bindings_from_text(text: &str) -> Bindings {
    let (custom, scenes) = parse_ini_with_scenes(text);
    build_bindings_with_scenes(&custom, scenes)
}

fn build_bindings_with_scenes(
    custom: &HashMap<String, String>,
    scene_rules: HashMap<Scene, Vec<SceneRule>>,
) -> Bindings {
    let parse_list = |names: &[&str]| -> Vec<u8> {
        for &name in names {
            if let Some(raw) = custom.get(name) {
                let parsed: Vec<u8> = raw
                    .split(',')
                    .filter_map(|part| parse_vk(part.trim()))
                    .collect();
                if !parsed.is_empty() {
                    return parsed;
                }
            }
        }
        Vec::new()
    };

    let key_for = |names: &[&str], default: u8| -> Vec<u8> {
        for &name in names {
            if let Some(raw) = custom.get(name) {
                let trimmed = raw.trim();
                if trimmed.eq_ignore_ascii_case("none")
                    || trimmed.eq_ignore_ascii_case("unbound")
                {
                    return Vec::new();
                }
                let parsed: Vec<u8> = trimmed
                    .split(',')
                    .filter_map(|part| parse_vk(part.trim()))
                    .collect();
                if !parsed.is_empty() {
                    return parsed;
                }
            }
        }
        vec![default]
    };

    let mut buttons: Vec<(u8, u32)> = Vec::new();
    let push_bind = |buttons: &mut Vec<(u8, u32)>, names: &[&str], default: u8, bit: u32| {
        for vk in key_for(names, default) {
            buttons.push((vk, bit));
        }
    };

    push_bind(&mut buttons, &["menu", "start"], 0x1B, MENU);
    push_bind(&mut buttons, &["pause"], b'P', MENU);
    push_bind(&mut buttons, &["view", "back", "select"], b'V', VIEW);
    push_bind(&mut buttons, &["map"], b'M', MENU);
    push_bind(&mut buttons, &["a", "sprint"], 0x10, A);
    push_bind(&mut buttons, &["confirm"], 0x0D, A);
    push_bind(&mut buttons, &["x", "jump", "melee"], 0x20, X);
    push_bind(&mut buttons, &["b", "reload"], b'R', B);
    push_bind(&mut buttons, &["cancel"], 0x08, B);
    push_bind(&mut buttons, &["y", "enter_vehicle"], b'F', Y);
    push_bind(&mut buttons, &["interact"], b'E', RIGHT);
    push_bind(&mut buttons, &["lb", "weapon_wheel"], 0x09, LEFT_SHOULDER);
    push_bind(&mut buttons, &["rb", "cover"], b'Q', RIGHT_SHOULDER);
    push_bind(&mut buttons, &["ls", "crouch"], 0x11, LEFT_STICK);
    push_bind(&mut buttons, &["rs", "look_behind"], b'C', RIGHT_STICK);
    push_bind(&mut buttons, &["dpadup", "dpad_up"], 0x26, UP);
    push_bind(&mut buttons, &["dpaddown", "dpad_down"], 0x28, DOWN);
    push_bind(&mut buttons, &["dpadleft", "dpad_left"], 0x25, LEFT);
    push_bind(&mut buttons, &["dpadright", "dpad_right"], 0x27, RIGHT);
    buttons.push((b'1', UP));
    buttons.push((b'2', DOWN));
    buttons.push((b'3', LEFT));
    buttons.push((b'4', RIGHT));

    let single_key = |names: &[&str], default: u8| -> u8 {
        key_for(names, default).into_iter().next().unwrap_or(0)
    };

    let build_trigger_keys = |names: &[&str], default_kb: u8, default_mouse: u8| -> Vec<u8> {
        let mut list = key_for(names, default_kb);
        if !list.iter().copied().any(is_mouse_vk) {
            list.insert(0, default_mouse);
        }
        list
    };
    let left_trigger_keys = build_trigger_keys(&["lt", "aim_key"], b'Z', 0x02);
    let right_trigger_keys = build_trigger_keys(&["rt", "shoot_key"], b'X', 0x01);

    let mut chords: Vec<ChordBinding> = Vec::new();
    let mut custom_chord_entries: Vec<(&String, &String)> = custom
        .iter()
        .filter(|(k, _)| k.contains('+'))
        .collect();
    custom_chord_entries.sort_by(|a, b| a.0.cmp(b.0));
    for (target, raw_keys) in custom_chord_entries {
        if raw_keys.trim().eq_ignore_ascii_case("none")
            || raw_keys.trim().eq_ignore_ascii_case("unbound")
        {
            continue;
        }
        if let Some((c_buttons, lt, rt)) = parse_chord_target(target) {
            let keys: Vec<u8> = raw_keys
                .split(',')
                .filter_map(|p| parse_vk(p.trim()))
                .collect();
            if !keys.is_empty() {
                let aim_lead_ms = if lt && c_buttons != 0 { 220 } else { 0 };
                let action_min_ms = if lt && (c_buttons & RIGHT_SHOULDER) != 0 {
                    650
                } else if lt && c_buttons != 0 {
                    150
                } else {
                    0
                };
                chords.push(ChordBinding {
                    keys,
                    buttons: c_buttons,
                    lt,
                    rt,
                    aim_lead_ms,
                    action_min_ms,
                });
            }
        }
    }

    let driver_duck_mode = match custom
        .get("driverduckmode")
        .or_else(|| custom.get("driver_duck_mode"))
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("hold") => DuckMode::Hold,
        _ => DuckMode::Toggle,
    };

    let flight_pitch_down = parse_list(&["flightpitchdown", "flight_pitch_down"]);
    let flight_pitch_up = parse_list(&["flightpitchup", "flight_pitch_up"]);
    let flight_yaw_left = parse_list(&["flightyawleft", "flight_yaw_left"]);
    let flight_yaw_right = parse_list(&["flightyawright", "flight_yaw_right"]);
    let flight_roll_left = parse_list(&["flightrollleft", "flight_roll_left"]);
    let flight_roll_right = parse_list(&["flightrollright", "flight_roll_right"]);
    let flight_throttle_up = parse_list(&["flightthrottleup", "flight_throttle_up"]);
    let flight_throttle_down = parse_list(&["flightthrottledown", "flight_throttle_down"]);
    let flight_fire = parse_list(&["flightfire", "flight_fire"]);
    let flight_gear = parse_list(&["flightgear", "flight_gear"]);
    let has_flight_overrides = [
        &flight_pitch_down,
        &flight_pitch_up,
        &flight_yaw_left,
        &flight_yaw_right,
        &flight_roll_left,
        &flight_roll_right,
        &flight_throttle_up,
        &flight_throttle_down,
        &flight_fire,
        &flight_gear,
    ]
    .iter()
    .any(|v| !v.is_empty());

    let driver_horn = parse_list(&["driverhorn", "driver_horn"]);
    let driver_headlights = parse_list(&["driverheadlights", "driver_headlights"]);
    let driver_duck = parse_list(&["driverduck", "driver_duck"]);
    let has_driver_overrides = !driver_horn.is_empty()
        || !driver_headlights.is_empty()
        || !driver_duck.is_empty()
        || scene_rules.values().any(|rules| {
            rules.iter().any(|r| {
                matches!(
                    r.target,
                    TargetControl::DriverHorn
                        | TargetControl::DriverHeadlights
                        | TargetControl::DriverDuck
                )
            })
        });

    Bindings {
        has_driver_overrides,
        buttons,
        focus_vks: key_for(&["focus"], 0x14),
        left_trigger_vk: single_key(&["lt", "aim_key"], b'Z'),
        right_trigger_vk: single_key(&["rt", "shoot_key"], b'X'),
        left_trigger_keys,
        right_trigger_keys,
        move_up: single_key(&["moveup", "move_up"], b'W'),
        move_down: single_key(&["movedown", "move_down"], b'S'),
        move_left: single_key(&["moveleft", "move_left"], b'A'),
        move_right: single_key(&["moveright", "move_right"], b'D'),
        handbrake_vk: single_key(&["handbrake"], 0x20),
        right_stick_mouse_vk: single_key(&["rightstickmouse", "right_stick_mouse"], 0x12),
        look_up: single_key(&["lookup", "look_up"], b'I'),
        look_down: single_key(&["lookdown", "look_down"], b'K'),
        look_left: single_key(&["lookleft", "look_left"], b'J'),
        look_right: single_key(&["lookright", "look_right"], b'L'),
        chords,
        driver_horn,
        driver_headlights,
        driver_duck,
        driver_duck_mode,
        flight_pitch_down,
        flight_pitch_up,
        flight_yaw_left,
        flight_yaw_right,
        flight_roll_left,
        flight_roll_right,
        flight_throttle_up,
        flight_throttle_down,
        flight_fire,
        flight_gear,
        has_flight_overrides,
        scene_rules,
    }
}

/// The keys mouse & keyboard binds to each gamepad control (`controls.ini`,
/// or the defaults), first choice first: what the key-cap prompts show
/// (`larp_game::prompts::use_bound_keys`). The right stick's directions are
/// the mouse and are left out, so their prompts keep the stick's picture.
pub fn bound_keys() -> Vec<(larp_core::pad::PadControl, Vec<u8>)> {
    let cfg = load_config();
    bound_keys_of(&cfg)
}

/// Runtime control context shared between KB+M input routing and live button icon resolution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ControlContext {
    scene: Scene,
    seat: crate::vehicle::Seat,
    vehicle_kind: crate::vehicle::VehicleKind,
    driving: bool,
    cinematic: bool,
    wheel_open: bool,
    in_car_quick_select: bool,
    lean_enabled: bool,
    in_menu_or_map: bool,
    map_active: bool,
    phone_active: bool,
    aircraft_flight: bool,
    handbrake_active: bool,
}

impl ControlContext {
    fn to_u64(self) -> u64 {
        let seat_bits: u64 = match self.seat {
            crate::vehicle::Seat::None => 0,
            crate::vehicle::Seat::Driver => 1,
            crate::vehicle::Seat::AircraftPilot => 2,
            crate::vehicle::Seat::Passenger => 3,
        };
        let kind_bits: u64 = match self.vehicle_kind {
            crate::vehicle::VehicleKind::None => 0,
            crate::vehicle::VehicleKind::CarOrLand => 1,
            crate::vehicle::VehicleKind::Motorcycle => 2,
            crate::vehicle::VehicleKind::Bicycle => 3,
            crate::vehicle::VehicleKind::Boat => 4,
            crate::vehicle::VehicleKind::Aircraft => 5,
        };
        (self.scene as u64 & 0xF)
            | ((seat_bits & 0x3) << 4)
            | ((kind_bits & 0x7) << 6)
            | (u64::from(self.driving) << 9)
            | (u64::from(self.cinematic) << 10)
            | (u64::from(self.wheel_open) << 11)
            | (u64::from(self.in_car_quick_select) << 12)
            | (u64::from(self.lean_enabled) << 13)
            | (u64::from(self.in_menu_or_map) << 14)
            | (u64::from(self.map_active) << 15)
            | (u64::from(self.phone_active) << 16)
            | (u64::from(self.aircraft_flight) << 17)
            | (u64::from(self.handbrake_active) << 18)
            | (1u64 << 24)
    }

    fn from_u64(bits: u64, cfg: &Bindings) -> Self {
        if (bits & (1u64 << 24)) == 0 {
            return Self::for_scene(Scene::OnFoot, cfg);
        }
        let scene = Scene::from_u8((bits & 0xF) as u8);
        let seat = match (bits >> 4) & 0x3 {
            1 => crate::vehicle::Seat::Driver,
            2 => crate::vehicle::Seat::AircraftPilot,
            3 => crate::vehicle::Seat::Passenger,
            _ => crate::vehicle::Seat::None,
        };
        let vehicle_kind = match (bits >> 6) & 0x7 {
            1 => crate::vehicle::VehicleKind::CarOrLand,
            2 => crate::vehicle::VehicleKind::Motorcycle,
            3 => crate::vehicle::VehicleKind::Bicycle,
            4 => crate::vehicle::VehicleKind::Boat,
            5 => crate::vehicle::VehicleKind::Aircraft,
            _ => crate::vehicle::VehicleKind::None,
        };
        let bit = |n: u32| ((bits >> n) & 1) != 0;
        Self {
            scene,
            seat,
            vehicle_kind,
            driving: bit(9),
            cinematic: bit(10),
            wheel_open: bit(11),
            in_car_quick_select: bit(12),
            lean_enabled: bit(13),
            in_menu_or_map: bit(14),
            map_active: bit(15),
            phone_active: bit(16),
            aircraft_flight: bit(17),
            handbrake_active: bit(18),
        }
    }

    fn for_scene(scene: Scene, cfg: &Bindings) -> Self {
        use crate::vehicle::{Seat, VehicleKind};
        let (seat, kind, kd, cin, wheel, phone, menu, map, base_lt, tab_wheel) = match scene {
            Scene::OnFoot => (Seat::None, VehicleKind::None, true, false, false, false, false, false, false, false),
            Scene::Aiming => (Seat::None, VehicleKind::None, true, false, false, false, false, false, true, false),
            Scene::Car => (Seat::Driver, VehicleKind::CarOrLand, true, false, false, false, false, false, false, false),
            Scene::Motorcycle => (Seat::Driver, VehicleKind::Motorcycle, true, false, false, false, false, false, false, false),
            Scene::Bicycle => (Seat::Driver, VehicleKind::Bicycle, true, false, false, false, false, false, false, false),
            Scene::Boat => (Seat::Driver, VehicleKind::Boat, true, false, false, false, false, false, false, false),
            Scene::Aircraft => (Seat::AircraftPilot, VehicleKind::Aircraft, true, false, false, false, false, false, false, false),
            Scene::Menu => (Seat::None, VehicleKind::None, true, false, false, false, true, false, false, false),
            Scene::Map => (Seat::None, VehicleKind::None, true, false, false, false, true, true, false, false),
            Scene::Phone => (Seat::None, VehicleKind::None, true, false, false, true, false, false, false, false),
            Scene::CarQuickSelect => (Seat::Driver, VehicleKind::CarOrLand, true, false, true, false, false, false, false, false),
            Scene::Passenger => (Seat::Passenger, VehicleKind::CarOrLand, true, false, false, false, false, false, false, false),
        };
        build_control_context(cfg, seat, kind, kd, cin, wheel, phone, menu, map, base_lt, tab_wheel)
    }
}

#[allow(clippy::too_many_arguments)]
fn build_control_context(
    cfg: &Bindings,
    seat: crate::vehicle::Seat,
    vehicle_kind: crate::vehicle::VehicleKind,
    keyboard_driving_on: bool,
    cinematic_active: bool,
    wheel_open: bool,
    phone_active: bool,
    in_menu_or_map: bool,
    map_active: bool,
    base_lt: bool,
    tab_opened_wheel: bool,
) -> ControlContext {
    let aircraft_flight =
        seat == crate::vehicle::Seat::AircraftPilot && !in_menu_or_map && cfg.has_flight_overrides;
    let driving =
        !aircraft_flight && !in_menu_or_map && keyboard_driving_on && seat == crate::vehicle::Seat::Driver;
    let in_car_quick_select = !aircraft_flight
        && seat == crate::vehicle::Seat::Driver
        && wheel_open
        && !in_menu_or_map
        && !tab_opened_wheel;
    let lean_enabled = driving;
    let cinematic = driving && cinematic_active;
    let handbrake_active = driving
        && !cinematic
        && !in_menu_or_map
        && cfg.handbrake_vk != 0;
    let scene = if map_active {
        Scene::Map
    } else if in_menu_or_map {
        Scene::Menu
    } else if in_car_quick_select {
        Scene::CarQuickSelect
    } else if phone_active {
        Scene::Phone
    } else if seat == crate::vehicle::Seat::AircraftPilot {
        Scene::Aircraft
    } else if seat == crate::vehicle::Seat::Passenger {
        Scene::Passenger
    } else if seat == crate::vehicle::Seat::Driver {
        match vehicle_kind {
            crate::vehicle::VehicleKind::Bicycle => Scene::Bicycle,
            crate::vehicle::VehicleKind::Motorcycle => Scene::Motorcycle,
            crate::vehicle::VehicleKind::Boat => Scene::Boat,
            crate::vehicle::VehicleKind::Aircraft => Scene::Aircraft,
            _ => Scene::Car,
        }
    } else if base_lt {
        Scene::Aiming
    } else {
        Scene::OnFoot
    };
    ControlContext {
        scene,
        seat,
        vehicle_kind,
        driving,
        cinematic,
        wheel_open,
        in_car_quick_select,
        lean_enabled,
        in_menu_or_map,
        map_active,
        phone_active,
        aircraft_flight,
        handbrake_active,
    }
}

fn push_unique_vk(out: &mut Vec<u8>, vk: u8) {
    if vk != 0 && !out.contains(&vk) {
        out.push(vk);
    }
}

fn shift_key_vk(vk: u8) -> bool {
    matches!(vk, 0x10 | 0xA0 | 0xA1)
}

fn lean_key_vk(vk: u8) -> bool {
    matches!(vk, 0x10 | 0x11 | 0xA0..=0xA3)
}

fn effective_driver_headlights_vks(ctx: ControlContext, cfg: &Bindings) -> Vec<u8> {
    let mut out = Vec::new();
    if let Some(rule) = scene_rule(cfg, ctx.scene, TargetControl::DriverHeadlights) {
        for &(vk, _) in &rule.bindings {
            push_unique_vk(&mut out, vk);
        }
        return out;
    }
    let uses_lean = ctx.lean_enabled && cfg.driver_headlights.iter().copied().any(lean_key_vk);
    if !uses_lean && ctx.vehicle_kind != crate::vehicle::VehicleKind::Bicycle {
        for &vk in &cfg.driver_headlights {
            push_unique_vk(&mut out, vk);
        }
    }
    out
}

fn effective_driver_duck_vks(ctx: ControlContext, cfg: &Bindings) -> Vec<u8> {
    let mut out = Vec::new();
    if let Some(rule) = scene_rule(cfg, ctx.scene, TargetControl::DriverDuck) {
        for &(vk, _) in &rule.bindings {
            push_unique_vk(&mut out, vk);
        }
        return out;
    }
    if ctx.vehicle_kind != crate::vehicle::VehicleKind::Bicycle {
        for &vk in &cfg.driver_duck {
            push_unique_vk(&mut out, vk);
        }
    }
    out
}

fn effective_driver_horn_vks(ctx: ControlContext, cfg: &Bindings) -> Vec<u8> {
    let mut out = Vec::new();
    if let Some(rule) = scene_rule(cfg, ctx.scene, TargetControl::DriverHorn) {
        for &(vk, _) in &rule.bindings {
            push_unique_vk(&mut out, vk);
        }
        return out;
    }
    for &vk in &cfg.driver_horn {
        push_unique_vk(&mut out, vk);
    }
    out
}

/// Single source of truth for which PC virtual key(s) drive `target` in `ctx`
/// and (at index 0) which keycap icon should be displayed on screen.
fn resolve_effective_vks(ctx: ControlContext, cfg: &Bindings, target: TargetControl) -> Vec<u8> {
    // 1. Explicit [scene.<ctx.scene>] override.
    if let Some(rule) = scene_rule(cfg, ctx.scene, target) {
        let mut out = Vec::with_capacity(rule.bindings.len());
        for &(vk, _) in &rule.bindings {
            push_unique_vk(&mut out, vk);
        }
        return out;
    }

    let push_base_btn = |out: &mut Vec<u8>, bit: u32, pred: &dyn Fn(u8) -> bool| {
        for &(vk, b) in &cfg.buttons {
            if b == bit && pred(vk) {
                push_unique_vk(out, vk);
            }
        }
    };
    let mouse_claimed = |vk: u8| {
        cfg.buttons.iter().any(|&(k, _)| k == vk)
            || cfg.focus_vks.contains(&vk)
            || (ctx.handbrake_active && cfg.handbrake_vk == vk)
            || cfg.left_trigger_vk == vk
            || cfg.right_trigger_vk == vk
            || cfg.left_trigger_keys.contains(&vk)
            || cfg.right_trigger_keys.contains(&vk)
    };
    let push_unclaimed_mouse = |out: &mut Vec<u8>, target: TargetControl| {
        match target {
            TargetControl::RS if !mouse_claimed(0x04) => push_unique_vk(out, 0x04),
            TargetControl::LB if !mouse_claimed(0x05) => push_unique_vk(out, 0x05),
            TargetControl::RB if !mouse_claimed(0x06) => push_unique_vk(out, 0x06),
            _ => {}
        }
    };
    let base_trigger_vks = |is_lt: bool| -> Vec<u8> {
        let mut out = Vec::new();
        let (mouse_default, list) = if is_lt {
            (0x02, &cfg.left_trigger_keys)
        } else {
            (0x01, &cfg.right_trigger_keys)
        };
        if !list.iter().copied().any(is_mouse_vk) {
            push_unique_vk(&mut out, mouse_default);
        }
        for &vk in list {
            push_unique_vk(&mut out, vk);
        }
        out
    };
    let non_mouse_trigger_vks = |is_lt: bool| -> Vec<u8> {
        let mut out = Vec::new();
        let list = if is_lt { &cfg.left_trigger_keys } else { &cfg.right_trigger_keys };
        for &vk in list {
            if !matches!(vk, 0x01 | 0x02) {
                push_unique_vk(&mut out, vk);
            }
        }
        out
    };

    let mut out = Vec::new();

    // 2. AircraftPilot flight overrides.
    if ctx.aircraft_flight {
        match target {
            TargetControl::X => {
                for &vk in &cfg.flight_yaw_left {
                    push_unique_vk(&mut out, vk);
                }
            }
            TargetControl::B => {
                for &vk in &cfg.flight_yaw_right {
                    push_unique_vk(&mut out, vk);
                }
                push_base_btn(&mut out, B, &|vk| vk == 0x08);
            }
            TargetControl::RB => {
                for &vk in &cfg.flight_fire {
                    if !(ctx.wheel_open && vk == 0x01) {
                        push_unique_vk(&mut out, vk);
                    }
                }
            }
            TargetControl::LS => {
                for &vk in &cfg.flight_gear {
                    push_unique_vk(&mut out, vk);
                }
            }
            TargetControl::RT => {
                for &vk in &cfg.flight_throttle_up {
                    push_unique_vk(&mut out, vk);
                }
            }
            TargetControl::LT => {
                for &vk in &cfg.flight_throttle_down {
                    push_unique_vk(&mut out, vk);
                }
            }
            TargetControl::LeftStickUp => {
                for &vk in &cfg.flight_pitch_down {
                    push_unique_vk(&mut out, vk);
                }
            }
            TargetControl::LeftStickDown => {
                for &vk in &cfg.flight_pitch_up {
                    push_unique_vk(&mut out, vk);
                }
            }
            TargetControl::LeftStickLeft => {
                for &vk in &cfg.flight_roll_left {
                    push_unique_vk(&mut out, vk);
                }
            }
            TargetControl::LeftStickRight => {
                for &vk in &cfg.flight_roll_right {
                    push_unique_vk(&mut out, vk);
                }
            }
            TargetControl::A => {
                push_base_btn(&mut out, A, &|vk| vk == 0x0D);
            }
            TargetControl::Y
            | TargetControl::LB
            | TargetControl::Menu
            | TargetControl::View
            | TargetControl::DpadUp
            | TargetControl::DpadDown
            | TargetControl::DpadLeft
            | TargetControl::DpadRight
            | TargetControl::RS => {
                if let Some(bit) = target_to_button_bit(target) {
                    push_base_btn(&mut out, bit, &|_| true);
                }
            }
            TargetControl::RightStickUp => push_unique_vk(&mut out, cfg.look_up),
            TargetControl::RightStickDown => push_unique_vk(&mut out, cfg.look_down),
            TargetControl::RightStickLeft => push_unique_vk(&mut out, cfg.look_left),
            TargetControl::RightStickRight => push_unique_vk(&mut out, cfg.look_right),
            TargetControl::DriverHorn
            | TargetControl::DriverHeadlights
            | TargetControl::DriverDuck => {}
        }
        return out;
    }

    // 3. Driving (Car, Motorcycle, Boat, non-flight Aircraft, Bicycle).
    if ctx.driving {
        let allow_driving_vk = |vk: u8| -> bool {
            !(ctx.lean_enabled && lean_key_vk(vk))
                && !(ctx.handbrake_active && vk == cfg.handbrake_vk)
        };
        match target {
            TargetControl::A => {
                if ctx.handbrake_active {
                    push_unique_vk(&mut out, cfg.handbrake_vk);
                }
                push_base_btn(&mut out, A, &allow_driving_vk);
                return out;
            }
            TargetControl::B => {
                let headlights = effective_driver_headlights_vks(ctx, cfg);
                let duck = effective_driver_duck_vks(ctx, cfg);
                if !headlights.is_empty() || !duck.is_empty() {
                    for vk in headlights {
                        push_unique_vk(&mut out, vk);
                    }
                    for vk in duck {
                        push_unique_vk(&mut out, vk);
                    }
                    push_base_btn(&mut out, B, &|vk| {
                        allow_driving_vk(vk)
                            && !cfg.driver_duck.contains(&vk)
                            && !cfg.driver_headlights.contains(&vk)
                    });
                } else {
                    push_base_btn(&mut out, B, &allow_driving_vk);
                }
                return out;
            }
            TargetControl::LS => {
                let horn = effective_driver_horn_vks(ctx, cfg);
                if !horn.is_empty() {
                    for vk in horn {
                        push_unique_vk(&mut out, vk);
                    }
                    push_base_btn(&mut out, LEFT_STICK, &|vk| {
                        !shift_key_vk(vk) && allow_driving_vk(vk)
                    });
                } else {
                    push_base_btn(&mut out, LEFT_STICK, &allow_driving_vk);
                }
                return out;
            }
            TargetControl::RT => {
                if ctx.cinematic {
                    for vk in base_trigger_vks(false) {
                        push_unique_vk(&mut out, vk);
                    }
                    push_unique_vk(&mut out, cfg.move_up);
                } else {
                    push_unique_vk(&mut out, cfg.move_up);
                    for vk in non_mouse_trigger_vks(false) {
                        push_unique_vk(&mut out, vk);
                    }
                }
                return out;
            }
            TargetControl::LT => {
                if ctx.cinematic {
                    for vk in base_trigger_vks(true) {
                        push_unique_vk(&mut out, vk);
                    }
                    push_unique_vk(&mut out, cfg.move_down);
                } else {
                    push_unique_vk(&mut out, cfg.move_down);
                    for vk in non_mouse_trigger_vks(true) {
                        push_unique_vk(&mut out, vk);
                    }
                }
                return out;
            }
            TargetControl::RB => {
                if !ctx.cinematic && !ctx.wheel_open {
                    push_unique_vk(&mut out, 0x01);
                }
                push_base_btn(&mut out, RIGHT_SHOULDER, &allow_driving_vk);
                push_unclaimed_mouse(&mut out, TargetControl::RB);
                return out;
            }
            TargetControl::LeftStickUp => {
                if ctx.lean_enabled {
                    push_unique_vk(&mut out, 0x10);
                }
                return out;
            }
            TargetControl::LeftStickDown => {
                if ctx.lean_enabled {
                    push_unique_vk(&mut out, 0x11);
                }
                return out;
            }
            TargetControl::DriverHorn => return effective_driver_horn_vks(ctx, cfg),
            TargetControl::DriverHeadlights => return effective_driver_headlights_vks(ctx, cfg),
            TargetControl::DriverDuck => return effective_driver_duck_vks(ctx, cfg),
            _ => {
                if let Some(bit) = target_to_button_bit(target) {
                    push_base_btn(&mut out, bit, &allow_driving_vk);
                    push_unclaimed_mouse(&mut out, target);
                    return out;
                }
            }
        }
    }

    // 4. Base config keys (OnFoot, Aiming, Passenger, Menu, Map, Phone, CarQuickSelect, non-driving Driver).
    match target {
        TargetControl::LT => base_trigger_vks(true),
        TargetControl::RT => base_trigger_vks(false),
        TargetControl::LeftStickUp => {
            push_unique_vk(&mut out, cfg.move_up);
            out
        }
        TargetControl::LeftStickDown => {
            push_unique_vk(&mut out, cfg.move_down);
            out
        }
        TargetControl::LeftStickLeft => {
            push_unique_vk(&mut out, cfg.move_left);
            out
        }
        TargetControl::LeftStickRight => {
            push_unique_vk(&mut out, cfg.move_right);
            out
        }
        TargetControl::RightStickUp => {
            push_unique_vk(&mut out, cfg.look_up);
            out
        }
        TargetControl::RightStickDown => {
            push_unique_vk(&mut out, cfg.look_down);
            out
        }
        TargetControl::RightStickLeft => {
            push_unique_vk(&mut out, cfg.look_left);
            out
        }
        TargetControl::RightStickRight => {
            push_unique_vk(&mut out, cfg.look_right);
            out
        }
        TargetControl::DriverHorn => effective_driver_horn_vks(ctx, cfg),
        TargetControl::DriverHeadlights => effective_driver_headlights_vks(ctx, cfg),
        TargetControl::DriverDuck => effective_driver_duck_vks(ctx, cfg),
        _ => {
            if let Some(bit) = target_to_button_bit(target) {
                push_base_btn(&mut out, bit, &|_| true);
                push_unclaimed_mouse(&mut out, target);
            }
            out
        }
    }
}

/// Resolves a game button icon ID (`4..=59`) to an injected PC keycap palette ID
/// (`100..=155`) for the currently active control context and hot-reloaded `controls.ini`.
pub fn resolve_live_icon(orig_icon_id: u32) -> Option<u32> {
    let cfg = load_config();
    let ctx = ControlContext::from_u64(LIVE_CTX.load(Ordering::Acquire), &cfg);
    resolve_live_icon_for_ctx(ctx, &cfg, orig_icon_id)
}

fn resolve_live_icon_for_ctx(ctx: ControlContext, cfg: &Bindings, orig_icon_id: u32) -> Option<u32> {
    use larp_game::prompts::{PALETTE_ICON_UP_DOWN, palette_icon_for_vk};
    if orig_icon_id == 27
        && (scene_rule(cfg, ctx.scene, TargetControl::RightStickUp).is_some()
            || scene_rule(cfg, ctx.scene, TargetControl::RightStickDown).is_some())
    {
        return Some(PALETTE_ICON_UP_DOWN);
    }
    let target = match orig_icon_id {
        4 => TargetControl::DpadUp,
        5 => TargetControl::DpadDown,
        6 => TargetControl::DpadLeft,
        7 => TargetControl::DpadRight,
        12 => TargetControl::LeftStickUp,
        13 => TargetControl::LeftStickDown,
        14 => TargetControl::LeftStickLeft,
        15 => TargetControl::LeftStickRight,
        16 => TargetControl::LS,
        25 => TargetControl::RS,
        30 => TargetControl::A,
        31 => TargetControl::B,
        32 => TargetControl::X,
        33 => TargetControl::Y,
        34 => TargetControl::LB,
        35 => TargetControl::LT,
        36 => TargetControl::RB,
        37 => TargetControl::RT,
        38 => TargetControl::Menu,
        39 => TargetControl::View,
        _ => return None,
    };
    let vk = resolve_effective_vks(ctx, cfg, target).into_iter().next()?;
    palette_icon_for_vk(vk)
}

#[cfg(test)]
fn resolve_live_icon_for(scene: Scene, cfg: &Bindings, orig_icon_id: u32) -> Option<u32> {
    resolve_live_icon_for_ctx(ControlContext::for_scene(scene, cfg), cfg, orig_icon_id)
}

fn bound_keys_of(cfg: &Bindings) -> Vec<(larp_core::pad::PadControl, Vec<u8>)> {
    use larp_core::pad::PadControl as C;
    // Virtual keys of the mouse buttons, as `prompts::key_label` names them.
    const VK_LBUTTON: u8 = 0x01;
    const VK_RBUTTON: u8 = 0x02;
    const VK_MBUTTON: u8 = 0x04;
    const VK_XBUTTON1: u8 = 0x05;
    const VK_XBUTTON2: u8 = 0x06;

    // In the order `load_config` binds them, which puts a control's named
    // action (sprint, enter_vehicle, interact, ...) before its extra keys.
    let keys = |bit: u32| -> Vec<u8> {
        let mut found: Vec<u8> = Vec::new();
        for &(vk, bound) in &cfg.buttons {
            if bound == bit && !found.contains(&vk) {
                found.push(vk);
            }
        }
        found
    };
    let then = |mut first: Vec<u8>, more: &[u8]| -> Vec<u8> {
        for &vk in more {
            if vk != 0 && !first.contains(&vk) {
                first.push(vk);
            }
        }
        first
    };
    let one = |vk: u8| if vk != 0 { vec![vk] } else { Vec::new() };
    let mouse_claimed = |vk: u8| {
        cfg.buttons.iter().any(|&(k, _)| k == vk)
            || cfg.focus_vks.contains(&vk)
            || cfg.left_trigger_vk == vk
            || cfg.right_trigger_vk == vk
    };
    let then_mouse = |first: Vec<u8>, vk: u8| -> Vec<u8> {
        if mouse_claimed(vk) {
            first
        } else {
            then(first, &[vk])
        }
    };
    let lt_keys = if cfg.left_trigger_keys.iter().copied().any(is_mouse_vk) {
        cfg.left_trigger_keys.clone()
    } else {
        then(vec![VK_RBUTTON], &cfg.left_trigger_keys)
    };
    let rt_keys = if cfg.right_trigger_keys.iter().copied().any(is_mouse_vk) {
        cfg.right_trigger_keys.clone()
    } else {
        then(vec![VK_LBUTTON], &cfg.right_trigger_keys)
    };
    vec![
        (C::Menu, keys(MENU)),
        (C::View, keys(VIEW)),
        (C::A, keys(A)),
        (C::B, keys(B)),
        (C::X, keys(X)),
        (C::Y, keys(Y)),
        (C::Up, keys(UP)),
        (C::Down, keys(DOWN)),
        (C::Left, keys(LEFT)),
        (C::Right, keys(RIGHT)),
        (C::LeftShoulder, then_mouse(keys(LEFT_SHOULDER), VK_XBUTTON1)),
        (C::RightShoulder, then_mouse(keys(RIGHT_SHOULDER), VK_XBUTTON2)),
        (C::LeftStick, keys(LEFT_STICK)),
        (C::RightStick, then_mouse(keys(RIGHT_STICK), VK_MBUTTON)),
        (C::LeftTrigger, lt_keys),
        (C::RightTrigger, rt_keys),
        (C::LeftStickUp, one(cfg.move_up)),
        (C::LeftStickDown, one(cfg.move_down)),
        (C::LeftStickLeft, one(cfg.move_left)),
        (C::LeftStickRight, one(cfg.move_right)),
    ]
}

pub fn mouse_captured() -> bool {
    CAPTURED.load(Ordering::Relaxed)
}

pub(super) fn discard_motion() {
    RAW_DX.store(0, Ordering::Relaxed);
    RAW_DY.store(0, Ordering::Relaxed);
    *wheel_queue() = WheelQueue::default();
    chords_state().clear();
    crate::mousehook::clear_motion();
    let mut f = LOOK_FILTER.lock().unwrap_or_else(|e| e.into_inner());
    f.vx = 0.0;
    f.vy = 0.0;
    f.last = None;
    f.last_motion = None;
}

/// The look sensitivity (`controls.ini` `sensitivity`, `LARP_MOUSE_SENS`; 1.0 by default),
/// also the direct camera's multiplier (`mousehook`).
pub fn look_sensitivity() -> f32 {
    let _ = load_config();
    f32::from_bits(SENS_BITS.load(Ordering::Relaxed)).max(0.01)
}

/// Vehicle camera auto-center mode (`vehicle_auto_center`, `LARP_VEHICLE_AUTO_CENTER`).
pub fn vehicle_auto_center_mode() -> AutoCenterMode {
    let _ = load_config();
    AutoCenterMode::from_u8(VEHICLE_AUTO_CENTER_MODE.load(Ordering::Relaxed))
}

/// Whether the title's vehicle camera auto-center is enabled (`on` or `auto`).
pub fn vehicle_auto_center() -> bool {
    vehicle_auto_center_mode() != AutoCenterMode::Off
}

/// Whether keyboard driving is asked for (`keyboard_driving`,
/// `LARP_KEYBOARD_DRIVING`; off by default). `crate::vehicle::keyboard_driving`
/// says whether it is on.
pub fn keyboard_driving_wanted() -> bool {
    let _ = load_config();
    KEYBOARD_DRIVING.load(Ordering::Relaxed)
}

/// Whether the mouse's vertical look is inverted (`invert_y`).
pub fn look_invert_y() -> bool {
    let _ = load_config();
    INVERT_Y.load(Ordering::Relaxed)
}

#[cfg(windows)]
pub fn register_raw_mouse(hwnd: windows_sys::Win32::Foundation::HWND) {
    use windows_sys::Win32::UI::Input::{RAWINPUTDEVICE, RegisterRawInputDevices};
    if !mnk_enabled() || REGISTERED.swap(true, Ordering::Relaxed) {
        return;
    }
    let _ = load_config();
    let rid = RAWINPUTDEVICE {
        usUsagePage: 0x01, // HID_USAGE_PAGE_GENERIC
        usUsage: 0x02,     // HID_USAGE_GENERIC_MOUSE
        dwFlags: 0,
        hwndTarget: hwnd,
    };
    let ok = unsafe { RegisterRawInputDevices(&rid, 1, size_of::<RAWINPUTDEVICE>() as u32) };
    if ok == 0 {
        tracing::warn!("mouse: RegisterRawInputDevices failed");
    } else {
        tracing::info!("mouse: Raw Input registered for KB+M camera control");
    }
}

#[cfg(windows)]
pub fn set_capture(hwnd: windows_sys::Win32::Foundation::HWND, capture: bool) {
    use windows_sys::Win32::Foundation::RECT;
    use windows_sys::Win32::Graphics::Gdi::ClientToScreen;
    use windows_sys::Win32::UI::WindowsAndMessaging::{ClipCursor, GetClientRect, ShowCursor};
    let prev = CAPTURED.swap(capture, Ordering::Relaxed);
    if prev == capture {
        return;
    }
    unsafe {
        if capture {
            let mut rc = RECT::default();
            if GetClientRect(hwnd, &mut rc) != 0 {
                let mut tl = windows_sys::Win32::Foundation::POINT { x: rc.left, y: rc.top };
                let mut br = windows_sys::Win32::Foundation::POINT { x: rc.right, y: rc.bottom };
                ClientToScreen(hwnd, &mut tl);
                ClientToScreen(hwnd, &mut br);
                let clip = RECT { left: tl.x, top: tl.y, right: br.x, bottom: br.y };
                ClipCursor(&clip);
            }
            while ShowCursor(0) >= 0 {}
            tracing::debug!("mouse: captured for camera look");
        } else {
            ClipCursor(std::ptr::null());
            while ShowCursor(1) < 0 {}
            MOUSE_BUTTONS.store(0, Ordering::Relaxed);
            RIGHT_STICK_MOUSE_ACTIVE.store(false, Ordering::Relaxed);
            discard_motion();
            tracing::debug!("mouse: released");
        }
    }
}

#[cfg(windows)]
pub fn handle_window_message(
    hwnd: windows_sys::Win32::Foundation::HWND,
    message: u32,
    wparam: usize,
    lparam: isize,
) -> bool {
    use windows_sys::Win32::UI::Input::{
        GetRawInputData, HRAWINPUT, RAWINPUT, RAWINPUTHEADER, RID_INPUT, RIM_TYPEMOUSE,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;

    if !mnk_enabled() {
        if CAPTURED.load(Ordering::Relaxed) {
            set_capture(hwnd, false);
        }
        return false;
    }
    if !REGISTERED.load(Ordering::Relaxed) {
        register_raw_mouse(hwnd);
    }

    // Fast path for high-rate captured `WM_INPUT` packets: skip `mapmouse::is_map_active()`
    // when the 8 ms poll recently confirmed the map is closed.
    let hint_fresh = {
        let last = LAST_MAP_POLL_US.load(Ordering::Acquire);
        last != 0 && super::now().saturating_sub(last) <= MAP_HINT_MAX_AGE_US
    };
    let on_map = if message == wm::WM_INPUT
        && CAPTURED.load(Ordering::Relaxed)
        && !MAP_RELEASED.load(Ordering::Relaxed)
        && hint_fresh
        && !MAP_OPEN_HINT.load(Ordering::Relaxed)
    {
        false
    } else {
        crate::mapmouse::is_map_active()
    };
    if on_map {
        if CAPTURED.load(Ordering::Relaxed) {
            set_capture(hwnd, false);
            MAP_RELEASED.store(true, Ordering::Relaxed);
        }
        if matches!(
            message,
            wm::WM_MOUSEMOVE
                | wm::WM_LBUTTONDOWN
                | wm::WM_LBUTTONUP
                | wm::WM_RBUTTONDOWN
                | wm::WM_RBUTTONUP
                | wm::WM_MBUTTONDOWN
                | wm::WM_MBUTTONUP
                | wm::WM_XBUTTONDOWN
                | wm::WM_MOUSEWHEEL
        ) {
            crate::mapmouse::on_message(hwnd, message, wparam, lparam);
            return false;
        }
    } else if MAP_RELEASED.load(Ordering::Relaxed)
        && matches!(message, wm::WM_MOUSEMOVE | wm::WM_INPUT)
        && !crate::settings::is_open()
    {
        MAP_RELEASED.store(false, Ordering::Relaxed);
        set_capture(hwnd, true);
    }

    match message {
        wm::WM_KILLFOCUS => {
            MAP_RELEASED.store(false, Ordering::Relaxed);
            crate::mapmouse::on_focus_lost();
            set_capture(hwnd, false);
            false
        }
        wm::WM_ACTIVATE => {
            if (wparam & 0xFFFF) == 0 {
                MAP_RELEASED.store(false, Ordering::Relaxed);
                crate::mapmouse::on_focus_lost();
                set_capture(hwnd, false);
            }
            false
        }
        wm::WM_LBUTTONDOWN => {
            if crate::settings::is_open() || REBIND_CAPTURING.load(Ordering::Relaxed) {
                return false;
            }
            if !CAPTURED.load(Ordering::Relaxed) && super::maps_keys() {
                set_capture(hwnd, true);
                return true;
            }
            MOUSE_BUTTONS.fetch_or(MB_LEFT, Ordering::Relaxed);
            false
        }
        wm::WM_LBUTTONUP => {
            MOUSE_BUTTONS.fetch_and(!MB_LEFT, Ordering::Relaxed);
            false
        }
        wm::WM_RBUTTONDOWN => {
            MOUSE_BUTTONS.fetch_or(MB_RIGHT, Ordering::Relaxed);
            false
        }
        wm::WM_RBUTTONUP => {
            MOUSE_BUTTONS.fetch_and(!MB_RIGHT, Ordering::Relaxed);
            false
        }
        wm::WM_MBUTTONDOWN => {
            if REBIND_CAPTURING.load(Ordering::Relaxed) {
                REBIND_MOUSE_VK.store(0x04, Ordering::Relaxed);
                return true;
            }
            MOUSE_BUTTONS.fetch_or(MB_MIDDLE, Ordering::Relaxed);
            false
        }
        wm::WM_MBUTTONUP => {
            MOUSE_BUTTONS.fetch_and(!MB_MIDDLE, Ordering::Relaxed);
            false
        }
        wm::WM_XBUTTONDOWN => {
            let hi = (wparam >> 16) as u16;
            if REBIND_CAPTURING.load(Ordering::Relaxed) {
                if hi == 1 {
                    REBIND_MOUSE_VK.store(0x05, Ordering::Relaxed);
                    return true;
                } else if hi == 2 {
                    REBIND_MOUSE_VK.store(0x06, Ordering::Relaxed);
                    return true;
                }
            }
            if hi == 1 {
                MOUSE_BUTTONS.fetch_or(MB_X1, Ordering::Relaxed);
            } else if hi == 2 {
                MOUSE_BUTTONS.fetch_or(MB_X2, Ordering::Relaxed);
            }
            false
        }
        wm::WM_XBUTTONUP => {
            let hi = (wparam >> 16) as u16;
            if hi == 1 {
                MOUSE_BUTTONS.fetch_and(!MB_X1, Ordering::Relaxed);
            } else if hi == 2 {
                MOUSE_BUTTONS.fetch_and(!MB_X2, Ordering::Relaxed);
            }
            false
        }
        wm::WM_MOUSEWHEEL => {
            if CAPTURED.load(Ordering::Relaxed) && !crate::settings::is_open() {
                let delta = ((wparam >> 16) as u16) as i16;
                let signed = if WHEEL_INVERT.load(Ordering::Relaxed) {
                    -i32::from(delta)
                } else {
                    i32::from(delta)
                };
                wheel_queue().scroll(signed);
            }
            false
        }
        wm::WM_KEYDOWN => {
            // F10 releases mouse capture cleanly; F5 toggles force on-foot mode,
            // F6 toggles cursor capture, F8 cycles vehicle camera auto-center when hooked,
            // and '[' / ']' adjust look sensitivity live.
            let is_repeat = (lparam & (1 << 30)) != 0;
            if wparam == 0x79 /* VK_F10 */ {
                set_capture(hwnd, false);
            } else if !is_repeat
                && !crate::settings::is_open()
                && !REBIND_CAPTURING.load(Ordering::Relaxed)
            {
                if wparam == 0x74 /* VK_F5 */ {
                    let next = !FORCE_ON_FOOT_MODE.fetch_xor(true, Ordering::SeqCst);
                    tracing::info!(active = next, "mouse: force on-foot mode toggled (F5)");
                    return true;
                } else if wparam == 0x75 /* VK_F6 */ {
                    let next = !CAPTURED.load(Ordering::Relaxed);
                    set_capture(hwnd, next);
                    return true;
                } else if wparam == 0x77 /* VK_F8 */
                    && crate::vehicle::auto_center_hook_active()
                {
                    let next = crate::vehicle::cycle_auto_center();
                    let _ = set_vehicle_auto_center_mode(next);
                    return true;
                } else if CAPTURED.load(Ordering::Relaxed) {
                    if wparam == 0xDB /* '[' */ {
                        let next = adjust_sensitivity(1.0 / 1.15);
                        tracing::info!(sensitivity = next, "mouse sensitivity decreased");
                        return true;
                    } else if wparam == 0xDD /* ']' */ {
                        let next = adjust_sensitivity(1.15);
                        tracing::info!(sensitivity = next, "mouse sensitivity increased");
                        return true;
                    }
                }
            }
            false
        }
        wm::WM_INPUT => {
            if !CAPTURED.load(Ordering::Relaxed) {
                return false;
            }
            let mut raw = std::mem::MaybeUninit::<RAWINPUT>::zeroed();
            let mut size = size_of::<RAWINPUT>() as u32;
            let got = unsafe {
                GetRawInputData(
                    lparam as HRAWINPUT,
                    RID_INPUT,
                    raw.as_mut_ptr().cast(),
                    &mut size,
                    size_of::<RAWINPUTHEADER>() as u32,
                )
            };
            if got != u32::MAX {
                let raw = unsafe { raw.assume_init() };
                if raw.header.dwType == RIM_TYPEMOUSE as u32 {
                    let m = unsafe { raw.data.mouse };
                    if (m.usFlags & 1) == 0 {
                        // Relative motion
                        RAW_DX.fetch_add(m.lLastX, Ordering::Relaxed);
                        RAW_DY.fetch_add(m.lLastY, Ordering::Relaxed);
                        if m.lLastX != 0 || m.lLastY != 0 {
                            crate::vehicle::note_mouse_motion();
                        }
                        // The direct camera's share (LARP_MOUSE_CAMERA=direct; nothing otherwise).
                        if !RIGHT_STICK_MOUSE_ACTIVE.load(Ordering::Relaxed) {
                            crate::mousehook::add_motion(m.lLastX, m.lLastY);
                        }
                    }
                }
            }
            false
        }
        _ => false,
    }
}

struct LookFilter {
    vx: f32,
    vy: f32,
    last: Option<Instant>,
    last_motion: Option<Instant>,
}

static LOOK_FILTER: Mutex<LookFilter> = Mutex::new(LookFilter {
    vx: 0.0,
    vy: 0.0,
    last: None,
    last_motion: None,
});

/// Converts raw mouse counts into a responsive right-stick vector using a
/// velocity-filtered radial deadzone-clear curve (`0.24 + 0.76 * len.min(1.0)`).
/// Clearing the game's ~0.24 right-stick deadzone radially preserves exact aim
/// direction while keeping slow and fast mouse sweeps responsive (Issues #11, #30).
fn smooth_mouse_stick(dx: f32, dy: f32, sens: f32, invert_y: bool) -> (f32, f32) {
    let now = Instant::now();
    let (vx, vy) = {
        let mut f = LOOK_FILTER.lock().unwrap_or_else(|e| e.into_inner());
        let dt = f
            .last
            .replace(now)
            .map(|t| now.duration_since(t).as_secs_f32())
            .unwrap_or(0.004)
            .clamp(0.001, 0.05);
        if dx != 0.0 || dy != 0.0 {
            f.last_motion = Some(now);
        }
        if f.last_motion
            .is_none_or(|t| now.duration_since(t).as_millis() >= 40)
        {
            f.vx = 0.0;
            f.vy = 0.0;
            return (0.0, 0.0);
        }
        // Exponential smoothing (~20 ms time constant)
        let weight = 1.0 - (-dt / 0.020).exp();
        // Scale so `sensitivity = 1.0` maps ~800 counts/sec to full stick deflection
        // (responsive PC-like feel; scales linearly with `sensitivity` in controls.ini).
        let scale = sens * 0.00125 / dt;
        let y_sign = if invert_y { 1.0 } else { -1.0 };
        let target_x = dx * scale;
        let target_y = dy * y_sign * scale;
        f.vx += weight * (target_x - f.vx);
        f.vy += weight * (target_y - f.vy);
        (f.vx, f.vy)
    };

    let length = vx.hypot(vy);
    if length <= 0.001 {
        return (0.0, 0.0);
    }
    // Radial deadzone clear (0.24 floor, linear to 1.0) preserving exact angle.
    let gain = (0.24 + 0.76 * length.min(1.0)) / length;
    ((vx * gain).clamp(-1.0, 1.0), (vy * gain).clamp(-1.0, 1.0))
}

fn bound_vk_held(keys: &[KeyState], mb: u32, wheel_key: Option<u8>, vk: u8) -> bool {
    match vk {
        0x01 => mb & MB_LEFT != 0,
        0x02 => mb & MB_RIGHT != 0,
        0x04 => mb & MB_MIDDLE != 0,
        0x05 => mb & MB_X1 != 0,
        0x06 => mb & MB_X2 != 0,
        WHEEL_UP | WHEEL_DOWN => wheel_key == Some(vk),
        _ => key_held(keys, vk),
    }
}

/// Whether `vk` names a mouse button (Mouse1..Mouse5), not a keyboard key.
fn is_mouse_vk(vk: u8) -> bool {
    matches!(vk, 0x01 | 0x02 | 0x04 | 0x05 | 0x06)
}

/// `F5` temporarily overrides `keyboard_driving` back to on-foot bindings
/// (useful in scripted vehicle seats where the game expects normal prompts).
static FORCE_ON_FOOT_MODE: AtomicBool = AtomicBool::new(false);

fn normalize_unit_circle(x: f32, y: f32) -> (f32, f32) {
    let len = x.hypot(y);
    if len > 1.0 { (x / len, y / len) } else { (x, y) }
}

fn scene_rule<'a>(
    cfg: &'a Bindings,
    scene: Scene,
    target: TargetControl,
) -> Option<&'a SceneRule> {
    cfg.scene_rules
        .get(&scene)
        .and_then(|rules| rules.iter().find(|r| r.target == target))
}

fn target_to_button_bit(target: TargetControl) -> Option<u32> {
    Some(match target {
        TargetControl::A => A,
        TargetControl::B => B,
        TargetControl::X => X,
        TargetControl::Y => Y,
        TargetControl::LB => LEFT_SHOULDER,
        TargetControl::RB => RIGHT_SHOULDER,
        TargetControl::LS => LEFT_STICK,
        TargetControl::RS => RIGHT_STICK,
        TargetControl::Menu => MENU,
        TargetControl::View => VIEW,
        TargetControl::DpadUp => UP,
        TargetControl::DpadDown => DOWN,
        TargetControl::DpadLeft => LEFT,
        TargetControl::DpadRight => RIGHT,
        _ => return None,
    })
}

fn eval_buttons_for_ctx(
    ctx: ControlContext,
    cfg: &Bindings,
    keys: &[KeyState],
    mb: u32,
    wheel_key: Option<u8>,
    direct_active: bool,
) -> u32 {
    const BUTTON_TARGETS: [TargetControl; 14] = [
        TargetControl::A,
        TargetControl::B,
        TargetControl::X,
        TargetControl::Y,
        TargetControl::LB,
        TargetControl::RB,
        TargetControl::LS,
        TargetControl::RS,
        TargetControl::Menu,
        TargetControl::View,
        TargetControl::DpadUp,
        TargetControl::DpadDown,
        TargetControl::DpadLeft,
        TargetControl::DpadRight,
    ];
    let driver_headlights =
        if ctx.driving && !ctx.in_car_quick_select && cfg.has_driver_overrides {
            effective_driver_headlights_vks(ctx, cfg)
        } else {
            Vec::new()
        };
    let driver_duck = if ctx.driving && !ctx.in_car_quick_select && cfg.has_driver_overrides {
        effective_driver_duck_vks(ctx, cfg)
    } else {
        Vec::new()
    };
    let driver_horn = if ctx.driving && !ctx.in_car_quick_select && cfg.has_driver_overrides {
        effective_driver_horn_vks(ctx, cfg)
    } else {
        Vec::new()
    };

    let mut buttons = 0u32;
    for target in BUTTON_TARGETS {
        if scene_rule(cfg, ctx.scene, target).is_some() {
            continue;
        }
        let Some(bit) = target_to_button_bit(target) else {
            continue;
        };
        let vks = resolve_effective_vks(ctx, cfg, target);
        for vk in vks {
            if ctx.driving && !ctx.in_car_quick_select && cfg.has_driver_overrides {
                if target == TargetControl::B
                    && (driver_headlights.contains(&vk) || driver_duck.contains(&vk))
                {
                    continue;
                }
                if target == TargetControl::LS && driver_horn.contains(&vk) {
                    continue;
                }
            }
            if direct_active
                && vk == cfg.right_stick_mouse_vk
                && matches!(vk, 0x04 | 0x05 | 0x06)
                && !cfg.buttons.iter().any(|&(k, _)| k == vk)
            {
                continue;
            }
            if bound_vk_held(keys, mb, wheel_key, vk) {
                buttons |= bit;
                break;
            }
        }
    }

    if !ctx.aircraft_flight
        && cfg
            .focus_vks
            .iter()
            .copied()
            .any(|vk| bound_vk_held(keys, mb, wheel_key, vk))
    {
        buttons |= LEFT_STICK | RIGHT_STICK;
    }

    buttons
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn eval_buttons(
    cfg: &Bindings,
    active_scene: Scene,
    keys: &[KeyState],
    mb: u32,
    wheel_key: Option<u8>,
    driving: bool,
    bicycle_riding: bool,
    _on_foot: bool,
    lean_enabled: bool,
    cinematic: bool,
    in_menu_or_map: bool,
    in_car_quick_select: bool,
    direct_active: bool,
) -> u32 {
    let handbrake_active =
        driving && !cinematic && !in_menu_or_map && cfg.handbrake_vk != 0;
    let ctx = ControlContext {
        scene: active_scene,
        seat: if driving { crate::vehicle::Seat::Driver } else { crate::vehicle::Seat::None },
        vehicle_kind: if bicycle_riding {
            crate::vehicle::VehicleKind::Bicycle
        } else if driving && lean_enabled {
            crate::vehicle::VehicleKind::Motorcycle
        } else if driving {
            crate::vehicle::VehicleKind::CarOrLand
        } else {
            crate::vehicle::VehicleKind::None
        },
        driving,
        cinematic,
        wheel_open: in_car_quick_select,
        in_car_quick_select,
        lean_enabled,
        in_menu_or_map,
        map_active: active_scene == Scene::Map,
        phone_active: active_scene == Scene::Phone,
        aircraft_flight: false,
        handbrake_active,
    };
    eval_buttons_for_ctx(ctx, cfg, keys, mb, wheel_key, direct_active)
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn apply_driving_overrides(
    cfg: &Bindings,
    keys: &[KeyState],
    mb: u32,
    wheel_key: Option<u8>,
    lean_enabled: bool,
    radial_wheel_active: bool,
    cinematic: bool,
    buttons: &mut u32,
    left_trigger: &mut f32,
    right_trigger: &mut f32,
    left_y: &mut f32,
) {
    let any_on = |vks: &[u8]| -> bool {
        vks.iter().any(|&vk| bound_vk_held(keys, mb, wheel_key, vk))
    };
    let ctx = ControlContext {
        scene: if lean_enabled {
            Scene::Motorcycle
        } else {
            Scene::Car
        },
        seat: crate::vehicle::Seat::Driver,
        vehicle_kind: if lean_enabled {
            crate::vehicle::VehicleKind::Motorcycle
        } else {
            crate::vehicle::VehicleKind::CarOrLand
        },
        driving: true,
        cinematic,
        wheel_open: radial_wheel_active,
        in_car_quick_select: false,
        lean_enabled,
        in_menu_or_map: false,
        map_active: false,
        phone_active: false,
        aircraft_flight: false,
        handbrake_active: !cinematic && cfg.handbrake_vk != 0,
    };
    let lt = if any_on(&resolve_effective_vks(ctx, cfg, TargetControl::LT)) { 1.0 } else { 0.0 };
    let rt = if any_on(&resolve_effective_vks(ctx, cfg, TargetControl::RT)) { 1.0 } else { 0.0 };
    if cinematic {
        *left_trigger = (*left_trigger).max(lt);
        *right_trigger = (*right_trigger).max(rt);
    } else {
        *left_trigger = lt;
        *right_trigger = rt;
        if !radial_wheel_active && (mb & MB_LEFT) != 0 {
            *buttons |= RIGHT_SHOULDER;
        }
    }
    *left_y = if any_on(&resolve_effective_vks(ctx, cfg, TargetControl::LeftStickUp)) {
        1.0
    } else {
        0.0
    } - if any_on(&resolve_effective_vks(ctx, cfg, TargetControl::LeftStickDown)) {
        1.0
    } else {
        0.0
    };
}

#[allow(clippy::too_many_arguments)]
fn mnk_pad_from_with_ctx(
    cfg: &Bindings,
    keys: &[KeyState],
    mb: u32,
    wheel_key: Option<u8>,
    now_ms: u64,
    seat: crate::vehicle::Seat,
    vehicle_kind: crate::vehicle::VehicleKind,
    keyboard_driving_on: bool,
    cinematic_active: bool,
    wheel_open: bool,
    phone_active: bool,
    in_menu_or_map: bool,
    map_active: bool,
    _camera_live: bool,
    direct_active: bool,
    rs_mouse_held: bool,
    stick_r: (f32, f32),
    tracker: &mut ChordTracker,
) -> (PadState, ControlContext) {
    let on = |vk: u8| -> f32 {
        if bound_vk_held(keys, mb, wheel_key, vk) {
            1.0
        } else {
            0.0
        }
    };
    let any_on = |vks: &[u8]| -> bool {
        vks.iter()
            .any(|&vk| bound_vk_held(keys, mb, wheel_key, vk))
    };

    let lb_held = cfg
        .buttons
        .iter()
        .any(|&(vk, bit)| bit == LEFT_SHOULDER && bound_vk_held(keys, mb, wheel_key, vk));
    if seat != crate::vehicle::Seat::Driver || in_menu_or_map {
        tracker.tab_opened_wheel = false;
    } else if wheel_open && !tracker.prev_wheel_open {
        tracker.tab_opened_wheel = lb_held;
    } else if !wheel_open && !lb_held {
        tracker.tab_opened_wheel = false;
    }
    tracker.prev_wheel_open = wheel_open;

    let base_lt = !in_menu_or_map && any_on(&cfg.left_trigger_keys);
    let ctx = build_control_context(
        cfg,
        seat,
        vehicle_kind,
        keyboard_driving_on,
        cinematic_active,
        wheel_open,
        phone_active,
        in_menu_or_map,
        map_active,
        base_lt,
        tracker.tab_opened_wheel,
    );

    let eval_scene_rules = |tracker: &mut ChordTracker,
                            buttons: &mut u32,
                            left_trigger: &mut f32,
                            right_trigger: &mut f32,
                            left_x: &mut f32,
                            left_y: &mut f32,
                            rx: &mut f32,
                            ry: &mut f32| {
        let Some(rules) = cfg.scene_rules.get(&ctx.scene) else {
            return;
        };
        let mut ls_pos_x: Option<f32> = None;
        let mut ls_neg_x: Option<f32> = None;
        let mut ls_pos_y: Option<f32> = None;
        let mut ls_neg_y: Option<f32> = None;
        let mut rs_pos_x: Option<f32> = None;
        let mut rs_neg_x: Option<f32> = None;
        let mut rs_pos_y: Option<f32> = None;
        let mut rs_neg_y: Option<f32> = None;
        for rule in rules {
            let active = rule.bindings.iter().any(|&(vk, mode)| {
                let held = bound_vk_held(keys, mb, wheel_key, vk);
                tracker.gesture.eval(
                    GestureKey {
                        scene: ctx.scene,
                        target: rule.target,
                        vk,
                        mode,
                    },
                    held,
                    now_ms,
                )
            });
            if let Some(bit) = target_to_button_bit(rule.target) {
                if active {
                    *buttons |= bit;
                }
                continue;
            }
            let val = if active { 1.0 } else { 0.0 };
            match rule.target {
                TargetControl::LT => *left_trigger = val,
                TargetControl::RT => *right_trigger = val,
                TargetControl::LeftStickRight => ls_pos_x = Some(val),
                TargetControl::LeftStickLeft => ls_neg_x = Some(val),
                TargetControl::LeftStickUp => ls_pos_y = Some(val),
                TargetControl::LeftStickDown => ls_neg_y = Some(val),
                TargetControl::RightStickRight => rs_pos_x = Some(val),
                TargetControl::RightStickLeft => rs_neg_x = Some(val),
                TargetControl::RightStickUp => rs_pos_y = Some(val),
                TargetControl::RightStickDown => rs_neg_y = Some(val),
                _ => {}
            }
        }
        if ls_pos_x.is_some() || ls_neg_x.is_some() {
            let pos = ls_pos_x.unwrap_or_else(|| {
                if any_on(&resolve_effective_vks(ctx, cfg, TargetControl::LeftStickRight)) { 1.0 } else { 0.0 }
            });
            let neg = ls_neg_x.unwrap_or_else(|| {
                if any_on(&resolve_effective_vks(ctx, cfg, TargetControl::LeftStickLeft)) { 1.0 } else { 0.0 }
            });
            *left_x = pos - neg;
        }
        if ls_pos_y.is_some() || ls_neg_y.is_some() {
            let pos = ls_pos_y.unwrap_or_else(|| {
                if any_on(&resolve_effective_vks(ctx, cfg, TargetControl::LeftStickUp)) { 1.0 } else { 0.0 }
            });
            let neg = ls_neg_y.unwrap_or_else(|| {
                if any_on(&resolve_effective_vks(ctx, cfg, TargetControl::LeftStickDown)) { 1.0 } else { 0.0 }
            });
            *left_y = pos - neg;
        }
        if stick_r == (0.0, 0.0) {
            if rs_pos_x.is_some() || rs_neg_x.is_some() {
                *rx = rs_pos_x.unwrap_or(0.0) - rs_neg_x.unwrap_or(0.0);
            }
            if rs_pos_y.is_some() || rs_neg_y.is_some() {
                *ry = rs_pos_y.unwrap_or(0.0) - rs_neg_y.unwrap_or(0.0);
            }
        }
    };

    // Dedicated Aircraft Pilot layout (W/S pitch, A/D yaw->X/B, Q/E roll, Shift/Ctrl throttle,
    // Mouse1/Space fire->RB, G landing gear->LS) when Flight* overrides are configured.
    if ctx.aircraft_flight {
        for slot in &mut tracker.slots {
            *slot = ChordSlot::default();
        }
        tracker.driver.clear();
        let mut buttons = eval_buttons_for_ctx(ctx, cfg, keys, mb, wheel_key, direct_active);
        let mut left_trigger =
            if any_on(&resolve_effective_vks(ctx, cfg, TargetControl::LT)) { 1.0 } else { 0.0 };
        let mut right_trigger =
            if any_on(&resolve_effective_vks(ctx, cfg, TargetControl::RT)) { 1.0 } else { 0.0 };
        let mut left_x =
            if any_on(&resolve_effective_vks(ctx, cfg, TargetControl::LeftStickRight)) { 1.0 } else { 0.0 }
                - if any_on(&resolve_effective_vks(ctx, cfg, TargetControl::LeftStickLeft)) { 1.0 } else { 0.0 };
        let mut left_y =
            if any_on(&resolve_effective_vks(ctx, cfg, TargetControl::LeftStickUp)) { 1.0 } else { 0.0 }
                - if any_on(&resolve_effective_vks(ctx, cfg, TargetControl::LeftStickDown)) { 1.0 } else { 0.0 };

        let (mut rx, mut ry) = stick_r;
        if rx == 0.0 && ry == 0.0 {
            (rx, ry) = normalize_unit_circle(
                on(cfg.look_right) - on(cfg.look_left),
                on(cfg.look_up) - on(cfg.look_down),
            );
        }
        eval_scene_rules(
            tracker,
            &mut buttons,
            &mut left_trigger,
            &mut right_trigger,
            &mut left_x,
            &mut left_y,
            &mut rx,
            &mut ry,
        );
        return (
            PadState {
                buttons,
                left_trigger,
                right_trigger,
                left_x,
                left_y,
                right_x: rx,
                right_y: ry,
            },
            ctx,
        );
    }

    let mut buttons = eval_buttons_for_ctx(ctx, cfg, keys, mb, wheel_key, direct_active);

    let mut left_trigger: f32 =
        if !ctx.in_menu_or_map && any_on(&resolve_effective_vks(ctx, cfg, TargetControl::LT)) {
            1.0
        } else {
            0.0
        };
    let mut right_trigger: f32 =
        if !ctx.in_menu_or_map && any_on(&resolve_effective_vks(ctx, cfg, TargetControl::RT)) {
            1.0
        } else {
            0.0
        };

    let allow_chords = !ctx.in_menu_or_map && !ctx.wheel_open;
    let already_aiming = ctx.seat != crate::vehicle::Seat::Driver && left_trigger > 0.5;
    let (chord_buttons, chord_lt, chord_rt) = tracker.step(
        &cfg.chords,
        now_ms,
        ctx.seat,
        allow_chords,
        already_aiming,
        |vk| bound_vk_held(keys, mb, wheel_key, vk),
    );
    buttons |= chord_buttons;
    left_trigger = left_trigger.max(chord_lt);
    right_trigger = right_trigger.max(chord_rt);

    if !cfg.has_explicit_wheel_in(ctx.scene)
        && let Some(wk) = wheel_key
    {
        if wk == WHEEL_UP {
            if left_trigger > 0.5 {
                buttons |= UP;
            } else {
                buttons |= LEFT;
            }
        } else if wk == WHEEL_DOWN {
            if left_trigger > 0.5 {
                buttons |= DOWN;
            } else {
                buttons |= RIGHT;
            }
        }
    }

    let mut left_x =
        if any_on(&resolve_effective_vks(ctx, cfg, TargetControl::LeftStickRight)) { 1.0 } else { 0.0 }
            - if any_on(&resolve_effective_vks(ctx, cfg, TargetControl::LeftStickLeft)) { 1.0 } else { 0.0 };
    let mut left_y =
        if any_on(&resolve_effective_vks(ctx, cfg, TargetControl::LeftStickUp)) { 1.0 } else { 0.0 }
            - if any_on(&resolve_effective_vks(ctx, cfg, TargetControl::LeftStickDown)) { 1.0 } else { 0.0 };

    let eval_scene_target = |tracker: &mut ChordTracker, target: TargetControl| -> bool {
        let Some(rule) = scene_rule(cfg, ctx.scene, target) else {
            return false;
        };
        rule.bindings.iter().any(|&(vk, mode)| {
            let held = bound_vk_held(keys, mb, wheel_key, vk);
            tracker.gesture.eval(
                GestureKey {
                    scene: ctx.scene,
                    target,
                    vk,
                    mode,
                },
                held,
                now_ms,
            )
        })
    };

    if cfg.has_driver_overrides {
        let has_scene_b = scene_rule(cfg, ctx.scene, TargetControl::B).is_some();
        let has_scene_ls = scene_rule(cfg, ctx.scene, TargetControl::LS).is_some();
        let horn_down = if scene_rule(cfg, ctx.scene, TargetControl::DriverHorn).is_some() {
            eval_scene_target(tracker, TargetControl::DriverHorn)
        } else if has_scene_ls {
            false
        } else {
            any_on(&effective_driver_horn_vks(ctx, cfg))
        };
        let headlights_down =
            if scene_rule(cfg, ctx.scene, TargetControl::DriverHeadlights).is_some() {
                eval_scene_target(tracker, TargetControl::DriverHeadlights)
            } else if has_scene_b {
                false
            } else {
                any_on(&effective_driver_headlights_vks(ctx, cfg))
            };
        let duck_down = if scene_rule(cfg, ctx.scene, TargetControl::DriverDuck).is_some() {
            eval_scene_target(tracker, TargetControl::DriverDuck)
        } else if has_scene_b {
            false
        } else {
            any_on(&effective_driver_duck_vks(ctx, cfg))
        };
        let driver_buttons = tracker.driver.step(
            now_ms,
            ctx.seat == crate::vehicle::Seat::Driver
                && !ctx.in_menu_or_map
                && !ctx.in_car_quick_select,
            !ctx.in_menu_or_map && !ctx.wheel_open && !rs_mouse_held,
            horn_down,
            headlights_down,
            duck_down,
            cfg.driver_duck_mode,
            (buttons & Y) != 0,
            false,
        );
        buttons |= driver_buttons;
    }

    let (mut rx, mut ry) = stick_r;
    if rx == 0.0 && ry == 0.0 {
        (rx, ry) = normalize_unit_circle(
            on(cfg.look_right) - on(cfg.look_left),
            on(cfg.look_up) - on(cfg.look_down),
        );
    }
    eval_scene_rules(
        tracker,
        &mut buttons,
        &mut left_trigger,
        &mut right_trigger,
        &mut left_x,
        &mut left_y,
        &mut rx,
        &mut ry,
    );

    (
        PadState {
            buttons,
            left_trigger,
            right_trigger,
            left_x,
            left_y,
            right_x: rx,
            right_y: ry,
        },
        ctx,
    )
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn mnk_pad_from(
    cfg: &Bindings,
    keys: &[KeyState],
    mb: u32,
    wheel_key: Option<u8>,
    now_ms: u64,
    seat: crate::vehicle::Seat,
    vehicle_kind: crate::vehicle::VehicleKind,
    keyboard_driving_on: bool,
    cinematic_active: bool,
    wheel_open: bool,
    phone_active: bool,
    in_menu_or_map: bool,
    map_active: bool,
    _camera_live: bool,
    direct_active: bool,
    rs_mouse_held: bool,
    stick_r: (f32, f32),
    tracker: &mut ChordTracker,
) -> PadState {
    mnk_pad_from_with_ctx(
        cfg,
        keys,
        mb,
        wheel_key,
        now_ms,
        seat,
        vehicle_kind,
        keyboard_driving_on,
        cinematic_active,
        wheel_open,
        phone_active,
        in_menu_or_map,
        map_active,
        _camera_live,
        direct_active,
        rs_mouse_held,
        stick_r,
        tracker,
    )
    .0
}

/// Builds a `PadState` from PC Mouse & Keyboard when `LARP_CONTROLS=mnk` or mouse is captured.
pub(super) fn mnk_pad(keys: &[KeyState]) -> PadState {
    static START: OnceLock<Instant> = OnceLock::new();
    let now = Instant::now();
    let now_ms = now
        .duration_since(*START.get_or_init(|| now))
        .as_millis() as u64;
    maybe_hot_reload_controls(now_ms);
    let cfg = load_config();

    let direct_active = crate::mousehook::active();
    let captured = CAPTURED.load(Ordering::Relaxed);
    let map_active = crate::mapmouse::is_map_active();
    MAP_OPEN_HINT.store(map_active, Ordering::Relaxed);
    LAST_MAP_POLL_US.store(super::now(), Ordering::Release);
    let wheel_open = crate::mousehook::refresh_radial_wheel_cache();
    let phone_active = crate::mousehook::is_phone_active();
    let in_menu_or_map =
        map_active || crate::vehicle::is_menu_or_paused() || crate::mousehook::is_hud_menu_open();

    let mb = if captured {
        MOUSE_BUTTONS.load(Ordering::Relaxed)
    } else {
        0
    };

    // Right-Stick mouse hold (default Alt) for carjacking / lockpicking / fishing
    // under `LARP_MOUSE_CAMERA=direct`: temporarily pauses direct camera look and
    // steers the 360-degree analog right stick directly with the mouse.
    let rs_mouse_held = direct_active
        && captured
        && cfg.right_stick_mouse_vk != 0
        && bound_vk_held(keys, mb, None, cfg.right_stick_mouse_vk)
        && !key_held(keys, 0x0D) // don't collide with Alt+Enter
        && !key_held(keys, 0x09); // don't collide with Alt+Tab
    let was_rs_mouse = RIGHT_STICK_MOUSE_ACTIVE.swap(rs_mouse_held, Ordering::Relaxed);
    if rs_mouse_held && !was_rs_mouse {
        crate::mousehook::clear_motion();
    }

    let wheel_key = wheel_queue().poll(now_ms);

    let (seat, vehicle_kind) = crate::vehicle::seat_and_kind();
    let keyboard_driving_on =
        !FORCE_ON_FOOT_MODE.load(Ordering::Relaxed) && crate::vehicle::keyboard_driving();
    let cinematic_active = keyboard_driving_on
        && seat == crate::vehicle::Seat::Driver
        && crate::vehicle::is_cinematic_camera_active();

    let dx = RAW_DX.swap(0, Ordering::Relaxed) as f32;
    let dy = RAW_DY.swap(0, Ordering::Relaxed) as f32;
    let sens = f32::from_bits(SENS_BITS.load(Ordering::Relaxed)).max(0.01);
    let camera_live = crate::mousehook::camera_live();
    let stick_r = if !rs_mouse_held && camera_live {
        (0.0, 0.0)
    } else {
        smooth_mouse_stick(dx, dy, sens, INVERT_Y.load(Ordering::Relaxed))
    };

    let (mut pad, ctx) = {
        let mut tracker = chords_state();
        mnk_pad_from_with_ctx(
            &cfg,
            keys,
            mb,
            wheel_key,
            now_ms,
            seat,
            vehicle_kind,
            keyboard_driving_on,
            cinematic_active,
            wheel_open,
            phone_active,
            in_menu_or_map,
            map_active,
            camera_live,
            direct_active,
            rs_mouse_held,
            stick_r,
            &mut tracker,
        )
    };
    LIVE_CTX.store(ctx.to_u64(), Ordering::Release);
    static LAST_STATE_KEY: AtomicU32 = AtomicU32::new(u32::MAX);
    let state_key = (seat as u32)
        | ((vehicle_kind as u32) << 4)
        | (u32::from(ctx.driving) << 8)
        | (u32::from(ctx.cinematic) << 9)
        | (u32::from(ctx.in_menu_or_map) << 10)
        | (u32::from(keyboard_driving_on) << 11)
        | ((ctx.scene as u32) << 12);
    if LAST_STATE_KEY.swap(state_key, Ordering::Relaxed) != state_key {
        tracing::debug!(
            ?seat,
            ?vehicle_kind,
            scene = ?ctx.scene,
            driving = ctx.driving,
            cinematic = ctx.cinematic,
            in_menu_or_map = ctx.in_menu_or_map,
            keyboard_driving_on,
            "mouse: control state changed"
        );
    }

    // The world map's clicks (`crate::mapmouse`): short presses of A, B, X,
    // LB, RB and the triggers.
    let map = crate::mapmouse::pad();
    for (pressed, bit) in [
        (map.a, A),
        (map.b, B),
        (map.x, X),
        (map.left_shoulder, LEFT_SHOULDER),
        (map.right_shoulder, RIGHT_SHOULDER),
    ] {
        if pressed {
            pad.buttons |= bit;
        }
    }
    if map.left_trigger {
        pad.left_trigger = 1.0;
    }
    if map.right_trigger {
        pad.right_trigger = 1.0;
    }

    pad
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ks(vk: u8) -> KeyState {
        KeyState {
            virtual_key: vk,
            ..Default::default()
        }
    }

    #[test]
    fn ini_parses_with_utf8_bom_comments_and_sections() {
        let raw = "\u{FEFF}sensitivity = 2.5 ; fast\r\n[Controls]\r\njump = E # remap jump\r\nsprint = LSHIFT\r\n";
        let map = parse_ini_text(raw);
        assert_eq!(map.get("sensitivity").map(String::as_str), Some("2.5"));
        assert_eq!(map.get("jump").map(String::as_str), Some("E"));
        assert_eq!(map.get("sprint").map(String::as_str), Some("LSHIFT"));
    }

    #[test]
    fn modifier_vks_match_left_and_right_host_keys() {
        // Host reports VK_LSHIFT (0xA0), VK_RCONTROL (0xA3), VK_LMENU (0xA4)
        let keys = [ks(0xA0), ks(0xA3), ks(0xA4)];
        assert!(key_held(&keys, 0x10), "generic SHIFT must match VK_LSHIFT");
        assert!(key_held(&keys, 0xA0), "explicit LSHIFT must match VK_LSHIFT");
        assert!(!key_held(&keys, 0xA1), "explicit RSHIFT must not match VK_LSHIFT");
        assert!(key_held(&keys, 0x11), "generic CTRL must match VK_RCONTROL");
        assert!(key_held(&keys, 0x12), "generic ALT must match VK_LMENU");
    }

    fn default_bindings() -> Bindings {
        build_bindings(&HashMap::new())
    }

    #[allow(clippy::too_many_arguments)]
    fn mnk_pad_with(
        cfg: &Bindings,
        keys: &[KeyState],
        mb: u32,
        wheel_key: Option<u8>,
        now_ms: u64,
        seat: crate::vehicle::Seat,
        vehicle_kind: crate::vehicle::VehicleKind,
        keyboard_driving_on: bool,
        cinematic_active: bool,
        wheel_open: bool,
        in_menu_or_map: bool,
        tracker: &mut ChordTracker,
    ) -> PadState {
        mnk_pad_from(
            cfg,
            keys,
            mb,
            wheel_key,
            now_ms,
            seat,
            vehicle_kind,
            keyboard_driving_on,
            cinematic_active,
            wheel_open,
            false,
            in_menu_or_map,
            false,
            true,
            false,
            false,
            (0.0, 0.0),
            tracker,
        )
    }

    fn keys_of(
        bound: &[(larp_core::pad::PadControl, Vec<u8>)],
        control: larp_core::pad::PadControl,
    ) -> Vec<u8> {
        bound
            .iter()
            .find(|(c, _)| *c == control)
            .map(|(_, keys)| keys.clone())
            .unwrap_or_default()
    }

    #[test]
    fn prompts_get_the_keys_that_drive_each_control() {
        use larp_core::pad::PadControl as C;
        let bound = bound_keys_of(&default_bindings());
        // Issue #62: the prompts named the stand-in pad's keys (Y, X, C, F, ...)
        // while mouse & keyboard reads these.
        assert_eq!(keys_of(&bound, C::Y), vec![b'F']);
        assert_eq!(keys_of(&bound, C::X), vec![0x20]);
        assert_eq!(keys_of(&bound, C::A), vec![0x10, 0x0D]);
        assert_eq!(keys_of(&bound, C::Right), vec![b'E', 0x27, b'4']);
        assert_eq!(keys_of(&bound, C::LeftStick), vec![0x11]);
        assert_eq!(keys_of(&bound, C::RightStick), vec![b'C', 0x04]);
        assert_eq!(keys_of(&bound, C::LeftShoulder), vec![0x09, 0x05]);
        assert_eq!(keys_of(&bound, C::RightTrigger), vec![0x01, b'X']);
        assert_eq!(keys_of(&bound, C::LeftTrigger), vec![0x02, b'Z']);
        assert_eq!(keys_of(&bound, C::LeftStickUp), vec![b'W']);
        // The mouse is the right stick: no keys, so its prompts stay a stick.
        assert!(keys_of(&bound, C::RightStickUp).is_empty());
    }

    #[test]
    fn a_key_bound_twice_to_one_control_is_listed_once() {
        use larp_core::pad::PadControl as C;
        let mut cfg = default_bindings();
        cfg.buttons.push((b'F', Y));
        cfg.right_trigger_vk = 0;
        cfg.right_trigger_keys = vec![0x01];
        let bound = bound_keys_of(&cfg);
        assert_eq!(keys_of(&bound, C::Y), vec![b'F']);
        assert_eq!(keys_of(&bound, C::RightTrigger), vec![0x01]);
    }

    #[test]
    fn three_scene_bindings_and_zero_ghost_aliases() {
        use larp_core::pad::PadControl as C;
        let ini = "\
            A = Space, Enter\n\
            B = C, Backspace\n\
            X = R\n\
            Y = F\n\
            LB = Tab\n\
            RB = Q\n\
            LS = Shift\n\
            RS = Mouse3\n\
            RT = Mouse1\n\
            LT = Mouse2\n\
            Menu = Esc\n\
            View = M\n\
            DpadUp = Up\n\
            DpadDown = Down\n\
            DpadLeft = Left\n\
            DpadRight = Right\n\
            LS+RS = CapsLock\n\
            LT+DpadLeft = E\n\
            DriverHorn = H\n\
            DriverHeadlights = Ctrl\n\
            DriverDuck = C\n\
            DriverDuckMode = hold\n\
            FlightPitchDown = W\n\
            FlightPitchUp = S\n\
            FlightYawLeft = Q\n\
            FlightYawRight = E\n\
            FlightRollLeft = A\n\
            FlightRollRight = D\n\
            FlightThrottleUp = Shift\n\
            FlightThrottleDown = Ctrl\n\
            FlightFire = Mouse1, Space\n\
            FlightGear = G\n\
            Pause = none\n\
            Map = none\n\
            Interact = none\n\
            [scene.Car]\n\
            LeftStickUp = none\n\
            LeftStickDown = none\n";
        let cfg = build_bindings_from_text(ini);
        let bound = bound_keys_of(&cfg);

        // Explicit `none` suppresses default aliases (pause=P, map=M, interact=E).
        assert_eq!(keys_of(&bound, C::Menu), vec![0x1B]);
        assert_eq!(keys_of(&bound, C::View), vec![b'M']);
        assert_eq!(keys_of(&bound, C::Right), vec![0x27, b'4']);
        assert_eq!(keys_of(&bound, C::A), vec![0x20, 0x0D]);
        assert_eq!(keys_of(&bound, C::B), vec![b'C', 0x08]);
        assert_eq!(keys_of(&bound, C::RightTrigger), vec![0x01]);
        assert_eq!(keys_of(&bound, C::LeftTrigger), vec![0x02]);

        // Chords: CapsLock -> LS+RS, E -> LT+DpadLeft (with 220 ms aim lead-in when not already aiming).
        let mut tracker = ChordTracker::default();
        let focus = mnk_pad_with(
            &cfg,
            &[ks(0x14)],
            0,
            None,
            100,
            crate::vehicle::Seat::None,
            crate::vehicle::VehicleKind::None,
            true,
            false,
            false,
            false,
            &mut tracker,
        );
        assert_eq!(focus.buttons & (LEFT_STICK | RIGHT_STICK), LEFT_STICK | RIGHT_STICK);

        // First press of E: LT rises immediately, DpadLeft waits for 220 ms lead-in.
        let swap0 = mnk_pad_with(
            &cfg,
            &[ks(b'E')],
            0,
            None,
            200,
            crate::vehicle::Seat::None,
            crate::vehicle::VehicleKind::None,
            true,
            false,
            false,
            false,
            &mut tracker,
        );
        assert_eq!(swap0.left_trigger, 1.0);
        assert_eq!(swap0.buttons & LEFT, 0);

        let swap1 = mnk_pad_with(
            &cfg,
            &[ks(b'E')],
            0,
            None,
            430,
            crate::vehicle::Seat::None,
            crate::vehicle::VehicleKind::None,
            true,
            false,
            false,
            false,
            &mut tracker,
        );
        assert_eq!(swap1.left_trigger, 1.0);
        assert_eq!(swap1.buttons & LEFT, LEFT);

        // Driver seat in Car: C -> DriverDuck (B, >=420 ms floor); H -> Horn (LS);
        // Ctrl -> Headlights (80 ms B pulse); Shift -> LS (NOT eaten as motorcycle lean!).
        let mut drv_tracker = ChordTracker::default();
        let drv = mnk_pad_with(
            &cfg,
            &[ks(b'C'), ks(b'H'), ks(0x10)],
            0,
            None,
            500,
            crate::vehicle::Seat::Driver,
            crate::vehicle::VehicleKind::CarOrLand,
            true,
            false,
            false,
            false,
            &mut drv_tracker,
        );
        assert_ne!(drv.buttons & B, 0);
        assert_ne!(drv.buttons & LEFT_STICK, 0);
        assert_eq!(drv.left_y, 0.0, "car must not lean on Shift");

        // Aircraft pilot: Flight* overrides active (Yaw->X/B, Fire->RB, Gear->LS).
        let mut air_tracker = ChordTracker::default();
        let air = mnk_pad_with(
            &cfg,
            &[ks(0x10), ks(b'Q'), ks(b'G')],
            MB_LEFT,
            None,
            600,
            crate::vehicle::Seat::AircraftPilot,
            crate::vehicle::VehicleKind::Aircraft,
            true,
            false,
            false,
            false,
            &mut air_tracker,
        );
        assert_eq!(air.right_trigger, 1.0);
        assert_ne!(air.buttons & X, 0, "FlightYawLeft -> X");
        assert_ne!(air.buttons & RIGHT_SHOULDER, 0, "FlightFire -> RB");
        assert_ne!(air.buttons & LEFT_STICK, 0, "FlightGear -> LS");
        assert_eq!(air.buttons & A, 0, "aircraft must not send A on FlightFire");
    }

    #[test]
    fn parse_vk_supports_extended_keys() {
        assert_eq!(parse_vk("SHIFT"), Some(0x10));
        assert_eq!(parse_vk("LSHIFT"), Some(0xA0));
        assert_eq!(parse_vk("RCTRL"), Some(0xA3));
        assert_eq!(parse_vk("F5"), Some(0x74));
        assert_eq!(parse_vk("NUM0"), Some(0x60));
        assert_eq!(parse_vk("Mouse1"), Some(0x01));
        assert_eq!(parse_vk("Mouse2"), Some(0x02));
        assert_eq!(parse_vk("0x45"), Some(0x45));
    }

    #[test]
    fn vk_name_round_trips_with_parse_vk() {
        for vk in [
            b'W', b'E', b'0', b'9', 0x20, 0x10, 0x11, 0x12, 0x09, 0x0D, 0x1B, 0x08, 0x25, 0x26,
            0x27, 0x28, 0x14, 0x2D, 0x2E, 0x24, 0x23, 0x21, 0x22, 0x70, 0x7B, 0x60, 0x69, 0xBD,
            0xBB, 0xBC, 0xBE, 0xBF, 0xBA, 0xDB, 0xDD, 0xDC, 0xC0, 0xDE,
        ] {
            let name = vk_name(vk);
            assert_eq!(parse_vk(&name), Some(vk), "round-trip failed for {vk:#x} ({name})");
        }
    }

    #[test]
    fn upsert_ini_key_preserves_comments_and_deduplicates_aliases() {
        let raw = "# User comment\n[Controls]\na = Shift\nsensitivity = 1.5\njump = Space\n";
        let updated = upsert_ini_key(raw, "sprint", &["a"], "Ctrl");
        assert!(updated.contains("# User comment"));
        assert!(updated.contains("[Controls]"));
        assert!(updated.contains("sprint = Ctrl"));
        assert!(!updated.contains("a = Shift"));
        assert!(updated.contains("sensitivity = 1.5"));
        let parsed = parse_ini_text(&updated);
        assert_eq!(parsed.get("sprint").map(String::as_str), Some("Ctrl"));
        assert!(!parsed.contains_key("a"));
    }

    #[test]
    fn upsert_ini_key_preserves_scene_sections() {
        let raw = "a = Space\n[scene.bicycle]\nA = Shift\nB = Space\n";
        let updated = upsert_ini_key(raw, "sprint", &["a"], "Ctrl");
        let (top, scenes) = parse_ini_with_scenes(&updated);
        assert_eq!(top.get("sprint").map(String::as_str), Some("Ctrl"));
        assert!(!top.contains_key("a"));
        assert_eq!(
            scenes
                .get(&Scene::Bicycle)
                .and_then(|r| r.iter().find(|x| x.target == TargetControl::A))
                .map(|x| x.bindings.as_slice()),
            Some(&[(0x10, TriggerMode::Direct)][..])
        );

        let inserted = upsert_ini_key(raw, "focus", &["ls+rs"], "Mouse4");
        let (top2, scenes2) = parse_ini_with_scenes(&inserted);
        assert_eq!(top2.get("focus").map(String::as_str), Some("Mouse4"));
        assert!(scenes2.contains_key(&Scene::Bicycle));
    }

    #[test]
    fn unbound_value_clears_control_binding() {
        let map = parse_ini_text("jump = none\nsprint = unbound\nshoot_key = none\n");
        let b = build_bindings(&map);
        assert!(!b.buttons.iter().any(|&(_, bit)| bit == X));
        assert!(!b.buttons.iter().any(|&(vk, bit)| bit == A && vk == 0x10));
        assert_eq!(b.right_trigger_vk, 0);
    }

    #[test]
    fn focus_presses_ls_and_rs_and_mouse4_override_suppresses_default_lb() {
        // Default: CapsLock presses LS + RS, while Mouse4 keeps default LB.
        let def = build_bindings(&HashMap::new());
        assert_eq!(
            eval_buttons(&def, Scene::OnFoot, &[ks(0x14)], 0, None, false, false, false, true, false, false, false, false),
            LEFT_STICK | RIGHT_STICK
        );
        assert_eq!(
            eval_buttons(&def, Scene::OnFoot, &[], MB_X1, None, false, false, false, true, false, false, false, false),
            LEFT_SHOULDER
        );

        // Rebound to Mouse4: Mouse4 presses LS + RS only (does not also trigger LB).
        let map = parse_ini_text("focus = Mouse4\n");
        let b = build_bindings(&map);
        assert_eq!(
            eval_buttons(&b, Scene::OnFoot, &[], MB_X1, None, false, false, false, true, false, false, false, false),
            LEFT_STICK | RIGHT_STICK
        );
        assert_eq!(
            eval_buttons(&b, Scene::OnFoot, &[], MB_X2, None, false, false, false, true, false, false, false, false),
            RIGHT_SHOULDER
        );
        assert_eq!(parse_vk("Mouse4"), Some(0x05));
        assert_eq!(parse_vk("Mouse5"), Some(0x06));
        assert_eq!(vk_name(0x05), "Mouse4");
        assert_eq!(vk_name(0x06), "Mouse5");
    }

    #[test]
    fn driving_space_maps_to_a_handbrake_without_on_foot_binding() {
        let cfg = default_bindings();
        let buttons = eval_buttons(&cfg, Scene::Car, &[ks(0x20)], 0, None, true, false, false, true, false, false, false, false);
        assert_ne!(buttons & A, 0, "Space should press A handbrake while driving");
        assert_eq!(buttons & X, 0, "Space must not also trigger on-foot X binding");
    }

    #[test]
    fn driving_rmb_does_not_strobe_lb_while_lmb_fires_rb() {
        let cfg = default_bindings();
        let (mut buttons, mut lt, mut rt, mut ly) = (0u32, 1.0, 0.0, 0.0);
        apply_driving_overrides(
            &cfg,
            &[],
            MB_RIGHT,
            None,
            true,
            false,
            false,
            &mut buttons,
            &mut lt,
            &mut rt,
            &mut ly,
        );
        assert_eq!(buttons & LEFT_SHOULDER, 0, "RMB must not press LB while driving");
        assert_eq!(lt, 0.0, "RMB must not apply brake trigger in keyboard driving");

        apply_driving_overrides(
            &cfg,
            &[],
            MB_LEFT,
            None,
            true,
            false,
            false,
            &mut buttons,
            &mut lt,
            &mut rt,
            &mut ly,
        );
        assert_ne!(buttons & RIGHT_SHOULDER, 0, "LMB should press RB while driving");

        let mut wheel_buttons = 0u32;
        apply_driving_overrides(
            &cfg,
            &[],
            MB_LEFT,
            None,
            true,
            true,
            false,
            &mut wheel_buttons,
            &mut lt,
            &mut rt,
            &mut ly,
        );
        assert_eq!(
            wheel_buttons & RIGHT_SHOULDER,
            0,
            "LMB must not press RB while the radial wheel is open"
        );

        // In Cinematic Camera, RMB / LMB stay LT / RT for Auto Drive speed controls.
        let (mut cin_buttons, mut cin_lt, mut cin_rt, mut cin_ly) = (0u32, 1.0, 1.0, 0.0);
        apply_driving_overrides(
            &cfg,
            &[],
            MB_LEFT | MB_RIGHT,
            None,
            true,
            false,
            true,
            &mut cin_buttons,
            &mut cin_lt,
            &mut cin_rt,
            &mut cin_ly,
        );
        assert_eq!((cin_buttons, cin_lt, cin_rt), (0, 1.0, 1.0));
    }

    #[test]
    fn driving_preserves_gas_brake_and_motorcycle_lean() {
        let cfg = default_bindings();
        let keys = [ks(b'W'), ks(0xA0)];
        let mut buttons = eval_buttons(&cfg, Scene::Motorcycle, &keys, 0, None, true, false, false, true, false, false, false, false);
        let (mut lt, mut rt, mut ly) = (0.0, 0.0, 0.0);
        apply_driving_overrides(
            &cfg,
            &keys,
            0,
            None,
            true,
            false,
            false,
            &mut buttons,
            &mut lt,
            &mut rt,
            &mut ly,
        );
        assert_eq!((lt, rt, ly), (0.0, 1.0, 1.0));
        assert_eq!(buttons & A, 0, "Shift lean should suppress on-foot A binding");
    }

    #[test]
    fn driving_handbrake_sends_a_normally_and_yields_to_x_in_cinematic_mode() {
        let mut cfg = default_bindings();
        cfg.buttons.push((b'G', X));
        let space = [ks(0x20)];
        // On foot: Space remains X.
        assert_eq!(
            eval_buttons(&cfg, Scene::OnFoot, &space, 0, None, false, false, false, true, false, false, false, false),
            X
        );
        // Normal driving: Space becomes A (Handbrake) and suppresses X.
        assert_eq!(
            eval_buttons(&cfg, Scene::Car, &space, 0, None, true, false, false, true, false, false, false, false),
            A
        );
        // Normal driving with secondary X key held simultaneously: keeps both A and X.
        let space_and_g = [ks(0x20), ks(b'G')];
        assert_eq!(
            eval_buttons(&cfg, Scene::Car, &space_and_g, 0, None, true, false, false, true, false, false, false, false),
            A | X
        );
        // Cinematic camera in vehicle: Space yields back to X (Enable Auto Drive).
        assert_eq!(
            eval_buttons(&cfg, Scene::Car, &space, 0, None, true, false, false, true, true, false, false, false),
            X
        );
        // Mouse4 bound to handbrake: stays LB on foot, pulls pure handbrake (A) while driving.
        let mut mb_cfg = default_bindings();
        mb_cfg.handbrake_vk = 0x05;
        assert_eq!(
            eval_buttons(&mb_cfg, Scene::OnFoot, &[], MB_X1, None, false, false, false, true, false, false, false, false),
            LEFT_SHOULDER
        );
        assert_eq!(
            eval_buttons(&mb_cfg, Scene::Car, &[], MB_X1, None, true, false, false, true, false, false, false, false),
            A
        );
    }

    #[test]
    fn driver_state_headlights_duck_and_rmb_focus_work_cleanly() {
        let mut d = DriverState::default();
        // Headlights tap -> 80 ms B pulse, then clears.
        assert_eq!(d.step(100, true, true, false, true, false, DuckMode::Toggle, false, false) & B, B);
        assert_eq!(d.step(190, true, true, false, false, false, DuckMode::Toggle, false, false) & B, 0);

        // Toggle duck -> latches B across 420 ms floor, second tap releases after floor.
        assert_eq!(d.step(300, true, true, false, false, true, DuckMode::Toggle, false, false) & B, B);
        assert_eq!(d.step(350, true, true, false, false, false, DuckMode::Toggle, false, false) & B, B);
        // Second tap too early (400 ms < 300+420) stays held until 720 ms.
        assert_eq!(d.step(400, true, true, false, false, true, DuckMode::Toggle, false, false) & B, B);
        assert_eq!(d.step(730, true, true, false, false, false, DuckMode::Toggle, false, false) & B, 0);

        // Held RMB >= 120 ms emits DpadUp with 450 ms floor; quick tap (<120 ms) does not.
        assert_eq!(d.step(1000, true, true, false, false, false, DuckMode::Toggle, false, true) & UP, 0);
        assert_eq!(d.step(1080, true, true, false, false, false, DuckMode::Toggle, false, false) & UP, 0);
        assert_eq!(d.step(2000, true, true, false, false, false, DuckMode::Toggle, false, true) & UP, 0);
        assert_eq!(d.step(2130, true, true, false, false, false, DuckMode::Toggle, false, true) & UP, UP);
        assert_eq!(d.step(2300, true, true, false, false, false, DuckMode::Toggle, false, false) & UP, UP);
        assert_eq!(d.step(2600, true, true, false, false, false, DuckMode::Toggle, false, false) & UP, 0);
    }

    #[test]
    fn menu_navigation_wheel_queue_and_prompt_single_source_of_truth() {
        use larp_core::pad::PadControl as C;
        let cfg = build_bindings_from_text(
            "A = Space, Enter\nB = C, Backspace\nLB = Tab\nRB = Q\nRT = F\nLT = G\nMenu = Esc\nView = M\nDpadRight = Right\nLookUp = I\nLookDown = K\nLookLeft = J\nLookRight = L\n\
             [scene.Menu]\nLB = Q\nRB = E\nB = C, Backspace\n\
             [scene.Phone]\nRightStickUp = WheelUp\nRightStickDown = WheelDown\n",
        );
        // Menu/map navigation: Q -> LB, E -> RB, both C and Backspace -> B.
        let mut tracker = ChordTracker::default();
        let menu_qe = mnk_pad_with(
            &cfg,
            &[ks(b'Q'), ks(b'E'), ks(b'C')],
            0,
            None,
            100,
            crate::vehicle::Seat::None,
            crate::vehicle::VehicleKind::None,
            true,
            false,
            false,
            true,
            &mut tracker,
        );
        assert_ne!(menu_qe.buttons & LEFT_SHOULDER, 0);
        assert_ne!(menu_qe.buttons & RIGHT_SHOULDER, 0);
        assert_ne!(menu_qe.buttons & B, 0, "C should trigger B (Back) in menu");

        let menu_back = mnk_pad_with(
            &cfg,
            &[ks(0x08)],
            0,
            None,
            150,
            crate::vehicle::Seat::None,
            crate::vehicle::VehicleKind::None,
            true,
            false,
            false,
            true,
            &mut tracker,
        );
        assert_ne!(menu_back.buttons & B, 0);

        // WheelQueue pulse timing (70 ms on, 40 ms gap) + stock wheel D-pad zoom/cycle.
        let mut wq = WheelQueue::default();
        wq.scroll(240);
        assert_eq!(wq.poll(0), Some(WHEEL_UP));
        assert_eq!(wq.poll(50), Some(WHEEL_UP));
        assert_eq!(wq.poll(80), None);
        assert_eq!(wq.poll(120), Some(WHEEL_UP));

        let non_aim_live = mnk_pad_with(
            &cfg,
            &[],
            0,
            Some(WHEEL_UP),
            200,
            crate::vehicle::Seat::None,
            crate::vehicle::VehicleKind::None,
            true,
            false,
            false,
            false,
            &mut tracker,
        );
        assert_eq!(non_aim_live.buttons & LEFT, LEFT, "stock non-aiming wheel emits DpadLeft");
        assert_eq!(non_aim_live.right_y, 0.0, "live camera must not nudge right_y on wheel");

        // Phone scene with [scene.Phone] RightStickUp/Down = WheelUp/WheelDown scrolls right_y.
        let phone_up = mnk_pad_from(
            &cfg,
            &[],
            0,
            Some(WHEEL_UP),
            250,
            crate::vehicle::Seat::None,
            crate::vehicle::VehicleKind::None,
            true,
            false,
            false,
            true,
            false,
            false,
            false,
            false,
            false,
            (0.0, 0.0),
            &mut tracker,
        );
        assert_eq!(phone_up.right_y, 1.0);
        assert_eq!(
            phone_up.buttons & LEFT,
            0,
            "explicit [scene.Phone] wheel binding suppresses stock DpadLeft"
        );
        let phone_dn = mnk_pad_from(
            &cfg,
            &[],
            0,
            Some(WHEEL_DOWN),
            260,
            crate::vehicle::Seat::None,
            crate::vehicle::VehicleKind::None,
            true,
            false,
            false,
            true,
            false,
            false,
            false,
            false,
            false,
            (0.0, 0.0),
            &mut tracker,
        );
        assert_eq!(phone_dn.right_y, -1.0);
        assert_eq!(
            phone_dn.buttons & RIGHT,
            0,
            "explicit [scene.Phone] wheel binding suppresses stock DpadRight"
        );

        // Phone HUD open even with camera_live=true: wheel scrolls right_y cleanly.
        let phone_up = mnk_pad_from(
            &cfg,
            &[],
            0,
            Some(WHEEL_UP),
            270,
            crate::vehicle::Seat::None,
            crate::vehicle::VehicleKind::None,
            true,
            false,
            false,
            true,
            false,
            false,
            true,
            false,
            false,
            (0.0, 0.0),
            &mut tracker,
        );
        assert_eq!(phone_up.right_y, 1.0);

        // bound_keys_of single-source-of-truth: custom RT = F / LT = G + RightStick I/K/J/L.
        let bound = bound_keys_of(&cfg);
        assert_eq!(keys_of(&bound, C::RightTrigger), vec![0x01, b'F']);
        assert_eq!(keys_of(&bound, C::LeftTrigger), vec![0x02, b'G']);
        assert_eq!(keys_of(&bound, C::LeftShoulder), vec![0x09, 0x05]);
    }

    #[test]
    fn motorcycle_lean_and_car_quick_select_controls() {
        let cfg = build_bindings_from_text(
            "A = Space\nB = C\nX = R\nY = F\nLB = Tab\nRB = Q\nLS = Shift\nRS = Mouse3\n\
             RT = Mouse1\nLT = Mouse2\nMenu = Esc\nView = M\n\
             DpadUp = Up\nDpadDown = Down\nDpadLeft = Left\nDpadRight = Right\n\
             DriverHorn = H\nDriverHeadlights = G\nDriverDuck = C\n\
             [scene.OnFoot]\nB = Ctrl\n\
             [scene.Menu]\nLB = Q\nRB = E\nB = C\n\
             [scene.Bicycle]\nA = Shift\nB = Space\nLeftStickUp = none\nLeftStickDown = none\n\
             [scene.CarQuickSelect]\nLB = Q\nRB = E\nY = none\nDpadUp = none\nDpadDown = none\n\
             RightStickUp = Up\nRightStickDown = Down\n",
        );
        let mut tracker = ChordTracker::default();

        // Motorcycle: Shift leans forward (+1.0) without LS horn; Ctrl leans back (-1.0); H honks; G toggles headlights.
        let moto_shift = mnk_pad_with(
            &cfg,
            &[ks(0x10)],
            0,
            None,
            100,
            crate::vehicle::Seat::Driver,
            crate::vehicle::VehicleKind::Motorcycle,
            true,
            false,
            false,
            false,
            &mut tracker,
        );
        assert_eq!(moto_shift.left_y, 1.0);
        assert_eq!(moto_shift.buttons & LEFT_STICK, 0);

        let moto_ctrl = mnk_pad_with(
            &cfg,
            &[ks(0x11), ks(b'H'), ks(b'G')],
            0,
            None,
            150,
            crate::vehicle::Seat::Driver,
            crate::vehicle::VehicleKind::Motorcycle,
            true,
            false,
            false,
            false,
            &mut tracker,
        );
        assert_eq!(moto_ctrl.left_y, -1.0);
        assert_ne!(moto_ctrl.buttons & LEFT_STICK, 0, "H honks on motorcycle");
        assert_ne!(moto_ctrl.buttons & B, 0, "G toggles headlights on motorcycle");

        // Car: Shift must NOT honk LS; G toggles headlights; H honks.
        let mut car_tracker = ChordTracker::default();
        let car_shift = mnk_pad_with(
            &cfg,
            &[ks(0x10)],
            0,
            None,
            160,
            crate::vehicle::Seat::Driver,
            crate::vehicle::VehicleKind::CarOrLand,
            true,
            false,
            false,
            false,
            &mut car_tracker,
        );
        assert_eq!(car_shift.buttons & LEFT_STICK, 0, "Shift must not honk in car");

        let car_g = mnk_pad_with(
            &cfg,
            &[ks(b'G')],
            0,
            None,
            180,
            crate::vehicle::Seat::Driver,
            crate::vehicle::VehicleKind::CarOrLand,
            true,
            false,
            false,
            false,
            &mut car_tracker,
        );
        assert_ne!(car_g.buttons & B, 0, "G toggles headlights in car");

        // Bicycle: Space -> B (jump), Shift -> A (stand-up pedal); no lean, no G headlights.
        let mut bike_tracker = ChordTracker::default();
        let bike = mnk_pad_with(
            &cfg,
            &[ks(0x20), ks(0x10)],
            0,
            None,
            190,
            crate::vehicle::Seat::Driver,
            crate::vehicle::VehicleKind::Bicycle,
            true,
            false,
            false,
            false,
            &mut bike_tracker,
        );
        assert_ne!(bike.buttons & B, 0, "Space jumps on bicycle");
        assert_ne!(bike.buttons & A, 0, "Shift pedals/sprints on bicycle");
        assert_eq!(bike.left_y, 0.0, "Bicycle does not lean with Shift/Ctrl");
        assert_eq!(bike.buttons & LEFT_STICK, 0);

        // On foot: Ctrl triggers B (crouch) and C is suppressed on foot, while Menu C triggers B (return).
        let foot_ctrl = mnk_pad_with(
            &cfg,
            &[ks(0x11)],
            0,
            None,
            195,
            crate::vehicle::Seat::None,
            crate::vehicle::VehicleKind::None,
            true,
            false,
            false,
            false,
            &mut tracker,
        );
        assert_ne!(foot_ctrl.buttons & B, 0, "Ctrl crouches on foot");

        let foot_c = mnk_pad_with(
            &cfg,
            &[ks(b'C')],
            0,
            None,
            195,
            crate::vehicle::Seat::None,
            crate::vehicle::VehicleKind::None,
            true,
            false,
            false,
            false,
            &mut tracker,
        );
        assert_eq!(foot_c.buttons & B, 0, "C must not crouch on foot (reserved for Menu return)");

        let menu_ctrl = mnk_pad_with(
            &cfg,
            &[ks(0x11)],
            0,
            None,
            196,
            crate::vehicle::Seat::None,
            crate::vehicle::VehicleKind::None,
            true,
            false,
            false,
            true,
            &mut tracker,
        );
        assert_eq!(menu_ctrl.buttons & B, 0, "Ctrl must not act as B in menus");

        // Car quick-select / radio overlay (Driver + wheel_open without Tab):
        // Up/Down -> right_y without DpadUp/Down; Q/E -> LB/RB (Tab suppressed);
        // Space -> A (open); C -> B (back); Mouse3 -> RS (details); F suppressed.
        let radio_up = mnk_pad_with(
            &cfg,
            &[ks(0x26), ks(b'Q'), ks(b'F'), ks(b'C')],
            0,
            Some(WHEEL_DOWN),
            200,
            crate::vehicle::Seat::Driver,
            crate::vehicle::VehicleKind::CarOrLand,
            true,
            false,
            true,
            false,
            &mut tracker,
        );
        assert_eq!(radio_up.right_y, 1.0, "Up overrides wheel in car quick-select");
        assert_eq!(radio_up.buttons & (UP | DOWN), 0);
        assert_ne!(radio_up.buttons & LEFT_SHOULDER, 0, "Q -> LB");
        assert_eq!(radio_up.buttons & RIGHT_SHOULDER, 0, "Q must not also press RB");
        assert_eq!(radio_up.buttons & RIGHT_STICK, 0, "F must not press RS in quick-select");
        assert_eq!(radio_up.buttons & Y, 0, "F must not eject player in quick-select");
        assert_ne!(radio_up.buttons & B, 0, "C triggers B (back) in quick-select");

        let radio_space_e = mnk_pad_with(
            &cfg,
            &[ks(0x28), ks(b'E'), ks(0x09), ks(0x20)],
            MB_MIDDLE,
            None,
            250,
            crate::vehicle::Seat::Driver,
            crate::vehicle::VehicleKind::CarOrLand,
            true,
            false,
            true,
            false,
            &mut tracker,
        );
        assert_eq!(radio_space_e.right_y, -1.0);
        assert_ne!(radio_space_e.buttons & RIGHT_SHOULDER, 0, "E -> RB");
        assert_eq!(radio_space_e.buttons & LEFT_SHOULDER, 0, "Tab is suppressed in quick-select");
        assert_ne!(radio_space_e.buttons & A, 0, "Space -> A (open) in quick-select");
        assert_ne!(radio_space_e.buttons & RIGHT_STICK, 0, "MMB -> RS details in quick-select");

        let radio_wheel_ignored = mnk_pad_with(
            &cfg,
            &[],
            MB_MIDDLE,
            Some(WHEEL_UP),
            270,
            crate::vehicle::Seat::Driver,
            crate::vehicle::VehicleKind::CarOrLand,
            true,
            false,
            true,
            false,
            &mut tracker,
        );
        assert_eq!(radio_wheel_ignored.right_y, 0.0, "Mouse wheel ignored in car quick-select");
        assert_ne!(radio_wheel_ignored.buttons & RIGHT_STICK, 0, "MMB -> RS in car quick-select");

        // Data-driven [scene.*] rules + resolve_live_icon across scenes:
        let custom_scene_cfg = build_bindings_from_text(
            "A = Space\nB = C\nX = R\nY = F\nLB = Tab\nRB = Q\nLS = Shift\nRS = Mouse3\n\
             RT = Mouse1\nLT = Mouse2\nMenu = Esc\nView = M\n\
             DriverHorn = H\nDriverHeadlights = G\nDriverDuck = C\n\
             [scene.motorcycle]\nLeftStickDown = Alt\nDriverHeadlights = Ctrl:tap\n",
        );
        let mut sc_tracker = ChordTracker::default();
        let custom_moto = mnk_pad_with(
            &custom_scene_cfg,
            &[ks(0x12), ks(0x11)],
            0,
            None,
            300,
            crate::vehicle::Seat::Driver,
            crate::vehicle::VehicleKind::Motorcycle,
            true,
            false,
            false,
            false,
            &mut sc_tracker,
        );
        assert_eq!(custom_moto.left_y, -1.0, "Alt leans back via [scene.motorcycle]");
        assert_ne!(custom_moto.buttons & B, 0, "Ctrl:tap toggles headlights via [scene.motorcycle]");

        use larp_game::prompts::{PALETTE_ICON_UP_DOWN, palette_icon_for_vk};
        assert_eq!(resolve_live_icon_for(Scene::OnFoot, &cfg, 31), palette_icon_for_vk(0x11)); // Ctrl crouch
        assert_eq!(resolve_live_icon_for(Scene::OnFoot, &cfg, 34), palette_icon_for_vk(0x09)); // Tab wheel
        assert_eq!(resolve_live_icon_for(Scene::Menu, &cfg, 34), palette_icon_for_vk(b'Q')); // Q
        assert_eq!(resolve_live_icon_for(Scene::Menu, &cfg, 36), palette_icon_for_vk(b'E')); // E
        assert_eq!(resolve_live_icon_for(Scene::Menu, &cfg, 31), palette_icon_for_vk(b'C')); // C return
        assert_eq!(resolve_live_icon_for(Scene::CarQuickSelect, &cfg, 34), palette_icon_for_vk(b'Q'));
        assert_eq!(resolve_live_icon_for(Scene::CarQuickSelect, &cfg, 36), palette_icon_for_vk(b'E'));
        assert_eq!(resolve_live_icon_for(Scene::CarQuickSelect, &cfg, 30), palette_icon_for_vk(0x20)); // Space open
        assert_eq!(resolve_live_icon_for(Scene::CarQuickSelect, &cfg, 25), palette_icon_for_vk(0x04)); // MMB details
        assert_eq!(resolve_live_icon_for(Scene::CarQuickSelect, &cfg, 27), Some(PALETTE_ICON_UP_DOWN));
        assert_eq!(resolve_live_icon_for(Scene::Bicycle, &cfg, 31), palette_icon_for_vk(0x20)); // Space jump
        assert_eq!(resolve_live_icon_for(Scene::Bicycle, &cfg, 30), palette_icon_for_vk(0x10)); // Shift pedal
        assert_eq!(resolve_live_icon_for(Scene::Motorcycle, &custom_scene_cfg, 13), palette_icon_for_vk(0x12)); // Alt
        assert_eq!(resolve_live_icon_for(Scene::Motorcycle, &custom_scene_cfg, 31), palette_icon_for_vk(0x11)); // Ctrl
    }

    #[test]
    fn auto_center_mode_parses_all_aliases_and_normalizes_right_stick() {
        assert_eq!(AutoCenterMode::parse("auto"), Some(AutoCenterMode::Auto));
        assert_eq!(AutoCenterMode::parse("pc"), Some(AutoCenterMode::Auto));
        assert_eq!(AutoCenterMode::parse("0"), Some(AutoCenterMode::Off));
        assert_eq!(AutoCenterMode::parse("off"), Some(AutoCenterMode::Off));
        assert_eq!(AutoCenterMode::parse("1"), Some(AutoCenterMode::On));
        assert_eq!(AutoCenterMode::parse("true"), Some(AutoCenterMode::On));
        assert_eq!(AutoCenterMode::parse("invalid"), None);

        assert_eq!(normalize_unit_circle(1.0, 0.0), (1.0, 0.0));
        let (dx, dy) = normalize_unit_circle(1.0, 1.0);
        assert!((dx.hypot(dy) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn car_tab_hold_does_not_flicker_and_radio_wheel_maps_qe_space_mmb() {
        let cfg = build_bindings_from_text(
            "A = Space\nB = C\nX = R\nY = F\nLB = Tab\nRB = Q\nLS = Shift\nRS = Mouse3\n\
             RT = Mouse1\nLT = Mouse2\nMenu = Esc\nView = M\n\
             [scene.OnFoot]\nB = Ctrl\n\
             [scene.Menu]\nLB = Q\nRB = E\nB = C\n\
             [scene.CarQuickSelect]\nLB = Q\nRB = E\nRightStickUp = Up\nRightStickDown = Down\n",
        );
        let mut tracker = ChordTracker::default();

        // 1. Holding Tab while driving when wheel_open turns true keeps LB continuously asserted.
        let p1 = mnk_pad_with(
            &cfg,
            &[ks(0x09)],
            0,
            None,
            100,
            crate::vehicle::Seat::Driver,
            crate::vehicle::VehicleKind::CarOrLand,
            true,
            false,
            false,
            false,
            &mut tracker,
        );
        assert_ne!(p1.buttons & LEFT_SHOULDER, 0);

        let p2 = mnk_pad_with(
            &cfg,
            &[ks(0x09)],
            0,
            None,
            120,
            crate::vehicle::Seat::Driver,
            crate::vehicle::VehicleKind::CarOrLand,
            true,
            false,
            true,
            false,
            &mut tracker,
        );
        assert_ne!(p2.buttons & LEFT_SHOULDER, 0, "Tab hold must keep LB asserted when wheel opens");

        // Release Tab -> wheel closes cleanly.
        let p3 = mnk_pad_with(
            &cfg,
            &[],
            0,
            None,
            150,
            crate::vehicle::Seat::Driver,
            crate::vehicle::VehicleKind::CarOrLand,
            true,
            false,
            false,
            false,
            &mut tracker,
        );
        assert_eq!(p3.buttons & LEFT_SHOULDER, 0);

        // 2. Opening wheel_open WITHOUT Tab held activates CarQuickSelect:
        //    Q -> LB, E -> RB, Space -> A, MMB -> RS, Up/Down -> right_y.
        let r = mnk_pad_with(
            &cfg,
            &[ks(b'Q'), ks(b'E'), ks(0x20), ks(0x26)],
            MB_MIDDLE,
            None,
            200,
            crate::vehicle::Seat::Driver,
            crate::vehicle::VehicleKind::CarOrLand,
            true,
            false,
            true,
            false,
            &mut tracker,
        );
        assert_ne!(r.buttons & LEFT_SHOULDER, 0);
        assert_ne!(r.buttons & RIGHT_SHOULDER, 0);
        assert_ne!(r.buttons & A, 0);
        assert_ne!(r.buttons & RIGHT_STICK, 0);
        assert_eq!(r.right_y, 1.0);

        // 3. Live icon resolution for OnFoot (Ctrl=144) and Menu (Q, E, C).
        use larp_game::prompts::palette_icon_for_vk;
        assert_eq!(resolve_live_icon_for(Scene::OnFoot, &cfg, 31), palette_icon_for_vk(0x11));
        assert_eq!(resolve_live_icon_for(Scene::Menu, &cfg, 34), palette_icon_for_vk(b'Q'));
        assert_eq!(resolve_live_icon_for(Scene::Menu, &cfg, 36), palette_icon_for_vk(b'E'));
        assert_eq!(resolve_live_icon_for(Scene::Menu, &cfg, 31), palette_icon_for_vk(b'C'));
    }

    #[test]
    fn input_and_live_icon_never_diverge_across_all_scenes() {
        use crate::vehicle::{Seat, VehicleKind};
        use larp_game::prompts::{PALETTE_ICON_UP_DOWN, palette_icon_for_vk};

        let cfg = build_bindings_from_text(
            "A = Space\nB = C\nX = R\nY = F\nLB = Tab\nRB = Q\nLS = Shift\nRS = Mouse3\n\
             RT = Mouse1\nLT = Mouse2\nMenu = Esc\nView = M\n\
             MoveUp = W\nMoveDown = S\nMoveLeft = A\nMoveRight = D\n\
             DpadUp = Up\nDpadDown = Down\nDpadLeft = Left\nDpadRight = Right\n\
             DriverHorn = H\nDriverHeadlights = G\nDriverDuck = C\n\
             FlightPitchDown = W\nFlightPitchUp = S\nFlightYawLeft = A\nFlightYawRight = D\n\
             FlightRollLeft = Q\nFlightRollRight = E\nFlightThrottleUp = Shift\nFlightThrottleDown = Ctrl\n\
             FlightFire = Mouse1, Space\nFlightGear = G\n\
             [scene.OnFoot]\nB = Ctrl\n\
             [scene.Menu]\nLB = Q\nRB = E\n\
             [scene.Phone]\nRightStickUp = WheelUp\nRightStickDown = WheelDown\n\
             [scene.CarQuickSelect]\nLB = Q\nRB = E\nRightStickUp = Up\nRightStickDown = Down\n",
        );

        let vk_to_input = |vk: u8| -> (Vec<KeyState>, u32) {
            match vk {
                0x01 => (Vec::new(), MB_LEFT),
                0x02 => (Vec::new(), MB_RIGHT),
                0x04 => (Vec::new(), MB_MIDDLE),
                0x05 => (Vec::new(), MB_X1),
                0x06 => (Vec::new(), MB_X2),
                _ => (vec![ks(vk)], 0),
            }
        };

        let icon_to_target = |icon_id: u32| -> TargetControl {
            match icon_id {
                4 => TargetControl::DpadUp,
                5 => TargetControl::DpadDown,
                6 => TargetControl::DpadLeft,
                7 => TargetControl::DpadRight,
                12 => TargetControl::LeftStickUp,
                13 => TargetControl::LeftStickDown,
                14 => TargetControl::LeftStickLeft,
                15 => TargetControl::LeftStickRight,
                16 => TargetControl::LS,
                25 => TargetControl::RS,
                30 => TargetControl::A,
                31 => TargetControl::B,
                32 => TargetControl::X,
                33 => TargetControl::Y,
                34 => TargetControl::LB,
                35 => TargetControl::LT,
                36 => TargetControl::RB,
                37 => TargetControl::RT,
                38 => TargetControl::Menu,
                39 => TargetControl::View,
                _ => unreachable!(),
            }
        };

        let check_pad_activates = |pad: &PadState, target: TargetControl, label: &str| {
            if let Some(bit) = target_to_button_bit(target) {
                assert_ne!(pad.buttons & bit, 0, "{label}: {target:?} button bit missing");
                return;
            }
            match target {
                TargetControl::LT => assert!(pad.left_trigger > 0.5, "{label}: LT not active"),
                TargetControl::RT => assert!(pad.right_trigger > 0.5, "{label}: RT not active"),
                TargetControl::LeftStickUp => assert!(pad.left_y > 0.5, "{label}: LS Up not active"),
                TargetControl::LeftStickDown => assert!(pad.left_y < -0.5, "{label}: LS Down not active"),
                TargetControl::LeftStickLeft => assert!(pad.left_x < -0.5, "{label}: LS Left not active"),
                TargetControl::LeftStickRight => assert!(pad.left_x > 0.5, "{label}: LS Right not active"),
                _ => unreachable!(),
            }
        };

        #[derive(Clone, Copy)]
        struct Case {
            name: &'static str,
            seat: Seat,
            kind: VehicleKind,
            kd: bool,
            cin: bool,
            wheel: bool,
            phone: bool,
            menu: bool,
            map: bool,
            tab_wheel: bool,
            expected_scene: Scene,
        }

        let cases = [
            Case { name: "OnFoot", seat: Seat::None, kind: VehicleKind::None, kd: true, cin: false, wheel: false, phone: false, menu: false, map: false, tab_wheel: false, expected_scene: Scene::OnFoot },
            Case { name: "OnFoot+WheelOpen", seat: Seat::None, kind: VehicleKind::None, kd: true, cin: false, wheel: true, phone: false, menu: false, map: false, tab_wheel: false, expected_scene: Scene::OnFoot },
            Case { name: "Aiming", seat: Seat::None, kind: VehicleKind::None, kd: true, cin: false, wheel: false, phone: false, menu: false, map: false, tab_wheel: false, expected_scene: Scene::Aiming },
            Case { name: "Menu", seat: Seat::None, kind: VehicleKind::None, kd: true, cin: false, wheel: false, phone: false, menu: true, map: false, tab_wheel: false, expected_scene: Scene::Menu },
            Case { name: "Map", seat: Seat::None, kind: VehicleKind::None, kd: true, cin: false, wheel: false, phone: false, menu: true, map: true, tab_wheel: false, expected_scene: Scene::Map },
            Case { name: "Phone", seat: Seat::None, kind: VehicleKind::None, kd: true, cin: false, wheel: false, phone: true, menu: false, map: false, tab_wheel: false, expected_scene: Scene::Phone },
            Case { name: "Passenger", seat: Seat::Passenger, kind: VehicleKind::CarOrLand, kd: true, cin: false, wheel: false, phone: false, menu: false, map: false, tab_wheel: false, expected_scene: Scene::Passenger },
            Case { name: "CarDriver", seat: Seat::Driver, kind: VehicleKind::CarOrLand, kd: true, cin: false, wheel: false, phone: false, menu: false, map: false, tab_wheel: false, expected_scene: Scene::Car },
            Case { name: "CarDriver+Cinematic", seat: Seat::Driver, kind: VehicleKind::CarOrLand, kd: true, cin: true, wheel: false, phone: false, menu: false, map: false, tab_wheel: false, expected_scene: Scene::Car },
            Case { name: "CarQuickSelect", seat: Seat::Driver, kind: VehicleKind::CarOrLand, kd: true, cin: false, wheel: true, phone: false, menu: false, map: false, tab_wheel: false, expected_scene: Scene::CarQuickSelect },
            Case { name: "Car+TabWeaponWheel", seat: Seat::Driver, kind: VehicleKind::CarOrLand, kd: true, cin: false, wheel: true, phone: false, menu: false, map: false, tab_wheel: true, expected_scene: Scene::Car },
            Case { name: "MotorcycleDriver", seat: Seat::Driver, kind: VehicleKind::Motorcycle, kd: true, cin: false, wheel: false, phone: false, menu: false, map: false, tab_wheel: false, expected_scene: Scene::Motorcycle },
            Case { name: "BicycleDriver", seat: Seat::Driver, kind: VehicleKind::Bicycle, kd: true, cin: false, wheel: false, phone: false, menu: false, map: false, tab_wheel: false, expected_scene: Scene::Bicycle },
            Case { name: "BoatDriver", seat: Seat::Driver, kind: VehicleKind::Boat, kd: true, cin: false, wheel: false, phone: false, menu: false, map: false, tab_wheel: false, expected_scene: Scene::Boat },
            Case { name: "AircraftPilot", seat: Seat::AircraftPilot, kind: VehicleKind::Aircraft, kd: true, cin: false, wheel: false, phone: false, menu: false, map: false, tab_wheel: false, expected_scene: Scene::Aircraft },
        ];

        const CHECKED_ICONS: [u32; 20] = [
            4, 5, 6, 7, 12, 13, 14, 15, 16, 25, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39,
        ];

        for c in cases {
            let base_lt = c.expected_scene == Scene::Aiming;
            let ctx = build_control_context(
                &cfg, c.seat, c.kind, c.kd, c.cin, c.wheel, c.phone, c.menu, c.map, base_lt, c.tab_wheel,
            );
            assert_eq!(ctx.scene, c.expected_scene, "{}: unexpected scene", c.name);
            assert_eq!(
                ControlContext::from_u64(ctx.to_u64(), &cfg),
                ctx,
                "{}: ControlContext bit-packing round-trip failed",
                c.name
            );

            for icon_id in CHECKED_ICONS {
                let target = icon_to_target(icon_id);
                if c.menu && matches!(target, TargetControl::LT | TargetControl::RT) {
                    continue;
                }
                let Some(pal_id) = resolve_live_icon_for_ctx(ctx, &cfg, icon_id) else {
                    continue;
                };
                let vk = resolve_effective_vks(ctx, &cfg, target)
                    .into_iter()
                    .next()
                    .unwrap_or_else(|| panic!("{}: icon {icon_id} had no effective vk", c.name));
                assert_eq!(
                    palette_icon_for_vk(vk),
                    Some(pal_id),
                    "{}: icon {icon_id} palette mismatch",
                    c.name
                );

                let (mut keys, mut mb) = vk_to_input(vk);
                if c.expected_scene == Scene::Aiming && (mb & MB_RIGHT) == 0 {
                    mb |= MB_RIGHT;
                }
                let mut tracker = ChordTracker::default();
                if c.tab_wheel {
                    let _ = mnk_pad_from_with_ctx(
                        &cfg, &[ks(0x09)], 0, None, 100, c.seat, c.kind, c.kd, c.cin, false,
                        c.phone, c.menu, c.map, true, true, false, (0.0, 0.0), &mut tracker,
                    );
                    if !keys.iter().any(|k| k.virtual_key == 0x09) {
                        keys.push(ks(0x09));
                    }
                }
                let (pad, actual_ctx) = mnk_pad_from_with_ctx(
                    &cfg, &keys, mb, None, 200, c.seat, c.kind, c.kd, c.cin, c.wheel, c.phone,
                    c.menu, c.map, true, true, false, (0.0, 0.0), &mut tracker,
                );
                if !(c.expected_scene == Scene::OnFoot && target == TargetControl::LT) {
                    assert_eq!(actual_ctx.scene, c.expected_scene, "{}: actual_ctx scene mismatch", c.name);
                }
                check_pad_activates(&pad, target, &format!("{} icon {icon_id} (vk=0x{vk:02X})", c.name));
            }
        }

        // Taxi Passenger explicit checks: B shows C (not G), C triggers B, G/H do nothing.
        let taxi_ctx = build_control_context(
            &cfg, Seat::Passenger, VehicleKind::CarOrLand, true, false, false, false, false, false, false, false,
        );
        assert_eq!(taxi_ctx.scene, Scene::Passenger);
        assert_eq!(resolve_live_icon_for_ctx(taxi_ctx, &cfg, 31), palette_icon_for_vk(b'C'));
        assert_eq!(resolve_live_icon_for_ctx(taxi_ctx, &cfg, 16), palette_icon_for_vk(0x10));
        let mut t = ChordTracker::default();
        let (taxi_c, _) = mnk_pad_from_with_ctx(
            &cfg, &[ks(b'C')], 0, None, 300, Seat::Passenger, VehicleKind::CarOrLand, true, false,
            false, false, false, false, true, true, false, (0.0, 0.0), &mut t,
        );
        assert_ne!(taxi_c.buttons & B, 0, "Passenger pressing C must trigger B");
        let (taxi_gh, _) = mnk_pad_from_with_ctx(
            &cfg, &[ks(b'G'), ks(b'H')], 0, None, 320, Seat::Passenger, VehicleKind::CarOrLand,
            true, false, false, false, false, false, true, true, false, (0.0, 0.0), &mut t,
        );
        assert_eq!(taxi_gh.buttons & B, 0, "Passenger pressing G must NOT trigger B");
        assert_eq!(taxi_gh.buttons & LEFT_STICK, 0, "Passenger pressing H must NOT trigger LS");

        // Phone: icon 31 = C, icon 27 = up/down, pressing Ctrl does NOT trigger B.
        let phone_ctx = ControlContext::for_scene(Scene::Phone, &cfg);
        assert_eq!(resolve_live_icon_for_ctx(phone_ctx, &cfg, 31), palette_icon_for_vk(b'C'));
        assert_eq!(resolve_live_icon_for_ctx(phone_ctx, &cfg, 27), Some(PALETTE_ICON_UP_DOWN));
        let (phone_ctrl, _) = mnk_pad_from_with_ctx(
            &cfg, &[ks(0x11)], 0, None, 340, Seat::None, VehicleKind::None, true, false, false,
            true, false, false, true, true, false, (0.0, 0.0), &mut t,
        );
        assert_eq!(phone_ctrl.buttons & B, 0, "Phone pressing Ctrl must NOT trigger B");

        // OnFoot + WheelOpen: shares Scene::OnFoot ([scene.OnFoot] B = Ctrl).
        let foot_wheel_ctx = build_control_context(
            &cfg, Seat::None, VehicleKind::None, true, false, true, false, false, false, false, false,
        );
        assert_eq!(resolve_live_icon_for_ctx(foot_wheel_ctx, &cfg, 31), palette_icon_for_vk(0x11));
        let (fw_ctrl, _) = mnk_pad_from_with_ctx(
            &cfg, &[ks(0x11)], 0, None, 360, Seat::None, VehicleKind::None, true, false, true,
            false, false, false, true, true, false, (0.0, 0.0), &mut t,
        );
        assert_ne!(fw_ctrl.buttons & B, 0, "OnFoot+WheelOpen shares Scene::OnFoot B = Ctrl");

        // Car + Tab Weapon Wheel: LB = Tab, RB = Q (not LMB!).
        let tab_wheel_ctx = build_control_context(
            &cfg, Seat::Driver, VehicleKind::CarOrLand, true, false, true, false, false, false, false, true,
        );
        assert_eq!(tab_wheel_ctx.scene, Scene::Car);
        assert!(!tab_wheel_ctx.in_car_quick_select);
        assert_eq!(resolve_live_icon_for_ctx(tab_wheel_ctx, &cfg, 34), palette_icon_for_vk(0x09));
        assert_eq!(resolve_live_icon_for_ctx(tab_wheel_ctx, &cfg, 36), palette_icon_for_vk(b'Q'));
    }

    #[test]
    fn stock_controls_example_ini_preserves_upstream_defaults() {
        use larp_core::pad::PadControl as C;
        use larp_game::prompts::palette_icon_for_vk;

        let example = include_str!("../../../../../docs/controls.example.ini");
        let cfg = build_bindings_from_text(example);
        let bound = bound_keys_of(&cfg);

        // Upstream docs/controls.example.ini sets `view = V` and `menu = ESC`;
        // stock defaults and hidden aliases (R->B, Ctrl->LS, Tab->LB, P->Menu, 1..4->Dpad)
        // must remain 100% intact.
        assert_eq!(keys_of(&bound, C::B), vec![b'R', 0x08]);
        assert_eq!(keys_of(&bound, C::LeftStick), vec![0x11]);
        assert_eq!(keys_of(&bound, C::LeftShoulder), vec![0x09, 0x05]);
        assert_eq!(keys_of(&bound, C::View), vec![b'V']);
        assert_eq!(keys_of(&bound, C::Menu), vec![0x1B, b'P', b'M']);
        assert_eq!(keys_of(&bound, C::Right), vec![b'E', 0x27, b'4']);

        assert_eq!(resolve_live_icon_for(Scene::OnFoot, &cfg, 31), palette_icon_for_vk(b'R'));
        assert_eq!(resolve_live_icon_for(Scene::OnFoot, &cfg, 16), palette_icon_for_vk(0x11));
        assert_eq!(resolve_live_icon_for(Scene::OnFoot, &cfg, 34), palette_icon_for_vk(0x09));

        // Holding RMB with docs/controls.example.ini (`aim_key = Z`) must enter Scene::Aiming.
        let mut tracker = ChordTracker::default();
        let (aim_pad, aim_ctx) = mnk_pad_from_with_ctx(
            &cfg,
            &[],
            MB_RIGHT,
            None,
            100,
            crate::vehicle::Seat::None,
            crate::vehicle::VehicleKind::None,
            false,
            false,
            false,
            false,
            false,
            false,
            true,
            true,
            false,
            (0.0, 0.0),
            &mut tracker,
        );
        assert_eq!(aim_ctx.scene, Scene::Aiming);
        assert_eq!(aim_pad.left_trigger, 1.0);

        // `aim_key = none` / `shoot_key = none` unbinds Z/X while keeping RMB/LMB triggers.
        let unbound_trig = build_bindings_from_text("aim_key = none\nshoot_key = none\n");
        assert_eq!(unbound_trig.left_trigger_keys, vec![0x02]);
        assert_eq!(unbound_trig.right_trigger_keys, vec![0x01]);
    }

    #[test]
    fn melee_alias_and_mouse_button_trigger_binds() {
        assert_eq!(parse_vk("Mouse1"), Some(0x01));
        assert_eq!(parse_vk("LMB"), Some(0x01));
        assert_eq!(parse_vk("LEFTMOUSE"), Some(0x01));
        assert_eq!(parse_vk("Mouse2"), Some(0x02));
        assert_eq!(parse_vk("RIGHTMOUSE"), Some(0x02));

        // `melee = Mouse4`: Mouse4 presses X (melee), not the LB fallback.
        let b = build_bindings_from_text("melee = Mouse4\n");
        assert_eq!(
            eval_buttons(&b, Scene::OnFoot, &[], MB_X1, None, false, false, false, true, false, false, false, false),
            X
        );

        // `rt = Mouse4`: Mouse4 is claimed by the trigger, no LB fallback, and LMB is freed.
        let b = build_bindings_from_text("rt = Mouse4\n");
        assert_eq!(b.right_trigger_vk, 0x05);
        assert_eq!(
            eval_buttons(&b, Scene::OnFoot, &[], MB_X1, None, false, false, false, true, false, false, false, false),
            0
        );
        let ctx = ControlContext::for_scene(Scene::OnFoot, &b);
        assert_eq!(resolve_effective_vks(ctx, &b, TargetControl::RT), vec![0x05]);
    }
}
