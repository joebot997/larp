//! Scene-aware input routing types and 6-mode gesture state machine.
//!
//! Each `[scene.<name>]` section in `controls.ini` binds target controls
//! (`A`, `B`, `LeftStickDown`, `DriverHeadlights`, etc.) to `Key[:mode]` entries
//! where `mode` is one of `direct`, `tap`, `long_press`, `double_tap`, `tap_hold`,
//! or `toggle`.

use std::collections::HashMap;

/// Active gameplay / UI scene used for input routing and live button prompts.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Scene {
    OnFoot = 0,
    Aiming = 1,
    Car = 2,
    Motorcycle = 3,
    Bicycle = 4,
    Boat = 5,
    Aircraft = 6,
    Menu = 7,
    Phone = 8,
    CarQuickSelect = 9,
    Map = 10,
    Passenger = 11,
}

impl Scene {
    /// Parses `[scene.<name>]` section header (e.g. `scene.on_foot` -> `Scene::OnFoot`).
    pub fn parse_section(section: &str) -> Option<Self> {
        let name = section
            .trim()
            .strip_prefix("scene.")
            .or_else(|| section.trim().strip_prefix("SCENE."))?;
        match name.trim().to_ascii_lowercase().as_str() {
            "on_foot" | "onfoot" | "foot" => Some(Self::OnFoot),
            "aiming" | "aim" | "combat" => Some(Self::Aiming),
            "car" | "land" | "driving" => Some(Self::Car),
            "motorcycle" | "moto" | "motorbike" => Some(Self::Motorcycle),
            "bicycle" | "bike" | "cycle" => Some(Self::Bicycle),
            "boat" | "water" => Some(Self::Boat),
            "aircraft" | "flight" | "plane" | "heli" => Some(Self::Aircraft),
            "menu" | "pause" | "shop" => Some(Self::Menu),
            "phone" => Some(Self::Phone),
            "car_quick_select" | "carquickselect" | "quick_select" | "quickselect" | "radio" => {
                Some(Self::CarQuickSelect)
            }
            "map" => Some(Self::Map),
            "passenger" | "taxi" | "ride" => Some(Self::Passenger),
            _ => None,
        }
    }

    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Aiming,
            2 => Self::Car,
            3 => Self::Motorcycle,
            4 => Self::Bicycle,
            5 => Self::Boat,
            6 => Self::Aircraft,
            7 => Self::Menu,
            8 => Self::Phone,
            9 => Self::CarQuickSelect,
            10 => Self::Map,
            11 => Self::Passenger,
            _ => Self::OnFoot,
        }
    }
}

/// How a bound key triggers its target control.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TriggerMode {
    /// Held while key is held (default).
    #[default]
    Direct,
    /// Short 80 ms pulse on key-down (never triggers long-press).
    Tap,
    /// Held with a 420 ms floor on key-down (guarantees long-press).
    LongPress,
    /// Rapid double-tap within 320 ms activates while held (+ 120 ms floor).
    DoubleTap,
    /// Quick tap release followed within 320 ms by a >= 220 ms hold activates while held.
    TapHold,
    /// Each press toggles latched state (with a 420 ms minimum hold floor before release).
    Toggle,
}

impl TriggerMode {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "direct" | "hold" | "normal" => Some(Self::Direct),
            "tap" | "short" | "pulse" => Some(Self::Tap),
            "long_press" | "longpress" | "long" => Some(Self::LongPress),
            "double_tap" | "doubletap" | "double" => Some(Self::DoubleTap),
            "tap_hold" | "taphold" | "tap+hold" => Some(Self::TapHold),
            "toggle" | "latch" => Some(Self::Toggle),
            _ => None,
        }
    }
}

/// Target gamepad or driver control that a `[scene.*]` rule drives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TargetControl {
    A,
    B,
    X,
    Y,
    LB,
    RB,
    LS,
    RS,
    Menu,
    View,
    DpadUp,
    DpadDown,
    DpadLeft,
    DpadRight,
    LT,
    RT,
    LeftStickUp,
    LeftStickDown,
    LeftStickLeft,
    LeftStickRight,
    RightStickUp,
    RightStickDown,
    RightStickLeft,
    RightStickRight,
    DriverHorn,
    DriverHeadlights,
    DriverDuck,
}

impl TargetControl {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "a" | "sprint" | "confirm" => Some(Self::A),
            "b" | "reload" | "cancel" => Some(Self::B),
            "x" | "jump" | "melee" => Some(Self::X),
            "y" | "enter_vehicle" => Some(Self::Y),
            "lb" | "left_shoulder" | "leftshoulder" | "weapon_wheel" => Some(Self::LB),
            "rb" | "right_shoulder" | "rightshoulder" | "cover" => Some(Self::RB),
            "ls" | "left_stick" | "leftstick" | "crouch" => Some(Self::LS),
            "rs" | "right_stick" | "rightstick" | "look_behind" => Some(Self::RS),
            "menu" | "start" => Some(Self::Menu),
            "view" | "select" | "back" => Some(Self::View),
            "dpad_up" | "dpadup" | "up" => Some(Self::DpadUp),
            "dpad_down" | "dpaddown" | "down" => Some(Self::DpadDown),
            "dpad_left" | "dpadleft" | "left" => Some(Self::DpadLeft),
            "dpad_right" | "dpadright" | "right" | "interact" => Some(Self::DpadRight),
            "lt" | "left_trigger" | "lefttrigger" | "aim_key" => Some(Self::LT),
            "rt" | "right_trigger" | "righttrigger" | "shoot_key" => Some(Self::RT),
            "left_stick_up" | "leftstickup" | "moveup" | "move_up" => Some(Self::LeftStickUp),
            "left_stick_down" | "leftstickdown" | "movedown" | "move_down" => {
                Some(Self::LeftStickDown)
            }
            "left_stick_left" | "leftstickleft" | "moveleft" | "move_left" => {
                Some(Self::LeftStickLeft)
            }
            "left_stick_right" | "leftstickright" | "moveright" | "move_right" => {
                Some(Self::LeftStickRight)
            }
            "right_stick_up" | "rightstickup" | "lookup" | "look_up" => Some(Self::RightStickUp),
            "right_stick_down" | "rightstickdown" | "lookdown" | "look_down" => {
                Some(Self::RightStickDown)
            }
            "right_stick_left" | "rightstickleft" | "lookleft" | "look_left" => {
                Some(Self::RightStickLeft)
            }
            "right_stick_right" | "rightstickright" | "lookright" | "look_right" => {
                Some(Self::RightStickRight)
            }
            "driver_horn" | "driverhorn" => Some(Self::DriverHorn),
            "driver_headlights" | "driverheadlights" => Some(Self::DriverHeadlights),
            "driver_duck" | "driverduck" => Some(Self::DriverDuck),
            _ => None,
        }
    }
}

/// One target binding rule inside `[scene.<name>]`.
/// An empty `bindings` list means the target was explicitly set to `none` / `unbound`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SceneRule {
    pub target: TargetControl,
    pub bindings: Vec<(u8, TriggerMode)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GestureKey {
    pub scene: Scene,
    pub target: TargetControl,
    pub vk: u8,
    pub mode: TriggerMode,
}

#[derive(Default)]
struct GestureChannel {
    was_down: bool,
    down_since_ms: Option<u64>,
    until_ms: Option<u64>,
    last_tap_ms: Option<u64>,
    double_active: bool,
    tap_hold_armed_until_ms: Option<u64>,
    tap_hold_active: bool,
    latched: bool,
    release_pending: bool,
    latched_since_ms: Option<u64>,
}

impl GestureChannel {
    fn eval(&mut self, held: bool, now_ms: u64, mode: TriggerMode) -> bool {
        let rising = held && !self.was_down;
        let falling = !held && self.was_down;
        if rising {
            self.down_since_ms = Some(now_ms);
        }
        self.was_down = held;

        let active = match mode {
            TriggerMode::Direct => held,
            TriggerMode::Tap => {
                if rising {
                    self.until_ms = Some(now_ms.saturating_add(80));
                }
                self.until_ms.is_some_and(|until| now_ms < until)
            }
            TriggerMode::LongPress => {
                if rising {
                    self.until_ms = Some(now_ms.saturating_add(420));
                }
                let floor = self.until_ms.is_some_and(|until| now_ms < until);
                if !held && !floor {
                    self.until_ms = None;
                }
                held || floor
            }
            TriggerMode::DoubleTap => {
                if rising {
                    let is_second = self
                        .last_tap_ms
                        .is_some_and(|prev| now_ms.saturating_sub(prev) <= 320);
                    if is_second {
                        self.double_active = true;
                        self.until_ms = Some(now_ms.saturating_add(120));
                        self.last_tap_ms = None;
                    } else {
                        self.last_tap_ms = Some(now_ms);
                    }
                }
                if !held {
                    self.double_active = false;
                }
                let floor = self.until_ms.is_some_and(|until| now_ms < until);
                if !held && !floor {
                    self.until_ms = None;
                }
                self.double_active || floor
            }
            TriggerMode::TapHold => {
                if rising {
                    if self
                        .tap_hold_armed_until_ms
                        .is_some_and(|until| now_ms <= until)
                    {
                        self.tap_hold_active = true;
                        self.tap_hold_armed_until_ms = None;
                    }
                }
                if falling {
                    let held_ms = self
                        .down_since_ms
                        .map_or(0, |s| now_ms.saturating_sub(s));
                    if !self.tap_hold_active && held_ms <= 260 {
                        self.tap_hold_armed_until_ms = Some(now_ms.saturating_add(320));
                    }
                    self.tap_hold_active = false;
                }
                if self.tap_hold_active {
                    let held_ms = self
                        .down_since_ms
                        .map_or(0, |s| now_ms.saturating_sub(s));
                    held && held_ms >= 220
                } else {
                    false
                }
            }
            TriggerMode::Toggle => {
                if rising {
                    if self.latched && !self.release_pending {
                        self.release_pending = true;
                    } else {
                        self.latched = true;
                        self.release_pending = false;
                        self.latched_since_ms = Some(now_ms);
                    }
                }
                if self.latched {
                    let floor_met = self
                        .latched_since_ms
                        .is_none_or(|start| now_ms.saturating_sub(start) >= 420);
                    if self.release_pending && floor_met {
                        self.latched = false;
                        self.release_pending = false;
                        self.latched_since_ms = None;
                    }
                }
                self.latched
            }
        };

        if !held {
            self.down_since_ms = None;
        }
        active
    }
}

/// Per-binding gesture state machine shared across frames.
#[derive(Default)]
pub struct GestureTracker {
    channels: HashMap<GestureKey, GestureChannel>,
}

impl GestureTracker {
    pub fn clear(&mut self) {
        self.channels.clear();
    }

    pub fn eval(&mut self, key: GestureKey, held: bool, now_ms: u64) -> bool {
        self.channels
            .entry(key)
            .or_default()
            .eval(held, now_ms, key.mode)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_scenes_triggers_and_targets() {
        assert_eq!(Scene::parse_section("scene.on_foot"), Some(Scene::OnFoot));
        assert_eq!(Scene::parse_section("scene.motorcycle"), Some(Scene::Motorcycle));
        assert_eq!(Scene::parse_section("scene.bicycle"), Some(Scene::Bicycle));
        assert_eq!(
            Scene::parse_section("scene.car_quick_select"),
            Some(Scene::CarQuickSelect)
        );
        assert_eq!(Scene::parse_section("other"), None);

        assert_eq!(TriggerMode::parse(""), Some(TriggerMode::Direct));
        assert_eq!(TriggerMode::parse("tap"), Some(TriggerMode::Tap));
        assert_eq!(TriggerMode::parse("long_press"), Some(TriggerMode::LongPress));
        assert_eq!(TriggerMode::parse("double_tap"), Some(TriggerMode::DoubleTap));
        assert_eq!(TriggerMode::parse("tap_hold"), Some(TriggerMode::TapHold));
        assert_eq!(TriggerMode::parse("toggle"), Some(TriggerMode::Toggle));

        assert_eq!(TargetControl::parse("DriverHeadlights"), Some(TargetControl::DriverHeadlights));
        assert_eq!(TargetControl::parse("LeftStickDown"), Some(TargetControl::LeftStickDown));
        assert_eq!(TargetControl::parse("sprint"), Some(TargetControl::A));
        assert_eq!(TargetControl::parse("jump"), Some(TargetControl::X));
        assert_eq!(TargetControl::parse("reload"), Some(TargetControl::B));
        assert_eq!(TargetControl::parse("crouch"), Some(TargetControl::LS));
        assert_eq!(TargetControl::parse("interact"), Some(TargetControl::DpadRight));
        assert_eq!(TargetControl::parse("back"), Some(TargetControl::View));
    }

    #[test]
    fn gesture_tracker_evaluates_all_six_modes() {
        let mut t = GestureTracker::default();
        let k = |mode| GestureKey {
            scene: Scene::OnFoot,
            target: TargetControl::B,
            vk: b'C',
            mode,
        };

        // Direct
        assert!(t.eval(k(TriggerMode::Direct), true, 10));
        assert!(!t.eval(k(TriggerMode::Direct), false, 20));

        // Tap: 80 ms pulse even if held longer
        assert!(t.eval(k(TriggerMode::Tap), true, 100));
        assert!(t.eval(k(TriggerMode::Tap), true, 170));
        assert!(!t.eval(k(TriggerMode::Tap), true, 185));

        // LongPress: >= 420 ms floor even after short release
        assert!(t.eval(k(TriggerMode::LongPress), true, 200));
        assert!(t.eval(k(TriggerMode::LongPress), false, 500));
        assert!(!t.eval(k(TriggerMode::LongPress), false, 630));

        // DoubleTap
        assert!(!t.eval(k(TriggerMode::DoubleTap), true, 1000));
        assert!(!t.eval(k(TriggerMode::DoubleTap), false, 1050));
        assert!(t.eval(k(TriggerMode::DoubleTap), true, 1180));
        assert!(t.eval(k(TriggerMode::DoubleTap), true, 1250));
        assert!(t.eval(k(TriggerMode::DoubleTap), false, 1260));
        assert!(!t.eval(k(TriggerMode::DoubleTap), false, 1310));

        // TapHold: quick tap then hold >= 220 ms
        assert!(!t.eval(k(TriggerMode::TapHold), true, 2000));
        assert!(!t.eval(k(TriggerMode::TapHold), false, 2100));
        assert!(!t.eval(k(TriggerMode::TapHold), true, 2250));
        assert!(!t.eval(k(TriggerMode::TapHold), true, 2400));
        assert!(t.eval(k(TriggerMode::TapHold), true, 2480));
        assert!(!t.eval(k(TriggerMode::TapHold), false, 2500));

        // Toggle: latches across 420 ms floor, second press releases
        assert!(t.eval(k(TriggerMode::Toggle), true, 3000));
        assert!(t.eval(k(TriggerMode::Toggle), false, 3050));
        assert!(t.eval(k(TriggerMode::Toggle), true, 3200));
        assert!(t.eval(k(TriggerMode::Toggle), false, 3250));
        assert!(!t.eval(k(TriggerMode::Toggle), false, 3430));
    }
}
