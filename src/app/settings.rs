use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FgMode {
    Off,
    X2,
    X3,
    X4,
}

impl FgMode {
    pub fn factor(self) -> i32 {
        match self {
            FgMode::Off => 1,
            FgMode::X2 => 2,
            FgMode::X3 => 3,
            FgMode::X4 => 4,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            FgMode::Off => "Off",
            FgMode::X2 => "x2",
            FgMode::X3 => "x3",
            FgMode::X4 => "x4",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FgQuality {
    Performance,
    Balanced,
    Quality,
}

impl FgQuality {
    pub fn name(self) -> &'static str {
        match self {
            FgQuality::Performance => "Performance",
            FgQuality::Balanced => "Balanced",
            FgQuality::Quality => "Quality",
        }
    }

    /// Returns (coarse_r, refine_r, grid_step, use_refine) from the preset table
    pub fn params(self) -> (i32, i32, i32, bool) {
        match self {
            FgQuality::Performance => (6, 2, 8, false),
            FgQuality::Balanced => (8, 3, 8, true),
            FgQuality::Quality => (10, 4, 8, true),
        }
    }
}

/// Frame-generation engine selected by the user (F8 / Control Panel).
///
/// F8 cycles `VT -> CLASSIC -> NEURAL`. `VT` maps to Apple's VideoToolbox
/// low-latency frame interpolation processor (`APPLE_VT`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EngineKind {
    Vt,
    Classic,
    Neural,
}

/// Stage 2 terminology alias for [`EngineKind`].
pub type EngineMode = EngineKind;

impl EngineKind {
    /// Alias matching `EngineMode::VideoToolbox`; the HUD tag is `"VT"`.
    #[allow(non_upper_case_globals)]
    pub const VideoToolbox: Self = Self::Vt;

    /// Short HUD tag.
    pub fn name(self) -> &'static str {
        match self {
            EngineKind::Vt => "VT",
            EngineKind::Classic => "CLASSIC",
            EngineKind::Neural => "NEURAL",
        }
    }

    /// HUD badge: `VT*` (or `NEURAL*`) marks an engine that is selected in the
    /// UI but is falling back internally to CLASSIC (e.g. VT on older macOS).
    pub fn badge(self, fallback_to_classic: bool) -> &'static str {
        match self {
            EngineKind::Vt if fallback_to_classic => "VT*",
            EngineKind::Vt => "VT",
            EngineKind::Classic => "CLASSIC",
            EngineKind::Neural if fallback_to_classic => "NEURAL*",
            EngineKind::Neural => "NEURAL",
        }
    }

    /// Next engine in the F8 cycle order: VT -> CLASSIC -> NEURAL -> VT.
    pub fn next(self) -> Self {
        match self {
            EngineKind::Vt => EngineKind::Classic,
            EngineKind::Classic => EngineKind::Neural,
            EngineKind::Neural => EngineKind::Vt,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PresentMode {
    VSync,
    ImmediateTearing,
}

/// Spatial upscaling mode applied before presentation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum UpscaleMode {
    Off,
    Lanczos3,
}

impl UpscaleMode {
    pub fn name(self) -> &'static str {
        match self {
            UpscaleMode::Off => "Off",
            UpscaleMode::Lanczos3 => "Lanczos-3",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Settings {
    pub fg_mode: FgMode,
    pub fg_quality: FgQuality,
    pub present_mode: PresentMode,
    /// Spatial upscaler applied before presentation (Lossless Scaling style).
    pub upscale_mode: UpscaleMode,
    /// Stretch the overlay to the primary screen and upscale the captured window into it.
    pub fullscreen_scale: bool,
    pub predictive: bool,
    pub artifact_suppression: f32,
    pub show_hud: bool,
    pub hud_compact: bool,
    /// Source FPS cap: `0` = uncapped, otherwise the maximum accepted source
    /// frame rate (`30`, `40`, `60`, `90`, `120`).
    pub fps_cap: u32,
    /// Global activation hotkey virtual keycode (default `97` = `F6`).
    #[serde(default = "default_activation_keycode")]
    pub activation_keycode: u16,
    /// Required modifier flags for the activation hotkey (`0` = none).
    #[serde(default)]
    pub activation_modifiers: u64,
    /// On macOS we store the target window's CGWindowID instead of Windows HWND
    pub target_window_id: Option<u32>,
    pub target_title: String,
    pub target_app_name: String,
}

fn default_activation_keycode() -> u16 {
    97 // kVK_F6
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            fg_mode: FgMode::X2,
            fg_quality: FgQuality::Performance,
            present_mode: PresentMode::VSync,
            upscale_mode: UpscaleMode::Lanczos3,
            fullscreen_scale: false,
            predictive: true,
            artifact_suppression: 0.45,
            show_hud: true,
            hud_compact: false,
            fps_cap: 0,
            activation_keycode: default_activation_keycode(),
            activation_modifiers: 0,
            target_window_id: None,
            target_title: String::new(),
            target_app_name: String::new(),
        }
    }
}

impl Settings {
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    pub fn from_json(text: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(text)
    }

    /// Human-readable label for the configured activation hotkey.
    pub fn activation_hotkey_label(&self) -> String {
        keycode_display_name(self.activation_keycode, self.activation_modifiers)
    }
}

/// Returns a human-readable name for a macOS virtual keycode plus modifier
/// flags, e.g. `"F6"`, `"Option+G"` or `"Ctrl+Space"`.
pub fn keycode_display_name(keycode: u16, modifiers: u64) -> String {
    let mut parts: Vec<&str> = Vec::new();
    if modifiers & 0x0004_0000 != 0 {
        parts.push("Ctrl");
    }
    if modifiers & 0x0008_0000 != 0 {
        parts.push("Option");
    }
    if modifiers & 0x0002_0000 != 0 {
        parts.push("Shift");
    }
    if modifiers & 0x0010_0000 != 0 {
        parts.push("Cmd");
    }

    let key = keycode_name(keycode);
    if parts.is_empty() {
        key
    } else {
        format!("{}+{}", parts.join("+"), key)
    }
}

fn keycode_name(keycode: u16) -> String {
    let name = match keycode {
        0 => "A",
        1 => "S",
        2 => "D",
        3 => "F",
        4 => "H",
        5 => "G",
        6 => "Z",
        7 => "X",
        8 => "C",
        9 => "V",
        11 => "B",
        12 => "Q",
        13 => "W",
        14 => "E",
        15 => "R",
        16 => "Y",
        17 => "T",
        18 => "1",
        19 => "2",
        20 => "3",
        21 => "4",
        22 => "6",
        23 => "5",
        24 => "=",
        25 => "9",
        26 => "7",
        27 => "-",
        28 => "8",
        29 => "0",
        30 => "]",
        31 => "O",
        32 => "U",
        33 => "[",
        34 => "I",
        35 => "P",
        36 => "Return",
        37 => "L",
        38 => "J",
        39 => "'",
        40 => "K",
        41 => ";",
        42 => "\\",
        43 => ",",
        44 => "/",
        45 => "N",
        46 => "M",
        47 => ".",
        48 => "Tab",
        49 => "Space",
        50 => "`",
        51 => "Delete",
        53 => "Escape",
        54 => "Right Cmd",
        55 => "Cmd",
        56 => "Shift",
        57 => "Caps Lock",
        58 => "Option",
        59 => "Ctrl",
        60 => "Right Shift",
        61 => "Right Option",
        62 => "Right Ctrl",
        63 => "Fn",
        64 => "F17",
        65 => "Keypad .",
        67 => "Keypad *",
        69 => "Keypad +",
        71 => "Keypad Clear",
        75 => "Keypad /",
        76 => "Keypad Enter",
        78 => "Keypad -",
        79 => "F18",
        80 => "F19",
        81 => "Keypad =",
        82 => "Keypad 0",
        83 => "Keypad 1",
        84 => "Keypad 2",
        85 => "Keypad 3",
        86 => "Keypad 4",
        87 => "Keypad 5",
        88 => "Keypad 6",
        89 => "Keypad 7",
        91 => "Keypad 8",
        92 => "Keypad 9",
        96 => "F5",
        97 => "F6",
        98 => "F7",
        99 => "F3",
        100 => "F8",
        101 => "F9",
        103 => "F11",
        105 => "F13",
        106 => "F16",
        107 => "F14",
        109 => "F10",
        111 => "F12",
        113 => "F15",
        114 => "Help",
        115 => "Home",
        116 => "Page Up",
        117 => "Forward Delete",
        118 => "F4",
        119 => "End",
        120 => "F2",
        121 => "Page Down",
        122 => "F1",
        123 => "Left",
        124 => "Right",
        125 => "Down",
        126 => "Up",
        _ => return format!("Key{}", keycode),
    };
    name.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_engine_mode_cycle_order() {
        assert_eq!(EngineMode::VideoToolbox, EngineKind::Vt);
        assert_eq!(EngineMode::VideoToolbox.name(), "VT");
        assert_eq!(EngineKind::Classic.name(), "CLASSIC");
        assert_eq!(EngineKind::Neural.name(), "NEURAL");

        assert_eq!(EngineKind::Vt.next(), EngineKind::Classic);
        assert_eq!(EngineKind::Classic.next(), EngineKind::Neural);
        assert_eq!(EngineKind::Neural.next(), EngineKind::Vt);
    }

    #[test]
    fn test_engine_badge_fallback_marker() {
        assert_eq!(EngineKind::Vt.badge(false), "VT");
        assert_eq!(EngineKind::Vt.badge(true), "VT*");
        assert_eq!(EngineKind::Classic.badge(false), "CLASSIC");
        assert_eq!(EngineKind::Neural.badge(false), "NEURAL");
        assert_eq!(EngineKind::Neural.badge(true), "NEURAL*");
    }

    #[test]
    fn test_keycode_display_name() {
        assert_eq!(keycode_display_name(97, 0), "F6");
        assert_eq!(keycode_display_name(122, 0), "F1");
        assert_eq!(keycode_display_name(5, 0x0008_0000), "Option+G");
        assert_eq!(keycode_display_name(49, 0x0004_0000), "Ctrl+Space");
        assert_eq!(
            keycode_display_name(0, 0x0004_0000 | 0x0002_0000),
            "Ctrl+Shift+A"
        );
    }

    #[test]
    fn test_settings_defaults_activation_hotkey() {
        let settings = Settings::default();
        assert_eq!(settings.fps_cap, 0);
        assert_eq!(settings.activation_keycode, 97);
        assert_eq!(settings.activation_modifiers, 0);
        assert_eq!(settings.activation_hotkey_label(), "F6");
    }
}
