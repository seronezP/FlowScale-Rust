use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FgMode {
    Off,
    X2,
    X3,
    X4,
    Neural,
    Classic,
}

impl FgMode {
    pub fn factor(self) -> i32 {
        match self {
            FgMode::Off => 1,
            FgMode::X2 => 2,
            FgMode::X3 => 3,
            FgMode::X4 => 4,
            FgMode::Neural => 2,
            FgMode::Classic => 3,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            FgMode::Off => "Off",
            FgMode::X2 => "x2",
            FgMode::X3 => "x3",
            FgMode::X4 => "x4",
            FgMode::Neural => "[NEURAL]",
            FgMode::Classic => "[CLASSIC]",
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
            FgQuality::Performance => (6, 0, 16, false),
            FgQuality::Balanced => (8, 3, 16, true),
            FgQuality::Quality => (10, 4, 16, true),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PresentMode {
    VSync,
    ImmediateTearing,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Settings {
    pub fg_mode: FgMode,
    pub fg_quality: FgQuality,
    pub present_mode: PresentMode,
    pub predictive: bool,
    pub artifact_suppression: f32,
    pub show_hud: bool,
    pub fps_cap: i32,
    /// On macOS we store the target window's CGWindowID instead of Windows HWND
    pub target_window_id: Option<u32>,
    pub target_title: String,
    pub target_app_name: String,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            fg_mode: FgMode::X2,
            fg_quality: FgQuality::Balanced,
            present_mode: PresentMode::VSync,
            predictive: false,
            artifact_suppression: 0.50,
            show_hud: true,
            fps_cap: 0,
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
}
