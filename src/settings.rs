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
            fg_quality: FgQuality::Performance,
            present_mode: PresentMode::VSync,
            upscale_mode: UpscaleMode::Lanczos3,
            fullscreen_scale: true,
            predictive: true,
            artifact_suppression: 0.45,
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
