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
            fullscreen_scale: false,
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
}
