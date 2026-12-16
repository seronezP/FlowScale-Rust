//! Application-level domain: persistent settings and HUD telemetry.

pub mod settings;
pub mod telemetry;

pub use settings::{FgMode, FgQuality, PresentMode, Settings, UpscaleMode};
pub use telemetry::Telemetry;
