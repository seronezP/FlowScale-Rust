//! Application-level domain: persistent settings and HUD telemetry.

pub mod settings;
pub mod telemetry;

pub use settings::{EngineKind, FgMode, FgQuality, PresentMode, Settings, UpscaleMode};
pub use telemetry::Telemetry;
