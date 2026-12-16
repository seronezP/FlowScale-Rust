//! Rendering domain: overlay presentation, MetalFX spatial upscaling, and the
//! Lanczos-3 compute fallback.

pub mod metalfx;
pub mod presenter;

pub use presenter::Presenter;
