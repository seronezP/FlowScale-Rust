//! Screen capture domain: zero-copy ScreenCaptureKit stream and target window selection.

pub mod stream;
pub mod window_picker;

pub use stream::{CapturedFrame, ScreenCapture, WindowInfo};
