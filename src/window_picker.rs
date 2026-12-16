//! Target window selection: enumerates shareable macOS windows, prints a diagnostic
//! list, and picks the first window matching the optional CLI filter.

use objc2::rc::Retained;
use objc2_screen_capture_kit::SCWindow;

use crate::capture::{ScreenCapture, WindowInfo};

/// Apps that are never valid capture targets (system UI, our own overlay, dev tools).
const EXCLUDED_APPS: &[&str] = &[
    "flowscale-macos",
    "Finder",
    "Zed",
    "Terminal",
    "Spotlight",
    "Dock",
    "Window Server",
    "Центр уведомлений",
    "Control Center",
];

/// Lists all shareable windows, prints them, and returns the first suitable one.
///
/// `filter_arg` is matched case-insensitively against `app_name` and `title`,
/// or exactly against `window_id`.
pub fn select_target_window(
    filter_arg: Option<&str>,
) -> Result<(Retained<SCWindow>, WindowInfo), String> {
    let windows = ScreenCapture::list_windows()?;

    println!("=== Available Windows ===");
    for (i, (_, info)) in windows.iter().enumerate() {
        println!(
            "[{}] ID={} | {} — '{}' ({}x{} at {:.0},{:.0})",
            i,
            info.window_id,
            info.app_name,
            info.title,
            info.width,
            info.height,
            info.x,
            info.y
        );
    }

    let filter = filter_arg.map(|s| s.to_lowercase());
    windows
        .into_iter()
        .find(|(_, info)| {
            if EXCLUDED_APPS.contains(&info.app_name.as_str())
                || info.width < 300
                || info.height < 200
            {
                return false;
            }
            if let Some(ref f) = filter {
                info.app_name.to_lowercase().contains(f)
                    || info.title.to_lowercase().contains(f)
                    || info.window_id.to_string() == *f
            } else {
                true
            }
        })
        .ok_or_else(|| "No suitable target window found".to_string())
}
