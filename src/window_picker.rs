//! Target window selection: enumerates shareable macOS windows, prints a diagnostic
//! list, and picks the frontmost app's window (or the first window matching an
//! optional CLI filter).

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

/// Minimum capture surface; smaller windows are toolbars, panels or shadows.
const MIN_WIDTH: u32 = 300;
const MIN_HEIGHT: u32 = 200;

/// Returns `true` when the window is a plausible capture target.
///
/// Deliberately does NOT reject empty titles or display-sized bounds: borderless
/// fullscreen games (Minecraft/LWJGL/SDL) commonly expose an empty title or
/// cover the whole display, and must remain selectable when they belong to the
/// frontmost application.
fn is_suitable(info: &WindowInfo) -> bool {
    !EXCLUDED_APPS.contains(&info.app_name.as_str())
        && info.width >= MIN_WIDTH
        && info.height >= MIN_HEIGHT
}

/// Prints the diagnostic table of all shareable windows.
fn print_windows(windows: &[(Retained<SCWindow>, WindowInfo)]) {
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
}

/// Finds the largest suitable window owned by `target_pid` (the frontmost app).
///
/// This is the default target: whatever the user is looking at right now, so the
/// overlay follows the active application without requiring a CLI filter.
pub fn find_window_by_pid(target_pid: i32) -> Result<(Retained<SCWindow>, WindowInfo), String> {
    if target_pid == 0 {
        return Err("No frontmost application PID available".to_string());
    }

    let windows = ScreenCapture::list_windows()?;
    print_windows(&windows);

    windows
        .into_iter()
        .filter(|(_, info)| info.owner_pid == target_pid && is_suitable(info))
        .max_by_key(|(_, info)| u64::from(info.width) * u64::from(info.height))
        .ok_or_else(|| format!("No suitable window found for PID {}", target_pid))
}

/// Lists all shareable windows, prints them, and returns the first suitable one.
///
/// `filter_arg` is matched case-insensitively against `app_name` and `title`,
/// or exactly against `window_id`. Used only when the user passed an explicit
/// CLI filter; otherwise `find_window_by_pid` targets the frontmost app.
pub fn select_target_window(
    filter_arg: Option<&str>,
) -> Result<(Retained<SCWindow>, WindowInfo), String> {
    let windows = ScreenCapture::list_windows()?;
    print_windows(&windows);

    let filter = filter_arg.map(|s| s.to_lowercase());
    windows
        .into_iter()
        .find(|(_, info)| {
            if !is_suitable(info) {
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
