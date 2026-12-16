use objc2::msg_send;
use objc2::runtime::{AnyClass, AnyObject};
use objc2_foundation::{NSPoint, NSRect, NSSize, NSString};
use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use winit::window::Window;

pub fn set_native_overlay(window: &Window, enabled: bool) {
    let Ok(handle) = window.window_handle() else {
        return;
    };
    let RawWindowHandle::AppKit(appkit) = handle.as_raw() else {
        return;
    };
    unsafe {
        let ns_view = appkit.ns_view.as_ptr() as *mut AnyObject;
        let ns_window: *mut AnyObject = msg_send![ns_view, window];
        if ns_window.is_null() {
            return;
        }
        if enabled {
            // Use CGShieldingWindowLevel (1000) so fullscreen OpenGL/Metal games
            // cannot cover the overlay when the left mouse button is clicked.
            let _: () = msg_send![ns_window, setLevel: 1000isize];
            // Never let macOS auto-hide the overlay when another app becomes key.
            let _: () = msg_send![ns_window, setHidesOnDeactivate: false];
            // CanJoinAllSpaces | Stationary | FullScreenAuxiliary
            let behavior: usize = (1usize << 0) | (1usize << 4) | (1usize << 8);
            let _: () = msg_send![ns_window, setCollectionBehavior: behavior];
            let _: () = msg_send![ns_window, setIgnoresMouseEvents: true];
            let _: () = msg_send![ns_window, setHasShadow: false];
            let _: () = msg_send![ns_window, orderFrontRegardless];
        } else {
            let _: () = msg_send![ns_window, setHidesOnDeactivate: false];
            let _: () = msg_send![ns_window, setIgnoresMouseEvents: false];
            let _: () = msg_send![ns_window, setLevel: 0isize];
            let _: () = msg_send![ns_window, setCollectionBehavior: 0usize];
            let _: () = msg_send![ns_window, setHasShadow: true];
        }
    }
}

pub fn snap_to_sc_rect(window: &Window, sc_x: f64, sc_y: f64, sc_w: f64, sc_h: f64) {
    let Ok(handle) = window.window_handle() else {
        return;
    };
    let RawWindowHandle::AppKit(appkit) = handle.as_raw() else {
        return;
    };
    unsafe {
        let ns_view = appkit.ns_view.as_ptr() as *mut AnyObject;
        let ns_window: *mut AnyObject = msg_send![ns_view, window];
        if ns_window.is_null() {
            return;
        }
        let screen_cls = AnyClass::get(c"NSScreen").unwrap();
        let screens: *mut AnyObject = msg_send![screen_cls, screens];
        let count: usize = msg_send![screens, count];
        let primary_height = if count > 0 {
            let first: *mut AnyObject = msg_send![screens, objectAtIndex: 0usize];
            let frame: NSRect = msg_send![first, frame];
            frame.size.height
        } else {
            900.0
        };
        let cocoa_y = primary_height - (sc_y + sc_h);
        let target_rect = NSRect::new(
            NSPoint::new(sc_x, cocoa_y),
            NSSize::new(sc_w.max(1.0), sc_h.max(1.0)),
        );
        let _: () = msg_send![ns_window, setFrame: target_rect, display: false];
        let content: *mut AnyObject = msg_send![ns_window, contentView];
        if !content.is_null() {
            let bounds: NSRect = msg_send![ns_window, bounds];
            let _: () = msg_send![content, setFrame: bounds];
        }
    }
}

const HUD_LABEL_TAG: isize = 0x48554431; // 'HUD1'

pub fn update_hud_text(window: &Window, text: &str) {
    let Ok(handle) = window.window_handle() else {
        return;
    };
    let RawWindowHandle::AppKit(appkit) = handle.as_raw() else {
        return;
    };

    unsafe {
        let ns_view = appkit.ns_view.as_ptr() as *mut AnyObject;
        let view_bounds: NSRect = msg_send![ns_view, bounds];
        let hud_rect = NSRect::new(
            NSPoint::new(12.0, (view_bounds.size.height - 54.0).max(4.0)),
            NSSize::new(780.0, 44.0),
        );

        let ns_text = NSString::from_str(text);
        let subviews: *mut AnyObject = msg_send![ns_view, subviews];
        let count: usize = msg_send![subviews, count];

        for i in 0..count {
            let subview: *mut AnyObject = msg_send![subviews, objectAtIndex: i];
            let tag: isize = msg_send![subview, tag];
            if tag == HUD_LABEL_TAG {
                let _: () = msg_send![subview, setFrame: hud_rect];
                let _: () = msg_send![subview, setStringValue: &*ns_text];
                let _: () = msg_send![subview, setHidden: false];
                return;
            }
        }

        let tf_cls = AnyClass::get(c"NSTextField").unwrap();
        let alloc: *mut AnyObject = msg_send![tf_cls, alloc];
        let label: *mut AnyObject = msg_send![alloc, initWithFrame: hud_rect];

        let _: () = msg_send![label, setTag: HUD_LABEL_TAG];
        let _: () = msg_send![label, setBezeled: false];
        let _: () = msg_send![label, setDrawsBackground: true];
        let _: () = msg_send![label, setEditable: false];
        let _: () = msg_send![label, setSelectable: false];
        let cell: *mut AnyObject = msg_send![label, cell];
        let _: () = msg_send![cell, setWraps: true];

        let color_cls = AnyClass::get(c"NSColor").unwrap();
        let bg: *mut AnyObject = msg_send![color_cls, colorWithRed: 0.05f64, green: 0.05f64, blue: 0.08f64, alpha: 0.72f64];
        let fg: *mut AnyObject = msg_send![color_cls, whiteColor];
        let _: () = msg_send![label, setBackgroundColor: bg];
        let _: () = msg_send![label, setTextColor: fg];

        let font_cls = AnyClass::get(c"NSFont").unwrap();
        let font: *mut AnyObject =
            msg_send![font_cls, monospacedSystemFontOfSize: 12.0f64, weight: 0.4f64];
        let _: () = msg_send![label, setFont: font];
        let _: () = msg_send![label, setStringValue: &*ns_text];

        let _: () = msg_send![ns_view, addSubview: label];
    }
}

/// Shows or hides the telemetry HUD label without touching the Control Panel.
pub fn set_hud_visible(window: &Window, visible: bool) {
    let Ok(handle) = window.window_handle() else {
        return;
    };
    let RawWindowHandle::AppKit(appkit) = handle.as_raw() else {
        return;
    };
    unsafe {
        let ns_view = appkit.ns_view.as_ptr() as *mut AnyObject;
        let subviews: *mut AnyObject = msg_send![ns_view, subviews];
        let count: usize = msg_send![subviews, count];
        for i in 0..count {
            let subview: *mut AnyObject = msg_send![subviews, objectAtIndex: i];
            let tag: isize = msg_send![subview, tag];
            if tag == HUD_LABEL_TAG {
                let _: () = msg_send![subview, setHidden: !visible];
            }
        }
    }
}

/// Brings a window back to the front and makes it key (used when stopping
/// capture after the overlay was hidden by Cmd+Tab auto-hide).
pub fn show_window_front(window: &Window) {
    let Ok(handle) = window.window_handle() else {
        return;
    };
    let RawWindowHandle::AppKit(appkit) = handle.as_raw() else {
        return;
    };
    unsafe {
        let ns_view = appkit.ns_view.as_ptr() as *mut AnyObject;
        let ns_window: *mut AnyObject = msg_send![ns_view, window];
        if ns_window.is_null() {
            return;
        }
        if let Some(ns_app_cls) = AnyClass::get(c"NSApplication") {
            let ns_app: *mut AnyObject = msg_send![ns_app_cls, sharedApplication];
            if !ns_app.is_null() {
                let _: () = msg_send![ns_app, activateIgnoringOtherApps: true];
            }
        }
        let _: () = msg_send![ns_window, orderFrontRegardless];
        let _: () = msg_send![ns_window, makeKeyAndOrderFront: std::ptr::null_mut::<AnyObject>()];
    }
}

pub fn hide_from_dock() {
    unsafe {
        let ns_app_cls = AnyClass::get(c"NSApplication").unwrap();
        let ns_app: *mut AnyObject = msg_send![ns_app_cls, sharedApplication];
        let _: () = msg_send![ns_app, setActivationPolicy: 1isize];
    }
}

pub fn sync_overlay_with_target(
    window: &Window,
    _window_id: u32,
    target_pid: i32,
    fallback: (f64, f64, f64, f64),
) {
    let Ok(handle) = window.window_handle() else {
        return;
    };
    let RawWindowHandle::AppKit(appkit) = handle.as_raw() else {
        return;
    };

    unsafe {
        let ns_view = appkit.ns_view.as_ptr() as *mut AnyObject;
        let ns_window: *mut AnyObject = msg_send![ns_view, window];
        if ns_window.is_null() {
            return;
        }

        let front_pid = frontmost_pid();
        let self_pid = std::process::id() as i32;
        let visible: bool = msg_send![ns_window, isVisible];
        if front_pid == target_pid {
            if !visible {
                let _: () = msg_send![ns_window, orderFrontRegardless];
            }
            let (x, y, w, h) = fallback;
            snap_to_sc_rect(window, x, y, w, h);
        } else if front_pid != self_pid {
            if visible {
                let _: () = msg_send![ns_window, orderOut: std::ptr::null_mut::<AnyObject>()];
            }
        }
    }
}

/// Bounds of the primary display in ScreenCaptureKit coordinates (top-left origin).
///
/// For the primary screen the AppKit frame origin is already `(0, 0)` and its
/// height equals the reference height, so no Y flip is required.
pub fn primary_screen_bounds() -> (f64, f64, f64, f64) {
    unsafe {
        let Some(screen_cls) = AnyClass::get(c"NSScreen") else {
            return (0.0, 0.0, 1920.0, 1080.0);
        };
        let main: *mut AnyObject = msg_send![screen_cls, mainScreen];
        let screen = if main.is_null() {
            let screens: *mut AnyObject = msg_send![screen_cls, screens];
            if screens.is_null() {
                return (0.0, 0.0, 1920.0, 1080.0);
            }
            let count: usize = msg_send![screens, count];
            if count == 0 {
                return (0.0, 0.0, 1920.0, 1080.0);
            }
            let first: *mut AnyObject = msg_send![screens, objectAtIndex: 0usize];
            first
        } else {
            main
        };
        if screen.is_null() {
            return (0.0, 0.0, 1920.0, 1080.0);
        }
        let frame: NSRect = msg_send![screen, frame];
        (0.0, 0.0, frame.size.width, frame.size.height)
    }
}

pub fn frontmost_pid() -> i32 {
    unsafe {
        let Some(ws_cls) = AnyClass::get(c"NSWorkspace") else {
            return 0;
        };
        let ws: *mut AnyObject = msg_send![ws_cls, sharedWorkspace];
        if ws.is_null() {
            return 0;
        }
        let app: *mut AnyObject = msg_send![ws, frontmostApplication];
        if app.is_null() {
            return 0;
        }
        msg_send![app, processIdentifier]
    }
}
