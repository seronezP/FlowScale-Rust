use std::ffi::c_void;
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
            let _: () = msg_send![ns_window, setLevel: 25isize];
            let behavior: usize = (1 << 0) | (1 << 8);
            let _: () = msg_send![ns_window, setCollectionBehavior: behavior];
            let _: () = msg_send![ns_window, setIgnoresMouseEvents: true];
            let _: () = msg_send![ns_window, setHasShadow: false];
            let _: () = msg_send![ns_window, orderFrontRegardless];
        } else {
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
        let _: () = msg_send![ns_window, setFrame: target_rect, display: true];
    }
}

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
            NSPoint::new(12.0, (view_bounds.size.height - 34.0).max(4.0)),
            NSSize::new(680.0, 24.0),
        );

        let ns_text = NSString::from_str(text);
        let subviews: *mut AnyObject = msg_send![ns_view, subviews];
        let count: usize = msg_send![subviews, count];

        if count > 0 {
            let label: *mut AnyObject = msg_send![subviews, objectAtIndex: 0usize];
            let _: () = msg_send![label, setFrame: hud_rect];
            let _: () = msg_send![label, setStringValue: &*ns_text];
            return;
        }

        let tf_cls = AnyClass::get(c"NSTextField").unwrap();
        let alloc: *mut AnyObject = msg_send![tf_cls, alloc];
        let label: *mut AnyObject = msg_send![alloc, initWithFrame: hud_rect];

        let _: () = msg_send![label, setBezeled: false];
        let _: () = msg_send![label, setDrawsBackground: true];
        let _: () = msg_send![label, setEditable: false];
        let _: () = msg_send![label, setSelectable: false];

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
        if front_pid != target_pid {
            let _: () = msg_send![ns_window, orderOut: std::ptr::null_mut::<AnyObject>()];
            return;
        }
        let _: () = msg_send![ns_window, orderFrontRegardless];
        let (x, y, w, h) = fallback;
        snap_to_sc_rect(window, x, y, w, h);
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
use std::sync::{Mutex, OnceLock};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlobalHotkey {
    ToggleOverlay,
    CycleMode,
    ToggleNeural,
    CycleQuality,
    ToggleSplit,
    Quit,
}

static HOTKEY_QUEUE: OnceLock<Mutex<Vec<GlobalHotkey>>> = OnceLock::new();

fn hotkey_queue() -> &'static Mutex<Vec<GlobalHotkey>> {
    HOTKEY_QUEUE.get_or_init(|| Mutex::new(Vec::new()))
}

pub fn drain_global_hotkeys() -> Vec<GlobalHotkey> {
    let mut q = hotkey_queue().lock().unwrap();
    std::mem::take(&mut *q)
}

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    fn CGEventTapCreate(
        tap: u32,
        place: u32,
        options: u32,
        events_of_interest: u64,
        callback: unsafe extern "C" fn(*mut c_void, u32, *mut c_void, *mut c_void) -> *mut c_void,
        user_info: *mut c_void,
    ) -> *mut c_void;
    fn CGEventGetFlags(event: *mut c_void) -> u64;
    fn CGEventGetIntegerValueField(event: *mut c_void, field: u32) -> i64;
    fn CGEventTapEnable(tap: *mut c_void, enable: bool);
}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFMachPortCreateRunLoopSource(
        allocator: *const c_void,
        port: *mut c_void,
        order: isize,
    ) -> *mut c_void;
    fn CFRunLoopGetMain() -> *mut c_void;
    fn CFRunLoopAddSource(rl: *mut c_void, source: *mut c_void, mode: *const c_void);
    static kCFRunLoopCommonModes: *const c_void;
}

unsafe extern "C" fn event_tap_callback(
    _proxy: *mut c_void,
    event_type: u32,
    event: *mut c_void,
    _user_info: *mut c_void,
) -> *mut c_void {
    // kCGEventKeyDown = 10
    if event_type == 10 && !event.is_null() {
        let flags = unsafe { CGEventGetFlags(event) };
        // kCGEventFlagMaskAlternate (Option key) = 0x00080000
        if (flags & 0x00080000) != 0 {
            // kCGKeyboardEventKeycode = 9
            let keycode = unsafe { CGEventGetIntegerValueField(event, 9) };
            let action = match keycode {
                3 => Some(GlobalHotkey::ToggleOverlay), // Option + F
                49 => Some(GlobalHotkey::CycleMode),    // Option + Space
                45 => Some(GlobalHotkey::ToggleNeural), // Option + N
                12 => Some(GlobalHotkey::CycleQuality), // Option + Q
                9 => Some(GlobalHotkey::ToggleSplit),   // Option + V
                53 => Some(GlobalHotkey::Quit),         // Option + Esc
                _ => None,
            };
            if let Some(cmd) = action {
                if let Ok(mut q) = hotkey_queue().lock() {
                    q.push(cmd);
                }
            }
        }
    }
    event
}

/// Starts a background listen-only CGEventTap for Option + Key hotkeys across all apps
pub fn start_global_hotkeys() {
    unsafe {
        // tap = 0 (kCGHIDEventTap), place = 0 (HeadInsert), options = 1 (ListenOnly), mask = 1 << 10 (KeyDown)
        let tap = CGEventTapCreate(0, 0, 1, 1 << 10, event_tap_callback, std::ptr::null_mut());
        if tap.is_null() {
            eprintln!("Warning: CGEventTapCreate returned null (grant Input Monitoring / Accessibility permission to terminal/app for Option+Key hotkeys).");
            return;
        }
        let source = CFMachPortCreateRunLoopSource(std::ptr::null(), tap, 0);
        let rl = CFRunLoopGetMain();
        CFRunLoopAddSource(rl, source, kCFRunLoopCommonModes);
        CGEventTapEnable(tap, true);
    }
}
