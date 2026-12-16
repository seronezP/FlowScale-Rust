use std::ffi::c_void;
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
