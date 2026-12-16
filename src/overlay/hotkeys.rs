use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlobalHotkey {
    ToggleOverlay,
    CycleMode,
    ToggleNeural,
    CycleQuality,
    ToggleSplit,
    ToggleCap30,
    Quit,
}

static HOTKEY_QUEUE: OnceLock<Mutex<Vec<GlobalHotkey>>> = OnceLock::new();
static HOTKEY_HELD: OnceLock<Mutex<[bool; 7]>> = OnceLock::new();

const HOTKEY_CODES: [u16; 7] = [97, 98, 100, 101, 109, 103, 12];
const HOTKEY_ACTIONS: [GlobalHotkey; 7] = [
    GlobalHotkey::ToggleOverlay, // F6
    GlobalHotkey::CycleMode,     // F7
    GlobalHotkey::ToggleNeural,  // F8
    GlobalHotkey::CycleQuality,  // F9
    GlobalHotkey::ToggleSplit,   // F10
    GlobalHotkey::ToggleCap30,   // F11
    GlobalHotkey::Quit,          // Ctrl + Q
];

fn hotkey_queue() -> &'static Mutex<Vec<GlobalHotkey>> {
    HOTKEY_QUEUE.get_or_init(|| Mutex::new(Vec::new()))
}

fn hotkey_held() -> &'static Mutex<[bool; 7]> {
    HOTKEY_HELD.get_or_init(|| Mutex::new([false; 7]))
}

fn hotkey_index_for_keycode(keycode: i64) -> Option<usize> {
    HOTKEY_CODES.iter().position(|&code| code as i64 == keycode)
}

fn edge_press(idx: usize) {
    if let Ok(mut held) = hotkey_held().lock() {
        if held[idx] {
            return;
        }
        held[idx] = true;
    }
    if let Ok(mut q) = hotkey_queue().lock() {
        q.push(HOTKEY_ACTIONS[idx]);
    }
}

fn edge_release(idx: usize) {
    if let Ok(mut held) = hotkey_held().lock() {
        held[idx] = false;
    }
}

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    fn CGEventSourceKeyState(state_id: i32, key: u16) -> bool;
    fn CGEventSourceFlagsState(state_id: i32) -> u64;
}

pub fn drain_global_hotkeys() -> Vec<GlobalHotkey> {
    for idx in 0..HOTKEY_CODES.len() {
        let code = HOTKEY_CODES[idx];
        let down = unsafe {
            let key_down = CGEventSourceKeyState(0, code) || CGEventSourceKeyState(1, code);
            if idx == HOTKEY_ACTIONS.len() - 1 {
                // Ctrl + Q: require the Control modifier flag.
                let flags = CGEventSourceFlagsState(0) | CGEventSourceFlagsState(1);
                key_down && (flags & 0x00040000) != 0
            } else {
                key_down
            }
        };
        if down {
            edge_press(idx);
        } else {
            edge_release(idx);
        }
    }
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
    // kCGEventKeyDown = 10, kCGEventKeyUp = 11
    if (event_type == 10 || event_type == 11) && !event.is_null() {
        // kCGKeyboardEventKeycode = 9
        let keycode = unsafe { CGEventGetIntegerValueField(event, 9) };
        let Some(idx) = hotkey_index_for_keycode(keycode) else {
            return event;
        };
        if event_type == 11 {
            edge_release(idx);
            return event;
        }
        if idx == HOTKEY_ACTIONS.len() - 1 {
            // kCGEventFlagMaskControl = 0x00040000
            let flags = unsafe { CGEventGetFlags(event) };
            if (flags & 0x00040000) == 0 {
                return event;
            }
        }
        edge_press(idx);
    }
    event
}

/// Starts a background listen-only CGEventTap for F6-F11 and Ctrl+Q hotkeys across all apps
pub fn start_global_hotkeys() {
    unsafe {
        // tap = 0 (kCGHIDEventTap), place = 0 (HeadInsert), options = 1 (ListenOnly), mask = KeyDown | KeyUp
        let tap = CGEventTapCreate(
            0,
            0,
            1,
            (1 << 10) | (1 << 11),
            event_tap_callback,
            std::ptr::null_mut(),
        );
        if tap.is_null() {
            eprintln!("Warning: CGEventTapCreate returned null (grant Input Monitoring / Accessibility permission to terminal/app for F6-F11 and Ctrl+Q hotkeys).");
            return;
        }
        let source = CFMachPortCreateRunLoopSource(std::ptr::null(), tap, 0);
        let rl = CFRunLoopGetMain();
        CFRunLoopAddSource(rl, source, kCFRunLoopCommonModes);
        CGEventTapEnable(tap, true);
    }
}
