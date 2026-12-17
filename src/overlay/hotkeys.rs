use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlobalHotkey {
    ToggleOverlay,
    CycleMode,
    ToggleNeural,
    CycleQuality,
    ToggleHudCompact,
    ToggleCap30,
    Quit,
}

static HOTKEY_QUEUE: OnceLock<Mutex<Vec<GlobalHotkey>>> = OnceLock::new();
static HOTKEY_HELD: OnceLock<Mutex<[bool; 7]>> = OnceLock::new();

/// Index 0 is the user-configurable activation hotkey. Indices 1..=5 are the
/// fixed F7..F11 shortcuts and index 6 is Ctrl+Q.
const FIXED_CODES: [u16; 6] = [98, 100, 101, 109, 103, 12];
const FIXED_ACTIONS: [GlobalHotkey; 6] = [
    GlobalHotkey::CycleMode,        // F7
    GlobalHotkey::ToggleNeural,     // F8
    GlobalHotkey::CycleQuality,     // F9
    GlobalHotkey::ToggleHudCompact, // F10
    GlobalHotkey::ToggleCap30,      // F11
    GlobalHotkey::Quit,             // Ctrl + Q
];

const FLAG_SHIFT: u64 = 0x0002_0000;
const FLAG_CONTROL: u64 = 0x0004_0000;
const FLAG_OPTION: u64 = 0x0008_0000;
const FLAG_COMMAND: u64 = 0x0010_0000;
const MODIFIER_MASK: u64 = FLAG_SHIFT | FLAG_CONTROL | FLAG_OPTION | FLAG_COMMAND;

/// User-configurable activation hotkey (default `97` = `F6`).
static ACTIVATION_KEYCODE: AtomicU16 = AtomicU16::new(97);
static ACTIVATION_MODIFIERS: AtomicU64 = AtomicU64::new(0);

/// Hotkey recording state. While recording, the next key down becomes the new
/// activation hotkey and normal hotkey dispatch is suppressed.
static RECORDING: AtomicBool = AtomicBool::new(false);
static RECORDED_HOTKEY: OnceLock<Mutex<Option<(u16, u64)>>> = OnceLock::new();
static RECORDING_BASELINE: OnceLock<Mutex<Vec<u16>>> = OnceLock::new();

fn hotkey_queue() -> &'static Mutex<Vec<GlobalHotkey>> {
    HOTKEY_QUEUE.get_or_init(|| Mutex::new(Vec::new()))
}

fn hotkey_held() -> &'static Mutex<[bool; 7]> {
    HOTKEY_HELD.get_or_init(|| Mutex::new([false; 7]))
}

fn recorded_hotkey() -> &'static Mutex<Option<(u16, u64)>> {
    RECORDED_HOTKEY.get_or_init(|| Mutex::new(None))
}

fn recording_baseline() -> &'static Mutex<Vec<u16>> {
    RECORDING_BASELINE.get_or_init(|| Mutex::new(Vec::new()))
}

fn modifiers_match(flags: u64, required: u64) -> bool {
    required == 0 || (flags & required) == required
}

fn is_modifier_keycode(keycode: u16) -> bool {
    matches!(keycode, 54 | 55 | 56 | 57 | 58 | 59 | 60 | 61 | 62 | 63)
}

fn hotkey_index_for_keycode(keycode: i64, flags: u64) -> Option<usize> {
    let activation_code = ACTIVATION_KEYCODE.load(Ordering::Relaxed) as i64;
    let activation_mods = ACTIVATION_MODIFIERS.load(Ordering::Relaxed);
    if keycode == activation_code && modifiers_match(flags, activation_mods) {
        return Some(0);
    }
    FIXED_CODES
        .iter()
        .position(|&code| code as i64 == keycode)
        .map(|idx| idx + 1)
}

/// Marks the freshly recorded key as held so the same physical press cannot
/// immediately fire the (newly assigned) activation hotkey or a fixed hotkey.
fn mark_key_held(keycode: u16) {
    if let Ok(mut held) = hotkey_held().lock() {
        held[0] = true;
        if let Some(idx) = FIXED_CODES.iter().position(|&code| code == keycode) {
            held[idx + 1] = true;
        }
    }
}

fn edge_press(idx: usize) {
    if let Ok(mut held) = hotkey_held().lock() {
        if held[idx] {
            return;
        }
        held[idx] = true;
    }
    let action = if idx == 0 {
        GlobalHotkey::ToggleOverlay
    } else {
        FIXED_ACTIONS[idx - 1]
    };
    if let Ok(mut q) = hotkey_queue().lock() {
        q.push(action);
    }
}

fn edge_release(idx: usize) {
    if let Ok(mut held) = hotkey_held().lock() {
        held[idx] = false;
    }
}

/// Updates the global activation hotkey. `modifiers` is a CGEventFlags mask.
pub fn set_activation_hotkey(keycode: u16, modifiers: u64) {
    ACTIVATION_KEYCODE.store(keycode, Ordering::Relaxed);
    ACTIVATION_MODIFIERS.store(modifiers & MODIFIER_MASK, Ordering::Relaxed);
}

/// Returns the currently configured `(keycode, modifiers)` pair.
pub fn activation_hotkey() -> (u16, u64) {
    (
        ACTIVATION_KEYCODE.load(Ordering::Relaxed),
        ACTIVATION_MODIFIERS.load(Ordering::Relaxed),
    )
}

/// `true` while the Control Panel is waiting for the next key press.
pub fn is_recording_hotkey() -> bool {
    RECORDING.load(Ordering::Relaxed)
}

/// Begins capturing the next key press as the activation hotkey. The event tap
/// performs the actual capture; `poll_recorded_hotkey` also includes a
/// `CGEventSourceKeyState` fallback for setups where the tap is unavailable.
pub fn start_recording_hotkey() {
    if let Ok(mut slot) = recorded_hotkey().lock() {
        *slot = None;
    }
    let mut baseline = Vec::new();
    unsafe {
        for code in 0u16..=127 {
            if is_modifier_keycode(code) {
                continue;
            }
            if CGEventSourceKeyState(0, code) || CGEventSourceKeyState(1, code) {
                baseline.push(code);
            }
        }
    }
    if let Ok(mut b) = recording_baseline().lock() {
        *b = baseline;
    }
    RECORDING.store(true, Ordering::Relaxed);
    println!("Hotkey recording: press any key...");
}

/// Returns the newly recorded activation hotkey once, if one is available.
pub fn poll_recorded_hotkey() -> Option<(u16, u64)> {
    if let Ok(mut slot) = recorded_hotkey().lock() {
        if let Some(hotkey) = slot.take() {
            return Some(hotkey);
        }
    }
    if !RECORDING.load(Ordering::Relaxed) {
        return None;
    }

    let baseline = recording_baseline()
        .lock()
        .map(|b| b.clone())
        .unwrap_or_default();
    unsafe {
        for code in 0u16..=127 {
            if is_modifier_keycode(code) || baseline.contains(&code) {
                continue;
            }
            let down = CGEventSourceKeyState(0, code) || CGEventSourceKeyState(1, code);
            if down {
                let flags = CGEventSourceFlagsState(0) | CGEventSourceFlagsState(1);
                let modifiers = flags & MODIFIER_MASK;
                RECORDING.store(false, Ordering::Relaxed);
                mark_key_held(code);
                return Some((code, modifiers));
            }
        }
    }
    None
}

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    fn CGEventSourceKeyState(state_id: i32, key: u16) -> bool;
    fn CGEventSourceFlagsState(state_id: i32) -> u64;
}

pub fn drain_global_hotkeys() -> Vec<GlobalHotkey> {
    // While recording, do not dispatch any hotkey: the pressed key is being
    // captured as the new activation binding instead.
    if RECORDING.load(Ordering::Relaxed) {
        return Vec::new();
    }

    let flags = unsafe { CGEventSourceFlagsState(0) | CGEventSourceFlagsState(1) };

    let activation_code = ACTIVATION_KEYCODE.load(Ordering::Relaxed);
    let activation_mods = ACTIVATION_MODIFIERS.load(Ordering::Relaxed);
    let activation_down = unsafe {
        CGEventSourceKeyState(0, activation_code) || CGEventSourceKeyState(1, activation_code)
    };
    if activation_down && modifiers_match(flags, activation_mods) {
        edge_press(0);
    } else {
        edge_release(0);
    }

    for (i, &code) in FIXED_CODES.iter().enumerate() {
        let idx = i + 1;
        let down =
            unsafe { CGEventSourceKeyState(0, code) || CGEventSourceKeyState(1, code) };
        let active = if idx == 6 {
            // Ctrl + Q: require the Control modifier flag.
            down && (flags & FLAG_CONTROL) != 0
        } else {
            down
        };
        if active {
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

        if RECORDING.load(Ordering::Relaxed) {
            if event_type == 10 {
                let flags = unsafe { CGEventGetFlags(event) } & MODIFIER_MASK;
                if let Ok(mut slot) = recorded_hotkey().lock() {
                    *slot = Some((keycode as u16, flags));
                }
                RECORDING.store(false, Ordering::Relaxed);
                mark_key_held(keycode as u16);
            }
            return event;
        }

        let flags = unsafe { CGEventGetFlags(event) };
        let Some(idx) = hotkey_index_for_keycode(keycode, flags) else {
            return event;
        };
        if event_type == 11 {
            edge_release(idx);
            return event;
        }
        if idx == 6 && (flags & FLAG_CONTROL) == 0 {
            // Ctrl+Q requires the Control modifier flag.
            return event;
        }
        edge_press(idx);
    }
    event
}

/// Starts a background listen-only CGEventTap for the activation hotkey,
/// F7-F11 and Ctrl+Q across all apps.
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
            eprintln!("Warning: CGEventTapCreate returned null (grant Input Monitoring / Accessibility permission to terminal/app for global hotkeys).");
            return;
        }
        let source = CFMachPortCreateRunLoopSource(std::ptr::null(), tap, 0);
        let rl = CFRunLoopGetMain();
        CFRunLoopAddSource(rl, source, kCFRunLoopCommonModes);
        CGEventTapEnable(tap, true);
    }
}
