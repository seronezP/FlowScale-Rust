//! Native AppKit Control Panel UI shown while FlowScale is idle.
//!
//! All controls are plain `NSPopUpButton` / `NSButton` / `NSTextField` subviews
//! attached to winit's `NSView`. We deliberately avoid Objective-C target/action
//! subclasses: popup selections and the prominent action button are polled from
//! Rust every frame via `indexOfSelectedItem` and `state()`.

use std::sync::{Mutex, OnceLock};

use objc2::msg_send;
use objc2::runtime::{AnyClass, AnyObject};
use objc2_foundation::{NSPoint, NSRect, NSSize, NSString};
use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use winit::window::Window;

use crate::app::settings::{EngineKind, FgMode, FgQuality, Settings};

const PANEL_WIDTH: f64 = 420.0;
const PANEL_HEIGHT: f64 = 340.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PanelAction {
    ToggleCapture,
    SetFgMode(FgMode),
    SetEngine(EngineKind),
    SetQuality(FgQuality),
    SetFullscreenScale(bool),
}

struct PanelHandles {
    view: usize,
    container: usize,
    mode_popup: usize,
    engine_popup: usize,
    quality_popup: usize,
    scaling_popup: usize,
    action_button: usize,
    last_button_title: String,
    last_vt_label: String,
    last_mode: isize,
    last_engine: isize,
    last_quality: isize,
    last_scaling: isize,
    visible: bool,
}

static PANEL_STATE: OnceLock<Mutex<Option<PanelHandles>>> = OnceLock::new();

fn panel_state() -> &'static Mutex<Option<PanelHandles>> {
    PANEL_STATE.get_or_init(|| Mutex::new(None))
}

fn ns_view_ptr(window: &Window) -> Option<*mut AnyObject> {
    let handle = window.window_handle().ok()?;
    let RawWindowHandle::AppKit(appkit) = handle.as_raw() else {
        return None;
    };
    Some(appkit.ns_view.as_ptr() as *mut AnyObject)
}

unsafe fn create_label(
    superview: *mut AnyObject,
    text: &str,
    frame: NSRect,
    font_size: f64,
    bold: bool,
) -> *mut AnyObject {
    let tf_cls = AnyClass::get(c"NSTextField").unwrap();
    let alloc: *mut AnyObject = msg_send![tf_cls, alloc];
    let label: *mut AnyObject = msg_send![alloc, initWithFrame: frame];
    let _: () = msg_send![label, setBezeled: false];
    let _: () = msg_send![label, setDrawsBackground: false];
    let _: () = msg_send![label, setEditable: false];
    let _: () = msg_send![label, setSelectable: false];

    let ns_text = NSString::from_str(text);
    let _: () = msg_send![label, setStringValue: &*ns_text];

    let font_cls = AnyClass::get(c"NSFont").unwrap();
    let font: *mut AnyObject = if bold {
        msg_send![font_cls, boldSystemFontOfSize: font_size]
    } else {
        msg_send![font_cls, systemFontOfSize: font_size]
    };
    let _: () = msg_send![label, setFont: font];

    let color_cls = AnyClass::get(c"NSColor").unwrap();
    let color: *mut AnyObject = msg_send![color_cls, labelColor];
    let _: () = msg_send![label, setTextColor: color];

    let _: () = msg_send![superview, addSubview: label];
    label
}

unsafe fn create_popup(
    superview: *mut AnyObject,
    items: &[&str],
    frame: NSRect,
) -> *mut AnyObject {
    let popup_cls = AnyClass::get(c"NSPopUpButton").unwrap();
    let alloc: *mut AnyObject = msg_send![popup_cls, alloc];
    let popup: *mut AnyObject = msg_send![alloc, initWithFrame: frame, pullsDown: false];
    for item in items {
        let ns_title = NSString::from_str(item);
        let _: () = msg_send![popup, addItemWithTitle: &*ns_title];
    }
    let _: () = msg_send![popup, selectItemAtIndex: 0isize];
    let _: () = msg_send![superview, addSubview: popup];
    popup
}

unsafe fn create_action_button(
    superview: *mut AnyObject,
    title: &str,
    frame: NSRect,
) -> *mut AnyObject {
    let btn_cls = AnyClass::get(c"NSButton").unwrap();
    let alloc: *mut AnyObject = msg_send![btn_cls, alloc];
    let button: *mut AnyObject = msg_send![alloc, initWithFrame: frame];
    // NSButtonTypePushOnPushOff (1): clicking toggles `state` between 0 and 1.
    // We poll `state()` from Rust and immediately reset it to 0 after a click.
    let _: () = msg_send![button, setButtonType: 1isize];
    let _: () = msg_send![button, setBezelStyle: 1isize];
    let ns_title = NSString::from_str(title);
    let _: () = msg_send![button, setTitle: &*ns_title];

    let font_cls = AnyClass::get(c"NSFont").unwrap();
    let font: *mut AnyObject = msg_send![font_cls, boldSystemFontOfSize: 14.0f64];
    let _: () = msg_send![button, setFont: font];

    let _: () = msg_send![superview, addSubview: button];
    button
}

unsafe fn build_panel(ns_view: *mut AnyObject) -> PanelHandles {
    let view_cls = AnyClass::get(c"NSView").unwrap();
    let alloc: *mut AnyObject = msg_send![view_cls, alloc];
    let container_frame = NSRect::new(
        NSPoint::new(0.0, 0.0),
        NSSize::new(PANEL_WIDTH, PANEL_HEIGHT),
    );
    let container: *mut AnyObject = msg_send![alloc, initWithFrame: container_frame];

    // Give the panel an opaque system background so it cleanly covers the
    // idle CAMetalLayer behind it.
    let _: () = msg_send![container, setWantsLayer: true];
    let layer: *mut AnyObject = msg_send![container, layer];
    if !layer.is_null() {
        let color_cls = AnyClass::get(c"NSColor").unwrap();
        let bg: *mut AnyObject = msg_send![color_cls, windowBackgroundColor];
        let cg: *mut AnyObject = msg_send![bg, CGColor];
        let _: () = msg_send![layer, setBackgroundColor: cg];
    }

    let title_frame = NSRect::new(
        NSPoint::new(24.0, 292.0),
        NSSize::new(372.0, 26.0),
    );
    let _ = create_label(container, "FlowScale", title_frame, 18.0, true);

    let rows: [(&str, [&str; 4], f64); 4] = [
        (
            "Frame Generation",
            ["Off", "x2", "x3", "x4"],
            246.0,
        ),
        (
            "Engine",
            [
                "VT (Apple VideoToolbox)",
                "CLASSIC (Optical Flow)",
                "NEURAL (FlowMaskLite)",
                "",
            ],
            202.0,
        ),
        (
            "Quality",
            ["Performance", "Balanced", "Quality", ""],
            158.0,
        ),
        (
            "Scaling",
            ["Fullscreen + MetalFX", "Windowed (No Upscale)", "", ""],
            114.0,
        ),
    ];

    let mut popups: Vec<*mut AnyObject> = Vec::with_capacity(4);
    for (label_text, items, row_y) in rows {
        let label_frame = NSRect::new(
            NSPoint::new(24.0, row_y + 1.0),
            NSSize::new(134.0, 22.0),
        );
        let _ = create_label(container, label_text, label_frame, 13.0, false);

        let popup_frame = NSRect::new(
            NSPoint::new(164.0, row_y),
            NSSize::new(232.0, 26.0),
        );
        // Determine the number of real items (the fixed-size arrays are padded).
        let item_count = items.iter().take_while(|s| !s.is_empty()).count();
        let popup = create_popup(container, &items[..item_count], popup_frame);
        popups.push(popup);
    }

    let button_frame = NSRect::new(
        NSPoint::new(24.0, 38.0),
        NSSize::new(372.0, 46.0),
    );
    let action_button = create_action_button(container, "Scale (5s) [F6]", button_frame);

    let _: () = msg_send![ns_view, addSubview: container];

    PanelHandles {
        view: ns_view as usize,
        container: container as usize,
        mode_popup: popups[0] as usize,
        engine_popup: popups[1] as usize,
        quality_popup: popups[2] as usize,
        scaling_popup: popups[3] as usize,
        action_button: action_button as usize,
        last_button_title: "Scale (5s) [F6]".to_string(),
        last_vt_label: "VT (Apple VideoToolbox)".to_string(),
        last_mode: 0,
        last_engine: 0,
        last_quality: 0,
        last_scaling: 0,
        visible: true,
    }
}

unsafe fn popup_index(popup: usize) -> isize {
    let p = popup as *mut AnyObject;
    msg_send![p, indexOfSelectedItem]
}

unsafe fn set_popup_item_title(popup: usize, idx: isize, title: &str) {
    let p = popup as *mut AnyObject;
    let menu: *mut AnyObject = msg_send![p, menu];
    if menu.is_null() {
        return;
    }
    let item: *mut AnyObject = msg_send![menu, itemAtIndex: idx];
    if item.is_null() {
        return;
    }
    let ns_title = NSString::from_str(title);
    let _: () = msg_send![item, setTitle: &*ns_title];
}

unsafe fn set_popup_index(popup: usize, idx: isize) {
    let p = popup as *mut AnyObject;
    let current: isize = msg_send![p, indexOfSelectedItem];
    if current != idx {
        let _: () = msg_send![p, selectItemAtIndex: idx];
    }
}

fn mode_to_index(mode: FgMode) -> isize {
    match mode {
        FgMode::Off => 0,
        FgMode::X2 => 1,
        FgMode::X3 => 2,
        FgMode::X4 => 3,
    }
}

fn index_to_mode(idx: isize) -> Option<FgMode> {
    match idx {
        0 => Some(FgMode::Off),
        1 => Some(FgMode::X2),
        2 => Some(FgMode::X3),
        3 => Some(FgMode::X4),
        _ => None,
    }
}

fn engine_to_index(engine: EngineKind) -> isize {
    match engine {
        EngineKind::Vt => 0,
        EngineKind::Classic => 1,
        EngineKind::Neural => 2,
    }
}

fn index_to_engine(idx: isize) -> Option<EngineKind> {
    match idx {
        0 => Some(EngineKind::Vt),
        1 => Some(EngineKind::Classic),
        2 => Some(EngineKind::Neural),
        _ => None,
    }
}

fn quality_to_index(quality: FgQuality) -> isize {
    match quality {
        FgQuality::Performance => 0,
        FgQuality::Balanced => 1,
        FgQuality::Quality => 2,
    }
}

fn index_to_quality(idx: isize) -> Option<FgQuality> {
    match idx {
        0 => Some(FgQuality::Performance),
        1 => Some(FgQuality::Balanced),
        2 => Some(FgQuality::Quality),
        _ => None,
    }
}

/// Synchronizes the native Control Panel with the application state and returns
/// the first user interaction detected on this frame.
pub fn sync_control_panel(
    window: &Window,
    visible: bool,
    settings: &Settings,
    engine: EngineKind,
    engine_fallback: bool,
    countdown_secs: Option<u8>,
    is_capturing: bool,
) -> Option<PanelAction> {
    let ns_view = ns_view_ptr(window)?;
    let mut guard = panel_state()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());

    let needs_build = guard
        .as_ref()
        .map(|h| h.view != ns_view as usize)
        .unwrap_or(true);
    if needs_build {
        if !visible {
            return None;
        }
        *guard = Some(unsafe { build_panel(ns_view) });
    }
    let handles = guard.as_mut().unwrap();

    unsafe {
        let button = handles.action_button as *mut AnyObject;
        let label = if is_capturing {
            "Stop [F6]".to_string()
        } else if let Some(secs) = countdown_secs {
            format!("Capturing in {}...", secs.max(1))
        } else {
            "Scale (5s) [F6]".to_string()
        };
        if handles.last_button_title != label {
            let ns_title = NSString::from_str(&label);
            let _: () = msg_send![button, setTitle: &*ns_title];
            handles.last_button_title = label;
        }

        let container = handles.container as *mut AnyObject;
        if handles.visible != visible {
            let _: () = msg_send![container, setHidden: !visible];
            handles.visible = visible;
        }
        if !visible {
            return None;
        }

        // --- Frame Generation popup ---
        let desired_mode = mode_to_index(settings.fg_mode);
        let current_mode = popup_index(handles.mode_popup);
        if current_mode != handles.last_mode {
            handles.last_mode = current_mode;
            if let Some(mode) = index_to_mode(current_mode) {
                return Some(PanelAction::SetFgMode(mode));
            }
        }
        if current_mode != desired_mode {
            set_popup_index(handles.mode_popup, desired_mode);
            handles.last_mode = desired_mode;
        }

        // --- Engine popup ---
        // Keep VT visible even when the engine falls back internally to
        // CLASSIC on macOS versions without VideoToolbox low-latency FI.
        let vt_label = if engine_fallback {
            "VT* (fallback: CLASSIC)"
        } else {
            "VT (Apple VideoToolbox)"
        };
        if handles.last_vt_label != vt_label {
            set_popup_item_title(handles.engine_popup, 0, vt_label);
            handles.last_vt_label = vt_label.to_string();
        }
        let desired_engine = engine_to_index(engine);
        let current_engine = popup_index(handles.engine_popup);
        if current_engine != handles.last_engine {
            handles.last_engine = current_engine;
            if let Some(engine) = index_to_engine(current_engine) {
                return Some(PanelAction::SetEngine(engine));
            }
        }
        if current_engine != desired_engine {
            set_popup_index(handles.engine_popup, desired_engine);
            handles.last_engine = desired_engine;
        }

        // --- Quality popup ---
        let desired_quality = quality_to_index(settings.fg_quality);
        let current_quality = popup_index(handles.quality_popup);
        if current_quality != handles.last_quality {
            handles.last_quality = current_quality;
            if let Some(quality) = index_to_quality(current_quality) {
                return Some(PanelAction::SetQuality(quality));
            }
        }
        if current_quality != desired_quality {
            set_popup_index(handles.quality_popup, desired_quality);
            handles.last_quality = desired_quality;
        }

        // --- Scaling popup ---
        let desired_scaling: isize = if settings.fullscreen_scale { 0 } else { 1 };
        let current_scaling = popup_index(handles.scaling_popup);
        if current_scaling != handles.last_scaling {
            handles.last_scaling = current_scaling;
            if current_scaling == 0 || current_scaling == 1 {
                return Some(PanelAction::SetFullscreenScale(current_scaling == 0));
            }
        }
        if current_scaling != desired_scaling {
            set_popup_index(handles.scaling_popup, desired_scaling);
            handles.last_scaling = desired_scaling;
        }

        // --- Prominent action button ---
        let state: isize = msg_send![button, state];
        if state != 0 {
            let _: () = msg_send![button, setState: 0isize];
            return Some(PanelAction::ToggleCapture);
        }
    }

    None
}
