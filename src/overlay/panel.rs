//! Native AppKit Control Panel UI shown while FlowScale is idle.
//!
//! The panel is a 560x430 dark-card layout built from plain `NSView`,
//! `NSTextField`, `NSSegmentedControl`, `NSPopUpButton`, `NSSlider` and
//! `NSButton` subviews attached to winit's `NSView`. We deliberately avoid
//! Objective-C target/action subclasses: every control is polled from Rust
//! every frame via `selectedSegment`, `indexOfSelectedItem`, `doubleValue` and
//! `state()`.

use std::sync::{Mutex, OnceLock};

use objc2::msg_send;
use objc2::runtime::{AnyClass, AnyObject};
use objc2_foundation::{NSPoint, NSRect, NSSize, NSString};
use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use winit::window::Window;

use super::hotkeys;
use crate::app::settings::{keycode_display_name, EngineKind, FgMode, FgQuality, Settings};

const PANEL_WIDTH: f64 = 560.0;
const PANEL_HEIGHT: f64 = 430.0;

/// `#1E1E22`
const BACKGROUND_RGB: (f64, f64, f64) = (0.118, 0.118, 0.133);
/// `#28282E`
const CARD_RGB: (f64, f64, f64) = (0.157, 0.157, 0.180);
const PRIMARY_TEXT_RGB: (f64, f64, f64) = (0.96, 0.96, 0.98);
const SECONDARY_TEXT_RGB: (f64, f64, f64) = (0.66, 0.66, 0.70);

/// Slider snapping points for the source FPS cap (`0` = uncapped).
const FPS_CAP_VALUES: [u32; 6] = [0, 30, 40, 60, 90, 120];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PanelAction {
    ToggleCapture,
    SetFgMode(FgMode),
    SetEngine(EngineKind),
    SetQuality(FgQuality),
    SetFullscreenScale(bool),
    SetFpsCap(u32),
    SetShowHud(bool),
    SetHudCompact(bool),
    BeginHotkeyRecording,
}

struct PanelHandles {
    view: usize,
    container: usize,
    mode_segmented: usize,
    engine_popup: usize,
    quality_segmented: usize,
    scaling_popup: usize,
    action_button: usize,
    hotkey_button: usize,
    fps_slider: usize,
    fps_value_label: usize,
    show_hud_checkbox: usize,
    compact_hud_checkbox: usize,
    subtitle_label: usize,
    last_button_title: String,
    last_hotkey_title: String,
    last_vt_label: String,
    last_subtitle: String,
    last_mode: isize,
    last_engine: isize,
    last_quality: isize,
    last_scaling: isize,
    last_fps_cap: u32,
    last_show_hud: bool,
    last_compact_hud: bool,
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

fn fps_value_label(cap: u32) -> String {
    if cap == 0 {
        "Uncap".to_string()
    } else {
        format!("{} fps", cap)
    }
}

fn fps_summary_label(cap: u32) -> String {
    if cap == 0 {
        "Uncapped".to_string()
    } else {
        format!("{} fps", cap)
    }
}

fn snap_fps_cap(raw: f64) -> u32 {
    if !raw.is_finite() {
        return 0;
    }
    let raw = raw.clamp(0.0, 120.0);
    FPS_CAP_VALUES
        .iter()
        .copied()
        .min_by(|a, b| {
            let da = (*a as f64 - raw).abs();
            let db = (*b as f64 - raw).abs();
            da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
        })
        .unwrap_or(0)
}

unsafe fn ns_color_rgb(r: f64, g: f64, b: f64, a: f64) -> *mut AnyObject {
    let color_cls = AnyClass::get(c"NSColor").unwrap();
    msg_send![color_cls, colorWithSRGBRed: r, green: g, blue: b, alpha: a]
}

unsafe fn set_layer_background(
    view: *mut AnyObject,
    rgb: (f64, f64, f64),
    corner_radius: f64,
) {
    let _: () = msg_send![view, setWantsLayer: true];
    let layer: *mut AnyObject = msg_send![view, layer];
    if layer.is_null() {
        return;
    }
    let color = ns_color_rgb(rgb.0, rgb.1, rgb.2, 1.0);
    if !color.is_null() {
        let cg: *mut AnyObject = msg_send![color, CGColor];
        if !cg.is_null() {
            let _: () = msg_send![layer, setBackgroundColor: cg];
        }
    }
    if corner_radius > 0.0 {
        let _: () = msg_send![layer, setCornerRadius: corner_radius];
        let _: () = msg_send![layer, setMasksToBounds: true];
    }
}

unsafe fn create_label(
    superview: *mut AnyObject,
    text: &str,
    frame: NSRect,
    font_size: f64,
    bold: bool,
    color: *mut AnyObject,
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
    if !font.is_null() {
        let _: () = msg_send![label, setFont: font];
    }

    if !color.is_null() {
        let _: () = msg_send![label, setTextColor: color];
    }

    let _: () = msg_send![superview, addSubview: label];
    label
}

unsafe fn create_card(container: *mut AnyObject, frame: NSRect) -> *mut AnyObject {
    let view_cls = AnyClass::get(c"NSView").unwrap();
    let alloc: *mut AnyObject = msg_send![view_cls, alloc];
    let card: *mut AnyObject = msg_send![alloc, initWithFrame: frame];
    set_layer_background(card, CARD_RGB, 10.0);
    let _: () = msg_send![container, addSubview: card];
    card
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

unsafe fn create_segmented(
    superview: *mut AnyObject,
    labels: &[&str],
    frame: NSRect,
) -> *mut AnyObject {
    let seg_cls = AnyClass::get(c"NSSegmentedControl").unwrap();
    let alloc: *mut AnyObject = msg_send![seg_cls, alloc];
    let segmented: *mut AnyObject = msg_send![alloc, initWithFrame: frame];
    let _: () = msg_send![segmented, setSegmentCount: labels.len() as isize];
    for (idx, label) in labels.iter().enumerate() {
        let ns_label = NSString::from_str(label);
        let _: () =
            msg_send![segmented, setLabel: &*ns_label, forSegment: idx as isize];
    }
    let _: () = msg_send![segmented, setSegmentStyle: 1isize]; // Rounded
    let _: () = msg_send![segmented, setSelectedSegment: 0isize];
    let _: () = msg_send![superview, addSubview: segmented];
    segmented
}

unsafe fn create_slider(superview: *mut AnyObject, frame: NSRect) -> *mut AnyObject {
    let slider_cls = AnyClass::get(c"NSSlider").unwrap();
    let alloc: *mut AnyObject = msg_send![slider_cls, alloc];
    let slider: *mut AnyObject = msg_send![alloc, initWithFrame: frame];
    let _: () = msg_send![slider, setMinValue: 0.0f64];
    let _: () = msg_send![slider, setMaxValue: 120.0f64];
    let _: () = msg_send![slider, setDoubleValue: 0.0f64];
    let _: () = msg_send![slider, setContinuous: true];
    let _: () = msg_send![superview, addSubview: slider];
    slider
}

unsafe fn create_checkbox(superview: *mut AnyObject, frame: NSRect, on: bool) -> *mut AnyObject {
    let btn_cls = AnyClass::get(c"NSButton").unwrap();
    let alloc: *mut AnyObject = msg_send![btn_cls, alloc];
    let button: *mut AnyObject = msg_send![alloc, initWithFrame: frame];
    let _: () = msg_send![button, setButtonType: 3isize]; // NSSwitchButton
    let empty = NSString::from_str("");
    let _: () = msg_send![button, setTitle: &*empty];
    let state: isize = if on { 1 } else { 0 };
    let _: () = msg_send![button, setState: state];
    let _: () = msg_send![superview, addSubview: button];
    button
}

unsafe fn create_push_button(
    superview: *mut AnyObject,
    title: &str,
    frame: NSRect,
    bold: bool,
    accent: bool,
) -> *mut AnyObject {
    let btn_cls = AnyClass::get(c"NSButton").unwrap();
    let alloc: *mut AnyObject = msg_send![btn_cls, alloc];
    let button: *mut AnyObject = msg_send![alloc, initWithFrame: frame];
    // NSButtonTypePushOnPushOff (1): clicking toggles `state` between 0 and 1.
    // We poll `state()` from Rust and immediately reset it to 0 after a click.
    let _: () = msg_send![button, setButtonType: 1isize];
    let _: () = msg_send![button, setBezelStyle: 1isize]; // Rounded
    let ns_title = NSString::from_str(title);
    let _: () = msg_send![button, setTitle: &*ns_title];

    let font_cls = AnyClass::get(c"NSFont").unwrap();
    let font_size = if bold { 14.0 } else { 12.0 };
    let font: *mut AnyObject = if bold {
        msg_send![font_cls, boldSystemFontOfSize: font_size]
    } else {
        msg_send![font_cls, systemFontOfSize: font_size]
    };
    if !font.is_null() {
        let _: () = msg_send![button, setFont: font];
    }

    if accent {
        if let Some(color_cls) = AnyClass::get(c"NSColor") {
            let blue: *mut AnyObject = msg_send![color_cls, systemBlueColor];
            if !blue.is_null() {
                let _: () = msg_send![button, setBezelColor: blue];
            }
        }
    }

    let _: () = msg_send![superview, addSubview: button];
    button
}

unsafe fn apply_dark_appearance(ns_view: *mut AnyObject, container: *mut AnyObject) {
    let Some(appearance_cls) = AnyClass::get(c"NSAppearance") else {
        return;
    };
    let name = NSString::from_str("NSAppearanceNameDarkAqua");
    let appearance: *mut AnyObject = msg_send![appearance_cls, appearanceNamed: &*name];
    if appearance.is_null() {
        return;
    }
    let _: () = msg_send![container, setAppearance: appearance];
    let ns_window: *mut AnyObject = msg_send![ns_view, window];
    if !ns_window.is_null() {
        let _: () = msg_send![ns_window, setAppearance: appearance];
    }
}

unsafe fn build_panel(ns_view: *mut AnyObject) -> PanelHandles {
    let view_cls = AnyClass::get(c"NSView").unwrap();
    let alloc: *mut AnyObject = msg_send![view_cls, alloc];
    let container_frame = NSRect::new(
        NSPoint::new(0.0, 0.0),
        NSSize::new(PANEL_WIDTH, PANEL_HEIGHT),
    );
    let container: *mut AnyObject = msg_send![alloc, initWithFrame: container_frame];
    set_layer_background(container, BACKGROUND_RGB, 0.0);
    apply_dark_appearance(ns_view, container);

    let primary = ns_color_rgb(
        PRIMARY_TEXT_RGB.0,
        PRIMARY_TEXT_RGB.1,
        PRIMARY_TEXT_RGB.2,
        1.0,
    );
    let secondary = ns_color_rgb(
        SECONDARY_TEXT_RGB.0,
        SECONDARY_TEXT_RGB.1,
        SECONDARY_TEXT_RGB.2,
        1.0,
    );

    // --- Top header bar ---------------------------------------------------
    let _ = create_label(
        container,
        "FlowScale",
        NSRect::new(NSPoint::new(24.0, 388.0), NSSize::new(220.0, 28.0)),
        24.0,
        true,
        primary,
    );
    let subtitle_label = create_label(
        container,
        "",
        NSRect::new(NSPoint::new(24.0, 364.0), NSSize::new(280.0, 18.0)),
        12.0,
        false,
        secondary,
    );
    let hotkey_button = create_push_button(
        container,
        "Hotkey: F6",
        NSRect::new(NSPoint::new(300.0, 386.0), NSSize::new(140.0, 30.0)),
        false,
        false,
    );
    let action_button = create_push_button(
        container,
        "▶ Start",
        NSRect::new(NSPoint::new(452.0, 382.0), NSSize::new(84.0, 34.0)),
        true,
        true,
    );

    // --- Left card: Capture ----------------------------------------------
    let left_card = create_card(
        container,
        NSRect::new(NSPoint::new(24.0, 24.0), NSSize::new(248.0, 320.0)),
    );
    let _ = create_label(
        left_card,
        "Capture",
        NSRect::new(NSPoint::new(16.0, 282.0), NSSize::new(216.0, 22.0)),
        15.0,
        true,
        primary,
    );
    let _ = create_label(
        left_card,
        "Capture FPS Cap",
        NSRect::new(NSPoint::new(16.0, 252.0), NSSize::new(140.0, 20.0)),
        12.0,
        false,
        primary,
    );
    let fps_value_label = create_label(
        left_card,
        "Uncap",
        NSRect::new(NSPoint::new(168.0, 252.0), NSSize::new(64.0, 20.0)),
        12.0,
        true,
        primary,
    );
    let _: () = msg_send![fps_value_label, setAlignment: 2usize]; // Right
    let fps_slider = create_slider(
        left_card,
        NSRect::new(NSPoint::new(16.0, 222.0), NSSize::new(216.0, 24.0)),
    );
    let _ = create_label(
        left_card,
        "Show HUD",
        NSRect::new(NSPoint::new(16.0, 182.0), NSSize::new(140.0, 20.0)),
        12.0,
        false,
        primary,
    );
    let show_hud_checkbox = create_checkbox(
        left_card,
        NSRect::new(NSPoint::new(192.0, 180.0), NSSize::new(24.0, 24.0)),
        true,
    );
    let _ = create_label(
        left_card,
        "Compact HUD",
        NSRect::new(NSPoint::new(16.0, 146.0), NSSize::new(140.0, 20.0)),
        12.0,
        false,
        primary,
    );
    let compact_hud_checkbox = create_checkbox(
        left_card,
        NSRect::new(NSPoint::new(192.0, 144.0), NSSize::new(24.0, 24.0)),
        false,
    );
    let _ = create_label(
        left_card,
        "Extra source frames are dropped.",
        NSRect::new(NSPoint::new(16.0, 100.0), NSSize::new(216.0, 18.0)),
        11.0,
        false,
        secondary,
    );

    // --- Right card: Frame Generation & Scaling --------------------------
    let right_card = create_card(
        container,
        NSRect::new(NSPoint::new(288.0, 24.0), NSSize::new(248.0, 320.0)),
    );
    let _ = create_label(
        right_card,
        "Frame Generation",
        NSRect::new(NSPoint::new(16.0, 282.0), NSSize::new(216.0, 22.0)),
        15.0,
        true,
        primary,
    );
    let _ = create_label(
        right_card,
        "Multiplier",
        NSRect::new(NSPoint::new(16.0, 252.0), NSSize::new(100.0, 20.0)),
        12.0,
        false,
        primary,
    );
    let mode_segmented = create_segmented(
        right_card,
        &["Off", "x2", "x3", "x4"],
        NSRect::new(NSPoint::new(16.0, 222.0), NSSize::new(216.0, 26.0)),
    );
    let _ = create_label(
        right_card,
        "Engine",
        NSRect::new(NSPoint::new(16.0, 200.0), NSSize::new(100.0, 20.0)),
        12.0,
        false,
        primary,
    );
    let engine_popup = create_popup(
        right_card,
        &[
            "VT (Apple VideoToolbox)",
            "CLASSIC (Optical Flow)",
            "NEURAL (FlowMaskLite)",
        ],
        NSRect::new(NSPoint::new(16.0, 170.0), NSSize::new(216.0, 26.0)),
    );
    let _ = create_label(
        right_card,
        "Quality",
        NSRect::new(NSPoint::new(16.0, 148.0), NSSize::new(100.0, 20.0)),
        12.0,
        false,
        primary,
    );
    let quality_segmented = create_segmented(
        right_card,
        &["Performance", "Balanced", "Quality"],
        NSRect::new(NSPoint::new(16.0, 118.0), NSSize::new(216.0, 26.0)),
    );
    let _ = create_label(
        right_card,
        "Scaling",
        NSRect::new(NSPoint::new(16.0, 96.0), NSSize::new(100.0, 20.0)),
        12.0,
        false,
        primary,
    );
    let scaling_popup = create_popup(
        right_card,
        &["Windowed (No Upscale)", "Fullscreen + MetalFX"],
        NSRect::new(NSPoint::new(16.0, 66.0), NSSize::new(216.0, 26.0)),
    );

    let _: () = msg_send![ns_view, addSubview: container];

    PanelHandles {
        view: ns_view as usize,
        container: container as usize,
        mode_segmented: mode_segmented as usize,
        engine_popup: engine_popup as usize,
        quality_segmented: quality_segmented as usize,
        scaling_popup: scaling_popup as usize,
        action_button: action_button as usize,
        hotkey_button: hotkey_button as usize,
        fps_slider: fps_slider as usize,
        fps_value_label: fps_value_label as usize,
        show_hud_checkbox: show_hud_checkbox as usize,
        compact_hud_checkbox: compact_hud_checkbox as usize,
        subtitle_label: subtitle_label as usize,
        last_button_title: String::new(),
        last_hotkey_title: String::new(),
        last_vt_label: String::new(),
        last_subtitle: String::new(),
        last_mode: 0,
        last_engine: 0,
        last_quality: 0,
        last_scaling: 0,
        last_fps_cap: 0,
        last_show_hud: true,
        last_compact_hud: false,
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

unsafe fn selected_segment(segmented: usize) -> isize {
    let s = segmented as *mut AnyObject;
    msg_send![s, selectedSegment]
}

unsafe fn set_selected_segment(segmented: usize, idx: isize) {
    let s = segmented as *mut AnyObject;
    let current: isize = msg_send![s, selectedSegment];
    if current != idx {
        let _: () = msg_send![s, setSelectedSegment: idx];
    }
}

unsafe fn set_button_title(button: usize, title: &str) {
    let b = button as *mut AnyObject;
    let ns_title = NSString::from_str(title);
    let _: () = msg_send![b, setTitle: &*ns_title];
}

unsafe fn set_label_text(label: usize, text: &str) {
    let l = label as *mut AnyObject;
    let ns_text = NSString::from_str(text);
    let _: () = msg_send![l, setStringValue: &*ns_text];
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
        // --- Header summary ----------------------------------------------
        let summary = format!(
            "{} · {} · {} · {}",
            engine.badge(engine_fallback),
            settings.fg_mode.name(),
            settings.fg_quality.name(),
            fps_summary_label(settings.fps_cap)
        );
        if handles.last_subtitle != summary {
            set_label_text(handles.subtitle_label, &summary);
            handles.last_subtitle = summary;
        }

        // --- Primary Start/Stop button -----------------------------------
        let button_label = if is_capturing {
            "■ Stop".to_string()
        } else if let Some(secs) = countdown_secs {
            format!("▶ Start {}s", secs.max(1))
        } else {
            "▶ Start".to_string()
        };
        if handles.last_button_title != button_label {
            set_button_title(handles.action_button, &button_label);
            handles.last_button_title = button_label;
        }

        // --- Hotkey binder button ----------------------------------------
        let hotkey_title = if hotkeys::is_recording_hotkey() {
            "Press any key...".to_string()
        } else {
            format!(
                "Hotkey: {}",
                keycode_display_name(settings.activation_keycode, settings.activation_modifiers)
            )
        };
        if handles.last_hotkey_title != hotkey_title {
            set_button_title(handles.hotkey_button, &hotkey_title);
            handles.last_hotkey_title = hotkey_title;
        }

        let container = handles.container as *mut AnyObject;
        if handles.visible != visible {
            let _: () = msg_send![container, setHidden: !visible];
            handles.visible = visible;
        }
        if !visible {
            return None;
        }

        // --- Capture FPS cap slider --------------------------------------
        let slider = handles.fps_slider as *mut AnyObject;
        let raw_value: f64 = msg_send![slider, doubleValue];
        let current_cap = snap_fps_cap(raw_value);
        if current_cap != handles.last_fps_cap {
            handles.last_fps_cap = current_cap;
            set_label_text(handles.fps_value_label, &fps_value_label(current_cap));
            if current_cap != settings.fps_cap {
                return Some(PanelAction::SetFpsCap(current_cap));
            }
        }
        if current_cap != settings.fps_cap {
            let _: () = msg_send![slider, setDoubleValue: settings.fps_cap as f64];
            handles.last_fps_cap = settings.fps_cap;
            set_label_text(
                handles.fps_value_label,
                &fps_value_label(settings.fps_cap),
            );
        }

        // --- Show HUD checkbox -------------------------------------------
        let checkbox = handles.show_hud_checkbox as *mut AnyObject;
        let state: isize = msg_send![checkbox, state];
        let current_show_hud = state != 0;
        if current_show_hud != handles.last_show_hud {
            handles.last_show_hud = current_show_hud;
            if current_show_hud != settings.show_hud {
                return Some(PanelAction::SetShowHud(current_show_hud));
            }
        }
        if current_show_hud != settings.show_hud {
            let new_state: isize = if settings.show_hud { 1 } else { 0 };
            let _: () = msg_send![checkbox, setState: new_state];
            handles.last_show_hud = settings.show_hud;
        }

        // --- Compact HUD checkbox ----------------------------------------
        let checkbox = handles.compact_hud_checkbox as *mut AnyObject;
        let state: isize = msg_send![checkbox, state];
        let current_compact_hud = state != 0;
        if current_compact_hud != handles.last_compact_hud {
            handles.last_compact_hud = current_compact_hud;
            if current_compact_hud != settings.hud_compact {
                return Some(PanelAction::SetHudCompact(current_compact_hud));
            }
        }
        if current_compact_hud != settings.hud_compact {
            let new_state: isize = if settings.hud_compact { 1 } else { 0 };
            let _: () = msg_send![checkbox, setState: new_state];
            handles.last_compact_hud = settings.hud_compact;
        }

        // --- Multiplier segmented control --------------------------------
        let desired_mode = mode_to_index(settings.fg_mode);
        let current_mode = selected_segment(handles.mode_segmented);
        if current_mode != handles.last_mode {
            handles.last_mode = current_mode;
            if let Some(mode) = index_to_mode(current_mode) {
                return Some(PanelAction::SetFgMode(mode));
            }
        }
        if current_mode != desired_mode {
            set_selected_segment(handles.mode_segmented, desired_mode);
            handles.last_mode = desired_mode;
        }

        // --- Engine popup -------------------------------------------------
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

        // --- Quality segmented control -----------------------------------
        let desired_quality = quality_to_index(settings.fg_quality);
        let current_quality = selected_segment(handles.quality_segmented);
        if current_quality != handles.last_quality {
            handles.last_quality = current_quality;
            if let Some(quality) = index_to_quality(current_quality) {
                return Some(PanelAction::SetQuality(quality));
            }
        }
        if current_quality != desired_quality {
            set_selected_segment(handles.quality_segmented, desired_quality);
            handles.last_quality = desired_quality;
        }

        // --- Scaling popup ------------------------------------------------
        // Index 0 = Windowed (No Upscale), index 1 = Fullscreen + MetalFX.
        let desired_scaling: isize = if settings.fullscreen_scale { 1 } else { 0 };
        let current_scaling = popup_index(handles.scaling_popup);
        if current_scaling != handles.last_scaling {
            handles.last_scaling = current_scaling;
            if current_scaling == 0 || current_scaling == 1 {
                return Some(PanelAction::SetFullscreenScale(current_scaling == 1));
            }
        }
        if current_scaling != desired_scaling {
            set_popup_index(handles.scaling_popup, desired_scaling);
            handles.last_scaling = desired_scaling;
        }

        // --- Hotkey binder click -----------------------------------------
        let hotkey_button = handles.hotkey_button as *mut AnyObject;
        let state: isize = msg_send![hotkey_button, state];
        if state != 0 {
            let _: () = msg_send![hotkey_button, setState: 0isize];
            return Some(PanelAction::BeginHotkeyRecording);
        }

        // --- Primary action button click ---------------------------------
        let button = handles.action_button as *mut AnyObject;
        let state: isize = msg_send![button, state];
        if state != 0 {
            let _: () = msg_send![button, setState: 0isize];
            return Some(PanelAction::ToggleCapture);
        }
    }

    None
}
