use objc2::msg_send;
use objc2::runtime::{AnyClass, AnyObject, Bool};
use objc2_foundation::{NSPoint, NSRect, NSSize, NSString};
use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use std::ffi::c_void;
use winit::window::Window;

/// `NSScreenSaverWindowLevel` / `CGWindowLevelForKey(kCGScreenSaverWindowLevelKey)`.
/// This is intentionally far above `NSStatusWindowLevel` (25), so borderless
/// fullscreen games (Minecraft/LWJGL/SDL) cannot cover the overlay.
const OVERLAY_WINDOW_LEVEL: isize = 1000;

/// Real-time backing scale factor read straight from the `NSWindow`.
///
/// `winit` caches `Window::scale_factor()` and can keep returning the value from
/// before a display-mode switch (exclusive fullscreen at `1280x800` /
/// `1440x900`), which would size the capture stream and the presenter from a
/// stale scale. `NSWindow::backingScaleFactor` always reflects the current
/// display configuration, so it is the authoritative source here.
pub fn window_backing_scale(window: &Window) -> f64 {
    let cached = window.scale_factor();
    let Ok(handle) = window.window_handle() else {
        return cached;
    };
    let RawWindowHandle::AppKit(appkit) = handle.as_raw() else {
        return cached;
    };
    unsafe {
        let ns_view = appkit.ns_view.as_ptr() as *mut AnyObject;
        if ns_view.is_null() {
            return cached;
        }
        let ns_window: *mut AnyObject = msg_send![ns_view, window];
        if ns_window.is_null() {
            return cached;
        }
        let scale: f64 = msg_send![ns_window, backingScaleFactor];
        if scale.is_finite() && scale > 0.0 {
            scale
        } else {
            cached
        }
    }
}

/// Applies a native window frame and immediately mirrors it onto the window's
/// `contentView`.
///
/// `Presenter::sync_layer_frame` reads `NSView::bounds` to keep the
/// `CAMetalLayer` frame matched to the host view. A native `NSWindow::setFrame:`
/// alone can leave the content view on its previous size until AppKit's next
/// layout pass, which shows up as a cropped / stretched overlay right after a
/// fullscreen transition, so the content view is resized here explicitly.
///
/// # Safety
/// `ns_window` must be a valid `NSWindow` pointer.
unsafe fn apply_window_frame(ns_window: *mut AnyObject, rect: NSRect) {
    let _: () = msg_send![ns_window, setFrame: rect, display: Bool::NO];
    let content: *mut AnyObject = msg_send![ns_window, contentView];
    if !content.is_null() {
        let content_bounds = NSRect::new(
            NSPoint::new(0.0, 0.0),
            NSSize::new(rect.size.width, rect.size.height),
        );
        let _: () = msg_send![content, setFrame: content_bounds];
    }
}

/// Sets the overlay window's transparency: fully opaque with a black
/// background in fullscreen upscale mode (so the desktop / small game window
/// underneath cannot bleed through the aspect-fit matte), or transparent again
/// in windowed mode.
pub fn set_overlay_opaque(window: &Window, opaque: bool) {
    let Ok(handle) = window.window_handle() else {
        return;
    };
    let RawWindowHandle::AppKit(appkit) = handle.as_raw() else {
        return;
    };
    unsafe {
        let ns_view = appkit.ns_view.as_ptr() as *mut AnyObject;
        if ns_view.is_null() {
            return;
        }
        let ns_window: *mut AnyObject = msg_send![ns_view, window];
        if ns_window.is_null() {
            return;
        }
        let _: () = msg_send![ns_window, setOpaque: if opaque { Bool::YES } else { Bool::NO }];
        if let Some(color_cls) = AnyClass::get(c"NSColor") {
            let color: *mut AnyObject = if opaque {
                msg_send![color_cls, blackColor]
            } else {
                msg_send![color_cls, clearColor]
            };
            if !color.is_null() {
                let _: () = msg_send![ns_window, setBackgroundColor: color];
            }
        }
    }
}

/// Configures the dedicated borderless overlay window once at creation.
/// Never touches the Control Panel window, which owns all `NSPopUpButton`s.
pub fn configure_overlay_window(window: &Window) {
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
        // Screen-saver level so fullscreen OpenGL/Metal games cannot cover it.
        let _: () = msg_send![ns_window, setLevel: OVERLAY_WINDOW_LEVEL];
        let _: () = msg_send![ns_window, setHidesOnDeactivate: Bool::NO];
        let _: () = msg_send![ns_window, setOpaque: Bool::NO];
        if let Some(color_cls) = AnyClass::get(c"NSColor") {
            let clear: *mut AnyObject = msg_send![color_cls, clearColor];
            if !clear.is_null() {
                let _: () = msg_send![ns_window, setBackgroundColor: clear];
            }
        }
        // CanJoinAllSpaces (1 << 0) | Stationary (1 << 4) | FullScreenAuxiliary (1 << 8):
        // stay on every Space and remain visible above borderless fullscreen Spaces.
        let behavior: usize = (1usize << 0) | (1usize << 4) | (1usize << 8);
        let _: () = msg_send![ns_window, setCollectionBehavior: behavior];
        let _: () = msg_send![ns_window, setIgnoresMouseEvents: Bool::YES];
        let _: () = msg_send![ns_window, setHasShadow: Bool::NO];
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
        // `screens[0]` is always the primary screen: its AppKit frame origin is
        // (0, 0) and its height is the reference for the top-left -> bottom-left
        // Y flip. Using `mainScreen` here would break on multi-monitor setups
        // where the key window lives on a secondary display.
        let primary_frame = if count > 0 {
            let first: *mut AnyObject = msg_send![screens, objectAtIndex: 0usize];
            let frame: NSRect = msg_send![first, frame];
            Some(frame)
        } else {
            None
        };
        let primary_height = primary_frame.map(|f| f.size.height).unwrap_or(900.0);
        let cocoa_y = primary_height - (sc_y + sc_h);
        let target_rect = NSRect::new(
            NSPoint::new(sc_x, cocoa_y),
            NSSize::new(sc_w.max(1.0), sc_h.max(1.0)),
        );
        // Full-screen overlay: snap exactly onto the primary screen frame
        // (origin 0,0, full width/height) so there is no residual horizontal X
        // offset or right-edge strip caused by float drift in the Y-flip math.
        let target_rect = match primary_frame {
            Some(pf)
                if sc_x.abs() < 0.5
                    && sc_y.abs() < 0.5
                    && (sc_w - pf.size.width).abs() < 0.5
                    && (sc_h - pf.size.height).abs() < 0.5 =>
            {
                pf
            }
            _ => target_rect,
        };
        // Apply the window frame and mirror it onto the content view atomically
        // so `Presenter::sync_layer_frame` always reads an up-to-date
        // `NSView::bounds` (no cropped / black right edge after a transition).
        apply_window_frame(ns_window, target_rect);
    }
}

const HUD_LABEL_TAG: isize = 0x48554431; // 'HUD1'

pub fn update_hud_text(window: &Window, text: &str, compact: bool) {
    let Ok(handle) = window.window_handle() else {
        return;
    };
    let RawWindowHandle::AppKit(appkit) = handle.as_raw() else {
        return;
    };

    unsafe {
        let ns_view = appkit.ns_view.as_ptr() as *mut AnyObject;
        if ns_view.is_null() {
            return;
        }
        let ns_window: *mut AnyObject = msg_send![ns_view, window];
        if ns_window.is_null() {
            return;
        }
        // Never touch `subviews` / `addSubview:` on a null content view.
        let content: *mut AnyObject = msg_send![ns_window, contentView];
        if content.is_null() {
            return;
        }

        let view_bounds: NSRect = msg_send![content, bounds];
        let (hud_rect, font_size, font_weight) = if compact {
            (
                NSRect::new(
                    NSPoint::new(
                        14.0,
                        (view_bounds.size.height * 0.65 + 86.0).max(16.0),
                    ),
                    NSSize::new(130.0, 26.0),
                ),
                13.0f64,
                0.6f64,
            )
        } else {
            (
                NSRect::new(
                    NSPoint::new(14.0, (view_bounds.size.height * 0.65).max(16.0)),
                    NSSize::new(178.0, 114.0),
                ),
                12.0f64,
                0.5f64,
            )
        };

        let ns_text = NSString::from_str(text);
        let subviews: *mut AnyObject = msg_send![content, subviews];
        if subviews.is_null() {
            return;
        }
        let count: usize = msg_send![subviews, count];

        for i in 0..count {
            let subview: *mut AnyObject = msg_send![subviews, objectAtIndex: i];
            if subview.is_null() {
                continue;
            }
            let tag: isize = msg_send![subview, tag];
            if tag == HUD_LABEL_TAG {
                let _: () = msg_send![subview, setFrame: hud_rect];
                let _: () = msg_send![subview, setStringValue: &*ns_text];
                let _: () = msg_send![subview, setHidden: Bool::NO];
                if let Some(font_cls) = AnyClass::get(c"NSFont") {
                    let font: *mut AnyObject = msg_send![
                        font_cls,
                        monospacedSystemFontOfSize: font_size,
                        weight: font_weight
                    ];
                    if !font.is_null() {
                        let _: () = msg_send![subview, setFont: font];
                    }
                }
                return;
            }
        }

        let Some(tf_cls) = AnyClass::get(c"NSTextField") else {
            return;
        };
        let alloc: *mut AnyObject = msg_send![tf_cls, alloc];
        if alloc.is_null() {
            return;
        }
        let label: *mut AnyObject = msg_send![alloc, initWithFrame: hud_rect];
        if label.is_null() {
            return;
        }

        let _: () = msg_send![label, setTag: HUD_LABEL_TAG];
        let _: () = msg_send![label, setBezeled: Bool::NO];
        let _: () = msg_send![label, setDrawsBackground: Bool::NO];
        let _: () = msg_send![label, setEditable: Bool::NO];
        let _: () = msg_send![label, setSelectable: Bool::NO];
        let cell: *mut AnyObject = msg_send![label, cell];
        if !cell.is_null() {
            let _: () = msg_send![cell, setWraps: Bool::YES];
        }
        // Layer backing is required for the drop shadow to composite crisply
        // over busy game scenes without an opaque background bar.
        let _: () = msg_send![label, setWantsLayer: Bool::YES];

        if let Some(color_cls) = AnyClass::get(c"NSColor") {
            let bg: *mut AnyObject = msg_send![color_cls, clearColor];
            if !bg.is_null() {
                let _: () = msg_send![label, setBackgroundColor: bg];
            }
            let fg: *mut AnyObject = msg_send![color_cls, whiteColor];
            if !fg.is_null() {
                let _: () = msg_send![label, setTextColor: fg];
            }
        }

        if let Some(font_cls) = AnyClass::get(c"NSFont") {
            // `monospacedSystemFontOfSize:weight:` takes two CGFloat (f64) arguments.
            let font: *mut AnyObject = msg_send![
                font_cls,
                monospacedSystemFontOfSize: font_size,
                weight: font_weight
            ];
            if !font.is_null() {
                let _: () = msg_send![label, setFont: font];
            }
        }

        if let Some(shadow_cls) = AnyClass::get(c"NSShadow") {
            let shadow_alloc: *mut AnyObject = msg_send![shadow_cls, alloc];
            if !shadow_alloc.is_null() {
                let shadow: *mut AnyObject = msg_send![shadow_alloc, init];
                if !shadow.is_null() {
                    let _: () =
                        msg_send![shadow, setShadowOffset: NSSize::new(0.0, -1.0)];
                    let _: () = msg_send![shadow, setShadowBlurRadius: 2.5f64];
                    if let Some(color_cls) = AnyClass::get(c"NSColor") {
                        let shadow_color: *mut AnyObject = msg_send![
                            color_cls,
                            colorWithCalibratedRed: 0.0f64,
                            green: 0.0f64,
                            blue: 0.0f64,
                            alpha: 0.95f64
                        ];
                        if !shadow_color.is_null() {
                            let _: () = msg_send![shadow, setShadowColor: shadow_color];
                        }
                    }
                    let _: () = msg_send![label, setShadow: shadow];
                }
            }
        }

        let _: () = msg_send![label, setStringValue: &*ns_text];

        let _: () = msg_send![content, addSubview: label];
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
        if ns_view.is_null() {
            return;
        }
        let ns_window: *mut AnyObject = msg_send![ns_view, window];
        if ns_window.is_null() {
            return;
        }
        let content: *mut AnyObject = msg_send![ns_window, contentView];
        if content.is_null() {
            return;
        }
        let subviews: *mut AnyObject = msg_send![content, subviews];
        if subviews.is_null() {
            return;
        }
        let count: usize = msg_send![subviews, count];
        for i in 0..count {
            let subview: *mut AnyObject = msg_send![subviews, objectAtIndex: i];
            if subview.is_null() {
                continue;
            }
            let tag: isize = msg_send![subview, tag];
            if tag == HUD_LABEL_TAG {
                let hidden = if visible { Bool::NO } else { Bool::YES };
                let _: () = msg_send![subview, setHidden: hidden];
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
                let _: () = msg_send![ns_app, activateIgnoringOtherApps: Bool::YES];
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
    fullscreen_scale: bool,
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
        if front_pid == target_pid {
            let _: () = msg_send![ns_window, orderFrontRegardless];
            if fullscreen_scale {
                // When fullscreen scaling is active, pin the overlay to the full
                // primary screen frame exactly once so it covers 100% of the
                // display and eliminates the black vertical bar on the right
                // edge. The fallback bounds (target window size) must NOT be used
                // here because the captured window aspect (1.681) differs from
                // the display aspect (1.600), leaving margins if we use them.
                let (_sx, _sy, sw, sh) = primary_screen_bounds();
                apply_window_frame(
                    ns_window,
                    NSRect::new(
                        NSPoint::new(0.0, 0.0),
                        NSSize::new(sw.max(1.0), sh.max(1.0)),
                    ),
                );
            } else {
                let (x, y, w, h) = fallback;
                snap_to_sc_rect(window, x, y, w, h);
            }
        } else if front_pid != self_pid {
            let _: () = msg_send![ns_window, orderOut: std::ptr::null_mut::<AnyObject>()];
        }
    }
}

/// Bounds of the primary display in ScreenCaptureKit coordinates (top-left origin).
///
/// The primary screen is always `NSScreen::screens[0]`: its AppKit frame origin
/// is `(0, 0)` and its height is the reference height, so no Y flip is required.
/// Using `mainScreen` here would return the wrong geometry when the key window
/// sits on a secondary display, shifting the overlay and leaving a right-edge gap.
pub fn primary_screen_bounds() -> (f64, f64, f64, f64) {
    unsafe {
        let Some(screen_cls) = AnyClass::get(c"NSScreen") else {
            return (0.0, 0.0, 1920.0, 1080.0);
        };
        let screens: *mut AnyObject = msg_send![screen_cls, screens];
        let mut screen: *mut AnyObject = std::ptr::null_mut();
        if !screens.is_null() {
            let count: usize = msg_send![screens, count];
            if count > 0 {
                screen = msg_send![screens, objectAtIndex: 0usize];
            }
        }
        if screen.is_null() {
            screen = msg_send![screen_cls, mainScreen];
        }
        if screen.is_null() {
            return (0.0, 0.0, 1920.0, 1080.0);
        }
        let frame: NSRect = msg_send![screen, frame];
        let w = if frame.size.width.is_finite() && frame.size.width > 0.0 {
            frame.size.width
        } else {
            1920.0
        };
        let h = if frame.size.height.is_finite() && frame.size.height > 0.0 {
            frame.size.height
        } else {
            1080.0
        };
        (0.0, 0.0, w, h)
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CGPoint {
    x: f64,
    y: f64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CGSize {
    width: f64,
    height: f64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CGRect {
    origin: CGPoint,
    size: CGSize,
}

// Minimal CoreGraphics / CoreFoundation FFI for live WindowServer bounds,
// intentionally declared here rather than adding a new crate to Cargo.toml.
#[link(name = "CoreGraphics", kind = "framework")]
extern "C" {
    fn CGWindowListCopyWindowInfo(option: u32, relative_to_window: u32) -> *const c_void;
    fn CGRectMakeWithDictionaryRepresentation(dict: *const c_void, rect: *mut CGRect) -> bool;
    static kCGWindowBounds: *const c_void;
    fn CFArrayGetCount(the_array: *const c_void) -> isize;
    fn CFArrayGetValueAtIndex(the_array: *const c_void, idx: isize) -> *const c_void;
    fn CFDictionaryGetValue(the_dict: *const c_void, key: *const c_void) -> *const c_void;
    fn CFRelease(cf: *const c_void);
}

/// `kCGWindowListOptionIncludingWindow` (1 << 3).
const CG_WINDOW_LIST_OPTION_INCLUDING_WINDOW: u32 = 1 << 3;

/// Reads the real-time logical bounds `(x, y, width, height)` of a window
/// (top-left ScreenCaptureKit coordinates) directly from the WindowServer.
/// `SCWindow::frame()` is cached and can stay stale after fullscreen/windowed
/// transitions; this query always reflects the live window geometry.
pub fn live_window_bounds(window_id: u32) -> Option<(f64, f64, f64, f64)> {
    if window_id == 0 {
        return None;
    }
    unsafe {
        let list =
            CGWindowListCopyWindowInfo(CG_WINDOW_LIST_OPTION_INCLUDING_WINDOW, window_id);
        if list.is_null() {
            return None;
        }
        let count = CFArrayGetCount(list);
        let mut result = None;
        if count > 0 {
            let dict = CFArrayGetValueAtIndex(list, 0);
            if !dict.is_null() && !kCGWindowBounds.is_null() {
                let bounds_ref = CFDictionaryGetValue(dict, kCGWindowBounds);
                if !bounds_ref.is_null() {
                    let mut rect = CGRect {
                        origin: CGPoint { x: 0.0, y: 0.0 },
                        size: CGSize {
                            width: 0.0,
                            height: 0.0,
                        },
                    };
                    if CGRectMakeWithDictionaryRepresentation(bounds_ref, &mut rect)
                        && rect.size.width > 0.0
                        && rect.size.height > 0.0
                    {
                        result = Some((
                            rect.origin.x,
                            rect.origin.y,
                            rect.size.width,
                            rect.size.height,
                        ));
                    }
                }
            }
        }
        CFRelease(list);
        result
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
