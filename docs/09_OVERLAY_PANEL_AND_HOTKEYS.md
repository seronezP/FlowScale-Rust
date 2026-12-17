# 09 — Overlay Window, Control Panel, HUD & Global Hotkeys

This layer implements the native AppKit/CoreGraphics shell around the Metal
renderer: two `winit` windows (a decorated idle Control Panel and a borderless
click-through capture overlay), the telemetry HUD label attached to the overlay
`NSView`, and system-wide F-key/Ctrl+Q input capture. It also contains the
live WindowServer bounds query used by the ScreenCaptureKit pipeline.

Source files:

- `src/overlay/window.rs` — overlay NSWindow configuration, coordinate
  conversion, live bounds, HUD label, front/hide helpers
- `src/overlay/panel.rs` — native Control Panel subviews and polling state
  machine (`PanelAction`)
- `src/overlay/hotkeys.rs` — global hotkey state, CGEventTap, key-state polling
- `src/overlay/mod.rs` — re-exports `hotkeys::*`, `panel::*`, `window::*`
- `src/main.rs` — window creation, event-loop wiring, hotkey dispatch,
  panel action handling, 50 ms overlay sync and HUD updates

All AppKit/CoreGraphics calls in this layer are made from the main thread on
`FlowScaleApp`'s event loop (`ControlFlow::Poll`). There is no separate UI
thread.

---

## 1. Responsibilities

| Component | Responsibility |
|---|---|
| `window` module | Owns low-level AppKit/CoreGraphics FFI helpers used by the app: overlay window style and window level, backing scale, top-left ↔ bottom-left coordinate conversion, live target bounds, frontmost PID, HUD label creation/visibility, panel foregrounding, accessory activation policy. |
| `panel` module | Builds and polls the native 420×340 Control Panel (`NSPopUpButton`s + prominent `NSButton`) and emits `PanelAction` values to update `Settings`, engine selection, quality, scaling, or capture state. |
| `hotkeys` module | Captures F6–F11 and Ctrl+Q globally through a listen-only `CGEventTap` plus `CGEventSource` state polling, converts them into edge-triggered `GlobalHotkey` queue entries, and drains them on redraws. |
| `main` wiring | Creates both windows, drives visibility between Idle/Countdown/Capture, calls the 50 ms overlay sync/resize path, updates HUD text every 0.5 s from `Telemetry`, and dispatches hotkeys/actions. |

---

## 2. Window Architecture

```text
                              AppKit / WindowServer
┌─────────────────────────────────────────────────────────────────────────────┐
│  Control Panel window ("FlowScale", decorated, 420x340, winit)              │
│   contentView (winit NSView)                                                │
│     └─ container NSView (420x340, layer-backed, opaque window bg)           │
│          ├─ title NSTextField "FlowScale"                                   │
│          ├─ 4 × (label + NSPopUpButton)                                     │
│          └─ NSButton action ("Scale (5s) [F6]" / countdown / "Stop [F6]")   │
│                                                                             │
│  Overlay window ("FlowScale Overlay", borderless, transparent, click-through)│
│   NSWindow level 1000, hidesOnDeactivate=NO, ignoresMouseEvents=YES,         │
│   collectionBehavior=CanJoinAllSpaces|Stationary|FullScreenAuxiliary (273)   │
│   contentView (winit NSView)                                                │
│     ├─ CAMetalLayer (attached by Presenter)                                 │
│     └─ NSTextField tag 'HUD1' (lazy, frame top-left 12, h-54, 780x44)       │
└─────────────────────────────────────────────────────────────────────────────┘

WindowServer / CGWindowList                  NSWorkspace
        │ live_window_bounds(id)                  │ frontmost_pid()
        ▼                                          ▼
   ScreenCapture::target_bounds           F6 targeting + overlay auto-hide
```

The two windows are created once in `resumed`:

- **Panel** — `with_title("FlowScale")`, `inner_size(420, 340)`, decorated.
  Visible in Idle/Countdown; hidden while capturing.
- **Overlay** — `with_title("FlowScale Overlay")`, borderless, transparent,
  not resizable, initially hidden, created with a separate hidden window and
  configured by `configure_overlay_window`. `Presenter::new` attaches a
  `CAMetalLayer` to its `NSView`. Visible only during capture.

`FlowScaleApp::driver_window()` selects the panel while idle and the overlay
while capturing; `about_to_wait` requests a redraw on that driver window every
event-loop iteration, which keeps panel polling, the HUD and hotkey draining
running under `ControlFlow::Poll`.

---

## 3. `overlay/window.rs`

### 3.1 Constants

```rust
const OVERLAY_WINDOW_LEVEL: isize = 1000;
const HUD_LABEL_TAG: isize = 0x48554431; // ASCII 'HUD1'
```

- `OVERLAY_WINDOW_LEVEL = 1000` corresponds to
  `NSScreenSaverWindowLevel` / `CGWindowLevelForKey(kCGScreenSaverWindowLevelKey)`.
  It is intentionally far above `NSStatusWindowLevel` (25) so borderless
  fullscreen OpenGL/Metal games cannot cover the overlay.
- `HUD_LABEL_TAG = 0x48554431` (`'H' 'U' 'D' '1'`) identifies the telemetry
  label among content-view subviews without storing an Objective-C pointer.

### 3.2 `window_backing_scale(window: &Window) -> f64`

```rust
pub fn window_backing_scale(window: &Window) -> f64
```

Reads the live backing scale factor directly from AppKit instead of trusting
`winit::Window::scale_factor()`, which caches a value that can become stale
after an exclusive display-mode switch (for example 1280×800 / 1440×900
fullscreen on an M1 MacBook). The real scale is used for:

- capture pixel dimensions (`pixel_w = round(logical_w * scale)`),
- `Presenter::resize(..., scale)` → `CAMetalLayer.contentsScale`,
- dynamic overlay pixel-size change detection in the 50 ms sync loop.

Mechanics:

1. Start with `cached = window.scale_factor()`.
2. Obtain `RawWindowHandle::AppKit(appkit)` via `window.window_handle()`.
3. Cast `appkit.ns_view.as_ptr()` to `*mut AnyObject`; null-check it.
4. Send `[ns_view window]`; null-check the returned `NSWindow*`.
5. Send `[ns_window backingScaleFactor] -> f64`.
6. Return it if finite and `> 0.0`; otherwise return `cached`.

Any failure (non-AppKit handle, null view/window, invalid value) falls back to
winit's cached scale rather than panicking.

### 3.3 `configure_overlay_window(window: &Window)`

```rust
pub fn configure_overlay_window(window: &Window)
```

Called once immediately after overlay creation, before `Presenter::new`
attaches the `CAMetalLayer`. It enables/verifies the following native
properties:

| AppKit message | Value | Effect |
|---|---|---|
| `setLevel:` | `1000` | Screen-saver window level; stays above borderless fullscreen games. |
| `setHidesOnDeactivate:` | `NO` | AppKit does not auto-hide when FlowScale loses activation; visibility is controlled manually by `sync_overlay_with_target`. |
| `setOpaque:` | `NO` | Window can composite transparent margins around the aspect-fitted Metal viewport. |
| `setBackgroundColor:` | `[NSColor clearColor]` | Transparent window backing (guarded by `NSColor` class availability and non-null color). |
| `setCollectionBehavior:` | `(1<<0) \| (1<<4) \| (1<<8)` = `273` | `CanJoinAllSpaces` (1<<0), `Stationary` (1<<4), `FullScreenAuxiliary` (1<<8): visible on every Space, stationary in Mission Control/Space switching, and allowed above fullscreen apps/Spaces. |
| `setIgnoresMouseEvents:` | `YES` | Click-through overlay: mouse events pass to the captured app underneath. |
| `setHasShadow:` | `NO` | No window drop shadow around the borderless overlay. |

If the window handle is unavailable, any pointer is null, or the `NSColor`
class is missing, the corresponding step is skipped safely.

### 3.4 `apply_window_frame(ns_window, rect)` (private unsafe helper)

```rust
unsafe fn apply_window_frame(ns_window: *mut AnyObject, rect: NSRect)
```

1. `[ns_window setFrame:rect display:NO]`.
2. Explicitly mirror the new size onto `[ns_window contentView]` with frame
   `(0, 0, rect.size.width, rect.size.height)`.

AppKit can defer propagating a native `NSWindow::setFrame:` to the content
view until its next layout pass; `Presenter::sync_layer_frame` reads
`NSView::bounds` every frame. Mirroring the content view frame immediately
prevents a stale `CAMetalLayer` frame (cropped/stretched overlay) right after a
fullscreen transition. It is used from `sync_overlay_with_target` when pinning
the overlay to the full primary screen frame.

### 3.5 `snap_to_sc_rect(window, sc_x, sc_y, sc_w, sc_h)`

```rust
pub fn snap_to_sc_rect(window: &Window, sc_x: f64, sc_y: f64, sc_w: f64, sc_h: f64)
```

Positions the overlay window from ScreenCaptureKit/CoreGraphics top-left-origin
logical coordinates to AppKit bottom-left-origin global coordinates.

Coordinate conversion:

```text
ScreenCaptureKit / CGWindowList (top-left origin, Y down)
    (sc_x, sc_y)
       ┌──────────────────────────┐
       │  sc_w × sc_h             │
       └──────────────────────────┘
Primary display height = NSScreen.screens[0].frame.size.height

AppKit NSWindow (bottom-left origin, Y up)
       ┌──────────────────────────┐
       │  sc_w × sc_h             │  y = primary_height - (sc_y + sc_h)
       └──────────────────────────┘
    (sc_x, cocoa_y)
```

Steps:

1. Resolve `NSWindow*` through the winit `NSView`; return if null.
2. Get `NSScreen.screens`. `screens[0]` is treated as the primary screen
   (AppKit frame origin `(0, 0)`); read its frame via `objectAtIndex: 0`.
   `mainScreen` is deliberately not used because it reflects the key window's
   display and gives wrong geometry on multi-monitor setups.
3. Compute `primary_height = screens[0].frame.height`, or `900.0` if no screens
   were returned.
4. Compute:
   ```rust
   let cocoa_y = primary_height - (sc_y + sc_h);
   let target_rect = NSRect::new(
       NSPoint::new(sc_x, cocoa_y),
       NSSize::new(sc_w.max(1.0), sc_h.max(1.0)),
   );
   ```
5. **Exact-primary special case:** if `|sc_x| < 0.5`, `|sc_y| < 0.5`,
   `|sc_w - primary_w| < 0.5` and `|sc_h - primary_h| < 0.5`, replace
   `target_rect` with the primary screen's own `frame` directly. This avoids
   residual X offsets or right-edge strips caused by floating-point drift in
   the Y-flip math when the overlay covers the entire primary display.
6. `[ns_window setFrame:target_rect display:NO]`.
7. Mirror the applied size to `contentView`:
   `contentView.setFrame((0, 0, target_rect.size.width, target_rect.size.height))`.
   (`NSWindow` has no `-bounds` selector; only `NSView` does, so asking the
   window for bounds would raise `unrecognized selector`.)

Note that the function uses the primary display height as the flip reference
for every target; it does not adjust for secondary displays with independent
origins/heights or display arrangements above/below the primary display. It
also uses the full screen `frame` (including menu-bar/notch area), not
`visibleFrame`.

### 3.6 `sync_overlay_with_target(window, _window_id, target_pid, fallback, fullscreen_scale)`

```rust
pub fn sync_overlay_with_target(
    window: &Window,
    _window_id: u32,
    target_pid: i32,
    fallback: (f64, f64, f64, f64),
    fullscreen_scale: bool,
)
```

Called by `main` during capture approximately every 50 ms
(`FOCUS_CHECK_INTERVAL`) and immediately after starting capture. It performs
Cmd+Tab auto-hide and live bounds synchronization:

```text
front_pid = NSWorkspace.frontmostApplication.processIdentifier
self_pid  = std::process::id()

front_pid == target_pid
    YES ──► orderFrontRegardless (does NOT make key)
            ├─ fullscreen_scale == true:
            │     primary_screen_bounds()
            │     apply_window_frame(NSWindow, (0,0,sw,sh))
            └─ fullscreen_scale == false:
                  snap_to_sc_rect(fallback bounds)
            Then, regardless of flag:
              if fallback ≈ (0, 0, NSScreen.screens[0].frame.size) within 1 pt:
                  apply_window_frame(NSWindow, NSScreen.screens[0].frame)

front_pid == self_pid
    (and != target_pid) ──► do nothing (leave current visibility)

otherwise (another app is frontmost)
    orderOut:NSWindow (hide overlay)
```

Details:

- `_window_id` is currently unused; target bounds are supplied by the caller
  through `fallback` (main computes `overlay_bounds()` from
  `primary_screen_bounds()` in fullscreen mode or `capture.target_bounds()` in
  windowed mode).
- When the target is frontmost, `orderFrontRegardless` shows the overlay
  without making it key, appropriate for a click-through overlay.
- Fullscreen mode ignores the captured window's fallback size and pins the
  overlay to the full primary screen `frame` (origin `0,0`, full width/height),
  avoiding right-edge margins when the catch window aspect differs from the
  display aspect (for example 1.681 captured vs 1.600 display). It uses
  `NSScreen::frame()`, not `visibleFrame()`, so the menu bar/notch area is
  included and no top gap appears.
- The secondary exact-screen check after `snap_to_sc_rect` pins the overlay to
  the primary screen frame whenever `fallback` itself covers the full primary
  screen (x/y within 0.5 pt, w/h within 1.0 pt), even if `fullscreen_scale` is
  false. This handles a target window whose bounds are fullscreen-sized.
- When FlowScale itself is frontmost, the overlay is left in its current state
  (neither forced front nor hidden), avoiding flicker while interacting with
  FlowScale UI.
- If `frontmost_pid()` fails and returns `0`, it differs from both `target_pid`
  and `self_pid`, so the overlay is hidden.

### 3.7 `primary_screen_bounds() -> (f64, f64, f64, f64)`

```rust
pub fn primary_screen_bounds() -> (f64, f64, f64, f64)
```

Returns `(0.0, 0.0, width, height)` of `NSScreen.screens[0]`:

1. If `NSScreen` class is missing → `(0.0, 0.0, 1920.0, 1080.0)`.
2. Read `screens`; if non-null and count > 0, take `objectAtIndex: 0`.
3. If no screen, fall back to `NSScreen.mainScreen`.
4. If still null → `(0.0, 0.0, 1920.0, 1080.0)`.
5. Read `frame`; substitute 1920/1080 individually for non-finite or
   non-positive width/height.

The returned origin is always `(0, 0)` because the primary screen frame in
AppKit has origin `(0, 0)`; the tuple is used both as the fullscreen overlay
bounds and as the trigger for the exact-screen pinning check.

### 3.8 `live_window_bounds(window_id: u32) -> Option<(f64, f64, f64, f64)>`

```rust
pub fn live_window_bounds(window_id: u32) -> Option<(f64, f64, f64, f64)>
```

Returns the current logical WindowServer bounds `(x, y, width, height)` in
top-left ScreenCaptureKit/CoreGraphics coordinates. `SCWindow::frame()` is
cached and can remain stale after a fullscreen/windowed transition; this query
reads live geometry instead. It is called by `ScreenCapture::target_bounds`
when present, with the cached SCWindow frame as fallback.

Implementation (minimal FFI declared inside `window.rs` to avoid adding a
crate):

```rust
#[repr(C)] struct CGPoint { x: f64, y: f64 }
#[repr(C)] struct CGSize  { width: f64, height: f64 }
#[repr(C)] struct CGRect  { origin: CGPoint, size: CGSize }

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

const CG_WINDOW_LIST_OPTION_INCLUDING_WINDOW: u32 = 1 << 3;
```

Flow:

1. `window_id == 0` → `None`.
2. Call `CGWindowListCopyWindowInfo(1 << 3 /* IncludingWindow */, window_id)`.
   If null → `None`.
3. Get CFArray count; if zero skip to release.
4. Take dictionary at index 0 (`CFArrayGetValueAtIndex` returns borrowed
   reference), look up `kCGWindowBounds` with `CFDictionaryGetValue`.
5. Convert the dictionary representation into `CGRect` with
   `CGRectMakeWithDictionaryRepresentation`; accept only if conversion
   succeeds and `width > 0.0 && height > 0.0`.
6. Return `Some((origin.x, origin.y, size.width, size.height))`.
7. Always `CFRelease(list)` on the owned array returned by
   `CGWindowListCopyWindowInfo` (the dictionary/values obtained from it are
   borrowed and not released).

Any null pointer, missing key, parse failure, zero-size window, or zero
`window_id` yields `None`.

### 3.9 `frontmost_pid() -> i32`

```rust
pub fn frontmost_pid() -> i32
```

Uses AppKit messaging:

1. `[NSWorkspace sharedWorkspace]` (returns 0 if class/workspace null).
2. `[workspace frontmostApplication]` (returns 0 if null).
3. `[app processIdentifier]` as `i32`.

Used for F6 immediate capture targeting and for `sync_overlay_with_target`.
It indicates the application owning the active/frontmost app, not a specific
window.

### 3.10 Telemetry HUD: `update_hud_text` and `set_hud_visible`

```rust
pub fn update_hud_text(window: &Window, text: &str)
pub fn set_hud_visible(window: &Window, visible: bool)
```

The HUD is a tagged `NSTextField` subview added lazily to the overlay window's
winit `NSView`.

#### `update_hud_text(window, text)`

1. Reject missing/non-AppKit handle or null `ns_view`, `NSWindow`, or
   `contentView` — it never touches `subviews`/`addSubview:` on a null content
   view.
2. Read `content.bounds` (AppKit points, bottom-left content coordinates).
3. Compute the fixed HUD frame:
   ```text
   x      = 12.0
   y      = max(content_bounds.height - 54.0, 4.0)
   width  = 780.0
   height = 44.0
   ```
   Since the default `NSView` coordinate system is bottom-left origin, this
   places the label near the top-left of the overlay, just below the top edge,
   clamped to `y = 4.0` on very short views.
4. Scan `content.subviews` for a subview whose `tag == HUD_LABEL_TAG`:
   - If found: `setFrame:hud_rect`, `setStringValue:text`, `setHidden:NO`,
     then return. The background/font/style are not re-applied.
5. If not found, create it via raw `NSTextField` allocation:
   - `initWithFrame:hud_rect`
   - `setTag: HUD_LABEL_TAG`
   - `setBezeled:NO`, `setDrawsBackground:YES`, `setEditable:NO`,
     `setSelectable:NO`
   - `[label cell] setWraps:YES` if the cell is non-null
   - background `NSColor` calibrated RGBA `(0.05, 0.05, 0.08, alpha 0.72)`
   - text color `whiteColor` (guarded by `NSColor` availability)
   - font `NSFont.monospacedSystemFontOfSize:12.0 weight:0.4`
   - `setStringValue:text`
   - `[content addSubview:label]`

The label has a dark translucent background, white 12-point monospaced text,
wrapping enabled, and is non-editable/non-selectable.

#### `set_hud_visible(window, visible)`

Scans `contentView.subviews`, and for every subview with tag `HUD_LABEL_TAG`
sends `setHidden:!visible`. It does **not** create the label if absent, so it
is a no-op before the first `update_hud_text` call. Null handles/content view
return silently. It only touches the passed window (the overlay), never the
Control Panel.

#### Wiring and timing

- `main` calls `update_hud_text(win, &hud_str)` only when
  `Telemetry::tick_hud(...)` returns `Some` (at most once every 0.5 s), after
  presenting the frame. It also sets the overlay window title to the same
  string (`win.set_title(&hud_str)`); the borderless window title is native
  window metadata while the tagged label renders the visible HUD.
- `start_capture` calls `set_hud_visible(&overlay, true)` before the first
  HUD tick; on a fresh session the label may not exist yet, and the next
  `update_hud_text` creates it with `hidden = NO`.
- `stop_capture` calls `set_hud_visible(&overlay, false)`, leaving the label
  object attached but hidden for the next session.
- The HUD string includes mode, engine badge (`VT`/`VT*`/`CLASSIC`/
  `NEURAL`/`NEURAL*`), quality, optional `| MFX`, `30cap`/`uncap`, optional
  `| SPLIT`, FPS/GPU stats, and key hints (`F6`–`F11`).

### 3.11 `show_window_front(window)` and `hide_from_dock()`

```rust
pub fn show_window_front(window: &Window)
pub fn hide_from_dock()
```

- **`show_window_front`**: used by `main` when stopping capture to bring the
  Control Panel back after the overlay was active/hidden. Calls
  `[NSApplication.sharedApplication activateIgnoringOtherApps:YES]`, then
  `[ns_window orderFrontRegardless]` and
  `[ns_window makeKeyAndOrderFront:nil]`. Null window returns early.
- **`hide_from_dock`**: calls
  `[NSApplication.sharedApplication setActivationPolicy:1]`
  (`NSApplicationActivationPolicyAccessory`, hiding the Dock icon). It is a
  public helper but is not called anywhere in the current source tree.

---

## 4. `overlay/panel.rs`

### 4.1 Public types and state

```rust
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
```

`PanelAction` is the only output of the Control Panel. It represents one
user-initiated change detected during a poll.

```rust
struct PanelHandles {
    view: usize,          // host winit NSView* (identity check)
    container: usize,     // container NSView*
    mode_popup: usize,    // NSPopUpButton* Frame Generation
    engine_popup: usize,  // NSPopUpButton* Engine
    quality_popup: usize, // NSPopUpButton* Quality
    scaling_popup: usize, // NSPopUpButton* Scaling
    action_button: usize, // NSButton* Scale/Stop
    last_button_title: String,
    last_vt_label: String,
    last_mode: isize,     // last observed/expected popup index
    last_engine: isize,
    last_quality: isize,
    last_scaling: isize,
    visible: bool,        // container hidden state
}

static PANEL_STATE: OnceLock<Mutex<Option<PanelHandles>>> = OnceLock::new();
```

Objective-C object pointers are stored as `usize` (and cast back on use) inside
a process-global `Mutex<Option<PanelHandles>>`. All UI operations happen on the
main thread, but the mutex makes the static state safe for Rust's `Send`/`Sync`
requirements and recovers from poisoning via
`unwrap_or_else(|poisoned| poisoned.into_inner())`.

The panel deliberately avoids Objective-C target/action subclasses: every
interaction is polled from Rust using `indexOfSelectedItem`, `state()`, and the
`last_*` caches.

### 4.2 Layout (420×340 points, AppKit bottom-left origin)

```text
 y=340
 +--------------------------------------------------+  x=0..420
 |  FlowScale                        (24,292 372x26) |  title 18 pt bold
 |                                                  |
 |  Frame Generation     [ Off  v ]  y=246          |  label 24,247 134x22
 |  Engine               [ VT/CLASSIC/NEURAL v ] y=202
 |  Quality              [ Perf/Bal/Quality v ]  y=158
 |  Scaling              [ Fullscreen/Windowed v ] y=114
 |                                                  |
 |  [           Scale (5s) [F6]             ] y=38   |  x=24 372x46, 14 pt bold
 +--------------------------------------------------+  y=0
```

Exact frames and contents:

| Control | Label frame `(x, y, w, h)` | Popup frame `(x, y, w, h)` | Items (index order) |
|---|---|---|---|
| Title | `(24, 292, 372, 26)` "FlowScale" 18 pt bold | — | — |
| Frame Generation | `(24, 247, 134, 22)` 13 pt | `(164, 246, 232, 26)` | `"Off"` (0), `"x2"` (1), `"x3"` (2), `"x4"` (3) |
| Engine | `(24, 203, 134, 22)` | `(164, 202, 232, 26)` | `"VT (Apple VideoToolbox)"` (0), `"CLASSIC (Optical Flow)"` (1), `"NEURAL (FlowMaskLite)"` (2) |
| Quality | `(24, 159, 134, 22)` | `(164, 158, 232, 26)` | `"Performance"` (0), `"Balanced"` (1), `"Quality"` (2) |
| Scaling | `(24, 115, 134, 22)` | `(164, 114, 232, 26)` | `"Fullscreen + MetalFX"` (0), `"Windowed (No Upscale)"` (1) |
| Action button | — | `(24, 38, 372, 46)` | title starts `"Scale (5s) [F6]"` |

The row arrays are fixed `[&str; 4]` padded with empty strings; `item_count` is
computed with `take_while(|s| !s.is_empty())`, so only real items are added to
each popup. Every popup is initialized with `selectItemAtIndex:0`.

Constructor behavior:

- **Container**: an `NSView` with frame `(0, 0, 420, 340)` added as a subview to
  the panel window's winit `NSView`. It sets `wantsLayer = true` and assigns
  the layer background color from `[NSColor windowBackgroundColor].CGColor`
  (if the layer is non-null), giving an opaque system background over anything
  behind the panel controls.
- **Labels** (`create_label`): `NSTextField` with bezel off, background not
  drawn, not editable, not selectable, `NSString` title, system font (bold or
  regular depending on caller), `NSColor.labelColor`.
- **Popups** (`create_popup`): `NSPopUpButton` with
  `initWithFrame:pullsDown:NO`, each item added with `addItemWithTitle:`,
  first item selected.
- **Action button** (`create_action_button`): `NSButton` with
  `setButtonType:1` (`NSButtonTypePushOnPushOff`: clicking toggles `state`
  between 0 and 1), `setBezelStyle:1` (rounded bezel), bold 14 pt system font,
  initial title `"Scale (5s) [F6]"`.
- **Ownership/visibility detail**: `alloc`/`init` objects are added to the
  container (`addSubview:` retains them); the code keeps raw pointers in
  `PanelHandles` and does not explicitly release the initial `+1` ownership.

### 4.3 Index mapping helpers

Private pure functions map between Rust state and AppKit popup indices:

| Domain | Index ↔ Value |
|---|---|
| `FgMode` | 0 `Off`, 1 `X2`, 2 `X3`, 3 `X4` |
| `EngineKind` | 0 `Vt`, 1 `Classic`, 2 `Neural` |
| `FgQuality` | 0 `Performance`, 1 `Balanced`, 2 `Quality` |
| `fullscreen_scale` | 0 `true`, 1 `false` (Scaling popup) |

`index_to_*` returns `Option<_>` and ignores out-of-range indices.

Helpers:

- `popup_index(popup) -> isize`: sends `indexOfSelectedItem`.
- `set_popup_item_title(popup, idx, title)`: sends `[popup menu]`, checks null,
  sends `[menu itemAtIndex:idx]`, checks null, sends `setTitle:` with an
  `NSString`.
- `set_popup_index(popup, idx)`: reads `indexOfSelectedItem` first and only
  calls `selectItemAtIndex:` when it differs, avoiding redundant AppKit calls
  and change notifications.

### 4.4 `sync_control_panel` API

```rust
pub fn sync_control_panel(
    window: &Window,
    visible: bool,
    settings: &Settings,
    engine: EngineKind,
    engine_fallback: bool,
    countdown_secs: Option<u8>,
    is_capturing: bool,
) -> Option<PanelAction>
```

Parameters:

- `window`: the Control Panel winit window whose `NSView` hosts the container.
- `visible`: whether the panel should be shown (`true` while idle/countdown,
  `false` while capturing). Also controls whether an unbuilt panel is created.
- `settings`: authoritative application settings (`fg_mode`, `fg_quality`,
  `fullscreen_scale`). Engine selection comes from a separate parameter because
  `engine` lives on `FlowScaleApp`/`FrameGen`.
- `engine`: current selected `EngineKind` (VT/CLASSIC/NEURAL).
- `engine_fallback`: true when the selected engine is internally falling back
  to CLASSIC; used to update the VT popup item title to
  `"VT* (fallback: CLASSIC)"`. It does not rename the NEURAL item.
- `countdown_secs`: remaining countdown seconds (`None` when not counting down).
- `is_capturing`: controls the action button label (`"Stop [F6]"` while
  capturing).

Return: `None` or the **first** detected interaction/action on this call.

#### Execution order and state machine

```text
sync_control_panel
  │
  ├─ get ns_view; lock PANEL_STATE (recover poison)
  ├─ needs_build = no handles || handles.view != current ns_view
  │     └─ if needs_build:
  │           if !visible => return None (do not build hidden panel)
  │           build_panel(ns_view) and store handles
  ├─ update action button title if changed:
  │     is_capturing        -> "Stop [F6]"
  │     countdown_secs = n  -> "Capturing in max(n,1)..."
  │     else                -> "Scale (5s) [F6]"
  ├─ if handles.visible != visible:
  │     container.setHidden(!visible); handles.visible = visible
  ├─ if !visible => return None (stop before polling controls)
  │
  ├─ 1. Frame Generation popup:
  │      current = popup.index; if current != last_mode:
  │          last_mode = current
  │          if valid => return Some(SetFgMode(...))   // first action wins
  │      if current != desired_mode: set_popup_index(desired)
  │
  ├─ 2. Engine popup:
  │      update item 0 title to VT or VT* fallback label if changed
  │      current = popup.index; if current != last_engine:
  │          last_engine = current
  │          if valid => return Some(SetEngine(...))
  │      if current != desired_engine: select desired
  │
  ├─ 3. Quality popup:
  │      same change-detect / return-on-action / programmatic sync
  │
  ├─ 4. Scaling popup:
  │      desired = if settings.fullscreen_scale { 0 } else { 1 }
  │      if current != last_scaling:
  │          last_scaling = current
  │          if current == 0 || current == 1:
  │              return Some(SetFullscreenScale(current == 0))
  │      if current != desired: select desired
  │
  └─ 5. Action button:
         state = button.state()
         if state != 0:
             button.setState(0)                     // consume toggle
             return Some(ToggleCapture)
         return None
```

Important properties:

- **Polling change detector**: `last_*` stores the last index observed or
  programmatically enforced. If AppKit's `indexOfSelectedItem` differs from
  `last_*`, the user changed the popup; the code records the new index and
  immediately returns the corresponding action. On the next call the
  authoritative `settings` have been updated by `main`, so `current == desired`
  and no synthetic action is emitted.
- **Programmatic synchronization**: if the UI index differs from `settings`
  without differing from `last_*` (for example after external setting changes),
  `set_popup_index` updates AppKit and sets `last_* = desired`, so it does not
  fire an action.
- **First-action-only**: all checks use early `return`, so only one control
  change is delivered per `sync_control_panel` call. If two controls changed
  before the next frame, the remaining change is picked up on the following
  call (the button's `state` remains 1 until its turn).
- **Hidden panel**: while hidden (`visible == false`), the button title and
  hidden flag are kept up to date, then polling stops. Popups are not synced
  until the panel is visible again.
- **Initial UI sync**: on first build, `last_*` start at 0 for all popups.
  Because defaults are `FgMode::X2` (index 1), `VT` (0), `Performance` (0),
  and `fullscreen_scale = false` (scaling index 1), the first visible call
  sees `current == last` (no user action) and then programmatically selects
  the desired indices, writing `last_* = desired`.
- **VT fallback title**: `set_popup_item_title` is called only when the label
  string changes. The Engine popup always keeps all three items; fallback is
  indicated by changing item 0 to `"VT* (fallback: CLASSIC)"`.

### 4.5 Main-loop action handling

`main.rs` calls `sync_control_panel` each redraw while the panel window exists
(with `visible = self.capture.is_none()`), then passes any `PanelAction` to
`FlowScaleApp::handle_panel_action`:

| `PanelAction` | Handler effect |
|---|---|
| `ToggleCapture` | If capturing → `stop_capture()`. If a countdown is active → cancel it (`countdown_deadline = None`, print). Otherwise → `start_countdown()` (5 s countdown; unlike global F6, the panel button never captures frontmost immediately). |
| `SetFgMode(mode)` | Sets `settings.fg_mode = mode`, calls `rebuild_pacer()` (`PacerMath::new` with current `predictive`/`fg_mode`). |
| `SetEngine(engine)` | If capturing → `framegen.set_engine(engine)` and stores its returned selected engine; otherwise directly sets `self.engine = engine`. |
| `SetQuality(q)` | Sets `settings.fg_quality`, calls `framegen.apply_settings(q, artifact_suppression)` if active, and `presenter.set_quality(q)` if present. |
| `SetFullscreenScale(bool)` | Sets `settings.fullscreen_scale`; also sets `settings.upscale_mode` to `Lanczos3` (true) or `Off` (false) (note: `Presenter::present` ignores its `use_lanczos` argument and chooses MetalFX/Lanczos dynamically); calls `presenter.set_fullscreen_scale(bool)`. Overlay geometry changes on the next bounds sync. |

`main` calls `sync_control_panel` on start capture with `visible=false,
countdown_secs=None, is_capturing=true` so the hidden button title is already
`"Stop [F6]"`, and again on stop with `visible=true, is_capturing=false` before
showing and foregrounding the panel.

### 4.6 Panel edge cases and limitations

- **No target/action**: clicks only change AppKit control state; Rust must
  poll during a redraw. If redraws stop, the UI updates stop with them.
- **Fixed geometry**: all frames are absolute point coordinates for 420×340;
  no Auto Layout or autoresizing masks are configured. Resizing the panel
  window larger/smaller does not reflow controls, and the fixed container does
  not fill extra space.
- **Fallback badge mismatch for NEURAL**: `engine_fallback` is a generic
  "selected engine fell back to CLASSIC" flag. The panel only uses it to retitle
  the VT menu item to `"VT* (fallback: CLASSIC)"`; it does not add an asterisk
  to the NEURAL item (`"NEURAL (FlowMaskLite)"` stays unchanged, while the HUD
  badge uses `engine.badge(engine_fallback)` and shows `NEURAL*`).
- **Hidden rebuild**: if the window/NSView pointer changes while hidden,
  `needs_build` is true but `visible == false` returns `None` without cleaning
  up old handles; the panel is rebuilt on the next visible sync.
- **Pointer lifetime**: handles are raw `usize` addresses of AppKit objects
  owned by the window hierarchy. If a window/view were destroyed while stale
  handles persisted and a new object reused the same address, the code could
  treat it as the same panel; in normal app lifetime the two windows persist.
- **Mutex poisoning**: recovered with `into_inner()`, so a previous panic does
  not permanently disable the panel.

---

## 5. `overlay/hotkeys.rs`

### 5.1 Types and key mapping

```rust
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
```

| Index | macOS virtual keycode | Physical key | `GlobalHotkey` | Main action |
|---:|---:|---|---|---|
| 0 | 97 | F6 | `ToggleOverlay` | `toggle_capture_from_f6()` (debounced 200 ms; stop capture / start 5 s countdown / immediate frontmost capture) |
| 1 | 98 | F7 | `CycleMode` | `cycle_mode()`: Off → x2 → x3 → x4 → Off; rebuilds pacer |
| 2 | 100 | F8 | `ToggleNeural` | `cycle_engine()`: VT → CLASSIC → NEURAL → VT (despite variant name) |
| 3 | 101 | F9 | `CycleQuality` | `cycle_quality()`: Performance → Balanced → Quality → Performance |
| 4 | 109 | F10 | `ToggleSplit` | Toggles `split_screen` |
| 5 | 103 | F11 | `ToggleCap30` | `toggle_cap_30fps()` (toggles cap, resets frame history, prints) |
| 6 | 12 | Q (physical) | `Quit` | Requires Ctrl modifier; exits event loop |

Notes:

- Keycodes are Hardware/ANSI virtual keycodes (`kVK_F6` etc. and `kVK_ANSI_Q
  = 12`); they are not characters. F-key codes are stable across standard
  keyboards; Ctrl+Q uses keycode 12 (physical Q position).
- `ToggleNeural` is named as a toggle but calls `cycle_engine`, matching F8.
- Global hotkeys are **F6–F11** plus Ctrl+Q. The key `C` is handled only by
  local `winit` keyboard events when FlowScale is focused; it is not in the
  global keycode table.

### 5.2 Edge-trigger state (`edge_press`, `edge_release`)

```rust
fn edge_press(idx: usize) {
    if let Ok(mut held) = hotkey_held().lock() {
        if held[idx] { return; }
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
```

- `HOTKEY_HELD[idx]` converts repeated keyDown events / polling samples while
  the key is held into a single queued press.
- If locking `HOTKEY_HELD` fails (poisoned), `if let Ok` falls through and the
  press is still enqueued if the queue lock succeeds; release is dropped.
- The queue is a `Vec<GlobalHotkey>` drained in FIFO order by
  `drain_global_hotkeys`.

### 5.3 `drain_global_hotkeys() -> Vec<GlobalHotkey>`

```rust
#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    fn CGEventSourceKeyState(state_id: i32, key: u16) -> bool;
    fn CGEventSourceFlagsState(state_id: i32) -> u64;
}

pub fn drain_global_hotkeys() -> Vec<GlobalHotkey>
```

Called by `main` on every `RedrawRequested` of the driver window. It performs a
poll of all seven keys, independent of the event tap:

1. For each `idx` / `code`:
   - `key_down = CGEventSourceKeyState(0, code) || CGEventSourceKeyState(1, code)`.
     State IDs `0` and `1` correspond to the combined session state and HID
     system state, so both event sources are consulted.
   - For the last entry (`idx == 6`, Ctrl+Q):
     ```rust
     let flags = CGEventSourceFlagsState(0) | CGEventSourceFlagsState(1);
     key_down && (flags & 0x00040000) != 0
     ```
     `0x00040000` is `kCGEventFlagMaskControl`. Plain Q without Ctrl does not
     trigger.
   - If down → `edge_press(idx)`; else → `edge_release(idx)`.
2. Lock the queue (`.lock().unwrap()`), `std::mem::take(&mut *q)` to drain all
   accumulated presses into the returned `Vec`, leaving the queue empty.

Because both the polling path and the event-tap callback call the same
`edge_press`/`edge_release`, a press observed by both while held is normally
deduplicated by `HOTKEY_HELD`.

### 5.4 CGEventTap callback and startup

```rust
#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    fn CGEventTapCreate(
        tap: u32, place: u32, options: u32,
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
        allocator: *const c_void, port: *mut c_void, order: isize,
    ) -> *mut c_void;
    fn CFRunLoopGetMain() -> *mut c_void;
    fn CFRunLoopAddSource(rl: *mut c_void, source: *mut c_void, mode: *const c_void);
    static kCFRunLoopCommonModes: *const c_void;
}
```

Callback (`event_tap_callback`):

1. Only processes event types `10` (`kCGEventKeyDown`) and `11`
   (`kCGEventKeyUp`), and only non-null events.
2. Reads keycode via `CGEventGetIntegerValueField(event, 9)`
   (`kCGKeyboardEventKeycode = 9`).
3. Looks up the keycode in `HOTKEY_CODES`; unknown keys immediately return the
   event unchanged.
4. KeyUp → `edge_release(idx)` and return.
5. KeyDown for the last entry (Ctrl+Q): reads `CGEventGetFlags(event)`; if
   `(flags & 0x00040000) == 0`, ignores it (returns event without pressing).
6. Otherwise → `edge_press(idx)`.
7. Returns the original event pointer unchanged. The tap is **listen-only**, so
   it observes but does not swallow or modify system events.

`start_global_hotkeys()`:

```rust
let tap = CGEventTapCreate(
    0,      // kCGHIDEventTap
    0,      // kCGHeadInsertEventTap
    1,      // kCGEventTapOptionListenOnly
    (1 << 10) | (1 << 11), // KeyDown | KeyUp
    event_tap_callback,
    std::ptr::null_mut(),
);
```

- If `tap` is null, prints:
  `Warning: CGEventTapCreate returned null (grant Input Monitoring / Accessibility permission to terminal/app for F6-F11 and Ctrl+Q hotkeys).`
  and returns (polling in `drain_global_hotkeys` remains the only path).
- Creates a run-loop source with `CFMachPortCreateRunLoopSource(null, tap, 0)`.
- Gets the **main** run loop `CFRunLoopGetMain()`, adds the source with
  `kCFRunLoopCommonModes`, and calls `CGEventTapEnable(tap, true)`.
- Neither the tap nor the created source is stored or released afterward; the
  source is retained by the main run loop for the process lifetime. Despite
  the function comment calling it a “background” tap, it is scheduled on the
  main run loop and its callback executes on the main thread.

### 5.5 Local winit keyboard handling and key differences

`main.rs` also handles `WindowEvent::KeyboardInput { event, .. }` when
`event.state == ElementState::Pressed` for whichever FlowScale window has
focus:

| Key | Local handler |
|---|---|
| `Escape` | `event_loop.exit()` |
| `NamedKey::F6` | `toggle_capture_from_f6()` (200 ms debounce shared with global F6) |
| `NamedKey::F7` | `cycle_mode()` |
| `NamedKey::F8` | `cycle_engine()` |
| `NamedKey::F9` | `cycle_quality()` |
| `NamedKey::F10` | `split_screen = !split_screen` |
| `NamedKey::F11` | `toggle_cap_30fps()` (toggles, resets FrameGen history, prints) |
| `Key::Character("c")` case-insensitive | Toggles `cap_30fps` directly and calls `rebuild_pacer()`; does **not** reset FrameGen history and does **not** print the `30fps cap:` message |

Key behavior differences to keep in mind:

- **C vs F11**: `toggle_cap_30fps()` is the canonical helper used by the
  global hotkey/`F11` and resets frame history so the new cadence does not
  blend against stale frames. The local `C` character path only flips the
  boolean/rebuilds pacer. Global hotkeys only respond to F11 (keycode 103) and
  Ctrl+Q; `C` is local-to-FlowScale focus. Startup log text advertises `C: 30fps
  cap`, while the HUD hint advertises `F11: 30cap`.
- **F6 debounce**: global F6 and local F6 can both observe the same press when
  FlowScale is focused; `toggle_capture_from_f6` uses `last_f6` and ignores
  events within `F6_DEBOUNCE` (200 ms). Other keys have no such
  cross-path debounce, so F7–F11 can be acted on by both the local winit path
  and the queued global hotkey if FlowScale has focus.
- **Ctrl+Q**: local winit handling has no Ctrl+Q branch; it is handled by the
  global event tap and/or `drain_global_hotkeys` polling. Ctrl+Q is also the
  only global hotkey requiring a modifier flag.
- **Listen-only pass-through**: because the event tap does not suppress
  events, F-key presses still reach the focused application in addition to
  driving FlowScale.

### 5.6 Hotkey edge cases and limitations

- **Permission dependency**: `CGEventTapCreate` fails without Input
  Monitoring/Accessibility trust and prints a warning; global poll state read
  via `CGEventSource*` is also permission-sensitive. There is no retry or UI
  prompt if the tap fails at startup.
- **No tap timeout/disable recovery**: the callback does not inspect
  `kCGEventTapDisabledByTimeout`/`kCGEventTapDisabledByUserInput` event types
  and never calls `CGEventTapEnable` again after initial enable. Polling in
  `drain_global_hotkeys` provides an independent path if taps stop delivering.
- **Dual-path race**: event tap keyUp can clear `HOTKEY_HELD` before the next
  poll still observes the key as down, allowing a second edge press from one
  physical press; conversely when the key is held both paths share the flag
  and dedupe. F6 has its own time debounce; other actions do not.
- **Queue poisoning panics**: `drain_global_hotkeys` uses
  `hotkey_queue().lock().unwrap()`, unlike the poison-recovering panel mutex.
  If the queue mutex were poisoned by a panic while held, draining would panic
  on subsequent redraws.
- **Physical keycode 12**: Ctrl+Q is recognized by virtual keycode rather than
  character; non-ANSI layouts still match the physical key at ANSI-Q position,
  not necessarily a character `"q"`.
- **No separate background thread**: "global" refers to system-wide event
  visibility, not threading; callback, polling, and queue draining all run on
  the main thread. If the main thread stalls, presses collapse into the held
  edge state and are drained on the next redraw.

---

## 6. Idle / Countdown / Capture Visibility State

The overlay and panel visibility follow `FlowScaleApp`'s state machine:

```text
                    start_capture()
 Idle ─────────────────────────────────────────────► Active capture
  panel visible, overlay hidden, HUD hidden             panel hidden, overlay visible,
  driver = panel                                        HUD visible, driver = overlay
   ▲   │                                                 │  ▲
   │   │ Scale button / F6(countdown)                     │  │ target frontmost:
   │   ▼                                                 │  │  orderFrontRegardless +
   │ Countdown (5..1 s)                                  │  │  bounds snap/fullscreen pin
   │  panel visible, button "Capturing in N..."          │  │
   │  F6 again cancels or captures immediately           │  │ other app frontmost:
   │   │ countdown expiry → start_capture_frontmost()     │  │  orderOut (hide overlay)
   │   └─────────────────────────────────────────────────►│  │ FlowScale frontmost:
   │                                                      │  │  leave visibility unchanged
   └──────────────────── stop_capture() / F6 / Stop ──────┘
                        hides overlay + HUD; shows/foregrounds panel
```

Transitions and calls in `main.rs`:

- **Start capture** (`start_capture`):
  1. `panel.set_visible(false)`; overlay is positioned with
     `set_outer_position` + `snap_to_sc_rect` using `overlay_bounds()`.
  2. `presenter.set_fullscreen_scale(...)` and `presenter.resize(...)`.
  3. `overlay.set_visible(true)`.
  4. `sync_control_panel(&panel, false, ..., is_capturing=true)` updates the
     hidden Stop title.
  5. `set_hud_visible(&overlay, true)`.
  6. `sync_overlay_with_target(...)` orders overlay front if target is
     frontmost.
- **Capturing loop** (every ~50 ms `last_bounds_sync`):
  - `sync_overlay_with_target` handles frontmost visibility and fullscreen
    pinning.
  - If `overlay_bounds()` converted to backing pixels changed since
    `last_overlay_pixels`, calls `capture.update_size(...)`,
    `presenter.resize(...)`, and `framegen.resize(...)` (+ `reset_history()` on
    success).
- **Stop capture**:
  - Drops `capture`/`framegen`, sets HUD hidden and overlay invisible,
    `panel.set_visible(true)`, then `show_window_front(&panel)`.
- **Panel action vs global F6**:
  - Panel `ToggleCapture` always starts a 5-second countdown when idle (it
    does not capture the frontmost app immediately).
  - F6 (`toggle_capture_from_f6`) checks `frontmost_pid()`: when another app is
    frontmost it captures immediately; when FlowScale is frontmost it starts
    the countdown. A second F6 during countdown either captures the frontmost
    app immediately (if another app is frontmost) or cancels the countdown (if
    FlowScale is frontmost).

---

## 7. Threading, Ownership, and Platform Notes

- **Main-thread confinement**: AppKit window/view/control calls, NSScreen /
  NSScreen.screens, NSWorkspace, CGWindowList queries, `CGEventTap` run-loop
  callback, and `CGEventSource` polling are all invoked from the winit main
  thread. `sync_control_panel` runs inside `RedrawRequested`; `drain_global_hotkeys`
  runs at the top of the same handler; HUD updates happen after frame
  presentation. No UI helper spawns a thread.
- **Run-loop integration**: `start_global_hotkeys` installs the event-tap
  source on `CFRunLoopGetMain()` in `kCFRunLoopCommonModes`; winit drives that
  same main run loop / event loop (`ControlFlow::Poll`, redraw requested in
  `about_to_wait`). The event tap therefore cannot call back on a different
  thread.
- **Static state synchronization**: `PANEL_STATE` and the hotkey queue/held
  arrays use `OnceLock` + `Mutex`; panel poison is recovered, hotkey lock
  failures are mostly ignored except the final queue drain.
- **Raw pointer handling**: every window helper resolves the AppKit `NSView*`
  from `raw_window_handle::HasWindowHandle` and then asks it for its
  `NSWindow*`. Null checks guard each message chain; non-AppKit targets return
  early. Strings passed to AppKit are converted to `NSString::from_str` locals.
  AppKit objects created via `alloc`/`init` are retained by their superview
  (`addSubview:`); raw pointers are kept as `usize` in `PanelHandles` for the
  process lifetime.
- **No CGEventTap retain/release bookkeeping**: the tap source is added to the
  main run loop and intentionally left installed for the process lifetime;
  there is no shutdown/removal path.
- **No unit tests in `src/overlay/`**: behavior depends on live AppKit,
  WindowServer, display configuration, and TCC permissions. Automated tests
  cover other modules (settings/telemetry, pacer, classic/neural/MetalFX,
  shader include layouts); overlay code is exercised by running the app.

---

## 8. Known Limitations Summary

1. **Multi-monitor Y-flip** uses only `NSScreen.screens[0]` height as the flip
   reference; secondary displays with independent origins/heights are not
   individually transformed. The fullscreen exact-fit path is primary-display
   only.
2. **Primary screen identity** assumes `NSScreen.screens[0]` is always the
   primary display with origin `(0,0)`; both `snap_to_sc_rect` and
   `primary_screen_bounds` rely on this and avoid `mainScreen`/`visibleFrame`.
3. **Screen frame vs visible frame**: overlays use `NSScreen.frame` including
   menu-bar/notch area; there is no clamping to `visibleFrame` or avoidance of
   the notch.
4. **Overlay hide on focus** is polled every 50 ms, so Cmd+Tab/hide transitions
   can lag by up to one interval; if `frontmost_pid` returns 0 the overlay
   hides; if FlowScale itself is frontmost the overlay state is left unchanged.
5. **HUD layout is fixed**: 780×44 pt at `(12, h-54 max 4)`, no autoresizing
   or truncation logic; narrow windowed overlays can clip/overflow width, and
   the label is only created on the first `update_hud_text` (until then
   `set_hud_visible(true)` is a no-op). It updates at 0.5 s HUD intervals.
6. **Panel layout is fixed** 420×340 with no Auto Layout/autoresizing; all
   control state is polled per redraw with one action returned per call.
7. **Fallback label**: the Control Panel only retitles the VT item to `VT*`
   when any fallback is active; the NEURAL item keeps its normal title even
   when the HUD shows `NEURAL*`.
8. **Global hotkey path** is listen-only and permission-gated, has no
   re-enable handling for disabled taps, relies on physical keycodes, and can
   double-handle F7–F11 when FlowScale itself has focus (only F6 is debounced).
   `C` is local-only and omits frame-history reset; F11 is the global canonical
   30 fps toggle.
9. **Coordinate and bounds freshness**: `SCWindow::frame()` is stale-prone, so
   `live_window_bounds` queries `CGWindowListCopyWindowInfo` live and is
   preferred by `ScreenCapture::target_bounds`; it returns `None` on any
   lookup/parse/zero-size failure, causing capture to fall back to the cached
   SCWindow frame.
