# 01 — Application Lifecycle, Settings & Telemetry

This document covers the top-level process entry point, the `winit` 0.30 event
loop, the `FlowScaleApp` state machine, runtime settings, resize
synchronization, and the HUD telemetry subsystem of FlowScale-macOS.

Source files:

- `src/main.rs`
- `src/app/mod.rs`
- `src/app/settings.rs`
- `src/app/telemetry.rs`

---

## 1. Purpose & Responsibilities

| Component | File | Responsibility |
|---|---|---|
| `main()` | `src/main.rs` | Parse optional CLI filter, create the `EventLoop` with `ControlFlow::Poll`, run `FlowScaleApp`. |
| `FlowScaleApp` | `src/main.rs` | Application state machine (`Idle` → `Countdown` → `Active`), window ownership, Metal device/queue ownership, per-tick render/capture/pacing orchestration, hotkey dispatch, dynamic resize handling. |
| `Settings` | `src/app/settings.rs` | Persistent configuration (mode, quality, engine, upscaling, target metadata) with JSON serialization helpers. |
| `Telemetry` | `src/app/telemetry.rs` | Frame counters and 0.5 s HUD formatter (source FPS, output FPS, generated FPS, smoothed GPU time). |

The binary is a **single-threaded winit loop** on the main thread. GPU work is
submitted to a shared `MTLCommandQueue`; ScreenCaptureKit delivers frames from
its own internal sample-handler queue into a `Mutex`-protected ring buffer. No
GPU command buffer is ever waited on in the present path.

---

## 2. Process Startup

```rust
fn main() {
    let filter_arg = std::env::args().nth(1);
    let settings = Settings::default();
    let event_loop = EventLoop::new().expect("Failed to create EventLoop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = FlowScaleApp::new(settings, filter_arg);
    event_loop.run_app(&mut app).expect("EventLoop error");
}
```

- **Optional CLI argument:** `std::env::args().nth(1)` is preserved as
  `filter_arg`. It is only consumed as a fallback by
  `window_picker::select_target_window` when frontmost-window lookup fails.
- **No CLI arguments are required.** Normal operation starts with a 5-second
  countdown or immediate F6 capture of the frontmost application.
- **`ControlFlow::Poll`:** The event loop never sleeps on a native wait; the
  redraw cadence is self-driven via `about_to_wait` → `request_redraw()`, which
  produces a continuous stream of `RedrawRequested` events. Actual presentation
  cadence is gated by `CAMetalLayer::nextDrawable()` (display sync enabled).
- `FlowScaleApp::new` builds the pacer from `Settings`:
  - `clamp_max = if settings.predictive { 1.06 } else { 1.0 }`
  - `factor = settings.fg_mode.factor()`

---

## 3. `FlowScaleApp` State & Fields

```rust
struct FlowScaleApp {
    settings: Settings,
    filter_arg: Option<String>,
    panel_window: Option<Arc<Window>>,
    overlay_window: Option<Arc<Window>>,
    device: Option<Retained<ProtocolObject<dyn MTLDevice>>>,
    queue: Option<Retained<ProtocolObject<dyn MTLCommandQueue>>>,
    presenter: Option<Presenter>,
    capture: Option<ScreenCapture>,
    framegen: Option<FrameGen>,
    engine: EngineKind,
    pacer: PacerMath,
    start_time: Instant,
    stats: Telemetry,
    split_screen: bool,
    cap_30fps: bool,
    target_window_id: u32,
    target_pid: i32,
    last_capture_time: f64,
    last_bounds_sync: Instant,
    last_overlay_pixels: (u32, u32),
    countdown_deadline: Option<Instant>,
    last_f6: Option<Instant>,
}
```

| Field | Role |
|---|---|
| `panel_window` | Decorated `420x340` Control Panel window (idle state). |
| `overlay_window` | Borderless, transparent, click-through capture overlay (active state). |
| `device` / `queue` | Metal device and shared command queue, created once in `resumed()`. |
| `presenter` | `Presenter` attached to the overlay's `NSView`; exists for the whole process lifetime. |
| `capture` | `Some(ScreenCapture)` only while capturing. Dropping it stops `SCStream`. |
| `framegen` | `Some(FrameGen)` only while capturing. Dropping it releases all engine GPU textures. |
| `engine` | User-selected `EngineKind` (`VT`, `Classic`, `Neural`). Mirrored into `FrameGen::engine` when active. |
| `pacer` | `PacerMath` scheduler; rebuilt when mode or predictive flag changes. |
| `start_time` | Time origin for pacer clock (`now = start_time.elapsed().as_secs_f64()`). Reset on capture start. |
| `stats` | HUD `Telemetry`; reset on every capture start. |
| `split_screen` | F10 toggle; emits `split_x = 0.5` to the presenter. |
| `cap_30fps` | F11 / `C` toggle; drops source frames arriving faster than 25 ms apart. |
| `target_window_id` / `target_pid` | Active capture target identifiers. |
| `last_capture_time` | `SCStream` timestamp of the last accepted real frame (for 30 fps cap). |
| `last_bounds_sync` | Throttles the 50 ms overlay bounds/focus/resize poll. |
| `last_overlay_pixels` | Last `(pixel_w, pixel_h)` for which capture, presenter and framegen were sized. Drives dynamic resizing. |
| `countdown_deadline` | `Some` while the 5-second countdown is active. |
| `last_f6` | Debounce timestamp for F6 (winit key event + global event tap can both report the same press). |

### State Machine

```text
                 resumed()
                    │
                    ▼
        ┌──────────────────────┐
        │        Idle          │  panel_window visible (420x340)
        │  capture = None      │  overlay_window hidden
        │  framegen = None     │  Control Panel polled every redraw
        └──────────┬───────────┘
                   │  F6 while FlowScale is frontmost
                   │  OR Control Panel button click
                   ▼
        ┌──────────────────────┐
        │     Countdown        │  countdown_deadline = now + 5s
        │  capture = None      │  button label "Capturing in N..."
        └────┬────────────┬────┘
             │ deadline   │ F6 / button click
             ▼            ▼
      start_capture_   cancel countdown (F6 while focused)
      frontmost()      or immediate capture if another app is frontmost
             │
             ▼
        ┌──────────────────────┐
        │       Active         │  capture = Some, framegen = Some
        │  panel hidden        │  overlay visible + HUD
        │  overlay shown       │  F6/Stop -> stop_capture() -> Idle
        └──────────────────────┘
```

#### Countdown semantics

- `COUNTDOWN_SECS = 5`.
- `start_countdown()` sets `countdown_deadline = Instant::now() + 5s`.
- `countdown_secs()` returns the remaining whole seconds clamped to `[1, 5]`
  (`ceil`), or `1` once expired.
- On every `RedrawRequested`, when `Instant::now() >= deadline`, the countdown
  clears and `start_capture_frontmost()` runs. That resolves whatever app is
  frontmost at expiry (so the user can Cmd+Tab during the countdown), falling
  back to `window_picker::select_target_window(filter_arg)` on failure.
- `toggle_capture_from_f6()` while a countdown is active:
  - If another app is frontmost (`front_pid != 0 && front_pid != self_pid`):
    cancels the countdown and starts capture immediately for that PID.
  - Otherwise: cancels the countdown with no capture.

#### F6 debounce

`F6_DEBOUNCE = 200 ms`. `toggle_capture_from_f6()` ignores an invocation that
arrives within 200 ms of `last_f6`. This prevents a single physical press from
firing twice (once through `winit` `KeyboardInput`, once through the global
`CGEventTap` / `drain_global_hotkeys` path).

---

## 4. `winit` 0.30 Event Loop

### 4.1 `resumed()`

On first resume (`panel_window.is_none()`):

1. **Control Panel window**: decorated, title `"FlowScale"`, inner size
   `LogicalSize(420, 340)` (`PANEL_WINDOW_WIDTH`, `PANEL_WINDOW_HEIGHT`).
2. **Overlay window**: title `"FlowScale Overlay"`, no decorations,
   transparent, not resizable, initially hidden.
3. **`configure_overlay_window(&overlay_window)`**: applies screen-saver level,
   non-opaque background, Space behavior, click-through, etc. (see
   `09_OVERLAY_PANEL_AND_HOTKEYS.md`).
4. **Metal setup**: `MTLCreateSystemDefaultDevice()` and
   `device.newCommandQueue()`, panicking only if no Metal device/queue exists.
5. **`Presenter::new(&overlay_window, &device, queue.clone())`** and
   `presenter.set_quality(settings.fg_quality)`.
6. **`log_vt_support()`**: logs once whether Apple VideoToolbox low-latency
   frame interpolation is available on this macOS version.
7. **`start_global_hotkeys()`**: installs the listen-only `CGEventTap`.
8. Logs the ready banner and stores all retained handles.

### 4.2 `window_event()`

| Event | Handling |
|---|---|
| `CloseRequested` | Exits if the closed window is the Control Panel (or unknown). Closing the overlay is ignored. |
| `KeyboardInput` (Pressed only) |`Escape` exits; `F6` → `toggle_capture_from_f6()`; `F7` → `cycle_mode()`; `F8` → `cycle_engine()`; `F9` → `cycle_quality()`; `F10` → toggle `split_screen`; `F11` → `toggle_cap_30fps()`; `C`/`c` → toggle `cap_30fps` and `rebuild_pacer()`. |
| `Resized(size)` | Only for the overlay window: `presenter.resize(size.width, size.height, window_backing_scale(overlay))`. |
| `RedrawRequested` | Full frame tick — see below. |

> **Cadence note:** During capture the app avoids calling `request_inner_size`
> on the overlay. The only size request in the capture path is the initial
> `snap_to_sc_rect` in `start_capture`. `redraw`-driven sizing would emit
> `WindowEvent::Resized` every frame, re-running `Presenter::resize` and
> reallocating the `CAMetalLayer` drawable, collapsing the frame rate.
> `Presenter::present` also calls a change-gated `sync_layer_frame()` which
> only issues native frame updates when `NSView::bounds` actually moved.

### 4.3 `RedrawRequested` frame tick (ordered)

1. **Driver check** — only the driver window's redraw proceeds:
   `panel_window` while idle, `overlay_window` while capturing
   (`driver_window()`). Other windows' redraws are ignored.
2. **Drain global hotkeys** — `drain_global_hotkeys()` returns queued edge
   events; mapped to `toggle_capture_from_f6`, `cycle_mode`, `cycle_engine`,
   `cycle_quality`, split toggle, `toggle_cap_30fps`, or `exit()`. `Ctrl+Q`
   exits and returns immediately.
3. **Countdown expiry** — if `countdown_deadline` expired, clear and start
   capture for the frontmost app.
4. **Poll Control Panel** — while idle/countdown (`sync_control_panel` is
   passed `visible = capture.is_none()`, `is_capturing = capture.is_some()`,
   `countdown_secs()`); any returned `PanelAction` is handled by
   `handle_panel_action`.
5. **Idle early-out** — if `capture` or `framegen` is missing, request another
   redraw and return. The loop runs continuously so Control Panel polling and
   countdown progress keep updating.
6. **Focus / bounds / dynamic resize check** (every `FOCUS_CHECK_INTERVAL =
   50 ms`):
   - `bounds = overlay_bounds()`: primary screen when `fullscreen_scale`,
     otherwise `capture.target_bounds()` (live WindowServer bounds via
     `CGWindowListCopyWindowInfo`, with `SCWindow::frame()` fallback).
   - `scale = window_backing_scale(overlay)` (live `NSWindow::backingScaleFactor`).
   - `pixel_w = round(bounds.2 * scale)`, `pixel_h = round(bounds.3 * scale)`,
     each ≥ 1.
   - `sync_overlay_with_target(...)` handles Cmd+Tab auto-hide/show and
     bounds/fullscreen pinning.
   - **If `(pixel_w, pixel_h) != last_overlay_pixels`:**
     1. `last_overlay_pixels = (pixel_w, pixel_h)`
     2. `capture.update_size(pixel_w, pixel_h, 60)` → recomputes capped
        dimensions and asynchronously reconfigures `SCStream`; captures the
        post-cap `capture.capture_size()`.
     3. `presenter.resize(pixel_w, pixel_h, scale)`.
     4. `framegen.resize(cap_w, cap_h)` — on success `framegen.reset_history()`;
        on error logs `[FrameGen] resize to WxH failed: ...; keeping previous size`.
   - `last_bounds_sync = now`.
7. **Telemetry source sync** —
   `stats.sync_source_frames(capture.delivered_frames())` uses the monotonic
   `SCStream` delivered counter (not popped frames) so input FPS never
   under-reports when the ring buffers a frame.
8. **Pacer backlog response** —
   ```rust
   self.pacer.adjust_for_queue_depth(capture.queue_len());
   let backlogged = capture.queue_len() >= 2;
   if backlogged {
       if let Some(decision) = self.pacer.force_pending_generated() {
           // generate at decision.t, present, update HUD, request redraw, RETURN
       }
   }
   ```
   When ≥ 2 source frames are queued a newer frame has already arrived while
   `[A, B]` is still finishing; waiting for the interpolation clock would let
   `SCStream` overflow. The pending generated slot is flushed immediately
   (coalescing remaining slots) and **only one frame is presented per tick**.
9. **Conditional source pop** — only when `backlogged || !has_pending_generated()`:
   pop FIFO from the 3-frame ring until a frame is accepted. The 30 fps cap
   rejects frames whose `timestamp - last_capture_time < 0.025`. Accepted frame
   updates `last_capture_time`, calls `fg.on_new_real_frame(&frame.texture)`
   and `pacer.on_source_frame(frame.timestamp)`.
10. **Pacer tick** —
    `next_queued = capture.queue_len() > 0`;
    `decision = pacer.tick_with_next_available(now, next_queued)` where
    `now = start_time.elapsed().as_secs_f64()`.
    - `TickKind::Real` → present `fg.previous_frame()` (unscaled flag false).
    - `TickKind::Current` → present `fg.current_frame()`.
    - `TickKind::Generated` → time `fg.generate(decision.t)`, present as
      generated.
    - `TickKind::Skip` → sleep 1 ms **only if** the capture queue is empty
      (never sleep while frames are queued; drain immediately).
11. **HUD** — `stats.tick_hud(...)` returns a string at most every 0.5 s; written
    both to the window title and to the overlay's `NSTextField` HUD via
    `overlay::update_hud_text`.
12. **Schedule next tick** — `driver_window().request_redraw()`. (`about_to_wait`
    also requests a redraw for the driver window, keeping the loop
    `ControlFlow::Poll`-paced.)

### Single-frame-per-tick cadence guarantee

Every `RedrawRequested` path presents at most one frame:

- The backlog forced-generated branch returns immediately after presenting.
- Normal flow performs exactly one `TickDecision` → at most one
  `presenter.present`.
- `presenter.present` itself can return `false` if `nextDrawable()` is
  unavailable; stats are only recorded when it returns `true`.

The display refresh is the ultimate cadence source because `CAMetalLayer` has
`displaySyncEnabled(true)`; `nextDrawable()` blocks/throttles to VSync, which
is why the pacer treats delayed `tick()` calls specially
(`force`/late-tick handling, see `03_PACING_AND_SCHEDULER.md`).

---

## 5. Capture Start / Stop

### 5.1 `start_capture(&mut self, target_win, info: WindowInfo)`

1. Requires overlay window, panel window, device and queue.
2. Computes Retina pixel dimensions from `info.width/height * window_backing_scale(&overlay)`
   rounded, ≥ 1 (`pixel_w`, `pixel_h`).
3. `ScreenCapture::start(device, target_win, pixel_w, pixel_h, 60)` — the
   capture implementation caps the surface (`capture_dimensions`, 2200 px max
   wide, even rounding).
4. Sizes `FrameGen` from `capture.capture_size()` (the **capped** surface), not
   the uncapped Retina pixel dimensions, so framegen textures always match the
   textures `SCStream` delivers.
5. `FrameGen::new(device, queue, cap_w, cap_h, fg_quality, artifact_suppression)`.
6. `self.engine = framegen.set_engine(self.engine)` (restores the selected
   engine, applying VT/NEURAL availability checks).
7. Stores target identifiers in `self` and `self.settings`
   (`target_window_id`, `target_title`, `target_app_name`).
8. Resets countdown, `last_capture_time = 0.0`, rebuilds pacer, resets
   `start_time`, `stats = Telemetry::new()`.
9. Sets `last_bounds_sync` to 50 ms in the past so the first redraw immediately
   runs the focus/bounds check.
10. Computes overlay bounds via `overlay_bounds()` and presenter pixel
    dimensions `presenter_w = round(w * overlay_scale)`,
    `presenter_h = round(h * overlay_scale)`.
11. Hides panel, positions overlay (`set_outer_position` + `snap_to_sc_rect`),
    calls `presenter.set_fullscreen_scale(...)` and
    `presenter.resize(presenter_w, presenter_h, overlay_scale)`, records
    `last_overlay_pixels = (presenter_w, presenter_h)`.
12. Shows overlay, hides panel controls via `sync_control_panel(..., visible=false)`,
    shows HUD, calls `sync_overlay_with_target`, requests redraw, prints capture
    info line with logical and pixel sizes.

> **Only size request in the capture path.** The comment in `start_capture`
> stresses that this is the *only* `request_inner_size` in the capture path;
> post-start size changes use native `NSWindow::setFrame` / contentView updates
> via `snap_to_sc_rect`/`sync_overlay_with_target`, with `window_event(Resized)`
> guarded to only forward genuine events to `Presenter::resize`.

### 5.2 `stop_capture()`

- Clears countdown; returns if neither capture nor framegen exists.
- Sets `capture = None`, `framegen = None` (drops `SCStream` and all engine GPU
  resources), resets `last_capture_time` and `last_overlay_pixels = (0, 0)`.
- Hides HUD (`set_hud_visible(false)`) and overlay (`set_visible(false)`).
- Shows Control Panel, re-syncs controls with `visible=true`,
  `is_capturing=false`, calls `show_window_front(&panel)` and
  `panel.request_redraw()`.
- Prints `Capture stopped: GPU resources released, returned to Control Panel.`

### 5.3 Key handlers

| Shortcut | Method | Effect |
|---|---|---|
| F6 | `toggle_capture_from_f6` | Start/stop capture; immediate when another app is frontmost, else 5 s countdown. 200 ms debounce. |
| F7 | `cycle_mode` | `Off → X2 → X3 → X4 → Off`; rebuilds pacer. |
| F8 | `cycle_engine` | Delegates to `FrameGen::cycle_engine()` when active (`VT → CLASSIC → NEURAL → VT`), else `EngineKind::next()`. |
| F9 | `cycle_quality` | `Performance → Balanced → Quality → Performance`; propagates to `FrameGen::apply_settings` and `Presenter::set_quality`. |
| F10 | inline | Toggles `split_screen`. |
| F11 | `toggle_cap_30fps` | Toggles `cap_30fps`, resets framegen history, logs `30fps cap: 30cap/uncap`. |
| `C` | inline | Toggles `cap_30fps` and `rebuild_pacer()` (no history reset). |
| `Ctrl+Q` | global hotkey only | Exits the event loop. |
| `Escape` | winit only | Exits the event loop. |

### 5.4 `handle_panel_action()`

- `ToggleCapture`: stop if capturing; cancel countdown if counting down; else
  start countdown.
- `SetFgMode(mode)`: set `settings.fg_mode`, rebuild pacer.
- `SetEngine(engine)`: set engine via `framegen.set_engine` when active.
- `SetQuality(quality)`: set `settings.fg_quality`, apply to framegen and
  presenter.
- `SetFullscreenScale(fullscreen)`: set `settings.fullscreen_scale`; also sets
  `settings.upscale_mode = if fullscreen { Lanczos3 } else { Off }`; calls
  `presenter.set_fullscreen_scale(fullscreen)`.

> Note: the `UpscaleMode` stored in settings is used by `main` to compute the
> `use_lanczos` argument passed to `Presenter::present`, which currently ignores
> that argument (`let _ = use_lanczos;`) and chooses upscaling dynamically based
> on texture/viewport mismatch and quality. See `08_RENDER_AND_METALFX.md`.

---

## 6. Settings (`src/app/settings.rs`)

### Enums

#### `FgMode`

| Variant | `factor()` | `name()` |
|---|---|---|
| `Off` | 1 | `"Off"` |
| `X2` | 2 | `"x2"` |
| `X3` | 3 | `"x3"` |
| `X4` | 4 | `"x4"` |

#### `FgQuality`

| Variant | `name()` | `params()` → `(coarse_r, refine_r, grid_step, use_refine)` |
|---|---|---|
| `Performance` | `"Performance"` | `(6, 2, 8, false)` |
| `Balanced` | `"Balanced"` | `(8, 3, 8, true)` |
| `Quality` | `"Quality"` | `(10, 4, 8, true)` |

`use_refine` is part of the preset tuple; `ClassicFlowGen` always runs the
refine pass and ignores the flag (`let (coarse_r, refine_r, grid_step, _) =
quality.params()`). The `Quality` preset additionally triggers MetalFX Spatial
1:1 sharpening in `Presenter::present`.

#### `EngineKind` (alias `EngineMode`)

| Variant | `name()` | HUD badge | Notes |
|---|---|---|---|
| `Vt` | `"VT"` | `"VT"` / `"VT*"` when fallback to CLASSIC | Default selected engine. Alias `EngineKind::VideoToolbox = Self::Vt`. |
| `Classic` | `"CLASSIC"` | `"CLASSIC"` | 5-pass Metal optical flow. |
| `Neural` | `"NEURAL"` | `"NEURAL"` / `"NEURAL*"` when fallback to CLASSIC | FlowMaskLite FP16 network. |

- `badge(fallback_to_classic)` produces `VT*` / `NEURAL*` while the selected
  engine is unavailable and `CLASSIC` runs internally.
- `next()` order: `Vt → Classic → Neural → Vt` (F8 cycle).

#### `PresentMode`

`VSync` | `ImmediateTearing` — stored in `Settings`, currently informational
(presentation uses a display-synced `CAMetalLayer`).

#### `UpscaleMode`

`Off` | `Lanczos3` with `name()` → `"Off"` / `"Lanczos-3"`. Set by
`PanelAction::SetFullscreenScale` (`Lanczos3` when fullscreen scaling is on,
`Off` otherwise).

### `Settings` defaults

```rust
impl Default for Settings {
    fn default() -> Self {
        Self {
            fg_mode: FgMode::X2,
            fg_quality: FgQuality::Performance,
            present_mode: PresentMode::VSync,
            upscale_mode: UpscaleMode::Lanczos3,
            fullscreen_scale: false,
            predictive: true,
            artifact_suppression: 0.45,
            show_hud: true,
            fps_cap: 0,
            target_window_id: None,
            target_title: String::new(),
            target_app_name: String::new(),
        }
    }
}
```

- `fullscreen_scale: false` by default → overlay covers the exact target window
  bounds instead of the full primary screen.
- `predictive: true` → pacer `clamp_max = 1.06` (limited extrapolation allowed
  when no next frame is queued).
- `artifact_suppression: 0.45` → feeds the CLASSIC preset's `clamp_frac = 0.020
  + 0.060 * (1 - sup)` and `k_occ = 8.0 + 12.0 * sup`.
- JSON helpers: `Settings::to_json(&self) -> Result<String, serde_json::Error>`
  (pretty-printed) and `Settings::from_json(text: &str)`.

---

## 7. Telemetry (`src/app/telemetry.rs`)

### Fields

```rust
pub struct Telemetry {
    last_update: Instant,
    source_frames: u32,
    source_frames_total: u64,
    presented_real: u32,
    presented_gen: u32,
    gen_time_total: Duration,
    gen_time_samples: u32,
    smoothed_gen_ms: f32,
}
```

Constants: `HUD_INTERVAL_SECS = 0.5`, `GEN_MS_SMOOTHING = 0.3`.

### Methods

| Method | Behaviour |
|---|---|
| `new()` | Zeroes all counters; `last_update = Instant::now()`. |
| `sync_source_frames(total: u64)` | Accepts the monotonic `SCStream` delivered counter. If `total > source_frames_total`, adds the delta (`min(u32::MAX)`) to `source_frames` and advances `source_frames_total`. Out-of-order/equal totals are ignored. |
| `record_real()` | Increments `presented_real`. Called for `Real` and `Current` presentations. |
| `record_generated(gen_duration)` | Increments `presented_gen`, adds duration and one sample. Duration is the CPU wall time around `FrameGen::generate` in `main`. |
| `tick_hud(mode_name, engine, engine_fallback, quality_name, cap_30fps, split_screen, metalfx_active) -> Option<String>` | Returns a formatted HUD line at most once every 0.5 s; resets window counters each emit. |

### `tick_hud` computation

```text
cap_fps   = source_frames / elapsed
total_out = (presented_real + presented_gen) / elapsed
gen_fps   = presented_gen / elapsed
window_gen_ms = (gen_time_total_ms / gen_time_samples)   // or 0 when no samples

smoothed_gen_ms = if smoothed_gen_ms <= 0 { window_gen_ms }
                  else { smoothed_gen_ms * 0.7 + window_gen_ms * 0.3 }

engine_tag = engine.badge(engine_fallback)
cap_tag    = "30cap" | "uncap"
split_tag  = " | SPLIT" if split_screen else ""
mfx_tag    = " | MFX" if metalfx_active else ""
```

Output format (two lines):

```text
FlowScale [<mode> | <engine_tag> | <quality><mfx_tag>] | <cap_tag><split_tag>
FPS: <cap_fps:.1> -> <total_out:.1> (+<gen_fps:.1> gen) | GPU: <smoothed_gen_ms:.1>ms | F6: Overlay | F7: Mode | F8: Engine | F9: Qual | F10: Split | F11: 30cap
```

After formatting, `source_frames`, `presented_real`, `presented_gen`,
`gen_time_total`, `gen_time_samples` are zeroed and `last_update` is reset.

### HUD display path

`main` passes the returned string to:
1. `win.set_title(&hud_str)` on the overlay window.
2. `overlay::update_hud_text(win, &hud_str)` — updates or lazily creates the
   native `NSTextField` tagged `HUD1` (`0x48554431`) on the overlay's
   `contentView` (see `09_OVERLAY_PANEL_AND_HOTKEYS.md`).

`[MFX]` / `| MFX` appears only when `presenter.metalfx_active()` is true, i.e.
the most recent presented frame was upscaled (or 1:1 sharpened) by
`MTLFXSpatialScaler`.

---

## 8. Edge Cases & Known Limitations

- **No persistence I/O in main:** `Settings::to_json` / `from_json` exist but
  the event loop always starts from `Settings::default()`; there is no settings
  file read/write wired up.
- **`Presenter::present` failure drops the frame** silently (returns `false`);
  no telemetry increment happens and the pacer state was already consumed.
  This is intentional under VSync backpressure.
- **`Skip` sleeps 1 ms only when the capture queue is empty**; when frames are
  queued it returns immediately to keep draining capture backpressure.
- **Countdown button label**: shown only while the Control Panel is visible;
  at capture start the panel hides and the overlay takes over.
- **Engine state when idle**: `FlowScaleApp::engine` is updated through
  `cycle_engine()` (`EngineKind::next()`) and panel actions even when
  `framegen` is `None`; `engine_fallback()` reports `true` for `VT` when
  VideoToolbox is unsupported so the Control Panel can display the `VT*` badge
  before any capture exists.
- **F11 vs C**: `F11` routes through `toggle_cap_30fps()` which resets frame
  history; `C` toggles `cap_30fps` directly and rebuilds the pacer without
  resetting history.
- **Global hotkeys vs winit keyboard**: only F6 is debounced; F7–F11/C may be
  delivered by both paths when FlowScale is focused (a cycle toggle could
  advance twice if both fire in the same press). The global `drain` is consumed
  in `RedrawRequested`; winit keyboard arrives in `KeyboardInput` between
  redraws.
- **`gpu_time_ms`**: `FrameGen::gpu_time_ms` exists but is never populated;
  telemetry's "GPU" time is wall-clock CPU time around `generate()`, not actual
  GPU timestamps.
