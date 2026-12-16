# AGENTS.md — FlowScale-macOS (Rust + Apple Metal)

## Project Overview
Native macOS port of FlowScale written in Rust, using **Apple Metal** compute shaders and **ScreenCaptureKit** (`IOSurface` zero-copy textures).
- **Upstream reference:** C++ / Direct3D 11 Windows version (preserved in branch `windows-cpp`; local clone in `/reference_neural` is gitignored).
- **Target hardware:** Apple Silicon (tested on MacBook Air M1, 60Hz display, passive cooling — keep GPU/CPU thermal footprint low).

## Repository Layout
```text
src/
├── main.rs                 winit 0.30 event loop + Idle/Countdown/Active overlay state machine
├── app/                    settings.rs, telemetry.rs, mod.rs
├── capture/                stream.rs (ScreenCaptureKit zero-copy), window_picker.rs, mod.rs
├── render/                 presenter.rs (CAMetalLayer), metalfx.rs (MTLFXSpatialScaler), mod.rs
├── framegen/               mod.rs (FrameGen), classic.rs (ClassicFlowGen), pacer.rs (PacerMath)
├── neural/                 FlowMaskLite FP16 inference (neural.rs, gpu.rs, weights.rs)
├── overlay/                panel.rs, window.rs, hotkeys.rs
└── shaders/
    ├── mod.rs              include_str! sources, FgCb, compile helpers
    ├── types.metal
    ├── present/            present.metal, lanczos3.metal
    ├── classic/            rgba_to_y, downsample2x, flow_coarse, flow_refine, warp_blend (.metal)
    └── neural/             neural_flow.metal, neural_warp.metal
docs/                       ARCHITECTURE.md, README_CPP.md (original C++ Windows port reference)
tests/                      smoke.rs (Cargo integration smoke tests)
tools/                      build_app.sh (FlowScale.app packaging), README.md
models/                     neural_hlsl_weights.bin (pre-trained FSNW v3 weights, tracked in Git)
```
- `src/main.rs` — `winit 0.30` event loop and Idle -> Countdown -> Active overlay state machine:
  - Startup (`resumed`) opens a compact `420x340` decorated `"FlowScale"` Control Panel window in idle state (`capture = None`, `framegen = None`); no CLI arguments are required (an optional CLI filter is still honored by fallback window selection).
  - `F6` while another app is frontmost starts capture immediately (`0s`) for `frontmost_pid()` via `window_picker::find_window_by_pid`. The Control Panel button (or `F6` while FlowScale itself is focused) starts a 5-second countdown (`countdown_deadline`) with live button text `Capturing in 5... 4... 3... 2... 1...`; on expiry it captures the frontmost window (falling back to `select_target_window`).
  - Starting capture initializes `ScreenCapture` + `FrameGen` at the target's physical pixel dimensions, switches to borderless click-through overlay (`set_native_overlay(win, true)`), and snaps to primary screen (`fullscreen_scale`) or target bounds.
  - `F6` while capturing (or Stop button) drops `capture` / `framegen`, restores the `420x340` `"FlowScale"` Control Panel window, and re-enables the panel.
  - While capturing, checks `frontmost_pid()` every 50ms: hides the overlay (`orderOut`) when another app is focused, shows it (`orderFrontRegardless`) and syncs bounds when the target is frontmost.
  - Hotkeys: `F6` scale/stop, `F7` cycle mode, `F8` toggle engine, `F9` cycle quality, `F10` split-screen, `C` 30fps cap, `Ctrl+Q` quit.
- `src/app/` — `settings.rs` (`Settings`, `FgMode`, `FgQuality`, `PresentMode`, `UpscaleMode`), `telemetry.rs` (`Telemetry` frame counters, 0.5s `tick_hud` formatter with GPU time, `[NEURAL]`/`[CLASSIC]` and `[MFX]` tags).
- `src/capture/` — `stream.rs`: `ScreenCaptureKit` (`SCStream`) zero-copy capture (`CMSampleBuffer` -> `IOSurface` -> `MTLTexture` `BGRA8Unorm`), window enumeration (`WindowInfo`). `window_picker.rs`: lists shareable windows, prints the `=== Available Windows ===` table, skips system/self windows smaller than `300x200`, matches optional CLI filter against `app_name`, `title`, or `window_id`.
- `src/render/` — `presenter.rs`: `CAMetalLayer` presentation pipeline, aspect-fit viewport, split-screen, Lanczos-3 fallback. `metalfx.rs`: `MTLFXSpatialScaler` descriptor/factory/cache and encode wrapper; primary spatial upscaler when scaling is needed (perceptual mode, private output texture), auto-falls back to Lanczos-3 if unsupported or magnification exceeds 2x.
- `src/framegen/` — `mod.rs`: `FrameGen` owns engine selection (`NeuralFlowGen` vs. `ClassicFlowGen`), `use_neural`, `generate` / `generate_pair`. `classic.rs`: `ClassicFlowGen` 5-pass Metal optical-flow pipeline. `pacer.rs`: `PacerMath` emitting `Real`, `Generated(t)`, `Current`, or `Skip`.
- `src/neural/` — Native Metal FP16 (`half4`) inference engine (`NeuralFlowGen`) for the 5-scale `FlowMaskLite` network, loading binary weights (`FSNW v3`) from `models/neural_hlsl_weights.bin`.
- `src/overlay/` — Native AppKit/CoreGraphics integration:
  - `panel.rs`: native AppKit Control Panel attached to the main window's `NSView` while idle — `NSPopUpButton`s for Frame Generation (`Off`, `x2`, `x3`, `x4`), Engine (`NEURAL (FlowMaskLite)`, `CLASSIC (Optical Flow)`), Quality (`Performance`, `Balanced`, `Quality`), Scaling (`Fullscreen + MetalFX`, `Windowed (No Upscale)`), plus a prominent action button (`Scale (5s) [F6]` -> `Capturing in N...` -> `Stop [F6]`). `sync_control_panel` polls `indexOfSelectedItem` / button `state()` each frame without ObjC target/action subclasses and returns `Option<PanelAction>`.
  - `window.rs`: `set_native_overlay`: `NSStatusWindowLevel` (25) + `setIgnoresMouseEvents(true)`; `hide_from_dock`; `primary_screen_bounds`; `snap_to_sc_rect`; `sync_overlay_with_target` (Cmd+Tab auto-hide, ignoring FlowScale's own PID); `update_hud_text` / `set_hud_visible` (tagged `NSTextField` telemetry HUD, separate from panel subviews); `show_window_front`; `frontmost_pid`.
  - `hotkeys.rs`: `start_global_hotkeys` & `drain_global_hotkeys` — listen-only `CGEventTap` for `F6`-`F10` and `Ctrl+Q` globally.
- `src/shaders/` — Metal Shading Language sources grouped by domain: `present/` (`present.metal`, `lanczos3.metal`), `classic/` (`rgba_to_y`, `downsample2x`, `flow_coarse`, `flow_refine`, `warp_blend`), `neural/` (`neural_flow.metal`, `neural_warp.metal`), plus shared `types.metal`.
- `docs/` — `ARCHITECTURE.md` (domain/pipeline overview) and `README_CPP.md` (original C++ / Direct3D 11 Windows reference).
- `tests/` — `smoke.rs` Cargo integration tests (shader include paths, grouped shader files, domain layout).
- `tools/` — `build_app.sh` packaging script (creates `dist/FlowScale.app`) and command cheatsheet.

## Build & Verification Commands
- Run all unit & GPU Metal shader/neural tests: `cargo test`
- Check compilation fast: `cargo check`
- Run release with the Control Panel (no CLI arguments required; press `F6` or click `Scale (5s) [F6]`): `cargo run --release`
- Optional CLI filter fallback for window selection: `cargo run --release -- java`
- Package a standalone `.app` bundle: `./tools/build_app.sh`

## Critical macOS & Metal Rules (Do Not Break)
1. **Language:** All code, comments, logs, HUD text, and documentation must be in English.
2. **Zero-Copy & Retina Sharpness:** Always capture at `window.scale_factor()` (`pixel_w, pixel_h`) so Retina sharpness is preserved, while `NeuralFlowGen` runs internally on a compact `480x270` (`flow_scale = 0.75`) FP16 grid (rounded up to multiples of 16) to balance motion accuracy and M1 thermal budget.
3. **Metal Texture Aliasing & Threadgroup Memory:**
   - Never bind the same `MTLTexture` as both `access::read`/`sample` and `access::write` in a single compute dispatch.
   - Always pass valid dummy textures (`&self.prior`, `&self.flow_out`, `&self.mask_out`) instead of `None` to active shader texture slots in `neural_flow.metal`.
   - Declare `threadgroup` arrays at the top scope of `kernel` functions, never inside `if` branches.
   - Do NOT call `cmd.waitUntilCompleted()` after `NeuralFlowGen::generate`; `Presenter` submits to the same `MTLCommandQueue`, so GPU ordering is guaranteed and `out_tex` / `out_tex_b` are double-buffered (the CPU must never block on the GPU).
4. **Coordinate Systems:** `ScreenCaptureKit` and `CGWindowListCopyWindowInfo` use top-left origin (`Y` down); AppKit `NSWindow::setFrame` uses bottom-left origin (`Y` up). Always convert via `snap_to_sc_rect` with `display: false`.
5. **Context Discipline for Local Agents:** Never scan `/reference_neural` or `target/`. Read only the specific source files required for the task.
