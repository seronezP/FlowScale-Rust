# AGENTS.md — FlowScale-macOS (Rust + Apple Metal)

## Project Overview
Native macOS port of FlowScale written in Rust, using **Apple Metal** compute shaders and **ScreenCaptureKit** (`IOSurface` zero-copy textures).
- **Upstream reference:** C++ / Direct3D 11 Windows version (preserved in branch `windows-cpp`; local clone in `/reference_neural` is gitignored).
- **Target hardware:** Apple Silicon (tested on MacBook Air M1, 60Hz display, passive cooling — keep GPU/CPU thermal footprint low).

## Repository Layout
- `src/main.rs` — `winit 0.30` event loop, hotkey handling, 33ms overlay bounds sync, and HUD wiring through `Telemetry`.
- `src/window_picker.rs` — Target window selection: lists shareable windows (`ScreenCapture::list_windows`), prints the `=== Available Windows ===` diagnostic table, skips system/self windows (smaller than `300x200`), and matches the optional CLI filter against `app_name`, `title`, or `window_id`.
- `src/capture.rs` — `ScreenCaptureKit` (`SCStream`) zero-copy capture (`CMSampleBuffer` -> `IOSurface` -> `MTLTexture` `BGRA8Unorm`), window enumeration (`WindowInfo` with `window_id`, `owner_pid`, `app_name`, bounds).
- `src/framegen/` — Frame generation orchestrator and engines:
  - `mod.rs`: `FrameGen` — owns engine selection (`NeuralFlowGen` when available vs. classic optical flow), the `use_neural` toggle, `generate` / `generate_pair`, and delegates all Metal work to the selected engine.
  - `classic.rs`: `ClassicFlowGen` — the classic 5-pass Metal optical-flow pipeline (`rgba_to_y`, `downsample2x`, `flow_coarse`, `flow_refine`, `warp_blend`) with its own brightness pyramids, flow textures, samplers, PSOs, and quality/artifact-suppression tuning.
- `src/neural/` — Native Metal FP16 (`half4`) inference engine (`NeuralFlowGen`) for the 5-scale `FlowMaskLite` network, loading binary weights (`FSNW v3`) from `models/neural_hlsl_weights.bin`.
- `src/pacer.rs` — Frame pacing scheduler (`PacerMath`) emitting `Real`, `Generated(t)`, `Current`, or `Skip`.
- `src/presenter.rs` — `CAMetalLayer` presentation pipeline (`setOpaque(true)`, `setDisplaySyncEnabled(true)` for hardware VSync).
- `src/overlay/` — Native AppKit/CoreGraphics integration:
  - `set_native_overlay`: `NSStatusWindowLevel` (25) + `setIgnoresMouseEvents(true)`.
  - `hide_from_dock`: `NSApplicationActivationPolicyAccessory` (`1`).
  - `get_live_window_bounds` & `sync_overlay_with_target`: live `CGWindowListCopyWindowInfo` tracking + `orderOut` auto-hide when switching away from target PID.
  - `update_hud_text`: native transparent `NSTextField` telemetry HUD in top-left corner.
  - `start_global_hotkeys` & `drain_global_hotkeys`: listen-only `CGEventTap` for `Option + Key` (`F`, `Space`, `N`, `Q`, `V`, `Esc`).
- `src/settings.rs` — `Settings`, `FgMode` (`Off`, `X2`, `X3`, `X4`, `Neural`, `Classic`), `FgQuality` (`Performance`, `Balanced`, `Quality`).
- `src/telemetry.rs` — `Telemetry` frame counters (`record_capture`, `record_real`, `record_generated`) and the 0.5s HUD formatter (`tick_hud`) with smoothed GPU generation time and `[NEURAL]` / `[CLASSIC]` engine tag.
- `src/shaders/` — Metal Shading Language (`.metal`) kernels (`neural_flow.metal`, `neural_warp.metal`, `lanczos3.metal`, `present.metal`, etc.).
- `models/neural_hlsl_weights.bin` — Pre-trained `FSNW v3` weights (tracked in Git).

## Build & Verification Commands
- Run all unit & GPU Metal shader/neural tests: `cargo test`
- Check compilation fast: `cargo check`
- Run release overlay targeting a window (e.g., Minecraft): `cargo run --release -- java`
- Run in standard windowed mode: `cargo run --release -- java --windowed`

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
