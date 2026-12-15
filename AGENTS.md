# Project: FlowScale-macOS (Rust + objc2-metal + ScreenCaptureKit)

## Strict Context-Saving Rules (24K Token Limit)
1. **DO NOT** run `find`, `glob`, or scan directories! Read **ONLY** the explicit file paths listed in the prompt.
2. Folder `reference_cpp/` is **strictly READ-ONLY** — never modify, create, or delete any files inside it.
3. Work on **strictly one file or small batch per session**. Always run `cargo check` or `cargo test` after edits.

## Tech Stack
- **Graphics & Compute:** ONLY `objc2-metal`, `objc2-quartz-core` (`CAMetalLayer`), `objc2-foundation`.
- **Screen Capture:** ONLY `objc2-screen-capture-kit` (`SCStream`, `SCContentFilter`), `objc2-core-media`, `objc2-core-video`, `objc2-io-surface`.
- **Windowing:** `winit` + `raw-window-handle`.
- **FORBIDDEN:** Legacy crates `metal`, `cocoa`, `core-foundation`, `screencapturekit`.

## `objc2` & Buffer Rules
1. Use `objc2::rc::Retained` and `objc2::runtime::ProtocolObject` (e.g., `Retained<ProtocolObject<dyn MTLDevice>>`).
2. If `cargo check` reports a missing method signature in `objc2-*`, search via `grep` strictly inside `~/.cargo/registry/src/`.
3. Constant buffer `FgCb` (`#[repr(C)]`, 48 bytes) is defined in `src/shaders/mod.rs` — reuse it everywhere.

## Project Map
- `src/shaders/` — MSL compute & presentation shaders (`types.metal`, `rgba_to_y.metal`, `downsample2x.metal`, `flow_coarse.metal`, `flow_refine.metal`, `warp_blend.metal`, `present.metal`, `mod.rs`)
- `src/settings.rs` — User settings (`FgMode`, `FgQuality`, `PresentMode`, JSON persistence)
- `src/pacer.rs` — Source/display frame pacing state machine & optical-flow reference math + unit tests
- `src/framegen.rs` — Metal compute pipeline (`YChain`, coarse-to-fine optical flow, occlusion-aware warp & blend)
- `src/presenter.rs` — `CAMetalLayer` binding & aspect-preserving bilinear presentation
- `src/capture.rs` — `ScreenCaptureKit` window enumeration & zero-copy `IOSurface` -> `MTLTexture` capture
- `src/main.rs` — `winit` event loop, live telemetry & hotkeys

## Roadmap
- [x] **Stage 1:** All 5 MSL optical-flow shaders + `FgCb` + GPU compilation test (`cargo test`).
- [x] **Stage 2:** `src/settings.rs` & `src/pacer.rs` + math unit tests.
- [x] **Stage 3:** Metal compute pipeline in `src/framegen.rs`.
- [x] **Stage 4:** `winit` + `CAMetalLayer` presentation in `src/presenter.rs`.
- [x] **Stage 5:** `ScreenCaptureKit` zero-copy capture in `src/capture.rs` & live pipeline in `src/main.rs`.
- [ ] **Stage 6:** Full English localization of comments/logs + `README.md`.
- [ ] **Stage 7:** Native Borderless Topmost Overlay mode (`F`), Retina 2x scaling, and Split-Screen comparison (`V`).
