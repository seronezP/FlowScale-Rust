# FlowScale-macOS Architecture

Native macOS port of FlowScale written in Rust, built on **Apple Metal** (compute
shaders + `CAMetalLayer`) and **ScreenCaptureKit** (`IOSurface` zero-copy frame
capture). This document describes the domain-driven module layout under `src/`
and the flow of a captured frame through the application.

## High-Level Pipeline

```text
ScreenCaptureKit (SCStream)
  └─ CMSampleBuffer -> IOSurfaceRef (zero-copy)
       └─ MTLTexture (BGRA8Unorm)                       src/capture/stream.rs
            │
            ├─ [VT] Apple VideoToolbox low-latency frame interpolation
            │       BGRA -> 420v (bgra_to_nv12) -> VTFrameProcessor
            │       -> 420v -> BGRA (nv12_to_bgra)      src/framegen/videotoolbox.rs
            ├─ [NEURAL] FlowMaskLite FP16 5-scale net   src/neural/
            │            (neural_flow.metal + neural_warp.metal)
            ├─ [CLASSIC] 5-pass optical flow            src/framegen/classic.rs
            │            (rgba_to_y -> downsample2x ->
            │             flow_coarse -> flow_refine -> warp_blend)
            │
            └─ PacerMath scheduler (Real / Generated / Current / Skip)
                                                        src/framegen/pacer.rs
                 │
                 ▼
            Presenter::present                          src/render/presenter.rs
              ├─ MetalFX Spatial upscale (primary)      src/render/metalfx.rs
              │    MTLFXSpatialScaler: capture -> vp
              └─ Lanczos-3 compute fallback             src/shaders/present/
                   (present/lanczos3.metal)
                 │
                 ▼
            present_vs / present_fs                     src/shaders/present/
              └─ CAMetalLayer drawable (overlay)
```

## Source Layout (`src/`)

```text
src/
├── main.rs                 winit 0.30 event loop + Idle/Countdown/Active state machine
├── app/
│   ├── mod.rs
│   ├── settings.rs         Settings, EngineKind (VT/CLASSIC/NEURAL), FgMode, FgQuality, PresentMode, UpscaleMode
│   └── telemetry.rs        Frame counters + 0.5s HUD formatter (`[VT]`/`[NEURAL]`/`[CLASSIC]`, `[MFX]`)
├── capture/
│   ├── mod.rs
│   ├── stream.rs           ScreenCaptureKit SCStream zero-copy capture (`ScreenCapture`, `WindowInfo`)
│   └── window_picker.rs    Target window enumeration and CLI-filter matching
├── render/
│   ├── mod.rs
│   ├── presenter.rs        CAMetalLayer presentation, aspect-fit viewport, Lanczos-3 fallback
│   └── metalfx.rs          MTLFXSpatialScaler descriptor/factory/state + encode wrapper
├── framegen/
│   ├── mod.rs              FrameGen orchestrator (VT/CLASSIC/NEURAL selection, fallbacks, generate)
│   ├── classic.rs          ClassicFlowGen 5-pass Metal optical flow
│   ├── videotoolbox.rs     VtFrameGen VideoToolbox low-latency interpolation (420v pools + Metal conversion)
│   └── pacer.rs            PacerMath frame pacing scheduler
├── neural/
│   ├── mod.rs
│   ├── neural.rs           NeuralFlowGen FP16 FlowMaskLite inference
│   ├── gpu.rs              Metal device/queue/pipeline helpers
│   └── weights.rs          FSNW v3 binary weights loader
├── overlay/
│   ├── mod.rs
│   ├── panel.rs            Native AppKit Control Panel (NSPopUpButton/NSButton polling)
│   ├── window.rs           NSWindow overlay helpers, HUD text, frontmost PID
│   └── hotkeys.rs          Global CGEventTap hotkeys (F6-F10, Ctrl+Q, C)
└── shaders/
    ├── mod.rs              Shader sources (`include_str!`), FgCb uniform, compile helpers
    ├── types.metal         Shared MSL definitions prepended at compile time
    ├── present/
    │   ├── present.metal   Present vertex/fragment shader (split-screen comparison)
    │   └── lanczos3.metal  Lanczos-3 fallback upscale compute kernel
    ├── classic/
    │   ├── rgba_to_y.metal
    │   ├── downsample2x.metal
    │   ├── flow_coarse.metal
    │   ├── flow_refine.metal
    │   └── warp_blend.metal
    ├── neural/
    │   ├── neural_flow.metal
    │   └── neural_warp.metal
    └── vt/
        ├── bgra_to_nv12.metal  BGRA8Unorm -> 420v (BT.709 video range NV12)
        └── nv12_to_bgra.metal  420v -> BGRA8Unorm for presentation
```

## Domains

### `app/`
Application configuration (`Settings`) and telemetry (`Telemetry`). `Telemetry`
tracks delivered source frames, presented real/generated frames, and smoothed
GPU generation time, then formats the HUD status line. The HUD includes `[MFX]`
when the most recent frame was upscaled by MetalFX Spatial.

### `capture/`
`stream.rs` owns the `SCStream` output delegate, converting delivered
`CMSampleBuffer`s into `IOSurface`-backed `BGRA8Unorm` `MTLTexture`s without CPU
copies. `window_picker.rs` enumerates shareable windows, filters out system/self
windows smaller than `300x200`, and selects the capture target (frontmost app
window, or the first match for an optional CLI filter).

### `render/`
`presenter.rs` manages the `CAMetalLayer`, keeps its frame in sync with the
hosting `NSView` bounds, computes the aspect-fitted viewport, and encodes the
final render pass. When the capture texture differs from the viewport size it
first tries MetalFX Spatial; under the `Quality` preset MetalFX Spatial also
runs at 1:1 to provide its sharpening pass (so split-screen F10 shows the
difference). If MetalFX is unsupported, the scaler cannot be created, or
magnification exceeds 2x per axis, it falls back to the Lanczos-3 compute
kernel. Split-screen preserves the left side as raw bilinear `orig_tex` and the
right side as the upscaled/generated result. Once per active geometry the
presenter logs `[MFX] active: in=(WxH) out=(WxH)`.

`metalfx.rs` encapsulates `MTLFXSpatialScaler` creation and encoding:
- `supports_metalfx()` caches the device support check.
- `create_metalfx_scaler()` configures `MTLFXSpatialScalerDescriptor`
  (input/output dimensions, matching pixel formats, `Perceptual` color
  processing) and allocates a private intermediate output texture with
  `ShaderRead | ShaderWrite | RenderTarget` usage.
- `MetalFxScaler::encode()` binds textures and content dimensions and calls
  `encodeToCommandBuffer` on the shared command queue (no `waitUntilCompleted`).
- The scaler is recreated only when `(in_w, in_h, out_w, out_h, color_format)`
  changes, and logs once:
  `[Presenter] MetalFX Spatial initialized (WxH -> WxH)`.

### `framegen/`
`FrameGen` owns the selected engine (`EngineKind`: `VT` -> `CLASSIC` ->
`NEURAL` on F8) and generates interpolated frames. `VT` is always the default
selection and F8 always cycles all three modes. If
`VTLowLatencyFrameInterpolationConfiguration::isSupported()` is false (older
macOS) or the VT processor cannot be created, `FrameGen` logs the reason and
falls back internally to `CLASSIC` while keeping `VT` selected in the UI with
the `VT*` HUD/Control Panel badge. Runtime interpolation failures switch the
backend to `CLASSIC` the same way without losing the selected mode.
`videotoolbox.rs` (`VtFrameGen`) runs the low-latency
`VTFrameProcessor` session on pooled IOSurface-backed 420v `CVPixelBuffer`s,
converting BGRA <-> 420v on the GPU with `CVMetalTextureCache` zero-copy plane
mappings and passing the snapped interpolation phase (`numberOfInterpolatedFrames
= 3`, 1/8 grid) to `processWithParameters:error:`. `pacer.rs` emits `Real`,
`Generated(t)`, `Current`, or `Skip` pacing decisions to keep output cadence
steady under capture jitter.

### `neural/`
Native Metal FP16 (`half4`) inference for the 5-scale `FlowMaskLite` network,
loading `FSNW v3` weights from `models/neural_hlsl_weights.bin` (searched
relative to CWD and the executable, including `.app` bundle `Contents/Resources/models`).

### `overlay/`
Native AppKit/CoreGraphics integration: the Control Panel, click-through
borderless overlay window helpers, and listen-only global `CGEventTap` hotkeys.

### `shaders/`
Metal Shading Language sources grouped by pipeline stage/domain and embedded
with `include_str!` in `shaders/mod.rs`. `types.metal` holds shared helpers and
is prepended at compile time; shaders may also contain `#include "types.metal"`,
which `compile_kernel` strips before prepending the real definitions.

## Supporting Directories

- `docs/` — Architecture notes (`ARCHITECTURE.md`) and the original C++
  Windows port reference (`README_CPP.md`).
- `tests/` — Cargo integration tests (`smoke.rs`) verifying shader include
  paths and repository layout.
- `tools/` — Build/packaging helper scripts (e.g. `build_app.sh` for creating
  a standalone `FlowScale.app` bundle).
- `models/` — Pre-trained `FSNW v3` neural weights.

## Critical Platform Rules

- **Language:** All code, comments, logs, HUD text, and documentation are in English.
- **Retina sharpness:** Capture at `window.scale_factor()`; neural inference runs
  on a compact `480x270` FP16 grid (`flow_scale = 0.75`, rounded up to multiples of 16).
- **Texture aliasing:** Never bind the same texture as read and write in one
  dispatch; pass valid dummy textures for active shader slots in
  `neural_flow.metal`; declare `threadgroup` arrays at kernel top scope.
- **No CPU/GPU stalls:** Do not call `waitUntilCompleted()` in the present path;
  ordering is guaranteed by the shared `MTLCommandQueue`.
- **Coordinates:** ScreenCaptureKit uses top-left origin; AppKit window frames
  use bottom-left. Convert via `snap_to_sc_rect(..., display: false)`.

## Detailed Component Documentation

These component-level documents expand on every domain, struct, shader pass,
and platform workaround in the codebase:

1. [01_APP_AND_MAIN_LOOP.md](01_APP_AND_MAIN_LOOP.md) — `FlowScaleApp`,
   `resumed`/`window_event`/`about_to_wait`, Idle → Countdown → Active state
   machine, capture start/stop, dynamic resize sync, telemetry/`Settings`.
2. [02_CAPTURE_PIPELINE.md](02_CAPTURE_PIPELINE.md) — `ScreenCaptureKit`
   `SCStream` configuration, `CMSampleBuffer` → `IOSurface` → `MTLTexture`
   zero-copy path, ring buffer and duplicate-frame filtering, window picker,
   live bounds updates, permissions/failure modes.
3. [03_PACING_AND_SCHEDULER.md](03_PACING_AND_SCHEDULER.md) — `PacerMath`
   phase scheduling, `TickKind` outputs, queue-depth backpressure handling,
   predictive clamp behavior, and pacing tests.
4. [04_FRAMEGEN_ORCHESTRATOR.md](04_FRAMEGEN_ORCHESTRATOR.md) — `FrameGen`
   engine selection/fallback (`VT`/`CLASSIC`/`NEURAL`), history maintenance,
   settings application, resize/`reset_history`, and HUD badge reporting.
5. [05_VIDEOTOOLBOX_ENGINE.md](05_VIDEOTOOLBOX_ENGINE.md) — VideoToolbox
   low-latency `VTFrameProcessor` frame interpolation, 420v NV12 conversion
   shaders via `CVMetalTextureCache`, IOSurface-backed pixel pools, phase
   snapping, support detection and runtime fallback.
6. [06_CLASSIC_OPTICAL_FLOW.md](06_CLASSIC_OPTICAL_FLOW.md) — `ClassicFlowGen`
   luma pyramids (`YChain`), bidirectional `FlowField`s, coarse/refine/smooth
   passes, `warp_blend` occlusion and extrapolation logic, quality presets.
7. [07_NEURAL_FLOWMASKLITE.md](07_NEURAL_FLOWMASKLITE.md) — `NeuralFlowGen`
   FP16 `FlowMaskLite` inference, `FSNW v3` weights loader, pyramid caching,
   `neural_flow` and `neural_warp` kernels, ping-pong outputs.
8. [08_RENDER_AND_METALFX.md](08_RENDER_AND_METALFX.md) — `Presenter`
   `CAMetalLayer`/sRGB setup, aspect-fit viewport, `MetalFxScaler` spatial
   upscaling and 1:1 sharpening, Lanczos-3 fallback, split-screen present
   shader and render pass.
9. [09_OVERLAY_PANEL_AND_HOTKEYS.md](09_OVERLAY_PANEL_AND_HOTKEYS.md) —
   AppKit overlay/Control Panel, `PanelAction` polling, HUD `'HUD1'` label,
   coordinate Y-flip and live WindowServer bounds, `CGEventTap` and key-state
   global hotkeys.
