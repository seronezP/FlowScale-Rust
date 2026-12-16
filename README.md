# FlowScale-macOS

**Native, open-source neural & optical-flow frame generation for macOS**, written in Rust and powered by **Apple Metal** compute shaders and **ScreenCaptureKit**.

FlowScale captures macOS application windows with zero CPU memory copies (`IOSurface` -> `MTLTexture`), synthesizes intermediate frames (`x2` / `x3` / `x4`) using either the **5-scale `FlowMaskLite` FP16 neural network (`FSNW v3`)** or classic coarse-to-fine optical flow, and presents them through a borderless, click-through native macOS overlay with a live GPU-assisted HUD.

> **Note:** This repository is a native Apple Silicon / macOS port of [FlowScale](https://github.com) (originally written in C++ / Direct3D 11 for Windows). The original Windows C++ source code is preserved in the `windows-cpp` branch.

---

## Key Features

- **Neural `FlowMaskLite` (`FSNW v3`) on Metal FP16:** Runs a 5-scale convolutional optical-flow and occlusion-mask network (`neural_flow.metal` + `neural_warp.metal`) using `half4` SIMD math and `18x18` halo threadgroup tile caching (16x16 threadgroups) directly on Apple GPU cores (`models/neural_hlsl_weights.bin`).
- **Classic Optical-Flow Fallback:** Includes 5 hand-tuned Metal compute kernels (`rgba_to_y`, `downsample2x`, `flow_coarse`, `flow_refine`, `warp_blend`) for zero-weight environments.
- **Anti-Ringing Lanczos-3 Spatial Upscaler:** Optional 6x6 separable sinc upscaling kernel (`lanczos3.metal`) with local min/max clamping to eliminate ringing halos.
- **Zero-Copy Window Capture:** Uses `ScreenCaptureKit` (`SCStream`) backed by hardware `IOSurface` textures bound directly into Metal (`newTextureWithDescriptor:iosurface:plane:`).
- **Native Click-Through Overlay & Live HUD:** Runs as an `NSApplicationActivationPolicyAccessory` background overlay (hidden from Dock) that tracks target window bounds, auto-hides when switching apps, passes mouse/keyboard input through to the game, and renders a live Cocoa telemetry HUD.
- **Standalone `.app` Bundle Packaging:** Includes `tools/build_app.sh` to package a double-clickable `FlowScale.app` bundle for macOS.

---

## Architecture Overview

```text
ScreenCaptureKit (SCStream)
       │  CMSampleBuffer -> IOSurfaceRef (Zero-Copy)
       ▼
MTLTexture (BGRA8Unorm)
       │
       ├──► [NEURAL]  neural_flow.metal (5-scale FP16 FlowMaskLite, FSNW v3)
       │              └──► neural_warp.metal (Occlusion-masked bidirectional warp)
       │
       ├──► [CLASSIC] rgba_to_y -> downsample2x -> flow_coarse -> flow_refine -> warp_blend
       │
       └──► [OPTIONAL] lanczos3.metal (6x6 anti-ringing spatial upscaler)
                 │
                 ▼
         PacerMath Scheduler (Real / Generated(t) / Current, Predictive t <= 1.04)
                 │
                 ▼
         Native Overlay (NSStatusWindowLevel + CAMetalLayer + Cocoa FPS HUD)
```

---

## Requirements

- **macOS 13.0 (Ventura)** or newer (Apple Silicon M1/M2/M3/M4 recommended)
- **Rust toolchain** (`rustup` / `cargo` 1.80+)
- **Screen Recording permission** granted to your terminal emulator or `FlowScale.app` in *System Settings -> Privacy & Security -> Screen & System Audio Recording*

---

## Build, Run & Package `.app`

```bash
# Clone the repository
git clone https://github.com
cd FlowScale-Rust

# Run unit & GPU Metal shader / neural inference tests
cargo test

# Run in native borderless click-through overlay mode (auto-tracks active window)
cargo run --release

# Target a specific application or window ID
cargo run --release -- java
cargo run --release -- Firefox

# Run in standard windowed mode with interactive hotkeys
cargo run --release -- java --windowed

# Package standalone FlowScale.app bundle (no terminal required)
chmod +x tools/build_app.sh && ./tools/build_app.sh
```

---

## Controls & Hotkeys (Windowed Mode)

| Key | Action |
| :--- | :--- |
| **`N`** | Toggle frame generation engine: **`NEURAL` (`FlowMaskLite`)** <-> **`CLASSIC`** |
| **`Space`** | Cycle frame generation multiplier: `Off (x1)` -> `x2` -> `x3` -> `x4` |
| **`Q`** | Cycle quality preset: `Performance` -> `Balanced` -> `Quality` |
| **`U`** | Toggle **Lanczos-3** anti-ringing spatial upscaler |
| **`P`** | Toggle **Predictive** extrapolation (`t_max = 1.04`) for lower input latency |
| **`V`** | Toggle **Split-Screen** ("Before / After") comparison view |
| **`C`** | Toggle `30 FPS` input capture limiter (`uncap` <-> `30cap`) |
| **`F`** | Toggle **Native Borderless Click-Through Overlay** mode |
| **`Esc`** | Stop capture and exit |

---

## Disclaimer & License

- FlowScale never injects into target processes; it captures window output strictly through official macOS `ScreenCaptureKit` APIs.
- Neural network weights (`models/neural_hlsl_weights.bin`) are ported from the upstream `FlowScale` `FSNW v3` specification.
- Licensed under the **MIT License** (see `LICENSE` for details).
