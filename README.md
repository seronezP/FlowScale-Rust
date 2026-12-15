# FlowScale-macOS

**Native, open-source optical-flow frame generation for macOS**, written in Rust and powered by **Metal** compute shaders and **ScreenCaptureKit**.

FlowScale captures any macOS application window with zero CPU memory copies (`IOSurface` -> `MTLTexture`), estimates coarse-to-fine optical flow on the GPU, synthesizes intermediate frames (`x2` / `x3` / `x4`), and presents them via `CAMetalLayer`.

> **Note:** This repository is a native Apple Silicon / macOS port of [FlowScale](https://github.com) (originally written in C++ / Direct3D 11 for Windows). The original Windows C++ source code is preserved in the `windows-cpp` branch.

---

## Key Features

- **Pure Compute Optical Flow (No ML / ONNX Overhead):** Runs 5 custom Metal Shading Language (MSL) compute kernels (`rgba_to_y`, `downsample2x`, `flow_coarse`, `flow_refine`, `warp_blend`) directly on Apple GPU cores.
- **Zero-Copy Window Capture:** Uses Apple's `ScreenCaptureKit` (`SCStream`) backed by hardware `IOSurface` textures bound directly into Metal (`newTextureWithDescriptor:iosurface:plane:`).
- **Frame Generation Multipliers (`x2` / `x3` / `x4`):** Driven by a deterministic temporal state machine (`PacerMath`) supporting standard interpolation as well as bounded predictive extrapolation (`t <= 1.04`).
- **Occlusion-Aware Bidirectional Warping:** Combines uniqueness, patch texture energy, and photometric consistency checks to suppress ghosting and fallback cleanly on disoccluded regions.
- **Modern Safe Rust Bindings:** Built exclusively on the `objc2` ecosystem (`objc2-metal`, `objc2-screen-capture-kit`, `objc2-quartz-core`) and `winit`.

---

## Architecture Overview

```text
ScreenCaptureKit (SCStream)
       │  CMSampleBuffer -> IOSurfaceRef (Zero-Copy)
       ▼
MTLTexture (BGRA8Unorm)
       │
       ├──► [1] rgba_to_y.metal      (2x2 box luma -> 1/2 resolution)
       ├──► [2] downsample2x.metal   (2x2 box luma -> 1/4 resolution)
       ├──► [3] flow_coarse.metal    (5-sample cross SAD search at 1/4 res)
       ├──► [4] flow_refine.metal    (Local refinement + parabolic sub-pixel fit at 1/2 res)
       └──► [5] warp_blend.metal     (Confidence & occlusion-aware bidirectional warp)
                 │
                 ▼
         PacerMath Scheduler (Real / Generated(t) / Current)
                 │
                 ▼
         Presenter (CAMetalLayer + Aspect-Fit Bilinear Shader)
```

---

## Requirements

- **macOS 13.0 (Ventura)** or newer (Apple Silicon M1/M2/M3/M4 recommended)
- **Rust toolchain** (`rustup` / `cargo` 1.80+)
- **Screen Recording permission** granted to your terminal emulator (Terminal, iTerm2, Zed, Ghostty, etc.) in *System Settings -> Privacy & Security -> Screen & System Audio Recording*

---

## Build & Run

```bash
# Clone the repository
git clone https://github.com
cd FlowScale-Rust

# Run unit & GPU shader compilation tests
cargo test

# Build and run in release mode (auto-selects the first non-terminal window)
cargo run --release

# Target a specific window by application name, window title substring, or CGWindowID
cargo run --release -- Firefox
cargo run --release -- 87
```

---

## Controls & Hotkeys

| Key | Action |
| :--- | :--- |
| **`Space`** | Cycle frame generation mode: `Off (x1)` -> `x2` -> `x3` -> `x4` |
| **`Q`** | Cycle optical flow quality preset: `Performance` -> `Balanced` -> `Quality` |
| **`Esc`** | Stop capture and exit |

Live telemetry (`In FPS -> Out FPS`, generated frame rate, active mode, and quality preset) is displayed in real time in the window title bar.

---

## Roadmap

- [x] Port all 5 HLSL optical-flow compute shaders to Metal Shading Language (MSL)
- [x] Port frame pacing state machine (`PacerMath`) and quality presets (`Settings`)
- [x] Build `objc2-metal` compute dispatch pipeline (`FrameGen`)
- [x] Implement `CAMetalLayer` aspect-preserving presenter (`Presenter`)
- [x] Implement zero-copy `ScreenCaptureKit` -> `IOSurface` capture (`ScreenCapture`)
- [ ] Native **Borderless Topmost Overlay** mode (`F`) matching target window bounds
- [ ] Full **Retina (`scale_factor = 2.0`)** native capture & presentation scaling
- [ ] Interactive **Split-Screen ("Before / After")** comparison slider (`V`)

---

## Disclaimer & License

- FlowScale never injects into target processes; it captures window output strictly through official macOS `ScreenCaptureKit` APIs.
- Licensed under the **MIT License** (see `LICENSE` for details).
