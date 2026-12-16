# FlowScale-macOS

**Native, open-source spatial upscaling & optical-flow frame generation for macOS**, written in Rust and powered by **Apple Metal**, **MetalFX**, **VideoToolbox**, and **ScreenCaptureKit**.

FlowScale captures macOS application windows with zero CPU memory copies (`IOSurface` -> `MTLTexture`), upscales frames in real time via **Apple MetalFX Spatial**, synthesizes intermediate frames (`x2` / `x3` / `x4`) using **bidirectional optical flow (`CLASSIC`)**, **Apple VideoToolbox Low-Latency FI (`VT`)**, or the **5-scale `FlowMaskLite` FP16 neural network (`NEURAL`)**, and renders them through a borderless, click-through native macOS overlay with a live Cocoa HUD.

> **Pre-release available:** Download the standalone macOS Apple Silicon bundle (`FlowScale-Rust-v0.1.0-indev.1-macos-arm64.zip`) from the [Releases](https://github.com) page.
>
> **Upstream note:** This repository is a native Apple Silicon / macOS port of [FlowScale](https://github.com) (originally written in C++ / Direct3D 11 for Windows).

---

## Key Features

- **Hardware-Accelerated MetalFX Spatial Upscaling (`[MFX]`):** Uses `MTLFXSpatialScaler` (`Perceptual` mode) to upscale lower-resolution game windows (e.g., `1280x800`) to native Retina displays with crisp edge reconstruction and minimal GPU overhead, falling back to an anti-ringing 6x6 `Lanczos-3` compute kernel when needed.
- **Bidirectional Classic Optical Flow (`CLASSIC`):** Multi-scale pyramid (`1/16` -> `1/8` -> `1/4` -> `1/2`) combining SAD + Census Transform matching, parabolic sub-pixel refinement, edge-aware cross-bilateral flow smoothing, forward-backward cycle consistency checks, and single-sided occlusion resolution (`warp_blend.metal`).
- **Apple VideoToolbox Bridge (`VT` / `VT*`):** Integrates `VTLowLatencyFrameInterpolationConfiguration` / `VTFrameProcessor` on supported macOS versions (macOS 15.4+ / 26+) with automatic fallback to `CLASSIC` on older macOS releases.
- **Neural `FlowMaskLite` (`FSNW v3`) on Metal FP16 (`NEURAL`):** Runs a 5-scale convolutional optical-flow and occlusion-mask network (`neural_flow.metal` + `neural_warp.metal`) using `half4` SIMD math and `18x18` halo threadgroup tile caching (`models/neural_hlsl_weights.bin`).
- **Zero-Copy Window Capture:** Uses `ScreenCaptureKit` (`SCStream`) backed by hardware `IOSurface` textures bound directly into Metal (`newTextureWithDescriptor:iosurface:plane:`).
- **Native Click-Through Overlay & Live HUD:** Runs as an `NSApplicationActivationPolicyAccessory` background overlay (hidden from Dock) with a Control Panel UI, target window tracking, mouse/keyboard pass-through, and a live telemetry HUD (`FPS`, `gen`, `GPU ms`).

---

## Architecture Overview

```text
ScreenCaptureKit (SCStream)
       │  CMSampleBuffer -> IOSurfaceRef (Zero-Copy)
       ▼
MTLTexture (BGRA8Unorm)
       │
       ├──► [VT / VT*]  Apple VideoToolbox Low-Latency FI (with Classic fallback)
       ├──► [CLASSIC]   Bidirectional Pyramid Optical Flow (A↔B + Occlusion Warp)
       └──► [NEURAL]    5-scale FP16 FlowMaskLite (FSNW v3)
                 │
                 ▼
         PacerMath Scheduler (Real / Generated(t) / Current)
                 │
                 ▼
         MetalFX Spatial Upscaler (MTLFXSpatialScaler / Lanczos-3 fallback)
                 │
                 ▼
         Native Overlay (NSWindow + CAMetalLayer + Live Cocoa HUD)
```

---

## Project Layout

```text
FSR/
├── Cargo.toml
├── AGENTS.md                 # Build rules & conventions for AI coding agents
├── models/                   # Pre-trained FSNW v3 weights (neural_hlsl_weights.bin)
├── docs/                     # Architecture notes & upstream C++ reference docs
├── tests/                    # Cargo integration & Metal GPU tests
├── tools/                    # Packaging & helper scripts (build_app.sh)
└── src/
    ├── main.rs               # Event loop, capture lifecycle & pacing orchestration
    ├── app/                  # Settings, presets & FPS/GPU telemetry
    ├── capture/              # ScreenCaptureKit stream & target window picker
    ├── render/               # CAMetalLayer presenter & MetalFX Spatial wrapper
    ├── framegen/             # PacerMath, Classic bidirectional flow & VideoToolbox bridge
    ├── neural/               # FP16 FlowMaskLite inference engine & weight loader
    ├── overlay/              # Native NSWindow overlay, Control Panel, HUD & global hotkeys
    └── shaders/              # Metal compute & render kernels (present, classic, neural)
```

---

## Requirements

- **macOS 13.0 (Ventura)** or newer (Apple Silicon M1/M2/M3/M4 recommended; macOS 15.4+ / 26+ required for native `VT` hardware frame interpolation)
- **Rust toolchain** (`rustup` / `cargo` 1.80+)
- **Screen Recording permission** granted to your terminal emulator or `FlowScale.app` in *System Settings -> Privacy & Security -> Screen & System Audio Recording*

---

## Build, Run & Package `.app`

```bash
# Clone the repository
git clone https://github.com
cd FlowScale-Rust

# Run unit & Metal GPU tests
cargo test

# Run in release mode (launches Control Panel + global hotkeys)
cargo run --release

# Target a specific application directly (e.g., Minecraft / Java)
cargo run --release -- java

# Package standalone FlowScale.app bundle into dist/
chmod +x tools/build_app.sh && ./tools/build_app.sh
```

---

## Controls & Hotkeys

| Hotkey | Action |
| :--- | :--- |
| **`F6`** | Start / stop capture overlay on the active target window |
| **`F7`** | Cycle frame generation multiplier: `Off (x1)` -> `x2` -> `x3` -> `x4` |
| **`F8`** | Cycle frame generation engine: **`VT`** -> **`CLASSIC`** -> **`NEURAL`** |
| **`F9`** | Cycle quality preset: `Performance` -> `Balanced` -> `Quality` |
| **`F10`** | Toggle **Split-Screen** ("Before / After") comparison view |
| **`Esc`** | Stop capture / exit |

---

## Disclaimer & License

- FlowScale never injects into target processes; it captures window output strictly through official macOS `ScreenCaptureKit` APIs.
- Neural network weights (`models/neural_hlsl_weights.bin`) are ported from the upstream `FlowScale` `FSNW v3` specification.
- Licensed under the **MIT License** (see `LICENSE` for details).
