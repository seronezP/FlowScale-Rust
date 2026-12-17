# FlowScale-macOS

[![Platform](https://shields.io)](https://github.com)
[![Language](https://shields.io)](https://github.com)
[![License](https://shields.io)](LICENSE)

**Native spatial upscaling & optical-flow frame generation for macOS**, built in Rust on **Apple Metal**, **MetalFX**, **VideoToolbox**, and **ScreenCaptureKit**.

> **Latest Release:** Grab `FlowScale-Rust-v0.1.0-indev.2-macOS.dmg` on the **[Releases](https://github.com)** page.  
> **First Launch (Unsigned Build):** Drag `FlowScale.app` to `/Applications` and clear Gatekeeper quarantine once:
> ```bash
> xattr -cr /Applications/FlowScale.app
> ```
> *Upstream reference: native macOS port of [FlowScale](https://github.com) (C++ / Direct3D 11).*

---

## Highlights

| Subsystem | Implementation | Details |
| :--- | :--- | :--- |
| **Capture** | `ScreenCaptureKit` (`SCStream`) | Zero-copy `IOSurface` → `MTLTexture`, explicit `sRGB` pipeline, duplicate frame filter |
| **Frame Gen** | **`VT`** · **`CLASSIC`** · **`NEURAL`** | `x2` / `x3` / `x4` interpolation via VideoToolbox, bidirectional optical flow, or FP16 `FlowMaskLite` |
| **Upscaling** | `MetalFX Spatial` (`[MFX]`) | Perceptual hardware upscaling with 6×6 `Lanczos-3` compute fallback |
| **Overlay & UI** | Native `AppKit` + `CAMetalLayer` | Click-through overlay, left-docked collapsible HUD, custom hotkey binder & FPS cap slider |

---

## Pipeline Overview

```text
SCStream (sRGB, Zero-Copy IOSurface)
  └──► FrameGen [ VT / CLASSIC / NEURAL ] + PacerMath
         └──► MetalFX Spatial (or Lanczos-3)
                └──► CAMetalLayer Overlay + Left-Docked HUD
```

---

## Quick Start

### Requirements
* **macOS 13.0+** on Apple Silicon (`M1`–`M4`; **macOS 15.4+** for native `VT` frame interpolation)
* **Rust 1.80+** (`rustup`)
* **Screen Recording** permission enabled in *System Settings → Privacy & Security*

### Build & Package
```bash
git clone https://github.com/seronezP/FlowScale-Rust && cd FlowScale-Rust

# Run tests
cargo test

# Run release UI
cargo run --release

# Build signed FlowScale.app + .dmg in dist/
chmod +x tools/build_app.sh && ./tools/build_app.sh
```

---

## Controls & Hotkeys

| Key | Action |
| :--- | :--- |
| **`F6`** *(rebindable)* | Start / stop capture overlay (customizable via **Hotkey** button in GUI) |
| **`F7`** | Cycle multiplier: `Off` → `x2` → `x3` → `x4` |
| **`F8`** | Cycle engine: **`VT`** → **`CLASSIC`** → **`NEURAL`** |
| **`F9`** | Cycle quality: `Performance` → `Balanced` → `Quality` |
| **`F10`** | Toggle HUD mode (`Expanded` ↔ `source → output FPS`) |
| **`F11` / `C`** | Toggle `30 FPS` capture cap |
| **`Ctrl+Q` / `Esc`** | Stop capture / quit |

---

## Project Structure

<details>
<summary>Click to expand repository layout</summary>

```text
FSR/
├── Cargo.toml
├── AGENTS.md                 # Build rules & conventions for AI coding agents
├── models/                   # Pre-trained FSNW v3 weights (neural_hlsl_weights.bin)
├── docs/                     # Detailed subsystem guides (01..09) & upstream C++ docs
├── tests/                    # Cargo integration & Metal GPU tests
├── tools/                    # Packaging & helper scripts (build_app.sh -> .app + .dmg)
└── src/
    ├── main.rs               # Event loop, capture lifecycle & pacing orchestration
    ├── app/                  # Settings, presets & FPS/GPU telemetry
    ├── capture/              # ScreenCaptureKit stream & target window picker
    ├── render/               # CAMetalLayer presenter & MetalFX Spatial wrapper
    ├── framegen/             # PacerMath, Classic bidirectional flow & VideoToolbox bridge
    ├── neural/               # FP16 FlowMaskLite inference engine & weight loader
    ├── overlay/              # Native NSWindow overlay, Control Panel, HUD & global hotkeys
    └── shaders/              # Metal compute & render kernels (present, classic, neural, vt)
```

</details>

---

## License

Licensed under the **[MIT License](LICENSE)**. Captures strictly via public macOS `ScreenCaptureKit` APIs with zero process injection.
