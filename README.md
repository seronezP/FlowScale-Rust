FlowScale-macOS

Native, open-source spatial upscaling & optical-flow frame generation for macOS, written in Rust and powered by Apple Metal, MetalFX, VideoToolbox, and ScreenCaptureKit.
FlowScale captures macOS application windows with zero CPU memory copies (IOSurface -> MTLTexture) in explicit sRGB color space, upscales frames in real time via Apple MetalFX Spatial, synthesizes intermediate frames (x2 / x3 / x4) using Apple VideoToolbox Low-Latency FI (VT), bidirectional optical flow (CLASSIC), or the 5-scale FlowMaskLite FP16 neural network (NEURAL), and renders them through a borderless, click-through native macOS overlay with a compact left-docked Cocoa HUD.
Latest Release: Download the standalone macOS Apple Silicon disk image (FlowScale-Rust-v0.1.0-indev.2-macOS.dmg) from the Releases page.
First-launch note (unsigned .app): After dragging FlowScale.app into /Applications, clear the macOS quarantine attribute once in Terminal:
bash
xattr -cr /Applications/FlowScale.app
Use code with caution.
Upstream note: This repository is a native Apple Silicon / macOS port of FlowScale (originally written in C++ / Direct3D 11 for Windows).

Key Features

• Native Control Panel & Pre-Game Configuration: Configure all options before launching your game — including a Capture FPS Cap slider (Uncap or 30–120 FPS), frame multiplier (Off, x2, x3, x4), engine selector, quality presets, HUD toggles, and a custom activation hotkey recorder (default F6).
• Hardware-Accelerated MetalFX Spatial Upscaling ([MFX]): Uses MTLFXSpatialScaler (Perceptual mode) with an anti-ringing 6x6 Lanczos-3 compute fallback, supporting both Windowed (No Upscale) (1:1 window match) and experimental Fullscreen + MetalFX modes.
• Apple VideoToolbox Bridge (VT / VT*): Integrates VTLowLatencyFrameInterpolationConfiguration / VTFrameProcessor on supported macOS versions (macOS 15.4+ / 26+) with automatic internal fallback to CLASSIC.
• Bidirectional Classic Optical Flow (CLASSIC): Multi-scale pyramid (1/16 -> 1/8 -> 1/4 -> 1/2) combining SAD + Census Transform matching, parabolic sub-pixel refinement, edge-aware cross-bilateral flow smoothing, forward-backward cycle consistency checks, and occlusion-aware warp-blend (warp_blend.metal).
• Neural FlowMaskLite (FSNW v3) on Metal FP16 (NEURAL): Runs a 5-scale convolutional optical-flow and occlusion-mask network (neural_flow.metal + neural_warp.metal) using half4 SIMD math and 18x18 halo threadgroup tile caching (models/neural_hlsl_weights.bin).
• Zero-Copy Window Capture & sRGB Pipeline: Uses ScreenCaptureKit (SCStream) with explicit kCGColorSpaceSRGB color management, live WindowServer bounds tracking (CGWindowListCopyWindowInfo), duplicate compositor frame filtering, and dynamic ScreenCapture / FrameGen / Presenter resizing.
• Compact Left-Docked Transparent HUD: Renders a shadow-outlined, background-free telemetry overlay on the left edge of the screen with instant F10 collapse into a minimal source -> output FPS readout.

Architecture Overview

Show Code
Download diagram SVG

Project Layout

Show Code
Download diagram SVG

Requirements

• macOS 13.0 (Ventura) or newer (Apple Silicon M1/M2/M3/M4 recommended; macOS 15.4+ / 26+ required for native VT hardware frame interpolation)
• Rust toolchain (rustup / cargo 1.80+)
• Screen Recording permission granted to your terminal emulator or FlowScale.app in System Settings -> Privacy & Security -> Screen & System Audio Recording

Build, Run & Package .dmg

bash
# Clone the repository
git clone https://github.com/seronezP/FlowScale-Rust.git
cd FlowScale-Rust

# Run unit & Metal GPU tests
cargo test

# Run in release mode (launches Control Panel + global hotkeys)
cargo run --release

# Target a specific application directly (e.g., Minecraft / Java)
cargo run --release -- java

# Build FlowScale.app, sign ad-hoc, and package dist/FlowScale-Rust-v0.1.0-indev.2-macOS.dmg
chmod +x tools/build_app.sh && ./tools/build_app.sh
Use code with caution.

Controls & Hotkeys


Hotkey	Action
F6 (customizable)
	Start / stop capture overlay on the active target window (rebindable via Hotkey button in GUI)
F7
	Cycle frame generation multiplier: Off -> x2 -> x3 -> x4
F8
	Cycle frame generation engine: VT -> CLASSIC -> NEURAL
F9
	Cycle quality preset: Performance -> Balanced -> Quality
F10
	Toggle compact HUD mode (Expanded <-> source -> output FPS)
F11 / C
	Toggle 30 FPS source capture cap
Ctrl+Q / Esc
	Stop capture / quit


Disclaimer & License

• FlowScale never injects into target processes; it captures window output strictly through official macOS ScreenCaptureKit APIs.
• Neural network weights (models/neural_hlsl_weights.bin) are ported from the upstream FlowScale FSNW v3 specification.
• Licensed under the MIT License (see LICENSE for details).