AGENTS.md — FlowScale-macOS (Rust + Apple Metal)


Project Overview

Native macOS port of FlowScale written in Rust, built on Apple Metal compute shaders, MetalFX Spatial, Apple VideoToolbox low-latency frame interpolation, and ScreenCaptureKit (IOSurface zero-copy textures).
• Upstream reference: C++20 / Direct3D 11 Windows version (preserved in branch windows-cpp; local clone in /reference_cpp is gitignored).
• Target hardware: Apple Silicon (tested on MacBook Air M1, 60Hz display, passive cooling — keep GPU/CPU thermal footprint low).

Repository Layout

Show Code
Download diagram SVG
• src/main.rs — winit 0.30 event loop (ControlFlow::Poll) and Idle -> Countdown -> Active state machine:
	• Startup (resumed) opens a 420x340 decorated "FlowScale" Control Panel window (capture = None, framegen = None) and creates a hidden borderless "FlowScale Overlay" window; no CLI arguments are required (optional args().nth(1) is honored only by fallback window selection).
	• F6 (debounced 200 ms) starts capture immediately (0s) for frontmost_pid() when another app is focused; clicking the panel button (or pressing F6 while FlowScale is focused) starts a 5-second countdown (Capturing in 5... 1...).
	• Starting capture initializes ScreenCapture (capture_dimensions capped at 2200 px wide, even dimensions) and FrameGen at capture.capture_size(), while Presenter sizes to full Retina pixel_w x pixel_h via overlay::window_backing_scale.
	• Every 50 ms (FOCUS_CHECK_INTERVAL), syncs overlay focus (orderOut on Cmd+Tab, orderFrontRegardless when target is frontmost) and dynamically resizes ScreenCapture, Presenter, and FrameGen when live window bounds or backingScaleFactor change.
	• Enforces at most one presenter.present(...) per RedrawRequested tick (immediately returning if capture.queue_len() >= 2 triggers pacer.force_pending_generated()).
	• Hotkeys: F6 scale/stop, F7 cycle mode (Off/x2/x3/x4), F8 cycle engine (VT -> CLASSIC -> NEURAL), F9 cycle quality (Performance/Balanced/Quality), F10 split-screen, F11 / C 30fps source cap, Ctrl+Q / Escape quit.
• src/app/ — settings.rs (Settings with fullscreen_scale: false default, EngineKind, FgMode, FgQuality, PresentMode, UpscaleMode), telemetry.rs (Telemetry monotonic source frame tracking, 0.5s tick_hud formatter with [VT]/[VT*]/[CLASSIC]/[NEURAL]/[NEURAL*] and [MFX] badges).
• src/capture/ — stream.rs: ScreenCaptureKit (SCStream) zero-copy capture (CMSampleBuffer -> IOSurface -> MTLTexture BGRA8Unorm) with explicit kCGColorSpaceSRGB, setScalesToFit(YES), async resize guard (expected_size), duplicate compositor frame filtering (SCStreamFrameInfoDirtyRects + 64-point FNV-1a hash within 45 ms), and a 3-frame bounded ring buffer. window_picker.rs: enumerates shareable windows (>= 300x200), matches frontmost PID or optional CLI filter.
• src/render/ — presenter.rs: CAMetalLayer (BGRA8Unorm, explicit kCGColorSpaceSRGB, displaySyncEnabled(true), maximumDrawableCount(3)), change-gated sync_layer_frame(), aspect-fit vs fullscreen_scale viewport, Lanczos-3 fallback. metalfx.rs: MTLFXSpatialScaler (Perceptual color processing, 2.0x magnification cap, 1:1 sharpening in Quality preset).
• src/framegen/ — mod.rs: FrameGen orchestrator (VT default, automatic internal fallback to CLASSIC with VT*/NEURAL* badges, dynamic resize(w, h)). videotoolbox.rs: VtFrameGen low-latency VTFrameProcessor (INTERPOLATED_FRAMES = 3, 1/8 phase grid) with zero-copy CVMetalTextureCache 420v plane mappings. classic.rs: ClassicFlowGen 5-pass bidirectional optical flow. pacer.rs: PacerMath scheduler with EMA interval smoothing (0.85/0.15), ±0.5% queue-depth clock-drift adjustment, and backlog coalescing.
• src/neural/ — Native Metal FP16 (half4) inference engine (NeuralFlowGen) for the FlowMaskLite network (480x272 16-aligned grid at flow_scale = 0.75), loading FSNW v3 weights from models/neural_hlsl_weights.bin.
• src/overlay/ — Native AppKit/CoreGraphics integration:
	• panel.rs: native AppKit Control Panel (420x340) polled via indexOfSelectedItem / button state() without ObjC target/action subclasses (PanelAction).
	• window.rs: configure_overlay_window (OVERLAY_WINDOW_LEVEL = 1000, CanJoinAllSpaces | Stationary | FullScreenAuxiliary, ignoresMouseEvents), window_backing_scale, live_window_bounds (CGWindowListCopyWindowInfo), snap_to_sc_rect, sync_overlay_with_target, update_hud_text / set_hud_visible (HUD1 NSTextField), show_window_front, frontmost_pid.
	• hotkeys.rs: listen-only CGEventTap + CGEventSource polling for F6–F11 and Ctrl+Q.
• docs/ — ARCHITECTURE.md, README_CPP.md, and detailed module guides 01_APP_AND_MAIN_LOOP.md through 09_OVERLAY_PANEL_AND_HOTKEYS.md (consult these first before scanning src/).

Build & Verification Commands

• Run all unit & GPU Metal shader/neural tests: cargo test
• Check compilation fast: cargo check
• Run release with the Control Panel: cargo run --release
• Optional CLI filter fallback for window selection: cargo run --release -- java
• Package a standalone .app bundle: ./tools/build_app.sh

Critical macOS & Metal Rules (Do Not Break)

1. Language: All code, comments, logs, HUD text, and documentation must be in English.
2. Color Space & Capture Sizing: Keep kCGColorSpaceSRGB on both SCStreamConfiguration and CAMetalLayer so Display P3 panel values do not render as washed-out grays. Keep ScreenCapture and FrameGen synced to capture.capture_size() (capped at 2200 px wide, even dimensions), while Presenter renders at full window_backing_scale Retina pixels.
3. Metal Texture Aliasing & Threadgroup Memory:
	• Never bind the same MTLTexture as both access::read/sample and access::write in a single compute dispatch.
	• Always pass valid dummy textures (&self.prior, &self.flow_out, &self.mask_out) instead of None to active shader texture slots in neural_flow.metal.
	• Declare threadgroup arrays at the top scope of kernel functions, never inside if branches.
	• Do NOT call cmd.waitUntilCompleted() in Presenter::present, ClassicFlowGen, or NeuralFlowGen (only VtFrameGen uses internal waits around synchronous VTFrameProcessor calls).
4. Coordinate Systems & Single-Frame Cadence:
	• ScreenCaptureKit and CGWindowListCopyWindowInfo use top-left origin (Y down); AppKit NSWindow::setFrame uses bottom-left origin (Y up). Convert via snap_to_sc_rect(..., display: false) and mirror contentView bounds immediately.
	• Never present more than one frame per RedrawRequested iteration.
5. Context Discipline for Local Agents: Never scan /reference_neural or target/. Read docs/01_*.md–09_*.md and only the specific source files required for the task.
