pub mod app;
pub mod capture;
pub mod framegen;
pub mod neural;
pub mod overlay;
pub mod render;
pub mod shaders;

use std::sync::Arc;
use std::time::{Duration, Instant};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLCreateSystemDefaultDevice, MTLCommandQueue, MTLDevice};
use objc2_screen_capture_kit::SCWindow;
use winit::application::ApplicationHandler;
use winit::dpi::{LogicalPosition, LogicalSize};
use winit::event::{ElementState, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Window, WindowId};

use crate::app::settings::{
    keycode_display_name, EngineKind, FgMode, FgQuality, Settings, UpscaleMode,
};
use crate::app::telemetry::{HudSnapshot, Telemetry};
use crate::capture::window_picker;
use crate::capture::{ScreenCapture, WindowInfo};
use crate::framegen::pacer::{PacerMath, TickKind};
use crate::framegen::FrameGen;
use crate::overlay::{configure_overlay_window, snap_to_sc_rect, PanelAction};
use crate::render::Presenter;

const PANEL_WINDOW_WIDTH: f64 = 560.0;
const PANEL_WINDOW_HEIGHT: f64 = 430.0;
const COUNTDOWN_SECS: u64 = 5;
const FOCUS_CHECK_INTERVAL: Duration = Duration::from_millis(50);
const F6_DEBOUNCE: Duration = Duration::from_millis(200);

struct FlowScaleApp {
    settings: Settings,
    filter_arg: Option<String>,
    panel_window: Option<Arc<Window>>,
    overlay_window: Option<Arc<Window>>,
    device: Option<Retained<ProtocolObject<dyn MTLDevice>>>,
    queue: Option<Retained<ProtocolObject<dyn MTLCommandQueue>>>,
    presenter: Option<Presenter>,
    capture: Option<ScreenCapture>,
    framegen: Option<FrameGen>,
    engine: EngineKind,
    pacer: PacerMath,
    start_time: Instant,
    stats: Telemetry,
    last_hud: HudSnapshot,
    target_window_id: u32,
    target_pid: i32,
    last_capture_time: f64,
    last_bounds_sync: Instant,
    /// Last `(pixel_w, pixel_h)` the capture stream, presenter, and frame
    /// generator were sized for. Drives dynamic resizing when the target game
    /// switches between windowed and fullscreen resolutions.
    last_overlay_pixels: (u32, u32),
    countdown_deadline: Option<Instant>,
    last_f6: Option<Instant>,
}

impl FlowScaleApp {
    fn new(settings: Settings, filter_arg: Option<String>) -> Self {
        let clamp_max = if settings.predictive { 1.06 } else { 1.0 };
        let factor = settings.fg_mode.factor();
        Self {
            settings,
            filter_arg,
            panel_window: None,
            overlay_window: None,
            device: None,
            queue: None,
            presenter: None,
            capture: None,
            framegen: None,
            engine: EngineKind::Vt,
            pacer: PacerMath::new(clamp_max, factor),
            start_time: Instant::now(),
            stats: Telemetry::new(),
            last_hud: HudSnapshot {
                expanded: "FlowScale\nFPS: -- -> --\n[F10: Compact]".to_string(),
                compact: "-- -> -- FPS".to_string(),
            },
            target_window_id: 0,
            target_pid: 0,
            last_capture_time: 0.0,
            last_bounds_sync: Instant::now(),
            last_overlay_pixels: (0, 0),
            countdown_deadline: None,
            last_f6: None,
        }
    }

    fn rebuild_pacer(&mut self) {
        let clamp_max = if self.settings.predictive { 1.06 } else { 1.0 };
        self.pacer = PacerMath::new(clamp_max, self.settings.fg_mode.factor());
    }

    fn cycle_mode(&mut self) {
        self.settings.fg_mode = match self.settings.fg_mode {
            FgMode::Off => FgMode::X2,
            FgMode::X2 => FgMode::X3,
            FgMode::X3 => FgMode::X4,
            FgMode::X4 => FgMode::Off,
        };
        self.rebuild_pacer();
    }

    fn cycle_engine(&mut self) {
        self.engine = if let Some(fg) = &mut self.framegen {
            fg.cycle_engine()
        } else {
            self.engine.next()
        };
    }

    /// True when the selected engine is unavailable and CLASSIC is running
    /// internally (used for the `VT*` / `NEURAL*` Control Panel badge).
    fn engine_fallback(&self) -> bool {
        match &self.framegen {
            Some(fg) => fg.is_fallback(),
            None => {
                self.engine == EngineKind::Vt
                    && !crate::framegen::videotoolbox::VtFrameGen::is_supported()
            }
        }
    }

    /// Toggles the compact HUD layout and refreshes the overlay label
    /// immediately so the square card and FPS pill swap in the same frame.
    fn toggle_hud_compact(&mut self) {
        self.set_hud_compact(!self.settings.hud_compact);
    }

    fn set_hud_compact(&mut self, compact: bool) {
        if self.settings.hud_compact == compact {
            return;
        }
        self.settings.hud_compact = compact;
        if !self.settings.show_hud {
            return;
        }
        let text = if compact {
            &self.last_hud.compact
        } else {
            &self.last_hud.expanded
        };
        if let Some(win) = &self.overlay_window {
            win.set_title(text);
            overlay::update_hud_text(win, text, compact);
        }
    }

    /// Updates the source FPS cap and drops the frame history so the newly
    /// accepted cadence does not blend against stale frames.
    fn set_fps_cap(&mut self, cap: u32) {
        if self.settings.fps_cap == cap {
            return;
        }
        self.settings.fps_cap = cap;
        self.last_capture_time = 0.0;
        if let Some(fg) = &mut self.framegen {
            fg.reset_history();
        }
        if cap == 0 {
            println!("Source FPS cap: uncapped");
        } else {
            println!("Source FPS cap: {} fps", cap);
        }
    }

    /// Toggles between uncapped (`0`) and 30 fps so the F11 / `C` hotkeys keep
    /// working with the new slider-backed source cap.
    fn toggle_cap_30fps(&mut self) {
        let next = if self.settings.fps_cap == 0 { 30 } else { 0 };
        self.set_fps_cap(next);
    }

    fn cycle_quality(&mut self) {
        self.settings.fg_quality = match self.settings.fg_quality {
            FgQuality::Performance => FgQuality::Balanced,
            FgQuality::Balanced => FgQuality::Quality,
            FgQuality::Quality => FgQuality::Performance,
        };
        if let Some(fg) = &mut self.framegen {
            fg.apply_settings(
                self.settings.fg_quality,
                self.settings.artifact_suppression,
            );
        }
        if let Some(presenter) = &mut self.presenter {
            presenter.set_quality(self.settings.fg_quality);
        }
    }

    /// Window that drives the event loop: Control Panel while idle, overlay
    /// while capturing.
    fn driver_window(&self) -> Option<&Arc<Window>> {
        if self.capture.is_some() {
            self.overlay_window.as_ref()
        } else {
            self.panel_window.as_ref()
        }
    }

    /// Overlay geometry: the whole primary screen when `fullscreen_scale` is on
    /// (Lossless Scaling style), otherwise the exact target window bounds.
    fn overlay_bounds(&self) -> (f64, f64, f64, f64) {
        if self.settings.fullscreen_scale {
            overlay::primary_screen_bounds()
        } else if let Some(cap) = &self.capture {
            cap.target_bounds()
        } else {
            (0.0, 0.0, PANEL_WINDOW_WIDTH, PANEL_WINDOW_HEIGHT)
        }
    }

    fn countdown_secs(&self) -> Option<u8> {
        self.countdown_deadline.map(|deadline| {
            let remaining = deadline
                .checked_duration_since(Instant::now())
                .unwrap_or_default()
                .as_secs_f64();
            if remaining <= 0.0 {
                1
            } else {
                remaining.ceil().clamp(1.0, COUNTDOWN_SECS as f64) as u8
            }
        })
    }

    fn start_countdown(&mut self) {
        self.countdown_deadline = Some(Instant::now() + Duration::from_secs(COUNTDOWN_SECS));
        println!(
            "Starting capture countdown ({} seconds): switch to the target window.",
            COUNTDOWN_SECS
        );
    }

    /// Activation hotkey handler. Starts or stops capture immediately: any
    /// pending 5-second countdown is canceled rather than waited out. A short
    /// debounce prevents a single physical press from being processed by both
    /// the winit and global event-tap/polling paths.
    fn toggle_capture_hotkey(&mut self) {
        let now = Instant::now();
        if let Some(last) = self.last_f6 {
            if now.duration_since(last) < F6_DEBOUNCE {
                return;
            }
        }
        self.last_f6 = Some(now);

        if self.capture.is_some() {
            self.stop_capture();
            return;
        }

        if self.countdown_deadline.take().is_some() {
            println!("Capture countdown canceled.");
        }

        let self_pid = std::process::id() as i32;
        let front_pid = overlay::frontmost_pid();
        if front_pid != 0 && front_pid != self_pid {
            println!(
                "Activation hotkey: capturing frontmost app PID {} immediately.",
                front_pid
            );
            self.start_capture_for_pid(front_pid);
        } else {
            // FlowScale itself is frontmost: still start immediately using the
            // window picker / optional CLI filter instead of a countdown.
            self.start_capture_frontmost();
        }
    }

    fn handle_panel_action(&mut self, action: PanelAction) {
        match action {
            PanelAction::ToggleCapture => {
                if self.capture.is_some() {
                    self.stop_capture();
                } else if self.countdown_deadline.is_some() {
                    self.countdown_deadline = None;
                    println!("Capture countdown canceled.");
                } else {
                    self.start_countdown();
                }
            }
            PanelAction::SetFgMode(mode) => {
                self.settings.fg_mode = mode;
                self.rebuild_pacer();
            }
            PanelAction::SetEngine(engine) => {
                self.engine = if let Some(fg) = &mut self.framegen {
                    fg.set_engine(engine)
                } else {
                    engine
                };
            }
            PanelAction::SetQuality(quality) => {
                self.settings.fg_quality = quality;
                if let Some(fg) = &mut self.framegen {
                    fg.apply_settings(quality, self.settings.artifact_suppression);
                }
                if let Some(presenter) = &mut self.presenter {
                    presenter.set_quality(quality);
                }
            }
            PanelAction::SetFullscreenScale(fullscreen) => {
                self.settings.fullscreen_scale = fullscreen;
                self.settings.upscale_mode = if fullscreen {
                    UpscaleMode::Lanczos3
                } else {
                    UpscaleMode::Off
                };
                if let Some(presenter) = &mut self.presenter {
                    presenter.set_fullscreen_scale(fullscreen);
                }
                if let Some(overlay) = &self.overlay_window {
                    overlay::set_overlay_opaque(overlay, fullscreen);
                }
            }
            PanelAction::SetFpsCap(cap) => self.set_fps_cap(cap),
            PanelAction::SetShowHud(show) => {
                self.settings.show_hud = show;
                if self.capture.is_some() {
                    if let Some(overlay) = &self.overlay_window {
                        overlay::set_hud_visible(overlay, show);
                    }
                }
            }
            PanelAction::SetHudCompact(compact) => self.set_hud_compact(compact),
            PanelAction::BeginHotkeyRecording => overlay::start_recording_hotkey(),
        }
    }

    fn start_capture_for_pid(&mut self, pid: i32) {
        match window_picker::find_window_by_pid(pid) {
            Ok((target_win, info)) => self.start_capture(target_win, info),
            Err(e) => println!("Failed to find a suitable window for PID {}: {}", pid, e),
        }
    }

    fn start_capture_frontmost(&mut self) {
        let pid = overlay::frontmost_pid();
        let self_pid = std::process::id() as i32;
        let result = if pid != 0 && pid != self_pid {
            window_picker::find_window_by_pid(pid)
        } else {
            Err("FlowScale itself is frontmost".to_string())
        };
        let result = match result {
            Ok(found) => Ok(found),
            Err(e) => {
                println!(
                    "Frontmost window lookup failed ({}); falling back to select_target_window.",
                    e
                );
                window_picker::select_target_window(self.filter_arg.as_deref())
            }
        };
        match result {
            Ok((target_win, info)) => self.start_capture(target_win, info),
            Err(e) => println!("Failed to find a target window: {}", e),
        }
    }

    fn start_capture(&mut self, target_win: Retained<SCWindow>, info: WindowInfo) {
        let Some(overlay) = self.overlay_window.clone() else {
            return;
        };
        let Some(panel) = self.panel_window.clone() else {
            return;
        };
        let Some(device) = self.device.clone() else {
            println!("Metal device unavailable");
            return;
        };
        let Some(queue) = self.queue.clone() else {
            println!("Metal command queue unavailable");
            return;
        };

        let scale = overlay::window_backing_scale(&overlay);
        let pixel_w = (info.width as f64 * scale).round().max(1.0) as u32;
        let pixel_h = (info.height as f64 * scale).round().max(1.0) as u32;

        let capture = match ScreenCapture::start(device.clone(), target_win, pixel_w, pixel_h, 60) {
            Ok(cap) => cap,
            Err(e) => {
                println!("Failed to start ScreenCaptureKit: {}", e);
                return;
            }
        };

        // Size FrameGen from the capped capture surface (not uncapped Retina
        // pixels) so its textures always match the textures SCStream delivers.
        let (cap_w, cap_h) = capture.capture_size();
        let mut framegen = match FrameGen::new(
            device.clone(),
            queue,
            cap_w,
            cap_h,
            self.settings.fg_quality,
            self.settings.artifact_suppression,
        ) {
            Ok(fg) => fg,
            Err(e) => {
                println!("Failed to init FrameGen: {}", e);
                return;
            }
        };
        self.engine = framegen.set_engine(self.engine);

        self.target_window_id = info.window_id;
        self.target_pid = info.owner_pid;
        self.settings.target_window_id = Some(info.window_id);
        self.settings.target_title = info.title.clone();
        self.settings.target_app_name = info.app_name.clone();
        self.capture = Some(capture);
        self.framegen = Some(framegen);
        self.countdown_deadline = None;
        self.last_capture_time = 0.0;
        self.rebuild_pacer();
        self.start_time = Instant::now();
        self.stats = Telemetry::new();
        self.last_bounds_sync = Instant::now() - FOCUS_CHECK_INTERVAL;

        let (x, y, w, h) = self.overlay_bounds();
        let overlay_scale = overlay::window_backing_scale(&overlay);
        let presenter_w = (w * overlay_scale).round().max(1.0) as u32;
        let presenter_h = (h * overlay_scale).round().max(1.0) as u32;

        // Hide the Control Panel and show the dedicated overlay window. This is
        // the *only* `request_inner_size` in the capture path: calling it from
        // `RedrawRequested` / the overlay sync path emits `WindowEvent::Resized`
        // every frame, which re-runs `Presenter::resize` and reallocates the
        // `CAMetalLayer` drawable, dropping the frame rate.
        panel.set_visible(false);
        overlay.set_outer_position(LogicalPosition::new(x, y));
        snap_to_sc_rect(&overlay, x, y, w, h);
        // Size the presenter from the bounds we just requested instead of
        // `inner_size()`, whose winit-side cache can still hold the pre-snap
        // geometry. Re-requesting the size here is what used to trigger a
        // `Resized` -> `setDrawableSize` storm on the overlay.
        if let Some(presenter) = &mut self.presenter {
            presenter.set_fullscreen_scale(self.settings.fullscreen_scale);
            presenter.resize(presenter_w, presenter_h, overlay_scale);
        }
        overlay::set_overlay_opaque(&overlay, self.settings.fullscreen_scale);
        self.last_overlay_pixels = (presenter_w, presenter_h);
        overlay.set_visible(true);
        let _ = overlay::sync_control_panel(
            &panel,
            false,
            &self.settings,
            self.engine,
            self.engine_fallback(),
            None,
            true,
        );
        overlay::set_hud_visible(&overlay, self.settings.show_hud);
        overlay::sync_overlay_with_target(
            &overlay,
            info.window_id,
            info.owner_pid,
            (x, y, w, h),
            self.settings.fullscreen_scale,
        );
        overlay.request_redraw();

        let label = format!("{} — {}", info.app_name, info.title);
        println!(
            "Capturing: {} ({}x{} logical, {}x{} px) | F6: Stop | F7: Mode | F8: Engine | F9: Quality | F10: Compact HUD | Ctrl+Q: Quit",
            label, info.width, info.height, pixel_w, pixel_h
        );
    }

    fn stop_capture(&mut self) {
        self.countdown_deadline = None;
        if self.capture.is_none() && self.framegen.is_none() {
            return;
        }
        self.capture = None;
        self.framegen = None;
        self.last_capture_time = 0.0;
        self.last_overlay_pixels = (0, 0);

        if let Some(overlay) = self.overlay_window.clone() {
            overlay::set_hud_visible(&overlay, false);
            overlay.set_visible(false);
        }

        if let Some(panel) = self.panel_window.clone() {
            let _ = overlay::sync_control_panel(
                &panel,
                true,
                &self.settings,
                self.engine,
                self.engine_fallback(),
                None,
                false,
            );
            panel.set_visible(true);
            overlay::show_window_front(&panel);
            panel.request_redraw();
        }

        println!("Capture stopped: GPU resources released, returned to Control Panel.");
    }
}

impl ApplicationHandler for FlowScaleApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.panel_window.is_some() {
            return;
        }

        let panel_attrs = Window::default_attributes()
            .with_title("FlowScale")
            .with_inner_size(LogicalSize::new(PANEL_WINDOW_WIDTH, PANEL_WINDOW_HEIGHT))
            .with_decorations(true);
        let panel_window = Arc::new(
            event_loop
                .create_window(panel_attrs)
                .expect("Failed to create Control Panel window"),
        );

        let overlay_attrs = Window::default_attributes()
            .with_title("FlowScale Overlay")
            .with_decorations(false)
            .with_transparent(true)
            .with_resizable(false)
            .with_visible(false);
        let overlay_window = Arc::new(
            event_loop
                .create_window(overlay_attrs)
                .expect("Failed to create overlay window"),
        );
        configure_overlay_window(&overlay_window);

        let device = MTLCreateSystemDefaultDevice().expect("No Metal device");
        let queue = device.newCommandQueue().expect("No Metal command queue");
        let mut presenter = Presenter::new(&overlay_window, &device, queue.clone())
            .expect("Failed to init Presenter");
        presenter.set_quality(self.settings.fg_quality);

        // Log runtime VideoToolbox low-latency FI availability once at startup.
        let _ = crate::framegen::log_vt_support();

        overlay::start_global_hotkeys();
        overlay::set_activation_hotkey(
            self.settings.activation_keycode,
            self.settings.activation_modifiers,
        );
        panel_window.request_redraw();
        println!(
            "FlowScale ready | Activation hotkey: {} | F7: Mode, F8: Engine, F9: Quality, F10: Compact HUD, F11/C: FPS cap, Ctrl+Q: Quit | or use the Control Panel.",
            keycode_display_name(
                self.settings.activation_keycode,
                self.settings.activation_modifiers
            )
        );

        self.panel_window = Some(panel_window);
        self.overlay_window = Some(overlay_window);
        self.device = Some(device);
        self.queue = Some(queue);
        self.presenter = Some(presenter);
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => {
                let is_panel = self
                    .panel_window
                    .as_ref()
                    .map(|w| w.id() == id)
                    .unwrap_or(true);
                if is_panel {
                    event_loop.exit();
                }
            }
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                match event.logical_key {
                    Key::Named(NamedKey::Escape) => event_loop.exit(),
                    // Local fallback for the default activation binding when the
                    // global event tap is unavailable (debounced in the handler).
                    Key::Named(NamedKey::F6)
                        if self.settings.activation_keycode == 97
                            && self.settings.activation_modifiers == 0 =>
                    {
                        self.toggle_capture_hotkey();
                    }
                    Key::Named(NamedKey::F7) => self.cycle_mode(),
                    Key::Named(NamedKey::F8) => self.cycle_engine(),
                    Key::Named(NamedKey::F9) => self.cycle_quality(),
                    Key::Named(NamedKey::F10) => {
                        self.toggle_hud_compact();
                    }
                    Key::Named(NamedKey::F11) => {
                        self.toggle_cap_30fps();
                    }
                    Key::Character(ref c) if c.eq_ignore_ascii_case("c") => {
                        self.toggle_cap_30fps();
                    }
                    _ => {}
                }
            }
            WindowEvent::Resized(size) => {
                if let (Some(presenter), Some(overlay)) =
                    (&mut self.presenter, &self.overlay_window)
                {
                    if id == overlay.id() {
                        presenter.resize(
                            size.width,
                            size.height,
                            overlay::window_backing_scale(overlay),
                        );
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                let is_driver = self
                    .driver_window()
                    .map(|w| w.id() == id)
                    .unwrap_or(false);
                if !is_driver {
                    return;
                }

                // Pick up a newly recorded activation hotkey before dispatching.
                if let Some((keycode, modifiers)) = overlay::poll_recorded_hotkey() {
                    self.settings.activation_keycode = keycode;
                    self.settings.activation_modifiers = modifiers;
                    overlay::set_activation_hotkey(keycode, modifiers);
                    println!(
                        "Activation hotkey set to {}",
                        keycode_display_name(keycode, modifiers)
                    );
                }

                for hk in overlay::drain_global_hotkeys() {
                    match hk {
                        overlay::GlobalHotkey::ToggleOverlay => self.toggle_capture_hotkey(),
                        overlay::GlobalHotkey::CycleMode => self.cycle_mode(),
                        overlay::GlobalHotkey::ToggleNeural => self.cycle_engine(),
                        overlay::GlobalHotkey::CycleQuality => self.cycle_quality(),
                        overlay::GlobalHotkey::ToggleHudCompact => {
                            self.toggle_hud_compact();
                        }
                        overlay::GlobalHotkey::ToggleCap30 => self.toggle_cap_30fps(),
                        overlay::GlobalHotkey::Quit => {
                            event_loop.exit();
                            return;
                        }
                    }
                }

                // Countdown expiry -> capture whatever is frontmost now.
                if let Some(deadline) = self.countdown_deadline {
                    if Instant::now() >= deadline {
                        self.countdown_deadline = None;
                        self.start_capture_frontmost();
                    }
                }

                // Poll native Control Panel controls while idle / counting down.
                let panel_action = if let Some(panel) = &self.panel_window {
                    overlay::sync_control_panel(
                        panel,
                        self.capture.is_none(),
                        &self.settings,
                        self.engine,
                        self.engine_fallback(),
                        self.countdown_secs(),
                        self.capture.is_some(),
                    )
                } else {
                    None
                };
                if let Some(action) = panel_action {
                    self.handle_panel_action(action);
                }

                if self.capture.is_none() || self.framegen.is_none() {
                    if let Some(win) = self.driver_window() {
                        win.request_redraw();
                    }
                    return;
                }

                // Auto-hide overlay when another app is focused (Cmd+Tab), restore
                // when the captured app is frontmost, and keep bounds synced.
                if self.last_bounds_sync.elapsed() >= FOCUS_CHECK_INTERVAL {
                    let bounds = self.overlay_bounds();
                    let scale = self
                        .overlay_window
                        .as_ref()
                        .map(|w| overlay::window_backing_scale(w))
                        .unwrap_or(1.0);
                    let pixel_w = (bounds.2 * scale).round().max(1.0) as u32;
                    let pixel_h = (bounds.3 * scale).round().max(1.0) as u32;

                    if let Some(win) = &self.overlay_window {
                        overlay::sync_overlay_with_target(
                            win,
                            self.target_window_id,
                            self.target_pid,
                            bounds,
                            self.settings.fullscreen_scale,
                        );
                    }

                    // Crop the macOS titlebar / traffic-light buttons from the
                    // captured texture when a windowed game is upscaled to
                    // fullscreen. Uses the captured window's live bounds, which
                    // differ from `bounds` (the full primary screen) whenever
                    // `fullscreen_scale` is active.
                    let capture_bounds = self
                        .capture
                        .as_ref()
                        .map(|cap| cap.target_bounds())
                        .unwrap_or(bounds);
                    let (_, _, scr_w, scr_h) = overlay::primary_screen_bounds();
                    let is_windowed = capture_bounds.2 < scr_w - 2.0
                        || capture_bounds.3 < scr_h - 2.0;
                    if let Some(pres) = &mut self.presenter {
                        let crop_top = if self.settings.fullscreen_scale
                            && is_windowed
                            && capture_bounds.3 > 40.0
                        {
                            (28.0 / capture_bounds.3) as f32
                        } else {
                            0.0
                        };
                        pres.set_crop_top_uv(crop_top);
                    }

                    if (pixel_w, pixel_h) != self.last_overlay_pixels {
                        self.last_overlay_pixels = (pixel_w, pixel_h);
                        let mut cap_dims = None;
                        if let Some(cap) = &mut self.capture {
                            cap.update_size(pixel_w, pixel_h, 60);
                            cap_dims = Some(cap.capture_size());
                        }
                        if let Some(pres) = &mut self.presenter {
                            pres.resize(pixel_w, pixel_h, scale);
                        }
                        if let (Some(fg), Some((cap_w, cap_h))) =
                            (&mut self.framegen, cap_dims)
                        {
                            if let Err(e) = fg.resize(cap_w, cap_h) {
                                eprintln!(
                                    "[FrameGen] resize to {}x{} failed: {}; keeping previous size",
                                    cap_w, cap_h, e
                                );
                            } else {
                                fg.reset_history();
                            }
                        }
                    }
                    self.last_bounds_sync = Instant::now();
                }

                let (Some(capture), Some(fg), Some(presenter)) =
                    (&self.capture, &mut self.framegen, &mut self.presenter)
                else {
                    return;
                };

                // Report the actual SCStream delivery rate for the input FPS:
                // counting popped frames would under-report whenever the ring
                // buffers a source frame for a moment.
                self.stats
                    .sync_source_frames(capture.delivered_frames());

                let use_lanczos = matches!(self.settings.upscale_mode, UpscaleMode::Lanczos3);

                // Once two source frames are queued, a newer frame C has arrived
                // while `[A, B]` is still finishing. Waiting for the interpolation
                // clock here would let SCStream overflow and drop ~40% of frames,
                // so flush `[A, B]`'s pending generated slot immediately instead of
                // stalling. With <2 queued we still finish the segment in order.
                self.pacer.adjust_for_queue_depth(capture.queue_len());
                let backlogged = capture.queue_len() >= 2;
                if backlogged {
                    if let Some(decision) = self.pacer.force_pending_generated() {
                        let gen_start = Instant::now();
                        let tex = fg.generate(decision.t);
                        let gen_duration = gen_start.elapsed();
                        if presenter.present(tex, true, use_lanczos) {
                            self.stats.record_generated(gen_duration);
                        }
                        if let Some(snap) = self.stats.tick_hud(
                            self.settings.fg_mode.name(),
                            fg.engine,
                            fg.is_fallback(),
                            self.settings.fg_quality.name(),
                            self.settings.fps_cap > 0,
                            presenter.metalfx_active(),
                        ) {
                            update_hud_from_snapshot(
                                self.overlay_window.as_ref(),
                                &mut self.last_hud,
                                self.settings.hud_compact,
                                self.settings.show_hud,
                                snap,
                            );
                        }
                        // At most one present per RedrawRequested: let the next
                        // display-paced redraw pop/tick the following frame.
                        if let Some(win) = &self.overlay_window {
                            win.request_redraw();
                        }
                        return;
                    }
                }

                let pending_generated = self.pacer.has_pending_generated();
                if backlogged || !pending_generated {
                    // Pop the next captured frame right after presenting any forced
                    // generated frame, so the ring drains and never evicts source frames.
                    let min_interval = if self.settings.fps_cap > 0 {
                        1.0 / (self.settings.fps_cap as f64) * 0.92
                    } else {
                        0.0
                    };
                    while let Some(frame) = capture.pop_next_frame() {
                        let accept = self.settings.fps_cap == 0
                            || (frame.timestamp - self.last_capture_time >= min_interval);
                        if !accept {
                            continue;
                        }
                        self.last_capture_time = frame.timestamp;
                        fg.on_new_real_frame(&frame.texture);
                        self.pacer.on_source_frame(frame.timestamp);
                        break;
                    }
                }

                let now = self.start_time.elapsed().as_secs_f64();
                // When a next frame is already queued, never extrapolate past the
                // current endpoint (t <= 1.0); this removes prediction jitter.
                let next_queued = capture.queue_len() > 0;
                let decision = self.pacer.tick_with_next_available(now, next_queued);

                match decision.kind {
                    TickKind::Real => {
                        if let Some(tex) = fg.previous_frame() {
                            if presenter.present(tex, false, use_lanczos) {
                                self.stats.record_real();
                            }
                        }
                    }
                    TickKind::Current => {
                        if let Some(tex) = fg.current_frame() {
                            if presenter.present(tex, false, use_lanczos) {
                                self.stats.record_real();
                            }
                        }
                    }
                    TickKind::Generated => {
                        let gen_start = Instant::now();
                        let tex = fg.generate(decision.t);
                        let gen_duration = gen_start.elapsed();
                        if presenter.present(tex, true, use_lanczos) {
                            self.stats.record_generated(gen_duration);
                        }
                    }
                    TickKind::Skip => {
                        // Never sleep while captured frames are queued; drain them
                        // immediately so capture backpressure cannot build up.
                        if capture.queue_len() == 0 {
                            std::thread::sleep(Duration::from_millis(1));
                        }
                    }
                }

                if let Some(snap) = self.stats.tick_hud(
                    self.settings.fg_mode.name(),
                    fg.engine,
                    fg.is_fallback(),
                    self.settings.fg_quality.name(),
                    self.settings.fps_cap > 0,
                    presenter.metalfx_active(),
                ) {
                    update_hud_from_snapshot(
                        self.overlay_window.as_ref(),
                        &mut self.last_hud,
                        self.settings.hud_compact,
                        self.settings.show_hud,
                        snap,
                    );
                }

                if let Some(win) = self.driver_window() {
                    win.request_redraw();
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(win) = self.driver_window() {
            win.request_redraw();
        }
    }
}

fn update_hud_from_snapshot(
    overlay_window: Option<&Arc<Window>>,
    last_hud: &mut HudSnapshot,
    compact: bool,
    show_hud: bool,
    snap: HudSnapshot,
) {
    *last_hud = snap;
    if !show_hud {
        return;
    }
    let text = if compact {
        &last_hud.compact
    } else {
        &last_hud.expanded
    };
    if let Some(win) = overlay_window {
        win.set_title(text);
        overlay::update_hud_text(win, text, compact);
    }
}

fn main() {
    let filter_arg = std::env::args().nth(1);
    let settings = Settings::default();
    let event_loop = EventLoop::new().expect("Failed to create EventLoop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = FlowScaleApp::new(settings, filter_arg);
    event_loop.run_app(&mut app).expect("EventLoop error");
}
