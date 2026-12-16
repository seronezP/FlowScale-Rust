pub mod capture;
pub mod framegen;
pub mod neural;
pub mod overlay;
pub mod pacer;
pub mod presenter;
pub mod settings;
pub mod shaders;
pub mod telemetry;

use std::time::Instant;

use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice};
use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use winit::application::ApplicationHandler;
use winit::dpi::{LogicalPosition, LogicalSize};
use winit::event::{ElementState, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Window, WindowId, WindowLevel};

use crate::capture::ScreenCapture;
use crate::framegen::FrameGen;
use crate::overlay::{set_native_overlay, snap_to_sc_rect};
use crate::pacer::{PacerMath, TickKind};
use crate::presenter::Presenter;
use crate::settings::{FgMode, FgQuality, Settings};
use crate::telemetry::Telemetry;

struct FlowScaleApp {
    settings: Settings,
    filter_arg: Option<String>,
    window: Option<Window>,
    presenter: Option<Presenter>,
    capture: Option<ScreenCapture>,
    framegen: Option<FrameGen>,
    pacer: PacerMath,
    start_time: Instant,
    stats: Telemetry,
    overlay_mode: bool,
    split_screen: bool,
    cap_30fps: bool,
    target_window_id: u32,
    target_pid: i32,
    last_capture_time: f64,
    last_bounds_sync: Instant,
}

impl FlowScaleApp {
    fn new(settings: Settings, filter_arg: Option<String>) -> Self {
        let clamp_max = if settings.predictive { 1.04 } else { 1.0 };
        let factor = settings.fg_mode.factor();
        Self {
            settings,
            filter_arg,
            window: None,
            presenter: None,
            capture: None,
            framegen: None,
            pacer: PacerMath::new(clamp_max, factor),
            start_time: Instant::now(),
            stats: Telemetry::new(),
            overlay_mode: false,
            split_screen: false,
            cap_30fps: false,
            target_window_id: 0,
            target_pid: 0,
            last_capture_time: 0.0,
            last_bounds_sync: Instant::now(),
        }
    }

    fn rebuild_pacer(&mut self) {
        let clamp_max = if self.settings.predictive { 1.04 } else { 1.0 };
        self.pacer = PacerMath::new(clamp_max, self.settings.fg_mode.factor());
    }

    fn toggle_overlay_mode(&mut self) {
        let (Some(win), Some(cap)) = (&self.window, &self.capture) else {
            return;
        };
        self.overlay_mode = !self.overlay_mode;

        if self.overlay_mode {
            let (x, y, w, h) = cap.target_bounds();
            win.set_decorations(false);
            win.set_window_level(WindowLevel::AlwaysOnTop);
            win.set_outer_position(LogicalPosition::new(x, y));
            let _ = win.request_inner_size(LogicalSize::new(w, h));
            set_native_overlay(win, true);
            snap_to_sc_rect(win, x, y, w, h);
            println!(
                "Overlay Mode ON: snapping borderless topmost click-through overlay to ({:.0}, {:.0}) {}x{}",
                x, y, w, h
            );
            println!("Press Ctrl+C in terminal to stop overlay mode.");
        } else {
            set_native_overlay(win, false);
            win.set_decorations(true);
            win.set_window_level(WindowLevel::Normal);
            println!("Overlay Mode OFF: restored standard window.");
        }
    }
}

impl ApplicationHandler for FlowScaleApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }

        let windows = ScreenCapture::list_windows().expect("Failed to list macOS windows");

        println!("=== Available Windows ===");
        for (i, (_, info)) in windows.iter().enumerate() {
            println!(
                "[{}] ID={} | {} — '{}' ({}x{} at {:.0},{:.0})",
                i,
                info.window_id,
                info.app_name,
                info.title,
                info.width,
                info.height,
                info.x,
                info.y
            );
        }

        let filter = self.filter_arg.as_deref().map(|s| s.to_lowercase());
        let (target_win, target_info) = windows
            .into_iter()
            .find(|(_, info)| {
                if matches!(
                    info.app_name.as_str(),
                    "flowscale-macos" | "Finder" | "Zed" | "Terminal" | "Spotlight" | "Dock" | "Window Server" | "Центр уведомлений" | "Control Center"
                ) || info.width < 300 || info.height < 200 {
                    return false;
                }
                if let Some(ref f) = filter {
                    info.app_name.to_lowercase().contains(f)
                        || info.title.to_lowercase().contains(f)
                        || info.window_id.to_string() == *f
                } else {
                    true
                }
            })
            .expect("No suitable target window found");
        let label = format!("{} — {}", target_info.app_name, target_info.title);
        self.target_window_id = target_info.window_id;
        self.target_pid = target_info.owner_pid;
        println!(
            "Capturing: {} ({}x{}) | Hotkeys: [F6: Overlay, F7: Mode, F8: Engine, F9: Quality, F10: Split, Ctrl+Q: Quit]",
            label, target_info.width, target_info.height
        );

        let attrs = Window::default_attributes()
            .with_title(format!("FlowScale-macOS | {}", label))
            .with_inner_size(LogicalSize::new(target_info.width, target_info.height))
            .with_decorations(!self.overlay_mode);
        let window = event_loop
            .create_window(attrs)
            .expect("Failed to create window");

        let scale = window.scale_factor();
        let pixel_w = (target_info.width as f64 * scale).round() as u32;
        let pixel_h = (target_info.height as f64 * scale).round() as u32;

        let device = MTLCreateSystemDefaultDevice().expect("No Metal device");
        let queue = device.newCommandQueue().expect("No Metal command queue");

        let presenter =
            Presenter::new(&window, &device, queue.clone()).expect("Failed to init Presenter");
        let framegen = FrameGen::new(
            device.clone(),
            queue,
            pixel_w,
            pixel_h,
            self.settings.fg_quality,
            self.settings.artifact_suppression,
        )
        .expect("Failed to init FrameGen");

        let capture = ScreenCapture::start(device, target_win, pixel_w, pixel_h, 60)
            .expect("Failed to start ScreenCaptureKit");

        overlay::start_global_hotkeys();
        window.request_redraw();
        self.window = Some(window);
        self.presenter = Some(presenter);
        self.framegen = Some(framegen);
        self.capture = Some(capture);
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                match event.logical_key {
                    Key::Named(NamedKey::Escape) => event_loop.exit(),
                    Key::Named(NamedKey::F6) => {
                        self.toggle_overlay_mode();
                    }
                    Key::Named(NamedKey::F7) => {
                        self.settings.fg_mode = match self.settings.fg_mode {
                            FgMode::Off => FgMode::X2,
                            FgMode::X2 => FgMode::X3,
                            FgMode::X3 => FgMode::X4,
                            FgMode::X4 => FgMode::Off,
                        };
                        self.rebuild_pacer();
                    }
                    Key::Named(NamedKey::F8) => {
                        if let Some(fg) = &mut self.framegen {
                            fg.use_neural = !fg.use_neural;
                        }
                    }
                    Key::Named(NamedKey::F9) => {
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
                    }
                    Key::Named(NamedKey::F10) => {
                        self.split_screen = !self.split_screen;
                    }
                    Key::Character(ref c) if c.eq_ignore_ascii_case("c") => {
                        self.cap_30fps = !self.cap_30fps;
                        self.rebuild_pacer();
                    }
                    _ => {}
                }
            }
            WindowEvent::Resized(size) => {
                if let (Some(presenter), Some(win)) = (&mut self.presenter, &self.window) {
                    presenter.resize(size.width, size.height, win.scale_factor());
                }
            }
            WindowEvent::RedrawRequested => {
                for hk in overlay::drain_global_hotkeys() {
                    match hk {
                        overlay::GlobalHotkey::ToggleOverlay => self.toggle_overlay_mode(),
                        overlay::GlobalHotkey::CycleMode => {
                            self.settings.fg_mode = match self.settings.fg_mode {
                                FgMode::Off => FgMode::X2,
                                FgMode::X2 => FgMode::X3,
                                FgMode::X3 => FgMode::X4,
                                FgMode::X4 => FgMode::Off,
                            };
                            self.rebuild_pacer();
                        }
                        overlay::GlobalHotkey::ToggleNeural => {
                            if let Some(fg) = &mut self.framegen {
                                fg.use_neural = !fg.use_neural;
                            }
                        }
                        overlay::GlobalHotkey::CycleQuality => {
                            self.settings.fg_quality = match self.settings.fg_quality {
                                FgQuality::Performance => FgQuality::Balanced,
                                FgQuality::Balanced => FgQuality::Quality,
                                FgQuality::Quality => FgQuality::Performance,
                            };
                            if let Some(fg) = &mut self.framegen {
                                fg.apply_settings(self.settings.fg_quality, self.settings.artifact_suppression);
                            }
                        }
                        overlay::GlobalHotkey::ToggleSplit => {
                            self.split_screen = !self.split_screen;
                        }
                        overlay::GlobalHotkey::Quit => {
                            event_loop.exit();
                            return;
                        }
                    }
                }
                let (Some(capture), Some(fg), Some(presenter)) =
                    (&self.capture, &mut self.framegen, &self.presenter)
                else {
                    return;
                };

                if self.overlay_mode && self.last_bounds_sync.elapsed().as_millis() >= 33 {
                    if let (Some(win), Some(capture)) = (&self.window, &self.capture) {
                        let (x, y, w, h) = capture.target_bounds();
                        overlay::sync_overlay_with_target(
                            win,
                            self.target_window_id,
                            self.target_pid,
                            (x, y, w, h),
                        );
                    }
                    self.last_bounds_sync = Instant::now();
                }

                if let Some(frame) = capture.take_latest() {
                    let accept =
                        !self.cap_30fps || (frame.timestamp - self.last_capture_time >= 0.031);
                    if accept {
                        self.last_capture_time = frame.timestamp;
                        fg.on_new_real_frame(&frame.texture);
                        self.pacer.on_source_frame(frame.timestamp);
                        self.stats.record_capture();
                    }
                }

                let now = self.start_time.elapsed().as_secs_f64();
                let split_x = if self.split_screen { 0.5 } else { 0.0 };
                let decision = self.pacer.tick(now);

                match decision.kind {
                    TickKind::Real => {
                        if let Some(tex) = fg.previous_frame() {
                            presenter.present(tex, tex, split_x, false);
                            self.stats.record_real();
                        }
                    }
                    TickKind::Current => {
                        if let Some(tex) = fg.current_frame() {
                            presenter.present(tex, tex, split_x, false);
                            self.stats.record_real();
                        }
                    }
                    TickKind::Generated => {
                        let gen_start = Instant::now();
                        let tex = fg.generate(decision.t);
                        let gen_duration = gen_start.elapsed();
                        presenter.present(tex, tex, split_x, true);
                        self.stats.record_generated(gen_duration);
                    }
                    TickKind::Skip => { std::thread::sleep(std::time::Duration::from_millis(1)); }
                }

                if let Some(hud_str) = self.stats.tick_hud(
                    self.settings.fg_mode.name(),
                    fg.use_neural,
                    self.settings.fg_quality.name(),
                    self.cap_30fps,
                    self.split_screen,
                ) {
                    if let Some(win) = &self.window {
                        win.set_title(&hud_str);
                        if self.overlay_mode {
                            overlay::update_hud_text(win, &hud_str);
                        }
                    }
                }

                if let Some(win) = &self.window {
                    win.request_redraw();
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(win) = &self.window {
            win.request_redraw();
        }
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
