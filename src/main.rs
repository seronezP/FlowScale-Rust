pub mod capture;
pub mod framegen;
pub mod neural;
pub mod overlay;
pub mod pacer;
pub mod presenter;
pub mod settings;
pub mod shaders;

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
use crate::overlay::{set_native_overlay, snap_to_sc_rect, update_hud_text};
use crate::pacer::{PacerMath, TickKind};
use crate::presenter::Presenter;
use crate::settings::{FgMode, FgQuality, Settings};

struct DebugStats {
    last_update: Instant,
    captured_frames: u32,
    presented_real: u32,
    presented_gen: u32,
    last_in_fps: f32,
    last_out_fps: f32,
    last_gen_fps: f32,
    mode_factor: i32,
}

impl DebugStats {
    fn new() -> Self {
        Self {
            last_update: Instant::now(),
            captured_frames: 0,
            presented_real: 0,
            presented_gen: 0,
            last_in_fps: 0.0,
            last_out_fps: 0.0,
            last_gen_fps: 0.0,
            mode_factor: 1,
        }
    }
}

struct FlowScaleApp {
    settings: Settings,
    filter_arg: Option<String>,
    window: Option<Window>,
    presenter: Option<Presenter>,
    capture: Option<ScreenCapture>,
    framegen: Option<FrameGen>,
    pacer: PacerMath,
    start_time: Instant,
    stats: DebugStats,
    overlay_mode: bool,
    split_screen: bool,
    cap_30fps: bool,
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
            stats: DebugStats::new(),
            overlay_mode: false,
            split_screen: false,
            cap_30fps: false,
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
        println!(
            "Capturing: {} ({}x{}) | Hotkeys: [F: Overlay, Space: Mode, Q: Quality, V: Split, C: 30fps Cap]",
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
                    Key::Character(ref c) if c.eq_ignore_ascii_case("f") => {
                        self.toggle_overlay_mode();
                    }
                    Key::Character(ref c) if c.eq_ignore_ascii_case("v") => {
                        self.split_screen = !self.split_screen;
                    }
                    Key::Character(ref c) if c.eq_ignore_ascii_case("c") => {
                        self.cap_30fps = !self.cap_30fps;
                        self.rebuild_pacer();
                    }
                    Key::Named(NamedKey::Space) => {
                        self.settings.fg_mode = match self.settings.fg_mode {
                            FgMode::Off => FgMode::X2,
                            FgMode::X2 => FgMode::X3,
                            FgMode::X3 => FgMode::X4,
                            FgMode::X4 => FgMode::Neural,
                            FgMode::Neural => FgMode::Classic,
                            FgMode::Classic => FgMode::Off,
                        };
                        self.rebuild_pacer();
                        self.stats.mode_factor = self.settings.fg_mode.factor() as i32;
                    }
                    Key::Character(ref c) if c.eq_ignore_ascii_case("q") => {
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
                                FgMode::X4 => FgMode::Off, _ => FgMode::X2, _ => FgMode::X2,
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

                if self.overlay_mode && self.last_bounds_sync.elapsed().as_millis() >= 150 {
                    if let Some(win) = &self.window {
                        let (x, y, w, h) = capture.target_bounds();
                        win.set_outer_position(LogicalPosition::new(x, y));
                        let _ = win.request_inner_size(LogicalSize::new(w, h));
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
                        self.stats.captured_frames += 1;
                    }
                }

                let now = self.start_time.elapsed().as_secs_f64();
                let split_x = if self.split_screen { 0.5 } else { 0.0 };
                let decision = self.pacer.tick(now);

                match decision.kind {
                    TickKind::Real => {
                        if let Some(tex) = fg.previous_frame() {
                            presenter.present(tex, tex, split_x, false);
                            self.stats.presented_real += 1;
                        }
                    }
                    TickKind::Current => {
                        if let Some(tex) = fg.current_frame() {
                            presenter.present(tex, tex, split_x, false);
                            self.stats.presented_real += 1;
                        }
                    }
                    TickKind::Generated => {
                        let tex = fg.generate(decision.t);
                        presenter.present(tex, tex, split_x, true);
                        self.stats.presented_gen += 1;
                    }
                    TickKind::Skip => { std::thread::sleep(std::time::Duration::from_millis(1)); }
                }

                let elapsed = self.stats.last_update.elapsed().as_secs_f64();
                if elapsed >= 0.5 {
                    let cap_fps = self.stats.captured_frames as f64 / elapsed;
                    let total_out =
                        (self.stats.presented_real + self.stats.presented_gen) as f64 / elapsed;
                    let gen_fps = self.stats.presented_gen as f64 / elapsed;

                    if let Some(win) = &self.window {
                        let cap_tag = if self.cap_30fps { "30cap" } else { "uncap" };
                        let split_tag = if self.split_screen { " | SPLIT" } else { "" };
                        let hud_str = format!(
                            "FlowScale [{} | {} | {}{}] In: {:.1} -> Out: {:.1} FPS (Gen: +{:.1})",
                            self.settings.fg_mode.name(),
                            self.settings.fg_quality.name(),
                            cap_tag,
                            split_tag,
                            cap_fps,
                            total_out,
                            gen_fps,
                        );
                        win.set_title(&hud_str);
                        if self.overlay_mode {
                            overlay::update_hud_text(win, &hud_str);
                        }
                    }

                    self.stats.captured_frames = 0;
                    self.stats.presented_real = 0;
                    self.stats.presented_gen = 0;
                    self.stats.last_update = Instant::now();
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
