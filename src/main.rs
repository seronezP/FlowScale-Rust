pub mod capture;
pub mod framegen;
pub mod pacer;
pub mod presenter;
pub mod settings;
pub mod shaders;

use std::time::Instant;

use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Window, WindowId};

use crate::capture::ScreenCapture;
use crate::framegen::FrameGen;
use crate::pacer::{PacerMath, TickKind};
use crate::presenter::Presenter;
use crate::settings::{FgMode, FgQuality, Settings};

struct DebugStats {
    last_update: Instant,
    captured_frames: u32,
    presented_real: u32,
    presented_gen: u32,
    target_label: String,
}

impl DebugStats {
    fn new(target_label: String) -> Self {
        Self {
            last_update: Instant::now(),
            captured_frames: 0,
            presented_real: 0,
            presented_gen: 0,
            target_label,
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
    stats: Option<DebugStats>,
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
            stats: None,
        }
    }

    fn rebuild_pacer(&mut self) {
        let clamp_max = if self.settings.predictive { 1.04 } else { 1.0 };
        self.pacer = PacerMath::new(clamp_max, self.settings.fg_mode.factor());
    }
}

impl ApplicationHandler for FlowScaleApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }

        let windows = ScreenCapture::list_windows().expect("Failed to list macOS windows");

        println!("=== Available windows for capture ===");
        for (i, (_, info)) in windows.iter().enumerate() {
            println!(
                "[{}] ID={} | {} — '{}' ({}x{})",
                i, info.window_id, info.app_name, info.title, info.width, info.height
            );
        }

        let filter = self.filter_arg.as_deref().map(|s| s.to_lowercase());
        let (target_win, target_info) = windows
            .into_iter()
            .find(|(_, info)| {
                if info.app_name.contains("flowscale")
                    || info.app_name.contains("Terminal")
                    || info.app_name.contains("Zed")
                {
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
            .expect(
                "No suitable window found (open a browser/game or specify a name via argument)",
            );

        let label = format!("{} — {}", target_info.app_name, target_info.title);
        println!(
            "Captured window: {} ({}x{})",
            label, target_info.width, target_info.height
        );

        let attrs = Window::default_attributes()
            .with_title(format!(
                "FlowScale-macOS | {} | [Space: Mode, Q: Quality]",
                label
            ))
            .with_inner_size(LogicalSize::new(target_info.width, target_info.height));
        let window = event_loop
            .create_window(attrs)
            .expect("Failed to create window");

        let device = MTLCreateSystemDefaultDevice().expect("No Metal device");
        let queue = device.newCommandQueue().expect("No Metal command queue");

        let presenter =
            Presenter::new(&window, &device, queue.clone()).expect("Failed to init Presenter");
        let framegen = FrameGen::new(
            device.clone(),
            queue,
            target_info.width,
            target_info.height,
            self.settings.fg_quality,
            self.settings.artifact_suppression,
        )
        .expect("Failed to init FrameGen");

        let capture = ScreenCapture::start(
            device,
            &target_win,
            target_info.width,
            target_info.height,
            60,
        )
        .expect("Failed to start ScreenCaptureKit");

        window.request_redraw();
        self.window = Some(window);
        self.presenter = Some(presenter);
        self.framegen = Some(framegen);
        self.capture = Some(capture);
        self.stats = Some(DebugStats::new(label));
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                match event.logical_key {
                    Key::Named(NamedKey::Escape) => event_loop.exit(),
                    Key::Named(NamedKey::Space) => {
                        self.settings.fg_mode = match self.settings.fg_mode {
                            FgMode::Off => FgMode::X2,
                            FgMode::X2 => FgMode::X3,
                            FgMode::X3 => FgMode::X4,
                            FgMode::X4 => FgMode::Off,
                        };
                        self.rebuild_pacer();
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
                if let Some(presenter) = &mut self.presenter {
                    presenter.resize(size.width, size.height);
                }
            }
            WindowEvent::RedrawRequested => {
                let (Some(capture), Some(fg), Some(presenter), Some(stats)) = (
                    &self.capture,
                    &mut self.framegen,
                    &self.presenter,
                    &mut self.stats,
                ) else {
                    return;
                };

                if let Some(frame) = capture.take_latest() {
                    fg.on_new_real_frame(&frame.texture);
                    self.pacer.on_source_frame(frame.timestamp);
                    stats.captured_frames += 1;
                }

                let now = self.start_time.elapsed().as_secs_f64();
                let decision = self.pacer.tick(now);
                match decision.kind {
                    TickKind::Real => {
                        if let Some(tex) = fg.previous_frame() {
                            presenter.present(tex);
                            stats.presented_real += 1;
                        }
                    }
                    TickKind::Current => {
                        if let Some(tex) = fg.current_frame() {
                            presenter.present(tex);
                            stats.presented_real += 1;
                        }
                    }
                    TickKind::Generated => {
                        let tex = fg.generate(decision.t);
                        presenter.present(tex);
                        stats.presented_gen += 1;
                    }
                    TickKind::Skip => {}
                }

                let elapsed = stats.last_update.elapsed().as_secs_f64();
                if elapsed >= 0.5 {
                    let cap_fps = stats.captured_frames as f64 / elapsed;
                    let total_out = (stats.presented_real + stats.presented_gen) as f64 / elapsed;
                    let gen_fps = stats.presented_gen as f64 / elapsed;
                    if let Some(win) = &self.window {
                        win.set_title(&format!(
                            "FlowScale [{} | {}] | In: {:.1} FPS -> Out: {:.1} FPS (Gen: +{:.1}) | {}",
                            self.settings.fg_mode.name(),
                            self.settings.fg_quality.name(),
                            cap_fps,
                            total_out,
                            gen_fps,
                            stats.target_label
                        ));
                    }
                    stats.captured_frames = 0;
                    stats.presented_real = 0;
                    stats.presented_gen = 0;
                    stats.last_update = Instant::now();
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
