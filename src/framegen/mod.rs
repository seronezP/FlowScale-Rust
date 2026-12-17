//! Frame-generation orchestrator.
//!
//! `FrameGen` owns the engine choice: Apple VideoToolbox low-latency
//! interpolation (`VT`), the classic 5-pass Metal optical-flow pipeline
//! (`CLASSIC`), or the native FlowMaskLite network (`NEURAL`). It delegates
//! all Metal work to the selected engine and handles runtime fallbacks.

pub mod classic;
pub mod pacer;
pub mod videotoolbox;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLCommandQueue, MTLDevice, MTLTexture};

use crate::app::settings::{EngineKind, FgQuality};
use crate::neural::NeuralFlowGen;

use classic::ClassicFlowGen;
use videotoolbox::VtFrameGen;

static VT_SUPPORT_LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Probes `VTLowLatencyFrameInterpolationConfiguration::isSupported()` and logs
/// the startup status line exactly once.
pub fn log_vt_support() -> bool {
    let supported = VtFrameGen::is_supported();
    if !VT_SUPPORT_LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        println!(
            "[FrameGen] Apple VideoToolbox Low-Latency FI supported: {}",
            supported
        );
    }
    supported
}

pub struct FrameGen {
    classic: ClassicFlowGen,
    neural: Option<NeuralFlowGen>,
    vt: Option<VtFrameGen>,
    /// User-selected engine. Always one of `VT`, `CLASSIC`, `NEURAL`; an
    /// unavailable selected engine falls back internally to `CLASSIC` without
    /// changing this value (HUD shows `VT*` / `NEURAL*`).
    pub engine: EngineKind,
    vt_failed: bool,
    pub gpu_time_ms: Option<f32>,
}

impl FrameGen {
    pub fn new(
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        src_w: u32,
        src_h: u32,
        quality: FgQuality,
        artifact_sup: f32,
    ) -> Result<Self, String> {
        let classic = ClassicFlowGen::new(
            device.clone(),
            queue.clone(),
            src_w,
            src_h,
            quality,
            artifact_sup,
        )?;

        let vt_supported = log_vt_support();
        let vt = if vt_supported {
            match VtFrameGen::new(device.clone(), queue.clone(), src_w, src_h) {
                Ok(v) => Some(v),
                Err(e) => {
                    let msg = format!(
                        "VT engine unavailable ({}); falling back internally to CLASSIC optical flow (badge VT*).",
                        e
                    );
                    eprintln!("{}", msg);
                    println!("{}", msg);
                    None
                }
            }
        } else {
            let msg = "VT engine unsupported on this macOS version (VTLowLatencyFrameInterpolationConfiguration::isSupported() == false); falling back internally to CLASSIC optical flow (badge VT*)."
                .to_string();
            eprintln!("{}", msg);
            println!("{}", msg);
            None
        };

        // Never fall back silently: log why the neural engine is unavailable
        // (missing weights file, invalid FSNW header, Metal PSO failure, ...).
        let mut neural = match NeuralFlowGen::try_load(&device, queue, src_w, src_h, 0.75) {
            Ok(n) => Some(n),
            Err(e) => {
                eprintln!(
                    "NEURAL engine unavailable ({}); falling back internally to CLASSIC optical flow (badge NEURAL*).",
                    e
                );
                None
            }
        };
        if let Some(n) = &mut neural {
            n.performance_mode = quality == FgQuality::Performance;
        }

        Ok(Self {
            classic,
            neural,
            vt,
            // VT is always the default selected mode; unsupported macOS falls
            // back internally to CLASSIC while keeping the VT badge visible.
            engine: EngineKind::Vt,
            vt_failed: false,
            gpu_time_ms: None,
        })
    }

    /// Actual backend used for dispatch after resolving unavailable engines to
    /// `CLASSIC`.
    pub fn effective_engine(&self) -> EngineKind {
        match self.engine {
            EngineKind::Vt if self.vt.is_some() && !self.vt_failed => EngineKind::Vt,
            EngineKind::Neural if self.neural.is_some() => EngineKind::Neural,
            EngineKind::Classic => EngineKind::Classic,
            _ => EngineKind::Classic,
        }
    }

    /// True when the selected engine is unavailable and `CLASSIC` is running
    /// internally in its place.
    pub fn is_fallback(&self) -> bool {
        self.effective_engine() != self.engine
    }

    /// HUD/Control Panel badge: `VT`, `VT*`, `CLASSIC`, `NEURAL`, `NEURAL*`.
    pub fn engine_badge(&self) -> &'static str {
        self.engine.badge(self.is_fallback())
    }

    /// Selects an engine. All three modes remain selectable; unavailable modes
    /// stay selected in the UI and fall back internally to `CLASSIC`.
    /// Switching to VT resets its history so stale frames are never interpolated.
    pub fn set_engine(&mut self, engine: EngineKind) -> EngineKind {
        if engine != self.engine {
            if engine == EngineKind::Vt {
                if let Some(vt) = &mut self.vt {
                    vt.reset_history();
                }
                self.vt_failed = false;
            }
            println!("Engine -> {}", engine.name());
            let unavailable = match engine {
                EngineKind::Vt => self.vt.is_none(),
                EngineKind::Neural => self.neural.is_none(),
                EngineKind::Classic => false,
            };
            if unavailable {
                eprintln!(
                    "{} engine unavailable; using CLASSIC optical flow internally (badge {}).",
                    engine.name(),
                    engine.badge(true)
                );
            }
        }
        self.engine = engine;
        engine
    }

    /// F8 cycle through all three modes: `VT -> CLASSIC -> NEURAL -> VT`.
    pub fn cycle_engine(&mut self) -> EngineKind {
        let next = self.engine.next();
        self.set_engine(next)
    }

    pub fn apply_settings(&mut self, quality: FgQuality, artifact_sup: f32) {
        self.classic.apply_settings(quality, artifact_sup);
        if let Some(n) = &mut self.neural {
            n.performance_mode = quality == FgQuality::Performance;
        }
    }

    /// Resizes every backend to a new captured source resolution (e.g. the
    /// target game entering exclusive fullscreen at `1280x800` / `1440x900`).
    ///
    /// `ClassicFlowGen` and `NeuralFlowGen` reallocate only their
    /// resolution-bound textures, reusing compiled pipeline states. The VT
    /// engine binds its frame size when its VideoToolbox session starts, so it
    /// is rebuilt; if that fails (e.g. odd dimensions) VT falls back internally
    /// to CLASSIC without changing the selected engine, matching the existing
    /// initialization behavior. History is reset so stale frames from the old
    /// resolution are never blended with the new one.
    pub fn resize(&mut self, width: u32, height: u32) -> Result<(), String> {
        let w = width.max(1);
        let h = height.max(1);
        if (w, h) == (self.width(), self.height()) {
            return Ok(());
        }

        self.classic.resize(w, h)?;

        if let Some(neural) = &mut self.neural {
            if let Err(e) = neural.resize(w, h) {
                eprintln!(
                    "NEURAL resize failed ({}x{}: {}); falling back internally to CLASSIC optical flow (badge NEURAL*).",
                    w, h, e
                );
                self.neural = None;
            }
        }

        if let Some(mut vt) = self.vt.take() {
            match vt.resize(w, h) {
                Ok(()) => {
                    self.vt = Some(vt);
                    self.vt_failed = false;
                }
                Err(e) => {
                    eprintln!(
                        "VT resize failed ({}x{}: {}); falling back internally to CLASSIC optical flow (badge VT*).",
                        w, h, e
                    );
                    self.vt_failed = true;
                }
            }
        }

        self.reset_history();
        println!("[FrameGen] resized -> {}x{}", w, h);
        Ok(())
    }

    pub fn reset_history(&mut self) {
        self.classic.reset_history();
        if let Some(vt) = &mut self.vt {
            vt.reset_history();
        }
        if let Some(n) = &mut self.neural {
            n.invalidate_pyramid();
        }
    }

    pub fn ready(&self) -> bool {
        self.classic.ready()
    }

    pub fn width(&self) -> u32 {
        self.classic.width()
    }

    pub fn height(&self) -> u32 {
        self.classic.height()
    }

    pub fn previous_frame(&self) -> Option<&ProtocolObject<dyn MTLTexture>> {
        self.classic.previous_frame()
    }

    pub fn current_frame(&self) -> Option<&ProtocolObject<dyn MTLTexture>> {
        self.classic.current_frame()
    }

    pub fn last_output(&self) -> Option<&ProtocolObject<dyn MTLTexture>> {
        match self.effective_engine() {
            EngineKind::Vt => self.vt.as_ref().and_then(|v| v.last_output()),
            _ => self.classic.last_output(),
        }
    }

    /// Submits a new real frame to the GPU.
    ///
    /// `ClassicFlowGen` always owns the displayed real-frame history. VT uses
    /// the original captured texture directly for its 420f conversion, while
    /// the neural engine consumes the copied `prev_tex` / `cur_tex` pair.
    pub fn on_new_real_frame(&mut self, src_rgba: &ProtocolObject<dyn MTLTexture>) {
        match self.effective_engine() {
            EngineKind::Vt => {
                self.classic.copy_real_frame(src_rgba);
                if let Some(n) = &mut self.neural {
                    n.invalidate_pyramid();
                }
                let result = match &mut self.vt {
                    Some(vt) => vt.on_new_real_frame(src_rgba),
                    None => Err("VT engine missing".to_string()),
                };
                if let Err(e) = result {
                    eprintln!(
                        "VT frame conversion failed ({}); falling back internally to CLASSIC optical flow (badge VT*).",
                        e
                    );
                    self.vt_failed = true;
                    // The copied frame did not build classic pyramids; restart
                    // classic's real-frame history with this frame.
                    self.classic.reset_history();
                    self.classic.on_new_real_frame(src_rgba);
                }
            }
            EngineKind::Neural => {
                self.classic.copy_real_frame(src_rgba);
                if let Some(n) = &mut self.neural {
                    n.invalidate_pyramid();
                }
            }
            EngineKind::Classic => {
                self.classic.on_new_real_frame(src_rgba);
                if let Some(n) = &mut self.neural {
                    n.invalidate_pyramid();
                }
            }
        }
    }

    /// Synthesizes an intermediate frame at position t [0.0..1.04] and returns the output texture.
    pub fn generate(&mut self, t: f64) -> &ProtocolObject<dyn MTLTexture> {
        match self.effective_engine() {
            EngineKind::Classic => {
                if !self.classic.ready() {
                    return self.classic.cur_tex();
                }
                self.classic.generate(t)
            }
            EngineKind::Neural => {
                if !self.classic.ready() {
                    return self.classic.cur_tex();
                }
                if let Some(neural) = &mut self.neural {
                    let out =
                        neural.generate(self.classic.prev_tex(), self.classic.cur_tex(), t);
                    self.classic.mark_output();
                    return out;
                }
                self.classic.cur_tex()
            }
            EngineKind::Vt => {
                if !self.classic.ready() {
                    return self.classic.cur_tex();
                }
                let vt_ready = self.vt.as_ref().is_some_and(|v| v.ready());
                if vt_ready {
                    if let Some(vt) = &mut self.vt {
                        if let Some(out) = vt.generate(t as f32) {
                            self.classic.mark_output();
                            return out;
                        }
                    }
                    eprintln!(
                        "VT generate failed; falling back internally to CLASSIC optical flow (badge VT*, rebuilds on next frame)."
                    );
                    self.vt_failed = true;
                }
                // Either VT is building its first pair after an engine switch or
                // it just failed; show the current real frame in both cases.
                self.classic.cur_tex()
            }
        }
    }

    /// Synthesizes an intermediate frame at t and returns (generated_tex, prev_tex) for split-screen comparison
    pub fn generate_pair(
        &mut self,
        t: f64,
    ) -> (
        &ProtocolObject<dyn MTLTexture>,
        &ProtocolObject<dyn MTLTexture>,
    ) {
        match self.effective_engine() {
            EngineKind::Vt => {
                if self.classic.ready() {
                    let vt_ready = self.vt.as_ref().is_some_and(|v| v.ready());
                    if vt_ready {
                        if let Some(vt) = &mut self.vt {
                            if let Some(out) = vt.generate(t as f32) {
                                self.classic.mark_output();
                                return (out, self.classic.prev_tex());
                            }
                        }
                        eprintln!(
                            "VT generate failed; falling back internally to CLASSIC optical flow (badge VT*, rebuilds on next frame)."
                        );
                        self.vt_failed = true;
                        return (self.classic.cur_tex(), self.classic.prev_tex());
                    }
                }
                let tex = self.classic.cur_tex();
                (tex, tex)
            }
            EngineKind::Neural => {
                if !self.classic.ready() {
                    let tex = self.classic.cur_tex();
                    return (tex, tex);
                }
                if let Some(neural) = &mut self.neural {
                    let out =
                        neural.generate(self.classic.prev_tex(), self.classic.cur_tex(), t);
                    self.classic.mark_output();
                    return (out, self.classic.prev_tex());
                }
                (self.classic.cur_tex(), self.classic.cur_tex())
            }
            EngineKind::Classic => {
                if !self.classic.ready() {
                    let tex = self.classic.generate(t);
                    return (tex, tex);
                }
                let _ = self.classic.generate(t);
                (self.classic.out_tex(), self.classic.prev_tex())
            }
        }
    }

    pub fn gpu_time_ms(&self) -> Option<f32> {
        self.gpu_time_ms
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::framegen::classic::make_texture;
    use objc2_metal::{MTLCreateSystemDefaultDevice, MTLPixelFormat};

    #[test]
    fn test_framegen_gpu_pipeline_smoke() {
        let device = MTLCreateSystemDefaultDevice().expect("No Metal device");
        let queue = device.newCommandQueue().expect("No CommandQueue");

        let mut fg = FrameGen::new(device.clone(), queue, 256, 144, FgQuality::Balanced, 0.5)
            .expect("FrameGen::new failed");

        let frame1 = make_texture(&device, 256, 144, MTLPixelFormat::BGRA8Unorm).unwrap();
        let frame2 = make_texture(&device, 256, 144, MTLPixelFormat::BGRA8Unorm).unwrap();

        fg.on_new_real_frame(&frame1);
        assert!(!fg.ready());

        fg.on_new_real_frame(&frame2);
        assert!(fg.ready());

        let out = fg.generate(0.5);
        assert_eq!(out.width(), 256);
        assert_eq!(out.height(), 144);
    }

    #[test]
    fn test_engine_cycle_always_visits_all_three_modes() {
        let device = MTLCreateSystemDefaultDevice().expect("No Metal device");
        let queue = device.newCommandQueue().expect("No CommandQueue");
        let mut fg = FrameGen::new(device, queue, 256, 144, FgQuality::Performance, 0.45)
            .expect("FrameGen::new failed");

        assert_eq!(fg.engine, EngineKind::Vt);
        assert_eq!(fg.cycle_engine(), EngineKind::Classic);
        assert_eq!(fg.cycle_engine(), EngineKind::Neural);
        assert_eq!(fg.cycle_engine(), EngineKind::Vt);
    }

    #[test]
    fn test_vt_unavailable_falls_back_to_classic_without_losing_badge() {
        let device = MTLCreateSystemDefaultDevice().expect("No Metal device");
        let queue = device.newCommandQueue().expect("No CommandQueue");
        // Odd dimensions make VtFrameGen::new fail, exercising the internal
        // CLASSIC fallback while the selected mode stays VT.
        let mut fg = FrameGen::new(device.clone(), queue, 257, 145, FgQuality::Performance, 0.45)
            .expect("FrameGen::new failed");

        assert_eq!(fg.engine, EngineKind::Vt);
        assert!(fg.is_fallback());
        assert_eq!(fg.effective_engine(), EngineKind::Classic);
        assert_eq!(fg.engine_badge(), "VT*");

        let frame1 = make_texture(&device, 257, 145, MTLPixelFormat::BGRA8Unorm).unwrap();
        let frame2 = make_texture(&device, 257, 145, MTLPixelFormat::BGRA8Unorm).unwrap();
        fg.on_new_real_frame(&frame1);
        fg.on_new_real_frame(&frame2);
        assert!(fg.ready());
        let out = fg.generate(0.5);
        assert_eq!(out.width(), 257);
        assert_eq!(out.height(), 145);

        // F8 still cycles away from and back to VT even while fallback is active.
        assert_eq!(fg.cycle_engine(), EngineKind::Classic);
        assert_eq!(fg.cycle_engine(), EngineKind::Neural);
        let back = fg.cycle_engine();
        assert_eq!(back, EngineKind::Vt);
        if VtFrameGen::is_supported() {
            // Odd dimensions still cannot run VT, so the fallback badge remains.
            assert_eq!(fg.engine_badge(), "VT*");
        }
    }
}
