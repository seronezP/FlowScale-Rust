//! Frame-generation orchestrator.
//!
//! `FrameGen` owns the engine choice (`NeuralFlowGen` when available, classic 5-pass
//! optical flow otherwise) and delegates all Metal work to the selected engine.

pub mod classic;
pub mod pacer;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLCommandQueue, MTLDevice, MTLTexture};

use crate::neural::NeuralFlowGen;
use crate::app::settings::FgQuality;

use classic::ClassicFlowGen;

pub struct FrameGen {
    classic: ClassicFlowGen,
    neural: Option<NeuralFlowGen>,
    pub use_neural: bool,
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

        // Never fall back silently: log why the neural engine is unavailable
        // (missing weights file, invalid FSNW header, Metal PSO failure, ...).
        let mut neural = match NeuralFlowGen::try_load(&device, queue, src_w, src_h, 0.75) {
            Ok(n) => Some(n),
            Err(e) => {
                eprintln!(
                    "NEURAL engine unavailable ({}); falling back to CLASSIC optical flow.",
                    e
                );
                None
            }
        };
        if let Some(n) = &mut neural {
            n.performance_mode = quality == FgQuality::Performance;
        }
        let use_neural = neural.is_some();

        Ok(Self {
            classic,
            neural,
            use_neural,
            gpu_time_ms: None,
        })
    }

    pub fn apply_settings(&mut self, quality: FgQuality, artifact_sup: f32) {
        self.classic.apply_settings(quality, artifact_sup);
        if let Some(n) = &mut self.neural {
            n.performance_mode = quality == FgQuality::Performance;
        }
    }

    pub fn reset_history(&mut self) {
        self.classic.reset_history();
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
        self.classic.last_output()
    }

    /// Submits a new real frame to the GPU and invalidates the neural pyramid.
    ///
    /// When the neural engine is active the classic brightness pyramid and optical-flow passes
    /// are never consumed, so only the frame copy (plus ping-pong swap) is performed.
    pub fn on_new_real_frame(&mut self, src_rgba: &ProtocolObject<dyn MTLTexture>) {
        if self.use_neural {
            self.classic.copy_real_frame(src_rgba);
            if let Some(n) = &mut self.neural {
                n.invalidate_pyramid();
            }
            return;
        }

        self.classic.on_new_real_frame(src_rgba);
        if let Some(n) = &mut self.neural {
            n.invalidate_pyramid();
        }
    }

    /// Synthesizes an intermediate frame at position t [0.0..1.04] and returns the output texture.
    pub fn generate(&mut self, t: f64) -> &ProtocolObject<dyn MTLTexture> {
        if !self.classic.ready() {
            return self.classic.cur_tex();
        }

        if self.use_neural {
            // Disjoint borrows: `neural` (mut) and `classic` (immut) are separate fields.
            if let Some(neural) = &mut self.neural {
                let out = neural.generate(self.classic.prev_tex(), self.classic.cur_tex(), t);
                self.classic.mark_output();
                return out;
            }
        }

        self.classic.generate(t)
    }

    /// Synthesizes an intermediate frame at t and returns (generated_tex, prev_tex) for split-screen comparison
    pub fn generate_pair(
        &mut self,
        t: f64,
    ) -> (
        &ProtocolObject<dyn MTLTexture>,
        &ProtocolObject<dyn MTLTexture>,
    ) {
        if !self.classic.ready() {
            let tex = self.classic.generate(t);
            return (tex, tex);
        }

        // Main neural flow generation (original path)
        if self.use_neural {
            // Disjoint borrows: `neural` (mut) and `classic` (immut) are separate fields.
            if let Some(neural) = &mut self.neural {
                let out = neural.generate(self.classic.prev_tex(), self.classic.cur_tex(), t);
                self.classic.mark_output();
                return (out, self.classic.prev_tex());
            }
        }

        // Classic 5-pass optical flow fallback
        let _ = self.classic.generate(t);
        (self.classic.out_tex(), self.classic.prev_tex())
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
}
