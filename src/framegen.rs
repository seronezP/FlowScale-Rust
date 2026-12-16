use crate::neural::NeuralFlowGen;
use std::ffi::c_void;
use std::ptr::NonNull;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice, MTLOrigin, MTLPixelFormat,
    MTLSamplerAddressMode, MTLSamplerDescriptor, MTLSamplerMinMagFilter, MTLSamplerState, MTLSize,
    MTLTexture, MTLTextureDescriptor, MTLTextureUsage,
};

use crate::settings::FgQuality;
use crate::shaders::{
    compile_kernel, FgCb, DOWNSAMPLE2X_KERNEL, DOWNSAMPLE2X_SHADER, FLOW_COARSE_KERNEL,
    FLOW_COARSE_SHADER, FLOW_REFINE_KERNEL, FLOW_REFINE_SHADER, RGBA_TO_Y_KERNEL, RGBA_TO_Y_SHADER,
    WARP_BLEND_KERNEL, WARP_BLEND_SHADER,
};

struct YChain {
    rgba: Retained<ProtocolObject<dyn MTLTexture>>,
    half: Retained<ProtocolObject<dyn MTLTexture>>,
    quart: Retained<ProtocolObject<dyn MTLTexture>>,
}

pub struct FrameGen {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    w: u32,
    h: u32,
    gw: u32,
    gh: u32,

    a: YChain,
    b: YChain,
    has_prev: bool,
    has_cur: bool,
    has_output: bool,

    flow_a: Retained<ProtocolObject<dyn MTLTexture>>,
    flow_b: Retained<ProtocolObject<dyn MTLTexture>>,
    out: Retained<ProtocolObject<dyn MTLTexture>>,

    sam_point: Retained<ProtocolObject<dyn MTLSamplerState>>,
    sam_linear: Retained<ProtocolObject<dyn MTLSamplerState>>,

    pso_to_y: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pso_down2x: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pso_coarse: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pso_refine: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pso_blend: Retained<ProtocolObject<dyn MTLComputePipelineState>>,

    pub gpu_time_ms: Option<f32>,

    coarse_r: i32,
    refine_r: i32,
    grid_step: i32,
    use_refine: bool,
    tau: f32,
    k_occ: f32,
    clamp_frac: f32,

    neural: Option<NeuralFlowGen>,
    pub use_neural: bool,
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
        if src_w == 0 || src_h == 0 {
            return Err(format!("Invalid source dimensions: {}x{}", src_w, src_h));
        }

        let (coarse_r, refine_r, grid_step, use_refine) = quality.params();
        let sup = artifact_sup.clamp(0.0, 1.0);
        let clamp_frac = 0.020 + 0.060 * (1.0 - sup);
        let k_occ = 8.0 + 12.0 * sup;
        let tau = 0.10;

        let gw = ((src_w + grid_step as u32 - 1) / grid_step as u32).max(1);
        let gh = ((src_h + grid_step as u32 - 1) / grid_step as u32).max(1);

        let pso_to_y = make_pso(&device, RGBA_TO_Y_SHADER, RGBA_TO_Y_KERNEL)?;
        let pso_down2x = make_pso(&device, DOWNSAMPLE2X_SHADER, DOWNSAMPLE2X_KERNEL)?;
        let pso_coarse = make_pso(&device, FLOW_COARSE_SHADER, FLOW_COARSE_KERNEL)?;
        let pso_refine = make_pso(&device, FLOW_REFINE_SHADER, FLOW_REFINE_KERNEL)?;
        let pso_blend = make_pso(&device, WARP_BLEND_SHADER, WARP_BLEND_KERNEL)?;

        let sam_point = make_sampler(&device, false)?;
        let sam_linear = make_sampler(&device, true)?;

        let a = build_y_chain(&device, src_w, src_h)?;
        let b = build_y_chain(&device, src_w, src_h)?;

        let flow_a = make_texture(&device, gw, gh, MTLPixelFormat::RGBA16Float)?;
        let flow_b = make_texture(&device, gw, gh, MTLPixelFormat::RGBA16Float)?;
        let out = make_texture(&device, src_w, src_h, MTLPixelFormat::BGRA8Unorm)?;

        let mut neural = NeuralFlowGen::try_load(&device, queue.clone(), src_w, src_h, 0.5).ok();
        if let Some(n) = &mut neural {
            n.performance_mode = quality == FgQuality::Performance;
        }
        let use_neural = neural.is_some();

        Ok(Self {
            device,
            queue,
            w: src_w,
            h: src_h,
            gw,
            gh,
            a,
            b,
            has_prev: false,
            has_cur: false,
            has_output: false,
            flow_a,
            flow_b,
            out,
            sam_point,
            sam_linear,
            pso_to_y,
            pso_down2x,
            pso_coarse,
            pso_refine,
            pso_blend,
            coarse_r,
            refine_r,
            grid_step,
            use_refine,
            tau,
            k_occ,
            clamp_frac,
            neural,
            use_neural,
            gpu_time_ms: None,
        })
    }

    pub fn apply_settings(&mut self, quality: FgQuality, artifact_sup: f32) {
        let (coarse_r, refine_r, grid_step, use_refine) = quality.params();
        self.coarse_r = coarse_r;
        self.refine_r = refine_r;
        self.grid_step = grid_step;
        self.use_refine = use_refine;

        let sup = artifact_sup.clamp(0.0, 1.0);
        self.clamp_frac = 0.020 + 0.060 * (1.0 - sup);
        self.k_occ = 8.0 + 12.0 * sup;

        if let Some(n) = &mut self.neural {
            n.performance_mode = quality == FgQuality::Performance;
        }
    }

    pub fn reset_history(&mut self) {
        self.has_prev = false;
        self.has_cur = false;
        self.has_output = false;
    }

    pub fn ready(&self) -> bool {
        self.has_prev && self.has_cur
    }

    pub fn width(&self) -> u32 {
        self.w
    }

    pub fn height(&self) -> u32 {
        self.h
    }

    pub fn previous_frame(&self) -> Option<&ProtocolObject<dyn MTLTexture>> {
        if self.ready() {
            Some(&self.a.rgba)
        } else {
            None
        }
    }

    pub fn current_frame(&self) -> Option<&ProtocolObject<dyn MTLTexture>> {
        if self.has_cur {
            Some(&self.b.rgba)
        } else {
            None
        }
    }

    pub fn last_output(&self) -> Option<&ProtocolObject<dyn MTLTexture>> {
        if self.has_output {
            Some(&self.out)
        } else {
            None
        }
    }

    fn flow_clamp_px(&self) -> f32 {
        self.clamp_frac * (self.w.min(self.h) as f32)
    }

    /// Submits a new real frame to the GPU (copies into b.rgba, builds the brightness pyramid, and recomputes flow).
    pub fn on_new_real_frame(&mut self, src_rgba: &ProtocolObject<dyn MTLTexture>) {
        self.has_output = false;
        if self.has_cur {
            std::mem::swap(&mut self.a, &mut self.b);
            self.has_prev = true;
        }

        if let Some(n) = &mut self.neural {
            n.invalidate_pyramid();
        }

        let cmd = self
            .queue
            .commandBuffer()
            .expect("Failed to create MTLCommandBuffer");

        // 1. Copy the incoming texture into b.rgba via BlitCommandEncoder
        {
            let blit = cmd
                .blitCommandEncoder()
                .expect("Failed to create MTLBlitCommandEncoder");
            let origin = MTLOrigin { x: 0, y: 0, z: 0 };
            let size = MTLSize {
                width: self.w as usize,
                height: self.h as usize,
                depth: 1,
            };
            unsafe {
                blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                    src_rgba,
                    0,
                    0,
                    origin,
                    size,
                    &self.b.rgba,
                    0,
                    0,
                    origin,
                );
            }
            blit.endEncoding();
        }

        // 2. Compute the brightness pyramid (rgba -> half -> quart) and, if a pair exists, optical flow
        {
            let enc = cmd
                .computeCommandEncoder()
                .expect("Failed to create MTLComputeCommandEncoder");

            let half_w = (self.w / 2).max(1);
            let half_h = (self.h / 2).max(1);
            let quart_w = (half_w / 2).max(1);
            let quart_h = (half_h / 2).max(1);

            // rgba -> half
            let cb_to_y = FgCb {
                src_size: [self.w, self.h],
                dst_size: [half_w, half_h],
                ..Default::default()
            };
            dispatch_2d(
                &enc,
                &self.pso_to_y,
                &[Some(&self.b.rgba), Some(&self.b.half)],
                &[],
                &cb_to_y,
                half_w,
                half_h,
            );

            // half -> quart
            let cb_down = FgCb {
                src_size: [half_w, half_h],
                dst_size: [quart_w, quart_h],
                ..Default::default()
            };
            dispatch_2d(
                &enc,
                &self.pso_down2x,
                &[Some(&self.b.half), Some(&self.b.quart)],
                &[],
                &cb_down,
                quart_w,
                quart_h,
            );

            if self.has_prev {
                let cb_flow = FgCb {
                    src_size: [self.w, self.h],
                    dst_size: [self.gw, self.gh],
                    search_r: self.coarse_r,
                    refine_r: self.refine_r,
                    grid_step: self.grid_step,
                    flow_clamp: self.flow_clamp_px(),
                    ..Default::default()
                };

                // Coarse flow
                dispatch_2d(
                    &enc,
                    &self.pso_coarse,
                    &[Some(&self.a.quart), Some(&self.b.quart), Some(&self.flow_a)],
                    &[],
                    &cb_flow,
                    self.gw,
                    self.gh,
                );

                // Refine flow (or copy flow_a into flow_b on the Performance preset)
                if self.use_refine {
                    dispatch_2d(
                        &enc,
                        &self.pso_refine,
                        &[
                            Some(&self.a.half),
                            Some(&self.b.half),
                            Some(&self.flow_a),
                            Some(&self.flow_b),
                        ],
                        &[],
                        &cb_flow,
                        self.gw,
                        self.gh,
                    );
                }
            }

            enc.endEncoding();

            // If refine is disabled (Performance preset), copy flow_a -> flow_b via blit
            if self.has_prev && !self.use_refine {
                let blit = cmd.blitCommandEncoder().unwrap();
                let origin = MTLOrigin { x: 0, y: 0, z: 0 };
                let size = MTLSize {
                    width: self.gw as usize,
                    height: self.gh as usize,
                    depth: 1,
                };
                unsafe {
                    blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                        &self.flow_a,
                        0,
                        0,
                        origin,
                        size,
                        &self.flow_b,
                        0,
                        0,
                        origin,
                    );
                }
                blit.endEncoding();
            }
        }

        cmd.commit();
        self.has_cur = true;
    }

    /// Synthesizes an intermediate frame at position t [0.0..1.04] and returns the output texture `out`
    pub fn generate(&mut self, t: f64) -> &ProtocolObject<dyn MTLTexture> {
        if !self.ready() {
            return &self.b.rgba;
        }

        // Compute flow_clamp early so both neural and traditional paths can use it
        let flow_clamp_val = self.flow_clamp_px();

        if self.use_neural {
            if let Some(neural) = &mut self.neural {
                let out = neural.generate(&self.a.rgba, &self.b.rgba, t);
                self.has_output = true;
                return out;
            }
        }

        let cmd = self
            .queue
            .commandBuffer()
            .expect("Failed to create MTLCommandBuffer");
        let enc = cmd
            .computeCommandEncoder()
            .expect("Failed to create MTLComputeCommandEncoder");

        let cb = FgCb {
            src_size: [self.w, self.h],
            dst_size: [self.w, self.h],
            t_param: (t as f32).clamp(0.0, 1.04),
            tau: self.tau,
            k_occ: self.k_occ,
            flow_clamp: flow_clamp_val,
            grid_step: self.grid_step,
            ..Default::default()
        };

        dispatch_2d(
            &enc,
            &self.pso_blend,
            &[
                Some(&self.a.rgba),
                Some(&self.b.rgba),
                Some(&self.flow_b),
                Some(&self.out),
            ],
            &[Some(&self.sam_point), Some(&self.sam_linear)],
            &cb,
            self.w,
            self.h,
        );

        enc.endEncoding();
        cmd.commit();
        self.has_output = true;
        &self.out
    }

    /// Synthesizes an intermediate frame at t and returns (generated_tex, prev_tex) for split-screen comparison
    pub fn generate_pair(
        &mut self,
        t: f64,
    ) -> (
        &ProtocolObject<dyn MTLTexture>,
        &ProtocolObject<dyn MTLTexture>,
    ) {
        if !self.ready() {
            return (&self.b.rgba, &self.b.rgba);
        }
        // Main neural flow generation (original path)
        if self.use_neural {
            // Check if neural module is available once and handle all cases
            if let Some(ref mut neural) = self.neural {
                // Try main neural path
                let out = neural.generate(&self.a.rgba, &self.b.rgba, t);
                self.has_output = true;
                return (out, &self.a.rgba);
            }
            // If we're here, neural wasn't available or first attempt failed
            // Additional neural check before classic fallback (same neural, same call)
            if let Some(ref mut neural) = self.neural {
                let gen = neural.generate(&self.a.rgba, &self.b.rgba, t);
                self.has_output = true;
                return (gen, &self.a.rgba);
            }
            // Fallback to classic 5-pass optical flow
            let _ = self.generate(t);
            (&self.out, &self.a.rgba)
        } else {
            // Classic 5-pass optical flow when use_neural is false
            let _ = self.generate(t);
            (&self.out, &self.a.rgba)
        }
    }

    pub fn gpu_time_ms(&self) -> Option<f32> {
        self.gpu_time_ms
    }
}

fn make_pso(
    device: &ProtocolObject<dyn MTLDevice>,
    shader_src: &str,
    kernel_name: &str,
) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, String> {
    let func = compile_kernel(device, shader_src, kernel_name)?;
    device
        .newComputePipelineStateWithFunction_error(&func)
        .map_err(|e| format!("Failed to create compute PSO '{}': {:?}", kernel_name, e))
}

fn make_texture(
    device: &ProtocolObject<dyn MTLDevice>,
    w: u32,
    h: u32,
    format: MTLPixelFormat,
) -> Result<Retained<ProtocolObject<dyn MTLTexture>>, String> {
    let desc = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            format,
            w.max(1) as usize,
            h.max(1) as usize,
            false,
        )
    };
    desc.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
    device
        .newTextureWithDescriptor(&desc)
        .ok_or_else(|| format!("Failed to allocate {}x{} Metal texture", w, h))
}

fn build_y_chain(device: &ProtocolObject<dyn MTLDevice>, w: u32, h: u32) -> Result<YChain, String> {
    let half_w = (w / 2).max(1);
    let half_h = (h / 2).max(1);
    let quart_w = (half_w / 2).max(1);
    let quart_h = (half_h / 2).max(1);

    Ok(YChain {
        rgba: make_texture(device, w, h, MTLPixelFormat::BGRA8Unorm)?,
        half: make_texture(device, half_w, half_h, MTLPixelFormat::R8Unorm)?,
        quart: make_texture(device, quart_w, quart_h, MTLPixelFormat::R8Unorm)?,
    })
}

fn make_sampler(
    device: &ProtocolObject<dyn MTLDevice>,
    linear: bool,
) -> Result<Retained<ProtocolObject<dyn MTLSamplerState>>, String> {
    let desc = MTLSamplerDescriptor::new();
    let filter = if linear {
        MTLSamplerMinMagFilter::Linear
    } else {
        MTLSamplerMinMagFilter::Nearest
    };
    desc.setMinFilter(filter);
    desc.setMagFilter(filter);
    desc.setSAddressMode(MTLSamplerAddressMode::ClampToEdge);
    desc.setTAddressMode(MTLSamplerAddressMode::ClampToEdge);
    device
        .newSamplerStateWithDescriptor(&desc)
        .ok_or_else(|| "Failed to create MTLSamplerState".to_string())
}

fn dispatch_2d(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    pso: &ProtocolObject<dyn MTLComputePipelineState>,
    textures: &[Option<&ProtocolObject<dyn MTLTexture>>],
    samplers: &[Option<&ProtocolObject<dyn MTLSamplerState>>],
    cb: &FgCb,
    width: u32,
    height: u32,
) {
    enc.setComputePipelineState(pso);
    unsafe {
        for (i, tex) in textures.iter().enumerate() {
            enc.setTexture_atIndex(*tex, i);
        }
        for (i, sam) in samplers.iter().enumerate() {
            enc.setSamplerState_atIndex(*sam, i);
        }
        let ptr = NonNull::new_unchecked(cb as *const FgCb as *mut c_void);
        enc.setBytes_length_atIndex(ptr, std::mem::size_of::<FgCb>(), 0);
    }

    let tg_size = MTLSize {
        width: 8,
        height: 8,
        depth: 1,
    };
    let grid_size = MTLSize {
        width: ((width + 7) / 8) as usize,
        height: ((height + 7) / 8) as usize,
        depth: 1,
    };
    enc.dispatchThreadgroups_threadsPerThreadgroup(grid_size, tg_size);
}

#[cfg(test)]
mod tests {
    use super::*;
    use objc2_metal::MTLCreateSystemDefaultDevice;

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
