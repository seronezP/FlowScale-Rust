use std::ffi::c_void;
use std::ptr::NonNull;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandQueue, MTLComputePipelineState, MTLDevice,
    MTLPixelFormat, MTLResourceOptions, MTLSamplerAddressMode, MTLSamplerDescriptor,
    MTLSamplerMinMagFilter, MTLSamplerState, MTLTexture,
};

use crate::shaders::{
    compile_kernel, NEURAL_FLOW_KERNEL, NEURAL_FLOW_SHADER, NEURAL_WARP_KERNEL, NEURAL_WARP_SHADER,
};

use super::gpu::{self, NeuralCb};
use super::weights;

pub struct NeuralFlowGen {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pso_flow: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pso_warp: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    weights_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    sam_linear: Retained<ProtocolObject<dyn MTLSamplerState>>,

    feat_a: Retained<ProtocolObject<dyn MTLTexture>>,
    feat_b: Retained<ProtocolObject<dyn MTLTexture>>,
    prior: Retained<ProtocolObject<dyn MTLTexture>>,
    flow_out: Retained<ProtocolObject<dyn MTLTexture>>,
    mask_out: Retained<ProtocolObject<dyn MTLTexture>>,
    out_tex: Retained<ProtocolObject<dyn MTLTexture>>,
    out_tex_b: Retained<ProtocolObject<dyn MTLTexture>>,
    ping_pong: bool,

    full_w: u32,
    full_h: u32,
    arr_w: u32,
    arr_h: u32,
    scales: u32,
    base_ch: u32,
    b2_mid_ch: u32,
    prior_w: u32,
    prior_h: u32,
    pyramid_valid: bool,
    pub performance_mode: bool,
}
impl NeuralFlowGen {
    pub fn try_load(
        device: &Retained<ProtocolObject<dyn MTLDevice>>,
        queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        full_w: u32,
        full_h: u32,
        flow_scale: f32,
    ) -> Result<Self, String> {
        let w = weights::load_fsnw_weights()?;

        let weights_buf = unsafe {
            let ptr = NonNull::new_unchecked(w.raw_bytes.as_ptr() as *mut c_void);
            device
                .newBufferWithBytes_length_options(
                    ptr,
                    w.raw_bytes.len(),
                    MTLResourceOptions::StorageModeShared,
                )
                .ok_or("Failed to allocate MTLBuffer for neural weights")?
        };

        let flow_fn = compile_kernel(device, NEURAL_FLOW_SHADER, NEURAL_FLOW_KERNEL)?;
        let warp_fn = compile_kernel(device, NEURAL_WARP_SHADER, NEURAL_WARP_KERNEL)?;
        let pso_flow = device
            .newComputePipelineStateWithFunction_error(&flow_fn)
            .map_err(|e| format!("Failed to create neural_flow PSO: {:?}", e))?;
        let pso_warp = device
            .newComputePipelineStateWithFunction_error(&warp_fn)
            .map_err(|e| format!("Failed to create neural_warp PSO: {:?}", e))?;

        let sam_desc = MTLSamplerDescriptor::new();
        sam_desc.setMinFilter(MTLSamplerMinMagFilter::Linear);
        sam_desc.setMagFilter(MTLSamplerMinMagFilter::Linear);
        sam_desc.setSAddressMode(MTLSamplerAddressMode::ClampToEdge);
        sam_desc.setTAddressMode(MTLSamplerAddressMode::ClampToEdge);
        let sam_linear = device
            .newSamplerStateWithDescriptor(&sam_desc)
            .ok_or("Failed to create linear sampler")?;

        let s = flow_scale.clamp(0.25, 1.0);
        // Round the flow grid up to multiples of 16 so all 5 pyramid levels
        // (w2, w4, w8, w16, w32) align cleanly without fractional drift.
        let arr_w = ((((640.0 * s).round() as u32).max(64) + 15) / 16) * 16;
        let arr_h = ((((360.0 * s).round() as u32).max(64) + 15) / 16) * 16;
        let max_slices = ((w.base_ch.max(w.b2_mid_ch).max(18) + 3) / 4) as usize;

        let feat_a = gpu::make_array_tex(device, arr_w, arr_h, max_slices)?;
        let feat_b = gpu::make_array_tex(device, arr_w, arr_h, max_slices)?;
        let prior = gpu::make_array_tex(device, arr_w, arr_h, 2)?;
        let flow_out = gpu::make_2d_tex(device, arr_w, arr_h, MTLPixelFormat::RGBA16Float)?;
        let mask_out = gpu::make_2d_tex(device, arr_w, arr_h, MTLPixelFormat::RGBA16Float)?;
        let out_tex = gpu::make_2d_tex(device, full_w, full_h, MTLPixelFormat::BGRA8Unorm)?;
        let out_tex_b = gpu::make_2d_tex(device, full_w, full_h, MTLPixelFormat::BGRA8Unorm)?;

        println!(
            "Neural FlowMaskLite loaded: v{} ({} scales, base_ch={}, b2_mid={}, grid={}x{}) from {}",
            3u32, w.scales, w.base_ch, w.b2_mid_ch, arr_w, arr_h, w.path
        );

        Ok(Self {
            device: device.clone(),
            queue,
            pso_flow,
            pso_warp,
            weights_buf,
            sam_linear,
            feat_a,
            feat_b,
            prior,
            flow_out,
            mask_out,
            out_tex,
            out_tex_b,
            full_w,
            full_h,
            arr_w,
            arr_h,
            scales: w.scales,
            base_ch: w.base_ch,
            b2_mid_ch: w.b2_mid_ch,
            prior_w: arr_w / 2,
            prior_h: arr_h / 2,
            pyramid_valid: false,
            performance_mode: false,
            ping_pong: false,
        })
    }

    /// Reallocates the full-resolution output ping-pong textures for a new
    /// source resolution. The internal FlowMaskLite inference grid stays on
    /// its compact fixed resolution (`arr_w x arr_h`), so only the outputs
    /// need to follow the captured frame size.
    pub fn resize(&mut self, full_w: u32, full_h: u32) -> Result<(), String> {
        if full_w == 0 || full_h == 0 {
            return Err(format!("Invalid neural dimensions: {}x{}", full_w, full_h));
        }
        if (full_w, full_h) == (self.full_w, self.full_h) {
            return Ok(());
        }
        let out_tex = gpu::make_2d_tex(&self.device, full_w, full_h, MTLPixelFormat::BGRA8Unorm)?;
        let out_tex_b =
            gpu::make_2d_tex(&self.device, full_w, full_h, MTLPixelFormat::BGRA8Unorm)?;
        self.out_tex = out_tex;
        self.out_tex_b = out_tex_b;
        self.full_w = full_w;
        self.full_h = full_h;
        self.ping_pong = false;
        self.pyramid_valid = false;
        Ok(())
    }

    pub fn invalidate_pyramid(&mut self) {
        self.pyramid_valid = false;
    }
    pub fn generate(
        &mut self,
        prev_tex: &ProtocolObject<dyn MTLTexture>,
        cur_tex: &ProtocolObject<dyn MTLTexture>,
        t: f64,
    ) -> &ProtocolObject<dyn MTLTexture> {
        // Flip ping-pong state and select target texture
        let was_ping_pong = self.ping_pong;
        self.ping_pong = !self.ping_pong;
        let out_tex = if !was_ping_pong {
            &self.out_tex
        } else {
            &self.out_tex_b
        };
        let t_param = (t as f32).clamp(0.0, 1.0);
        let w2 = self.arr_w;
        let h2 = self.arr_h;
        let w4 = (w2 / 2).max(1);
        let h4 = (h2 / 2).max(1);
        let w8 = (w2 / 4).max(1);
        let h8 = (h2 / 4).max(1);
        let w16 = (w2 / 8).max(1);
        let h16 = (h2 / 8).max(1);

        let cmd = self
            .queue
            .commandBuffer()
            .expect("Failed to create neural commandBuffer");

        let mut off = 0u32;
        let mut a_is_src = true;
        let pyr_t = 0.5f32;

        if !self.pyramid_valid {
            if self.scales == 5 {
                let mut cb = self.base_cb(w16, h16, 0, pyr_t);
                gpu::dispatch_flow(
                    &cmd,
                    &self.pso_flow,
                    &self.weights_buf,
                    &self.sam_linear,
                    &self.prior,
                    &self.flow_out,
                    &self.mask_out,
                    &cb,
                    1,
                    prev_tex,
                    cur_tex,
                    None,
                    None,
                    &self.feat_a,
                    false,
                );
                self.run_block(
                    &cmd,
                    prev_tex,
                    cur_tex,
                    w16,
                    h16,
                    10,
                    self.base_ch,
                    5,
                    &mut off,
                    2,
                    &mut a_is_src,
                );
                gpu::save_prior(&cmd, &self.feat_a, &self.feat_b, &self.prior, a_is_src, w16, h16);

                cb = self.base_cb(w8, h8, 3, pyr_t);
                cb.src_size = [w16, h16];
                gpu::dispatch_flow(
                    &cmd,
                    &self.pso_flow,
                    &self.weights_buf,
                    &self.sam_linear,
                    &self.prior,
                    &self.flow_out,
                    &self.mask_out,
                    &cb,
                    1,
                    prev_tex,
                    cur_tex,
                    Some(&self.prior),
                    None,
                    &self.feat_a,
                    false,
                );
                a_is_src = true;
                self.run_block(
                    &cmd,
                    prev_tex,
                    cur_tex,
                    w8,
                    h8,
                    18,
                    self.base_ch,
                    5,
                    &mut off,
                    2,
                    &mut a_is_src,
                );

                let mut add8 = self.base_cb(w8, h8, 4, pyr_t);
                add8.src_size = [w16, h16];
                let (src_f, dst_f) = self.feat_pair(a_is_src);
                gpu::dispatch_flow(
                    &cmd,
                    &self.pso_flow,
                    &self.weights_buf,
                    &self.sam_linear,
                    &self.prior,
                    &self.flow_out,
                    &self.mask_out,
                    &add8,
                    1,
                    prev_tex,
                    cur_tex,
                    Some(src_f),
                    Some(&self.prior),
                    dst_f,
                    false,
                );
                a_is_src = !a_is_src;
                gpu::save_prior(&cmd, &self.feat_a, &self.feat_b, &self.prior, a_is_src, w8, h8);
            }

            if self.scales == 4 {
                let cb = self.base_cb(w8, h8, 0, pyr_t);
                gpu::dispatch_flow(
                    &cmd,
                    &self.pso_flow,
                    &self.weights_buf,
                    &self.sam_linear,
                    &self.prior,
                    &self.flow_out,
                    &self.mask_out,
                    &cb,
                    1,
                    prev_tex,
                    cur_tex,
                    None,
                    None,
                    &self.feat_a,
                    false,
                );
                a_is_src = true;
                self.run_block(&cmd, prev_tex, cur_tex, w8, h8, 10, self.base_ch, 5, &mut off, 2, &mut a_is_src);
                gpu::save_prior(&cmd, &self.feat_a, &self.feat_b, &self.prior, a_is_src, w8, h8);
            }

            if self.scales >= 4 {
                let mut cb = self.base_cb(w4, h4, 3, pyr_t);
                cb.src_size = [w8, h8];
                gpu::dispatch_flow(
                    &cmd,
                    &self.pso_flow,
                    &self.weights_buf,
                    &self.sam_linear,
                    &self.prior,
                    &self.flow_out,
                    &self.mask_out,
                    &cb,
                    1,
                    prev_tex,
                    cur_tex,
                    Some(&self.prior),
                    None,
                    &self.feat_a,
                    false,
                );
                a_is_src = true;
                self.run_block(
                    &cmd,
                    prev_tex,
                    cur_tex,
                    w4,
                    h4,
                    18,
                    self.base_ch,
                    5,
                    &mut off,
                    1,
                    &mut a_is_src,
                );

                let mut add4 = self.base_cb(w4, h4, 4, pyr_t);
                add4.src_size = [w8, h8];
                let (src_f, dst_f) = self.feat_pair(a_is_src);
                gpu::dispatch_flow(
                    &cmd,
                    &self.pso_flow,
                    &self.weights_buf,
                    &self.sam_linear,
                    &self.prior,
                    &self.flow_out,
                    &self.mask_out,
                    &add4,
                    1,
                    prev_tex,
                    cur_tex,
                    Some(src_f),
                    Some(&self.prior),
                    dst_f,
                    false,
                );
                a_is_src = !a_is_src;
                gpu::save_prior(&cmd, &self.feat_a, &self.feat_b, &self.prior, a_is_src, w4, h4);
            } else {
                let cb = self.base_cb(w4, h4, 0, pyr_t);
                gpu::dispatch_flow(
                    &cmd,
                    &self.pso_flow,
                    &self.weights_buf,
                    &self.sam_linear,
                    &self.prior,
                    &self.flow_out,
                    &self.mask_out,
                    &cb,
                    1,
                    prev_tex,
                    cur_tex,
                    None,
                    None,
                    &self.feat_a,
                    false,
                );
                a_is_src = true;
                self.run_block(
                    &cmd,
                    prev_tex,
                    cur_tex,
                    w4,
                    h4,
                    10,
                    self.base_ch,
                    5,
                    &mut off,
                    1,
                    &mut a_is_src,
                );
                gpu::save_prior(&cmd, &self.feat_a, &self.feat_b, &self.prior, a_is_src, w4, h4);
            }

            if !self.performance_mode {
                let mut cb = self.base_cb(w2, h2, 3, pyr_t);
                cb.src_size = [w4, h4];
                gpu::dispatch_flow(
                    &cmd,
                    &self.pso_flow,
                    &self.weights_buf,
                    &self.sam_linear,
                    &self.prior,
                    &self.flow_out,
                    &self.mask_out,
                    &cb,
                    1,
                    prev_tex,
                    cur_tex,
                    Some(&self.prior),
                    None,
                    &self.feat_a,
                    false,
                );
                a_is_src = true;
                self.run_block(
                    &cmd,
                    prev_tex,
                    cur_tex,
                    w2,
                    h2,
                    18,
                    self.b2_mid_ch,
                    5,
                    &mut off,
                    1,
                    &mut a_is_src,
                );

                let mut add2 = self.base_cb(w2, h2, 4, pyr_t);
                add2.src_size = [w4, h4];
                let (src_f, dst_f) = self.feat_pair(a_is_src);
                gpu::dispatch_flow(
                    &cmd,
                    &self.pso_flow,
                    &self.weights_buf,
                    &self.sam_linear,
                    &self.prior,
                    &self.flow_out,
                    &self.mask_out,
                    &add2,
                    1,
                    prev_tex,
                    cur_tex,
                    Some(src_f),
                    Some(&self.prior),
                    dst_f,
                    false,
                );
                a_is_src = !a_is_src;
                gpu::save_prior(&cmd, &self.feat_a, &self.feat_b, &self.prior, a_is_src, w2, h2);
                self.prior_w = w2;
                self.prior_h = h2;
            } else {
                weights::skip_block(18, self.b2_mid_ch, 5, &mut off);
                self.prior_w = w4;
                self.prior_h = h4;
            }
            self.pyramid_valid = true;
        } else {
            if self.scales == 5 {
                weights::skip_block(10, self.base_ch, 5, &mut off);
                weights::skip_block(18, self.base_ch, 5, &mut off);
                weights::skip_block(18, self.base_ch, 5, &mut off);
            } else if self.scales == 4 {
                weights::skip_block(10, self.base_ch, 5, &mut off);
                weights::skip_block(18, self.base_ch, 5, &mut off);
            } else {
                weights::skip_block(10, self.base_ch, 5, &mut off);
            }
            weights::skip_block(18, self.b2_mid_ch, 5, &mut off);
        }

        let mut prep_ref = self.base_cb(w4, h4, 5, t_param);
        prep_ref.src_size = [self.prior_w, self.prior_h];
        prep_ref.prior_size = [self.prior_w, self.prior_h];
        gpu::dispatch_flow(
            &cmd,
            &self.pso_flow,
            &self.weights_buf,
            &self.sam_linear,
            &self.prior,
            &self.flow_out,
            &self.mask_out,
            &prep_ref,
            1,
            prev_tex,
            cur_tex,
            Some(&self.prior),
            None,
            &self.feat_a,
            false,
        );
        a_is_src = true;
        self.run_block(
            &cmd,
            prev_tex,
            cur_tex,
            w4,
            h4,
            12,
            self.base_ch,
            4,
            &mut off,
            1,
            &mut a_is_src,
        );

        let mut pack = self.base_cb(w2, h2, 6, t_param);
        pack.src_size = [w4, h4];
        pack.prior_size = [self.prior_w, self.prior_h];
        let (src_feat, dst_feat) = self.feat_pair(a_is_src);
        gpu::dispatch_flow(
            &cmd,
            &self.pso_flow,
            &self.weights_buf,
            &self.sam_linear,
            &self.prior,
            &self.flow_out,
            &self.mask_out,
            &pack,
            1,
            prev_tex,
            cur_tex,
            Some(src_feat),
            Some(&self.prior),
            dst_feat,
            true,
        );

        gpu::dispatch_warp(
            &cmd,
            &self.pso_warp,
            &self.sam_linear,
            prev_tex,
            cur_tex,
            &self.flow_out,
            &self.mask_out,
            out_tex,
            self.full_w,
            self.full_h,
            t_param,
        );

        // No `waitUntilCompleted()` here: `Presenter` submits to this same `MTLCommandQueue`, so
        // GPU execution order guarantees the warp pass finishes before the drawable is sampled.
        // `out_tex` / `out_tex_b` are double-buffered, so the CPU never rewrites a texture that is
        // still being read by an in-flight command buffer.
        cmd.commit();
        out_tex
    }
    fn base_cb(&self, dw: u32, dh: u32, mode: u32, t_param: f32) -> NeuralCb {
        NeuralCb {
            dst_size: [dw, dh],
            src_size: [dw, dh],
            full_size: [self.full_w, self.full_h],
            arr_size: [self.arr_w, self.arr_h],
            mode,
            t_param,
            ..Default::default()
        }
    }

    fn feat_pair(
        &self,
        a_is_src: bool,
    ) -> (
        &ProtocolObject<dyn MTLTexture>,
        &ProtocolObject<dyn MTLTexture>,
    ) {
        if a_is_src {
            (&self.feat_a, &self.feat_b)
        } else {
            (&self.feat_b, &self.feat_a)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_block(
        &self,
        cmd: &ProtocolObject<dyn MTLCommandBuffer>,
        prev_tex: &ProtocolObject<dyn MTLTexture>,
        cur_tex: &ProtocolObject<dyn MTLTexture>,
        dw: u32,
        dh: u32,
        cin: u32,
        cmid: u32,
        cout: u32,
        off: &mut u32,
        dw_dil: u32,
        a_is_src: &mut bool,
    ) {
        let in_s = (cin + 3) / 4;
        let mid_s = (cmid + 3) / 4;
        let out_s = (cout + 3) / 4;

        let mut c0 = self.base_cb(dw, dh, 1, 0.0);
        c0.in_ch = cin;
        c0.out_ch = cmid;
        c0.act = 1;
        c0.b_off = *off;
        *off += mid_s;
        c0.w_off = *off;
        *off += cmid * in_s * 9;
        let (s0, d0) = self.feat_pair(*a_is_src);
        gpu::dispatch_flow(
            cmd,
            &self.pso_flow,
            &self.weights_buf,
            &self.sam_linear,
            &self.prior,
            &self.flow_out,
            &self.mask_out,
            &c0,
            mid_s,
            prev_tex,
            cur_tex,
            Some(s0),
            None,
            d0,
            false,
        );
        *a_is_src = !*a_is_src;

        let mut c1 = self.base_cb(dw, dh, 2, 0.0);
        c1.in_ch = cmid;
        c1.out_ch = cmid;
        c1.dilation = dw_dil;
        c1.b_off = *off;
        *off += mid_s;
        c1.w_off = *off;
        *off += mid_s * 9;
        let (s1, d1) = self.feat_pair(*a_is_src);
        gpu::dispatch_flow(
            cmd,
            &self.pso_flow,
            &self.weights_buf,
            &self.sam_linear,
            &self.prior,
            &self.flow_out,
            &self.mask_out,
            &c1,
            mid_s,
            prev_tex,
            cur_tex,
            Some(s1),
            None,
            d1,
            false,
        );
        *a_is_src = !*a_is_src;

        let mut c2 = self.base_cb(dw, dh, 7, 0.0);
        c2.in_ch = cmid;
        c2.out_ch = cmid;
        c2.act = 1;
        c2.b_off = *off;
        *off += mid_s;
        c2.w_off = *off;
        *off += cmid * mid_s;
        let (s2, d2) = self.feat_pair(*a_is_src);
        gpu::dispatch_flow(
            cmd,
            &self.pso_flow,
            &self.weights_buf,
            &self.sam_linear,
            &self.prior,
            &self.flow_out,
            &self.mask_out,
            &c2,
            mid_s,
            prev_tex,
            cur_tex,
            Some(s2),
            None,
            d2,
            false,
        );
        *a_is_src = !*a_is_src;

        let mut c3 = self.base_cb(dw, dh, 1, 0.0);
        c3.in_ch = cmid;
        c3.out_ch = cout;
        c3.b_off = *off;
        *off += out_s;
        c3.w_off = *off;
        *off += cout * mid_s * 9;
        let (s3, d3) = self.feat_pair(*a_is_src);
        gpu::dispatch_flow(
            cmd,
            &self.pso_flow,
            &self.weights_buf,
            &self.sam_linear,
            &self.prior,
            &self.flow_out,
            &self.mask_out,
            &c3,
            out_s,
            prev_tex,
            cur_tex,
            Some(s3),
            None,
            d3,
            false,
        );
        *a_is_src = !*a_is_src;
    }
}

#[cfg(test)]
mod tests {
    use super::gpu::make_2d_tex;
    use super::*;
    use objc2_metal::MTLCreateSystemDefaultDevice;

    #[test]
    fn test_neural_fsnw_inference_on_gpu() {
        let device = MTLCreateSystemDefaultDevice().expect("No Metal device");
        let queue = device.newCommandQueue().expect("No CommandQueue");

        let mut net = NeuralFlowGen::try_load(&device, queue, 320, 180, 0.5)
            .expect("Failed to load FSNW v3 neural_hlsl_weights.bin");

        let f0 = make_2d_tex(&device, 320, 180, MTLPixelFormat::BGRA8Unorm).unwrap();
        let f1 = make_2d_tex(&device, 320, 180, MTLPixelFormat::BGRA8Unorm).unwrap();

        let out = net.generate(&f0, &f1, 0.5);
        assert_eq!(out.width(), 320);
        assert_eq!(out.height(), 180);
    }
}
