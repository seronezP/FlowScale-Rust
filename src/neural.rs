use std::ffi::c_void;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::ptr::NonNull;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice, MTLOrigin, MTLPixelFormat,
    MTLResourceOptions, MTLSamplerAddressMode, MTLSamplerDescriptor, MTLSamplerMinMagFilter,
    MTLSamplerState, MTLSize, MTLTexture, MTLTextureDescriptor, MTLTextureType, MTLTextureUsage,
};

use crate::shaders::{
    compile_kernel, NEURAL_FLOW_KERNEL, NEURAL_FLOW_SHADER, NEURAL_WARP_KERNEL, NEURAL_WARP_SHADER,
};

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct NeuralCb {
    dst_size: [u32; 2],
    src_size: [u32; 2],
    full_size: [u32; 2],
    arr_size: [u32; 2],
    mode: u32,
    in_ch: u32,
    out_ch: u32,
    act: u32,
    w_off: u32,
    b_off: u32,
    w_off2: u32,
    b_off2: u32,
    t_param: f32,
    dilation: u32,
    prior_size: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct NeuralWarpCb {
    dst_size: [u32; 2],
    pad: [u32; 2],
}

pub struct NeuralFlowGen {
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
        let candidates = [
            "models/neural_hlsl_weights.bin",
            "neural_hlsl_weights.bin",
            "reference_neural/src/neural/models/neural_hlsl_weights.bin",
        ];
        let found = candidates
            .iter()
            .find(|p| Path::new(p).exists())
            .ok_or_else(|| "neural_hlsl_weights.bin not found".to_string())?;

        let mut file = File::open(found).map_err(|e| format!("Failed to open {}: {}", found, e))?;
        let mut magic = [0u8; 4];
        file.read_exact(&mut magic)
            .map_err(|e| format!("Failed to read FSNW magic: {}", e))?;
        if &magic != b"FSNW" {
            return Err("Invalid magic header (expected FSNW)".to_string());
        }

        let mut hdr_bytes = [0u8; 20];
        file.read_exact(&mut hdr_bytes)
            .map_err(|e| format!("Failed to read FSNW header: {}", e))?;
        let version = u32::from_le_bytes(hdr_bytes[0..4].try_into().unwrap());
        let scales = u32::from_le_bytes(hdr_bytes[4..8].try_into().unwrap());
        let base_ch = u32::from_le_bytes(hdr_bytes[8..12].try_into().unwrap());
        let b2_mid_ch = u32::from_le_bytes(hdr_bytes[12..16].try_into().unwrap());
        let vec4_count = u32::from_le_bytes(hdr_bytes[16..20].try_into().unwrap());

        if version != 3
            || !(3..=5).contains(&scales)
            || base_ch == 0
            || base_ch > 32
            || b2_mid_ch == 0
            || b2_mid_ch > 32
            || vec4_count == 0
        {
            return Err(format!(
                "Unsupported FSNW header: v={} scales={} base={} b2={} vec4={}",
                version, scales, base_ch, b2_mid_ch, vec4_count
            ));
        }

        let expected = expected_vec4_count(scales, base_ch, b2_mid_ch);
        if vec4_count != expected {
            return Err(format!(
                "FSNW vec4 count mismatch: got {}, expected {}",
                vec4_count, expected
            ));
        }

        let byte_len = (vec4_count as usize) * 16;
        let mut raw_weights = vec![0u8; byte_len];
        file.read_exact(&mut raw_weights)
            .map_err(|e| format!("Truncated FSNW weights: {}", e))?;

        let weights_buf = unsafe {
            let ptr = NonNull::new_unchecked(raw_weights.as_ptr() as *mut c_void);
            device
                .newBufferWithBytes_length_options(
                    ptr,
                    byte_len,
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
        let arr_w = ((640.0 * s).round() as u32).max(64);
        let arr_h = ((360.0 * s).round() as u32).max(36);
        let max_slices = ((base_ch.max(b2_mid_ch).max(18) + 3) / 4) as usize;

        let feat_a = make_array_tex(device, arr_w, arr_h, max_slices)?;
        let feat_b = make_array_tex(device, arr_w, arr_h, max_slices)?;
        let prior = make_array_tex(device, arr_w, arr_h, 2)?;
        let flow_out = make_2d_tex(device, arr_w, arr_h, MTLPixelFormat::RGBA16Float)?;
        let mask_out = make_2d_tex(device, arr_w, arr_h, MTLPixelFormat::RGBA16Float)?;
        let out_tex = make_2d_tex(device, full_w, full_h, MTLPixelFormat::BGRA8Unorm)?;
        let out_tex_b = make_2d_tex(device, full_w, full_h, MTLPixelFormat::BGRA8Unorm)?;

        println!(
            "Neural FlowMaskLite loaded: v{} ({} scales, base_ch={}, b2_mid={}, grid={}x{}) from {}",
            version, scales, base_ch, b2_mid_ch, arr_w, arr_h, found
        );

        Ok(Self {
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
            scales,
            base_ch,
            b2_mid_ch,
            prior_w: arr_w / 2,
            prior_h: arr_h / 2,
            pyramid_valid: false,
            performance_mode: false,
            ping_pong: false,
        })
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
                self.dispatch_flow(
                    &cmd,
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
                    w16,
                    h16,
                    10,
                    self.base_ch,
                    5,
                    &mut off,
                    2,
                    &mut a_is_src,
                );
                self.save_prior(&cmd, a_is_src, w16, h16);

                cb = self.base_cb(w8, h8, 3, pyr_t);
                cb.src_size = [w16, h16];
                self.dispatch_flow(
                    &cmd,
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
                self.dispatch_flow(
                    &cmd,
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
                self.save_prior(&cmd, a_is_src, w8, h8);
            }

            if self.scales == 4 {
                let cb = self.base_cb(w8, h8, 0, pyr_t);
                self.dispatch_flow(
                    &cmd,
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
                    w8,
                    h8,
                    10,
                    self.base_ch,
                    5,
                    &mut off,
                    2,
                    &mut a_is_src,
                );
                self.save_prior(&cmd, a_is_src, w8, h8);
            }

            if self.scales >= 4 {
                let mut cb = self.base_cb(w4, h4, 3, pyr_t);
                cb.src_size = [w8, h8];
                self.dispatch_flow(
                    &cmd,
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
                self.dispatch_flow(
                    &cmd,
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
                self.save_prior(&cmd, a_is_src, w4, h4);
            } else {
                let cb = self.base_cb(w4, h4, 0, pyr_t);
                self.dispatch_flow(
                    &cmd,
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
                self.save_prior(&cmd, a_is_src, w4, h4);
            }

            if !self.performance_mode {
                let mut cb = self.base_cb(w2, h2, 3, pyr_t);
                cb.src_size = [w4, h4];
                self.dispatch_flow(
                    &cmd,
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
                self.dispatch_flow(
                    &cmd,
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
                self.save_prior(&cmd, a_is_src, w2, h2);
                self.prior_w = w2;
                self.prior_h = h2;
            } else {
                skip_block(18, self.b2_mid_ch, 5, &mut off);
                self.prior_w = w4;
                self.prior_h = h4;
            }
            self.pyramid_valid = true;
        } else {
            if self.scales == 5 {
                skip_block(10, self.base_ch, 5, &mut off);
                skip_block(18, self.base_ch, 5, &mut off);
                skip_block(18, self.base_ch, 5, &mut off);
            } else if self.scales == 4 {
                skip_block(10, self.base_ch, 5, &mut off);
                skip_block(18, self.base_ch, 5, &mut off);
            } else {
                skip_block(10, self.base_ch, 5, &mut off);
            }
            skip_block(18, self.b2_mid_ch, 5, &mut off);
        }

        let mut prep_ref = self.base_cb(w4, h4, 5, t_param);
        prep_ref.src_size = [self.prior_w, self.prior_h];
        prep_ref.prior_size = [self.prior_w, self.prior_h];
        self.dispatch_flow(
            &cmd,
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
        self.dispatch_flow(
            &cmd,
            &pack,
            1,
            prev_tex,
            cur_tex,
            Some(src_feat),
            Some(&self.prior),
            dst_feat,
            true,
        );

        let enc = cmd.computeCommandEncoder().unwrap();
        enc.setComputePipelineState(&self.pso_warp);
        let wcb = NeuralWarpCb {
            dst_size: [self.full_w, self.full_h],
            pad: [0, 0],
        };
        unsafe {
            enc.setTexture_atIndex(Some(prev_tex), 0);
            enc.setTexture_atIndex(Some(cur_tex), 1);
            enc.setTexture_atIndex(Some(&self.flow_out), 2);
            enc.setTexture_atIndex(Some(&self.mask_out), 3);
            enc.setTexture_atIndex(Some(out_tex), 4);
            enc.setSamplerState_atIndex(Some(&self.sam_linear), 0);
            let ptr = NonNull::new_unchecked(&wcb as *const NeuralWarpCb as *mut c_void);
            enc.setBytes_length_atIndex(ptr, std::mem::size_of::<NeuralWarpCb>(), 0);
        }
        let tg = MTLSize {
            width: 8,
            height: 8,
            depth: 1,
        };
        let grid = MTLSize {
            width: ((self.full_w + 7) / 8) as usize,
            height: ((self.full_h + 7) / 8) as usize,
            depth: 1,
        };
        enc.dispatchThreadgroups_threadsPerThreadgroup(grid, tg);
        enc.endEncoding();

        cmd.commit();
        cmd.waitUntilCompleted();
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
        self.dispatch_flow(
            cmd,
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
        self.dispatch_flow(
            cmd,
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
        self.dispatch_flow(
            cmd,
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
        self.dispatch_flow(
            cmd,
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

    #[allow(clippy::too_many_arguments)]
    fn dispatch_flow(
        &self,
        cmd: &ProtocolObject<dyn MTLCommandBuffer>,
        cb: &NeuralCb,
        z_slices: u32,
        prev_tex: &ProtocolObject<dyn MTLTexture>,
        cur_tex: &ProtocolObject<dyn MTLTexture>,
        src_arr: Option<&ProtocolObject<dyn MTLTexture>>,
        aux_arr: Option<&ProtocolObject<dyn MTLTexture>>,
        dst_arr: &ProtocolObject<dyn MTLTexture>,
        bind_outputs: bool,
    ) {
        let enc = cmd.computeCommandEncoder().unwrap();
        enc.setComputePipelineState(&self.pso_flow);
        unsafe {
            enc.setTexture_atIndex(Some(prev_tex), 0);
            enc.setTexture_atIndex(Some(cur_tex), 1);
            enc.setTexture_atIndex(src_arr.or(Some(&self.prior)), 2);
            enc.setTexture_atIndex(src_arr.or(Some(&self.prior)), 3);
            enc.setTexture_atIndex(aux_arr.or(Some(&self.prior)), 4);
            enc.setTexture_atIndex(Some(dst_arr), 5);
            enc.setTexture_atIndex(Some(&self.flow_out), 6);
            enc.setTexture_atIndex(Some(&self.mask_out), 7);
            enc.setBuffer_offset_atIndex(Some(&self.weights_buf), 0, 0);
            let ptr = NonNull::new_unchecked(cb as *const NeuralCb as *mut c_void);
            enc.setBytes_length_atIndex(ptr, std::mem::size_of::<NeuralCb>(), 1);
            enc.setSamplerState_atIndex(Some(&self.sam_linear), 0);
        }
        let tg = MTLSize {
            width: 8,
            height: 8,
            depth: 1,
        };
        let grid = MTLSize {
            width: ((cb.dst_size[0] + 7) / 8) as usize,
            height: ((cb.dst_size[1] + 7) / 8) as usize,
            depth: z_slices.max(1) as usize,
        };
        enc.dispatchThreadgroups_threadsPerThreadgroup(grid, tg);
        enc.endEncoding();
    }

    fn save_prior(
        &self,
        cmd: &ProtocolObject<dyn MTLCommandBuffer>,
        from_a: bool,
        pw: u32,
        ph: u32,
    ) {
        let src = if from_a { &self.feat_a } else { &self.feat_b };
        let blit = cmd.blitCommandEncoder().unwrap();
        let origin = MTLOrigin { x: 0, y: 0, z: 0 };
        let size = MTLSize {
            width: pw.max(1) as usize,
            height: ph.max(1) as usize,
            depth: 1,
        };
        for slice in 0..2 {
            unsafe {
                blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                    src,
                    slice,
                    0,
                    origin,
                    size,
                    &self.prior,
                    slice,
                    0,
                    origin,
                );
            }
        }
        blit.endEncoding();
    }
}

fn block_vec4s(cin: u32, cmid: u32, cout: u32) -> u32 {
    let in_s = (cin + 3) / 4;
    let mid_s = (cmid + 3) / 4;
    let out_s = (cout + 3) / 4;
    (mid_s + cmid * in_s * 9)
        + (mid_s + mid_s * 9)
        + (mid_s + cmid * mid_s)
        + (out_s + cout * mid_s * 9)
}

fn expected_vec4_count(scales: u32, base_ch: u32, b2_mid_ch: u32) -> u32 {
    match scales {
        5 => {
            block_vec4s(10, base_ch, 5)
                + block_vec4s(18, base_ch, 5)
                + block_vec4s(18, base_ch, 5)
                + block_vec4s(18, b2_mid_ch, 5)
                + block_vec4s(12, base_ch, 4)
        }
        4 => {
            block_vec4s(10, base_ch, 5)
                + block_vec4s(18, base_ch, 5)
                + block_vec4s(18, b2_mid_ch, 5)
                + block_vec4s(12, base_ch, 4)
        }
        _ => {
            block_vec4s(10, base_ch, 5)
                + block_vec4s(18, b2_mid_ch, 5)
                + block_vec4s(12, base_ch, 4)
        }
    }
}

fn skip_block(cin: u32, cmid: u32, cout: u32, off: &mut u32) {
    *off += block_vec4s(cin, cmid, cout);
}

fn make_2d_tex(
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
        .ok_or_else(|| format!("Failed to create 2D texture {}x{}", w, h))
}

fn make_array_tex(
    device: &ProtocolObject<dyn MTLDevice>,
    w: u32,
    h: u32,
    slices: usize,
) -> Result<Retained<ProtocolObject<dyn MTLTexture>>, String> {
    let desc = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            MTLPixelFormat::RGBA16Float,
            w.max(1) as usize,
            h.max(1) as usize,
            false,
        )
    };
    unsafe {
        desc.setTextureType(MTLTextureType::Type2DArray);
        desc.setArrayLength(slices.max(1));
    }
    desc.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
    device
        .newTextureWithDescriptor(&desc)
        .ok_or_else(|| format!("Failed to create 2DArray texture {}x{}x{}", w, h, slices))
}

#[cfg(test)]
mod tests {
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
