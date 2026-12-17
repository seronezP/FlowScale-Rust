//! Classic Metal optical-flow pipeline.
//!
//! Passes: `rgba_to_y` -> `downsample2x` (luma pyramid `1/1`, `1/2`, `1/4`, `1/8`)
//! -> `flow_coarse` x2 (`A -> B`, `B -> A`) -> `flow_refine` x2 (`A -> B`, `B -> A`)
//! -> `flow_smooth` x2 (edge-aware bilateral filter) -> `warp_blend`
//! (forward-backward consistency + single-sided occlusion resolution).
//!
//! `ClassicFlowGen` owns every Metal resource required by those passes and knows nothing
//! about the neural engine (that orchestration lives in `FrameGen`).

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

use crate::app::settings::FgQuality;
use crate::shaders::{
    compile_kernel, FgCb, DOWNSAMPLE2X_KERNEL, DOWNSAMPLE2X_SHADER, FLOW_COARSE_KERNEL,
    FLOW_COARSE_SHADER, FLOW_REFINE_KERNEL, FLOW_REFINE_SHADER, FLOW_SMOOTH_KERNEL,
    RGBA_TO_Y_KERNEL, RGBA_TO_Y_SHADER, WARP_BLEND_KERNEL, WARP_BLEND_SHADER,
};

/// Brightness pyramid for one captured frame (full-res RGBA + half/quarter/eighth luma).
struct YChain {
    rgba: Retained<ProtocolObject<dyn MTLTexture>>,
    half: Retained<ProtocolObject<dyn MTLTexture>>,
    quart: Retained<ProtocolObject<dyn MTLTexture>>,
    eighth: Retained<ProtocolObject<dyn MTLTexture>>,
    sixteenth: Retained<ProtocolObject<dyn MTLTexture>>,
}

/// One direction of the optical-flow field.
///
/// The textures are `RGBA16Float` rather than `RG16Float` because the vector needs two
/// extra channels that `warp_blend` consumes: `.z` match confidence and `.w` match cost.
/// `coarse` lives on the `1/8` grid, `temp` / `refined` on the dense refine grid
/// (`1/2` for Balanced/Quality, `1/4` for Performance).
struct FlowField {
    coarse: Retained<ProtocolObject<dyn MTLTexture>>,
    temp: Retained<ProtocolObject<dyn MTLTexture>>,
    refined: Retained<ProtocolObject<dyn MTLTexture>>,
}

impl FlowField {
    fn new(
        device: &ProtocolObject<dyn MTLDevice>,
        gw: u32,
        gh: u32,
        rw: u32,
        rh: u32,
    ) -> Result<Self, String> {
        Ok(Self {
            coarse: make_texture(device, gw, gh, MTLPixelFormat::RGBA16Float)?,
            temp: make_texture(device, rw, rh, MTLPixelFormat::RGBA16Float)?,
            refined: make_texture(device, rw, rh, MTLPixelFormat::RGBA16Float)?,
        })
    }
}

pub struct ClassicFlowGen {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    w: u32,
    h: u32,
    /// Coarse (`1/8`) flow grid.
    gw: u32,
    gh: u32,
    /// Dense refined flow grid (`1/2` or `1/4` luma level).
    rw: u32,
    rh: u32,
    refine_div: u32,

    a: YChain,
    b: YChain,
    has_prev: bool,
    has_cur: bool,
    has_output: bool,

    /// `A -> B` and `B -> A` motion fields.
    flow_ab: FlowField,
    flow_ba: FlowField,
    out: Retained<ProtocolObject<dyn MTLTexture>>,

    sam_point: Retained<ProtocolObject<dyn MTLSamplerState>>,
    sam_linear: Retained<ProtocolObject<dyn MTLSamplerState>>,

    pso_to_y: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pso_down2x: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pso_coarse: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pso_refine: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pso_smooth: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pso_blend: Retained<ProtocolObject<dyn MTLComputePipelineState>>,

    coarse_r: i32,
    refine_r: i32,
    grid_step: i32,
    tau: f32,
    k_occ: f32,
    clamp_frac: f32,
    /// Set while frames were copied only (`copy_real_frame`), i.e. the `a`/`b` pyramids are stale.
    pyramid_stale: bool,
}

impl ClassicFlowGen {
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

        let (coarse_r, refine_r, grid_step, _) = quality.params();
        let refine_div = refine_divisor(quality);
        let sup = artifact_sup.clamp(0.0, 1.0);
        let clamp_frac = 0.020 + 0.060 * (1.0 - sup);
        let k_occ = 8.0 + 12.0 * sup;
        let tau = 0.055;

        let (gw, gh) = grid_dims(src_w, src_h, grid_step);
        let (rw, rh) = level_dims(src_w, src_h, refine_div);

        let pso_to_y = make_pso(&device, RGBA_TO_Y_SHADER, RGBA_TO_Y_KERNEL)?;
        let pso_down2x = make_pso(&device, DOWNSAMPLE2X_SHADER, DOWNSAMPLE2X_KERNEL)?;
        let pso_coarse = make_pso(&device, FLOW_COARSE_SHADER, FLOW_COARSE_KERNEL)?;
        let pso_refine = make_pso(&device, FLOW_REFINE_SHADER, FLOW_REFINE_KERNEL)?;
        let pso_smooth = make_pso(&device, FLOW_REFINE_SHADER, FLOW_SMOOTH_KERNEL)?;
        let pso_blend = make_pso(&device, WARP_BLEND_SHADER, WARP_BLEND_KERNEL)?;

        let sam_point = make_sampler(&device, false)?;
        let sam_linear = make_sampler(&device, true)?;

        let a = build_y_chain(&device, src_w, src_h)?;
        let b = build_y_chain(&device, src_w, src_h)?;

        let flow_ab = FlowField::new(&device, gw, gh, rw, rh)?;
        let flow_ba = FlowField::new(&device, gw, gh, rw, rh)?;
        let out = make_texture(&device, src_w, src_h, MTLPixelFormat::BGRA8Unorm)?;

        Ok(Self {
            device,
            queue,
            w: src_w,
            h: src_h,
            gw,
            gh,
            rw,
            rh,
            refine_div,
            a,
            b,
            has_prev: false,
            has_cur: false,
            has_output: false,
            flow_ab,
            flow_ba,
            out,
            sam_point,
            sam_linear,
            pso_to_y,
            pso_down2x,
            pso_coarse,
            pso_refine,
            pso_smooth,
            pso_blend,
            coarse_r,
            refine_r,
            grid_step,
            tau,
            k_occ,
            clamp_frac,
            pyramid_stale: false,
        })
    }

    pub fn apply_settings(&mut self, quality: FgQuality, artifact_sup: f32) {
        let (coarse_r, refine_r, grid_step, _) = quality.params();
        self.coarse_r = coarse_r;
        self.refine_r = refine_r;

        let sup = artifact_sup.clamp(0.0, 1.0);
        self.clamp_frac = 0.020 + 0.060 * (1.0 - sup);
        self.k_occ = 8.0 + 12.0 * sup;

        // The preset decides both the coarse grid and the dense refine level, so the
        // flow textures must be reallocated whenever either dimension changes.
        let refine_div = refine_divisor(quality);
        let (gw, gh) = grid_dims(self.w, self.h, grid_step);
        let (rw, rh) = level_dims(self.w, self.h, refine_div);
        let changed = grid_step != self.grid_step
            || (gw, gh) != (self.gw, self.gh)
            || (rw, rh) != (self.rw, self.rh);

        if !changed {
            self.refine_div = refine_div;
            return;
        }

        if let (Ok(flow_ab), Ok(flow_ba)) = (
            FlowField::new(&self.device, gw, gh, rw, rh),
            FlowField::new(&self.device, gw, gh, rw, rh),
        ) {
            self.flow_ab = flow_ab;
            self.flow_ba = flow_ba;
            self.gw = gw;
            self.gh = gh;
            self.rw = rw;
            self.rh = rh;
            self.refine_div = refine_div;
            self.grid_step = grid_step;
            self.reset_history();
        } else {
            eprintln!(
                "CLASSIC: failed to reallocate {}x{} / {}x{} flow buffers; keeping the previous grid.",
                gw, gh, rw, rh
            );
        }
    }

    /// Reallocates every capture-sized resource for a new source resolution
    /// (e.g. the target game switching from a windowed `800x500` frame into
    /// `1280x800` / `1440x900` fullscreen) while reusing the compiled pipeline
    /// states and samplers.
    pub fn resize(&mut self, src_w: u32, src_h: u32) -> Result<(), String> {
        if src_w == 0 || src_h == 0 {
            return Err(format!("Invalid source dimensions: {}x{}", src_w, src_h));
        }
        if (src_w, src_h) == (self.w, self.h) {
            return Ok(());
        }

        let (gw, gh) = grid_dims(src_w, src_h, self.grid_step);
        let (rw, rh) = level_dims(src_w, src_h, self.refine_div);

        let a = build_y_chain(&self.device, src_w, src_h)?;
        let b = build_y_chain(&self.device, src_w, src_h)?;
        let flow_ab = FlowField::new(&self.device, gw, gh, rw, rh)?;
        let flow_ba = FlowField::new(&self.device, gw, gh, rw, rh)?;
        let out = make_texture(&self.device, src_w, src_h, MTLPixelFormat::BGRA8Unorm)?;

        self.a = a;
        self.b = b;
        self.flow_ab = flow_ab;
        self.flow_ba = flow_ba;
        self.out = out;
        self.w = src_w;
        self.h = src_h;
        self.gw = gw;
        self.gh = gh;
        self.rw = rw;
        self.rh = rh;
        self.reset_history();
        Ok(())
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

    /// Unconditional access to the previous real frame (used by the neural path once ready).
    pub(crate) fn prev_tex(&self) -> &ProtocolObject<dyn MTLTexture> {
        &self.a.rgba
    }

    /// Unconditional access to the current real frame.
    pub(crate) fn cur_tex(&self) -> &ProtocolObject<dyn MTLTexture> {
        &self.b.rgba
    }

    /// Unconditional access to the classic output texture.
    pub(crate) fn out_tex(&self) -> &ProtocolObject<dyn MTLTexture> {
        &self.out
    }

    /// Records that a frame was synthesized, regardless of which engine produced it.
    pub(crate) fn mark_output(&mut self) {
        self.has_output = true;
    }

    fn flow_clamp_px(&self) -> f32 {
        // Upper bound on what the coarse-to-fine search could ever produce:
        // `searchR` eighth-level pixels plus the local refine/parabola margin.
        // The artifact-suppression clamp must never clip valid in-range motion,
        // otherwise cycle consistency breaks and `warp_blend` falls back to a
        // temporal ghost on fast motion.
        let search_bound = self.coarse_r.max(1) as f32 * 8.0
            + self.refine_r.clamp(1, 2) as f32 * 4.0
            + 1.0;
        (self.clamp_frac * self.w.min(self.h) as f32).max(search_bound)
    }

    /// Luma level used by the refine search (`1/2` or `1/4`).
    fn refine_level<'a>(&self, chain: &'a YChain) -> &'a ProtocolObject<dyn MTLTexture> {
        if self.refine_div == 2 {
            &chain.half
        } else {
            &chain.quart
        }
    }

    /// One frame copy + swap without any classic pyramid or optical-flow work.
    ///
    /// Used by the neural path, which only consumes the raw RGBA pair (`prev_tex()` /
    /// `cur_tex()`). `previous_frame()` / `current_frame()` / `ready()` stay valid because
    /// the ping-pong swap and the blit still happen here.
    pub fn copy_real_frame(&mut self, src_rgba: &ProtocolObject<dyn MTLTexture>) {
        self.has_output = false;
        if self.has_cur {
            std::mem::swap(&mut self.a, &mut self.b);
            self.has_prev = true;
        }

        let cmd = self
            .queue
            .commandBuffer()
            .expect("Failed to create MTLCommandBuffer");
        self.blit_frame(&cmd, src_rgba);
        cmd.commit();

        self.has_cur = true;
        // The brightness pyramids were not refreshed for this frame; rebuild both chains if the
        // classic pipeline is used again.
        self.pyramid_stale = true;
    }

    /// Blits the captured RGBA frame into the current (`b`) chain.
    fn blit_frame(
        &self,
        cmd: &ProtocolObject<dyn MTLCommandBuffer>,
        src_rgba: &ProtocolObject<dyn MTLTexture>,
    ) {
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

    /// Submits a new real frame to the GPU (copies into b.rgba, builds the brightness pyramid,
    /// and recomputes the bidirectional flow pair `A -> B` / `B -> A`).
    pub fn on_new_real_frame(&mut self, src_rgba: &ProtocolObject<dyn MTLTexture>) {
        self.has_output = false;
        if self.has_cur {
            std::mem::swap(&mut self.a, &mut self.b);
            self.has_prev = true;
        }

        let cmd = self
            .queue
            .commandBuffer()
            .expect("Failed to create MTLCommandBuffer");

        // 1. Copy the incoming texture into b.rgba via BlitCommandEncoder
        self.blit_frame(&cmd, src_rgba);

        // 2. Compute the brightness pyramids (rgba -> half -> quart -> eighth) and, if a pair
        //    exists, the forward and backward optical flow.
        //    If the previous frames only went through `copy_real_frame`, the swapped-in `a` chain
        //    has a stale pyramid, so rebuild it as well.
        let rebuild_prev = std::mem::take(&mut self.pyramid_stale);
        {
            let enc = cmd
                .computeCommandEncoder()
                .expect("Failed to create MTLComputeCommandEncoder");

            encode_y_chain(&enc, &self.pso_to_y, &self.pso_down2x, &self.b, self.w, self.h);
            if rebuild_prev && self.has_prev {
                encode_y_chain(&enc, &self.pso_to_y, &self.pso_down2x, &self.a, self.w, self.h);
            }

            if self.has_prev {
                let cb_coarse = FgCb {
                    src_size: [self.w, self.h],
                    dst_size: [self.gw, self.gh],
                    search_r: self.coarse_r,
                    refine_r: self.refine_r,
                    grid_step: self.grid_step,
                    flow_clamp: self.flow_clamp_px(),
                    ..Default::default()
                };

                // Coarse pass, 1/16 init + 1/8 search. The kernel resolves `d` such that
                // `texPrev(center + d) ~ texCur(center)`, i.e. the vector points from the
                // `texCur` frame into the `texPrev` frame:
                //   A -> B : texPrev = b (target), texCur = a (source)
                //   B -> A : texPrev = a (target), texCur = b (source)
                dispatch_2d(
                    &enc,
                    &self.pso_coarse,
                    &[
                        Some(&self.b.sixteenth),
                        Some(&self.a.sixteenth),
                        Some(&self.b.eighth),
                        Some(&self.a.eighth),
                        Some(&self.flow_ab.coarse),
                    ],
                    &[],
                    &cb_coarse,
                    self.gw,
                    self.gh,
                );
                dispatch_2d(
                    &enc,
                    &self.pso_coarse,
                    &[
                        Some(&self.a.sixteenth),
                        Some(&self.b.sixteenth),
                        Some(&self.a.eighth),
                        Some(&self.b.eighth),
                        Some(&self.flow_ba.coarse),
                    ],
                    &[],
                    &cb_coarse,
                    self.gw,
                    self.gh,
                );

                // Dense refine pass on the preset's luma level.
                let cb_refine = FgCb {
                    src_size: [self.w, self.h],
                    dst_size: [self.rw, self.rh],
                    search_r: self.coarse_r,
                    refine_r: self.refine_r,
                    grid_step: self.grid_step,
                    flow_clamp: self.flow_clamp_px(),
                    ..Default::default()
                };
                let (ya, yb) = (self.refine_level(&self.a), self.refine_level(&self.b));

                dispatch_2d(
                    &enc,
                    &self.pso_refine,
                    &[
                        Some(yb),
                        Some(ya),
                        Some(&self.flow_ab.coarse),
                        Some(&self.flow_ab.temp),
                    ],
                    &[Some(&self.sam_linear)],
                    &cb_refine,
                    self.rw,
                    self.rh,
                );
                dispatch_2d(
                    &enc,
                    &self.pso_refine,
                    &[
                        Some(ya),
                        Some(yb),
                        Some(&self.flow_ba.coarse),
                        Some(&self.flow_ba.temp),
                    ],
                    &[Some(&self.sam_linear)],
                    &cb_refine,
                    self.rw,
                    self.rh,
                );

                // Edge-aware cross-bilateral filter, guided by the luma of the frame the
                // field is defined on (A for `flow_ab`, B for `flow_ba`).
                let cb_smooth = FgCb {
                    src_size: [self.w, self.h],
                    dst_size: [self.rw, self.rh],
                    refine_r: self.refine_r,
                    grid_step: self.grid_step,
                    ..Default::default()
                };
                dispatch_2d(
                    &enc,
                    &self.pso_smooth,
                    &[
                        Some(ya),
                        Some(&self.flow_ab.temp),
                        Some(&self.flow_ab.refined),
                    ],
                    &[],
                    &cb_smooth,
                    self.rw,
                    self.rh,
                );
                dispatch_2d(
                    &enc,
                    &self.pso_smooth,
                    &[
                        Some(yb),
                        Some(&self.flow_ba.temp),
                        Some(&self.flow_ba.refined),
                    ],
                    &[],
                    &cb_smooth,
                    self.rw,
                    self.rh,
                );
            }

            enc.endEncoding();
        }

        cmd.commit();
        self.has_cur = true;
    }

    /// Synthesizes an intermediate frame at position t [0.0..1.04] and returns the output texture `out`
    pub fn generate(&mut self, t: f64) -> &ProtocolObject<dyn MTLTexture> {
        if !self.ready() {
            return &self.b.rgba;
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
            flow_clamp: self.flow_clamp_px(),
            grid_step: self.grid_step,
            ..Default::default()
        };

        dispatch_2d(
            &enc,
            &self.pso_blend,
            &[
                Some(&self.a.rgba),
                Some(&self.b.rgba),
                Some(&self.flow_ab.refined),
                Some(&self.flow_ba.refined),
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
}

/// Refine level divisor: `Performance` refines on the `1/4` luma level, `Balanced` and
/// `Quality` on the `1/2` level.
fn refine_divisor(quality: FgQuality) -> u32 {
    match quality {
        FgQuality::Performance => 4,
        FgQuality::Balanced | FgQuality::Quality => 2,
    }
}

/// Coarse flow grid dimensions (`1/8` by default, one vector per `grid_step` pixels).
fn grid_dims(w: u32, h: u32, grid_step: i32) -> (u32, u32) {
    let step = grid_step.max(1) as u32;
    (w.div_ceil(step).max(1), h.div_ceil(step).max(1))
}

/// Dimensions of a luma level, identical to the ones `build_y_chain` allocates.
fn level_dims(w: u32, h: u32, div: u32) -> (u32, u32) {
    let half_w = (w / 2).max(1);
    let half_h = (h / 2).max(1);
    if div == 2 {
        (half_w, half_h)
    } else {
        ((half_w / 2).max(1), (half_h / 2).max(1))
    }
}

/// Encodes the `rgba_to_y` + `downsample2x` passes for one frame chain.
fn encode_y_chain(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    pso_to_y: &ProtocolObject<dyn MTLComputePipelineState>,
    pso_down2x: &ProtocolObject<dyn MTLComputePipelineState>,
    chain: &YChain,
    w: u32,
    h: u32,
) {
    let half_w = (w / 2).max(1);
    let half_h = (h / 2).max(1);
    let quart_w = (half_w / 2).max(1);
    let quart_h = (half_h / 2).max(1);
    let eighth_w = (quart_w / 2).max(1);
    let eighth_h = (quart_h / 2).max(1);
    let sixteenth_w = (eighth_w / 2).max(1);
    let sixteenth_h = (eighth_h / 2).max(1);

    // rgba -> half
    let cb_to_y = FgCb {
        src_size: [w, h],
        dst_size: [half_w, half_h],
        ..Default::default()
    };
    dispatch_2d(
        enc,
        pso_to_y,
        &[Some(&chain.rgba), Some(&chain.half)],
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
        enc,
        pso_down2x,
        &[Some(&chain.half), Some(&chain.quart)],
        &[],
        &cb_down,
        quart_w,
        quart_h,
    );

    // quart -> eighth (coarse flow level)
    let cb_eighth = FgCb {
        src_size: [quart_w, quart_h],
        dst_size: [eighth_w, eighth_h],
        ..Default::default()
    };
    dispatch_2d(
        enc,
        pso_down2x,
        &[Some(&chain.quart), Some(&chain.eighth)],
        &[],
        &cb_eighth,
        eighth_w,
        eighth_h,
    );

    // eighth -> sixteenth (coarse-flow search initialisation level)
    let cb_sixteenth = FgCb {
        src_size: [eighth_w, eighth_h],
        dst_size: [sixteenth_w, sixteenth_h],
        ..Default::default()
    };
    dispatch_2d(
        enc,
        pso_down2x,
        &[Some(&chain.eighth), Some(&chain.sixteenth)],
        &[],
        &cb_sixteenth,
        sixteenth_w,
        sixteenth_h,
    );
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

pub(crate) fn make_texture(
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
    let eighth_w = (quart_w / 2).max(1);
    let eighth_h = (quart_h / 2).max(1);
    let sixteenth_w = (eighth_w / 2).max(1);
    let sixteenth_h = (eighth_h / 2).max(1);

    Ok(YChain {
        rgba: make_texture(device, w, h, MTLPixelFormat::BGRA8Unorm)?,
        half: make_texture(device, half_w, half_h, MTLPixelFormat::R8Unorm)?,
        quart: make_texture(device, quart_w, quart_h, MTLPixelFormat::R8Unorm)?,
        eighth: make_texture(device, eighth_w, eighth_h, MTLPixelFormat::R8Unorm)?,
        sixteenth: make_texture(device, sixteenth_w, sixteenth_h, MTLPixelFormat::R8Unorm)?,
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
        width: width.div_ceil(8) as usize,
        height: height.div_ceil(8) as usize,
        depth: 1,
    };
    enc.dispatchThreadgroups_threadsPerThreadgroup(grid_size, tg_size);
}

#[cfg(test)]
mod tests {
    use super::*;
    use objc2_metal::{MTLCreateSystemDefaultDevice, MTLRegion, MTLStorageMode};

    fn half_to_f32(h: u16) -> f32 {
        let sign = ((h >> 15) & 1) as u32;
        let exp = ((h >> 10) & 0x1f) as u32;
        let mant = (h & 0x3ff) as u32;
        let bits = if exp == 0 {
            if mant == 0 {
                sign << 31
            } else {
                let mut e: i32 = 127 - 15 + 1;
                let mut m = mant;
                while m & 0x400 == 0 {
                    m <<= 1;
                    e -= 1;
                }
                m &= 0x3ff;
                (sign << 31) | ((e as u32) << 23) | (m << 13)
            }
        } else if exp == 31 {
            (sign << 31) | (0xff << 23) | (mant << 13)
        } else {
            (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13)
        };
        f32::from_bits(bits)
    }

    fn shared_texture(
        device: &ProtocolObject<dyn MTLDevice>,
        format: MTLPixelFormat,
        w: u32,
        h: u32,
    ) -> Retained<ProtocolObject<dyn MTLTexture>> {
        let desc = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                format,
                w as usize,
                h as usize,
                false,
            )
        };
        desc.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
        desc.setStorageMode(MTLStorageMode::Shared);
        device.newTextureWithDescriptor(&desc).expect("texture")
    }

    fn upload_bgra(tex: &ProtocolObject<dyn MTLTexture>, w: u32, h: u32, bytes: &[u8]) {
        let region = MTLRegion {
            origin: MTLOrigin { x: 0, y: 0, z: 0 },
            size: MTLSize {
                width: w as usize,
                height: h as usize,
                depth: 1,
            },
        };
        unsafe {
            tex.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                region,
                0,
                NonNull::new_unchecked(bytes.as_ptr() as *mut c_void),
                (w * 4) as usize,
            );
        }
    }

    /// Smooth, unbounded 2D value noise in 0..1 (lattice spacing `scale` pixels).
    fn value_noise(x: f32, y: f32, scale: f32, seed: i32) -> f32 {
        let lattice = |ix: i32, iy: i32| -> f32 {
            let mut h = (ix as u32)
                .wrapping_mul(374761393)
                .wrapping_add((iy as u32).wrapping_mul(668265263))
                .wrapping_add((seed as u32).wrapping_mul(2246822519));
            h = (h ^ (h >> 13)).wrapping_mul(1274126177);
            ((h ^ (h >> 16)) & 0xffff) as f32 / 65535.0
        };
        let gx = x / scale;
        let gy = y / scale;
        let x0 = gx.floor() as i32;
        let y0 = gy.floor() as i32;
        let tx = gx - x0 as f32;
        let ty = gy - y0 as f32;
        let sx = tx * tx * (3.0 - 2.0 * tx);
        let sy = ty * ty * (3.0 - 2.0 * ty);
        let a = lattice(x0, y0);
        let b = lattice(x0 + 1, y0);
        let c = lattice(x0, y0 + 1);
        let d = lattice(x0 + 1, y0 + 1);
        let ab = a + (b - a) * sx;
        let cd = c + (d - c) * sx;
        ab + (cd - ab) * sy
    }

    /// High-contrast two-octave texture in 0..1.
    fn texture(x: f32, y: f32, scale: f32, seed: i32) -> f32 {
        let n = 0.65 * value_noise(x, y, scale, seed)
            + 0.35 * value_noise(x * 2.1 + 17.0, y * 2.1 - 9.0, scale, seed + 3);
        0.05 + 0.90 * n
    }

    fn frame_translated(w: u32, h: u32, shift_x: i32, shift_y: i32) -> Vec<u8> {
        let mut out = vec![0u8; (w * h * 4) as usize];
        for y in 0..h as i32 {
            for x in 0..w as i32 {
                let v = texture((x - shift_x) as f32, (y - shift_y) as f32, 20.0, 0);
                let byte = (v.clamp(0.0, 1.0) * 255.0) as u8;
                let i = ((y as u32 * w + x as u32) * 4) as usize;
                out[i] = byte;
                out[i + 1] = byte;
                out[i + 2] = byte;
                out[i + 3] = 255;
            }
        }
        out
    }

    /// Textured scene: neutral foreground square (A: x=[100,140), B: x=[140,180))
    /// over a blue static background. `fg_shift_x` moves the square rigidly.
    fn scene(w: u32, h: u32, fg_shift_x: i32) -> Vec<u8> {
        let mut out = vec![0u8; (w * h * 4) as usize];
        for y in 0..h as i32 {
            for x in 0..w as i32 {
                let in_fg = (100 + fg_shift_x..140 + fg_shift_x).contains(&x)
                    && (60..100).contains(&y);
                let (r, g, b) = if in_fg {
                    let v = 0.9 * texture((x - fg_shift_x) as f32, y as f32, 14.0, 1);
                    (v, v, v)
                } else {
                    let v = 0.9 * texture(x as f32, y as f32, 16.0, 11);
                    (0.15 * v, 0.35 * v, 0.95 * v)
                };
                let i = ((y as u32 * w + x as u32) * 4) as usize;
                out[i] = (b.clamp(0.0, 1.0) * 255.0) as u8;
                out[i + 1] = (g.clamp(0.0, 1.0) * 255.0) as u8;
                out[i + 2] = (r.clamp(0.0, 1.0) * 255.0) as u8;
                out[i + 3] = 255;
            }
        }
        out
    }

    fn read_flow_rgba16(tex: &ProtocolObject<dyn MTLTexture>) -> Vec<f32> {
        let w = tex.width();
        let h = tex.height();
        let mut raw = vec![0u16; w * h * 4];
        let region = MTLRegion {
            origin: MTLOrigin { x: 0, y: 0, z: 0 },
            size: MTLSize {
                width: w,
                height: h,
                depth: 1,
            },
        };
        unsafe {
            tex.getBytes_bytesPerRow_fromRegion_mipmapLevel(
                NonNull::new_unchecked(raw.as_mut_ptr() as *mut c_void),
                w * 8,
                region,
                0,
            );
        }
        raw.into_iter().map(half_to_f32).collect()
    }

    fn read_bgra8(tex: &ProtocolObject<dyn MTLTexture>) -> (u32, u32, Vec<u8>) {
        let w = tex.width() as u32;
        let h = tex.height() as u32;
        let mut raw = vec![0u8; (w * h * 4) as usize];
        let region = MTLRegion {
            origin: MTLOrigin { x: 0, y: 0, z: 0 },
            size: MTLSize {
                width: w as usize,
                height: h as usize,
                depth: 1,
            },
        };
        unsafe {
            tex.getBytes_bytesPerRow_fromRegion_mipmapLevel(
                NonNull::new_unchecked(raw.as_mut_ptr() as *mut c_void),
                (w * 4) as usize,
                region,
                0,
            );
        }
        (w, h, raw)
    }

    fn sync_gpu(queue: &ProtocolObject<dyn MTLCommandQueue>) {
        let cmd = queue.commandBuffer().unwrap();
        cmd.commit();
        cmd.waitUntilCompleted();
    }

    /// Replaces all flow buffers and the output texture with shared-storage ones so the
    /// test can read the GPU results back.
    fn enable_readback(fg: &mut ClassicFlowGen, device: &ProtocolObject<dyn MTLDevice>) {
        let mk = |w: u32, h: u32| shared_texture(device, MTLPixelFormat::RGBA16Float, w, h);
        fg.flow_ab = FlowField {
            coarse: mk(fg.gw, fg.gh),
            temp: mk(fg.rw, fg.rh),
            refined: mk(fg.rw, fg.rh),
        };
        fg.flow_ba = FlowField {
            coarse: mk(fg.gw, fg.gh),
            temp: mk(fg.rw, fg.rh),
            refined: mk(fg.rw, fg.rh),
        };
        fg.out = shared_texture(device, MTLPixelFormat::BGRA8Unorm, fg.w, fg.h);
    }

    #[test]
    fn test_bidirectional_flow_direction() {
        let device = MTLCreateSystemDefaultDevice().expect("No Metal device");
        let queue = device.newCommandQueue().expect("No CommandQueue");
        let w = 320u32;
        let h = 180u32;

        let mut fg = ClassicFlowGen::new(
            device.clone(),
            queue.clone(),
            w,
            h,
            FgQuality::Balanced,
            0.45,
        )
        .expect("ClassicFlowGen::new");
        enable_readback(&mut fg, &device);

        let ta = shared_texture(&device, MTLPixelFormat::BGRA8Unorm, w, h);
        let tb = shared_texture(&device, MTLPixelFormat::BGRA8Unorm, w, h);
        // Global translation of (+8, +2) pixels from A to B.
        upload_bgra(&ta, w, h, &frame_translated(w, h, 0, 0));
        upload_bgra(&tb, w, h, &frame_translated(w, h, 8, 2));

        fg.on_new_real_frame(&ta);
        fg.on_new_real_frame(&tb);
        sync_gpu(&queue);

        let ab = read_flow_rgba16(&fg.flow_ab.refined);
        let ba = read_flow_rgba16(&fg.flow_ba.refined);

        let rw = fg.rw as usize;
        let rh = fg.rh as usize;
        let mut errs_ab = Vec::new();
        let mut errs_ba = Vec::new();
        for ty in (rh / 4)..(3 * rh / 4) {
            for tx in (rw / 4)..(3 * rw / 4) {
                let i = (ty * rw + tx) * 4;
                if ab[i + 2] < 0.25 || ba[i + 2] < 0.25 {
                    continue;
                }
                errs_ab.push(((ab[i] - 8.0).powi(2) + (ab[i + 1] - 2.0).powi(2)).sqrt());
                errs_ba.push(((ba[i] + 8.0).powi(2) + (ba[i + 1] + 2.0).powi(2)).sqrt());
            }
        }
        let median = |v: &mut Vec<f32>| -> f32 {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            if v.is_empty() {
                f32::INFINITY
            } else {
                v[v.len() / 2]
            }
        };
        let med_ab = median(&mut errs_ab);
        let med_ba = median(&mut errs_ba);
        assert!(
            errs_ab.len() > 500,
            "too few confident flow pixels: {}",
            errs_ab.len()
        );
        assert!(med_ab < 0.75, "A->B median error too high: {}", med_ab);
        assert!(med_ba < 0.75, "B->A median error too high: {}", med_ba);
    }

    #[test]
    fn test_bidirectional_occlusion_handling() {
        let device = MTLCreateSystemDefaultDevice().expect("No Metal device");
        let queue = device.newCommandQueue().expect("No CommandQueue");
        let w = 320u32;
        let h = 180u32;

        let mut fg = ClassicFlowGen::new(
            device.clone(),
            queue.clone(),
            w,
            h,
            FgQuality::Balanced,
            0.45,
        )
        .expect("ClassicFlowGen::new");
        enable_readback(&mut fg, &device);

        // Frame A: foreground square at x=[100,140); Frame B: at x=[140,180).
        let ta = shared_texture(&device, MTLPixelFormat::BGRA8Unorm, w, h);
        let tb = shared_texture(&device, MTLPixelFormat::BGRA8Unorm, w, h);
        upload_bgra(&ta, w, h, &scene(w, h, 0));
        upload_bgra(&tb, w, h, &scene(w, h, 40));

        fg.on_new_real_frame(&ta);
        fg.on_new_real_frame(&tb);
        let _ = fg.generate(0.5);
        sync_gpu(&queue);

        let (ow, _, out) = read_bgra8(&fg.out);
        let px = |x: u32, y: u32| -> (f32, f32, f32) {
            let i = ((y * ow + x) * 4) as usize;
            (out[i + 2] as f32, out[i + 1] as f32, out[i] as f32) // R, G, B
        };
        // Foreground is neutral (r~g~b), background is blue (b >> r); a 50/50 ghost
        // lands at b/r ~ 1.7, between the two.
        let is_fg = |c: (f32, f32, f32)| -> bool { c.2 < 1.25 * c.0 + 4.0 && c.0 > 10.0 };
        let is_bg = |c: (f32, f32, f32)| -> bool { c.2 > 2.5 * c.0 + 4.0 && c.2 > 30.0 };

        // At t = 0.5 the foreground covers x in [120, 160).
        let mut stats = Vec::new();
        for (name, x0, x1, want_fg) in [
            ("bg_A_occ", 104u32, 116u32, false),
            ("fg_left", 124u32, 136u32, true),
            ("fg_right", 144u32, 156u32, true),
            ("bg_B_occ", 164u32, 176u32, false),
        ] {
            let mut ok = 0;
            let mut total = 0;
            let mut fg_count = 0;
            let mut bg_count = 0;
            for y in 66..94 {
                for x in x0..x1 {
                    let c = px(x, y);
                    total += 1;
                    if is_fg(c) {
                        fg_count += 1;
                    }
                    if is_bg(c) {
                        bg_count += 1;
                    }
                    if (want_fg && is_fg(c)) || (!want_fg && is_bg(c)) {
                        ok += 1;
                    }
                }
            }
            stats.push(format!(
                "{}: {}/{} ok (fg={} bg={})",
                name, ok, total, fg_count, bg_count
            ));
            assert!(
                ok * 10 >= total * 8,
                "{}: only {}/{} pixels matched the expected visibility ({})",
                name,
                ok,
                total,
                stats[stats.len() - 1]
            );
        }
    }
}
