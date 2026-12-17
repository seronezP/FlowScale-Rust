//! Apple VideoToolbox low-latency frame interpolation engine (`VtFrameGen`).
//!
//! The low-latency `VTFrameProcessor` pipeline only accepts IOSurface-backed
//! 420v (NV12 video-range) pixel buffers. Captured frames arrive as BGRA8Unorm
//! Metal textures, so this module:
//! 1. Converts the captured BGRA texture into a pooled 420v `CVPixelBuffer`
//!    with a Metal compute kernel (`bgra_to_nv12`), mapping the pixel buffer
//!    planes zero-copy through `CVMetalTextureCache`.
//! 2. Feeds the previous/current 420v frames plus the interpolation phase to
//!    `VTLowLatencyFrameInterpolationParameters` and runs
//!    `processWithParameters:error:`.
//! 3. Maps the destination 420v `CVPixelBuffer` back to Metal planes zero-copy
//!    and converts it to a reusable BGRA8Unorm texture (`nv12_to_bgra`) for
//!    the presenter.

use std::ptr::NonNull;

use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2::AnyThread;
use objc2_core_foundation::{
    kCFTypeDictionaryKeyCallBacks, kCFTypeDictionaryValueCallBacks, CFDictionary, CFNumber,
    CFNumberType, CFString,
};
use objc2_core_media::{CMTime, CMTimeFlags};
use objc2_core_video::{
    kCVMetalTextureUsage, CVMetalTexture, CVMetalTextureCache, CVMetalTextureGetTexture,
    CVPixelBuffer, CVPixelBufferPool,
};
use objc2_foundation::{NSArray, NSDictionary, NSNumber, NSString};
use objc2_metal::{
    MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice, MTLPixelFormat, MTLSize,
    MTLStorageMode, MTLTexture, MTLTextureDescriptor, MTLTextureUsage,
};
use objc2_video_toolbox::{
    VTFrameProcessor, VTFrameProcessorConfiguration, VTFrameProcessorFrame,
    VTFrameProcessorParameters, VTLowLatencyFrameInterpolationConfiguration,
    VTLowLatencyFrameInterpolationParameters,
};

use crate::shaders::{
    compile_kernel, BGRA_TO_NV12_KERNEL, BGRA_TO_NV12_SHADER, NV12_TO_BGRA_KERNEL,
    NV12_TO_BGRA_SHADER,
};

/// The low-latency configuration exposes `2^3 - 1 = 7` uniformly spaced
/// interpolation phases on a 1/8 grid (1/8 .. 7/8). This covers x2 (0.5),
/// x4 (0.25, 0.5, 0.75) exactly and gives x3 a close match to 1/3 and 2/3.
const INTERPOLATED_FRAMES: isize = 3;
const PHASE_GRID: f32 = 8.0;

const THREADGROUP: usize = 16;

type PlaneTexture = (
    Retained<ProtocolObject<dyn MTLTexture>>,
    Retained<CVMetalTexture>,
);
type ConversionCmd = (
    Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    Vec<Retained<CVMetalTexture>>,
);

/// One converted source frame held as an IOSurface-backed 420v `CVPixelBuffer`.
struct VtInput {
    pb: Retained<CVPixelBuffer>,
    ts: CMTime,
}

/// Apple VideoToolbox low-latency frame interpolation engine.
pub struct VtFrameGen {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    w: u32,
    h: u32,

    processor: Retained<VTFrameProcessor>,
    _config: Retained<VTLowLatencyFrameInterpolationConfiguration>,
    source_pool: Retained<CVPixelBufferPool>,
    texture_cache: Retained<CVMetalTextureCache>,

    pso_to_nv12: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pso_to_bgra: Retained<ProtocolObject<dyn MTLComputePipelineState>>,

    prev: Option<VtInput>,
    cur: Option<VtInput>,
    frame_index: i64,

    out_pb: Retained<CVPixelBuffer>,
    out_tex: Retained<ProtocolObject<dyn MTLTexture>>,
    has_output: bool,

    pending_in_cmd: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    pending_in_images: Vec<Retained<CVMetalTexture>>,
    pending_out_cmd: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    pending_out_images: Vec<Retained<CVMetalTexture>>,

    error_logged: bool,
}

impl VtFrameGen {
    /// Runtime support probe for VideoToolbox low-latency frame interpolation.
    pub fn is_supported() -> bool {
        unsafe { VTLowLatencyFrameInterpolationConfiguration::isSupported() }
    }

    pub fn new(
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        w: u32,
        h: u32,
    ) -> Result<Self, String> {
        if !Self::is_supported() {
            return Err("VTLowLatencyFrameInterpolationConfiguration is unsupported".to_string());
        }
        if w == 0 || h == 0 || !w.is_multiple_of(2) || !h.is_multiple_of(2) {
            return Err(format!(
                "VT engine requires non-zero even dimensions, got {}x{}",
                w, h
            ));
        }

        let config = unsafe {
            VTLowLatencyFrameInterpolationConfiguration::initWithFrameWidth_frameHeight_numberOfInterpolatedFrames(
                VTLowLatencyFrameInterpolationConfiguration::alloc(),
                w as isize,
                h as isize,
                INTERPOLATED_FRAMES,
            )
        }
        .ok_or_else(|| "Failed to create VTLowLatencyFrameInterpolationConfiguration".to_string())?;

        let source_attrs = unsafe { config.sourcePixelBufferAttributes() };
        let destination_attrs = unsafe { config.destinationPixelBufferAttributes() };
        let source_pool = make_pool(&source_attrs)?;
        let destination_pool = make_pool(&destination_attrs)?;

        let processor = unsafe { VTFrameProcessor::new() };
        let config_proto: &ProtocolObject<dyn VTFrameProcessorConfiguration> =
            ProtocolObject::from_ref(&*config);
        unsafe { processor.startSessionWithConfiguration_error(config_proto) }
            .map_err(|e| format!("VTFrameProcessor startSession failed: {:?}", e))?;

        let texture_cache = create_texture_cache(&device)?;

        let pso_to_nv12 = make_pso(&device, BGRA_TO_NV12_SHADER, BGRA_TO_NV12_KERNEL)?;
        let pso_to_bgra = make_pso(&device, NV12_TO_BGRA_SHADER, NV12_TO_BGRA_KERNEL)?;

        let out_pb = new_pool_buffer(&destination_pool)?;
        let out_tex = make_output_texture(&device, w, h)?;

        Ok(Self {
            device,
            queue,
            w,
            h,
            processor,
            _config: config,
            source_pool,
            texture_cache,
            pso_to_nv12,
            pso_to_bgra,
            prev: None,
            cur: None,
            frame_index: 0,
            out_pb,
            out_tex,
            has_output: false,
            pending_in_cmd: None,
            pending_in_images: Vec::new(),
            pending_out_cmd: None,
            pending_out_images: Vec::new(),
            error_logged: false,
        })
    }

    pub fn width(&self) -> u32 {
        self.w
    }

    pub fn height(&self) -> u32 {
        self.h
    }

    pub fn ready(&self) -> bool {
        self.prev.is_some() && self.cur.is_some()
    }

    pub fn last_output(&self) -> Option<&ProtocolObject<dyn MTLTexture>> {
        if self.has_output {
            Some(&self.out_tex)
        } else {
            None
        }
    }

    /// Rebuilds the VideoToolbox session for a new source resolution. The
    /// `VTLowLatencyFrameInterpolationConfiguration` binds the frame size at
    /// session start, so a fullscreen/windowed transition needs a fresh
    /// session. History is dropped with the old session.
    pub fn resize(&mut self, w: u32, h: u32) -> Result<(), String> {
        if (w, h) == (self.w, self.h) {
            return Ok(());
        }
        let rebuilt = Self::new(self.device.clone(), self.queue.clone(), w, h)?;
        *self = rebuilt;
        Ok(())
    }

    /// Drops the previous/current pair so the next two real frames restart the
    /// interpolation history (used when switching to the VT engine).
    pub fn reset_history(&mut self) {
        let _ = self.wait_pending_input();
        let _ = self.wait_pending_output();
        self.prev = None;
        self.cur = None;
        self.frame_index = 0;
        self.has_output = false;
    }

    /// Converts a newly captured BGRA texture into a 420v `CVPixelBuffer` and
    /// advances the previous/current pair. The conversion is queued on the
    /// shared Metal queue; `generate` waits for it before invoking VideoToolbox.
    pub fn on_new_real_frame(
        &mut self,
        src_rgba: &ProtocolObject<dyn MTLTexture>,
    ) -> Result<(), String> {
        // Flush the output conversion from the previous generated frame so
        // `out_pb` can be overwritten by the next VideoToolbox call safely.
        self.wait_pending_output()?;

        let new_pb = new_pool_buffer(&self.source_pool)?;
        let (cmd, images) = self.encode_bgra_to_nv12(src_rgba, &new_pb)?;

        self.prev = self.cur.take();
        self.frame_index += 1;
        self.cur = Some(VtInput {
            pb: new_pb,
            ts: make_time(self.frame_index * 1000, 60000),
        });

        // Keep the newly created CVMetalTexture wrappers alive until a later
        // wait observes completion. Since command buffers on a single queue run
        // in commit order, waiting for the newest one covers older ones too.
        self.pending_in_images.extend(images);
        self.pending_in_cmd = Some(cmd);
        Ok(())
    }

    /// Interpolates between the previous and current real frames at `t`
    /// (0.0 = previous, 1.0 = current). Returns `None` on failure/unavailable.
    pub fn generate(&mut self, t: f32) -> Option<&ProtocolObject<dyn MTLTexture>> {
        if !self.ready() {
            return None;
        }
        if let Err(e) = self.wait_pending_input() {
            self.log_error_once(&e);
            return None;
        }
        // The previous frame's output conversion must be done reading `out_pb`
        // before VideoToolbox writes the next interpolated frame into it.
        if let Err(e) = self.wait_pending_output() {
            self.log_error_once(&e);
            return None;
        }

        let (Some(prev), Some(cur)) = (self.prev.as_ref(), self.cur.as_ref()) else {
            return None;
        };

        // Snap to the nearest available 1/8 grid point strictly inside (0, 1).
        let k = (t.clamp(0.0, 1.0) * PHASE_GRID)
            .round()
            .clamp(1.0, PHASE_GRID - 1.0);
        let phase = k / PHASE_GRID;

        let out_ts_value = prev.ts.value
            + ((cur.ts.value - prev.ts.value) as f64 * phase as f64).round() as i64;
        let out_ts = make_time(out_ts_value, prev.ts.timescale);

        let prev_frame = unsafe {
            VTFrameProcessorFrame::initWithBuffer_presentationTimeStamp(
                VTFrameProcessorFrame::alloc(),
                &prev.pb,
                prev.ts,
            )
        }?;
        let cur_frame = unsafe {
            VTFrameProcessorFrame::initWithBuffer_presentationTimeStamp(
                VTFrameProcessorFrame::alloc(),
                &cur.pb,
                cur.ts,
            )
        }?;
        let dst_frame = unsafe {
            VTFrameProcessorFrame::initWithBuffer_presentationTimeStamp(
                VTFrameProcessorFrame::alloc(),
                &self.out_pb,
                out_ts,
            )
        }?;

        let phase_num = NSNumber::numberWithFloat(phase);
        let phases = NSArray::from_slice(&[&*phase_num]);
        let destinations = NSArray::from_slice(&[&*dst_frame]);

        let params = unsafe {
            VTLowLatencyFrameInterpolationParameters::initWithSourceFrame_previousFrame_interpolationPhase_destinationFrames(
                VTLowLatencyFrameInterpolationParameters::alloc(),
                &cur_frame,
                &prev_frame,
                &phases,
                &destinations,
            )
        }?;
        let params_proto: &ProtocolObject<dyn VTFrameProcessorParameters> =
            ProtocolObject::from_ref(&*params);

        if let Err(e) = unsafe { self.processor.processWithParameters_error(params_proto) } {
            self.log_error_once(&format!("VTFrameProcessor process failed: {:?}", e));
            return None;
        }

        // Map the 420v output CVPixelBuffer planes via CVMetalTextureCache
        // (zero CPU copy) and convert to the presentable BGRA texture.
        match self.encode_nv12_to_bgra() {
            Ok((cmd, images)) => {
                self.pending_out_images.extend(images);
                self.pending_out_cmd = Some(cmd);
                self.has_output = true;
                self.error_logged = false;
                Some(&self.out_tex)
            }
            Err(e) => {
                self.log_error_once(&e);
                None
            }
        }
    }

    fn log_error_once(&mut self, msg: &str) {
        if !self.error_logged {
            eprintln!("[VT] {}", msg);
            self.error_logged = true;
        }
    }

    fn wait_pending_input(&mut self) -> Result<(), String> {
        let result = match self.pending_in_cmd.take() {
            Some(cmd) => wait_command(&cmd),
            None => Ok(()),
        };
        self.pending_in_images.clear();
        result
    }

    fn wait_pending_output(&mut self) -> Result<(), String> {
        let result = match self.pending_out_cmd.take() {
            Some(cmd) => wait_command(&cmd),
            None => Ok(()),
        };
        self.pending_out_images.clear();
        result
    }

    fn encode_bgra_to_nv12(
        &self,
        src_rgba: &ProtocolObject<dyn MTLTexture>,
        dst_pb: &CVPixelBuffer,
    ) -> Result<ConversionCmd, String> {
        let (y_tex, y_img) = create_plane_texture(
            &self.texture_cache,
            dst_pb,
            MTLPixelFormat::R8Unorm,
            self.w as usize,
            self.h as usize,
            0,
        )?;
        let (uv_tex, uv_img) = create_plane_texture(
            &self.texture_cache,
            dst_pb,
            MTLPixelFormat::RG8Unorm,
            (self.w / 2) as usize,
            (self.h / 2) as usize,
            1,
        )?;

        let cmd = self
            .queue
            .commandBuffer()
            .ok_or_else(|| "Failed to create MTLCommandBuffer".to_string())?;
        let enc = cmd
            .computeCommandEncoder()
            .ok_or_else(|| "Failed to create MTLComputeCommandEncoder".to_string())?;
        enc.setComputePipelineState(&self.pso_to_nv12);
        unsafe {
            enc.setTexture_atIndex(Some(src_rgba), 0);
            enc.setTexture_atIndex(Some(&y_tex), 1);
            enc.setTexture_atIndex(Some(&uv_tex), 2);
        }
        dispatch_2d(&enc, self.w, self.h);
        enc.endEncoding();
        cmd.commit();

        Ok((cmd, vec![y_img, uv_img]))
    }

    fn encode_nv12_to_bgra(&self) -> Result<ConversionCmd, String> {
        let (y_tex, y_img) = create_plane_texture(
            &self.texture_cache,
            &self.out_pb,
            MTLPixelFormat::R8Unorm,
            self.w as usize,
            self.h as usize,
            0,
        )?;
        let (uv_tex, uv_img) = create_plane_texture(
            &self.texture_cache,
            &self.out_pb,
            MTLPixelFormat::RG8Unorm,
            (self.w / 2) as usize,
            (self.h / 2) as usize,
            1,
        )?;

        let cmd = self
            .queue
            .commandBuffer()
            .ok_or_else(|| "Failed to create MTLCommandBuffer".to_string())?;
        let enc = cmd
            .computeCommandEncoder()
            .ok_or_else(|| "Failed to create MTLComputeCommandEncoder".to_string())?;
        enc.setComputePipelineState(&self.pso_to_bgra);
        unsafe {
            enc.setTexture_atIndex(Some(&y_tex), 0);
            enc.setTexture_atIndex(Some(&uv_tex), 1);
            enc.setTexture_atIndex(Some(&self.out_tex), 2);
        }
        dispatch_2d(&enc, self.w, self.h);
        enc.endEncoding();
        cmd.commit();

        Ok((cmd, vec![y_img, uv_img]))
    }
}

impl Drop for VtFrameGen {
    fn drop(&mut self) {
        let _ = self.wait_pending_input();
        let _ = self.wait_pending_output();
        unsafe { self.processor.endSession() };
    }
}

fn make_time(value: i64, timescale: i32) -> CMTime {
    CMTime {
        value,
        timescale,
        flags: CMTimeFlags::Valid,
        epoch: 0,
    }
}

fn make_pool(
    attrs: &NSDictionary<NSString, AnyObject>,
) -> Result<Retained<CVPixelBufferPool>, String> {
    let cf_attrs: &CFDictionary = unsafe { &*(attrs as *const _ as *const CFDictionary) };
    let mut out: *mut CVPixelBufferPool = std::ptr::null_mut();
    let ret = unsafe {
        CVPixelBufferPool::create(
            None,
            None,
            Some(cf_attrs),
            NonNull::new(&mut out as *mut _).unwrap(),
        )
    };
    if ret != 0 || out.is_null() {
        return Err(format!("CVPixelBufferPoolCreate failed: {}", ret));
    }
    Ok(unsafe { Retained::retain(out).unwrap() })
}

fn new_pool_buffer(pool: &CVPixelBufferPool) -> Result<Retained<CVPixelBuffer>, String> {
    let mut out: *mut CVPixelBuffer = std::ptr::null_mut();
    let ret = unsafe {
        CVPixelBufferPool::create_pixel_buffer(
            None,
            pool,
            NonNull::new(&mut out as *mut _).unwrap(),
        )
    };
    if ret != 0 || out.is_null() {
        return Err(format!("CVPixelBufferPoolCreatePixelBuffer failed: {}", ret));
    }
    Ok(unsafe { Retained::retain(out).unwrap() })
}

fn create_texture_cache(
    device: &ProtocolObject<dyn MTLDevice>,
) -> Result<Retained<CVMetalTextureCache>, String> {
    let mut out: *mut CVMetalTextureCache = std::ptr::null_mut();
    let ret = unsafe {
        CVMetalTextureCache::create(
            None,
            None,
            device,
            None,
            NonNull::new(&mut out as *mut _).unwrap(),
        )
    };
    if ret != 0 || out.is_null() {
        return Err(format!("CVMetalTextureCacheCreate failed: {}", ret));
    }
    Ok(unsafe { Retained::retain(out).unwrap() })
}

fn create_plane_texture(
    cache: &CVMetalTextureCache,
    pb: &CVPixelBuffer,
    format: MTLPixelFormat,
    width: usize,
    height: usize,
    plane: usize,
) -> Result<PlaneTexture, String> {
    // Explicitly request `MTLTextureUsage::ShaderRead` so the NV12 planes are
    // valid for `access::sample` / `access::read` in the VT conversion shaders
    // under Metal API validation (rather than relying on the implicit default).
    let usage_value = MTLTextureUsage::ShaderRead.0 as i64;
    let usage_number = unsafe {
        CFNumber::new(
            None,
            CFNumberType::SInt64Type,
            &usage_value as *const i64 as *const std::ffi::c_void,
        )
    }
    .ok_or_else(|| format!("Failed to create CVMetalTextureUsage number (plane {})", plane))?;
    let usage_key = unsafe { kCVMetalTextureUsage as *const CFString as *const std::ffi::c_void };
    let mut keys = [usage_key];
    let mut values = [&*usage_number as *const CFNumber as *const std::ffi::c_void];
    let attributes = unsafe {
        CFDictionary::new(
            None,
            keys.as_mut_ptr(),
            values.as_mut_ptr(),
            1,
            &kCFTypeDictionaryKeyCallBacks,
            &kCFTypeDictionaryValueCallBacks,
        )
    }
    .ok_or_else(|| format!("Failed to create CVMetalTexture attributes (plane {})", plane))?;

    let mut out: *mut CVMetalTexture = std::ptr::null_mut();
    let ret = unsafe {
        CVMetalTextureCache::create_texture_from_image(
            None,
            cache,
            pb,
            Some(&attributes),
            format,
            width,
            height,
            plane,
            NonNull::new(&mut out as *mut _).unwrap(),
        )
    };
    if ret != 0 || out.is_null() {
        return Err(format!(
            "CVMetalTextureCacheCreateTextureFromImage failed: {} (plane {})",
            ret, plane
        ));
    }
    let image = unsafe { Retained::retain(out).unwrap() };
    let texture = CVMetalTextureGetTexture(&image)
        .ok_or_else(|| format!("CVMetalTextureGetTexture returned null (plane {})", plane))?;
    if !texture.usage().contains(MTLTextureUsage::ShaderRead) {
        return Err(format!(
            "CVMetalTexture plane {} is missing MTLTextureUsage::ShaderRead",
            plane
        ));
    }
    Ok((texture, image))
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

fn make_output_texture(
    device: &ProtocolObject<dyn MTLDevice>,
    w: u32,
    h: u32,
) -> Result<Retained<ProtocolObject<dyn MTLTexture>>, String> {
    let desc = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            MTLPixelFormat::BGRA8Unorm,
            w.max(1) as usize,
            h.max(1) as usize,
            false,
        )
    };
    desc.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
    desc.setStorageMode(MTLStorageMode::Shared);
    device
        .newTextureWithDescriptor(&desc)
        .ok_or_else(|| format!("Failed to allocate VT output texture {}x{}", w, h))
}

fn dispatch_2d(enc: &ProtocolObject<dyn MTLComputeCommandEncoder>, w: u32, h: u32) {
    let tg = MTLSize {
        width: THREADGROUP,
        height: THREADGROUP,
        depth: 1,
    };
    let grid = MTLSize {
        width: (w as usize).div_ceil(THREADGROUP),
        height: (h as usize).div_ceil(THREADGROUP),
        depth: 1,
    };
    enc.dispatchThreadgroups_threadsPerThreadgroup(grid, tg);
}

fn wait_command(cmd: &ProtocolObject<dyn MTLCommandBuffer>) -> Result<(), String> {
    cmd.waitUntilCompleted();
    let status = cmd.status();
    if status == MTLCommandBufferStatus::Completed {
        Ok(())
    } else {
        Err(format!(
            "VT conversion command buffer failed: status={:?} error={:?}",
            status,
            cmd.error()
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::settings::FgQuality;
    use crate::framegen::{EngineKind, FrameGen};
    use objc2_metal::{MTLCreateSystemDefaultDevice, MTLOrigin, MTLRegion};

    fn shared_bgra(
        device: &ProtocolObject<dyn MTLDevice>,
        w: u32,
        h: u32,
    ) -> Retained<ProtocolObject<dyn MTLTexture>> {
        let desc = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                MTLPixelFormat::BGRA8Unorm,
                w as usize,
                h as usize,
                false,
            )
        };
        desc.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
        desc.setStorageMode(MTLStorageMode::Shared);
        device.newTextureWithDescriptor(&desc).expect("texture")
    }

    fn upload_bgra(
        tex: &ProtocolObject<dyn MTLTexture>,
        w: u32,
        h: u32,
        bytes: &[u8],
    ) {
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
                NonNull::new_unchecked(bytes.as_ptr() as *mut std::ffi::c_void),
                (w * 4) as usize,
            );
        }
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
                NonNull::new_unchecked(raw.as_mut_ptr() as *mut std::ffi::c_void),
                (w * 4) as usize,
                region,
                0,
            );
        }
        (w, h, raw)
    }

    fn square_frame(w: u32, h: u32, x0: i32) -> Vec<u8> {
        let mut out = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let inside = (x0..x0 + 32).contains(&(x as i32)) && (70..102).contains(&(y as i32));
                let v = if inside { 230u8 } else { 30u8 };
                let i = ((y * w + x) * 4) as usize;
                out[i] = v;
                out[i + 1] = v;
                out[i + 2] = v;
                out[i + 3] = 255;
            }
        }
        out
    }

    fn centroid_x(w: u32, h: u32, raw: &[u8]) -> f64 {
        let mut sum = 0.0;
        let mut count = 0.0;
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                if raw[i] as i32 > 130 {
                    sum += x as f64;
                    count += 1.0;
                }
            }
        }
        if count == 0.0 {
            f64::NAN
        } else {
            sum / count
        }
    }

    #[test]
    fn test_vt_support_detection_and_fallback() {
        let supported = VtFrameGen::is_supported();
        assert_eq!(
            supported,
            unsafe { VTLowLatencyFrameInterpolationConfiguration::isSupported() }
        );

        let device = MTLCreateSystemDefaultDevice().expect("No Metal device");
        let queue = device.newCommandQueue().expect("No CommandQueue");

        // Odd dimensions make VtFrameGen::new return Err; FrameGen must fall
        // back internally to CLASSIC without panicking while keeping VT selected.
        let odd = FrameGen::new(
            device.clone(),
            queue.clone(),
            257,
            145,
            FgQuality::Performance,
            0.45,
        )
        .expect("FrameGen::new with odd dimensions");
        assert_eq!(odd.engine, EngineKind::Vt);
        assert!(odd.is_fallback());
        assert_eq!(odd.engine_badge(), "VT*");

        let fg = FrameGen::new(device, queue, 320, 180, FgQuality::Performance, 0.45)
            .expect("FrameGen::new");
        assert_eq!(fg.engine, EngineKind::Vt);
        if !supported {
            // On macOS versions without VTLowLatencyFrameInterpolationConfiguration
            // support, the engine remains selected as VT (badge VT*) while the
            // CLASSIC backend runs internally.
            assert!(fg.is_fallback());
            assert_eq!(fg.engine_badge(), "VT*");
            assert_eq!(fg.effective_engine(), EngineKind::Classic);
        } else {
            // Supported systems may still fail VT init for other runtime reasons;
            // either way the selection and fallback badge stay consistent.
            assert_eq!(fg.is_fallback(), fg.engine_badge() == "VT*");
        }
    }

    #[test]
    fn test_vt_interpolates_moving_square() {
        if !VtFrameGen::is_supported() {
            eprintln!("VT low-latency frame interpolation unsupported; skipping");
            return;
        }
        let device = MTLCreateSystemDefaultDevice().expect("No Metal device");
        let queue = device.newCommandQueue().expect("No CommandQueue");
        let w = 320u32;
        let h = 180u32;
        let mut vt = match VtFrameGen::new(device.clone(), queue.clone(), w, h) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("VtFrameGen unavailable: {}; skipping", e);
                return;
            }
        };

        let ta = shared_bgra(&device, w, h);
        let tb = shared_bgra(&device, w, h);
        upload_bgra(&ta, w, h, &square_frame(w, h, 40));
        upload_bgra(&tb, w, h, &square_frame(w, h, 120));

        vt.on_new_real_frame(&ta).expect("convert A");
        vt.on_new_real_frame(&tb).expect("convert B");
        let out = vt.generate(0.5).expect("VT generate");
        let sync = queue.commandBuffer().expect("command buffer");
        sync.commit();
        sync.waitUntilCompleted();

        let (ow, oh, raw) = read_bgra8(out);
        let cx = centroid_x(ow, oh, &raw);
        // A centroid ~55.5, B centroid ~135.5; midpoint should be near 95.5.
        assert!(
            cx > 80.0 && cx < 112.0,
            "expected interpolated centroid between A (~55.5) and B (~135.5), got {}",
            cx
        );
        let mut bright_a = 0usize;
        let mut distance_from_a = 0usize;
        let frame_a = square_frame(w, h, 40);
        for i in (0..raw.len()).step_by(4) {
            let a = frame_a[i] as i32;
            let o = raw[i] as i32;
            if o > 130 {
                bright_a += 1;
            }
            if (o - a).abs() > 40 {
                distance_from_a += 1;
            }
        }
        assert!(bright_a > 0, "generated frame has no bright foreground");
        assert!(
            distance_from_a > (w * h / 100) as usize,
            "generated frame looks like a static duplicate of A"
        );
    }
}
