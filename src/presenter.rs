use std::cell::Cell;
use std::ffi::c_void;
use std::ptr::NonNull;

use objc2::msg_send;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2_foundation::{NSRect, NSSize, NSString};
use objc2_metal::{
    MTLClearColor, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder,
    MTLComputePipelineState, MTLDevice, MTLLibrary, MTLLoadAction, MTLPixelFormat, MTLPrimitiveType,
    MTLRenderCommandEncoder, MTLRenderPassDescriptor, MTLRenderPipelineDescriptor,
    MTLRenderPipelineState, MTLSamplerAddressMode, MTLSamplerDescriptor, MTLSamplerMinMagFilter,
    MTLSamplerState, MTLSize, MTLStorageMode, MTLStoreAction, MTLTexture, MTLTextureDescriptor,
    MTLTextureUsage, MTLViewport,
};
use objc2_metal_fx::{
    MTLFXSpatialScaler, MTLFXSpatialScalerBase, MTLFXSpatialScalerColorProcessingMode,
    MTLFXSpatialScalerDescriptor,
};
use objc2_quartz_core::{CAMetalDrawable, CAMetalLayer};
use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use winit::window::Window;

use crate::shaders::{
    compile_kernel, compile_library, FgCb, LANCZOS3_KERNEL, LANCZOS3_SHADER, PRESENT_SHADER,
};

/// Lanczos-3 upscale compute threadgroup edge (16x16 threads).
const LANCZOS_TG: usize = 16;

/// Largest per-axis magnification `MTLFXSpatialScaler` accepts. Anything above
/// this (e.g. a tiny window stretched across a Retina display) uses Lanczos-3.
const METALFX_MAX_SCALE: f32 = 2.0;

/// Cached MetalFX spatial scaler and its private intermediate target.
struct MetalFxScaler {
    scaler: Retained<ProtocolObject<dyn MTLFXSpatialScaler>>,
    /// Private `BGRA8Unorm`/`RGBA16Float` texture written by MetalFX and sampled
    /// by the final `present_fs` pass.
    upscaled_tex: Retained<ProtocolObject<dyn MTLTexture>>,
    input_width: u32,
    input_height: u32,
    output_width: u32,
    output_height: u32,
    color_format: MTLPixelFormat,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PresentUniforms {
    scale: [f32; 2],
    offset: [f32; 2],
    split_x: f32,
    is_generated: i32,
}

pub struct Presenter {
    layer: Retained<CAMetalLayer>,
    /// `NSView` hosting `layer`. Kept alive so `present` can poll its `bounds`
    /// and resize the layer frame before asking for a drawable.
    ns_view: Retained<AnyObject>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    pso: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    lanczos_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    sam_linear: Retained<ProtocolObject<dyn MTLSamplerState>>,
    sam_point: Retained<ProtocolObject<dyn MTLSamplerState>>,
    /// Intermediate target for the Lanczos-3 fallback upscale pass (matches
    /// the aspect-fitted viewport dimensions).
    lanczos_tex: Option<Retained<ProtocolObject<dyn MTLTexture>>>,
    /// Cached hardware MetalFX spatial scaler (primary upscaler).
    metalfx: Option<MetalFxScaler>,
    /// Cached `MTLFXSpatialScalerDescriptor::supportsDevice` result.
    metalfx_supported: Option<bool>,
    /// Last geometry/format MetalFX rejected, so it is not retried every frame.
    metalfx_failed: Option<(u32, u32, u32, u32, MTLPixelFormat)>,
    /// `true` when the most recent frame was upscaled by MetalFX Spatial.
    metalfx_active: bool,
    drawable_w: Cell<u32>,
    drawable_h: Cell<u32>,
    /// Last `NSView::bounds` size (points) applied to the layer frame.
    layer_frame_size: Cell<(f64, f64)>,
    /// When `true` (fullscreen scaling / Lossless Scaling style), the present pass
    /// always stretches the captured texture across 100% of the CAMetalLayer with
    /// zero side margins, eliminating black bars on the right/bottom edges.
    fullscreen_scale: bool,
}

fn make_upscaled_texture(
    device: &ProtocolObject<dyn MTLDevice>,
    width: u32,
    height: u32,
) -> Option<Retained<ProtocolObject<dyn MTLTexture>>> {
    let desc = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            MTLPixelFormat::BGRA8Unorm,
            width.max(1) as usize,
            height.max(1) as usize,
            false,
        )
    };
    desc.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
    device.newTextureWithDescriptor(&desc)
}

/// Builds an `MTLFXSpatialScaler` for the given geometry/format, or `None` when
/// the device does not support MetalFX Spatial, the magnification is above the
/// 2x limit, or the descriptor fails to create a scaler.
fn create_metalfx_scaler(
    device: &ProtocolObject<dyn MTLDevice>,
    input_width: u32,
    input_height: u32,
    output_width: u32,
    output_height: u32,
    color_format: MTLPixelFormat,
) -> Option<MetalFxScaler> {
    if !unsafe { MTLFXSpatialScalerDescriptor::supportsDevice(device) } {
        return None;
    }
    if output_width as f32 > input_width as f32 * METALFX_MAX_SCALE
        || output_height as f32 > input_height as f32 * METALFX_MAX_SCALE
    {
        return None;
    }

    let desc = unsafe { MTLFXSpatialScalerDescriptor::new() };
    unsafe {
        desc.setInputWidth(input_width as usize);
        desc.setInputHeight(input_height as usize);
        desc.setOutputWidth(output_width as usize);
        desc.setOutputHeight(output_height as usize);
        desc.setColorTextureFormat(color_format);
        desc.setOutputTextureFormat(color_format);
        // Perceptual (sRGB) processing gives the crispest result for game UI
        // and high-contrast blocks.
        desc.setColorProcessingMode(MTLFXSpatialScalerColorProcessingMode::Perceptual);
    }

    let scaler = unsafe { desc.newSpatialScalerWithDevice(device) }?;

    // MetalFX requires a private output texture that includes every usage bit
    // reported by the scaler; also request ShaderRead/ShaderWrite/RenderTarget
    // so the present pass can sample it and future passes can reuse it.
    let usage = unsafe { scaler.outputTextureUsage() }
        | MTLTextureUsage::ShaderRead
        | MTLTextureUsage::ShaderWrite
        | MTLTextureUsage::RenderTarget;
    let tex_desc = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            color_format,
            output_width.max(1) as usize,
            output_height.max(1) as usize,
            false,
        )
    };
    tex_desc.setUsage(usage);
    tex_desc.setStorageMode(MTLStorageMode::Private);
    let upscaled_tex = device.newTextureWithDescriptor(&tex_desc)?;

    Some(MetalFxScaler {
        scaler,
        upscaled_tex,
        input_width,
        input_height,
        output_width,
        output_height,
        color_format,
    })
}

impl Presenter {
    pub fn new(
        window: &Window,
        device: &Retained<ProtocolObject<dyn MTLDevice>>,
        queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    ) -> Result<Self, String> {
        let size = window.inner_size();
        let w = size.width.max(1);
        let h = size.height.max(1);

        let layer = CAMetalLayer::new();
        layer.setDevice(Some(device));
        layer.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
        layer.setFramebufferOnly(true);
        // The present pass clears with `alpha: 0.0` so the aspect-fitted
        // viewport can be surrounded by fully transparent margins. An opaque
        // layer makes WindowServer composite those margins as solid black,
        // which shows up as a black bar on the right edge (notched MacBooks /
        // slight aspect-ratio mismatch). Keep it non-opaque.
        layer.setOpaque(false);
        layer.setDisplaySyncEnabled(false);
        // Triple-buffering prevents VSync from stalling the main loop when
        // presenting Real + Generated frames back-to-back, which would halve
        // the captured input FPS (31 FPS game -> 18.8 FPS FlowScale).
        layer.setMaximumDrawableCount(3);
        layer.setContentsScale(window.scale_factor());
        layer.setDrawableSize(NSSize::new(w as f64, h as f64));

        let handle = window
            .window_handle()
            .map_err(|e| format!("Failed to get window handle: {:?}", e))?;
        let ns_view = match handle.as_raw() {
            RawWindowHandle::AppKit(appkit) => {
                let view_ptr = appkit.ns_view.as_ptr() as *mut AnyObject;
                unsafe {
                    let _: () = msg_send![view_ptr, setWantsLayer: objc2::runtime::Bool::YES];
                    let layer_ptr: *const CAMetalLayer = Retained::as_ptr(&layer);
                    let _: () = msg_send![view_ptr, setLayer: layer_ptr];
                }
                // Retain the hosting view so `present` can query its `bounds`
                // for the layer frame without risking a dangling pointer.
                unsafe { Retained::retain(view_ptr) }
                    .ok_or("Failed to retain the overlay NSView")?
            }
            _ => return Err("Expected AppKit window handle on macOS".to_string()),
        };

        let lib = compile_library(device, PRESENT_SHADER)?;
        let vs_name = NSString::from_str("present_vs");
        let fs_name = NSString::from_str("present_fs");
        let vs_fn = lib
            .newFunctionWithName(&vs_name)
            .ok_or("present_vs not found")?;
        let fs_fn = lib
            .newFunctionWithName(&fs_name)
            .ok_or("present_fs not found")?;

        let desc = MTLRenderPipelineDescriptor::new();
        desc.setVertexFunction(Some(&vs_fn));
        desc.setFragmentFunction(Some(&fs_fn));
        unsafe {
            desc.colorAttachments()
                .objectAtIndexedSubscript(0)
                .setPixelFormat(MTLPixelFormat::BGRA8Unorm);
        }

        let pso = device
            .newRenderPipelineStateWithDescriptor_error(&desc)
            .map_err(|e| format!("Failed to create present render PSO: {:?}", e))?;

        let lanczos_fn = compile_kernel(device, LANCZOS3_SHADER, LANCZOS3_KERNEL)?;
        let lanczos_pso = device
            .newComputePipelineStateWithFunction_error(&lanczos_fn)
            .map_err(|e| format!("Failed to create lanczos3 compute PSO: {:?}", e))?;

        let sam_desc = MTLSamplerDescriptor::new();
        sam_desc.setMinFilter(MTLSamplerMinMagFilter::Linear);
        sam_desc.setMagFilter(MTLSamplerMinMagFilter::Linear);
        sam_desc.setSAddressMode(MTLSamplerAddressMode::ClampToEdge);
        sam_desc.setTAddressMode(MTLSamplerAddressMode::ClampToEdge);
        let sam_linear = device
            .newSamplerStateWithDescriptor(&sam_desc)
            .ok_or("Failed to create linear sampler")?;

        // The Lanczos-3 kernel taps exact texel centres, so it needs a point sampler.
        let point_desc = MTLSamplerDescriptor::new();
        point_desc.setMinFilter(MTLSamplerMinMagFilter::Nearest);
        point_desc.setMagFilter(MTLSamplerMinMagFilter::Nearest);
        point_desc.setSAddressMode(MTLSamplerAddressMode::ClampToEdge);
        point_desc.setTAddressMode(MTLSamplerAddressMode::ClampToEdge);
        let sam_point = device
            .newSamplerStateWithDescriptor(&point_desc)
            .ok_or("Failed to create point sampler")?;

        let lanczos_tex = make_upscaled_texture(device, w, h);

        Ok(Self {
            layer,
            ns_view,
            queue,
            device: device.clone(),
            pso,
            lanczos_pso,
            sam_linear,
            sam_point,
            lanczos_tex,
            metalfx: None,
            metalfx_supported: None,
            metalfx_failed: None,
            metalfx_active: false,
            drawable_w: Cell::new(w),
            drawable_h: Cell::new(h),
            layer_frame_size: Cell::new((0.0, 0.0)),
            fullscreen_scale: true,
        })
    }

    /// Keeps the `CAMetalLayer` frame matched to the hosting `NSView` bounds.
    /// `winit`'s cached view geometry can lag behind a native `NSWindow::setFrame`
    /// (fullscreen overlay snap), leaving a thin unpainted strip on the
    /// right/bottom edges until the layer frame is refreshed.
    fn sync_layer_frame(&self) {
        let bounds: NSRect = unsafe { msg_send![&*self.ns_view, bounds] };
        let size = bounds.size;
        if !size.width.is_finite() || !size.height.is_finite() || size.width <= 0.0 || size.height <= 0.0 {
            return;
        }
        let (last_w, last_h) = self.layer_frame_size.get();
        if (size.width - last_w).abs() < 0.5 && (size.height - last_h).abs() < 0.5 {
            return;
        }
        self.layer_frame_size.set((size.width, size.height));
        let layer_ptr: *const CAMetalLayer = Retained::as_ptr(&self.layer);
        let _: () = unsafe { msg_send![layer_ptr, setFrame: bounds] };
        // Keep `drawableSize` in sync with the view bounds * backing scale factor
        // so `nextDrawable()` always returns a texture matching the full screen.
        let scale = self.layer.contentsScale();
        self.layer.setDrawableSize(NSSize::new(
            size.width * scale,
            size.height * scale,
        ));
    }

    pub fn resize(&mut self, width: u32, height: u32, scale_factor: f64) {
        let w = width.max(1);
        let h = height.max(1);
        let cur_w = self.drawable_w.get();
        let cur_h = self.drawable_h.get();
        if w != cur_w || h != cur_h || self.lanczos_tex.is_none() {
            self.lanczos_tex = make_upscaled_texture(&self.device, w, h);
        }
        self.drawable_w.set(w);
        self.drawable_h.set(h);
        self.layer.setContentsScale(scale_factor);
        self.layer
            .setDrawableSize(NSSize::new(w as f64, h as f64));
    }

    /// Creates (or reuses) the MetalFX spatial scaler for the current geometry.
    ///
    /// The scaler is only recreated when the input/output dimensions or the
    /// color texture format change. Returns `false` when MetalFX Spatial is not
    /// available (unsupported device, > 2x magnification, or creation failure),
    /// in which case the caller must use the Lanczos-3 fallback.
    fn ensure_metalfx_scaler(
        &mut self,
        in_w: u32,
        in_h: u32,
        out_w: u32,
        out_h: u32,
        color_format: MTLPixelFormat,
    ) -> bool {
        let supported = *self.metalfx_supported.get_or_insert_with(|| unsafe {
            MTLFXSpatialScalerDescriptor::supportsDevice(&self.device)
        });
        if !supported {
            return false;
        }

        if let Some(existing) = &self.metalfx {
            if existing.input_width == in_w
                && existing.input_height == in_h
                && existing.output_width == out_w
                && existing.output_height == out_h
                && existing.color_format == color_format
            {
                return true;
            }
        }

        let key = (in_w, in_h, out_w, out_h, color_format);
        if self.metalfx_failed == Some(key) {
            return false;
        }

        let Some(scaler) = create_metalfx_scaler(
            &self.device,
            in_w,
            in_h,
            out_w,
            out_h,
            color_format,
        ) else {
            // Remember the rejected geometry so we do not rebuild a descriptor
            // (and re-log) on every frame.
            self.metalfx = None;
            self.metalfx_failed = Some(key);
            return false;
        };

        println!(
            "[Presenter] MetalFX Spatial initialized ({}x{} -> {}x{})",
            in_w, in_h, out_w, out_h
        );
        self.metalfx = Some(scaler);
        self.metalfx_failed = None;
        true
    }

    /// `true` when the most recent frame was upscaled by MetalFX Spatial.
    pub fn metalfx_active(&self) -> bool {
        self.metalfx_active
    }

    /// Sets whether fullscreen scaling is active. When `true`, `present` always
    /// fills the entire drawable with zero side margins (no black bars).
    pub fn set_fullscreen_scale(&mut self, fs: bool) {
        self.fullscreen_scale = fs;
    }

    pub fn present(
        &mut self,
        tex: &ProtocolObject<dyn MTLTexture>,
        orig_tex: &ProtocolObject<dyn MTLTexture>,
        split_x: f32,
        is_generated: bool,
        use_lanczos: bool,
    ) {
        let _ = use_lanczos;
        // Change-gated: `sync_layer_frame` returns immediately unless the
        // hosting view bounds actually moved, so it never re-issues `setFrame`
        // (and therefore never forces a drawable reallocation) per frame.
        self.sync_layer_frame();
        let Some(drawable) = self.layer.nextDrawable() else {
            return;
        };

        // Query the actual drawable texture size and keep our tracked dimensions
        // and upscale target in sync with the drawable.
        let dst_tex = drawable.texture();
        let out_w = dst_tex.width() as u32;
        let out_h = dst_tex.height() as u32;
        if out_w == 0 || out_h == 0 {
            return;
        }

        // Only bookkeeping here: never allocate from the drawable dimensions.
        // `upscaled_tex` is (re)allocated exclusively by the viewport-sized
        // check below, which compares against the texture's real size, so no
        // Metal texture is ever recreated on a per-frame basis.
        if out_w != self.drawable_w.get() || out_h != self.drawable_h.get() {
            self.drawable_w.set(out_w);
            self.drawable_h.set(out_h);
        }

        // Aspect-preserving viewport rectangle inside the drawable, based on the
        // input capture texture's aspect ratio.
        let tex_w = tex.width().max(1) as u32;
        let tex_h = tex.height().max(1) as u32;
        let src_aspect = tex_w as f32 / tex_h as f32;
        let dst_aspect = out_w as f32 / out_h as f32;
        let aspect_diff = ((src_aspect - dst_aspect) / dst_aspect).abs();

        let (vp_w, vp_h, vp_x, vp_y): (u32, u32, u32, u32) =
            if self.fullscreen_scale {
                // Fullscreen scaling: ALWAYS fill the entire drawable with zero
                // side margins, regardless of aspect ratio mismatch. This
                // eliminates the black vertical bar on the right edge when the
                // captured window aspect (e.g. 1.681 for Minecraft 1708x1016)
                // differs from the display aspect (e.g. 1.600 for 2880x1800).
                // The viewport covers 100% of CAMetalLayer and uniforms are
                // identity so the texture stretches cleanly across the full screen.
                (out_w, out_h, 0, 0)
            } else if aspect_diff <= 0.12 {
                // Within 12% of display aspect: stretch to fill, zero margins.
                (out_w, out_h, 0, 0)
            } else if src_aspect > dst_aspect {
                let w = out_w;
                let h = ((out_w as f32 / src_aspect).round() as u32).clamp(1, out_h);
                (w, h, (out_w - w) / 2, (out_h - h) / 2)
            } else {
                let h = out_h;
                let w = ((out_h as f32 * src_aspect).round() as u32).clamp(1, out_w);
                (w, h, (out_w - w) / 2, (out_h - h) / 2)
            };
        // Any leftover margins (windowed mode only) are cleared to alpha 0 above
        // and composited transparently (non-opaque layer).

        // Any mismatch between the capture texture and the aspect-fitted viewport
        // (fullscreen scaling of a smaller window, or a Retina capture capped at
        // <= 2200px) must be upscaled into the viewport-sized target. MetalFX
        // Spatial is the primary path; Lanczos-3 is the fallback.
        let needs_upscale = tex_w != vp_w || tex_h != vp_h;
        let src_format = tex.pixelFormat();
        let use_metalfx = needs_upscale
            && self.ensure_metalfx_scaler(tex_w, tex_h, vp_w, vp_h, src_format);
        let use_lanczos = needs_upscale && !use_metalfx;
        if use_lanczos {
            let needs_realloc = self.lanczos_tex.as_ref().is_none_or(|up| {
                up.width() as u32 != vp_w || up.height() as u32 != vp_h
            });
            if needs_realloc {
                self.lanczos_tex = make_upscaled_texture(&self.device, vp_w, vp_h);
            }
        }
        self.metalfx_active = use_metalfx;

        // Split-Screen keeps the raw capture on the left (`orig_tex`, bilinear /
        // unscaled) and the MetalFX or Lanczos result on the right. Both are
        // sampled with the same normalized UVs inside the exact same viewport.
        let present_tex: &ProtocolObject<dyn MTLTexture> = if use_metalfx {
            let mfx = self.metalfx.as_ref().expect("MetalFX scaler missing");
            &mfx.upscaled_tex
        } else if use_lanczos {
            match self.lanczos_tex.as_ref() {
                Some(up) if up.width() as u32 == vp_w && up.height() as u32 == vp_h => up,
                _ => tex,
            }
        } else {
            tex
        };

        let uniforms = PresentUniforms {
            // The viewport below already applies the exact aspect-fitted
            // rectangle; the vertex shader's quad transform is identity here.
            scale: [1.0, 1.0],
            offset: [0.0, 0.0],
            split_x,
            is_generated: i32::from(is_generated),
        };

        let cmd = self
            .queue
            .commandBuffer()
            .expect("Failed to create present commandBuffer");

        if use_metalfx {
            let mfx = self.metalfx.as_ref().expect("MetalFX scaler missing");
            unsafe {
                mfx.scaler.setColorTexture(Some(tex));
                mfx.scaler.setOutputTexture(Some(&mfx.upscaled_tex));
                mfx.scaler.setInputContentWidth(tex_w as usize);
                mfx.scaler.setInputContentHeight(tex_h as usize);
                mfx.scaler.encodeToCommandBuffer(&cmd);
            }
        } else if use_lanczos {
            if let Some(up) = self.lanczos_tex.as_ref() {
                let cb = FgCb {
                    src_size: [tex_w, tex_h],
                    dst_size: [vp_w, vp_h],
                    ..Default::default()
                };

                let enc = cmd
                    .computeCommandEncoder()
                    .expect("Failed to create lanczos3 computeCommandEncoder");
                enc.setComputePipelineState(&self.lanczos_pso);
                unsafe {
                    enc.setTexture_atIndex(Some(tex), 0);
                    enc.setTexture_atIndex(Some(&**up), 1);
                    enc.setSamplerState_atIndex(Some(&self.sam_point), 0);
                    let ptr = NonNull::new_unchecked(&cb as *const FgCb as *mut c_void);
                    enc.setBytes_length_atIndex(ptr, std::mem::size_of::<FgCb>(), 0);
                }
                let grid = MTLSize {
                    width: (vp_w as usize).div_ceil(LANCZOS_TG),
                    height: (vp_h as usize).div_ceil(LANCZOS_TG),
                    depth: 1,
                };
                let tg = MTLSize {
                    width: LANCZOS_TG,
                    height: LANCZOS_TG,
                    depth: 1,
                };
                enc.dispatchThreadgroups_threadsPerThreadgroup(grid, tg);
                enc.endEncoding();
            }
        }

        let rpd = MTLRenderPassDescriptor::new();
        unsafe {
            let att = rpd.colorAttachments().objectAtIndexedSubscript(0);
            att.setTexture(Some(&dst_tex));
            att.setLoadAction(MTLLoadAction::Clear);
            // Fully transparent clear so pixels outside the aspect-fitted
            // viewport can never show up as opaque black bars around the
            // edges of the overlay. (objc2-metal 0.3 exposes `MTLClearColor`
            // as a plain struct, there is no `MTLClearColor::new`.)
            att.setClearColor(MTLClearColor {
                red: 0.0,
                green: 0.0,
                blue: 0.0,
                alpha: 0.0,
            });
            att.setStoreAction(MTLStoreAction::Store);
        }

        let enc = cmd
            .renderCommandEncoderWithDescriptor(&rpd)
            .expect("Failed to create renderCommandEncoder");

        enc.setRenderPipelineState(&self.pso);
        enc.setViewport(MTLViewport {
            originX: vp_x as f64,
            originY: vp_y as f64,
            width: vp_w as f64,
            height: vp_h as f64,
            znear: 0.0,
            zfar: 1.0,
        });
        unsafe {
            enc.setFragmentTexture_atIndex(Some(present_tex), 0);
            enc.setFragmentTexture_atIndex(Some(orig_tex), 1);
            enc.setFragmentSamplerState_atIndex(Some(&self.sam_linear), 0);
            let ptr = NonNull::new_unchecked(&uniforms as *const PresentUniforms as *mut c_void);
            enc.setVertexBytes_length_atIndex(ptr, std::mem::size_of::<PresentUniforms>(), 0);
            enc.setFragmentBytes_length_atIndex(ptr, std::mem::size_of::<PresentUniforms>(), 0);
            enc.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
        }

        enc.endEncoding();
        let drawable_proto: &ProtocolObject<dyn objc2_metal::MTLDrawable> =
            ProtocolObject::from_ref(&*drawable);
        cmd.presentDrawable(drawable_proto);
        cmd.commit();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use objc2_metal::{MTLCommandBufferStatus, MTLCreateSystemDefaultDevice};

    /// Encodes a 640x360 -> 1280x720 MetalFX Spatial upscale on the default
    /// Metal device and verifies the command buffer completes without errors
    /// (run with `MTL_DEBUG_LAYER=1` to surface API validation failures).
    #[test]
    fn metalfx_spatial_scaler_encodes_640x360_to_1280x720() {
        let Some(device) = MTLCreateSystemDefaultDevice() else {
            eprintln!("No Metal device available; skipping MetalFX test");
            return;
        };
        if !unsafe { MTLFXSpatialScalerDescriptor::supportsDevice(&device) } {
            eprintln!("MetalFX Spatial unsupported on this device; skipping");
            return;
        }
        let Some(queue) = device.newCommandQueue() else {
            panic!("Failed to create Metal command queue");
        };

        let format = MTLPixelFormat::BGRA8Unorm;
        let color_desc = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                format, 640, 360, false,
            )
        };
        color_desc.setUsage(MTLTextureUsage::ShaderRead);
        color_desc.setStorageMode(MTLStorageMode::Private);
        let color_tex = device
            .newTextureWithDescriptor(&color_desc)
            .expect("Failed to create MetalFX input texture");

        let mfx = create_metalfx_scaler(&device, 640, 360, 1280, 720, format)
            .expect("MetalFX Spatial scaler creation failed for 640x360 -> 1280x720");

        let cmd = queue
            .commandBuffer()
            .expect("Failed to create command buffer");
        unsafe {
            mfx.scaler.setColorTexture(Some(&color_tex));
            mfx.scaler.setOutputTexture(Some(&mfx.upscaled_tex));
            mfx.scaler.setInputContentWidth(640);
            mfx.scaler.setInputContentHeight(360);
            mfx.scaler.encodeToCommandBuffer(&cmd);
        }
        cmd.commit();
        cmd.waitUntilCompleted();

        let status = cmd.status();
        let error = cmd.error();
        assert_eq!(
            status,
            MTLCommandBufferStatus::Completed,
            "MetalFX Spatial command buffer did not complete: {:?}",
            error
        );
        assert!(
            error.is_none(),
            "MetalFX Spatial reported an error: {:?}",
            error
        );
        assert_eq!(mfx.upscaled_tex.width(), 1280);
        assert_eq!(mfx.upscaled_tex.height(), 720);
    }
}
