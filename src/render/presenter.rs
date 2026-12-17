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
    MTLSamplerState, MTLSize, MTLStoreAction, MTLTexture, MTLTextureDescriptor, MTLTextureUsage,
    MTLViewport,
};
use objc2_quartz_core::{CAMetalDrawable, CAMetalLayer};
use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use winit::window::Window;

use super::metalfx::{self, MetalFxScaler};
use crate::app::settings::FgQuality;
use crate::shaders::{
    compile_kernel, compile_library, FgCb, LANCZOS3_KERNEL, LANCZOS3_SHADER, PRESENT_SHADER,
};

// Minimal CoreGraphics FFI for assigning an explicit sRGB color space to the
// `CAMetalLayer`. Without it, macOS WindowServer composites the non-opaque
// overlay with a washed-out gamma. Intentionally declared here instead of
// pulling `objc2-core-graphics` into `Cargo.toml`.
#[link(name = "CoreGraphics", kind = "framework")]
extern "C" {
    static kCGColorSpaceSRGB: *const c_void;
    fn CGColorSpaceCreateWithName(name: *const c_void) -> *mut c_void;
    fn CGColorSpaceRelease(space: *mut c_void);
}

/// Lanczos-3 upscale compute threadgroup edge (16x16 threads).
const LANCZOS_TG: usize = 16;

#[repr(C)]
#[derive(Clone, Copy)]
struct PresentUniforms {
    scale: [f32; 2],
    offset: [f32; 2],
    crop_top: f32,
    is_generated: i32,
    _pad: [f32; 2],
}

const _: () = assert!(std::mem::size_of::<PresentUniforms>() == 32);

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
    /// Last geometry for which `[MFX] active ...` was logged.
    metalfx_logged: Option<(u32, u32, u32, u32)>,
    /// Current frame-generation quality preset. The `Quality` preset runs
    /// MetalFX Spatial even at 1:1 to apply its spatial sharpening pass.
    fg_quality: FgQuality,
    drawable_w: Cell<u32>,
    drawable_h: Cell<u32>,
    /// Last `NSView::bounds` size (points) applied to the layer frame.
    layer_frame_size: Cell<(f64, f64)>,
    /// When `true` (fullscreen scaling / Lossless Scaling style), the present pass
    /// aspect-fits the captured texture centered inside the opaque CAMetalLayer
    /// with a black matte and zero right-edge gap.
    fullscreen_scale: bool,
    /// Top UV fraction of the capture texture skipped to crop the macOS
    /// window titlebar / traffic-light buttons when upscaling a windowed game.
    crop_top_uv: f32,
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
        // Assign an explicit sRGB color space so WindowServer composites the
        // transparent overlay with the same gamma as the BGRA8Unorm capture
        // texture and MetalFX Spatial Perceptual output (no washed-out grays).
        unsafe {
            let cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
            if !cs.is_null() {
                let _: () = msg_send![&*layer, setColorspace: cs];
                CGColorSpaceRelease(cs);
            }
        }
        // Display-synced presentation paces `nextDrawable()` to the refresh
        // rate. Triple-buffering (3 drawables) keeps capture from stalling
        // while giving the compositor enough headroom for smooth cadence.
        layer.setDisplaySyncEnabled(true);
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
            metalfx_logged: None,
            fg_quality: FgQuality::Performance,
            drawable_w: Cell::new(w),
            drawable_h: Cell::new(h),
            layer_frame_size: Cell::new((0.0, 0.0)),
            fullscreen_scale: false,
            crop_top_uv: 0.0,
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
        // Round to whole pixels and update the tracked dimensions so the present
        // path never forgets the real drawable size after a native frame snap.
        let scale = self.layer.contentsScale();
        let phys_w = (size.width * scale).round().max(1.0) as u32;
        let phys_h = (size.height * scale).round().max(1.0) as u32;
        self.drawable_w.set(phys_w);
        self.drawable_h.set(phys_h);
        self.layer
            .setDrawableSize(NSSize::new(phys_w as f64, phys_h as f64));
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

        // Keep the layer frame in lock-step with the hosting view. `resize` is
        // called right after a native `NSWindow::setFrame:` (fullscreen /
        // windowed transition), and updating `layer_frame_size` here prevents
        // the change-gated `sync_layer_frame` from skipping the frame update
        // and leaving a black uncomposited strip on the right edge.
        let bounds: NSRect = unsafe { msg_send![&*self.ns_view, bounds] };
        if bounds.size.width.is_finite()
            && bounds.size.height.is_finite()
            && bounds.size.width > 0.0
            && bounds.size.height > 0.0
        {
            let layer_ptr: *const CAMetalLayer = Retained::as_ptr(&self.layer);
            let _: () = unsafe { msg_send![layer_ptr, setFrame: bounds] };
            self.layer_frame_size
                .set((bounds.size.width, bounds.size.height));
        }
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
        let supported = *self
            .metalfx_supported
            .get_or_insert_with(|| metalfx::supports_metalfx(&self.device));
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

        let Some(scaler) = metalfx::create_metalfx_scaler(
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

    /// Updates the quality preset used to decide whether MetalFX Spatial runs
    /// at 1:1 (Quality preset sharpens even without magnification).
    pub fn set_quality(&mut self, quality: FgQuality) {
        self.fg_quality = quality;
    }

    /// Sets whether fullscreen scaling is active. When `true`, the layer becomes
    /// opaque and `present` aspect-fits the capture centered on a black matte.
    pub fn set_fullscreen_scale(&mut self, fs: bool) {
        self.fullscreen_scale = fs;
        self.layer.setOpaque(fs);
    }

    /// Sets the top UV fraction cropped from the captured texture to hide the
    /// macOS window titlebar / traffic-light buttons in fullscreen upscale mode.
    pub fn set_crop_top_uv(&mut self, crop: f32) {
        self.crop_top_uv = crop;
    }

    pub fn present(
        &mut self,
        tex: &ProtocolObject<dyn MTLTexture>,
        is_generated: bool,
        use_lanczos: bool,
    ) -> bool {
        let _ = use_lanczos;
        // Change-gated: `sync_layer_frame` returns immediately unless the
        // hosting view bounds actually moved, so it never re-issues `setFrame`
        // (and therefore never forces a drawable reallocation) per frame.
        self.sync_layer_frame();
        let Some(drawable) = self.layer.nextDrawable() else {
            return false;
        };

        // Query the actual drawable texture size and keep our tracked dimensions
        // and upscale target in sync with the drawable.
        let dst_tex = drawable.texture();
        let out_w = dst_tex.width() as u32;
        let out_h = dst_tex.height() as u32;
        if out_w == 0 || out_h == 0 {
            return false;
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

        let (vp_w, vp_h, vp_x, vp_y): (u32, u32, u32, u32) = if self.fullscreen_scale {
            // Fullscreen scaling: aspect-preserving fit centered inside the
            // opaque fullscreen layer (solid black matte margins). Do NOT
            // stretch to fill: the captured window aspect (e.g. 16:9) differs
            // from the display aspect (e.g. 16:10), and stretching would
            // distort the game.
            if src_aspect > dst_aspect {
                let w = out_w;
                let h = ((out_w as f32 / src_aspect).round() as u32).clamp(1, out_h);
                (w, h, (out_w - w) / 2, (out_h - h) / 2)
            } else {
                let h = out_h;
                let w = ((out_h as f32 * src_aspect).round() as u32).clamp(1, out_w);
                (w, h, (out_w - w) / 2, (out_h - h) / 2)
            }
        } else {
            // Windowed (No Upscale): the overlay window is already sized 1:1 to
            // the target window, so the capture always fills the whole drawable.
            // Never aspect-fit here; a stale aspect ratio would otherwise leave
            // a black uncomposited strip on the right edge.
            (out_w, out_h, 0, 0)
        };
        // Any leftover margins are cleared to alpha 1 (black matte) in
        // fullscreen mode on an opaque layer, and to alpha 0 (transparent) in
        // windowed mode.

        // Any mismatch between the capture texture and the aspect-fitted viewport
        // (fullscreen scaling of a smaller window, or a Retina capture capped at
        // <= 2200px) must be upscaled into the viewport-sized target. MetalFX
        // Spatial is the primary path; Lanczos-3 is the fallback.
        let needs_upscale = tex_w != vp_w || tex_h != vp_h;
        let quality_sharpen = self.fg_quality == FgQuality::Quality;
        let src_format = tex.pixelFormat();
        let use_metalfx = (needs_upscale || quality_sharpen)
            && self.ensure_metalfx_scaler(tex_w, tex_h, vp_w, vp_h, src_format);
        let use_lanczos = needs_upscale && !use_metalfx;
        if use_metalfx {
            let key = (tex_w, tex_h, vp_w, vp_h);
            if self.metalfx_logged != Some(key) {
                eprintln!(
                    "[MFX] active: in=({}x{}) out=({}x{})",
                    tex_w, tex_h, vp_w, vp_h
                );
                self.metalfx_logged = Some(key);
            }
        }
        if use_lanczos {
            let needs_realloc = self.lanczos_tex.as_ref().is_none_or(|up| {
                up.width() as u32 != vp_w || up.height() as u32 != vp_h
            });
            if needs_realloc {
                self.lanczos_tex = make_upscaled_texture(&self.device, vp_w, vp_h);
            }
        }
        self.metalfx_active = use_metalfx;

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
            crop_top: self.crop_top_uv,
            is_generated: i32::from(is_generated),
            _pad: [0.0, 0.0],
        };

        let cmd = self
            .queue
            .commandBuffer()
            .expect("Failed to create present commandBuffer");

        if use_metalfx {
            let mfx = self.metalfx.as_ref().expect("MetalFX scaler missing");
            mfx.encode(&cmd, tex, tex_w, tex_h);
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
            // Opaque black matte in fullscreen upscale mode so the desktop /
            // small game window underneath never bleeds through the aspect
            // margins. Transparent clear (alpha 0) in windowed mode so the
            // margins composite invisibly.
            att.setClearColor(MTLClearColor {
                red: 0.0,
                green: 0.0,
                blue: 0.0,
                alpha: if self.fullscreen_scale { 1.0 } else { 0.0 },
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
        true
    }
}
