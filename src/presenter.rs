use std::cell::{Cell, RefCell};
use std::ffi::c_void;
use std::ptr::NonNull;

use objc2::msg_send;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2_foundation::{NSRect, NSSize, NSString};
use objc2_metal::{
    MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder,
    MTLComputePipelineState, MTLDevice, MTLLibrary, MTLLoadAction, MTLPixelFormat, MTLPrimitiveType,
    MTLRenderCommandEncoder, MTLRenderPassDescriptor, MTLRenderPipelineDescriptor,
    MTLRenderPipelineState, MTLSamplerAddressMode, MTLSamplerDescriptor, MTLSamplerMinMagFilter,
    MTLSamplerState, MTLSize, MTLStoreAction, MTLTexture, MTLTextureDescriptor, MTLTextureUsage,
    MTLViewport,
};
use objc2_quartz_core::{CAMetalDrawable, CAMetalLayer};
use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use winit::window::Window;

use crate::shaders::{
    compile_kernel, compile_library, FgCb, LANCZOS3_KERNEL, LANCZOS3_SHADER, PRESENT_SHADER,
};

/// Lanczos-3 upscale compute threadgroup edge (16x16 threads).
const LANCZOS_TG: usize = 16;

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
    ns_view: *mut AnyObject,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    pso: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    lanczos_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    sam_linear: Retained<ProtocolObject<dyn MTLSamplerState>>,
    sam_point: Retained<ProtocolObject<dyn MTLSamplerState>>,
    /// Intermediate target for the Lanczos-3 upscale pass (matches the
    /// aspect-fitted viewport dimensions).
    upscaled_tex: RefCell<Option<Retained<ProtocolObject<dyn MTLTexture>>>>,
    drawable_w: Cell<u32>,
    drawable_h: Cell<u32>,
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
        layer.setOpaque(true);
        layer.setDisplaySyncEnabled(true);
        // Double-buffering instead of macOS's default triple-buffering removes one full
        // 16.67 ms frame of WindowServer presentation latency.
        layer.setMaximumDrawableCount(2);
        layer.setContentsScale(window.scale_factor());
        layer.setDrawableSize(NSSize::new(w as f64, h as f64));

        let ns_view: *mut AnyObject;
        let handle = window
            .window_handle()
            .map_err(|e| format!("Failed to get window handle: {:?}", e))?;
        match handle.as_raw() {
            RawWindowHandle::AppKit(appkit) => {
                ns_view = appkit.ns_view.as_ptr() as *mut AnyObject;
                unsafe {
                    let _: () = msg_send![ns_view, setWantsLayer: true];
                    let layer_ptr: *const CAMetalLayer = Retained::as_ptr(&layer);
                    let _: () = msg_send![ns_view, setLayer: layer_ptr];
                }
            }
            _ => return Err("Expected AppKit window handle on macOS".to_string()),
        }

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

        let upscaled_tex = make_upscaled_texture(device, w, h);

        Ok(Self {
            layer,
            ns_view,
            queue,
            device: device.clone(),
            pso,
            lanczos_pso,
            sam_linear,
            sam_point,
            upscaled_tex: RefCell::new(upscaled_tex),
            drawable_w: Cell::new(w),
            drawable_h: Cell::new(h),
        })
    }

    pub fn resize(&mut self, width: u32, height: u32, scale_factor: f64) {
        let w = width.max(1);
        let h = height.max(1);
        let cur_w = self.drawable_w.get();
        let cur_h = self.drawable_h.get();
        if w != cur_w || h != cur_h || self.upscaled_tex.borrow().is_none() {
            *self.upscaled_tex.get_mut() = make_upscaled_texture(&self.device, w, h);
        }
        self.drawable_w.set(w);
        self.drawable_h.set(h);
        self.layer.setContentsScale(scale_factor);
        self.layer
            .setDrawableSize(NSSize::new(w as f64, h as f64));
    }

    pub fn present(
        &self,
        tex: &ProtocolObject<dyn MTLTexture>,
        orig_tex: &ProtocolObject<dyn MTLTexture>,
        split_x: f32,
        is_generated: bool,
        use_lanczos: bool,
    ) {
        let _ = use_lanczos;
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

        // Keep the CAMetalLayer pinned to 100% of the host view/window bounds
        // and the drawable size matched to the actual drawable.
        unsafe {
            if !self.ns_view.is_null() {
                let bounds: NSRect = msg_send![self.ns_view, bounds];
                let _: () = msg_send![&*self.layer, setFrame: bounds];
            }
        }
        let cur_drawable = self.layer.drawableSize();
        if cur_drawable.width != out_w as f64 || cur_drawable.height != out_h as f64 {
            self.layer
                .setDrawableSize(NSSize::new(out_w as f64, out_h as f64));
        }

        if out_w != self.drawable_w.get() || out_h != self.drawable_h.get() {
            self.drawable_w.set(out_w);
            self.drawable_h.set(out_h);
            *self.upscaled_tex.borrow_mut() = make_upscaled_texture(&self.device, out_w, out_h);
        }

        // Aspect-preserving viewport rectangle inside the drawable, based on the
        // input capture texture's aspect ratio. When the capture aspect ratio is
        // within 6% of the display aspect ratio (e.g. a fullscreen window that
        // excludes the macOS menu bar), stretch to fill the entire drawable with
        // zero letterboxing/pillarboxing.
        let tex_w = tex.width().max(1) as u32;
        let tex_h = tex.height().max(1) as u32;
        let src_aspect = tex_w as f32 / tex_h as f32;
        let dst_aspect = out_w as f32 / out_h as f32;
        let aspect_diff = ((src_aspect - dst_aspect) / dst_aspect).abs();
        let (vp_w, vp_h) = if aspect_diff <= 0.06 {
            (out_w, out_h)
        } else if src_aspect > dst_aspect {
            let vp_w = out_w;
            let vp_h = ((out_w as f32 / src_aspect).round() as u32).clamp(1, out_h);
            (vp_w, vp_h)
        } else {
            let vp_h = out_h;
            let vp_w = ((out_h as f32 * src_aspect).round() as u32).clamp(1, out_w);
            (vp_w, vp_h)
        };
        let vp_x = (out_w - vp_w) / 2;
        let vp_y = (out_h - vp_h) / 2;

        // Any mismatch between the capture texture and the aspect-fitted viewport
        // (fullscreen scaling of a smaller window, or a Retina capture capped at
        // <= 2200px) must be Lanczos-3 upscaled into the viewport-sized target.
        let needs_upscale = tex_w != vp_w || tex_h != vp_h;
        if needs_upscale {
            let mut guard = self.upscaled_tex.borrow_mut();
            let needs_realloc = guard.as_ref().map_or(true, |up| {
                up.width() as u32 != vp_w || up.height() as u32 != vp_h
            });
            if needs_realloc {
                *guard = make_upscaled_texture(&self.device, vp_w, vp_h);
            }
        }

        // Split-Screen keeps the raw capture on the left (`orig_tex`) and the
        // upscaled + generated result on the right. Both are sampled with the
        // same normalized UVs inside the exact same viewport.
        let upscaled_guard = self.upscaled_tex.borrow();
        let upscaled = if needs_upscale {
            upscaled_guard.as_ref().filter(|up| {
                up.width() as u32 == vp_w && up.height() as u32 == vp_h
            })
        } else {
            None
        };
        let present_tex: &ProtocolObject<dyn MTLTexture> = match upscaled {
            Some(up) => &**up,
            None => tex,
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

        if let Some(up) = upscaled {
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

        let rpd = MTLRenderPassDescriptor::new();
        unsafe {
            let att = rpd.colorAttachments().objectAtIndexedSubscript(0);
            att.setTexture(Some(&dst_tex));
            att.setLoadAction(MTLLoadAction::Clear);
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
