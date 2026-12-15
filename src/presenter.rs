use std::ffi::c_void;
use std::ptr::NonNull;

use objc2::msg_send;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2_foundation::{NSSize, NSString};
use objc2_metal::{
    MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLDevice, MTLLibrary, MTLLoadAction,
    MTLPixelFormat, MTLPrimitiveType, MTLRenderCommandEncoder, MTLRenderPassDescriptor,
    MTLRenderPipelineDescriptor, MTLRenderPipelineState, MTLSamplerAddressMode,
    MTLSamplerDescriptor, MTLSamplerMinMagFilter, MTLSamplerState, MTLStoreAction, MTLTexture,
};
use objc2_quartz_core::{CAMetalDrawable, CAMetalLayer};
use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use winit::window::Window;

use crate::shaders::{compile_library, PRESENT_SHADER};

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
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pso: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    sam_linear: Retained<ProtocolObject<dyn MTLSamplerState>>,
    drawable_w: u32,
    drawable_h: u32,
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
        layer.setDisplaySyncEnabled(true);
        layer.setDisplaySyncEnabled(true);
        layer.setContentsScale(window.scale_factor());
        layer.setDrawableSize(NSSize::new(w as f64, h as f64));

        let handle = window
            .window_handle()
            .map_err(|e| format!("Failed to get window handle: {:?}", e))?;
        match handle.as_raw() {
            RawWindowHandle::AppKit(appkit) => {
                let ns_view = appkit.ns_view.as_ptr() as *mut AnyObject;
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

        let sam_desc = MTLSamplerDescriptor::new();
        sam_desc.setMinFilter(MTLSamplerMinMagFilter::Linear);
        sam_desc.setMagFilter(MTLSamplerMinMagFilter::Linear);
        sam_desc.setSAddressMode(MTLSamplerAddressMode::ClampToEdge);
        sam_desc.setTAddressMode(MTLSamplerAddressMode::ClampToEdge);
        let sam_linear = device
            .newSamplerStateWithDescriptor(&sam_desc)
            .ok_or("Failed to create linear sampler")?;

        Ok(Self {
            layer,
            queue,
            pso,
            sam_linear,
            drawable_w: w,
            drawable_h: h,
        })
    }

    pub fn resize(&mut self, width: u32, height: u32, scale_factor: f64) {
        self.drawable_w = width.max(1);
        self.drawable_h = height.max(1);
        self.layer.setContentsScale(scale_factor);
        self.layer
            .setDrawableSize(NSSize::new(self.drawable_w as f64, self.drawable_h as f64));
    }

    pub fn present(
        &self,
        tex: &ProtocolObject<dyn MTLTexture>,
        orig_tex: &ProtocolObject<dyn MTLTexture>,
        split_x: f32,
        is_generated: bool,
    ) {
        let Some(drawable) = self.layer.nextDrawable() else {
            return;
        };

        let src_w = tex.width().max(1) as f32;
        let src_h = tex.height().max(1) as f32;
        let dst_w = self.drawable_w.max(1) as f32;
        let dst_h = self.drawable_h.max(1) as f32;

        let src_aspect = src_w / src_h;
        let dst_aspect = dst_w / dst_h;
        let (scale_x, scale_y) = if src_aspect > dst_aspect {
            (1.0, dst_aspect / src_aspect)
        } else {
            (src_aspect / dst_aspect, 1.0)
        };
        let uniforms = PresentUniforms {
            scale: [scale_x, scale_y],
            offset: [(1.0 - scale_x) * 0.5, (1.0 - scale_y) * 0.5],
            split_x,
            is_generated: i32::from(is_generated),
        };

        let rpd = MTLRenderPassDescriptor::new();
        unsafe {
            let att = rpd.colorAttachments().objectAtIndexedSubscript(0);
            att.setTexture(Some(&drawable.texture()));
            att.setLoadAction(MTLLoadAction::Clear);
            att.setStoreAction(MTLStoreAction::Store);
        }

        let cmd = self
            .queue
            .commandBuffer()
            .expect("Failed to create present commandBuffer");
        let enc = cmd
            .renderCommandEncoderWithDescriptor(&rpd)
            .expect("Failed to create renderCommandEncoder");

        enc.setRenderPipelineState(&self.pso);
        unsafe {
            enc.setFragmentTexture_atIndex(Some(tex), 0);
            enc.setFragmentTexture_atIndex(Some(orig_tex), 1);
            enc.setFragmentSamplerState_atIndex(Some(&self.sam_linear), 0);
            let ptr = NonNull::new_unchecked(&uniforms as *const PresentUniforms as *mut c_void);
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
