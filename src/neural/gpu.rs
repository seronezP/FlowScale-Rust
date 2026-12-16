use std::ffi::c_void;
use std::ptr::NonNull;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLComputeCommandEncoder,
    MTLComputePipelineState, MTLDevice, MTLOrigin, MTLPixelFormat, MTLSamplerState, MTLSize,
    MTLTexture, MTLTextureDescriptor, MTLTextureType, MTLTextureUsage,
};

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct NeuralCb {
    pub dst_size: [u32; 2],
    pub src_size: [u32; 2],
    pub full_size: [u32; 2],
    pub arr_size: [u32; 2],
    pub mode: u32,
    pub in_ch: u32,
    pub out_ch: u32,
    pub act: u32,
    pub w_off: u32,
    pub b_off: u32,
    pub w_off2: u32,
    pub b_off2: u32,
    pub t_param: f32,
    pub dilation: u32,
    pub prior_size: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct NeuralWarpCb {
    pub dst_size: [u32; 2],
    pub t: f32,
    pub pad: f32,
}

#[allow(clippy::too_many_arguments)]
pub fn dispatch_flow(
    cmd: &ProtocolObject<dyn MTLCommandBuffer>,
    pso_flow: &ProtocolObject<dyn MTLComputePipelineState>,
    weights_buf: &ProtocolObject<dyn MTLBuffer>,
    sam_linear: &ProtocolObject<dyn MTLSamplerState>,
    prior: &ProtocolObject<dyn MTLTexture>,
    flow_out: &ProtocolObject<dyn MTLTexture>,
    mask_out: &ProtocolObject<dyn MTLTexture>,
    cb: &NeuralCb,
    z_slices: u32,
    prev_tex: &ProtocolObject<dyn MTLTexture>,
    cur_tex: &ProtocolObject<dyn MTLTexture>,
    src_arr: Option<&ProtocolObject<dyn MTLTexture>>,
    aux_arr: Option<&ProtocolObject<dyn MTLTexture>>,
    dst_arr: &ProtocolObject<dyn MTLTexture>,
    _bind_outputs: bool,
) {
    let enc = cmd.computeCommandEncoder().unwrap();
    enc.setComputePipelineState(pso_flow);
    unsafe {
        enc.setTexture_atIndex(Some(prev_tex), 0);
        enc.setTexture_atIndex(Some(cur_tex), 1);
        enc.setTexture_atIndex(src_arr.or(Some(prior)), 2);
        enc.setTexture_atIndex(src_arr.or(Some(prior)), 3);
        enc.setTexture_atIndex(aux_arr.or(Some(prior)), 4);
        enc.setTexture_atIndex(Some(dst_arr), 5);
        enc.setTexture_atIndex(Some(flow_out), 6);
        enc.setTexture_atIndex(Some(mask_out), 7);
        enc.setBuffer_offset_atIndex(Some(weights_buf), 0, 0);
        let ptr = NonNull::new_unchecked(cb as *const NeuralCb as *mut c_void);
        enc.setBytes_length_atIndex(ptr, std::mem::size_of::<NeuralCb>(), 1);
        enc.setSamplerState_atIndex(Some(sam_linear), 0);
    }
    let tg = MTLSize {
        width: 16,
        height: 16,
        depth: 1,
    };
    let grid = MTLSize {
        width: ((cb.dst_size[0] + 15) / 16) as usize,
        height: ((cb.dst_size[1] + 15) / 16) as usize,
        depth: z_slices.max(1) as usize,
    };
    enc.dispatchThreadgroups_threadsPerThreadgroup(grid, tg);
    enc.endEncoding();
}

#[allow(clippy::too_many_arguments)]
pub fn dispatch_warp(
    cmd: &ProtocolObject<dyn MTLCommandBuffer>,
    pso_warp: &ProtocolObject<dyn MTLComputePipelineState>,
    sam_linear: &ProtocolObject<dyn MTLSamplerState>,
    prev_tex: &ProtocolObject<dyn MTLTexture>,
    cur_tex: &ProtocolObject<dyn MTLTexture>,
    flow_out: &ProtocolObject<dyn MTLTexture>,
    mask_out: &ProtocolObject<dyn MTLTexture>,
    out_tex: &ProtocolObject<dyn MTLTexture>,
    full_w: u32,
    full_h: u32,
    t: f32,
) {
    let enc = cmd.computeCommandEncoder().unwrap();
    enc.setComputePipelineState(pso_warp);
    let wcb = NeuralWarpCb {
        dst_size: [full_w, full_h],
        t,
        pad: 0.0,
    };
    unsafe {
        enc.setTexture_atIndex(Some(prev_tex), 0);
        enc.setTexture_atIndex(Some(cur_tex), 1);
        enc.setTexture_atIndex(Some(flow_out), 2);
        enc.setTexture_atIndex(Some(mask_out), 3);
        enc.setTexture_atIndex(Some(out_tex), 4);
        enc.setSamplerState_atIndex(Some(sam_linear), 0);
        let ptr = NonNull::new_unchecked(&wcb as *const NeuralWarpCb as *mut c_void);
        enc.setBytes_length_atIndex(ptr, std::mem::size_of::<NeuralWarpCb>(), 0);
    }
    let tg = MTLSize {
        width: 16,
        height: 16,
        depth: 1,
    };
    let grid = MTLSize {
        width: ((full_w + 15) / 16) as usize,
        height: ((full_h + 15) / 16) as usize,
        depth: 1,
    };
    enc.dispatchThreadgroups_threadsPerThreadgroup(grid, tg);
    enc.endEncoding();
}

pub fn save_prior(
    cmd: &ProtocolObject<dyn MTLCommandBuffer>,
    feat_a: &ProtocolObject<dyn MTLTexture>,
    feat_b: &ProtocolObject<dyn MTLTexture>,
    prior: &ProtocolObject<dyn MTLTexture>,
    from_a: bool,
    pw: u32,
    ph: u32,
) {
    let src = if from_a { feat_a } else { feat_b };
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
                prior,
                slice,
                0,
                origin,
            );
        }
    }
    blit.endEncoding();
}

pub fn make_2d_tex(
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

pub fn make_array_tex(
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
