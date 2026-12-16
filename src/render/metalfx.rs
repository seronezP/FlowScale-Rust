//! Hardware-accelerated MetalFX Spatial upscaler (`MTLFXSpatialScaler`).
//!
//! `Presenter` uses this as its primary spatial upscaler when the capture
//! texture dimensions differ from the aspect-fitted viewport, falling back to
//! the Lanczos-3 compute shader when MetalFX is unavailable or the requested
//! magnification is out of range.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLCommandBuffer, MTLDevice, MTLPixelFormat, MTLStorageMode, MTLTexture, MTLTextureDescriptor,
    MTLTextureUsage,
};
use objc2_metal_fx::{
    MTLFXSpatialScaler, MTLFXSpatialScalerBase, MTLFXSpatialScalerColorProcessingMode,
    MTLFXSpatialScalerDescriptor,
};

/// Largest per-axis magnification `MTLFXSpatialScaler` accepts. Anything above
/// this (e.g. a tiny window stretched across a Retina display) uses Lanczos-3.
const METALFX_MAX_SCALE: f32 = 2.0;

/// Cached MetalFX spatial scaler and its private intermediate target.
pub(crate) struct MetalFxScaler {
    pub(crate) scaler: Retained<ProtocolObject<dyn MTLFXSpatialScaler>>,
    /// Private `BGRA8Unorm`/`RGBA16Float` texture written by MetalFX and sampled
    /// by the final `present_fs` pass.
    pub(crate) upscaled_tex: Retained<ProtocolObject<dyn MTLTexture>>,
    pub(crate) input_width: u32,
    pub(crate) input_height: u32,
    pub(crate) output_width: u32,
    pub(crate) output_height: u32,
    pub(crate) color_format: MTLPixelFormat,
}

impl MetalFxScaler {
    /// Encodes the spatial upscale into `cmd_buf`, reading `color_tex` and
    /// writing the private `upscaled_tex`.
    pub(crate) fn encode(
        &self,
        cmd_buf: &ProtocolObject<dyn MTLCommandBuffer>,
        color_tex: &ProtocolObject<dyn MTLTexture>,
        input_content_width: u32,
        input_content_height: u32,
    ) {
        unsafe {
            self.scaler.setColorTexture(Some(color_tex));
            self.scaler.setOutputTexture(Some(&self.upscaled_tex));
            self.scaler.setInputContentWidth(input_content_width as usize);
            self.scaler.setInputContentHeight(input_content_height as usize);
            self.scaler.encodeToCommandBuffer(cmd_buf);
        }
    }
}

/// Returns `true` when the given Metal device supports `MTLFXSpatialScaler`.
pub(crate) fn supports_metalfx(device: &ProtocolObject<dyn MTLDevice>) -> bool {
    unsafe { MTLFXSpatialScalerDescriptor::supportsDevice(device) }
}

/// Builds an `MTLFXSpatialScaler` for the given geometry/format, or `None` when
/// the device does not support MetalFX Spatial, the magnification is above the
/// 2x limit, or the descriptor fails to create a scaler.
pub(crate) fn create_metalfx_scaler(
    device: &ProtocolObject<dyn MTLDevice>,
    input_width: u32,
    input_height: u32,
    output_width: u32,
    output_height: u32,
    color_format: MTLPixelFormat,
) -> Option<MetalFxScaler> {
    if !supports_metalfx(device) {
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

#[cfg(test)]
mod tests {
    use super::*;
    use objc2_metal::{MTLCommandBufferStatus, MTLCommandQueue, MTLCreateSystemDefaultDevice};

    /// Encodes a 640x360 -> 1280x720 MetalFX Spatial upscale on the default
    /// Metal device and verifies the command buffer completes without errors
    /// (run with `MTL_DEBUG_LAYER=1` to surface API validation failures).
    /// Ensures the spatial scaler can also run at 1:1 (Quality preset
    /// sharpening pass) when the device supports it.
    #[test]
    fn metalfx_spatial_scaler_accepts_1x_geometry() {
        let Some(device) = MTLCreateSystemDefaultDevice() else {
            eprintln!("No Metal device available; skipping MetalFX test");
            return;
        };
        if !supports_metalfx(&device) {
            eprintln!("MetalFX Spatial unsupported on this device; skipping");
            return;
        }
        let format = MTLPixelFormat::BGRA8Unorm;
        let scaler = create_metalfx_scaler(&device, 640, 360, 640, 360, format);
        assert!(
            scaler.is_some(),
            "MetalFX Spatial rejected 1:1 geometry 640x360 -> 640x360"
        );
        let Some(queue) = device.newCommandQueue() else {
            panic!("Failed to create Metal command queue");
        };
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
        let mfx = scaler.unwrap();
        let cmd = queue.commandBuffer().expect("command buffer");
        mfx.encode(&cmd, &color_tex, 640, 360);
        cmd.commit();
        cmd.waitUntilCompleted();
        assert_eq!(
            cmd.status(),
            MTLCommandBufferStatus::Completed,
            "MetalFX 1:1 encode failed: {:?}",
            cmd.error()
        );
    }

    #[test]
    fn metalfx_spatial_scaler_encodes_640x360_to_1280x720() {
        let Some(device) = MTLCreateSystemDefaultDevice() else {
            eprintln!("No Metal device available; skipping MetalFX test");
            return;
        };
        if !supports_metalfx(&device) {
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
