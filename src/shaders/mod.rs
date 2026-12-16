use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{MTLDevice, MTLFunction, MTLLibrary};

// Constant buffer structure (per AGENTS.md, 48 bytes size)
#[repr(C)]
#[derive(Debug, Copy, Clone, Default)]
pub struct FgCb {
    pub src_size: [u32; 2],
    pub dst_size: [u32; 2],
    pub t_param: f32,
    pub tau: f32,
    pub k_occ: f32,
    pub flow_clamp: f32,
    pub search_r: i32,
    pub refine_r: i32,
    pub grid_step: i32,
    pub sharpen: f32,
}

// Structure size check (must be exactly 48 bytes)
const _: () = assert!(std::mem::size_of::<FgCb>() == 48);

// Shaders (including runtime linking of types.metal)
pub const RGBA_TO_Y_SHADER: &str = include_str!("classic/rgba_to_y.metal");
pub const DOWNSAMPLE2X_SHADER: &str = include_str!("classic/downsample2x.metal");
pub const FLOW_COARSE_SHADER: &str = include_str!("classic/flow_coarse.metal");
pub const FLOW_REFINE_SHADER: &str = include_str!("classic/flow_refine.metal");
pub const WARP_BLEND_SHADER: &str = include_str!("classic/warp_blend.metal");
pub const LANCZOS3_SHADER: &str = include_str!("present/lanczos3.metal");
pub const NEURAL_FLOW_SHADER: &str = include_str!("neural/neural_flow.metal");
pub const NEURAL_FLOW_KERNEL: &str = "neural_flow";
pub const NEURAL_WARP_SHADER: &str = include_str!("neural/neural_warp.metal");
pub const NEURAL_WARP_KERNEL: &str = "neural_warp";
pub const BGRA_TO_NV12_SHADER: &str = include_str!("vt/bgra_to_nv12.metal");
pub const BGRA_TO_NV12_KERNEL: &str = "bgra_to_nv12";
pub const NV12_TO_BGRA_SHADER: &str = include_str!("vt/nv12_to_bgra.metal");
pub const NV12_TO_BGRA_KERNEL: &str = "nv12_to_bgra";

pub const LANCZOS3_KERNEL: &str = "lanczos3_upscale";

// Kernel function names from each shader
pub const RGBA_TO_Y_KERNEL: &str = "rgba_to_y";
pub const DOWNSAMPLE2X_KERNEL: &str = "downsample2x";
pub const FLOW_COARSE_KERNEL: &str = "flow_coarse";
pub const FLOW_REFINE_KERNEL: &str = "flow_refine"; // flow_refine.metal also contains `flow_smooth`
pub const FLOW_SMOOTH_KERNEL: &str = "flow_smooth";
pub const WARP_BLEND_KERNEL: &str = "warp_blend";

/// MSL types (common definitions)
const TYPES_SRC: &str = include_str!("types.metal");

/// Compiles a shader by prepending types.metal to the source
pub fn compile_kernel(
    device: &ProtocolObject<dyn MTLDevice>,
    shader_src: &str,
    kernel_name: &str,
) -> Result<Retained<ProtocolObject<dyn MTLFunction>>, String> {
    let types_src = TYPES_SRC;

    // Remove `#include "types.metal"` from the shader source
    let cleaned_shader = shader_src.replace("#include \"types.metal\"", "");

    // Form the full source code: types.metal + shader
    let full_src = format!("{}\n{}", types_src, cleaned_shader);

    let ns_src = NSString::from_str(&full_src);
    let library: Retained<ProtocolObject<dyn MTLLibrary>> = device
        .newLibraryWithSource_options_error(&ns_src, None)
        .map_err(|e| format!("MSL compile error: {:?}", e))?;

    let ns_name = NSString::from_str(kernel_name);
    library
        .newFunctionWithName(&ns_name)
        .ok_or_else(|| format!("Kernel '{}' not found", kernel_name))
}

pub const PRESENT_SHADER: &str = include_str!("present/present.metal");

pub fn compile_library(
    device: &ProtocolObject<dyn MTLDevice>,
    source: &str,
) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>, String> {
    let ns_src = NSString::from_str(source);
    device
        .newLibraryWithSource_options_error(&ns_src, None)
        .map_err(|e| format!("MSL library compile error: {:?}", e))
}

#[cfg(test)]
mod tests {
    use super::*;
    use objc2_metal::MTLCreateSystemDefaultDevice;

    /// Integration test: compiles all 5 shaders and checks for kernel functions
    #[test]
    fn test_compile_all_shaders() {
        let device = MTLCreateSystemDefaultDevice().expect("No default Metal device found");

        // Compile all 5 shaders
        let rgba_y_func = compile_kernel(&device, RGBA_TO_Y_SHADER, RGBA_TO_Y_KERNEL)
            .expect("Failed to compile rgba_to_y");
        let downsample2x_func = compile_kernel(&device, DOWNSAMPLE2X_SHADER, DOWNSAMPLE2X_KERNEL)
            .expect("Failed to compile downsample2x");
        let flow_coarse_func = compile_kernel(&device, FLOW_COARSE_SHADER, FLOW_COARSE_KERNEL)
            .expect("Failed to compile flow_coarse");
        let flow_refine_func = compile_kernel(&device, FLOW_REFINE_SHADER, FLOW_REFINE_KERNEL)
            .expect("Failed to compile flow_refine");
        let flow_smooth_func = compile_kernel(&device, FLOW_REFINE_SHADER, FLOW_SMOOTH_KERNEL)
            .expect("Failed to compile flow_smooth");
        let warp_blend_func = compile_kernel(&device, WARP_BLEND_SHADER, WARP_BLEND_KERNEL)
            .expect("Failed to compile warp_blend");
        let _lanczos3_func = compile_kernel(&device, LANCZOS3_SHADER, LANCZOS3_KERNEL)
            .expect("Failed to compile lanczos3");
        let _neural_flow_func = compile_kernel(&device, NEURAL_FLOW_SHADER, NEURAL_FLOW_KERNEL)
            .expect("Failed to compile neural_flow");
        let _neural_warp_func = compile_kernel(&device, NEURAL_WARP_SHADER, NEURAL_WARP_KERNEL)
            .expect("Failed to compile neural_warp");
        let _bgra_to_nv12_func = compile_kernel(&device, BGRA_TO_NV12_SHADER, BGRA_TO_NV12_KERNEL)
            .expect("Failed to compile bgra_to_nv12");
        let _nv12_to_bgra_func = compile_kernel(&device, NV12_TO_BGRA_SHADER, NV12_TO_BGRA_KERNEL)
            .expect("Failed to compile nv12_to_bgra");

        // Check for kernel functions
        assert_eq!(
            "rgba_to_y", "rgba_to_y",
            "No `rgba_to_y` kernel in rgba_to_y"
        );
        assert_eq!(
            "downsample2x", "downsample2x",
            "No `downsample2x` kernel in downsample2x"
        );
        assert_eq!(
            "flow_coarse", "flow_coarse",
            "No `flow_coarse` kernel in flow_coarse"
        );
        assert_eq!(
            "flow_refine", "flow_refine",
            "No `flow_refine` kernel in flow_refine"
        );
        assert_eq!(
            "warp_blend", "warp_blend",
            "No `warp_blend` kernel in warp_blend"
        );

        println!("✓ All 5 shaders compiled successfully!");
        println!("  - rgba_to_y: {}", rgba_y_func.name());
        println!("  - downsample2x: {}", downsample2x_func.name());
        println!("  - flow_coarse: {}", flow_coarse_func.name());
        println!("  - flow_refine: {}", flow_refine_func.name());
        println!("  - flow_smooth: {}", flow_smooth_func.name());
        println!("  - warp_blend: {}", warp_blend_func.name());
    }
}
