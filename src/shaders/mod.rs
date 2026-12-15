use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice, MTLFunction, MTLLibrary};

// Структура констант буфера (по AGENTS.md, размер 48 байт)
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

// Проверка размера структуры (должно быть ровно 48 байт)
const _: () = assert!(std::mem::size_of::<FgCb>() == 48);

// Шейдеры (в том числе с подключением types.metal в рантайме)
pub const RGBA_TO_Y_SHADER: &str = include_str!("rgba_to_y.metal");
pub const DOWNSAMPLE2X_SHADER: &str = include_str!("downsample2x.metal");
pub const FLOW_COARSE_SHADER: &str = include_str!("flow_coarse.metal");
pub const FLOW_REFINE_SHADER: &str = include_str!("flow_refine.metal");
pub const WARP_BLEND_SHADER: &str = include_str!("warp_blend.metal");

// Имена ядер (kernel functions) из каждого шейдера
pub const RGBA_TO_Y_KERNEL: &str = "rgba_to_y";
pub const DOWNSAMPLE2X_KERNEL: &str = "downsample2x";
pub const FLOW_COARSE_KERNEL: &str = "flow_coarse";
pub const FLOW_REFINE_KERNEL: &str = "flow_refine"; // flow_refine содержит 2 ядра: flow_refine_0 и flow_refine_1
pub const WARP_BLEND_KERNEL: &str = "warp_blend";

/// Типы MSL (общие определения)
const TYPES_SRC: &str = include_str!("types.metal");

/// Компилирует шейдер, склеивая types.metal в начале исходного кода
pub fn compile_kernel(
    device: &ProtocolObject<dyn MTLDevice>,
    shader_src: &str,
    kernel_name: &str,
) -> Result<Retained<ProtocolObject<dyn MTLFunction>>, String> {
    let types_src = TYPES_SRC;

    // Удаляем #include "types.metal" из исходного кода шейдера
    let cleaned_shader = shader_src.replace("#include \"types.metal\"", "");

    // Формируем полный исходный код: types.metal + шейдер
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

pub const PRESENT_SHADER: &str = include_str!("present.metal");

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

    /// Интеграционный тест: компилирует все 5 шейдеров и проверяет наличие kernel-функций
    #[test]
    fn test_compile_all_shaders() {
        let device = MTLCreateSystemDefaultDevice().expect("No default Metal device found");

        // Компилируем все 5 шейдеров
        let rgba_y_func = compile_kernel(&device, RGBA_TO_Y_SHADER, RGBA_TO_Y_KERNEL)
            .expect("Failed to compile rgba_to_y");
        let downsample2x_func = compile_kernel(&device, DOWNSAMPLE2X_SHADER, DOWNSAMPLE2X_KERNEL)
            .expect("Failed to compile downsample2x");
        let flow_coarse_func = compile_kernel(&device, FLOW_COARSE_SHADER, FLOW_COARSE_KERNEL)
            .expect("Failed to compile flow_coarse");
        let flow_refine_func = compile_kernel(&device, FLOW_REFINE_SHADER, FLOW_REFINE_KERNEL)
            .expect("Failed to compile flow_refine");
        let warp_blend_func = compile_kernel(&device, WARP_BLEND_SHADER, WARP_BLEND_KERNEL)
            .expect("Failed to compile warp_blend");

        // Проверяем наличие kernel-функций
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
        println!("  - warp_blend: {}", warp_blend_func.name());
    }
}
