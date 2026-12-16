//! Cargo integration smoke tests.
//!
//! Because FlowScale is a binary crate (no `lib.rs`), these tests validate the
//! repository layout and embedded shader asset paths without launching a GUI
//! event loop.

use std::path::{Path, PathBuf};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn shader_dir() -> PathBuf {
    repo_root().join("src").join("shaders")
}

#[test]
fn shader_include_paths_resolve() {
    let mod_rs = shader_dir().join("mod.rs");
    let src = std::fs::read_to_string(&mod_rs).expect("failed to read src/shaders/mod.rs");
    let base = shader_dir();
    let marker = "include_str!(\"";
    let mut checked = 0usize;

    for line in src.lines() {
        let Some(start) = line.find(marker) else {
            continue;
        };
        let rest = &line[start + marker.len()..];
        let Some(end) = rest.find('"') else {
            panic!("unterminated include_str! path in line: {line}");
        };
        let rel = &rest[..end];
        let path = base.join(rel);
        assert!(
            path.is_file(),
            "include_str! path does not exist: {}",
            path.display()
        );
        assert!(
            std::fs::metadata(&path).map(|m| m.len() > 0).unwrap_or(false),
            "shader file is empty: {}",
            path.display()
        );
        checked += 1;
    }

    assert!(
        checked >= 10,
        "expected at least 10 shader include_str! entries, found {checked}"
    );
}

#[test]
fn shader_files_are_grouped_by_domain() {
    let expected = [
        "types.metal",
        "present/present.metal",
        "present/lanczos3.metal",
        "classic/rgba_to_y.metal",
        "classic/downsample2x.metal",
        "classic/flow_coarse.metal",
        "classic/flow_refine.metal",
        "classic/warp_blend.metal",
        "neural/neural_flow.metal",
        "neural/neural_warp.metal",
        "vt/bgra_to_nv12.metal",
        "vt/nv12_to_bgra.metal",
    ];
    let base = shader_dir();
    for rel in expected {
        let path = base.join(rel);
        assert!(path.is_file(), "missing shader: {}", path.display());
    }
}

#[test]
fn repository_domain_layout_is_present() {
    let root = repo_root();
    let expected = [
        "src/main.rs",
        "src/app/mod.rs",
        "src/app/settings.rs",
        "src/app/telemetry.rs",
        "src/capture/mod.rs",
        "src/capture/stream.rs",
        "src/capture/window_picker.rs",
        "src/render/mod.rs",
        "src/render/presenter.rs",
        "src/render/metalfx.rs",
        "src/framegen/mod.rs",
        "src/framegen/classic.rs",
        "src/framegen/pacer.rs",
        "src/framegen/videotoolbox.rs",
        "docs/ARCHITECTURE.md",
        "docs/README_CPP.md",
        "tests/smoke.rs",
        "tools/build_app.sh",
    ];
    for rel in expected {
        let path = root.join(rel);
        assert!(
            Path::new(&path).is_file(),
            "missing expected repository file: {}",
            path.display()
        );
    }
    assert!(
        !root.join("READMEFORCPP.md").exists(),
        "READMEFORCPP.md should live under docs/README_CPP.md"
    );
}
