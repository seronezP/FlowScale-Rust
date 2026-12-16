/// FSNW weights container for Metal shader inference.
use std::fs::File;
use std::io::Read;
use std::path::PathBuf;

#[derive(Clone, Default)]
pub struct FsnwWeights {
    pub scales: u32,
    pub base_ch: u32,
    pub b2_mid_ch: u32,
    pub raw_bytes: Vec<u8>,
    /// Resolved on-disk location of the weights, kept for logging/diagnostics.
    pub path: String,
}

/// Compute the number of vec4 blocks needed for a block.
pub fn block_vec4s(cin: u32, cmid: u32, cout: u32) -> u32 {
    let in_s = (cin + 3) / 4;
    let mid_s = (cmid + 3) / 4;
    let out_s = (cout + 3) / 4;
    (mid_s + cmid * in_s * 9)
        + (mid_s + mid_s * 9)
        + (mid_s + cmid * mid_s)
        + (out_s + cout * mid_s * 9)
}

/// Compute the total expected vec4 count for the neural network weights.
pub fn expected_vec4_count(scales: u32, base_ch: u32, b2_mid_ch: u32) -> u32 {
    match scales {
        5 => {
            block_vec4s(10, base_ch, 5)
                + block_vec4s(18, base_ch, 5)
                + block_vec4s(18, base_ch, 5)
                + block_vec4s(18, b2_mid_ch, 5)
                + block_vec4s(12, base_ch, 4)
        }
        4 => {
            block_vec4s(10, base_ch, 5)
                + block_vec4s(18, base_ch, 5)
                + block_vec4s(18, b2_mid_ch, 5)
                + block_vec4s(12, base_ch, 4)
        }
        _ => {
            block_vec4s(10, base_ch, 5)
                + block_vec4s(18, b2_mid_ch, 5)
                + block_vec4s(12, base_ch, 4)
        }
    }
}

/// Increment the offset pointer by the number of vec4s needed for a block.
pub fn skip_block(cin: u32, cmid: u32, cout: u32, off: &mut u32) {
    *off += block_vec4s(cin, cmid, cout);
}

const WEIGHTS_FILE_NAME: &str = "neural_hlsl_weights.bin";

fn push_unique(paths: &mut Vec<PathBuf>, candidate: PathBuf) {
    if !paths.contains(&candidate) {
        paths.push(candidate);
    }
}

/// Candidate locations for `neural_hlsl_weights.bin`, in resolution order.
///
/// The CWD-relative paths are tried first (running via `cargo run`), then
/// locations relative to the executable so a binary launched straight from
/// `target/release/`, `target/debug/`, or a macOS `.app` bundle still finds the
/// weights instead of silently falling back to the classic engine.
pub fn candidate_weight_paths() -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = Vec::new();

    for rel in [
        "models/neural_hlsl_weights.bin",
        "neural_hlsl_weights.bin",
        "reference_neural/src/neural/models/neural_hlsl_weights.bin",
    ] {
        push_unique(&mut paths, PathBuf::from(rel));
    }

    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            // Next to the binary (`<exe_dir>/models/...`, `<exe_dir>/...`).
            push_unique(&mut paths, exe_dir.join("models").join(WEIGHTS_FILE_NAME));
            push_unique(&mut paths, exe_dir.join(WEIGHTS_FILE_NAME));
            // macOS `.app` bundle: `Contents/MacOS/bin` -> `Contents/Resources/models`.
            push_unique(
                &mut paths,
                exe_dir
                    .join("..")
                    .join("Resources")
                    .join("models")
                    .join(WEIGHTS_FILE_NAME),
            );
            // Cargo layout: `target/release/` or `target/debug/` -> repo root.
            push_unique(
                &mut paths,
                exe_dir
                    .join("..")
                    .join("..")
                    .join("models")
                    .join(WEIGHTS_FILE_NAME),
            );
        }
    }

    paths
}

/// Load FSNW weights from disk, searching multiple candidate paths.
pub fn load_fsnw_weights() -> Result<FsnwWeights, String> {
    let candidates = candidate_weight_paths();
    let found = candidates
        .iter()
        .find(|p| p.is_file())
        .ok_or_else(|| {
            let searched = candidates
                .iter()
                .map(|p| p.display().to_string())
                .collect::<Vec<_>>()
                .join(", ");
            format!("{} not found (searched: {})", WEIGHTS_FILE_NAME, searched)
        })?;

    let mut file =
        File::open(found).map_err(|e| format!("Failed to open {}: {}", found.display(), e))?;
    let mut magic = [0u8; 4];
    file.read_exact(&mut magic)
        .map_err(|e| format!("Failed to read FSNW magic: {}", e))?;
    if &magic != b"FSNW" {
        return Err("Invalid magic header (expected FSNW)".to_string());
    }

    let mut hdr_bytes = [0u8; 20];
    file.read_exact(&mut hdr_bytes)
        .map_err(|e| format!("Failed to read FSNW header: {}", e))?;
    let version = u32::from_le_bytes(hdr_bytes[0..4].try_into().unwrap());
    let scales = u32::from_le_bytes(hdr_bytes[4..8].try_into().unwrap());
    let base_ch = u32::from_le_bytes(hdr_bytes[8..12].try_into().unwrap());
    let b2_mid_ch = u32::from_le_bytes(hdr_bytes[12..16].try_into().unwrap());
    let vec4_count = u32::from_le_bytes(hdr_bytes[16..20].try_into().unwrap());

    if version != 3
        || !(3..=5).contains(&scales)
        || base_ch == 0
        || base_ch > 32
        || b2_mid_ch == 0
        || b2_mid_ch > 32
        || vec4_count == 0
    {
        return Err(format!(
            "Unsupported FSNW header: v={} scales={} base={} b2={} vec4={}",
            version, scales, base_ch, b2_mid_ch, vec4_count
        ));
    }

    let expected = expected_vec4_count(scales, base_ch, b2_mid_ch);
    if vec4_count != expected {
        return Err(format!(
            "FSNW vec4 count mismatch: got {}, expected {}",
            vec4_count, expected
        ));
    }

    let byte_len = (vec4_count as usize) * 16;
    let mut raw_weights = vec![0u8; byte_len];
    file.read_exact(&mut raw_weights)
        .map_err(|e| format!("Truncated FSNW weights: {}", e))?;

    Ok(FsnwWeights {
        scales,
        base_ch,
        b2_mid_ch,
        raw_bytes: raw_weights,
        path: found.display().to_string(),
    })
}
