# 07 — Neural Engine (`NeuralFlowGen` / FlowMaskLite FP16)

The `NEURAL` engine runs a compact multi-scale optical-flow network
(`FlowMaskLite`, FSNW v3 weights) entirely in Metal compute shaders using
half-precision (`half4`) arithmetic. It operates on a fixed, small inference
grid (nominally `480×270` at the default `flow_scale = 0.75`, rounded up to
multiples of 16) and warps/blends the full-resolution captured frames in a
final pass. This keeps the M1 CPU/GPU footprint low while preserving full
Retina output resolution.

Source files:

- `src/neural/neural.rs` — `NeuralFlowGen` orchestration, `generate`, resize
- `src/neural/gpu.rs` — `NeuralCb`/`NeuralWarpCb`, dispatch helpers, textures
- `src/neural/weights.rs` — FSNW v3 binary loader and path resolution
- `src/shaders/neural/neural_flow.metal` — feature pyramid and flow core
- `src/shaders/neural/neural_warp.metal` — full-resolution warp/blend/sharpen
- `src/shaders/mod.rs` — embedded shader sources and kernel names

---

## 1. Architecture Overview

```text
prev_tex (BGRA8Unorm full res)   cur_tex (BGRA8Unorm full res)
        │                                 │
        └───────────────┬─────────────────┘
                        ▼
   Feature pyramid (computed once per real frame pair, t = 0.5)
   ┌───────────────────────────────────────────────────────────────────────┐
   │ w16 (if scales=5)  prep_coarse (mode 0) -> run_block(10 -> base -> 5)│
   │                    save_prior                                        │
   │ w8  (scales>=4)    prep_prior  (mode 3) -> run_block(18 -> base -> 5)│
   │                    add_prior   (mode 4) -> save_prior                │
   │ w4  (always)       prep_prior  / prep_coarse -> run_block(...)       │
   │                    add_prior   -> save_prior                         │
   │ w2  (not Perf)     prep_prior  -> run_block(18 -> b2_mid -> 5)       │
   │                    add_prior   -> save_prior  [prior_w/h = w2]       │
   │ Perf mode: skip w2 block; prior_w/h = w4                             │
   └───────────────────────────────────────────────────────────────────────┘
                        │  cached until invalidate_pyramid()
                        ▼
   Refinement for each requested t ∈ [0, 1]
   ┌───────────────────────────────────────────────────────────────────────┐
   │ prep_ref (mode 5) at w4, src_size = prior_w/h, t = tParam             │
   │ run_block(12 -> base_ch -> 4) at w4                                   │
   │ pack_out (mode 6) at w2: writes flow_out (f01,f10) + mask_out(mask,res)│
   │ neural_warp at full_w × full_h: warp prev/cur, blend, sharpen         │
   └───────────────────────────────────────────────────────────────────────┘
                        ▼
        out_tex / out_tex_b (BGRA8Unorm full res, ping-pong)
```

Key principles:

- **Scale separation:** the network only ever allocates `arr_w × arr_h`
  feature/flow textures (e.g. `480×272` at `flow_scale = 0.75`); only the
  two output textures and the final warp are full-resolution.
- **Pair pyramid reuse:** the expensive feature pyramid is built once for the
  `(prev, cur)` real-frame pair at `t = 0.5`, then reused for all generated
  frames (`t = 0.25/0.5/0.75`, etc.) until `FrameGen` calls
  `invalidate_pyramid()` on each new real frame.
- **FP16 inference:** all feature arrays, flow/mask textures and weights used
  inside the network are `RGBA16Float`/`half4`; the weights buffer stores
  16-byte `float4` records converted to `half4` in the shader.

---

## 2. `NeuralFlowGen` Struct

```rust
pub struct NeuralFlowGen {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pso_flow: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pso_warp: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    weights_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    sam_linear: Retained<ProtocolObject<dyn MTLSamplerState>>,

    feat_a: Retained<ProtocolObject<dyn MTLTexture>>, // RGBA16Float 2D array
    feat_b: Retained<ProtocolObject<dyn MTLTexture>>, // ping-pong feature arrays
    prior: Retained<ProtocolObject<dyn MTLTexture>>,  // RGBA16Float 2D array, 2 slices
    flow_out: Retained<ProtocolObject<dyn MTLTexture>>, // RGBA16Float arr_w × arr_h
    mask_out: Retained<ProtocolObject<dyn MTLTexture>>, // RGBA16Float arr_w × arr_h
    out_tex: Retained<ProtocolObject<dyn MTLTexture>>,   // BGRA8Unorm full_w × full_h
    out_tex_b: Retained<ProtocolObject<dyn MTLTexture>>, // BGRA8Unorm full_w × full_h
    ping_pong: bool,

    full_w: u32, full_h: u32,
    arr_w: u32, arr_h: u32,
    scales: u32,          // 3, 4, or 5 (from FSNW header)
    base_ch: u32,         // channel width for pyramid blocks
    b2_mid_ch: u32,       // channel width for the finest w2 block
    prior_w: u32, prior_h: u32,
    pyramid_valid: bool,
    pub performance_mode: bool,
}
```

| Field | Notes |
|---|---|
| `weights_buf` | `MTLResourceOptions::StorageModeShared`; holds all `raw_bytes` of the FSNW file (float4 records). |
| `feat_a` / `feat_b` | `RGBA16Float` `Type2DArray`, `arr_w × arr_h × max_slices`. `max_slices = (max(base_ch, b2_mid_ch, 18) + 3) / 4`; 18 covers the fixed 18-channel inputs of later blocks. |
| `prior` | `RGBA16Float` array, `arr_w × arr_h × 2`; stores the coarse prior flow/mask pair passed down to the next pyramid level. |
| `flow_out` | Output of `pack_out`: `.xy = f01`, `.zw = f10` (flow vectors). |
| `mask_out` | Output of `pack_out`: `.x = mask`, `.yzw = residual`. |
| `out_tex` / `out_tex_b` | Full-resolution output ping-pong textures; `generate` alternates between them. |
| `prior_w/h` | Resolution of the current prior (equals `w2/h2` normally, `w4/h4` in `performance_mode`). |
| `pyramid_valid` | Whether the pair pyramid for the current real-frame pair is cached. Set false by `invalidate_pyramid()` / `resize()`. |
| `performance_mode` | Set by `FrameGen` when quality is `Performance`; skips the finest `w2` pyramid level. |

---

## 3. FSNW v3 Weights Format

### 3.1 Path resolution (`weights.rs`)

`candidate_weight_paths()` returns a deduplicated list in this order:

1. `models/neural_hlsl_weights.bin` (CWD; `cargo run` from repo root)
2. `neural_hlsl_weights.bin` (CWD)
3. `reference_neural/src/neural/models/neural_hlsl_weights.bin` (local reference tree)
4. `<exe_dir>/models/neural_hlsl_weights.bin`
5. `<exe_dir>/neural_hlsl_weights.bin`
6. `<exe_dir>/../Resources/models/neural_hlsl_weights.bin` (macOS `.app` bundle: `Contents/MacOS/<bin>` → `Contents/Resources/models`)
7. `<exe_dir>/../../models/neural_hlsl_weights.bin` (Cargo `target/release` or `target/debug` → repo root `models/`)

`load_fsnw_weights()` picks the first existing file (`is_file()`); if none
exists, returns a formatted error listing all searched paths.

### 3.2 Binary header

```text
offset  size  field
0       4     magic = ASCII "FSNW"
4       4     version (u32 LE; must equal 3)
8       4     scales  (u32 LE; must be in 3..=5)
12      4     base_ch (u32 LE; 1..=32)
16      4     b2_mid_ch (u32 LE; 1..=32)
20      4     vec4_count (u32 LE; > 0)
24      16*N  weight records (N = vec4_count), each 16 bytes (float4)
```

Validation:

- magic must be `b"FSNW"`;
- `version == 3`;
- `scales ∈ [3, 5]`;
- `base_ch ∈ [1, 32]`, `b2_mid_ch ∈ [1, 32]`, `vec4_count > 0`;
- `vec4_count` must exactly equal `expected_vec4_count(scales, base_ch,
  b2_mid_ch)` computed from block shapes;
- file must contain `vec4_count * 16` bytes (`read_exact`).

### 3.3 Weight layout

Each residual block in `run_block` has four sublayers and consumes a
contiguous slice of the flat vec4 buffer. `block_vec4s(cin, cmid, cout)`:

```text
in_s  = ceil(cin/4), mid_s = ceil(cmid/4), out_s = ceil(cout/4)
block = (mid_s + cmid * in_s * 9)    // conv3x3 cin -> cmid + bias
      + (mid_s + mid_s * 9)          // depthwise 3x3 cmid -> cmid + bias
      + (mid_s + cmid * mid_s)       // pointwise 1x1 cmid -> cmid + bias
      + (out_s + cout * mid_s * 9)   // conv3x3 cmid -> cout + bias
```

Biases are stored as vec4 records at the start of each sublayer's slice;
weights follow. `expected_vec4_count`:

| `scales` | Sum of blocks |
|---:|---|
| 5 | `block(10, base, 5) + block(18, base, 5) + block(18, base, 5) + block(18, b2_mid, 5) + block(12, base, 4)` |
| 4 | `block(10, base, 5) + block(18, base, 5) + block(18, b2_mid, 5) + block(12, base, 4)` |
| 3 (default) | `block(10, base, 5) + block(18, b2_mid, 5) + block(12, base, 4)` |

`skip_block(cin, cmid, cout, &mut off)` advances the offset by
`block_vec4s(...)` when the cached pyramid path skips dispatching those blocks
(keeping later weights aligned).

---

## 4. Construction — `try_load`

```rust
pub fn try_load(
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    full_w: u32,
    full_h: u32,
    flow_scale: f32,
) -> Result<Self, String>
```

Steps:

1. `load_fsnw_weights()`.
2. Upload `raw_bytes` into an `MTLBuffer` (`StorageModeShared`).
3. Compile `neural_flow` from `NEURAL_FLOW_SHADER` and `neural_warp` from
   `NEURAL_WARP_SHADER`; create compute PSOs.
4. Create a clamp-to-edge linear `MTLSamplerState`.
5. Compute inference grid:
   ```rust
   let s = flow_scale.clamp(0.25, 1.0);
   let arr_w = ((((640.0 * s).round() as u32).max(64) + 15) / 16) * 16;
   let arr_h = ((((360.0 * s).round() as u32).max(64) + 15) / 16) * 16;
   ```
   With the default `flow_scale = 0.75`: `640*0.75 = 480` → `arr_w = 480`;
   `360*0.75 = 270` → rounded up to multiple of 16 → `arr_h = 272`.
   The documented nominal grid is `480×270`, but the allocated array is
   `480×272` due to the 16-pixel alignment requirement.
6. `max_slices = (max(base_ch, b2_mid_ch, 18) + 3) / 4`.
7. Allocate:
   - `feat_a`, `feat_b`: `RGBA16Float` 2D array `arr_w × arr_h × max_slices`.
   - `prior`: `RGBA16Float` 2D array `arr_w × arr_h × 2`.
   - `flow_out`, `mask_out`: `RGBA16Float` 2D `arr_w × arr_h`.
   - `out_tex`, `out_tex_b`: `BGRA8Unorm` 2D `full_w × full_h`.
   - all use `ShaderRead | ShaderWrite`, no mipmaps (`make_2d_tex` /
     `make_array_tex`).
8. `prior_w = arr_w / 2`, `prior_h = arr_h / 2`; `pyramid_valid = false`,
   `performance_mode = false`, `ping_pong = false`.
9. Logs:
   ```text
   Neural FlowMaskLite loaded: v3 (<scales> scales, base_ch=<...>, b2_mid=<...>, grid=<arr_w>x<arr_h>) from <path>
   ```

There is one `#[test]`, `test_neural_fsnw_inference_on_gpu`, which loads the
shipped weights at `flow_scale = 0.5`, generates a frame from two `320×180`
blank textures, and asserts the returned texture is `320×180`.

---

## 5. Dispatch Helpers and Uniforms

### 5.1 GPU uniforms (`gpu.rs`)

```rust
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct NeuralCb {
    pub dst_size: [u32; 2],
    pub src_size: [u32; 2],
    pub full_size: [u32; 2],
    pub arr_size: [u32; 2],
    pub mode: u32,       // 0..7 stage selector
    pub in_ch: u32,
    pub out_ch: u32,
    pub act: u32,        // 0:none, 1:leaky(0.1)
    pub w_off: u32,
    pub b_off: u32,
    pub w_off2: u32,     // reserved (unused)
    pub b_off2: u32,     // reserved (unused)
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
```

The MSL structs in `neural_flow.metal` and `neural_warp.metal` mirror these
fields. `NeuralCb::base_cb(dw, dh, mode, t)` fills `dst_size = src_size =
[dw, dh]`, `full_size`, `arr_size`, `mode`, `t_param`; callers patch
`src_size`, `prior_size`, channel counts, offsets, activation and dilation.

### 5.2 `dispatch_flow`

Signature (in `gpu.rs`):

```rust
pub fn dispatch_flow(
    cmd, pso_flow, weights_buf, sam_linear,
    prior, flow_out, mask_out, cb, z_slices,
    prev_tex, cur_tex,
    src_arr: Option<&MTLTexture>,
    aux_arr: Option<&MTLTexture>,
    dst_arr: &MTLTexture,
    _bind_outputs: bool, // currently unused
)
```

- Opens a compute encoder, sets PSO, binds:
  - texture 0 = `prev_tex`
  - texture 1 = `cur_tex`
  - texture 2 = `src_arr.or(prior)`
  - texture 4 = `aux_arr.or(prior)`
  - texture 3 = `src_arr.or(prior)` (the same texture also bound as the
    sample view; valid because GLSL/MSL read views share the same backing)
  - texture 5 = `dst_arr`
  - texture 6 = `flow_out`
  - texture 7 = `mask_out`
  - buffer 0 = `weights_buf`
  - buffer 1 = `NeuralCb` via `setBytes`
  - sampler 0 = `sam_linear`
- Always passes valid dummy textures (`prior`/`feat`/`flow`/`mask`) instead
  of nil, matching the AGENTS "no nil active texture slots" rule.
- Dispatches `ceil(dst_size.x / 16) × ceil(dst_size.y / 16) × max(z_slices, 1)`
  threadgroups of `16×16×1` threads.
- `_bind_outputs` is not used by the current implementation; mode 6 writes
  `dstFlow`/`dstMask` directly in the kernel.

### 5.3 `dispatch_warp`

- Binds textures: 0 `prev`, 1 `cur`, 2 `flow_out`, 3 `mask_out`, 4 `out_tex`.
- Buffer 0: `NeuralWarpCb { dst_size = [full_w, full_h], t, pad: 0 }`.
- Sampler 0: linear clamp.
- Dispatch `ceil(full_w/16) × ceil(full_h/16)` threadgroups of `16×16`.

### 5.4 `save_prior`

Uses an `MTLBlitCommandEncoder` on the same command buffer to copy slices 0
and 1 of `feat_a` or `feat_b` (controlled by `from_a`) into `prior` slices 0
and 1 for `pw × ph` pixels.

---

## 6. Network Execution in `NeuralFlowGen::generate`

```rust
pub fn generate(&mut self, prev_tex, cur_tex, t: f64) -> &MTLTexture
```

1. **Ping-pong selection:**
   ```rust
   let was_ping_pong = self.ping_pong;
   self.ping_pong = !self.ping_pong;
   let out_tex = if !was_ping_pong { &self.out_tex } else { &self.out_tex_b };
   ```
   First call uses `out_tex`; second uses `out_tex_b`; alternating avoids
   overwriting a texture potentially still sampled by an in-flight presenter
   command buffer.
2. `t_param = (t as f32).clamp(0.0, 1.0)` (neural path never extrapolates).
3. Resolution table:
   ```text
   w2,  h2  = arr_w, arr_h        (full inference grid, e.g. 480×272)
   w4,  h4  = max(w2/2,1), h2/2
   w8,  h8  = w2/4, h2/4
   w16, h16 = w2/8, h2/8
   ```
4. Create one command buffer; `off = 0`, `a_is_src = true`.
5. **Feature pyramid if `!pyramid_valid`** (built with `pyr_t = 0.5`):
   - **`scales == 5`:**
     - `mode 0` at `w16` (`dst_size = w16/h16`, `src_size = w16/h16`, t=0.5),
       dispatched with one threadgroup z-slice into `feat_a`.
     - `run_block(w16, h16, cin=10, cmid=base_ch, cout=5, off, dw_dil=2)`.
     - `save_prior(..., a_is_src, w16, h16)`.
     - `mode 3` at `w8` (`src_size = [w16,h16]`) writes warped features to
       `feat_a`; `a_is_src = true`.
     - `run_block(w8, h8, cin=18, cmid=base_ch, cout=5, off, dw_dil=2)`.
     - `mode 4` at `w8` (`src_size = [w16,h16]`, aux=`prior`, src/dst feature
       pair from `a_is_src`) combines prior residual into the other feature
       array; flip `a_is_src`; `save_prior(..., w8, h8)`.
   - **`scales == 4`:**
     - `mode 0` at `w8` → `run_block(w8, h8, 10, base_ch, 5, 2)` →
       `save_prior(w8, h8)`.
   - **`scales >= 4`** (`scales == 4` or `5`) then does the `w4` level:
     - `mode 3` at `w4` (`src_size = [w8,h8]`) → `run_block(w4, h4, 18,
       base_ch, 5, 1)` → `mode 4` at `w4` (`src_size = [w8,h8]`) →
       `save_prior(w4, h4)`.
   - **`scales < 4` (3):** `mode 0` at `w4` → `run_block(w4, h4, 10,
     base_ch, 5, 1)` → `save_prior(w4, h4)`.
   - **Finest level:**
     - If `!performance_mode`: `mode 3` at `w2` (`src_size = [w4,h4]`) →
       `run_block(w2, h2, 18, b2_mid_ch, 5, 1)` → `mode 4` at `w2`
       (`src_size = [w4,h4]`) → `save_prior(w2, h2)`; `prior_w = w2`,
       `prior_h = h2`.
     - If `performance_mode`: weights for the `w2` block are skipped via
       `skip_block(18, b2_mid_ch, 5, &mut off)`; `prior_w = w4`,
       `prior_h = h4` (reuses the `w4` prior at the refinement step).
   - `pyramid_valid = true`.
6. **Cached pyramid path (`pyramid_valid == true`):** only advance `off` with
   the same block sizes so the weight pointers for the refinement block remain
   correct:
   - `scales == 5`: skip `10/base/5`, `18/base/5`, `18/base/5`;
   - `scales == 4`: skip `10/base/5`, `18/base/5`;
   - otherwise skip `10/base/5`;
   - then always skip `18/b2_mid/5`.
7. **Refinement (always runs, for any `t`):**
   - `mode 5` (`prep_ref`) at `w4/h4`, `src_size = [prior_w, prior_h]`,
     `prior_size = [prior_w, prior_h]`, `t_param = t_param`, source/aux
     feature = `prior`, destination `feat_a`, one z-slice.
   - `a_is_src = true`;
     `run_block(w4, h4, cin=12, cmid=base_ch, cout=4, off, dw_dil=1)`.
   - `mode 6` (`pack_out`) at `w2/h2`, `src_size = [w4,h4]`,
     `prior_size = [prior_w, prior_h]`, aux = `prior`, src/dst feature pair
     from `a_is_src`, `t_param = t_param`, `_bind_outputs = true`.
   - `dispatch_warp` at `full_w × full_h` with `prev_tex`, `cur_tex`,
     `flow_out`, `mask_out`, chosen `out_tex`, and `t_param`.
8. Commit the command buffer and return the chosen output texture. No
   `waitUntilCompleted()`: the presenter submits on the same queue later.

### `run_block` internals

`run_block(cmd, prev, cur, dw, dh, cin, cmid, cout, off, dw_dil, a_is_src)`
encodes four sequential stages (alternating feature arrays after each):

| Stage | `mode` | Operation | Channels | Weight slice |
|---|---:|---|---|---|
| 0 | 1 | 3×3 convolution `cin → cmid`, leaky ReLU 0.1 | `cin → cmid` | bias `mid_s`, weights `cmid * in_s * 9` |
| 1 | 2 | depthwise 3×3 convolution `cmid → cmid`, dilation `dw_dil`, no activation | `cmid → cmid` | bias `mid_s`, weights `mid_s * 9` |
| 2 | 7 | pointwise 1×1 `cmid → cmid`, leaky ReLU 0.1 | `cmid → cmid` | bias `mid_s`, weights `cmid * mid_s` |
| 3 | 1 | 3×3 convolution `cmid → cout`, no activation | `cmid → cout` | bias `out_s`, weights `cout * mid_s * 9` |

`in_s = ceil(cin/4)`, `mid_s = ceil(cmid/4)`, `out_s = ceil(cout/4)`. Every
stage advances `off` by the exact number of vec4s consumed. `z_slices` passed
to `dispatch_flow` is `mid_s` for stages 0–2 and `out_s` for stage 3.

---

## 7. Shader Kernels

### 7.1 `neural_flow` — threadgroup tiling

Constants in `neural_flow.metal`:

```metal
#define NF_TILE_TG   16
#define NF_TILE_DIM  (NF_TILE_TG + 2)   // 18, includes 1-pixel halo
#define NF_TILE_N    (NF_TILE_DIM * NF_TILE_DIM) // 324
```

`threadgroup half4 sTile[324];` is declared at kernel top scope (never inside a
branch, per AGENTS rule). Only `mode 1` uses it:

- Each threadgroup processes a 16×16 output tile with a 16×16 threadgroup;
  `gid.xy * 16 - 1` is the halo-inclusive tile origin.
- `gid.z` selects the output feature slice (`os`); `oc0 = os * 4` is the first
  output channel of that slice.
- Accumulator starts from bias `weights[bOff + os]`.
- For each input slice `is` in `0..ceil(inCh/4)`:
  - cooperatively load the 18×18 tile from `srcRead` (clamped via
    `read_ch4` / `srcMaxP`) into `sTile`, one half4 per entry;
  - `threadgroup_barrier(mem_threadgroup)`.
  - For each of 9 taps `(ky,kx)`, fetch `v = sTile[(gt.y+ky)*18 + (gt.x+kx)]`
    and for each of the 4 output channels `oc0+c` (if `< outCh`) accumulate
    `dot(v, half4(weights[row + kIdx]))`.
  - barrier before reusing `sTile`.
- Writes `dstArr` at slice `os` after optional leaky activation
  (`max(acc, acc * 0.1h)` when `act == 1`), bounds-checked against `dstSize`.
- All other modes early-out if outside `dstSize` and use direct array reads.

### 7.2 Mode reference

| Mode | Name (comment) | Inputs used | Outputs written | Behaviour |
|---:|---|---|---|---|
| 0 | `prep_coarse` | `prevTex`, `curTex` | `dstArr` slices 0..2 | 2×2 box downsampling via four bilinear taps (`sample_box2x2` at ±0.25 texel) of prev/cur at `uv`; packs raw/warped RGB and absolute difference into 3 slices (`float4(a, b.r)`, `float4(b.gb, d.r)`, `float4(d.b, tParam, 0,0)`). |
| 1 | `conv3x3` | `srcRead` (array), weights | `dstArr` slice `os` | Tiled 3×3 convolution with threadgroup halo; optional leaky ReLU. |
| 2 | `dw3x3` | `srcRead` | `dstArr` slice `is` | Depthwise 3×3 at dilation `dil = max(1, cb.dilation)`; each slice uses 9 weights plus bias; no activation. |
| 3 | `prep_prior` | `prevTex`, `curTex`, `srcSample` (prior/feat) | `dstArr` slices 0..4 | Upsamples prior flow/mask from `srcSize` to array grid; `f01 = p0.xy * 2`, `f10 = p0.zw * 2`; bilinearly warps prev/cur at `uv + f01*dstTexel` and `uv + f10*dstTexel`; packs warped RGB, flows, and mask alongside raw prev/cur; 5 slices. |
| 4 | `add_prior` | `auxSample` (prior), `srcRead` (feature) | `dstArr` slices 0..1 | Reads prior slices 0/1 at scaled prior UV, adds prior flow*2 and mask to feature slices 0/1 (residual combination). |
| 5 | `prep_ref` | `prevTex`, `curTex`, `srcSample` (prior) | `dstArr` slices 0..2 | At refinement resolution, computes `flowScale = fullSize/priorSize`, `f01 = p0.xy * flowScale * (2*t)`, `f10 = p0.zw * flowScale * (2*(1-t))`, mask = sigmoid(`p1.x`), samples warped prev/cur at `uv + flow*fullTexel`; writes 3 slices. |
| 6 | `pack_out` | `auxSample` (prior), `srcSample` (feat) | `dstFlow`, `dstMask` | Final packing: reads prior p0/p1 and feature slice 0; computes scaled flows with `t`, `mask = sigmoid(p1.x + ref.x)`, `residual = 0.1 * tanh(ref.yzw)`; writes flow `(f01, f10)` to `flow_out` and `(mask, residual)` to `mask_out`. |
| 7 | `pw1x1` | `srcRead` | `dstArr` slice `os` | Pointwise 1×1 convolution; dot products across input slices, optional leaky ReLU; bias from `weights[bOff + os]`. |

`sample_box2x2` averages 4 bilinear taps at `uv ± (0.25 * texel)` to suppress
aliasing when downsampling full-resolution detail into the inference grid.
`scale_uv(uv, sz, arrSize)` maps full/array UV into a sub-resolution slice's
valid region, clamping to half-texel borders so bilinear samples never bleed
past active texels.

### 7.3 `neural_warp` — full-resolution synthesis

Inputs: `prevTex`, `curTex` (BGRA8Unorm), `flowTex` (`flow_out`), `maskTex`
(`mask_out`); output `dstOut` (full-res BGRA8Unorm).

1. `uv = (dt.xy + 0.5) / dstSize`, `texel = 1 / dstSize`.
2. Bilinear sample flow `(flowF, flowB)` and mask/residual `(mask, res)`.
3. **Static HUD protection**: read `prevCenter`, `curCenter`; if
   `length(cur - prev) < 0.015` and `|flowF| > 2.5`, attenuate both flow
   vectors by `saturate(staticDiff / 0.015)` so crosshairs/text stay sharp.
4. Warp samples:
   - `wa = prevTex.sample(uv + flowF * texel)`
   - `wb = curTex.sample(uv + flowB * texel)`
   - `mask = saturate(mr.x)`, `res = mr.yzw`.
5. **Occlusion awareness**:
   ```text
   colorDiff = length(wa - wb)
   flowErr   = length(flowF + flowB)
   occlusion = saturate(max(smoothstep(0.14, 0.30, colorDiff),
                            smoothstep(2.0, 6.0, flowErr) * 0.75))
   temporalBias = (t < 0.5) ? 1.0 : 0.0
   wPrev = mix(mask, temporalBias, occlusion)
   warped = saturate(wa * wPrev + wb * (1 - wPrev) + res)
   ```
6. **Edge-aware fallback**: `fallback = saturate(t < 0.5 ? prevCenter :
   curCenter)`, `edgeBlend = smoothstep(0.14, 0.30, colorDiff)`,
   `center = mix(warped, fallback, edgeBlend)`.
7. **5-tap contrast-adaptive sharpening**:
   - Re-evaluates the warp blend at N/S/W/E neighbours using the helper
     `warp_blend` (which samples prev/cur at the neighbour UV with the same
     flows/mask/residual);
   - `blur = 0.25 * (N + S + W + E)`;
   - `detail = center - blur`;
   - `adapt = saturate(length(detail) * 16.0)`;
   - `col = saturate(center + detail * (0.22 * adapt))`;
   - writes `float4(col, 1.0)`.

The warp pass is full-resolution (`ceil(full_w/16) × ceil(full_h/16)`), so its
cost scales with output pixels while inference cost stays fixed at the compact
inference grid.

---

## 8. Lifecycle and FrameGen Integration

| Method | Behaviour |
|---|---|
| `invalidate_pyramid()` | Sets `pyramid_valid = false`. `FrameGen` calls this on every new real frame for VT and NEURAL paths, and on Classic real-frame ingestion when neural is loaded. |
| `resize(full_w, full_h)` | Rejects zero dimensions; no-op if unchanged. Reallocates only `out_tex` and `out_tex_b` at the new full resolution; resets `ping_pong = false`, `pyramid_valid = false`. The internal inference grid (`arr_w/arr_h`) never changes, so the rest of the allocations and weights remain valid. |
| `generate(prev_tex, cur_tex, t)` | Encodes the pipeline, commits, returns `&out_tex`/`&out_tex_b`. `prev_tex`/`cur_tex` come from `ClassicFlowGen::prev_tex()`/`cur_tex()` (raw RGBA history maintained even when NEURAL is selected). |

- `FrameGen::new` calls `try_load(..., 0.75)`. If it fails (missing weights,
  invalid file, shader compile / PSO creation failure, texture allocation
  failure), `FrameGen` logs the error and leaves `neural = None`, so the
  selected engine remains `NEURAL` with internal `CLASSIC` fallback and HUD
  badge `NEURAL*`.
- `FrameGen::apply_settings` or `FrameGen::new` sets
  `performance_mode = (quality == FgQuality::Performance)`.
- `FrameGen::generate` calls `neural.generate(prev, cur, t)`,
  `classic.mark_output()`, and returns the texture. The presenter consumes it
  on the shared queue.
- If `resize` fails, `FrameGen` logs
  `NEURAL resize failed (WxH: err); falling back internally to CLASSIC optical flow (badge NEURAL*).`
  and drops the neural engine (`self.neural = None`); no retry until the next
  `FrameGen::new`.

---

## 9. Threading & Ordering

- `NeuralFlowGen` is owned by `FrameGen` on the main/UI thread; all encoding
  happens on that thread while GPU execution is asynchronous.
- Every dispatch for one `generate` call is encoded into **one command
  buffer** and committed once. `save_prior` adds blit encoders inside the same
  command buffer. Metal orders the encoder sequence: feature pyramid →
  refinement → pack → warp.
- No `waitUntilCompleted()` appears in this module. `Presenter` submits its
  presentation command buffer later on the same `MTLCommandQueue`, so sampling
  `out_tex` is ordered after all neural dispatches.
- The two output textures alternate per call (`ping_pong`), so a still-in-flight
  present command buffer is not overwritten by the next `generate` call.
- Feature array reuse is safe within one command buffer because `feat_a` and
  `feat_b` alternate as source/destination; Metal command encoder ordering
  prevents read-after-write hazards across encoders/dispatches within the
  buffer.

---

## 10. Edge Cases & Known Limitations

- **Fixed inference resolution:** `arr_w/arr_h` depend only on `flow_scale`
  (clamped `0.25..1.0`, minimum 64 before 16-alignment), not on the capture
  size. Large captures rely on the final `neural_warp` for full-resolution
  detail, so very large motion relative to the network's receptive field may
  lose accuracy compared with full-resolution flow.
- **Default grid is 480×272, not 480×270:** the Y dimension is rounded up to a
  multiple of 16 to keep all pyramid subdivisions (`w2/2`, `w2/4`, `w2/8`)
  integral.
- **Phase clamping:** `t` is clamped to `[0, 1]`; limited predictive
  extrapolation (`t > 1`) is ignored by this backend (only CLASSIC supports
  it).
- **`performance_mode` skips the finest `w2` pyramid level:** in `Performance`
  quality the prior stays at `w4` and the `w2` block's weights are skipped;
  refinement still runs at `w4` and pack/warp still produce `w2` flow/mask.
  Changing quality mid-capture updates `performance_mode`, but an already
  built pyramid remains cached until the next real frame invalidates it — the
  next `generate` after a switch could use a prior built with the previous
  mode's `prior_w/h`. `FrameGen::apply_settings` does not invalidate the
  pyramid immediately.
- **`_bind_outputs` unused:** `dispatch_flow` always binds `flow_out` and
  `mask_out` even for modes that do not write them, matching the dummy-slot
  policy.
- **Reserved uniform fields:** `NeuralCb.w_off2` / `b_off2` are present in
  both Rust and MSL for layout compatibility but unused.
- **FSNW weight `vec4_count` validation** is strict; a weights file with a
  different architecture configuration (channel counts/scales) is rejected
  and triggers the `NEURAL*` fallback.
- **No retry after resize failure:** once `FrameGen` drops `neural` it stays
  `None` for that capture session; restarting capture rebuilds `FrameGen`.
- **Errors inside committed GPU work are not observed** at encode time (no
  wait/status check); the design relies on the shared queue and the presenter's
  synchronous drawable acquisition for pacing.
- **`flow_scale` is fixed by `FrameGen`:** `FrameGen` always passes `0.75` to
  `try_load`; tests use other scales directly.
