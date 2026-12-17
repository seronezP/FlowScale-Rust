# 06 — Classic Metal Optical-Flow Engine (`ClassicFlowGen`)

The `CLASSIC` engine is a self-contained Metal compute pipeline that builds a
five-level luma pyramid, estimates bidirectional optical flow
(coarse-to-fine), smooths the flow with an edge-aware bilateral filter, and
synthesizes the interpolated (or briefly extrapolated) frame with
forward/backward consistency checks.

Source files:

- `src/framegen/classic.rs` — resource ownership, command encoding, tests
- `src/shaders/types.metal` — `FgCb` and shared patch-cost helpers
- `src/shaders/classic/rgba_to_y.metal`
- `src/shaders/classic/downsample2x.metal`
- `src/shaders/classic/flow_coarse.metal`
- `src/shaders/classic/flow_refine.metal` (`flow_refine` + `flow_smooth`)
- `src/shaders/classic/warp_blend.metal`
- `src/shaders/mod.rs` — embedded source strings, kernel names, compilation

---

## 1. Responsibilities

| Layer | Responsibility |
|---|---|
| `ClassicFlowGen` | Allocate per-frame luma pyramid chains (`A`, `B`), bidirectional `FlowField`s, and the `out` texture; compile and own six compute PSOs and two samplers; encode all passes on the shared `MTLCommandQueue`. |
| `YChain` | Full-resolution `BGRA8Unorm` RGBA texture plus four `R8Unorm` luma levels (`1/2`, `1/4`, `1/8`, `1/16`). |
| `FlowField` | One direction of dense motion: a coarse `RGBA16Float` field at `1/8` grid resolution and two dense `RGBA16Float` fields (`temp`, `refined`) at the refine resolution. |
| Shaders | `rgba_to_y`, `downsample2x`, `flow_coarse`, `flow_refine`, `flow_smooth`, `warp_blend`. |

The engine never waits for the GPU on the real-frame or generate paths. Every
command buffer is committed to the same queue used by `FrameGen` and
`Presenter`, so GPU order is guaranteed by queue submission order.

---

## 2. Pipeline Diagram

```text
New real frame (SCStream BGRA8Unorm texture)
        │
        ▼
 on_new_real_frame(src_rgba)
        │  if has_cur: swap A/B (previous frame becomes A)
        │  Blit: src_rgba -> b.rgba
        │
        ├─ compute encoder ────────────────────────────────────────────────┐
        │   encode_y_chain(b):                                             │
        │     rgba_to_y  (b.rgba -> b.half)                                 │
        │     downsample2x (b.half -> b.quart -> b.eighth -> b.sixteenth)   │
        │   if pyramid_stale && has_prev: rebuild a's chain                 │
        │                                                                   │
        │   if has_prev:                                                    │
        │     flow_coarse  x2 (A->B: texPrev=b, texCur=a; B->A: reversed)   │
        │        -> flow_ab.coarse / flow_ba.coarse  (RGBA16Float 1/8)      │
        │     flow_refine  x2 (coarse upsampled + local search)             │
        │        -> flow_ab.temp / flow_ba.temp                             │
        │     flow_smooth  x2 (edge-aware bilateral filter)                 │
        │        -> flow_ab.refined / flow_ba.refined                       │
        └───────────────────────────────────────────────────────────────────┘
        │ commit (no wait)
        ▼
 ready() == has_prev && has_cur

 generate(t)
        │  if !ready(): return &b.rgba
        │  t clamped to [0.0, 1.04]
        │  warp_blend(A, B, flow_ab.refined, flow_ba.refined -> out)
        │  commit (no wait); has_output = true
        ▼
 &out (BGRA8Unorm full-resolution texture)
```

---

## 3. Shared Uniform Buffer (`FgCb`)

Defined in Rust in `src/shaders/mod.rs` and mirrored field-for-field in
`src/shaders/types.metal`:

```rust
#[repr(C)]
#[derive(Debug, Copy, Clone, Default)]
pub struct FgCb {
    pub src_size: [u32; 2],   // source texture width/height (full-res or level)
    pub dst_size: [u32; 2],   // dispatch output width/height
    pub t_param: f32,         // interpolation position [0.0, 1.04]
    pub tau: f32,             // photometric tolerance (CLASSIC: 0.055)
    pub k_occ: f32,           // occlusion strictness (8..20)
    pub flow_clamp: f32,      // max per-axis motion vector magnitude (full-res px)
    pub search_r: i32,        // coarse search radius (8th-level pixels)
    pub refine_r: i32,        // local refine radius (refine-level pixels, clamped 1..2)
    pub grid_step: i32,       // coarse grid spacing in full-res pixels (default 8)
    pub sharpen: f32,         // reserve (also used as the 48-byte slot)
}
const _: () = assert!(std::mem::size_of::<FgCb>() == 48);
```

`FgCb` is also reused by the Lanczos-3 upscale kernel (`src_size`,
`dst_size` only) and passed as `setBytes:length:atIndex:0` (48 bytes) to every
CLASSIC compute dispatch.

`types.metal` defines the shared 3×3 patch metric used by both flow passes:

| Helper | Behaviour |
|---|---|
| `FgReadPatch3x3(tex, center, hi)` | Reads the 3×3 `.r` luma patch around `center`, clamping each coordinate to `[0, hi]`. |
| `FgCensus3x3(patch)` | 8-bit Census signature: for each of the 8 non-centre neighbours, sets a bit when `neighbor > center + 0.004f`. |
| `FgPatchCost(prevPatch, curPatch, prevCensus, curCensus)` | `0.7 * (SAD / 9) + 0.3 * (popcount(prevCensus ^ curCensus) / 8)` in `[0, 1]`. The Census term is illumination-invariant; the SAD term keeps the cost surface smooth for parabola fitting. |
| `FgPatchContrast(patch)` | Mean absolute deviation of the 3×3 luma patch (texture-confidence proxy). |
| `FgCandidateCost(texPrev, prevCenter, curPatch, curCensus, hi)` | Reads the target patch at `prevCenter`, computes its Census, and returns `FgPatchCost`. |

---

## 4. GPU Resources

### 4.1 `YChain`

```rust
struct YChain {
    rgba: Retained<ProtocolObject<dyn MTLTexture>>,      // BGRA8Unorm, w × h
    half: Retained<ProtocolObject<dyn MTLTexture>>,      // R8Unorm, (w/2) × (h/2)
    quart: Retained<ProtocolObject<dyn MTLTexture>>,     // R8Unorm, (w/4) × (h/4)
    eighth: Retained<ProtocolObject<dyn MTLTexture>>,    // R8Unorm, (w/8) × (h/8)
    sixteenth: Retained<ProtocolObject<dyn MTLTexture>>, // R8Unorm, (w/16) × (h/16)
}
```

- All levels use `max(1)` per axis to avoid zero-sized textures on tiny inputs.
- `sixteenth` is used by `flow_coarse` Stage A (wide-range coarse search) even
  though the top-level architecture comments describe the pyramid as
  `1/1..1/8`.
- Resource creation goes through `make_texture(device, w, h, format)`, which
  sets `ShaderRead | ShaderWrite`, no mipmaps, default private storage.

### 4.2 `FlowField`

```rust
struct FlowField {
    coarse:  RGBA16Float, gw × gh,   // 1/8 grid (or grid_step)
    temp:    RGBA16Float, rw × rh,   // flow_refine output
    refined: RGBA16Float, rw × rh,   // flow_smooth output, consumed by warp_blend
}
```

`RGBA16Float` is required instead of `RG16Float` because four values are
carried per texel: `.xy` full-resolution motion in pixels, `.z` confidence
(`0..1`), `.w` raw match cost.

### 4.3 `ClassicFlowGen` Fields

```rust
pub struct ClassicFlowGen {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    w: u32, h: u32,          // capture dimensions
    gw: u32, gh: u32,        // coarse grid dims = ceil(w / grid_step), ceil(h / grid_step)
    rw: u32, rh: u32,        // refine grid dims = level_dims(w, h, refine_div)
    refine_div: u32,         // 2 (half luma) or 4 (quarter luma)

    a: YChain,               // previous real frame
    b: YChain,               // current real frame
    has_prev: bool,
    has_cur: bool,
    has_output: bool,

    flow_ab: FlowField,      // A -> B
    flow_ba: FlowField,      // B -> A
    out: Retained<ProtocolObject<dyn MTLTexture>>, // BGRA8Unorm w × h

    sam_point:  MTLSamplerState, // nearest, clamp-to-edge
    sam_linear: MTLSamplerState, // linear, clamp-to-edge

    pso_to_y:   MTLComputePipelineState, // rgba_to_y
    pso_down2x: MTLComputePipelineState, // downsample2x
    pso_coarse: MTLComputePipelineState, // flow_coarse
    pso_refine: MTLComputePipelineState, // flow_refine
    pso_smooth: MTLComputePipelineState, // flow_smooth (from flow_refine.metal)
    pso_blend:  MTLComputePipelineState, // warp_blend

    coarse_r: i32,
    refine_r: i32,
    grid_step: i32,
    tau: f32,
    k_occ: f32,
    clamp_frac: f32,
    pyramid_stale: bool,     // set by copy_real_frame; forces A chain rebuild
}
```

### 4.4 Quality Presets and Derived Parameters

`FgQuality::params()` provides `(coarse_r, refine_r, grid_step, use_refine)`.
`ClassicFlowGen` ignores `use_refine` and always runs the refine pass, but uses
`refine_divisor(quality)`:

| Preset | `coarse_r` | `refine_r` | `grid_step` | `refine_div` | Refine luma level | Dense grid |
|---|---:|---:|---:|---:|---|---|
| `Performance` | 6 | 2 | 8 | 4 | `quart` (`1/4`) | `(w/4) × (h/4)` |
| `Balanced` | 8 | 3 (clamped to 2 in shader) | 8 | 2 | `half` (`1/2`) | `(w/2) × (h/2)` |
| `Quality` | 10 | 4 (clamped to 2 in shader) | 8 | 2 | `half` (`1/2`) | `(w/2) × (h/2)` |

Note that `flow_refine` clamps `cb.refine_r` to `[1, 2]`, so the preset's
`refine_r` above 2 effectively becomes a 5×5 local neighbourhood (radius 2) at
the selected refine level.

Derived constants in `ClassicFlowGen::new` / `apply_settings`:

```text
sup        = clamp(artifact_sup, 0.0, 1.0)
clamp_frac = 0.020 + 0.060 * (1.0 - sup)
k_occ      = 8.0 + 12.0 * sup
tau        = 0.055
```

At the default `artifact_suppression = 0.45`:
`clamp_frac = 0.053`, `k_occ = 13.4`.

`flow_clamp_px()` computes the per-axis motion clamp:

```rust
let search_bound = self.coarse_r.max(1) as f32 * 8.0
    + self.refine_r.clamp(1, 2) as f32 * 4.0
    + 1.0;
(self.clamp_frac * self.w.min(self.h) as f32).max(search_bound)
```

The lower bound `search_bound` guarantees the artifact-suppression clamp never
clips a vector that the coarse-to-fine search itself can legitimately produce.
For default 1080p-class inputs (`min(w,h) ≈ 900`), `clamp_frac * 900 ≈ 47.7 px`.

---

## 5. Lifecycle and Settings

### 5.1 `new(device, queue, src_w, src_h, quality, artifact_sup)`

1. Rejects zero dimensions.
2. Reads quality params, computes `refine_div`, `sup`, `clamp_frac`, `k_occ`.
3. Computes `(gw, gh) = grid_dims(w, h, grid_step)`,
   `(rw, rh) = level_dims(w, h, refine_div)`.
4. Compiles the six PSOs by calling `compile_kernel` for each shader/kernel name
   and `newComputePipelineStateWithFunction_error`.
5. Creates `sam_point` and `sam_linear` (both clamp-to-edge).
6. Builds `a` and `b` `YChain`s, both `FlowField`s, and `out`.
7. Starts with `has_prev = has_cur = has_output = false`, `pyramid_stale = false`.

### 5.2 `apply_settings(quality, artifact_sup)`

- Updates `coarse_r`, `refine_r`, `clamp_frac`, `k_occ`.
- Computes new `refine_div`, `(gw, gh)`, `(rw, rh)`.
- If `grid_step`, coarse dims, or refine dims changed:
  - allocates two new `FlowField`s;
  - on success installs them, updates dims/`grid_step`/`refine_div`, and calls
    `reset_history()` (old A/B frames may have incompatible pyramids/flow);
  - on allocation failure logs
    `CLASSIC: failed to reallocate WxH / WxH flow buffers; keeping the previous grid.`
    and keeps the previous grid.
- If only scalar parameters changed, updates them without reallocating.

### 5.3 `resize(src_w, src_h)`

- Rejects zero dimensions; returns `Ok(())` when dimensions are unchanged.
- Recomputes `(gw, gh)` and `(rw, rh)` for the new size with the current
  `grid_step` / `refine_div`.
- Allocates new `a`, `b` `YChain`s, two `FlowField`s and `out`.
- Installs them, updates `w/h/gw/gh/rw/rh`, calls `reset_history()`.
- Reuses compiled PSOs and samplers.

### 5.4 `reset_history()` / accessors

- `reset_history()` clears `has_prev`, `has_cur`, `has_output`.
- `ready()` = `has_prev && has_cur`.
- `previous_frame()` → `Some(&a.rgba)` only when ready.
- `current_frame()` → `Some(&b.rgba)` when `has_cur`.
- `last_output()` → `Some(&out)` when `has_output`.
- `width()` / `height()` return the capture dimensions.
- Crate-visible `prev_tex()`, `cur_tex()`, `out_tex()` are unconditional
  references used by `FrameGen`; `mark_output()` sets `has_output = true` when
  another engine produced the presented synthetic frame.

---

## 6. Real-Frame Ingestion

### 6.1 `copy_real_frame(src_rgba)` (VT / NEURAL paths)

Used when `FrameGen` needs the ping-pong RGBA history but not CLASSIC's optical
flow:

1. `has_output = false`.
2. If `has_cur`, swaps `a` and `b` chains and sets `has_prev = true`.
3. Blits `src_rgba` into `b.rgba` via `blit_frame` on a fresh command buffer,
   commits.
4. Sets `has_cur = true`, `pyramid_stale = true`.

The luma pyramids of the newly swapped-in `a` chain are stale; they are rebuilt
the next time `on_new_real_frame` runs.

### 6.2 `on_new_real_frame(src_rgba)` (CLASSIC path)

1. `has_output = false`; swap `a`/`b` if `has_cur` (sets `has_prev = true`).
2. Create one command buffer.
3. Blit `src_rgba` → `b.rgba` (`MTLBlitCommandEncoder`, full texture, origin 0).
4. Open one compute encoder (`computeCommandEncoder`) and encode all passes:
   - `encode_y_chain(b)` — `rgba_to_y` then three `downsample2x` dispatches
     (half → quart → eighth → sixteenth).
   - `rebuild_prev = std::mem::take(&mut self.pyramid_stale)`; if true and
     `has_prev`, `encode_y_chain(a)` to refresh the previous frame's luma
     pyramid after one or more `copy_real_frame` calls.
   - If `has_prev`, encode bidirectional flow:
     - **Coarse A→B**: `texPrev* = b`, `texCur* = a`,
       `dst = flow_ab.coarse`.
     - **Coarse B→A**: `texPrev* = a`, `texCur* = b`,
       `dst = flow_ba.coarse`.
     - **Refine A→B**: `texPrev = b.refine_level`, `texCur = a.refine_level`,
       `texCoarse = flow_ab.coarse`, `dst = flow_ab.temp`.
     - **Refine B→A**: `texPrev = a.refine_level`, `texCur = b.refine_level`,
       `texCoarse = flow_ba.coarse`, `dst = flow_ba.temp`.
     - **Smooth A→B**: luma guide `a.refine_level`, flow input
       `flow_ab.temp`, output `flow_ab.refined`.
     - **Smooth B→A**: luma guide `b.refine_level`, flow input
       `flow_ba.temp`, output `flow_ba.refined`.
5. End encoder, commit command buffer, `has_cur = true`.

Note the exact argument order for the coarse pass: because `flow_coarse`
resolves `d` such that `texPrev(center + d) ≈ texCur(center)`, the `texPrev`
arguments are the **target** frame and `texCur` is the **source** frame. Thus
`flow_ab` points from A into B and `flow_ba` points from B into A.

### 6.3 Command encoding helper `dispatch_2d`

Every CLASSIC dispatch:

- sets the PSO;
- binds each supplied texture at index `i` (`setTexture_atIndex`);
- binds each supplied sampler at index `i` (`setSamplerState_atIndex`);
- binds `FgCb` as 48 bytes at buffer index 0;
- dispatches 2D threadgroups with a fixed **8×8** threadgroup size and
  `grid = (ceil(width/8), ceil(height/8), 1)`.

Each kernel bounds-checks `dt` against `cb.dstSize` because the last partial
threadgroup extends past the image.

---

## 7. Synthesis — `generate(t)`

- If `!ready()`, returns `&b.rgba` (no pass encoded).
- Clamps `t` to `[0.0, 1.04]` in `FgCb::t_param`.
- Creates a command buffer + compute encoder and dispatches `warp_blend`:
  - texture 0 = `a.rgba` (frame A)
  - texture 1 = `b.rgba` (frame B)
  - texture 2 = `flow_ab.refined`
  - texture 3 = `flow_ba.refined`
  - texture 4 = `out`
  - sampler 0 = `sam_point` (nearest)
  - sampler 1 = `sam_linear`
  - grid = full capture dimensions `w × h`
- `FgCb` provides `src_size = dst_size = [w, h]`, `t_param`, `tau`, `k_occ`,
  `flow_clamp`, `grid_step`.
- Ends encoder, commits, sets `has_output = true`, returns `&out`.
- No `waitUntilCompleted()`; `Presenter` later submits to the same queue.

---

## 8. Shader Passes in Detail

### 8.1 `rgba_to_y` (`classic/rgba_to_y.metal`)

- Dispatch grid = half resolution `(ceil(w/2), ceil(h/2))`; kernel checks
  `dt < cb.dstSize`.
- Output texel `(dt.x, dt.y)` covers the 2×2 full-resolution block starting at
  `p = dt.xy * 2`.
- Computes Rec.709 luma `dot(rgb, float3(0.2126, 0.7152, 0.0722))` for each of
  the four pixels, clamps coordinates to `srcSize - 1`, averages by 0.25, and
  writes `float4(y,0,0,0)` to `dstY`.
- This is the only BGRA→luma conversion; all later passes work on `.r` of
  `R8Unorm` luma textures.

### 8.2 `downsample2x` (`classic/downsample2x.metal`)

- Each output texel averages the 2×2 `.r` block at `p = dt.xy * 2` with edge
  clamping to `srcSize - 1`.
- Used three times per `YChain` (half→quart→eighth→sixteenth).

### 8.3 `flow_coarse` (`classic/flow_coarse.metal`)

Inputs: `texPrev16`, `texCur16`, `texPrev8`, `texCur8`, `dstF` (`RGBA16Float`).

**Stage A — 1/16-level wide-range initialisation**

- `hi16 = texCur16 size - 1`.
- `center16 = clamp(dt.xy / 2, 0, hi16)` (the 1/8 grid maps into the 1/16
  level).
- Builds the current patch and Census signature at `center16`.
- Exhaustive search over integer offsets
  `dx, dy ∈ [-r16, r16]` where `r16 = max((search_r + 1) / 2, 1)`.
- Cost = patch cost + `0.007f * (|dx| + |dy|)` mild displacement prior so
  near-tied matches prefer the shorter vector. Ties (`|cost - best| <= 1e-6`)
  prefer smaller squared magnitude.
- Produces a 1/16-level displacement `bestD16`.

**Stage B — 1/8-level exhaustive search**

- `center = clamp(dt.xy * max(grid_step / 8, 1), 0, hi)` (with default
  `grid_step = 8`, `center = dt.xy`).
- Builds current patch/Census at `center`.
- Seeds the search with `pred = round(bestD16 * 0.5)` converted from 1/16 to
  1/8 pixels.
- Searches exhaustively over `dx, dy ∈ [-R, R]`, `R = max(search_r, 1)`, with
  cost = patch cost + `0.0035f * (|dx| + |dy|)`. Tracks `bestScore`,
  `secondScore`, `bestRaw`, `bestD`; ties prefer smaller magnitude.
- Confidence:
  ```text
  uniqueness      = saturate((secondScore - bestScore) * 40.0)
  textureConf     = saturate(FgPatchContrast(curPatch) * 32.0)
  matchConfidence = saturate(1.0 - bestRaw / 0.55)
  confidence      = uniqueness * textureConf * matchConfidence
  ```
- Writes `float4(bestD * 8.0, confidence, bestRaw)` — `.xy` full-resolution
  pixel displacement, `.z` confidence, `.w` raw cost.

### 8.4 `flow_refine` (`classic/flow_refine.metal`)

Inputs: `texPrev`, `texCur` (refine-level luma), `texCoarse` (bilinear sampler),
`dstF`.

1. `hi = texCur size - 1`; `center = clamp(dt.xy, 0, hi)`.
2. Bilinearly samples the coarse flow at `(dt.xy + 0.5) / dstSize`.
3. Computes `div = max(round(srcSize.x / texCur.width), 1)` — 2 for half-res,
   4 for quarter-res.
4. If `coarse.z < 0.015`, writes the upsampled coarse vector unchanged
   (`warp_blend` will use its temporal fallback).
5. Otherwise `priorD = round(coarse.xy / div)` converts full-res pixels to
   refine-level pixels.
6. Local exhaustive search over `priorD + (dx,dy)`,
   `dx,dy ∈ [-radius, radius]`, `radius = clamp(refine_r, 1, 2)` (so a 3×3 or
   5×5 neighbourhood), using `FgCandidateCost`; ties prefer smaller offset
   magnitude.
7. **Sub-pixel parabola along X**:
   - `s1 = cost at bestD + (-1,0)`, `s0 = best`, `s2 = cost at bestD + (1,0)`;
   - `denX = s1 - 2*s0 + s2`;
   - if `s0 <= s1 && s0 <= s2 && denX > 1e-6`:
     `subX = clamp(0.5 * (s1 - s2) / denX, -0.5, 0.5)`.
8. Same along Y using `t1`/`t2` and `denY`.
9. Confidence:
   ```text
   uniqueness  = saturate((second - best) * 40.0)
   textureConf = saturate(FgPatchContrast(curPatch) * 28.0)
   matchConf   = saturate(1.0 - best / 0.55)
   refinedConf = uniqueness * textureConf * matchConf
   confidence  = min(saturate(coarse.z), refinedConf)
   ```
10. Writes `float4((bestD + (subX, subY)) * div, confidence, best)`.

### 8.5 `flow_smooth` (`classic/flow_refine.metal`)

Cross-bilateral filter over the refined flow, dispatched separately because
Metal forbids reading and writing the same texture in one pass.

- Inputs: luma guide `texY` (frame the flow is defined on: A for `flow_ab`, B
  for `flow_ba`), `texFlow` (`*.temp`), `dstF` (`*.refined`).
- For each texel `c`, starts with `sum = center.xy * 2`, `wsum = 2`.
- Visits all 8 neighbours clamped to bounds:
  ```text
  lum     = exp(-abs(yc - yn) * 18.0)
  spatial = 0.5 for diagonals, 1.0 for orthogonal
  w       = lum * spatial * (0.25 + saturate(nf.z))
  sum    += nf.xy * w
  wsum   += w
  ```
- Writes `float4(sum / wsum, center.z, center.w)` — XY smoothed, confidence
  and cost copied from the centre.

### 8.6 `warp_blend` (`classic/warp_blend.metal`)

Inputs: `texA`, `texB` (full-res BGRA), `flowAb`, `flowBa` (refined dense
`RGBA16Float`), output `dst`; samplers: `samPoint` (index 0, unused for actual
sampling) and `samLinear` (index 1).

1. **Setup**: `uv = (pixel + 0.5) / srcSize`; `t = clamp(tParam, 0, 1.04)`.
2. Bilinearly sample `flowAb`/`flowBa` at `uv`; take `confAb = saturate(ab.z)`,
   `confBa`, `flowConfidence = max(confAb, confBa)`.
3. **Low-confidence fallback**: if `flowConfidence < 0.12`, output
   `TemporalFallback` = `mix(texA.read(pixel), texB.read(pixel), saturate(t))`.
4. Clamp `vAb` and `vBa` per axis to `±flowClamp`.
5. **Static HUD / crosshair protection**: read center pixels `prevCenter`,
   `curCenter`; `staticDiff = length(cur - prev)`, `flowMag = max(|vAb|,|vBa|)`.
   If `staticDiff < 0.012 && flowMag > 2.5`, scale both vectors by
   `keep = saturate(staticDiff / 0.012)` so static overlays over moving
   backgrounds stay sharp.
6. **Forward/backward cycle consistency**:
   - `bEnd = uv + vAb / srcSize`; `aEnd = uv + vBa / srcSize`.
   - Sample `flowBa` at `bEnd` and `flowAb` at `aEnd`.
   - `errA = length(vAb + baAtB.xy)` (large → A endpoint is occluded).
   - `errB = length(vBa + abAtA.xy)` (large → B endpoint is occluded).

   Note that the implementation's warped sample positions are
   `uvA = uv - (t * vAb) / size` and `uvB = uv - ((1 - t) * vBa) / size`;
   the cycle check uses the displaced endpoints `uv + vAb/size` and
   `uv + vBa/size`.

7. **Extrapolation path (`t > 1.0`)** — CLASSIC is the only backend that uses
   the pacer's limited prediction:
   ```text
   horizon          = saturate((t - 1.0) / 0.04)          // (t-1)/0.04
   predictionWeight = smoothstep(0.35, 0.80,
                                 flowConfidence * (1 - 0.45 * horizon))
   currentHere      = texB.read(pixel)
   if predictionWeight <= 0.001 -> output currentHere
   uvExtrap         = uv + ((1 - t) * vAb) / size         // (t-1) behind B
   cExtrap          = sample(texB, uvExtrap)
   output           = max(mix(currentHere, cExtrap, predictionWeight), 0)
   ```
   It returns immediately with alpha 1. The extrapolation horizon is 4% of a
   frame; beyond that the bootstrap weight saturates toward zero.

8. **Normal `0 <= t <= 1` path**:
   - Warped samples: `cA = sample(texA, uvA)`, `cB = sample(texB, uvB)`.
   - Photometric residual `photoDiff = |luma(cA) - luma(cB)|`;
     `photoScale = max(tau * 2, 0.045)`;
     `photoConfidence = exp(-photoDiff / photoScale)`.
   - Occlusion resolution:
     ```text
     occScale     = mix(0.85, 1.35, saturate((kOcc - 8) / 12))
     consLo       = 0.75 * occScale
     consHi       = 2.50 * occScale
     badA         = smoothstep(consLo, consHi, errA)
     badB         = smoothstep(consLo, consHi, errB)
     occludedA    = badA * (1 - badB)
     occludedB    = badB * (1 - badA)
     occlusion    = max(occludedA, occludedB)
     ```
   - Trust gate:
     `trust = max(1 - badA, 1 - badB) * flowConfidence`.
     If `trust < 0.20` → temporal fallback.
     If `!occlusion && flowConfidence * photoConfidence < 0.15` → temporal
     fallback.
   - Base weights `wA = 1 - t`, `wB = t`, then:
     - if A occluded: `wA → 0`, `wB → 1` (trust B);
     - if B occluded: `wA → 1`, `wB → 0` (trust A).
   - **Photometric disagreement**: if `photoDiff > 2 * photoScale` and
     `occlusion < 0.05`, `lean = smoothstep(2*photoScale, 5*photoScale,
     photoDiff)`; blend weights toward the temporally closer real frame
     (`nearA = 1` if `t < 0.5` else `0`) to avoid ghosting.
   - Normalize `wA`, `wB` by `max(wA + wB, 1e-4)`;
     `warped = cA * wA + cB * wB`.
   - **Edge-aware unwarped blend**:
     `colorDiff = length(cA - cB)`;
     `fallback = prevCenter if t < 0.5 else curCenter`;
     `edgeBlend = smoothstep(0.14, 0.30, colorDiff) * (1 - occlusion)`;
     output `max(mix(warped, fallback, edgeBlend), 0)` with alpha 1.

The static-HUD attenuation, single-sided occlusion collapse, photometric
disagreement lean, and edge-aware fallback together avoid the classic
"double-image ghost" failure mode on disocclusions and static overlays.

---

## 9. Threading, Ordering, and Memory

| Resource | Size / format | Notes |
|---|---|---|
| `YChain {rgba}` ×2 | `w×h BGRA8Unorm` | full-resolution ping-pong frames |
| `YChain {half,quart,eighth,sixteenth}` ×2 | `w/2..w/16 R8Unorm` | luma pyramid |
| `FlowField.coarse` ×2 | `gw×gh RGBA16Float` | default `ceil(w/8) × ceil(h/8)` |
| `FlowField.temp/refined` ×2 | `rw×rh RGBA16Float` | `w/2×h/2` or `w/4×h/4` |
| `out` | `w×h BGRA8Unorm` | single output reused each `generate` |
| PSOs ×6, samplers ×2 | — | compiled once, reused across resize |

- All command buffers go to the shared `MTLCommandQueue`.
- No command buffer waits; `Presenter` sampling `out` is ordered after
  `generate` because it submits later on the same queue.
- The CPU does not mutate `out` or flow textures between `commit` and the next
  frame's encoding; the next `on_new_real_frame` / `generate` encodes new work
  on the same queue, so GPU order is strictly FIFO.
- If the app is resized, `resize` replaces textures only while the main thread
  owns encoding; old textures are released after their command buffers have
  been submitted (Metal retains resources referenced by in-flight command
  buffers).

---

## 10. Tests in `classic.rs`

Two GPU integration tests read back flow and output textures by swapping in
shared-storage resources (`enable_readback`):

1. **`test_bidirectional_flow_direction`** — 320×180, synthetic smooth
   translated texture with known shift `(+8, +2)` px between A and B. Verifies
   >500 confident flow pixels and median vector error `< 0.75 px` for both
   `A→B` and `B→A` (including the expected sign inversion for `B→A`).
2. **`test_bidirectional_occlusion_handling`** — 320×180, foreground textured
   square moves 40 px right over a blue static background. At `t = 0.5`, checks
   four regions (`bg_A_occ`, `fg_left`, `fg_right`, `bg_B_occ`) and requires at
   least 80% of pixels match expected foreground/background visibility,
   validating the occlusion collapse and disocclusion fill.

---

## 11. Edge Cases & Known Limitations

- **`R8Unorm` luma precision**: luma is stored in 8-bit normalized `R8Unorm`;
  the capture `BGRA8Unorm` source is also 8-bit. This keeps bandwidth low but
  quantizes luma gradients and flow costs.
- **Fixed `grid_step = 8`**: `flow_coarse` expects `grid_step/8` scaling and the
  default quality presets all use 8; other values technically supported by
  `grid_dims`/`center` math, but the coarse grid and search radii are tuned for
  8.
- **Refine radius clamp**: `flow_refine` clamps `refine_r` to `[1,2]`, so the
  `Balanced` (3) and `Quality` (4) presets do not actually search a wider
  local radius than 2; their main cost difference is the half-vs-quarter luma
  level and `coarse_r` (8 vs 10).
- **No reflection padding**: pyramid and patch reads clamp to edge (`min` or
  `clamp`), which can bias flow at image borders.
- **`t > 1` prediction**: only `warp_blend`'s extrapolation branch handles it,
  and only for `t <= 1.04` (the pacer's `clamp_max` is at most 1.06 but
  `generate` clamps to 1.04 in `FgCb`).
- **Temporal fallback reads both A and B in pixel space**: for large
  disocclusions where flow is low-confidence, the output is a plain cross-fade
  (ghosting is possible by design).
- **Single command buffer per real frame**: all pyramid and flow passes for a
  pair execute in one encoder with no explicit barriers; Metal automatically
  orders sequential dispatches within a compute encoder, but overlapping
  resource hazards are prevented by separate textures between passes (e.g.
  `temp` vs `refined` for `flow_smooth`).
- **`out` reuse**: `generate` writes a single `out` texture; the presenter
  samples it in the same queue before the next `generate` can overwrite it, so
  no double buffering is needed for the single present-per-tick model.
- **`pyramid_stale` only tracks A/B RGBA copies from `copy_real_frame`**:
  switching from VT/NEURAL to CLASSIC causes the next `on_new_real_frame` to
  rebuild the previous chain; the new frame's chain is always built.
