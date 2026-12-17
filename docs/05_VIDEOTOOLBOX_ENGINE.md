# 05 — Apple VideoToolbox Low-Latency Frame Interpolation (`VT`)

The `VT` engine (`VtFrameGen`) uses Apple's `VTFrameProcessor` low-latency
frame-interpolation pipeline (macOS 15+ / `VTLowLatencyFrameInterpolationConfiguration`).
That API only accepts IOSurface-backed **420v (NV12 video-range)** pixel
buffers, while ScreenCaptureKit delivers **BGRA8Unorm** Metal textures. The
module bridges the two with zero-copy `CVMetalTextureCache` plane bindings and
two small Metal compute kernels, keeping all color conversion on the GPU.

Source files:

- `src/framegen/videotoolbox.rs`
- `src/shaders/vt/bgra_to_nv12.metal`
- `src/shaders/vt/nv12_to_bgra.metal`

---

## 1. Pipeline Overview

```text
capture MTLTexture (BGRA8Unorm, IOSurface-backed)
        │
        │  Metal compute  bgra_to_nv12   (BT.709 limited range)
        ▼
pooled CVPixelBuffer (420v / NV12, IOSurface-backed)
   plane 0: R8Unorm  (Y,   w × h)
   plane 1: RG8Unorm (CbCr, (w/2) × (h/2))
   mapped zero-copy via CVMetalTextureCache
        │
        │  VtInput { pb, ts }
        ▼
   prev ─┐
         ├──► VTFrameProcessor::processWithParameters:error:
   cur  ─┘      VTLowLatencyFrameInterpolationParameters
                (sourceFrame = cur, previousFrame = prev,
                 interpolationPhase = [phase], destinationFrames = [out_pb])
        │
        ▼
destination CVPixelBuffer (420v, pooled)
   plane 0/1 mapped zero-copy via CVMetalTextureCache
        │
        │  Metal compute  nv12_to_bgra   (BT.709 limited → full RGB)
        ▼
out_tex (BGRA8Unorm, shared storage, owned by VtFrameGen)
        │
        ▼
Presenter::present
```

---

## 2. Constants

```rust
/// Low-latency config exposes 2^3 - 1 = 7 uniformly spaced phases on a 1/8 grid
/// (1/8 .. 7/8). Covers x2 (0.5), x4 (0.25, 0.5, 0.75) exactly and approximates
/// x3 (1/3, 2/3).
const INTERPOLATED_FRAMES: isize = 3;
const PHASE_GRID: f32 = 8.0;
const THREADGROUP: usize = 16;
```

`numberOfInterpolatedFrames = 3` configures the low-latency processor's
supported phase grid to `1/8, 2/8, ..., 7/8`.

---

## 3. Struct Layout

```rust
type PlaneTexture = (Retained<ProtocolObject<dyn MTLTexture>>, Retained<CVMetalTexture>);
type ConversionCmd = (Retained<ProtocolObject<dyn MTLCommandBuffer>>, Vec<Retained<CVMetalTexture>>);

struct VtInput {
    pb: Retained<CVPixelBuffer>,
    ts: CMTime,
}

pub struct VtFrameGen {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    w: u32,
    h: u32,

    processor: Retained<VTFrameProcessor>,
    _config: Retained<VTLowLatencyFrameInterpolationConfiguration>,
    source_pool: Retained<CVPixelBufferPool>,
    texture_cache: Retained<CVMetalTextureCache>,

    pso_to_nv12: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pso_to_bgra: Retained<ProtocolObject<dyn MTLComputePipelineState>>,

    prev: Option<VtInput>,
    cur: Option<VtInput>,
    frame_index: i64,

    out_pb: Retained<CVPixelBuffer>,
    out_tex: Retained<ProtocolObject<dyn MTLTexture>>,
    has_output: bool,

    pending_in_cmd: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    pending_in_images: Vec<Retained<CVMetalTexture>>,
    pending_out_cmd: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    pending_out_images: Vec<Retained<CVMetalTexture>>,

    error_logged: bool,
}
```

- `_config` must outlive the session; the processor retains its configuration
  internally but keeping the strong reference guarantees lifetime safety.
- `out_pb` is a single destination pixel buffer reused every `generate()`;
  therefore the previous output conversion must complete before overwriting it
  (`wait_pending_output()`).
- `out_tex` is a persistent, shared-storage `BGRA8Unorm` texture
  (`ShaderRead | ShaderWrite`) that the presenter samples on the same queue.
- `pending_*_images` keep the `CVMetalTexture` wrapper objects alive until a
  later wait observes command-buffer completion; because command buffers on a
  single `MTLCommandQueue` execute in commit order, waiting for the newest one
  covers older pending wrappers too.
- `error_logged` throttles error printing to once until a successful generate
  resets it.

---

## 4. Support Probe & Session Construction

### `is_supported()`

```rust
pub fn is_supported() -> bool {
    unsafe { VTLowLatencyFrameInterpolationConfiguration::isSupported() }
}
```

Runtime probe for the macOS version / hardware; logged once by
`framegen::log_vt_support()`.

### `VtFrameGen::new(device, queue, w, h)`

1. `is_supported()` must be true, else
   `Err("VTLowLatencyFrameInterpolationConfiguration is unsupported")`.
2. Dimensions must be non-zero **and even**:
   `Err("VT engine requires non-zero even dimensions, got WxH")`.
   (NV12 chroma planes are half-resolution.)
3. Create configuration:
   ```rust
   VTLowLatencyFrameInterpolationConfiguration::initWithFrameWidth_frameHeight_numberOfInterpolatedFrames(
       alloc, w as isize, h as isize, INTERPOLATED_FRAMES = 3)
   ```
4. Read `config.sourcePixelBufferAttributes()` and
   `config.destinationPixelBufferAttributes()`, cast the `NSDictionary` to
   `CFDictionary`, and create two `CVPixelBufferPool`s with
   `CVPixelBufferPoolCreate(NULL, NULL, attrs, &pool)`.
5. `processor = VTFrameProcessor::new()` and
   `processor.startSessionWithConfiguration_error(&config)` (errors are mapped
   into a String).
6. `CVMetalTextureCacheCreate(NULL, NULL, device, NULL, &cache)`.
7. Compile and create PSOs for `bgra_to_nv12` and `nv12_to_bgra`.
8. Allocate one destination `CVPixelBuffer` from the destination pool and
   create `out_tex` (BGRA8Unorm, `w×h`, `ShaderRead | ShaderWrite`, shared
   storage).
9. Initialize `prev = None`, `cur = None`, `frame_index = 0`,
   `has_output = false`.

---

## 5. Lifecycle Methods

| Method | Behaviour |
|---|---|
| `width()` / `height()` | Source frame dimensions. |
| `ready()` | `prev.is_some() && cur.is_some()`. |
| `last_output()` | `Some(&out_tex)` when `has_output`. |
| `reset_history()` | Waits pending input then pending output conversions; clears `prev`/`cur`, resets `frame_index = 0`, `has_output = false`. |
| `resize(w, h)` | Rebuilds the whole engine with `Self::new(self.device.clone(), self.queue.clone(), w, h)?` (session/frame size is fixed at `startSession`), then `*self = rebuilt`. Drops history and old session. |
| `Drop` | Waits pending input/output conversions, then calls `processor.endSession()`. |

---

## 6. Per-Frame Flow

### 6.1 `on_new_real_frame(src_rgba) -> Result<(), String>`

```text
1. wait_pending_output()?      // previous generated output conversion must be
                               // done reading out_pb before next generate writes it
2. new_pb = new_pool_buffer(&source_pool)
3. (cmd, images) = encode_bgra_to_nv12(src_rgba, &new_pb)
      - create Y plane texture (R8Unorm, w, h, plane 0)
      - create UV plane texture (RG8Unorm, w/2, h/2, plane 1)
      - compute encoder: bind src at 0, y at 1, uv at 2; dispatch 16x16
      - commit cmd
4. prev = cur.take()
5. frame_index += 1
6. cur = Some(VtInput { pb: new_pb, ts: make_time(frame_index * 1000, 60000) })
7. pending_in_images.extend(images)
8. pending_in_cmd = Some(cmd)
```

- Timestamps are synthetic: `value = frame_index * 1000`, `timescale = 60000`
  (i.e. 1/60 s steps, `CMTimeFlags::Valid`).
- The BGRA→NV12 conversion is queued on the shared queue; `generate()` waits
  for it before calling into VideoToolbox (because VideoToolbox reads the pixel
  buffer on the CPU/Media Engine and has no Metal queue ordering).

### 6.2 `generate(t: f32) -> Option<&MTLTexture>`

1. `if !ready() { return None }`.
2. `wait_pending_input()` — ensures the previous `on_new_real_frame` conversion
   finished writing `prev.pb`/`cur.pb`.
3. `wait_pending_output()` — ensures the previous generated `out_pb` has been
   converted to `out_tex` before VT writes the new result into `out_pb`.
4. Snap `t` to the 1/8 phase grid strictly inside `(0, 1)`:
   ```rust
   let k = (t.clamp(0.0, 1.0) * PHASE_GRID).round().clamp(1.0, PHASE_GRID - 1.0);
   let phase = k / PHASE_GRID;      // 1/8 .. 7/8
   ```
5. Interpolated presentation timestamp:
   ```rust
   out_ts_value = prev.ts.value
       + ((cur.ts.value - prev.ts.value) as f64 * phase as f64).round() as i64;
   out_ts = make_time(out_ts_value, prev.ts.timescale);
   ```
6. Wrap buffers into `VTFrameProcessorFrame`:
   - `prev_frame` from `prev.pb` + `prev.ts`
   - `cur_frame` from `cur.pb` + `cur.ts`
   - `dst_frame` from `self.out_pb` + `out_ts`
7. Build parameters:
   ```rust
   NSNumber *phase_num = [NSNumber numberWithFloat:phase];
   NSArray *phases      = @[phase_num];
   NSArray *destinations = @[dst_frame];
   VTLowLatencyFrameInterpolationParameters::initWithSourceFrame_previousFrame_interpolationPhase_destinationFrames(
       alloc,
       &cur_frame,      // source frame   = current real frame (B)
       &prev_frame,     // previous frame = previous real frame (A)
       &phases,
       &destinations,
   )
   ```
8. `processor.processWithParameters_error(params)`. On error log once and
   return `None`.
9. `encode_nv12_to_bgra()`: map `out_pb` plane 0 (`R8Unorm`) and plane 1
   (`RG8Unorm`) zero-copy through the texture cache, dispatch `nv12_to_bgra`
   into `out_tex`, commit.
10. On success: extend `pending_out_images`, set `pending_out_cmd`, set
    `has_output = true`, `error_logged = false`, return `Some(&self.out_tex)`.
    On conversion error log once and return `None`.

### 6.3 Error logging

`log_error_once(&mut self, msg)` prints `[VT] <msg>` to stderr only the first
time (`error_logged` false), then sets `error_logged = true`. A successful
generate resets it so subsequent distinct failures can surface again.

---

## 7. Zero-Copy Pixel Buffer ↔ Metal Plane Mapping

### Pools

- Source pool attributes come from
  `VTLowLatencyFrameInterpolationConfiguration::sourcePixelBufferAttributes()`.
- Destination pool attributes come from `destinationPixelBufferAttributes()`.
- `new_pool_buffer(pool)` calls `CVPixelBufferPoolCreatePixelBuffer(NULL, pool, &out)`.

### `create_plane_texture(cache, pb, format, width, height, plane)`

1. Builds a one-entry CFDictionary attribute set:
   - key `kCVMetalTextureUsage`
   - value `CFNumber` (`kCFNumberSInt64Type`) = `MTLTextureUsage::ShaderRead.0 as i64`
   Explicitly requesting `ShaderRead` ensures `access::sample` / `access::read`
   in the conversion kernels is valid under Metal API validation (rather than
   relying on the implicit default).
2. `CVMetalTextureCacheCreateTextureFromImage(NULL, cache, pb, &attributes, format, width, height, plane, &image)`.
3. `CVMetalTextureGetTexture(&image)` → `MTLTexture`.
4. Verifies `texture.usage().contains(ShaderRead)`; otherwise returns an error
   `"CVMetalTexture plane N is missing MTLTextureUsage::ShaderRead"`.
5. Returns `(texture, image)` — the `CVMetalTexture` wrapper is retained until
   the command buffer using it has completed (`pending_*_images`).

Plane geometries:

| Plane | Pixel format | Dimensions |
|---|---|---|
| 0 (Y) | `MTLPixelFormat::R8Unorm` | `w × h` |
| 1 (CbCr) | `MTLPixelFormat::RG8Unorm` | `(w/2) × (h/2)` |

---

## 8. Conversion Shaders

Both shaders `#include "types.metal"` (the include line is stripped and
`types.metal` prepended by `compile_kernel`, even though VT shaders don't use
`FgCb`), and use grid-based dispatch with `16×16` threadgroups
(`ceil(w/16) × ceil(h/16)`).

### 8.1 `bgra_to_nv12` (`src/shaders/vt/bgra_to_nv12.metal`)

BT.709 limited (video) range RGB → YCbCr:

```metal
static inline float3 VtRgbToYcbcrVideo(float3 rgb) {
    const float y  = dot(rgb, float3(0.2126f, 0.7152f, 0.0722f));
    const float cb = (rgb.b - y) / 1.8556f;
    const float cr = (rgb.r - y) / 1.5748f;
    const float yv  = 16.0f/255.0f  + y  * (219.0f/255.0f);   // 16..235
    const float cbv = 128.0f/255.0f + cb * (224.0f/255.0f);   // 16..240
    const float crv = 128.0f/255.0f + cr * (224.0f/255.0f);
    return float3(yv, cbv, crv);
}
```

Kernel signature:

```metal
kernel void bgra_to_nv12(
    texture2d<float, access::read>  src   [[texture(0)]],
    texture2d<float, access::write> dstY  [[texture(1)]],
    texture2d<float, access::write> dstUV [[texture(2)]],
    uint2 gid [[thread_position_in_grid]])
```

- Bounds-checks `gid` against `src.get_width()/get_height()`.
- Converts the current texel to YCbCr and writes `Y` to `dstY[gid]`.
- For **even `(gid.x & 1) == 0 && (gid.y & 1) == 0`** only: converts the 2×2
  block `(gid, gid+(1,0), gid+(0,1), gid+(1,1))` (edge-clamped to `w-1`, `h-1`),
  averages the four chroma pairs, and writes to
  `dstUV[(gid.x/2, gid.y/2)]`. This produces co-sited 4:2:0 chroma without a
  separate downsample pass.
- Writes alpha `1.0` in the unused channels (`float4(y, 0, 0, 1)` /
  `float4(cb, cr, 0, 1)`).

### 8.2 `nv12_to_bgra` (`src/shaders/vt/nv12_to_bgra.metal`)

Inverse BT.709 limited range expansion:

```metal
static inline float3 VtYcbcrToRgbVideo(float y, float2 uv) {
    const float yn = (y - 16.0f/255.0f) * (255.0f/219.0f);
    const float cb = (uv.x - 128.0f/255.0f) * (255.0f/224.0f);
    const float cr = (uv.y - 128.0f/255.0f) * (255.0f/224.0f);
    const float r = yn + 1.5748f * cr;
    const float g = yn - 0.187324f * cb - 0.468124f * cr;
    const float b = yn + 1.8556f * cb;
    return clamp(float3(r, g, b), 0.0f, 1.0f);
}
```

Kernel signature:

```metal
kernel void nv12_to_bgra(
    texture2d<float, access::read>   srcY  [[texture(0)]],
    texture2d<float, access::sample> srcUV [[texture(1)]],
    texture2d<float, access::write>  dst   [[texture(2)]],
    uint2 gid [[thread_position_in_grid]])
```

- Reads luma directly at `gid` (`srcY.read(gid).r`).
- Samples chroma with a normalized, clamp-to-edge, **linear** sampler:
  ```metal
  constexpr sampler uv_sampler(coord::normalized, address::clamp_to_edge, filter::linear);
  float2 uv_coord = (float2(gid) + 0.5f) / float2(w, h);
  float2 uv = srcUV.sample(uv_sampler, uv_coord).rg;
  ```
  Because `srcUV` is `(w/2) × (h/2)`, normalized coordinates upscale
  bilinearly to full resolution — chroma is interpolated at the luma pixel
  center.
- Converts with `VtYcbcrToRgbVideo`, writes `float4(rgb, 1.0)` to `dst`.
- Note the destination `out_tex` is `BGRA8Unorm`, so writing `float4(rgb, 1)`
  assigns `r→R, g→G, b→B` in the shader's RGBA order; the Unorm format swizzle
  stores them in BGRA byte order for presentation. (The shaders operate on the
  sampled `.rgb` values as logical RGB in both directions.)

---

## 9. Command Synchronization Model

This engine deliberately uses `waitUntilCompleted()` on its Metal conversion
command buffers — an exception to the presenter's zero-stall rule — because
VideoToolbox is a synchronous, non-Metal consumer:

```rust
fn wait_command(cmd: &ProtocolObject<dyn MTLCommandBuffer>) -> Result<(), String> {
    cmd.waitUntilCompleted();
    let status = cmd.status();
    if status == MTLCommandBufferStatus::Completed { Ok(()) }
    else {
        Err(format!("VT conversion command buffer failed: status={:?} error={:?}",
                    status, cmd.error()))
    }
}
```

| Wait site | Why |
|---|---|
| `generate()` before VT processing | `wait_pending_input()` guarantees `bgra_to_nv12` finished writing the `CVPixelBuffer`s that VT reads next. |
| `generate()` before VT processing | `wait_pending_output()` guarantees the previous `nv12_to_bgra` finished reading `out_pb` before VT overwrites it. |
| `on_new_real_frame()` before allocating/converting new frame | `wait_pending_output()` again protects `out_pb` from being overwritten while the previous output conversion may still read it. |
| `reset_history()`, `Drop` | Flushes pending conversions before dropping/reusing buffers. |

- The output conversion (`nv12_to_bgra`) is committed and its command buffer is
  stored in `pending_out_cmd`; it is **not** waited immediately after
  `generate()`. The returned `out_tex` is consumed by `Presenter::present` on
  the same queue, so queue order guarantees the conversion finishes before the
  presenter samples it, provided the next VT overwrite waits via
  `wait_pending_output()` (it does, on the next `generate()` or real frame).
  This overlaps the final conversion with the presenter's command buffer while
  protecting reuse of `out_pb`.
- All conversion command buffers are submitted to the same shared
  `MTLCommandQueue` as `FrameGen` and `Presenter`.

---

## 10. Edge Cases & Known Limitations

- **macOS version:** unavailable when
  `VTLowLatencyFrameInterpolationConfiguration::isSupported()` returns false;
  `FrameGen` keeps `VT` selected and falls back internally to `CLASSIC` with
  badge `VT*`.
- **Odd dimensions:** rejected at construction and rebuild. Capture dimensions
  are always even due to `capture_dimensions()`, so this only affects direct
  callers.
- **Phase quantization:** only 7 phases `1/8..7/8`; x2 and x4 map exactly,
  x3 (`1/3`, `2/3`) maps to nearest `3/8` (`0.375`) and `5/8` (`0.625`).
  `t = 0` and `1` are clamped into `(0, 1)` — real endpoints never go through
  VT.
- **Single destination buffer:** `out_pb` is reused; the wait-before-overwrite
  scheme adds a small pipeline bubble but bounds memory.
- **CPU blocking on Media Engine:** `processWithParameters:error:` is a
  synchronous CPU call; the Metal conversion waits add latency on top. At
  `2200 px` wide the conversion kernels are full-resolution but cheap
  (pointwise / 2×2).
- **`resize` destroys history and session:** the configuration binds
  `frameWidth`/`frameHeight` at session start; the engine rebuilds from scratch
  and `FrameGen` resets all history.
- **Timestamp synthetic:** frame timestamps are a fixed 60 fps grid
  (`frame_index * 1000 / 60000`), independent of the actual capture timestamps;
  they only establish the relative A→B interpolation order for VT.
- **Color pipeline:** both kernels implement BT.709 limited (video) range,
  matching 420v (`kCVPixelFormatType_420v`). Capture is sRGB BGRA8Unorm; the
  round-trip BGRA→420v→BGRA preserves full-range RGB values within quantization
  limits of 8-bit video-range YCbCr.
- **Conversion failure path:** `VtFrameGen::generate` returns `None`; `FrameGen`
  logs once, sets `vt_failed = true`, and returns `classic.cur_tex()` for the
  current tick; subsequent ticks run CLASSIC and rebuild its history on the next
  real frame.
