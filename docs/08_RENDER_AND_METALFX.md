# 08 — Presentation, MetalFX & Lanczos-3 Renderer

The renderer owns the `CAMetalLayer` attached to the borderless overlay
`NSView`, selects an aspect-fitted viewport inside the drawable, upscales
capture-resolution textures to that viewport with `MTLFXSpatialScaler`
(primary) or a Lanczos-3 compute fallback, and composites the result with
optional split-screen comparison and transparent margins.

Source files:

- `src/render/presenter.rs` — `Presenter`, `CAMetalLayer` setup, viewport,
  upscale selection, final render pass
- `src/render/metalfx.rs` — `MetalFxScaler` wrapper, support check, scaler
  factory and encode
- `src/shaders/present/present.metal` — full-screen triangle + fragment shader
- `src/shaders/present/lanczos3.metal` — 6×6 Lanczos-3 compute kernel
- `src/shaders/mod.rs` — embedded shader sources, compilation helpers

---

## 1. Rendering Pipeline

```text
FrameGen output texture (tex)                 raw/orig texture (orig_tex)
   capture or generated BGRA8Unorm               same dimensions as capture
        │                                                  │
        ▼                                                  │
  present(tex, orig_tex, split_x, is_generated, use_lanczos ignored)
        │                                                  │
        ├─ sync_layer_frame()  ← NSView::bounds → CAMetalLayer frame/size
        ├─ layer.nextDrawable() → dst_tex (BGRA8Unorm drawable)
        ├─ compute aspect-fitted viewport (vp_x, vp_y, vp_w, vp_h)
        ├─ needs_upscale = tex.size != viewport.size
        ├─ use_metalfx = (needs_upscale || quality==Quality) &&
        │                ensure_metalfx_scaler(tex_w,tex_h,vp_w,vp_h)
        ├─ use_lanczos = needs_upscale && !use_metalfx
        │
        ├─ if use_metalfx:  MetalFxScaler.encode(cmd, tex, tex_w, tex_h)
        │                    → mfx.upscaled_tex (private BGRA8Unorm)
        ├─ elif use_lanczos: lanczos3_upscale(tex → lanczos_tex[vp_w×vp_h])
        │
        ├─ RenderPass (clear RGBA 0,0,0,0; viewport vp)
        │    present_vs full-screen triangle (identity NDC)
        │    present_fs samples present_tex (0) + orig_tex (1)
        │      left of splitX -> orig_tex
        │      right of splitX -> present_tex (upscaled/generated)
        │      white divider at splitX
        │
        ├─ cmd.presentDrawable(drawable)
        └─ cmd.commit()  (no waitUntilCompleted)
```

All GPU work (neural/classic generation, VT conversions, MetalFX, Lanczos and
present) is submitted to the same `MTLCommandQueue`. No command buffer is
waited on in `Presenter::present`; `nextDrawable()` provides display
backpressure.

---

## 2. `Presenter` State

```rust
pub struct Presenter {
    layer: Retained<CAMetalLayer>,
    ns_view: Retained<AnyObject>,     // retained hosting NSView
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    pso: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    lanczos_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    sam_linear: Retained<ProtocolObject<dyn MTLSamplerState>>,
    sam_point: Retained<ProtocolObject<dyn MTLSamplerState>>,
    lanczos_tex: Option<Retained<ProtocolObject<dyn MTLTexture>>>,
    metalfx: Option<MetalFxScaler>,
    metalfx_supported: Option<bool>,
    metalfx_failed: Option<(u32, u32, u32, u32, MTLPixelFormat)>,
    metalfx_active: bool,
    metalfx_logged: Option<(u32, u32, u32, u32)>,
    fg_quality: FgQuality,
    drawable_w: Cell<u32>,
    drawable_h: Cell<u32>,
    layer_frame_size: Cell<(f64, f64)>,
    fullscreen_scale: bool,
}
```

| Field | Purpose |
|---|---|
| `layer` | `CAMetalLayer` installed as the overlay `NSView`'s backing layer. |
| `ns_view` | Retained raw `NSView` pointer used by `sync_layer_frame()` to query `bounds` directly. |
| `pso` | Render pipeline for `present_vs` / `present_fs` with BGRA8Unorm color attachment. |
| `pso_lanczos` (`lanczos_pso`) | Compute pipeline for `lanczos3_upscale`. |
| `sam_linear` / `sam_point` | Linear and nearest samplers, both clamp-to-edge. |
| `lanczos_tex` | Reusable viewport-sized BGRA8Unorm intermediate for Lanczos fallback. |
| `metalfx` | Cached `MetalFxScaler` for the current `(in, out, format)` geometry. |
| `metalfx_supported` | Lazy cached `MTLFXSpatialScalerDescriptor::supportsDevice`. |
| `metalfx_failed` | Last geometry/format tuple MetalFX rejected; avoids per-frame retries/log spam. |
| `metalfx_active` | True when the **most recent** `present()` used MetalFX (read by HUD as `| MFX`). |
| `metalfx_logged` | Last `(in_w, in_h, out_w, out_h)` for which `[MFX] active` was logged. |
| `fg_quality` | Current quality preset; `Quality` runs MetalFX at 1:1 as a sharpening pass. |
| `drawable_w/h` | Tracked drawable pixel dimensions. |
| `layer_frame_size` | Last `NSView::bounds` size applied to the layer frame (change gate, 0.5 pt). |
| `fullscreen_scale` | When true, stretch the capture across 100% of the drawable with no margins. |

---

## 3. `CAMetalLayer` Configuration (`Presenter::new`)

```text
CAMetalLayer::new()
  device             = MTLDevice
  pixelFormat        = BGRA8Unorm
  framebufferOnly    = true
  opaque             = false
  colorspace         = CGColorSpaceCreateWithName(kCGColorSpaceSRGB)
  displaySyncEnabled = true
  maximumDrawableCount = 3
  contentsScale      = window.scale_factor()
  drawableSize       = (inner_size.width, inner_size.height)
  attached to overlay NSView:
    setWantsLayer(YES)
    setLayer(layer)
```

Important details:

- **Explicit sRGB color space:** the layer is assigned
  `kCGColorSpaceSRGB` via CoreGraphics FFI (`CGColorSpaceCreateWithName` +
  `setColorspace:` + `CGColorSpaceRelease`). Without it, macOS WindowServer
  composites the non-opaque overlay with a washed-out gamma relative to the
  sRGB capture and MetalFX Perceptual output. ScreenCaptureKit capture also
  explicitly requests `kCGColorSpaceSRGB`, so capture → upscaling → present
  remain in one sRGB pipeline.
- **`opaque = false`:** the render pass clears the drawable to transparent
  black (`alpha 0`) and the viewport only covers the aspect-fitted content.
  Margins must stay transparent; an opaque layer would composite them as black
  bars (visible on notched MacBooks or aspect mismatch).
- **`displaySyncEnabled = true` + `maximumDrawableCount = 3`:** presents are
  throttled to display VSync, with triple buffering so capture and generation
  do not stall behind one in-flight drawable.
- **`framebufferOnly = true`:** the drawable is only used as a render target.

Pipeline compilation in `new`:

- `compile_library(device, PRESENT_SHADER)` + create functions `present_vs`,
  `present_fs`; `MTLRenderPipelineDescriptor` with color attachment 0
  `BGRA8Unorm`.
- `compile_kernel(device, LANCZOS3_SHADER, LANCZOS3_KERNEL)` →
  `lanczos_pso`.
- Two samplers: linear + nearest, both clamp-to-edge. The Lanczos kernel uses
  the nearest sampler because it samples exact texel centers.
- Allocates initial `lanczos_tex` at the window's initial pixel size
  (`make_upscaled_texture`, BGRA8Unorm, `ShaderRead | ShaderWrite`).

`resize(width, height, scale_factor)`:

```rust
let w = width.max(1); let h = height.max(1);
if (w, h) != (drawable_w, drawable_h) || lanczos_tex.is_none() {
    lanczos_tex = make_upscaled_texture(device, w, h);
}
drawable_w = w; drawable_h = h;
layer.setContentsScale(scale_factor);
layer.setDrawableSize(w, h);
```

Called from `main` on initial capture, dynamic overlay resize, and
`WindowEvent::Resized` for the overlay window (using live
`window_backing_scale`).

`set_quality(quality)` stores the preset. `set_fullscreen_scale(bool)` updates
the fullscreen stretch flag. `metalfx_active()` exposes the last-frame status.

---

## 4. Layer Frame Synchronization (`sync_layer_frame`)

`winit`'s cached window geometry can lag after a native `NSWindow::setFrame:`
(fullscreen overlay snap), leaving an unpainted strip on the right/bottom
until the next layout pass. Before requesting a drawable on every `present()`:

1. Read `NSRect bounds = [ns_view bounds]` via `msg_send`.
2. Return if width/height are non-finite or `<= 0`.
3. Change gate: if `|width - last_w| < 0.5 && |height - last_h| < 0.5`, return
   without touching AppKit (prevents per-frame `setFrame:` and drawable
   reallocation).
4. Store `layer_frame_size = (width, height)`.
5. `layer.setFrame(bounds)`.
6. Compute physical size:
   ```text
   scale  = layer.contentsScale()
   phys_w = round(width * scale).max(1)
   phys_h = round(height * scale).max(1)
   ```
7. Update `drawable_w/h` and `layer.setDrawableSize(phys_w, phys_h)`.

Note: `contentsScale` is set by `Presenter::resize` (from main's live
`window_backing_scale`) and not re-read from the window in
`sync_layer_frame`. `sync_layer_frame` updates `drawableSize` whenever the view
bounds change, using the layer's current `contentsScale`.

---

## 5. Viewport, Aspect Fitting and Fullscreen Scaling

Inputs: presentation texture `tex` dimensions `(tex_w, tex_h)`, drawable
dimensions `(out_w, out_h)`.

```text
src_aspect = tex_w / tex_h
dst_aspect = out_w / out_h
aspect_diff = |src_aspect - dst_aspect| / dst_aspect
```

Viewport selection `(vp_w, vp_h, vp_x, vp_y)`:

| Condition | Viewport | Behaviour |
|---|---|---|
| `fullscreen_scale == true` | `(out_w, out_h, 0, 0)` | Always stretch to 100% of drawable; no side margins regardless of aspect mismatch (e.g. 1.681 captured window on 1.600 display gets no right-edge bar). |
| `aspect_diff <= 0.12` | `(out_w, out_h, 0, 0)` | Within 12% aspect difference, stretch to fill with zero margins. |
| `src_aspect > dst_aspect` | `w=out_w`, `h=round(out_w / src_aspect).clamp(1, out_h)`, centered | Letterboxed vertically. |
| else (`src_aspect <= dst_aspect`) | `h=out_h`, `w=round(out_h * src_aspect).clamp(1, out_w)`, centered | Pillarboxed horizontally. |

`vp_x = (out_w - vp_w) / 2`, `vp_y = (out_h - vp_h) / 2` for centered cases.

Everything outside the viewport is cleared to `RGBA = (0,0,0,0)` and stays
transparent because the layer is non-opaque. No aspect-fit math is done in the
vertex shader; the `MTLViewport` clips the full-screen triangle to the exact
viewport rectangle, and `PresentUniforms.scale/offset` remain identity
(`[1,1]`, `[0,0]`).

`needs_upscale = (tex_w != vp_w) || (tex_h != vp_h)`.

---

## 6. MetalFX Spatial Upscaler (`metalfx.rs`)

### 6.1 `MetalFxScaler`

```rust
pub(crate) struct MetalFxScaler {
    pub(crate) scaler: Retained<ProtocolObject<dyn MTLFXSpatialScaler>>,
    pub(crate) upscaled_tex: Retained<ProtocolObject<dyn MTLTexture>>,
    pub(crate) input_width: u32,
    pub(crate) input_height: u32,
    pub(crate) output_width: u32,
    pub(crate) output_height: u32,
    pub(crate) color_format: MTLPixelFormat,
}
```

- `upscaled_tex` is an intermediate output texture sampled by `present_fs`.
- `encode(cmd_buf, color_tex, input_content_width, input_content_height)`:
  - `scaler.setColorTexture(color_tex)`
  - `scaler.setOutputTexture(upscaled_tex)`
  - `scaler.setInputContentWidth(input_content_width)`
  - `scaler.setInputContentHeight(input_content_height)`
  - `scaler.encodeToCommandBuffer(cmd_buf)`

### 6.2 Support and Creation

```text
supports_metalfx(device)
  = MTLFXSpatialScalerDescriptor::supportsDevice(device)

METALFX_MAX_SCALE = 2.0
```

`create_metalfx_scaler(device, in_w, in_h, out_w, out_h, color_format)`:

1. Returns `None` if `supports_metalfx` is false.
2. Rejects magnification above 2× per axis:
   `out_w > in_w * 2.0 || out_h > in_h * 2.0` → `None`.
   (1:1 and even down-to-smaller outputs pass this check; the 1:1 case is used
   for the `Quality` sharpening pass.)
3. Builds `MTLFXSpatialScalerDescriptor`:
   - input/output width/height;
   - `colorTextureFormat = color_format`;
   - `outputTextureFormat = color_format`;
   - `colorProcessingMode = Perceptual` (sRGB perceptual processing, crispest
     for UI and high-contrast blocks).
4. `newSpatialScalerWithDevice(device)` → `Option`.
5. Allocates private output texture:
   ```text
   usage = scaler.outputTextureUsage()
         | ShaderRead | ShaderWrite | RenderTarget
   format = color_format (BGRA8Unorm in practice)
   size   = out_w × out_h, no mipmaps
   storageMode = Private
   ```
   Requesting `ShaderRead` is required so `present_fs` can sample it; the
   usage bits from the scaler must be preserved.

### 6.3 Presenter Cache Logic (`ensure_metalfx_scaler`)

```text
supported = cached supports_metalfx(device)       // evaluated once
if !supported -> false
if existing scaler geometry+format matches -> true
key = (in_w, in_h, out_w, out_h, color_format)
if metalfx_failed == Some(key) -> false           // don't retry same failure
scaler = create_metalfx_scaler(...)
if None:
    metalfx = None
    metalfx_failed = Some(key)
    return false
println!("[Presenter] MetalFX Spatial initialized ({}x{} -> {}x{})", ...)
metalfx = Some(scaler)
metalfx_failed = None
return true
```

- `metalfx_supported` verdict is cached for the lifetime of the process.
- The scaler is reused while `(in_w, in_h, out_w, out_h, color_format)` is
  unchanged; a geometry change rebuilds it.
- A failed geometry tuple is remembered in `metalfx_failed` to avoid repeated
  descriptor creation and logging; a successful build clears it.

### 6.4 When MetalFX Runs

In `Presenter::present`:

```rust
let needs_upscale = tex_w != vp_w || tex_h != vp_h;
let quality_sharpen = self.fg_quality == FgQuality::Quality;
let use_metalfx = (needs_upscale || quality_sharpen)
    && self.ensure_metalfx_scaler(tex_w, tex_h, vp_w, vp_h, src_format);
let use_lanczos = needs_upscale && !use_metalfx;
```

- **Any upscale needed:** MetalFX is attempted first.
- **`Quality` preset at 1:1:** MetalFX still runs as a spatial sharpening pass
  (no magnification); if MetalFX is unavailable, `use_lanczos` is false and
  the raw texture is presented directly.
- **Upscale needed but MetalFX unavailable/rejected:** `use_lanczos = true`
  runs the Lanczos-3 fallback.
- **No upscale and not Quality:** neither scaler runs; `present_tex = tex`.

`metalfx_active` is set from `use_metalfx` on every present, so the HUD's
`| MFX` reflects the most recent frame. When `use_metalfx` is true and geometry
is new, the presenter prints to stderr once per geometry:

```text
[MFX] active: in=(WxH) out=(WxH)
```

(`metalfx_logged` is keyed by `(tex_w, tex_h, vp_w, vp_h)`.)

The `use_lanczos` argument passed into `present()` is ignored
(`let _ = use_lanczos;`); upscaling is decided dynamically from texture vs
viewport size and quality as above. `settings.upscale_mode` is maintained by
the UI but does not override this decision.

---

## 7. Lanczos-3 Fallback (`src/shaders/present/lanczos3.metal`)

Kernel `lanczos3_upscale(src, dst, samPoint, FgCb)`:

- Dispatch: grid `ceil(vp_w/16) × ceil(vp_h/16)`, threadgroup `16×16`; bounds
  check `dt < cb.dstSize`.
- Source and destination sizes come from `FgCb.src_size` and `FgCb.dst_size`.
- Maps destination pixel center to source coordinates:
  ```text
  dstPx = (dt.x + 0.5, dt.y + 0.5)
  uv    = dstPx / dstSize
  srcPx = uv * srcSize - 0.5        // source texel-center coordinate
  base  = floor(srcPx)
  ```
- **6×6 separable window:** loops `j = -2..=3` and `i = -2..=3`:
  - taps clamped to `[0, srcSize-1]` (edge replication);
  - weights:
    ```metal
    Lanczos3(x): x = |x|
      x < 1e-5 -> 1.0
      x >= 3.0 -> 0.0
      else 3 * sin(pi*x) * sin(pi*x/3) / (pi*x)^2
    ```
  - `w = Lanczos3(srcPx.y - tapYcenter) * Lanczos3(srcPx.x - tapXcenter)`;
  - exact texel centers sampled with the **nearest** sampler at
    `(tap + 0.5) / srcSize`;
  - accumulates weighted color and `wsum`, tracks per-channel `min`/`max`
    across all taps.
- Normalizes `outC = acc / max(wsum, 1e-6)`.
- **Anti-ringing clamp:** `dst.write(clamp(outC, mn, mx), dt.xy)` so Lanczos
  ringing cannot exceed the local 6×6 sample extrema.

The target is `lanczos_tex`, reallocated only if its size does not equal the
viewport `(vp_w, vp_h)` (normally already resized by `Presenter::resize`).
`FgCb` only uses `src_size`/`dst_size`; the rest is default.

---

## 8. Final Present Pass

### 8.1 Uniforms (`src/shaders/present/present.metal`)

```rust
#[repr(C)]
#[derive(Clone, Copy)]
struct PresentUniforms {
    scale: [f32; 2],      // always [1.0, 1.0] in current presenter
    offset: [f32; 2],     // always [0.0, 0.0]
    split_x: f32,         // 0.0 or 0.5 from main
    is_generated: i32,
}
```

The shader struct is:

```metal
struct PresentUniforms {
    float2 scale;
    float2 offset;
    float  splitX;
    int    isGenerated;
};
```

`PresentUniforms` is bound with `setVertexBytes` (buffer 0) and
`setFragmentBytes` (buffer 0).

### 8.2 Vertex shader `present_vs`

```metal
float2 pos = float2((vid << 1) & 2, vid & 2);          // (0,0),(2,0),(0,2)
float2 ndc = pos * float2(2,-2) + float2(-1,1);        // full-screen triangle
ndc = ndc * u.scale + u.offset;                        // identity in presenter
out.position = float4(ndc, 0, 1);
out.uv = pos;                                          // [0,1] across viewport
```

A single oversized triangle (3 vertices) avoids a quad index buffer; the
hardware clips it to the viewport set on the encoder.

### 8.3 Fragment shader `present_fs`

```metal
uv = clamp(in.uv, 0, 1);
genColor  = genTex.sample(samLinear, uv);   // texture 0
origColor = origTex.sample(samLinear, uv);  // texture 1
split = u.splitX > 0.01;
baseColor = (split && uv.x < u.splitX) ? origColor.rgb : genColor.rgb;
if (split && abs(uv.x - u.splitX) < 0.0015) baseColor = float3(1);
return float4(baseColor, 1);
```

- `genTex` is the upscaled/interpolated result (`MetalFX upscaled_tex`,
  `lanczos_tex`, or raw `tex`). `origTex` is the comparison texture supplied
  as `orig_tex`.
- Both are sampled with normalized UVs, so a viewport-sized `genTex` and a
  capture-sized `origTex` align.
- `split_x > 0.01` enables split-screen: left of `splitX` shows `origTex`,
  right shows `genTex`, with a white divider line of ±0.0015 UV width.
- The final fragment alpha is always `1.0` inside the viewport; outside the
  viewport the clear color's alpha `0.0` remains transparent.
- `isGenerated` is passed in the uniform but currently not read by
  `present_fs`.

### 8.4 Render pass encoding

1. Acquire drawable: `let Some(drawable) = layer.nextDrawable() else { return false; }`.
   Its texture `dst_tex` gives `out_w/out_h`; zero size returns `false`.
2. Bookkeeping: if `(out_w, out_h) != (drawable_w, drawable_h)`, update the
   tracked dimensions only (never allocate textures here).
3. Compute viewport and upscale choices (Section 5/6).
4. Select `present_tex`:
   - MetalFX → `mfx.upscaled_tex`;
   - Lanczos → `lanczos_tex` if its size equals `(vp_w, vp_h)` else raw `tex`;
   - otherwise raw `tex`.
5. Create one command buffer on the shared queue.
6. If MetalFX: `mfx.encode(&cmd, tex, tex_w, tex_h)` (input is the original
   capture/generated `tex`).
7. Else if Lanczos: compute encoder with `lanczos_pso`, bind `tex` at 0,
   `lanczos_tex` at 1, nearest sampler at 0, `FgCb { src_size=[tex_w,tex_h],
   dst_size=[vp_w,vp_h], .. }` at buffer 0; dispatch viewport-sized grid.
8. Build `MTLRenderPassDescriptor`:
   - color attachment 0 texture = `dst_tex`;
   - `loadAction = Clear`, `clearColor = (0,0,0,0)`, `storeAction = Store`.
9. Render encoder:
   - `setRenderPipelineState(pso)`;
   - `setViewport(originX = vp_x, originY = vp_y, width = vp_w, height = vp_h,
     znear = 0, zfar = 1)`;
   - fragment textures: 0 `present_tex`, 1 `orig_tex`;
   - fragment sampler 0 `sam_linear`;
   - vertex + fragment bytes: `PresentUniforms`;
   - `drawPrimitives(Triangle, vertexStart: 0, vertexCount: 3)`.
10. `endEncoding`, `cmd.presentDrawable(drawable)`, `cmd.commit()`, return
    `true`.

If `nextDrawable()` returns `None`, or drawable dimensions are zero,
`present()` returns `false` without committing a command buffer; `main` only
updates telemetry when `present()` returns `true`. No GPU wait or error check
is performed after `commit()`.

---

## 9. Split-Screen Behaviour and Current Caller Wiring

The `present_fs` shader and `Presenter::present` API support a true
raw-versus-generated split by supplying two different textures:

- texture 1 (`orig_tex`) is shown on the left of `split_x`;
- texture 0 (`present_tex`, the MetalFX/Lanczos/raw result) is shown on the
  right;
- a 1-pixel-style white vertical divider is drawn around `split_x`.

However, the current `main.rs` calls:

```rust
presenter.present(tex, tex, split_x, is_generated, use_lanczos)
```

— the same texture is passed for both `tex` and `orig_tex`. In the present
build, split-screen F10 therefore draws the white divider and samples the same
source texture on both sides; the intended raw left side requires passing a
separate raw/capture texture (for example the previous/current real frame or
`FrameGen::generate_pair`'s raw texture, which is currently unused).

The upscale decision is made from the passed `tex` dimensions, and `orig_tex`
is not upscaled; both sides share the same normalized UV viewport.

---

## 10. Color Management, Coordinate Systems & Threading

- **sRGB pipeline:** ScreenCaptureKit requests `kCGColorSpaceSRGB`;
  `CAMetalLayer` is assigned an explicit sRGB `CGColorSpace`; MetalFX runs in
  `Perceptual` color processing mode; output drawable format is
  `BGRA8Unorm`. This keeps captured and presented grays consistent instead of
  washed-out WindowServer compositing.
- **Coordinates:** `NSView::bounds` and `CAMetalLayer` frames use AppKit points
  with bottom-left origin; `drawableSize` is in physical pixels. The overlay
  positioning code (`snap_to_sc_rect`) converts ScreenCaptureKit top-left
  logical bounds to AppKit coordinates before `sync_layer_frame` sees the
  resulting view bounds. Metal viewport `originY` is top-left origin, which is
  fine because the viewport is centered or full-screen.
- **Main-thread ownership:** `Presenter` lives in `FlowScaleApp` on the winit
  main thread. All `msg_send` calls (`bounds`, `layer.setFrame`,
  `setDrawableSize`) execute inside `present`/`resize` on that thread.
  `Cell` fields allow `sync_layer_frame`/`present` bookkeeping through shared
  references.
- **GPU ordering:** command buffers are committed to the shared queue in this
  order per tick: frame generation (neural/classic/VT conversions) → MetalFX or
  Lanczos (in the presenter command buffer) → final present. Metal guarantees
  FIFO execution within a queue.
- **VSync backpressure:** `nextDrawable()` with display sync enabled and
  `maximumDrawableCount = 3` paces the loop. When no drawable is available
  immediately, `present` returns false and the tick's frame is dropped.

---

## 11. Edge Cases & Known Limitations

- **`use_lanczos` argument ignored:** behavior is driven by dynamic
  `needs_upscale`/`quality_sharpen` checks; `UpscaleMode` in `Settings` only
  influences the passed boolean, which is discarded.
- **MetalFX magnification cap:** any upscale exceeding 2× on either axis falls
  back to Lanczos-3 even if MetalFX is supported.
- **MetalFX at 1:1 for `Quality`:** if MetalFX is unavailable at 1:1, the
  presenter silently shows the raw texture without any sharpening fallback.
- **Quality preset log/active semantics:** `metalfx_active` and `[MFX] active`
  refer to MetalFX usage; Lanczos fallback does not set `metalfx_active`.
- **Split-screen caller wiring:** `main` currently passes the same texture for
  both sides, so raw-vs-upscaled comparison is not active in the app even
  though the shader supports it.
- **Aspect tolerance:** `aspect_diff <= 0.12` deliberately stretches slightly
  mismatched aspects to full screen with zero margins; this can introduce up
  to ~12% anamorphic scaling instead of preserving aspect.
- **Fullscreen scaling:** stretches arbitrarily to fill the entire primary
  screen, including aspect mismatch; intended to eliminate black bars on
  fullscreen overlays (e.g. a 1708×1016 window on a 2880×1800 display).
- **`lanczos_tex` reallocation:** happens lazily if a viewport mismatch appears
  without a prior `resize`; normally `resize` preallocates it.
- **Layer frame sync:** `sync_layer_frame` compares against
  `layer_frame_size` in points; sub-0.5 pt changes are ignored until they
  accumulate. `contentsScale` comes from the last `Presenter::resize`, not from
  a live re-read inside `sync_layer_frame`.
- **No error inspection after `commit`:** a Metal validation/runtime failure in
  the present command buffer is not observed synchronously; the next
  `nextDrawable()` might still return a drawable. Tests explicitly call
  `waitUntilCompleted` to check MetalFX encode correctness.
- **Framebuffer-only drawable:** `dst_tex` texture usage is render-target only;
  the presenter only renders to it and calls `presentDrawable`, never samples
  the drawable in another pass in the same frame.
- **`is_generated` unused by shader:** passed through uniforms for possible
  debug visualization but not consumed by `present_fs`.
