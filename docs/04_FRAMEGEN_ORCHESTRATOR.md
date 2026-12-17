# 04 — Frame Generation Engine Orchestrator (`FrameGen`)

`FrameGen` is the unified facade over the three frame-interpolation backends:

- `VT` — Apple VideoToolbox low-latency frame interpolation (`VtFrameGen`)
- `CLASSIC` — 5-pass Metal optical flow (`ClassicFlowGen`)
- `NEURAL` — FlowMaskLite FP16 network (`NeuralFlowGen`)

It resolves engine availability, keeps the user-selected engine visible in the
UI/HUD while falling back internally to `CLASSIC`, forwards settings and
resizes to all backends, and owns the real-frame history contract.

Source files: `src/framegen/mod.rs` (plus `classic.rs`, `videotoolbox.rs`,
`src/neural/`).

---

## 1. Struct & Ownership

```rust
pub struct FrameGen {
    classic: ClassicFlowGen,
    neural: Option<NeuralFlowGen>,
    vt: Option<VtFrameGen>,
    /// User-selected engine. Always one of `VT`, `CLASSIC`, `NEURAL`; an
    /// unavailable selected engine falls back internally to `CLASSIC` without
    /// changing this value (HUD shows `VT*` / `NEURAL*`).
    pub engine: EngineKind,
    vt_failed: bool,
    pub gpu_time_ms: Option<f32>,
}
```

Key design points:

- **`classic` is always constructed** and always owns the displayed real-frame
  history (`a.rgba` = previous, `b.rgba` = current), even when `VT` or `NEURAL`
  is selected. This makes `previous_frame()` / `current_frame()` / `ready()`
  valid for every engine and provides an instant fallback target.
- **`neural` is always created eagerly** at `FrameGen::new` via
  `NeuralFlowGen::try_load(..., 0.75)`; if weights or PSOs fail, it is `None`
  and the reason is printed.
- **`vt` is created when supported** (`VTLowLatencyFrameInterpolationConfiguration::isSupported()`) and valid even dimensions; otherwise `None`.
- `vt_failed` is a sticky-per-selection runtime failure flag that routes
  `effective_engine()` to `CLASSIC` until the user re-selects VT (or a VT resize
  succeeds).
- `gpu_time_ms` is reserved for future explicit GPU timing; it is initialised to
  `None` and not written by any backend (`Telemetry` measures CPU wall time
  around `generate()` instead).

### Module-level support probe

```rust
static VT_SUPPORT_LOGGED: AtomicBool = AtomicBool::new(false);

pub fn log_vt_support() -> bool {
    let supported = VtFrameGen::is_supported();
    if !VT_SUPPORT_LOGGED.swap(true, Ordering::Relaxed) {
        println!(
            "[FrameGen] Apple VideoToolbox Low-Latency FI supported: {}",
            supported
        );
    }
    supported
}
```

Called once from `main`'s `resumed()` and again from `FrameGen::new`, logging
exactly once per process.

---

## 2. Construction — `FrameGen::new`

```rust
pub fn new(
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    src_w: u32,
    src_h: u32,
    quality: FgQuality,
    artifact_sup: f32,
) -> Result<Self, String>
```

Steps:

1. `ClassicFlowGen::new(device, queue, src_w, src_h, quality, artifact_sup)?`
   — failure is fatal (`FrameGen::new` returns `Err`).
2. `let vt_supported = log_vt_support();`
3. If `vt_supported`, attempt `VtFrameGen::new(device, queue, src_w, src_h)`.
   On error, print to both stderr and stdout:
   ```text
   VT engine unavailable (<err>); falling back internally to CLASSIC optical flow (badge VT*).
   ```
   and leave `vt = None`.
   If unsupported, print:
   ```text
   VT engine unsupported on this macOS version (VTLowLatencyFrameInterpolationConfiguration::isSupported() == false); falling back internally to CLASSIC optical flow (badge VT*).
   ```
4. Always attempt `NeuralFlowGen::try_load(&device, queue, src_w, src_h, 0.75)`.
   On error log to stderr:
   ```text
   NEURAL engine unavailable (<err>); falling back internally to CLASSIC optical flow (badge NEURAL*).
   ```
   and leave `neural = None`.
5. If neural loaded: `n.performance_mode = (quality == FgQuality::Performance)`.
6. Initial state: `engine = EngineKind::Vt` (VT is always the default selected
   mode), `vt_failed = false`, `gpu_time_ms = None`.

`main` calls this with the **capped** capture dimensions from
`ScreenCapture::capture_size()`.

---

## 3. Engine Resolution & Fallback Rules

```rust
pub fn effective_engine(&self) -> EngineKind {
    match self.engine {
        EngineKind::Vt if self.vt.is_some() && !self.vt_failed => EngineKind::Vt,
        EngineKind::Neural if self.neural.is_some() => EngineKind::Neural,
        EngineKind::Classic => EngineKind::Classic,
        _ => EngineKind::Classic,
    }
}

pub fn is_fallback(&self) -> bool {
    self.effective_engine() != self.engine
}

pub fn engine_badge(&self) -> &'static str {
    self.engine.badge(self.is_fallback())
}
```

Resolution table:

| Selected `engine` | Condition | `effective_engine()` | `is_fallback()` | Badge |
|---|---|---|---|---|
| `Vt` | `vt = Some` and `!vt_failed` | `Vt` | false | `VT` |
| `Vt` | `vt = None` (unsupported / bad dims) or `vt_failed` | `Classic` | true | `VT*` |
| `Classic` | always | `Classic` | false | `CLASSIC` |
| `Neural` | `neural = Some` | `Neural` | false | `NEURAL` |
| `Neural` | `neural = None` (missing weights / init / resize failure) | `Classic` | true | `NEURAL*` |

Fallback reasons observed at runtime:

- **VT unsupported / bad dimensions at init** → `vt = None`.
- **VT runtime conversion or `generate` failure** → sets `vt_failed = true`
  (badge becomes `VT*`). On the next real frame `effective_engine()` is
  `Classic`, so `ClassicFlowGen::on_new_real_frame` builds the pyramids normally.
- **NEURAL resize failure** → `self.neural = None` (badge becomes `NEURAL*`).
- **VT resize failure** → `vt` was `take()`n and is not restored, while
  `vt_failed = true`; badge `VT*`.

---

## 4. Engine Selection (`F8` Cycling)

```rust
pub fn set_engine(&mut self, engine: EngineKind) -> EngineKind {
    if engine != self.engine {
        if engine == EngineKind::Vt {
            if let Some(vt) = &mut self.vt {
                vt.reset_history();
            }
            self.vt_failed = false;
        }
        println!("Engine -> {}", engine.name());
        let unavailable = match engine {
            EngineKind::Vt => self.vt.is_none(),
            EngineKind::Neural => self.neural.is_none(),
            EngineKind::Classic => false,
        };
        if unavailable {
            eprintln!(
                "{} engine unavailable; using CLASSIC optical flow internally (badge {}).",
                engine.name(),
                engine.badge(true)
            );
        }
    }
    self.engine = engine;
    engine
}

pub fn cycle_engine(&mut self) -> EngineKind {
    let next = self.engine.next();
    self.set_engine(next)
}
```

- Cycle order is always `VT → CLASSIC → NEURAL → VT`, visiting all three even
  when some are unavailable.
- Selecting `VT` resets its history (so stale pre-switch frames are never
  interpolated) and clears `vt_failed` so a previously failed VT session is
  retried.
- Unavailable modes stay selected in the UI; the HUD/panel badge marks the
  internal CLASSIC fallback.
- `main` mirrors the returned engine into `FlowScaleApp::engine`.

---

## 5. Settings & Lifecycle Methods

| Method | Behaviour |
|---|---|
| `apply_settings(quality, artifact_sup)` | `classic.apply_settings(quality, artifact_sup)`; `neural.performance_mode = (quality == Performance)`. |
| `resize(width, height) -> Result<(), String>` | Dynamic resolution change; see below. |
| `reset_history()` | `classic.reset_history()`; `vt.reset_history()` if present; `neural.invalidate_pyramid()` if present. |
| `ready()` | Delegates to `classic.ready()` (`has_prev && has_cur`). |
| `width()` / `height()` | Delegates to `classic` dimensions (the capture resolution). |
| `previous_frame()` | `classic.previous_frame()` (`a.rgba` when ready). |
| `current_frame()` | `classic.current_frame()` (`b.rgba` if `has_cur`). |
| `last_output()` | Delegates by **selected** `engine`: `Vt` → `vt.as_ref().and_then(|v| v.last_output())`, any other → `classic.last_output()`. |
| `gpu_time_ms()` | Returns the (currently always `None`) field. |

> **`last_output()` nuance:** it matches `self.engine`, not
> `self.effective_engine()`. When `engine == Vt` but VT fell back to CLASSIC,
> `last_output()` returns `None` even though CLASSIC produced a frame. `main`
> does not call `last_output()`; it uses the texture returned by `generate()`
> or `previous_frame()` / `current_frame()`.

### 5.1 Dynamic `resize(w, h)`

Called from `main` when the overlay/capture geometry changes
(`(pixel_w, pixel_h) != last_overlay_pixels`), with the **capped** capture
dimensions `(cap_w, cap_h)`:

```rust
pub fn resize(&mut self, width: u32, height: u32) -> Result<(), String> {
    let w = width.max(1);
    let h = height.max(1);
    if (w, h) == (self.width(), self.height()) { return Ok(()); }

    self.classic.resize(w, h)?;

    if let Some(neural) = &mut self.neural {
        if let Err(e) = neural.resize(w, h) {
            eprintln!("NEURAL resize failed ({}x{}: {}); falling back internally to CLASSIC optical flow (badge NEURAL*).", w, h, e);
            self.neural = None;
        }
    }

    if let Some(mut vt) = self.vt.take() {
        match vt.resize(w, h) {
            Ok(()) => { self.vt = Some(vt); self.vt_failed = false; }
            Err(e) => {
                eprintln!("VT resize failed ({}x{}: {}); falling back internally to CLASSIC optical flow (badge VT*).", w, h, e);
                self.vt_failed = true;
                // `vt` is dropped here; self.vt remains None.
            }
        }
    }

    self.reset_history();
    println!("[FrameGen] resized -> {}x{}", w, h);
    Ok(())
}
```

Backend-specific resize semantics:

| Backend | Resize behaviour |
|---|---|
| `ClassicFlowGen` | Reallocates capture-sized luma pyramid chains (`a`, `b`), both `FlowField`s (coarse grid + refine grid for its current quality preset), and the `out` texture. Reuses compiled PSOs and samplers. `Err` propagates out of `FrameGen::resize` (keeps previous size; `main` logs `[FrameGen] resize to WxH failed`). |
| `NeuralFlowGen` | Reallocates only the full-resolution ping-pong output textures (`out_tex`, `out_tex_b`); the inner `arr_w × arr_h` inference grid is fixed. On failure neural is disabled (`None`). |
| `VtFrameGen` | Rebuilds the entire VT session (`VTLowLatencyFrameInterpolationConfiguration` binds the frame size at session start). On failure VT is dropped and `vt_failed = true`. |

- After a successful resize, `FrameGen::resize` calls `reset_history()` so
  stale old-resolution frames are never blended with new ones (this is in
  addition to `main` calling `fg.reset_history()` again after success).
- Returns `Ok(())` even when a non-CLASSIC backend fell back, unless
  `classic.resize` itself fails.

---

## 6. Real-Frame Ingestion — `on_new_real_frame(src_rgba)`

```rust
pub fn on_new_real_frame(&mut self, src_rgba: &ProtocolObject<dyn MTLTexture>)
```

Dispatches on `effective_engine()`:

### `EngineKind::Vt`
1. `self.classic.copy_real_frame(src_rgba)` — blits the frame into `b.rgba`
   (ping-pong swap, no classic pyramids; `pyramid_stale = true`).
2. `neural.invalidate_pyramid()` if loaded.
3. `vt.on_new_real_frame(src_rgba)`:
   - On success: VT converts BGRA → 420v into a pooled `CVPixelBuffer` and
     advances its `prev`/`cur` pair.
   - On error:
     ```text
     eprintln!("VT frame conversion failed ({}); falling back internally to CLASSIC optical flow (badge VT*).", e);
     self.vt_failed = true;
     self.classic.reset_history();
     self.classic.on_new_real_frame(src_rgba);
     ```
     The copied frame did not build classic pyramids, so classic history is
     restarted with this frame (`a` empty, this frame becomes `b`). The next
     real frame will complete a classic pair.

### `EngineKind::Neural`
1. `self.classic.copy_real_frame(src_rgba)` — only raw RGBA history is needed;
   the neural path consumes `classic.prev_tex()` / `classic.cur_tex()`.
2. `neural.invalidate_pyramid()` — each new real frame invalidates the cached
   feature pyramid; the next `generate()` rebuilds it for the new pair.

### `EngineKind::Classic`
1. `self.classic.on_new_real_frame(src_rgba)` — blit + luma pyramid
   (`rgba_to_y`, `downsample2x` ×4) + bidirectional coarse/refine/smooth flow
   when a previous frame exists.
2. `neural.invalidate_pyramid()` if loaded.

---

## 7. Interpolation — `generate(t)`

```rust
pub fn generate(&mut self, t: f64) -> &ProtocolObject<dyn MTLTexture>
```

Returns a texture to present; never returns an error.

| Effective engine | Behaviour |
|---|---|
| `Classic` | If `!classic.ready()` return `classic.cur_tex()`. Otherwise `self.classic.generate(t)`. |
| `Neural` | If `!classic.ready()` return `classic.cur_tex()`. If `neural = Some`: `out = neural.generate(classic.prev_tex(), classic.cur_tex(), t)`, `classic.mark_output()`, return `out`. If `neural = None` (should not happen since effective resolves to Classic) return `cur_tex()`. |
| `Vt` | If `!classic.ready()` return `classic.cur_tex()`. If `vt` is ready: try `vt.generate(t as f32)`; on `Some(out)` call `classic.mark_output()` and return `out`. On `None`: log `VT generate failed; falling back internally to CLASSIC optical flow (badge VT*, rebuilds on next frame).`, set `vt_failed = true`, and fall through to return `classic.cur_tex()`. If VT is not ready (building its first pair), return `classic.cur_tex()`. |

Notes:

- `t` is passed as `f64`; `t > 1.0` only occurs with predictive extrapolation
  out of the pacer. CLASSIC clamps to `1.04` and has an explicit extrapolation
  branch; NEURAL clamps to `1.0`; VT snaps to `1/8` grid inside `(0, 1)`.
- `classic.mark_output()` records that a frame was synthesized so
  `classic.last_output()` reports valid output even when the texture actually
  came from VT/NEURAL.
- VT failure during `generate` only marks `vt_failed`; the next frame switches
  to classic `on_new_real_frame` and rebuilds history there.

---

## 8. Split-Screen Pair API — `generate_pair(t)`

```rust
pub fn generate_pair(&mut self, t: f64)
    -> (&ProtocolObject<dyn MTLTexture>, &ProtocolObject<dyn MTLTexture>)
    // (generated_tex, prev_tex)
```

| Effective engine | Result |
|---|---|
| `Vt` | If `classic.ready()` and VT ready: `vt.generate(t)` → `(out, classic.prev_tex())`; VT failure logs, sets `vt_failed = true`, returns `(cur_tex, prev_tex)`. If VT not ready / classic not ready: `(cur_tex, cur_tex)`. |
| `Neural` | If `!classic.ready()` → `(cur_tex, cur_tex)`. If neural Some: `neural.generate(prev, cur, t)`, `mark_output()`, `(out, prev_tex)`. Else `(cur_tex, cur_tex)`. |
| `Classic` | If `!classic.ready()`: `tex = classic.generate(t)` (returns `b.rgba`) → `(tex, tex)`. Else `classic.generate(t)` → `(classic.out_tex(), classic.prev_tex())`. |

> The current `main.rs` does **not** call `generate_pair`; it calls `generate(t)`
> and passes the same texture twice to `Presenter::present(tex, tex, split_x,
> ...)`. When split-screen is enabled, `present_fs` therefore samples the
> generated/upscaled texture for the left (raw) side as well unless callers
> switch to this pair API or route a separate original texture. The method is
> retained as the intended API for a true raw-vs-generated split comparison.

---

## 9. Constructor Tests (Contract Summary)

`src/framegen/mod.rs` unit tests document the guarantees:

- `test_framegen_gpu_pipeline_smoke` — `FrameGen::new` on a 256×144 device,
  two real frames make `ready() == true`, `generate(0.5)` returns a 256×144
  texture.
- `test_engine_cycle_always_visits_all_three_modes` — default engine is `Vt`;
  cycle returns `Classic`, `Neural`, `Vt`.
- `test_vt_unavailable_falls_back_to_classic_without_losing_badge` — 257×145
  (odd dimensions) makes VT creation fail; engine stays `Vt`, `is_fallback()`
  true, `effective_engine() == Classic`, badge `VT*`; cycling still visits all
  three modes and returns to VT with fallback badge.

---

## 10. Edge Cases & Known Limitations

- **Odd capture dimensions:** `capture_dimensions()` rounds to even, so normal
  captures are even; direct `FrameGen::new` callers (tests) with odd sizes
  disable VT only.
- **VT rebuild on resize requires even dimensions:** if the target window
  changes to an odd capped size (not possible through `capture_dimensions`,
  which forces even), VT rebuild fails and falls back to CLASSIC.
- **Neural weight failure disables NEURAL for the object's lifetime** (no retry
  after resize failure).
- **`generate_pair` unused by `main`** (see note above).
- **No `waitUntilCompleted` in `generate` paths** except VT's internal
  conversion waits (see `05_VIDEOTOOLBOX_ENGINE.md`); all engines submit to the
  shared `MTLCommandQueue`, so ordering with `Presenter::present` is guaranteed.
- **Engine switch history reset:** switching to VT resets VT history, but
  switching to NEURAL or CLASSIC does not explicitly reset their history; neural
  pyramids are invalidated on every real frame anyway; classic always processes
  every real frame it receives while CLASSIC is effective. `main` calls
  `fg.reset_history()` on resize and when toggling the 30 fps cap (F11).
