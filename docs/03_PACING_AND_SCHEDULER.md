# 03 — Frame Pacing & Interpolation Scheduler (`PacerMath`)

`PacerMath` converts irregular source-frame arrivals and display refresh
`RedrawRequested` ticks into a stream of decisions: which real frame to show,
which interpolated frame (`t`) to synthesize, or whether to skip the display
tick. It is a pure-Rust state machine with no Metal/AppKit dependencies, so its
cadence policy is unit-tested in simulation against jittery 30 FPS, 31 FPS,
240 Hz and delayed-tick streams.

Source file: `src/framegen/pacer.rs`

---

## 1. Types

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TickKind {
    Skip,
    Real,
    Current,
    Generated,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TickDecision {
    pub kind: TickKind,
    /// Interpolation position [0.0, 1.0] or limited extrapolation > 1.0
    pub t: f64,
}
```

| `TickKind` | Meaning in `main` |
|---|---|
| `Skip` | Do not present this tick (`main` sleeps 1 ms only when the capture queue is empty). |
| `Real` | Present `FrameGen::previous_frame()` — the **left** endpoint `A` of the active segment. |
| `Current` | Present `FrameGen::current_frame()` — the **right** endpoint `B` (t = 1.0). |
| `Generated` | Call `FrameGen::generate(t)` and present the synthesized frame. |

`TickDecision::default()` is `Skip` with `t = 0.0`.

---

## 2. `PacerMath` State

```rust
pub struct PacerMath {
    previous_arrival: f64,   // timestamp of the previous source frame (A)
    latest_arrival: f64,     // timestamp of the newest source frame (B)
    segment_start: f64,      // clock time when the active [A, B] segment started ticking
    segment_span: f64,       // smoothed source-frame interval estimate (seconds)
    clamp_max: f64,          // maximum extrapolation t (1.0 .. 1.08)
    factor: i32,             // output multiplier (1..4)
    last_generated_t: f64,   // last emitted interpolation t in this segment
    last_shown_source: f64,  // arrival timestamp of the last source frame shown
    next_gen_index: i32,     // next 1..=factor interpolation slot to emit
    generated_in_segment: i32,
    have_frame: bool,
    have_shown_source: bool,
    first_real_pending: bool,
    real_pending: bool,
    segment_started: bool,
    segment_finished: bool,
    endpoint_shown: bool,
    endpoint_phase: f64,
}
```

### Constructor

```rust
pub fn new(clamp_max: f64, output_factor: i32) -> Self
```

- `clamp_max.clamp(1.0, 1.08)`
- `factor = output_factor.clamp(1, 4)`
- Initial state: `next_gen_index = 1`, `endpoint_phase = 1.0`, all bools
  false, no frames.

`main` builds it with:
- `clamp_max = if settings.predictive { 1.06 } else { 1.0 }`
- `factor = settings.fg_mode.factor()` (`Off=1`, `X2=2`, `X3=3`, `X4=4`).

---

## 3. Timestamp Ingestion — `on_source_frame(capture_time)`

```rust
pub fn on_source_frame(&mut self, capture_time: f64)
```

1. Ignores non-finite timestamps.
2. **First frame ever:**
   - `latest_arrival = capture_time`, `have_frame = true`.
   - `first_real_pending = (factor == 1)`.
   - Returns without creating a segment (a pair is needed for interpolation).
3. **Subsequent frames:**
   - `delta = capture_time - latest_arrival`; ignored if `delta <= 1e-5`.
   - **EMA interval smoothing** (`0.85 / 0.15`):
     ```text
     const MIN_SPAN = 1.0 / 240.0;   // ~4.17 ms
     const MAX_SPAN = 0.100;         // 100 ms

     clamped_delta = if segment_span > 1e-5 {
         delta.clamp(segment_span * 0.5, segment_span * 2.0)
     } else {
         delta
     }.clamp(MIN_SPAN, MAX_SPAN);

     segment_span = if segment_span > 1e-5 {
         0.85 * segment_span + 0.15 * clamped_delta
     } else {
         clamped_delta   // seed directly on first interval
     };
     ```
     The raw delta is first clamped to `[0.5×, 2×]` the current estimate, then to
     `[1/240 s, 100 ms]`, then blended with weight 0.15. A momentary 1% low
     spike cannot stall or skip generated slots.
   - **Segment reset:**
     ```text
     previous_arrival = latest_arrival;
     latest_arrival   = capture_time;
     segment_start    = 0.0;
     next_gen_index   = 1;
     generated_in_segment = 0;
     last_generated_t = 0.0;
     real_pending     = true;
     segment_started  = false;
     segment_finished = false;
     endpoint_shown   = false;
     endpoint_phase   = 1.0;
     ```

---

## 4. Ticking — `tick(now)` and `tick_with_next_available(now, next_queued)`

`tick(now)` is a thin wrapper: `tick_with_next_available(now, false)`.

```rust
pub fn tick(&mut self, now: f64) -> TickDecision {
    self.tick_with_next_available(now, false)
}
```

`next_queued` tells the pacer that a further captured source frame is already in
the ring. When true, the effective clamp is forced to `1.0`:

```rust
let clamp_max = if next_queued { 1.0 } else { self.clamp_max };
```

This removes prediction jitter: when the next endpoint is already available,
the pacer shows the endpoint rather than extrapolating past it.

### 4.1 Tick decision flow

```text
have_frame? ──no──► Skip(0)
   │ yes
first_real_pending? ──yes──► Real(0)  [clears flag, marks source shown]
   │ no
real_pending? ──yes──► begin segment at `now`
   │                    ├ factor <= 1 ──► Real(0), segment_finished
   │                    ├ left A not shown ──► Real(0), show A
   │                    └ left A already shown as prior Current
   │                         ──► Generated(1/factor), next_gen_index = min(2, factor)
   │ no                  (continues below in the SAME tick)
segment_finished || !segment_started || segment_span <= 1e-5? ──yes──► Skip
   │ no
phase = (now - segment_start) / segment_span
phase <= 0? ──yes──► Skip
   │ no
┌──────────────────────────────────────────────────────────────────────┐
│ Pending interpolation slots?                                          │
│ factor > 1 && !endpoint_shown &&                                      │
│ generated_in_segment < factor-1 && next_gen_index < factor            │
│   phase < 1.0:                                                        │
│     threshold = (next_gen_index - 0.5) / factor                       │
│     if phase + 1e-4 >= threshold:                                     │
│       slot = floor(phase * factor + 0.5).clamp(next_gen_index, factor-1)│
│       next_gen_index = slot + 1;                                      │
│       return Generated(slot / factor)                                 │
│     else return Skip                                                  │
│   phase >= 1.0 (late tick):                                           │
│     return Generated(next_gen_index / factor)  [drains oldest slot]   │
└──────────────────────────────────────────────────────────────────────┘
   │ no pending slots
factor > 1 && phase < endpoint_phase? ──yes──► Skip (wait, don't show Current early)
   │ no
!endpoint_shown && latest_arrival > last_shown_source + 1e-5?
   ──yes──► endpoint_shown = true; last_shown_source = latest_arrival;
            if clamp_max <= 1.0 { segment_finished = true; }
            return Current(t = 1.0)
   │ no
clamp_max > 1.0 && factor > 1 && generated_in_segment < factor-1 &&
phase > 1.0 + 1e-4 && phase <= clamp_max + 1e-4?
   ──yes──► t = phase.min(clamp_max)
            if t > last_generated_t + 1e-4:
              return Generated(t)   // limited extrapolation
            else return Skip
   │ no
clamp_max <= 1.0 || phase > clamp_max + 1e-4? ──yes──► segment_finished = true
   │
   ▼
Skip
```

### 4.2 Key behaviours explained

#### Starting a segment and the left-endpoint skip avoidance

When the first frame of a new pair is shown as `Real`, the pacer returns
`Real(0)` and waits for the next tick to start the segment clock. However if
the previous segment already displayed that exact frame as `Current` (at the
end of the previous segment), emitting `Real` again would waste a VSync tick.
In that case (`left_already_shown` is true) the pacer immediately emits the
first generated slot:

```text
next_gen_index      = min(2, factor);
generated_in_segment = 1;
last_generated_t    = 1.0 / factor;
endpoint_phase      = 1.0 / factor.max(1);
return Generated(1.0 / factor);
```

The unit test `test_pacer_x2_cadence` verifies this: after frame 3 arrives while
frame 2 was shown as `Current`, the next tick immediately produces
`Generated(0.5)` rather than `Real`.

#### Slot threshold

Interpolation slots are spaced on the output grid: for factor `F`, slot `k`
(`1..=F-1`) represents `t = k / F`. The pacer emits slot `k` once the segment
phase reaches the midpoint between slots:
`threshold(k) = (k - 0.5) / F`. `nearest_slot` rounds `phase * F` to the
nearest integer and clamps to `[next_gen_index, F-1]`, preventing out-of-order
or duplicate `t`.

#### Late-tick protection (delayed display or GPU stall)

If `phase >= 1.0` and interpolation slots are still pending (e.g. the renderer
blocked on `nextMetalDrawable()` or GPU work longer than the source segment),
the old behavior would jump straight to `Current` and drop the generated slot
(HUD showed `+0.0 gen` at ~30 FPS). Instead the pacer emits the **oldest**
pending slot:

```text
pending_t = next_gen_index / factor;
next_gen_index += 1;
generated_in_segment += 1;
return Generated(pending_t);
```

The endpoint (`Current`) is deferred to a later tick.
`test_pacer_delayed_tick_keeps_generated_frame` verifies x2 emits `Generated(0.5)`
then `Current(1.0)`, and x4 drains `0.25`, `0.5`, `0.75` before `Current`.

#### Endpoint guard (`endpoint_phase`)

For factor > 1, after all interpolation slots for the segment are consumed, the
pacer refuses to emit `Current` while `phase < endpoint_phase` so the endpoint
is not shown prematurely. `endpoint_phase` starts at `1.0` on a fresh segment
and is lowered to `1 / max(factor, 1)` only in the `left_already_shown`
fast-path, letting that segment's endpoint arrive one slot later instead of
waiting the full segment.

#### `Current` emission

The endpoint is emitted once per segment when `latest_arrival` is newer than the
last shown source frame. With `clamp_max <= 1.0` (predictive off or
`next_queued`) it also marks the segment finished. With extrapolation enabled
the segment remains open to allow a bounded extrapolated generated frame past
`t = 1.0`.

#### Limited extrapolation

When `predictive` is on (`self.clamp_max = 1.06`, effective clamp only when no
next frame is queued), the pacer may emit one `Generated` decision for
`t` in `(1.0, clamp_max]` provided:

- factor > 1 and fewer than `factor - 1` generated frames emitted so far,
- `phase > 1.0 + 1e-4` and `phase <= clamp_max + 1e-4`,
- `t = min(phase, clamp_max)` is newer than `last_generated_t + 1e-4`.

This is passed to the framegen engines: CLASSIC `warp_blend` has an explicit
`t > 1.0` prediction path (horizon `(t-1)/0.04`); neural clamps `t` to 1.0 and
VT snaps `t` to the 1/8 grid within `(0, 1)`.

---

## 5. Pending-Slot Queries

### `has_pending_generated() -> bool`

True while the active segment still has un-emitted generated slots:

```rust
if factor <= 1 || segment_finished || generated_in_segment >= factor - 1 {
    return false;
}
if real_pending { return true; }
segment_started && next_gen_index < factor
```

`main` uses this to decide whether it may pop and install the next source
frame: it only pops when `backlogged || !pacer.has_pending_generated()`, so an
active `[A, B]` segment is not overwritten before its interpolated frame has
been shown (unless the capture ring is backlogged, in which case it flushes).

### `force_pending_generated() -> Option<TickDecision>`

```rust
if factor <= 1 || !have_frame || real_pending || !segment_started
   || segment_finished || generated_in_segment >= factor - 1
   || next_gen_index >= factor
{
    return None;
}
let slot = self.next_gen_index;
self.next_gen_index = self.factor;
self.generated_in_segment = self.factor - 1;
self.last_generated_t = f64::from(slot) / f64::from(self.factor);
Some(TickDecision { kind: TickKind::Generated, t: self.last_generated_t })
```

- Immediately consumes **all** remaining interpolation slots of the active
  segment (coalescing them into one emit, returning the **oldest** un-emitted
  slot `t = next_gen_index / factor`).
- Called from `main` when `capture.queue_len() >= 2` (backlogged): instead of
  waiting for the segment clock and letting `SCStream` overflow/drop source
  frames, the pending interpolation is flushed immediately. `main` then
  presents exactly one frame and returns.

---

## 6. Queue-Depth Proportional Clock-Drift Controller

```rust
pub fn adjust_for_queue_depth(&mut self, queue_len: usize)
```

A gentle ±0.5% controller that absorbs small clock drift between the source
frame rate and display refresh before the capture ring needs
`force_pending_generated()`:

| `queue_len` | Action |
|---|---|
| `0` | Consumer slightly too fast → stretch segment by 0.5%: `span = min(span * 1.005, 0.100)` |
| `1` | Neutral band → no change |
| `>= 2` | Consumer slightly too slow → shorten segment by 0.5%: `span = max(span * 0.995, 1/240)` |

No-op when `segment_span <= 1e-5` (no measured interval yet).
`test_pacer_queue_depth_controller_nudges_span` pins the multipliers.

---

## 7. Accessors

| Method | Returns |
|---|---|
| `latest_arrival()` | `latest_arrival` if `have_frame`, else `0.0`. |
| `segment_span()` | `segment_span` if `has_segment()`, else `0.0`. |
| `has_segment()` | `segment_span > 1e-5 && segment_started`. |
| `clamp_max()` | Stored clamp. |
| `output_factor()` | Stored factor (1..=4). |

---

## 8. `flow_math` Reference Helpers

`src/framegen/pacer.rs` also exposes a pure-math module used as the reference
formulas for the shader constants and unit tests:

```rust
pub mod flow_math {
    /// 1D parabolic sub-pixel offset from three costs s1 (left), s0 (center), s2 (right).
    pub fn parabola_sub_pixel(s1: f32, s0: f32, s2: f32) -> f32 {
        let denom = s1 - 2.0 * s0 + s2;
        if denom <= 1e-6 { return 0.0; }
        (0.5 * (s1 - s2) / denom).clamp(-0.5, 0.5)
    }

    /// Occlusion confidence weight from luma difference (ya, yb) and scale tau.
    pub fn occlusion_weight(ya: f32, yb: f32, tau: f32, k: f32) -> f32 {
        (-(ya - yb).abs() / tau.max(1e-4) * k).exp()
    }
}
```

The shader `flow_refine.metal` implements the same parabola formula inline
(guarded by `s0 <= s1 && s0 <= s2`), and `warp_blend.metal` uses the same
exponential luma-difference weighting pattern for photometric confidence.

---

## 9. Cadence Guarantees & Edge Cases

- **One interpolation slot per source interval:** tests assert
  `generated_total + 2 >= fed && generated_total <= fed` for 30 FPS, 31 FPS, and
  jittery 30 FPS (with 130 ms 1% low spikes) simulations using the same
  backlog-flush policy as `main`. For x2 at 30 FPS this yields ~30 real + ~30
  generated ticks per second.
- **Backlog flush coalesces slots:** for x3/x4, `force_pending_generated()`
  emits only the oldest remaining slot and marks the rest consumed; in a
  backlogged stream this reduces output factor temporarily rather than dropping
  source frames.
- **`factor == 1` (`Off`):** no generated decisions; `first_real_pending` makes
  the first tick `Real`; later frames tick `Real` once each (segment marked
  finished); no interpolation or extrapolation.
- **`clamp_max = 1.0` (predictive off):** `next_queued` already forces this;
  with predictive off no extrapolation branch can run, `segment_finished` is set
  when `Current` is emitted or `phase > 1.0`.
- **`t > 1.0` consumers:** only CLASSIC's `warp_blend` extrapolates; NEURAL
  clamps `t` to `1.0`; VT snaps into `(0, 1)` on the 1/8 grid. `FrameGen::generate`
  passes the raw `t` to the selected engine.
- **Clock origin:** `main` passes `self.start_time.elapsed().as_secs_f64()` as
  `now` and `CapturedFrame::timestamp` (seconds since the delegate's
  `Instant::now()`) to `on_source_frame`; both are monotonic steady clocks, but
  they have slightly different origins (capture start vs delegate creation).
  The pacer only uses intervals and relative `now - segment_start`, so the
  origin mismatch is harmless.
- **240 Hz displays:** `test_pacer_x2_240hz_never_doubles_generated_frames`
  verifies x2 over a 30 FPS source emits exactly 30 real/current frames and
  `29..=30` generated frames per second (never doubling generated frames on
  extra ticks).
- **Sleep policy:** `PacerMath` is pure logic; the `Skip` sleep (`1 ms` when
  capture queue is empty) lives in `main`.
