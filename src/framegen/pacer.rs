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

impl Default for TickDecision {
    fn default() -> Self {
        Self {
            kind: TickKind::Skip,
            t: 0.0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct PacerMath {
    previous_arrival: f64,
    latest_arrival: f64,
    segment_start: f64,
    segment_span: f64,
    clamp_max: f64,
    factor: i32,
    last_generated_t: f64,
    last_shown_source: f64,
    next_gen_index: i32,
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

impl PacerMath {
    pub fn new(clamp_max: f64, output_factor: i32) -> Self {
        Self {
            previous_arrival: 0.0,
            latest_arrival: 0.0,
            segment_start: 0.0,
            segment_span: 0.0,
            clamp_max: clamp_max.clamp(1.0, 1.08),
            factor: output_factor.clamp(1, 4),
            last_generated_t: 0.0,
            last_shown_source: 0.0,
            next_gen_index: 1,
            generated_in_segment: 0,
            have_frame: false,
            have_shown_source: false,
            first_real_pending: false,
            real_pending: false,
            segment_started: false,
            segment_finished: false,
            endpoint_shown: false,
            endpoint_phase: 1.0,
        }
    }

    pub fn on_source_frame(&mut self, capture_time: f64) {
        if !capture_time.is_finite() {
            return;
        }

        if !self.have_frame {
            self.latest_arrival = capture_time;
            self.have_frame = true;
            self.first_real_pending = self.factor == 1;
            return;
        }

        let delta = capture_time - self.latest_arrival;
        if delta <= 1e-5 {
            return;
        }

        // Smooth the pacing interval with an EMA so a momentary 1% low spike
        // in the source framerate cannot stall or skip generated slots. The raw
        // delta is clamped around the current estimate before blending, and on
        // the very first interval it seeds the estimate directly.
        const MIN_SPAN: f64 = 1.0 / 240.0;
        const MAX_SPAN: f64 = 0.100;
        let clamped_delta = if self.segment_span > 1e-5 {
            delta.clamp(self.segment_span * 0.5, self.segment_span * 2.0)
        } else {
            delta
        };
        let clamped_delta = clamped_delta.clamp(MIN_SPAN, MAX_SPAN);
        self.segment_span = if self.segment_span > 1e-5 {
            0.85 * self.segment_span + 0.15 * clamped_delta
        } else {
            clamped_delta
        };

        self.previous_arrival = self.latest_arrival;
        self.latest_arrival = capture_time;
        self.segment_start = 0.0;
        self.next_gen_index = 1;
        self.generated_in_segment = 0;
        self.last_generated_t = 0.0;
        self.real_pending = true;
        self.segment_started = false;
        self.segment_finished = false;
        self.endpoint_shown = false;
        self.endpoint_phase = 1.0;
    }

    pub fn tick(&mut self, now: f64) -> TickDecision {
        self.tick_with_next_available(now, false)
    }

    /// Like [`tick`](Self::tick) but tells the pacer whether a queued next source
    /// frame is already available. When it is, extrapolation is clamped to `t <= 1.0`
    /// so the pacer shows the endpoint instead of inventing predicted frames.
    pub fn tick_with_next_available(&mut self, now: f64, next_queued: bool) -> TickDecision {
        if !self.have_frame {
            return TickDecision::default();
        }
        let clamp_max = if next_queued { 1.0 } else { self.clamp_max };

        if self.first_real_pending {
            self.first_real_pending = false;
            self.last_shown_source = self.latest_arrival;
            self.have_shown_source = true;
            return TickDecision {
                kind: TickKind::Real,
                t: 0.0,
            };
        }

        if self.real_pending {
            self.real_pending = false;
            self.segment_start = now;
            self.segment_started = true;

            if self.factor <= 1 {
                self.last_shown_source = self.latest_arrival;
                self.have_shown_source = true;
                self.segment_finished = true;
                return TickDecision {
                    kind: TickKind::Real,
                    t: 0.0,
                };
            }

            let left_already_shown =
                self.have_shown_source && self.previous_arrival <= self.last_shown_source + 1e-5;

            if !left_already_shown {
                self.last_shown_source = self.previous_arrival;
                self.have_shown_source = true;
                return TickDecision {
                    kind: TickKind::Real,
                    t: 0.0,
                };
            } else {
                // Previous frame was already shown as Current at the end of the prior segment;
                // emit the first interpolated frame immediately so 60Hz VSync never wastes a tick.
                self.next_gen_index = 2.min(self.factor);
                self.generated_in_segment = 1;
                self.last_generated_t = 1.0 / f64::from(self.factor);
                // The left endpoint is already on screen, so the matching endpoint
                // (right frame) should be allowed one slot later instead of waiting
                // the full segment (which used to skip ticks and halve the cadence).
                self.endpoint_phase = 1.0 / f64::from(self.factor.max(1));
                return TickDecision {
                    kind: TickKind::Generated,
                    t: self.last_generated_t,
                };
            }
        }

        if self.segment_finished || !self.segment_started || self.segment_span <= 1e-5 {
            return TickDecision::default();
        }

        let phase = (now - self.segment_start) / self.segment_span;
        if phase <= 0.0 {
            return TickDecision::default();
        }

        if self.factor > 1
            && !self.endpoint_shown
            && self.generated_in_segment < self.factor - 1
            && self.next_gen_index < self.factor
        {
            if phase < 1.0 {
                let threshold = (f64::from(self.next_gen_index) - 0.5) / f64::from(self.factor);
                if phase + 1e-4 >= threshold {
                    let nearest_slot = ((phase * f64::from(self.factor) + 0.5).floor() as i32)
                        .clamp(self.next_gen_index, self.factor - 1);
                    self.next_gen_index = nearest_slot + 1;
                    self.generated_in_segment += 1;
                    self.last_generated_t = f64::from(nearest_slot) / f64::from(self.factor);
                    return TickDecision {
                        kind: TickKind::Generated,
                        t: self.last_generated_t,
                    };
                }
                return TickDecision::default();
            }

            // `phase` already crossed 1.0 before this tick could run: the caller
            // blocked on `CAMetalLayer::nextDrawable()` (VSync + `maximumDrawableCount(2)`)
            // or on GPU execution (CLASSIC + Quality + Lanczos-3) for longer than the
            // whole source segment. The pending interpolated frames must NOT be dropped
            // (that produced `+0.0 gen` at ~30 FPS source rate); emit the oldest pending
            // slot first and let the endpoint (`Current`) wait for a later tick.
            let pending_t = f64::from(self.next_gen_index) / f64::from(self.factor);
            self.next_gen_index += 1;
            self.generated_in_segment += 1;
            self.last_generated_t = pending_t;
            return TickDecision {
                kind: TickKind::Generated,
                t: pending_t,
            };
        }

        if self.factor > 1 && phase < self.endpoint_phase {
            // All interpolation slots for this segment were already emitted;
            // wait for the endpoint instead of showing `Current` early.
            return TickDecision::default();
        }

        if !self.endpoint_shown
            && (!self.have_shown_source || self.latest_arrival > self.last_shown_source + 1e-5)
        {
            self.endpoint_shown = true;
            self.last_shown_source = self.latest_arrival;
            self.have_shown_source = true;
            if clamp_max <= 1.0 {
                self.segment_finished = true;
            }
            return TickDecision {
                kind: TickKind::Current,
                t: 1.0,
            };
        }

        if clamp_max > 1.0
            && self.factor > 1
            && self.generated_in_segment < self.factor - 1
            && phase > 1.0 + 1e-4
            && phase <= clamp_max + 1e-4
        {
            let t = phase.min(clamp_max);
            if t > self.last_generated_t + 1e-4 {
                self.generated_in_segment += 1;
                self.last_generated_t = t;
                return TickDecision {
                    kind: TickKind::Generated,
                    t,
                };
            }
            return TickDecision::default();
        }

        if clamp_max <= 1.0 || phase > clamp_max + 1e-4 {
            self.segment_finished = true;
        }
        TickDecision::default()
    }

    pub fn has_segment(&self) -> bool {
        self.segment_span > 1e-5 && self.segment_started
    }

    /// True while the active `[A, B]` segment still has un-emitted generated
    /// slots. `main` uses this to avoid popping the next captured frame (and
    /// resetting the segment) before its interpolated frame has been shown.
    pub fn has_pending_generated(&self) -> bool {
        if self.factor <= 1
            || self.segment_finished
            || self.generated_in_segment >= self.factor - 1
        {
            return false;
        }
        if self.real_pending {
            return true;
        }
        self.segment_started && self.next_gen_index < self.factor
    }

    /// Immediately consumes all remaining interpolation slots of the active
    /// segment and returns its oldest un-emitted `Generated` decision. Used by
    /// the driver when the capture ring already holds the next source frame:
    /// waiting for the segment clock would let `SCStream` overflow and drop
    /// source frames, so the pending interpolation is flushed right away.
    /// Remaining slots of the same segment are coalesced into this one emit.
    pub fn force_pending_generated(&mut self) -> Option<TickDecision> {
        if self.factor <= 1
            || !self.have_frame
            || self.real_pending
            || !self.segment_started
            || self.segment_finished
            || self.generated_in_segment >= self.factor - 1
            || self.next_gen_index >= self.factor
        {
            return None;
        }
        let slot = self.next_gen_index;
        self.next_gen_index = self.factor;
        self.generated_in_segment = self.factor - 1;
        self.last_generated_t = f64::from(slot) / f64::from(self.factor);
        Some(TickDecision {
            kind: TickKind::Generated,
            t: self.last_generated_t,
        })
    }

    /// Gentle queue-depth proportional controller that absorbs small clock
    /// drift between the source frame rate and display refresh before the
    /// capture ring needs `force_pending_generated()`.
    pub fn adjust_for_queue_depth(&mut self, queue_len: usize) {
        if self.segment_span <= 1e-5 {
            return;
        }
        const MIN_SPAN: f64 = 1.0 / 240.0;
        const MAX_SPAN: f64 = 0.100;
        if queue_len == 0 {
            // Consumer slightly too fast: stretch the segment by 0.5%.
            self.segment_span = (self.segment_span * 1.005).min(MAX_SPAN);
        } else if queue_len >= 2 {
            // Consumer slightly too slow: shorten the segment by 0.5%.
            self.segment_span = (self.segment_span * 0.995).max(MIN_SPAN);
        }
    }

    pub fn latest_arrival(&self) -> f64 {
        if self.have_frame {
            self.latest_arrival
        } else {
            0.0
        }
    }

    pub fn segment_span(&self) -> f64 {
        if self.has_segment() {
            self.segment_span
        } else {
            0.0
        }
    }

    pub fn clamp_max(&self) -> f64 {
        self.clamp_max
    }

    pub fn output_factor(&self) -> i32 {
        self.factor
    }
}

/// Reference optical flow math for validating constants and formulas
pub mod flow_math {
    pub fn parabola_sub_pixel(s1: f32, s0: f32, s2: f32) -> f32 {
        let denom = s1 - 2.0 * s0 + s2;
        if denom <= 1e-6 {
            return 0.0;
        }
        (0.5 * (s1 - s2) / denom).clamp(-0.5, 0.5)
    }

    pub fn occlusion_weight(ya: f32, yb: f32, tau: f32, k: f32) -> f32 {
        (-(ya - yb).abs() / tau.max(1e-4) * k).exp()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pacer_x2_cadence() {
        let mut pacer = PacerMath::new(1.0, 2);
        // First frame: pair not yet assembled -> Skip
        pacer.on_source_frame(0.0);
        assert_eq!(pacer.tick(0.0).kind, TickKind::Skip);

        // Second frame after 16.67 ms (60 FPS -> 120 FPS)
        let dt = 1.0 / 60.0;
        pacer.on_source_frame(dt);

        // Start of segment: show left real frame (t = 0.0)
        let d0 = pacer.tick(dt);
        assert_eq!(d0.kind, TickKind::Real);
        assert!((d0.t - 0.0).abs() < 1e-6);

        // Middle of segment: generate intermediate frame (t = 0.5)
        let d1 = pacer.tick(dt + dt * 0.5);
        assert_eq!(d1.kind, TickKind::Generated);
        assert!((d1.t - 0.5).abs() < 1e-6);

        // End of segment: show right real frame (t = 1.0)
        let d2 = pacer.tick(dt + dt);
        assert_eq!(d2.kind, TickKind::Current);
        assert!((d2.t - 1.0).abs() < 1e-6);

        // Third frame arrives: left frame was already shown as Current,
        // so it must immediately emit Generated(0.5) without skipping a VSync tick
        pacer.on_source_frame(dt * 2.0);
        let d3 = pacer.tick(dt * 2.0);
        assert_eq!(d3.kind, TickKind::Generated);
        assert!((d3.t - 0.5).abs() < 1e-6);
    }

    /// A late `tick(now)` (phase already >= 1.0 because the renderer blocked on
    /// `nextDrawable()` / GPU work) must still emit the pending generated frame
    /// instead of dropping it and jumping straight to `Current` (`+0.0 gen`).
    #[test]
    fn test_pacer_delayed_tick_keeps_generated_frame() {
        let dt = 1.0 / 60.0;

        // x2: one pending intermediate slot.
        let mut pacer = PacerMath::new(1.0, 2);
        pacer.on_source_frame(0.0);
        pacer.on_source_frame(dt);
        assert_eq!(pacer.tick(dt).kind, TickKind::Real);

        // Delayed tick: phase = 1.5 -> would previously return Current (0 gen frames).
        let late = pacer.tick(dt + dt * 1.5);
        assert_eq!(
            late.kind,
            TickKind::Generated,
            "a late tick must not drop the pending generated frame"
        );
        assert!((late.t - 0.5).abs() < 1e-6);

        // The endpoint is only shown on the following tick.
        let endpoint = pacer.tick(dt + dt * 1.6);
        assert_eq!(endpoint.kind, TickKind::Current);
        assert!((endpoint.t - 1.0).abs() < 1e-6);

        // x4: all three pending slots are drained one per tick before `Current`.
        let mut pacer = PacerMath::new(1.0, 4);
        pacer.on_source_frame(0.0);
        pacer.on_source_frame(dt);
        assert_eq!(pacer.tick(dt).kind, TickKind::Real);
        for (i, expected_t) in [0.25f64, 0.5, 0.75].into_iter().enumerate() {
            let d = pacer.tick(dt + dt * 2.0 + dt * 0.01 * i as f64);
            assert_eq!(d.kind, TickKind::Generated);
            assert!((d.t - expected_t).abs() < 1e-6);
        }
        let endpoint = pacer.tick(dt + dt * 2.5);
        assert_eq!(endpoint.kind, TickKind::Current);
        assert!((endpoint.t - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_parabola_subpixel() {
        // Symmetric minimum at center -> offset 0.0
        assert!((flow_math::parabola_sub_pixel(2.0, 1.0, 2.0) - 0.0).abs() < 1e-6);
        // Minimum shifted left
        let sub = flow_math::parabola_sub_pixel(1.2, 1.0, 2.0);
        assert!((-0.5..0.0).contains(&sub));
    }

    /// Builds deterministic 3-second blocks of 90 source frame timestamps
    /// (jittery ~30 FPS, sum of intervals exactly 3 s) with one 130 ms 1% low
    /// spike per block.
    fn jittery_30fps_timestamps(blocks: usize) -> Vec<f64> {
        let mut times = vec![0.0];
        let mut t = 0.0;
        let block_len = 90usize;
        for block in 0..blocks {
            let spike_idx = 37 + (block * 17) % 20;
            let mut weights = vec![0.0f64; block_len];
            for (i, w) in weights.iter_mut().enumerate() {
                let h = ((i as u32 + 1)
                    .wrapping_mul(2654435761)
                    .wrapping_add(block as u32 * 40503)
                    >> 8) as f64
                    / 16_777_215.0;
                *w = 0.70 + 0.60 * h;
            }
            let sum: f64 = weights.iter().sum();
            for (i, w) in weights.iter().enumerate() {
                let d = if i == spike_idx {
                    0.130
                } else {
                    w / sum * (3.0 - 0.130)
                };
                t += d;
                times.push(t);
            }
        }
        times
    }

    /// Runs the main-loop policy (3-frame ring + backlog flush when `>= 2`
    /// frames are queued) against a synthetic source timestamp stream and
    /// display ticks at 60 Hz. Returns per-second counts of
    /// `[real+current, generated, skipped]` plus the number of fed source frames.
    fn simulate_x2(
        src_times: &[f64],
        seconds: usize,
    ) -> (Vec<usize>, Vec<usize>, Vec<usize>, usize) {
        let mut pacer = PacerMath::new(1.06, 2);
        let mut queue: std::collections::VecDeque<f64> = std::collections::VecDeque::new();
        let mut next_src = 0usize;
        let mut display_t = 0.0f64;
        let display_dt = 1.0 / 60.0;

        let mut real_per_sec = vec![0usize; seconds];
        let mut gen_per_sec = vec![0usize; seconds];
        let mut skip_per_sec = vec![0usize; seconds];
        let mut fed_count = 0usize;
        let mut count = |decision: TickDecision, sec: usize| match decision.kind {
            TickKind::Real | TickKind::Current => real_per_sec[sec] += 1,
            TickKind::Generated => gen_per_sec[sec] += 1,
            TickKind::Skip => skip_per_sec[sec] += 1,
        };

        while display_t < seconds as f64 {
            while next_src < src_times.len() && src_times[next_src] <= display_t + 1e-9 {
                if queue.len() >= 3 {
                    queue.pop_front();
                }
                queue.push_back(src_times[next_src]);
                next_src += 1;
            }

            let sec = (display_t.floor() as usize).min(seconds - 1);
            let backlogged = queue.len() >= 2;
            if backlogged {
                if let Some(decision) = pacer.force_pending_generated() {
                    count(decision, sec);
                }
            }

            let pending_generated = pacer.has_pending_generated();
            if backlogged || !pending_generated {
                if let Some(ts) = queue.pop_front() {
                    pacer.on_source_frame(ts);
                    fed_count += 1;
                }
            }

            let decision = pacer.tick_with_next_available(display_t, !queue.is_empty());
            count(decision, sec);
            display_t += display_dt;
        }
        (real_per_sec, gen_per_sec, skip_per_sec, fed_count)
    }

    #[test]
    fn test_pacer_force_pending_generated_flushes_immediately() {
        let span = 1.0 / 30.0;
        let mut pacer = PacerMath::new(1.06, 2);
        pacer.on_source_frame(0.0);
        pacer.on_source_frame(span);
        assert_eq!(pacer.tick(span).kind, TickKind::Real);
        assert!(pacer.has_pending_generated());

        // Backlogged: emit the interpolation right away instead of waiting for
        // the segment clock to reach the slot threshold.
        let forced = pacer
            .force_pending_generated()
            .expect("pending generated slot must be emit-able immediately");
        assert_eq!(forced.kind, TickKind::Generated);
        assert!((forced.t - 0.5).abs() < 1e-6);
        assert!(!pacer.has_pending_generated());

        // A tick at the same instant must not duplicate the generated frame.
        let same_instant = pacer.tick_with_next_available(span, true);
        assert_ne!(same_instant.kind, TickKind::Generated);

        // The endpoint still arrives at the end of the segment.
        let endpoint = pacer.tick_with_next_available(span + span, true);
        assert_eq!(endpoint.kind, TickKind::Current);
        assert!((endpoint.t - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_pacer_31fps_x2_backlog_keeps_output_cadence() {
        let seconds = 8usize;
        let mut src_times = Vec::new();
        for i in 0..=(seconds * 31) {
            src_times.push(i as f64 / 31.0);
        }
        let (real, gen, skip, fed) = simulate_x2(&src_times, seconds);
        let measured = seconds - 1;
        let real_avg = real[1..].iter().sum::<usize>() as f64 / measured as f64;
        let gen_avg = gen[1..].iter().sum::<usize>() as f64 / measured as f64;
        assert!(
            (real_avg - 31.0).abs() < 1.5,
            "31 FPS source: real average {:.2}/s (per sec: {:?})",
            real_avg,
            real
        );
        assert!(
            (gen_avg - 31.0).abs() < 1.5,
            "31 FPS source: generated average {:.2}/s (per sec: {:?})",
            gen_avg,
            gen
        );
        assert!(
            skip.iter().sum::<usize>() <= seconds,
            "backlog flush should not stall: skips = {:?}",
            skip
        );
        // Every source interval (minus priming and at most one trailing segment)
        // must yield one generated frame: ~31 in -> ~31 real + ~31 generated out.
        let gen_total: usize = gen.iter().sum();
        assert!(
            gen_total + 2 >= fed && gen_total <= fed,
            "one generated frame per source interval (gen={}, fed={})",
            gen_total,
            fed
        );
    }

    #[test]
    fn test_pacer_x2_steady_30fps_stream() {
        let seconds = 6usize;
        let mut src_times = Vec::new();
        for i in 0..=(seconds * 30) {
            src_times.push(i as f64 / 30.0);
        }
        let (real, gen, skip, fed) = simulate_x2(&src_times, seconds);
        for sec in 1..seconds - 1 {
            assert!(
                (29..=31).contains(&real[sec]),
                "second {}: real ticks {} (want ~30)",
                sec,
                real[sec]
            );
            assert!(
                (29..=31).contains(&gen[sec]),
                "second {}: generated ticks {} (want ~30)",
                sec,
                gen[sec]
            );
            assert!(
                skip[sec] <= 1,
                "second {}: unexpected {} skipped display ticks",
                sec,
                skip[sec]
            );
        }
        let total_gen: usize = gen.iter().sum();
        // One source frame only primes the pacer (no segment), and at most one
        // final segment may still be awaiting its generated tick at the cutoff.
        assert!(
            total_gen + 2 >= fed && total_gen <= fed,
            "every completed source interval must emit a Generated frame (gen={}, fed={})",
            total_gen,
            fed
        );
    }

    #[test]
    fn test_pacer_jittery_30fps_x2_simulation() {
        let seconds = 12usize;
        let src_times = jittery_30fps_timestamps(seconds / 3);
        let (real, gen, skip, fed) = simulate_x2(&src_times, seconds);

        // Skip the first second (startup warm-up); every other second must hold
        // the x2 cadence (~30 real + ~30 generated ticks) even across jitter and
        // 130 ms 1% low frametime spikes.
        for sec in 1..seconds {
            assert!(
                (27..=33).contains(&real[sec]),
                "second {}: real ticks {} (want ~30)",
                sec,
                real[sec]
            );
            assert!(
                (27..=33).contains(&gen[sec]),
                "second {}: generated ticks {} (want ~30)",
                sec,
                gen[sec]
            );
        }

        let measured = seconds - 1;
        let real_avg = real[1..].iter().sum::<usize>() as f64 / measured as f64;
        let gen_avg = gen[1..].iter().sum::<usize>() as f64 / measured as f64;
        assert!(
            (real_avg - 30.0).abs() < 1.5,
            "real average {:.2}/s not ~30/s (per sec: {:?})",
            real_avg,
            real
        );
        assert!(
            (gen_avg - 30.0).abs() < 1.5,
            "generated average {:.2}/s not ~30/s (per sec: {:?})",
            gen_avg,
            gen
        );

        let gen_total: usize = gen.iter().sum();
        assert!(
            gen_total + 2 >= fed && gen_total <= fed,
            "every completed source interval must emit a Generated frame (gen={}, fed={})",
            gen_total,
            fed
        );
        assert!(
            skip.iter().sum::<usize>() <= seconds * 2,
            "spikes must not cause prolonged stalling: skips per sec = {:?}",
            skip
        );
    }

    #[test]
    fn test_pacer_no_generated_beyond_segment_cap() {
        let span = 1.0 / 30.0;
        let run_to_current = |pacer: &mut PacerMath| {
            pacer.on_source_frame(0.0);
            pacer.on_source_frame(span);
            assert_eq!(pacer.tick(span).kind, TickKind::Real);
            assert!(pacer.has_pending_generated());
            let mid = pacer.tick(span + span * 0.5);
            assert_eq!(mid.kind, TickKind::Generated);
            assert!((mid.t - 0.5).abs() < 1e-6);
            assert!(!pacer.has_pending_generated());
            let end = pacer.tick(span + span);
            assert_eq!(end.kind, TickKind::Current);
            assert!((end.t - 1.0).abs() < 1e-6);
        };

        // x2 has a strict cap of 1 generated frame per segment. Once that slot
        // is consumed, neither predictive extrapolation nor a queued next frame
        // may emit another Generated frame until a new source frame arrives.
        for queued_next in [false, true] {
            let mut pacer = PacerMath::new(1.06, 2);
            run_to_current(&mut pacer);
            let after_cap = pacer.tick_with_next_available(span + span * 1.03, queued_next);
            assert!(
                !matches!(after_cap.kind, TickKind::Generated),
                "x2 segment already emitted its generated slot; got {:?}",
                after_cap
            );
        }
    }

    #[test]
    fn test_pacer_queue_depth_controller_nudges_span() {
        let span = 1.0 / 30.0;
        let mut fast = PacerMath::new(1.06, 2);
        fast.on_source_frame(0.0);
        fast.on_source_frame(span);
        let base = fast.segment_span;
        fast.adjust_for_queue_depth(0);
        assert!((fast.segment_span - base * 1.005).abs() < 1e-9);

        let mut slow = PacerMath::new(1.06, 2);
        slow.on_source_frame(0.0);
        slow.on_source_frame(span);
        let base = slow.segment_span;
        slow.adjust_for_queue_depth(2);
        assert!((slow.segment_span - base * 0.995).abs() < 1e-9);

        // Queue depth 1 is the neutral band: no nudge.
        slow.adjust_for_queue_depth(1);
        assert!((slow.segment_span - base * 0.995).abs() < 1e-9);
    }

    #[test]
    fn test_pacer_x2_240hz_never_doubles_generated_frames() {
        let mut pacer = PacerMath::new(1.06, 2);
        let source_span = 1.0 / 30.0;
        let tick_dt = 1.0 / 240.0;
        let mut next_source = 0usize;
        let mut real = 0usize;
        let mut generated = 0usize;

        for tick_index in 1..=240 {
            let now = tick_index as f64 * tick_dt;
            while (next_source as f64) * source_span <= now + 1e-9 {
                pacer.on_source_frame((next_source as f64) * source_span);
                next_source += 1;
            }
            match pacer.tick(now).kind {
                TickKind::Real | TickKind::Current => real += 1,
                TickKind::Generated => generated += 1,
                TickKind::Skip => {}
            }
        }

        assert_eq!(real, 30, "one real/current frame per 30 FPS source frame");
        assert!(
            generated <= 30,
            "x2 must emit at most 30 generated frames per second, got {}",
            generated
        );
        assert!(
            generated >= 29,
            "x2 should emit one generated frame per source interval, got {}",
            generated
        );
    }
}
