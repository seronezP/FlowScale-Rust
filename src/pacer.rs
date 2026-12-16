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
    have_frame: bool,
    have_shown_source: bool,
    first_real_pending: bool,
    real_pending: bool,
    segment_started: bool,
    segment_finished: bool,
    endpoint_shown: bool,
    segment_discontinuous: bool,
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
            have_frame: false,
            have_shown_source: false,
            first_real_pending: false,
            real_pending: false,
            segment_started: false,
            segment_finished: false,
            endpoint_shown: false,
            segment_discontinuous: false,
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

        self.previous_arrival = self.latest_arrival;
        self.latest_arrival = capture_time;
        self.segment_span = delta;
        self.segment_start = 0.0;
        self.next_gen_index = 1;
        self.last_generated_t = 0.0;
        self.real_pending = true;
        self.segment_started = false;
        self.segment_finished = false;
        self.endpoint_shown = false;
        self.segment_discontinuous = delta > 0.250;
    }

    pub fn tick(&mut self, now: f64) -> TickDecision {
        if !self.have_frame {
            return TickDecision::default();
        }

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

            if self.segment_discontinuous {
                if !self.have_shown_source || self.latest_arrival > self.last_shown_source + 1e-5 {
                    self.last_shown_source = self.latest_arrival;
                    self.have_shown_source = true;
                    self.endpoint_shown = true;
                    self.segment_finished = true;
                    return TickDecision {
                        kind: TickKind::Current,
                        t: 1.0,
                    };
                }
                self.segment_finished = true;
                return TickDecision::default();
            }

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
                self.last_generated_t = 1.0 / f64::from(self.factor);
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

        if phase < 1.0 && self.factor > 1 {
            if self.next_gen_index < self.factor {
                let threshold = (f64::from(self.next_gen_index) - 0.5) / f64::from(self.factor);
                if phase + 1e-4 >= threshold {
                    let nearest_slot = ((phase * f64::from(self.factor) + 0.5).floor() as i32)
                        .clamp(self.next_gen_index, self.factor - 1);
                    self.next_gen_index = nearest_slot + 1;
                    self.last_generated_t = f64::from(nearest_slot) / f64::from(self.factor);
                    return TickDecision {
                        kind: TickKind::Generated,
                        t: self.last_generated_t,
                    };
                }
            }
            return TickDecision::default();
        }

        if !self.endpoint_shown
            && (!self.have_shown_source || self.latest_arrival > self.last_shown_source + 1e-5)
        {
            self.endpoint_shown = true;
            self.last_shown_source = self.latest_arrival;
            self.have_shown_source = true;
            if self.clamp_max <= 1.0 {
                self.segment_finished = true;
            }
            return TickDecision {
                kind: TickKind::Current,
                t: 1.0,
            };
        }

        if self.clamp_max > 1.0 && phase > 1.0 + 1e-4 && phase <= self.clamp_max + 1e-4 {
            let t = phase.min(self.clamp_max);
            if t > self.last_generated_t + 1e-4 {
                self.last_generated_t = t;
                return TickDecision {
                    kind: TickKind::Generated,
                    t,
                };
            }
            return TickDecision::default();
        }

        if self.clamp_max <= 1.0 || phase > self.clamp_max + 1e-4 {
            self.segment_finished = true;
        }
        TickDecision::default()
    }

    pub fn has_segment(&self) -> bool {
        self.segment_span > 1e-5 && self.segment_started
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

    #[test]
    fn test_parabola_subpixel() {
        // Symmetric minimum at center -> offset 0.0
        assert!((flow_math::parabola_sub_pixel(2.0, 1.0, 2.0) - 0.0).abs() < 1e-6);
        // Minimum shifted left
        let sub = flow_math::parabola_sub_pixel(1.2, 1.0, 2.0);
        assert!(sub < 0.0 && sub >= -0.5);
    }
}
