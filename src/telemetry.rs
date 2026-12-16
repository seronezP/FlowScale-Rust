use std::time::{Duration, Instant};

/// Interval between HUD refreshes, in seconds.
const HUD_INTERVAL_SECS: f64 = 0.5;

/// Weight applied to the newest GPU sample when smoothing the generation time.
const GEN_MS_SMOOTHING: f32 = 0.3;

/// Frame counters and HUD formatting for the overlay title text.
pub struct Telemetry {
    last_update: Instant,
    captured_frames: u32,
    presented_real: u32,
    presented_gen: u32,
    gen_time_total: Duration,
    gen_time_samples: u32,
    smoothed_gen_ms: f32,
}

impl Telemetry {
    pub fn new() -> Self {
        Self {
            last_update: Instant::now(),
            captured_frames: 0,
            presented_real: 0,
            presented_gen: 0,
            gen_time_total: Duration::ZERO,
            gen_time_samples: 0,
            smoothed_gen_ms: 0.0,
        }
    }

    pub fn record_capture(&mut self) {
        self.captured_frames += 1;
    }

    pub fn record_real(&mut self) {
        self.presented_real += 1;
    }

    pub fn record_generated(&mut self, gen_duration: Duration) {
        self.presented_gen += 1;
        self.gen_time_total += gen_duration;
        self.gen_time_samples += 1;
    }

    /// Returns a formatted HUD string at most once every 0.5s, or `None` while
    /// the current measurement window is still open.
    pub fn tick_hud(
        &mut self,
        mode_name: &str,
        use_neural: bool,
        quality_name: &str,
        cap_30fps: bool,
        split_screen: bool,
    ) -> Option<String> {
        let elapsed = self.last_update.elapsed().as_secs_f64();
        if elapsed < HUD_INTERVAL_SECS {
            return None;
        }

        let cap_fps = self.captured_frames as f64 / elapsed;
        let total_out = (self.presented_real + self.presented_gen) as f64 / elapsed;
        let gen_fps = self.presented_gen as f64 / elapsed;

        let window_gen_ms = if self.gen_time_samples > 0 {
            (self.gen_time_total.as_secs_f64() * 1000.0 / self.gen_time_samples as f64) as f32
        } else {
            0.0
        };
        self.smoothed_gen_ms = if self.smoothed_gen_ms <= 0.0 {
            window_gen_ms
        } else {
            self.smoothed_gen_ms * (1.0 - GEN_MS_SMOOTHING) + window_gen_ms * GEN_MS_SMOOTHING
        };

        let engine_tag = if use_neural { "NEURAL" } else { "CLASSIC" };
        let cap_tag = if cap_30fps { "30cap" } else { "uncap" };
        let split_tag = if split_screen { " | SPLIT" } else { "" };

        let hud_str = format!(
            "FlowScale [{} | {} | {}] | {}{}\nFPS: {:.1} -> {:.1} (+{:.1} gen) | GPU: {:.1}ms | F6: Overlay | F7: Mode | F8: Engine | F9: Qual | F10: Split | F11: 30cap",
            mode_name,
            engine_tag,
            quality_name,
            cap_tag,
            split_tag,
            cap_fps,
            total_out,
            gen_fps,
            self.smoothed_gen_ms,
        );

        self.captured_frames = 0;
        self.presented_real = 0;
        self.presented_gen = 0;
        self.gen_time_total = Duration::ZERO;
        self.gen_time_samples = 0;
        self.last_update = Instant::now();

        Some(hud_str)
    }
}

impl Default for Telemetry {
    fn default() -> Self {
        Self::new()
    }
}
