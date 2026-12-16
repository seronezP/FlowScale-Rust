use std::time::{Duration, Instant};

use crate::app::settings::EngineKind;

/// Interval between HUD refreshes, in seconds.
const HUD_INTERVAL_SECS: f64 = 0.5;

/// Weight applied to the newest GPU sample when smoothing the generation time.
const GEN_MS_SMOOTHING: f32 = 0.3;

/// Frame counters and HUD formatting for the overlay title text.
pub struct Telemetry {
    last_update: Instant,
    source_frames: u32,
    source_frames_total: u64,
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
            source_frames: 0,
            source_frames_total: 0,
            presented_real: 0,
            presented_gen: 0,
            gen_time_total: Duration::ZERO,
            gen_time_samples: 0,
            smoothed_gen_ms: 0.0,
        }
    }

    /// Syncs the monotonic `SCStream` delivered-frame counter. The HUD source
    /// FPS is based on delivered frames, so it never under-reports when the
    /// render loop is momentarily behind the capture queue.
    pub fn sync_source_frames(&mut self, total: u64) {
        if total > self.source_frames_total {
            let delta = (total - self.source_frames_total).min(u32::MAX as u64) as u32;
            self.source_frames = self.source_frames.saturating_add(delta);
            self.source_frames_total = total;
        }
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
    #[allow(clippy::too_many_arguments)]
    pub fn tick_hud(
        &mut self,
        mode_name: &str,
        engine: EngineKind,
        engine_fallback: bool,
        quality_name: &str,
        cap_30fps: bool,
        split_screen: bool,
        metalfx_active: bool,
    ) -> Option<String> {
        let elapsed = self.last_update.elapsed().as_secs_f64();
        if elapsed < HUD_INTERVAL_SECS {
            return None;
        }

        let cap_fps = self.source_frames as f64 / elapsed;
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

        let engine_tag = engine.badge(engine_fallback);
        let cap_tag = if cap_30fps { "30cap" } else { "uncap" };
        let split_tag = if split_screen { " | SPLIT" } else { "" };
        let mfx_tag = if metalfx_active { " | MFX" } else { "" };

        let hud_str = format!(
            "FlowScale [{} | {} | {}{}] | {}{}\nFPS: {:.1} -> {:.1} (+{:.1} gen) | GPU: {:.1}ms | F6: Overlay | F7: Mode | F8: Engine | F9: Qual | F10: Split | F11: 30cap",
            mode_name,
            engine_tag,
            quality_name,
            mfx_tag,
            cap_tag,
            split_tag,
            cap_fps,
            total_out,
            gen_fps,
            self.smoothed_gen_ms,
        );

        self.source_frames = 0;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_source_fps_counter_uses_delivered_deltas() {
        let mut stats = Telemetry::new();
        stats.sync_source_frames(10);
        assert_eq!(stats.source_frames, 10);
        // Re-syncing the same monotonic total must not double count.
        stats.sync_source_frames(10);
        assert_eq!(stats.source_frames, 10);
        stats.sync_source_frames(17);
        assert_eq!(stats.source_frames, 17);
        // An older total is ignored rather than subtracting frames.
        stats.sync_source_frames(12);
        assert_eq!(stats.source_frames, 17);
    }

    #[test]
    fn test_hud_engine_badge_shows_vt_fallback_marker() {
        let mut stats = Telemetry::new();
        stats.last_update = Instant::now() - Duration::from_secs(1);
        let hud = stats
            .tick_hud(
                "x2",
                EngineKind::Vt,
                true,
                "Performance",
                false,
                false,
                false,
            )
            .expect("hud due");
        assert!(
            hud.contains("[x2 | VT* | Performance]"),
            "expected VT* fallback badge in HUD, got: {hud}"
        );

        stats.last_update = Instant::now() - Duration::from_secs(1);
        let hud = stats
            .tick_hud(
                "x2",
                EngineKind::Vt,
                false,
                "Performance",
                false,
                false,
                false,
            )
            .expect("hud due");
        assert!(
            hud.contains("[x2 | VT | Performance]"),
            "expected VT badge in HUD, got: {hud}"
        );
    }
}
