//! Exact integer tick clock, broadcast frame rates, SMPTE timecode, audio sample alignment, and time-remapping curves.

use serde::{Deserialize, Serialize};
use std::ops::{Add, AddAssign, Sub, SubAssign};
use thiserror::Error;

/// Exact integer ticks per second (254,016,000,000).
/// Divisible evenly by 24, 25, 30, 48, 50, 60, 120, 24000/1001, 30000/1001, 60000/1001,
/// and audio sample rates 44.1 kHz, 48 kHz, 96 kHz, and 192 kHz.
pub const TICKS_PER_SECOND: i64 = 254_016_000_000;

#[derive(Debug, Error)]
pub enum TimeError {
    #[error("Invalid frame rate {num}/{den}")]
    InvalidFrameRate { num: u32, den: u32 },
    #[error("Invalid timecode string: {0}")]
    InvalidTimecode(String),
}

/// Exact media/timeline timestamp in integer ticks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize)]
pub struct Tick(pub i64);

impl Tick {
    pub const ZERO: Self = Self(0);

    pub fn from_seconds(secs: f64) -> Self {
        Self((secs * TICKS_PER_SECOND as f64).round() as i64)
    }

    pub fn to_seconds(self) -> f64 {
        self.0 as f64 / TICKS_PER_SECOND as f64
    }

    /// Rounded conversion from integer audio samples at `sample_rate` Hz to `Tick`.
    pub fn from_samples(samples: i64, sample_rate: u32) -> Self {
        if sample_rate == 0 {
            return Self::ZERO;
        }
        let r = sample_rate as i128;
        let num = samples as i128 * TICKS_PER_SECOND as i128;
        let ticks = if num >= 0 { (num + r / 2) / r } else { (num - r / 2) / r };
        Self(ticks as i64)
    }

    /// Rounded conversion from `Tick` to integer audio sample index at `sample_rate` Hz.
    pub fn to_samples(self, sample_rate: u32) -> i64 {
        if sample_rate == 0 {
            return 0;
        }
        let tps = TICKS_PER_SECOND as i128;
        let num = self.0 as i128 * sample_rate as i128;
        (if num >= 0 { (num + tps / 2) / tps } else { (num - tps / 2) / tps }) as i64
    }

    pub fn abs(self) -> Self {
        Self(self.0.abs())
    }

    pub fn max(self, other: Self) -> Self {
        Self(self.0.max(other.0))
    }

    pub fn min(self, other: Self) -> Self {
        Self(self.0.min(other.0))
    }

    pub fn clamp(self, lo: Self, hi: Self) -> Self {
        Self(self.0.clamp(lo.0, hi.0))
    }
}

impl Add for Tick {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self(self.0.saturating_add(rhs.0))
    }
}

impl AddAssign for Tick {
    fn add_assign(&mut self, rhs: Self) {
        self.0 = self.0.saturating_add(rhs.0);
    }
}

impl Sub for Tick {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self(self.0.saturating_sub(rhs.0))
    }
}

impl SubAssign for Tick {
    fn sub_assign(&mut self, rhs: Self) {
        self.0 = self.0.saturating_sub(rhs.0);
    }
}

/// Rational frame rate with optional drop-frame display flag.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrameRate {
    pub num: u32,
    pub den: u32,
    pub drop_frame: bool,
}

impl FrameRate {
    pub const FPS_23_976: Self = Self { num: 24000, den: 1001, drop_frame: false };
    pub const FPS_24: Self = Self { num: 24, den: 1, drop_frame: false };
    pub const FPS_25: Self = Self { num: 25, den: 1, drop_frame: false };
    pub const FPS_29_97_NDF: Self = Self { num: 30000, den: 1001, drop_frame: false };
    pub const FPS_29_97_DF: Self = Self { num: 30000, den: 1001, drop_frame: true };
    pub const FPS_30: Self = Self { num: 30, den: 1, drop_frame: false };
    pub const FPS_50: Self = Self { num: 50, den: 1, drop_frame: false };
    pub const FPS_59_94_DF: Self = Self { num: 60000, den: 1001, drop_frame: true };
    pub const FPS_60: Self = Self { num: 60, den: 1, drop_frame: false };
    pub const FPS_120: Self = Self { num: 120, den: 1, drop_frame: false };
    pub const FPS_240: Self = Self { num: 240, den: 1, drop_frame: false };

    pub fn new(num: u32, den: u32, drop_frame: bool) -> Result<Self, TimeError> {
        if num == 0 || den == 0 {
            return Err(TimeError::InvalidFrameRate { num, den });
        }
        Ok(Self { num, den, drop_frame })
    }

    pub fn as_f64(self) -> f64 {
        self.num as f64 / self.den as f64
    }

    /// Ticks per single frame (rounded for exotic rates, exact for standard broadcast rates).
    pub fn frame_duration_ticks(self) -> i64 {
        let num = self.num.max(1) as i128;
        let den = self.den.max(1) as i128;
        ((TICKS_PER_SECOND as i128 * den + num / 2) / num) as i64
    }

    /// Drift-free exact rational frame index -> Tick conversion (avoids compounding truncation error).
    pub fn frame_to_tick(self, frame: i64) -> Tick {
        let num = self.num.max(1) as i128;
        let den = self.den.max(1) as i128;
        let exact = frame as i128 * TICKS_PER_SECOND as i128 * den;
        let ticks = if exact >= 0 { (exact + num / 2) / num } else { (exact - num / 2) / num };
        Tick(ticks as i64)
    }

    pub fn tick_to_frame_floor(self, tick: Tick) -> i64 {
        let num = self.num.max(1) as i128;
        let den = self.den.max(1) as i128;
        let unit = TICKS_PER_SECOND as i128 * den;
        (tick.0 as i128 * num).div_euclid(unit) as i64
    }

    pub fn tick_to_frame_round(self, tick: Tick) -> i64 {
        let num = self.num.max(1) as i128;
        let den = self.den.max(1) as i128;
        let unit = TICKS_PER_SECOND as i128 * den;
        let scaled = tick.0 as i128 * num;
        if scaled >= 0 {
            ((scaled + unit / 2) / unit) as i64
        } else {
            -(((-scaled) + unit / 2) / unit) as i64
        }
    }

    pub fn snap_to_frame(self, tick: Tick) -> Tick {
        self.frame_to_tick(self.tick_to_frame_round(tick))
    }

    /// Format SMPTE timecode (supports non-drop-frame and 29.97/59.94 drop-frame).
    pub fn format_timecode(self, tick: Tick) -> String {
        let sign = if tick.0 < 0 { "-" } else { "" };
        let total_frames = self.tick_to_frame_round(tick.abs());
        let nominal_fps = ((self.num as f64 / self.den as f64).round() as i64).max(1);

        if self.drop_frame && (nominal_fps == 30 || nominal_fps == 60) {
            let drop = if nominal_fps == 60 { 4 } else { 2 };
            let frames_per_10_min = nominal_fps * 600 - drop * 9;
            let frames_per_min = nominal_fps * 60 - drop;
            let d = total_frames / frames_per_10_min;
            let m = total_frames % frames_per_10_min;
            let mut adj = total_frames + drop * 9 * d;
            if m >= nominal_fps * 60 {
                adj += drop * ((m - nominal_fps * 60) / frames_per_min + 1);
            }
            let ff = adj % nominal_fps;
            let ss = (adj / nominal_fps) % 60;
            let mm = (adj / (nominal_fps * 60)) % 60;
            let hh = adj / (nominal_fps * 3600);
            format!("{sign}{hh:02}:{mm:02}:{ss:02};{ff:02}")
        } else {
            let ff = total_frames % nominal_fps;
            let ss = (total_frames / nominal_fps) % 60;
            let mm = (total_frames / (nominal_fps * 60)) % 60;
            let hh = total_frames / (nominal_fps * 3600);
            format!("{sign}{hh:02}:{mm:02}:{ss:02}:{ff:02}")
        }
    }

    /// Parse SMPTE timecode `HH:MM:SS:FF` or `HH:MM:SS;FF` with strict field validation.
    pub fn parse_timecode(self, tc: &str) -> Result<Tick, TimeError> {
        let trimmed = tc.trim();
        let (neg, body) = if let Some(rest) = trimmed.strip_prefix('-') {
            (true, rest)
        } else {
            (false, trimmed)
        };
        let parts: Vec<&str> = body.split([':', ';']).collect();
        if parts.len() != 4 {
            return Err(TimeError::InvalidTimecode(tc.to_string()));
        }
        let hh: i64 = parts[0].parse().map_err(|_| TimeError::InvalidTimecode(tc.to_string()))?;
        let mm: i64 = parts[1].parse().map_err(|_| TimeError::InvalidTimecode(tc.to_string()))?;
        let ss: i64 = parts[2].parse().map_err(|_| TimeError::InvalidTimecode(tc.to_string()))?;
        let ff: i64 = parts[3].parse().map_err(|_| TimeError::InvalidTimecode(tc.to_string()))?;
        let nominal_fps = ((self.num as f64 / self.den as f64).round() as i64).max(1);
        if hh < 0 || !(0..60).contains(&mm) || !(0..60).contains(&ss) || !(0..nominal_fps).contains(&ff) {
            return Err(TimeError::InvalidTimecode(tc.to_string()));
        }
        let total_secs = hh * 3600 + mm * 60 + ss;
        let mut frames = total_secs * nominal_fps + ff;
        if self.drop_frame && (nominal_fps == 30 || nominal_fps == 60) {
            let drop = if nominal_fps == 60 { 4 } else { 2 };
            if mm % 10 != 0 && ss == 0 && ff < drop {
                return Err(TimeError::InvalidTimecode(tc.to_string()));
            }
            let total_mins = hh * 60 + mm;
            let dropped = drop * (total_mins - total_mins / 10);
            frames -= dropped;
        }
        let tick = self.frame_to_tick(frames);
        Ok(if neg { Tick(-tick.0) } else { tick })
    }
}

impl Default for FrameRate {
    fn default() -> Self {
        Self::FPS_30
    }
}

/// Half-open time interval `[start, end)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct TimeRange {
    pub start: Tick,
    pub end: Tick,
}

impl TimeRange {
    pub fn new(start: Tick, end: Tick) -> Self {
        Self { start, end: end.max(start) }
    }

    pub fn is_empty(self) -> bool {
        self.start >= self.end
    }

    pub fn duration(self) -> Tick {
        self.end - self.start
    }

    pub fn contains(self, t: Tick) -> bool {
        t >= self.start && t < self.end
    }

    pub fn overlaps(self, other: Self) -> bool {
        !self.is_empty() && !other.is_empty() && self.start < other.end && other.start < self.end
    }
}

/// Piecewise linear / keyframed Time-Remap mapping (clip-local timeline time -> source time delta).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeedRampPoint {
    pub timeline_offset: Tick,
    pub speed_multiplier: f64,
}

/// Integrates piecewise-linear speed multiplier knots `[timeline_offset -> speed]` cleanly
/// to compute exact mapped source offset ticks from clip-local timeline elapsed time.
pub fn integrate_speed_ramp(local_elapsed: Tick, default_speed: f64, knots: &[SpeedRampPoint]) -> Tick {
    if local_elapsed.0 <= 0 {
        return Tick::ZERO;
    }
    if knots.is_empty() {
        return Tick((local_elapsed.0 as f64 * default_speed).round() as i64);
    }
    let mut sorted: Vec<SpeedRampPoint> = knots.to_vec();
    sorted.sort_by_key(|k| k.timeline_offset);

    let target_s = local_elapsed.to_seconds();
    let mut src_sec = 0.0_f64;
    let mut prev_t = 0.0_f64;
    let mut prev_v = sorted[0].speed_multiplier;

    for k in &sorted {
        let kt = k.timeline_offset.to_seconds().max(0.0);
        if kt <= prev_t {
            prev_v = k.speed_multiplier;
            continue;
        }
        if target_s <= kt {
            let dt = target_s - prev_t;
            let frac = dt / (kt - prev_t).max(1e-9);
            let cur_v = prev_v + (k.speed_multiplier - prev_v) * frac;
            src_sec += 0.5 * (prev_v + cur_v) * dt;
            return Tick::from_seconds(src_sec);
        }
        src_sec += 0.5 * (prev_v + k.speed_multiplier) * (kt - prev_t);
        prev_t = kt;
        prev_v = k.speed_multiplier;
    }
    src_sec += prev_v * (target_s - prev_t);
    Tick::from_seconds(src_sec)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tick_divisibility_exact() {
        assert_eq!(TICKS_PER_SECOND % 24, 0);
        assert_eq!(TICKS_PER_SECOND % 25, 0);
        assert_eq!(TICKS_PER_SECOND % 30, 0);
        assert_eq!(TICKS_PER_SECOND % 60, 0);
        assert_eq!(TICKS_PER_SECOND % 120, 0);
        assert_eq!(TICKS_PER_SECOND % 44_100, 0);
        assert_eq!(TICKS_PER_SECOND % 48_000, 0);
        assert_eq!(TICKS_PER_SECOND % 96_000, 0);
        assert_eq!((TICKS_PER_SECOND as i128 * 1001) % 30_000, 0);
        assert_eq!((TICKS_PER_SECOND as i128 * 1001) % 24_000, 0);
    }

    #[test]
    fn drift_free_exotic_fps_and_strict_df_validation() {
        let fps = FrameRate::new(17, 1, false).unwrap();
        let t_17000 = fps.frame_to_tick(17_000);
        assert_eq!((t_17000.to_seconds() - 1000.0).abs() < 1e-9, true);
        let df = FrameRate::FPS_29_97_DF;
        assert!(df.parse_timecode("00:01:00;00").is_err());
        assert!(df.parse_timecode("00:00:65:00").is_err());
        assert!(!TimeRange::new(Tick(5), Tick(5)).overlaps(TimeRange::new(Tick(0), Tick(10))));
    }

    #[test]
    fn ntsc_2997_drop_frame_roundtrip() {
        let fps = FrameRate::FPS_29_97_DF;
        for f in [0, 29, 30, 1798, 1800, 17982, 17983, 107892] {
            let t = fps.frame_to_tick(f);
            let tc = fps.format_timecode(t);
            let parsed = fps.parse_timecode(&tc).unwrap();
            assert_eq!(fps.tick_to_frame_round(parsed), f, "frame {f} -> {tc}");
        }
        let one_min = fps.frame_to_tick(1800);
        assert_eq!(fps.format_timecode(one_min), "00:01:00;02");
    }

    #[test]
    fn audio_sample_alignment_and_speed_ramp() {
        let t = Tick::from_samples(48_000, 48_000);
        assert_eq!(t.0, TICKS_PER_SECOND);
        assert_eq!(t.to_samples(44_100), 44_100);

        let knots = vec![
            SpeedRampPoint { timeline_offset: Tick::ZERO, speed_multiplier: 1.0 },
            SpeedRampPoint { timeline_offset: Tick::from_seconds(2.0), speed_multiplier: 3.0 },
        ];
        // Average speed over [0, 2s] = 2.0 -> 4.0s source time
        let remapped = integrate_speed_ramp(Tick::from_seconds(2.0), 1.0, &knots);
        assert!((remapped.to_seconds() - 4.0).abs() < 1e-6);
    }
}

