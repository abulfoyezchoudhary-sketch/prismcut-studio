use prism_project::AudioDspEffect;
use std::f32::consts::{PI, SQRT_2};

#[derive(Debug, Clone, Copy)]
pub struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: [f32; 2],
    z2: [f32; 2],
}

impl Biquad {
    pub fn identity() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: [0.0; 2],
            z2: [0.0; 2],
        }
    }

    pub fn low_pass(sample_rate: f32, cutoff_hz: f32) -> Self {
        let f = cutoff_hz.clamp(20.0, sample_rate * 0.45);
        let w0 = 2.0 * PI * f / sample_rate;
        let cos_w = w0.cos();
        let alpha = w0.sin() / SQRT_2;
        let a0 = 1.0 + alpha;
        Self {
            b0: ((1.0 - cos_w) * 0.5) / a0,
            b1: (1.0 - cos_w) / a0,
            b2: ((1.0 - cos_w) * 0.5) / a0,
            a1: (-2.0 * cos_w) / a0,
            a2: (1.0 - alpha) / a0,
            z1: [0.0; 2],
            z2: [0.0; 2],
        }
    }

    pub fn high_pass(sample_rate: f32, cutoff_hz: f32) -> Self {
        let f = cutoff_hz.clamp(20.0, sample_rate * 0.45);
        let w0 = 2.0 * PI * f / sample_rate;
        let cos_w = w0.cos();
        let alpha = w0.sin() / SQRT_2;
        let a0 = 1.0 + alpha;
        Self {
            b0: ((1.0 + cos_w) * 0.5) / a0,
            b1: -(1.0 + cos_w) / a0,
            b2: ((1.0 + cos_w) * 0.5) / a0,
            a1: (-2.0 * cos_w) / a0,
            a2: (1.0 - alpha) / a0,
            z1: [0.0; 2],
            z2: [0.0; 2],
        }
    }

    pub fn peaking_eq(sample_rate: f32, freq_hz: f32, q: f32, gain_db: f32) -> Self {
        if gain_db.abs() < 0.01 {
            return Self::identity();
        }
        let f = freq_hz.clamp(20.0, sample_rate * 0.45);
        let a = 10.0_f32.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * f / sample_rate;
        let cos_w = w0.cos();
        let alpha = w0.sin() / (2.0 * q.max(0.1));
        let a0 = 1.0 + alpha / a;
        Self {
            b0: (1.0 + alpha * a) / a0,
            b1: (-2.0 * cos_w) / a0,
            b2: (1.0 - alpha * a) / a0,
            a1: (-2.0 * cos_w) / a0,
            a2: (1.0 - alpha / a) / a0,
            z1: [0.0; 2],
            z2: [0.0; 2],
        }
    }

    pub fn low_shelf(sample_rate: f32, freq_hz: f32, gain_db: f32) -> Self {
        if gain_db.abs() < 0.01 {
            return Self::identity();
        }
        let a = 10.0_f32.powf(gain_db / 40.0);
        let f = freq_hz.clamp(20.0, sample_rate * 0.45);
        let w0 = 2.0 * PI * f / sample_rate;
        let cos_w = w0.cos();
        let sin_w = w0.sin();
        let alpha = sin_w / SQRT_2;
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
        let a0 = (a + 1.0) + (a - 1.0) * cos_w + two_sqrt_a_alpha;
        Self {
            b0: (a * ((a + 1.0) - (a - 1.0) * cos_w + two_sqrt_a_alpha)) / a0,
            b1: (2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w)) / a0,
            b2: (a * ((a + 1.0) - (a - 1.0) * cos_w - two_sqrt_a_alpha)) / a0,
            a1: (-2.0 * ((a - 1.0) + (a + 1.0) * cos_w)) / a0,
            a2: ((a + 1.0) + (a - 1.0) * cos_w - two_sqrt_a_alpha) / a0,
            z1: [0.0; 2],
            z2: [0.0; 2],
        }
    }

    pub fn high_shelf(sample_rate: f32, freq_hz: f32, gain_db: f32) -> Self {
        if gain_db.abs() < 0.01 {
            return Self::identity();
        }
        let a = 10.0_f32.powf(gain_db / 40.0);
        let f = freq_hz.clamp(20.0, sample_rate * 0.45);
        let w0 = 2.0 * PI * f / sample_rate;
        let cos_w = w0.cos();
        let sin_w = w0.sin();
        let alpha = sin_w / SQRT_2;
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
        let a0 = (a + 1.0) - (a - 1.0) * cos_w + two_sqrt_a_alpha;
        Self {
            b0: (a * ((a + 1.0) + (a - 1.0) * cos_w + two_sqrt_a_alpha)) / a0,
            b1: (-2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w)) / a0,
            b2: (a * ((a + 1.0) + (a - 1.0) * cos_w - two_sqrt_a_alpha)) / a0,
            a1: (2.0 * ((a - 1.0) - (a + 1.0) * cos_w)) / a0,
            a2: ((a + 1.0) - (a - 1.0) * cos_w - two_sqrt_a_alpha) / a0,
            z1: [0.0; 2],
            z2: [0.0; 2],
        }
    }

    /// ITU-R BS.1770 high-shelf stage (Stage 1 K-weighting pre-filter).
    pub fn bs1770_high_shelf(sample_rate: f32) -> Self {
        // Closed-form bilinear transform coefficients generalized for `sample_rate`.
        let db = 3.999_843_8_f64;
        let f0 = 1681.974_450_955_533_f64;
        let q = 0.707_175_236_955_419_6_f64;
        let k = (std::f64::consts::PI * f0 / sample_rate.max(8000.0) as f64).tan();
        let vh = 10.0_f64.powf(db / 20.0);
        let vb = vh.powf(0.499_666_774_154_541_6);
        let a0 = 1.0 + k / q + k * k;
        Self {
            b0: ((vh + vb * k / q + k * k) / a0) as f32,
            b1: (2.0 * (k * k - vh) / a0) as f32,
            b2: ((vh - vb * k / q + k * k) / a0) as f32,
            a1: (2.0 * (k * k - 1.0) / a0) as f32,
            a2: ((1.0 - k / q + k * k) / a0) as f32,
            z1: [0.0; 2],
            z2: [0.0; 2],
        }
    }

    /// ITU-R BS.1770 high-pass stage (~38 Hz RLB weighting).
    pub fn bs1770_rlb_high_pass(sample_rate: f32) -> Self {
        let f0 = 38.135_470_876_024_44_f64;
        let q = 0.500_327_037_323_877_3_f64;
        let k = (std::f64::consts::PI * f0 / sample_rate.max(8000.0) as f64).tan();
        let a0 = 1.0 + k / q + k * k;
        Self {
            b0: (1.0 / a0) as f32,
            b1: (-2.0 / a0) as f32,
            b2: (1.0 / a0) as f32,
            a1: (2.0 * (k * k - 1.0) / a0) as f32,
            a2: ((1.0 - k / q + k * k) / a0) as f32,
            z1: [0.0; 2],
            z2: [0.0; 2],
        }
    }

    /// Updates filter coefficients in place without zeroing `z1`/`z2` delay memory.
    pub fn update_coeffs_from(&mut self, other: Self) {
        self.b0 = other.b0;
        self.b1 = other.b1;
        self.b2 = other.b2;
        self.a1 = other.a1;
        self.a2 = other.a2;
    }

    #[inline]
    pub fn process_frame(&mut self, frame: [f32; 2]) -> [f32; 2] {
        let mut out = [0.0_f32; 2];
        for ch in 0..2 {
            let x = frame[ch];
            let y = self.b0 * x + self.z1[ch];
            self.z1[ch] = self.b1 * x - self.a1 * y + self.z2[ch];
            self.z2[ch] = self.b2 * x - self.a2 * y;
            out[ch] = y;
        }
        out
    }
}

#[derive(Debug, Clone)]
struct CombFilter {
    buf: Vec<f32>,
    pos: usize,
    filter_store: f32,
}

impl CombFilter {
    fn new(len: usize) -> Self {
        Self {
            buf: vec![0.0; len.max(1)],
            pos: 0,
            filter_store: 0.0,
        }
    }

    #[inline]
    fn process(&mut self, input: f32, feedback: f32, damp1: f32, damp2: f32) -> f32 {
        let out = self.buf[self.pos];
        self.filter_store = out * damp2 + self.filter_store * damp1;
        self.buf[self.pos] = input + self.filter_store * feedback;
        self.pos += 1;
        if self.pos >= self.buf.len() {
            self.pos = 0;
        }
        out
    }
}

#[derive(Debug, Clone)]
struct AllpassFilter {
    buf: Vec<f32>,
    pos: usize,
}

impl AllpassFilter {
    fn new(len: usize) -> Self {
        Self {
            buf: vec![0.0; len.max(1)],
            pos: 0,
        }
    }

    #[inline]
    fn process(&mut self, input: f32) -> f32 {
        let buf_out = self.buf[self.pos];
        let out = -input + buf_out;
        self.buf[self.pos] = input + buf_out * 0.5;
        self.pos += 1;
        if self.pos >= self.buf.len() {
            self.pos = 0;
        }
        out
    }
}

/// True stereo Schroeder/Jezar Freeverb topology: 8 parallel damped comb filters + 4 series allpass filters per channel.
#[derive(Debug, Clone)]
pub struct FreeverbState {
    sample_rate: f32,
    room_scale: f32,
    combs_l: [CombFilter; 8],
    combs_r: [CombFilter; 8],
    allpass_l: [AllpassFilter; 4],
    allpass_r: [AllpassFilter; 4],
}

impl FreeverbState {
    pub fn new(sample_rate: f32, room_size: f32) -> Self {
        let rs = room_size.clamp(0.25, 2.0);
        let scale = (sample_rate / 44_100.0) * (0.65 + 0.55 * rs);
        const COMB_TUNINGS: [usize; 8] = [1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617];
        const ALLPASS_TUNINGS: [usize; 4] = [556, 441, 341, 225];
        const STEREO_SPREAD: usize = 23;

        let mk_comb = |idx: usize, spread: usize| {
            CombFilter::new((((COMB_TUNINGS[idx] + spread) as f32) * scale).round() as usize)
        };
        let mk_ap = |idx: usize, spread: usize| {
            AllpassFilter::new((((ALLPASS_TUNINGS[idx] + spread) as f32) * scale).round() as usize)
        };

        Self {
            sample_rate,
            room_scale: rs,
            combs_l: [
                mk_comb(0, 0),
                mk_comb(1, 0),
                mk_comb(2, 0),
                mk_comb(3, 0),
                mk_comb(4, 0),
                mk_comb(5, 0),
                mk_comb(6, 0),
                mk_comb(7, 0),
            ],
            combs_r: [
                mk_comb(0, STEREO_SPREAD),
                mk_comb(1, STEREO_SPREAD),
                mk_comb(2, STEREO_SPREAD),
                mk_comb(3, STEREO_SPREAD),
                mk_comb(4, STEREO_SPREAD),
                mk_comb(5, STEREO_SPREAD),
                mk_comb(6, STEREO_SPREAD),
                mk_comb(7, STEREO_SPREAD),
            ],
            allpass_l: [mk_ap(0, 0), mk_ap(1, 0), mk_ap(2, 0), mk_ap(3, 0)],
            allpass_r: [
                mk_ap(0, STEREO_SPREAD),
                mk_ap(1, STEREO_SPREAD),
                mk_ap(2, STEREO_SPREAD),
                mk_ap(3, STEREO_SPREAD),
            ],
        }
    }

    pub fn process_frame(&mut self, frame: [f32; 2], room_size: f32, damping: f32, mix: f32) -> [f32; 2] {
        let damp1 = damping.clamp(0.05, 0.95) * 0.45;
        let damp2 = 1.0 - damp1;
        let feedback = 0.70 + 0.25 * room_size.clamp(0.0, 1.0);
        let input = (frame[0] + frame[1]) * 0.018;

        let mut out_l = 0.0_f32;
        let mut out_r = 0.0_f32;
        for c in 0..8 {
            out_l += self.combs_l[c].process(input, feedback, damp1, damp2);
            out_r += self.combs_r[c].process(input, feedback, damp1, damp2);
        }
        for ap in 0..4 {
            out_l = self.allpass_l[ap].process(out_l);
            out_r = self.allpass_r[ap].process(out_r);
        }

        let wet = mix.clamp(0.0, 1.0);
        let dry = 1.0 - wet;
        [
            frame[0] * dry + out_l * wet,
            frame[1] * dry + out_r * wet,
        ]
    }
}

#[derive(Debug, Clone)]
enum EffectNodeState {
    Eq3([Biquad; 3]),
    HighPass(Biquad),
    LowPass(Biquad),
    Compressor { env: f32 },
    NoiseGate { env: f32, gate_gain: f32 },
    Limiter {
        lookahead: Vec<[f32; 2]>,
        idx: usize,
        env: f32,
    },
    Delay {
        ring: Vec<[f32; 2]>,
        idx: usize,
    },
    Reverb(FreeverbState),
    StereoWidth,
    ParametricEq4([Biquad; 4]),
    ChorusFlange {
        ring: Vec<[f32; 2]>,
        idx: usize,
        phase: f32,
    },
    Distortion(Biquad),
    Backwards,
    BassTreble([Biquad; 2]),
    HighLowPass([Biquad; 2]),
    Modulator { phase: f32 },
    StereoMixer,
    Tone { phase: f32, noise_state: u32 },
    LoudNorm { k_shelf: Biquad, k_hp: Biquad, rms_sq_env: f32 },
    AutoDuck { env: f32, duck_gain: f32 },
}

impl EffectNodeState {
    fn matches(&self, fx: &AudioDspEffect, sample_rate: f32) -> bool {
        match (self, fx) {
            (Self::Eq3(_), AudioDspEffect::Eq3Band { .. }) => true,
            (Self::HighPass(_), AudioDspEffect::HighPass { .. }) => true,
            (Self::LowPass(_), AudioDspEffect::LowPass { .. }) => true,
            (Self::Compressor { .. }, AudioDspEffect::Compressor { .. }) => true,
            (Self::NoiseGate { .. }, AudioDspEffect::NoiseGate { .. }) => true,
            (Self::Limiter { .. }, AudioDspEffect::Limiter { .. }) => true,
            (Self::Delay { ring, .. }, AudioDspEffect::Delay { delay_ms, .. }) => {
                let target = ((delay_ms.clamp(1.0, 2000.0) * 0.001) * sample_rate).round().max(1.0) as usize;
                ring.len() == target
            }
            (Self::Reverb(st), AudioDspEffect::Reverb { room_size, .. }) => {
                (st.sample_rate - sample_rate).abs() < 1.0
                    && (st.room_scale - room_size.clamp(0.25, 2.0)).abs() < 0.15
            }
            (Self::StereoWidth, AudioDspEffect::StereoWidth { .. }) => true,
            (Self::ParametricEq4(_), AudioDspEffect::ParametricEq4 { .. }) => true,
            (Self::ChorusFlange { .. }, AudioDspEffect::ChorusFlange { .. }) => true,
            (Self::Distortion(_), AudioDspEffect::Distortion { .. }) => true,
            (Self::Backwards, AudioDspEffect::Backwards) => true,
            (Self::BassTreble(_), AudioDspEffect::BassTreble { .. }) => true,
            (Self::HighLowPass(_), AudioDspEffect::HighLowPass { .. }) => true,
            (Self::Modulator { .. }, AudioDspEffect::Modulator { .. }) => true,
            (Self::StereoMixer, AudioDspEffect::StereoMixer { .. }) => true,
            (Self::Tone { .. }, AudioDspEffect::Tone { .. }) => true,
            (Self::LoudNorm { .. }, AudioDspEffect::LoudNorm { .. }) => true,
            (Self::AutoDuck { .. }, AudioDspEffect::AutoDuck { .. }) => true,
            _ => false,
        }
    }

    fn new_for(fx: &AudioDspEffect, sample_rate: f32) -> Self {
        match fx.clone() {
            AudioDspEffect::Eq3Band { low_db, mid_db, high_db } => Self::Eq3([
                Biquad::peaking_eq(sample_rate, 120.0, 0.7, low_db),
                Biquad::peaking_eq(sample_rate, 1000.0, 0.8, mid_db),
                Biquad::peaking_eq(sample_rate, 6000.0, 0.7, high_db),
            ]),
            AudioDspEffect::HighPass { cutoff_hz } => {
                Self::HighPass(Biquad::high_pass(sample_rate, cutoff_hz))
            }
            AudioDspEffect::LowPass { cutoff_hz } => {
                Self::LowPass(Biquad::low_pass(sample_rate, cutoff_hz))
            }
            AudioDspEffect::Compressor { .. } => Self::Compressor { env: 0.0 },
            AudioDspEffect::NoiseGate { .. } => Self::NoiseGate { env: 0.0, gate_gain: 1.0 },
            AudioDspEffect::Limiter { .. } => {
                // 5 ms lookahead buffer
                let la = ((0.005 * sample_rate).round() as usize).max(16);
                Self::Limiter {
                    lookahead: vec![[0.0; 2]; la],
                    idx: 0,
                    env: 0.0,
                }
            }
            AudioDspEffect::Delay { delay_ms, .. } => {
                let len = ((delay_ms.clamp(1.0, 2000.0) * 0.001) * sample_rate).round().max(1.0) as usize;
                Self::Delay {
                    ring: vec![[0.0; 2]; len],
                    idx: 0,
                }
            }
            AudioDspEffect::Reverb { room_size, .. } => {
                Self::Reverb(FreeverbState::new(sample_rate, room_size))
            }
            AudioDspEffect::StereoWidth { .. } => Self::StereoWidth,
            AudioDspEffect::ParametricEq4 { bands } => Self::ParametricEq4([
                Biquad::peaking_eq(sample_rate, bands[0][0], bands[0][2], bands[0][1]),
                Biquad::peaking_eq(sample_rate, bands[1][0], bands[1][2], bands[1][1]),
                Biquad::peaking_eq(sample_rate, bands[2][0], bands[2][2], bands[2][1]),
                Biquad::peaking_eq(sample_rate, bands[3][0], bands[3][2], bands[3][1]),
            ]),
            AudioDspEffect::ChorusFlange { .. } => {
                let max_buf = ((0.06 * sample_rate).round() as usize).max(64);
                Self::ChorusFlange {
                    ring: vec![[0.0; 2]; max_buf],
                    idx: 0,
                    phase: 0.0,
                }
            }
            AudioDspEffect::Distortion { tone_hz, .. } => {
                Self::Distortion(Biquad::low_pass(sample_rate, tone_hz))
            }
            AudioDspEffect::Backwards => Self::Backwards,
            AudioDspEffect::BassTreble { bass_db, treble_db } => Self::BassTreble([
                Biquad::low_shelf(sample_rate, 200.0, bass_db),
                Biquad::high_shelf(sample_rate, 4000.0, treble_db),
            ]),
            AudioDspEffect::HighLowPass { high_pass_hz, low_pass_hz } => Self::HighLowPass([
                Biquad::high_pass(sample_rate, high_pass_hz),
                Biquad::low_pass(sample_rate, low_pass_hz),
            ]),
            AudioDspEffect::Modulator { .. } => Self::Modulator { phase: 0.0 },
            AudioDspEffect::StereoMixer { .. } => Self::StereoMixer,
            AudioDspEffect::Tone { .. } => Self::Tone {
                phase: 0.0,
                noise_state: 0x1357_9BDF,
            },
            AudioDspEffect::LoudNorm { .. } => Self::LoudNorm {
                k_shelf: Biquad::bs1770_high_shelf(sample_rate),
                k_hp: Biquad::bs1770_rlb_high_pass(sample_rate),
                rms_sq_env: 0.02,
            },
            AudioDspEffect::AutoDuck { .. } => Self::AutoDuck {
                env: 0.0,
                duck_gain: 1.0,
            },
        }
    }

    fn process(&mut self, frames: &mut [[f32; 2]], sample_rate: f32, fx: &AudioDspEffect) {
        match (self, fx.clone()) {
            (Self::Eq3(bqs), AudioDspEffect::Eq3Band { low_db, mid_db, high_db }) => {
                bqs[0].update_coeffs_from(Biquad::peaking_eq(sample_rate, 120.0, 0.7, low_db));
                bqs[1].update_coeffs_from(Biquad::peaking_eq(sample_rate, 1000.0, 0.8, mid_db));
                bqs[2].update_coeffs_from(Biquad::peaking_eq(sample_rate, 6000.0, 0.7, high_db));
                for f in frames.iter_mut() {
                    let s0 = bqs[0].process_frame(*f);
                    let s1 = bqs[1].process_frame(s0);
                    *f = bqs[2].process_frame(s1);
                }
            }
            (Self::HighPass(bq), AudioDspEffect::HighPass { cutoff_hz }) => {
                bq.update_coeffs_from(Biquad::high_pass(sample_rate, cutoff_hz));
                for f in frames.iter_mut() {
                    *f = bq.process_frame(*f);
                }
            }
            (Self::LowPass(bq), AudioDspEffect::LowPass { cutoff_hz }) => {
                bq.update_coeffs_from(Biquad::low_pass(sample_rate, cutoff_hz));
                for f in frames.iter_mut() {
                    *f = bq.process_frame(*f);
                }
            }
            (
                Self::Compressor { env },
                AudioDspEffect::Compressor {
                    threshold_db,
                    ratio,
                    attack_ms,
                    release_ms,
                    makeup_db,
                },
            ) => {
                let thresh = 10.0_f32.powf(threshold_db / 20.0);
                let makeup = 10.0_f32.powf(makeup_db / 20.0);
                let ratio = ratio.max(1.0);
                let atk = (-1.0 / ((attack_ms.max(0.5) * 0.001) * sample_rate)).exp();
                let rel = (-1.0 / ((release_ms.max(5.0) * 0.001) * sample_rate)).exp();
                for f in frames.iter_mut() {
                    let peak = f[0].abs().max(f[1].abs());
                    *env = if peak > *env {
                        atk * (*env) + (1.0 - atk) * peak
                    } else {
                        rel * (*env) + (1.0 - rel) * peak
                    };
                    let gain = if *env > thresh && *env > 1e-6 {
                        let env_db = 20.0 * (*env).log10();
                        let over = env_db - threshold_db;
                        let target_db = threshold_db + over / ratio;
                        10.0_f32.powf((target_db - env_db) / 20.0)
                    } else {
                        1.0
                    };
                    let total = gain * makeup;
                    f[0] *= total;
                    f[1] *= total;
                }
            }
            (
                Self::NoiseGate { env, gate_gain },
                AudioDspEffect::NoiseGate {
                    threshold_db,
                    ratio,
                    attack_ms,
                    release_ms,
                },
            ) => {
                let atk = (-1.0 / ((attack_ms.max(0.5) * 0.001) * sample_rate)).exp();
                let rel = (-1.0 / ((release_ms.max(10.0) * 0.001) * sample_rate)).exp();
                let ratio = ratio.max(1.0);
                for f in frames.iter_mut() {
                    let peak = f[0].abs().max(f[1].abs());
                    *env = if peak > *env {
                        atk * (*env) + (1.0 - atk) * peak
                    } else {
                        rel * (*env) + (1.0 - rel) * peak
                    };
                    let env_db = if *env > 1e-6 { 20.0 * (*env).log10() } else { -120.0 };
                    let target_g = if env_db >= threshold_db {
                        1.0
                    } else {
                        let under = threshold_db - env_db;
                        10.0_f32.powf(-(under * (ratio - 1.0) / ratio) / 20.0).clamp(0.0, 1.0)
                    };
                    let smooth = if target_g > *gate_gain { atk } else { rel };
                    *gate_gain = smooth * (*gate_gain) + (1.0 - smooth) * target_g;
                    f[0] *= *gate_gain;
                    f[1] *= *gate_gain;
                }
            }
            (Self::Limiter { lookahead, idx, env }, AudioDspEffect::Limiter { ceiling_db }) => {
                let ceiling = 10.0_f32.powf(ceiling_db.min(0.0) / 20.0);
                let rel = (-1.0 / (0.045 * sample_rate)).exp();
                let len = lookahead.len().max(1);
                for f in frames.iter_mut() {
                    let incoming = *f;
                    let peak = incoming[0].abs().max(incoming[1].abs());
                    if peak > *env {
                        // Lookahead ramp lets envelope catch peak before delayed audio reaches output
                        *env = 0.25 * (*env) + 0.75 * peak.max(*env);
                        if *env < peak {
                            *env = peak;
                        }
                    } else {
                        *env = rel * (*env) + (1.0 - rel) * peak;
                    }
                    let delayed = lookahead[*idx];
                    lookahead[*idx] = incoming;
                    *idx = (*idx + 1) % len;
                    let g = if *env > ceiling && *env > 1e-6 {
                        ceiling / (*env)
                    } else {
                        1.0
                    };
                    f[0] = (delayed[0] * g).clamp(-ceiling, ceiling);
                    f[1] = (delayed[1] * g).clamp(-ceiling, ceiling);
                }
            }
            (Self::Delay { ring, idx }, AudioDspEffect::Delay { feedback, mix, .. }) => {
                let len = ring.len().max(1);
                let fb = feedback.clamp(0.0, 0.94);
                let wet = mix.clamp(0.0, 1.0);
                for f in frames.iter_mut() {
                    let d = ring[*idx];
                    ring[*idx] = [f[0] + d[0] * fb, f[1] + d[1] * fb];
                    f[0] = f[0] * (1.0 - wet) + d[0] * wet;
                    f[1] = f[1] * (1.0 - wet) + d[1] * wet;
                    *idx = (*idx + 1) % len;
                }
            }
            (Self::Reverb(state), AudioDspEffect::Reverb { room_size, damping, mix }) => {
                for f in frames.iter_mut() {
                    *f = state.process_frame(*f, room_size, damping, mix);
                }
            }
            (Self::StereoWidth, AudioDspEffect::StereoWidth { width }) => {
                let w = width.clamp(0.0, 2.5);
                for f in frames.iter_mut() {
                    let mid = 0.5 * (f[0] + f[1]);
                    let side = 0.5 * (f[0] - f[1]) * w;
                    f[0] = mid + side;
                    f[1] = mid - side;
                }
            }
            (Self::ParametricEq4(bqs), AudioDspEffect::ParametricEq4 { bands }) => {
                for (i, b) in bands.iter().enumerate() {
                    bqs[i].update_coeffs_from(Biquad::peaking_eq(sample_rate, b[0], b[2], b[1]));
                }
                for f in frames.iter_mut() {
                    let mut s = *f;
                    for bq in bqs.iter_mut() {
                        s = bq.process_frame(s);
                    }
                    *f = s;
                }
            }
            (
                Self::ChorusFlange { ring, idx, phase },
                AudioDspEffect::ChorusFlange { rate_hz, depth_ms, mix },
            ) => {
                let len = ring.len().max(4);
                let base_delay = (0.007 * sample_rate).clamp(2.0, (len / 2) as f32);
                let depth_smp = (depth_ms.clamp(0.1, 20.0) * 0.001 * sample_rate)
                    .min(base_delay - 1.0);
                let d_phase = 2.0 * PI * rate_hz.clamp(0.05, 8.0) / sample_rate;
                let wet = mix.clamp(0.0, 1.0);
                for f in frames.iter_mut() {
                    ring[*idx] = *f;
                    let mod_l = 0.5 * (1.0 + (*phase).sin());
                    let mod_r = 0.5 * (1.0 + (*phase + PI * 0.5).sin());
                    let read_interp = |delay_f: f32, ch: usize| -> f32 {
                        let d0 = delay_f.floor() as usize;
                        let frac = delay_f - d0 as f32;
                        let i0 = (*idx + len - (d0 % len)) % len;
                        let i1 = (i0 + len - 1) % len;
                        ring[i0][ch] * (1.0 - frac) + ring[i1][ch] * frac
                    };
                    let wl = read_interp(base_delay + mod_l * depth_smp, 0);
                    let wr = read_interp(base_delay + mod_r * depth_smp, 1);
                    f[0] = f[0] * (1.0 - wet) + wl * wet;
                    f[1] = f[1] * (1.0 - wet) + wr * wet;
                    *idx = (*idx + 1) % len;
                    *phase = (*phase + d_phase) % (2.0 * PI);
                }
            }
            (Self::Distortion(tone_bq), AudioDspEffect::Distortion { drive_db, tone_hz, mix }) => {
                let drive = 10.0_f32.powf(drive_db.clamp(0.0, 36.0) / 20.0);
                let wet = mix.clamp(0.0, 1.0);
                tone_bq.update_coeffs_from(Biquad::low_pass(sample_rate, tone_hz));
                for f in frames.iter_mut() {
                    let shaped = [
                        (f[0] * drive).tanh() / drive.sqrt().max(1.0),
                        (f[1] * drive).tanh() / drive.sqrt().max(1.0),
                    ];
                    let filtered = tone_bq.process_frame(shaped);
                    f[0] = f[0] * (1.0 - wet) + filtered[0] * wet;
                    f[1] = f[1] * (1.0 - wet) + filtered[1] * wet;
                }
            }
            (Self::Backwards, AudioDspEffect::Backwards) => {
                frames.reverse();
            }
            (Self::BassTreble(bqs), AudioDspEffect::BassTreble { bass_db, treble_db }) => {
                bqs[0].update_coeffs_from(Biquad::low_shelf(sample_rate, 200.0, bass_db));
                bqs[1].update_coeffs_from(Biquad::high_shelf(sample_rate, 4000.0, treble_db));
                for f in frames.iter_mut() {
                    let s0 = bqs[0].process_frame(*f);
                    *f = bqs[1].process_frame(s0);
                }
            }
            (Self::HighLowPass(bqs), AudioDspEffect::HighLowPass { high_pass_hz, low_pass_hz }) => {
                bqs[0].update_coeffs_from(Biquad::high_pass(sample_rate, high_pass_hz));
                bqs[1].update_coeffs_from(Biquad::low_pass(sample_rate, low_pass_hz));
                for f in frames.iter_mut() {
                    let s0 = bqs[0].process_frame(*f);
                    *f = bqs[1].process_frame(s0);
                }
            }
            (Self::Modulator { phase }, AudioDspEffect::Modulator { mode, waveform, rate_hz, depth }) => {
                let dp = 2.0 * PI * rate_hz.clamp(0.1, 4000.0) / sample_rate;
                let dep = depth.clamp(0.0, 1.0);
                for f in frames.iter_mut() {
                    let norm_p = (*phase / (2.0 * PI)).fract();
                    let osc = match waveform % 4 {
                        1 => 1.0 - 4.0 * (norm_p - 0.5).abs(), // Triangle [-1..1]
                        2 => if norm_p < 0.5 { 1.0 } else { -1.0 }, // Square
                        3 => 2.0 * norm_p - 1.0, // Saw
                        _ => (*phase).sin(), // Sine
                    };
                    let (g0, g1) = match mode % 3 {
                        1 => (osc, osc), // Ring mod
                        2 => {
                            let pan_p = 0.5 + 0.5 * osc * dep;
                            (pan_p * 1.4, (1.0 - pan_p) * 1.4) // Stereo tremolo/autopan
                        }
                        _ => {
                            let am = 1.0 - dep * 0.5 * (1.0 - osc);
                            (am, am) // AM
                        }
                    };
                    f[0] *= 1.0 + (g0 - 1.0) * dep;
                    f[1] *= 1.0 + (g1 - 1.0) * dep;
                    *phase = (*phase + dp) % (2.0 * PI);
                }
            }
            (
                Self::StereoMixer,
                AudioDspEffect::StereoMixer {
                    left_to_left,
                    right_to_left,
                    left_to_right,
                    right_to_right,
                },
            ) => {
                for f in frames.iter_mut() {
                    let l = f[0];
                    let r = f[1];
                    f[0] = l * left_to_left + r * right_to_left;
                    f[1] = l * left_to_right + r * right_to_right;
                }
            }
            (
                Self::Tone { phase, noise_state },
                AudioDspEffect::Tone {
                    waveform,
                    freq_hz,
                    level_db,
                    blend_original,
                },
            ) => {
                let amp = 10.0_f32.powf(level_db.clamp(-60.0, 0.0) / 20.0);
                let dp = 2.0 * PI * freq_hz.clamp(20.0, sample_rate * 0.45) / sample_rate;
                for f in frames.iter_mut() {
                    let norm_p = (*phase / (2.0 * PI)).fract();
                    let w = match waveform % 5 {
                        1 => if norm_p < 0.5 { 1.0 } else { -1.0 }, // Square
                        2 => 1.0 - 4.0 * (norm_p - 0.5).abs(), // Triangle
                        3 => 2.0 * norm_p - 1.0, // Sawtooth
                        4 => {
                            *noise_state = noise_state.wrapping_mul(1664525).wrapping_add(1013904223);
                            ((*noise_state >> 9) as f32 / (u32::MAX >> 9) as f32) * 2.0 - 1.0
                        }
                        _ => (*phase).sin(), // Sine
                    } * amp;
                    if blend_original {
                        f[0] += w;
                        f[1] += w;
                    } else {
                        f[0] = w;
                        f[1] = w;
                    }
                    *phase = (*phase + dp) % (2.0 * PI);
                }
            }
            (
                Self::LoudNorm { k_shelf, k_hp, rms_sq_env },
                AudioDspEffect::LoudNorm { target_lufs, true_peak_db },
            ) => {
                let ceil = 10.0_f32.powf(true_peak_db.clamp(-6.0, 0.0) / 20.0);
                let alpha = (-1.0 / (0.4 * sample_rate)).exp();
                let target_pow = 10.0_f32.powf((target_lufs.clamp(-36.0, -5.0) + 0.691) / 10.0);
                for f in frames.iter_mut() {
                    let kw = k_hp.process_frame(k_shelf.process_frame(*f));
                    let ms = kw[0] * kw[0] + kw[1] * kw[1];
                    *rms_sq_env = alpha * (*rms_sq_env) + (1.0 - alpha) * ms.max(1e-7);
                    let gain = (target_pow / rms_sq_env.max(1e-7)).sqrt().clamp(0.15, 6.0);
                    for ch in 0..2 {
                        let v = f[ch] * gain;
                        f[ch] = if v.abs() > ceil { v.signum() * ceil } else { v };
                    }
                }
            }
            (
                Self::AutoDuck { env, duck_gain },
                AudioDspEffect::AutoDuck {
                    duck_db,
                    threshold_db,
                    attack_ms,
                    release_ms,
                },
            ) => {
                let thresh = 10.0_f32.powf(threshold_db.clamp(-60.0, 0.0) / 20.0);
                let min_g = 10.0_f32.powf(duck_db.clamp(-36.0, 0.0) / 20.0);
                let atk = (-1.0 / ((attack_ms.max(1.0) * 0.001) * sample_rate)).exp();
                let rel = (-1.0 / ((release_ms.max(10.0) * 0.001) * sample_rate)).exp();
                for f in frames.iter_mut() {
                    let level = f[0].abs().max(f[1].abs());
                    *env = if level > *env {
                        atk * (*env) + (1.0 - atk) * level
                    } else {
                        rel * (*env) + (1.0 - rel) * level
                    };
                    let target_g = if *env > thresh { min_g } else { 1.0 };
                    let k = if target_g < *duck_gain { atk } else { rel };
                    *duck_gain = k * (*duck_gain) + (1.0 - k) * target_g;
                    f[0] *= *duck_gain;
                    f[1] *= *duck_gain;
                }
            }
            _ => {}
        }
    }
}

/// Persistent DSP rack preserving filter, envelope, lookahead, delay, and reverb tail state across blocks.
#[derive(Debug, Clone, Default)]
pub struct DspChainState {
    sample_rate: f32,
    nodes: Vec<EffectNodeState>,
}

impl DspChainState {
    pub fn new(sample_rate: f32) -> Self {
        Self {
            sample_rate,
            nodes: Vec::new(),
        }
    }

    pub fn process(&mut self, frames: &mut [[f32; 2]], sample_rate: f32, fx_list: &[AudioDspEffect]) {
        self.process_with_options(frames, sample_rate, fx_list, false);
    }

    pub fn process_with_options(
        &mut self,
        frames: &mut [[f32; 2]],
        sample_rate: f32,
        fx_list: &[AudioDspEffect],
        skip_block_reverse: bool,
    ) {
        if frames.is_empty() || sample_rate <= 1.0 {
            return;
        }
        if (self.sample_rate - sample_rate).abs() > 1.0 || self.nodes.len() != fx_list.len() {
            self.sample_rate = sample_rate;
            self.nodes = fx_list
                .iter()
                .map(|fx| EffectNodeState::new_for(fx, sample_rate))
                .collect();
        }
        for (slot, fx) in self.nodes.iter_mut().zip(fx_list.iter()) {
            if !slot.matches(fx, sample_rate) {
                *slot = EffectNodeState::new_for(fx, sample_rate);
            }
            if skip_block_reverse && matches!(fx, AudioDspEffect::Backwards) {
                continue;
            }
            slot.process(frames, sample_rate, fx);
        }
    }
}

/// Applies all track/bus audio DSP effects cleanly for one-shot buffer processing.
pub fn apply_audio_fx_chain(frames: &mut [[f32; 2]], sample_rate: f32, fx_list: &[AudioDspEffect]) {
    if frames.is_empty() || sample_rate <= 1.0 || fx_list.is_empty() {
        return;
    }
    let mut state = DspChainState::new(sample_rate);
    state.process(frames, sample_rate, fx_list);
}

