use crate::dsp::{apply_audio_fx_chain, Biquad, DspChainState};
use prism_project::{AudioDspEffect, ClipSource, Project, Sequence, TrackExt, TrackKind};
use prism_time::{integrate_speed_ramp, Tick};
use std::collections::{BTreeMap, BTreeSet};
use std::f32::consts::PI;
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct DecodedAudioBuffer {
    pub samples: Arc<Vec<f32>>,
    pub channels: u16,
    pub sample_rate: u32,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ChannelMeter {
    pub peak_l_db: f32,
    pub peak_r_db: f32,
    pub rms_l_db: f32,
    pub rms_r_db: f32,
}

/// ITU-R BS.1770 K-weighted loudness & 4x oversampled True Peak meter report.
#[derive(Debug, Clone, Copy)]
pub struct LoudnessReport {
    pub momentary_lufs: f32,
    pub short_term_lufs: f32,
    pub integrated_lufs: f32,
    pub true_peak_l_dbtp: f32,
    pub true_peak_r_dbtp: f32,
}

impl Default for LoudnessReport {
    fn default() -> Self {
        Self {
            momentary_lufs: -96.0,
            short_term_lufs: -96.0,
            integrated_lufs: -96.0,
            true_peak_l_dbtp: -96.0,
            true_peak_r_dbtp: -96.0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct MixResult {
    pub interleaved_stereo: Vec<f32>,
    pub track_meters: BTreeMap<String, ChannelMeter>,
    pub bus_meters: BTreeMap<String, ChannelMeter>,
    pub master_meter: ChannelMeter,
    pub master_loudness: LoudnessReport,
}

#[inline]
pub fn db_to_linear(db: f32) -> f32 {
    if db <= -90.0 {
        0.0
    } else {
        10.0_f32.powf(db / 20.0)
    }
}

#[inline]
pub fn linear_to_db(lin: f32) -> f32 {
    if lin <= 1e-5 {
        -96.0
    } else {
        (20.0 * lin.log10()).clamp(-96.0, 24.0)
    }
}

/// Equal-power stereo panning where `-1.0` = hard left, `0.0` = center, `+1.0` = hard right.
#[inline]
pub fn equal_power_pan(pan: f32) -> [f32; 2] {
    let p = pan.clamp(-1.0, 1.0);
    let angle = (p + 1.0) * 0.25 * PI;
    [angle.cos(), angle.sin()]
}

#[inline]
fn s_curve_fade(u: f64) -> f32 {
    let c = u.clamp(0.0, 1.0) as f32;
    0.5 - 0.5 * (PI * c).cos()
}

pub fn compute_meter(frames: &[[f32; 2]]) -> ChannelMeter {
    if frames.is_empty() {
        return ChannelMeter {
            peak_l_db: -96.0,
            peak_r_db: -96.0,
            rms_l_db: -96.0,
            rms_r_db: -96.0,
        };
    }
    let mut peak_l = 0.0_f32;
    let mut peak_r = 0.0_f32;
    let mut sum_l = 0.0_f64;
    let mut sum_r = 0.0_f64;
    for &[l, r] in frames {
        peak_l = peak_l.max(l.abs());
        peak_r = peak_r.max(r.abs());
        sum_l += (l as f64) * (l as f64);
        sum_r += (r as f64) * (r as f64);
    }
    let n = frames.len() as f64;
    ChannelMeter {
        peak_l_db: linear_to_db(peak_l),
        peak_r_db: linear_to_db(peak_r),
        rms_l_db: linear_to_db((sum_l / n).sqrt() as f32),
        rms_r_db: linear_to_db((sum_r / n).sqrt() as f32),
    }
}

/// Computes BS.1770 K-weighted LUFS + 4x oversampled cubic true-peak dBTP.
pub fn compute_loudness_report(frames: &[[f32; 2]], sample_rate: f32) -> LoudnessReport {
    if frames.is_empty() {
        return LoudnessReport::default();
    }
    let mut hs = Biquad::bs1770_high_shelf(sample_rate);
    let mut hp = Biquad::bs1770_rlb_high_pass(sample_rate);
    let mut mean_sq = 0.0_f64;
    let mut tp_l = 0.0_f32;
    let mut tp_r = 0.0_f32;

    for i in 0..frames.len() {
        let weighted = hp.process_frame(hs.process_frame(frames[i]));
        mean_sq += (weighted[0] as f64).powi(2) + (weighted[1] as f64).powi(2);

        tp_l = tp_l.max(frames[i][0].abs());
        tp_r = tp_r.max(frames[i][1].abs());
        if i >= 1 && i + 2 < frames.len() {
            for phase in [0.25_f32, 0.5, 0.75] {
                for ch in 0..2 {
                    let y0 = frames[i - 1][ch];
                    let y1 = frames[i][ch];
                    let y2 = frames[i + 1][ch];
                    let y3 = frames[i + 2][ch];
                    let a0 = -0.5 * y0 + 1.5 * y1 - 1.5 * y2 + 0.5 * y3;
                    let a1 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
                    let a2 = -0.5 * y0 + 0.5 * y2;
                    let a3 = y1;
                    let est = (((a0 * phase + a1) * phase + a2) * phase + a3).abs();
                    if ch == 0 {
                        tp_l = tp_l.max(est);
                    } else {
                        tp_r = tp_r.max(est);
                    }
                }
            }
        }
    }

    let ms = mean_sq / (frames.len() as f64);
    let lufs = if ms <= 1e-12 {
        -96.0
    } else {
        (-0.691 + 10.0 * ms.log10()) as f32
    }
    .clamp(-96.0, 24.0);

    LoudnessReport {
        momentary_lufs: lufs,
        short_term_lufs: lufs,
        integrated_lufs: lufs,
        true_peak_l_dbtp: linear_to_db(tp_l),
        true_peak_r_dbtp: linear_to_db(tp_r),
    }
}

#[inline]
fn catmull_rom(y0: f32, y1: f32, y2: f32, y3: f32, t: f32) -> f32 {
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * ((2.0 * y1)
        + (-y0 + y2) * t
        + (2.0 * y0 - 5.0 * y1 + 4.0 * y2 - y3) * t2
        + (-y0 + 3.0 * y1 - 3.0 * y2 + y3) * t3)
}

/// Samples stereo audio at `sec` using 4-point Catmull-Rom cubic interpolation (clean pitch/speed scaling).
pub fn sample_stereo_at(buf: &DecodedAudioBuffer, sec: f64) -> [f32; 2] {
    if sec < 0.0 || buf.samples.is_empty() || buf.channels == 0 || buf.sample_rate == 0 {
        return [0.0, 0.0];
    }
    let ch = buf.channels as usize;
    let total_frames = buf.samples.len() / ch;
    if total_frames < 2 {
        return [0.0, 0.0];
    }
    let f_pos = sec * (buf.sample_rate as f64);
    if f_pos < 0.0 || f_pos >= (total_frames - 1) as f64 {
        return [0.0, 0.0];
    }
    let i1 = f_pos.floor() as usize;
    let i0 = i1.saturating_sub(1);
    let i2 = (i1 + 1).min(total_frames - 1);
    let i3 = (i1 + 2).min(total_frames - 1);
    let t = (f_pos - i1 as f64) as f32;

    let read_pair = |idx: usize| -> [f32; 2] {
        let base = idx * ch;
        if ch == 1 {
            let m = buf.samples[base];
            [m, m]
        } else {
            [buf.samples[base], buf.samples[base + 1]]
        }
    };
    let s0 = read_pair(i0);
    let s1 = read_pair(i1);
    let s2 = read_pair(i2);
    let s3 = read_pair(i3);
    [
        catmull_rom(s0[0], s1[0], s2[0], s3[0], t),
        catmull_rom(s0[1], s1[1], s2[1], s3[1], t),
    ]
}

/// Stateful Fairlight mixing session preserving DSP tails, Biquad history, and integrated LUFS across blocks.
#[derive(Debug, Clone, Default)]
pub struct AudioMixSession {
    track_dsp: BTreeMap<String, DspChainState>,
    bus_dsp: BTreeMap<String, DspChainState>,
    k_hs: Option<Biquad>,
    k_hp: Option<Biquad>,
    k_energy_blocks: Vec<f64>,
    last_sample_rate: f32,
}

impl AudioMixSession {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        self.track_dsp.clear();
        self.bus_dsp.clear();
        self.k_hs = None;
        self.k_hp = None;
        self.k_energy_blocks.clear();
    }

    /// Renders `[start, start + duration)` using persistent per-track/per-bus DSP state and optional
    /// project-level extensions (compound sequences, sends, keyframe automation, speed ramps).
    pub fn mix_window(
        &mut self,
        project: Option<&Project>,
        seq: &Sequence,
        sources: &BTreeMap<String, DecodedAudioBuffer>,
        start: Tick,
        duration: Tick,
        sample_rate: u32,
        depth: u8,
    ) -> MixResult {
        let sr_f = sample_rate.max(1) as f32;
        if (self.last_sample_rate - sr_f).abs() > 1.0 {
            self.reset();
            self.last_sample_rate = sr_f;
        }
        let start_sec = start.to_seconds();
        let dur_sec = duration.to_seconds().max(0.0);
        let total_frames = (dur_sec * sample_rate as f64).round().max(1.0) as usize;
        let inv_sr = 1.0 / (sample_rate.max(1) as f64);

        let any_audio_solo = seq
            .tracks
            .iter()
            .any(|t| (t.kind == TrackKind::Audio || t.kind == TrackKind::Video) && t.solo);
        let any_bus_solo = seq.buses.iter().any(|b| b.solo);

        // Identify linked audio clip IDs already handled on active Audio tracks so split V+A clips don't double.
        let mut active_audio_clip_ids: BTreeSet<&str> = BTreeSet::new();
        for trk in &seq.tracks {
            if trk.kind == TrackKind::Audio && trk.enabled && !trk.muted && (!any_audio_solo || trk.solo) {
                for c in &trk.clips {
                    if c.enabled && !c.audio_mute {
                        active_audio_clip_ids.insert(c.id.as_str());
                    }
                }
            }
        }

        let mut track_meters = BTreeMap::new();
        let mut bus_buffers: BTreeMap<String, Vec<[f32; 2]>> = seq
            .buses
            .iter()
            .map(|b| (b.id.clone(), vec![[0.0, 0.0]; total_frames]))
            .collect();
        if !bus_buffers.contains_key("bus_master") {
            bus_buffers.insert("bus_master".into(), vec![[0.0, 0.0]; total_frames]);
        }

        for trk in &seq.tracks {
            let is_active_audio_track = match trk.kind {
                TrackKind::Audio | TrackKind::Video => {
                    trk.enabled && !trk.muted && (!any_audio_solo || trk.solo)
                }
                TrackKind::Subtitle => false,
            };

            if !is_active_audio_track {
                track_meters.insert(
                    trk.id.clone(),
                    ChannelMeter {
                        peak_l_db: -96.0,
                        peak_r_db: -96.0,
                        rms_l_db: -96.0,
                        rms_r_db: -96.0,
                    },
                );
                continue;
            }

            let mut trk_frames = vec![[0.0_f32; 2]; total_frames];
            let trk_ext: Option<&TrackExt> = project.and_then(|p| p.track_ext.get(&trk.id));

            for clip in &trk.clips {
                if !clip.enabled || clip.audio_mute {
                    continue;
                }
                if trk.kind == TrackKind::Video {
                    if let Some(ref linked) = clip.linked_clip_id {
                        if active_audio_clip_ids.contains(linked.as_str()) {
                            continue;
                        }
                    }
                }

                let c_start = clip.timeline_start.to_seconds();
                let c_end = (clip.timeline_start + clip.timeline_duration).to_seconds();
                let w_start = start_sec;
                let w_end = start_sec + dur_sec;
                if c_end <= w_start || c_start >= w_end {
                    continue;
                }

                let clip_ext = project.and_then(|p| p.clip_ext.get(&clip.id));
                let fade_in = clip.audio_fade_in.to_seconds().max(0.0);
                let fade_out = clip.audio_fade_out.to_seconds().max(0.0);
                let src_in_tick = clip.source_in;
                let src_in_sec = src_in_tick.to_seconds();
                let speed = clip.speed.abs().max(0.05);
                let clip_dur_sec = clip.timeline_duration.to_seconds().max(0.001);

                // Resolve clip audio buffer (MediaAsset, Multicam active angle, or nested Compound sequence).
                let owned_compound_buf: Option<DecodedAudioBuffer> = match &clip.source {
                    ClipSource::Compound { sequence_id } if depth < 4 => {
                        if let (Some(proj), Some(sub_seq)) =
                            (project, project.and_then(|p| p.find_sequence(sequence_id)))
                        {
                            let mut sub_sess = AudioMixSession::new();
                            let sub_res = sub_sess.mix_window(
                                Some(proj),
                                sub_seq,
                                sources,
                                src_in_tick,
                                clip.timeline_duration,
                                sample_rate,
                                depth + 1,
                            );
                            Some(DecodedAudioBuffer {
                                samples: Arc::new(sub_res.interleaved_stereo),
                                channels: 2,
                                sample_rate,
                            })
                        } else {
                            None
                        }
                    }
                    _ => None,
                };

                let buf_ref: Option<&DecodedAudioBuffer> = match &clip.source {
                    ClipSource::MediaAsset { asset_id } => sources.get(asset_id),
                    ClipSource::Multicam { angles, active_angle } => {
                        let angle_idx = clip_ext
                            .map(|e| e.multicam_active_angle)
                            .unwrap_or(*active_angle);
                        angles
                            .get(angle_idx)
                            .or_else(|| angles.first())
                            .and_then(|id| sources.get(id))
                    }
                    ClipSource::Compound { .. } => owned_compound_buf.as_ref(),
                    _ => None,
                };
                let Some(buf) = buf_ref else {
                    continue;
                };

                let track_backwards = trk
                    .audio_fx
                    .iter()
                    .filter(|fx| matches!(fx, AudioDspEffect::Backwards))
                    .count()
                    % 2
                    == 1;
                let effective_reverse = clip.reverse ^ track_backwards;

                let first_f = ((c_start - w_start).max(0.0) * sample_rate as f64).floor() as usize;
                let last_f = (((c_end - w_start).min(dur_sec)) * sample_rate as f64)
                    .ceil()
                    .min(total_frames as f64) as usize;

                for f_idx in first_f..last_f {
                    let timeline_t = w_start + (f_idx as f64) * inv_sr;
                    let local_t = timeline_t - c_start;
                    if local_t < 0.0 || timeline_t >= c_end {
                        continue;
                    }
                    let timeline_tick = Tick::from_seconds(timeline_t);
                    let gain_db = clip_ext
                        .and_then(|e| e.audio_gain_automation_db.as_ref())
                        .map(|tr| tr.evaluate(timeline_tick) as f32)
                        .unwrap_or(clip.audio_gain_db);
                    let pan_v = clip_ext
                        .and_then(|e| e.audio_pan_automation.as_ref())
                        .map(|tr| tr.evaluate(timeline_tick) as f32)
                        .unwrap_or(clip.audio_pan);

                    let mut env = db_to_linear(gain_db);
                    if fade_in > 1e-4 && local_t < fade_in {
                        env *= s_curve_fade(local_t / fade_in);
                    }
                    let rem = c_end - timeline_t;
                    if fade_out > 1e-4 && rem < fade_out {
                        env *= s_curve_fade(rem / fade_out);
                    }

                    let src_offset_sec = if let Some(ext) = clip_ext {
                        if !ext.speed_ramp.is_empty() {
                            integrate_speed_ramp(
                                Tick::from_seconds(local_t),
                                speed,
                                &ext.speed_ramp,
                            )
                            .to_seconds()
                        } else if effective_reverse {
                            (clip_dur_sec - local_t).max(0.0) * speed
                        } else {
                            local_t * speed
                        }
                    } else if effective_reverse {
                        (clip_dur_sec - local_t).max(0.0) * speed
                    } else {
                        local_t * speed
                    };

                    let sample = sample_stereo_at(
                        buf,
                        if owned_compound_buf.is_some() {
                            src_offset_sec
                        } else {
                            src_in_sec + src_offset_sec
                        },
                    );
                    let pan = equal_power_pan(pan_v);
                    trk_frames[f_idx][0] += sample[0] * env * pan[0] * std::f32::consts::SQRT_2;
                    trk_frames[f_idx][1] += sample[1] * env * pan[1] * std::f32::consts::SQRT_2;
                }
            }

            // Apply persistent track DSP chain (clip source offsets already handle seamless multi-block Backwards)
            let dsp_state = self
                .track_dsp
                .entry(trk.id.clone())
                .or_insert_with(|| DspChainState::new(sr_f));
            dsp_state.process_with_options(&mut trk_frames, sr_f, &trk.audio_fx, true);

            // Track-level automation / fader & pan
            let has_trk_auto = trk_ext
                .map(|e| e.automation_gain_db.is_some() || e.automation_pan.is_some())
                .unwrap_or(false);
            if has_trk_auto {
                let ext = trk_ext.unwrap();
                for (i, f) in trk_frames.iter_mut().enumerate() {
                    let t_tick = Tick::from_seconds(start_sec + (i as f64) * inv_sr);
                    let gdb = ext
                        .automation_gain_db
                        .as_ref()
                        .map(|tr| tr.evaluate(t_tick) as f32)
                        .unwrap_or(trk.volume_db);
                    let pv = ext
                        .automation_pan
                        .as_ref()
                        .map(|tr| tr.evaluate(t_tick) as f32)
                        .unwrap_or(trk.pan);
                    let g = db_to_linear(gdb);
                    let p = equal_power_pan(pv);
                    f[0] *= g * p[0] * std::f32::consts::SQRT_2;
                    f[1] *= g * p[1] * std::f32::consts::SQRT_2;
                }
            } else {
                let trk_gain = db_to_linear(trk.volume_db);
                let trk_pan = equal_power_pan(trk.pan);
                for f in &mut trk_frames {
                    f[0] *= trk_gain * trk_pan[0] * std::f32::consts::SQRT_2;
                    f[1] *= trk_gain * trk_pan[1] * std::f32::consts::SQRT_2;
                }
            }
            track_meters.insert(trk.id.clone(), compute_meter(&trk_frames));

            // Route to primary destination bus (default bus_master) + auxiliary sends
            let primary_bus_id = trk_ext
                .map(|e| e.bus_id.as_str())
                .filter(|id| !id.is_empty())
                .unwrap_or(trk.bus_id.as_str());
            let dest_bus = if bus_buffers.contains_key(primary_bus_id) {
                primary_bus_id.to_string()
            } else {
                "bus_master".to_string()
            };
            if let Some(bus_buf) = bus_buffers.get_mut(&dest_bus) {
                for (dst, src) in bus_buf.iter_mut().zip(trk_frames.iter()) {
                    dst[0] += src[0];
                    dst[1] += src[1];
                }
            }
            if let Some(ext) = trk_ext {
                for (send_bus_id, &send_gain) in &ext.sends {
                    if let Some(s_buf) = bus_buffers.get_mut(send_bus_id) {
                        for (dst, src) in s_buf.iter_mut().zip(trk_frames.iter()) {
                            dst[0] += src[0] * send_gain;
                            dst[1] += src[1] * send_gain;
                        }
                    }
                }
            }
        }

        let mut master = vec![[0.0_f32; 2]; total_frames];
        let mut bus_meters = BTreeMap::new();
        if seq.buses.is_empty() {
            // Safe fallback: sum default `bus_master` cleanly even when `seq.buses` is empty.
            if let Some(buf) = bus_buffers.remove("bus_master") {
                bus_meters.insert("bus_master".into(), compute_meter(&buf));
                for (m, b) in master.iter_mut().zip(buf.iter()) {
                    m[0] += b[0];
                    m[1] += b[1];
                }
            }
        } else {
            for bus in &seq.buses {
                if let Some(mut buf) = bus_buffers.remove(&bus.id) {
                    let active = !bus.muted && (!any_bus_solo || bus.solo);
                    if active {
                        let b_dsp = self
                            .bus_dsp
                            .entry(bus.id.clone())
                            .or_insert_with(|| DspChainState::new(sr_f));
                        b_dsp.process(&mut buf, sr_f, &bus.audio_fx);
                        let g = db_to_linear(bus.volume_db);
                        let p = equal_power_pan(bus.pan);
                        for f in &mut buf {
                            f[0] *= g * p[0] * std::f32::consts::SQRT_2;
                            f[1] *= g * p[1] * std::f32::consts::SQRT_2;
                        }
                        bus_meters.insert(bus.id.clone(), compute_meter(&buf));
                        for (m, b) in master.iter_mut().zip(buf.iter()) {
                            m[0] += b[0];
                            m[1] += b[1];
                        }
                    } else {
                        bus_meters.insert(bus.id.clone(), compute_meter(&[]));
                    }
                }
            }
        }

        let master_meter = compute_meter(&master);
        let mut loudness = compute_loudness_report(&master, sr_f);

        // Update session integrated LUFS with stateful K-weighting history
        let hs = self.k_hs.get_or_insert_with(|| Biquad::bs1770_high_shelf(sr_f));
        let hp = self.k_hp.get_or_insert_with(|| Biquad::bs1770_rlb_high_pass(sr_f));
        let mut block_e = 0.0_f64;
        for f in &master {
            let w = hp.process_frame(hs.process_frame(*f));
            block_e += (w[0] as f64).powi(2) + (w[1] as f64).powi(2);
        }
        let mean_e = block_e / (master.len().max(1) as f64);
        if mean_e > 1e-7 {
            self.k_energy_blocks.push(mean_e);
            if self.k_energy_blocks.len() > 1000 {
                self.k_energy_blocks.remove(0);
            }
            let avg: f64 =
                self.k_energy_blocks.iter().sum::<f64>() / (self.k_energy_blocks.len() as f64);
            loudness.integrated_lufs = ((-0.691 + 10.0 * avg.log10()) as f32).clamp(-96.0, 24.0);
        }

        let mut interleaved = Vec::with_capacity(total_frames * 2);
        for [l, r] in master {
            interleaved.push(l.clamp(-1.0, 1.0));
            interleaved.push(r.clamp(-1.0, 1.0));
        }

        MixResult {
            interleaved_stereo: interleaved,
            track_meters,
            bus_meters,
            master_meter,
            master_loudness: loudness,
        }
    }
}

/// Renders `[start, start + duration)` of an NLE `Sequence` into stereo PCM + meters.
pub fn mix_sequence_window(
    seq: &Sequence,
    sources: &BTreeMap<String, DecodedAudioBuffer>,
    start: Tick,
    duration: Tick,
    sample_rate: u32,
) -> MixResult {
    let mut sess = AudioMixSession::new();
    let res = sess.mix_window(None, seq, sources, start, duration, sample_rate, 0);
    let _ = apply_audio_fx_chain;
    res
}

/// Renders `[start, start + duration)` with full `Project` context (Compound clips, Track sends, Speed ramps, Automation).
pub fn mix_project_sequence_window(
    project: &Project,
    seq: &Sequence,
    sources: &BTreeMap<String, DecodedAudioBuffer>,
    start: Tick,
    duration: Tick,
    sample_rate: u32,
) -> MixResult {
    let mut sess = AudioMixSession::new();
    sess.mix_window(Some(project), seq, sources, start, duration, sample_rate, 0)
}

