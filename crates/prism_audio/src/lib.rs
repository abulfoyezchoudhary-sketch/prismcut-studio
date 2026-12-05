//! PrismCut Studio multi-track Fairlight-inspired audio mixer, persistent stateful DSP rack,
//! BS.1770 LUFS & dBTP metering, and lock-free `cpal` desktop audio output.

pub mod dsp;
pub mod mixer;
pub mod playback;

pub use dsp::{apply_audio_fx_chain, Biquad, DspChainState, FreeverbState};
pub use mixer::{
    compute_loudness_report, compute_meter, db_to_linear, equal_power_pan, linear_to_db,
    mix_project_sequence_window, mix_sequence_window, sample_stereo_at, AudioMixSession,
    ChannelMeter, DecodedAudioBuffer, LoudnessReport, MixResult,
};
pub use playback::{AudioError, AudioOutputPlayer};

#[cfg(test)]
mod tests {
    use super::*;
    use prism_color::BlendMode;
    use prism_project::{
        AnimatedTransform, AudioDspEffect, ClipSource, ColorGrade, LayerStyles, Project,
        TimelineClip, Track, TrackKind, TrackMatteMode,
    };
    use prism_time::Tick;
    use std::collections::BTreeMap;
    use std::sync::Arc;

    #[test]
    fn multi_track_mix_fades_pan_and_dsp_work() {
        let mut proj = Project::new_starter("Audio Test");
        let sr = 48_000u32;
        let mut samples = Vec::with_capacity(sr as usize * 2);
        for i in 0..sr {
            let v = 0.5 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / sr as f32).sin();
            samples.push(v);
            samples.push(v);
        }
        let mut sources = BTreeMap::new();
        sources.insert(
            "asset_sine".to_string(),
            DecodedAudioBuffer {
                samples: Arc::new(samples),
                channels: 2,
                sample_rate: sr,
            },
        );

        let seq = proj.sequences.first_mut().unwrap();
        let a1 = seq
            .tracks
            .iter_mut()
            .find(|t| t.kind == TrackKind::Audio)
            .unwrap();
        a1.clips.push(TimelineClip {
            id: "aclip_1".into(),
            name: "Sine 440".into(),
            source: ClipSource::MediaAsset {
                asset_id: "asset_sine".into(),
            },
            timeline_start: Tick::ZERO,
            timeline_duration: Tick::from_seconds(1.0),
            source_in: Tick::ZERO,
            speed: 1.0,
            enabled: true,
            locked: false,
            opacity: 1.0,
            blend_mode: BlendMode::Normal,
            transform: AnimatedTransform::default(),
            effects: Vec::new(),
            grade: ColorGrade::default(),
            audio_gain_db: 0.0,
            audio_pan: -1.0,
            audio_mute: false,
            audio_fade_in: Tick::from_seconds(0.1),
            audio_fade_out: Tick::ZERO,
            linked_clip_id: None,
            reverse: false,
            freeze_frame_tick: None,
            masks: Vec::new(),
            track_matte: TrackMatteMode::None,
            styles: LayerStyles::default(),
        });
        a1.audio_fx
            .push(AudioDspEffect::Limiter { ceiling_db: -3.0 });

        let mix = mix_sequence_window(
            seq,
            &sources,
            Tick::ZERO,
            Tick::from_seconds(0.5),
            sr,
        );
        assert_eq!(mix.interleaved_stereo.len(), 24_000 * 2);
        assert!(mix.master_meter.peak_l_db > -12.0);
        assert!(mix.master_meter.peak_r_db < -40.0);
        assert!(mix.master_meter.peak_l_db <= -2.7);
        assert!(mix.master_loudness.momentary_lufs > -30.0);
    }

    #[test]
    fn video_track_audio_empty_buses_and_persistent_reverb_tail_work() {
        let mut proj = Project::new_starter("Video Audio + Tail");
        let sr = 48_000u32;
        let mut samples = Vec::with_capacity(sr as usize * 2);
        for i in 0..sr {
            let v = if i < 24_000 {
                0.4 * (2.0 * std::f32::consts::PI * 330.0 * i as f32 / sr as f32).sin()
            } else {
                0.0
            };
            samples.push(v);
            samples.push(v);
        }
        let mut sources = BTreeMap::new();
        sources.insert(
            "v_sine".to_string(),
            DecodedAudioBuffer {
                samples: Arc::new(samples),
                channels: 2,
                sample_rate: sr,
            },
        );
        let seq = proj.sequences.first_mut().unwrap();
        // Clear buses to verify empty `seq.buses` still produces audio via `bus_master` fallback
        seq.buses.clear();
        let v1 = seq
            .tracks
            .iter_mut()
            .find(|t| t.kind == TrackKind::Video)
            .unwrap();
        v1.audio_fx.push(AudioDspEffect::Reverb {
            room_size: 0.85,
            damping: 0.35,
            mix: 0.5,
        });
        v1.clips.push(TimelineClip {
            id: "vclip_1".into(),
            name: "Video With Audio".into(),
            source: ClipSource::MediaAsset {
                asset_id: "v_sine".into(),
            },
            timeline_start: Tick::ZERO,
            timeline_duration: Tick::from_seconds(1.0),
            source_in: Tick::ZERO,
            speed: 1.0,
            enabled: true,
            locked: false,
            opacity: 1.0,
            blend_mode: BlendMode::Normal,
            transform: AnimatedTransform::default(),
            effects: Vec::new(),
            grade: ColorGrade::default(),
            audio_gain_db: 0.0,
            audio_pan: 0.0,
            audio_mute: false,
            audio_fade_in: Tick::ZERO,
            audio_fade_out: Tick::ZERO,
            linked_clip_id: None,
            reverse: false,
            freeze_frame_tick: None,
            masks: Vec::new(),
            track_matte: TrackMatteMode::None,
            styles: LayerStyles::default(),
        });

        let seq_snap = proj.sequences[0].clone();
        let mut sess = AudioMixSession::new();
        let block1 = sess.mix_window(
            Some(&proj),
            &seq_snap,
            &sources,
            Tick::ZERO,
            Tick::from_seconds(0.5),
            sr,
            0,
        );
        assert!(
            block1.master_meter.peak_l_db > -20.0,
            "video track clip + empty seq.buses must emit audio"
        );
        // Second 0.5s block has silent dry source, but persistent Freeverb state must preserve wet tail!
        let block2 = sess.mix_window(
            Some(&proj),
            &seq_snap,
            &sources,
            Tick::from_seconds(0.5),
            Tick::from_seconds(0.25),
            sr,
            0,
        );
        assert!(
            block2.master_meter.peak_l_db > -65.0,
            "persistent reverb tail lost across slice: {:?}",
            block2.master_meter
        );

        // Exercise all new DSP nodes (`ParametricEq4`, `NoiseGate`, `StereoWidth`, `ChorusFlange`, `Distortion`)
        let mut chain = DspChainState::new(sr as f32);
        let mut fx_buf = vec![[0.25_f32, -0.15_f32]; 1024];
        chain.process(
            &mut fx_buf,
            sr as f32,
            &[
                AudioDspEffect::ParametricEq4 {
                    bands: [
                        [80.0, 2.0, 0.7],
                        [400.0, -1.5, 1.2],
                        [2500.0, 3.0, 1.0],
                        [10000.0, 1.5, 0.8],
                    ],
                },
                AudioDspEffect::NoiseGate {
                    threshold_db: -40.0,
                    ratio: 4.0,
                    attack_ms: 2.0,
                    release_ms: 60.0,
                },
                AudioDspEffect::StereoWidth { width: 1.4 },
                AudioDspEffect::ChorusFlange {
                    rate_hz: 1.5,
                    depth_ms: 6.0,
                    mix: 0.4,
                },
                AudioDspEffect::Distortion {
                    drive_db: 8.0,
                    tone_hz: 5000.0,
                    mix: 0.35,
                },
            ],
        );
        assert!(fx_buf.iter().any(|&[l, r]| l.is_finite() && r.is_finite() && l.abs() > 1e-4));
    }

    #[test]
    fn solo_mutes_other_tracks() {
        let mut t1 = Track {
            id: "a1".into(),
            name: "A1".into(),
            kind: TrackKind::Audio,
            enabled: true,
            muted: false,
            solo: false,
            locked: false,
            volume_db: 0.0,
            pan: 0.0,
            bus_id: "bus_master".into(),
            clips: Vec::new(),
            transitions: Vec::new(),
            audio_fx: Vec::new(),
        };
        let mut t2 = t1.clone();
        t2.id = "a2".into();
        t2.solo = true;
        t1.clips.push(TimelineClip {
            id: "c1".into(),
            name: "loud".into(),
            source: ClipSource::MediaAsset {
                asset_id: "tone".into(),
            },
            timeline_start: Tick::ZERO,
            timeline_duration: Tick::from_seconds(1.0),
            source_in: Tick::ZERO,
            speed: 1.0,
            enabled: true,
            locked: false,
            opacity: 1.0,
            blend_mode: BlendMode::Normal,
            transform: AnimatedTransform::default(),
            effects: Vec::new(),
            grade: ColorGrade::default(),
            audio_gain_db: 0.0,
            audio_pan: 0.0,
            audio_mute: false,
            audio_fade_in: Tick::ZERO,
            audio_fade_out: Tick::ZERO,
            linked_clip_id: None,
            reverse: false,
            freeze_frame_tick: None,
            masks: Vec::new(),
            track_matte: TrackMatteMode::None,
            styles: LayerStyles::default(),
        });
        let mut proj = Project::new_starter("Solo Test");
        let seq = proj.sequences.first_mut().unwrap();
        seq.tracks = vec![t1, t2];

        let mut sources = BTreeMap::new();
        sources.insert(
            "tone".into(),
            DecodedAudioBuffer {
                samples: Arc::new(vec![0.5; 48_000]),
                channels: 2,
                sample_rate: 48_000,
            },
        );
        let mix = mix_sequence_window(seq, &sources, Tick::ZERO, Tick::from_seconds(0.25), 48_000);
        assert!(mix.master_meter.peak_l_db <= -90.0);
    }

    #[test]
    fn extended_ae_and_capcut_audio_dsp_effects_work() {
        let sr = 48_000.0;
        let mut chain = dsp::DspChainState::new(sr);
        let fx = vec![
            AudioDspEffect::Tone {
                waveform: 0,
                freq_hz: 440.0,
                level_db: -6.0,
                blend_original: false,
            },
            AudioDspEffect::BassTreble {
                bass_db: 4.0,
                treble_db: -2.0,
            },
            AudioDspEffect::HighLowPass {
                high_pass_hz: 80.0,
                low_pass_hz: 12000.0,
            },
            AudioDspEffect::Modulator {
                mode: 0,
                waveform: 0,
                rate_hz: 6.0,
                depth: 0.5,
            },
            AudioDspEffect::StereoMixer {
                left_to_left: 0.9,
                right_to_left: 0.1,
                left_to_right: 0.1,
                right_to_right: 0.9,
            },
            AudioDspEffect::LoudNorm {
                target_lufs: -14.0,
                true_peak_db: -1.0,
            },
            AudioDspEffect::AutoDuck {
                duck_db: -8.0,
                threshold_db: -30.0,
                attack_ms: 5.0,
                release_ms: 60.0,
            },
            AudioDspEffect::Backwards,
        ];
        let mut frames = vec![[0.0f32; 2]; 4800];
        chain.process(&mut frames, sr, &fx);
        let max_amp = frames.iter().map(|&[l, r]| l.abs().max(r.abs())).fold(0.0f32, f32::max);
        assert!(max_amp > 0.05 && max_amp <= 1.0, "max_amp={max_amp}");
    }
}

