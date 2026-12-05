//! PrismCut Studio Effects, Presets, Multi-Pass Glow, Particle Simulation & Transitions Engine.

pub mod ae_blur_key_matte;
pub mod ae_color_channel;
pub mod ae_distort_gen_stylize;
pub mod ae_parity_extra;
pub mod ae_sim_3d_trans;
pub mod ae_vr_text_time;
pub mod blur;
pub mod catalog;
pub mod color_fx;
pub mod distort;
pub mod extra;
pub mod glow;
pub mod keying;
pub mod particles;
pub mod pro_fx;
pub mod registry;
pub mod stylize;
pub mod transitions;

pub use catalog::{process_effect_cpu, process_effect_with_context, EffectCatalog};
pub use extra::{
    alpha_stroke_style, bevel_emboss_style, color_overlay_style, detail_enhance, echo_trail,
    gradient_overlay_style, inner_glow_style, inner_shadow_style, outer_glow_style,
    perspective_tilt, satin_style, set_channels, sharpen_basic, unmult_alpha,
};
pub use glow::{apply_deep_glow, apply_halation, apply_light_rays, apply_light_sweep, DeepGlowParams};
pub use particles::{render_particles, ParticleParams};
pub use pro_fx::{
    advanced_lightning, advanced_spill_suppress, apply_effect_mask, calculations_blend,
    color_balance_hls, compute_fft_spectrum_bands, corner_pin, curves_fx, displacement_map,
    echo_temporal, generate_audio_spectrum_live, liquify_warp, mesh_warp, optical_flow_interpolate,
    optical_flow_retime_fx, posterize_time, radio_waves, set_matte, solve_homography_uv,
    time_displacement, EffectEvalContext,
};
pub use registry::{
    EffectCategory, EffectDescriptor, EffectPreset, ParamKind, ParamMap, ParamSpec, ParamValue,
};
pub use transitions::{apply_transition, TransitionKind, TransitionParams};

#[cfg(test)]
mod tests {
    use super::*;
    use prism_color::PixelBuffer;

    fn make_spot_buffer(w: u32, h: u32) -> PixelBuffer {
        let mut buf = PixelBuffer::filled(w, h, [0.02, 0.02, 0.03, 1.0]);
        for y in (h / 2 - 4)..(h / 2 + 4) {
            for x in (w / 2 - 4)..(w / 2 + 4) {
                buf.data[y as usize * w as usize + x as usize] = [1.0, 0.9, 0.7, 1.0];
            }
        }
        buf
    }

    #[test]
    fn deep_glow_scatters_multi_scale_energy() {
        let src = make_spot_buffer(96, 96);
        let out = apply_deep_glow(&src, &DeepGlowParams {
            threshold: 0.4,
            intensity: 1.5,
            radius_px: 48.0,
            ..Default::default()
        });
        // Far from center (e.g. 16 px away) must receive smooth positive glow scatter
        let near = out.get_clamped(48 + 8, 48)[0];
        let mid = out.get_clamped(48 + 18, 48)[0];
        let far = out.get_clamped(48 + 32, 48)[0];
        assert!(near > mid && mid > far && far > 0.02, "near={near} mid={mid} far={far}");
    }

    #[test]
    fn every_registered_effect_processes_without_panic() {
        let cat = EffectCatalog::builtin();
        assert!(cat.descriptors.len() >= 90, "expected >=90 descriptors, got {}", cat.descriptors.len());
        assert!(cat.presets.len() >= 36, "expected >=36 presets, got {}", cat.presets.len());
        assert!(TransitionKind::ALL.len() >= 36, "expected >=36 transitions, got {}", TransitionKind::ALL.len());
        let src = make_spot_buffer(48, 48);
        for desc in &cat.descriptors {
            let params = desc.default_params();
            let out = process_effect_cpu(&cat, &desc.id, &params, &src, 1.25, 30);
            assert_eq!(out.width, 48);
            assert_eq!(out.height, 48);
            // Verify real modification on non-identity effects
            if matches!(
                desc.id.as_str(),
                "fx.glow.deep"
                    | "fx.glow.lens_flare"
                    | "fx.glow.edge_glow"
                    | "fx.channel.invert"
                    | "fx.blur.gaussian"
                    | "fx.blur.lens_bokeh"
                    | "fx.color.tritone"
                    | "fx.stylize.cartoon_cel"
                    | "fx.style.bevel_emboss"
                    | "fx.perspective.tilt"
            ) {
                assert!(out.rmse(&src) > 0.001, "effect {} made no change", desc.id);
            }
        }
    }

    #[test]
    fn all_transitions_satisfy_boundary_conditions() {
        let a = PixelBuffer::filled(40, 40, [0.9, 0.1, 0.1, 1.0]);
        let b = PixelBuffer::filled(40, 40, [0.1, 0.1, 0.9, 1.0]);
        for &kind in TransitionKind::ALL {
            let p = TransitionParams { kind, ..Default::default() };
            let start = apply_transition(&a, &b, 0.0, &p);
            let mid = apply_transition(&a, &b, 0.5, &p);
            let end = apply_transition(&a, &b, 1.0, &p);
            assert!(start.rmse(&a) < 1e-5, "{:?} t=0 mismatch", kind);
            assert!(end.rmse(&b) < 1e-5, "{:?} t=1 mismatch", kind);
            assert!(mid.rmse(&a) > 0.01 || mid.rmse(&b) > 0.01, "{:?} t=0.5 static", kind);
        }
    }

    #[test]
    fn particles_are_deterministic_for_same_seed() {
        let src = PixelBuffer::filled(64, 64, [0.0, 0.0, 0.0, 1.0]);
        let p = ParticleParams::default();
        let r1 = render_particles(&src, 1.5, &p);
        let r2 = render_particles(&src, 1.5, &p);
        assert_eq!(r1.rmse(&r2), 0.0);
        assert!(r1.rmse(&src) > 0.01);
    }

    #[test]
    fn beginner_creative_search_finds_glow_presets() {
        let cat = EffectCatalog::builtin();
        let (_, presets) = cat.search("blue cinematic glow");
        assert!(presets.iter().any(|p| p.id == "preset.glow.blue_cinematic"));
    }

    #[test]
    fn all_presets_match_descriptor_params_and_bounds() {
        let cat = EffectCatalog::builtin();
        assert!(cat.descriptors.len() >= 110);
        for p in &cat.presets {
            let desc = cat
                .find(&p.effect_id)
                .unwrap_or_else(|| panic!("preset {} references unknown {}", p.id, p.effect_id));
            for (k, val) in &p.overrides {
                let spec = desc
                    .params
                    .iter()
                    .find(|s| &s.id == k)
                    .unwrap_or_else(|| panic!("preset {} key {} missing on {}", p.id, k, p.effect_id));
                match (&spec.kind, val) {
                    (ParamKind::Float { min, max, .. }, ParamValue::Float(v)) => {
                        assert!(v >= min && v <= max, "preset {} param {}={} outside [{},{}]", p.id, k, v, min, max);
                    }
                    (ParamKind::Enum { options }, ParamValue::Enum(idx)) => {
                        assert!(*idx < options.len(), "preset {} enum {}={} >= {}", p.id, k, idx, options.len());
                    }
                    _ => {}
                }
            }
        }
    }

    #[test]
    fn sharpen_premul_unlimited_particles_and_pro_fx_work() {
        // 1. Sharpen scaling + premul safety
        let mut edge = PixelBuffer::filled(32, 32, [0.2, 0.2, 0.2, 1.0]);
        for y in 0..32 {
            for x in 16..32 {
                edge.data[y * 32 + x] = [0.8, 0.8, 0.8, 1.0];
            }
        }
        let sharp = sharpen_basic(&edge, 1.0);
        // Right side adjacent to step edge must overshoot above 0.8 visibly
        assert!(sharp.get_clamped(16, 16)[0] > 0.9, "sharpen scaled too weakly: {:?}", sharp.get_clamped(16, 16));

        let semitrans = PixelBuffer::filled(16, 16, [0.4, 0.2, 0.1, 0.5]);
        let unm = unmult_alpha(&semitrans, 1.0);
        for p in &unm.data {
            assert!(p[0] <= p[3] + 1e-4 && p[1] <= p[3] + 1e-4, "premul invariant broken: {:?}", p);
        }

        // 2. Particles late on timeline (>25 minutes!) still emit cleanly
        let dark = PixelBuffer::filled(48, 48, [0.0, 0.0, 0.0, 1.0]);
        let late_p = render_particles(&dark, 1500.0, &ParticleParams::default());
        assert!(late_p.rmse(&dark) > 0.01, "particles froze after 2000 births!");

        // 3. Temporal echo, Corner Pin, Live FFT Spectrum, Lightning, Radio Waves & Per-Effect Masking
        let cat = EffectCatalog::builtin();
        let src = make_spot_buffer(48, 48);
        let past_fetcher = |t: f64| -> Option<PixelBuffer> {
            let mut b = PixelBuffer::filled(48, 48, [0.0, 0.0, 0.0, 1.0]);
            let px = ((t * 10.0) as usize).clamp(4, 42);
            b.data[24 * 48 + px] = [0.8, 0.3, 0.1, 1.0];
            Some(b)
        };
        let audio_pcm: Vec<f32> = (0..512)
            .flat_map(|i| {
                let v = 0.8 * (2.0 * std::f32::consts::PI * 880.0 * i as f32 / 48_000.0).sin();
                [v, v]
            })
            .collect();
        let mut mask = PixelBuffer::new(48, 48);
        for y in 0..48 {
            for x in 0..24 {
                mask.data[y * 48 + x] = [0.0, 0.0, 0.0, 1.0];
            }
        }
        let ctx = EffectEvalContext {
            time_sec: 1.5,
            fps: 30,
            frame_index: 45,
            temporal_frame: Some(&past_fetcher),
            secondary_layer: None,
            audio_window: Some(&audio_pcm),
            mask_matte: Some(&mask),
            ..Default::default()
        };
        let d_echo = cat.find("fx.time.echo").unwrap();
        let echoed = process_effect_with_context(&cat, "fx.time.echo", &d_echo.default_params(), &src, &ctx);
        // Right half (x=36) has mask=0 so must remain unmasked original background
        assert_eq!(echoed.get_clamped(36, 24), src.get_clamped(36, 24));
        // Left half (x=14) overlaps past_fetcher at t~1.45 -> shifted color present
        assert!(echoed.get_clamped(14, 24)[0] > 0.05);

        let d_fft = cat.find("fx.gen.audio_spectrum").unwrap();
        let spec = process_effect_with_context(
            &cat,
            "fx.gen.audio_spectrum",
            &d_fft.default_params(),
            &dark,
            &EffectEvalContext {
                time_sec: 0.5,
                audio_window: Some(&audio_pcm),
                ..Default::default()
            },
        );
        assert!(spec.rmse(&dark) > 0.01);

        let d_cp = cat.find("fx.distort.corner_pin").unwrap();
        let mut cp_params = d_cp.default_params();
        cp_params.insert("top_left".into(), ParamValue::Vec2([0.1, 0.1]));
        cp_params.insert("bottom_right".into(), ParamValue::Vec2([0.9, 0.9]));
        let warped = process_effect_cpu(&cat, "fx.distort.corner_pin", &cp_params, &src, 0.0, 0);
        assert!(warped.get_clamped(0, 0)[3] < 0.01);

        let d_ltn = cat.find("fx.gen.lightning").unwrap();
        let bolt = process_effect_cpu(&cat, "fx.gen.lightning", &d_ltn.default_params(), &dark, 0.0, 1);
        assert!(bolt.rmse(&dark) > 0.01);

        // 4. Functional assertions for newly wired AE Color/Channel/Blur/Key/Matte/Noise/Distort/Stylize/Gen/VR/Text/Time effects
        let mut grad_src = src.clone();
        for y in 0..48 {
            for x in 0..48 {
                let p = &mut grad_src.data[y * 48 + x];
                p[0] = (p[0] + 0.04 * ((x * 7 + y * 3) % 5) as f32 * 0.25).clamp(0.0, 1.0);
                p[1] = (p[1] + 0.03 * (y as f32 / 48.0)).clamp(0.0, 1.0);
                if x < 10 || y < 10 {
                    *p = [p[0] * 0.1, p[1] * 0.1, p[2] * 0.1, 0.0];
                }
            }
        }
        let ctx_unmasked = EffectEvalContext {
            time_sec: 1.5,
            fps: 30,
            frame_index: 45,
            temporal_frame: Some(&past_fetcher),
            secondary_layer: Some(&|_| Some(src.clone())),
            audio_window: Some(&audio_pcm),
            mask_matte: None,
            ..Default::default()
        };
        for eid in [
            "fx.color.auto_color",
            "fx.color.colorama",
            "fx.channel.minimax",
            "fx.blur.cc_cross",
            "fx.blur.smart",
            "fx.key.color_diff",
            "fx.matte.refine_hard",
            "fx.noise.match_grain",
            "fx.distort.cc_page_turn",
            "fx.distort.cc_power_pin",
            "fx.distort.warp",
            "fx.stylize.cc_kaleida",
            "fx.stylize.roughen_edges",
            "fx.gen.audio_waveform",
            "fx.gen.cell_pattern",
            "fx.gen.fractal",
            "fx.gen.paint_bucket",
            "fx.vr.rotate_sphere",
            "fx.vr.sphere_to_plane",
            "fx.text.numbers",
            "fx.text.timecode",
            "fx.time.pixel_motion_blur",
            "fx.3d.cryptomatte",
            "fx.3d.depth_of_field",
            "fx.3d.fog_3d",
            "fx.perspective.cc_sphere",
            "fx.perspective.bevel_alpha",
            "fx.sim.cc_ball_action",
            "fx.sim.caustics",
            "fx.sim.wave_world",
            "fx.trans.cc_jaws",
            "fx.trans.radial_wipe",
            "fx.util.face_measurements",
            // AE Parity Extra (14 new + verified fx.trans.cc_scale_wipe)
            "fx.channel.shift_channels",
            "fx.color.cc_toner",
            "fx.color.shadow_highlight",
            "fx.distort.puppet_warp",
            "fx.channel.stereo_3d_controls",
            "fx.vr.chromatic_aberrations",
            "fx.matte.roto_refine_edge",
            "fx.perspective.basic_3d",
            "fx.text.basic_text",
            "fx.text.path_text",
            "fx.video.reduce_interlace_flicker",
            "fx.sim.cc_particle_world",
            "fx.time.cc_wide_time",
            "fx.time.timewarp",
            "fx.trans.cc_scale_wipe",
        ] {
            let desc = cat.find(eid).unwrap_or_else(|| panic!("missing descriptor {eid}"));
            let res = process_effect_with_context(&cat, eid, &desc.default_params(), &grad_src, &ctx_unmasked);
            assert_eq!((res.width, res.height), (grad_src.width, grad_src.height), "{eid} dim mismatch");
            assert!(res.rmse(&grad_src) > 1e-4, "{eid} appears to be a no-op");
        }
        // 5. Catalog integrity: unique IDs & full 330+ AE/EffectCraft suite count
        let uniq: std::collections::BTreeSet<&str> = cat.descriptors.iter().map(|d| d.id.as_str()).collect();
        assert_eq!(uniq.len(), cat.descriptors.len(), "duplicate effect IDs registered");
        assert!(cat.descriptors.len() >= 330, "expected >=330 registered effects, found {}", cat.descriptors.len());
        println!("PRISM_EFFECTS_UNIQUE_COUNT={}", uniq.len());
    }
}

