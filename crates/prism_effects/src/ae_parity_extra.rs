//! After Effects Parity Extra Effects:
//! Shift Channels, CC Toner, Shadow/Highlight, Puppet, Stereo 3D Controls,
//! VR Chromatic Aberrations, Roto Brush & Refine Edge, Basic 3D, Basic Text,
//! Path Text, Reduce Interlace Flicker, CC Particle World, CC Wide Time, Timewarp.

use crate::blur::gaussian_blur;
use crate::pro_fx::{optical_flow_interpolate, EffectEvalContext};
use crate::registry::*;
use prism_color::PixelBuffer;
use rayon::prelude::*;

pub(crate) fn register_descriptors(out: &mut Vec<EffectDescriptor>) {
    use EffectCategory::{
        BlurAndSharpen, Channel, ColorCorrection, Distortion, Generate, KeyingAndMatte,
        ParticlesAndSim, PerspectiveAnd3D, Time,
    };

    out.extend([
        make_desc(
            "fx.channel.shift_channels",
            "Shift Channels",
            Channel,
            "Remaps Red, Green, Blue, and Alpha channels from any source channel, luminance, full on, or full off.",
            "Swap RGB channels, extract luminance as alpha, or isolate individual color planes.",
            &["shift channels", "channel", "remap", "alpha", "luminance"],
            false,
            vec![
                e_param("take_red", "Take Red From", 1, vec!["Red", "Green", "Blue", "Alpha", "Luminance", "Full On", "Full Off"], true, "Source for output Red channel."),
                e_param("take_green", "Take Green From", 2, vec!["Red", "Green", "Blue", "Alpha", "Luminance", "Full On", "Full Off"], true, "Source for output Green channel."),
                e_param("take_blue", "Take Blue From", 0, vec!["Red", "Green", "Blue", "Alpha", "Luminance", "Full On", "Full Off"], true, "Source for output Blue channel."),
                e_param("take_alpha", "Take Alpha From", 3, vec!["Red", "Green", "Blue", "Alpha", "Luminance", "Full On", "Full Off"], true, "Source for output Alpha channel."),
            ],
        ),
        make_desc(
            "fx.color.cc_toner",
            "CC Toner",
            ColorCorrection,
            "Duotone, Tritone, and Pentone tonal remapping across shadows, midtones, and highlights.",
            "Grade footage with rich multi-stop monochrome or stylized cinematic tint ramps.",
            &["cc toner", "tritone", "pentone", "duotone", "tint", "grade"],
            false,
            vec![
                e_param("tones", "Tones", 1, vec!["Duotone", "Tritone", "Pentone"], true, "Number of tonal color stops."),
                c_param("highlights", "Highlights", [1.0, 0.96, 0.85, 1.0], true, "Brightest highlight stop."),
                c_param("brights", "Bright Tones", [0.85, 0.65, 0.42, 1.0], false, "Upper-mid stop (Pentone)."),
                c_param("midtones", "Midtones", [0.55, 0.34, 0.22, 1.0], true, "Midtone stop."),
                c_param("darks", "Dark Tones", [0.22, 0.14, 0.18, 1.0], false, "Lower-mid stop (Pentone)."),
                c_param("shadows", "Shadows", [0.04, 0.04, 0.08, 1.0], true, "Deepest shadow stop."),
                f_param("blend", "Blend w. Original", 0.0, 0.0, 1.0, 0.02, "", true, "Mix back toward original image."),
            ],
        ),
        make_desc(
            "fx.color.shadow_highlight",
            "Shadow/Highlight",
            ColorCorrection,
            "Local luminance-mask bilateral shadow lift and highlight recovery with midtone contrast.",
            "Recover detail in crushed shadows or blown-out skies without washing out midtones.",
            &["shadow", "highlight", "recovery", "hdr", "tone mapping"],
            false,
            vec![
                f_param("shadow_amount", "Shadow Amount", 0.35, 0.0, 1.0, 0.02, "", true, "Lift dark regions."),
                f_param("highlight_amount", "Highlight Amount", 0.35, 0.0, 1.0, 0.02, "", true, "Recover bright regions."),
                f_param("midtone_contrast", "Midtone Contrast", 0.15, -1.0, 1.0, 0.02, "", false, "Local midtone punch."),
                f_param("radius", "Tonal Width / Radius", 6.0, 1.0, 24.0, 0.5, "px", false, "Local luminance neighborhood radius."),
                f_param("color_correction", "Color Correction", 0.25, 0.0, 1.0, 0.02, "", false, "Restore saturation in lifted areas."),
            ],
        ),
        make_desc(
            "fx.distort.puppet_warp",
            "Puppet",
            Distortion,
            "Localized Moving-Least-Squares (MLS) / radial RBF control-pin mesh deformation.",
            "Bend limbs, deform characters, or apply localized organic elastic pulls.",
            &["puppet", "pin", "warp", "mesh", "rig", "distort"],
            false,
            vec![
                v2_param("pin1_pos", "Pin 1 Position", [0.35, 0.45], true, "Normalized pin 1 anchor."),
                v2_param("pin1_delta", "Pin 1 Offset", [0.06, -0.05], true, "Pin 1 displacement."),
                v2_param("pin2_pos", "Pin 2 Position", [0.65, 0.55], true, "Normalized pin 2 anchor."),
                v2_param("pin2_delta", "Pin 2 Offset", [-0.05, 0.04], true, "Pin 2 displacement."),
                v2_param("pin3_pos", "Pin 3 Anchor", [0.5, 0.8], false, "Starch / anchor pin 3."),
                v2_param("pin3_delta", "Pin 3 Offset", [0.0, 0.0], false, "Pin 3 displacement."),
                f_param("rigidity", "Rigidity Radius", 0.32, 0.08, 1.0, 0.02, "", true, "Falloff stiffness around pins."),
            ],
        ),
        make_desc(
            "fx.channel.stereo_3d_controls",
            "Stereo 3D Controls",
            Channel,
            "Stereoscopic 3D parallax convergence and anaglyph / side-by-side / over-under formatter.",
            "Preview stereoscopic depth, adjust convergence, or generate red/cyan anaglyph 3D.",
            &["stereo 3d", "anaglyph", "vr", "parallax", "convergence"],
            false,
            vec![
                e_param("mode", "3D Glasses / Layout", 0, vec!["Red/Cyan Anaglyph", "Side-by-Side", "Over/Under", "Parallax Difference"], true, "Stereo output layout."),
                f_param("convergence", "Convergence Shift", 0.015, -0.1, 0.1, 0.002, "", true, "Zero-parallax plane offset."),
                f_param("separation", "Eye Separation", 0.025, 0.0, 0.15, 0.002, "", true, "Inter-ocular parallax spread."),
                b_param("swap_eyes", "Swap Left/Right", false, false, "Flip left and right eye channels."),
            ],
        ),
        make_desc(
            "fx.vr.chromatic_aberrations",
            "VR Chromatic Aberrations",
            PerspectiveAnd3D,
            "Spherical equirectangular radial RGB dispersion with cosine-latitude seam-safe sampling.",
            "Add realistic lens color fringing or cyber optic dispersion to 360 VR plates.",
            &["vr chromatic aberrations", "vr", "360", "dispersion", "rgb split"],
            false,
            vec![
                f_param("red_dist", "Red Dispersion", 0.014, -0.1, 0.1, 0.002, "", true, "Radial red shift in spherical space."),
                f_param("green_dist", "Green Dispersion", 0.0, -0.1, 0.1, 0.002, "", false, "Radial green shift."),
                f_param("blue_dist", "Blue Dispersion", -0.014, -0.1, 0.1, 0.002, "", true, "Radial blue shift."),
                f_param("fov_falloff", "Falloff", 1.5, 0.2, 4.0, 0.1, "", false, "Distance exponent from center."),
            ],
        ),
        make_desc(
            "fx.matte.roto_refine_edge",
            "Roto Brush & Refine Edge",
            KeyingAndMatte,
            "Sobel edge-aware foreground matte refinement with feathering, edge shift, contrast, and color decontamination.",
            "Clean hair, fur, and soft roto edges while removing background color spill.",
            &["roto brush", "refine edge", "matte", "decontaminate", "feather"],
            false,
            vec![
                f_param("feather", "Feather", 2.0, 0.0, 16.0, 0.25, "px", true, "Edge softness radius."),
                f_param("contrast", "Contrast", 0.35, 0.0, 1.0, 0.02, "", true, "Sharpen matte transition."),
                f_param("shift_edge", "Shift Edge", 0.1, -1.0, 1.0, 0.02, "", true, "Expand or contract matte boundary."),
                f_param("decontaminate", "Decontaminate Edge Colors", 0.55, 0.0, 1.0, 0.02, "", true, "Pull clean interior foreground RGB into edge pixels."),
                e_param("view_mode", "View", 0, vec!["Composite", "Matte Only", "Edge Band"], false, "Diagnostic matte view."),
            ],
        ),
        make_desc(
            "fx.perspective.basic_3d",
            "Basic 3D",
            PerspectiveAnd3D,
            "3D card perspective transform with swivel (Y), tilt (X), camera distance, and specular highlight.",
            "Flip, tilt, or spin 2D layers in 3D space with metallic specular sheen.",
            &["basic 3d", "swivel", "tilt", "perspective", "specular"],
            false,
            vec![
                f_param("swivel", "Swivel (Y)", 22.0, -180.0, 180.0, 1.0, "deg", true, "Horizontal Y-axis rotation."),
                f_param("tilt", "Tilt (X)", -12.0, -180.0, 180.0, 1.0, "deg", true, "Vertical X-axis rotation."),
                f_param("distance", "Distance to Image", 1.15, 0.3, 4.0, 0.05, "", true, "Camera Z distance."),
                b_param("specular", "Specular Highlight", true, true, "Enable directional specular glint."),
                f_param("specular_intensity", "Specular Intensity", 0.45, 0.0, 2.0, 0.05, "", false, "Glint brightness."),
            ],
        ),
        make_desc(
            "fx.text.basic_text",
            "Basic Text",
            Generate,
            "Procedural 5x7 crisp bitmap glyph renderer with tracking, stroke outline, and alpha compositing.",
            "Burn crisp titles, labels, or watermarks directly inside an effect stack.",
            &["basic text", "title", "text", "glyph", "caption"],
            false,
            vec![
                e_param("preset_text", "Text Preset", 0, vec!["PRISMCUT", "STUDIO", "AE PARITY", "RENDER 4K", "ACTION"], true, "Built-in text string."),
                f_param("size", "Font Scale", 2.0, 1.0, 8.0, 0.25, "x", true, "Bitmap glyph scale."),
                f_param("tracking", "Tracking", 1.0, 0.0, 6.0, 0.25, "px", false, "Extra horizontal spacing."),
                v2_param("position", "Position", [0.5, 0.5], true, "Normalized center anchor."),
                c_param("fill_color", "Fill Color", [1.0, 0.98, 0.92, 1.0], true, "Glyph fill color."),
                f_param("stroke_width", "Stroke Width", 1.0, 0.0, 3.0, 0.5, "px", false, "Outline width."),
                c_param("stroke_color", "Stroke Color", [0.05, 0.08, 0.14, 1.0], false, "Outline color."),
                b_param("composite_on_source", "Composite On Original", true, false, "Overlay on source vs transparent."),
            ],
        ),
        make_desc(
            "fx.text.path_text",
            "Path Text",
            Generate,
            "Renders crisp procedural glyphs aligned along a parametric wave-bezier path with tangent rotation.",
            "Animate curved titles, wavy captions, or circular callouts.",
            &["path text", "curved text", "wave", "text", "title"],
            false,
            vec![
                e_param("preset_text", "Text Preset", 0, vec!["PRISMCUT", "WAVE PATH", "MOTION FX", "STUDIO 3D"], true, "Built-in text string."),
                f_param("amplitude", "Wave Amplitude", 0.14, -0.4, 0.4, 0.01, "", true, "Vertical curve amplitude."),
                f_param("frequency", "Wave Frequency", 1.5, 0.25, 4.0, 0.1, "", true, "Curve cycles across width."),
                f_param("phase", "Path Phase", 0.0, -180.0, 180.0, 5.0, "deg", true, "Slide/wave phase offset."),
                f_param("size", "Font Scale", 2.0, 1.0, 6.0, 0.25, "x", true, "Glyph scale."),
                c_param("color", "Fill Color", [0.98, 0.88, 0.35, 1.0], true, "Glyph ink color."),
                b_param("tangent_align", "Perpendicular to Path", true, false, "Rotate glyphs to follow curve tangent."),
            ],
        ),
        make_desc(
            "fx.video.reduce_interlace_flicker",
            "Reduce Interlace Flicker",
            BlurAndSharpen,
            "Vertical [0.25, 0.5, 0.25] interlace de-flicker filter with vertical contrast threshold.",
            "Eliminate single-pixel horizontal line twitter on interlaced displays or sharp CG graphics.",
            &["reduce interlace flicker", "deflicker", "interlace", "vertical blur"],
            false,
            vec![
                f_param("softness", "Softness", 0.85, 0.0, 2.0, 0.05, "", true, "Vertical de-flicker strength."),
                f_param("threshold", "Contrast Threshold", 0.5, 0.01, 1.0, 0.02, "", false, "Preserve strong edges above threshold."),
            ],
        ),
        make_desc(
            "fx.sim.cc_particle_world",
            "CC Particle World",
            ParticlesAndSim,
            "3D perspective-projected particle emitter with physics gravity, velocity, birth rate, longevity, and color ramp.",
            "Emit sparks, embers, snow, or energy bursts in 3D space.",
            &["cc particle world", "particles", "3d", "sparks", "physics", "gravity"],
            false,
            vec![
                f_param("birth_rate", "Birth Rate", 2.5, 0.1, 10.0, 0.1, "", true, "Particle emission density."),
                f_param("longevity", "Longevity", 1.5, 0.2, 5.0, 0.1, "s", true, "Particle lifetime."),
                f_param("velocity", "Velocity", 0.65, 0.0, 3.0, 0.05, "", true, "Initial radial 3D speed."),
                f_param("gravity", "Gravity", 0.45, -2.0, 2.0, 0.05, "", true, "Vertical gravitational acceleration."),
                v2_param("producer_pos", "Producer Position", [0.5, 0.35], true, "Normalized emitter center."),
                c_param("birth_color", "Birth Color", [1.0, 0.85, 0.25, 1.0], true, "Color at spawn."),
                c_param("death_color", "Death Color", [0.95, 0.2, 0.05, 1.0], false, "Color at end of life."),
                f_param("particle_size", "Particle Size", 3.5, 1.0, 12.0, 0.5, "px", false, "Sprite radius."),
            ],
        ),
        make_desc(
            "fx.time.cc_wide_time",
            "CC Wide Time",
            Time,
            "Multi-frame forward and backward temporal frame accumulator with exponential decay.",
            "Create dreamy ghosting, light trails, and temporal motion smearing.",
            &["cc wide time", "time", "trails", "ghost", "temporal"],
            false,
            vec![
                f_param("forward_steps", "Forward Steps", 2.0, 0.0, 8.0, 1.0, "fr", true, "Future frames to blend."),
                f_param("backward_steps", "Backward Steps", 3.0, 0.0, 8.0, 1.0, "fr", true, "Past frames to blend."),
                f_param("decay", "Decay", 0.65, 0.1, 1.0, 0.05, "", true, "Step weight falloff."),
                e_param("blend_mode", "Blend Mode", 0, vec!["Average", "Max (Lighten)", "Screen"], false, "Temporal compositing operator."),
            ],
        ),
        make_desc(
            "fx.time.timewarp",
            "Timewarp",
            Time,
            "Speed and sub-frame optical-flow or frame-blended retiming with optional shutter motion blur.",
            "Create smooth slow-motion, speed ramps, or crisp frame-step retimes.",
            &["timewarp", "retime", "slow motion", "speed", "optical flow"],
            false,
            vec![
                f_param("speed", "Speed", 0.65, 0.1, 4.0, 0.05, "x", true, "Playback speed multiplier."),
                e_param("method", "Method", 0, vec!["Pixel Motion (Optical Flow)", "Frame Mix", "Whole Frames"], true, "Sub-frame interpolation method."),
                f_param("motion_blur", "Motion Blur", 0.25, 0.0, 1.0, 0.05, "", false, "Shutter blur amount."),
            ],
        ),
    ]);
}

pub(crate) fn evaluate(
    id: &str,
    params: &ParamMap,
    desc: &EffectDescriptor,
    src: &PixelBuffer,
    ctx: &EffectEvalContext<'_>,
) -> Option<PixelBuffer> {
    let w = src.width as usize;
    let h = src.height as usize;
    let wf = w.max(1) as f32;
    let hf = h.max(1) as f32;

    let out = match id {
        "fx.channel.shift_channels" => {
            let tr = param_enum(params, desc, "take_red");
            let tg = param_enum(params, desc, "take_green");
            let tb = param_enum(params, desc, "take_blue");
            let ta = param_enum(params, desc, "take_alpha");
            let pick = |p: [f32; 4], luma: f32, ch: usize| -> f32 {
                match ch {
                    0 => p[0],
                    1 => p[1],
                    2 => p[2],
                    3 => p[3],
                    4 => luma,
                    5 => 1.0,
                    _ => 0.0,
                }
            };
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data
                .par_iter_mut()
                .zip(src.data.par_iter())
                .for_each(|(dst, &p)| {
                    let (rgb, a) = to_straight_px(p);
                    let straight = [rgb[0], rgb[1], rgb[2], a];
                    let luma = luma709(rgb);
                    let nr = pick(straight, luma, tr).clamp(0.0, 1.0);
                    let ng = pick(straight, luma, tg).clamp(0.0, 1.0);
                    let nb = pick(straight, luma, tb).clamp(0.0, 1.0);
                    let na = pick(straight, luma, ta).clamp(0.0, 1.0);
                    *dst = to_premul_px([nr, ng, nb], na);
                });
            o
        }

        "fx.color.cc_toner" => {
            let tones = param_enum(params, desc, "tones");
            let hi = param_color(params, desc, "highlights");
            let br = param_color(params, desc, "brights");
            let mi = param_color(params, desc, "midtones");
            let dk = param_color(params, desc, "darks");
            let sh = param_color(params, desc, "shadows");
            let blend = param_f32(params, desc, "blend").clamp(0.0, 1.0);

            let lerp_c = |a: [f32; 4], b: [f32; 4], t: f32| -> [f32; 3] {
                [
                    a[0] + (b[0] - a[0]) * t,
                    a[1] + (b[1] - a[1]) * t,
                    a[2] + (b[2] - a[2]) * t,
                ]
            };

            let mut o = PixelBuffer::new(src.width, src.height);
            o.data
                .par_iter_mut()
                .zip(src.data.par_iter())
                .for_each(|(dst, &p)| {
                    let (rgb, a) = to_straight_px(p);
                    let y = luma709(rgb).clamp(0.0, 1.0);
                    let mapped = match tones {
                        0 => lerp_c(sh, hi, y),
                        1 => {
                            if y < 0.5 {
                                lerp_c(sh, mi, y * 2.0)
                            } else {
                                lerp_c(mi, hi, (y - 0.5) * 2.0)
                            }
                        }
                        _ => {
                            let s = y * 4.0;
                            if s < 1.0 {
                                lerp_c(sh, dk, s)
                            } else if s < 2.0 {
                                lerp_c(dk, mi, s - 1.0)
                            } else if s < 3.0 {
                                lerp_c(mi, br, s - 2.0)
                            } else {
                                lerp_c(br, hi, s - 3.0)
                            }
                        }
                    };
                    let out_rgb = [
                        mapped[0] * (1.0 - blend) + rgb[0] * blend,
                        mapped[1] * (1.0 - blend) + rgb[1] * blend,
                        mapped[2] * (1.0 - blend) + rgb[2] * blend,
                    ];
                    *dst = to_premul_px(out_rgb, a);
                });
            o
        }

        "fx.color.shadow_highlight" => {
            let sh_amt = param_f32(params, desc, "shadow_amount").clamp(0.0, 1.0);
            let hi_amt = param_f32(params, desc, "highlight_amount").clamp(0.0, 1.0);
            let mid_c = param_f32(params, desc, "midtone_contrast").clamp(-1.0, 1.0);
            let rad = param_f32(params, desc, "radius").clamp(1.0, 24.0);
            let col_corr = param_f32(params, desc, "color_correction").clamp(0.0, 1.0);

            let mut luma_buf = PixelBuffer::new(src.width, src.height);
            luma_buf
                .data
                .par_iter_mut()
                .zip(src.data.par_iter())
                .for_each(|(dst, &p)| {
                    let (rgb, _) = to_straight_px(p);
                    let y = luma709(rgb).clamp(0.0, 1.0);
                    *dst = [y, y, y, 1.0];
                });
            let local_luma = gaussian_blur(&luma_buf, rad, rad, true);

            let mut o = PixelBuffer::new(src.width, src.height);
            o.data
                .par_iter_mut()
                .zip(src.data.par_iter().zip(local_luma.data.par_iter()))
                .for_each(|(dst, (&p, &loc))| {
                    let (rgb, a) = to_straight_px(p);
                    let y = luma709(rgb).clamp(1e-4, 1.0);
                    let ly = loc[0].clamp(0.0, 1.0);
                    let sh_mask = (1.0 - ly) * (1.0 - ly);
                    let hi_mask = ly * ly;

                    let lifted = y + sh_amt * sh_mask * (1.0 - y) * 0.85;
                    let recovered = lifted - hi_amt * hi_mask * lifted * 0.75;
                    let mid_adj = recovered + mid_c * (recovered - ly) * 0.6;
                    let target_y = mid_adj.clamp(0.0, 1.0);
                    let gain = (target_y / y).clamp(0.0, 4.0);

                    let mut out_rgb = [
                        (rgb[0] * gain).clamp(0.0, 1.0),
                        (rgb[1] * gain).clamp(0.0, 1.0),
                        (rgb[2] * gain).clamp(0.0, 1.0),
                    ];
                    if col_corr > 0.0 {
                        let ny = luma709(out_rgb);
                        let sat = 1.0 + col_corr * (sh_mask + hi_mask) * 0.45;
                        out_rgb = [
                            (ny + (out_rgb[0] - ny) * sat).clamp(0.0, 1.0),
                            (ny + (out_rgb[1] - ny) * sat).clamp(0.0, 1.0),
                            (ny + (out_rgb[2] - ny) * sat).clamp(0.0, 1.0),
                        ];
                    }
                    *dst = to_premul_px(out_rgb, a);
                });
            o
        }

        "fx.distort.puppet_warp" => {
            let p1 = param_vec2(params, desc, "pin1_pos");
            let d1 = param_vec2(params, desc, "pin1_delta");
            let p2 = param_vec2(params, desc, "pin2_pos");
            let d2 = param_vec2(params, desc, "pin2_delta");
            let p3 = param_vec2(params, desc, "pin3_pos");
            let d3 = param_vec2(params, desc, "pin3_delta");
            let rig = param_f32(params, desc, "rigidity").clamp(0.05, 1.5);
            let inv_2s2 = 1.0 / (2.0 * rig * rig);

            let pins = [(p1, d1), (p2, d2), (p3, d3)];
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data
                .par_chunks_exact_mut(w)
                .enumerate()
                .for_each(|(y, row)| {
                    let ny = y as f32 / hf;
                    for (x, px) in row.iter_mut().enumerate() {
                        let nx = x as f32 / wf;
                        let mut dx = 0.0f32;
                        let mut dy = 0.0f32;
                        let mut w_sum = 0.0f32;
                        for &(pos, delta) in &pins {
                            let tx = pos[0] + delta[0];
                            let ty = pos[1] + delta[1];
                            let dist2 = (nx - tx) * (nx - tx) + (ny - ty) * (ny - ty);
                            let wt = (-dist2 * inv_2s2).exp();
                            dx += wt * delta[0];
                            dy += wt * delta[1];
                            w_sum += wt;
                        }
                        let norm = w_sum.max(1.0);
                        let sx = (nx - dx / norm) * wf;
                        let sy = (ny - dy / norm) * hf;
                        *px = if sx >= 0.0 && sx < wf && sy >= 0.0 && sy < hf {
                            src.sample_bilinear(sx, sy, true)
                        } else {
                            [0.0; 4]
                        };
                    }
                });
            o
        }

        "fx.channel.stereo_3d_controls" => {
            let mode = param_enum(params, desc, "mode");
            let conv = param_f32(params, desc, "convergence");
            let sep = param_f32(params, desc, "separation");
            let swap = param_bool(params, desc, "swap_eyes");
            let right_src = ctx.secondary_layer.and_then(|f| f(0));
            let r_buf = right_src.as_ref().unwrap_or(src);

            let l_shift = (conv - sep * 0.5) * wf;
            let r_shift = (conv + sep * 0.5) * wf;
            let (ls, rs) = if swap { (r_shift, l_shift) } else { (l_shift, r_shift) };

            let mut o = PixelBuffer::new(src.width, src.height);
            o.data
                .par_chunks_exact_mut(w)
                .enumerate()
                .for_each(|(y, row)| {
                    for (x, px) in row.iter_mut().enumerate() {
                        let xf = x as f32;
                        let yf = y as f32;
                        match mode {
                            1 => {
                                // Side-by-Side
                                let half = w / 2;
                                if x < half {
                                    let sx = (xf * 2.0 + ls).clamp(0.0, wf - 1.0);
                                    *px = src.sample_bilinear(sx, yf, true);
                                } else {
                                    let sx = ((xf - half as f32) * 2.0 + rs).clamp(0.0, wf - 1.0);
                                    *px = r_buf.sample_bilinear(sx, yf, true);
                                }
                            }
                            2 => {
                                // Over/Under
                                let half_h = h / 2;
                                if y < half_h {
                                    let sx = (xf + ls).clamp(0.0, wf - 1.0);
                                    let sy = (yf * 2.0).clamp(0.0, hf - 1.0);
                                    *px = src.sample_bilinear(sx, sy, true);
                                } else {
                                    let sx = (xf + rs).clamp(0.0, wf - 1.0);
                                    let sy = ((yf - half_h as f32) * 2.0).clamp(0.0, hf - 1.0);
                                    *px = r_buf.sample_bilinear(sx, sy, true);
                                }
                            }
                            3 => {
                                // Difference
                                let lp = src.sample_bilinear((xf + ls).clamp(0.0, wf - 1.0), yf, true);
                                let rp = r_buf.sample_bilinear((xf + rs).clamp(0.0, wf - 1.0), yf, true);
                                *px = [
                                    (lp[0] - rp[0]).abs(),
                                    (lp[1] - rp[1]).abs(),
                                    (lp[2] - rp[2]).abs(),
                                    lp[3].max(rp[3]),
                                ];
                            }
                            _ => {
                                // Red/Cyan Anaglyph
                                let lp = src.sample_bilinear((xf + ls).clamp(0.0, wf - 1.0), yf, true);
                                let rp = r_buf.sample_bilinear((xf + rs).clamp(0.0, wf - 1.0), yf, true);
                                *px = [lp[0], rp[1], rp[2], lp[3].max(rp[3])];
                            }
                        }
                    }
                });
            o
        }

        "fx.vr.chromatic_aberrations" => {
            let rd = param_f32(params, desc, "red_dist");
            let gd = param_f32(params, desc, "green_dist");
            let bd = param_f32(params, desc, "blue_dist");
            let falloff = param_f32(params, desc, "fov_falloff").clamp(0.1, 5.0);

            let mut o = PixelBuffer::new(src.width, src.height);
            o.data
                .par_chunks_exact_mut(w)
                .enumerate()
                .for_each(|(y, row)| {
                    let v = (y as f32 + 0.5) / hf;
                    let lat = (v - 0.5) * std::f32::consts::PI;
                    let cos_lat = lat.cos().abs().max(0.15);
                    for (x, px) in row.iter_mut().enumerate() {
                        let u = (x as f32 + 0.5) / wf;
                        let du = u - 0.5;
                        let dv = v - 0.5;
                        let r_sph = (du * du + dv * dv).sqrt().powf(falloff);

                        let sample_ch = |shift: f32| -> [f32; 4] {
                            let scale = 1.0 + shift * r_sph * 2.0;
                            let su = (0.5 + (du * scale) / cos_lat.sqrt()).rem_euclid(1.0) * wf;
                            let sv = (0.5 + dv * scale).clamp(0.0, 1.0) * (hf - 1.0);
                            src.sample_bilinear(su.clamp(0.0, wf - 1.0), sv, true)
                        };
                        let pr = sample_ch(rd);
                        let pg = sample_ch(gd);
                        let pb = sample_ch(bd);
                        *px = [pr[0], pg[1], pb[2], pg[3]];
                    }
                });
            o
        }

        "fx.matte.roto_refine_edge" => {
            let feather = param_f32(params, desc, "feather").clamp(0.0, 16.0);
            let contrast = param_f32(params, desc, "contrast").clamp(0.0, 1.0);
            let shift_edge = param_f32(params, desc, "shift_edge").clamp(-1.0, 1.0);
            let decontam = param_f32(params, desc, "decontaminate").clamp(0.0, 1.0);
            let view = param_enum(params, desc, "view_mode");

            let mut matte = PixelBuffer::new(src.width, src.height);
            matte
                .data
                .par_chunks_exact_mut(w)
                .enumerate()
                .for_each(|(y, row)| {
                    for (x, dst) in row.iter_mut().enumerate() {
                        let c = src.get_clamped(x as i32, y as i32);
                        let l = src.get_clamped(x as i32 - 1, y as i32)[3];
                        let r = src.get_clamped(x as i32 + 1, y as i32)[3];
                        let u = src.get_clamped(x as i32, y as i32 - 1)[3];
                        let d = src.get_clamped(x as i32, y as i32 + 1)[3];
                        let gx = r - l;
                        let gy = d - u;
                        let edge = (gx * gx + gy * gy).sqrt().clamp(0.0, 1.0);
                        let a_base = c[3].clamp(0.0, 1.0);
                        *dst = [a_base, edge, 0.0, 1.0];
                    }
                });

            let blurred_matte = if feather > 0.1 {
                gaussian_blur(&matte, feather, feather, true)
            } else {
                matte.clone()
            };

            let mut o = PixelBuffer::new(src.width, src.height);
            o.data
                .par_chunks_exact_mut(w)
                .enumerate()
                .for_each(|(y, row)| {
                    for (x, dst) in row.iter_mut().enumerate() {
                        let idx = y * w + x;
                        let orig = src.data[idx];
                        let (rgb, _) = to_straight_px(orig);
                        let raw_a = blurred_matte.data[idx][0];
                        let edge = blurred_matte.data[idx][1];

                        let shifted = (raw_a + shift_edge * 0.35).clamp(0.0, 1.0);
                        let k = 1.0 + contrast * 6.0;
                        let refined_a = (0.5 + (shifted - 0.5) * k).clamp(0.0, 1.0);

                        let mut clean_rgb = rgb;
                        if decontam > 0.0 && edge > 0.02 && refined_a < 0.95 {
                            // Pull foreground color from highest-alpha neighbor in 5x5
                            let mut best_a = orig[3];
                            let mut best_rgb = rgb;
                            for oy in [-2i32, 0, 2] {
                                for ox in [-2i32, 0, 2] {
                                    let nb = src.get_clamped(x as i32 + ox, y as i32 + oy);
                                    if nb[3] > best_a {
                                        best_a = nb[3];
                                        best_rgb = to_straight_px(nb).0;
                                    }
                                }
                            }
                            let mix = decontam * (1.0 - refined_a).clamp(0.0, 1.0);
                            clean_rgb = [
                                rgb[0] * (1.0 - mix) + best_rgb[0] * mix,
                                rgb[1] * (1.0 - mix) + best_rgb[1] * mix,
                                rgb[2] * (1.0 - mix) + best_rgb[2] * mix,
                            ];
                        }

                        *dst = match view {
                            1 => [refined_a, refined_a, refined_a, 1.0],
                            2 => [edge, edge * 0.8, 0.2 * edge, 1.0],
                            _ => to_premul_px(clean_rgb, refined_a),
                        };
                    }
                });
            o
        }

        "fx.perspective.basic_3d" => {
            let yaw = param_f32(params, desc, "swivel").to_radians();
            let pitch = param_f32(params, desc, "tilt").to_radians();
            let dist = param_f32(params, desc, "distance").clamp(0.3, 4.0);
            let spec_on = param_bool(params, desc, "specular");
            let spec_int = param_f32(params, desc, "specular_intensity").clamp(0.0, 2.0);

            let (sy, cy) = yaw.sin_cos();
            let (sp, cp) = pitch.sin_cos();
            // Card basis vectors after Rx(pitch) * Ry(yaw)
            let right = [cy, sp * sy, -cp * sy];
            let up = [0.0, cp, sp];
            let normal = [sy, -sp * cy, cp * cy];
            let light_dir = [-0.4f32, -0.5, -0.766];
            let spec_pow = (normal[0] * light_dir[0] + normal[1] * light_dir[1] + normal[2] * light_dir[2])
                .abs()
                .powf(24.0)
                * spec_int;

            let mut o = PixelBuffer::new(src.width, src.height);
            o.data
                .par_chunks_exact_mut(w)
                .enumerate()
                .for_each(|(y, row)| {
                    let py = (y as f32 + 0.5) / hf - 0.5;
                    for (x, px) in row.iter_mut().enumerate() {
                        let px_n = (x as f32 + 0.5) / wf - 0.5;
                        let ray = [px_n, py, dist];
                        let denom = ray[0] * normal[0] + ray[1] * normal[1] + ray[2] * normal[2];
                        if denom.abs() < 1e-4 {
                            *px = [0.0; 4];
                            continue;
                        }
                        let t = (dist * normal[2]) / denom;
                        if t <= 0.0 {
                            *px = [0.0; 4];
                            continue;
                        }
                        let hit = [ray[0] * t, ray[1] * t, ray[2] * t - dist];
                        let u = hit[0] * right[0] + hit[1] * right[1] + hit[2] * right[2] + 0.5;
                        let v = hit[0] * up[0] + hit[1] * up[1] + hit[2] * up[2] + 0.5;
                        if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
                            *px = [0.0; 4];
                            continue;
                        }
                        let mut s = src.sample_bilinear(u * (wf - 1.0), v * (hf - 1.0), true);
                        if spec_on && spec_pow > 1e-4 {
                            let add = spec_pow * s[3];
                            s[0] = (s[0] + add).clamp(0.0, 1.0);
                            s[1] = (s[1] + add).clamp(0.0, 1.0);
                            s[2] = (s[2] + add).clamp(0.0, 1.0);
                        }
                        *px = s;
                    }
                });
            o
        }

        "fx.text.basic_text" => {
            let txt = match param_enum(params, desc, "preset_text") {
                1 => "STUDIO",
                2 => "AE PARITY",
                3 => "RENDER 4K",
                4 => "ACTION",
                _ => "PRISMCUT",
            };
            let sc = (param_f32(params, desc, "size").round() as usize).clamp(1, 8);
            let track = param_f32(params, desc, "tracking").round() as i32;
            let pos = param_vec2(params, desc, "position");
            let fill = param_color(params, desc, "fill_color");
            let stroke_w = param_f32(params, desc, "stroke_width").round() as i32;
            let stroke_c = param_color(params, desc, "stroke_color");
            let comp = param_bool(params, desc, "composite_on_source");

            let mut o = if comp { src.clone() } else { PixelBuffer::new(src.width, src.height) };
            let adv = (5 + track.max(0)) * sc as i32;
            let tot_w = txt.chars().count() as i32 * adv;
            let tot_h = 7 * sc as i32;
            let x0 = (pos[0] * wf) as i32 - tot_w / 2;
            let y0 = (pos[1] * hf) as i32 - tot_h / 2;

            if stroke_w > 0 {
                for dy in -stroke_w..=stroke_w {
                    for dx in -stroke_w..=stroke_w {
                        if dx != 0 || dy != 0 {
                            draw_text_5x7(&mut o, txt, x0 + dx, y0 + dy, sc, adv, stroke_c);
                        }
                    }
                }
            }
            draw_text_5x7(&mut o, txt, x0, y0, sc, adv, fill);
            o
        }

        "fx.text.path_text" => {
            let txt = match param_enum(params, desc, "preset_text") {
                1 => "WAVE PATH",
                2 => "MOTION FX",
                3 => "STUDIO 3D",
                _ => "PRISMCUT",
            };
            let amp = param_f32(params, desc, "amplitude");
            let freq = param_f32(params, desc, "frequency");
            let phase = param_f32(params, desc, "phase").to_radians();
            let sc = (param_f32(params, desc, "size").round() as usize).clamp(1, 6);
            let col = param_color(params, desc, "color");
            let tangent = param_bool(params, desc, "tangent_align");

            let mut o = src.clone();
            let n = txt.chars().count().max(1);
            for (ci, ch) in txt.chars().enumerate() {
                let u = 0.15 + 0.70 * (ci as f32 + 0.5) / n as f32;
                let ang_arg = 2.0 * std::f32::consts::PI * freq * u + phase;
                let cx = u * wf;
                let cy = (0.5 + amp * ang_arg.sin()) * hf;
                let theta = if tangent {
                    let dy_du = amp * 2.0 * std::f32::consts::PI * freq * ang_arg.cos() * hf;
                    dy_du.atan2(wf)
                } else {
                    0.0
                };
                draw_rotated_glyph(&mut o, ch, cx, cy, sc as f32, theta, col);
            }
            o
        }

        "fx.video.reduce_interlace_flicker" => {
            let soft = param_f32(params, desc, "softness").clamp(0.0, 2.0);
            let thresh = param_f32(params, desc, "threshold").clamp(0.01, 1.0);
            let blend = soft.min(1.0);
            let wide = (soft - 1.0).max(0.0);

            let mut o = PixelBuffer::new(src.width, src.height);
            o.data
                .par_chunks_exact_mut(w)
                .enumerate()
                .for_each(|(y, row)| {
                    let yi = y as i32;
                    for (x, dst) in row.iter_mut().enumerate() {
                        let xi = x as i32;
                        let p0 = src.get_clamped(xi, yi);
                        let pm1 = src.get_clamped(xi, yi - 1);
                        let pp1 = src.get_clamped(xi, yi + 1);
                        let pm2 = src.get_clamped(xi, yi - 2);
                        let pp2 = src.get_clamped(xi, yi + 2);

                        let filt3 = [
                            0.25 * pm1[0] + 0.5 * p0[0] + 0.25 * pp1[0],
                            0.25 * pm1[1] + 0.5 * p0[1] + 0.25 * pp1[1],
                            0.25 * pm1[2] + 0.5 * p0[2] + 0.25 * pp1[2],
                            0.25 * pm1[3] + 0.5 * p0[3] + 0.25 * pp1[3],
                        ];
                        let filt5 = [
                            0.15 * pm2[0] + 0.2 * pm1[0] + 0.3 * p0[0] + 0.2 * pp1[0] + 0.15 * pp2[0],
                            0.15 * pm2[1] + 0.2 * pm1[1] + 0.3 * p0[1] + 0.2 * pp1[1] + 0.15 * pp2[1],
                            0.15 * pm2[2] + 0.2 * pm1[2] + 0.3 * p0[2] + 0.2 * pp1[2] + 0.15 * pp2[2],
                            0.15 * pm2[3] + 0.2 * pm1[3] + 0.3 * p0[3] + 0.2 * pp1[3] + 0.15 * pp2[3],
                        ];
                        let filt = [
                            filt3[0] * (1.0 - wide) + filt5[0] * wide,
                            filt3[1] * (1.0 - wide) + filt5[1] * wide,
                            filt3[2] * (1.0 - wide) + filt5[2] * wide,
                            filt3[3] * (1.0 - wide) + filt5[3] * wide,
                        ];
                        let diff = ((p0[0] - filt[0]).abs() + (p0[1] - filt[1]).abs() + (p0[2] - filt[2]).abs()) / 3.0;
                        let wt = blend * (1.0 - (diff / thresh).clamp(0.0, 0.75));
                        *dst = [
                            p0[0] * (1.0 - wt) + filt[0] * wt,
                            p0[1] * (1.0 - wt) + filt[1] * wt,
                            p0[2] * (1.0 - wt) + filt[2] * wt,
                            p0[3] * (1.0 - wt) + filt[3] * wt,
                        ];
                    }
                });
            o
        }

        "fx.sim.cc_particle_world" => {
            let rate = param_f32(params, desc, "birth_rate").clamp(0.1, 10.0);
            let life = param_f32(params, desc, "longevity").clamp(0.2, 5.0);
            let vel = param_f32(params, desc, "velocity").clamp(0.0, 3.0);
            let grav = param_f32(params, desc, "gravity");
            let prod = param_vec2(params, desc, "producer_pos");
            let c_birth = param_color(params, desc, "birth_color");
            let c_death = param_color(params, desc, "death_color");
            let p_size = param_f32(params, desc, "particle_size").clamp(1.0, 12.0);

            let count = ((rate * life * 45.0).round() as usize).clamp(24, 400);
            let t_now = ctx.time_sec as f32 + 0.75;
            let mut o = src.clone();

            for i in 0..count {
                let seed = i as u32 + 17;
                let phase = hash3_f32(i as i32, 1, seed) * life;
                let age = (t_now + phase) % life;
                let u_life = (age / life).clamp(0.0, 1.0);

                let ang = hash3_f32(i as i32, 2, seed) * std::f32::consts::TAU;
                let elev = (hash3_f32(i as i32, 3, seed) - 0.5) * std::f32::consts::PI;
                let spd = vel * (0.4 + 0.8 * hash3_f32(i as i32, 4, seed));

                let vx = ang.cos() * elev.cos() * spd * 0.45;
                let vy = elev.sin() * spd * 0.45 - 0.15;
                let vz = ang.sin() * elev.cos() * spd * 0.45;

                let wx = vx * age;
                let wy = vy * age + 0.5 * grav * age * age;
                let wz = (1.0 + vz * age).max(0.25);

                let sx = (prod[0] + wx / wz) * wf;
                let sy = (prod[1] + wy / wz) * hf;
                let rad = (p_size / wz).clamp(1.0, 14.0);
                let fade = (1.0 - u_life).powf(0.8);
                let col = [
                    (c_birth[0] * (1.0 - u_life) + c_death[0] * u_life) * fade,
                    (c_birth[1] * (1.0 - u_life) + c_death[1] * u_life) * fade,
                    (c_birth[2] * (1.0 - u_life) + c_death[2] * u_life) * fade,
                ];

                let x0 = (sx - rad).floor().max(0.0) as usize;
                let x1 = (sx + rad).ceil().min(wf - 1.0) as usize;
                let y0 = (sy - rad).floor().max(0.0) as usize;
                let y1 = (sy + rad).ceil().min(hf - 1.0) as usize;
                for py in y0..=y1 {
                    for px in x0..=x1 {
                        let d2 = (px as f32 - sx).powi(2) + (py as f32 - sy).powi(2);
                        let fall = (-d2 / (rad * rad * 0.45).max(0.25)).exp();
                        if fall > 0.02 {
                            let idx = py * w + px;
                            o.data[idx][0] = (o.data[idx][0] + col[0] * fall).clamp(0.0, 1.0);
                            o.data[idx][1] = (o.data[idx][1] + col[1] * fall).clamp(0.0, 1.0);
                            o.data[idx][2] = (o.data[idx][2] + col[2] * fall).clamp(0.0, 1.0);
                            o.data[idx][3] = o.data[idx][3].max(fall * fade);
                        }
                    }
                }
            }
            o
        }

        "fx.time.cc_wide_time" => {
            let fwd = (param_f32(params, desc, "forward_steps").round() as i32).clamp(0, 8);
            let bwd = (param_f32(params, desc, "backward_steps").round() as i32).clamp(0, 8);
            let decay = param_f32(params, desc, "decay").clamp(0.1, 1.0);
            let mode = param_enum(params, desc, "blend_mode");

            if let Some(fetch) = ctx.temporal_frame {
                let dt = 1.0 / (ctx.fps.max(1) as f64);
                let mut acc = vec![[0.0f32; 4]; src.data.len()];
                let mut w_sum = 0.0f32;
                for k in -bwd..=fwd {
                    let wt = decay.powi(k.abs());
                    let frame = if k == 0 {
                        src.clone()
                    } else {
                        fetch((ctx.time_sec + k as f64 * dt).max(0.0)).unwrap_or_else(|| src.clone())
                    };
                    match mode {
                        1 => {
                            for (d, &s) in acc.iter_mut().zip(frame.data.iter()) {
                                d[0] = d[0].max(s[0] * wt);
                                d[1] = d[1].max(s[1] * wt);
                                d[2] = d[2].max(s[2] * wt);
                                d[3] = d[3].max(s[3] * wt);
                            }
                        }
                        2 => {
                            for (d, &s) in acc.iter_mut().zip(frame.data.iter()) {
                                d[0] = 1.0 - (1.0 - d[0]) * (1.0 - s[0] * wt * 0.5);
                                d[1] = 1.0 - (1.0 - d[1]) * (1.0 - s[1] * wt * 0.5);
                                d[2] = 1.0 - (1.0 - d[2]) * (1.0 - s[2] * wt * 0.5);
                                d[3] = d[3].max(s[3]);
                            }
                        }
                        _ => {
                            for (d, &s) in acc.iter_mut().zip(frame.data.iter()) {
                                d[0] += s[0] * wt;
                                d[1] += s[1] * wt;
                                d[2] += s[2] * wt;
                                d[3] += s[3] * wt;
                            }
                        }
                    }
                    w_sum += wt;
                }
                let mut o = PixelBuffer::new(src.width, src.height);
                if mode == 0 {
                    let inv = 1.0 / w_sum.max(1e-4);
                    for (d, s) in o.data.iter_mut().zip(acc.iter()) {
                        *d = [s[0] * inv, s[1] * inv, s[2] * inv, s[3] * inv];
                    }
                } else {
                    o.data.copy_from_slice(&acc);
                }
                o
            } else {
                gaussian_blur(src, (fwd + bwd) as f32 * 0.6 + 1.0, 1.0, true)
            }
        }

        "fx.time.timewarp" => {
            let speed = param_f32(params, desc, "speed").clamp(0.1, 4.0) as f64;
            let method = param_enum(params, desc, "method");
            let mb = param_f32(params, desc, "motion_blur").clamp(0.0, 1.0);
            let fps = ctx.fps.max(1) as f64;

            let base = if let Some(fetch) = ctx.temporal_frame {
                let t_warp = (ctx.time_sec * speed).max(0.0);
                let f_pos = t_warp * fps;
                let f0 = f_pos.floor();
                let frac = (f_pos - f0) as f32;
                let t0 = f0 / fps;
                let t1 = (f0 + 1.0) / fps;
                let a = fetch(t0).unwrap_or_else(|| src.clone());
                let b = fetch(t1).unwrap_or_else(|| a.clone());
                match method {
                    2 => a,
                    1 => {
                        let mut o = PixelBuffer::new(src.width, src.height);
                        o.data
                            .par_iter_mut()
                            .zip(a.data.par_iter().zip(b.data.par_iter()))
                            .for_each(|(d, (&pa, &pb))| {
                                *d = [
                                    pa[0] * (1.0 - frac) + pb[0] * frac,
                                    pa[1] * (1.0 - frac) + pb[1] * frac,
                                    pa[2] * (1.0 - frac) + pb[2] * frac,
                                    pa[3] * (1.0 - frac) + pb[3] * frac,
                                ];
                            });
                        o
                    }
                    _ => optical_flow_interpolate(&a, &b, frac),
                }
            } else {
                src.clone()
            };

            if mb > 0.01 {
                gaussian_blur(&base, mb * 3.5, mb * 1.2, true)
            } else {
                base
            }
        }

        _ => return None,
    };

    Some(out)
}

fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        'D' => [0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110],
        'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        ' ' => [0; 7],
        _ => [0b11111, 0b10001, 0b10101, 0b10101, 0b10001, 0b10001, 0b11111],
    }
}

fn draw_text_5x7(
    dst: &mut PixelBuffer,
    text: &str,
    x0: i32,
    y0: i32,
    sc: usize,
    adv: i32,
    col: [f32; 4],
) {
    let w = dst.width as i32;
    let h = dst.height as i32;
    let a = col[3].clamp(0.0, 1.0);
    for (ci, ch) in text.chars().enumerate() {
        let rows = glyph_5x7(ch);
        let gx = x0 + ci as i32 * adv;
        for (ry, bits) in rows.iter().enumerate() {
            for rx in 0..5 {
                if (bits >> (4 - rx)) & 1 == 1 {
                    for sy in 0..sc as i32 {
                        for sx in 0..sc as i32 {
                            let px = gx + rx * sc as i32 + sx;
                            let py = y0 + ry as i32 * sc as i32 + sy;
                            if px >= 0 && px < w && py >= 0 && py < h {
                                let i = py as usize * dst.width as usize + px as usize;
                                let bg = dst.data[i];
                                dst.data[i] = [
                                    col[0] * a + bg[0] * (1.0 - a),
                                    col[1] * a + bg[1] * (1.0 - a),
                                    col[2] * a + bg[2] * (1.0 - a),
                                    (a + bg[3] * (1.0 - a)).clamp(0.0, 1.0),
                                ];
                            }
                        }
                    }
                }
            }
        }
    }
}

fn draw_rotated_glyph(
    dst: &mut PixelBuffer,
    ch: char,
    cx: f32,
    cy: f32,
    sc: f32,
    theta: f32,
    col: [f32; 4],
) {
    let rows = glyph_5x7(ch);
    let (st, ct) = theta.sin_cos();
    let w = dst.width as i32;
    let h = dst.height as i32;
    let a = col[3].clamp(0.0, 1.0);
    for (ry, bits) in rows.iter().enumerate() {
        for rx in 0..5 {
            if (bits >> (4 - rx)) & 1 == 1 {
                let lx = (rx as f32 - 2.0) * sc;
                let ly = (ry as f32 - 3.0) * sc;
                let px_c = cx + lx * ct - ly * st;
                let py_c = cy + lx * st + ly * ct;
                let r_sc = sc.ceil() as i32;
                for dy in 0..r_sc {
                    for dx in 0..r_sc {
                        let px = px_c.round() as i32 + dx;
                        let py = py_c.round() as i32 + dy;
                        if px >= 0 && px < w && py >= 0 && py < h {
                            let i = py as usize * dst.width as usize + px as usize;
                            let bg = dst.data[i];
                            dst.data[i] = [
                                col[0] * a + bg[0] * (1.0 - a),
                                col[1] * a + bg[1] * (1.0 - a),
                                col[2] * a + bg[2] * (1.0 - a),
                                (a + bg[3] * (1.0 - a)).clamp(0.0, 1.0),
                            ];
                        }
                    }
                }
            }
        }
    }
}

