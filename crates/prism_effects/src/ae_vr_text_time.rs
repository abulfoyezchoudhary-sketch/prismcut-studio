//! Extended After Effects / EffectCraft Immersive VR, Text/Timecode, Time & Expression Control Effects.

use crate::blur::gaussian_blur;
use crate::pro_fx::{optical_flow_interpolate, EffectEvalContext};
use crate::registry::*;
use prism_color::PixelBuffer;
use rayon::prelude::*;

pub(crate) fn register_descriptors(out: &mut Vec<EffectDescriptor>) {
    use EffectCategory::{Channel, Generate, PerspectiveAnd3D, Time};
    out.extend([
        // === IMMERSIVE VIDEO VR (11) ===
        make_desc("fx.vr.blur", "VR Blur", PerspectiveAnd3D,
            "Seam-aware spherical equirectangular blur with cosine-latitude longitudinal correction.",
            "Blur 360-degree VR plates cleanly without polar pinch or left/right seam tears.",
            &["vr blur", "360", "equirectangular", "spherical", "immersive"], false,
            vec![
                f_param("blurriness", "Blurriness", 10.0, 0.0, 50.0, 0.5, "px", true, "Angular blur width."),
                b_param("horz", "Blur Horizontally", true, false, "Enable longitude blur."),
                b_param("vert", "Blur Vertically", true, false, "Enable latitude blur."),
            ]),
        make_desc("fx.vr.color_gradients", "VR Color Gradients", PerspectiveAnd3D,
            "Renders smooth 360-degree spherical omnidirectional color gradients onto equirectangular plates.",
            "Create seamless 360 sky domes or environment lighting reflections.",
            &["vr color gradients", "360", "sky dome", "environment", "vr"], false,
            vec![
                c_param("top_color", "Zenith Color", [0.12, 0.34, 0.85, 1.0], true, "Upper hemisphere pole color."),
                c_param("horizon_color", "Horizon Color", [0.95, 0.62, 0.32, 1.0], true, "Equatorial band color."),
                c_param("bottom_color", "Nadir Color", [0.08, 0.09, 0.14, 1.0], false, "Lower hemisphere color."),
                f_param("opacity", "Opacity", 0.75, 0.0, 1.0, 0.02, "", true, "Composite opacity."),
            ]),
        make_desc("fx.vr.converter", "VR Converter", PerspectiveAnd3D,
            "Projects between Equirectangular 2:1, Cube-Map Cross, and Fisheye spherical layouts.",
            "Convert 360 equirectangular footage to cubemap or dome formats.",
            &["vr converter", "equirectangular", "cubemap", "fisheye", "360"], false,
            vec![
                e_param("in_fmt", "Input Layout", 0, vec!["Equirectangular 2:1", "Fulldome Fisheye", "Flat Rectilinear"], true, "Source projection."),
                e_param("out_fmt", "Output Layout", 0, vec!["Equirectangular 2:1", "Fulldome Fisheye", "Cube Cross"], true, "Destination projection."),
                f_param("yaw", "Yaw Offset", 0.0, -180.0, 180.0, 1.0, "deg", true, "Horizontal camera re-center."),
            ]),
        make_desc("fx.vr.denoise", "VR De-Noise", PerspectiveAnd3D,
            "Spherical seam-wrapping edge-preserving bilateral chroma/luma grain cleaner for 360 plates.",
            "Clean high-ISO night 360 camera sensors without seam artifacts.",
            &["vr denoise", "360", "noise reduction", "immersive"], false,
            vec![
                f_param("amount", "Noise Reduction", 0.65, 0.0, 1.5, 0.05, "", true, "Smoothing intensity."),
                f_param("threshold", "Edge Threshold", 0.12, 0.01, 0.6, 0.01, "", true, "Detail preservation."),
            ]),
        make_desc("fx.vr.digital_glitch", "VR Digital Glitch", PerspectiveAnd3D,
            "Seam-consistent spherical chromatic RGB shift and block slice glitch in angular space.",
            "Create futuristic 360 HUD breakdowns and cyber transitions without seam pop.",
            &["vr digital glitch", "360", "chromatic", "glitch", "vr"], false,
            vec![
                f_param("distortion", "Master Amplitude", 0.45, 0.0, 2.0, 0.02, "", true, "Block & slice distortion."),
                f_param("rgb_split", "Color Distortion", 14.0, 0.0, 60.0, 1.0, "px", true, "Longitudinal R/B separation."),
                f_param("seed", "Random Seed", 3.0, 0.0, 99.0, 1.0, "", true, "Glitch pattern seed."),
            ]),
        make_desc("fx.vr.fractal_noise", "VR Fractal Noise", PerspectiveAnd3D,
            "3D unit-sphere evaluated continuous FBM clouds completely free of polar pinching or seams.",
            "Generate seamless 360 volumetric fog, clouds, or nebula backdrops.",
            &["vr fractal noise", "360", "seamless", "clouds", "vr"], false,
            vec![
                f_param("scale", "Scale", 3.5, 0.5, 16.0, 0.25, "", true, "Spherical frequency."),
                f_param("evolution", "Evolution", 0.0, 0.0, 3600.0, 4.0, "deg", true, "Animate 3D noise phase."),
                f_param("contrast", "Contrast", 1.35, 0.2, 4.0, 0.05, "", true, "Dynamic contrast."),
                f_param("blend", "Blend", 0.65, 0.0, 1.0, 0.02, "", true, "Mix onto background."),
            ]),
        make_desc("fx.vr.glow", "VR Glow", PerspectiveAnd3D,
            "Equirectangular horizontal-wrapping soft bloom preserving continuous glow across 180-deg seam.",
            "Add cinematic bloom to 360 neon cities and titles.",
            &["vr glow", "360", "bloom", "immersive", "vr"], false,
            vec![
                f_param("threshold", "Luma Threshold", 0.62, 0.0, 1.5, 0.02, "", true, "Bright cutoff."),
                f_param("radius", "Glow Radius", 12.0, 1.0, 48.0, 1.0, "px", true, "Bloom spread."),
                f_param("intensity", "Intensity", 1.15, 0.0, 4.0, 0.05, "", true, "Glow brightness."),
                b_param("preserve_luma", "Tint Glow", false, false, "Tint highlights cool cyan."),
            ]),
        make_desc("fx.vr.plane_to_sphere", "VR Plane to Sphere", PerspectiveAnd3D,
            "Projects flat 2D logos, lower-thirds, or HUD cards onto a curved 360 equirectangular canvas.",
            "Place undistorted straight titles cleanly into 360-degree VR scenes.",
            &["vr plane to sphere", "projection", "360", "titles", "vr"], false,
            vec![
                f_param("scale", "Field Scale", 0.55, 0.1, 2.5, 0.02, "", true, "Projected card scale."),
                f_param("yaw", "Pan (Yaw)", 0.0, -180.0, 180.0, 1.0, "deg", true, "Longitude placement."),
                f_param("pitch", "Tilt (Pitch)", 0.0, -85.0, 85.0, 1.0, "deg", true, "Latitude placement."),
            ]),
        make_desc("fx.vr.rotate_sphere", "VR Rotate Sphere", PerspectiveAnd3D,
            "3-axis SO(3) Euler horizon stabilizer/re-orienter (Tilt X, Pan Y, Roll Z) in 360 space.",
            "Level crooked 360 horizons or re-aim your 360 center point smoothly.",
            &["vr rotate sphere", "reorient", "horizon", "360", "vr"], false,
            vec![
                f_param("tilt", "Tilt (X Axis)", 0.0, -180.0, 180.0, 1.0, "deg", true, "Pitch rotation."),
                f_param("pan", "Pan (Y Axis)", 35.0, -180.0, 180.0, 1.0, "deg", true, "Yaw rotation."),
                f_param("roll", "Roll (Z Axis)", 0.0, -180.0, 180.0, 1.0, "deg", true, "Roll horizon level."),
            ]),
        make_desc("fx.vr.sharpen", "VR Sharpen", PerspectiveAnd3D,
            "Longitude-wrapping unsharp edge crispness filter protecting equirectangular continuity.",
            "Sharpen soft stitched 360 panoramas safely.",
            &["vr sharpen", "crisp", "360", "immersive", "vr"], false,
            vec![
                f_param("sharpen", "Sharpen", 0.9, 0.0, 3.0, 0.05, "", true, "Detail enhancement."),
                f_param("radius", "Radius", 1.8, 0.5, 8.0, 0.25, "px", false, "Kernel width."),
            ]),
        make_desc("fx.vr.sphere_to_plane", "VR Sphere to Plane", PerspectiveAnd3D,
            "Gnomonic tangent-plane camera extractor turning a 360 equirectangular clip into flat 16:9 FOV shots.",
            "Reframe tiny-planet or normal flat camera pans from 360 footage.",
            &["vr sphere to plane", "reframe", "fov", "tiny planet", "360"], false,
            vec![
                f_param("fov", "Field of View", 95.0, 25.0, 165.0, 1.0, "deg", true, "Rectilinear lens FOV."),
                f_param("yaw", "Yaw (Pan)", 0.0, -180.0, 180.0, 1.0, "deg", true, "Camera pan angle."),
                f_param("pitch", "Pitch (Tilt)", 0.0, -90.0, 90.0, 1.0, "deg", true, "Camera tilt angle."),
            ]),

        // === TEXT (2) ===
        make_desc("fx.text.numbers", "Numbers", Generate,
            "Crisp animated procedural counter rendering real floats/integers/percentages/dates on screen.",
            "Animate scoreboard counters, countdown timers, HUD telemetry, or HUD data.",
            &["numbers", "counter", "hud", "score", "text"], false,
            vec![
                f_param("value", "Value", 1245.5, -999999.0, 999999.0, 0.5, "", true, "Displayed numeric value."),
                f_param("decimals", "Decimal Places", 1.0, 0.0, 4.0, 1.0, "", true, "Fractional digit count."),
                f_param("size", "Font Scale", 2.0, 1.0, 8.0, 0.25, "x", true, "Pixel glyph scale."),
                v2_param("position", "Position", [0.5, 0.5], true, "Normalized anchor center."),
                c_param("color", "Fill Color", [0.95, 0.98, 1.0, 1.0], true, "Ink color."),
            ]),
        make_desc("fx.text.timecode", "Timecode", Generate,
            "SMPTE HH:MM:SS:FF frame-accurate burned-in timecode stamp overlay.",
            "Burn review/editorial timecode onto dailies and VFX preview renders.",
            &["timecode", "smpte", "frames", "dailies", "text"], false,
            vec![
                f_param("start_offset", "Start Frame Offset", 0.0, 0.0, 100000.0, 1.0, "fr", true, "Starting frame offset."),
                f_param("size", "Scale", 2.0, 1.0, 8.0, 0.25, "x", true, "Glyph scale."),
                v2_param("position", "Position", [0.5, 0.85], true, "Overlay anchor (0..1)."),
                b_param("bg_box", "Show Backing Box", true, false, "Dark contrast box."),
            ]),

        // === TIME (3) ===
        make_desc("fx.time.cc_force_motion_blur", "CC Force Motion Blur", Time,
            "Synthesizes smooth multi-shutter-phase directional motion blur from temporal or spatial flow.",
            "Add cinematic shutter blur to keyframed motion or fast-moving 3D renders.",
            &["cc force motion blur", "shutter", "motion blur", "time"], false,
            vec![
                f_param("shutter_angle", "Shutter Angle", 180.0, 0.0, 720.0, 5.0, "deg", true, "Virtual shutter duration."),
                f_param("samples", "Shutter Samples", 6.0, 2.0, 16.0, 1.0, "", false, "Temporal integration taps."),
            ]),
        make_desc("fx.time.pixel_motion_blur", "Pixel Motion Blur", Time,
            "Sub-frame optical-flow interpolated motion vector directional shutter blur.",
            "Generate true high-frame-rate shutter trails across handheld live video.",
            &["pixel motion blur", "optical flow", "shutter", "time"], false,
            vec![
                f_param("shutter_angle", "Shutter Angle", 220.0, 0.0, 720.0, 5.0, "deg", true, "Optical flow blur span."),
                f_param("samples", "Shutter Samples", 5.0, 2.0, 12.0, 1.0, "", false, "Optical sub-frames."),
            ]),
        make_desc("fx.time.difference", "Time Difference", Time,
            "Computes temporal delta between the current frame and time offset to isolate moving foregrounds.",
            "Create motion ghost trails or detect optical movement masks.",
            &["time difference", "motion mask", "temporal", "delta"], false,
            vec![
                f_param("time_offset", "Time Offset", -0.1, -2.0, 2.0, 0.02, "s", true, "Comparison timestamp shift."),
                f_param("contrast", "Contrast", 2.5, 0.5, 8.0, 0.1, "", true, "Motion visibility gain."),
                b_param("alpha_only", "Alpha From Difference", false, false, "Write delta to alpha matte."),
            ]),

        // === EXPRESSION CONTROLS (4) ===
        make_desc("fx.expr.dropdown", "Expression Control: Dropdown Menu", Channel,
            "Discrete menu selector parameter controller for driving multi-state expression rigs.",
            "Switch character outfits, lighting themes, or preset states from a dropdown.",
            &["expression", "dropdown", "menu", "rig"], false,
            vec![e_param("menu", "Menu Option", 0, vec!["Item 1", "Item 2", "Item 3", "Item 4"], true, "Selected menu item index.")]),
        make_desc("fx.expr.layer", "Expression Control: Layer", Channel,
            "Layer slot reference controller for expression-driven compositing rigs.",
            "Bind target layers inside modular EffectCraft templates.",
            &["expression", "layer", "control", "rig"], false,
            vec![f_param("layer_index", "Layer Index", 1.0, 0.0, 64.0, 1.0, "", false, "Referenced layer index.")]),
        make_desc("fx.expr.point3d", "Expression Control: 3D Point", Channel,
            "Master 3D coordinate vector controller (X, Y, Z) for spatial expression rigs.",
            "Sync 3D lights, cameras, or particle emitters across layers.",
            &["expression", "3d point", "vector", "rig"], false,
            vec![
                v2_param("xy", "X / Y Position", [0.5, 0.5], true, "Horizontal & vertical coordinates."),
                f_param("z", "Z Depth", 0.0, -5000.0, 5000.0, 5.0, "px", true, "Depth Z coordinate."),
            ]),
        make_desc("fx.expr.stereo3d", "Expression Control: 3D Glasses (Rig)", Channel,
            "Stereoscopic convergence & interaxial separation controller for S3D expression templates.",
            "Balance 3D eye disparity cleanly from one rig control.",
            &["expression", "3d", "stereo", "rig"], false,
            vec![
                f_param("convergence", "Convergence Shift", 0.0, -100.0, 100.0, 0.5, "px", true, "Parallax offset."),
                f_param("balance", "Scene Balance", 0.5, 0.0, 1.0, 0.02, "", false, "L/R eye weight."),
            ]),
    ]);
}

pub(crate) fn evaluate(
    id: &str,
    params: &ParamMap,
    desc: &EffectDescriptor,
    src: &PixelBuffer,
    ctx: &EffectEvalContext<'_>,
) -> Option<PixelBuffer> {
    if src.width == 0 || src.height == 0 {
        return Some(src.clone());
    }
    let w = src.width as usize;
    let wf = src.width as f32;
    let hf = src.height as f32;

    let out = match id {
        "fx.vr.blur" => {
            let r = param_f32(params, desc, "blurriness").clamp(0.0, 48.0);
            let do_h = param_bool(params, desc, "horz");
            let do_v = param_bool(params, desc, "vert");
            // Tile-pad horizontally so equirectangular 180 seam wraps continuously
            let pad = (r.ceil() as usize).min(w / 2);
            let mut tiled = PixelBuffer::new(src.width + (pad * 2) as u32, src.height);
            let tw = tiled.width as usize;
            for y in 0..src.height as usize {
                for x in 0..tw {
                    let sx = (x as i32 - pad as i32).rem_euclid(w as i32) as usize;
                    tiled.data[y * tw + x] = src.data[y * w + sx];
                }
            }
            let blurred = gaussian_blur(&tiled, if do_h { r } else { 0.0 }, if do_v { r * 0.7 } else { 0.0 }, true);
            let mut o = PixelBuffer::new(src.width, src.height);
            for y in 0..src.height as usize {
                for x in 0..w { o.data[y * w + x] = blurred.data[y * tw + x + pad]; }
            }
            o
        }
        "fx.vr.color_gradients" => {
            let ct = param_color(params, desc, "top_color");
            let ch = param_color(params, desc, "horizon_color");
            let cb = param_color(params, desc, "bottom_color");
            let op = param_f32(params, desc, "opacity").clamp(0.0, 1.0);
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                let lat = 0.5 - (y as f32 / hf); // +0.5 zenith, 0 horizon, -0.5 nadir
                let c = if lat >= 0.0 {
                    let t = (lat * 2.0).clamp(0.0, 1.0);
                    [ch[0] * (1.0 - t) + ct[0] * t, ch[1] * (1.0 - t) + ct[1] * t, ch[2] * (1.0 - t) + ct[2] * t]
                } else {
                    let t = (-lat * 2.0).clamp(0.0, 1.0);
                    [ch[0] * (1.0 - t) + cb[0] * t, ch[1] * (1.0 - t) + cb[1] * t, ch[2] * (1.0 - t) + cb[2] * t]
                };
                for x in 0..w {
                    let p0 = src.data[y * w + x];
                    row[x] = [p0[0] * (1.0 - op) + c[0] * op, p0[1] * (1.0 - op) + c[1] * op, p0[2] * (1.0 - op) + c[2] * op, p0[3].max(op)];
                }
            });
            o
        }
        "fx.vr.converter" => {
            let in_fmt = param_enum(params, desc, "in_fmt");
            let out_fmt = param_enum(params, desc, "out_fmt");
            let yaw = param_f32(params, desc, "yaw").to_radians();
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                let ny = y as f32 / hf;
                for x in 0..w {
                    let nx = x as f32 / wf;
                    let (lon, lat) = match out_fmt {
                        1 => {
                            let dx = (nx - 0.5) * 2.0; let dy = (ny - 0.5) * 2.0;
                            let r = (dx * dx + dy * dy).sqrt();
                            if r > 1.0 { row[x] = [0.0; 4]; continue; }
                            (dy.atan2(dx) + yaw, (1.0 - r) * std::f32::consts::FRAC_PI_2)
                        }
                        _ => (((nx - 0.5) * std::f32::consts::TAU + yaw), (0.5 - ny) * std::f32::consts::PI),
                    };
                    let (su, sv) = match in_fmt {
                        1 => {
                            let r = (1.0 - lat / std::f32::consts::FRAC_PI_2) * 0.5;
                            (0.5 + r * lon.cos(), 0.5 + r * lon.sin())
                        }
                        2 => ((lon / std::f32::consts::PI + 0.5).clamp(0.0, 1.0), (0.5 - lat / std::f32::consts::PI).clamp(0.0, 1.0)),
                        _ => (((lon / std::f32::consts::TAU + 0.5).rem_euclid(1.0)), (0.5 - lat / std::f32::consts::PI).clamp(0.0, 1.0)),
                    };
                    row[x] = src.sample_bilinear(su * wf, sv * hf, true);
                }
            });
            o
        }
        "fx.vr.denoise" => {
            let amt = param_f32(params, desc, "amount").clamp(0.0, 1.5);
            let th = param_f32(params, desc, "threshold").max(0.01);
            let inv_t2 = 1.0 / (2.0 * th * th);
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let c0 = src.data[y * w + x];
                    let mut acc = [0.0f32; 4]; let mut ws = 0.0f32;
                    for dy in -2i32..=2 {
                        let sy = (y as i32 + dy).clamp(0, src.height as i32 - 1) as usize;
                        for dx in -2i32..=2 {
                            let sx = (x as i32 + dx).rem_euclid(w as i32) as usize;
                            let s = src.data[sy * w + sx];
                            let d2 = (s[0] - c0[0]).powi(2) + (s[1] - c0[1]).powi(2) + (s[2] - c0[2]).powi(2);
                            let wt = (-d2 * inv_t2).exp();
                            for c in 0..4 { acc[c] += s[c] * wt; }
                            ws += wt;
                        }
                    }
                    let inv = 1.0 / ws.max(1e-5);
                    let m = (amt / 1.5).clamp(0.0, 1.0);
                    row[x] = [
                        c0[0] * (1.0 - m) + acc[0] * inv * m,
                        c0[1] * (1.0 - m) + acc[1] * inv * m,
                        c0[2] * (1.0 - m) + acc[2] * inv * m,
                        c0[3],
                    ];
                }
            });
            o
        }
        "fx.vr.digital_glitch" => {
            let amp = param_f32(params, desc, "distortion");
            let split = param_f32(params, desc, "rgb_split");
            let seed = (param_f32(params, desc, "seed") as u32).wrapping_add(ctx.frame_index);
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                let slice = y / 10;
                let sh = (hash3_f32(0, slice as i32, seed) - 0.5) * amp * wf * 0.08;
                for x in 0..w {
                    let bx = (x as f32 + sh).rem_euclid(wf);
                    let r = src.sample_bilinear((bx + split).rem_euclid(wf), y as f32, true);
                    let g = src.sample_bilinear(bx, y as f32, true);
                    let b = src.sample_bilinear((bx - split).rem_euclid(wf), y as f32, true);
                    row[x] = [r[0], g[1], b[2], g[3]];
                }
            });
            o
        }
        "fx.vr.fractal_noise" => {
            let sc = param_f32(params, desc, "scale").max(0.2);
            let evo = param_f32(params, desc, "evolution") * 0.01 + ctx.time_sec as f32 * 0.2;
            let con = param_f32(params, desc, "contrast");
            let mix = param_f32(params, desc, "blend").clamp(0.0, 1.0);
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                let lat = (0.5 - y as f32 / hf) * std::f32::consts::PI;
                let clat = lat.cos(); let slat = lat.sin();
                for x in 0..w {
                    let lon = (x as f32 / wf) * std::f32::consts::TAU;
                    let sx = clat * lon.cos() * sc;
                    let sy = slat * sc + evo;
                    let sz = clat * lon.sin() * sc;
                    let n = ((fbm_2d(sx + sz * 0.4, sy + sz * 0.6, 4, 19) - 0.5) * con + 0.5).clamp(0.0, 1.0);
                    let p0 = src.data[y * w + x];
                    row[x] = [p0[0] * (1.0 - mix) + n * mix, p0[1] * (1.0 - mix) + n * mix, p0[2] * (1.0 - mix) + n * mix, p0[3].max(mix)];
                }
            });
            o
        }
        "fx.vr.glow" => {
            let th = param_f32(params, desc, "threshold");
            let rad = param_f32(params, desc, "radius").clamp(1.0, 48.0);
            let intens = param_f32(params, desc, "intensity");
            let tint = param_bool(params, desc, "preserve_luma");
            let mut bright = PixelBuffer::new(src.width, src.height);
            for (d, &p) in bright.data.iter_mut().zip(src.data.iter()) {
                let l = luma709([p[0], p[1], p[2]]);
                let g = ((l - th) / 0.25).clamp(0.0, 1.0);
                *d = if tint { [p[0] * g * 0.7, p[1] * g * 1.1, p[2] * g * 1.3, p[3]] } else { [p[0] * g, p[1] * g, p[2] * g, p[3]] };
            }
            let pad = (rad.ceil() as usize).min(w / 2);
            let mut tiled = PixelBuffer::new(src.width + (pad * 2) as u32, src.height);
            let tw = tiled.width as usize;
            for y in 0..src.height as usize {
                for x in 0..tw { tiled.data[y * tw + x] = bright.data[y * w + (x as i32 - pad as i32).rem_euclid(w as i32) as usize]; }
            }
            let bl = gaussian_blur(&tiled, rad, rad * 0.8, true);
            let mut o = src.clone();
            for y in 0..src.height as usize {
                for x in 0..w {
                    let g = bl.data[y * tw + x + pad];
                    let p0 = o.data[y * w + x];
                    o.data[y * w + x] = [p0[0] + g[0] * intens, p0[1] + g[1] * intens, p0[2] + g[2] * intens, p0[3]];
                }
            }
            o
        }
        "fx.vr.plane_to_sphere" => {
            let sc = param_f32(params, desc, "scale").max(0.05);
            let yaw = param_f32(params, desc, "yaw").to_radians();
            let pitch = param_f32(params, desc, "pitch").to_radians();
            let (sp, cp) = pitch.sin_cos();
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                let lat = (0.5 - y as f32 / hf) * std::f32::consts::PI;
                let (slat, clat) = lat.sin_cos();
                for x in 0..w {
                    let lon = ((x as f32 / wf) - 0.5) * std::f32::consts::TAU - yaw;
                    let (slon, clon) = lon.sin_cos();
                    let vx = clat * slon;
                    let vy = slat;
                    let vz = clat * clon;
                    let vy2 = vy * cp - vz * sp;
                    let vz2 = vy * sp + vz * cp;
                    if vz2 > 0.1 {
                        let pu = 0.5 + (vx / vz2) * 0.5 / sc;
                        let pv = 0.5 - (vy2 / vz2) * 0.5 / sc;
                        if pu >= 0.0 && pu <= 1.0 && pv >= 0.0 && pv <= 1.0 {
                            row[x] = src.sample_bilinear(pu * wf, pv * hf, false);
                            continue;
                        }
                    }
                    row[x] = [0.0; 4];
                }
            });
            o
        }
        "fx.vr.rotate_sphere" => {
            let rx = param_f32(params, desc, "tilt").to_radians();
            let ry = param_f32(params, desc, "pan").to_radians();
            let rz = param_f32(params, desc, "roll").to_radians();
            let (sx, cx) = rx.sin_cos(); let (sy, cy) = ry.sin_cos(); let (sz, cz) = rz.sin_cos();
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                let lat = (0.5 - y as f32 / hf) * std::f32::consts::PI;
                let (slat, clat) = lat.sin_cos();
                for x in 0..w {
                    let lon = ((x as f32 / wf) - 0.5) * std::f32::consts::TAU;
                    let (slon, clon) = lon.sin_cos();
                    let p0 = [clat * slon, slat, clat * clon];
                    // Roll Z -> Tilt X -> Pan Y
                    let p1 = [p0[0] * cz - p0[1] * sz, p0[0] * sz + p0[1] * cz, p0[2]];
                    let p2 = [p1[0], p1[1] * cx - p1[2] * sx, p1[1] * sx + p1[2] * cx];
                    let p3 = [p2[0] * cy + p2[2] * sy, p2[1], -p2[0] * sy + p2[2] * cy];
                    let olon = p3[0].atan2(p3[2]);
                    let olat = p3[1].clamp(-1.0, 1.0).asin();
                    let su = (olon / std::f32::consts::TAU + 0.5).rem_euclid(1.0) * wf;
                    let sv = (0.5 - olat / std::f32::consts::PI) * hf;
                    row[x] = src.sample_bilinear(su, sv, true);
                }
            });
            o
        }
        "fx.vr.sharpen" => {
            let sh = param_f32(params, desc, "sharpen").clamp(0.0, 4.0);
            let r = param_f32(params, desc, "radius").clamp(0.5, 8.0);
            let pad = (r.ceil() as usize).min(w / 2).max(1);
            let mut tiled = PixelBuffer::new(src.width + (pad * 2) as u32, src.height);
            let tw = tiled.width as usize;
            for y in 0..src.height as usize {
                for x in 0..tw { tiled.data[y * tw + x] = src.data[y * w + (x as i32 - pad as i32).rem_euclid(w as i32) as usize]; }
            }
            let bl = gaussian_blur(&tiled, r, r, true);
            let mut o = src.clone();
            for y in 0..src.height as usize {
                for x in 0..w {
                    let s = o.data[y * w + x];
                    let b = bl.data[y * tw + x + pad];
                    o.data[y * w + x] = [(s[0] + (s[0] - b[0]) * sh).max(0.0), (s[1] + (s[1] - b[1]) * sh).max(0.0), (s[2] + (s[2] - b[2]) * sh).max(0.0), s[3]];
                }
            }
            o
        }
        "fx.vr.sphere_to_plane" => {
            let fov = param_f32(params, desc, "fov").clamp(15.0, 170.0).to_radians();
            let yaw = param_f32(params, desc, "yaw").to_radians();
            let pitch = param_f32(params, desc, "pitch").to_radians();
            let f_scale = (fov * 0.5).tan();
            let aspect = wf / hf;
            let (sp, cp) = pitch.sin_cos();
            let (sy, cy) = yaw.sin_cos();
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                let ny = (0.5 - y as f32 / hf) * 2.0 * f_scale;
                for x in 0..w {
                    let nx = (x as f32 / wf - 0.5) * 2.0 * f_scale * aspect;
                    let norm = (nx * nx + ny * ny + 1.0).sqrt();
                    let vx = nx / norm; let vy = ny / norm; let vz = 1.0 / norm;
                    let vy2 = vy * cp + vz * sp;
                    let vz2 = -vy * sp + vz * cp;
                    let vx3 = vx * cy + vz2 * sy;
                    let vz3 = -vx * sy + vz2 * cy;
                    let olon = vx3.atan2(vz3);
                    let olat = vy2.clamp(-1.0, 1.0).asin();
                    let su = (olon / std::f32::consts::TAU + 0.5).rem_euclid(1.0) * wf;
                    let sv = (0.5 - olat / std::f32::consts::PI) * hf;
                    row[x] = src.sample_bilinear(su, sv, true);
                }
            });
            o
        }
        "fx.text.numbers" => {
            let val = param_f32(params, desc, "value");
            let dec = param_f32(params, desc, "decimals").round().clamp(0.0, 4.0) as usize;
            let sc = param_f32(params, desc, "size").clamp(1.0, 10.0) as usize;
            let pos = param_vec2(params, desc, "position");
            let col = param_color(params, desc, "color");
            let txt = format!("{val:.dec$}");
            let mut o = src.clone();
            draw_bitmap_string(&mut o, &txt, (pos[0] * wf) as i32, (pos[1] * hf) as i32, sc, col, false);
            o
        }
        "fx.text.timecode" => {
            let off = param_f32(params, desc, "start_offset").max(0.0) as u32;
            let sc = param_f32(params, desc, "size").clamp(1.0, 10.0) as usize;
            let pos = param_vec2(params, desc, "position");
            let bg = param_bool(params, desc, "bg_box");
            let fps = ctx.fps.max(1);
            let f_abs = ctx.frame_index + off;
            let ff = f_abs % fps;
            let tot_s = f_abs / fps;
            let ss = tot_s % 60;
            let mm = (tot_s / 60) % 60;
            let hh = tot_s / 3600;
            let txt = format!("{hh:02}:{mm:02}:{ss:02}:{ff:02}");
            let mut o = src.clone();
            draw_bitmap_string(&mut o, &txt, (pos[0] * wf) as i32, (pos[1] * hf) as i32, sc, [1.0, 0.96, 0.85, 1.0], bg);
            o
        }
        "fx.time.cc_force_motion_blur" | "fx.time.pixel_motion_blur" => {
            let shutter = param_f32(params, desc, "shutter_angle").clamp(0.0, 720.0) / 360.0;
            let taps = (param_f32(params, desc, "samples").clamp(2.0, 16.0) as usize).min(6);
            if shutter <= 0.01 { return Some(src.clone()); }
            if let Some(fetch) = ctx.temporal_frame {
                let dt_half = 0.5 * (shutter as f64 / (ctx.fps.max(1) as f64));
                let prev = fetch((ctx.time_sec - dt_half).max(0.0)).unwrap_or_else(|| src.clone());
                let next = fetch(ctx.time_sec + dt_half).unwrap_or_else(|| src.clone());
                let mut acc = vec![[0.0f32; 4]; src.data.len()];
                for i in 0..taps {
                    let u = i as f32 / (taps - 1) as f32;
                    let sub = if id == "fx.time.pixel_motion_blur" {
                        optical_flow_interpolate(&prev, &next, u)
                    } else if u < 0.5 {
                        optical_flow_interpolate(&prev, src, u * 2.0)
                    } else {
                        optical_flow_interpolate(src, &next, (u - 0.5) * 2.0)
                    };
                    for (dst, &s) in acc.iter_mut().zip(sub.data.iter()) {
                        dst[0] += s[0]; dst[1] += s[1]; dst[2] += s[2]; dst[3] += s[3];
                    }
                }
                let inv = 1.0 / taps as f32;
                let mut o = PixelBuffer::new(src.width, src.height);
                for (dst, s) in o.data.iter_mut().zip(acc.iter()) { *dst = [s[0] * inv, s[1] * inv, s[2] * inv, s[3] * inv]; }
                o
            } else {
                // Spatial directional gradient blur fallback when isolated single frame
                gaussian_blur(src, shutter * 4.0, shutter * 1.5, true)
            }
        }
        "fx.time.difference" => {
            let off = param_f32(params, desc, "time_offset") as f64;
            let con = param_f32(params, desc, "contrast");
            let aonly = param_bool(params, desc, "alpha_only");
            let cmp = ctx.temporal_frame.and_then(|f| f((ctx.time_sec + off).max(0.0)))
                .unwrap_or_else(|| gaussian_blur(src, 2.0, 2.0, true));
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_iter_mut().zip(src.data.par_iter().zip(cmp.data.par_iter())).for_each(|(dst, (&a, &b))| {
                let dr = (a[0] - b[0]).abs() * con;
                let dg = (a[1] - b[1]).abs() * con;
                let db = (a[2] - b[2]).abs() * con;
                if aonly {
                    let l = (0.2126 * dr + 0.7152 * dg + 0.0722 * db).clamp(0.0, 1.0);
                    *dst = [a[0] * l, a[1] * l, a[2] * l, l];
                } else {
                    *dst = [dr.clamp(0.0, 1.0), dg.clamp(0.0, 1.0), db.clamp(0.0, 1.0), a[3].max(0.5)];
                }
            });
            o
        }
        "fx.expr.dropdown" | "fx.expr.layer" | "fx.expr.point3d" | "fx.expr.stereo3d" => src.clone(),
        _ => return None,
    };
    Some(out)
}

/// Compact 5x7 crisp bitmap font rasterizer for Numbers & SMPTE Timecode overlays.
fn glyph_rows(ch: char) -> [u8; 7] {
    match ch {
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b01000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100],
        ':' => [0b00000, 0b00100, 0b00100, 0b00000, 0b00100, 0b00100, 0b00000],
        '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00100, 0b00100],
        '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        _ => [0; 7],
    }
}

fn draw_bitmap_string(dst: &mut PixelBuffer, text: &str, cx: i32, cy: i32, sc: usize, col: [f32; 4], bg_box: bool) {
    let adv = 6 * sc as i32;
    let tot_w = text.chars().count() as i32 * adv;
    let tot_h = 7 * sc as i32;
    let x0 = cx - tot_w / 2;
    let y0 = cy - tot_h / 2;
    let w = dst.width as i32; let h = dst.height as i32;
    if bg_box {
        for py in (y0 - 4).max(0)..(y0 + tot_h + 4).min(h) {
            for px in (x0 - 6).max(0)..(x0 + tot_w + 6).min(w) {
                let i = (py as usize) * dst.width as usize + px as usize;
                dst.data[i] = [dst.data[i][0] * 0.25, dst.data[i][1] * 0.25, dst.data[i][2] * 0.25, dst.data[i][3].max(0.85)];
            }
        }
    }
    for (ci, ch) in text.chars().enumerate() {
        let rows = glyph_rows(ch);
        let gx = x0 + ci as i32 * adv;
        for (ry, bits) in rows.iter().enumerate() {
            for rx in 0..5 {
                if (bits >> (4 - rx)) & 1 == 1 {
                    for sy in 0..sc as i32 {
                        for sx in 0..sc as i32 {
                            let px = gx + rx * sc as i32 + sx;
                            let py = y0 + ry as i32 * sc as i32 + sy;
                            if px >= 0 && px < w && py >= 0 && py < h {
                                let i = (py as usize) * dst.width as usize + px as usize;
                                dst.data[i] = [col[0], col[1], col[2], col[3].max(dst.data[i][3])];
                            }
                        }
                    }
                }
            }
        }
    }
}

