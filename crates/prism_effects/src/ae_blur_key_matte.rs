//! Extended After Effects / EffectCraft Blur, Sharpen, Keying, Matte & Noise Effects.

use crate::blur::gaussian_blur;
use crate::color_fx::{hsl_to_rgb, rgb_to_hsl};
use crate::pro_fx::EffectEvalContext;
use crate::registry::*;
use prism_color::PixelBuffer;
use rayon::prelude::*;

pub(crate) fn register_descriptors(out: &mut Vec<EffectDescriptor>) {
    use EffectCategory::{BlurAndSharpen, KeyingAndMatte, NoiseAndGrain};
    out.extend([
        // === BLUR & SHARPEN (4) ===
        make_desc("fx.blur.cc_cross", "CC Cross Blur", BlurAndSharpen,
            "Averages horizontal & vertical separable blur passes cleanly for soft glow trails.",
            "Create dreamy crossed anamorphic streaks or architectural soft glows.",
            &["cc cross blur", "blur", "cross", "cc"], false,
            vec![
                f_param("rad_x", "Radius X", 14.0, 0.0, 80.0, 0.5, "px", true, "Horizontal blur width."),
                f_param("rad_y", "Radius Y", 14.0, 0.0, 80.0, 0.5, "px", true, "Vertical blur height."),
                f_param("blend", "Cross Blend", 0.5, 0.0, 1.0, 0.02, "", false, "Mix X vs Y blur balance."),
            ]),
        make_desc("fx.blur.cc_vector", "CC Vector Blur", BlurAndSharpen,
            "Computes directional flow vectors from a secondary height map (or self luminance) to sculpt painterly smears.",
            "Turn turbulent noise or titles into brushed metallic/liquid ridges.",
            &["cc vector blur", "vector", "smear", "flow", "cc"], false,
            vec![
                e_param("type", "Vector Type", 0, vec!["Natural", "Perpendicular", "Direction Fading"], true, "Gradient orientation."),
                f_param("amount", "Amount", 14.0, -40.0, 40.0, 0.5, "px", true, "Vector advection length."),
                f_param("ridge", "Ridge Smoothness", 2.0, 0.0, 12.0, 0.25, "px", false, "Map pre-smoothing."),
            ]),
        make_desc("fx.blur.smart", "Smart Blur", BlurAndSharpen,
            "Edge-threshold smoothing blurring flat surfaces while locking high-contrast lines crisp.",
            "Clean compressed gradients and skin tones without softening edges.",
            &["smart blur", "smooth", "edges", "beauty"], false,
            vec![
                f_param("radius", "Radius", 3.5, 0.5, 12.0, 0.25, "px", true, "Spatial radius."),
                f_param("threshold", "Threshold", 0.14, 0.01, 0.8, 0.01, "", true, "Edge preservation cutoff."),
                e_param("mode", "Mode", 0, vec!["Normal", "Edge Only", "Overlay Edge"], false, "Render edges or clean image."),
            ]),
        make_desc("fx.sharpen.camera_deblur", "Camera-Shake Deblur", BlurAndSharpen,
            "Iterative directional PSF deconvolution sharpening recovering linear motion smear.",
            "Rescue soft frames caused by fast camera panning.",
            &["camera shake deblur", "deblur", "sharpen", "rescue"], false,
            vec![
                f_param("strength", "Deblur Strength", 0.85, 0.0, 2.5, 0.05, "", true, "Deconvolution gain."),
                f_param("radius", "Blur Length", 3.0, 1.0, 10.0, 0.5, "px", true, "Estimated motion blur span."),
                f_param("angle", "Blur Angle", 0.0, -180.0, 180.0, 2.0, "deg", false, "Shake direction."),
            ]),

        // === KEYING (8) ===
        make_desc("fx.key.wire_removal", "CC Simple Wire Removal", KeyingAndMatte,
            "Seamlessly repairs a rig wire/microphone boom line using orthogonal neighbor cloning.",
            "Paint out stunt wires, tripod legs, or sensor lines between Point A and Point B.",
            &["cc simple wire removal", "wire removal", "cleanup", "rig"], false,
            vec![
                v2_param("point_a", "Point A", [0.25, 0.5], true, "Start coordinate (0..1)."),
                v2_param("point_b", "Point B", [0.75, 0.5], true, "End coordinate (0..1)."),
                f_param("thickness", "Thickness", 6.0, 1.0, 40.0, 0.5, "px", true, "Wire stroke diameter."),
            ]),
        make_desc("fx.key.color_diff", "Color Difference Key", KeyingAndMatte,
            "Classic optical blue/green difference matte extraction with shadow/highlight clip points.",
            "Pull clean transparent mattes across uneven green/blue screens.",
            &["color difference key", "chroma key", "green screen", "blue screen"], false,
            vec![
                e_param("screen", "Screen Channel", 0, vec!["Green Screen", "Blue Screen", "Red Screen"], true, "Backing color."),
                f_param("in_black", "Matte In Black", 0.05, 0.0, 0.8, 0.01, "", true, "Clip dark matte noise."),
                f_param("in_white", "Matte In White", 0.65, 0.1, 1.0, 0.01, "", true, "Solidify foreground."),
            ]),
        make_desc("fx.key.color_range", "Color Range", KeyingAndMatte,
            "Multi-channel RGB/YUV key range extraction with adjustable fuzziness feather.",
            "Key arbitrarily colored studio walls, sky patches, or colored objects.",
            &["color range", "key", "chroma", "fuzziness"], false,
            vec![
                c_param("key_color", "Key Color", [0.1, 0.8, 0.2, 1.0], true, "Sampled target color."),
                f_param("fuzziness", "Fuzziness", 0.25, 0.01, 1.0, 0.01, "", true, "Range acceptance radius."),
                f_param("softness", "Softness", 0.12, 0.0, 0.5, 0.01, "", false, "Edge rolloff."),
            ]),
        make_desc("fx.key.difference_matte", "Difference Matte", KeyingAndMatte,
            "Subtracts a secondary clean-plate background layer to key foreground action without a greenscreen.",
            "Supply clean empty plate as layer below/above to extract moving subject.",
            &["difference matte", "clean plate", "background subtract"], false,
            vec![
                f_param("tolerance", "Matching Tolerance", 0.14, 0.01, 0.8, 0.01, "", true, "Allowed background variance."),
                f_param("softness", "Matching Softness", 0.12, 0.0, 0.6, 0.01, "", true, "Alpha feather width."),
            ]),
        make_desc("fx.key.extract", "Extract", KeyingAndMatte,
            "Removes brightness bands by extracting Luminance, Red, Green, or Blue histogram slices.",
            "Key out black ink drawings, white paper backgrounds, or hot flares cleanly.",
            &["extract", "luma key", "key white", "key black"], false,
            vec![
                e_param("channel", "Channel", 0, vec!["Luminance", "Red", "Green", "Blue"], true, "Channel used for matte."),
                f_param("black_pt", "Black Point", 0.15, 0.0, 1.0, 0.01, "", true, "Key out below value."),
                f_param("white_pt", "White Point", 0.95, 0.0, 1.0, 0.01, "", true, "Keep opaque up to value."),
                f_param("softness", "Softness", 0.08, 0.0, 0.4, 0.01, "", false, "Transition feather."),
                b_param("invert", "Invert", false, false, "Flip matte polarity."),
            ]),
        make_desc("fx.key.inner_outer", "Inner/Outer Key", KeyingAndMatte,
            "Separates foreground center color region from background perimeter boundaries.",
            "Cut subjects cleanly when background and foreground hues vary softly.",
            &["inner outer key", "foreground", "key", "separation"], false,
            vec![
                c_param("fg_hint", "Foreground Color Hint", [0.8, 0.65, 0.55, 1.0], true, "Interior sample."),
                c_param("bg_hint", "Background Color Hint", [0.1, 0.75, 0.2, 1.0], true, "Outer backdrop sample."),
                f_param("cleanup", "Edge Bias", 0.5, 0.0, 1.0, 0.02, "", true, "Balance toward foreground/background."),
            ]),
        make_desc("fx.key.cleaner", "Key Cleaner", KeyingAndMatte,
            "Reduces alpha chatter on keyed edges and restores foreground edge fidelity.",
            "Stack directly below any green-screen keyer to remove shimmering halos.",
            &["key cleaner", "dehalo", "chatter", "despill", "matte"], false,
            vec![
                f_param("radius", "Additional Edge Radius", 2.0, 1.0, 8.0, 0.5, "px", true, "Cleanup width."),
                f_param("chatter", "Reduce Chatter", 0.6, 0.0, 1.0, 0.05, "", true, "Edge smoothing weight."),
            ]),
        make_desc("fx.key.screen", "Screen Key", KeyingAndMatte,
            "Precision optical backing keyer with screen gain, balance, clip & automatic despill.",
            "High-precision chroma extraction comparable to dedicated matte pullers.",
            &["screen key", "keylight", "chroma key", "green screen", "despill"], false,
            vec![
                c_param("screen_color", "Screen Colour", [0.08, 0.82, 0.18, 1.0], true, "Backing color."),
                f_param("gain", "Screen Gain", 1.15, 0.2, 2.5, 0.02, "", true, "Key sensitivity."),
                f_param("balance", "Screen Balance", 0.5, 0.0, 1.0, 0.02, "", false, "Spill comparison balance."),
                f_param("clip_black", "Clip Black", 0.06, 0.0, 0.7, 0.01, "", true, "Clean backdrop threshold."),
                f_param("clip_white", "Clip White", 0.88, 0.2, 1.0, 0.01, "", true, "Opaque subject threshold."),
                f_param("despill", "Despill Strength", 0.85, 0.0, 1.0, 0.02, "", false, "Remove reflected backing cast."),
            ]),

        // === MATTE (4) ===
        make_desc("fx.matte.choker_2", "Matte Choker", KeyingAndMatte,
            "Two-stage geometric soft-blur and gray-level choke for shrinking/expanding mattes cleanly.",
            "Remove jagged dark/light halos around alpha cutouts cleanly.",
            &["matte choker", "choke", "shrink matte", "halo"], false,
            vec![
                f_param("softness_1", "Geometric Softness 1", 3.0, 0.0, 16.0, 0.5, "px", true, "Stage 1 blur."),
                f_param("choke_1", "Choke 1", 0.25, -0.8, 0.8, 0.02, "", true, "Stage 1 shrink/expand."),
                f_param("softness_2", "Geometric Softness 2", 2.0, 0.0, 16.0, 0.5, "px", false, "Stage 2 blur."),
            ]),
        make_desc("fx.matte.refine_hard", "Refine Hard Matte", KeyingAndMatte,
            "Crisps jagged polygon masks or keyer mattes with contrast, choke, and color decontamination.",
            "Polish hard-edged subjects after rotoscoping.",
            &["refine hard matte", "roto", "choke", "decontaminate"], false,
            vec![
                f_param("smooth", "Smooth", 1.5, 0.0, 8.0, 0.25, "px", true, "Contour smoothing."),
                f_param("choke", "Shift Edge", 0.15, -0.8, 0.8, 0.02, "", true, "Contract or expand edge."),
                f_param("contrast", "Contrast", 1.6, 0.5, 4.0, 0.1, "", false, "Crisp alpha steepness."),
            ]),
        make_desc("fx.matte.refine_soft", "Refine Soft Matte", KeyingAndMatte,
            "Extracts fine hair/fur translucency on soft edges while removing backdrop color bleed.",
            "Stack after Roto Brush or Keying for detailed wispy borders.",
            &["refine soft matte", "hair", "feather", "decontaminate"], false,
            vec![
                f_param("feather", "Feather", 4.0, 0.0, 20.0, 0.5, "px", true, "Soft boundary width."),
                f_param("decontaminate", "Decontaminate Colors", 0.75, 0.0, 1.0, 0.02, "", true, "Strip backing bleed."),
            ]),
        make_desc("fx.matte.object_cv", "Object Matte (Classical CV)", KeyingAndMatte,
            "Non-AI mathematical center-foreground vs perimeter-background probabilistic segmentation.",
            "Automatically isolate a centered subject without ML weights.",
            &["object matte", "grabcut", "roto", "segmentation", "classical cv"], false,
            vec![
                f_param("fg_radius", "Focus Center Radius", 0.42, 0.1, 0.9, 0.02, "", true, "Center foreground seed radius."),
                f_param("sensitivity", "Separation Sensitivity", 0.55, 0.1, 1.0, 0.02, "", true, "Color model separation."),
                f_param("feather", "Edge Feather", 2.0, 0.0, 12.0, 0.5, "px", false, "Smooth edge falloff."),
            ]),

        // === NOISE & GRAIN (10) ===
        make_desc("fx.noise.curl", "Curl Noise", NoiseAndGrain,
            "Incompressible divergence-free 2D curl fluid noise field.",
            "Generate organic flowing mist, liquid streaks, and nebula displacement maps.",
            &["curl noise", "fluid", "nebula", "smoke", "plasma"], false,
            vec![
                f_param("scale", "Scale", 120.0, 16.0, 400.0, 4.0, "px", true, "Feature cell scale."),
                f_param("evolution", "Evolution", 0.5, -100.0, 100.0, 0.05, "", true, "Phase evolution."),
                f_param("mix", "Blend Overlay", 0.65, 0.0, 1.0, 0.02, "", true, "Composite opacity."),
                c_param("tint", "Fluid Color", [0.3, 0.85, 1.0, 1.0], true, "Curl mist color."),
            ]),
        make_desc("fx.noise.dust_scratches", "Dust & Scratches", NoiseAndGrain,
            "Replaces bright/dark film dust and hairline specks where deviation exceeds threshold.",
            "Clean scanned film footage or remove hot dead pixels without blurring clean detail.",
            &["dust scratches", "cleanup", "median", "film"], false,
            vec![
                f_param("radius", "Radius", 2.0, 1.0, 6.0, 1.0, "px", true, "Neighborhood size."),
                f_param("threshold", "Threshold", 0.08, 0.0, 0.8, 0.01, "", true, "Deviation trigger level."),
            ]),
        make_desc("fx.noise.match_grain", "Match Grain", NoiseAndGrain,
            "Measures spatial high-frequency variance from a secondary layer and applies matched organic grain.",
            "Blend CG elements invisibly into grainy live-action plates.",
            &["match grain", "film grain", "comp", "match"], false,
            vec![
                f_param("intensity", "Intensity Override", 1.0, 0.0, 3.0, 0.05, "", true, "Measured variance scale."),
                f_param("size", "Grain Size", 1.2, 0.5, 4.0, 0.1, "", false, "Clump scale."),
            ]),
        make_desc("fx.noise.median", "Median", NoiseAndGrain,
            "Rank-order 2D median filter erasing salt-and-pepper noise while keeping sharp edges.",
            "Remove sensor speckles or create painterly flat-region stylized looks.",
            &["median", "denoise", "clean", "painterly"], false,
            vec![f_param("radius", "Radius", 2.0, 1.0, 6.0, 1.0, "px", true, "Filter window half-width.")]),
        make_desc("fx.noise.basic", "Noise", NoiseAndGrain,
            "Adds high-speed sensor/film noise across RGB luminance or full color.",
            "Break up 8-bit banding gradients cleanly.",
            &["noise", "grain", "dither", "sensor"], false,
            vec![
                f_param("amount", "Amount of Noise", 0.12, 0.0, 1.0, 0.01, "", true, "Noise amplitude."),
                b_param("color", "Use Color Noise", true, true, "Per-channel RGB vs monochromatic."),
                b_param("animated", "Animated Seed", true, false, "Vary pattern every frame."),
            ]),
        make_desc("fx.noise.alpha", "Noise Alpha", NoiseAndGrain,
            "Applies structured noise perforation and edge breakup directly into Alpha channel.",
            "Erode graphic edges, grunge masks, or dissolve textures.",
            &["noise alpha", "alpha", "dissolve", "grunge"], false,
            vec![
                f_param("amount", "Amount", 0.35, 0.0, 1.0, 0.02, "", true, "Alpha noise amplitude."),
                f_param("scale", "Noise Scale", 16.0, 1.0, 128.0, 1.0, "px", true, "Pattern feature size."),
            ]),
        make_desc("fx.noise.hls", "Noise HLS", NoiseAndGrain,
            "Adds independent Hue, Lightness, and Saturation grain perturbation.",
            "Introduce realistic analog chroma/luma grain separately.",
            &["noise hls", "chroma noise", "luma grain"], false,
            vec![
                f_param("hue", "Hue", 0.08, 0.0, 1.0, 0.01, "", true, "Hue noise variance."),
                f_param("lightness", "Lightness", 0.12, 0.0, 1.0, 0.01, "", true, "Luminance noise."),
                f_param("saturation", "Saturation", 0.10, 0.0, 1.0, 0.01, "", true, "Saturation jitter."),
            ]),
        make_desc("fx.noise.hls_auto", "Noise HLS Auto", NoiseAndGrain,
            "Frame-animated Hue, Lightness, and Saturation grain generator.",
            "Realistic running 16mm/35mm film grain without manual keyframing.",
            &["noise hls auto", "film grain", "animated"], false,
            vec![
                f_param("hue", "Hue", 0.06, 0.0, 1.0, 0.01, "", true, "Hue grain variance."),
                f_param("lightness", "Lightness", 0.14, 0.0, 1.0, 0.01, "", true, "Luma grain variance."),
                f_param("saturation", "Saturation", 0.08, 0.0, 1.0, 0.01, "", true, "Chroma grain variance."),
                f_param("speed", "Noise Animation Speed", 24.0, 1.0, 120.0, 1.0, "", false, "Temporal seed cadence."),
            ]),
        make_desc("fx.noise.remove", "Remove Grain", NoiseAndGrain,
            "Edge-preserving multi-pass spatial luma/chroma denoising filter.",
            "Smooth low-light high-ISO camera grain without muddying detail.",
            &["remove grain", "denoise", "clean", "iso"], false,
            vec![
                f_param("strength", "Noise Reduction", 0.65, 0.0, 1.0, 0.02, "", true, "Smoothing intensity."),
                f_param("threshold", "Fine Detail Preservation", 0.12, 0.01, 0.5, 0.01, "", true, "Edge guard."),
                b_param("chroma_boost", "Extra Chroma Smooth", true, false, "Clean color blotches harder."),
            ]),
        make_desc("fx.noise.turbulent", "Turbulent Noise", NoiseAndGrain,
            "Animated multi-octave turbulent/ridged fractal noise synthesis.",
            "Create flowing fire turbulence, abstract textures, and displacement maps.",
            &["turbulent noise", "fractal", "smoke", "plasma"], false,
            vec![
                e_param("type", "Fractal Type", 0, vec!["Turbulent Smooth", "Ridged Sharp", "Dynamic Clouds"], true, "Noise math."),
                f_param("contrast", "Contrast", 1.4, 0.2, 4.0, 0.05, "", true, "Brightness contrast."),
                f_param("scale", "Scale", 90.0, 10.0, 350.0, 2.0, "px", true, "Noise feature wavelength."),
                f_param("evolution", "Evolution", 0.4, -100.0, 100.0, 0.05, "", true, "Animated offset."),
                f_param("blend", "Blend with Layer", 0.8, 0.0, 1.0, 0.02, "", false, "Overlay opacity."),
            ]),
    ]);
}

#[inline]
fn median_patch(src: &PixelBuffer, xi: i32, yi: i32, rad: i32) -> [f32; 4] {
    let mut rs = Vec::with_capacity(((rad * 2 + 1) * (rad * 2 + 1)) as usize);
    let mut gs = Vec::with_capacity(rs.capacity());
    let mut bs = Vec::with_capacity(rs.capacity());
    let mut als = Vec::with_capacity(rs.capacity());
    for dy in -rad..=rad {
        for dx in -rad..=rad {
            let p = src.get_clamped(xi + dx, yi + dy);
            rs.push(p[0]); gs.push(p[1]); bs.push(p[2]); als.push(p[3]);
        }
    }
    rs.sort_by(|a, b| a.total_cmp(b));
    gs.sort_by(|a, b| a.total_cmp(b));
    bs.sort_by(|a, b| a.total_cmp(b));
    als.sort_by(|a, b| a.total_cmp(b));
    let m = rs.len() / 2;
    [rs[m], gs[m], bs[m], als[m]]
}

pub(crate) fn evaluate(
    id: &str,
    params: &ParamMap,
    desc: &EffectDescriptor,
    src: &PixelBuffer,
    ctx: &EffectEvalContext<'_>,
) -> Option<PixelBuffer> {
    let w = src.width.max(1) as usize;
    let h = src.height.max(1) as usize;
    let wf = src.width.max(1) as f32;
    let hf = src.height.max(1) as f32;

    let out = match id {
        "fx.blur.cc_cross" => {
            let rx = param_f32(params, desc, "rad_x");
            let ry = param_f32(params, desc, "rad_y");
            let bl = param_f32(params, desc, "blend").clamp(0.0, 1.0);
            let bx = gaussian_blur(src, rx, 0.0, true);
            let by = gaussian_blur(src, 0.0, ry, true);
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_iter_mut().enumerate().for_each(|(i, dst)| {
                let a = bx.data[i];
                let b = by.data[i];
                *dst = [
                    a[0] * (1.0 - bl) + b[0] * bl,
                    a[1] * (1.0 - bl) + b[1] * bl,
                    a[2] * (1.0 - bl) + b[2] * bl,
                    a[3] * (1.0 - bl) + b[3] * bl,
                ];
            });
            o
        }
        "fx.blur.cc_vector" => {
            let kind = param_enum(params, desc, "type");
            let amt = param_f32(params, desc, "amount").clamp(-48.0, 48.0);
            let ridge = param_f32(params, desc, "ridge");
            let sec = ctx.secondary_layer.and_then(|f| f(0));
            let base_map = sec.as_ref().unwrap_or(src);
            let smooth_map = if ridge > 0.3 { gaussian_blur(base_map, ridge, ridge, true) } else { base_map.clone() };
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                let yi = y as i32;
                for x in 0..w {
                    let xi = x as i32;
                    let gx = luma709(to_straight_px(smooth_map.get_clamped(xi + 1, yi)).0)
                        - luma709(to_straight_px(smooth_map.get_clamped(xi - 1, yi)).0);
                    let gy = luma709(to_straight_px(smooth_map.get_clamped(xi, yi + 1)).0)
                        - luma709(to_straight_px(smooth_map.get_clamped(xi, yi - 1)).0);
                    let (vx, vy) = if kind == 1 { (-gy, gx) } else { (gx, gy) };
                    let mut acc = [0.0f32; 4];
                    let taps = 5i32;
                    for s in 0..taps {
                        let u = if kind == 2 { s as f32 / (taps - 1) as f32 } else { (s as f32 / (taps - 1) as f32) - 0.5 };
                        let px = src.sample_bilinear(x as f32 + vx * amt * u * 2.0, y as f32 + vy * amt * u * 2.0, true);
                        for c in 0..4 { acc[c] += px[c] / taps as f32; }
                    }
                    row[x] = acc;
                }
            });
            o
        }
        "fx.blur.smart" | "fx.noise.remove" => {
            let rad = if id == "fx.blur.smart" {
                (param_f32(params, desc, "radius").round() as i32).clamp(1, 7)
            } else {
                3
            };
            let thresh = param_f32(params, desc, "threshold").clamp(0.01, 0.9);
            let mode = if id == "fx.blur.smart" { param_enum(params, desc, "mode") } else { 0 };
            let strength = if id == "fx.noise.remove" { param_f32(params, desc, "strength").clamp(0.0, 1.0) } else { 1.0 };
            let inv2t2 = 1.0 / (2.0 * thresh * thresh);
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                let yi = y as i32;
                for x in 0..w {
                    let xi = x as i32;
                    let c = src.get_clamped(xi, yi);
                    let mut acc = [0.0f32; 4];
                    let mut wsum = 0.0f32;
                    for dy in -rad..=rad {
                        for dx in -rad..=rad {
                            let p = src.get_clamped(xi + dx, yi + dy);
                            let d2 = (p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2);
                            let wt = (-d2 * inv2t2).exp();
                            for k in 0..4 { acc[k] += p[k] * wt; }
                            wsum += wt;
                        }
                    }
                    let sm = [acc[0] / wsum.max(1e-5), acc[1] / wsum.max(1e-5), acc[2] / wsum.max(1e-5), acc[3] / wsum.max(1e-5)];
                    row[x] = match mode {
                        1 => {
                            let edge = ((c[0] - sm[0]).abs() + (c[1] - sm[1]).abs() + (c[2] - sm[2]).abs()) * 2.5;
                            [edge, edge, edge, c[3]]
                        }
                        2 => {
                            let edge = ((c[0] - sm[0]).abs() + (c[1] - sm[1]).abs() + (c[2] - sm[2]).abs()) * 1.5;
                            [sm[0] + edge, sm[1] + edge, sm[2] + edge, sm[3]]
                        }
                        _ => [
                            c[0] * (1.0 - strength) + sm[0] * strength,
                            c[1] * (1.0 - strength) + sm[1] * strength,
                            c[2] * (1.0 - strength) + sm[2] * strength,
                            c[3],
                        ],
                    };
                }
            });
            o
        }
        "fx.sharpen.camera_deblur" => {
            let str_v = param_f32(params, desc, "strength").clamp(0.0, 3.0);
            let len = param_f32(params, desc, "radius").clamp(1.0, 12.0);
            let ang = param_f32(params, desc, "angle").to_radians();
            let (s, c) = ang.sin_cos();
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let center = src.get_clamped(x as i32, y as i32);
                    let p_prev = src.sample_bilinear(x as f32 - c * len * 0.5, y as f32 - s * len * 0.5, true);
                    let p_next = src.sample_bilinear(x as f32 + c * len * 0.5, y as f32 + s * len * 0.5, true);
                    let avg = [(p_prev[0] + p_next[0]) * 0.5, (p_prev[1] + p_next[1]) * 0.5, (p_prev[2] + p_next[2]) * 0.5];
                    row[x] = [
                        (center[0] + (center[0] - avg[0]) * str_v).max(0.0),
                        (center[1] + (center[1] - avg[1]) * str_v).max(0.0),
                        (center[2] + (center[2] - avg[2]) * str_v).max(0.0),
                        center[3],
                    ];
                }
            });
            o
        }
        "fx.key.wire_removal" => {
            let pa = param_vec2(params, desc, "point_a");
            let pb = param_vec2(params, desc, "point_b");
            let thick = param_f32(params, desc, "thickness").max(1.0);
            let ax = pa[0] * wf; let ay = pa[1] * hf;
            let bx = pb[0] * wf; let by = pb[1] * hf;
            let dx = bx - ax; let dy = by - ay;
            let len2 = (dx * dx + dy * dy).max(1.0);
            let inv_len = 1.0 / len2.sqrt();
            let nx = -dy * inv_len;
            let ny = dx * inv_len;
            let mut o = src.clone();
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let px = x as f32; let py = y as f32;
                    let t = (((px - ax) * dx + (py - ay) * dy) / len2).clamp(0.0, 1.0);
                    let cx = ax + dx * t; let cy = ay + dy * t;
                    let dist = ((px - cx).powi(2) + (py - cy).powi(2)).sqrt();
                    if dist <= thick * 0.65 {
                        let s0 = src.sample_bilinear(cx + nx * thick, cy + ny * thick, true);
                        let s1 = src.sample_bilinear(cx - nx * thick, cy - ny * thick, true);
                        let w_blend = (1.0 - (dist / (thick * 0.65))).clamp(0.0, 1.0);
                        let interp = [(s0[0] + s1[0]) * 0.5, (s0[1] + s1[1]) * 0.5, (s0[2] + s1[2]) * 0.5, (s0[3] + s1[3]) * 0.5];
                        row[x] = [
                            row[x][0] * (1.0 - w_blend) + interp[0] * w_blend,
                            row[x][1] * (1.0 - w_blend) + interp[1] * w_blend,
                            row[x][2] * (1.0 - w_blend) + interp[2] * w_blend,
                            row[x][3] * (1.0 - w_blend) + interp[3] * w_blend,
                        ];
                    }
                }
            });
            o
        }
        "fx.key.color_diff" => {
            let scr = param_enum(params, desc, "screen");
            let ib = param_f32(params, desc, "in_black").clamp(0.0, 0.9);
            let iw = param_f32(params, desc, "in_white").clamp(ib + 0.05, 1.0);
            let mut buf = PixelBuffer::new(src.width, src.height);
            buf.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
                let (mut rgb, a) = to_straight_px(p);
                let (prim, other_max) = match scr {
                    1 => (rgb[2], rgb[0].max(rgb[1])),
                    2 => (rgb[0], rgb[1].max(rgb[2])),
                    _ => (rgb[1], rgb[0].max(rgb[2])),
                };
                let diff = (prim - other_max).max(0.0);
                let key_amt = ((diff - ib) / (iw - ib)).clamp(0.0, 1.0);
                let new_a = (a * (1.0 - key_amt)).clamp(0.0, 1.0);
                if scr == 0 && rgb[1] > other_max { rgb[1] = other_max; }
                else if scr == 1 && rgb[2] > other_max { rgb[2] = other_max; }
                *dst = to_premul_px(rgb, new_a);
            });
            buf
        }
        "fx.key.color_range" | "fx.key.screen" | "fx.key.inner_outer" => {
            let key_c = if id == "fx.key.screen" {
                param_color(params, desc, "screen_color")
            } else if id == "fx.key.inner_outer" {
                param_color(params, desc, "bg_hint")
            } else {
                param_color(params, desc, "key_color")
            };
            let fuzz = if id == "fx.key.screen" {
                1.0 / param_f32(params, desc, "gain").clamp(0.2, 3.0) * 0.45
            } else if id == "fx.key.inner_outer" {
                param_f32(params, desc, "cleanup").clamp(0.1, 0.9) * 0.6
            } else {
                param_f32(params, desc, "fuzziness").clamp(0.02, 1.5)
            };
            let soft = param_f32(params, desc, if id == "fx.key.screen" { "clip_white" } else { "softness" }).clamp(0.02, 0.9);
            let desp = if id == "fx.key.screen" { param_f32(params, desc, "despill") } else { 0.4 };
            let mut buf = PixelBuffer::new(src.width, src.height);
            buf.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
                let (mut rgb, a) = to_straight_px(p);
                let dist = ((rgb[0] - key_c[0]).powi(2) + (rgb[1] - key_c[1]).powi(2) + (rgb[2] - key_c[2]).powi(2)).sqrt();
                let matte = ((dist - fuzz * 0.5) / (fuzz * soft + 0.05)).clamp(0.0, 1.0);
                let new_a = (a * matte).clamp(0.0, 1.0);
                if desp > 1e-3 && key_c[1] > key_c[0].max(key_c[2]) {
                    let cap = (rgb[0] + rgb[2]) * 0.5;
                    if rgb[1] > cap { rgb[1] = rgb[1] * (1.0 - desp) + cap * desp; }
                }
                *dst = to_premul_px(rgb, new_a);
            });
            buf
        }
        "fx.key.difference_matte" => {
            let sec = ctx.secondary_layer.and_then(|f| f(0));
            let bg = sec.as_ref().unwrap_or(src);
            let tol = param_f32(params, desc, "tolerance").clamp(0.005, 1.0);
            let soft = param_f32(params, desc, "softness").clamp(0.01, 1.0);
            let mut buf = PixelBuffer::new(src.width, src.height);
            buf.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let p0 = src.data[y * w + x];
                    let p1 = bg.get_clamped(x as i32, y as i32);
                    let (rgb, a) = to_straight_px(p0);
                    let (b_rgb, _) = to_straight_px(p1);
                    let diff = ((rgb[0] - b_rgb[0]).powi(2) + (rgb[1] - b_rgb[1]).powi(2) + (rgb[2] - b_rgb[2]).powi(2)).sqrt();
                    let m = ((diff - tol) / soft).clamp(0.0, 1.0);
                    row[x] = to_premul_px(rgb, a * m);
                }
            });
            buf
        }
        "fx.key.extract" => {
            let ch = param_enum(params, desc, "channel");
            let bp = param_f32(params, desc, "black_pt");
            let wp = param_f32(params, desc, "white_pt").max(bp + 0.01);
            let soft = param_f32(params, desc, "softness").max(0.01);
            let inv = param_bool(params, desc, "invert");
            let mut buf = PixelBuffer::new(src.width, src.height);
            buf.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
                let (rgb, a) = to_straight_px(p);
                let val = match ch { 1 => rgb[0], 2 => rgb[1], 3 => rgb[2], _ => luma709(rgb) };
                let lo = ((val - (bp - soft)) / soft).clamp(0.0, 1.0);
                let hi = 1.0 - ((val - wp) / soft).clamp(0.0, 1.0);
                let mut m = (lo * hi).clamp(0.0, 1.0);
                if inv { m = 1.0 - m; }
                *dst = to_premul_px(rgb, a * m);
            });
            buf
        }
        "fx.key.cleaner" | "fx.matte.choker_2" | "fx.matte.refine_hard" | "fx.matte.refine_soft" => {
            let rad = param_f32(params, desc, if id == "fx.key.cleaner" { "radius" } else if id == "fx.matte.choker_2" { "softness_1" } else if id == "fx.matte.refine_hard" { "smooth" } else { "feather" }).clamp(0.5, 16.0);
            let choke = param_f32(params, desc, if id == "fx.key.cleaner" { "chatter" } else if id == "fx.matte.choker_2" { "choke_1" } else if id == "fx.matte.refine_hard" { "choke" } else { "decontaminate" }).clamp(-0.9, 0.9);
            let blurred = gaussian_blur(src, rad, rad, true);
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_iter_mut().zip(src.data.par_iter().zip(blurred.data.par_iter())).for_each(|(dst, (&p, &b))| {
                let (mut rgb, _) = to_straight_px(p);
                let shifted_a = (b[3] - choke * 0.45).clamp(0.0, 1.0);
                let final_a = (shifted_a * 2.0 - 0.5).clamp(0.0, 1.0);
                if final_a > 0.05 && b[3] > 0.05 && b[3] < 0.95 {
                    let (b_rgb, _) = to_straight_px(b);
                    rgb = [rgb[0] * 0.7 + b_rgb[0] * 0.3, rgb[1] * 0.7 + b_rgb[1] * 0.3, rgb[2] * 0.7 + b_rgb[2] * 0.3];
                }
                *dst = to_premul_px(rgb, final_a);
            });
            o
        }
        "fx.matte.object_cv" => {
            let fg_r = param_f32(params, desc, "fg_radius").clamp(0.05, 0.9);
            let sens = param_f32(params, desc, "sensitivity").clamp(0.05, 1.5);
            let feather = param_f32(params, desc, "feather");
            let cx = wf * 0.5; let cy = hf * 0.5;
            let rad_px = wf.min(hf) * 0.5 * fg_r;
            let mut fg_sum = [0.0f64; 3]; let mut fg_n = 0.0f64;
            let mut bg_sum = [0.0f64; 3]; let mut bg_n = 0.0f64;
            for y in (0..h).step_by(3) {
                for x in (0..w).step_by(3) {
                    let (rgb, a) = to_straight_px(src.data[y * w + x]);
                    if a < 0.05 { continue; }
                    let d = ((x as f32 - cx).powi(2) + (y as f32 - cy).powi(2)).sqrt();
                    if d < rad_px * 0.65 {
                        fg_sum[0] += rgb[0] as f64; fg_sum[1] += rgb[1] as f64; fg_sum[2] += rgb[2] as f64; fg_n += 1.0;
                    } else if d > rad_px * 1.15 {
                        bg_sum[0] += rgb[0] as f64; bg_sum[1] += rgb[1] as f64; bg_sum[2] += rgb[2] as f64; bg_n += 1.0;
                    }
                }
            }
            let fg_m = if fg_n > 0.0 { [ (fg_sum[0]/fg_n) as f32, (fg_sum[1]/fg_n) as f32, (fg_sum[2]/fg_n) as f32 ] } else { [0.5; 3] };
            let bg_m = if bg_n > 0.0 { [ (bg_sum[0]/bg_n) as f32, (bg_sum[1]/bg_n) as f32, (bg_sum[2]/bg_n) as f32 ] } else { [0.0; 3] };
            let mut raw = PixelBuffer::new(src.width, src.height);
            raw.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let (rgb, a) = to_straight_px(src.data[y * w + x]);
                    let d_fg = ((rgb[0]-fg_m[0]).powi(2)+(rgb[1]-fg_m[1]).powi(2)+(rgb[2]-fg_m[2]).powi(2)).sqrt();
                    let d_bg = ((rgb[0]-bg_m[0]).powi(2)+(rgb[1]-bg_m[1]).powi(2)+(rgb[2]-bg_m[2]).powi(2)).sqrt();
                    let spatial = 1.0 - (((x as f32 - cx).powi(2) + (y as f32 - cy).powi(2)).sqrt() / (wf.min(hf) * 0.65)).clamp(0.0, 1.0);
                    let score = (d_bg - d_fg) * sens * 3.0 + (spatial - 0.35);
                    let m = (0.5 + score * 2.5).clamp(0.0, 1.0);
                    row[x] = to_premul_px(rgb, a * m);
                }
            });
            if feather > 0.25 { gaussian_blur(&raw, feather * 0.3, feather * 0.3, true) } else { raw }
        }
        "fx.noise.curl" | "fx.noise.turbulent" => {
            let scale = param_f32(params, desc, "scale").max(4.0);
            let evo = param_f32(params, desc, "evolution") + ctx.time_sec as f32 * 0.4;
            let mix = param_f32(params, desc, if id == "fx.noise.curl" { "mix" } else { "blend" }).clamp(0.0, 1.0);
            let con = if id == "fx.noise.turbulent" { param_f32(params, desc, "contrast") } else { 1.35 };
            let tint = if id == "fx.noise.curl" { param_color(params, desc, "tint") } else { [1.0, 1.0, 1.0, 1.0] };
            let ftype = if id == "fx.noise.turbulent" { param_enum(params, desc, "type") } else { 0 };
            let seed = ((evo * 100.0).round() as u32).wrapping_add(17);
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let nx = x as f32 / scale + evo * 0.6;
                    let ny = y as f32 / scale - evo * 0.3;
                    let n = if id == "fx.noise.curl" {
                        let e = 0.08;
                        let n1 = fbm_2d(nx + e, ny, 4, seed) - fbm_2d(nx - e, ny, 4, seed);
                        let n2 = fbm_2d(nx, ny + e, 4, seed) - fbm_2d(nx, ny - e, 4, seed);
                        ((n1 * n1 + n2 * n2).sqrt() * 4.5).clamp(0.0, 1.0)
                    } else {
                        let v = fbm_2d(nx, ny, 5, seed);
                        match ftype {
                            1 => 1.0 - (v * 2.0 - 1.0).abs(),
                            2 => ((v - 0.5) * con + 0.5).clamp(0.0, 1.0),
                            _ => ((v - 0.5) * con + 0.5).clamp(0.0, 1.0),
                        }
                    };
                    let p = src.data[y * w + x];
                    row[x] = [
                        p[0] * (1.0 - mix) + n * tint[0] * mix,
                        p[1] * (1.0 - mix) + n * tint[1] * mix,
                        p[2] * (1.0 - mix) + n * tint[2] * mix,
                        p[3].max(mix * 0.2),
                    ];
                }
            });
            o
        }
        "fx.noise.dust_scratches" | "fx.noise.median" => {
            let rad = (param_f32(params, desc, "radius").round() as i32).clamp(1, 5);
            let thresh = if id == "fx.noise.dust_scratches" { param_f32(params, desc, "threshold") } else { 0.0 };
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let c = src.get_clamped(x as i32, y as i32);
                    let m = median_patch(src, x as i32, y as i32, rad);
                    let diff = (c[0] - m[0]).abs().max((c[1] - m[1]).abs()).max((c[2] - m[2]).abs());
                    row[x] = if diff >= thresh { m } else { c };
                }
            });
            o
        }
        "fx.noise.match_grain" | "fx.noise.basic" | "fx.noise.alpha" => {
            let amt = if id == "fx.noise.match_grain" {
                param_f32(params, desc, "intensity") * 0.14
            } else {
                param_f32(params, desc, "amount")
            };
            let color_n = if id == "fx.noise.basic" { param_bool(params, desc, "color") } else { true };
            let seed = ctx.frame_index.wrapping_mul(97) ^ 19;
            let sc = if id == "fx.noise.alpha" { param_f32(params, desc, "scale").max(1.0) } else { 1.0 };
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let (mut rgb, mut a) = to_straight_px(src.data[y * w + x]);
                    let gx = (x as f32 / sc).floor() as i32;
                    let gy = (y as f32 / sc).floor() as i32;
                    let r0 = hash3_f32(gx, gy, seed) - 0.5;
                    if id == "fx.noise.alpha" {
                        a = (a + r0 * amt).clamp(0.0, 1.0);
                    } else if color_n {
                        let r1 = hash3_f32(gx, gy, seed.wrapping_add(13)) - 0.5;
                        let r2 = hash3_f32(gx, gy, seed.wrapping_add(31)) - 0.5;
                        rgb = [(rgb[0] + r0 * amt).max(0.0), (rgb[1] + r1 * amt).max(0.0), (rgb[2] + r2 * amt).max(0.0)];
                    } else {
                        rgb = [(rgb[0] + r0 * amt).max(0.0), (rgb[1] + r0 * amt).max(0.0), (rgb[2] + r0 * amt).max(0.0)];
                    }
                    row[x] = to_premul_px(rgb, a);
                }
            });
            o
        }
        "fx.noise.hls" | "fx.noise.hls_auto" => {
            let hn = param_f32(params, desc, "hue");
            let ln = param_f32(params, desc, "lightness");
            let sn = param_f32(params, desc, "saturation");
            let seed = if id == "fx.noise.hls_auto" {
                let sp = param_f32(params, desc, "speed").max(1.0);
                ((ctx.time_sec * sp as f64).floor() as u32).wrapping_mul(37)
            } else {
                41
            };
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let (rgb, a) = to_straight_px(src.data[y * w + x]);
                    let [h0, s0, l0] = rgb_to_hsl(rgb);
                    let dh = (hash3_f32(x as i32, y as i32, seed) - 0.5) * hn;
                    let dl = (hash3_f32(x as i32, y as i32, seed + 5) - 0.5) * ln;
                    let ds = (hash3_f32(x as i32, y as i32, seed + 11) - 0.5) * sn;
                    let nr = hsl_to_rgb([(h0 + dh).fract(), (s0 + ds).clamp(0.0, 1.0), (l0 + dl).clamp(0.0, 1.0)]);
                    row[x] = to_premul_px(nr, a);
                }
            });
            o
        }
        _ => return None,
    };
    let _ = h;
    Some(out)
}

