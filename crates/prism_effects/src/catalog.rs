//! Declarative Effect & Preset Registry, Creative Keyword Search, and Real CPU Dispatcher.

use crate::blur::*;
use crate::color_fx::*;
use crate::distort::*;
use crate::extra::*;
use crate::glow::*;
use crate::keying::*;
use crate::particles::*;
use crate::pro_fx::*;
use crate::registry::*;
use crate::stylize::*;
use prism_color::PixelBuffer;
use std::collections::BTreeMap;

fn f_param(id: &str, label: &str, def: f64, min: f64, max: f64, step: f64, unit: &'static str, beg: bool, tip: &str) -> ParamSpec {
    ParamSpec {
        id: id.into(),
        label: label.into(),
        kind: ParamKind::Float { min, max, step, unit: unit.into() },
        default: ParamValue::Float(def),
        beginner_visible: beg,
        tooltip: tip.into(),
    }
}

fn b_param(id: &str, label: &str, def: bool, beg: bool, tip: &str) -> ParamSpec {
    ParamSpec {
        id: id.into(),
        label: label.into(),
        kind: ParamKind::Bool,
        default: ParamValue::Bool(def),
        beginner_visible: beg,
        tooltip: tip.into(),
    }
}

fn e_param(id: &str, label: &str, def: usize, opts: Vec<&'static str>, beg: bool, tip: &str) -> ParamSpec {
    ParamSpec {
        id: id.into(),
        label: label.into(),
        kind: ParamKind::Enum { options: opts.into_iter().map(Into::into).collect() },
        default: ParamValue::Enum(def),
        beginner_visible: beg,
        tooltip: tip.into(),
    }
}

fn v2_param(id: &str, label: &str, def: [f64; 2], beg: bool, tip: &str) -> ParamSpec {
    ParamSpec {
        id: id.into(),
        label: label.into(),
        kind: ParamKind::Vec2,
        default: ParamValue::Vec2(def),
        beginner_visible: beg,
        tooltip: tip.into(),
    }
}

fn c_param(id: &str, label: &str, def: [f64; 4], beg: bool, tip: &str) -> ParamSpec {
    ParamSpec {
        id: id.into(),
        label: label.into(),
        kind: ParamKind::Color,
        default: ParamValue::Color(def),
        beginner_visible: beg,
        tooltip: tip.into(),
    }
}

pub struct EffectCatalog {
    pub descriptors: Vec<EffectDescriptor>,
    pub presets: Vec<EffectPreset>,
}

impl EffectCatalog {
    pub fn builtin() -> Self {
        let mut descriptors = vec![
            // === GLOW & LIGHTING (H2) ===
            EffectDescriptor {
                id: "fx.glow.deep".into(),
                name: "Cinematic Deep Glow".into(),
                category: EffectCategory::GlowAndLighting,
                version: 1,
                description: "Multi-pass HDR pyramid glow with soft-knee thresholding, anti-firefly filtering, and physically-inspired falloff.".into(),
                when_to_use: "Use on bright titles, anime highlights, sci-fi energy, or dreamy footage for smooth, non-banding cinema glow.".into(),
                tags: vec!["glow", "deep glow", "bloom", "neon", "cinematic", "dreamy", "light", "anime", "highlight"].into_iter().map(String::from).collect(),
                gpu_supported: true,
                supports_32bit_hdr: true,
                supports_masks: true,
                params: vec![
                    f_param("intensity", "Glow Intensity", 1.25, 0.0, 10.0, 0.05, "", true, "Overall strength of the added glow."),
                    f_param("radius", "Radius", 48.0, 1.0, 256.0, 1.0, "px", true, "Maximum spread radius across pyramid octaves."),
                    c_param("tint", "Glow Color", [1.0, 1.0, 1.0, 1.0], true, "Color tint applied to the glowing highlights."),
                    f_param("tint_mix", "Colorize Amount", 0.0, 0.0, 1.0, 0.02, "", true, "Blend between original highlight color and custom tint."),
                    f_param("threshold", "Threshold", 0.45, 0.0, 2.0, 0.01, "", false, "Brightness cutoff above which pixels begin glowing."),
                    f_param("soft_knee", "Threshold Softness", 0.35, 0.0, 1.0, 0.02, "", false, "Smoothness of the threshold transition to prevent flicker."),
                    f_param("exposure", "Exposure", 1.35, 0.1, 8.0, 0.05, "EV", false, "HDR gain before pyramid scattering."),
                    f_param("spread", "Octave Falloff", 0.88, 0.2, 1.8, 0.02, "", false, "Controls tight core vs wide atmospheric halo balance."),
                    f_param("saturation", "Glow Saturation", 1.15, 0.0, 2.5, 0.05, "", false, "Color richness inside the glow halo."),
                    f_param("highlight_preserve", "Highlight Preservation", 0.35, 0.0, 2.0, 0.05, "", false, "Prevents chalky clipping in bright glow cores."),
                    e_param("composite_mode", "Blend Mode", 0, vec!["Add (Linear HDR)", "Screen", "Glow Only"], false, "How the glow combines with the source frame."),
                ],
            },
            EffectDescriptor {
                id: "fx.glow.bloom".into(),
                name: "Soft Bloom".into(),
                category: EffectCategory::GlowAndLighting,
                version: 1,
                description: "Soft optical highlight bloom with gentle pastel diffusion.".into(),
                when_to_use: "Great for dreamy portraits, sun-lit scenery, and soft music video highlights.".into(),
                tags: vec!["bloom", "dreamy", "soft", "pastel", "light"].into_iter().map(String::from).collect(),
                gpu_supported: true, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("intensity", "Intensity", 0.9, 0.0, 5.0, 0.05, "", true, "Bloom brightness."),
                    f_param("radius", "Spread", 64.0, 4.0, 256.0, 1.0, "px", true, "Atmospheric bloom size."),
                    f_param("threshold", "Threshold", 0.55, 0.0, 2.0, 0.01, "", false, "Luminance cutoff."),
                    c_param("tint", "Warmth Tint", [1.0, 0.92, 0.82, 1.0], true, "Subtle bloom color cast."),
                    f_param("tint_mix", "Tint Mix", 0.25, 0.0, 1.0, 0.02, "", false, "Strength of warmth tint."),
                ],
            },
            EffectDescriptor {
                id: "fx.glow.halation".into(),
                name: "Film Halation".into(),
                category: EffectCategory::GlowAndLighting,
                version: 1,
                description: "Emulates classic celluloid red-orange scatter around bright light sources.".into(),
                when_to_use: "Adds authentic 35mm film halation to high-contrast cinema shots.".into(),
                tags: vec!["halation", "film", "warm", "red", "cinematic"].into_iter().map(String::from).collect(),
                gpu_supported: true, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("strength", "Halation Strength", 0.85, 0.0, 4.0, 0.05, "", true, "Amount of red/amber halation."),
                    f_param("radius", "Bleed Radius", 28.0, 4.0, 128.0, 1.0, "px", true, "Scatter distance around highlights."),
                    f_param("threshold", "Threshold", 0.65, 0.1, 2.0, 0.01, "", false, "Highlight cutoff."),
                ],
            },
            EffectDescriptor {
                id: "fx.glow.light_rays".into(),
                name: "Volumetric Light Rays".into(),
                category: EffectCategory::GlowAndLighting,
                version: 1,
                description: "Radiates dramatic directional light shafts from bright highlights.".into(),
                when_to_use: "Ideal for title reveals, sunbeams through trees, and energetic edits.".into(),
                tags: vec!["light rays", "god rays", "shine", "beams", "volumetric"].into_iter().map(String::from).collect(),
                gpu_supported: true, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    v2_param("center", "Light Origin", [0.5, 0.3], true, "Normalized origin point of the rays."),
                    f_param("brightness", "Ray Brightness", 1.1, 0.0, 5.0, 0.05, "", true, "Intensity of the shafts."),
                    f_param("length", "Ray Length", 0.55, 0.05, 1.2, 0.02, "", true, "Reach of the light rays."),
                    f_param("threshold", "Threshold", 0.4, 0.0, 1.5, 0.02, "", false, "Source luminance threshold."),
                    c_param("tint", "Ray Color", [1.0, 0.94, 0.78, 1.0], true, "Color of the volumetric rays."),
                ],
            },
            EffectDescriptor {
                id: "fx.glow.light_sweep".into(),
                name: "Light Sweep".into(),
                category: EffectCategory::GlowAndLighting,
                version: 1,
                description: "Animatable specular light streak sweeping across text, logos, or footage.".into(),
                when_to_use: "Animate Center X from 0.0 to 1.0 for a polished logo/title shine.".into(),
                tags: vec!["light streak", "light sweep", "shine", "logo"].into_iter().map(String::from).collect(),
                gpu_supported: true, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    v2_param("center", "Sweep Center", [0.5, 0.5], true, "Sweep position across layer."),
                    f_param("angle", "Direction", -30.0, -180.0, 180.0, 1.0, "deg", true, "Angle of the light bar."),
                    f_param("width", "Width", 90.0, 5.0, 400.0, 2.0, "px", true, "Thickness of the light sweep."),
                    f_param("intensity", "Intensity", 1.2, 0.0, 5.0, 0.05, "", true, "Brightness of the sweep."),
                    c_param("color", "Sweep Color", [1.0, 0.98, 0.9, 1.0], true, "Color of the reflection."),
                ],
            },
            EffectDescriptor {
                id: "fx.glow.anamorphic".into(),
                name: "Anamorphic Streak".into(),
                category: EffectCategory::GlowAndLighting,
                version: 1,
                description: "Horizontal cinema anamorphic lens streak across specular highlights.".into(),
                when_to_use: "Creates wide sci-fi and action movie horizontal light flares.".into(),
                tags: vec!["anamorphic", "flare", "streak", "cinema", "blue"].into_iter().map(String::from).collect(),
                gpu_supported: true, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("intensity", "Streak Intensity", 1.3, 0.0, 6.0, 0.05, "", true, "Brightness of the horizontal streak."),
                    f_param("width", "Streak Width", 140.0, 8.0, 200.0, 2.0, "px", true, "Horizontal stretch."),
                    f_param("threshold", "Threshold", 0.5, 0.05, 2.0, 0.02, "", false, "Highlight cutoff."),
                    c_param("tint", "Streak Color", [0.25, 0.65, 1.0, 1.0], true, "Classic blue or warm flare tint."),
                ],
            },
            // === BLUR & SHARPEN (H1) ===
            EffectDescriptor {
                id: "fx.blur.gaussian".into(), name: "Gaussian Blur".into(), category: EffectCategory::BlurAndSharpen, version: 1,
                description: "Smooth separable Gaussian blur.".into(), when_to_use: "Soften backgrounds, depth separation, or transitions.".into(),
                tags: vec!["blur", "gaussian", "soften", "defocus"].into_iter().map(String::from).collect(),
                gpu_supported: true, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("radius_x", "Blur Radius X", 12.0, 0.0, 150.0, 0.5, "px", true, "Horizontal blur size."),
                    f_param("radius_y", "Blur Radius Y", 12.0, 0.0, 150.0, 0.5, "px", true, "Vertical blur size."),
                    b_param("repeat_edge", "Repeat Edge Pixels", true, false, "Prevents dark edges at frame borders."),
                ],
            },
            EffectDescriptor {
                id: "fx.blur.fast_box".into(), name: "Fast Box Blur".into(), category: EffectCategory::BlurAndSharpen, version: 1,
                description: "Multi-iteration box blur approximating Gaussian quickly.".into(), when_to_use: "Fast background blurs with adjustable pass quality.".into(),
                tags: vec!["box blur", "fast blur", "blur"].into_iter().map(String::from).collect(),
                gpu_supported: true, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("radius", "Blur Radius", 10.0, 0.0, 80.0, 1.0, "px", true, "Box filter half-width."),
                    f_param("iterations", "Iterations", 3.0, 1.0, 5.0, 1.0, "", false, "More iterations yield smoother falloff."),
                ],
            },
            EffectDescriptor {
                id: "fx.blur.directional".into(), name: "Directional Motion Blur".into(), category: EffectCategory::BlurAndSharpen, version: 1,
                description: "Linear directional smear simulating fast camera or anime motion.".into(), when_to_use: "Add speed streaks during whip pans, impacts, and anime edits.".into(),
                tags: vec!["motion blur", "directional", "anime", "speed", "whip"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("angle", "Direction", 0.0, -180.0, 180.0, 1.0, "deg", true, "Blur streak angle."),
                    f_param("length", "Blur Length", 24.0, 0.0, 200.0, 1.0, "px", true, "Streak distance."),
                ],
            },
            EffectDescriptor {
                id: "fx.blur.radial".into(), name: "Radial Spin Blur".into(), category: EffectCategory::BlurAndSharpen, version: 1,
                description: "Rotational blur spinning around a focal point.".into(), when_to_use: "Spinning wheels, energy vortexes, and dynamic transitions.".into(),
                tags: vec!["radial", "spin", "blur", "rotation"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    v2_param("center", "Center", [0.5, 0.5], true, "Spin pivot point."),
                    f_param("amount", "Amount", 18.0, 0.0, 100.0, 1.0, "", true, "Spin blur strength."),
                ],
            },
            EffectDescriptor {
                id: "fx.blur.zoom".into(), name: "Zoom Blur".into(), category: EffectCategory::BlurAndSharpen, version: 1,
                description: "High-energy radial zoom streaking toward or away from a focal point.".into(), when_to_use: "Impact frames, anime speed rushes, and zoom transitions.".into(),
                tags: vec!["zoom", "blur", "anime", "impact", "speed"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    v2_param("center", "Focal Point", [0.5, 0.5], true, "Zoom center."),
                    f_param("amount", "Zoom Amount", 25.0, 0.0, 100.0, 1.0, "", true, "Zoom streak strength."),
                ],
            },
            EffectDescriptor {
                id: "fx.blur.bilateral".into(), name: "Bilateral Surface Blur".into(), category: EffectCategory::BlurAndSharpen, version: 1,
                description: "Edge-preserving smoothing that softens skin/surfaces while keeping crisp outlines.".into(), when_to_use: "Beauty smoothing and clean noise reduction without blurring edges.".into(),
                tags: vec!["surface blur", "bilateral", "skin", "denoise"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("radius", "Radius", 4.0, 1.0, 8.0, 1.0, "px", true, "Spatial filter size."),
                    f_param("threshold", "Edge Threshold", 0.15, 0.01, 1.0, 0.01, "", true, "Color difference preserved at edges."),
                ],
            },
            EffectDescriptor {
                id: "fx.blur.channel".into(), name: "Channel Blur".into(), category: EffectCategory::BlurAndSharpen, version: 1,
                description: "Independently blur Red, Green, Blue, and Alpha channels.".into(), when_to_use: "Chromatic fringing, alpha edge feathering, or stylized halation.".into(),
                tags: vec!["channel blur", "rgb", "alpha"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("red", "Red Blurriness", 0.0, 0.0, 60.0, 0.5, "px", true, "Red radius."),
                    f_param("green", "Green Blurriness", 0.0, 0.0, 60.0, 0.5, "px", true, "Green radius."),
                    f_param("blue", "Blue Blurriness", 10.0, 0.0, 60.0, 0.5, "px", true, "Blue radius."),
                    f_param("alpha", "Alpha Blurriness", 0.0, 0.0, 60.0, 0.5, "px", false, "Alpha radius."),
                ],
            },
            EffectDescriptor {
                id: "fx.sharpen.unsharp".into(), name: "Unsharp Mask".into(), category: EffectCategory::BlurAndSharpen, version: 1,
                description: "Crisp detail enhancement using edge-contrast amplification.".into(), when_to_use: "Sharpen soft footage or recover crispness after scaling.".into(),
                tags: vec!["sharpen", "unsharp", "detail", "crisp"].into_iter().map(String::from).collect(),
                gpu_supported: true, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("amount", "Amount", 75.0, 0.0, 300.0, 5.0, "%", true, "Sharpening strength."),
                    f_param("radius", "Radius", 2.0, 0.5, 20.0, 0.25, "px", true, "Edge halo width."),
                    f_param("threshold", "Threshold", 0.02, 0.0, 0.5, 0.01, "", false, "Ignores fine noise below threshold."),
                ],
            },
            EffectDescriptor {
                id: "fx.sharpen.highpass".into(), name: "High Pass".into(), category: EffectCategory::BlurAndSharpen, version: 1,
                description: "Retains fine texture frequencies centered around mid-gray.".into(), when_to_use: "Combine with Overlay/Soft Light blend mode for pro detail boost.".into(),
                tags: vec!["high pass", "detail", "texture"].into_iter().map(String::from).collect(),
                gpu_supported: true, supports_32bit_hdr: true, supports_masks: true,
                params: vec![f_param("radius", "Radius", 4.0, 0.5, 40.0, 0.5, "px", true, "Feature cutoff size.")],
            },
            // === COLOR CORRECTION (H3) ===
            EffectDescriptor {
                id: "fx.color.brightness_contrast".into(), name: "Brightness & Contrast".into(), category: EffectCategory::ColorCorrection, version: 1,
                description: "Quick tonal brightness offset and S-slope contrast adjustment.".into(), when_to_use: "Fast beginner exposure & punch adjustment.".into(),
                tags: vec!["brightness", "contrast", "exposure", "color"].into_iter().map(String::from).collect(),
                gpu_supported: true, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("brightness", "Brightness", 0.0, -100.0, 100.0, 1.0, "", true, "Lift or lower overall brightness."),
                    f_param("contrast", "Contrast", 0.0, -100.0, 100.0, 1.0, "", true, "Increase or flatten midtone contrast."),
                ],
            },
            EffectDescriptor {
                id: "fx.color.exposure".into(), name: "Exposure / Gamma / Offset".into(), category: EffectCategory::ColorCorrection, version: 1,
                description: "Linear-light photographic stop exposure, black offset, and gamma correction.".into(), when_to_use: "Accurate camera stop matching and HDR brightness animation.".into(),
                tags: vec!["exposure", "gamma", "offset", "stops"].into_iter().map(String::from).collect(),
                gpu_supported: true, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("exposure", "Exposure", 0.0, -5.0, 5.0, 0.05, "EV", true, "Stops of linear brightness."),
                    f_param("offset", "Offset", 0.0, -0.5, 0.5, 0.005, "", false, "Black-level shift."),
                    f_param("gamma", "Gamma Correction", 1.0, 0.2, 3.0, 0.02, "", false, "Midtone curve."),
                ],
            },
            EffectDescriptor {
                id: "fx.color.levels".into(), name: "Levels".into(), category: EffectCategory::ColorCorrection, version: 1,
                description: "Remap input black/white points, midtone gamma, and output dynamic range.".into(), when_to_use: "Set true black/white points on washed-out log or screen footage.".into(),
                tags: vec!["levels", "black point", "white point", "contrast"].into_iter().map(String::from).collect(),
                gpu_supported: true, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("in_black", "Input Black", 0.0, 0.0, 0.9, 0.01, "", true, "Shadow clip point."),
                    f_param("in_white", "Input White", 1.0, 0.1, 1.0, 0.01, "", true, "Highlight clip point."),
                    f_param("gamma", "Gamma", 1.0, 0.2, 4.0, 0.02, "", true, "Midtone brightness."),
                    f_param("out_black", "Output Black", 0.0, 0.0, 0.9, 0.01, "", false, "Lifted matte floor."),
                    f_param("out_white", "Output White", 1.0, 0.1, 1.0, 0.01, "", false, "Highlight ceiling."),
                ],
            },
            EffectDescriptor {
                id: "fx.color.hue_saturation".into(), name: "Hue / Saturation".into(), category: EffectCategory::ColorCorrection, version: 1,
                description: "Shift color hues, boost or mute saturation, and adjust lightness.".into(), when_to_use: "Change object colors or create monochrome/pastel grades.".into(),
                tags: vec!["hue", "saturation", "colorize", "vibrant"].into_iter().map(String::from).collect(),
                gpu_supported: true, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("hue", "Master Hue", 0.0, -180.0, 180.0, 1.0, "deg", true, "Rotate color wheel."),
                    f_param("saturation", "Saturation", 0.0, -100.0, 100.0, 1.0, "", true, "Color intensity (-100 = B&W)."),
                    f_param("lightness", "Lightness", 0.0, -100.0, 100.0, 1.0, "", false, "Tonal lightness shift."),
                ],
            },
            EffectDescriptor {
                id: "fx.color.white_balance".into(), name: "White Balance (Temp & Tint)".into(), category: EffectCategory::ColorCorrection, version: 1,
                description: "Correct warm/cool color cast and green/magenta tint.".into(), when_to_use: "Fix mixed indoor lighting or create warm sunset / cool twilight looks.".into(),
                tags: vec!["white balance", "temperature", "tint", "warm sunset", "cool"].into_iter().map(String::from).collect(),
                gpu_supported: true, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("temperature", "Temperature", 0.0, -1.0, 1.0, 0.02, "", true, "Negative = cool blue, Positive = warm amber."),
                    f_param("tint", "Tint", 0.0, -1.0, 1.0, 0.02, "", true, "Negative = green, Positive = magenta."),
                ],
            },
            EffectDescriptor {
                id: "fx.color.vibrance".into(), name: "Vibrance".into(), category: EffectCategory::ColorCorrection, version: 1,
                description: "Smart saturation that boosts muted colors while protecting skin tones and already-saturated hues.".into(), when_to_use: "Safely make dull footage pop without oversaturating faces.".into(),
                tags: vec!["vibrance", "saturation", "color grade"].into_iter().map(String::from).collect(),
                gpu_supported: true, supports_32bit_hdr: true, supports_masks: true,
                params: vec![f_param("amount", "Vibrance", 25.0, -100.0, 100.0, 1.0, "", true, "Selective saturation boost.")],
            },
            EffectDescriptor {
                id: "fx.color.tint".into(), name: "Tint / Duotone".into(), category: EffectCategory::ColorCorrection, version: 1,
                description: "Map shadows and highlights to custom dark and light colors.".into(), when_to_use: "Create stylized two-tone looks, sepia, or split-tone grades.".into(),
                tags: vec!["tint", "duotone", "sepia", "colorize"].into_iter().map(String::from).collect(),
                gpu_supported: true, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    c_param("dark", "Map Black To", [0.02, 0.04, 0.12, 1.0], true, "Shadow target color."),
                    c_param("light", "Map White To", [1.0, 0.88, 0.65, 1.0], true, "Highlight target color."),
                    f_param("amount", "Amount to Tint", 1.0, 0.0, 1.0, 0.02, "", true, "Blend with original colors."),
                ],
            },
            EffectDescriptor {
                id: "fx.color.vignette".into(), name: "Cinematic Vignette".into(), category: EffectCategory::ColorCorrection, version: 1,
                description: "Smooth radial edge darkening to draw viewer attention to the center.".into(), when_to_use: "Add subtle theatrical framing to almost any shot.".into(),
                tags: vec!["vignette", "cinematic", "dark edges", "film look"].into_iter().map(String::from).collect(),
                gpu_supported: true, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("amount", "Darkening", 0.55, 0.0, 1.5, 0.02, "", true, "Edge darkening intensity."),
                    f_param("midpoint", "Midpoint", 0.55, 0.1, 1.2, 0.02, "", true, "Clear center radius."),
                    f_param("feather", "Feather", 0.55, 0.1, 1.2, 0.02, "", false, "Falloff softness."),
                ],
            },
            // === DISTORTION (H4) ===
            EffectDescriptor {
                id: "fx.distort.turbulent".into(), name: "Turbulent Displace".into(), category: EffectCategory::Distortion, version: 1,
                description: "Organic fractal noise displacement for heat haze, water, and hand-drawn boil.".into(), when_to_use: "Animate Evolution for liquid ripples or animated boiling outlines.".into(),
                tags: vec!["turbulent", "displace", "heat haze", "liquid", "wobble"].into_iter().map(String::from).collect(),
                gpu_supported: true, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("amount", "Amount", 28.0, 0.0, 200.0, 1.0, "px", true, "Displacement amplitude."),
                    f_param("size", "Size", 60.0, 6.0, 400.0, 2.0, "px", true, "Noise scale."),
                    f_param("evolution", "Evolution", 0.0, -3600.0, 3600.0, 5.0, "deg", true, "Animates noise pattern smoothly."),
                    f_param("complexity", "Complexity", 3.0, 1.0, 5.0, 1.0, "", false, "Fractal octaves."),
                ],
            },
            EffectDescriptor {
                id: "fx.distort.wave".into(), name: "Wave Warp".into(), category: EffectCategory::Distortion, version: 1,
                description: "Periodic sine wave deformation across the layer.".into(), when_to_use: "Waving flags, underwater shimmer, and kinetic text distortion.".into(),
                tags: vec!["wave", "warp", "flag", "water"].into_iter().map(String::from).collect(),
                gpu_supported: true, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("height", "Wave Height", 16.0, -150.0, 150.0, 1.0, "px", true, "Wave amplitude."),
                    f_param("width", "Wave Width", 120.0, 10.0, 600.0, 2.0, "px", true, "Wavelength."),
                    f_param("angle", "Direction", 0.0, -180.0, 180.0, 1.0, "deg", false, "Wave propagation angle."),
                    f_param("phase", "Phase", 0.0, -20.0, 20.0, 0.05, "", true, "Wave animation phase."),
                ],
            },
            EffectDescriptor {
                id: "fx.distort.ripple".into(), name: "Ripple".into(), category: EffectCategory::Distortion, version: 1,
                description: "Concentric water-drop ripples radiating from a center point.".into(), when_to_use: "Shockwaves, raindrop impacts, and energy pulses.".into(),
                tags: vec!["ripple", "shockwave", "water", "pulse"].into_iter().map(String::from).collect(),
                gpu_supported: true, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    v2_param("center", "Center", [0.5, 0.5], true, "Ripple origin."),
                    f_param("radius", "Radius", 320.0, 10.0, 1500.0, 5.0, "px", true, "Outer ripple reach."),
                    f_param("wavelength", "Wave Length", 40.0, 6.0, 200.0, 1.0, "px", false, "Ring spacing."),
                    f_param("amplitude", "Wave Height", 14.0, -80.0, 80.0, 1.0, "px", true, "Distortion intensity."),
                    f_param("phase", "Phase", 0.0, -20.0, 20.0, 0.05, "", true, "Ripple propagation."),
                ],
            },
            EffectDescriptor {
                id: "fx.distort.bulge".into(), name: "Bulge / Pinch".into(), category: EffectCategory::Distortion, version: 1,
                description: "Spherical magnification bulge or inward pinch distortion.".into(), when_to_use: "Cartoon eyes, lens pop, and punchy beat-sync effects.".into(),
                tags: vec!["bulge", "pinch", "magnify", "pop"].into_iter().map(String::from).collect(),
                gpu_supported: true, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    v2_param("center", "Center", [0.5, 0.5], true, "Effect center."),
                    f_param("radius", "Radius", 240.0, 10.0, 1200.0, 5.0, "px", true, "Affected area radius."),
                    f_param("strength", "Bulge / Pinch", 0.65, -2.0, 2.0, 0.02, "", true, "Positive bulges outward, negative pinches inward."),
                ],
            },
            EffectDescriptor {
                id: "fx.distort.twirl".into(), name: "Twirl".into(), category: EffectCategory::Distortion, version: 1,
                description: "Vortex spiral twist around a center point.".into(), when_to_use: "Swirling portals, transitions, and abstract backgrounds.".into(),
                tags: vec!["twirl", "swirl", "vortex", "spiral"].into_iter().map(String::from).collect(),
                gpu_supported: true, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    v2_param("center", "Center", [0.5, 0.5], true, "Vortex center."),
                    f_param("angle", "Angle", 120.0, -1080.0, 1080.0, 5.0, "deg", true, "Twist angle at center."),
                    f_param("radius", "Radius", 260.0, 10.0, 1200.0, 5.0, "px", true, "Vortex reach."),
                ],
            },
            EffectDescriptor {
                id: "fx.distort.lens".into(), name: "Optics / Lens Distortion".into(), category: EffectCategory::Distortion, version: 1,
                description: "Fisheye barrel or pincushion camera lens curvature.".into(), when_to_use: "Fix wide-angle GoPro distortion or add dramatic fisheye FOV.".into(),
                tags: vec!["lens", "optics", "fisheye", "barrel", "warp"].into_iter().map(String::from).collect(),
                gpu_supported: true, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("k1", "Curvature K1", -0.25, -1.0, 1.0, 0.02, "", true, "Primary barrel/pincushion term."),
                    f_param("k2", "Curvature K2", 0.0, -0.5, 0.5, 0.01, "", false, "Secondary radial term."),
                ],
            },
            EffectDescriptor {
                id: "fx.distort.chromatic".into(), name: "Chromatic Aberration".into(), category: EffectCategory::Distortion, version: 1,
                description: "Radial red/blue optical dispersion increasing toward frame edges.".into(), when_to_use: "Real lens imperfection for VFX integration, anime, and music videos.".into(),
                tags: vec!["chromatic aberration", "rgb", "lens", "anime", "glitch"].into_iter().map(String::from).collect(),
                gpu_supported: true, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("dispersion", "Dispersion", 12.0, -60.0, 60.0, 0.5, "px", true, "Edge channel separation."),
                    v2_param("center", "Optical Center", [0.5, 0.5], false, "Zero-dispersion center."),
                ],
            },
            EffectDescriptor {
                id: "fx.distort.rgb_split".into(), name: "RGB Split".into(), category: EffectCategory::Distortion, version: 1,
                description: "Directional offset separation of Red, Green, and Blue color planes.".into(), when_to_use: "Punchy beat-drop hits, glitch typography, and retro effects.".into(),
                tags: vec!["rgb split", "glitch", "offset", "chromatic"].into_iter().map(String::from).collect(),
                gpu_supported: true, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("offset_x", "Split X", 8.0, -80.0, 80.0, 0.5, "px", true, "Horizontal channel offset."),
                    f_param("offset_y", "Split Y", 0.0, -80.0, 80.0, 0.5, "px", true, "Vertical channel offset."),
                ],
            },
            EffectDescriptor {
                id: "fx.distort.glitch".into(), name: "Digital Glitch".into(), category: EffectCategory::Distortion, version: 1,
                description: "Horizontal scanline tearing combined with RGB channel separation.".into(), when_to_use: "Cyberpunk titles, gaming edits, and transition impacts.".into(),
                tags: vec!["glitch", "cyberpunk", "tear", "digital"].into_iter().map(String::from).collect(),
                gpu_supported: true, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("amount", "Tear Amount", 0.65, 0.0, 3.0, 0.05, "", true, "Block displacement strength."),
                    f_param("rgb_split", "RGB Split", 8.0, 0.0, 40.0, 0.5, "px", true, "Color fringe distance."),
                    f_param("seed", "Glitch Seed", 1.0, 0.0, 1000.0, 0.5, "", true, "Animate for rapid glitch jitter."),
                ],
            },
            EffectDescriptor {
                id: "fx.distort.mirror".into(), name: "Mirror & Tile Offset".into(), category: EffectCategory::Distortion, version: 1,
                description: "Wrap-around X/Y offset and optional horizontal kaleidoscope mirror.".into(), when_to_use: "Scrolling backgrounds and symmetrical reflections.".into(),
                tags: vec!["mirror", "offset", "tile", "repeat"].into_iter().map(String::from).collect(),
                gpu_supported: true, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("offset_x", "Shift X", 0.0, -2000.0, 2000.0, 5.0, "px", true, "Horizontal wrap shift."),
                    f_param("offset_y", "Shift Y", 0.0, -2000.0, 2000.0, 5.0, "px", true, "Vertical wrap shift."),
                    b_param("mirror_h", "Mirror Horizontal", true, true, "Reflect across center vertical axis."),
                ],
            },
            // === CHANNEL (H5) ===
            EffectDescriptor {
                id: "fx.channel.invert".into(), name: "Invert".into(), category: EffectCategory::Channel, version: 1,
                description: "Inverts color channels (or alpha) for negative or flash frames.".into(), when_to_use: "Impact negative frames or mask inversion.".into(),
                tags: vec!["invert", "negative", "channel"].into_iter().map(String::from).collect(),
                gpu_supported: true, supports_32bit_hdr: true, supports_masks: true,
                params: vec![b_param("include_alpha", "Invert Alpha", false, false, "Also invert alpha transparency.")],
            },
            // === KEYING & MATTE (H6) ===
            EffectDescriptor {
                id: "fx.key.chroma".into(), name: "Chroma / Green Screen Key".into(), category: EffectCategory::KeyingAndMatte, version: 1,
                description: "Conventional YCbCr chroma keyer with smooth edge tolerance and spill suppression.".into(), when_to_use: "Remove green screen or blue screen studio backgrounds cleanly.".into(),
                tags: vec!["green screen", "chroma key", "blue screen", "keying", "transparent"].into_iter().map(String::from).collect(),
                gpu_supported: true, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    c_param("key_color", "Screen Color", [0.02, 0.72, 0.05, 1.0], true, "Backdrop color to key out."),
                    f_param("tolerance", "Tolerance", 0.16, 0.01, 0.8, 0.01, "", true, "Color range keyed out."),
                    f_param("softness", "Edge Softness", 0.09, 0.005, 0.5, 0.005, "", true, "Smoothness of edge transition."),
                    f_param("spill_suppress", "Spill Suppression", 0.7, 0.0, 1.0, 0.05, "", true, "Neutralizes green/blue color bounce on edges."),
                ],
            },
            EffectDescriptor {
                id: "fx.key.luma".into(), name: "Luma Key".into(), category: EffectCategory::KeyingAndMatte, version: 1,
                description: "Key out dark or bright regions based on pixel luminance.".into(), when_to_use: "Remove black backgrounds from smoke/particles or extract bright skies.".into(),
                tags: vec!["luma key", "keying", "remove black", "matte"].into_iter().map(String::from).collect(),
                gpu_supported: true, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("threshold", "Threshold", 0.15, 0.0, 1.0, 0.01, "", true, "Luminance cutoff."),
                    f_param("tolerance", "Softness", 0.1, 0.01, 0.5, 0.01, "", true, "Ramp width."),
                    b_param("invert", "Key Out Brights", false, true, "Key bright areas instead of darks."),
                ],
            },
            EffectDescriptor {
                id: "fx.matte.choker".into(), name: "Simple Matte Choker".into(), category: EffectCategory::KeyingAndMatte, version: 1,
                description: "Shrinks or expands layer alpha boundaries to eliminate fringe halos.".into(), when_to_use: "Clean up rough green screen borders after keying.".into(),
                tags: vec!["choker", "matte", "shrink", "expand", "cleanup"].into_iter().map(String::from).collect(),
                gpu_supported: true, supports_32bit_hdr: true, supports_masks: true,
                params: vec![f_param("choke", "Choke (Erode / Dilate)", 2.0, -16.0, 16.0, 1.0, "px", true, "Positive shrinks matte, negative expands.")],
            },
            // === NOISE & GRAIN (H7) ===
            EffectDescriptor {
                id: "fx.noise.film_grain".into(), name: "Film Grain".into(), category: EffectCategory::NoiseAndGrain, version: 1,
                description: "Midtone-weighted organic analog film grain.".into(), when_to_use: "Bind CGI/motion graphics to live footage and prevent 8-bit gradient banding.".into(),
                tags: vec!["film grain", "noise", "analog", "cinematic", "texture"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("intensity", "Grain Intensity", 0.45, 0.0, 3.0, 0.05, "", true, "Strength of grain."),
                    f_param("size", "Grain Size", 1.5, 1.0, 8.0, 0.25, "px", true, "Physical grain clump size."),
                    b_param("mono", "Monochromatic", true, false, "Grayscale grain vs RGB dye grain."),
                ],
            },
            EffectDescriptor {
                id: "fx.noise.fractal".into(), name: "Fractal Noise".into(), category: EffectCategory::NoiseAndGrain, version: 1,
                description: "Procedural multi-octave clouds, smoke textures, and displacement maps.".into(), when_to_use: "Create animated fog, backgrounds, plasma, and displacement sources.".into(),
                tags: vec!["fractal noise", "clouds", "fog", "smoke", "procedural"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("scale", "Scale", 80.0, 4.0, 600.0, 2.0, "px", true, "Feature size."),
                    f_param("complexity", "Complexity", 4.0, 1.0, 6.0, 1.0, "", false, "Octave detail."),
                    f_param("contrast", "Contrast", 1.2, 0.1, 4.0, 0.05, "", true, "Noise contrast."),
                    f_param("brightness", "Brightness", 0.0, -1.0, 1.0, 0.02, "", true, "Brightness offset."),
                    f_param("evolution", "Evolution", 0.0, -3600.0, 3600.0, 5.0, "deg", true, "Animate noise pattern."),
                ],
            },
            // === STYLIZE (H8) ===
            EffectDescriptor {
                id: "fx.stylize.posterize".into(), name: "Posterize".into(), category: EffectCategory::Stylize, version: 1,
                description: "Reduces tonal levels per channel for graphic pop-art styling.".into(), when_to_use: "Cel-shaded and stylized comic looks.".into(),
                tags: vec!["posterize", "cartoon", "graphic", "stylized"].into_iter().map(String::from).collect(),
                gpu_supported: true, supports_32bit_hdr: false, supports_masks: true,
                params: vec![f_param("levels", "Levels", 6.0, 2.0, 32.0, 1.0, "", true, "Steps per color channel.")],
            },
            EffectDescriptor {
                id: "fx.stylize.threshold".into(), name: "Threshold".into(), category: EffectCategory::Stylize, version: 1,
                description: "Converts frame into high-contrast black and white silhouette.".into(), when_to_use: "Graphic ink stamps and luminance matte masks.".into(),
                tags: vec!["threshold", "black and white", "stencil"].into_iter().map(String::from).collect(),
                gpu_supported: true, supports_32bit_hdr: false, supports_masks: true,
                params: vec![f_param("level", "Level", 0.5, 0.0, 1.0, 0.01, "", true, "Cutoff brightness.")],
            },
            EffectDescriptor {
                id: "fx.stylize.find_edges".into(), name: "Find Edges".into(), category: EffectCategory::Stylize, version: 1,
                description: "Sobel gradient edge detector creating sketch or glowing line art.".into(), when_to_use: "Pair with Cinematic Deep Glow for neon outline effects.".into(),
                tags: vec!["find edges", "outline", "sketch", "neon edges"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    b_param("invert", "Invert", false, true, "Dark lines on white vs glowing lines on black."),
                    f_param("mix", "Blend With Original", 1.0, 0.0, 1.0, 0.05, "", true, "Edge mix amount."),
                ],
            },
            EffectDescriptor {
                id: "fx.stylize.emboss".into(), name: "Emboss".into(), category: EffectCategory::Stylize, version: 1,
                description: "Directional 3D relief stamping along image edges.".into(), when_to_use: "Metallic stamp and carved stone looks.".into(),
                tags: vec!["emboss", "relief", "3d stamp"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("angle", "Direction", 135.0, -180.0, 180.0, 5.0, "deg", true, "Light angle."),
                    f_param("relief", "Relief", 2.0, 0.5, 10.0, 0.25, "px", true, "Edge depth."),
                    f_param("contrast", "Contrast", 2.0, 0.2, 8.0, 0.1, "", false, "Relief contrast."),
                ],
            },
            EffectDescriptor {
                id: "fx.stylize.pixelate".into(), name: "Pixelate / Mosaic".into(), category: EffectCategory::Stylize, version: 1,
                description: "Quantizes image into crisp rectangular pixel blocks.".into(), when_to_use: "8-bit retro style, transitions, and censorship blurs.".into(),
                tags: vec!["pixelate", "mosaic", "8-bit", "retro"].into_iter().map(String::from).collect(),
                gpu_supported: true, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("block_w", "Horizontal Blocks", 12.0, 1.0, 128.0, 1.0, "px", true, "Block width."),
                    f_param("block_h", "Vertical Blocks", 12.0, 1.0, 128.0, 1.0, "px", true, "Block height."),
                ],
            },
            EffectDescriptor {
                id: "fx.stylize.halftone".into(), name: "Halftone Screen".into(), category: EffectCategory::Stylize, version: 1,
                description: "Comic-book halftone dot pattern scaled by pixel brightness.".into(), when_to_use: "Spider-verse / comic print aesthetic.".into(),
                tags: vec!["halftone", "comic", "dots", "print"].into_iter().map(String::from).collect(),
                gpu_supported: true, supports_32bit_hdr: false, supports_masks: true,
                params: vec![f_param("dot_size", "Dot Grid Size", 8.0, 3.0, 48.0, 1.0, "px", true, "Cell size.")],
            },
            EffectDescriptor {
                id: "fx.stylize.vhs".into(), name: "VHS / CRT Retro".into(), category: EffectCategory::Stylize, version: 1,
                description: "Analog scanlines, horizontal tracking jitter, and chroma bleed.".into(), when_to_use: "90s tape look, analog horror, and lo-fi music edits.".into(),
                tags: vec!["vhs", "crt", "scanlines", "retro", "analog"].into_iter().map(String::from).collect(),
                gpu_supported: true, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("scanlines", "Scanline Strength", 0.35, 0.0, 0.9, 0.05, "", true, "Darkness of CRT scanlines."),
                    f_param("bleed", "Chroma Bleed", 4.0, 0.0, 24.0, 0.5, "px", true, "Analog color offset."),
                    f_param("seed", "Tape Noise Seed", 1.0, 0.0, 1000.0, 0.5, "", false, "Animate for tape tracking flicker."),
                ],
            },
            // === PERSPECTIVE / LAYER STYLES (H9 / H15) ===
            EffectDescriptor {
                id: "fx.style.drop_shadow".into(), name: "Drop Shadow".into(), category: EffectCategory::LayerStyles, version: 1,
                description: "Soft directional drop shadow composited behind transparent layers or text.".into(), when_to_use: "Separate titles and cutouts cleanly from busy backgrounds.".into(),
                tags: vec!["drop shadow", "shadow", "text shadow", "depth"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: false,
                params: vec![
                    c_param("color", "Shadow Color", [0.0, 0.0, 0.0, 1.0], true, "Shadow tint."),
                    f_param("opacity", "Opacity", 0.65, 0.0, 1.0, 0.05, "", true, "Shadow opacity."),
                    f_param("angle", "Direction", 45.0, -180.0, 180.0, 5.0, "deg", true, "Cast direction."),
                    f_param("distance", "Distance", 16.0, 0.0, 200.0, 1.0, "px", true, "Offset distance."),
                    f_param("softness", "Softness", 18.0, 0.0, 150.0, 1.0, "px", true, "Blur radius."),
                ],
            },
            // === PARTICLES & SIMULATION (H10) ===
            EffectDescriptor {
                id: "fx.sim.particles".into(), name: "Particle System".into(), category: EffectCategory::ParticlesAndSim, version: 1,
                description: "Deterministic seeded particle engine supporting bursts, rain, snow, sparkles, fire, and smoke.".into(), when_to_use: "Add magical sparks, atmospheric snow/rain, or glowing embers.".into(),
                tags: vec!["particles", "sparkles", "rain", "snow", "fire", "magic", "fantasy", "dust"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    e_param("kind", "Simulation Type", 0, vec!["Burst / Fountain", "Rain", "Snow", "Magical Sparkles", "Rising Fire", "Smoke"], true, "Particle emitter motion profile."),
                    v2_param("emitter", "Emitter Position", [0.5, 0.5], true, "Normalized emitter center."),
                    f_param("birth_rate", "Birth Rate", 90.0, 1.0, 400.0, 5.0, "/s", true, "Particles spawned per second."),
                    f_param("lifetime", "Lifetime", 2.0, 0.2, 8.0, 0.1, "s", false, "Particle lifespan."),
                    f_param("velocity", "Velocity", 180.0, 0.0, 800.0, 10.0, "px/s", true, "Initial speed."),
                    f_param("gravity", "Gravity", 140.0, -500.0, 800.0, 10.0, "", false, "Downward acceleration."),
                    f_param("turbulence", "Turbulence", 45.0, 0.0, 300.0, 5.0, "", false, "Organic drift."),
                    f_param("size", "Particle Size", 10.0, 2.0, 64.0, 1.0, "px", true, "Base particle radius."),
                    c_param("color_birth", "Birth Color", [1.0, 0.85, 0.4, 1.0], true, "Initial color."),
                    c_param("color_death", "Death Color", [0.9, 0.2, 0.05, 0.0], false, "Fade-out color."),
                    b_param("additive", "Additive Glow Blend", true, true, "Blend particles additively for luminous energy."),
                    f_param("seed", "Random Seed", 42.0, 1.0, 9999.0, 1.0, "", false, "Deterministic simulation seed."),
                ],
            },
            // === GENERATE (H12) ===
            EffectDescriptor {
                id: "fx.gen.gradient_ramp".into(), name: "Gradient Ramp".into(), category: EffectCategory::Generate, version: 1,
                description: "Linear or radial smooth two-color gradient generator.".into(), when_to_use: "Backgrounds, vignettes, and color overlays.".into(),
                tags: vec!["gradient", "ramp", "background", "generate"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    v2_param("start", "Start Point", [0.5, 0.0], true, "Gradient start."),
                    v2_param("end", "End Point", [0.5, 1.0], true, "Gradient end."),
                    c_param("color_a", "Start Color", [0.06, 0.09, 0.22, 1.0], true, "Color at start point."),
                    c_param("color_b", "End Color", [0.02, 0.02, 0.05, 1.0], true, "Color at end point."),
                    b_param("radial", "Radial Shape", false, true, "Linear vs circular radial gradient."),
                ],
            },
            EffectDescriptor {
                id: "fx.gen.four_color".into(), name: "4-Color Gradient".into(), category: EffectCategory::Generate, version: 1,
                description: "Bilinear blend of four corner colors for rich abstract backdrops.".into(), when_to_use: "Modern motion-graphics backgrounds.".into(),
                tags: vec!["4-color", "gradient", "mesh", "background"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    c_param("tl", "Top Left", [0.1, 0.25, 0.85, 1.0], true, "Top-left color."),
                    c_param("tr", "Top Right", [0.65, 0.15, 0.8, 1.0], true, "Top-right color."),
                    c_param("bl", "Bottom Left", [0.02, 0.55, 0.65, 1.0], true, "Bottom-left color."),
                    c_param("br", "Bottom Right", [0.95, 0.35, 0.25, 1.0], true, "Bottom-right color."),
                ],
            },
            EffectDescriptor {
                id: "fx.gen.grid_checker".into(), name: "Grid & Checkerboard".into(), category: EffectCategory::Generate, version: 1,
                description: "Generates crisp procedural grids or checkerboard patterns.".into(), when_to_use: "HUD tech grids, perspective floors, and matte previews.".into(),
                tags: vec!["grid", "checkerboard", "hud", "pattern"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("cell_px", "Cell Size", 48.0, 4.0, 256.0, 2.0, "px", true, "Grid cell spacing."),
                    f_param("line_width", "Line Width", 2.0, 1.0, 32.0, 0.5, "px", true, "Grid line thickness."),
                    c_param("color_a", "Primary Color", [0.25, 0.75, 1.0, 1.0], true, "Line / checker A color."),
                    c_param("color_b", "Secondary Color", [0.02, 0.03, 0.06, 1.0], true, "Background / checker B color."),
                    b_param("is_grid", "Grid Mode", true, true, "True = wireframe grid, False = checkerboard."),
                ],
            },
            // === EXTENDED LIGHTING, BLUR, COLOR, DISTORTION, STYLIZE, LAYER STYLES, TIME, PERSPECTIVE ===
            EffectDescriptor {
                id: "fx.glow.lens_flare".into(), name: "Optical Lens Flare".into(), category: EffectCategory::GlowAndLighting, version: 1,
                description: "Sunburst core, horizontal anamorphic streak, and chromatic iris ghosts.".into(), when_to_use: "Sci-fi intros, bright sunlight leaks, and music videos.".into(),
                tags: vec!["lens flare", "flare", "anamorphic", "sunburst", "light"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    v2_param("center", "Light Position", [0.3, 0.3], true, "Normalized source light center."),
                    f_param("brightness", "Brightness", 1.1, 0.0, 4.0, 0.05, "", true, "Overall flare intensity."),
                    f_param("streak", "Anamorphic Streak", 0.7, 0.05, 2.0, 0.05, "", true, "Horizontal streak width."),
                    c_param("tint", "Flare Tint", [1.0, 0.85, 0.65, 1.0], true, "Core flare color."),
                    f_param("ghosts", "Iris Ghosts", 0.6, 0.0, 2.0, 0.05, "", false, "Chromatic aperture ghosts."),
                ],
            },
            EffectDescriptor {
                id: "fx.glow.light_leak".into(), name: "Optical Light Leak".into(), category: EffectCategory::GlowAndLighting, version: 1,
                description: "Organic film-gate edge light leak with smooth warm blooms.".into(), when_to_use: "Wedding films, vintage travel edits, and dreamy cuts.".into(),
                tags: vec!["light leak", "warm", "vintage", "film", "burn"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("intensity", "Intensity", 0.85, 0.0, 3.0, 0.05, "", true, "Leak brightness."),
                    f_param("warmth", "Warmth", 0.75, 0.0, 1.0, 0.05, "", true, "Warm amber vs rose accent."),
                    f_param("spread", "Edge Spread", 0.65, 0.1, 1.5, 0.05, "", true, "Reach across the frame."),
                    f_param("seed", "Seed", 1.0, 0.0, 100.0, 1.0, "", false, "Pattern variation seed."),
                ],
            },
            EffectDescriptor {
                id: "fx.glow.edge_glow".into(), name: "Neon Edge Glow".into(), category: EffectCategory::GlowAndLighting, version: 1,
                description: "Detects high-contrast edges and wraps them in luminous neon glow.".into(), when_to_use: "Anime outline glow, HUD highlights, and futuristic outlines.".into(),
                tags: vec!["edge glow", "neon", "outline", "anime", "cyberpunk"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("sensitivity", "Edge Sensitivity", 1.2, 0.1, 5.0, 0.1, "", true, "Slope sensitivity."),
                    f_param("radius", "Glow Radius", 10.0, 1.0, 64.0, 1.0, "px", true, "Blur spread."),
                    f_param("intensity", "Intensity", 1.5, 0.0, 5.0, 0.1, "", true, "Glow brightness."),
                    c_param("color", "Glow Color", [0.2, 0.85, 1.0, 1.0], true, "Edge glow tint."),
                ],
            },
            EffectDescriptor {
                id: "fx.glow.pro_diffusion".into(), name: "Pro Mist Diffusion".into(), category: EffectCategory::GlowAndLighting, version: 1,
                description: "Optical Black Pro-Mist highlight bloom while preserving black levels.".into(), when_to_use: "Cinema portraits and softening harsh digital highlights.".into(),
                tags: vec!["pro mist", "diffusion", "soft", "cinematic", "bloom"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("mist", "Mist Strength", 0.45, 0.0, 1.0, 0.02, "", true, "Highlight scatter amount."),
                    f_param("radius", "Radius", 24.0, 2.0, 96.0, 1.0, "px", true, "Diffusion radius."),
                    f_param("contrast_preserve", "Contrast Preserve", 0.7, 0.0, 1.0, 0.05, "", false, "Protect shadow contrast."),
                ],
            },
            EffectDescriptor {
                id: "fx.glow.light_wrap".into(), name: "Edge Light Wrap".into(), category: EffectCategory::GlowAndLighting, version: 1,
                description: "Wraps soft ambient light around keyed foreground edges.".into(), when_to_use: "Integrates greenscreen subjects naturally into bright plates.".into(),
                tags: vec!["light wrap", "compositing", "keying", "spill"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("width", "Wrap Width", 14.0, 1.0, 64.0, 1.0, "px", true, "Inward wrap width."),
                    f_param("intensity", "Intensity", 0.85, 0.0, 2.0, 0.05, "", true, "Wrap luminance."),
                    c_param("tint", "Wrap Color", [0.85, 0.92, 1.0, 1.0], true, "Ambient wrap color."),
                ],
            },
            EffectDescriptor {
                id: "fx.blur.lens_bokeh".into(), name: "Camera Lens Bokeh Blur".into(), category: EffectCategory::BlurAndSharpen, version: 1,
                description: "Shallow depth-of-field polygonal iris bokeh with specular blooming.".into(), when_to_use: "Cinematic background separation and highlight orbs.".into(),
                tags: vec!["bokeh", "lens blur", "depth of field", "cinematic"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("radius", "Iris Radius", 10.0, 0.0, 40.0, 0.5, "px", true, "Blur disk size."),
                    f_param("blades", "Iris Blades", 6.0, 3.0, 12.0, 1.0, "", false, "Polygon blade count."),
                    f_param("specular_boost", "Specular Bloom", 0.65, 0.0, 3.0, 0.05, "", true, "Boost bright highlights."),
                ],
            },
            EffectDescriptor {
                id: "fx.blur.compound".into(), name: "Compound Variable Blur".into(), category: EffectCategory::BlurAndSharpen, version: 1,
                description: "Varies blur radius dynamically by luminance map.".into(), when_to_use: "Atmospheric depth gradients and heat-shimmer softness.".into(),
                tags: vec!["compound blur", "variable blur", "depth"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("max_radius", "Max Radius", 16.0, 0.0, 64.0, 1.0, "px", true, "Maximum blur radius."),
                    b_param("invert", "Invert Map", false, true, "Swap bright vs dark blur."),
                ],
            },
            EffectDescriptor {
                id: "fx.blur.radial_softness".into(), name: "Optical Tilt-Shift Softness".into(), category: EffectCategory::BlurAndSharpen, version: 1,
                description: "Keeps center crisp while progressively softening frame edges.".into(), when_to_use: "Miniature focus effects and soft portrait framing.".into(),
                tags: vec!["tilt shift", "lens blur", "vignette blur", "soft"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("clear_radius", "Focus Center Radius", 0.55, 0.05, 1.2, 0.02, "", true, "Sharp center size."),
                    f_param("blur_px", "Edge Blur", 12.0, 0.0, 48.0, 0.5, "px", true, "Outer blur amount."),
                ],
            },
            EffectDescriptor {
                id: "fx.sharpen.basic".into(), name: "Crisp Sharpen".into(), category: EffectCategory::BlurAndSharpen, version: 1,
                description: "Fast 3x3 high-frequency edge sharpen.".into(), when_to_use: "Quick clarity boost for soft web or drone footage.".into(),
                tags: vec!["sharpen", "crisp", "clarity"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![f_param("amount", "Amount", 0.8, 0.0, 4.0, 0.05, "", true, "Sharpen intensity.")],
            },
            EffectDescriptor {
                id: "fx.sharpen.detail".into(), name: "Clarity & Local Detail".into(), category: EffectCategory::BlurAndSharpen, version: 1,
                description: "Midtone micro-contrast enhancement without harsh ringing halos.".into(), when_to_use: "Texture pop on clothing, landscapes, and titles.".into(),
                tags: vec!["clarity", "detail", "microcontrast", "sharpen"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("clarity", "Clarity", 0.75, -1.0, 2.0, 0.05, "", true, "Local contrast boost."),
                    f_param("radius", "Detail Radius", 12.0, 2.0, 48.0, 1.0, "px", false, "Structure scale."),
                ],
            },
            EffectDescriptor {
                id: "fx.color.balance_smh".into(), name: "Color Balance (SMH)".into(), category: EffectCategory::ColorCorrection, version: 1,
                description: "Independent RGB tint balance for Shadows, Midtones, and Highlights.".into(), when_to_use: "Classic teal-and-orange film color splits.".into(),
                tags: vec!["color balance", "shadows", "midtones", "highlights", "teal", "orange"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("sh_r", "Shadow R/Cyan", -0.15, -1.0, 1.0, 0.02, "", true, "Shadow red/cyan shift."),
                    f_param("sh_b", "Shadow B/Yellow", 0.18, -1.0, 1.0, 0.02, "", true, "Shadow blue/yellow shift."),
                    f_param("mid_r", "Mid R/Cyan", 0.0, -1.0, 1.0, 0.02, "", true, "Midtone red/cyan."),
                    f_param("hi_r", "High R/Cyan", 0.18, -1.0, 1.0, 0.02, "", true, "Highlight red/cyan."),
                    f_param("hi_b", "High B/Yellow", -0.15, -1.0, 1.0, 0.02, "", true, "Highlight blue/yellow."),
                ],
            },
            EffectDescriptor {
                id: "fx.color.channel_mixer".into(), name: "RGB Channel Mixer".into(), category: EffectCategory::ColorCorrection, version: 1,
                description: "3x3 linear matrix remixing Red, Green, and Blue output channels.".into(), when_to_use: "Infrared swaps, crosstalk emulation, and monochrome conversion.".into(),
                tags: vec!["channel mixer", "matrix", "rgb"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("rr", "Red <- Red", 1.0, -2.0, 2.0, 0.02, "", true, "R->R weight."),
                    f_param("rg", "Red <- Green", 0.0, -2.0, 2.0, 0.02, "", false, "G->R weight."),
                    f_param("gg", "Green <- Green", 1.0, -2.0, 2.0, 0.02, "", true, "G->G weight."),
                    f_param("bb", "Blue <- Blue", 1.0, -2.0, 2.0, 0.02, "", true, "B->B weight."),
                ],
            },
            EffectDescriptor {
                id: "fx.color.tritone".into(), name: "Tritone Color Map".into(), category: EffectCategory::ColorCorrection, version: 1,
                description: "Maps shadows, midtones, and highlights to three custom gradient colors.".into(), when_to_use: "Duotone posters, sepia prints, and stylized music videos.".into(),
                tags: vec!["tritone", "duotone", "color map", "stylize"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    c_param("shadow", "Shadow Color", [0.05, 0.08, 0.22, 1.0], true, "Dark tone."),
                    c_param("mid", "Midtone Color", [0.65, 0.28, 0.18, 1.0], true, "Midtone."),
                    c_param("highlight", "Highlight Color", [1.0, 0.94, 0.78, 1.0], true, "Bright tone."),
                    f_param("blend", "Mix", 0.85, 0.0, 1.0, 0.02, "", true, "Effect blend amount."),
                ],
            },
            EffectDescriptor {
                id: "fx.color.selective".into(), name: "Selective Hue Adjust".into(), category: EffectCategory::ColorCorrection, version: 1,
                description: "Isolates a target hue range to shift color or boost saturation cleanly.".into(), when_to_use: "Turn foliage autumn orange or shift sky blues without masking.".into(),
                tags: vec!["selective color", "hue", "hsl", "isolate"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("target_hue", "Target Hue", 120.0, 0.0, 360.0, 1.0, "deg", true, "Hue center angle."),
                    f_param("range", "Hue Width", 45.0, 5.0, 180.0, 1.0, "deg", true, "Width around target."),
                    f_param("shift", "Hue Shift", 40.0, -180.0, 180.0, 1.0, "deg", true, "Rotation within range."),
                    f_param("sat_boost", "Sat Boost", 0.25, -1.0, 2.0, 0.05, "", true, "Saturation change."),
                ],
            },
            EffectDescriptor {
                id: "fx.color.shadows_highlights".into(), name: "Shadows / Highlights".into(), category: EffectCategory::ColorCorrection, version: 1,
                description: "Non-destructive recovery of crushed blacks and blown highlights.".into(), when_to_use: "Open up dark backlit subjects and tame bright skies.".into(),
                tags: vec!["shadows", "highlights", "recover", "dynamic range"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("shadow_lift", "Lift Shadows", 0.45, -1.0, 2.0, 0.05, "", true, "Shadow brightening."),
                    f_param("highlight_recover", "Recover Highlights", 0.35, 0.0, 1.0, 0.05, "", true, "Highlight compression."),
                ],
            },
            EffectDescriptor {
                id: "fx.color.black_white".into(), name: "Black & White Noir".into(), category: EffectCategory::ColorCorrection, version: 1,
                description: "Weighted RGB panchromatic monochrome filter with punchy contrast.".into(), when_to_use: "Dramatic noir sequences and archival documentary cuts.".into(),
                tags: vec!["black and white", "bw", "monochrome", "noir"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("red_w", "Red Filter", 0.30, -0.5, 1.5, 0.02, "", true, "Red luminance weight."),
                    f_param("green_w", "Green Filter", 0.59, -0.5, 1.5, 0.02, "", false, "Green luminance weight."),
                    f_param("blue_w", "Blue Filter", 0.11, -0.5, 1.5, 0.02, "", false, "Blue luminance weight."),
                    f_param("contrast", "Contrast", 1.2, 0.2, 3.0, 0.05, "", true, "Tonal punch."),
                ],
            },
            EffectDescriptor {
                id: "fx.color.film_look".into(), name: "Cinema Film Stock Look".into(), category: EffectCategory::ColorCorrection, version: 1,
                description: "S-curve print contrast with subtle warm highlights and cool shadow split.".into(), when_to_use: "One-click filmic look for Rec.709 footage.".into(),
                tags: vec!["film look", "cinema", "kodak", "lut", "grade"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("strength", "Strength", 0.85, 0.0, 1.0, 0.02, "", true, "Look intensity."),
                    f_param("warmth", "Warmth", 0.4, -1.0, 1.0, 0.05, "", true, "Warm vs cool print bias."),
                ],
            },
            EffectDescriptor {
                id: "fx.color.lift_gamma_gain".into(), name: "Lift / Gamma / Gain (CDL)".into(), category: EffectCategory::ColorCorrection, version: 1,
                description: "Linear offset/power/slope primary color wheels as an effect.".into(), when_to_use: "Shot matching and primary exposure balance inside FX stacks.".into(),
                tags: vec!["lift", "gamma", "gain", "cdl", "wheels"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("lift", "Master Lift", 0.0, -0.5, 0.5, 0.02, "", true, "Shadow floor."),
                    f_param("gamma", "Master Gamma", 1.0, 0.2, 3.0, 0.02, "", true, "Midtone response."),
                    f_param("gain", "Master Gain", 1.15, 0.1, 3.0, 0.02, "", true, "Highlight multiplier."),
                ],
            },
            EffectDescriptor {
                id: "fx.distort.spherize".into(), name: "Spherize 3D Warp".into(), category: EffectCategory::Distortion, version: 1,
                description: "Projects the image region onto a curved glass sphere.".into(), when_to_use: "Sci-fi orb graphics, crystal balls, and bold transitions.".into(),
                tags: vec!["spherize", "globe", "fish eye", "warp"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    v2_param("center", "Center", [0.5, 0.5], true, "Sphere center."),
                    f_param("radius", "Radius", 160.0, 10.0, 800.0, 5.0, "px", true, "Sphere radius."),
                    f_param("amount", "Curvature", 0.6, -1.0, 1.0, 0.05, "", true, "Positive = convex, Negative = concave."),
                ],
            },
            EffectDescriptor {
                id: "fx.distort.polar".into(), name: "Polar Coordinates".into(), category: EffectCategory::Distortion, version: 1,
                description: "Maps rectangular coordinates to circular polar coordinates or vice versa.".into(), when_to_use: "Tiny planet panoramas and circular HUD gauges.".into(),
                tags: vec!["polar", "tiny planet", "circle", "warp"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("interp", "Interpolation", 1.0, 0.0, 1.0, 0.02, "", true, "Warp blend."),
                    b_param("to_polar", "Rect -> Polar", true, true, "Direction of polar mapping."),
                ],
            },
            EffectDescriptor {
                id: "fx.distort.transform_2d".into(), name: "2D Offset & Spin Transform".into(), category: EffectCategory::Distortion, version: 1,
                description: "Stackable effect-level translation, zoom, rotation, and opacity.".into(), when_to_use: "Procedural jitter, motion tile pre-shift, or adjustment scaling.".into(),
                tags: vec!["transform", "scale", "rotate", "offset"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    v2_param("offset", "Offset (px)", [0.0, 0.0], true, "Pixel shift."),
                    f_param("scale", "Scale (%)", 100.0, 10.0, 400.0, 1.0, "%", true, "Scale percentage."),
                    f_param("rotation", "Rotation", 0.0, -360.0, 360.0, 1.0, "deg", true, "Angle."),
                    f_param("opacity", "Opacity", 1.0, 0.0, 1.0, 0.02, "", true, "Multiplier."),
                ],
            },
            EffectDescriptor {
                id: "fx.distort.camera_shake".into(), name: "Handheld Camera Shake".into(), category: EffectCategory::Distortion, version: 1,
                description: "Smooth noise-driven handheld impact shake synchronized to clip time.".into(), when_to_use: "Action explosions, earthquake impacts, and handheld realism.".into(),
                tags: vec!["camera shake", "handheld", "wiggle", "action", "impact"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("frequency", "Frequency", 4.5, 0.1, 24.0, 0.2, "Hz", true, "Shake speed."),
                    f_param("amplitude", "Amplitude", 18.0, 0.0, 120.0, 1.0, "px", true, "Position excursion."),
                    f_param("rotation", "Roll Angle", 2.5, 0.0, 30.0, 0.5, "deg", false, "Rotational wobble."),
                ],
            },
            EffectDescriptor {
                id: "fx.distort.letterbox".into(), name: "Anamorphic Letterbox Crop".into(), category: EffectCategory::Distortion, version: 1,
                description: "Frames footage cleanly into 2.39:1 cinemascope or custom aspect bars.".into(), when_to_use: "Theatrical cinema trailers without changing project resolution.".into(),
                tags: vec!["letterbox", "crop", "2.39", "cinema", "bars"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: false,
                params: vec![
                    f_param("aspect", "Target Aspect", 2.39, 1.0, 3.5, 0.05, ":1", true, "Widescreen ratio."),
                    f_param("opacity", "Bar Opacity", 1.0, 0.0, 1.0, 0.05, "", true, "Matte opacity."),
                ],
            },
            EffectDescriptor {
                id: "fx.key.unmult".into(), name: "Unmult (Black to Alpha)".into(), category: EffectCategory::KeyingAndMatte, version: 1,
                description: "Turns black backgrounds transparent while preserving bright FX highlights.".into(), when_to_use: "Optical flare plates, smoke elements, and fire stock assets.".into(),
                tags: vec!["unmult", "black", "alpha", "key", "overlay"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![f_param("softness", "Alpha Curve", 1.0, 0.2, 3.0, 0.05, "", true, "Transparency rolloff.")],
            },
            EffectDescriptor {
                id: "fx.channel.set_channels".into(), name: "Set Channels Swizzle".into(), category: EffectCategory::Channel, version: 1,
                description: "Reroutes R, G, B, Alpha, or Luminance to arbitrary output channels.".into(), when_to_use: "Extract luma matte to alpha or create surreal channel swaps.".into(),
                tags: vec!["set channels", "swizzle", "alpha", "matte", "channel"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: false,
                params: vec![
                    e_param("r_src", "Red From", 0, vec!["Red", "Green", "Blue", "Alpha", "Luma", "Full"], true, "Source for R."),
                    e_param("g_src", "Green From", 1, vec!["Red", "Green", "Blue", "Alpha", "Luma", "Full"], true, "Source for G."),
                    e_param("b_src", "Blue From", 2, vec!["Red", "Green", "Blue", "Alpha", "Luma", "Full"], true, "Source for B."),
                    e_param("a_src", "Alpha From", 3, vec!["Red", "Green", "Blue", "Alpha", "Luma", "Full"], true, "Source for Alpha."),
                ],
            },
            EffectDescriptor {
                id: "fx.channel.solid_composite".into(), name: "Solid Background Composite".into(), category: EffectCategory::Channel, version: 1,
                description: "Places a solid background color behind semi-transparent footage.".into(), when_to_use: "Fill alpha holes or preview keyed plates on solid color.".into(),
                tags: vec!["solid composite", "background", "alpha"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: false,
                params: vec![
                    c_param("bg_color", "Background", [0.06, 0.09, 0.16, 1.0], true, "Backing color."),
                    f_param("opacity", "Foreground Opacity", 1.0, 0.0, 1.0, 0.02, "", true, "FG opacity."),
                ],
            },
            EffectDescriptor {
                id: "fx.channel.invert_matte".into(), name: "Invert Alpha Matte".into(), category: EffectCategory::Channel, version: 1,
                description: "Inverts alpha channel or RGB values within premultiplied silhouette.".into(), when_to_use: "Flip track matte cutouts quickly.".into(),
                tags: vec!["invert alpha", "matte", "flip"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: false,
                params: vec![b_param("invert_alpha", "Invert Alpha Channel", true, true, "True = invert alpha, False = invert RGB.")],
            },
            EffectDescriptor {
                id: "fx.stylize.cartoon_cel".into(), name: "Cartoon Cel Shader".into(), category: EffectCategory::Stylize, version: 1,
                description: "Posterizes shading bands and overlays dark ink contour strokes.".into(), when_to_use: "Comic-book cuts and stylized anime graphics.".into(),
                tags: vec!["cartoon", "cel", "anime", "ink", "comic"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("levels", "Color Bands", 5.0, 2.0, 16.0, 1.0, "", true, "Shading steps."),
                    f_param("edge_strength", "Ink Outline", 0.85, 0.0, 3.0, 0.05, "", true, "Contour darkness."),
                ],
            },
            EffectDescriptor {
                id: "fx.stylize.solarize".into(), name: "Solarize".into(), category: EffectCategory::Stylize, version: 1,
                description: "Darkroom Sabattier effect folding values above threshold downward.".into(), when_to_use: "Psychedelic visuals and experimental music edits.".into(),
                tags: vec!["solarize", "psychedelic", "retro"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![f_param("threshold", "Fold Threshold", 0.5, 0.05, 1.0, 0.02, "", true, "Tone inversion pivot.")],
            },
            EffectDescriptor {
                id: "fx.stylize.oil_paint".into(), name: "Oil Paint (Kuwahara)".into(), category: EffectCategory::Stylize, version: 1,
                description: "Edge-preserving directional brush-stroke painterly smoothing.".into(), when_to_use: "Painted storyboards and fine-art stylized video.".into(),
                tags: vec!["oil paint", "painterly", "kuwahara", "brush"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![f_param("radius", "Brush Radius", 3.0, 1.0, 8.0, 1.0, "px", true, "Brush stroke size.")],
            },
            EffectDescriptor {
                id: "fx.stylize.old_film".into(), name: "Old Film Projector Damage".into(), category: EffectCategory::Stylize, version: 1,
                description: "Combines vertical gate scratches, dust specks, and exposure flicker.".into(), when_to_use: "Archival flashbacks, silent cinema titles, and grunge montages.".into(),
                tags: vec!["old film", "scratches", "dust", "flicker", "vintage"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("scratches", "Scratches", 0.7, 0.0, 2.0, 0.05, "", true, "Vertical hair scratches."),
                    f_param("dust", "Dust & Dirt", 0.6, 0.0, 2.0, 0.05, "", true, "Projector specks."),
                    f_param("flicker", "Exposure Flicker", 0.5, 0.0, 2.0, 0.05, "", true, "Frame brightness variance."),
                ],
            },
            EffectDescriptor {
                id: "fx.style.outer_glow".into(), name: "Layer Style: Outer Glow".into(), category: EffectCategory::LayerStyles, version: 1,
                description: "Renders a clean radiant halo outside opaque layer shapes or text.".into(), when_to_use: "Readable neon typography and HUD badges.".into(),
                tags: vec!["outer glow", "layer style", "text", "halo"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: false,
                params: vec![
                    c_param("color", "Color", [0.25, 0.8, 1.0, 1.0], true, "Halo tint."),
                    f_param("radius", "Size", 14.0, 1.0, 64.0, 1.0, "px", true, "Glow spread."),
                    f_param("intensity", "Intensity", 1.2, 0.0, 4.0, 0.05, "", true, "Halo brightness."),
                ],
            },
            EffectDescriptor {
                id: "fx.style.inner_glow".into(), name: "Layer Style: Inner Glow".into(), category: EffectCategory::LayerStyles, version: 1,
                description: "Luminous inner rim glow curving inside opaque layer boundaries.".into(), when_to_use: "Glassmorphism cards and glowing neon emblems.".into(),
                tags: vec!["inner glow", "layer style", "rim", "glass"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: false,
                params: vec![
                    c_param("color", "Color", [0.95, 0.4, 1.0, 1.0], true, "Inner glow color."),
                    f_param("radius", "Choke Size", 10.0, 1.0, 48.0, 1.0, "px", true, "Inward depth."),
                    f_param("intensity", "Intensity", 0.9, 0.0, 3.0, 0.05, "", true, "Inner brightness."),
                ],
            },
            EffectDescriptor {
                id: "fx.style.inner_shadow".into(), name: "Layer Style: Inner Shadow".into(), category: EffectCategory::LayerStyles, version: 1,
                description: "Directional recessed shadow inside alpha silhouette cutouts.".into(), when_to_use: "Inset lower-thirds and carved typography.".into(),
                tags: vec!["inner shadow", "layer style", "depth", "cutout"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: false,
                params: vec![
                    c_param("color", "Color", [0.0, 0.0, 0.0, 1.0], true, "Shadow color."),
                    f_param("opacity", "Opacity", 0.7, 0.0, 1.0, 0.02, "", true, "Opacity."),
                    f_param("angle", "Angle", 135.0, -180.0, 180.0, 5.0, "deg", true, "Light direction."),
                    f_param("distance", "Distance", 6.0, 0.0, 40.0, 1.0, "px", true, "Offset."),
                    f_param("softness", "Softness", 8.0, 0.0, 40.0, 1.0, "px", true, "Blur."),
                ],
            },
            EffectDescriptor {
                id: "fx.style.stroke".into(), name: "Layer Style: Alpha Stroke".into(), category: EffectCategory::LayerStyles, version: 1,
                description: "Crisp outer outline stroke computed directly from the alpha contour.".into(), when_to_use: "Sticker outlines, comic captions, and high-contrast titles.".into(),
                tags: vec!["stroke", "outline", "border", "layer style", "text"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: false,
                params: vec![
                    c_param("color", "Stroke Color", [1.0, 1.0, 1.0, 1.0], true, "Outline color."),
                    f_param("width", "Stroke Width", 4.0, 1.0, 32.0, 0.5, "px", true, "Outline thickness."),
                    f_param("opacity", "Opacity", 1.0, 0.0, 1.0, 0.02, "", true, "Outline opacity."),
                ],
            },
            EffectDescriptor {
                id: "fx.style.bevel_emboss".into(), name: "Layer Style: Bevel & Emboss".into(), category: EffectCategory::LayerStyles, version: 1,
                description: "Directional 3D specular highlight and shadow ridge along alpha edges.".into(), when_to_use: "Metallic logos, broadcast badges, and extruded UI cards.".into(),
                tags: vec!["bevel", "emboss", "3d text", "metallic", "layer style"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: false,
                params: vec![
                    f_param("angle", "Light Angle", 135.0, -180.0, 180.0, 5.0, "deg", true, "Key light direction."),
                    f_param("depth", "Depth", 0.85, 0.0, 3.0, 0.05, "", true, "Ridge strength."),
                    f_param("softness", "Edge Softness", 4.0, 1.0, 20.0, 0.5, "px", true, "Bevel slope width."),
                ],
            },
            EffectDescriptor {
                id: "fx.style.color_overlay".into(), name: "Layer Style: Color Overlay".into(), category: EffectCategory::LayerStyles, version: 1,
                description: "Fills opaque layer silhouette cleanly with a flat tint color.".into(), when_to_use: "Flat branding icons and hit-flash animations.".into(),
                tags: vec!["color overlay", "tint", "layer style"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: false,
                params: vec![
                    c_param("color", "Fill Color", [0.25, 0.65, 1.0, 1.0], true, "Overlay color."),
                    f_param("opacity", "Opacity", 0.8, 0.0, 1.0, 0.02, "", true, "Overlay mix."),
                ],
            },
            EffectDescriptor {
                id: "fx.style.gradient_overlay".into(), name: "Layer Style: Gradient Overlay".into(), category: EffectCategory::LayerStyles, version: 1,
                description: "Applies an angled linear two-stop gradient inside layer alpha.".into(), when_to_use: "Sleek title typography and shiny metal badges.".into(),
                tags: vec!["gradient overlay", "text gradient", "layer style"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: false,
                params: vec![
                    c_param("color_a", "Start Color", [0.15, 0.85, 1.0, 1.0], true, "Top/start color."),
                    c_param("color_b", "End Color", [0.78, 0.25, 1.0, 1.0], true, "Bottom/end color."),
                    f_param("angle", "Angle", 45.0, -180.0, 180.0, 5.0, "deg", true, "Gradient orientation."),
                    f_param("opacity", "Opacity", 0.9, 0.0, 1.0, 0.02, "", true, "Blend opacity."),
                ],
            },
            EffectDescriptor {
                id: "fx.perspective.tilt".into(), name: "3D Card Perspective Tilt".into(), category: EffectCategory::PerspectiveAnd3D, version: 1,
                description: "True projective X/Y card tilt with perspective foreshortening.".into(), when_to_use: "UI showcase cards and tilted lower-thirds.".into(),
                tags: vec!["3d tilt", "perspective", "card", "corner pin"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: false,
                params: vec![
                    f_param("tilt_x", "Tilt X (Pitch)", 12.0, -65.0, 65.0, 1.0, "deg", true, "Vertical tilt angle."),
                    f_param("tilt_y", "Tilt Y (Yaw)", 18.0, -65.0, 65.0, 1.0, "deg", true, "Horizontal tilt angle."),
                    f_param("fov", "Camera Distance", 1.8, 0.5, 4.5, 0.1, "", false, "Perspective depth factor."),
                ],
            },
            EffectDescriptor {
                id: "fx.time.echo_trail".into(), name: "Optical Echo Trail".into(), category: EffectCategory::Time, version: 1,
                description: "Decaying multi-step motion trail for kinetic text and action graphics.".into(), when_to_use: "Anime speed echoes and sleek title trails.".into(),
                tags: vec!["echo", "trail", "time", "ghost", "speed"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("count", "Echoes", 5.0, 1.0, 12.0, 1.0, "", true, "Number of ghosts."),
                    f_param("decay", "Decay", 0.62, 0.1, 0.95, 0.02, "", true, "Fade factor per ghost."),
                    v2_param("step", "Step Offset (px)", [-10.0, -4.0], true, "Spatial delta per ghost."),
                ],
            },
            EffectDescriptor {
                id: "fx.gen.audio_spectrum".into(), name: "Animated Audio Spectrum".into(), category: EffectCategory::Generate, version: 1,
                description: "Generates reactive animated equalizer spectrum bars synchronized to time.".into(), when_to_use: "Podcast backdrops, music visualizers, and DJ overlays.".into(),
                tags: vec!["audio spectrum", "visualizer", "music", "bars", "generate"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("bars", "Bar Count", 32.0, 8.0, 128.0, 2.0, "", true, "Spectrum bands."),
                    c_param("color_a", "Bottom Color", [0.1, 0.75, 1.0, 1.0], true, "Base gradient color."),
                    c_param("color_b", "Peak Color", [0.95, 0.25, 0.85, 1.0], true, "Top gradient color."),
                ],
            },
            EffectDescriptor {
                id: "fx.gen.circle_ring".into(), name: "Procedural Ring & Disc".into(), category: EffectCategory::Generate, version: 1,
                description: "Anti-aliased parametric geometric ring or solid disc generator.".into(), when_to_use: "Radar pings, HUD targets, and wipe masks.".into(),
                tags: vec!["circle", "ring", "hud", "shape", "generate"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    v2_param("center", "Center", [0.5, 0.5], true, "Normalized position."),
                    f_param("radius", "Radius", 0.35, 0.02, 1.0, 0.02, "", true, "Normalized circle radius."),
                    f_param("thickness", "Ring Width", 6.0, 1.0, 80.0, 1.0, "px", true, "Stroke thickness when hollow."),
                    c_param("color", "Color", [0.25, 0.9, 1.0, 1.0], true, "Ring color."),
                    b_param("filled", "Solid Disc", false, true, "Fill interior vs hollow ring."),
                ],
            },
            // === PRO TEMPORAL, WARP, KEYING, CHANNEL, COLOR & EXPRESSION CONTROLS ===
            EffectDescriptor {
                id: "fx.time.echo".into(), name: "Echo (Temporal)".into(), category: EffectCategory::Time, version: 1,
                description: "True multi-frame temporal ghosting and light painting over time.".into(), when_to_use: "Motion trails, light-stick photography, and rhythmic dance ghosts.".into(),
                tags: vec!["echo", "temporal", "motion", "ghost", "time"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("echo_time", "Echo Time (s)", -0.05, -0.5, 0.5, 0.01, "s", true, "Temporal step between echoes."),
                    f_param("num_echoes", "Number of Echoes", 4.0, 1.0, 16.0, 1.0, "", true, "Temporal echo count."),
                    f_param("start_intensity", "Starting Intensity", 1.0, 0.0, 2.0, 0.05, "", true, "Initial weight."),
                    f_param("decay", "Decay", 0.65, 0.05, 0.98, 0.02, "", true, "Falloff per echo."),
                    e_param("operator", "Echo Operator", 0, vec!["Add", "Screen", "Maximum"], true, "Temporal blend mode."),
                ],
            },
            EffectDescriptor {
                id: "fx.time.posterize_time".into(), name: "Posterize Time".into(), category: EffectCategory::Time, version: 1,
                description: "Quantizes clip playback frame rate for stop-motion / animation cadence.".into(), when_to_use: "On-twos (12 fps) anime feel and choppy stop-motion rhythms.".into(),
                tags: vec!["posterize time", "fps", "stop motion", "12fps", "anime"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: false,
                params: vec![f_param("fps", "Target Frame Rate", 12.0, 0.5, 60.0, 0.5, "fps", true, "Quantized playback rate.")],
            },
            EffectDescriptor {
                id: "fx.time.time_displacement".into(), name: "Time Displacement".into(), category: EffectCategory::Time, version: 1,
                description: "Displaces each pixel in time according to a luminance map layer.".into(), when_to_use: "Slit-scan surreal warps and rolling shutter time ribbons.".into(),
                tags: vec!["time displacement", "slit scan", "time"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("max_disp", "Max Displacement (s)", 0.25, 0.02, 4.0, 0.02, "s", true, "Max temporal offset."),
                    f_param("time_res", "Time Resolution", 5.0, 3.0, 9.0, 1.0, "", false, "Sample slices across window."),
                ],
            },
            EffectDescriptor {
                id: "fx.time.optical_flow".into(), name: "Optical Flow Retime".into(), category: EffectCategory::Time, version: 1,
                description: "Dense gradient optical flow motion-compensated intermediate frame synthesis.".into(), when_to_use: "Silky slow-motion synthesis between existing frames.".into(),
                tags: vec!["optical flow", "slow motion", "retime", "twixtor"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: false,
                params: vec![f_param("phase", "Subframe Phase", 0.5, 0.0, 1.0, 0.02, "", true, "Interpolation point between adjacent frames.")],
            },
            EffectDescriptor {
                id: "fx.distort.corner_pin".into(), name: "Corner Pin (Homography)".into(), category: EffectCategory::Distortion, version: 1,
                description: "Projective 4-corner planar homography warp for screen inserts & planar track targets.".into(), when_to_use: "Insert signs, phones, monitors, or link directly to Planar Tracker quads.".into(),
                tags: vec!["corner pin", "homography", "planar", "screen replacement"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    v2_param("top_left", "Upper Left", [0.0, 0.0], true, "Normalized top-left corner."),
                    v2_param("top_right", "Upper Right", [1.0, 0.0], true, "Normalized top-right corner."),
                    v2_param("bottom_left", "Lower Left", [0.0, 1.0], true, "Normalized bottom-left corner."),
                    v2_param("bottom_right", "Lower Right", [1.0, 1.0], true, "Normalized bottom-right corner."),
                ],
            },
            EffectDescriptor {
                id: "fx.distort.displacement_map".into(), name: "Displacement Map".into(), category: EffectCategory::Distortion, version: 1,
                description: "Refracts image pixels horizontally & vertically using secondary layer or luminance channels.".into(), when_to_use: "Heat shimmer, glass refraction, and glitch displacement.".into(),
                tags: vec!["displacement", "refraction", "heat", "map"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("max_h", "Max Horizontal Displacement", 18.0, -250.0, 250.0, 1.0, "px", true, "Horizontal push."),
                    f_param("max_v", "Max Vertical Displacement", 18.0, -250.0, 250.0, 1.0, "px", true, "Vertical push."),
                    b_param("wrap", "Wrap Pixels Around", false, false, "Tile borders when displaced outside frame."),
                ],
            },
            EffectDescriptor {
                id: "fx.distort.mesh_warp".into(), name: "Mesh / Bezier Warp".into(), category: EffectCategory::Distortion, version: 1,
                description: "Smooth bicubic control-lattice warp for curved surfaces and plastic bends.".into(), when_to_use: "Wrap graphics on curved geometry or squash-and-stretch animations.".into(),
                tags: vec!["mesh warp", "bezier warp", "bend", "lattice"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("center_pull", "Center Pull / Squeeze", 0.25, -1.5, 1.5, 0.02, "", true, "Radial bulge/squeeze."),
                    f_param("edge_bend", "Edge Bend", 0.15, -1.5, 1.5, 0.02, "", true, "Curved arch bend."),
                    f_param("twist", "Lattice Twist", 0.0, -180.0, 180.0, 2.0, "deg", true, "Interior angular twist."),
                ],
            },
            EffectDescriptor {
                id: "fx.distort.liquify".into(), name: "Liquify Sculpt".into(), category: EffectCategory::Distortion, version: 1,
                description: "Smooth push, bloat, pinch, and twirl sculpting distortion brush.".into(), when_to_use: "Organic warping, morph touches, and liquid ripples.".into(),
                tags: vec!["liquify", "push", "bloat", "pinch", "twirl"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    v2_param("center", "Brush Center", [0.5, 0.5], true, "Brush location."),
                    f_param("radius", "Brush Size", 0.25, 0.02, 1.0, 0.01, "", true, "Normalized radius."),
                    f_param("amount", "Amount", 0.35, -1.0, 1.0, 0.02, "", true, "Warp intensity."),
                    f_param("angle", "Push Angle", 0.0, -180.0, 180.0, 5.0, "deg", true, "Push vector direction."),
                    e_param("mode", "Tool Mode", 0, vec!["Push", "Bloat", "Pinch", "Twirl"], true, "Liquify tool operation."),
                ],
            },
            EffectDescriptor {
                id: "fx.key.advanced_spill".into(), name: "Advanced Spill Suppressor".into(), category: EffectCategory::KeyingAndMatte, version: 1,
                description: "Luminance-preserving hue-targeted green/blue bounce spill neutralizer.".into(), when_to_use: "Remove green hair/skin reflection after chroma keying without darkening edges.".into(),
                tags: vec!["spill", "despill", "keylight", "green screen", "cleanup"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    c_param("key_color", "Target Spill Color", [0.05, 0.75, 0.15, 1.0], true, "Backdrop spill tint."),
                    f_param("strength", "Suppression", 1.0, 0.0, 1.5, 0.05, "", true, "Amount of spill neutralization."),
                    f_param("luma_restore", "Luma Restore", 0.7, 0.0, 1.0, 0.05, "", true, "Preserve brightness after despill."),
                ],
            },
            EffectDescriptor {
                id: "fx.channel.set_matte".into(), name: "Set Matte".into(), category: EffectCategory::Channel, version: 1,
                description: "Replaces or intersects layer alpha with matte from a secondary layer or channel.".into(), when_to_use: "Reuse clean alpha mattes across multiple compositing layers.".into(),
                tags: vec!["set matte", "matte", "alpha", "channel", "track matte"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    b_param("use_luma", "Use Luminance", false, true, "Take luminance instead of alpha channel."),
                    b_param("invert", "Invert Matte", false, true, "Invert imported matte."),
                ],
            },
            EffectDescriptor {
                id: "fx.channel.calculations".into(), name: "Calculations (Channel Blend)".into(), category: EffectCategory::Channel, version: 1,
                description: "Combines secondary layer input into the current buffer with any blend mode.".into(), when_to_use: "Multi-layer channel math and texture compositing inside effects rack.".into(),
                tags: vec!["calculations", "blend", "composite", "channel"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    e_param("mode", "Blend Mode", 0, vec!["Normal", "Multiply", "Screen", "Overlay", "Add"], true, "Blend operator."),
                    f_param("opacity", "Second Layer Opacity", 0.5, 0.0, 1.0, 0.02, "", true, "Blend weight."),
                ],
            },
            EffectDescriptor {
                id: "fx.color.hls_balance".into(), name: "Color Balance (HLS)".into(), category: EffectCategory::ColorCorrection, version: 1,
                description: "Exact Hue, Lightness, and Saturation shift in straight HSL color space.".into(), when_to_use: "Clean uniform hue cycling and perceptual lightness control.".into(),
                tags: vec!["hls", "hue", "lightness", "saturation", "color"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("hue", "Hue Shift", 0.0, -180.0, 180.0, 1.0, "deg", true, "Hue rotation."),
                    f_param("lightness", "Lightness", 0.0, -1.0, 1.0, 0.02, "", true, "HSL lightness offset."),
                    f_param("saturation", "Saturation", 0.0, -1.0, 1.5, 0.02, "", true, "HSL saturation offset."),
                ],
            },
            EffectDescriptor {
                id: "fx.color.curves_fx".into(), name: "Spline Curves (Master)".into(), category: EffectCategory::ColorCorrection, version: 1,
                description: "5-point Catmull-Rom tonal response curve effect filter.".into(), when_to_use: "S-curves, faded film blacks, and midtone lift as a stackable effect.".into(),
                tags: vec!["curves", "spline", "tone", "contrast"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    f_param("y0", "Black (0%)", 0.0, 0.0, 1.0, 0.02, "", true, "Shadow floor."),
                    f_param("y1", "Shadows (25%)", 0.25, 0.0, 1.0, 0.02, "", true, "Quarter-tone."),
                    f_param("y2", "Midtones (50%)", 0.50, 0.0, 1.0, 0.02, "", true, "Mid-gray."),
                    f_param("y3", "Highlights (75%)", 0.75, 0.0, 1.0, 0.02, "", true, "Three-quarter tone."),
                    f_param("y4", "White (100%)", 1.0, 0.0, 1.0, 0.02, "", true, "Highlight ceiling."),
                ],
            },
            EffectDescriptor {
                id: "fx.gen.lightning".into(), name: "Advanced Lightning".into(), category: EffectCategory::Generate, version: 1,
                description: "Procedural branching midpoint-displacement plasma lightning arcs.".into(), when_to_use: "Sci-fi energy arcs, superhero FX, and storm strikes.".into(),
                tags: vec!["lightning", "electricity", "plasma", "arc", "sci-fi"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    v2_param("origin", "Origin", [0.15, 0.2], true, "Bolt start."),
                    v2_param("target", "Direction / Strike", [0.85, 0.8], true, "Bolt end."),
                    f_param("chaos", "Conductivity / Chaos", 38.0, 5.0, 200.0, 2.0, "px", true, "Jagged midpoint displacement."),
                    f_param("core_radius", "Core Radius", 4.5, 1.0, 20.0, 0.5, "px", true, "Core thickness."),
                    c_param("glow_color", "Glow Color", [0.35, 0.75, 1.0, 1.0], true, "Corona color."),
                    f_param("seed", "Seed", 11.0, 1.0, 9999.0, 1.0, "", true, "Branching pattern seed."),
                ],
            },
            EffectDescriptor {
                id: "fx.gen.radio_waves".into(), name: "Radio Waves".into(), category: EffectCategory::Generate, version: 1,
                description: "Expanding geometric concentric shockwaves and radar pulses.".into(), when_to_use: "Motion HUD ripples, speaker pulse rings, and sonar graphics.".into(),
                tags: vec!["radio waves", "ripples", "sonar", "hud", "rings"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: true,
                params: vec![
                    v2_param("center", "Producer Point", [0.5, 0.5], true, "Wave origin."),
                    f_param("frequency", "Frequency", 1.5, 0.25, 8.0, 0.1, "Hz", true, "Emissions per second."),
                    f_param("speed", "Expansion Speed", 160.0, 20.0, 600.0, 5.0, "px/s", true, "Wave propagation speed."),
                    f_param("width", "Line Width", 5.0, 1.0, 40.0, 0.5, "px", true, "Wave stroke thickness."),
                    c_param("color", "Wave Color", [0.2, 0.9, 1.0, 1.0], true, "Ring color."),
                ],
            },
            EffectDescriptor {
                id: "fx.expr.slider".into(), name: "Expression Control: Slider".into(), category: EffectCategory::Channel, version: 1,
                description: "Non-destructive numeric rig parameter target for AE-style expressions.".into(), when_to_use: "Master rig controllers driving multiple animated layer properties.".into(),
                tags: vec!["expression", "slider", "rig", "control"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: false,
                params: vec![f_param("value", "Slider Value", 0.0, -10000.0, 10000.0, 0.1, "", true, "User numeric rig scalar.")],
            },
            EffectDescriptor {
                id: "fx.expr.point".into(), name: "Expression Control: Point".into(), category: EffectCategory::Channel, version: 1,
                description: "Non-destructive 2D coordinate controller for expression rigs.".into(), when_to_use: "Rig shared 2D pivots, targets, and UI trackers.".into(),
                tags: vec!["expression", "point", "rig", "control"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: false,
                params: vec![v2_param("point", "Point", [0.5, 0.5], true, "2D coordinate.")],
            },
            EffectDescriptor {
                id: "fx.expr.color".into(), name: "Expression Control: Color".into(), category: EffectCategory::Channel, version: 1,
                description: "Global palette swatch controller shared across multiple layer expressions.".into(), when_to_use: "Drive entire brand/title color palettes from one master switch.".into(),
                tags: vec!["expression", "color", "palette", "rig"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: false,
                params: vec![c_param("color", "Color", [0.2, 0.8, 1.0, 1.0], true, "Global RGBA swatch.")],
            },
            EffectDescriptor {
                id: "fx.expr.checkbox".into(), name: "Expression Control: Checkbox".into(), category: EffectCategory::Channel, version: 1,
                description: "Boolean toggle controller for master template switching.".into(), when_to_use: "Enable/disable multi-layer options across MOGRT templates.".into(),
                tags: vec!["expression", "checkbox", "toggle", "rig"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: false,
                params: vec![b_param("checked", "Checkbox", false, true, "Boolean rig toggle.")],
            },
            EffectDescriptor {
                id: "fx.expr.angle".into(), name: "Expression Control: Angle".into(), category: EffectCategory::Channel, version: 1,
                description: "Master angular dial controller for synchronized gear/radial rotation rigs.".into(), when_to_use: "Link rotational phases across gears, clocks, and dials.".into(),
                tags: vec!["expression", "angle", "dial", "rig"].into_iter().map(String::from).collect(),
                gpu_supported: false, supports_32bit_hdr: true, supports_masks: false,
                params: vec![f_param("angle", "Angle", 0.0, -36000.0, 36000.0, 1.0, "deg", true, "Angular dial value.")],
            },
        ];
        crate::ae_color_channel::register_descriptors(&mut descriptors);
        crate::ae_blur_key_matte::register_descriptors(&mut descriptors);
        crate::ae_distort_gen_stylize::register_descriptors(&mut descriptors);
        crate::ae_vr_text_time::register_descriptors(&mut descriptors);
        crate::ae_sim_3d_trans::register_descriptors(&mut descriptors);
        crate::ae_parity_extra::register_descriptors(&mut descriptors);

        // 38+ Deep Glow, Color, Blur, Stylize & Lighting Presets searchable by creative keywords
        let presets = vec![
            glow_preset("preset.glow.soft_cinematic", "Soft Cinematic Glow", "Smooth warm-neutral theatrical bloom with soft highlight roll-off.", &["soft dreamy light", "cinematic", "warm", "film"], [245, 220, 185], 0.42, 0.45, 1.25, 1.1, 68.0, 0.92, [1.0, 0.94, 0.85, 1.0], 0.20),
            glow_preset("preset.glow.dreamy_bloom", "Dreamy Bloom", "Pastel wide-radius bloom for ethereal portraits and highlights.", &["soft dreamy light", "dreamy", "pastel", "bloom"], [255, 210, 235], 0.35, 0.55, 1.40, 1.35, 96.0, 1.05, [1.0, 0.88, 0.95, 1.0], 0.25),
            glow_preset("preset.glow.neon", "Strong Neon Glow", "Punchy high-energy saturated neon aura for titles & cyberpunk graphics.", &["strong neon glow", "neon", "cyberpunk", "title"], [80, 240, 255], 0.25, 0.25, 2.20, 1.85, 54.0, 0.82, [0.15, 0.9, 1.0, 1.0], 0.35),
            glow_preset("preset.glow.blue_cinematic", "Blue Cinematic Glow", "Cool deep-blue atmospheric glow inspired by sci-fi cinema.", &["blue cinematic glow", "blue", "sci-fi", "cool", "cinematic"], [75, 165, 255], 0.38, 0.38, 1.65, 1.45, 76.0, 0.96, [0.18, 0.55, 1.0, 1.0], 0.72),
            glow_preset("preset.glow.cyan_edge", "Cyan Edge Glow", "Crisp electric cyan highlight halo.", &["cyan edge glow", "cyan", "neon", "electric"], [40, 250, 235], 0.45, 0.25, 1.80, 1.55, 42.0, 0.80, [0.1, 0.95, 0.9, 1.0], 0.80),
            glow_preset("preset.glow.violet_fantasy", "Violet Fantasy Glow", "Rich magenta-violet anime & fantasy magic glow.", &["violet fantasy", "anime", "magic", "purple", "fantasy"], [200, 100, 255], 0.35, 0.35, 1.75, 1.50, 64.0, 0.92, [0.78, 0.25, 1.0, 1.0], 0.75),
            glow_preset("preset.glow.golden_light", "Golden Light", "Radiant golden-hour sunlight bloom.", &["golden light", "warm sunset color", "gold", "sunlight"], [255, 200, 75], 0.40, 0.45, 1.55, 1.35, 82.0, 0.95, [1.0, 0.72, 0.18, 1.0], 0.65),
            glow_preset("preset.glow.warm_film", "Warm Film Glow", "Amber film-stock highlight diffusion.", &["warm film glow", "warm sunset color", "film", "amber"], [255, 165, 100], 0.50, 0.40, 1.35, 1.15, 56.0, 0.88, [1.0, 0.55, 0.22, 1.0], 0.50),
            glow_preset("preset.glow.bright_highlight", "Bright Highlight Bloom", "Tight intense specular highlight pop without muddying midtones.", &["bright highlight", "specular", "clean"], [255, 255, 255], 0.72, 0.22, 1.90, 1.40, 36.0, 0.75, [1.0, 1.0, 1.0, 1.0], 0.0),
            glow_preset("preset.glow.subtle_diffusion", "Subtle Diffusion", "Black Pro-Mist style subtle optical halation.", &["subtle diffusion", "soft", "pro mist", "portrait"], [235, 230, 225], 0.30, 0.60, 0.95, 0.65, 44.0, 0.95, [1.0, 0.96, 0.92, 1.0], 0.12),
            simple_preset("preset.color.warm_sunset", "Warm Sunset Grade", "fx.color.white_balance", "Warm amber & magenta sunset tone.", &["warm sunset color", "sunset", "warm", "golden"], [255, 145, 70], &[("temperature", ParamValue::Float(0.42)), ("tint", ParamValue::Float(0.12))]),
            simple_preset("preset.blur.anime_motion", "Anime-Style Motion Blur", "fx.blur.directional", "Fast high-impact directional speed streak.", &["anime-style motion blur", "anime", "speed", "motion blur"], [130, 195, 255], &[("angle", ParamValue::Float(0.0)), ("length", ParamValue::Float(36.0))]),
            simple_preset("preset.noise.cinema_grain", "35mm Film Grain", "fx.noise.film_grain", "Organic 35mm theatrical texture.", &["film grain", "35mm", "cinematic", "texture"], [150, 150, 150], &[("intensity", ParamValue::Float(0.55)), ("size", ParamValue::Float(1.75))]),
            simple_preset("preset.glow.emerald_magic", "Emerald Arcane Glow", "fx.glow.deep", "Mystic emerald green energy halo.", &["emerald", "magic", "green", "fantasy", "glow"], [60, 255, 150], &[("threshold", ParamValue::Float(0.35)), ("intensity", ParamValue::Float(1.7)), ("radius", ParamValue::Float(68.0)), ("tint", ParamValue::Color([0.15, 1.0, 0.48, 1.0])), ("tint_mix", ParamValue::Float(0.8))]),
            simple_preset("preset.glow.ruby_ember", "Crimson Ember Aura", "fx.glow.deep", "Hot crimson-red combat aura and spark bloom.", &["red", "crimson", "ember", "fire", "anime"], [255, 70, 60], &[("threshold", ParamValue::Float(0.32)), ("intensity", ParamValue::Float(1.8)), ("radius", ParamValue::Float(58.0)), ("tint", ParamValue::Color([1.0, 0.18, 0.1, 1.0])), ("tint_mix", ParamValue::Float(0.85))]),
            simple_preset("preset.glow.anamorphic_sci_fi", "Sci-Fi Anamorphic Streak", "fx.glow.anamorphic", "Horizontal cinema lens streaks across highlights.", &["anamorphic", "sci-fi", "streak", "blue", "lens"], [95, 200, 255], &[("threshold", ParamValue::Float(0.55)), ("width", ParamValue::Float(130.0)), ("intensity", ParamValue::Float(1.9)), ("tint", ParamValue::Color([0.25, 0.78, 1.0, 1.0]))]),
            simple_preset("preset.glow.kodak_halation", "Kodak 2383 Red Halation", "fx.glow.halation", "Authentic red-orange film backing halation.", &["halation", "film", "red", "35mm", "vintage"], [255, 95, 45], &[("threshold", ParamValue::Float(0.60)), ("radius", ParamValue::Float(24.0)), ("strength", ParamValue::Float(1.25))]),
            simple_preset("preset.glow.sunburst_flare", "Golden Hour Lens Flare", "fx.glow.lens_flare", "Warm afternoon sun flare with anamorphic streak.", &["lens flare", "sun", "golden", "flare"], [255, 210, 110], &[("center", ParamValue::Vec2([0.22, 0.25])), ("brightness", ParamValue::Float(1.25)), ("tint", ParamValue::Color([1.0, 0.8, 0.45, 1.0]))]),
            simple_preset("preset.glow.vintage_leak", "Warm Corner Light Leak", "fx.glow.light_leak", "Classic film edge amber leak.", &["light leak", "vintage", "amber", "film"], [255, 140, 40], &[("intensity", ParamValue::Float(0.95)), ("warmth", ParamValue::Float(0.85)), ("spread", ParamValue::Float(0.75))]),
            simple_preset("preset.blur.dream_bokeh", "Dreamy Portrait Bokeh", "fx.blur.lens_bokeh", "Soft hexagonal camera iris blur with highlight balls.", &["bokeh", "portrait", "dreamy", "blur"], [225, 195, 255], &[("radius", ParamValue::Float(14.0)), ("blades", ParamValue::Float(6.0)), ("specular_boost", ParamValue::Float(1.1))]),
            simple_preset("preset.blur.action_zoom", "Hyper Zoom Speed", "fx.blur.zoom", "Fast center-weighted impact zoom streak.", &["zoom blur", "action", "speed", "hyper"], [110, 180, 255], &[("amount", ParamValue::Float(34.0)), ("center", ParamValue::Vec2([0.5, 0.5]))]),
            simple_preset("preset.blur.soft_portrait_skin", "Portrait Skin Smooth", "fx.blur.bilateral", "Edge-preserving bilateral beauty smooth.", &["portrait", "smooth", "beauty", "skin", "bilateral"], [255, 215, 195], &[("radius", ParamValue::Float(6.0)), ("threshold", ParamValue::Float(0.10))]),
            simple_preset("preset.color.teal_orange", "Blockbuster Teal & Orange", "fx.color.balance_smh", "Deep teal shadows paired with warm amber highlights.", &["teal orange", "cinematic", "blockbuster", "grade"], [45, 185, 200], &[("sh_r", ParamValue::Float(-0.30)), ("sh_b", ParamValue::Float(0.28)), ("hi_r", ParamValue::Float(0.32)), ("hi_b", ParamValue::Float(-0.24))]),
            simple_preset("preset.color.noir_contrast", "High-Contrast Film Noir", "fx.color.black_white", "Dramatic silver-halide monochrome look.", &["noir", "black and white", "monochrome", "contrast"], [90, 90, 95], &[("red_w", ParamValue::Float(0.5)), ("green_w", ParamValue::Float(0.4)), ("blue_w", ParamValue::Float(0.1)), ("contrast", ParamValue::Float(1.55))]),
            simple_preset("preset.color.cyberpunk_neon", "Cyberpunk Magenta-Cyan", "fx.color.tritone", "Electric cyan-to-magenta duotone color grade.", &["cyberpunk", "neon", "magenta", "cyan", "synthwave"], [235, 65, 255], &[("shadow", ParamValue::Color([0.04, 0.08, 0.25, 1.0])), ("mid", ParamValue::Color([0.2, 0.78, 0.95, 1.0])), ("highlight", ParamValue::Color([1.0, 0.28, 0.85, 1.0])), ("blend", ParamValue::Float(0.85))]),
            simple_preset("preset.color.vintage_sepia", "Warm Sepia Archival", "fx.color.tritone", "Warm tea-stained historical print tone.", &["sepia", "vintage", "retro", "warm"], [195, 145, 95], &[("shadow", ParamValue::Color([0.12, 0.06, 0.02, 1.0])), ("mid", ParamValue::Color([0.55, 0.38, 0.20, 1.0])), ("highlight", ParamValue::Color([1.0, 0.92, 0.76, 1.0])), ("blend", ParamValue::Float(0.9))]),
            simple_preset("preset.distort.rgb_cyber", "Chromatic Prism Fringe", "fx.distort.chromatic", "Bold radial optical R/G/B lens fringing.", &["prism", "chromatic", "fringe", "rgb", "lens"], [185, 120, 255], &[("dispersion", ParamValue::Float(14.0))]),
            simple_preset("preset.distort.glitch_heavy", "Heavy VHS Glitch Hit", "fx.distort.glitch", "Aggressive horizontal scan tear and RGB jitter.", &["glitch", "vhs", "cyber", "hit"], [255, 60, 165], &[("amount", ParamValue::Float(0.75)), ("rgb_split", ParamValue::Float(14.0))]),
            simple_preset("preset.distort.action_quake", "Action Impact Camera Shake", "fx.distort.camera_shake", "Punchy handheld earthquake wobble.", &["camera shake", "impact", "action", "earthquake"], [255, 175, 90], &[("frequency", ParamValue::Float(7.5)), ("amplitude", ParamValue::Float(24.0)), ("rotation", ParamValue::Float(4.0))]),
            simple_preset("preset.distort.cinema_scope", "2.39:1 Cinemascope Bars", "fx.distort.letterbox", "Framing theatrical black letterbox bars.", &["letterbox", "2.39", "cinemascope", "crop"], [40, 40, 45], &[("aspect", ParamValue::Float(2.39)), ("opacity", ParamValue::Float(1.0))]),
            simple_preset("preset.stylize.retro_80s", "Retro 80s CRT Scanlines", "fx.stylize.vhs", "Authentic analog tape bleed and CRT scanlines.", &["retro", "80s", "crt", "vhs", "scanlines"], [140, 95, 255], &[("scanlines", ParamValue::Float(0.75)), ("bleed", ParamValue::Float(6.0))]),
            simple_preset("preset.stylize.comic_cel", "Comic Ink Cel Look", "fx.stylize.cartoon_cel", "Bold cel color bands with crisp ink borders.", &["comic", "cartoon", "anime", "cel", "ink"], [255, 215, 75], &[("levels", ParamValue::Float(4.0)), ("edge_strength", ParamValue::Float(1.3))]),
            simple_preset("preset.stylize.archival_16mm", "16mm Damaged Archive", "fx.stylize.old_film", "Worn scratches, gate dirt, and analog brightness flutter.", &["16mm", "old film", "archive", "vintage", "damage"], [195, 175, 135], &[("scratches", ParamValue::Float(0.95)), ("dust", ParamValue::Float(0.8)), ("flicker", ParamValue::Float(0.7))]),
            simple_preset("preset.style.neon_title", "Neon Cyan Title Outline", "fx.style.outer_glow", "Bright cyan glow tailored for text & logos.", &["neon", "title", "text", "outer glow", "logo"], [55, 235, 255], &[("color", ParamValue::Color([0.1, 0.9, 1.0, 1.0])), ("radius", ParamValue::Float(18.0)), ("intensity", ParamValue::Float(1.75))]),
            simple_preset("preset.style.sticker_border", "White Sticker Border", "fx.style.stroke", "Crisp clean cut-out border around cutouts or text.", &["sticker", "stroke", "outline", "title"], [255, 255, 255], &[("color", ParamValue::Color([1.0, 1.0, 1.0, 1.0])), ("width", ParamValue::Float(6.0)), ("opacity", ParamValue::Float(1.0))]),
            simple_preset("preset.style.gold_metallic_title", "Gold Metallic Bevel", "fx.style.bevel_emboss", "3D specular ridge for broadcast badges.", &["gold", "metallic", "3d", "bevel", "title"], [245, 195, 75], &[("angle", ParamValue::Float(135.0)), ("depth", ParamValue::Float(1.35)), ("softness", ParamValue::Float(4.5))]),
            simple_preset("preset.sim.golden_embers", "Floating Gold Embers", "fx.sim.particles", "Rising warm ember sparks with soft glow tint.", &["sparks", "embers", "fire", "particles", "gold"], [255, 130, 35], &[("kind", ParamValue::Enum(4)), ("birth_rate", ParamValue::Float(65.0)), ("gravity", ParamValue::Float(-90.0)), ("color_birth", ParamValue::Color([1.0, 0.85, 0.25, 1.0])), ("color_death", ParamValue::Color([1.0, 0.15, 0.0, 0.0]))]),
            simple_preset("preset.sim.winter_snow", "Soft Winter Snowfall", "fx.sim.particles", "Gentle drifting snow particles across frame.", &["snow", "winter", "particles", "holiday"], [225, 240, 255], &[("kind", ParamValue::Enum(2)), ("birth_rate", ParamValue::Float(75.0)), ("gravity", ParamValue::Float(45.0)), ("turbulence", ParamValue::Float(35.0)), ("color_birth", ParamValue::Color([0.95, 0.98, 1.0, 0.95])), ("color_death", ParamValue::Color([0.85, 0.95, 1.0, 0.0]))]),
        ];

        Self { descriptors, presets }
    }

    pub fn find(&self, id: &str) -> Option<&EffectDescriptor> {
        self.descriptors.iter().find(|d| d.id == id)
    }

    /// Creative natural-keyword search across effects, descriptions, beginner groups, and presets.
    pub fn search(&self, query: &str) -> (Vec<&EffectDescriptor>, Vec<&EffectPreset>) {
        let q = query.trim().to_lowercase();
        if q.is_empty() {
            return (self.descriptors.iter().collect(), self.presets.iter().collect());
        }
        let tokens: Vec<&str> = q.split_whitespace().collect();
        let matches = |haystack: &str| tokens.iter().all(|tok| haystack.contains(tok));

        let fx = self.descriptors.iter().filter(|d| {
            let hay = format!(
                "{} {} {} {} {}",
                d.name.to_lowercase(),
                d.category.label().to_lowercase(),
                d.category.beginner_group().to_lowercase(),
                d.description.to_lowercase(),
                d.tags.join(" ").to_lowercase()
            );
            matches(&hay)
        }).collect();

        let pr = self.presets.iter().filter(|p| {
            let hay = format!(
                "{} {} {}",
                p.name.to_lowercase(),
                p.description.to_lowercase(),
                p.tags.join(" ").to_lowercase()
            );
            matches(&hay)
        }).collect();

        (fx, pr)
    }
}

#[allow(clippy::too_many_arguments)]
fn glow_preset(
    id: &str, name: &str, desc: &str, tags: &[&str], swatch: [u8; 3],
    threshold: f64, knee: f64, exposure: f64, intensity: f64, radius: f64, spread: f64,
    tint: [f64; 4], tint_mix: f64,
) -> EffectPreset {
    let mut overrides = BTreeMap::new();
    overrides.insert("threshold".into(), ParamValue::Float(threshold));
    overrides.insert("soft_knee".into(), ParamValue::Float(knee));
    overrides.insert("exposure".into(), ParamValue::Float(exposure));
    overrides.insert("intensity".into(), ParamValue::Float(intensity));
    overrides.insert("radius".into(), ParamValue::Float(radius));
    overrides.insert("spread".into(), ParamValue::Float(spread));
    overrides.insert("tint".into(), ParamValue::Color(tint));
    overrides.insert("tint_mix".into(), ParamValue::Float(tint_mix));
    EffectPreset {
        id: id.into(),
        name: name.into(),
        effect_id: "fx.glow.deep".into(),
        description: desc.into(),
        tags: tags.iter().map(|s| s.to_string()).collect(),
        preview_swatch: swatch,
        overrides,
    }
}

fn simple_preset(
    id: &str, name: &str, effect_id: &str, desc: &str, tags: &[&str], swatch: [u8; 3],
    kvs: &[(&str, ParamValue)],
) -> EffectPreset {
    let mut overrides = BTreeMap::new();
    for (k, v) in kvs {
        overrides.insert((*k).into(), v.clone());
    }
    EffectPreset {
        id: id.into(),
        name: name.into(),
        effect_id: effect_id.into(),
        description: desc.into(),
        tags: tags.iter().map(|s| s.to_string()).collect(),
        preview_swatch: swatch,
        overrides,
    }
}

/// Execute any registered effect on `src` using actual image processing.
pub fn process_effect_cpu(
    catalog: &EffectCatalog,
    effect_id: &str,
    params: &ParamMap,
    src: &PixelBuffer,
    time_sec: f64,
    frame_index: u32,
) -> PixelBuffer {
    let ctx = EffectEvalContext {
        time_sec,
        fps: 30,
        frame_index,
        ..Default::default()
    };
    process_effect_with_context(catalog, effect_id, params, src, &ctx)
}

/// Multi-input, temporal, audio-FFT, and per-effect mask aware CPU dispatcher.
pub fn process_effect_with_context(
    catalog: &EffectCatalog,
    effect_id: &str,
    params: &ParamMap,
    src: &PixelBuffer,
    ctx: &EffectEvalContext<'_>,
) -> PixelBuffer {
    let time_sec = ctx.time_sec;
    let frame_index = ctx.frame_index;
    let Some(desc) = catalog.find(effect_id) else {
        return src.clone();
    };
    let res = match effect_id {
        "fx.glow.deep" => {
            let tint = param_color(params, desc, "tint");
            apply_deep_glow(src, &DeepGlowParams {
                threshold: param_f32(params, desc, "threshold"),
                soft_knee: param_f32(params, desc, "soft_knee"),
                exposure: param_f32(params, desc, "exposure"),
                intensity: param_f32(params, desc, "intensity"),
                radius_px: param_f32(params, desc, "radius"),
                spread: param_f32(params, desc, "spread"),
                saturation: param_f32(params, desc, "saturation"),
                tint_color: [tint[0], tint[1], tint[2]],
                tint_mix: param_f32(params, desc, "tint_mix"),
                highlight_preserve: param_f32(params, desc, "highlight_preserve"),
                composite_mode: param_enum(params, desc, "composite_mode"),
            })
        }
        "fx.glow.bloom" => {
            let tint = param_color(params, desc, "tint");
            apply_deep_glow(src, &DeepGlowParams {
                threshold: param_f32(params, desc, "threshold"),
                soft_knee: 0.5,
                exposure: 1.35,
                intensity: param_f32(params, desc, "intensity"),
                radius_px: param_f32(params, desc, "radius"),
                spread: 1.0,
                saturation: 1.1,
                tint_color: [tint[0], tint[1], tint[2]],
                tint_mix: param_f32(params, desc, "tint_mix"),
                highlight_preserve: 0.3,
                composite_mode: 1,
            })
        }
        "fx.glow.halation" => apply_halation(
            src,
            param_f32(params, desc, "threshold"),
            param_f32(params, desc, "radius"),
            param_f32(params, desc, "strength"),
        ),
        "fx.glow.light_rays" => {
            let tint = param_color(params, desc, "tint");
            apply_light_rays(
                src,
                param_vec2(params, desc, "center"),
                param_f32(params, desc, "threshold"),
                param_f32(params, desc, "length"),
                param_f32(params, desc, "brightness"),
                [tint[0], tint[1], tint[2]],
            )
        }
        "fx.glow.light_sweep" => {
            let c = param_color(params, desc, "color");
            apply_light_sweep(
                src,
                param_vec2(params, desc, "center"),
                param_f32(params, desc, "angle"),
                param_f32(params, desc, "width"),
                param_f32(params, desc, "intensity"),
                [c[0], c[1], c[2]],
            )
        }
        "fx.glow.anamorphic" => {
            let t = param_color(params, desc, "tint");
            let thresh = param_f32(params, desc, "threshold");
            let width = param_f32(params, desc, "width");
            let intensity = param_f32(params, desc, "intensity");
            let mut glow_only = apply_deep_glow(src, &DeepGlowParams {
                threshold: thresh,
                soft_knee: 0.25,
                exposure: 1.6,
                intensity,
                radius_px: 12.0,
                spread: 0.7,
                saturation: 1.2,
                tint_color: [t[0], t[1], t[2]],
                tint_mix: 0.85,
                highlight_preserve: 0.3,
                composite_mode: 2,
            });
            glow_only = directional_blur(&glow_only, 0.0, width);
            let mut out = src.clone();
            for (d, g) in out.data.iter_mut().zip(glow_only.data.iter()) {
                d[0] += g[0];
                d[1] += g[1];
                d[2] += g[2];
            }
            out
        }
        "fx.blur.gaussian" => gaussian_blur(
            src,
            param_f32(params, desc, "radius_x"),
            param_f32(params, desc, "radius_y"),
            param_bool(params, desc, "repeat_edge"),
        ),
        "fx.blur.fast_box" => box_blur(
            src,
            param_f32(params, desc, "radius").round() as i32,
            param_f32(params, desc, "iterations").round() as usize,
        ),
        "fx.blur.directional" => directional_blur(
            src,
            param_f32(params, desc, "angle"),
            param_f32(params, desc, "length"),
        ),
        "fx.blur.radial" => radial_zoom_blur(
            src,
            param_vec2(params, desc, "center"),
            param_f32(params, desc, "amount"),
            false,
        ),
        "fx.blur.zoom" => radial_zoom_blur(
            src,
            param_vec2(params, desc, "center"),
            param_f32(params, desc, "amount"),
            true,
        ),
        "fx.blur.bilateral" => bilateral_surface_blur(
            src,
            param_f32(params, desc, "radius").round() as i32,
            param_f32(params, desc, "threshold"),
        ),
        "fx.blur.channel" => channel_blur(
            src,
            param_f32(params, desc, "red"),
            param_f32(params, desc, "green"),
            param_f32(params, desc, "blue"),
            param_f32(params, desc, "alpha"),
        ),
        "fx.sharpen.unsharp" => unsharp_mask(
            src,
            param_f32(params, desc, "amount"),
            param_f32(params, desc, "radius"),
            param_f32(params, desc, "threshold"),
        ),
        "fx.sharpen.highpass" => high_pass(src, param_f32(params, desc, "radius")),
        "fx.color.brightness_contrast" => brightness_contrast(
            src,
            param_f32(params, desc, "brightness"),
            param_f32(params, desc, "contrast"),
        ),
        "fx.color.exposure" => exposure_gamma_offset(
            src,
            param_f32(params, desc, "exposure"),
            param_f32(params, desc, "offset"),
            param_f32(params, desc, "gamma"),
        ),
        "fx.color.levels" => levels_adjust(
            src,
            param_f32(params, desc, "in_black"),
            param_f32(params, desc, "in_white"),
            param_f32(params, desc, "gamma"),
            param_f32(params, desc, "out_black"),
            param_f32(params, desc, "out_white"),
        ),
        "fx.color.hue_saturation" => hue_saturation(
            src,
            param_f32(params, desc, "hue"),
            param_f32(params, desc, "saturation"),
            param_f32(params, desc, "lightness"),
        ),
        "fx.color.white_balance" => white_balance(
            src,
            param_f32(params, desc, "temperature"),
            param_f32(params, desc, "tint"),
        ),
        "fx.color.vibrance" => vibrance(src, param_f32(params, desc, "amount")),
        "fx.color.tint" => {
            let d = param_color(params, desc, "dark");
            let l = param_color(params, desc, "light");
            tint_duotone(src, [d[0], d[1], d[2]], [l[0], l[1], l[2]], param_f32(params, desc, "amount"))
        }
        "fx.color.vignette" => vignette(
            src,
            param_f32(params, desc, "amount"),
            param_f32(params, desc, "midpoint"),
            param_f32(params, desc, "feather"),
        ),
        "fx.distort.turbulent" => turbulent_displace(
            src,
            param_f32(params, desc, "amount"),
            param_f32(params, desc, "size"),
            param_f32(params, desc, "evolution"),
            param_f32(params, desc, "complexity").round() as usize,
        ),
        "fx.distort.wave" => wave_warp(
            src,
            param_f32(params, desc, "height"),
            param_f32(params, desc, "width"),
            param_f32(params, desc, "angle"),
            param_f32(params, desc, "phase"),
        ),
        "fx.distort.ripple" => ripple(
            src,
            param_vec2(params, desc, "center"),
            param_f32(params, desc, "radius"),
            param_f32(params, desc, "wavelength"),
            param_f32(params, desc, "amplitude"),
            param_f32(params, desc, "phase"),
        ),
        "fx.distort.bulge" => bulge_pinch(
            src,
            param_vec2(params, desc, "center"),
            param_f32(params, desc, "radius"),
            param_f32(params, desc, "strength"),
        ),
        "fx.distort.twirl" => twirl(
            src,
            param_vec2(params, desc, "center"),
            param_f32(params, desc, "angle"),
            param_f32(params, desc, "radius"),
        ),
        "fx.distort.lens" => lens_distortion(
            src,
            param_f32(params, desc, "k1"),
            param_f32(params, desc, "k2"),
        ),
        "fx.distort.chromatic" => chromatic_aberration(
            src,
            param_f32(params, desc, "dispersion"),
            param_vec2(params, desc, "center"),
        ),
        "fx.distort.rgb_split" => {
            let ox = param_f32(params, desc, "offset_x");
            let oy = param_f32(params, desc, "offset_y");
            rgb_split(src, [ox, oy], [-ox, -oy])
        }
        "fx.distort.glitch" => digital_glitch(
            src,
            param_f32(params, desc, "amount"),
            param_f32(params, desc, "rgb_split"),
            param_f32(params, desc, "seed"),
        ),
        "fx.distort.mirror" => mirror_offset(
            src,
            param_f32(params, desc, "offset_x"),
            param_f32(params, desc, "offset_y"),
            param_bool(params, desc, "mirror_h"),
        ),
        "fx.channel.invert" => invert_colors(src, param_bool(params, desc, "include_alpha")),
        "fx.key.chroma" => {
            let c = param_color(params, desc, "key_color");
            chroma_key(
                src,
                [c[0], c[1], c[2]],
                param_f32(params, desc, "tolerance"),
                param_f32(params, desc, "softness"),
                param_f32(params, desc, "spill_suppress"),
            )
        }
        "fx.key.luma" => luma_key(
            src,
            param_f32(params, desc, "threshold"),
            param_f32(params, desc, "tolerance"),
            param_bool(params, desc, "invert"),
        ),
        "fx.matte.choker" => simple_choker(src, param_f32(params, desc, "choke").round() as i32),
        "fx.noise.film_grain" => film_grain(
            src,
            param_f32(params, desc, "intensity"),
            param_f32(params, desc, "size"),
            param_bool(params, desc, "mono"),
            frame_index,
        ),
        "fx.noise.fractal" => fractal_noise(
            src.width,
            src.height,
            param_f32(params, desc, "scale"),
            param_f32(params, desc, "complexity").round() as usize,
            param_f32(params, desc, "contrast"),
            param_f32(params, desc, "brightness"),
            param_f32(params, desc, "evolution"),
        ),
        "fx.stylize.posterize" => posterize(src, param_f32(params, desc, "levels")),
        "fx.stylize.threshold" => threshold_fx(src, param_f32(params, desc, "level")),
        "fx.stylize.find_edges" => find_edges(
            src,
            param_bool(params, desc, "invert"),
            param_f32(params, desc, "mix"),
        ),
        "fx.stylize.emboss" => emboss(
            src,
            param_f32(params, desc, "angle"),
            param_f32(params, desc, "relief"),
            param_f32(params, desc, "contrast"),
        ),
        "fx.stylize.pixelate" => pixelate_mosaic(
            src,
            param_f32(params, desc, "block_w").round().max(1.0) as u32,
            param_f32(params, desc, "block_h").round().max(1.0) as u32,
        ),
        "fx.stylize.halftone" => halftone(src, param_f32(params, desc, "dot_size")),
        "fx.stylize.vhs" => vhs_crt(
            src,
            param_f32(params, desc, "scanlines"),
            param_f32(params, desc, "bleed"),
            param_f32(params, desc, "seed"),
        ),
        "fx.style.drop_shadow" => {
            let c = param_color(params, desc, "color");
            drop_shadow(
                src,
                [c[0], c[1], c[2]],
                param_f32(params, desc, "opacity"),
                param_f32(params, desc, "angle"),
                param_f32(params, desc, "distance"),
                param_f32(params, desc, "softness"),
            )
        }
        "fx.sim.particles" => render_particles(src, time_sec, &ParticleParams {
            seed: param_f32(params, desc, "seed").round().max(1.0) as u32,
            preset_kind: param_enum(params, desc, "kind"),
            birth_rate: param_f32(params, desc, "birth_rate"),
            lifetime_sec: param_f32(params, desc, "lifetime"),
            velocity: param_f32(params, desc, "velocity"),
            gravity: param_f32(params, desc, "gravity"),
            turbulence: param_f32(params, desc, "turbulence"),
            size_px: param_f32(params, desc, "size"),
            emitter_pos: param_vec2(params, desc, "emitter"),
            color_birth: param_color(params, desc, "color_birth"),
            color_death: param_color(params, desc, "color_death"),
            additive: param_bool(params, desc, "additive"),
            floor_bounce: 0.35,
            trail_steps: 2,
        }),
        "fx.gen.gradient_ramp" => generate_gradient_ramp(
            src.width,
            src.height,
            param_vec2(params, desc, "start"),
            param_vec2(params, desc, "end"),
            param_color(params, desc, "color_a"),
            param_color(params, desc, "color_b"),
            param_bool(params, desc, "radial"),
        ),
        "fx.gen.four_color" => generate_four_color_gradient(
            src.width,
            src.height,
            param_color(params, desc, "tl"),
            param_color(params, desc, "tr"),
            param_color(params, desc, "bl"),
            param_color(params, desc, "br"),
        ),
        "fx.gen.grid_checker" => generate_grid_checker(
            src.width,
            src.height,
            param_f32(params, desc, "cell_px"),
            param_f32(params, desc, "line_width"),
            param_color(params, desc, "color_a"),
            param_color(params, desc, "color_b"),
            param_bool(params, desc, "is_grid"),
        ),
        "fx.glow.lens_flare" => {
            let t = param_color(params, desc, "tint");
            optical_lens_flare(
                src,
                param_vec2(params, desc, "center"),
                param_f32(params, desc, "brightness"),
                param_f32(params, desc, "streak"),
                [t[0], t[1], t[2]],
                param_f32(params, desc, "ghosts"),
            )
        }
        "fx.glow.light_leak" => procedural_light_leak(
            src,
            param_f32(params, desc, "intensity"),
            param_f32(params, desc, "warmth"),
            param_f32(params, desc, "spread"),
            param_f32(params, desc, "seed"),
        ),
        "fx.glow.edge_glow" => {
            let c = param_color(params, desc, "color");
            edge_glow(
                src,
                param_f32(params, desc, "sensitivity"),
                param_f32(params, desc, "radius"),
                param_f32(params, desc, "intensity"),
                [c[0], c[1], c[2]],
            )
        }
        "fx.glow.pro_diffusion" => pro_diffusion(
            src,
            param_f32(params, desc, "mist"),
            param_f32(params, desc, "radius"),
            param_f32(params, desc, "contrast_preserve"),
        ),
        "fx.glow.light_wrap" => {
            let c = param_color(params, desc, "tint");
            light_wrap(
                src,
                param_f32(params, desc, "width"),
                param_f32(params, desc, "intensity"),
                [c[0], c[1], c[2]],
            )
        }
        "fx.blur.lens_bokeh" => lens_bokeh_blur(
            src,
            param_f32(params, desc, "radius"),
            param_f32(params, desc, "blades").round().max(3.0) as usize,
            param_f32(params, desc, "specular_boost"),
        ),
        "fx.blur.compound" => compound_variable_blur(
            src,
            param_f32(params, desc, "max_radius"),
            param_bool(params, desc, "invert"),
        ),
        "fx.blur.radial_softness" => radial_lens_softness(
            src,
            param_f32(params, desc, "clear_radius"),
            param_f32(params, desc, "blur_px"),
        ),
        "fx.sharpen.basic" => sharpen_basic(src, param_f32(params, desc, "amount")),
        "fx.sharpen.detail" => detail_enhance(
            src,
            param_f32(params, desc, "clarity"),
            param_f32(params, desc, "radius"),
        ),
        "fx.color.balance_smh" => color_balance_smh(
            src,
            [param_f32(params, desc, "sh_r"), 0.0, param_f32(params, desc, "sh_b")],
            [param_f32(params, desc, "mid_r"), 0.0, 0.0],
            [param_f32(params, desc, "hi_r"), 0.0, param_f32(params, desc, "hi_b")],
        ),
        "fx.color.channel_mixer" => channel_mixer(
            src,
            [param_f32(params, desc, "rr"), param_f32(params, desc, "rg"), 0.0],
            [0.0, param_f32(params, desc, "gg"), 0.0],
            [0.0, 0.0, param_f32(params, desc, "bb")],
        ),
        "fx.color.tritone" => {
            let s = param_color(params, desc, "shadow");
            let m = param_color(params, desc, "mid");
            let h = param_color(params, desc, "highlight");
            tritone_map(src, [s[0], s[1], s[2]], [m[0], m[1], m[2]], [h[0], h[1], h[2]], param_f32(params, desc, "blend"))
        }
        "fx.color.selective" => selective_color(
            src,
            param_f32(params, desc, "target_hue"),
            param_f32(params, desc, "range"),
            param_f32(params, desc, "shift"),
            param_f32(params, desc, "sat_boost"),
        ),
        "fx.color.shadows_highlights" => shadows_highlights(
            src,
            param_f32(params, desc, "shadow_lift"),
            param_f32(params, desc, "highlight_recover"),
        ),
        "fx.color.black_white" => monochrome_bw(
            src,
            [param_f32(params, desc, "red_w"), param_f32(params, desc, "green_w"), param_f32(params, desc, "blue_w")],
            param_f32(params, desc, "contrast"),
        ),
        "fx.color.film_look" => film_look_emulation(
            src,
            param_f32(params, desc, "strength"),
            param_f32(params, desc, "warmth"),
        ),
        "fx.color.lift_gamma_gain" => {
            let l = param_f32(params, desc, "lift");
            let g = param_f32(params, desc, "gamma");
            let gn = param_f32(params, desc, "gain");
            gamma_lift_gain(src, [l, l, l], [g, g, g], [gn, gn, gn])
        }
        "fx.distort.spherize" => spherize(
            src,
            param_vec2(params, desc, "center"),
            param_f32(params, desc, "radius"),
            param_f32(params, desc, "amount"),
        ),
        "fx.distort.polar" => polar_coordinates(
            src,
            param_f32(params, desc, "interp"),
            param_bool(params, desc, "to_polar"),
        ),
        "fx.distort.transform_2d" => transform_2d(
            src,
            param_vec2(params, desc, "offset"),
            param_f32(params, desc, "scale"),
            param_f32(params, desc, "rotation"),
            param_f32(params, desc, "opacity"),
        ),
        "fx.distort.camera_shake" => camera_shake(
            src,
            time_sec,
            param_f32(params, desc, "frequency"),
            param_f32(params, desc, "amplitude"),
            param_f32(params, desc, "rotation"),
        ),
        "fx.distort.letterbox" => letterbox_crop(
            src,
            param_f32(params, desc, "aspect"),
            param_f32(params, desc, "opacity"),
        ),
        "fx.key.unmult" => unmult_alpha(src, param_f32(params, desc, "softness")),
        "fx.channel.set_channels" => set_channels(
            src,
            param_enum(params, desc, "r_src"),
            param_enum(params, desc, "g_src"),
            param_enum(params, desc, "b_src"),
            param_enum(params, desc, "a_src"),
        ),
        "fx.channel.solid_composite" => solid_composite(
            src,
            param_color(params, desc, "bg_color"),
            param_f32(params, desc, "opacity"),
        ),
        "fx.channel.invert_matte" => invert_matte(src, param_bool(params, desc, "invert_alpha")),
        "fx.stylize.cartoon_cel" => cartoon_cel(
            src,
            param_f32(params, desc, "levels"),
            param_f32(params, desc, "edge_strength"),
        ),
        "fx.stylize.solarize" => solarize(src, param_f32(params, desc, "threshold")),
        "fx.stylize.oil_paint" => oil_paint_kuwahara(src, param_f32(params, desc, "radius").round() as i32),
        "fx.stylize.old_film" => old_film_damage(
            src,
            param_f32(params, desc, "scratches"),
            param_f32(params, desc, "dust"),
            param_f32(params, desc, "flicker"),
            frame_index,
        ),
        "fx.style.outer_glow" => {
            let c = param_color(params, desc, "color");
            outer_glow_style(src, [c[0], c[1], c[2]], param_f32(params, desc, "radius"), param_f32(params, desc, "intensity"))
        }
        "fx.style.inner_glow" => {
            let c = param_color(params, desc, "color");
            inner_glow_style(src, [c[0], c[1], c[2]], param_f32(params, desc, "radius"), param_f32(params, desc, "intensity"))
        }
        "fx.style.inner_shadow" => {
            let c = param_color(params, desc, "color");
            inner_shadow_style(
                src,
                [c[0], c[1], c[2]],
                param_f32(params, desc, "opacity"),
                param_f32(params, desc, "angle"),
                param_f32(params, desc, "distance"),
                param_f32(params, desc, "softness"),
            )
        }
        "fx.style.stroke" => {
            let c = param_color(params, desc, "color");
            alpha_stroke_style(src, [c[0], c[1], c[2]], param_f32(params, desc, "width"), param_f32(params, desc, "opacity"))
        }
        "fx.style.bevel_emboss" => bevel_emboss_style(
            src,
            param_f32(params, desc, "angle"),
            param_f32(params, desc, "depth"),
            param_f32(params, desc, "softness"),
        ),
        "fx.style.color_overlay" => {
            let c = param_color(params, desc, "color");
            color_overlay_style(src, [c[0], c[1], c[2]], param_f32(params, desc, "opacity"))
        }
        "fx.style.gradient_overlay" => {
            let ca = param_color(params, desc, "color_a");
            let cb = param_color(params, desc, "color_b");
            gradient_overlay_style(src, [ca[0], ca[1], ca[2]], [cb[0], cb[1], cb[2]], param_f32(params, desc, "angle"), param_f32(params, desc, "opacity"))
        }
        "fx.perspective.tilt" => perspective_tilt(
            src,
            param_f32(params, desc, "tilt_x"),
            param_f32(params, desc, "tilt_y"),
            param_f32(params, desc, "fov"),
        ),
        "fx.time.echo_trail" => echo_trail(
            src,
            param_f32(params, desc, "count").round().max(1.0) as usize,
            param_f32(params, desc, "decay"),
            param_vec2(params, desc, "step"),
        ),
        "fx.gen.audio_spectrum" => generate_audio_spectrum_live(
            src.width,
            src.height,
            time_sec,
            param_f32(params, desc, "bars").round() as usize,
            param_color(params, desc, "color_a"),
            param_color(params, desc, "color_b"),
            ctx.audio_window,
        ),
        "fx.gen.circle_ring" => generate_circle_ring(
            src.width,
            src.height,
            param_vec2(params, desc, "center"),
            param_f32(params, desc, "radius"),
            param_f32(params, desc, "thickness"),
            param_color(params, desc, "color"),
            param_bool(params, desc, "filled"),
        ),
        "fx.time.echo" => echo_temporal(
            src,
            ctx,
            param_f32(params, desc, "echo_time") as f64,
            param_f32(params, desc, "num_echoes").round().max(1.0) as usize,
            param_f32(params, desc, "start_intensity"),
            param_f32(params, desc, "decay"),
            param_enum(params, desc, "operator"),
        ),
        "fx.time.posterize_time" => posterize_time(src, ctx, param_f32(params, desc, "fps") as f64),
        "fx.time.time_displacement" => time_displacement(
            src,
            ctx,
            param_f32(params, desc, "max_disp") as f64,
            param_f32(params, desc, "time_res").round().max(3.0) as usize,
        ),
        "fx.time.optical_flow" => optical_flow_retime_fx(src, ctx, param_f32(params, desc, "phase")),
        "fx.distort.corner_pin" => corner_pin(
            src,
            param_vec2(params, desc, "top_left"),
            param_vec2(params, desc, "top_right"),
            param_vec2(params, desc, "bottom_left"),
            param_vec2(params, desc, "bottom_right"),
        ),
        "fx.distort.displacement_map" => {
            let map_buf = ctx.secondary_layer.and_then(|f| f(0));
            let map_ref = map_buf.as_ref().unwrap_or(src);
            displacement_map(
                src,
                map_ref,
                param_f32(params, desc, "max_h"),
                param_f32(params, desc, "max_v"),
                param_bool(params, desc, "wrap"),
            )
        }
        "fx.distort.mesh_warp" => mesh_warp(
            src,
            param_f32(params, desc, "center_pull"),
            param_f32(params, desc, "edge_bend"),
            param_f32(params, desc, "twist"),
        ),
        "fx.distort.liquify" => liquify_warp(
            src,
            param_vec2(params, desc, "center"),
            param_f32(params, desc, "radius"),
            param_f32(params, desc, "amount"),
            param_f32(params, desc, "angle"),
            param_enum(params, desc, "mode"),
        ),
        "fx.key.advanced_spill" => {
            let k = param_color(params, desc, "key_color");
            advanced_spill_suppress(
                src,
                [k[0], k[1], k[2]],
                param_f32(params, desc, "strength"),
                param_f32(params, desc, "luma_restore"),
            )
        }
        "fx.channel.set_matte" => {
            let matte_buf = ctx.secondary_layer.and_then(|f| f(0));
            let m_ref = matte_buf.as_ref().unwrap_or(src);
            set_matte(
                src,
                m_ref,
                param_bool(params, desc, "use_luma"),
                param_bool(params, desc, "invert"),
            )
        }
        "fx.channel.calculations" => {
            let second_buf = ctx.secondary_layer.and_then(|f| f(0));
            let s_ref = second_buf.as_ref().unwrap_or(src);
            let mode_idx = match param_enum(params, desc, "mode") {
                1 => 2,  // Multiply
                2 => 8,  // Screen
                3 => 11, // Overlay
                4 => 6,  // Add
                _ => 0,  // Normal
            };
            calculations_blend(src, s_ref, mode_idx, param_f32(params, desc, "opacity"))
        }
        "fx.color.hls_balance" => color_balance_hls(
            src,
            param_f32(params, desc, "hue"),
            param_f32(params, desc, "lightness"),
            param_f32(params, desc, "saturation"),
        ),
        "fx.color.curves_fx" => curves_fx(
            src,
            [
                param_f32(params, desc, "y0"),
                param_f32(params, desc, "y1"),
                param_f32(params, desc, "y2"),
                param_f32(params, desc, "y3"),
                param_f32(params, desc, "y4"),
            ],
        ),
        "fx.gen.lightning" => advanced_lightning(
            src,
            param_vec2(params, desc, "origin"),
            param_vec2(params, desc, "target"),
            param_f32(params, desc, "chaos"),
            param_f32(params, desc, "core_radius"),
            param_color(params, desc, "glow_color"),
            param_f32(params, desc, "seed").round().max(1.0) as u32,
        ),
        "fx.gen.radio_waves" => radio_waves(
            src,
            time_sec,
            param_vec2(params, desc, "center"),
            param_f32(params, desc, "frequency"),
            param_f32(params, desc, "speed"),
            param_f32(params, desc, "width"),
            param_color(params, desc, "color"),
        ),
        "fx.expr.slider"
        | "fx.expr.point"
        | "fx.expr.color"
        | "fx.expr.checkbox"
        | "fx.expr.angle" => src.clone(),
        _ => crate::ae_color_channel::evaluate(effect_id, params, desc, src, ctx)
            .or_else(|| crate::ae_blur_key_matte::evaluate(effect_id, params, desc, src, ctx))
            .or_else(|| crate::ae_distort_gen_stylize::evaluate(effect_id, params, desc, src, ctx))
            .or_else(|| crate::ae_vr_text_time::evaluate(effect_id, params, desc, src, ctx))
            .or_else(|| crate::ae_sim_3d_trans::evaluate(effect_id, params, desc, src, ctx))
            .or_else(|| crate::ae_parity_extra::evaluate(effect_id, params, desc, src, ctx))
            .unwrap_or_else(|| src.clone()),
    };
    if let Some(mask) = ctx.mask_matte {
        apply_effect_mask(src, &res, mask)
    } else {
        res
    }
}

