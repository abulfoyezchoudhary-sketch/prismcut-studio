//! Extended After Effects / EffectCraft Color Correction, Channel & Utility Effects.

use crate::color_fx::{hsl_to_rgb, rgb_to_hsl};
use crate::pro_fx::EffectEvalContext;
use crate::registry::*;
use prism_color::{blend_pixel, linear_to_srgb, srgb_to_linear, BlendMode, PixelBuffer};
use rayon::prelude::*;

pub(crate) fn register_descriptors(out: &mut Vec<EffectDescriptor>) {
    use EffectCategory::{Channel, ColorCorrection};
    out.extend([
        make_desc("fx.color.auto_color", "Auto Color", ColorCorrection,
            "Automatic contrast stretch with shadow/highlight neutrality balancing.",
            "Quickly fix color casts and contrast across washed-out shots.",
            &["auto color", "neutralize", "contrast", "balance"], false,
            vec![
                f_param("black_clip", "Black Clip", 0.005, 0.0, 0.1, 0.001, "", true, "Shadow clip fraction."),
                f_param("white_clip", "White Clip", 0.005, 0.0, 0.1, 0.001, "", true, "Highlight clip fraction."),
                f_param("snap_neutral", "Snap Neutral Midtones", 0.65, 0.0, 1.0, 0.05, "", true, "Strength of white/black point cast removal."),
                f_param("blend", "Blend with Original", 0.0, 0.0, 1.0, 0.02, "", false, "Mix back toward original frame."),
            ]),
        make_desc("fx.color.auto_contrast", "Auto Contrast", ColorCorrection,
            "Luminance histogram stretch preserving original hue relationships.",
            "Boost low-contrast footage without introducing color shifts.",
            &["auto contrast", "histogram", "stretch"], false,
            vec![
                f_param("black_clip", "Black Clip", 0.01, 0.0, 0.1, 0.002, "", true, "Low percentile clip."),
                f_param("white_clip", "White Clip", 0.01, 0.0, 0.1, 0.002, "", true, "High percentile clip."),
                f_param("blend", "Blend with Original", 0.0, 0.0, 1.0, 0.02, "", false, "Mix back original."),
            ]),
        make_desc("fx.color.auto_levels", "Auto Levels", ColorCorrection,
            "Per-channel R/G/B percentile levels normalization.",
            "Remove tint casts by normalizing R/G/B white & black points separately.",
            &["auto levels", "rgb stretch", "cast"], false,
            vec![
                f_param("black_clip", "Black Clip", 0.005, 0.0, 0.1, 0.002, "", true, "Low clip per channel."),
                f_param("white_clip", "White Clip", 0.005, 0.0, 0.1, 0.002, "", true, "High clip per channel."),
                f_param("blend", "Blend with Original", 0.0, 0.0, 1.0, 0.02, "", false, "Mix back original."),
            ]),
        make_desc("fx.color.broadcast_colors", "Broadcast Colors", ColorCorrection,
            "Rec.709/NTSC/PAL composite saturation & IRE legal limiter.",
            "Keep bright reds, yellows, and neons safe for television broadcast.",
            &["broadcast", "ire", "legal", "clamp", "gamut"], false,
            vec![
                f_param("max_ire", "Max Signal Level", 1.05, 0.8, 1.25, 0.01, "IRE", true, "Maximum legal signal amplitude."),
                e_param("method", "How to Make Color Safe", 0, vec!["Reduce Luminance", "Reduce Saturation", "Key Out Unsafe"], true, "Legalization strategy."),
            ]),
        make_desc("fx.color.neutralizer", "CC Color Neutralizer", ColorCorrection,
            "Neutralizes color casts independently across shadows, midtones, and highlights.",
            "Target tungsten shadows or cyan skies cleanly.",
            &["cc color neutralizer", "white balance", "cast", "cc"], false,
            vec![
                c_param("shadows", "Shadows Tint", [0.5, 0.5, 0.5, 1.0], true, "Sampled cast in shadows."),
                c_param("midtones", "Midtones Tint", [0.5, 0.5, 0.5, 1.0], true, "Sampled cast in midtones."),
                c_param("highlights", "Highlights Tint", [0.5, 0.5, 0.5, 1.0], false, "Sampled cast in highlights."),
                f_param("amount", "Neutralization", 0.8, 0.0, 1.5, 0.05, "", true, "Correction strength."),
            ]),
        make_desc("fx.color.offset", "CC Color Offset", ColorCorrection,
            "Additive RGB phase shift with clip or sinusoidal wrap modes.",
            "Create psychedelic RGB shifts or lift black floor linearly.",
            &["cc color offset", "phase", "offset", "cc"], false,
            vec![
                f_param("red", "Red Offset", 0.12, -1.0, 1.0, 0.01, "", true, "Red shift."),
                f_param("green", "Green Offset", 0.0, -1.0, 1.0, 0.01, "", true, "Green shift."),
                f_param("blue", "Blue Offset", -0.08, -1.0, 1.0, 0.01, "", true, "Blue shift."),
                e_param("overflow", "Overflow", 0, vec!["Wrap", "Clip", "Mirror"], false, "Out-of-range channel behavior."),
            ]),
        make_desc("fx.color.kernel", "CC Kernel", ColorCorrection,
            "Configurable 3x3 custom spatial convolution matrix with normalization and bias.",
            "Sharpen, edge-detect, emboss, or blur using mathematical kernel coefficients.",
            &["cc kernel", "convolution", "matrix", "cc"], false,
            vec![
                f_param("center", "Center Weight", 5.0, -10.0, 16.0, 0.1, "", true, "Center tap weight."),
                f_param("orth", "Cardinal Weight", -1.0, -8.0, 8.0, 0.1, "", true, "Top/Bottom/Left/Right weights."),
                f_param("diag", "Diagonal Weight", 0.0, -8.0, 8.0, 0.1, "", false, "4 diagonal corner weights."),
                f_param("divisor", "Scale Divisor", 1.0, 0.1, 16.0, 0.1, "", false, "Post-sum normalization divisor."),
                f_param("bias", "Offset Bias", 0.0, -1.0, 1.0, 0.02, "", false, "Additive post bias."),
            ]),
        make_desc("fx.color.change_to_color", "Change to Color", ColorCorrection,
            "Remaps a chosen source color range to a new target Hue, Lightness, and Saturation.",
            "Change a car, jacket, or logo color accurately across footage.",
            &["change to color", "replace color", "hsl", "recolor"], false,
            vec![
                c_param("from", "From Color", [0.85, 0.2, 0.2, 1.0], true, "Source color to replace."),
                c_param("to", "To Color", [0.2, 0.55, 0.95, 1.0], true, "Target replacement color."),
                f_param("hue_tol", "Hue Tolerance", 0.18, 0.01, 0.5, 0.01, "", true, "Allowed hue distance."),
                f_param("sat_tol", "Saturation Tolerance", 0.35, 0.01, 1.0, 0.02, "", false, "Allowed saturation spread."),
                f_param("softness", "Softness", 0.35, 0.0, 1.0, 0.02, "", false, "Mask feathering."),
            ]),
        make_desc("fx.color.color_link", "Color Link", ColorCorrection,
            "Samples palette/average color from secondary layer and matches source mood.",
            "Match title/graphic colors dynamically to underlying video.",
            &["color link", "match", "palette"], false,
            vec![
                e_param("sample_op", "Sample Mode", 0, vec!["Average", "Brightest", "Center Pixel"], true, "Sampling method."),
                f_param("opacity", "Blend Opacity", 0.65, 0.0, 1.0, 0.02, "", true, "Color link influence."),
            ]),
        make_desc("fx.color.color_stabilizer", "Color Stabilizer", ColorCorrection,
            "Locks brightness & contrast against target black/mid/white reference levels.",
            "Smooth exposure flicker on timelapse or archival shots.",
            &["color stabilizer", "deflicker", "levels"], false,
            vec![
                f_param("black_target", "Black Point Target", 0.04, 0.0, 0.4, 0.01, "", true, "Shadow anchor."),
                f_param("white_target", "White Point Target", 0.96, 0.6, 1.0, 0.01, "", true, "Highlight anchor."),
                f_param("strength", "Stabilize Strength", 0.7, 0.0, 1.0, 0.02, "", true, "Correction blend."),
            ]),
        make_desc("fx.color.colorama", "Colorama", ColorCorrection,
            "Maps pixel luminance/hue through cycling multi-stop spectral/thermal palettes.",
            "Create iridescent rainbow, thermal infrared, fire, or neon gradient colorizing.",
            &["colorama", "cycle", "palette", "rainbow", "thermal"], false,
            vec![
                e_param("palette", "Output Cycle", 0, vec!["Hue Spectrum", "Solar Fire", "Caribbean", "Neon Cyber", "Ramp Gray"], true, "Cyclic LUT palette."),
                f_param("phase", "Phase Shift", 0.0, -720.0, 720.0, 5.0, "deg", true, "Phase offset (animatable!)."),
                f_param("cycles", "Repetitions", 1.5, 0.2, 8.0, 0.1, "", true, "Palette repeats per range."),
                f_param("blend", "Mix", 0.85, 0.0, 1.0, 0.02, "", false, "Blend with original."),
            ]),
        make_desc("fx.color.equalize", "Equalize", ColorCorrection,
            "Cumulative distribution histogram equalization across tonal range.",
            "Reveal hidden shadow/midtone contrast in flat imagery.",
            &["equalize", "histogram", "contrast"], false,
            vec![f_param("amount", "Equalize Amount", 0.75, 0.0, 1.0, 0.02, "", true, "Mix with original.")]),
        make_desc("fx.color.leave_color", "Leave Color", ColorCorrection,
            "Desaturates everything except colors matching the target swatch (Pleasantville effect).",
            "Isolate one bold color (red dress, blue car) in a monochrome scene.",
            &["leave color", "color splash", "isolate", "desaturate"], false,
            vec![
                c_param("keep", "Color to Leave", [0.9, 0.18, 0.18, 1.0], true, "Preserved color."),
                f_param("tolerance", "Tolerance", 0.20, 0.01, 0.8, 0.01, "", true, "Selection radius."),
                f_param("softness", "Edge Softness", 0.25, 0.0, 1.0, 0.02, "", true, "Desaturation falloff."),
                f_param("amount", "Amount to Decolor", 1.0, 0.0, 1.0, 0.02, "", false, "Remaining background desaturation."),
            ]),
        make_desc("fx.color.levels_individual", "Levels (Individual Controls)", ColorCorrection,
            "Independent Red, Green, Blue, and Alpha Input/Gamma/Output controls.",
            "Fix individual RGB channel black lifts, gamma, and clipping.",
            &["levels individual", "rgb", "gamma", "lift"], false,
            vec![
                f_param("r_gamma", "Red Gamma", 1.0, 0.2, 4.0, 0.02, "", true, "Red midtone gamma."),
                f_param("g_gamma", "Green Gamma", 1.0, 0.2, 4.0, 0.02, "", true, "Green midtone gamma."),
                f_param("b_gamma", "Blue Gamma", 1.0, 0.2, 4.0, 0.02, "", true, "Blue midtone gamma."),
                f_param("in_black", "Input Black", 0.0, 0.0, 0.8, 0.01, "", false, "Shadow crush."),
                f_param("in_white", "Input White", 1.0, 0.2, 1.0, 0.01, "", false, "Highlight point."),
            ]),
        make_desc("fx.color.lumetri", "Lumetri Color", ColorCorrection,
            "All-in-one colorist panel: White Balance, Exposure, Contrast, Highlights/Shadows, Vibrance, Film Fade & Vignette.",
            "Primary & creative cinema grading inside one stackable effect.",
            &["lumetri", "color", "exposure", "contrast", "vibrance", "grade"], false,
            vec![
                f_param("temp", "Temperature", 0.0, -1.0, 1.0, 0.02, "", true, "Warm/Cool white balance."),
                f_param("tint", "Tint", 0.0, -1.0, 1.0, 0.02, "", true, "Green/Magenta tint."),
                f_param("exposure", "Exposure", 0.0, -4.0, 4.0, 0.05, "EV", true, "Scene exposure offset."),
                f_param("contrast", "Contrast", 0.15, -1.0, 1.0, 0.02, "", true, "S-curve contrast."),
                f_param("highlights", "Highlights", 0.0, -1.0, 1.0, 0.02, "", false, "Highlight recovery."),
                f_param("shadows", "Shadows", 0.0, -1.0, 1.0, 0.02, "", false, "Shadow lift."),
                f_param("saturation", "Saturation", 1.05, 0.0, 2.0, 0.02, "", true, "Chroma multiplier."),
                f_param("faded_film", "Faded Film", 0.0, 0.0, 1.0, 0.02, "", false, "Matte black floor lift."),
                f_param("vignette", "Vignette", 0.0, -1.0, 1.0, 0.02, "", false, "Corner darken/lighten."),
            ]),
        make_desc("fx.color.ocio_cdl", "OCIO CDL Transform", ColorCorrection,
            "ASC Color Decision List (Slope, Offset, Power, Saturation) mathematically matching ACES/OCIO pipelines.",
            "Apply standardized ASC-CDL camera looks.",
            &["ocio", "cdl", "asc", "slope", "offset", "power"], false,
            vec![
                f_param("slope", "Slope (Master)", 1.05, 0.1, 4.0, 0.02, "", true, "Gain multiplier."),
                f_param("offset", "Offset", 0.0, -0.5, 0.5, 0.005, "", true, "Shadow lift offset."),
                f_param("power", "Power (Gamma)", 1.0, 0.2, 3.0, 0.02, "", true, "Gamma exponent."),
                f_param("saturation", "Saturation", 1.0, 0.0, 2.5, 0.02, "", false, "Post CDL saturation."),
            ]),
        make_desc("fx.color.ocio_cst", "OCIO Color Space Transform", ColorCorrection,
            "Mathematically converts between Linear sRGB, Rec.709, Rec.2020, Display P3, and ACEScg.",
            "Match camera log/wide-gamut footage into linear workspace.",
            &["ocio", "cst", "color space", "rec2020", "aces", "p3"], false,
            vec![
                e_param("src_space", "Input Space", 0, vec!["Linear Rec.709", "sRGB", "Rec.2020", "Display P3", "ACEScg"], true, "Source gamut."),
                e_param("dst_space", "Output Space", 0, vec!["Linear Rec.709", "sRGB", "Rec.2020", "Display P3", "ACEScg"], true, "Destination gamut."),
            ]),
        make_desc("fx.color.ocio_display", "OCIO Display Transform", ColorCorrection,
            "Applies ACES filmic or Rec.709/sRGB display tone curve & exposure trim.",
            "Preview HDR/ACES material cleanly on standard displays.",
            &["ocio", "display", "aces", "tonemap"], false,
            vec![
                e_param("display_curve", "Display View", 0, vec!["ACES Filmic", "Rec.709 Gamma 2.4", "sRGB Piecewise"], true, "Output OETF curve."),
                f_param("exposure", "Exposure Bias", 0.0, -3.0, 3.0, 0.05, "EV", true, "Pre-transform exposure."),
            ]),
        make_desc("fx.color.ocio_file", "OCIO File Transform", ColorCorrection,
            "Applies built-in cinema transform curves (Kodak Print, LogC3, SLog3, Neon, Noir).",
            "One-click camera LUT / print emulation.",
            &["ocio", "file", "lut", "logc", "slog3"], false,
            vec![
                e_param("preset", "Transform File Preset", 0, vec!["Kodak 2383 Print", "ARRI LogC3->709", "Sony SLog3->709", "Bleach Bypass", "Golden Hour"], true, "Transform preset."),
                f_param("intensity", "Intensity", 0.85, 0.0, 1.0, 0.02, "", true, "Transform mix."),
            ]),
        make_desc("fx.color.ocio_look", "OCIO Look Transform", ColorCorrection,
            "Artistic OCIO look grade combining contrast pivot, split warmth, and film shoulder.",
            "Apply fast stylized production looks.",
            &["ocio", "look", "film", "grade"], false,
            vec![
                f_param("contrast", "Look Contrast", 1.15, 0.5, 2.0, 0.02, "", true, "Midtone contrast."),
                f_param("warmth", "Highlight Warmth", 0.15, -0.5, 0.5, 0.02, "", true, "Split tone shift."),
                f_param("intensity", "Mix", 0.8, 0.0, 1.0, 0.02, "", true, "Blend amount."),
            ]),
        make_desc("fx.color.ps_arbitrary_map", "PS Arbitrary Map", ColorCorrection,
            "Applies periodic phase/sinusoidal tone LUT mapping to RGB luminance.",
            "Solarize, invert, or create metallic chrome reflections.",
            &["ps arbitrary map", "solarize", "chrome", "curve"], false,
            vec![
                f_param("cycles", "Phase Cycles", 1.0, 0.25, 6.0, 0.1, "", true, "Periodic wave count."),
                f_param("phase", "Phase Offset", 0.0, -360.0, 360.0, 5.0, "deg", true, "Curve offset."),
                b_param("preserve_hue", "Preserve Chroma", true, false, "Keep original hue."),
            ]),
        make_desc("fx.color.photo_filter", "Photo Filter", ColorCorrection,
            "Classic optical camera glass filter (Warming 85, Cooling 80, Sepia, Deep Blue, Emerald, Custom).",
            "Add natural optical warming or cooling tint with luminance preservation.",
            &["photo filter", "warming", "cooling", "sepia", "filter"], false,
            vec![
                e_param("filter", "Filter", 0, vec!["Warming (85)", "Cooling (80)", "Sepia", "Deep Emerald", "Custom Color"], true, "Optical filter preset."),
                c_param("color", "Custom Color", [0.95, 0.55, 0.15, 1.0], false, "Custom swatch."),
                f_param("density", "Density", 0.35, 0.0, 1.0, 0.02, "", true, "Filter optical density."),
                b_param("preserve_luma", "Preserve Luminosity", true, false, "Match original brightness."),
            ]),
        make_desc("fx.color.selective_color", "Selective Color", ColorCorrection,
            "CMYK-style cyan/magenta/yellow/black shifts targeted to specific tonal hue zones.",
            "Fine-tune skin tones (Reds/Yellows), foliage (Greens), or sky blues cleanly.",
            &["selective color", "cmyk", "skin tones", "reds", "blues"], false,
            vec![
                e_param("range", "Color Range", 0, vec!["Reds", "Yellows", "Greens", "Cyans", "Blues", "Magentas", "Whites", "Neutrals", "Blacks"], true, "Targeted band."),
                f_param("cyan", "Cyan", 0.0, -1.0, 1.0, 0.02, "", true, "Cyan <-> Red shift."),
                f_param("magenta", "Magenta", 0.0, -1.0, 1.0, 0.02, "", true, "Magenta <-> Green shift."),
                f_param("yellow", "Yellow", 0.0, -1.0, 1.0, 0.02, "", true, "Yellow <-> Blue shift."),
                f_param("black", "Black", 0.0, -1.0, 1.0, 0.02, "", true, "Luminance shift."),
            ]),
        make_desc("fx.color.video_limiter", "Video Limiter", ColorCorrection,
            "Broadcast legalizer clipping/compressing luminance and chroma at target IRE.",
            "Eliminate illegal RGB excursions before delivery.",
            &["video limiter", "ire", "broadcast", "legal"], false,
            vec![
                f_param("clip_level", "Max Signal (IRE)", 1.0, 0.85, 1.09, 0.01, "", true, "Ceiling level."),
                f_param("softness", "Knee Softness", 0.12, 0.0, 0.4, 0.01, "", true, "Smooth compression knee."),
            ]),

        // === CHANNEL (7) ===
        make_desc("fx.channel.arithmetic", "Arithmetic", Channel,
            "Mathematical per-channel Add, Subtract, Multiply, Min, Max, Screen, Difference.",
            "Offset or clamp individual RGB channel intensities mathematically.",
            &["arithmetic", "channel math", "add", "multiply"], false,
            vec![
                e_param("operator", "Operator", 0, vec!["Add", "Subtract", "Multiply", "Max", "Min", "Screen"], true, "Channel operation."),
                f_param("r", "Red Value", 0.15, 0.0, 2.0, 0.02, "", true, "Red operand."),
                f_param("g", "Green Value", 0.05, 0.0, 2.0, 0.02, "", true, "Green operand."),
                f_param("b", "Blue Value", 0.0, 0.0, 2.0, 0.02, "", true, "Blue operand."),
                b_param("clip", "Clip Result Values", true, false, "Clamp within [0..1]."),
            ]),
        make_desc("fx.channel.blend", "Blend", Channel,
            "Crossfades or blends source with a secondary layer (Crossfade, Color Only, Tint Only, Darken, Lighten).",
            "Mix two layers directly inside the effects stack.",
            &["blend", "crossfade", "secondary layer"], false,
            vec![
                e_param("mode", "Mode", 0, vec!["Crossfade", "Color Only", "Tint Only", "Darken Only", "Lighten Only"], true, "Blend style."),
                f_param("mix", "Blend With Original", 0.5, 0.0, 1.0, 0.02, "", true, "Mix ratio."),
            ]),
        make_desc("fx.channel.cc_composite", "CC Composite", Channel,
            "Composites the secondary/original source over the current buffer using any blend mode.",
            "Bring crisp original highlights back over heavy blur/stylize stacks.",
            &["cc composite", "recomposite", "overlay", "cc"], false,
            vec![
                e_param("mode", "Composite Using", 0, vec!["In Front (Normal)", "Add", "Screen", "Multiply", "Overlay"], true, "Composite mode."),
                f_param("opacity", "Opacity", 0.65, 0.0, 1.0, 0.02, "", true, "Overlay weight."),
            ]),
        make_desc("fx.channel.combiner", "Channel Combiner", Channel,
            "Transforms between RGB, HLS, YUV, or packs Luminance into Alpha.",
            "Inspect YUV/HLS planes or build matte channels from luma.",
            &["channel combiner", "yuv", "hls", "matte"], false,
            vec![
                e_param("op", "From -> To", 0, vec!["RGB -> YUV", "RGB -> HLS", "Luminance -> Alpha", "Max RGB -> Alpha"], true, "Conversion mode."),
                b_param("invert", "Invert Output", false, false, "Invert result."),
            ]),
        make_desc("fx.channel.compound_arithmetic", "Compound Arithmetic", Channel,
            "Performs binary arithmetic (Add, Sub, Mul, Diff, Exclusion) against a secondary layer.",
            "Combine mattes or motion plates mathematically.",
            &["compound arithmetic", "secondary", "subtract", "difference"], false,
            vec![
                e_param("op", "Operator", 0, vec!["Add", "Subtract", "Multiply", "Difference", "Exclusion", "Screen"], true, "Dual-layer operator."),
                f_param("blend", "Blend", 0.7, 0.0, 1.0, 0.02, "", true, "Wet mix."),
            ]),
        make_desc("fx.channel.minimax", "Minimax", Channel,
            "Morphological Minimum/Maximum/Median erosion/dilation across RGB or Alpha.",
            "Erode thin pixel fringes or fatten bright speculars & masks.",
            &["minimax", "erode", "dilate", "morphological"], false,
            vec![
                e_param("op", "Operation", 1, vec!["Minimum", "Maximum", "Min then Max", "Max then Min"], true, "Morphological op."),
                f_param("radius", "Radius", 3.0, 1.0, 16.0, 1.0, "px", true, "Kernel radius."),
                e_param("channel", "Channel", 0, vec!["Color & Alpha", "Alpha Only", "Color Only"], false, "Affected channels."),
            ]),
        make_desc("fx.channel.remove_matting", "Remove Color Matting", Channel,
            "Unpremultiplies and cleans colored background halos from straight/premultiplied cutouts.",
            "Remove black/white fringes from pre-rendered CG alpha elements.",
            &["remove color matting", "unpremultiply", "defringe", "halo"], false,
            vec![c_param("bg_color", "Background Color", [0.0, 0.0, 0.0, 1.0], true, "Original matte background color.")]),

        // === UTILITY (7) ===
        make_desc("fx.util.apply_lut", "Apply Color LUT", ColorCorrection,
            "Applies one of PrismCut's 10 studio cinema 3D color LUT looks cleanly.",
            "Instant film print or camera log conversion inside any layer/clip FX stack.",
            &["apply color lut", "lut", "kodak", "logc", "slog3", "utility"], false,
            vec![
                e_param("lut", "Cinema LUT", 0, vec![
                    "Kodak 2383 Print", "Teal & Orange Cinema", "ARRI LogC3->709", "Sony SLog3->709",
                    "Bleach Bypass", "Golden Hour", "Moonlit Blue", "Cyberpunk Neon", "Noir High Contrast", "Rec.709 Neutral"
                ], true, "LUT style."),
                f_param("strength", "Strength", 0.85, 0.0, 1.0, 0.02, "", true, "LUT mix."),
            ]),
        make_desc("fx.util.cc_overbrights", "CC Overbrights", ColorCorrection,
            "Controls super-white HDR pixels (> 1.0) via clip, soft compress, or wrap.",
            "Inspect or tame hot specular HDR highlights.",
            &["cc overbrights", "hdr", "super white", "utility"], false,
            vec![
                e_param("mode", "Method", 0, vec!["Soft Compress", "Hard Clip", "Highlight Map"], true, "HDR handling."),
                f_param("threshold", "Threshold", 1.0, 0.5, 4.0, 0.05, "", true, "Overbright start."),
            ]),
        make_desc("fx.util.cineon", "Cineon Converter", ColorCorrection,
            "Kodak Cineon 10-bit Log <-> Linear density curve converter.",
            "Convert 10-bit scanned film scans between Log and Linear light.",
            &["cineon", "log", "linear", "film scan", "utility"], false,
            vec![
                e_param("mode", "Conversion", 0, vec!["Log to Linear", "Linear to Log"], true, "Direction."),
                f_param("black_pt", "95 Black Point", 95.0, 0.0, 300.0, 1.0, "", false, "10-bit black reference."),
                f_param("white_pt", "685 White Point", 685.0, 400.0, 1023.0, 1.0, "", false, "10-bit white reference."),
                f_param("gamma", "Film Gamma", 0.6, 0.2, 1.5, 0.02, "", true, "Negative density gamma."),
            ]),
        make_desc("fx.util.color_profile", "Color Profile Converter", ColorCorrection,
            "Transforms input working space gamut & transfer gamma to target color profile.",
            "Fix mismatched Wide Gamut P3 / Rec.2020 footage into Rec.709.",
            &["color profile converter", "gamut", "gamma", "utility"], false,
            vec![
                e_param("in_profile", "Input Profile", 0, vec!["sRGB", "Rec.709", "Display P3", "Rec.2020"], true, "Source profile."),
                e_param("out_profile", "Output Profile", 1, vec!["sRGB", "Rec.709", "Display P3", "Rec.2020"], true, "Destination profile."),
                b_param("linearize", "Linearize Light", false, false, "Perform linear light conversion."),
            ]),
        make_desc("fx.util.grow_bounds", "Grow Bounds", Channel,
            "Softly dilates outer edge bounds so subsequent blurs/distortions avoid clipping.",
            "Place before radial blurs or ripples on tightly cropped cutouts.",
            &["grow bounds", "expand", "padding", "utility"], false,
            vec![f_param("pixels", "Pixels", 8.0, 0.0, 64.0, 1.0, "px", true, "Bound edge expansion radius.")]),
        make_desc("fx.util.hdr_compander", "HDR Compander", ColorCorrection,
            "Compresses bright HDR values into [0..1] for 8-bit effects, then expands back.",
            "Protect HDR highlights before applying clamping effects.",
            &["hdr compander", "compress", "expand", "hdr", "utility"], false,
            vec![
                e_param("mode", "Mode", 0, vec!["Compress Range", "Expand Range"], true, "Compression or expansion pass."),
                f_param("gain", "Gain", 2.0, 0.5, 8.0, 0.1, "", true, "Dynamic range headroom."),
                f_param("gamma", "Gamma", 1.2, 0.5, 3.0, 0.05, "", false, "Midtone rolloff."),
            ]),
        make_desc("fx.util.hdr_highlight_compress", "HDR Highlight Compression", ColorCorrection,
            "Smooth shoulder roll-off compressing bright highlights cleanly into [0..1].",
            "Eliminate harsh highlight clipping on backlit footage.",
            &["hdr highlight compression", "rolloff", "highlights", "utility"], false,
            vec![f_param("amount", "Compression", 0.75, 0.0, 1.0, 0.02, "", true, "Shoulder knee compression.")]),
    ]);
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
    let out = match id {
        "fx.color.auto_color" | "fx.color.auto_contrast" | "fx.color.auto_levels" => {
            let b_clip = param_f32(params, desc, "black_clip").clamp(0.0, 0.25);
            let w_clip = param_f32(params, desc, "white_clip").clamp(0.0, 0.25);
            let blend_orig = param_f32(params, desc, "blend").clamp(0.0, 1.0);
            let mut hists = [[0u32; 256]; 4];
            let mut count = 0u64;
            for &p in &src.data {
                let (rgb, a) = to_straight_px(p);
                if a > 0.02 {
                    let y = luma709(rgb).clamp(0.0, 1.0);
                    hists[0][(rgb[0].clamp(0.0, 1.0) * 255.0).round() as usize] += 1;
                    hists[1][(rgb[1].clamp(0.0, 1.0) * 255.0).round() as usize] += 1;
                    hists[2][(rgb[2].clamp(0.0, 1.0) * 255.0).round() as usize] += 1;
                    hists[3][(y * 255.0).round() as usize] += 1;
                    count += 1;
                }
            }
            let pct = |hist: &[u32; 256], frac: f32| -> f32 {
                if count == 0 { return 0.5; }
                let target = (count as f32 * frac).round() as u64;
                let mut acc = 0u64;
                for (i, &c) in hist.iter().enumerate() {
                    acc += c as u64;
                    if acc >= target {
                        return i as f32 / 255.0;
                    }
                }
                1.0
            };
            let per_ch = id != "fx.color.auto_contrast";
            let snap = if id == "fx.color.auto_color" { param_f32(params, desc, "snap_neutral").clamp(0.0, 1.0) } else { 0.0 };
            let (lo, hi) = if per_ch {
                (
                    [pct(&hists[0], b_clip), pct(&hists[1], b_clip), pct(&hists[2], b_clip)],
                    [pct(&hists[0], 1.0 - w_clip), pct(&hists[1], 1.0 - w_clip), pct(&hists[2], 1.0 - w_clip)],
                )
            } else {
                let l0 = pct(&hists[3], b_clip);
                let l1 = pct(&hists[3], 1.0 - w_clip);
                ([l0; 3], [l1; 3])
            };
            let avg_mid = (lo[0] + lo[1] + lo[2] + hi[0] + hi[1] + hi[2]) / 6.0;
            let mut buf = PixelBuffer::new(src.width, src.height);
            buf.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
                let (rgb, a) = to_straight_px(p);
                let mut r = [0.0f32; 3];
                for c in 0..3 {
                    let span = (hi[c] - lo[c]).max(0.02);
                    let stretched = ((rgb[c] - lo[c]) / span).clamp(0.0, 1.5);
                    let ch_mid = (lo[c] + hi[c]) * 0.5;
                    let neutralized = stretched + (avg_mid - ch_mid) * snap * 0.45;
                    r[c] = (rgb[c] * blend_orig + neutralized * (1.0 - blend_orig)).clamp(0.0, 2.0);
                }
                *dst = to_premul_px(r, a);
            });
            buf
        }
        "fx.color.broadcast_colors" | "fx.color.video_limiter" => {
            let max_sig = if id == "fx.color.broadcast_colors" {
                param_f32(params, desc, "max_ire").clamp(0.5, 1.4)
            } else {
                param_f32(params, desc, "clip_level").clamp(0.5, 1.2)
            };
            let method = if id == "fx.color.broadcast_colors" { param_enum(params, desc, "method") } else { 0 };
            let soft = if id == "fx.color.video_limiter" { param_f32(params, desc, "softness") } else { 0.08 };
            let mut buf = PixelBuffer::new(src.width, src.height);
            buf.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
                let (mut rgb, mut a) = to_straight_px(p);
                let y = luma709(rgb);
                let peak = rgb[0].max(rgb[1]).max(rgb[2]);
                if peak > max_sig {
                    match method {
                        1 => {
                            let sat_scale = ((max_sig - y) / (peak - y).max(1e-4)).clamp(0.0, 1.0);
                            rgb = [y + (rgb[0] - y) * sat_scale, y + (rgb[1] - y) * sat_scale, y + (rgb[2] - y) * sat_scale];
                        }
                        2 => {
                            a = 0.0;
                        }
                        _ => {
                            let start = (max_sig - soft).max(0.0);
                            let over = peak - start;
                            let target = if soft > 1e-4 { start + soft * (over / soft).tanh() } else { max_sig };
                            let sc = target / peak.max(1e-5);
                            rgb = [rgb[0] * sc, rgb[1] * sc, rgb[2] * sc];
                        }
                    }
                }
                *dst = to_premul_px(rgb, a);
            });
            buf
        }
        "fx.color.neutralizer" => {
            let sh = param_color(params, desc, "shadows");
            let mid = param_color(params, desc, "midtones");
            let hi = param_color(params, desc, "highlights");
            let amt = param_f32(params, desc, "amount").clamp(0.0, 2.0);
            let neutral_gain = |c: [f32; 4]| -> [f32; 3] {
                let avg = ((c[0] + c[1] + c[2]) / 3.0).max(0.05);
                [avg / c[0].max(0.05), avg / c[1].max(0.05), avg / c[2].max(0.05)]
            };
            let g_sh = neutral_gain(sh);
            let g_mid = neutral_gain(mid);
            let g_hi = neutral_gain(hi);
            let mut buf = PixelBuffer::new(src.width, src.height);
            buf.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
                let (rgb, a) = to_straight_px(p);
                let l = luma709(rgb).clamp(0.0, 1.0);
                let w_sh = (1.0 - l * 2.0).clamp(0.0, 1.0);
                let w_hi = ((l - 0.5) * 2.0).clamp(0.0, 1.0);
                let w_mid = (1.0 - w_sh - w_hi).max(0.0);
                let mut r = [0.0f32; 3];
                for c in 0..3 {
                    let g = g_sh[c] * w_sh + g_mid[c] * w_mid + g_hi[c] * w_hi;
                    r[c] = rgb[c] * (1.0 + (g - 1.0) * amt);
                }
                *dst = to_premul_px(r, a);
            });
            buf
        }
        "fx.color.offset" => {
            let off = [param_f32(params, desc, "red"), param_f32(params, desc, "green"), param_f32(params, desc, "blue")];
            let mode = param_enum(params, desc, "overflow");
            let mut buf = PixelBuffer::new(src.width, src.height);
            buf.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
                let (rgb, a) = to_straight_px(p);
                let mut r = [0.0f32; 3];
                for c in 0..3 {
                    let v = rgb[c] + off[c];
                    r[c] = match mode {
                        1 => v.clamp(0.0, 1.0),
                        2 => {
                            let m = v.rem_euclid(2.0);
                            if m > 1.0 { 2.0 - m } else { m }
                        }
                        _ => v.rem_euclid(1.0),
                    };
                }
                *dst = to_premul_px(r, a);
            });
            buf
        }
        "fx.color.kernel" => {
            let cw = param_f32(params, desc, "center");
            let ow = param_f32(params, desc, "orth");
            let dw = param_f32(params, desc, "diag");
            let div = param_f32(params, desc, "divisor").abs().max(0.05);
            let bias = param_f32(params, desc, "bias");
            let mut buf = PixelBuffer::new(src.width, src.height);
            buf.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                let yi = y as i32;
                for x in 0..w {
                    let xi = x as i32;
                    let c = src.get_clamped(xi, yi);
                    let orth = [
                        src.get_clamped(xi - 1, yi),
                        src.get_clamped(xi + 1, yi),
                        src.get_clamped(xi, yi - 1),
                        src.get_clamped(xi, yi + 1),
                    ];
                    let diag = [
                        src.get_clamped(xi - 1, yi - 1),
                        src.get_clamped(xi + 1, yi - 1),
                        src.get_clamped(xi - 1, yi + 1),
                        src.get_clamped(xi + 1, yi + 1),
                    ];
                    let mut px = [0.0f32; 4];
                    for ch in 0..3 {
                        let s = c[ch] * cw
                            + (orth[0][ch] + orth[1][ch] + orth[2][ch] + orth[3][ch]) * ow
                            + (diag[0][ch] + diag[1][ch] + diag[2][ch] + diag[3][ch]) * dw;
                        px[ch] = (s / div + bias * c[3]).max(0.0);
                    }
                    px[3] = c[3];
                    row[x] = px;
                }
            });
            buf
        }
        "fx.color.change_to_color" => {
            let from = param_color(params, desc, "from");
            let to = param_color(params, desc, "to");
            let [fh, fs, fl] = rgb_to_hsl([from[0], from[1], from[2]]);
            let [_th, ts, tl] = rgb_to_hsl([to[0], to[1], to[2]]);
            let th = _th;
            let h_tol = param_f32(params, desc, "hue_tol").max(0.01);
            let s_tol = param_f32(params, desc, "sat_tol").max(0.01);
            let soft = param_f32(params, desc, "softness").clamp(0.01, 1.0);
            let mut buf = PixelBuffer::new(src.width, src.height);
            buf.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
                let (rgb, a) = to_straight_px(p);
                let [h0, s0, l0] = rgb_to_hsl(rgb);
                let mut dh = (h0 - fh).abs();
                if dh > 0.5 { dh = 1.0 - dh; }
                let ds = (s0 - fs).abs();
                let dist: f32 = ((dh / h_tol).powi(2) + (ds / s_tol).powi(2)).sqrt();
                let w_m = (1.0f32 - (dist - (1.0f32 - soft)) / soft).clamp(0.0, 1.0);
                let new_rgb = hsl_to_rgb([th, (s0 + (ts - fs) * 0.5).clamp(0.0, 1.0), (l0 + (tl - fl) * 0.25).clamp(0.0, 1.0)]);
                let r = [
                    rgb[0] + (new_rgb[0] - rgb[0]) * w_m,
                    rgb[1] + (new_rgb[1] - rgb[1]) * w_m,
                    rgb[2] + (new_rgb[2] - rgb[2]) * w_m,
                ];
                *dst = to_premul_px(r, a);
            });
            buf
        }
        "fx.color.color_link" => {
            let sec = ctx.secondary_layer.and_then(|f| f(0));
            let ref_buf = sec.as_ref().unwrap_or(src);
            let mode = param_enum(params, desc, "sample_op");
            let op = param_f32(params, desc, "opacity").clamp(0.0, 1.0);
            let sampled = match mode {
                1 => {
                    let mut best = [1.0f32, 1.0, 1.0];
                    let mut best_l = -1.0f32;
                    for &p in &ref_buf.data {
                        let (c, a) = to_straight_px(p);
                        let l = luma709(c);
                        if a > 0.1 && l > best_l { best_l = l; best = c; }
                    }
                    best
                }
                2 => to_straight_px(ref_buf.get_clamped((ref_buf.width / 2) as i32, (ref_buf.height / 2) as i32)).0,
                _ => {
                    let mut acc = [0.0f64; 3];
                    let mut n = 0.0f64;
                    for p in ref_buf.data.iter().step_by(7) {
                        let (c, a) = to_straight_px(*p);
                        if a > 0.05 { acc[0] += c[0] as f64; acc[1] += c[1] as f64; acc[2] += c[2] as f64; n += 1.0; }
                    }
                    if n > 0.0 { [(acc[0] / n) as f32, (acc[1] / n) as f32, (acc[2] / n) as f32] } else { [0.5; 3] }
                }
            };
            let mut buf = PixelBuffer::new(src.width, src.height);
            buf.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
                let (rgb, a) = to_straight_px(p);
                let l = luma709(rgb);
                let tinted = [l * sampled[0] * 1.4, l * sampled[1] * 1.4, l * sampled[2] * 1.4];
                *dst = to_premul_px([
                    rgb[0] * (1.0 - op) + tinted[0] * op,
                    rgb[1] * (1.0 - op) + tinted[1] * op,
                    rgb[2] * (1.0 - op) + tinted[2] * op,
                ], a);
            });
            buf
        }
        "fx.color.color_stabilizer" => {
            let b_tgt = param_f32(params, desc, "black_target");
            let w_tgt = param_f32(params, desc, "white_target").max(b_tgt + 0.1);
            let str_v = param_f32(params, desc, "strength").clamp(0.0, 1.0);
            let mut lsum = 0.0f64;
            let mut n = 0.0f64;
            for p in src.data.iter().step_by(5) {
                let (rgb, a) = to_straight_px(*p);
                if a > 0.05 { lsum += luma709(rgb) as f64; n += 1.0; }
            }
            let mean_l = if n > 0.0 { (lsum / n) as f32 } else { 0.5 }.max(0.05);
            let target_mid = (b_tgt + w_tgt) * 0.5;
            let gain = (target_mid / mean_l).clamp(0.35, 3.0);
            let mut buf = PixelBuffer::new(src.width, src.height);
            buf.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
                let (rgb, a) = to_straight_px(p);
                let r = [
                    rgb[0] * (1.0 + (gain - 1.0) * str_v),
                    rgb[1] * (1.0 + (gain - 1.0) * str_v),
                    rgb[2] * (1.0 + (gain - 1.0) * str_v),
                ];
                *dst = to_premul_px(r, a);
            });
            buf
        }
        "fx.color.colorama" => {
            let pal = param_enum(params, desc, "palette");
            let phase = param_f32(params, desc, "phase") / 360.0;
            let cycles = param_f32(params, desc, "cycles").max(0.1);
            let mix = param_f32(params, desc, "blend").clamp(0.0, 1.0);
            let mut buf = PixelBuffer::new(src.width, src.height);
            buf.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
                let (rgb, a) = to_straight_px(p);
                let t = (luma709(rgb) * cycles + phase).fract();
                let u = if t < 0.0 { t + 1.0 } else { t };
                let col = match pal {
                    1 => [
                        (u * 2.5).clamp(0.0, 1.0),
                        ((u - 0.2) * 2.0).clamp(0.0, 1.0),
                        ((u - 0.65) * 3.0).clamp(0.0, 1.0),
                    ],
                    2 => [
                        0.1 + 0.7 * (u * 6.283 + 1.0).sin().abs(),
                        0.3 + 0.65 * (u * 6.283 + 2.5).cos().abs(),
                        0.4 + 0.55 * (u * 3.1415).sin(),
                    ],
                    3 => hsl_to_rgb([(0.55 + u * 0.65).fract(), 0.95, 0.25 + 0.45 * u]),
                    4 => [u; 3],
                    _ => hsl_to_rgb([u, 0.92, 0.5]),
                };
                *dst = to_premul_px([
                    rgb[0] * (1.0 - mix) + col[0] * mix,
                    rgb[1] * (1.0 - mix) + col[1] * mix,
                    rgb[2] * (1.0 - mix) + col[2] * mix,
                ], a);
            });
            buf
        }
        "fx.color.equalize" => {
            let amt = param_f32(params, desc, "amount").clamp(0.0, 1.0);
            let mut hist = [0u32; 256];
            let mut total = 0u64;
            for &p in &src.data {
                let (rgb, a) = to_straight_px(p);
                if a > 0.02 {
                    let bin = (luma709(rgb).clamp(0.0, 1.0) * 255.0).round() as usize;
                    hist[bin] += 1;
                    total += 1;
                }
            }
            let mut cdf = [0.0f32; 256];
            let mut run = 0u64;
            let inv_t = 1.0 / (total.max(1) as f32);
            for i in 0..256 {
                run += hist[i] as u64;
                cdf[i] = run as f32 * inv_t;
            }
            let mut buf = PixelBuffer::new(src.width, src.height);
            buf.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
                let (rgb, a) = to_straight_px(p);
                let l = luma709(rgb).clamp(1e-4, 1.0);
                let target = cdf[(l.clamp(0.0, 1.0) * 255.0).round() as usize];
                let scale = 1.0 + ((target / l).clamp(0.25, 3.5) - 1.0) * amt;
                *dst = to_premul_px([rgb[0] * scale, rgb[1] * scale, rgb[2] * scale], a);
            });
            buf
        }
        "fx.color.leave_color" => {
            let keep = param_color(params, desc, "keep");
            let [kh, ks, _] = rgb_to_hsl([keep[0], keep[1], keep[2]]);
            let tol = param_f32(params, desc, "tolerance").max(0.01);
            let soft = param_f32(params, desc, "softness").max(0.01);
            let amt = param_f32(params, desc, "amount").clamp(0.0, 1.0);
            let mut buf = PixelBuffer::new(src.width, src.height);
            buf.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
                let (rgb, a) = to_straight_px(p);
                let [h0, s0, _] = rgb_to_hsl(rgb);
                let mut dh = (h0 - kh).abs();
                if dh > 0.5 { dh = 1.0 - dh; }
                let d: f32 = ((dh / tol).powi(2) + ((s0 - ks).abs() / (tol * 2.5)).powi(2)).sqrt();
                let keep_w = (1.0f32 - ((d - 0.7f32) / soft)).clamp(0.0, 1.0);
                let l = luma709(rgb);
                let desat_w = (1.0 - keep_w) * amt;
                *dst = to_premul_px([
                    rgb[0] + (l - rgb[0]) * desat_w,
                    rgb[1] + (l - rgb[1]) * desat_w,
                    rgb[2] + (l - rgb[2]) * desat_w,
                ], a);
            });
            buf
        }
        "fx.color.levels_individual" => {
            let rg = 1.0 / param_f32(params, desc, "r_gamma").clamp(0.1, 5.0);
            let gg = 1.0 / param_f32(params, desc, "g_gamma").clamp(0.1, 5.0);
            let bg = 1.0 / param_f32(params, desc, "b_gamma").clamp(0.1, 5.0);
            let ib = param_f32(params, desc, "in_black").clamp(0.0, 0.9);
            let iw = param_f32(params, desc, "in_white").clamp(ib + 0.05, 1.0);
            let inv_span = 1.0 / (iw - ib);
            let gammas = [rg, gg, bg];
            let mut buf = PixelBuffer::new(src.width, src.height);
            buf.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
                let (rgb, a) = to_straight_px(p);
                let r = [
                    ((rgb[0] - ib) * inv_span).max(0.0).powf(gammas[0]),
                    ((rgb[1] - ib) * inv_span).max(0.0).powf(gammas[1]),
                    ((rgb[2] - ib) * inv_span).max(0.0).powf(gammas[2]),
                ];
                *dst = to_premul_px(r, a);
            });
            buf
        }
        "fx.color.lumetri" => {
            let temp = param_f32(params, desc, "temp");
            let tint = param_f32(params, desc, "tint");
            let exp_mul = 2.0f32.powf(param_f32(params, desc, "exposure"));
            let con = param_f32(params, desc, "contrast");
            let hi = param_f32(params, desc, "highlights");
            let sh = param_f32(params, desc, "shadows");
            let sat = param_f32(params, desc, "saturation").max(0.0);
            let fade = param_f32(params, desc, "faded_film").clamp(0.0, 1.0) * 0.12;
            let vig = param_f32(params, desc, "vignette");
            let wf = src.width.max(1) as f32;
            let hf = src.height.max(1) as f32;
            let mut buf = PixelBuffer::new(src.width, src.height);
            buf.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                let ny = (y as f32 / hf - 0.5) * 2.0;
                for x in 0..w {
                    let nx = (x as f32 / wf - 0.5) * 2.0;
                    let (mut rgb, a) = to_straight_px(src.data[y * w + x]);
                    rgb[0] *= (1.0 + temp * 0.25) * exp_mul;
                    rgb[1] *= (1.0 - tint * 0.22) * exp_mul;
                    rgb[2] *= (1.0 - temp * 0.25) * exp_mul;
                    let l = luma709(rgb).clamp(0.0, 1.5);
                    let tonal = l + sh * 0.25 * (1.0 - l).max(0.0) + hi * 0.25 * (l - 0.5).max(0.0);
                    let ratio = if l > 1e-4 { (tonal / l).clamp(0.1, 4.0) } else { 1.0 };
                    for c in 0..3 {
                        let v = (rgb[c] * ratio - 0.18) * (1.0 + con * 0.65) + 0.18 + fade;
                        rgb[c] = v.max(0.0);
                    }
                    let l2 = luma709(rgb);
                    for c in 0..3 {
                        rgb[c] = (l2 + (rgb[c] - l2) * sat).max(0.0);
                    }
                    if vig.abs() > 1e-3 {
                        let d2 = nx * nx + ny * ny;
                        let vf = (1.0 - vig * d2 * 0.35).clamp(0.15, 1.8);
                        rgb[0] *= vf; rgb[1] *= vf; rgb[2] *= vf;
                    }
                    row[x] = to_premul_px(rgb, a);
                }
            });
            buf
        }
        "fx.color.ocio_cdl" => {
            let slope = param_f32(params, desc, "slope");
            let offset = param_f32(params, desc, "offset");
            let power = param_f32(params, desc, "power").clamp(0.1, 4.0);
            let sat = param_f32(params, desc, "saturation").max(0.0);
            let mut buf = PixelBuffer::new(src.width, src.height);
            buf.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
                let (rgb, a) = to_straight_px(p);
                let mut r = [
                    (rgb[0] * slope + offset).max(0.0).powf(power),
                    (rgb[1] * slope + offset).max(0.0).powf(power),
                    (rgb[2] * slope + offset).max(0.0).powf(power),
                ];
                let l = luma709(r);
                for c in 0..3 { r[c] = (l + (r[c] - l) * sat).max(0.0); }
                *dst = to_premul_px(r, a);
            });
            buf
        }
        "fx.color.ocio_cst" | "fx.color.color_profile" => {
            let src_s = if id == "fx.color.ocio_cst" { param_enum(params, desc, "src_space") } else { param_enum(params, desc, "in_profile") };
            let dst_s = if id == "fx.color.ocio_cst" { param_enum(params, desc, "dst_space") } else { param_enum(params, desc, "out_profile") };
            let mut buf = PixelBuffer::new(src.width, src.height);
            buf.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
                let (mut rgb, a) = to_straight_px(p);
                if src_s == 1 {
                    rgb = [srgb_to_linear(rgb[0]), srgb_to_linear(rgb[1]), srgb_to_linear(rgb[2])];
                } else if src_s == 2 {
                    rgb = [
                        0.6274 * rgb[0] + 0.3293 * rgb[1] + 0.0433 * rgb[2],
                        0.0691 * rgb[0] + 0.9195 * rgb[1] + 0.0114 * rgb[2],
                        0.0164 * rgb[0] + 0.0880 * rgb[1] + 0.8956 * rgb[2],
                    ];
                } else if src_s >= 3 {
                    rgb = [
                        0.8225 * rgb[0] + 0.1775 * rgb[1],
                        0.0332 * rgb[0] + 0.9668 * rgb[1],
                        0.0171 * rgb[0] + 0.0724 * rgb[1] + 0.9105 * rgb[2],
                    ];
                }
                if dst_s == 1 {
                    rgb = [linear_to_srgb(rgb[0]), linear_to_srgb(rgb[1]), linear_to_srgb(rgb[2])];
                } else if dst_s == 2 {
                    rgb = [
                        1.6605 * rgb[0] - 0.5876 * rgb[1] - 0.0729 * rgb[2],
                        -0.1246 * rgb[0] + 1.1329 * rgb[1] - 0.0083 * rgb[2],
                        -0.0182 * rgb[0] - 0.1006 * rgb[1] + 1.1187 * rgb[2],
                    ];
                } else if dst_s >= 3 {
                    rgb = [
                        1.2249 * rgb[0] - 0.2249 * rgb[1],
                        -0.0420 * rgb[0] + 1.0420 * rgb[1],
                        -0.0196 * rgb[0] - 0.0786 * rgb[1] + 1.0982 * rgb[2],
                    ];
                }
                *dst = to_premul_px([rgb[0].max(0.0), rgb[1].max(0.0), rgb[2].max(0.0)], a);
            });
            buf
        }
        "fx.color.ocio_display" => {
            let curve = param_enum(params, desc, "display_curve");
            let mul = 2.0f32.powf(param_f32(params, desc, "exposure"));
            let mut buf = PixelBuffer::new(src.width, src.height);
            buf.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
                let (rgb, a) = to_straight_px(p);
                let mut r = [0.0f32; 3];
                for c in 0..3 {
                    let x = (rgb[c] * mul).max(0.0);
                    r[c] = match curve {
                        1 => x.powf(1.0 / 2.4),
                        2 => linear_to_srgb(x),
                        _ => (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14),
                    };
                }
                *dst = to_premul_px(r, a);
            });
            buf
        }
        "fx.color.ocio_file" | "fx.color.ocio_look" | "fx.util.apply_lut" => {
            let preset = if id == "fx.color.ocio_look" {
                4
            } else {
                param_enum(params, desc, if id == "fx.util.apply_lut" { "lut" } else { "preset" })
            };
            let mix = param_f32(params, desc, if id == "fx.util.apply_lut" { "strength" } else { "intensity" }).clamp(0.0, 1.0);
            let warmth = if id == "fx.color.ocio_look" { param_f32(params, desc, "warmth") } else { 0.15 };
            let con = if id == "fx.color.ocio_look" { param_f32(params, desc, "contrast") } else { 1.15 };
            let mut buf = PixelBuffer::new(src.width, src.height);
            buf.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
                let (rgb, a) = to_straight_px(p);
                let l = luma709(rgb);
                let gr = match preset % 10 {
                    0 => [rgb[0].powf(0.92) * 1.06, rgb[1].powf(0.98), rgb[2].powf(1.08) * 0.94], // Kodak 2383
                    1 => [
                        rgb[0] + (l * 1.15 - rgb[0]) * 0.15 + (l - 0.5) * 0.12,
                        rgb[1] + 0.02 * (1.0 - l),
                        rgb[2] + (0.28 * (1.0 - l) - 0.12 * l),
                    ], // Teal & Orange
                    2 | 3 => [
                        (rgb[0] - 0.03).max(0.0).powf(0.82) * 1.12,
                        (rgb[1] - 0.03).max(0.0).powf(0.84) * 1.10,
                        (rgb[2] - 0.03).max(0.0).powf(0.85) * 1.10,
                    ], // LogC3 / SLog3
                    4 => [
                        l * 0.45 + rgb[0] * 0.55 * con + warmth * l,
                        l * 0.45 + rgb[1] * 0.55 * con,
                        l * 0.45 + rgb[2] * 0.55 * con - warmth * l,
                    ], // Bleach Bypass / Look
                    5 => [rgb[0] * 1.18 + 0.02, rgb[1] * 1.04, rgb[2] * 0.82], // Golden Hour
                    6 => [rgb[0] * 0.78, rgb[1] * 0.92, rgb[2] * 1.22 + 0.03], // Moonlit Blue
                    7 => [rgb[0] * 1.20, rgb[1] * 0.75 + 0.05, rgb[2] * 1.32], // Cyberpunk
                    8 => {
                        let bw = ((l - 0.5) * 1.45 + 0.5).clamp(0.0, 1.0);
                        [bw; 3]
                    }
                    _ => rgb,
                };
                *dst = to_premul_px([
                    (rgb[0] * (1.0 - mix) + gr[0].max(0.0) * mix),
                    (rgb[1] * (1.0 - mix) + gr[1].max(0.0) * mix),
                    (rgb[2] * (1.0 - mix) + gr[2].max(0.0) * mix),
                ], a);
            });
            buf
        }
        "fx.color.ps_arbitrary_map" => {
            let cyc = param_f32(params, desc, "cycles") * std::f32::consts::TAU;
            let ph = param_f32(params, desc, "phase").to_radians();
            let pres_hue = param_bool(params, desc, "preserve_hue");
            let mut buf = PixelBuffer::new(src.width, src.height);
            buf.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
                let (rgb, a) = to_straight_px(p);
                let r = if pres_hue {
                    let l = luma709(rgb).max(1e-4);
                    let nl = 0.5 + 0.5 * (l * cyc + ph).sin();
                    let sc = nl / l;
                    [rgb[0] * sc, rgb[1] * sc, rgb[2] * sc]
                } else {
                    [
                        0.5 + 0.5 * (rgb[0] * cyc + ph).sin(),
                        0.5 + 0.5 * (rgb[1] * cyc + ph).sin(),
                        0.5 + 0.5 * (rgb[2] * cyc + ph).sin(),
                    ]
                };
                *dst = to_premul_px(r, a);
            });
            buf
        }
        "fx.color.photo_filter" => {
            let kind = param_enum(params, desc, "filter");
            let cust = param_color(params, desc, "color");
            let dens = param_f32(params, desc, "density").clamp(0.0, 1.0);
            let pres = param_bool(params, desc, "preserve_luma");
            let tint = match kind {
                0 => [1.0, 0.58, 0.18],
                1 => [0.24, 0.55, 1.0],
                2 => [0.76, 0.56, 0.34],
                3 => [0.16, 0.72, 0.42],
                _ => [cust[0], cust[1], cust[2]],
            };
            let mut buf = PixelBuffer::new(src.width, src.height);
            buf.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
                let (rgb, a) = to_straight_px(p);
                let l0 = luma709(rgb);
                let mut r = [
                    rgb[0] * (1.0 - dens + dens * tint[0]),
                    rgb[1] * (1.0 - dens + dens * tint[1]),
                    rgb[2] * (1.0 - dens + dens * tint[2]),
                ];
                if pres {
                    let l1 = luma709(r).max(1e-5);
                    let sc = (l0 / l1).clamp(0.2, 4.0);
                    r = [r[0] * sc, r[1] * sc, r[2] * sc];
                }
                *dst = to_premul_px(r, a);
            });
            buf
        }
        "fx.color.selective_color" => {
            let range = param_enum(params, desc, "range");
            let cy = param_f32(params, desc, "cyan");
            let mg = param_f32(params, desc, "magenta");
            let yl = param_f32(params, desc, "yellow");
            let bk = param_f32(params, desc, "black");
            let mut buf = PixelBuffer::new(src.width, src.height);
            buf.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
                let (rgb, a) = to_straight_px(p);
                let [hue, sat, luma] = rgb_to_hsl(rgb);
                let target_h: f32 = match range {
                    0 => 0.0,
                    1 => 1.0 / 6.0,
                    2 => 2.0 / 6.0,
                    3 => 0.5,
                    4 => 4.0 / 6.0,
                    _ => 5.0 / 6.0,
                };
                let w_band: f32 = match range {
                    6 => ((luma - 0.5f32) * 2.0f32).clamp(0.0, 1.0),
                    7 => (1.0f32 - (luma - 0.5f32).abs() * 2.2f32).clamp(0.0, 1.0),
                    8 => ((0.5f32 - luma) * 2.0f32).clamp(0.0, 1.0),
                    _ => {
                        let mut dh = (hue - target_h).abs();
                        if dh > 0.5f32 { dh = 1.0f32 - dh; }
                        (1.0f32 - dh * 6.0f32).clamp(0.0, 1.0) * sat
                    }
                };
                let r = [
                    (rgb[0] - (cy + bk) * 0.35 * w_band).max(0.0),
                    (rgb[1] - (mg + bk) * 0.35 * w_band).max(0.0),
                    (rgb[2] - (yl + bk) * 0.35 * w_band).max(0.0),
                ];
                *dst = to_premul_px(r, a);
            });
            buf
        }
        "fx.channel.arithmetic" => {
            let op = param_enum(params, desc, "operator");
            let val = [param_f32(params, desc, "r"), param_f32(params, desc, "g"), param_f32(params, desc, "b")];
            let clip = param_bool(params, desc, "clip");
            let mut buf = PixelBuffer::new(src.width, src.height);
            buf.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
                let (rgb, a) = to_straight_px(p);
                let mut r = [0.0f32; 3];
                for c in 0..3 {
                    let v = match op {
                        1 => rgb[c] - val[c],
                        2 => rgb[c] * val[c],
                        3 => rgb[c].max(val[c]),
                        4 => rgb[c].min(val[c]),
                        5 => 1.0 - (1.0 - rgb[c]) * (1.0 - val[c]),
                        _ => rgb[c] + val[c],
                    };
                    r[c] = if clip { v.clamp(0.0, 1.0) } else { v.max(0.0) };
                }
                *dst = to_premul_px(r, a);
            });
            buf
        }
        "fx.channel.blend" | "fx.channel.cc_composite" | "fx.channel.compound_arithmetic" => {
            let sec = ctx.secondary_layer.and_then(|f| f(0));
            let sref = sec.as_ref().unwrap_or(src);
            let op_idx = if id == "fx.channel.blend" {
                param_enum(params, desc, "mode")
            } else if id == "fx.channel.cc_composite" {
                param_enum(params, desc, "mode")
            } else {
                param_enum(params, desc, "op")
            };
            let mix = param_f32(params, desc, if id == "fx.channel.cc_composite" { "opacity" } else if id == "fx.channel.blend" { "mix" } else { "blend" }).clamp(0.0, 1.0);
            let mut buf = PixelBuffer::new(src.width, src.height);
            buf.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let p0 = src.data[y * w + x];
                    let p1 = sref.get_clamped(x as i32, y as i32);
                    row[x] = if id == "fx.channel.cc_composite" {
                        let bm = match op_idx {
                            1 => BlendMode::Add,
                            2 => BlendMode::Screen,
                            3 => BlendMode::Multiply,
                            4 => BlendMode::Overlay,
                            _ => BlendMode::Normal,
                        };
                        blend_pixel(p0, p1, mix, bm, (y * w + x) as u32)
                    } else if id == "fx.channel.blend" {
                        let bm = match op_idx {
                            1 => BlendMode::Color,
                            2 => BlendMode::Hue,
                            3 => BlendMode::Darken,
                            4 => BlendMode::Lighten,
                            _ => BlendMode::Normal,
                        };
                        blend_pixel(p0, p1, mix, bm, (y * w + x) as u32)
                    } else {
                        let bm = match op_idx {
                            1 => BlendMode::Subtract,
                            2 => BlendMode::Multiply,
                            3 => BlendMode::Difference,
                            4 => BlendMode::Exclusion,
                            5 => BlendMode::Screen,
                            _ => BlendMode::Add,
                        };
                        blend_pixel(p0, p1, mix, bm, (y * w + x) as u32)
                    };
                }
            });
            buf
        }
        "fx.channel.combiner" => {
            let op = param_enum(params, desc, "op");
            let inv = param_bool(params, desc, "invert");
            let mut buf = PixelBuffer::new(src.width, src.height);
            buf.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
                let (rgb, mut a) = to_straight_px(p);
                let mut r = match op {
                    0 => {
                        let yv = luma709(rgb);
                        [yv, (rgb[2] - yv) * 0.5 + 0.5, (rgb[0] - yv) * 0.5 + 0.5]
                    }
                    1 => {
                        let [h0, s0, l0] = rgb_to_hsl(rgb);
                        [h0, l0, s0]
                    }
                    2 => {
                        a = luma709(rgb).clamp(0.0, 1.0);
                        rgb
                    }
                    _ => {
                        a = rgb[0].max(rgb[1]).max(rgb[2]).clamp(0.0, 1.0);
                        rgb
                    }
                };
                if inv {
                    r = [1.0 - r[0], 1.0 - r[1], 1.0 - r[2]];
                }
                *dst = to_premul_px(r, a);
            });
            buf
        }
        "fx.channel.minimax" => {
            let op = param_enum(params, desc, "op");
            let rad = (param_f32(params, desc, "radius").round() as i32).clamp(1, 8);
            let ch_mode = param_enum(params, desc, "channel");
            let pass = |inp: &PixelBuffer, do_max: bool| -> PixelBuffer {
                let mut o = PixelBuffer::new(inp.width, inp.height);
                o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                    let yi = y as i32;
                    for x in 0..w {
                        let xi = x as i32;
                        let c = inp.get_clamped(xi, yi);
                        let mut acc = c;
                        for dy in -rad..=rad {
                            for dx in -rad..=rad {
                                let p = inp.get_clamped(xi + dx, yi + dy);
                                for k in 0..4 {
                                    acc[k] = if do_max { acc[k].max(p[k]) } else { acc[k].min(p[k]) };
                                }
                            }
                        }
                        row[x] = match ch_mode {
                            1 => [c[0], c[1], c[2], acc[3]],
                            2 => [acc[0], acc[1], acc[2], c[3]],
                            _ => acc,
                        };
                    }
                });
                o
            };
            match op {
                0 => pass(src, false),
                1 => pass(src, true),
                2 => pass(&pass(src, false), true),
                _ => pass(&pass(src, true), false),
            }
        }
        "fx.channel.remove_matting" => {
            let bg = param_color(params, desc, "bg_color");
            let mut buf = PixelBuffer::new(src.width, src.height);
            buf.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
                let a = p[3].clamp(0.0, 1.0);
                if a <= 1e-4 {
                    *dst = [0.0; 4];
                } else {
                    let inv_a = 1.0 / a;
                    let r = [
                        ((p[0] - bg[0] * (1.0 - a)) * inv_a).clamp(0.0, 2.0),
                        ((p[1] - bg[1] * (1.0 - a)) * inv_a).clamp(0.0, 2.0),
                        ((p[2] - bg[2] * (1.0 - a)) * inv_a).clamp(0.0, 2.0),
                    ];
                    *dst = to_premul_px(r, a);
                }
            });
            buf
        }
        "fx.util.cc_overbrights" | "fx.util.hdr_highlight_compress" => {
            let mode = if id == "fx.util.cc_overbrights" { param_enum(params, desc, "mode") } else { 0 };
            let thresh = if id == "fx.util.cc_overbrights" { param_f32(params, desc, "threshold").max(0.2) } else { 1.0 - param_f32(params, desc, "amount").clamp(0.0, 0.9) * 0.7 };
            let mut buf = PixelBuffer::new(src.width, src.height);
            buf.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
                let (rgb, a) = to_straight_px(p);
                let mut r = [0.0f32; 3];
                for c in 0..3 {
                    r[c] = match mode {
                        1 => rgb[c].min(thresh),
                        2 => if rgb[c] > thresh { 1.0 } else { rgb[c] * 0.25 },
                        _ => if rgb[c] <= thresh { rgb[c] } else {
                            let over = rgb[c] - thresh;
                            thresh + over / (1.0 + over * 2.0)
                        },
                    };
                }
                *dst = to_premul_px(r, a);
            });
            buf
        }
        "fx.util.cineon" => {
            let mode = param_enum(params, desc, "mode");
            let bp = param_f32(params, desc, "black_pt") / 1023.0;
            let wp = (param_f32(params, desc, "white_pt") / 1023.0).max(bp + 0.05);
            let gm = param_f32(params, desc, "gamma").clamp(0.1, 2.0);
            let mut buf = PixelBuffer::new(src.width, src.height);
            buf.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
                let (rgb, a) = to_straight_px(p);
                let mut r = [0.0f32; 3];
                for c in 0..3 {
                    r[c] = if mode == 0 {
                        let x = ((rgb[c] - bp) / (wp - bp)).clamp(0.0, 2.0);
                        10.0f32.powf((x - 1.0) * gm * 1.5)
                    } else {
                        let logv = rgb[c].max(1e-4).log10() / (gm * 1.5) + 1.0;
                        (bp + logv * (wp - bp)).clamp(0.0, 1.5)
                    };
                }
                *dst = to_premul_px(r, a);
            });
            buf
        }
        "fx.util.grow_bounds" => {
            let px_pad = (param_f32(params, desc, "pixels").round() as i32).clamp(1, 16);
            let mut buf = PixelBuffer::new(src.width, src.height);
            buf.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                let yi = y as i32;
                for x in 0..w {
                    let c = src.get_clamped(x as i32, yi);
                    if c[3] > 0.05 {
                        row[x] = c;
                    } else {
                        let mut best = c;
                        let s = (px_pad / 2).max(1);
                        for (dx, dy) in [(-s, 0), (s, 0), (0, -s), (0, s)] {
                            let n = src.get_clamped(x as i32 + dx, yi + dy);
                            if n[3] > best[3] { best = [n[0], n[1], n[2], n[3] * 0.25]; }
                        }
                        row[x] = best;
                    }
                }
            });
            buf
        }
        "fx.util.hdr_compander" => {
            let mode = param_enum(params, desc, "mode");
            let gain = param_f32(params, desc, "gain").clamp(0.25, 16.0);
            let gm = param_f32(params, desc, "gamma").clamp(0.2, 4.0);
            let mut buf = PixelBuffer::new(src.width, src.height);
            buf.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
                let (rgb, a) = to_straight_px(p);
                let mut r = [0.0f32; 3];
                for c in 0..3 {
                    r[c] = if mode == 0 {
                        (rgb[c].max(0.0) / gain).powf(1.0 / gm).clamp(0.0, 1.0)
                    } else {
                        rgb[c].clamp(0.0, 1.0).powf(gm) * gain
                    };
                }
                *dst = to_premul_px(r, a);
            });
            buf
        }
        _ => return None,
    };
    let _ = h;
    Some(out)
}

