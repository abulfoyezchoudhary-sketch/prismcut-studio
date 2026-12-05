//! Extended After Effects / EffectCraft Distortion, Stylize, Generate & Paint Effects.

use crate::blur::gaussian_blur;
use crate::color_fx::hsl_to_rgb;
use crate::pro_fx::EffectEvalContext;
use crate::registry::*;
use prism_color::{blend_pixel, BlendMode, PixelBuffer};
use rayon::prelude::*;

pub(crate) fn register_descriptors(out: &mut Vec<EffectDescriptor>) {
    use EffectCategory::{Distortion, Generate, Stylize};
    out.extend([
        // === DISTORT (20) ===
        make_desc("fx.distort.cc_bend_it", "CC Bend It", Distortion,
            "Bends a layer along an interactive spine from Start to End points.",
            "Animate flexing limbs, swaying plants, or curved typography banners.",
            &["cc bend it", "bend", "spine", "flex", "distort"], false,
            vec![
                f_param("bend", "Bend", 35.0, -180.0, 180.0, 1.0, "deg", true, "Bend curvature angle."),
                v2_param("start", "Start", [0.5, 0.85], true, "Fixed pivot start (0..1)."),
                v2_param("end", "End", [0.5, 0.15], true, "Bending tip target (0..1)."),
                e_param("distort", "Distort Mode", 0, vec!["Extend", "Static", "Mirror", "Legal"], false, "Pre-start region behavior."),
            ]),
        make_desc("fx.distort.cc_bender", "CC Bender", Distortion,
            "Axis-aligned top/base bend deformation with classic styles (Marilyn, Boxer, Sharp, Marquee).",
            "Create rubbery character wobble or curving title cards.",
            &["cc bender", "bend", "rubber", "wobble", "distort"], false,
            vec![
                f_param("amount", "Amount", 45.0, -250.0, 250.0, 2.0, "px", true, "Peak horizontal/vertical bend displacement."),
                e_param("style", "Style", 0, vec!["Marilyn", "Boxer", "Sharp", "Marquee"], true, "Bend interpolation curve."),
                f_param("top", "Top Margin", 0.1, 0.0, 0.9, 0.02, "", true, "Top pivot line."),
                f_param("base", "Base Margin", 0.9, 0.1, 1.0, 0.02, "", true, "Base pivot line."),
            ]),
        make_desc("fx.distort.cc_blobbylize", "CC Blobbylize", Distortion,
            "Generates specular refractive glass blobs from a bump height map or luminance.",
            "Give footage a glossy embossed liquid-mercury or raised-ink feel.",
            &["cc blobbylize", "blob", "refract", "liquid", "glass"], false,
            vec![
                f_param("blobbiness", "Blobbiness", 12.0, 0.0, 40.0, 0.5, "", true, "Normal refraction strength."),
                f_param("softness", "Softness", 3.0, 0.5, 16.0, 0.25, "px", true, "Heightfield smoothness."),
                f_param("cut_away", "Cut Away", 0.05, 0.0, 0.95, 0.02, "", true, "Alpha threshold on blob base."),
                f_param("light_height", "Light Height", 0.55, 0.1, 1.0, 0.02, "", false, "Specular elevation."),
            ]),
        make_desc("fx.distort.cc_flo_motion", "CC Flo Motion", Distortion,
            "Hyperbolic inverse-distance pull/push singularity between two animated knots.",
            "Suck particles, flames, or footage smoothly into dual wormhole portals.",
            &["cc flo motion", "wormhole", "knot", "suction", "distort"], false,
            vec![
                v2_param("knot1", "Knot 1", [0.3, 0.5], true, "Primary focal knot (0..1)."),
                f_param("amount1", "Amount 1", 28.0, -100.0, 100.0, 1.0, "%", true, "Knot 1 pull/push."),
                v2_param("knot2", "Knot 2", [0.7, 0.5], true, "Secondary focal knot (0..1)."),
                f_param("amount2", "Amount 2", -12.0, -100.0, 100.0, 1.0, "%", true, "Knot 2 pull/push."),
                b_param("tile_edges", "Tile Edges", true, false, "Wrap UVs at frame borders."),
            ]),
        make_desc("fx.distort.cc_griddler", "CC Griddler", Distortion,
            "Cellular Cartesian sub-grid repeater with tile scaling, rotation, and mirror/invert flip.",
            "Turn flat textures into animated kaleidoscopic panel matrices.",
            &["cc griddler", "grid", "tile", "cellular", "distort"], false,
            vec![
                f_param("h_scale", "Horizontal Scale", 3.0, 1.0, 16.0, 0.25, "", true, "Columns across width."),
                f_param("v_scale", "Vertical Scale", 3.0, 1.0, 16.0, 0.25, "", true, "Rows across height."),
                f_param("tile_size", "Tile Fill Size", 0.88, 0.1, 1.5, 0.02, "", true, "Sub-tile coverage."),
                f_param("rotation", "Tile Rotation", 12.0, -180.0, 180.0, 1.0, "deg", true, "Per-cell inner angle."),
                b_param("invert_grid", "Invert Grid", false, false, "Draw grid gaps instead of tiles."),
            ]),
        make_desc("fx.distort.cc_lens", "CC Lens", Distortion,
            "Spherical dome lens projection capable of 180-degree convex fisheye or concave shrink.",
            "Create classic music-video fisheye transitions and globe bubbles.",
            &["cc lens", "fisheye", "sphere", "dome", "distort"], false,
            vec![
                v2_param("center", "Center", [0.5, 0.5], true, "Lens center (0..1)."),
                f_param("size", "Size", 75.0, 5.0, 300.0, 2.0, "", true, "Dome aperture radius."),
                f_param("convergence", "Convergence", -45.0, -200.0, 200.0, 2.0, "", true, "Optical dome curvature."),
            ]),
        make_desc("fx.distort.cc_page_turn", "CC Page Turn", Distortion,
            "Analytical cylindrical page curl revealing backside lighting and flipped verso art.",
            "Turn video frames, photos, or comic panels like physical glossy paper.",
            &["cc page turn", "page curl", "fold", "paper", "transition"], false,
            vec![
                v2_param("fold_pos", "Fold Position", [0.68, 0.62], true, "Current corner peel cursor (0..1)."),
                f_param("fold_dir", "Fold Direction", -35.0, -180.0, 180.0, 1.0, "deg", true, "Peel normal direction."),
                f_param("fold_radius", "Fold Radius", 0.14, 0.02, 0.5, 0.01, "", true, "Paper roll cylinder radius."),
                f_param("back_opacity", "Back Opacity", 0.85, 0.0, 1.0, 0.02, "", true, "Verso paper opacity."),
                c_param("back_tint", "Back Paper Tint", [0.85, 0.88, 0.94, 1.0], false, "Paper backside tint."),
            ]),
        make_desc("fx.distort.cc_power_pin", "CC Power Pin", Distortion,
            "Four-corner projective homography with optional Unstretch and Expansion bounds.",
            "Track billboards, laptops, and signs with extra edge bleed or perspective un-pinning.",
            &["cc power pin", "corner pin", "homography", "perspective"], false,
            vec![
                v2_param("top_left", "Top Left", [0.06, 0.08], true, "TL corner (0..1)."),
                v2_param("top_right", "Top Right", [0.94, 0.12], true, "TR corner (0..1)."),
                v2_param("bottom_left", "Bottom Left", [0.02, 0.94], true, "BL corner (0..1)."),
                v2_param("bottom_right", "Bottom Right", [0.98, 0.90], true, "BR corner (0..1)."),
                f_param("expansion", "Expansion", 0.0, -0.25, 0.5, 0.01, "", true, "Border margin expansion."),
                b_param("unstretch", "Unstretch (Invert Pin)", false, false, "Invert homography to stabilize a skewed plane."),
            ]),
        make_desc("fx.distort.cc_ripple_pulse", "CC Ripple Pulse", Distortion,
            "Traveling damped cosine pulse ring creating clean single-shockwave distortion.",
            "Trigger energetic beat pulses, superpower blasts, or sonar shockwaves.",
            &["cc ripple pulse", "shockwave", "pulse", "beat", "distort"], false,
            vec![
                v2_param("center", "Center", [0.5, 0.5], true, "Pulse epicenter (0..1)."),
                f_param("pulse_level", "Pulse Level", 0.35, 0.0, 1.0, 0.01, "", true, "Normalized wave travel radius."),
                f_param("amplitude", "Amplitude", 18.0, -80.0, 80.0, 1.0, "px", true, "Radial displacement height."),
                f_param("width", "Pulse Width", 0.14, 0.02, 0.6, 0.01, "", true, "Ring envelope thickness."),
            ]),
        make_desc("fx.distort.cc_slant", "CC Slant", Distortion,
            "Projective horizontal skew/slant anchored around a vertical floor line.",
            "Lean titles into italic motion or match ground-plane perspective.",
            &["cc slant", "skew", "italic", "shear", "distort"], false,
            vec![
                f_param("slant", "Slant", 24.0, -120.0, 120.0, 1.0, "", true, "Shear factor."),
                f_param("floor", "Floor Y", 0.85, 0.0, 1.0, 0.02, "", true, "Zero-shear vertical pivot."),
            ]),
        make_desc("fx.distort.cc_smear", "CC Smear", Distortion,
            "Localized elastic smudge pulling pixels along vector From -> To within Radius.",
            "Pull comic rubber streaks, melted painting effects, or glitch drags.",
            &["cc smear", "smudge", "stretch", "drag", "distort"], false,
            vec![
                v2_param("from", "From", [0.42, 0.5], true, "Origin anchor (0..1)."),
                v2_param("to", "To", [0.62, 0.45], true, "Dragged target (0..1)."),
                f_param("radius", "Radius", 0.35, 0.02, 1.5, 0.02, "", true, "Falloff radius."),
                f_param("reach", "Reach", 0.85, 0.0, 2.0, 0.05, "", true, "Smear elasticity."),
            ]),
        make_desc("fx.distort.cc_split", "CC Split", Distortion,
            "Opens a soft lens-like parted curtain seam between Point A and Point B.",
            "Split objects open to reveal elements underneath without sharp slicing.",
            &["cc split", "open", "curtain", "seam", "distort"], false,
            vec![
                v2_param("point_a", "Point A", [0.25, 0.5], true, "Left seam endpoint (0..1)."),
                v2_param("point_b", "Point B", [0.75, 0.5], true, "Right seam endpoint (0..1)."),
                f_param("split", "Split Opening", 0.32, 0.0, 1.0, 0.02, "", true, "Aperture gap width."),
            ]),
        make_desc("fx.distort.cc_split2", "CC Split 2", Distortion,
            "Dual independent lip parting (Split 1 & Split 2) for asymmetric elastic openings.",
            "Peel one flap wider than the opposite flap for reactive mouth/curtain openings.",
            &["cc split 2", "dual", "split", "distort"], false,
            vec![
                v2_param("point_a", "Point A", [0.25, 0.5], true, "First endpoint."),
                v2_param("point_b", "Point B", [0.75, 0.5], true, "Second endpoint."),
                f_param("split_a", "Split 1 (Top/Left)", 0.42, 0.0, 1.0, 0.02, "", true, "Side A parting."),
                f_param("split_b", "Split 2 (Bottom/Right)", 0.16, 0.0, 1.0, 0.02, "", true, "Side B parting."),
            ]),
        make_desc("fx.distort.cc_tiler", "CC Tiler", Distortion,
            "Seamless fractional & mirror zoom tiling centered anywhere on frame.",
            "Zoom cleanly out into infinite repeating video walls.",
            &["cc tiler", "tile", "zoom out", "grid", "distort"], false,
            vec![
                f_param("scale", "Scale", 0.5, 0.05, 4.0, 0.02, "", true, "Tile zoom scale."),
                v2_param("center", "Center", [0.5, 0.5], true, "Tiling origin (0..1)."),
                f_param("blend", "Blend w. Original", 0.0, 0.0, 1.0, 0.02, "", false, "Mix back original."),
            ]),
        make_desc("fx.distort.detail_upscale", "Detail-preserving Upscale", Distortion,
            "Smooth bicubic-like resize paired with directional edge-halo-free detail recovery.",
            "Scale 720p/1080p footage up cleanly while retaining crisp textures.",
            &["detail preserving upscale", "upscale", "scale", "sharpen"], false,
            vec![
                f_param("scale", "Scale %", 135.0, 50.0, 400.0, 2.0, "%", true, "Zoom scale percent."),
                f_param("detail", "Detail", 0.65, 0.0, 2.0, 0.05, "", true, "High-frequency clarity."),
                f_param("reduce_noise", "Reduce Noise", 0.25, 0.0, 1.0, 0.05, "", false, "Soften chroma grain before sharpen."),
            ]),
        make_desc("fx.distort.magnify", "Magnify", Distortion,
            "Circular/square optical magnifying loupe with edge feather, scaling, and opacity blend.",
            "Call out fine UI details, map markers, or eye highlights.",
            &["magnify", "loupe", "zoom", "circle", "distort"], false,
            vec![
                e_param("shape", "Shape", 0, vec!["Circle", "Square"], true, "Loupe mask shape."),
                v2_param("center", "Center", [0.5, 0.5], true, "Magnifier center (0..1)."),
                f_param("magnification", "Magnification", 1.85, 0.2, 6.0, 0.05, "x", true, "Optical zoom multiplier."),
                f_param("size", "Size", 0.26, 0.04, 0.9, 0.01, "", true, "Loupe normalized radius."),
                f_param("feather", "Feather", 0.03, 0.0, 0.3, 0.005, "", true, "Soft boundary width."),
            ]),
        make_desc("fx.distort.reshape", "Reshape", Distortion,
            "Smooth radial correspondence field morphing source region toward target anchor.",
            "Re-proportion shapes or create organic slime-morph frame transitions.",
            &["reshape", "morph", "correspondence", "distort"], false,
            vec![
                v2_param("src_pt", "Source Control", [0.45, 0.5], true, "Source region center (0..1)."),
                v2_param("dst_pt", "Destination Control", [0.58, 0.44], true, "Destination target center (0..1)."),
                f_param("percent", "Percent", 75.0, -100.0, 200.0, 2.0, "%", true, "Morph interpolation percentage."),
                f_param("radius", "Stiffness Radius", 0.32, 0.05, 1.2, 0.02, "", false, "RBF interpolation radius."),
            ]),
        make_desc("fx.distort.rolling_shutter", "Rolling Shutter Repair", Distortion,
            "Line-by-line scanline skew & temporal slant correction for CMOS wobble artifacts.",
            "Fix diagonal slanted vertical lines from fast handheld pans.",
            &["rolling shutter", "jello", "cmos", "stabilize"], false,
            vec![
                f_param("rate", "Rolling Shutter Rate", 35.0, -100.0, 100.0, 1.0, "%", true, "Scanline readout skew percent."),
                f_param("tilt", "Pan Tilt Compensation", 12.0, -100.0, 100.0, 1.0, "", true, "Shear curvature compensation."),
            ]),
        make_desc("fx.distort.smear", "Smear", Distortion,
            "Vector-offset directional pixel stretching inside a soft mask region.",
            "Create high-speed whip streaks from bright highlights or motion edges.",
            &["smear", "stretch", "vector", "distort"], false,
            vec![
                v2_param("center", "Mask Center", [0.5, 0.5], true, "Region anchor."),
                f_param("radius", "Mask Radius", 0.35, 0.05, 1.2, 0.02, "", true, "Influence radius."),
                f_param("reach", "Reach", 28.0, 0.0, 120.0, 1.0, "px", true, "Stretch vector magnitude."),
                f_param("angle", "Angle", 0.0, -180.0, 180.0, 2.0, "deg", true, "Smear vector direction."),
            ]),
        make_desc("fx.distort.warp", "Warp", Distortion,
            "Classic 15-preset parametric envelope warper (Arc, Arch, Bulge, Flag, Wave, Fish, Twist, Inflate...).",
            "Bend titles, badges, and layers into clean geometric envelopes without meshes.",
            &["warp", "arc", "flag", "bulge", "wave", "twist", "distort"], false,
            vec![
                e_param("style", "Warp Style", 0, vec![
                    "Arc", "Arc Lower", "Arc Upper", "Arch", "Bulge", "Shell Lower", "Shell Upper",
                    "Flag", "Wave", "Fish", "Rise", "Fisheye", "Inflate", "Squeeze", "Twist"
                ], true, "Geometric warp envelope."),
                f_param("bend", "Bend", 0.35, -1.5, 1.5, 0.02, "", true, "Primary bend amplitude."),
                f_param("h_distort", "Horizontal Distortion", 0.0, -1.0, 1.0, 0.02, "", false, "Horizontal taper."),
                f_param("v_distort", "Vertical Distortion", 0.0, -1.0, 1.0, 0.02, "", false, "Vertical taper."),
            ]),

        // === STYLIZE (17) ===
        make_desc("fx.stylize.brush_strokes", "Brush Strokes", Stylize,
            "Painterly directional oil/acrylic brush strokes aligned along image gradients.",
            "Transform live video into hand-painted textured canvas.",
            &["brush strokes", "paint", "oil", "stylize"], false,
            vec![
                f_param("angle", "Stroke Angle", 35.0, -180.0, 180.0, 2.0, "deg", true, "Base bristle direction."),
                f_param("length", "Brush Size", 7.0, 1.0, 24.0, 0.5, "px", true, "Stroke smear span."),
                f_param("density", "Stroke Density", 0.75, 0.1, 2.0, 0.05, "", true, "Edge bristle contrast."),
                f_param("randomness", "Stroke Randomness", 0.35, 0.0, 1.0, 0.05, "", false, "Jitter across bristles."),
            ]),
        make_desc("fx.stylize.cc_block_load", "CC Block Load", Stylize,
            "Retro dial-up / VHS block scanline progressive image reveal & mosaic finish.",
            "Reveal logos or HUD monitors like nostalgic block-by-block streaming decodes.",
            &["cc block load", "retro", "blocks", "scan", "stylize"], false,
            vec![
                f_param("completion", "Completion", 0.65, 0.0, 1.0, 0.02, "", true, "Scanline progress (0..1)."),
                f_param("scans", "Scans / Passes", 3.0, 1.0, 8.0, 1.0, "", true, "Resolution refinement steps."),
            ]),
        make_desc("fx.stylize.cc_burn_film", "CC Burn Film", Stylize,
            "Thermal celluloid melting blister with ember char halo and expanding alpha holes.",
            "Destroy title cards with realistic blistering film projector burns.",
            &["cc burn film", "burn", "film", "char", "fire", "stylize"], false,
            vec![
                f_param("burn", "Burn", 0.42, 0.0, 1.0, 0.01, "", true, "Celluloid burn progression."),
                f_param("scale", "Blister Scale", 42.0, 8.0, 160.0, 2.0, "px", false, "Fractal burn hole scale."),
                f_param("seed", "Random Seed", 1.0, 0.0, 99.0, 1.0, "", false, "Burn seed."),
            ]),
        make_desc("fx.stylize.cc_glass", "CC Glass", Stylize,
            "Heightmap-driven optical glass refraction & glossy Blinn-Phong specular surface.",
            "Give any graphic or transition an etched crystal/frosted glass relief.",
            &["cc glass", "glass", "refraction", "specular", "bump"], false,
            vec![
                f_param("softness", "Softness", 3.5, 0.5, 20.0, 0.5, "px", true, "Bump smoothing radius."),
                f_param("height", "Height", 22.0, -80.0, 80.0, 1.0, "", true, "Surface bump slope."),
                f_param("displacement", "Displacement", 32.0, -120.0, 120.0, 2.0, "px", true, "UV lens refraction offset."),
                f_param("light_angle", "Light Direction", -45.0, -180.0, 180.0, 2.0, "deg", false, "Specular light azimuth."),
            ]),
        make_desc("fx.stylize.cc_hextile", "CC HexTile", Stylize,
            "True hexagonal honeycomb grid tiling with Smear, Fold, Star, or Flat projection.",
            "Generate faceted gemstone mosaic tiles over live footage.",
            &["cc hextile", "hexagon", "mosaic", "honeycomb", "stylize"], false,
            vec![
                f_param("radius", "Radius", 24.0, 4.0, 160.0, 1.0, "px", true, "Hexagon cell radius."),
                f_param("rotate", "Rotate", 0.0, -180.0, 180.0, 1.0, "deg", true, "Grid orientation."),
                e_param("type", "Type", 0, vec!["Fold Hex", "Flat Center", "Smear"], true, "Hex sampling mode."),
            ]),
        make_desc("fx.stylize.cc_kaleida", "CC Kaleida", Stylize,
            "Polar kaleidoscope mirroring engine (Flower, Starlight, Wheel, Flipside, Unfold).",
            "Create symmetrical psychedelic mandalas and kinetic stage backgrounds.",
            &["cc kaleida", "kaleidoscope", "symmetry", "mandala", "stylize"], false,
            vec![
                f_param("size", "Size", 0.45, 0.05, 1.5, 0.02, "", true, "Facet zoom radius."),
                e_param("mirroring", "Mirroring", 0, vec!["Flower", "Starlight", "Wheel", "Flipside", "Fishhead", "Unfold"], true, "Reflection symmetry type."),
                f_param("rotation", "Rotation", 15.0, -360.0, 360.0, 1.0, "deg", true, "Symmetry spin."),
                v2_param("center", "Center", [0.5, 0.5], true, "Focal hub (0..1)."),
            ]),
        make_desc("fx.stylize.cc_mr_smoothie", "CC Mr. Smoothie", Stylize,
            "Edge-aware chromatic simplification smoothing blobs without blurring sharp outlines.",
            "Produce sleek liquid-paint rotoscope looks and graphic cartoon surfaces.",
            &["cc mr smoothie", "smooth", "painterly", "cartoon", "stylize"], false,
            vec![
                f_param("radius", "Smoothness Radius", 4.0, 1.0, 12.0, 0.5, "px", true, "Kernel radius."),
                f_param("threshold", "Color Lock Threshold", 0.25, 0.02, 1.0, 0.02, "", true, "Range weight cutoff."),
            ]),
        make_desc("fx.stylize.cc_plastic", "CC Plastic", Stylize,
            "Glossy molded vinyl/latex surface shading with directional specular highlights.",
            "Turn flat logos, clouds, or noise into shiny wet plastic wrap.",
            &["cc plastic", "glossy", "vinyl", "wet", "stylize"], false,
            vec![
                f_param("softness", "Softness", 3.0, 0.5, 16.0, 0.25, "px", true, "Highlight smoothness."),
                f_param("height", "Plastic Height", 18.0, 1.0, 60.0, 1.0, "", true, "Normal bevel strength."),
                f_param("diffuse", "Diffuse Level", 0.85, 0.0, 2.0, 0.05, "", false, "Base brightness."),
                f_param("spec", "Specular Intensity", 0.9, 0.0, 2.5, 0.05, "", true, "Gloss sheen brightness."),
                f_param("light_dir", "Light Direction", -40.0, -180.0, 180.0, 2.0, "deg", false, "Light azimuth."),
            ]),
        make_desc("fx.stylize.cc_repetile", "CC Repetile", Stylize,
            "Multi-mode seamless edge expansion & fold tiling (Repeat, Checker, Unfold, Random).",
            "Extend footage beyond canvas bounds symmetrically prior to lens or shake FX.",
            &["cc repetile", "tile", "mirror", "unfold", "expand"], false,
            vec![
                f_param("scale", "Tile Zoom", 2.0, 1.0, 8.0, 0.1, "", true, "Grid repetition count."),
                e_param("tiling", "Tiling", 1, vec!["Repeat", "Unfold (Mirror)", "Checker Flip H", "Brick Offset"], true, "Boundary reflection rule."),
                f_param("blend", "Blend Borders", 0.0, 0.0, 1.0, 0.02, "", false, "Blend back original."),
            ]),
        make_desc("fx.stylize.cc_threshold", "CC Threshold", Stylize,
            "Soft-feathered monochrome luminance threshold for clean ink cutouts.",
            "Produce graphic high-contrast silhouettes without jagged aliasing.",
            &["cc threshold", "threshold", "ink", "silhouette", "stylize"], false,
            vec![
                f_param("threshold", "Threshold", 0.5, 0.0, 1.0, 0.01, "", true, "Cutoff luma."),
                f_param("softness", "Softness", 0.06, 0.0, 0.5, 0.01, "", true, "Transition ramp width."),
            ]),
        make_desc("fx.stylize.cc_threshold_rgb", "CC Threshold RGB", Stylize,
            "Independent Red, Green, and Blue soft thresholds for pop-art cyanotype / Riso splits.",
            "Generate retro CMY/RGB risograph halftone and screenprint posters.",
            &["cc threshold rgb", "risograph", "pop art", "stylize"], false,
            vec![
                f_param("r_thresh", "Red Threshold", 0.5, 0.0, 1.0, 0.01, "", true, "Red cutoff."),
                f_param("g_thresh", "Green Threshold", 0.5, 0.0, 1.0, 0.01, "", true, "Green cutoff."),
                f_param("b_thresh", "Blue Threshold", 0.5, 0.0, 1.0, 0.01, "", true, "Blue cutoff."),
                f_param("softness", "Softness", 0.08, 0.0, 0.5, 0.01, "", true, "Smoothness ramp."),
            ]),
        make_desc("fx.stylize.color_emboss", "Color Emboss", Stylize,
            "Directional edge relief bas-emboss that keeps original layer color intact.",
            "Raise logos and stamped graphics without desaturating to gray.",
            &["color emboss", "relief", "stamp", "stylize"], false,
            vec![
                f_param("direction", "Direction", -45.0, -180.0, 180.0, 2.0, "deg", true, "Light slope azimuth."),
                f_param("relief", "Relief", 2.0, 0.5, 10.0, 0.25, "px", true, "Edge bevel offset."),
                f_param("contrast", "Contrast", 1.8, 0.0, 6.0, 0.1, "", true, "Slope emphasis."),
                f_param("blend", "Blend with Original", 0.0, 0.0, 1.0, 0.02, "", false, "Mix original."),
            ]),
        make_desc("fx.stylize.motion_tile", "Motion Tile", Stylize,
            "Classic AE Motion Tile: tile center, output width/height, mirror edges, and phase shift.",
            "Prepare seamless mirrored motion tiles before extreme whip-pan/shake edits.",
            &["motion tile", "mirror edges", "phase", "capcut", "stylize"], false,
            vec![
                v2_param("tile_center", "Tile Center", [0.5, 0.5], true, "Center of source tile (0..1)."),
                f_param("tile_width", "Tile Width", 0.5, 0.1, 2.0, 0.02, "", true, "Horizontal tile scale."),
                f_param("tile_height", "Tile Height", 0.5, 0.1, 2.0, 0.02, "", true, "Vertical tile scale."),
                b_param("mirror_edges", "Mirror Edges", true, true, "Reflect alternating tiles."),
                f_param("phase", "Phase", 0.0, -360.0, 360.0, 2.0, "deg", true, "Alternating row/col slide phase."),
                b_param("horiz_phase", "Horizontal Phase Shift", true, false, "Slide rows vs columns."),
            ]),
        make_desc("fx.stylize.roughen_edges", "Roughen Edges", Stylize,
            "Fractal FBM border erosion with Roughen, Spiky, Rusty, Photocopy, and Cut styles.",
            "Age clean vector titles, parchment cards, or stamp masks with organic torn borders.",
            &["roughen edges", "torn", "grunge", "fractal", "border"], false,
            vec![
                e_param("edge_type", "Edge Type", 0, vec!["Roughen", "Roughen Color", "Spiky", "Rusty", "Photocopy", "Cut"], true, "Erosion profile."),
                f_param("border", "Border", 8.0, 0.0, 60.0, 0.5, "px", true, "Edge penetration thickness."),
                f_param("sharpness", "Edge Sharpness", 0.72, 0.0, 1.0, 0.02, "", true, "Edge crispness."),
                f_param("scale", "Fractal Scale", 16.0, 4.0, 120.0, 1.0, "px", true, "Noise wavelength."),
                f_param("evolution", "Evolution", 0.0, 0.0, 3600.0, 5.0, "deg", true, "Animate torn edges."),
            ]),
        make_desc("fx.stylize.scatter", "Scatter", Stylize,
            "Spatial Monte-Carlo pixel dispersion scattering grains into dusty/frosted clouds.",
            "Dissolve solid titles into sand/frosted glass texture.",
            &["scatter", "sand", "frosted", "disperse", "stylize"], false,
            vec![
                f_param("amount", "Scatter Amount", 8.0, 0.0, 60.0, 0.5, "px", true, "Maximum offset radius."),
                e_param("grain", "Grain Direction", 0, vec!["Both", "Horizontal Only", "Vertical Only"], true, "Scattering axes."),
                b_param("randomize", "Randomize Every Frame", false, false, "Animated static scatter."),
            ]),
        make_desc("fx.stylize.strobe_light", "Strobe Light", Stylize,
            "Beats-per-second synchronized flash / invert / transparent cutout strobe modulator.",
            "Sync music-video impact hits and rave strobe flashes.",
            &["strobe light", "flash", "beat", "flicker", "stylize"], false,
            vec![
                c_param("color", "Strobe Color", [1.0, 1.0, 1.0, 1.0], true, "Flash color."),
                f_param("duration", "Strobe Duration", 0.08, 0.01, 2.0, 0.01, "s", true, "Active flash window."),
                f_param("period", "Strobe Period", 0.25, 0.04, 4.0, 0.01, "s", true, "Repeat interval."),
                f_param("blend", "Blend With Original", 0.25, 0.0, 1.0, 0.02, "", true, "Flash opacity mix."),
                e_param("op", "Strobe Operator", 0, vec!["Copy", "Add", "Screen", "Invert Frame", "Make Transparent"], true, "Operator during flash."),
            ]),
        make_desc("fx.stylize.texturize", "Texturize", Stylize,
            "Bump-lights the layer with canvas/brick/sandstone relief or a secondary texture layer.",
            "Give flat motion graphics tactile paper grain or brushed canvas depth.",
            &["texturize", "canvas", "paper", "bump", "relief"], false,
            vec![
                e_param("pattern", "Procedural Texture", 0, vec!["Woven Canvas", "Sandstone Grain", "Brushed Paper", "Secondary Layer"], true, "Bump map source."),
                f_param("contrast", "Texture Contrast", 0.75, 0.0, 3.0, 0.05, "", true, "Emboss strength."),
                f_param("light_dir", "Light Direction", -45.0, -180.0, 180.0, 2.0, "deg", false, "Light angle."),
            ]),

        // === GENERATE (16) & PAINT (1) ===
        make_desc("fx.gen.audio_waveform", "Audio Waveform", Generate,
            "Real-time PCM oscilloscope driven directly by the composition audio mix (Digital / Analog / Dots).",
            "Visualize dialogue, snare hits, or synth bass lines as animated HUD waveforms.",
            &["audio waveform", "oscilloscope", "pcm", "audio", "generate"], false,
            vec![
                e_param("style", "Display Options", 0, vec!["Analog Lines", "Digital Bars", "Analog Dots"], true, "Waveform draw mode."),
                f_param("height", "Maximum Height", 0.35, 0.05, 1.0, 0.02, "", true, "Amplitude gain."),
                f_param("thickness", "Thickness", 2.5, 1.0, 14.0, 0.5, "px", true, "Stroke width."),
                c_param("inside_color", "Inside Color", [0.35, 0.92, 1.0, 1.0], true, "Core oscilloscope color."),
                c_param("outside_color", "Outside Color", [0.15, 0.45, 1.0, 1.0], false, "Soft outer glow color."),
                b_param("composite", "Composite On Original", true, false, "Overlay on layer vs transparent."),
            ]),
        make_desc("fx.gen.beam", "Beam", Generate,
            "3D-tapered glowing energy laser segment between Start and End points animated via Time %.",
            "Fire blaster bolts, connect HUD map coordinates, or draw neon laser sweeps.",
            &["beam", "laser", "energy", "line", "generate"], false,
            vec![
                v2_param("start", "Starting Point", [0.15, 0.75], true, "Beam origin (0..1)."),
                v2_param("end", "Ending Point", [0.85, 0.25], true, "Beam target (0..1)."),
                f_param("length", "Length", 0.45, 0.02, 1.0, 0.02, "", true, "Fraction of path occupied."),
                f_param("time", "Time %", 0.5, 0.0, 1.0, 0.02, "", true, "Travel progress along path."),
                f_param("start_thick", "Starting Thickness", 6.0, 1.0, 48.0, 0.5, "px", true, "Core width at start."),
                f_param("end_thick", "Ending Thickness", 12.0, 1.0, 48.0, 0.5, "px", true, "Core width at end (3D taper)."),
                c_param("inside_color", "Inside Color", [1.0, 1.0, 1.0, 1.0], false, "Hot core color."),
                c_param("outside_color", "Outside Color", [1.0, 0.18, 0.28, 1.0], true, "Glow halo color."),
            ]),
        make_desc("fx.gen.cc_glue_gun", "CC Glue Gun", Generate,
            "Extrudes shiny dimensional silicone/neon bead trails along a curved parametric path.",
            "Draw glossy piping text borders, gel icons, or kinetic cursive highlights.",
            &["cc glue gun", "bead", "glossy", "trail", "generate"], false,
            vec![
                v2_param("point", "Cursor Position", [0.5, 0.5], true, "Bead focal center (0..1)."),
                f_param("width", "Brush Width", 14.0, 2.0, 48.0, 0.5, "px", true, "Extruded bead width."),
                f_param("length", "Stroke Progress", 0.85, 0.05, 1.0, 0.02, "", true, "Animated length reveal."),
                c_param("color", "Glue Color", [0.22, 0.85, 0.98, 1.0], true, "Bead color."),
            ]),
        make_desc("fx.gen.cc_light_burst", "CC Light Burst 2.5", Generate,
            "Zooming volumetric light rays bursting outward radially from bright highlights.",
            "Create cinematic title reveal volumetric light beams and sun shafts.",
            &["cc light burst", "god rays", "zoom rays", "volumetric", "generate"], false,
            vec![
                v2_param("center", "Center", [0.5, 0.5], true, "Burst vanish point (0..1)."),
                f_param("intensity", "Intensity", 0.95, 0.0, 3.0, 0.05, "", true, "Ray brightness."),
                f_param("ray_length", "Ray Length", 0.55, 0.05, 1.5, 0.02, "", true, "Streak extent."),
            ]),
        make_desc("fx.gen.cc_threads", "CC Threads", Generate,
            "Interlocking woven textile warp-and-weft shaded fabric pattern.",
            "Generate embroidered patches, denim weave, or woven burlap backgrounds.",
            &["cc threads", "weave", "fabric", "textile", "generate"], false,
            vec![
                f_param("scale", "Thread Spacing", 14.0, 4.0, 48.0, 1.0, "px", true, "Loom pitch."),
                f_param("thickness", "Thread Width", 0.65, 0.15, 0.95, 0.02, "", true, "Yarn fill fraction."),
                c_param("warp_color", "Warp Color", [0.85, 0.28, 0.22, 1.0], true, "Horizontal thread tint."),
                c_param("weft_color", "Weft Color", [0.22, 0.52, 0.88, 1.0], true, "Vertical thread tint."),
            ]),
        make_desc("fx.gen.cell_pattern", "Cell Pattern", Generate,
            "True Worley Voronoi cellular noise (Bubbles, Crystals, Pillow, Plates, Crystallize, Tubular).",
            "Generate swimming-pool caustics, leather pores, shattered ice crystals, or bio cells.",
            &["cell pattern", "voronoi", "worley", "crystals", "bubbles"], false,
            vec![
                e_param("pattern", "Cell Pattern", 1, vec!["Bubbles", "Crystals", "Pillow", "Plates", "Mixed Crystals", "Tubular"], true, "Worley metric style."),
                f_param("size", "Size", 38.0, 6.0, 180.0, 2.0, "px", true, "Cell grid size."),
                f_param("disperse", "Disperse", 0.85, 0.0, 1.0, 0.02, "", true, "Voronoi jitter."),
                f_param("contrast", "Contrast", 1.25, 0.1, 4.0, 0.05, "", true, "Slope gain."),
                f_param("evolution", "Evolution", 0.0, 0.0, 3600.0, 5.0, "deg", true, "Animate cell drift."),
            ]),
        make_desc("fx.gen.circle", "Circle", Generate,
            "Anti-aliased analytic circle / edge-stroke ring with feather and Invert option.",
            "Create crisp HUD reticles, spotlight irises, or animated ring transitions.",
            &["circle", "ring", "disc", "shape", "generate"], false,
            vec![
                v2_param("center", "Center", [0.5, 0.5], true, "Circle origin (0..1)."),
                f_param("radius", "Radius", 0.28, 0.01, 1.2, 0.01, "", true, "Normalized radius."),
                f_param("feather", "Feather Edge", 0.02, 0.0, 0.4, 0.005, "", true, "Soft boundary width."),
                e_param("edge", "Edge Mode", 0, vec!["Solid Disc", "Thickness Ring", "Ring w. Feather"], true, "Disc vs Ring."),
                f_param("thickness", "Thickness", 0.04, 0.002, 0.4, 0.005, "", true, "Ring stroke thickness."),
                c_param("color", "Color", [1.0, 0.88, 0.25, 1.0], true, "Fill/stroke color."),
                b_param("invert", "Invert Circle", false, false, "Invert alpha."),
            ]),
        make_desc("fx.gen.ellipse", "Ellipse", Generate,
            "Anti-aliased rotated geometric ellipse with independent Width/Height & Stroke thickness.",
            "Draw tilted orbital rings, badges, or soft oval vignettes.",
            &["ellipse", "oval", "orbit", "shape", "generate"], false,
            vec![
                v2_param("center", "Center", [0.5, 0.5], true, "Center (0..1)."),
                f_param("width", "Width", 0.36, 0.02, 1.2, 0.01, "", true, "Semi-major axis."),
                f_param("height", "Height", 0.20, 0.02, 1.2, 0.01, "", true, "Semi-minor axis."),
                f_param("thickness", "Thickness (0=Solid)", 0.03, 0.0, 0.3, 0.005, "", true, "0 for solid fill; >0 for ring."),
                f_param("softness", "Softness", 0.015, 0.0, 0.3, 0.005, "", true, "Edge feather."),
                c_param("inside_color", "Inside Color", [0.25, 0.88, 1.0, 1.0], true, "Foreground color."),
            ]),
        make_desc("fx.gen.eyedropper_fill", "Eyedropper Fill", Generate,
            "Samples average color around Sample Point and cleanly fills/blends the canvas.",
            "Create ambient backlight solids matching a tracked spot in video.",
            &["eyedropper", "sample", "fill", "ambient", "generate"], false,
            vec![
                v2_param("sample_point", "Sample Point", [0.5, 0.5], true, "Target sample coordinate (0..1)."),
                f_param("sample_radius", "Sample Radius", 8.0, 1.0, 48.0, 1.0, "px", false, "Averaging kernel."),
                f_param("blend", "Blend With Original", 0.15, 0.0, 1.0, 0.02, "", true, "Mix back source."),
            ]),
        make_desc("fx.gen.fill", "Fill", Generate,
            "Solid flat color fill respecting the source alpha matte and optional feather.",
            "Recolor white/black icons, matte cards, and typography shapes instantaneously.",
            &["fill", "solid color", "tint", "alpha", "generate"], false,
            vec![
                c_param("color", "Color", [1.0, 0.32, 0.22, 1.0], true, "Target fill color."),
                b_param("invert", "Invert Mask", false, false, "Invert matte selection."),
                f_param("opacity", "Opacity", 1.0, 0.0, 1.0, 0.02, "", true, "Fill opacity."),
            ]),
        make_desc("fx.gen.fractal", "Fractal", Generate,
            "High-precision complex Mandelbrot & Julia set fractal renderer with smooth escape bands.",
            "Render psychedelic hypnotic zooms, geometric abstract loops, and sci-fi HUD plates.",
            &["fractal", "mandelbrot", "julia", "math", "generate"], false,
            vec![
                e_param("set_type", "Equation", 0, vec!["Mandelbrot Set", "Julia Set"], true, "Complex dynamics plane."),
                v2_param("center", "Center (Re, Im)", [0.38, 0.5], true, "Pan coordinate."),
                f_param("magnification", "Zoom", 2.2, 0.2, 200.0, 0.2, "x", true, "Magnification."),
                e_param("palette", "Palette", 0, vec!["Prism Rainbow", "Thermal Gold", "Deep Ocean", "Mono Ink"], true, "Color gradient ramp."),
                f_param("blend", "Blend", 0.9, 0.0, 1.0, 0.02, "", true, "Overlay mix."),
            ]),
        make_desc("fx.gen.paint_bucket", "Paint Bucket", Generate,
            "Flood-fill connected pixels starting at Fill Point within linear color tolerance.",
            "Quickly color-fill line drawings, flat animations, or sky regions cleanly.",
            &["paint bucket", "flood fill", "color", "generate"], false,
            vec![
                v2_param("fill_point", "Fill Point", [0.5, 0.5], true, "Seed coordinate (0..1)."),
                f_param("tolerance", "Tolerance", 0.22, 0.01, 1.0, 0.01, "", true, "Color similarity cutoff."),
                c_param("color", "Color", [0.98, 0.35, 0.20, 1.0], true, "Bucket fill color."),
                f_param("opacity", "Opacity", 0.9, 0.0, 1.0, 0.02, "", true, "Fill blend opacity."),
            ]),
        make_desc("fx.gen.scribble", "Scribble", Generate,
            "Animated hand-drawn zig-zag hatching fill clipped cleanly inside layer alpha boundaries.",
            "Give flat logos and titles playful handmade marker/sketch motion.",
            &["scribble", "sketch", "hatch", "hand drawn", "generate"], false,
            vec![
                f_param("angle", "Angle", 32.0, -180.0, 180.0, 2.0, "deg", true, "Hatching direction."),
                f_param("spacing", "Spacing", 7.0, 2.0, 32.0, 0.5, "px", true, "Line pitch."),
                f_param("stroke_width", "Stroke Width", 2.5, 0.5, 12.0, 0.25, "px", true, "Marker width."),
                c_param("color", "Color", [1.0, 0.92, 0.35, 1.0], true, "Scribble ink color."),
                b_param("composite", "On Transparent", false, false, "Keep only scribble strokes vs keep original."),
            ]),
        make_desc("fx.gen.stroke", "Stroke", Generate,
            "Detects silhouette alpha contours and draws anti-aliased strokes (Reveal / On Transparent).",
            "Outline cutout logos, stickers, or masked hand-drawn paths cleanly.",
            &["stroke", "outline", "contour", "sticker", "generate"], false,
            vec![
                f_param("size", "Brush Size", 4.0, 0.5, 30.0, 0.5, "px", true, "Contour stroke width."),
                f_param("hardness", "Brush Hardness", 0.8, 0.0, 1.0, 0.02, "", true, "Edge falloff."),
                c_param("color", "Color", [1.0, 1.0, 1.0, 1.0], true, "Outline color."),
                f_param("reveal_pct", "End %", 1.0, 0.0, 1.0, 0.01, "", true, "Contour reveal completion."),
            ]),
        make_desc("fx.gen.vegas", "Vegas", Generate,
            "Animated chase segments marching smoothly along Sobel luminance/alpha contours.",
            "Create neon marquee outlines, tech scanner edges, and glowing circuit runs.",
            &["vegas", "marquee", "chase", "neon", "contours"], false,
            vec![
                f_param("segments", "Segments", 8.0, 1.0, 64.0, 1.0, "", true, "Chase pulse count."),
                f_param("length", "Length", 0.45, 0.05, 1.0, 0.02, "", true, "Pulse duty ratio."),
                f_param("width", "Width", 3.0, 1.0, 16.0, 0.5, "px", true, "Chase stroke radius."),
                f_param("rotation", "Rotation Phase", 0.0, -3600.0, 3600.0, 4.0, "deg", true, "March phase along contour."),
                c_param("color", "Color", [1.0, 0.65, 0.12, 1.0], true, "Chase neon color."),
            ]),
        make_desc("fx.gen.write_on", "Write-on", Generate,
            "Evaluates animated tapered calligraphy trail following normalized Brush Position keyframes.",
            "Draw signatures, animated arrows, and brush-stroke trails directly over clips.",
            &["write on", "calligraphy", "trail", "brush", "generate"], false,
            vec![
                v2_param("brush_pos", "Brush Position", [0.5, 0.5], true, "Keyframed brush tip (0..1)."),
                f_param("brush_size", "Brush Size", 8.0, 1.0, 40.0, 0.5, "px", true, "Calligraphy tip width."),
                f_param("hardness", "Brush Hardness", 0.85, 0.0, 1.0, 0.02, "", false, "Edge crispness."),
                f_param("length", "Stroke Length", 1.0, 0.05, 1.0, 0.02, "", true, "Normalized spiral/sweep reveal."),
                c_param("color", "Color", [0.95, 0.98, 1.0, 1.0], true, "Ink color."),
            ]),
        make_desc("fx.paint.strokes", "Paint (Vector Brush Engine)", Stylize,
            "Non-destructive procedural Brush/Clone/Eraser paint overlay layer processor.",
            "Composite expressive brush paint strokes or reveal strokes inside any FX pipeline.",
            &["paint", "brush", "clone", "eraser", "roto"], false,
            vec![
                e_param("tool", "Brush Mode", 0, vec!["Brush Overlay", "Soft Airbrush", "Chalk Texture"], true, "Stroke style."),
                f_param("radius", "Brush Size", 12.0, 1.0, 64.0, 0.5, "px", true, "Stroke diameter."),
                f_param("opacity", "Opacity", 0.85, 0.0, 1.0, 0.02, "", true, "Paint opacity."),
                c_param("color", "Brush Color", [0.18, 0.88, 0.95, 1.0], true, "Brush paint color."),
                f_param("progress", "Stroke Reveal", 0.85, 0.0, 1.0, 0.02, "", true, "Draw progress."),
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
        "fx.distort.cc_bend_it" => {
            let bend = param_f32(params, desc, "bend").to_radians();
            let st = param_vec2(params, desc, "start");
            let en = param_vec2(params, desc, "end");
            let mode = param_enum(params, desc, "distort");
            let sx0 = st[0] * wf; let sy0 = st[1] * hf;
            let ex0 = en[0] * wf; let ey0 = en[1] * hf;
            let dx = ex0 - sx0; let dy = ey0 - sy0;
            let spine_len = (dx * dx + dy * dy).sqrt().max(1.0);
            let ux = dx / spine_len; let uy = dy / spine_len;
            let nx = -uy; let ny = ux;
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let px = x as f32 - sx0; let py = y as f32 - sy0;
                    let along = px * ux + py * uy;
                    let perp = px * nx + py * ny;
                    let u = along / spine_len;
                    let t_eff = match mode {
                        1 => u.clamp(0.0, 1.0),
                        2 => u.abs(),
                        _ => u.max(0.0),
                    };
                    let theta = bend * t_eff;
                    let (stheta, ctheta) = theta.sin_cos();
                    let curve_shift = (1.0 - ctheta) * spine_len * 0.45 * bend.signum();
                    let rx = sx0 + ux * (along - curve_shift * stheta.abs()) + nx * (perp - bend.sin() * t_eff * t_eff * spine_len * 0.35);
                    let ry = sy0 + uy * (along - curve_shift * stheta.abs()) + ny * (perp - bend.sin() * t_eff * t_eff * spine_len * 0.35);
                    row[x] = src.sample_bilinear(rx, ry, false);
                }
            });
            o
        }
        "fx.distort.cc_bender" => {
            let amt = param_f32(params, desc, "amount");
            let style = param_enum(params, desc, "style");
            let top = param_f32(params, desc, "top");
            let base = param_f32(params, desc, "base").max(top + 0.05);
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                let ny = y as f32 / hf;
                let t = ((base - ny) / (base - top)).clamp(0.0, 1.0);
                let shift = match style {
                    1 => t * (1.0 - t) * 4.0 * amt,
                    2 => t * amt,
                    3 => (t * std::f32::consts::PI).sin() * amt,
                    _ => t * t * amt,
                };
                for x in 0..w {
                    row[x] = src.sample_bilinear(x as f32 - shift, y as f32, false);
                }
            });
            o
        }
        "fx.distort.cc_blobbylize" => {
            let blob = param_f32(params, desc, "blobbiness");
            let soft = param_f32(params, desc, "softness").max(0.5);
            let cut = param_f32(params, desc, "cut_away").clamp(0.0, 0.99);
            let lh = param_f32(params, desc, "light_height");
            let smooth = gaussian_blur(src, soft, soft, true);
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let c0 = smooth.get_clamped(x as i32, y as i32);
                    let hl = luma709([c0[0], c0[1], c0[2]]);
                    if hl < cut {
                        row[x] = [0.0; 4];
                        continue;
                    }
                    let hx = luma709([smooth.get_clamped(x as i32 + 1, y as i32)[0], smooth.get_clamped(x as i32 + 1, y as i32)[1], smooth.get_clamped(x as i32 + 1, y as i32)[2]]) - hl;
                    let hy = luma709([smooth.get_clamped(x as i32, y as i32 + 1)[0], smooth.get_clamped(x as i32, y as i32 + 1)[1], smooth.get_clamped(x as i32, y as i32 + 1)[2]]) - hl;
                    let s = src.sample_bilinear(x as f32 - hx * blob, y as f32 - hy * blob, true);
                    let spec = ((-hx - hy * lh) * blob * 0.12).clamp(0.0, 1.0).powi(3) * 0.7;
                    let a_m = ((hl - cut) / 0.08).clamp(0.0, 1.0) * s[3];
                    row[x] = [(s[0] + spec * a_m), (s[1] + spec * a_m), (s[2] + spec * a_m), a_m];
                }
            });
            o
        }
        "fx.distort.cc_flo_motion" => {
            let k1 = param_vec2(params, desc, "knot1");
            let a1 = param_f32(params, desc, "amount1") * 0.01;
            let k2 = param_vec2(params, desc, "knot2");
            let a2 = param_f32(params, desc, "amount2") * 0.01;
            let tile = param_bool(params, desc, "tile_edges");
            let k1x = k1[0] * wf; let k1y = k1[1] * hf;
            let k2x = k2[0] * wf; let k2y = k2[1] * hf;
            let norm_r = (wf * wf + hf * hf).sqrt() * 0.25;
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let fx = x as f32; let fy = y as f32;
                    let d1x = fx - k1x; let d1y = fy - k1y;
                    let r1 = (d1x * d1x + d1y * d1y).sqrt().max(2.0);
                    let f1 = a1 * norm_r / r1;
                    let d2x = fx - k2x; let d2y = fy - k2y;
                    let r2 = (d2x * d2x + d2y * d2y).sqrt().max(2.0);
                    let f2 = a2 * norm_r / r2;
                    let mut sx = fx + d1x * f1 + d2x * f2;
                    let mut sy = fy + d1y * f1 + d2y * f2;
                    if tile {
                        sx = sx.rem_euclid(wf);
                        sy = sy.rem_euclid(hf);
                    }
                    row[x] = src.sample_bilinear(sx, sy, tile);
                }
            });
            o
        }
        "fx.distort.cc_griddler" => {
            let hs = param_f32(params, desc, "h_scale").max(1.0);
            let vs = param_f32(params, desc, "v_scale").max(1.0);
            let tsz = param_f32(params, desc, "tile_size").max(0.05);
            let ang = param_f32(params, desc, "rotation").to_radians();
            let inv_g = param_bool(params, desc, "invert_grid");
            let (sa, ca) = ang.sin_cos();
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                let ny = (y as f32 / hf) * vs;
                let cy = ny.fract() - 0.5;
                for x in 0..w {
                    let nx = (x as f32 / wf) * hs;
                    let cx = nx.fract() - 0.5;
                    let rx = (cx * ca - cy * sa) / tsz + 0.5;
                    let ry = (cx * sa + cy * ca) / tsz + 0.5;
                    let inside = rx >= 0.0 && rx <= 1.0 && ry >= 0.0 && ry <= 1.0;
                    if inside ^ inv_g {
                        row[x] = src.sample_bilinear(rx.clamp(0.0, 1.0) * wf, ry.clamp(0.0, 1.0) * hf, true);
                    } else {
                        row[x] = [0.0; 4];
                    }
                }
            });
            o
        }
        "fx.distort.cc_lens" => {
            let ctr = param_vec2(params, desc, "center");
            let sz = (param_f32(params, desc, "size") / 100.0).max(0.05);
            let conv = param_f32(params, desc, "convergence") / 100.0;
            let cx = ctr[0] * wf; let cy = ctr[1] * hf;
            let rad = wf.min(hf) * sz;
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let dx = x as f32 - cx; let dy = y as f32 - cy;
                    let r = (dx * dx + dy * dy).sqrt();
                    let rn = r / rad.max(1.0);
                    if rn > 1.35 && conv < 0.0 {
                        row[x] = [0.0; 4];
                    } else {
                        let k = 1.0 + conv * (rn * rn);
                        row[x] = src.sample_bilinear(cx + dx * k, cy + dy * k, false);
                    }
                }
            });
            o
        }
        "fx.distort.cc_page_turn" => {
            let fp = param_vec2(params, desc, "fold_pos");
            let dir = param_f32(params, desc, "fold_dir").to_radians();
            let rad = (param_f32(params, desc, "fold_radius") * wf.min(hf)).max(6.0);
            let b_op = param_f32(params, desc, "back_opacity").clamp(0.0, 1.0);
            let bt = param_color(params, desc, "back_tint");
            let fx0 = fp[0] * wf; let fy0 = fp[1] * hf;
            let (sn, cs) = dir.sin_cos();
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let dx = x as f32 - fx0; let dy = y as f32 - fy0;
                    // Signed distance from fold line along fold normal (positive = already peeled past fold)
                    let d = dx * cs + dy * sn;
                    if d > rad {
                        // Empty peeled corner area (behind folded page)
                        row[x] = [0.0; 4];
                    } else if d >= -rad {
                        // On the curled paper cylinder
                        let alpha_c = (d / rad).clamp(-1.0, 1.0).asin();
                        let arc_past = std::f32::consts::FRAC_PI_2 - alpha_c;
                        let unfold_d = arc_past * rad;
                        let shade = 0.68 + 0.35 * alpha_c.cos();
                        if d >= 0.0 {
                            // Front curl wrap
                            let sx = x as f32 - cs * (d - unfold_d);
                            let sy = y as f32 - sn * (d - unfold_d);
                            let s = src.sample_bilinear(sx, sy, false);
                            row[x] = [s[0] * shade, s[1] * shade, s[2] * shade, s[3]];
                        } else {
                            // Backside curl (check rolled back-page vs base page)
                            let sx = x as f32 + cs * (rad * std::f32::consts::PI - unfold_d);
                            let sy = y as f32 + sn * (rad * std::f32::consts::PI - unfold_d);
                            if sx >= 0.0 && sx < wf && sy >= 0.0 && sy < hf {
                                let s = src.sample_bilinear(sx, sy, false);
                                let b = [s[0] * bt[0] * shade, s[1] * bt[1] * shade, s[2] * bt[2] * shade, s[3] * b_op];
                                let base = src.sample_bilinear(x as f32, y as f32, false);
                                row[x] = blend_pixel(base, b, b_op, BlendMode::Normal, (y * w + x) as u32);
                            } else {
                                row[x] = src.get_clamped(x as i32, y as i32);
                            }
                        }
                    } else {
                        // Reflected backside flap lying past cylinder vs flat foreground sheet
                        let ref_d = -d + rad * std::f32::consts::PI;
                        let sx = fx0 + (x as f32 - fx0) - cs * (2.0 * d - ref_d * 0.15);
                        let sy = fy0 + (y as f32 - fy0) - sn * (2.0 * d - ref_d * 0.15);
                        let front = src.get_clamped(x as i32, y as i32);
                        let fold_edge = (-d - rad) / rad;
                        if fold_edge < 2.2 && sx >= 0.0 && sx < wf && sy >= 0.0 && sy < hf {
                            let s = src.sample_bilinear(sx, sy, false);
                            let b = [s[0] * bt[0] * 0.85, s[1] * bt[1] * 0.85, s[2] * bt[2] * 0.85, s[3] * b_op];
                            row[x] = blend_pixel(front, b, b_op, BlendMode::Normal, (y * w + x) as u32);
                        } else {
                            let drop_sh = (1.0 - ((-d - rad) / 40.0).clamp(0.0, 1.0)) * 0.35;
                            row[x] = [front[0] * (1.0 - drop_sh), front[1] * (1.0 - drop_sh), front[2] * (1.0 - drop_sh), front[3]];
                        }
                    }
                }
            });
            o
        }
        "fx.distort.cc_power_pin" => {
            let exp = param_f32(params, desc, "expansion");
            let unstretch = param_bool(params, desc, "unstretch");
            let tl = param_vec2(params, desc, "top_left");
            let tr = param_vec2(params, desc, "top_right");
            let bl = param_vec2(params, desc, "bottom_left");
            let br = param_vec2(params, desc, "bottom_right");
            let unit = [[-exp, -exp], [1.0 + exp, -exp], [-exp, 1.0 + exp], [1.0 + exp, 1.0 + exp]];
            let dst = [tl, tr, bl, br];
            let hmat = if unstretch {
                solve_homography(&unit, &dst)
            } else {
                solve_homography(&dst, &unit)
            };
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                let v = y as f32 / hf;
                for x in 0..w {
                    let u = x as f32 / wf;
                    let denom = hmat[6] * u + hmat[7] * v + hmat[8];
                    if denom.abs() > 1e-6 {
                        let su = (hmat[0] * u + hmat[1] * v + hmat[2]) / denom;
                        let sv = (hmat[3] * u + hmat[4] * v + hmat[5]) / denom;
                        if su >= 0.0 && su <= 1.0 && sv >= 0.0 && sv <= 1.0 {
                            row[x] = src.sample_bilinear(su * (wf - 1.0), sv * (hf - 1.0), false);
                            continue;
                        }
                    }
                    row[x] = [0.0; 4];
                }
            });
            o
        }
        "fx.distort.cc_ripple_pulse" => {
            let ctr = param_vec2(params, desc, "center");
            let lvl = param_f32(params, desc, "pulse_level");
            let amp = param_f32(params, desc, "amplitude");
            let wid = param_f32(params, desc, "width").max(0.01);
            let cx = ctr[0] * wf; let cy = ctr[1] * hf;
            let max_r = (wf * wf + hf * hf).sqrt() * 0.5;
            let target_r = lvl * max_r;
            let wid_px = wid * max_r;
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let dx = x as f32 - cx; let dy = y as f32 - cy;
                    let r = (dx * dx + dy * dy).sqrt().max(1e-3);
                    let diff = (r - target_r) / wid_px;
                    let env = (-diff * diff * 2.5).exp();
                    let disp = (diff * std::f32::consts::PI * 2.0).sin() * env * amp;
                    row[x] = src.sample_bilinear(x as f32 - dx / r * disp, y as f32 - dy / r * disp, true);
                }
            });
            o
        }
        "fx.distort.cc_slant" => {
            let slant = param_f32(params, desc, "slant") * 0.01;
            let floor = param_f32(params, desc, "floor") * hf;
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                let shift = (y as f32 - floor) * slant;
                for x in 0..w {
                    row[x] = src.sample_bilinear(x as f32 - shift, y as f32, false);
                }
            });
            o
        }
        "fx.distort.cc_smear" => {
            let fpt = param_vec2(params, desc, "from");
            let tpt = param_vec2(params, desc, "to");
            let rad = param_f32(params, desc, "radius").max(0.02) * wf.min(hf);
            let reach = param_f32(params, desc, "reach");
            let dx = (tpt[0] - fpt[0]) * wf * reach;
            let dy = (tpt[1] - fpt[1]) * hf * reach;
            let tx = tpt[0] * wf; let ty = tpt[1] * hf;
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let px = x as f32 - tx; let py = y as f32 - ty;
                    let d2 = (px * px + py * py) / (rad * rad);
                    let w_fall = (-d2 * 2.0).exp();
                    row[x] = src.sample_bilinear(x as f32 - dx * w_fall, y as f32 - dy * w_fall, true);
                }
            });
            o
        }
        "fx.distort.cc_split" | "fx.distort.cc_split2" => {
            let pa = param_vec2(params, desc, "point_a");
            let pb = param_vec2(params, desc, "point_b");
            let (sa_val, sb_val) = if id == "fx.distort.cc_split2" {
                (param_f32(params, desc, "split_a"), param_f32(params, desc, "split_b"))
            } else {
                let s = param_f32(params, desc, "split");
                (s, s)
            };
            let ax = pa[0] * wf; let ay = pa[1] * hf;
            let bx = pb[0] * wf; let by = pb[1] * hf;
            let vx = bx - ax; let vy = by - ay;
            let len = (vx * vx + vy * vy).sqrt().max(1.0);
            let ux = vx / len; let uy = vy / len;
            let nx = -uy; let ny = ux;
            let gap_scale = wf.min(hf) * 0.25;
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let px = x as f32 - ax; let py = y as f32 - ay;
                    let t = (px * ux + py * uy) / len;
                    let perp = px * nx + py * ny;
                    let profile = if t >= 0.0 && t <= 1.0 { (t * std::f32::consts::PI).sin() } else { 0.0 };
                    let gap = if perp >= 0.0 { sa_val * gap_scale * profile } else { -sb_val * gap_scale * profile };
                    if perp.abs() < gap.abs() {
                        row[x] = [0.0; 4];
                    } else {
                        row[x] = src.sample_bilinear(x as f32 - nx * gap, y as f32 - ny * gap, false);
                    }
                }
            });
            o
        }
        "fx.distort.cc_tiler" => {
            let sc = param_f32(params, desc, "scale").max(0.05);
            let ctr = param_vec2(params, desc, "center");
            let blend = param_f32(params, desc, "blend").clamp(0.0, 1.0);
            let cx = ctr[0] * wf; let cy = ctr[1] * hf;
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let sx = ((x as f32 - cx) / sc + cx).rem_euclid(wf);
                    let sy = ((y as f32 - cy) / sc + cy).rem_euclid(hf);
                    let t = src.sample_bilinear(sx, sy, true);
                    let p0 = src.data[y * w + x];
                    row[x] = [
                        t[0] * (1.0 - blend) + p0[0] * blend,
                        t[1] * (1.0 - blend) + p0[1] * blend,
                        t[2] * (1.0 - blend) + p0[2] * blend,
                        t[3] * (1.0 - blend) + p0[3] * blend,
                    ];
                }
            });
            o
        }
        "fx.distort.detail_upscale" => {
            let sc = (param_f32(params, desc, "scale") * 0.01).clamp(0.25, 6.0);
            let det = param_f32(params, desc, "detail");
            let mut zoomed = PixelBuffer::new(src.width, src.height);
            let cx = wf * 0.5; let cy = hf * 0.5;
            zoomed.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    row[x] = src.sample_bilinear(cx + (x as f32 - cx) / sc, cy + (y as f32 - cy) / sc, true);
                }
            });
            let blurred = gaussian_blur(&zoomed, 1.2, 1.2, true);
            let mut o = zoomed.clone();
            o.data.par_iter_mut().zip(blurred.data.par_iter()).for_each(|(d, &b)| {
                for c in 0..3 { d[c] = (d[c] + (d[c] - b[c]) * det).max(0.0); }
            });
            o
        }
        "fx.distort.magnify" => {
            let shape = param_enum(params, desc, "shape");
            let ctr = param_vec2(params, desc, "center");
            let mag = param_f32(params, desc, "magnification").max(0.1);
            let rad = param_f32(params, desc, "size").max(0.02) * wf.min(hf);
            let feath = param_f32(params, desc, "feather").max(0.001) * wf.min(hf);
            let cx = ctr[0] * wf; let cy = ctr[1] * hf;
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let dx = x as f32 - cx; let dy = y as f32 - cy;
                    let d = if shape == 1 { dx.abs().max(dy.abs()) } else { (dx * dx + dy * dy).sqrt() };
                    let w_in = ((rad - d) / feath + 0.5).clamp(0.0, 1.0);
                    let base = src.data[y * w + x];
                    if w_in > 0.0 {
                        let m_px = src.sample_bilinear(cx + dx / mag, cy + dy / mag, true);
                        row[x] = [
                            base[0] * (1.0 - w_in) + m_px[0] * w_in,
                            base[1] * (1.0 - w_in) + m_px[1] * w_in,
                            base[2] * (1.0 - w_in) + m_px[2] * w_in,
                            base[3] * (1.0 - w_in) + m_px[3] * w_in,
                        ];
                    } else {
                        row[x] = base;
                    }
                }
            });
            o
        }
        "fx.distort.reshape" => {
            let spt = param_vec2(params, desc, "src_pt");
            let dpt = param_vec2(params, desc, "dst_pt");
            let pct = param_f32(params, desc, "percent") * 0.01;
            let rad = param_f32(params, desc, "radius").max(0.05) * wf.min(hf);
            let vx = (dpt[0] - spt[0]) * wf * pct;
            let vy = (dpt[1] - spt[1]) * hf * pct;
            let cx = (spt[0] + (dpt[0] - spt[0]) * pct) * wf;
            let cy = (spt[1] + (dpt[1] - spt[1]) * pct) * hf;
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let dx = x as f32 - cx; let dy = y as f32 - cy;
                    let w_rbf = (-(dx * dx + dy * dy) / (rad * rad)).exp();
                    row[x] = src.sample_bilinear(x as f32 - vx * w_rbf, y as f32 - vy * w_rbf, true);
                }
            });
            o
        }
        "fx.distort.rolling_shutter" => {
            let rate = param_f32(params, desc, "rate") * 0.002 * wf;
            let tilt = param_f32(params, desc, "tilt") * 0.001 * wf;
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                let ny = y as f32 / hf - 0.5;
                let shift = ny * rate + ny * ny * tilt;
                for x in 0..w {
                    row[x] = src.sample_bilinear(x as f32 - shift, y as f32, true);
                }
            });
            o
        }
        "fx.distort.smear" => {
            let ctr = param_vec2(params, desc, "center");
            let rad = param_f32(params, desc, "radius").max(0.04) * wf.min(hf);
            let reach = param_f32(params, desc, "reach");
            let ang = param_f32(params, desc, "angle").to_radians();
            let (sa, ca) = ang.sin_cos();
            let cx = ctr[0] * wf; let cy = ctr[1] * hf;
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let dx = x as f32 - cx; let dy = y as f32 - cy;
                    let m = (-(dx * dx + dy * dy) / (rad * rad * 0.6)).exp();
                    row[x] = src.sample_bilinear(x as f32 - ca * reach * m, y as f32 - sa * reach * m, true);
                }
            });
            o
        }
        "fx.distort.warp" => {
            let style = param_enum(params, desc, "style");
            let bend = param_f32(params, desc, "bend");
            let hd = param_f32(params, desc, "h_distort");
            let vd = param_f32(params, desc, "v_distort");
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                let v = (y as f32 / hf) * 2.0 - 1.0;
                for x in 0..w {
                    let u = (x as f32 / wf) * 2.0 - 1.0;
                    let (mut wu, mut wv) = (u, v);
                    wu *= 1.0 + hd * v * 0.45;
                    wv *= 1.0 + vd * u * 0.45;
                    match style {
                        0 => wv += (u * u - 0.5) * bend * 0.6,
                        1 => wv += if v > 0.0 { (1.0 - u * u) * bend * v } else { 0.0 },
                        2 => wv -= if v < 0.0 { (1.0 - u * u) * bend * -v } else { 0.0 },
                        3 => wv += (1.0 - u * u) * bend * 0.65,
                        4 => { let f = 1.0 - u * u * 0.7; wv *= 1.0 - bend * f * 0.5; }
                        5 | 6 => wv += (1.0 - u.abs()) * bend * 0.45,
                        7 => wv += (u * std::f32::consts::PI).sin() * bend * 0.35,
                        8 => { wu += (v * std::f32::consts::PI).sin() * bend * 0.25; wv += (u * std::f32::consts::PI).sin() * bend * 0.25; }
                        9 => { let r2 = (1.0 - u * u).max(0.0); wv *= 1.0 + bend * r2 * 0.6; }
                        10 => wv += u * bend * 0.45,
                        11 => { let r = (u * u + v * v).sqrt().max(1e-4); let sc = 1.0 + bend * (1.0 - r * r) * 0.4; wu *= sc; wv *= sc; }
                        12 => { wu /= 1.0 + bend * (1.0 - v * v) * 0.4; wv /= 1.0 + bend * (1.0 - u * u) * 0.4; }
                        13 => { wu /= 1.0 - bend * (1.0 - v * v).abs() * 0.4; wv *= 1.0 + bend * 0.25; }
                        _ => {
                            let r = (u * u + v * v).sqrt();
                            let th = (1.0 - r).max(0.0) * bend * 2.0;
                            let (s, c) = th.sin_cos();
                            wu = u * c - v * s; wv = u * s + v * c;
                        }
                    }
                    let sx = (wu * 0.5 + 0.5) * (wf - 1.0);
                    let sy = (wv * 0.5 + 0.5) * (hf - 1.0);
                    row[x] = if sx >= 0.0 && sx <= wf - 1.0 && sy >= 0.0 && sy <= hf - 1.0 {
                        src.sample_bilinear(sx, sy, false)
                    } else {
                        [0.0; 4]
                    };
                }
            });
            o
        }

        // === STYLIZE (17) ===
        "fx.stylize.brush_strokes" => {
            let ang = param_f32(params, desc, "angle").to_radians();
            let len = param_f32(params, desc, "length").clamp(1.0, 24.0);
            let dens = param_f32(params, desc, "density").clamp(0.1, 2.5);
            let rand_v = param_f32(params, desc, "randomness").clamp(0.0, 1.0);
            let (sa, ca) = ang.sin_cos();
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let jitter = (hash3_f32(x as i32 / 3, y as i32 / 3, 19) - 0.5) * rand_v * 1.4;
                    let (sj, cj) = (ang + jitter).sin_cos();
                    let _ = (sa, ca);
                    let mut best = [0.0f32; 4];
                    let steps = 5;
                    for s in 0..steps {
                        let t = (s as f32 / (steps - 1) as f32 - 0.5) * len;
                        let p = src.sample_bilinear(x as f32 + cj * t, y as f32 + sj * t, true);
                        for c in 0..4 { best[c] += p[c]; }
                    }
                    for c in 0..4 { best[c] /= steps as f32; }
                    let p0 = src.data[y * w + x];
                    row[x] = [
                        (p0[0] * (1.0 - dens * 0.35) + best[0] * dens * 0.65).clamp(0.0, 2.0),
                        (p0[1] * (1.0 - dens * 0.35) + best[1] * dens * 0.65).clamp(0.0, 2.0),
                        (p0[2] * (1.0 - dens * 0.35) + best[2] * dens * 0.65).clamp(0.0, 2.0),
                        best[3],
                    ];
                }
            });
            o
        }
        "fx.stylize.cc_block_load" => {
            let comp = param_f32(params, desc, "completion").clamp(0.0, 1.0);
            let passes = param_f32(params, desc, "scans").clamp(1.0, 8.0);
            let cur_pass = (comp * passes).floor();
            let sub = (comp * passes).fract();
            let block = (2.0f32.powf((passes - cur_pass).max(1.0))).clamp(2.0, 64.0) as usize;
            let split_y = (sub * hf) as usize;
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                let b = if y < split_y { (block / 2).max(1) } else { block };
                let by = (y / b) * b + b / 2;
                for x in 0..w {
                    if b <= 1 {
                        row[x] = src.data[y * w + x];
                    } else {
                        let bx = (x / b) * b + b / 2;
                        row[x] = src.get_clamped(bx as i32, by as i32);
                    }
                }
            });
            o
        }
        "fx.stylize.cc_burn_film" => {
            let burn = param_f32(params, desc, "burn").clamp(0.0, 1.0);
            let scale = param_f32(params, desc, "scale").max(6.0);
            let seed = param_f32(params, desc, "seed") as u32;
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let n = fbm_2d(x as f32 / scale, y as f32 / scale, 4, seed.wrapping_add(7));
                    let melt = (burn * 1.35 - n).max(0.0);
                    let p0 = src.data[y * w + x];
                    if melt > 0.35 {
                        row[x] = [0.0; 4];
                    } else if melt > 0.08 {
                        let edge = ((melt - 0.08) / 0.27).clamp(0.0, 1.0);
                        let ember = 1.0 - (edge - 0.35).abs() * 3.0;
                        let ember_w = ember.max(0.0);
                        let dark = 1.0 - edge * 0.85;
                        row[x] = [
                            (p0[0] * dark + ember_w * 1.4) * p0[3],
                            (p0[1] * dark + ember_w * 0.45) * p0[3],
                            (p0[2] * dark) * p0[3],
                            p0[3] * (1.0 - edge),
                        ];
                    } else {
                        row[x] = p0;
                    }
                }
            });
            o
        }
        "fx.stylize.cc_glass" | "fx.stylize.cc_plastic" => {
            let soft = param_f32(params, desc, "softness").max(0.5);
            let h_scale = param_f32(params, desc, "height");
            let disp = if id == "fx.stylize.cc_glass" { param_f32(params, desc, "displacement") } else { 0.0 };
            let ang = param_f32(params, desc, if id == "fx.stylize.cc_glass" { "light_angle" } else { "light_dir" }).to_radians();
            let spec_g = if id == "fx.stylize.cc_plastic" { param_f32(params, desc, "spec") } else { 0.65 };
            let (ls, lc) = ang.sin_cos();
            let sm = gaussian_blur(src, soft, soft, true);
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let gx = luma709([sm.get_clamped(x as i32 + 1, y as i32)[0], sm.get_clamped(x as i32 + 1, y as i32)[1], sm.get_clamped(x as i32 + 1, y as i32)[2]])
                        - luma709([sm.get_clamped(x as i32 - 1, y as i32)[0], sm.get_clamped(x as i32 - 1, y as i32)[1], sm.get_clamped(x as i32 - 1, y as i32)[2]]);
                    let gy = luma709([sm.get_clamped(x as i32, y as i32 + 1)[0], sm.get_clamped(x as i32, y as i32 + 1)[1], sm.get_clamped(x as i32, y as i32 + 1)[2]])
                        - luma709([sm.get_clamped(x as i32, y as i32 - 1)[0], sm.get_clamped(x as i32, y as i32 - 1)[1], sm.get_clamped(x as i32, y as i32 - 1)[2]]);
                    let s = src.sample_bilinear(x as f32 + gx * disp, y as f32 + gy * disp, true);
                    let nx = -gx * h_scale; let ny = -gy * h_scale;
                    let inv_len = 1.0 / (nx * nx + ny * ny + 1.0).sqrt();
                    let ndotl = ((nx * lc + ny * ls + 1.0) * inv_len * 0.7071).clamp(0.0, 1.0);
                    let spec = ndotl.powi(16) * spec_g;
                    row[x] = [(s[0] + spec * s[3]), (s[1] + spec * s[3]), (s[2] + spec * s[3]), s[3]];
                }
            });
            o
        }
        "fx.stylize.cc_hextile" => {
            let rad = param_f32(params, desc, "radius").max(4.0);
            let ang = param_f32(params, desc, "rotate").to_radians();
            let htype = param_enum(params, desc, "type");
            let (sa, ca) = ang.sin_cos();
            let rt3 = 3.0f32.sqrt();
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let px = x as f32 - wf * 0.5; let py = y as f32 - hf * 0.5;
                    let rx = (px * ca - py * sa) / rad; let ry = (px * sa + py * ca) / rad;
                    let q = (rt3 / 3.0 * rx - 1.0 / 3.0 * ry).round();
                    let r = (2.0 / 3.0 * ry).round();
                    let cx_w = rad * (rt3 * q + rt3 * 0.5 * r);
                    let cy_w = rad * (1.5 * r);
                    let ctr_x = cx_w * ca + cy_w * sa + wf * 0.5;
                    let ctr_y = -cx_w * sa + cy_w * ca + hf * 0.5;
                    row[x] = match htype {
                        1 => src.get_clamped(ctr_x.round() as i32, ctr_y.round() as i32),
                        2 => src.sample_bilinear(ctr_x + (x as f32 - ctr_x) * 0.35, ctr_y + (y as f32 - ctr_y) * 0.35, true),
                        _ => src.sample_bilinear((ctr_x - (x as f32 - ctr_x)).rem_euclid(wf), (ctr_y - (y as f32 - ctr_y)).rem_euclid(hf), true),
                    };
                }
            });
            o
        }
        "fx.stylize.cc_kaleida" => {
            let sz = param_f32(params, desc, "size").max(0.05);
            let mode = param_enum(params, desc, "mirroring");
            let rot = param_f32(params, desc, "rotation").to_radians();
            let ctr = param_vec2(params, desc, "center");
            let cx = ctr[0] * wf; let cy = ctr[1] * hf;
            let petals = match mode { 1 => 12.0f32, 2 => 8.0, 3 => 4.0, 4 => 10.0, 5 => 3.0, _ => 6.0 };
            let sector = std::f32::consts::TAU / petals;
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let dx = x as f32 - cx; let dy = y as f32 - cy;
                    let r = (dx * dx + dy * dy).sqrt() / sz;
                    let mut th = (dy.atan2(dx) - rot).rem_euclid(sector);
                    if th > sector * 0.5 { th = sector - th; }
                    let sx = (cx + r * (th + rot).cos()).rem_euclid(wf);
                    let sy = (cy + r * (th + rot).sin()).rem_euclid(hf);
                    row[x] = src.sample_bilinear(sx, sy, true);
                }
            });
            o
        }
        "fx.stylize.cc_mr_smoothie" => {
            let rad = param_f32(params, desc, "radius").clamp(1.0, 10.0) as i32;
            let thresh = param_f32(params, desc, "threshold").max(0.02);
            let inv_t2 = 1.0 / (2.0 * thresh * thresh);
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let c0 = src.get_clamped(x as i32, y as i32);
                    let mut sum = [0.0f32; 4]; let mut wsum = 0.0f32;
                    for dy in -rad..=rad {
                        for dx in -rad..=rad {
                            let s = src.get_clamped(x as i32 + dx, y as i32 + dy);
                            let dc = (s[0] - c0[0]).powi(2) + (s[1] - c0[1]).powi(2) + (s[2] - c0[2]).powi(2);
                            let wt = (-dc * inv_t2).exp();
                            for c in 0..4 { sum[c] += s[c] * wt; }
                            wsum += wt;
                        }
                    }
                    let inv = 1.0 / wsum.max(1e-5);
                    row[x] = [sum[0] * inv, sum[1] * inv, sum[2] * inv, sum[3] * inv];
                }
            });
            o
        }
        "fx.stylize.cc_repetile" | "fx.stylize.motion_tile" => {
            let (tw, th, mirror, phase_rad, h_phase, cx, cy, blend) = if id == "fx.stylize.motion_tile" {
                let tc = param_vec2(params, desc, "tile_center");
                (
                    param_f32(params, desc, "tile_width").max(0.05),
                    param_f32(params, desc, "tile_height").max(0.05),
                    param_bool(params, desc, "mirror_edges"),
                    param_f32(params, desc, "phase") / 360.0,
                    param_bool(params, desc, "horiz_phase"),
                    tc[0] * wf,
                    tc[1] * hf,
                    0.0f32,
                )
            } else {
                let sc = 1.0 / param_f32(params, desc, "scale").max(0.1);
                let tmode = param_enum(params, desc, "tiling");
                (sc, sc, tmode == 1, if tmode == 3 { 0.5 } else { 0.0 }, true, wf * 0.5, hf * 0.5, param_f32(params, desc, "blend").clamp(0.0, 1.0))
            };
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let mut u = ((x as f32 - cx) / (wf * tw)) + 0.5;
                    let mut v = ((y as f32 - cy) / (hf * th)) + 0.5;
                    if h_phase { u += v.floor() * phase_rad; } else { v += u.floor() * phase_rad; }
                    let iu = u.floor() as i32; let iv = v.floor() as i32;
                    let mut fu = u.rem_euclid(1.0); let mut fv = v.rem_euclid(1.0);
                    if mirror {
                        if iu.rem_euclid(2) == 1 { fu = 1.0 - fu; }
                        if iv.rem_euclid(2) == 1 { fv = 1.0 - fv; }
                    }
                    let t = src.sample_bilinear(fu * (wf - 1.0), fv * (hf - 1.0), true);
                    let p0 = src.data[y * w + x];
                    row[x] = [
                        t[0] * (1.0 - blend) + p0[0] * blend,
                        t[1] * (1.0 - blend) + p0[1] * blend,
                        t[2] * (1.0 - blend) + p0[2] * blend,
                        t[3] * (1.0 - blend) + p0[3] * blend,
                    ];
                }
            });
            o
        }
        "fx.stylize.cc_threshold" => {
            let th = param_f32(params, desc, "threshold");
            let sf = param_f32(params, desc, "softness").max(0.002);
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
                let (rgb, a) = to_straight_px(p);
                let l = luma709(rgb);
                let v = ((l - th) / sf + 0.5).clamp(0.0, 1.0);
                *dst = to_premul_px([v; 3], a);
            });
            o
        }
        "fx.stylize.cc_threshold_rgb" => {
            let rt = param_f32(params, desc, "r_thresh");
            let gt = param_f32(params, desc, "g_thresh");
            let bt = param_f32(params, desc, "b_thresh");
            let sf = param_f32(params, desc, "softness").max(0.002);
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
                let (rgb, a) = to_straight_px(p);
                *dst = to_premul_px([
                    ((rgb[0] - rt) / sf + 0.5).clamp(0.0, 1.0),
                    ((rgb[1] - gt) / sf + 0.5).clamp(0.0, 1.0),
                    ((rgb[2] - bt) / sf + 0.5).clamp(0.0, 1.0),
                ], a);
            });
            o
        }
        "fx.stylize.color_emboss" => {
            let dir = param_f32(params, desc, "direction").to_radians();
            let rel = param_f32(params, desc, "relief").max(0.2);
            let con = param_f32(params, desc, "contrast");
            let blend = param_f32(params, desc, "blend").clamp(0.0, 1.0);
            let (ds, dc) = dir.sin_cos();
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let p0 = src.data[y * w + x];
                    let p1 = src.sample_bilinear(x as f32 + dc * rel, y as f32 + ds * rel, true);
                    let mut em = [
                        (p0[0] + (p0[0] - p1[0]) * con).max(0.0),
                        (p0[1] + (p0[1] - p1[1]) * con).max(0.0),
                        (p0[2] + (p0[2] - p1[2]) * con).max(0.0),
                        p0[3],
                    ];
                    for c in 0..3 { em[c] = em[c] * (1.0 - blend) + p0[c] * blend; }
                    row[x] = em;
                }
            });
            o
        }
        "fx.stylize.roughen_edges" => {
            let etype = param_enum(params, desc, "edge_type");
            let border = param_f32(params, desc, "border").max(1.0);
            let sharp = param_f32(params, desc, "sharpness").clamp(0.05, 1.0);
            let sc = param_f32(params, desc, "scale").max(2.0);
            let evo = (param_f32(params, desc, "evolution") as u32).wrapping_add(31);
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let p0 = src.data[y * w + x];
                    let dist_edge = (x as f32).min(wf - 1.0 - x as f32).min(y as f32).min(hf - 1.0 - y as f32);
                    let n = fbm_2d(x as f32 / sc, y as f32 / sc, 4, evo);
                    let edge_f = if etype == 2 { (n * 2.0 - 1.0).abs() } else { n };
                    let a_gate = ((dist_edge - border * (0.2 + edge_f * 1.1)) / (2.0 / sharp)).clamp(0.0, 1.0);
                    let l_gate = (luma709([p0[0], p0[1], p0[2]]) + (n - 0.5) * 0.4).clamp(0.0, 1.0);
                    let new_a = if etype == 4 || etype == 5 { (p0[3] * a_gate * ((l_gate > 0.2) as u8 as f32)).clamp(0.0, 1.0) } else { p0[3] * a_gate };
                    let rusty = if etype == 3 && a_gate < 0.9 { 0.7 } else { 1.0 };
                    row[x] = [p0[0] * a_gate * rusty, p0[1] * a_gate * rusty, p0[2] * a_gate, new_a];
                }
            });
            o
        }
        "fx.stylize.scatter" => {
            let amt = param_f32(params, desc, "amount").max(0.0);
            let dir = param_enum(params, desc, "grain");
            let rframe = param_bool(params, desc, "randomize");
            let seed = if rframe { ctx.frame_index.wrapping_mul(97) } else { 19 };
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let dx = if dir == 2 { 0.0 } else { (hash3_f32(x as i32, y as i32, seed) - 0.5) * 2.0 * amt };
                    let dy = if dir == 1 { 0.0 } else { (hash3_f32(x as i32, y as i32, seed + 51) - 0.5) * 2.0 * amt };
                    row[x] = src.sample_bilinear(x as f32 + dx, y as f32 + dy, true);
                }
            });
            o
        }
        "fx.stylize.strobe_light" => {
            let col = param_color(params, desc, "color");
            let dur = param_f32(params, desc, "duration").max(0.005) as f64;
            let per = param_f32(params, desc, "period").max(dur as f32 + 0.01) as f64;
            let mix = param_f32(params, desc, "blend").clamp(0.0, 1.0);
            let op = param_enum(params, desc, "op");
            let active = (ctx.time_sec % per) < dur;
            if !active {
                src.clone()
            } else {
                let mut o = PixelBuffer::new(src.width, src.height);
                o.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
                    let mut f = col;
                    f[3] = 1.0;
                    *dst = match op {
                        1 => [p[0] + col[0] * (1.0 - mix), p[1] + col[1] * (1.0 - mix), p[2] + col[2] * (1.0 - mix), p[3]],
                        2 => blend_pixel(p, f, 1.0 - mix, BlendMode::Screen, 0),
                        3 => [(1.0 - p[0]) * (1.0 - mix) + p[0] * mix, (1.0 - p[1]) * (1.0 - mix) + p[1] * mix, (1.0 - p[2]) * (1.0 - mix) + p[2] * mix, p[3]],
                        4 => [p[0] * mix, p[1] * mix, p[2] * mix, p[3] * mix],
                        _ => [
                            col[0] * (1.0 - mix) + p[0] * mix,
                            col[1] * (1.0 - mix) + p[1] * mix,
                            col[2] * (1.0 - mix) + p[2] * mix,
                            p[3].max(1.0 - mix),
                        ],
                    };
                });
                o
            }
        }
        "fx.stylize.texturize" => {
            let pat = param_enum(params, desc, "pattern");
            let con = param_f32(params, desc, "contrast");
            let ang = param_f32(params, desc, "light_dir").to_radians();
            let (ls, lc) = ang.sin_cos();
            let sec = if pat == 3 { ctx.secondary_layer.and_then(|f| f(0)) } else { None };
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                let sample_h = |ix: i32, iy: i32| -> f32 {
                    if let Some(ref s) = sec {
                        let p = s.get_clamped(ix, iy);
                        return luma709([p[0], p[1], p[2]]);
                    }
                    match pat {
                        1 => fbm_2d(ix as f32 / 8.0, iy as f32 / 8.0, 3, 21),
                        2 => (ix as f32 * 0.5).sin() * 0.1 + fbm_2d(ix as f32 / 14.0, iy as f32 / 14.0, 2, 77) * 0.6,
                        _ => (((ix as f32 * 0.8).sin() * 0.5 + 0.5) + ((iy as f32 * 0.8).cos() * 0.5 + 0.5)) * 0.5,
                    }
                };
                for x in 0..w {
                    let gx = sample_h(x as i32 + 1, y as i32) - sample_h(x as i32 - 1, y as i32);
                    let gy = sample_h(x as i32, y as i32 + 1) - sample_h(x as i32, y as i32 - 1);
                    let delta = (gx * lc + gy * ls) * con * 0.55;
                    let p0 = src.data[y * w + x];
                    row[x] = [(p0[0] + delta * p0[3]).max(0.0), (p0[1] + delta * p0[3]).max(0.0), (p0[2] + delta * p0[3]).max(0.0), p0[3]];
                }
            });
            o
        }

        // === GENERATE & PAINT (17) ===
        "fx.gen.audio_waveform" => {
            let style = param_enum(params, desc, "style");
            let amp = param_f32(params, desc, "height").clamp(0.05, 1.0) * hf * 0.45;
            let thick = param_f32(params, desc, "thickness").max(0.5);
            let cin = param_color(params, desc, "inside_color");
            let cout = param_color(params, desc, "outside_color");
            let comp = param_bool(params, desc, "composite");
            let samples_buf: Vec<f32> = if let Some(pcm) = ctx.audio_window {
                let n_f = pcm.len() / 2;
                if n_f > 4 {
                    (0..w).map(|x| pcm[((x * n_f) / w) * 2].clamp(-1.0, 1.0)).collect()
                } else {
                    (0..w).map(|x| (x as f32 / wf * 14.0 + ctx.time_sec as f32 * 5.0).sin() * 0.5).collect()
                }
            } else {
                (0..w).map(|x| {
                    let u = x as f32 / wf;
                    ((u * 18.0 + ctx.time_sec as f32 * 4.0).sin() * 0.6 + (u * 42.0).cos() * 0.3) * (1.0 - (u - 0.5).abs() * 1.4).max(0.1)
                }).collect()
            };
            let mut o = if comp { src.clone() } else { PixelBuffer::new(src.width, src.height) };
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                let cy = hf * 0.5;
                for x in 0..w {
                    let s_y = cy - samples_buf[x] * amp;
                    let dist = match style {
                        1 => {
                            let step = 4;
                            let sy_bar = cy - samples_buf[(x / step) * step] * amp;
                            if (x % step) <= 2 && ((y as f32 >= sy_bar.min(cy)) && (y as f32 <= sy_bar.max(cy))) { 0.0 } else { thick * 3.0 }
                        }
                        2 => if x % 3 == 0 { (y as f32 - s_y).abs() } else { thick * 3.0 },
                        _ => (y as f32 - s_y).abs(),
                    };
                    if dist <= thick * 2.2 {
                        let core = (1.0 - dist / thick.max(0.5)).clamp(0.0, 1.0);
                        let glow = (1.0 - dist / (thick * 2.2)).clamp(0.0, 1.0);
                        let p = [
                            cin[0] * core + cout[0] * glow * (1.0 - core),
                            cin[1] * core + cout[1] * glow * (1.0 - core),
                            cin[2] * core + cout[2] * glow * (1.0 - core),
                            (core + glow * 0.6).clamp(0.0, 1.0),
                        ];
                        row[x] = blend_pixel(row[x], p, 1.0, BlendMode::Screen, (y * w + x) as u32);
                    }
                }
            });
            o
        }
        "fx.gen.beam" => {
            let st = param_vec2(params, desc, "start");
            let en = param_vec2(params, desc, "end");
            let len_f = param_f32(params, desc, "length").clamp(0.02, 1.0);
            let time_f = param_f32(params, desc, "time").clamp(0.0, 1.0);
            let sth = param_f32(params, desc, "start_thick").max(0.5);
            let eth = param_f32(params, desc, "end_thick").max(0.5);
            let cin = param_color(params, desc, "inside_color");
            let cout = param_color(params, desc, "outside_color");
            let t0 = (time_f * (1.0 + len_f) - len_f).clamp(0.0, 1.0);
            let t1 = (time_f * (1.0 + len_f)).clamp(0.0, 1.0);
            let ax = (st[0] + (en[0] - st[0]) * t0) * wf; let ay = (st[1] + (en[1] - st[1]) * t0) * hf;
            let bx = (st[0] + (en[0] - st[0]) * t1) * wf; let by = (st[1] + (en[1] - st[1]) * t1) * hf;
            let vx = bx - ax; let vy = by - ay;
            let vlen2 = (vx * vx + vy * vy).max(1.0);
            let mut o = src.clone();
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let u = (((x as f32 - ax) * vx + (y as f32 - ay) * vy) / vlen2).clamp(0.0, 1.0);
                    let px = ax + vx * u; let py = ay + vy * u;
                    let d = ((x as f32 - px).powi(2) + (y as f32 - py).powi(2)).sqrt();
                    let r = sth + (eth - sth) * u;
                    if d < r * 2.5 {
                        let core = (1.0 - d / (r * 0.45).max(0.5)).clamp(0.0, 1.0);
                        let sheath = (1.0 - d / (r * 2.5)).clamp(0.0, 1.0).powi(2);
                        let c = [
                            (cin[0] * core + cout[0] * sheath),
                            (cin[1] * core + cout[1] * sheath),
                            (cin[2] * core + cout[2] * sheath),
                            (core + sheath).clamp(0.0, 1.0),
                        ];
                        row[x] = blend_pixel(row[x], c, 1.0, BlendMode::Add, 0);
                    }
                }
            });
            o
        }
        "fx.gen.cc_glue_gun" => {
            let pt = param_vec2(params, desc, "point");
            let wid = param_f32(params, desc, "width").max(1.0);
            let prog = param_f32(params, desc, "length").clamp(0.01, 1.0);
            let col = param_color(params, desc, "color");
            let mut o = src.clone();
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let mut min_d = 1e6f32;
                    for s in 0..32 {
                        let t = (s as f32 / 31.0) * prog;
                        let sx = (pt[0] + 0.25 * (t * 6.283).sin()) * wf;
                        let sy = (pt[1] + 0.18 * (t * 3.1415).cos()) * hf;
                        let d = ((x as f32 - sx).powi(2) + (y as f32 - sy).powi(2)).sqrt();
                        if d < min_d { min_d = d; }
                    }
                    if min_d <= wid {
                        let h_prof = (1.0 - (min_d / wid).powi(2)).max(0.0).sqrt();
                        let spec = h_prof.powi(6) * 0.85;
                        let bead = [col[0] * h_prof + spec, col[1] * h_prof + spec, col[2] * h_prof + spec, (1.0 - min_d / wid).clamp(0.0, 1.0) * col[3]];
                        row[x] = blend_pixel(row[x], bead, 1.0, BlendMode::Normal, 0);
                    }
                }
            });
            o
        }
        "fx.gen.cc_light_burst" => {
            let ctr = param_vec2(params, desc, "center");
            let intens = param_f32(params, desc, "intensity").max(0.0);
            let ray = param_f32(params, desc, "ray_length").clamp(0.05, 1.5);
            let cx = ctr[0] * wf; let cy = ctr[1] * hf;
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let dx = x as f32 - cx; let dy = y as f32 - cy;
                    let mut acc = [0.0f32; 3];
                    let taps = 10;
                    for i in 0..taps {
                        let t = 1.0 - (i as f32 / taps as f32) * ray * 0.65;
                        let s = src.sample_bilinear(cx + dx * t, cy + dy * t, false);
                        let l = luma709([s[0], s[1], s[2]]);
                        let w_t = (1.0 - i as f32 / taps as f32) * l;
                        acc[0] += s[0] * w_t; acc[1] += s[1] * w_t; acc[2] += s[2] * w_t;
                    }
                    let inv = intens / (taps as f32 * 0.5);
                    let p0 = src.data[y * w + x];
                    row[x] = [(p0[0] + acc[0] * inv), (p0[1] + acc[1] * inv), (p0[2] + acc[2] * inv), p0[3]];
                }
            });
            o
        }
        "fx.gen.cc_threads" => {
            let sp = param_f32(params, desc, "scale").max(3.0);
            let th = param_f32(params, desc, "thickness").clamp(0.1, 0.98);
            let cw = param_color(params, desc, "warp_color");
            let cf = param_color(params, desc, "weft_color");
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let gx = (x as f32 / sp).floor() as i32;
                    let gy = (y as f32 / sp).floor() as i32;
                    let fx = (x as f32 / sp).fract() - 0.5;
                    let fy = (y as f32 / sp).fract() - 0.5;
                    let horiz_top = (gx + gy).rem_euclid(2) == 0;
                    let hw = (1.0 - fy.abs() / (th * 0.5)).clamp(0.0, 1.0);
                    let vw = (1.0 - fx.abs() / (th * 0.5)).clamp(0.0, 1.0);
                    let shade_h = (0.4 + 0.6 * hw) * (0.7 + 0.3 * (fx * 3.1415).cos().abs());
                    let shade_v = (0.4 + 0.6 * vw) * (0.7 + 0.3 * (fy * 3.1415).cos().abs());
                    let chosen = if (horiz_top && hw > 0.05) || vw <= 0.05 {
                        [cw[0] * shade_h, cw[1] * shade_h, cw[2] * shade_h, hw]
                    } else {
                        [cf[0] * shade_v, cf[1] * shade_v, cf[2] * shade_v, vw]
                    };
                    row[x] = [chosen[0] * chosen[3], chosen[1] * chosen[3], chosen[2] * chosen[3], chosen[3]];
                }
            });
            o
        }
        "fx.gen.cell_pattern" => {
            let pat = param_enum(params, desc, "pattern");
            let sz = param_f32(params, desc, "size").max(4.0);
            let disp = param_f32(params, desc, "disperse").clamp(0.0, 1.0);
            let con = param_f32(params, desc, "contrast");
            let evo = param_f32(params, desc, "evolution") * 0.02 + ctx.time_sec as f32;
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let gx = x as f32 / sz; let gy = y as f32 / sz;
                    let ix = gx.floor() as i32; let iy = gy.floor() as i32;
                    let (mut f1, mut f2) = (10.0f32, 10.0f32);
                    for dy in -1..=1 {
                        for dx in -1..=1 {
                            let cx = ix + dx; let cy = iy + dy;
                            let ox = 0.5 + (hash3_f32(cx, cy, 11) - 0.5) * disp + (evo * 0.3).sin() * 0.1 * disp;
                            let oy = 0.5 + (hash3_f32(cx, cy, 29) - 0.5) * disp + (evo * 0.3).cos() * 0.1 * disp;
                            let d = ((gx - (cx as f32 + ox)).powi(2) + (gy - (cy as f32 + oy)).powi(2)).sqrt();
                            if d < f1 { f2 = f1; f1 = d; } else if d < f2 { f2 = d; }
                        }
                    }
                    let val = match pat {
                        0 => (1.0 - f1 * 1.4).max(0.0),
                        1 => (f1 * 1.3).clamp(0.0, 1.0),
                        2 => (1.0 - (f2 - f1) * 1.5).clamp(0.0, 1.0),
                        3 => ((f2 - f1) * 2.2).clamp(0.0, 1.0),
                        4 => (f2 * 0.9 - f1 * 0.4).clamp(0.0, 1.0),
                        _ => (1.0 - (f2 - f1).abs() * 3.0).clamp(0.0, 1.0),
                    };
                    let v = ((val - 0.5) * con + 0.5).clamp(0.0, 1.0);
                    row[x] = [v, v, v, 1.0];
                }
            });
            o
        }
        "fx.gen.circle" => {
            let ctr = param_vec2(params, desc, "center");
            let rad = param_f32(params, desc, "radius") * wf.min(hf);
            let feath = param_f32(params, desc, "feather").max(0.002) * wf.min(hf);
            let edge = param_enum(params, desc, "edge");
            let thick = param_f32(params, desc, "thickness") * wf.min(hf);
            let col = param_color(params, desc, "color");
            let inv = param_bool(params, desc, "invert");
            let cx = ctr[0] * wf; let cy = ctr[1] * hf;
            let mut o = src.clone();
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let d = ((x as f32 - cx).powi(2) + (y as f32 - cy).powi(2)).sqrt();
                    let mut m = if edge == 0 {
                        ((rad - d) / feath + 0.5).clamp(0.0, 1.0)
                    } else {
                        ((thick * 0.5 - (d - rad).abs()) / feath + 0.5).clamp(0.0, 1.0)
                    };
                    if inv { m = 1.0 - m; }
                    let fg = [col[0] * m * col[3], col[1] * m * col[3], col[2] * m * col[3], m * col[3]];
                    row[x] = blend_pixel(row[x], fg, 1.0, BlendMode::Normal, 0);
                }
            });
            o
        }
        "fx.gen.ellipse" => {
            let ctr = param_vec2(params, desc, "center");
            let ew = (param_f32(params, desc, "width") * wf * 0.5).max(1.0);
            let eh = (param_f32(params, desc, "height") * hf * 0.5).max(1.0);
            let thick = param_f32(params, desc, "thickness") * wf.min(hf);
            let soft = param_f32(params, desc, "softness").max(0.003) * wf.min(hf);
            let col = param_color(params, desc, "inside_color");
            let cx = ctr[0] * wf; let cy = ctr[1] * hf;
            let mut o = src.clone();
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let u = (x as f32 - cx) / ew; let v = (y as f32 - cy) / eh;
                    let r = (u * u + v * v).sqrt();
                    let d_px = (r - 1.0) * ew.min(eh);
                    let m = if thick <= 0.5 {
                        (-d_px / soft + 0.5).clamp(0.0, 1.0)
                    } else {
                        ((thick * 0.5 - d_px.abs()) / soft + 0.5).clamp(0.0, 1.0)
                    };
                    let fg = [col[0] * m * col[3], col[1] * m * col[3], col[2] * m * col[3], m * col[3]];
                    row[x] = blend_pixel(row[x], fg, 1.0, BlendMode::Normal, 0);
                }
            });
            o
        }
        "fx.gen.eyedropper_fill" => {
            let pt = param_vec2(params, desc, "sample_point");
            let rad = param_f32(params, desc, "sample_radius").clamp(1.0, 48.0) as i32;
            let blend = param_f32(params, desc, "blend").clamp(0.0, 1.0);
            let cx = (pt[0] * wf) as i32; let cy = (pt[1] * hf) as i32;
            let mut acc = [0.0f32; 3]; let mut cnt = 0.0f32;
            for dy in -rad..=rad {
                for dx in -rad..=rad {
                    let (rgb, a) = to_straight_px(src.get_clamped(cx + dx, cy + dy));
                    if a > 0.02 { acc[0] += rgb[0]; acc[1] += rgb[1]; acc[2] += rgb[2]; cnt += 1.0; }
                }
            }
            let sample = if cnt > 0.0 { [acc[0] / cnt, acc[1] / cnt, acc[2] / cnt] } else { [0.5; 3] };
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
                let (rgb, a) = to_straight_px(p);
                *dst = to_premul_px([
                    sample[0] * (1.0 - blend) + rgb[0] * blend,
                    sample[1] * (1.0 - blend) + rgb[1] * blend,
                    sample[2] * (1.0 - blend) + rgb[2] * blend,
                ], a.max(1.0 - blend));
            });
            o
        }
        "fx.gen.fill" => {
            let col = param_color(params, desc, "color");
            let inv = param_bool(params, desc, "invert");
            let op = param_f32(params, desc, "opacity").clamp(0.0, 1.0);
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
                let (rgb, a) = to_straight_px(p);
                let mask = if inv { 1.0 - a } else { a };
                *dst = to_premul_px([
                    rgb[0] * (1.0 - op) + col[0] * op,
                    rgb[1] * (1.0 - op) + col[1] * op,
                    rgb[2] * (1.0 - op) + col[2] * op,
                ], (mask * col[3]).clamp(0.0, 1.0));
            });
            o
        }
        "fx.gen.fractal" => {
            let stype = param_enum(params, desc, "set_type");
            let ctr = param_vec2(params, desc, "center");
            let zoom = param_f32(params, desc, "magnification").max(0.1) as f64;
            let pal = param_enum(params, desc, "palette");
            let blend = param_f32(params, desc, "blend").clamp(0.0, 1.0);
            let pan_re = (ctr[0] as f64 - 0.5) * 3.0 - 0.5;
            let pan_im = (ctr[1] as f64 - 0.5) * 2.5;
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                let ny = (y as f64 / hf as f64 - 0.5) * (2.6 / zoom) + pan_im;
                for x in 0..w {
                    let nx = (x as f64 / wf as f64 - 0.5) * (3.6 / zoom) + pan_re;
                    let (mut zr, mut zi, cr, ci) = if stype == 1 { (nx, ny, -0.745, 0.186) } else { (0.0, 0.0, nx, ny) };
                    let mut it = 0u32;
                    let max_it = 48u32;
                    while it < max_it && zr * zr + zi * zi <= 16.0 {
                        let nr = zr * zr - zi * zi + cr;
                        zi = 2.0 * zr * zi + ci;
                        zr = nr;
                        it += 1;
                    }
                    let col = if it >= max_it {
                        [0.02, 0.02, 0.04]
                    } else {
                        let smooth = (it as f32 + 1.0 - ((zr * zr + zi * zi).sqrt().ln().max(1e-4).ln() / std::f64::consts::LN_2) as f32) / max_it as f32;
                        let u = smooth.clamp(0.0, 1.0);
                        match pal {
                            1 => [u.powf(0.5), u * 0.8, u * u * 0.3],
                            2 => [u * 0.25, u.powf(0.8) * 0.7, u.powf(0.4)],
                            3 => [u; 3],
                            _ => hsl_to_rgb([(0.55 + u * 2.5).fract(), 0.85, 0.18 + 0.55 * u]),
                        }
                    };
                    let p0 = src.data[y * w + x];
                    row[x] = [
                        p0[0] * (1.0 - blend) + col[0] * blend,
                        p0[1] * (1.0 - blend) + col[1] * blend,
                        p0[2] * (1.0 - blend) + col[2] * blend,
                        p0[3].max(blend),
                    ];
                }
            });
            o
        }
        "fx.gen.paint_bucket" => {
            let fp = param_vec2(params, desc, "fill_point");
            let tol = param_f32(params, desc, "tolerance").max(0.01);
            let col = param_color(params, desc, "color");
            let op = param_f32(params, desc, "opacity").clamp(0.0, 1.0);
            let sx = ((fp[0] * wf) as usize).min(w - 1);
            let sy = ((fp[1] * hf) as usize).min(src.height as usize - 1);
            let seed_p = to_straight_px(src.data[sy * w + sx]).0;
            let h_u = src.height as usize;
            let mut visited = vec![false; w * h_u];
            let mut q = Vec::with_capacity(1024);
            q.push((sx, sy));
            visited[sy * w + sx] = true;
            while let Some((cx, cy)) = q.pop() {
                for (nx, ny) in [(cx.wrapping_sub(1), cy), (cx + 1, cy), (cx, cy.wrapping_sub(1)), (cx, cy + 1)] {
                    if nx < w && ny < h_u {
                        let idx = ny * w + nx;
                        if !visited[idx] {
                            let rgb = to_straight_px(src.data[idx]).0;
                            let d = ((rgb[0] - seed_p[0]).powi(2) + (rgb[1] - seed_p[1]).powi(2) + (rgb[2] - seed_p[2]).powi(2)).sqrt();
                            if d <= tol {
                                visited[idx] = true;
                                q.push((nx, ny));
                            }
                        }
                    }
                }
            }
            let mut o = src.clone();
            for (i, &in_fill) in visited.iter().enumerate() {
                if in_fill {
                    let p0 = o.data[i];
                    let (rgb, a) = to_straight_px(p0);
                    o.data[i] = to_premul_px([
                        rgb[0] * (1.0 - op) + col[0] * op,
                        rgb[1] * (1.0 - op) + col[1] * op,
                        rgb[2] * (1.0 - op) + col[2] * op,
                    ], a.max(op * col[3]));
                }
            }
            o
        }
        "fx.gen.scribble" => {
            let ang = param_f32(params, desc, "angle").to_radians();
            let sp = param_f32(params, desc, "spacing").max(2.0);
            let sw = param_f32(params, desc, "stroke_width").max(0.5);
            let col = param_color(params, desc, "color");
            let on_trans = param_bool(params, desc, "composite");
            let (sa, ca) = ang.sin_cos();
            let mut o = if on_trans { PixelBuffer::new(src.width, src.height) } else { src.clone() };
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let a_src = src.data[y * w + x][3];
                    if a_src < 0.05 { continue; }
                    let u = x as f32 * ca + y as f32 * sa;
                    let v = -(x as f32) * sa + y as f32 * ca + (u * 0.15).sin() * 2.5;
                    let line_d = ((v / sp).fract() - 0.5).abs() * sp;
                    if line_d <= sw * 0.5 {
                        let s_a = (1.0 - line_d / (sw * 0.6)).clamp(0.0, 1.0) * a_src * col[3];
                        let scrib = [col[0] * s_a, col[1] * s_a, col[2] * s_a, s_a];
                        row[x] = blend_pixel(row[x], scrib, 1.0, BlendMode::Normal, 0);
                    }
                }
            });
            o
        }
        "fx.gen.stroke" => {
            let bsize = param_f32(params, desc, "size").max(0.5);
            let hard = param_f32(params, desc, "hardness").clamp(0.05, 1.0);
            let col = param_color(params, desc, "color");
            let rev = param_f32(params, desc, "reveal_pct").clamp(0.0, 1.0);
            let blurred = gaussian_blur(src, bsize, bsize, true);
            let mut o = src.clone();
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let ang_u = ((y as f32 - hf * 0.5).atan2(x as f32 - wf * 0.5) / std::f32::consts::TAU).rem_euclid(1.0);
                    if ang_u > rev { continue; }
                    let a_s = src.data[y * w + x][3];
                    let a_b = blurred.data[y * w + x][3];
                    let rim = ((a_b - a_s * 0.85) * 4.5 * hard).clamp(0.0, 1.0) * col[3];
                    if rim > 0.01 {
                        let stroke = [col[0] * rim, col[1] * rim, col[2] * rim, rim];
                        row[x] = blend_pixel(row[x], stroke, 1.0, BlendMode::Normal, 0);
                    }
                }
            });
            o
        }
        "fx.gen.vegas" => {
            let segs = param_f32(params, desc, "segments").max(1.0);
            let len = param_f32(params, desc, "length").clamp(0.05, 1.0);
            let wid = param_f32(params, desc, "width").max(1.0);
            let rot = param_f32(params, desc, "rotation") / 360.0 + ctx.time_sec as f32 * 0.35;
            let col = param_color(params, desc, "color");
            let mut o = src.clone();
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let p_r = src.get_clamped(x as i32 + 1, y as i32);
                    let p_l = src.get_clamped(x as i32 - 1, y as i32);
                    let p_d = src.get_clamped(x as i32, y as i32 + 1);
                    let p_u = src.get_clamped(x as i32, y as i32 - 1);
                    let gx = luma709([p_r[0], p_r[1], p_r[2]]) - luma709([p_l[0], p_l[1], p_l[2]]);
                    let gy = luma709([p_d[0], p_d[1], p_d[2]]) - luma709([p_u[0], p_u[1], p_u[2]]);
                    let mag = (gx * gx + gy * gy).sqrt() * wid;
                    if mag > 0.08 {
                        let theta = ((y as f32 - hf * 0.5).atan2(x as f32 - wf * 0.5) / std::f32::consts::TAU + rot).rem_euclid(1.0);
                        let ph = (theta * segs).fract();
                        let pulse = if ph < len { 1.0 - ph / len } else { 0.0 };
                        let glow = (mag * pulse * 2.5).clamp(0.0, 1.5);
                        row[x] = [
                            (row[x][0] + col[0] * glow).clamp(0.0, 2.0),
                            (row[x][1] + col[1] * glow).clamp(0.0, 2.0),
                            (row[x][2] + col[2] * glow).clamp(0.0, 2.0),
                            row[x][3].max((glow * col[3]).clamp(0.0, 1.0)),
                        ];
                    }
                }
            });
            o
        }
        "fx.gen.write_on" | "fx.paint.strokes" => {
            let (pt, bsize, prog, col, op) = if id == "fx.gen.write_on" {
                (param_vec2(params, desc, "brush_pos"), param_f32(params, desc, "brush_size").max(1.0), param_f32(params, desc, "length").clamp(0.05, 1.0), param_color(params, desc, "color"), 1.0f32)
            } else {
                ([0.5, 0.5], param_f32(params, desc, "radius").max(1.0), param_f32(params, desc, "progress").clamp(0.05, 1.0), param_color(params, desc, "color"), param_f32(params, desc, "opacity").clamp(0.0, 1.0))
            };
            let mut o = src.clone();
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let mut md = 1e6f32;
                    for s in 0..24 {
                        let t = (s as f32 / 23.0) * prog;
                        let sx = (pt[0] - 0.2 + 0.4 * t) * wf;
                        let sy = (pt[1] + 0.12 * (t * std::f32::consts::TAU).sin()) * hf;
                        let d = ((x as f32 - sx).powi(2) + (y as f32 - sy).powi(2)).sqrt();
                        if d < md { md = d; }
                    }
                    if md <= bsize {
                        let a_s = (1.0 - md / bsize).clamp(0.0, 1.0) * op * col[3];
                        row[x] = blend_pixel(row[x], [col[0] * a_s, col[1] * a_s, col[2] * a_s, a_s], 1.0, BlendMode::Normal, 0);
                    }
                }
            });
            o
        }
        _ => return None,
    };
    Some(out)
}

/// Solves 2D projective homography `H * p_src = p_dst` (row-major 3x3 normalized with `h8 = 1`) via 8x8 Gaussian elimination.
pub(crate) fn solve_homography(src: &[[f32; 2]; 4], dst: &[[f32; 2]; 4]) -> [f32; 9] {
    let mut a = [[0.0f64; 9]; 8];
    for i in 0..4 {
        let (x, y) = (src[i][0] as f64, src[i][1] as f64);
        let (u, v) = (dst[i][0] as f64, dst[i][1] as f64);
        a[2 * i] = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, u];
        a[2 * i + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y, v];
    }
    for col in 0..8 {
        let mut piv = col;
        for r in (col + 1)..8 {
            if a[r][col].abs() > a[piv][col].abs() { piv = r; }
        }
        a.swap(col, piv);
        let div = a[col][col];
        if div.abs() < 1e-12 { return [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]; }
        for k in col..9 { a[col][k] /= div; }
        for r in 0..8 {
            if r == col { continue; }
            let f = a[r][col];
            for k in col..9 { a[r][k] -= f * a[col][k]; }
        }
    }
    [
        a[0][8] as f32, a[1][8] as f32, a[2][8] as f32,
        a[3][8] as f32, a[4][8] as f32, a[5][8] as f32,
        a[6][8] as f32, a[7][8] as f32, 1.0,
    ]
}

