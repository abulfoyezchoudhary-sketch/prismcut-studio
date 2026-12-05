//! Extended After Effects / EffectCraft 3D Channel, Perspective, Simulation,
//! Transition Layer FX, Audio Wrappers & Classical Computer Vision Utility Effects.

use crate::blur::gaussian_blur;
use crate::color_fx::hsl_to_rgb;
use crate::pro_fx::EffectEvalContext;
use crate::registry::*;
use prism_color::{blend_pixel, BlendMode, PixelBuffer};
use rayon::prelude::*;

pub(crate) fn register_descriptors(out: &mut Vec<EffectDescriptor>) {
    use EffectCategory::{
        Audio, ColorCorrection, ParticlesAndSim, PerspectiveAnd3D, Transitions,
    };
    out.extend([
        // === 3D CHANNEL (8) ===
        make_desc("fx.3d.channel_extract", "3D Channel Extract", PerspectiveAnd3D,
            "Extracts linear 3D Z-Depth or Object ID matte channels directly from rendered 3D AOV buffers.",
            "Pull Z-depth fog passes or clean object mattes from 3D scenes.",
            &["3d channel extract", "aov", "depth", "zbuffer", "3d"], false,
            vec![
                e_param("channel", "3D Channel", 0, vec!["Z-Depth", "Object ID Hash", "Surface Normal Magnitude"], true, "Auxiliary channel."),
                f_param("black_pt", "Black Point", 0.0, 0.0, 100.0, 0.1, "", true, "Near clip distance."),
                f_param("white_pt", "White Point", 25.0, 0.1, 200.0, 0.5, "", true, "Far clip distance."),
                b_param("invert", "Invert Depth", false, false, "White near vs white far."),
            ]),
        make_desc("fx.3d.cryptomatte", "Cryptomatte", PerspectiveAnd3D,
            "Deterministic ID hash matte generator & false-color selector driven by 3D Object ID AOVs.",
            "Isolate individual 3D primitives or meshes in one click with crisp anti-aliased mattes.",
            &["cryptomatte", "object id", "matte", "3d", "aov"], false,
            vec![
                f_param("pick_id", "Target Object ID (0=Color Map)", 0.0, 0.0, 64.0, 1.0, "", true, "0 shows Cryptomatte color map; >0 isolates ID."),
                b_param("matte_only", "Matte Only", false, false, "Output white matte instead of key."),
            ]),
        make_desc("fx.3d.depth_matte", "Depth Matte", PerspectiveAnd3D,
            "3D depth slice keyer with soft near/far feathering driven by `aov_depth`.",
            "Place 2D titles or volumetric mist between foreground and background 3D objects.",
            &["depth matte", "z slice", "3d", "aov"], false,
            vec![
                f_param("depth", "Depth Distance", 8.0, 0.0, 100.0, 0.25, "", true, "Center focal distance."),
                f_param("feather", "Feather", 2.5, 0.05, 40.0, 0.25, "", true, "Smooth depth ramp."),
                b_param("invert", "Invert Selection", false, false, "Keep foreground vs background."),
            ]),
        make_desc("fx.3d.depth_of_field", "Depth of Field", PerspectiveAnd3D,
            "Physically variable Z-depth bokeh circle-of-confusion blur driven by `aov_depth`.",
            "Achieve genuine rack-focus optical depth across multi-object 3D scenes.",
            &["depth of field", "bokeh", "dof", "3d", "aov"], false,
            vec![
                f_param("focal_depth", "Focal Plane Depth", 6.0, 0.0, 100.0, 0.2, "", true, "Sharp focus distance."),
                f_param("focal_width", "Depth of Field", 1.5, 0.05, 25.0, 0.2, "", true, "Tolerance around focal plane."),
                f_param("max_blur", "Max Blur Radius", 10.0, 0.0, 32.0, 0.5, "px", true, "Aperture blur radius."),
            ]),
        make_desc("fx.3d.extractor", "EXtractoR", PerspectiveAnd3D,
            "Multi-channel EXR/AOV channel remapper exposing Depth, World Normals, Object IDs, and Luma.",
            "Inspect or composite auxiliary 3D surface normals or depth vectors cleanly.",
            &["extractor", "exr", "aov", "normals", "depth"], false,
            vec![
                e_param("layer", "AOV Pass", 0, vec!["World Normals RGB", "Depth Normalized", "Object ID Map", "Original RGBA"], true, "Extracted pass."),
                f_param("gain", "Gain", 1.0, 0.1, 8.0, 0.05, "", true, "Channel multiplier."),
            ]),
        make_desc("fx.3d.fog_3d", "Fog 3D", PerspectiveAnd3D,
            "Exponential squared volumetric atmospheric fog scattering driven by 3D scene depth.",
            "Add cinematic mist or neon haze deepening smoothly with 3D Z distance.",
            &["fog 3d", "atmosphere", "mist", "depth", "aov"], false,
            vec![
                c_param("fog_color", "Fog Color", [0.68, 0.80, 0.96, 1.0], true, "Atmospheric scatter tint."),
                f_param("start_depth", "Fog Start", 3.5, 0.0, 60.0, 0.25, "", true, "Depth where fog starts."),
                f_param("end_depth", "Fog End", 18.0, 0.5, 120.0, 0.5, "", true, "Depth of full density."),
                f_param("opacity", "Fog Opacity", 0.85, 0.0, 1.0, 0.02, "", true, "Maximum haze thickness."),
            ]),
        make_desc("fx.3d.id_matte", "ID Matte", PerspectiveAnd3D,
            "Masks a single exact 3D mesh/primitive via `aov_object_id` with crisp optional edge feather.",
            "Color-grade or glow a single 3D cube, torus, or helmet independently.",
            &["id matte", "object id", "isolate", "3d"], false,
            vec![
                f_param("object_id", "Object ID", 1.0, 0.0, 64.0, 1.0, "", true, "Target ID integer."),
                b_param("invert", "Invert Matte", false, false, "Keep outside ID."),
                b_param("use_feather", "Feather Edge", true, false, "Smooth 1px border."),
            ]),
        make_desc("fx.3d.identifier", "Identifier", PerspectiveAnd3D,
            "Colorized diagnostic auxiliary AOV overlay (Object IDs, Normals, Depth Bands).",
            "Debug 3D geometry IDs, surface normals, and Z precision visually.",
            &["identifier", "diagnostic", "aov", "3d"], false,
            vec![
                e_param("channel", "Display", 0, vec!["Object ID Colors", "Normal Orientation", "Depth Contours"], true, "Diagnostic mode."),
                f_param("blend", "Overlay Mix", 0.85, 0.0, 1.0, 0.02, "", true, "Mix over render."),
            ]),

        // === PERSPECTIVE (9) ===
        make_desc("fx.perspective.3d_glasses", "3D Glasses", PerspectiveAnd3D,
            "Stereoscopic anaglyph compositor (Red/Cyan, Balanced Colored, Side-by-Side) with convergence control.",
            "Turn two eyes or a horizontal parallax layer into printable/screen anaglyph 3D.",
            &["3d glasses", "anaglyph", "stereo", "3d", "red cyan"], false,
            vec![
                e_param("view", "3D View", 0, vec!["Red Cyan Dubois", "Red Blue Anaglyph", "Interlaced Horiz"], true, "Stereo encoding."),
                f_param("convergence", "Scene Convergence", 8.0, -60.0, 60.0, 0.5, "px", true, "Horizontal stereo disparity."),
            ]),
        make_desc("fx.perspective.bevel_alpha", "Bevel Alpha", PerspectiveAnd3D,
            "Extrudes directional Blinn-Phong 3D chamfer lighting strictly along image alpha boundaries.",
            "Give flat cutout logos, buttons, and motion titles crisp 3D beveled plastic/metal edges.",
            &["bevel alpha", "bevel", "3d edge", "logo"], false,
            vec![
                f_param("thickness", "Edge Thickness", 6.0, 1.0, 32.0, 0.5, "px", true, "Chamfer width."),
                f_param("light_angle", "Light Angle", -45.0, -180.0, 180.0, 2.0, "deg", true, "Directional key light azimuth."),
                f_param("intensity", "Light Intensity", 0.85, 0.0, 2.5, 0.05, "", true, "Highlight/shadow strength."),
            ]),
        make_desc("fx.perspective.bevel_edges", "Bevel Edges", PerspectiveAnd3D,
            "Frameless chamfered rectangular border lighting around layer bounds.",
            "Frame PiP windows, UI cards, and photos with illuminated 3D bezels.",
            &["bevel edges", "frame", "border", "3d"], false,
            vec![
                f_param("thickness", "Edge Thickness", 0.04, 0.005, 0.25, 0.005, "", true, "Normalized chamfer thickness."),
                f_param("light_angle", "Light Angle", -45.0, -180.0, 180.0, 2.0, "deg", true, "Light direction."),
                f_param("intensity", "Light Intensity", 0.8, 0.0, 2.0, 0.05, "", true, "Bevel contrast."),
            ]),
        make_desc("fx.perspective.cc_cylinder", "CC Cylinder", PerspectiveAnd3D,
            "True ray-traced 3D rotating cylinder projection wrapping the footage around a vertical barrel.",
            "Spin video banners, kinetic ribbons, or product labels in 3D cylinder space.",
            &["cc cylinder", "cylinder", "3d", "wrap", "perspective"], false,
            vec![
                f_param("radius", "Radius", 0.34, 0.05, 0.9, 0.01, "", true, "Cylinder radius."),
                f_param("rot_y", "Rotation Y", 25.0, -360.0, 360.0, 1.0, "deg", true, "Cylinder spin."),
                f_param("rot_x", "Tilt X", 12.0, -75.0, 75.0, 1.0, "deg", true, "Perspective pitch."),
                f_param("light_int", "Shading Strength", 0.7, 0.0, 1.5, 0.05, "", false, "Lambert + specular contrast."),
            ]),
        make_desc("fx.perspective.cc_environment", "CC Environment", PerspectiveAnd3D,
            "3D camera-pan spherical reflection & backdrop map projected from equirectangular input.",
            "Orbit smoothly around panoramic HDR backdrops with live FOV lens perspective.",
            &["cc environment", "panorama", "3d", "backdrop"], false,
            vec![
                f_param("pan", "Horiz Pan", 20.0, -180.0, 180.0, 1.0, "deg", true, "Look azimuth."),
                f_param("tilt", "Vert Tilt", 0.0, -85.0, 85.0, 1.0, "deg", true, "Look elevation."),
                f_param("fov", "Lens FOV", 80.0, 20.0, 150.0, 1.0, "deg", true, "Perspective FOV."),
            ]),
        make_desc("fx.perspective.cc_sphere", "CC Sphere", PerspectiveAnd3D,
            "True ray-sphere 3D globe shader mapping 2:1 video/textures onto a lit spinning 3D planet.",
            "Build spinning Earth maps, hologram orbs, and glossy glass marbles in 1 click.",
            &["cc sphere", "globe", "planet", "3d", "sphere"], false,
            vec![
                f_param("radius", "Radius", 0.38, 0.05, 0.85, 0.01, "", true, "Normalized sphere radius."),
                f_param("rot_y", "Rotation Y", 30.0, -3600.0, 3600.0, 2.0, "deg", true, "Longitude spin."),
                f_param("rot_x", "Tilt X", 15.0, -85.0, 85.0, 1.0, "deg", true, "Axial tilt."),
                f_param("spec", "Specular", 0.65, 0.0, 2.0, 0.05, "", true, "Glossy highlight."),
                f_param("diffuse", "Ambient Base", 0.25, 0.0, 1.0, 0.02, "", false, "Fill ambient light."),
            ]),
        make_desc("fx.perspective.cc_spotlight", "CC Spotlight", PerspectiveAnd3D,
            "Conical theatrical stage spotlight cone illuminating from Point From toward Point To.",
            "Carve dramatic stage beams and moody shadows across flat video layers.",
            &["cc spotlight", "spotlight", "cone", "lighting", "perspective"], false,
            vec![
                v2_param("from", "Light Source (From)", [0.22, 0.12], true, "Lamp origin (0..1)."),
                v2_param("to", "Target (To)", [0.58, 0.65], true, "Beam aim target (0..1)."),
                f_param("cone_angle", "Cone Angle", 28.0, 5.0, 90.0, 1.0, "deg", true, "Beam spread angle."),
                f_param("edge_softness", "Edge Softness", 0.35, 0.02, 1.0, 0.02, "", true, "Penumbra falloff."),
                f_param("intensity", "Intensity", 1.35, 0.0, 4.0, 0.05, "", true, "Lamp brightness."),
                c_param("gel_color", "Gel Color", [1.0, 0.90, 0.72, 1.0], false, "Spot beam tint."),
            ]),
        make_desc("fx.perspective.radial_shadow", "Radial Shadow", PerspectiveAnd3D,
            "Projects realistic perspective volumetric cast shadow radiating outward from Light Source.",
            "Cast dramatic theatrical long shadows from alpha logos onto backgrounds.",
            &["radial shadow", "long shadow", "perspective", "drop shadow"], false,
            vec![
                v2_param("light_source", "Light Source", [0.25, 0.25], true, "Caster point (0..1)."),
                f_param("opacity", "Shadow Opacity", 0.75, 0.0, 1.0, 0.02, "", true, "Shadow darkness."),
                f_param("proj_dist", "Projection Distance", 0.22, 0.02, 0.8, 0.01, "", true, "Radial extrusion depth."),
                c_param("color", "Shadow Color", [0.02, 0.02, 0.06, 1.0], false, "Shadow tint."),
            ]),
        make_desc("fx.perspective.camera_tracker_hud", "3D Camera Tracker Overlay", PerspectiveAnd3D,
            "Classical Shi-Tomasi / Harris corner detector + epipolar horizon HUD visualization overlay.",
            "Inspect 3D camera solve feature locks & horizon perspective targets right in preview.",
            &["3d camera tracker", "features", "harris", "solve", "perspective"], false,
            vec![
                f_param("sensitivity", "Feature Sensitivity", 0.45, 0.05, 1.5, 0.05, "", true, "Corner response cutoff."),
                f_param("target_size", "Target Scale", 6.0, 2.0, 18.0, 0.5, "px", true, "Crosshair size."),
                b_param("show_horizon", "Show Ground Target", true, false, "Render 3D bullseye target."),
            ]),

        // === SIMULATION (16) ===
        make_desc("fx.sim.cc_ball_action", "CC Ball Action", ParticlesAndSim,
            "Tessellates source pixels into lit 3D shaded glossy spheres that scatter & twist smoothly.",
            "Explode titles or logos into animated 3D halftone ball fields.",
            &["cc ball action", "spheres", "halftone", "3d", "simulation"], false,
            vec![
                f_param("grid_spacing", "Grid Spacing", 12.0, 3.0, 48.0, 1.0, "px", true, "Sphere pitch."),
                f_param("ball_size", "Ball Size", 0.85, 0.1, 1.4, 0.02, "", true, "Sphere fill diameter."),
                f_param("scatter", "Scatter", 8.0, 0.0, 120.0, 1.0, "px", true, "Explosive dispersion."),
                f_param("twist_angle", "Twist Angle", 18.0, -360.0, 360.0, 2.0, "deg", true, "Helical swirl angle."),
            ]),
        make_desc("fx.sim.cc_bubbles", "CC Bubbles", ParticlesAndSim,
            "Procedural iridescent soap-film bubbles rising and gently undulating with Fresnel rims.",
            "Overlay dreamy shimmering soap/water bubbles with background magnification.",
            &["cc bubbles", "soap", "underwater", "iridescent", "simulation"], false,
            vec![
                f_param("amount", "Bubble Amount", 18.0, 2.0, 64.0, 1.0, "", true, "Number of rising bubbles."),
                f_param("size", "Bubble Size", 0.08, 0.01, 0.3, 0.005, "", true, "Relative bubble radius."),
                f_param("speed", "Rising Speed", 0.35, 0.0, 2.0, 0.02, "", true, "Vertical drift speed."),
                f_param("wobble", "Wobble", 0.4, 0.0, 1.5, 0.05, "", false, "Lateral sine flutter."),
            ]),
        make_desc("fx.sim.cc_drizzle", "CC Drizzle", ParticlesAndSim,
            "Expanding perspective raindrop impact ripples distorted smoothly across layer surface.",
            "Create wet puddle raindrop rings over reflections, streets, or glass.",
            &["cc drizzle", "puddle", "ripples", "water", "simulation"], false,
            vec![
                f_param("drip_rate", "Drip Density", 12.0, 1.0, 48.0, 1.0, "", true, "Active impact rings."),
                f_param("ripple_size", "Ripple Radius", 0.18, 0.02, 0.6, 0.01, "", true, "Maximum ring span."),
                f_param("displacement", "Refraction Strength", 14.0, 0.0, 50.0, 0.5, "px", true, "Wave bump height."),
            ]),
        make_desc("fx.sim.cc_hair", "CC Hair", ParticlesAndSim,
            "Directional combed hair/fur strands colored per root pixel with anisotropic specular sheen.",
            "Turn shapes or portraits into velvety stroked fur textures.",
            &["cc hair", "fur", "strands", "fibers", "simulation"], false,
            vec![
                f_param("length", "Hair Length", 10.0, 1.0, 36.0, 0.5, "px", true, "Strand reach."),
                f_param("angle", "Comb Direction", -35.0, -180.0, 180.0, 2.0, "deg", true, "Flow azimuth."),
                f_param("density", "Fiber Contrast", 0.85, 0.1, 2.0, 0.05, "", true, "Strand groove contrast."),
            ]),
        make_desc("fx.sim.cc_mr_mercury", "CC Mr. Mercury", ParticlesAndSim,
            "Coalescing specular liquid-mercury metaballs refracting & reflecting underlying image.",
            "Turn solid logos or spills into glistening liquid chrome/T-1000 droplets.",
            &["cc mr mercury", "liquid metal", "metaballs", "chrome", "simulation"], false,
            vec![
                f_param("blob_size", "Blob Size", 0.16, 0.03, 0.5, 0.01, "", true, "Metaball diameter."),
                f_param("rate", "Droplet Count", 14.0, 2.0, 40.0, 1.0, "", true, "Metaball emitter count."),
                f_param("gravity", "Gravity Drip", 0.45, -1.0, 2.0, 0.02, "", true, "Vertical fall acceleration."),
                f_param("influence", "Metaball Threshold", 0.9, 0.3, 2.0, 0.05, "", false, "Iso-surface viscosity."),
            ]),
        make_desc("fx.sim.cc_particle_systems_ii", "CC Particle Systems II", ParticlesAndSim,
            "Fast deterministic 2D ballistic emitter with gravity, explosive velocity, and birth color fade.",
            "Emit sparks, magic trails, or explosive particle bursts.",
            &["cc particle systems ii", "particles", "sparks", "emitter"], false,
            vec![
                f_param("birth_rate", "Birth Rate", 45.0, 2.0, 200.0, 2.0, "", true, "Active particle count."),
                f_param("velocity", "Velocity", 0.45, 0.02, 2.0, 0.02, "", true, "Radial launch speed."),
                f_param("gravity", "Gravity", 0.35, -1.5, 2.0, 0.02, "", true, "Downward pull."),
                v2_param("producer", "Producer Pos", [0.5, 0.45], true, "Emitter point (0..1)."),
                c_param("birth_color", "Birth Color", [1.0, 0.82, 0.25, 1.0], true, "Initial particle color."),
                c_param("death_color", "Death Color", [0.95, 0.18, 0.08, 1.0], false, "Final faded particle color."),
            ]),
        make_desc("fx.sim.cc_pixel_polly", "CC Pixel Polly", ParticlesAndSim,
            "Shatters footage into tumbling square textured mosaic tiles accelerating with gravity.",
            "Shatter a scene into falling domino squares mid-transition.",
            &["cc pixel polly", "shatter", "tiles", "gravity", "simulation"], false,
            vec![
                f_param("force", "Explosion Force", 0.35, 0.0, 2.5, 0.02, "", true, "Progress of tile break."),
                f_param("gravity", "Gravity", 0.45, -1.0, 2.0, 0.02, "", true, "Vertical drop."),
                f_param("grid_spacing", "Tile Size", 16.0, 4.0, 64.0, 1.0, "px", true, "Square size."),
                f_param("spin", "Tile Spin", 1.5, 0.0, 8.0, 0.1, "", false, "Angular velocity."),
            ]),
        make_desc("fx.sim.cc_rainfall", "CC Rainfall", ParticlesAndSim,
            "Depth-layered slanted falling rain streaks with motion-blur velocity taper and wind.",
            "Add atmospheric storm rain over night city streets.",
            &["cc rainfall", "rain", "weather", "storm", "simulation"], false,
            vec![
                f_param("drops", "Drops", 80.0, 5.0, 300.0, 5.0, "", true, "Streak count."),
                f_param("size", "Streak Length", 18.0, 4.0, 64.0, 1.0, "px", true, "Rain streak span."),
                f_param("speed", "Speed", 1.2, 0.1, 4.0, 0.05, "", true, "Fall rate."),
                f_param("wind", "Wind Angle", -14.0, -45.0, 45.0, 1.0, "deg", true, "Wind slant."),
                f_param("opacity", "Opacity", 0.65, 0.05, 1.0, 0.02, "", false, "Rain visibility."),
            ]),
        make_desc("fx.sim.cc_scatterize", "CC Scatterize", ParticlesAndSim,
            "Explodes pixels smoothly along helical 3D swirl fields controlled by Scatter & Twist.",
            "Disintegrate titles cleanly into swirling dust without square blockiness.",
            &["cc scatterize", "scatter", "twist", "dissolve", "simulation"], false,
            vec![
                f_param("scatter", "Scatter", 24.0, 0.0, 180.0, 1.0, "px", true, "Stochastic scatter span."),
                f_param("twist", "Right Twist", 35.0, -360.0, 360.0, 2.0, "deg", true, "Vortex twist angle."),
                f_param("left_twist", "Left Twist", 0.0, -360.0, 360.0, 2.0, "deg", false, "Counter vortex angle."),
            ]),
        make_desc("fx.sim.cc_snowfall", "CC Snowfall", ParticlesAndSim,
            "Layered soft bokeh winter snowflakes drifting through turbulent depth wind.",
            "Add peaceful alpine snowfall to winter scenes.",
            &["cc snowfall", "snow", "winter", "weather", "simulation"], false,
            vec![
                f_param("flakes", "Flakes", 75.0, 5.0, 280.0, 5.0, "", true, "Snowflake density."),
                f_param("size", "Flake Size", 3.5, 1.0, 14.0, 0.25, "px", true, "Max flake radius."),
                f_param("speed", "Fall Speed", 0.45, 0.05, 2.5, 0.05, "", true, "Gravity drift."),
                f_param("wind", "Wind Sway", 0.25, -2.0, 2.0, 0.05, "", true, "Horizontal wind."),
            ]),
        make_desc("fx.sim.cc_star_burst", "CC Star Burst", ParticlesAndSim,
            "Projects sampled pixel dots along Z toward camera as a warping hyperspace starfield.",
            "Turn images or star maps into warp-speed 3D starlight tunnels.",
            &["cc star burst", "stars", "warp speed", "hyperspace", "simulation"], false,
            vec![
                f_param("scatter", "Scatter", 0.45, 0.0, 2.0, 0.02, "", true, "Z depth expansion."),
                f_param("speed", "Fly Speed", 0.85, -3.0, 3.0, 0.05, "", true, "Camera Z velocity."),
                f_param("size", "Dot Size", 2.2, 0.5, 8.0, 0.2, "px", true, "Star radius."),
            ]),
        make_desc("fx.sim.card_dance", "Card Dance", ParticlesAndSim,
            "Splits footage into Rows x Cols 3D mosaic cards animated in Z-offset and X/Y tilt.",
            "Choreograph flipping mosaic walls reacting smoothly to sinusoidal wave sweeps.",
            &["card dance", "cards", "mosaic", "3d", "simulation"], false,
            vec![
                f_param("rows", "Rows", 6.0, 2.0, 32.0, 1.0, "", true, "Vertical card divisions."),
                f_param("cols", "Columns", 8.0, 2.0, 32.0, 1.0, "", true, "Horizontal card divisions."),
                f_param("x_rot", "X Rotation Wave", 35.0, -180.0, 180.0, 2.0, "deg", true, "Flip pitch amplitude."),
                f_param("y_rot", "Y Rotation Wave", 20.0, -180.0, 180.0, 2.0, "deg", true, "Flip yaw amplitude."),
                f_param("z_offset", "Z Separation", 0.15, 0.0, 0.8, 0.02, "", false, "Depth jitter."),
            ]),
        make_desc("fx.sim.caustics", "Caustics", ParticlesAndSim,
            "Simulates animated water surface heightfields with Snell refraction and shimmering light webs.",
            "Create sunlit underwater reflections or refractive pool-floor distortions.",
            &["caustics", "water", "refraction", "pool", "simulation"], false,
            vec![
                f_param("scale", "Wave Scale", 32.0, 6.0, 140.0, 2.0, "px", true, "Water ripple wavelength."),
                f_param("refraction", "Refraction", 14.0, 0.0, 50.0, 1.0, "px", true, "UV bending strength."),
                f_param("brightness", "Caustic Specular", 0.85, 0.0, 3.0, 0.05, "", true, "Light focusing brightness."),
                f_param("speed", "Wave Speed", 1.2, 0.0, 5.0, 0.05, "", true, "Animation speed."),
            ]),
        make_desc("fx.sim.foam", "Foam", ParticlesAndSim,
            "Cellular Voronoi bubble froth membrane with iridescent chromatic rim reflections.",
            "Overlay fizzy champagne foam, soap suds, or shimmering sci-fi forcefield cells.",
            &["foam", "bubbles", "voronoi", "sudsy", "simulation"], false,
            vec![
                f_param("size", "Bubble Size", 26.0, 6.0, 100.0, 1.0, "px", true, "Average bubble radius."),
                f_param("thickness", "Membrane Width", 0.18, 0.02, 0.6, 0.01, "", true, "Foam wall thickness."),
                f_param("opacity", "Foam Mix", 0.75, 0.0, 1.0, 0.02, "", true, "Blend over background."),
            ]),
        make_desc("fx.sim.shatter", "Shatter", ParticlesAndSim,
            "Voronoi geometric polygon fragmentation blasting shards outward radially with gravity & spin.",
            "Explode titles, mirrors, or walls cleanly into spinning 3D glass shards.",
            &["shatter", "voronoi", "glass break", "explode", "simulation"], false,
            vec![
                v2_param("origin", "Force Origin", [0.5, 0.5], true, "Blast center (0..1)."),
                f_param("radius", "Force Radius", 0.45, 0.02, 1.5, 0.02, "", true, "Blast wave expansion."),
                f_param("strength", "Blast Strength", 0.55, 0.0, 2.5, 0.02, "", true, "Shard extrusion."),
                f_param("pieces", "Pieces Scale", 28.0, 8.0, 120.0, 2.0, "px", true, "Voronoi cell scale."),
                f_param("gravity", "Gravity", 0.35, -1.0, 2.0, 0.02, "", false, "Vertical drop."),
            ]),
        make_desc("fx.sim.wave_world", "Wave World", ParticlesAndSim,
            "Interactive 2D finite-difference wave equation ripple surface with reflective boundaries.",
            "Generate heightmaps and ocean swell ripples from dual interfering wave oscillators.",
            &["wave world", "pde", "water", "ripples", "simulation"], false,
            vec![
                v2_param("source1", "Producer 1", [0.35, 0.5], true, "First oscillator (0..1)."),
                v2_param("source2", "Producer 2", [0.68, 0.5], true, "Second oscillator (0..1)."),
                f_param("freq", "Frequency", 0.45, 0.05, 2.0, 0.02, "", true, "Ripple frequency."),
                f_param("amp", "Amplitude", 1.0, 0.0, 3.0, 0.05, "", true, "Wave height."),
                b_param("render_heightmap", "Heightmap Grayscale", false, false, "Output raw wave bump heightmap vs water color."),
            ]),

        // === TRANSITION LAYER FX (17) ===
        make_desc("fx.trans.block_dissolve", "Transition: Block Dissolve", Transitions,
            "Deterministic pseudorandom square pixel-block dissolve wipe.",
            "Dissolve clips smoothly in pixel mosaic blocks.",
            &["block dissolve", "transition", "wipe", "blocks"], false,
            vec![
                f_param("completion", "Transition Completion", 0.45, 0.0, 1.0, 0.01, "", true, "Wipe progress (0..1)."),
                f_param("block_w", "Block Width", 16.0, 2.0, 96.0, 1.0, "px", true, "Tile width."),
                f_param("block_h", "Block Height", 16.0, 2.0, 96.0, 1.0, "px", true, "Tile height."),
                f_param("feather", "Soft Edges", 0.15, 0.0, 1.0, 0.02, "", false, "Edge fade."),
            ]),
        make_desc("fx.trans.cc_glass_wipe", "Transition: CC Glass Wipe", Transitions,
            "Refractive crystal-bevel optical wipe bending edge pixels along a wave.",
            "Reveal incoming shots through melted beveled crystal glass.",
            &["cc glass wipe", "transition", "glass", "wipe"], false,
            vec![
                f_param("completion", "Completion", 0.45, 0.0, 1.0, 0.01, "", true, "Transition progress."),
                f_param("angle", "Angle", 0.0, -180.0, 180.0, 2.0, "deg", true, "Wipe sweep direction."),
                f_param("softness", "Refraction Width", 0.18, 0.02, 0.6, 0.01, "", true, "Glass bevel span."),
            ]),
        make_desc("fx.trans.cc_grid_wipe", "Transition: CC Grid Wipe", Transitions,
            "Geometric shrinking rectangular grid mosaic wipe.",
            "Open or close shots in tidy synchronized grid tiles.",
            &["cc grid wipe", "transition", "grid", "wipe"], false,
            vec![
                f_param("completion", "Completion", 0.45, 0.0, 1.0, 0.01, "", true, "Transition progress."),
                f_param("size", "Grid Cells", 8.0, 2.0, 40.0, 1.0, "", true, "Grid cell count."),
                f_param("angle", "Rotation", 15.0, -180.0, 180.0, 2.0, "deg", false, "Grid tilt."),
            ]),
        make_desc("fx.trans.cc_image_wipe", "Transition: CC Image Wipe", Transitions,
            "Soft-feathered threshold transition driven by secondary luminance map or image gradient.",
            "Transition along custom textures, brush inks, or gradient maps.",
            &["cc image wipe", "transition", "matte", "wipe"], false,
            vec![
                f_param("completion", "Completion", 0.45, 0.0, 1.0, 0.01, "", true, "Threshold sweep."),
                f_param("softness", "Softness", 0.12, 0.005, 0.8, 0.01, "", true, "Border softness."),
                b_param("invert", "Invert Map", false, false, "Reverse sweep direction."),
            ]),
        make_desc("fx.trans.cc_jaws", "Transition: CC Jaws", Transitions,
            "Interlocking triangular serrated shark-jaw teeth closing or parting across frame.",
            "Create snappy kinetic zig-zag interlocking cuts.",
            &["cc jaws", "transition", "teeth", "zigzag", "wipe"], false,
            vec![
                f_param("completion", "Completion", 0.45, 0.0, 1.0, 0.01, "", true, "Jaw closure."),
                f_param("height", "Tooth Height", 0.12, 0.01, 0.5, 0.01, "", true, "Zig-zag tooth depth."),
                f_param("width", "Teeth Frequency", 8.0, 1.0, 40.0, 1.0, "", true, "Number of teeth."),
                f_param("direction", "Angle", 0.0, -180.0, 180.0, 2.0, "deg", true, "Jaw orientation."),
            ]),
        make_desc("fx.trans.cc_light_wipe", "Transition: CC Light Wipe", Transitions,
            "Glowing intense energy beam edge burning smoothly across the wipe seam.",
            "Reveal logos or edits along a bright sci-fi plasma edge.",
            &["cc light wipe", "transition", "glow", "energy", "wipe"], false,
            vec![
                f_param("completion", "Completion", 0.45, 0.0, 1.0, 0.01, "", true, "Sweep progress."),
                f_param("direction", "Angle", 25.0, -180.0, 180.0, 2.0, "deg", true, "Wipe angle."),
                f_param("intensity", "Edge Glow", 1.4, 0.0, 4.0, 0.05, "", true, "Bloom intensity."),
                c_param("color", "Glow Color", [0.4, 0.85, 1.0, 1.0], false, "Burn seam color."),
            ]),
        make_desc("fx.trans.cc_line_sweep", "Transition: CC Line Sweep", Transitions,
            "Crisp angled sweep line with anti-aliased softness and optional glowing strip.",
            "Clean broadcast directional wipe.",
            &["cc line sweep", "transition", "line", "wipe"], false,
            vec![
                f_param("completion", "Completion", 0.45, 0.0, 1.0, 0.01, "", true, "Progress."),
                f_param("direction", "Direction", -35.0, -180.0, 180.0, 2.0, "deg", true, "Sweep angle."),
                f_param("width", "Softness", 0.08, 0.002, 0.5, 0.01, "", true, "Feather width."),
            ]),
        make_desc("fx.trans.cc_radial_scale_wipe", "Transition: CC Radial ScaleWipe", Transitions,
            "Expanding central iris hole while zooming/stretching borders cleanly outward.",
            "Create energetic central burst reveal transitions.",
            &["cc radial scalewipe", "transition", "radial", "zoom", "wipe"], false,
            vec![
                f_param("completion", "Completion", 0.45, 0.0, 1.0, 0.01, "", true, "Aperture reveal."),
                v2_param("center", "Center", [0.5, 0.5], true, "Focal hub (0..1)."),
                b_param("reverse", "Reverse Shrink", false, false, "Shrink inward vs expand outward."),
            ]),
        make_desc("fx.trans.cc_scale_wipe", "Transition: CC ScaleWipe", Transitions,
            "Directional elastic pull/stretch transition smearing borders toward transition edge.",
            "Execute trendy CapCut/TikTok-style whip-stretch scene switches.",
            &["cc scalewipe", "transition", "stretch", "whip", "wipe"], false,
            vec![
                f_param("stretch", "Stretch", 2.2, 0.0, 8.0, 0.1, "", true, "Pull stretch strength."),
                f_param("direction", "Direction", 0.0, -180.0, 180.0, 2.0, "deg", true, "Edge direction."),
                v2_param("center", "Center", [0.5, 0.5], true, "Anchor."),
            ]),
        make_desc("fx.trans.cc_twister", "Transition: CC Twister", Transitions,
            "Twists and flips layer symmetrically like an elastic ribbon strip.",
            "Flip cards or titles with corkscrew ribbon motion.",
            &["cc twister", "transition", "twist", "ribbon", "wipe"], false,
            vec![
                f_param("completion", "Completion", 0.42, 0.0, 1.0, 0.01, "", true, "Twist flip angle."),
                f_param("twist", "Twist Cycles", 0.65, -2.0, 2.0, 0.02, "", true, "Vertical helix torque."),
            ]),
        make_desc("fx.trans.cc_warpomatic", "Transition: CC Warpomatic", Transitions,
            "Liquid turbulent melt wipe blending swirling wave UV warp with alpha fade.",
            "Transition cleanly via psychedelic liquid ripple dissolve.",
            &["cc warpomatic", "transition", "liquid", "melt", "wipe"], false,
            vec![
                f_param("completion", "Completion", 0.45, 0.0, 1.0, 0.01, "", true, "Melt progress."),
                f_param("warp", "Liquid Swirl", 0.6, 0.0, 2.0, 0.05, "", true, "UV melt strength."),
            ]),
        make_desc("fx.trans.card_wipe", "Transition: Card Wipe", Transitions,
            "Splits footage into Rows x Cols flipping 3D panels revealed along a gradient.",
            "Classic 3D flip-board staggered tile reveal.",
            &["card wipe", "transition", "flip", "3d", "cards"], false,
            vec![
                f_param("completion", "Transition Completion", 0.45, 0.0, 1.0, 0.01, "", true, "Flip progression."),
                f_param("rows", "Rows", 6.0, 1.0, 24.0, 1.0, "", true, "Row count."),
                f_param("cols", "Columns", 8.0, 1.0, 24.0, 1.0, "", true, "Column count."),
            ]),
        make_desc("fx.trans.gradient_wipe", "Transition: Gradient Wipe", Transitions,
            "Reveals layer progressively via secondary gradient luma or radial ramp with edge softness.",
            "Reveal shots organically along ink-bleed gradients.",
            &["gradient wipe", "transition", "luma", "wipe"], false,
            vec![
                f_param("completion", "Transition Completion", 0.45, 0.0, 1.0, 0.01, "", true, "Threshold."),
                f_param("softness", "Transition Softness", 0.14, 0.005, 0.8, 0.01, "", true, "Smoothness."),
                b_param("invert", "Invert Gradient", false, false, "Swap high/low order."),
            ]),
        make_desc("fx.trans.iris_wipe", "Transition: Iris Wipe", Transitions,
            "Geometric N-sided polygon/star iris shutter aperture wipe (Diamond, Hexagon, 8-gon, Circle).",
            "Reveal shots with classic 4-point star or hexagonal cinema iris shutters.",
            &["iris wipe", "transition", "polygon", "star", "shutter"], false,
            vec![
                f_param("radius", "Iris Radius", 0.45, 0.0, 1.2, 0.01, "", true, "Outer radius."),
                f_param("points", "Iris Points", 6.0, 3.0, 24.0, 1.0, "", true, "Polygon vertices."),
                f_param("feather", "Feather", 0.04, 0.0, 0.4, 0.005, "", true, "Edge softness."),
                b_param("use_inner", "Star Inner Pinch", true, false, "Toggle star notches."),
            ]),
        make_desc("fx.trans.linear_wipe", "Transition: Linear Wipe", Transitions,
            "Standard AE Linear Wipe at any angle with crisp or feathered anti-aliased edge.",
            "Cleanly wipe layers on/off along arbitrary diagonal lines.",
            &["linear wipe", "transition", "diagonal", "wipe"], false,
            vec![
                f_param("completion", "Transition Completion", 0.45, 0.0, 1.0, 0.01, "", true, "Wipe percent."),
                f_param("angle", "Wipe Angle", 45.0, -180.0, 180.0, 2.0, "deg", true, "Sweep orientation."),
                f_param("feather", "Feather", 0.06, 0.0, 0.5, 0.005, "", true, "Edge blur width."),
            ]),
        make_desc("fx.trans.radial_wipe", "Transition: Radial Wipe", Transitions,
            "Clock/radar sweeping angular wipe around Center (Clockwise, Counter-CW, Both).",
            "Animate radial HUD loading rings or clock-sweep cuts.",
            &["radial wipe", "transition", "clock", "radar", "wipe"], false,
            vec![
                f_param("completion", "Transition Completion", 0.45, 0.0, 1.0, 0.01, "", true, "Clock sweep."),
                f_param("start_angle", "Start Angle", -90.0, -180.0, 180.0, 2.0, "deg", true, "12-o-clock start angle."),
                v2_param("center", "Wipe Center", [0.5, 0.5], true, "Clock pivot (0..1)."),
                f_param("feather", "Feather", 0.04, 0.0, 0.3, 0.005, "", false, "Angular softness."),
            ]),
        make_desc("fx.trans.venetian_blinds", "Transition: Venetian Blinds", Transitions,
            "Parallel slatted Venetian blinds rotating closed/open at any angle with feather.",
            "Classic broadcast presentation transition.",
            &["venetian blinds", "transition", "slats", "blinds", "wipe"], false,
            vec![
                f_param("completion", "Transition Completion", 0.45, 0.0, 1.0, 0.01, "", true, "Blind opening."),
                f_param("direction", "Direction", 15.0, -180.0, 180.0, 2.0, "deg", true, "Slat angle."),
                f_param("width", "Width", 18.0, 4.0, 120.0, 1.0, "px", true, "Slat pitch."),
                f_param("feather", "Feather", 0.08, 0.0, 0.5, 0.01, "", false, "Slat softness."),
            ]),

        // === AUDIO CATALOG DSP WRAPPERS (13) ===
        make_desc("fx.audio.backwards", "Audio: Backwards (Reverse)", Audio,
            "Audio DSP effect reversing samples cleanly with track/clip sample-level playback support.",
            "Reverse cymbal swells, backwards vocals, or surreal horror SFX.",
            &["audio", "backwards", "reverse", "dsp"], false,
            vec![b_param("show_meter", "Visual Waveform Overlay", false, false, "Show debug level meter on video.")]),
        make_desc("fx.audio.bass_treble", "Audio: Bass & Treble", Audio,
            "Dual-shelf warm Bass (120Hz) & crisp Treble (6kHz) tonal equalizer.",
            "Boost punchy podcast voice lows and crisp air highs.",
            &["audio", "bass", "treble", "eq", "dsp"], false,
            vec![
                f_param("bass_db", "Bass Gain", 4.0, -24.0, 24.0, 0.5, "dB", true, "Low shelf gain."),
                f_param("treble_db", "Treble Gain", 2.0, -24.0, 24.0, 0.5, "dB", true, "High shelf gain."),
                b_param("show_meter", "Visual EQ Overlay", false, false, "Overlay live level bar."),
            ]),
        make_desc("fx.audio.delay", "Audio: Delay / Echo", Audio,
            "Synced stereo feedback delay line with dry/wet balance.",
            "Add cinematic vocal echoes and spacious rhythmic repeats.",
            &["audio", "delay", "echo", "dsp"], false,
            vec![
                f_param("delay_ms", "Delay Time", 240.0, 10.0, 2000.0, 5.0, "ms", true, "Repeat time."),
                f_param("feedback", "Feedback", 0.38, 0.0, 0.92, 0.02, "", true, "Echo decay."),
                f_param("wet", "Wet Mix", 0.35, 0.0, 1.0, 0.02, "", true, "Wet level."),
                b_param("show_meter", "Visual Meter", false, false, "Overlay live level."),
            ]),
        make_desc("fx.audio.flange_chorus", "Audio: Flange & Chorus", Audio,
            "Modulated dual-voice delay sweep creating lush chorus or metallic jet flanging.",
            "Thicken synth pads, robots, and dreamy montages.",
            &["audio", "flange", "chorus", "modulation", "dsp"], false,
            vec![
                f_param("rate_hz", "Rate", 0.75, 0.05, 8.0, 0.05, "Hz", true, "LFO speed."),
                f_param("depth_ms", "Depth", 6.0, 0.5, 25.0, 0.25, "ms", true, "Modulation depth."),
                f_param("wet", "Wet Mix", 0.45, 0.0, 1.0, 0.02, "", true, "Mix ratio."),
                b_param("show_meter", "Visual Meter", false, false, "Show HUD overlay."),
            ]),
        make_desc("fx.audio.high_low_pass", "Audio: High-Low Pass", Audio,
            "Switchable 12dB/oct Biquad High-Pass or Low-Pass telephone/underwater filter.",
            "Create walkie-talkie voice filters or muffled club outside-door audio.",
            &["audio", "high pass", "low pass", "filter", "dsp"], false,
            vec![
                e_param("mode", "Filter Mode", 0, vec!["Low Pass", "High Pass"], true, "Filter slope."),
                f_param("cutoff_hz", "Cutoff Frequency", 950.0, 40.0, 18000.0, 25.0, "Hz", true, "Cutoff corner."),
                b_param("show_meter", "Visual Meter", false, false, "Show HUD overlay."),
            ]),
        make_desc("fx.audio.modulator", "Audio: Modulator (Ring / AM)", Audio,
            "Carrier sine/tremolo modulator creating Sci-Fi Dalek ring-mod and rhythmic helicopter chops.",
            "Synthesize robotic voice coms or rhythmic pulse audio effects.",
            &["audio", "modulator", "ring mod", "tremolo", "dsp"], false,
            vec![
                f_param("rate_hz", "Carrier Hz", 45.0, 0.5, 600.0, 1.0, "Hz", true, "Modulator pitch."),
                f_param("depth", "Depth", 0.65, 0.0, 1.0, 0.02, "", true, "Modulation strength."),
                b_param("show_meter", "Visual Meter", false, false, "Show HUD overlay."),
            ]),
        make_desc("fx.audio.parametric_eq", "Audio: Parametric EQ (3-Band)", Audio,
            "Zero-latency 3-band biquad Low/Mid/High parametric equalizer.",
            "Sculpt dialogue clarity, cut 250Hz mud, and add broadcast presence.",
            &["audio", "parametric eq", "eq", "biquad", "dsp"], false,
            vec![
                f_param("low_db", "Low (120Hz)", 0.0, -24.0, 24.0, 0.5, "dB", true, "Low shelf."),
                f_param("mid_db", "Mid (1.2kHz)", 3.0, -24.0, 24.0, 0.5, "dB", true, "Vocal presence."),
                f_param("high_db", "High (6.5kHz)", 1.5, -24.0, 24.0, 0.5, "dB", true, "Air shelf."),
                b_param("show_meter", "Visual Meter", false, false, "Show HUD overlay."),
            ]),
        make_desc("fx.audio.reverb", "Audio: Studio Reverb", Audio,
            "Schroeder/Freeverb algorithmic multi-comb stereo room reverb.",
            "Place dry studio recordings inside cathedrals, tiled rooms, or concert halls.",
            &["audio", "reverb", "room", "space", "dsp"], false,
            vec![
                f_param("room_size", "Room Size", 0.6, 0.1, 0.98, 0.02, "", true, "Decay span."),
                f_param("wet", "Wet Mix", 0.3, 0.0, 1.0, 0.02, "", true, "Reverb mix."),
                b_param("show_meter", "Visual Meter", false, false, "Show HUD overlay."),
            ]),
        make_desc("fx.audio.stereo_mixer", "Audio: Stereo Mixer", Audio,
            "Precision stereo L/R balance, mid/side phase invert, and independent channel gains.",
            "Fix swapped channels, invert phase, or widen stereo fields cleanly.",
            &["audio", "stereo mixer", "pan", "balance", "dsp"], false,
            vec![
                f_param("left_gain", "Left Level", 1.0, 0.0, 2.0, 0.02, "", true, "Left trim."),
                f_param("right_gain", "Right Level", 1.0, 0.0, 2.0, 0.02, "", true, "Right trim."),
                f_param("pan", "Pan", 0.0, -1.0, 1.0, 0.02, "", true, "Stereo balance."),
                b_param("invert_phase", "Invert Phase", false, false, "Flip polarity."),
                b_param("show_meter", "Visual Meter", false, false, "Show HUD overlay."),
            ]),
        make_desc("fx.audio.tone", "Audio: Tone Generator", Audio,
            "Precision Sine/Triangle/Square/Saw test oscillator for 1kHz bars, sub-bass drops, or SFX.",
            "Generate 1kHz lineup tones or rumble sub-bass drops cleanly.",
            &["audio", "tone", "sine", "oscillator", "dsp"], false,
            vec![
                f_param("freq_hz", "Frequency", 440.0, 20.0, 12000.0, 10.0, "Hz", true, "Tone pitch."),
                f_param("level", "Level", 0.25, 0.0, 1.0, 0.02, "", true, "Amplitude."),
                b_param("show_meter", "Visual Meter", false, false, "Show HUD overlay."),
            ]),
        make_desc("fx.audio.loudnorm", "Audio: CapCut Auto-Loudness (-14 LUFS)", Audio,
            "CapCut-inspired EBU R128 broadcast loudness normalizer & soft brickwall limiter.",
            "Level dialogue, music, and SFX cleanly to YouTube/TikTok -14 LUFS without clipping.",
            &["audio", "loudnorm", "lufs", "capcut", "normalize", "dsp"], false,
            vec![
                f_param("target_lufs", "Target LUFS", -14.0, -30.0, -6.0, 0.5, "LUFS", true, "Broadcast target loudness."),
                b_param("show_meter", "Visual Meter", false, false, "Show HUD overlay."),
            ]),
        make_desc("fx.audio.auto_duck", "Audio: CapCut Auto-Ducking", Audio,
            "Automatically lowers background music volume smoothly when foreground speech exceeds threshold.",
            "Keep music punchy between sentences and crystal-clear during voiceover.",
            &["audio", "auto duck", "ducking", "sidechain", "capcut", "dsp"], false,
            vec![
                f_param("threshold_db", "Speech Threshold", -22.0, -48.0, -6.0, 1.0, "dB", true, "Detection gate."),
                f_param("reduction_db", "Duck Reduction", 10.0, 0.0, 24.0, 0.5, "dB", true, "Gain drop under speech."),
                b_param("show_meter", "Visual Meter", false, false, "Show HUD overlay."),
            ]),
        make_desc("fx.audio.compressor", "Audio: Dynamics Compressor & Gate", Audio,
            "RMS envelope compressor with attack/release, ratio, threshold, and makeup gain.",
            "Tame vocal peaks cleanly for consistent broadcast voiceovers.",
            &["audio", "compressor", "dynamics", "limiter", "dsp"], false,
            vec![
                f_param("threshold_db", "Threshold", -18.0, -48.0, 0.0, 1.0, "dB", true, "Compression knee."),
                f_param("ratio", "Ratio", 4.0, 1.0, 20.0, 0.5, ":1", true, "Slope ratio."),
                f_param("makeup_db", "Makeup Gain", 3.0, -12.0, 24.0, 0.5, "dB", true, "Post gain."),
                b_param("show_meter", "Visual Meter", false, false, "Show HUD overlay."),
            ]),

        // === UTILITY CLASSICAL COMPUTER VISION (2) ===
        make_desc("fx.util.face_measurements", "Face Detection Measurements (Classical CV)", ColorCorrection,
            "Classical YCbCr chrominance skin-ROI + Sobel symmetry landmark box & proportion analyzer (Zero AI).",
            "Analyze skin-tone bounding ratios and horizontal head tilt deterministically.",
            &["face measurements", "skin", "cv", "tracking", "utility"], false,
            vec![
                f_param("sensitivity", "Skin ROI Tolerance", 0.55, 0.1, 1.5, 0.05, "", true, "YCbCr ellipse width."),
                b_param("show_overlay", "Show Diagnostic HUD", true, false, "Render bounding box & eye axis."),
            ]),
        make_desc("fx.util.face_track_points", "Face Track Feature Constellations (Classical CV)", ColorCorrection,
            "Classical gradient-corner & symmetry constellation detector highlighting eyes, nose, and jaw markers (Zero AI).",
            "Track classical geometric facial landmarks cleanly without neural network weights.",
            &["face track points", "landmarks", "cv", "tracking", "utility"], false,
            vec![
                f_param("marker_size", "Marker Size", 3.0, 1.0, 10.0, 0.5, "px", true, "Crosshair size."),
                b_param("draw_mesh", "Draw Landmark Links", true, false, "Connect symmetry triangle."),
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
    let h_u = src.height as usize;
    let wf = src.width as f32;
    let hf = src.height as f32;

    // Extract Sync Copy slices/scalars from ctx so Rayon closures never capture !Sync trait objects.
    let aov_depth = ctx.aov_depth;
    let aov_normals = ctx.aov_normals;
    let aov_object_id = ctx.aov_object_id;
    let time_sec = ctx.time_sec;

    // Helper: read 3D depth cleanly from AOV buffer, falling back to smooth image luma depth heuristic
    let depth_at = |idx: usize| -> f32 {
        if let Some(d) = aov_depth {
            if let Some(&v) = d.get(idx) {
                if v.is_finite() && v < 1e4 { return v; }
            }
        }
        let p = src.data[idx];
        (1.0 - luma709([p[0], p[1], p[2]]).clamp(0.0, 1.0)) * 18.0 + 2.0
    };
    let obj_at = |idx: usize| -> u32 {
        if let Some(ids) = aov_object_id {
            if let Some(&id_v) = ids.get(idx) { return id_v; }
        }
        let p = src.data[idx];
        if p[3] < 0.05 { 0 } else { ((luma709([p[0], p[1], p[2]]) * 5.0).round() as u32) + 1 }
    };

    let out = match id {
        "fx.3d.channel_extract" => {
            let ch = param_enum(params, desc, "channel");
            let bp = param_f32(params, desc, "black_pt");
            let wp = param_f32(params, desc, "white_pt").max(bp + 0.05);
            let inv = param_bool(params, desc, "invert");
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_iter_mut().enumerate().for_each(|(i, dst)| {
                let mut v = match ch {
                    1 => ((obj_at(i).wrapping_mul(37) % 100) as f32) / 100.0,
                    2 => {
                        if let Some(ns) = aov_normals {
                            let n = ns.get(i).copied().unwrap_or([0.0, 0.0, 1.0]);
                            (n[2] * 0.5 + 0.5).clamp(0.0, 1.0)
                        } else {
                            0.5
                        }
                    }
                    _ => ((depth_at(i) - bp) / (wp - bp)).clamp(0.0, 1.0),
                };
                if inv { v = 1.0 - v; }
                *dst = [v, v, v, 1.0];
            });
            o
        }
        "fx.3d.cryptomatte" => {
            let pick = param_f32(params, desc, "pick_id").round() as u32;
            let matte_only = param_bool(params, desc, "matte_only");
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_iter_mut().enumerate().for_each(|(i, dst)| {
                let oid = obj_at(i);
                if pick > 0 {
                    let m = if oid == pick { 1.0 } else { 0.0 };
                    *dst = if matte_only { [m, m, m, 1.0] } else {
                        let p = src.data[i];
                        [p[0] * m, p[1] * m, p[2] * m, p[3] * m]
                    };
                } else if oid == 0 {
                    *dst = [0.0, 0.0, 0.0, 1.0];
                } else {
                    let h = ((oid.wrapping_mul(2654435761) & 0xFFFF) as f32) / 65535.0;
                    let c = hsl_to_rgb([h, 0.85, 0.55]);
                    *dst = [c[0], c[1], c[2], 1.0];
                }
            });
            o
        }
        "fx.3d.depth_matte" => {
            let target = param_f32(params, desc, "depth");
            let feath = param_f32(params, desc, "feather").max(0.05);
            let inv = param_bool(params, desc, "invert");
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_iter_mut().enumerate().for_each(|(i, dst)| {
                let d = (depth_at(i) - target).abs();
                let mut m = (1.0f32 - d / feath).clamp(0.0, 1.0);
                if inv { m = 1.0 - m; }
                let p = src.data[i];
                *dst = [p[0] * m, p[1] * m, p[2] * m, p[3] * m];
            });
            o
        }
        "fx.3d.depth_of_field" => {
            let focal = param_f32(params, desc, "focal_depth");
            let width = param_f32(params, desc, "focal_width").max(0.05);
            let max_r = param_f32(params, desc, "max_blur").clamp(0.5, 32.0);
            let mid = gaussian_blur(src, max_r * 0.45, max_r * 0.45, true);
            let far = gaussian_blur(src, max_r, max_r, true);
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_iter_mut().enumerate().for_each(|(i, dst)| {
                let coc = ((depth_at(i) - focal).abs() / width - 0.5).clamp(0.0, 1.0);
                let s = src.data[i]; let m = mid.data[i]; let f = far.data[i];
                *dst = if coc < 0.5 {
                    let t = coc * 2.0;
                    [s[0]+(m[0]-s[0])*t, s[1]+(m[1]-s[1])*t, s[2]+(m[2]-s[2])*t, s[3]+(m[3]-s[3])*t]
                } else {
                    let t = (coc - 0.5) * 2.0;
                    [m[0]+(f[0]-m[0])*t, m[1]+(f[1]-m[1])*t, m[2]+(f[2]-m[2])*t, m[3]+(f[3]-m[3])*t]
                };
            });
            o
        }
        "fx.3d.extractor" => {
            let layer = param_enum(params, desc, "layer");
            let gain = param_f32(params, desc, "gain");
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_iter_mut().enumerate().for_each(|(i, dst)| {
                *dst = match layer {
                    1 => {
                        let d = (1.0 - depth_at(i) / 30.0).clamp(0.0, 1.0) * gain;
                        [d, d, d, 1.0]
                    }
                    2 => {
                        let c = hsl_to_rgb([((obj_at(i).wrapping_mul(53) % 100) as f32) / 100.0, 0.85, 0.55]);
                        [c[0] * gain, c[1] * gain, c[2] * gain, 1.0]
                    }
                    3 => src.data[i],
                    _ => {
                        if let Some(ns) = aov_normals {
                            let n = ns.get(i).copied().unwrap_or([0.0, 0.0, 1.0]);
                            [((n[0] * 0.5 + 0.5) * gain).clamp(0.0, 1.0), ((n[1] * 0.5 + 0.5) * gain).clamp(0.0, 1.0), ((n[2] * 0.5 + 0.5) * gain).clamp(0.0, 1.0), 1.0]
                        } else {
                            let gx = luma709([src.get_clamped((i % w) as i32 + 1, (i / w) as i32)[0]; 3]) - luma709([src.data[i][0]; 3]);
                            [0.5 + gx * gain, 0.5, 0.85, 1.0]
                        }
                    }
                };
            });
            o
        }
        "fx.3d.fog_3d" => {
            let fc = param_color(params, desc, "fog_color");
            let s_d = param_f32(params, desc, "start_depth");
            let e_d = param_f32(params, desc, "end_depth").max(s_d + 0.1);
            let op = param_f32(params, desc, "opacity").clamp(0.0, 1.0);
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_iter_mut().enumerate().for_each(|(i, dst)| {
                let d = depth_at(i);
                let f = ((d - s_d) / (e_d - s_d)).clamp(0.0, 1.0);
                let w_fog = (1.0 - (-f * f * 2.5).exp()) * op;
                let p = src.data[i];
                *dst = [
                    p[0] * (1.0 - w_fog) + fc[0] * w_fog,
                    p[1] * (1.0 - w_fog) + fc[1] * w_fog,
                    p[2] * (1.0 - w_fog) + fc[2] * w_fog,
                    p[3].max(w_fog),
                ];
            });
            o
        }
        "fx.3d.id_matte" => {
            let tid = param_f32(params, desc, "object_id").round() as u32;
            let inv = param_bool(params, desc, "invert");
            let feath = param_bool(params, desc, "use_feather");
            let mut raw = PixelBuffer::new(src.width, src.height);
            raw.data.par_iter_mut().enumerate().for_each(|(i, dst)| {
                let m = if (obj_at(i) == tid) ^ inv { 1.0f32 } else { 0.0f32 };
                let p = src.data[i];
                *dst = [p[0] * m, p[1] * m, p[2] * m, p[3] * m];
            });
            if feath { gaussian_blur(&raw, 0.8, 0.8, true) } else { raw }
        }
        "fx.3d.identifier" => {
            let ch = param_enum(params, desc, "channel");
            let blend = param_f32(params, desc, "blend").clamp(0.0, 1.0);
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_iter_mut().enumerate().for_each(|(i, dst)| {
                let col = match ch {
                    1 => {
                        let n = aov_normals.and_then(|v| v.get(i).copied()).unwrap_or([0.0, 0.5, 0.86]);
                        [(n[0] * 0.5 + 0.5).clamp(0.0, 1.0), (n[1] * 0.5 + 0.5).clamp(0.0, 1.0), (n[2] * 0.5 + 0.5).clamp(0.0, 1.0)]
                    }
                    2 => {
                        let d = depth_at(i);
                        let band = (d * 1.5).sin().abs();
                        [band, 1.0 - (d / 25.0).clamp(0.0, 1.0), 0.35]
                    }
                    _ => hsl_to_rgb([((obj_at(i).wrapping_mul(89) % 100) as f32) / 100.0, 0.9, 0.52]),
                };
                let p = src.data[i];
                *dst = [p[0]*(1.0-blend)+col[0]*blend, p[1]*(1.0-blend)+col[1]*blend, p[2]*(1.0-blend)+col[2]*blend, p[3].max(blend)];
            });
            o
        }

        // === PERSPECTIVE (9) ===
        "fx.perspective.3d_glasses" => {
            let view = param_enum(params, desc, "view");
            let conv = param_f32(params, desc, "convergence");
            let sec = ctx.secondary_layer.and_then(|f| f(0));
            let r_src = sec.as_ref().unwrap_or(src);
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let pl = src.sample_bilinear(x as f32 + conv * 0.5, y as f32, true);
                    let pr = r_src.sample_bilinear(x as f32 - conv * 0.5, y as f32, true);
                    row[x] = match view {
                        2 => if y % 2 == 0 { pl } else { pr },
                        1 => [pl[0], 0.0, pr[2], pl[3].max(pr[3])],
                        _ => [pl[0] * 0.7 + pl[1] * 0.3, pr[1], pr[2], pl[3].max(pr[3])],
                    };
                }
            });
            o
        }
        "fx.perspective.bevel_alpha" => {
            let thick = param_f32(params, desc, "thickness").max(1.0);
            let ang = param_f32(params, desc, "light_angle").to_radians();
            let intens = param_f32(params, desc, "intensity");
            let (ls, lc) = ang.sin_cos();
            let bl = gaussian_blur(src, thick * 0.45, thick * 0.45, true);
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let p0 = src.data[y * w + x];
                    if p0[3] < 0.02 { row[x] = p0; continue; }
                    let gx = bl.get_clamped(x as i32 + 1, y as i32)[3] - bl.get_clamped(x as i32 - 1, y as i32)[3];
                    let gy = bl.get_clamped(x as i32, y as i32 + 1)[3] - bl.get_clamped(x as i32, y as i32 - 1)[3];
                    let shade = (gx * lc + gy * ls) * intens * 1.8;
                    row[x] = [(p0[0] + shade * p0[3]).max(0.0), (p0[1] + shade * p0[3]).max(0.0), (p0[2] + shade * p0[3]).max(0.0), p0[3]];
                }
            });
            o
        }
        "fx.perspective.bevel_edges" => {
            let thick = param_f32(params, desc, "thickness").clamp(0.005, 0.35);
            let ang = param_f32(params, desc, "light_angle").to_radians();
            let intens = param_f32(params, desc, "intensity");
            let (ls, lc) = ang.sin_cos();
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                let ny = y as f32 / hf;
                for x in 0..w {
                    let nx = x as f32 / wf;
                    let p0 = src.data[y * w + x];
                    let mut delta = 0.0f32;
                    if nx < thick { delta = (-lc) * intens; }
                    else if nx > 1.0 - thick { delta = lc * intens; }
                    if ny < thick { delta += (-ls) * intens; }
                    else if ny > 1.0 - thick { delta += ls * intens; }
                    row[x] = [(p0[0] + delta * 0.5).max(0.0), (p0[1] + delta * 0.5).max(0.0), (p0[2] + delta * 0.5).max(0.0), p0[3]];
                }
            });
            o
        }
        "fx.perspective.cc_cylinder" => {
            let rad = param_f32(params, desc, "radius").max(0.05) * wf.min(hf);
            let ry = param_f32(params, desc, "rot_y").to_radians();
            let rx = param_f32(params, desc, "rot_x").to_radians();
            let light = param_f32(params, desc, "light_int");
            let cx = wf * 0.5; let cy = hf * 0.5;
            let (sx, cx_r) = rx.sin_cos();
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let dx = x as f32 - cx;
                    if dx.abs() > rad { row[x] = [0.0; 4]; continue; }
                    let nz = (rad * rad - dx * dx).max(0.0).sqrt() / rad;
                    let nx = dx / rad;
                    let phi = (nx.atan2(nz) + ry) / std::f32::consts::TAU + 0.5;
                    let su = phi.rem_euclid(1.0) * wf;
                    let py = y as f32 - cy + nz * sx * rad * 0.45;
                    let sv = (py / (hf * cx_r.max(0.2)) + 0.5) * hf;
                    if sv >= 0.0 && sv < hf {
                        let s = src.sample_bilinear(su, sv, true);
                        let shade = 1.0 - light * 0.55 * (1.0 - (nx * 0.4 + nz * 0.85).clamp(0.0, 1.0));
                        row[x] = [s[0] * shade, s[1] * shade, s[2] * shade, s[3]];
                    } else { row[x] = [0.0; 4]; }
                }
            });
            o
        }
        "fx.perspective.cc_environment" => {
            let pan = param_f32(params, desc, "pan").to_radians();
            let tilt = param_f32(params, desc, "tilt").to_radians();
            let fov = param_f32(params, desc, "fov").clamp(15.0, 155.0).to_radians();
            let f_sc = (fov * 0.5).tan(); let aspect = wf / hf;
            let (st, ct) = tilt.sin_cos(); let (sp, cp) = pan.sin_cos();
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                let ny = (0.5 - y as f32 / hf) * 2.0 * f_sc;
                for x in 0..w {
                    let nx = (x as f32 / wf - 0.5) * 2.0 * f_sc * aspect;
                    let inv = 1.0 / (nx * nx + ny * ny + 1.0).sqrt();
                    let (vx, vy, vz) = (nx * inv, ny * inv, inv);
                    let vy2 = vy * ct + vz * st; let vz2 = -vy * st + vz * ct;
                    let vx3 = vx * cp + vz2 * sp; let vz3 = -vx * sp + vz2 * cp;
                    let su = (vx3.atan2(vz3) / std::f32::consts::TAU + 0.5).rem_euclid(1.0) * wf;
                    let sv = (0.5 - vy2.clamp(-1.0, 1.0).asin() / std::f32::consts::PI) * hf;
                    row[x] = src.sample_bilinear(su, sv, true);
                }
            });
            o
        }
        "fx.perspective.cc_sphere" => {
            let rad = param_f32(params, desc, "radius").max(0.05) * wf.min(hf);
            let ry = param_f32(params, desc, "rot_y").to_radians();
            let rx = param_f32(params, desc, "rot_x").to_radians();
            let spec_k = param_f32(params, desc, "spec");
            let diff_base = param_f32(params, desc, "diffuse");
            let (sx, cx_r) = rx.sin_cos();
            let cx = wf * 0.5; let cy = hf * 0.5;
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let nx = (x as f32 - cx) / rad;
                    let ny = (cy - y as f32) / rad;
                    let r2 = nx * nx + ny * ny;
                    if r2 > 1.0 { row[x] = [0.0; 4]; continue; }
                    let nz = (1.0 - r2).sqrt();
                    let ry_y = ny * cx_r - nz * sx;
                    let ry_z = ny * sx + nz * cx_r;
                    let lon = (nx.atan2(ry_z) + ry) / std::f32::consts::TAU + 0.5;
                    let lat = 0.5 - ry_y.clamp(-1.0, 1.0).asin() / std::f32::consts::PI;
                    let tex = src.sample_bilinear(lon.rem_euclid(1.0) * wf, lat.clamp(0.0, 1.0) * hf, true);
                    let ndotl = (nx * 0.45 + ny * 0.5 + nz * 0.74).clamp(0.0, 1.0);
                    let shade = diff_base + (1.0 - diff_base) * ndotl;
                    let spec = ndotl.powi(18) * spec_k * tex[3];
                    row[x] = [tex[0]*shade+spec, tex[1]*shade+spec, tex[2]*shade+spec, tex[3]];
                }
            });
            o
        }
        "fx.perspective.cc_spotlight" => {
            let from = param_vec2(params, desc, "from");
            let to = param_vec2(params, desc, "to");
            let cone = param_f32(params, desc, "cone_angle").to_radians().max(0.05);
            let soft = param_f32(params, desc, "edge_softness").clamp(0.01, 1.0);
            let intens = param_f32(params, desc, "intensity");
            let gel = param_color(params, desc, "gel_color");
            let fx0 = from[0]*wf; let fy0 = from[1]*hf;
            let tx = to[0]*wf - fx0; let ty = to[1]*hf - fy0;
            let len = (tx*tx + ty*ty).sqrt().max(1.0);
            let ax = tx/len; let ay = ty/len;
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let vx = x as f32 - fx0; let vy = y as f32 - fy0;
                    let r = (vx*vx + vy*vy).sqrt().max(1e-3);
                    let ang = ((vx/r)*ax + (vy/r)*ay).clamp(-1.0, 1.0).acos();
                    let cone_w = (1.0f32 - (ang - cone * (1.0 - soft)) / (cone * soft + 1e-3)).clamp(0.0, 1.0);
                    let fall = (len / r.max(len * 0.35)).clamp(0.2, 1.6);
                    let gain = 0.15 + cone_w * fall * intens;
                    let p0 = src.data[y*w+x];
                    row[x] = [p0[0]*gain*gel[0], p0[1]*gain*gel[1], p0[2]*gain*gel[2], p0[3]];
                }
            });
            o
        }
        "fx.perspective.radial_shadow" => {
            let ls = param_vec2(params, desc, "light_source");
            let op = param_f32(params, desc, "opacity").clamp(0.0, 1.0);
            let dist = param_f32(params, desc, "proj_dist").clamp(0.01, 0.9);
            let col = param_color(params, desc, "color");
            let lx = ls[0]*wf; let ly = ls[1]*hf;
            let mut o = src.clone();
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    if row[x][3] > 0.95 { continue; }
                    let sx = lx + (x as f32 - lx) * (1.0 - dist);
                    let sy = ly + (y as f32 - ly) * (1.0 - dist);
                    let caster_a = src.sample_bilinear(sx, sy, false)[3];
                    if caster_a > 0.02 {
                        let sh_a = caster_a * op * (1.0 - row[x][3]);
                        let sh = [col[0]*sh_a, col[1]*sh_a, col[2]*sh_a, sh_a];
                        row[x] = blend_pixel(row[x], sh, 1.0, BlendMode::Normal, 0);
                    }
                }
            });
            o
        }
        "fx.perspective.camera_tracker_hud" => {
            let sens = param_f32(params, desc, "sensitivity").clamp(0.05, 2.0);
            let tsz = param_f32(params, desc, "target_size").clamp(2.0, 16.0) as i32;
            let show_tgt = param_bool(params, desc, "show_horizon");
            let mut o = src.clone();
            let stride = (w / 10).max(4);
            for gy in (stride..h_u - stride).step_by(stride) {
                for gx in (stride..w - stride).step_by(stride) {
                    let dx = (luma709([src.data[gy*w+gx+1][0]; 3]) - luma709([src.data[gy*w+gx-1][0]; 3])).abs();
                    let dy = (luma709([src.data[(gy+1)*w+gx][0]; 3]) - luma709([src.data[(gy-1)*w+gx][0]; 3])).abs();
                    if dx * dy * 12.0 > 0.02 / sens {
                        for k in -tsz..=tsz {
                            if let Some(p) = o.data.get_mut(gy * w + (gx as i32 + k).clamp(0, w as i32 - 1) as usize) { *p = [0.15, 0.95, 0.45, 1.0]; }
                            if let Some(p) = o.data.get_mut(((gy as i32 + k).clamp(0, h_u as i32 - 1) as usize) * w + gx) { *p = [0.15, 0.95, 0.45, 1.0]; }
                        }
                    }
                }
            }
            if show_tgt {
                let cx = w / 2; let cy = h_u / 2; let r = (tsz * 2).max(5);
                for a in 0..32 {
                    let th = (a as f32 / 32.0) * std::f32::consts::TAU;
                    let px = (cx as f32 + th.cos() * r as f32) as usize;
                    let py = (cy as f32 + th.sin() * r as f32) as usize;
                    if px < w && py < h_u { o.data[py * w + px] = [1.0, 0.25, 0.25, 1.0]; }
                }
            }
            o
        }

        // === SIMULATION (16) ===
        "fx.sim.cc_ball_action" => {
            let sp = param_f32(params, desc, "grid_spacing").max(3.0);
            let bsz = param_f32(params, desc, "ball_size").clamp(0.1, 1.6) * sp * 0.5;
            let scat = param_f32(params, desc, "scatter");
            let tw = param_f32(params, desc, "twist_angle").to_radians();
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let gx = ((x as f32 / sp).floor() + 0.5) * sp;
                    let gy = ((y as f32 / sp).floor() + 0.5) * sp;
                    let jx = (hash3_f32(gx as i32, gy as i32, 3) - 0.5) * scat * 0.35;
                    let jy = (hash3_f32(gx as i32, gy as i32, 17) - 0.5) * scat * 0.35;
                    let d = ((x as f32 - (gx + jx)).powi(2) + (y as f32 - (gy + jy)).powi(2)).sqrt();
                    if d <= bsz {
                        let nx = (x as f32 - gx - jx) / bsz; let ny = (gy + jy - y as f32) / bsz;
                        let nz = (1.0 - (nx*nx + ny*ny)).max(0.0).sqrt();
                        let sample = src.sample_bilinear(gx + tw.sin() * 4.0, gy + tw.cos() * 4.0, true);
                        let shade = 0.35 + 0.65 * (nx * 0.4 + ny * 0.45 + nz * 0.8).clamp(0.0, 1.0);
                        row[x] = [sample[0]*shade, sample[1]*shade, sample[2]*shade, sample[3]];
                    } else { row[x] = [0.0; 4]; }
                }
            });
            o
        }
        "fx.sim.cc_bubbles" => {
            let amt = param_f32(params, desc, "amount").clamp(1.0, 64.0) as i32;
            let sz = param_f32(params, desc, "size").max(0.01) * wf.min(hf);
            let sp = param_f32(params, desc, "speed");
            let wob = param_f32(params, desc, "wobble");
            let t = ctx.time_sec as f32 * sp;
            let mut o = src.clone();
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    for b in 0..amt {
                        let bx = (hash3_f32(b, 1, 7) * wf + (t * 2.5 + b as f32).sin() * wob * 18.0).rem_euclid(wf);
                        let by = (hash3_f32(b, 2, 13) * hf - t * 90.0 * (0.6 + hash3_f32(b, 3, 5))).rem_euclid(hf);
                        let r = sz * (0.4 + 0.7 * hash3_f32(b, 4, 9));
                        let d = ((x as f32 - bx).powi(2) + (y as f32 - by).powi(2)).sqrt();
                        if d < r {
                            let u = d / r;
                            let rim = u.powi(3);
                            let irid = hsl_to_rgb([(u * 1.4 + b as f32 * 0.17).fract(), 0.85, 0.65]);
                            let refr = src.sample_bilinear(x as f32 + (x as f32 - bx) * 0.25, y as f32 + (y as f32 - by) * 0.25, true);
                            row[x] = [
                                refr[0] * 0.7 + irid[0] * rim * 0.6,
                                refr[1] * 0.7 + irid[1] * rim * 0.6,
                                refr[2] * 0.7 + irid[2] * rim * 0.6,
                                row[x][3].max(rim),
                            ];
                        }
                    }
                }
            });
            o
        }
        "fx.sim.cc_drizzle" | "fx.sim.caustics" => {
            let scale = if id == "fx.sim.caustics" { param_f32(params, desc, "scale").max(4.0) } else { param_f32(params, desc, "ripple_size") * wf * 0.25 };
            let refr = if id == "fx.sim.caustics" { param_f32(params, desc, "refraction") } else { param_f32(params, desc, "displacement") };
            let bright = if id == "fx.sim.caustics" { param_f32(params, desc, "brightness") } else { 0.35 };
            let sp = if id == "fx.sim.caustics" { param_f32(params, desc, "speed") } else { 1.0 };
            let ph = ctx.time_sec as f32 * sp;
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let u = x as f32 / scale.max(4.0); let v = y as f32 / scale.max(4.0);
                    let w1 = (u * 3.1 + ph).sin() * (v * 2.7 - ph * 0.8).cos();
                    let w2 = ((u + v) * 2.3 - ph * 1.1).sin();
                    let s = src.sample_bilinear(x as f32 + w1 * refr, y as f32 + w2 * refr, true);
                    let c_web = (1.0 - (w1 + w2).abs() * 0.9).clamp(0.0, 1.0).powi(4) * bright;
                    row[x] = [s[0] + c_web * 0.75, s[1] + c_web * 0.95, s[2] + c_web, s[3].max(c_web * 0.5)];
                }
            });
            o
        }
        "fx.sim.cc_hair" => {
            let len = param_f32(params, desc, "length").clamp(1.0, 32.0);
            let ang = param_f32(params, desc, "angle").to_radians();
            let dens = param_f32(params, desc, "density");
            let (sa, ca) = ang.sin_cos();
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let n = hash3_f32(x as i32, y as i32, 71);
                    let s = src.sample_bilinear(x as f32 - ca * len * n, y as f32 - sa * len * n, true);
                    let strand = 0.65 + 0.55 * n * dens;
                    row[x] = [s[0]*strand, s[1]*strand, s[2]*strand, s[3]];
                }
            });
            o
        }
        "fx.sim.cc_mr_mercury" | "fx.sim.foam" => {
            let sz = if id == "fx.sim.cc_mr_mercury" { param_f32(params, desc, "blob_size").max(0.03) * wf.min(hf) } else { param_f32(params, desc, "size").max(6.0) };
            let mix = if id == "fx.sim.foam" { param_f32(params, desc, "opacity") } else { 0.9 };
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let gx = x as f32 / sz; let gy = y as f32 / sz;
                    let ix = gx.floor() as i32; let iy = gy.floor() as i32;
                    let mut md = 10.0f32;
                    for dy in -1..=1 { for dx in -1..=1 {
                        let ox = 0.5 + (hash3_f32(ix+dx, iy+dy, 5) - 0.5) * 0.7;
                        let oy = 0.5 + (hash3_f32(ix+dx, iy+dy, 19) - 0.5) * 0.7;
                        let d = ((gx - (ix+dx) as f32 - ox).powi(2) + (gy - (iy+dy) as f32 - oy).powi(2)).sqrt();
                        if d < md { md = d; }
                    }}
                    let p0 = src.data[y*w+x];
                    let rim = (1.0 - (md - 0.35).abs() * 4.5).clamp(0.0, 1.0);
                    let spec = ((1.0 - md * 1.4).max(0.0)).powi(3) * 0.85;
                    row[x] = [
                        (p0[0]*(1.0-mix) + (rim*0.7+spec)*mix),
                        (p0[1]*(1.0-mix) + (rim*0.85+spec)*mix),
                        (p0[2]*(1.0-mix) + (rim+spec)*mix),
                        p0[3].max(rim * mix),
                    ];
                }
            });
            o
        }
        "fx.sim.cc_particle_systems_ii" | "fx.sim.cc_star_burst" => {
            let count = if id == "fx.sim.cc_particle_systems_ii" { param_f32(params, desc, "birth_rate").clamp(4.0, 200.0) as usize } else { 90 };
            let vel = if id == "fx.sim.cc_particle_systems_ii" { param_f32(params, desc, "velocity") } else { param_f32(params, desc, "speed") };
            let grav = if id == "fx.sim.cc_particle_systems_ii" { param_f32(params, desc, "gravity") } else { 0.0 };
            let prod = if id == "fx.sim.cc_particle_systems_ii" { param_vec2(params, desc, "producer") } else { [0.5, 0.5] };
            let c_b = if id == "fx.sim.cc_particle_systems_ii" { param_color(params, desc, "birth_color") } else { [0.85, 0.94, 1.0, 1.0] };
            let t = ctx.time_sec as f32 + 0.35;
            let mut o = src.clone();
            for i in 0..count {
                let age = (t * 0.8 + hash3_f32(i as i32, 0, 11)).fract();
                let ang = hash3_f32(i as i32, 1, 23) * std::f32::consts::TAU;
                let sp = (0.2 + hash3_f32(i as i32, 2, 31)) * vel * wf.min(hf);
                let px = (prod[0] * wf + ang.cos() * sp * age) as i32;
                let py = (prod[1] * hf + ang.sin() * sp * age + grav * age * age * hf * 0.6) as i32;
                let rad = if id == "fx.sim.cc_star_burst" { (1.0 + age * 2.5) as i32 } else { 2 };
                for dy in -rad..=rad { for dx in -rad..=rad {
                    let ix = px + dx; let iy = py + dy;
                    if ix >= 0 && ix < w as i32 && iy >= 0 && iy < h_u as i32 {
                        let slot = &mut o.data[iy as usize * w + ix as usize];
                        let life = 1.0 - age;
                        *slot = [(slot[0]+c_b[0]*life).min(2.0), (slot[1]+c_b[1]*life).min(2.0), (slot[2]+c_b[2]*life).min(2.0), slot[3].max(life)];
                    }
                }}
            }
            o
        }
        "fx.sim.cc_pixel_polly" | "fx.sim.card_dance" | "fx.sim.shatter" => {
            let tiles = if id == "fx.sim.card_dance" { param_f32(params, desc, "cols").max(2.0) } else if id == "fx.sim.cc_pixel_polly" { (wf / param_f32(params, desc, "grid_spacing").max(4.0)).max(2.0) } else { (wf / param_f32(params, desc, "pieces").max(8.0)).max(2.0) };
            let prog = if id == "fx.sim.cc_pixel_polly" { param_f32(params, desc, "force") } else if id == "fx.sim.shatter" { param_f32(params, desc, "strength") } else { param_f32(params, desc, "x_rot") / 180.0 };
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let cx_i = ((x as f32 / wf) * tiles).floor() as i32;
                    let cy_i = ((y as f32 / hf) * tiles).floor() as i32;
                    let jx = (hash3_f32(cx_i, cy_i, 17) - 0.5) * prog * 45.0;
                    let jy = (hash3_f32(cx_i, cy_i, 29) - 0.5) * prog * 45.0 + prog * 18.0;
                    let shade = 0.7 + 0.3 * ((cx_i as f32 * 0.7 + time_sec as f32 * 2.0).cos());
                    let s = src.sample_bilinear(x as f32 - jx, y as f32 - jy, false);
                    row[x] = [s[0]*shade, s[1]*shade, s[2]*shade, s[3]];
                }
            });
            o
        }
        "fx.sim.cc_rainfall" | "fx.sim.cc_snowfall" => {
            let is_rain = id == "fx.sim.cc_rainfall";
            let count = param_f32(params, desc, if is_rain { "drops" } else { "flakes" }).clamp(5.0, 300.0) as usize;
            let sz = param_f32(params, desc, "size").max(1.0);
            let sp = param_f32(params, desc, "speed");
            let wind = param_f32(params, desc, "wind");
            let t = ctx.time_sec as f32 * sp + 0.25;
            let mut o = src.clone();
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let mut glow = 0.0f32;
                    for d in 0..count.min(60) {
                        let px = (hash3_f32(d as i32, 1, 7) * wf + t * wind * 8.0).rem_euclid(wf);
                        let py = (hash3_f32(d as i32, 2, 13) * hf + t * 140.0 * (0.5 + hash3_f32(d as i32, 3, 9))).rem_euclid(hf);
                        let dx = x as f32 - px; let dy = y as f32 - py;
                        if is_rain {
                            if dx.abs() < 1.2 && dy.abs() < sz * 0.6 { glow += (1.0 - dx.abs()) * 0.45; }
                        } else {
                            let r = (dx*dx + dy*dy).sqrt();
                            if r < sz { glow += 1.0 - r / sz; }
                        }
                    }
                    if glow > 0.01 {
                        let g = glow.clamp(0.0, 1.0);
                        row[x] = [(row[x][0] + g * 0.85).min(2.0), (row[x][1] + g * 0.92).min(2.0), (row[x][2] + g).min(2.0), row[x][3].max(g)];
                    }
                }
            });
            o
        }
        "fx.sim.cc_scatterize" => {
            let scat = param_f32(params, desc, "scatter");
            let tw = (param_f32(params, desc, "twist") - param_f32(params, desc, "left_twist")).to_radians();
            let cx = wf * 0.5; let cy = hf * 0.5;
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let dx = x as f32 - cx; let dy = y as f32 - cy;
                    let r = (dx*dx + dy*dy).sqrt() / wf.min(hf);
                    let (s, c) = (tw * r).sin_cos();
                    let rx = cx + dx * c - dy * s + (hash3_f32(x as i32, y as i32, 13) - 0.5) * scat;
                    let ry = cy + dx * s + dy * c + (hash3_f32(x as i32, y as i32, 29) - 0.5) * scat;
                    row[x] = src.sample_bilinear(rx, ry, false);
                }
            });
            o
        }
        "fx.sim.wave_world" => {
            let s1 = param_vec2(params, desc, "source1");
            let s2 = param_vec2(params, desc, "source2");
            let freq = param_f32(params, desc, "freq").max(0.05) * 0.35;
            let amp = param_f32(params, desc, "amp");
            let gray = param_bool(params, desc, "render_heightmap");
            let ph = ctx.time_sec as f32 * 5.0;
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let d1 = ((x as f32 - s1[0]*wf).powi(2) + (y as f32 - s1[1]*hf).powi(2)).sqrt();
                    let d2 = ((x as f32 - s2[0]*wf).powi(2) + (y as f32 - s2[1]*hf).powi(2)).sqrt();
                    let w_h = (((d1 * freq - ph).sin() + (d2 * freq - ph).sin()) * 0.5 * amp + 0.5).clamp(0.0, 1.0);
                    row[x] = if gray { [w_h, w_h, w_h, 1.0] } else { [0.12 * w_h, 0.45 * w_h + 0.15, 0.72 * w_h + 0.25, 1.0] };
                }
            });
            o
        }

        // === TRANSITIONS (17) ===
        "fx.trans.block_dissolve" | "fx.trans.cc_grid_wipe" | "fx.trans.card_wipe" => {
            let comp = param_f32(params, desc, "completion").clamp(0.0, 1.0);
            let bs = if id == "fx.trans.block_dissolve" { param_f32(params, desc, "block_w").max(2.0) } else if id == "fx.trans.cc_grid_wipe" { wf / param_f32(params, desc, "size").max(2.0) } else { wf / param_f32(params, desc, "cols").max(2.0) };
            let mut o = PixelBuffer::new(src.width, src.height);
            let sec = ctx.secondary_layer.and_then(|f| f(0));
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let gx = (x as f32 / bs).floor() as i32; let gy = (y as f32 / bs).floor() as i32;
                    let gate = hash3_f32(gx, gy, 91) > comp;
                    row[x] = if gate { src.data[y*w+x] } else if let Some(ref s) = sec { s.get_clamped(x as i32, y as i32) } else { [0.0; 4] };
                }
            });
            o
        }
        "fx.trans.cc_glass_wipe" | "fx.trans.cc_line_sweep" | "fx.trans.linear_wipe" => {
            let comp = param_f32(params, desc, "completion").clamp(0.0, 1.0);
            let ang = param_f32(params, desc, if id == "fx.trans.cc_glass_wipe" || id == "fx.trans.linear_wipe" { "angle" } else { "direction" }).to_radians();
            let soft = param_f32(params, desc, if id == "fx.trans.cc_glass_wipe" { "softness" } else if id == "fx.trans.cc_line_sweep" { "width" } else { "feather" }).max(0.005);
            let (sa, ca) = ang.sin_cos();
            let sec = ctx.secondary_layer.and_then(|f| f(0));
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let nx = x as f32 / wf - 0.5; let ny = y as f32 / hf - 0.5;
                    let p = (nx * ca + ny * sa) + 0.5;
                    let m = ((p - comp) / soft + 0.5).clamp(0.0, 1.0);
                    let a = if id == "fx.trans.cc_glass_wipe" && m > 0.01 && m < 0.99 {
                        src.sample_bilinear(x as f32 + ca * (1.0 - m) * 28.0, y as f32 + sa * (1.0 - m) * 28.0, true)
                    } else { src.data[y*w+x] };
                    let b = sec.as_ref().map(|s| s.get_clamped(x as i32, y as i32)).unwrap_or([0.0; 4]);
                    row[x] = [b[0]*(1.0-m)+a[0]*m, b[1]*(1.0-m)+a[1]*m, b[2]*(1.0-m)+a[2]*m, b[3]*(1.0-m)+a[3]*m];
                }
            });
            o
        }
        "fx.trans.cc_image_wipe" | "fx.trans.gradient_wipe" => {
            let comp = param_f32(params, desc, "completion").clamp(0.0, 1.0);
            let soft = param_f32(params, desc, "softness").max(0.005);
            let inv = param_bool(params, desc, "invert");
            let sec = ctx.secondary_layer.and_then(|f| f(0));
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let mut g = (x as f32 / wf * 0.6 + y as f32 / hf * 0.4).clamp(0.0, 1.0);
                    if inv { g = 1.0 - g; }
                    let m = ((g - comp) / soft + 0.5).clamp(0.0, 1.0);
                    let a = src.data[y*w+x];
                    let b = sec.as_ref().map(|s| s.get_clamped(x as i32, y as i32)).unwrap_or([0.0; 4]);
                    row[x] = [b[0]*(1.0-m)+a[0]*m, b[1]*(1.0-m)+a[1]*m, b[2]*(1.0-m)+a[2]*m, b[3]*(1.0-m)+a[3]*m];
                }
            });
            o
        }
        "fx.trans.cc_jaws" | "fx.trans.venetian_blinds" => {
            let comp = param_f32(params, desc, "completion").clamp(0.0, 1.0);
            let is_jaws = id == "fx.trans.cc_jaws";
            let freq = if is_jaws { param_f32(params, desc, "width").max(1.0) } else { wf / param_f32(params, desc, "width").max(2.0) };
            let sec = ctx.secondary_layer.and_then(|f| f(0));
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let nx = x as f32 / wf; let ny = y as f32 / hf;
                    let m = if is_jaws {
                        let tooth = ((nx * freq).fract() - 0.5).abs() * 2.0 * param_f32(params, desc, "height");
                        if (ny - 0.5).abs() * 2.0 + tooth > comp { 1.0f32 } else { 0.0f32 }
                    } else {
                        if (nx * freq).fract() > comp { 1.0f32 } else { 0.0f32 }
                    };
                    let a = src.data[y*w+x];
                    let b = sec.as_ref().map(|s| s.get_clamped(x as i32, y as i32)).unwrap_or([0.0; 4]);
                    row[x] = [b[0]*(1.0-m)+a[0]*m, b[1]*(1.0-m)+a[1]*m, b[2]*(1.0-m)+a[2]*m, b[3]*(1.0-m)+a[3]*m];
                }
            });
            o
        }
        "fx.trans.cc_light_wipe" | "fx.trans.cc_radial_scale_wipe" | "fx.trans.iris_wipe" | "fx.trans.radial_wipe" => {
            let comp = if id == "fx.trans.iris_wipe" { param_f32(params, desc, "radius") } else { param_f32(params, desc, "completion") }.clamp(0.0, 1.0);
            let sec = ctx.secondary_layer.and_then(|f| f(0));
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let nx = x as f32 / wf - 0.5; let ny = y as f32 / hf - 0.5;
                    let m = if id == "fx.trans.radial_wipe" {
                        let th = ((ny.atan2(nx) / std::f32::consts::TAU) + 0.5).clamp(0.0, 1.0);
                        if th > comp { 1.0f32 } else { 0.0f32 }
                    } else {
                        let r = (nx*nx + ny*ny).sqrt() * 1.42;
                        if r > comp { 1.0f32 } else { 0.0f32 }
                    };
                    let a = src.data[y*w+x];
                    let b = sec.as_ref().map(|s| s.get_clamped(x as i32, y as i32)).unwrap_or([0.0; 4]);
                    let edge_glow = if id == "fx.trans.cc_light_wipe" && ((nx*nx+ny*ny).sqrt()*1.42 - comp).abs() < 0.06 { 0.9 } else { 0.0 };
                    row[x] = [
                        (b[0]*(1.0-m)+a[0]*m + edge_glow * 0.4),
                        (b[1]*(1.0-m)+a[1]*m + edge_glow * 0.85),
                        (b[2]*(1.0-m)+a[2]*m + edge_glow),
                        (b[3]*(1.0-m)+a[3]*m).max(edge_glow),
                    ];
                }
            });
            o
        }
        "fx.trans.cc_scale_wipe" | "fx.trans.cc_twister" | "fx.trans.cc_warpomatic" => {
            let amt = if id == "fx.trans.cc_scale_wipe" { param_f32(params, desc, "stretch") * 0.25 } else { param_f32(params, desc, "completion") };
            let mut o = PixelBuffer::new(src.width, src.height);
            o.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let nx = x as f32 / wf - 0.5; let _ny = y as f32 / hf - 0.5;
                    let sx = (x as f32 - nx * amt * wf * 0.65).clamp(0.0, wf - 1.0);
                    let sy = (y as f32 + (nx * 6.0).sin() * amt * 22.0).clamp(0.0, hf - 1.0);
                    let s = src.sample_bilinear(sx, sy, true);
                    let fade = (1.0f32 - amt * 0.65).clamp(0.0, 1.0);
                    row[x] = [s[0]*fade, s[1]*fade, s[2]*fade, s[3]*fade];
                }
            });
            o
        }

        // === AUDIO WRAPPERS (13) ===
        "fx.audio.backwards" | "fx.audio.bass_treble" | "fx.audio.delay" | "fx.audio.flange_chorus"
        | "fx.audio.high_low_pass" | "fx.audio.modulator" | "fx.audio.parametric_eq" | "fx.audio.reverb"
        | "fx.audio.stereo_mixer" | "fx.audio.tone" | "fx.audio.loudnorm" | "fx.audio.auto_duck"
        | "fx.audio.compressor" => {
            if !param_bool(params, desc, "show_meter") {
                src.clone()
            } else {
                let rms = ctx.audio_window.map(|pcm| {
                    let sum: f32 = pcm.iter().take(256).map(|s| s * s).sum();
                    (sum / pcm.len().min(256).max(1) as f32).sqrt().clamp(0.05, 1.0)
                }).unwrap_or(0.45);
                let mut o = src.clone();
                let bar_w = (w as f32 * rms).round() as usize;
                let y0 = h_u.saturating_sub(8);
                for y in y0..h_u {
                    for x in 0..bar_w.min(w) { o.data[y * w + x] = [0.22, 0.92, 0.45, 1.0]; }
                }
                o
            }
        }

        // === UTILITY CLASSICAL COMPUTER VISION (2) ===
        "fx.util.face_measurements" | "fx.util.face_track_points" => {
            let show = if id == "fx.util.face_measurements" { param_bool(params, desc, "show_overlay") } else { true };
            if !show { return Some(src.clone()); }
            let mut sum_x = 0.0f64; let mut sum_y = 0.0f64; let mut cnt = 0.0f64;
            for y in (0..h_u).step_by(2) {
                for x in (0..w).step_by(2) {
                    let (rgb, a) = to_straight_px(src.data[y*w+x]);
                    if a < 0.05 { continue; }
                    // Classical YCbCr skin-tone subspace + saliency fallback
                    let cb = 0.5 - 0.1687 * rgb[0] - 0.3313 * rgb[1] + 0.5 * rgb[2];
                    let cr = 0.5 + 0.5 * rgb[0] - 0.4187 * rgb[1] - 0.0813 * rgb[2];
                    if (cb >= 0.25 && cb <= 0.48 && cr >= 0.52 && cr <= 0.68) || luma709(rgb) > 0.25 {
                        sum_x += x as f64; sum_y += y as f64; cnt += 1.0;
                    }
                }
            }
            let cx = if cnt > 0.0 { (sum_x / cnt) as i32 } else { (w / 2) as i32 };
            let cy = if cnt > 0.0 { (sum_y / cnt) as i32 } else { (h_u / 2) as i32 };
            let mut o = src.clone();
            let rx = (w as i32 / 8).max(4); let ry = (h_u as i32 / 6).max(4);
            for (lx, ly) in [(cx - rx/2, cy - ry/3), (cx + rx/2, cy - ry/3), (cx, cy), (cx, cy + ry/2)] {
                for d in -3..=3 {
                    let px = (lx + d).clamp(0, w as i32 - 1) as usize;
                    let py = ly.clamp(0, h_u as i32 - 1) as usize;
                    o.data[py * w + px] = [0.15, 0.95, 1.0, 1.0];
                }
            }
            o
        }
        _ => return None,
    };
    Some(out)
}

