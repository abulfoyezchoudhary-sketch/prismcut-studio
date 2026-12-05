//! PrismCut Studio Rendering & Compositing Pipeline:
//! - Hierarchical 2D/3D layer compositor & expression evaluation
//! - Bezier masks & track mattes
//! - Vector shapes, Trim Paths, ZigZag, Repeaters & SVG parser (`vello_cpu`)
//! - System/fallback font text shaping, typewriter & range animators
//! - Full primary/secondary color grading (wheels, curves, qualifier, power window, LUT)
//! - Software Z-buffered PBR-lit 3D scene engine (primitives, cameras, lights, shadows, DOF, .obj)
//! - Conventional 2D NCC motion tracker, stabilizer & Puppet Pin mesh deformer
//! - Non-linear timeline sequence evaluator & topological VFX node graph evaluator

pub mod compositor;
pub mod grade;
pub mod masks;
pub mod roto;
pub mod scene3d;
pub mod shapes;
pub mod styles;
pub mod text;
pub mod tracking;

pub use compositor::{
    apply_effect_instance, apply_effect_instance_with_context, evaluate_composition,
    evaluate_node_graph, evaluate_sequence,
};
pub use grade::{apply_color_grade, apply_color_node_graph, evaluate_curve};
pub use masks::{apply_masks_to_buffer, rasterize_mask_stack};
pub use roto::{apply_roto_segmentation, propagate_roto_strokes, segment_roto_alpha};
pub use scene3d::{
    parse_obj_mesh, render_3d_scene, render_3d_scene_with_aovs, Mesh3DItem, Scene3dAovOutput,
    SceneCamera3D, SceneLight3D,
};
pub use shapes::{parse_svg_path, parse_svg_paths_multi, rasterize_shape_layer};
pub use styles::apply_layer_styles;
pub use text::{extract_text_outlines_for_3d, rasterize_text_layer, rasterize_text_layer_with_ext};
pub use tracking::{
    apply_stabilization_warp, compute_stabilization_offsets, deform_puppet_pins,
    solve_3d_camera_track, solve_two_point_transform, solve_video_stabilization,
    track_planar_quad_frame, track_planar_quad_sequence, track_point_frame,
    track_point_pyramidal, track_sequence, TrackMatchResult,
};

use prism_color::PixelBuffer;
use prism_gpu::GpuContext;
use std::collections::BTreeMap;
use std::sync::Arc;

/// Supplies decoded media frames to the renderer without coupling `prism_render` to FFmpeg I/O.
pub trait FrameSource: Send + Sync {
    fn fetch_frame(
        &self,
        asset_id: &str,
        source_time_sec: f64,
        width: u32,
        height: u32,
    ) -> Option<PixelBuffer>;

    /// Optional stereo interleaved PCM window centered around `time_sec` for live audio spectrum FX.
    fn fetch_audio_window(&self, _time_sec: f64, _frames: usize) -> Option<Vec<f32>> {
        None
    }
}

/// Empty frame source for generative/vector/synthetic compositions.
#[derive(Debug, Default)]
pub struct NullFrameSource;

impl FrameSource for NullFrameSource {
    fn fetch_frame(&self, _: &str, _: f64, _: u32, _: u32) -> Option<PixelBuffer> {
        None
    }
}

/// In-memory frame store used for unit tests and preloaded still/synthetic assets.
#[derive(Default)]
pub struct MemoryFrameSource {
    pub frames: BTreeMap<String, PixelBuffer>,
}

impl FrameSource for MemoryFrameSource {
    fn fetch_frame(
        &self,
        asset_id: &str,
        _source_time_sec: f64,
        width: u32,
        height: u32,
    ) -> Option<PixelBuffer> {
        self.frames.get(asset_id).map(|buf| {
            if buf.width == width && buf.height == height {
                buf.clone()
            } else {
                resample_buffer(buf, width, height)
            }
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CameraViewPreset {
    ActiveCamera,
    Perspective,
    Front,
    Top,
    Left,
}

#[derive(Clone)]
pub struct RenderOptions {
    /// Preview scale factor in `(0.1..=1.0]`: e.g. `1.0` = Full, `0.5` = Half, `0.25` = Quarter.
    pub quality_scale: f32,
    pub gpu: Option<Arc<GpuContext>>,
    pub camera_view: CameraViewPreset,
    pub enable_motion_blur: bool,
    pub force_wireframe_3d: bool,
    /// When `false` (export/precomp), layers flagged with `LayerExt::is_guide` are skipped.
    pub render_guides: bool,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            quality_scale: 1.0,
            gpu: None,
            camera_view: CameraViewPreset::ActiveCamera,
            enable_motion_blur: true,
            force_wireframe_3d: false,
            render_guides: true,
        }
    }
}

/// Converts a `vello_cpu::Pixmap` (premultiplied sRGB8) into a linear premultiplied `PixelBuffer`.
pub(crate) fn pixmap_to_linear_buffer(pixmap: &vello_cpu::Pixmap) -> PixelBuffer {
    use prism_color::srgb_to_linear;
    let w = pixmap.width() as u32;
    let h = pixmap.height() as u32;
    let mut out = PixelBuffer::new(w, h);
    for (dst, px) in out.data.iter_mut().zip(pixmap.data().iter()) {
        let a = px.a as f32 / 255.0;
        if a <= 1e-6 {
            *dst = [0.0; 4];
        } else {
            let inv = 1.0 / a;
            let sr = ((px.r as f32 / 255.0) * inv).clamp(0.0, 1.0);
            let sg = ((px.g as f32 / 255.0) * inv).clamp(0.0, 1.0);
            let sb = ((px.b as f32 / 255.0) * inv).clamp(0.0, 1.0);
            *dst = [
                srgb_to_linear(sr) * a,
                srgb_to_linear(sg) * a,
                srgb_to_linear(sb) * a,
                a,
            ];
        }
    }
    out
}

/// Bilinear resampling of a `PixelBuffer` to arbitrary `(width, height)`.
pub fn resample_buffer(src: &PixelBuffer, width: u32, height: u32) -> PixelBuffer {
    use rayon::prelude::*;
    if src.width == 0 || src.height == 0 || width == 0 || height == 0 {
        return PixelBuffer::new(width.max(1), height.max(1));
    }
    if src.width == width && src.height == height {
        return src.clone();
    }
    let mut out = PixelBuffer::new(width, height);
    let w = width as usize;
    let sx_scale = src.width as f32 / width as f32;
    let sy_scale = src.height as f32 / height as f32;
    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let sy = (y as f32 + 0.5) * sy_scale - 0.5;
        for x in 0..w {
            let sx = (x as f32 + 0.5) * sx_scale - 0.5;
            row[x] = src.sample_bilinear(sx, sy, true);
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_color::BlendMode;
    use prism_effects::TransitionKind;
    use prism_math::{PropertyTrack, Vec2, Vec3};
    use prism_project::{
        AnimatedTransform, ClipSource, ColorGrade, Layer, LayerKind, LayerStyles, LightKind,
        MaskMode, MaskPath, Primitive3D, Project, PuppetPin, ShapeKind, ShapeLayerSpec,
        TextLayerSpec, TrackKind, TrackMatteMode, TransitionAttachment,
    };
    use prism_time::Tick;

    fn test_layer(id: &str, name: &str, cx: f32, cy: f32, kind: LayerKind) -> Layer {
        Layer {
            id: id.into(),
            name: name.into(),
            enabled: true,
            solo: false,
            locked: false,
            is_3d: false,
            parent_id: None,
            blend_mode: BlendMode::Normal,
            track_matte: TrackMatteMode::None,
            in_tick: Tick::ZERO,
            out_tick: Tick::from_seconds(10.0),
            start_offset: Tick::ZERO,
            motion_blur: false,
            kind,
            transform: AnimatedTransform::centered_at(cx, cy),
            masks: Vec::new(),
            effects: Vec::new(),
            grade: ColorGrade::default(),
            trackers: Vec::new(),
            styles: LayerStyles::default(),
            puppet_pins: Vec::new(),
        }
    }

    #[test]
    fn shapes_and_svg_parser_rasterize_clean_pixels() {
        let verts = shapes::parse_svg_path("M 20 20 L 180 20 L 100 180 Z", 200.0, 200.0);
        assert_eq!(verts.len(), 3);
        let mut spec = ShapeLayerSpec::default();
        spec.kind = ShapeKind::Star;
        spec.points = 5;
        spec.size = [120.0, 120.0];
        spec.gradient_enabled = true;
        spec.repeater_copies = 2;
        spec.repeater_offset = [24.0, 0.0];
        let img = rasterize_shape_layer(&spec, 200, 200);
        let lit_pixels = img.data.iter().filter(|p| p[3] > 0.5).count();
        assert!(lit_pixels > 500, "star shape too sparse: {lit_pixels}");
    }

    #[test]
    fn text_layer_typewriter_and_layout_produce_pixels() {
        let mut spec = TextLayerSpec::default();
        spec.text = "PRISM".into();
        spec.font_size_px = 42.0;
        spec.bg_box = true;
        spec.typewriter_progress = 1.0;
        let full = rasterize_text_layer(&spec, 256, 128);
        spec.typewriter_progress = 0.2;
        let partial = rasterize_text_layer(&spec, 256, 128);
        let full_lit = full.data.iter().filter(|p| p[3] > 0.2).count();
        let part_lit = partial.data.iter().filter(|p| p[3] > 0.2).count();
        assert!(full_lit > 200 && full_lit >= part_lit);
    }

    #[test]
    fn mask_booleans_subtract_and_feather_work() {
        let mut add_m = MaskPath::rect("m1", 0.1, 0.1, 0.9, 0.9);
        add_m.mode = MaskMode::Add;
        let mut sub_m = MaskPath::rect("m2", 0.35, 0.35, 0.65, 0.65);
        sub_m.mode = MaskMode::Subtract;
        sub_m.feather = 4.0;
        let mut buf = PixelBuffer::filled(100, 100, [1.0, 1.0, 1.0, 1.0]);
        apply_masks_to_buffer(&mut buf, &[add_m, sub_m]);
        // Center cut out by Subtract mask; corner outside Add mask is 0; ring in between is 1
        assert!(buf.get_clamped(50, 50)[3] < 0.1);
        assert!(buf.get_clamped(2, 2)[3] < 0.05);
        assert!(buf.get_clamped(20, 20)[3] > 0.85);
    }

    #[test]
    fn scene3d_depth_occlusion_lighting_and_shadows() {
        let mut proj = Project::new_starter("3D Scene");
        let comp = &mut proj.compositions[0];
        comp.width = 240;
        comp.height = 180;
        comp.layers.clear();
        // Front red sphere closer to camera than back blue cube
        let mut cube = test_layer(
            "cube",
            "Back Cube",
            120.0,
            90.0,
            LayerKind::Mesh3D {
                primitive: Primitive3D::Cube,
                base_color: [0.1, 0.3, 0.95, 1.0],
                metallic: 0.2,
                roughness: 0.5,
                wireframe: false,
            },
        );
        cube.is_3d = true;
        cube.transform.position = PropertyTrack::constant(Vec3::new(120.0, 90.0, -140.0));
        let mut sphere = test_layer(
            "sph",
            "Front Sphere",
            120.0,
            90.0,
            LayerKind::Mesh3D {
                primitive: Primitive3D::Sphere,
                base_color: [0.95, 0.2, 0.15, 1.0],
                metallic: 0.5,
                roughness: 0.2,
                wireframe: false,
            },
        );
        sphere.is_3d = true;
        sphere.transform.position = PropertyTrack::constant(Vec3::new(120.0, 90.0, 20.0));
        let mut key_light = test_layer(
            "lgt",
            "Key Spot",
            220.0,
            -40.0,
            LayerKind::Light3D {
                kind: LightKind::Point,
                color: [1.0, 1.0, 1.0],
                intensity: 1.5,
                cone_angle_deg: 60.0,
                casts_shadows: true,
            },
        );
        key_light.transform.position = PropertyTrack::constant(Vec3::new(220.0, -40.0, 320.0));
        comp.layers.push(sphere);
        comp.layers.push(cube);
        comp.layers.push(key_light);

        let comp_id = comp.id.clone();
        let img = evaluate_composition(&proj, &comp_id, Tick::ZERO, &NullFrameSource, &RenderOptions::default(), 0);
        // Center pixel must hit the front red sphere (R > B), proving Z-occlusion works regardless of order
        let center = img.get_clamped(120, 90);
        assert!(center[0] > center[2] + 0.05, "expected red sphere in front, got {:?}", center);
    }

    #[test]
    fn ncc_tracker_locks_shifted_feature_within_two_pixels() {
        let make_pattern = |cx: f32, cy: f32| -> PixelBuffer {
            let mut b = PixelBuffer::filled(96, 96, [0.1, 0.1, 0.1, 1.0]);
            for y in 0..96 {
                for x in 0..96 {
                    let dx = x as f32 - cx;
                    let dy = y as f32 - cy;
                    if dx * dx + dy * dy < 64.0 {
                        let ring = ((dx * 0.4).sin() * (dy * 0.4).cos()).abs();
                        b.data[y * 96 + x] = [0.2 + 0.8 * ring, 0.9, 0.3, 1.0];
                    }
                }
            }
            b
        };
        let f0 = make_pattern(36.0, 42.0);
        let f1 = make_pattern(47.0, 50.0); // shifted (+11, +8)
        let res = track_point_frame(&f0, &f1, Vec2::new(36.0, 42.0), 8, 20);
        assert!(!res.lost && res.confidence > 0.75, "track failed: {:?}", res);
        let err = (res.pos_px.x - 47.0).hypot(res.pos_px.y - 50.0);
        assert!(err < 1.5, "tracking error too large: {err}");
    }

    #[test]
    fn puppet_pins_deform_layer_cleanly() {
        let mut src = PixelBuffer::new(64, 64);
        for y in 24..40 {
            for x in 24..40 {
                src.data[y * 64 + x] = [0.9, 0.4, 0.1, 1.0];
            }
        }
        let pins = vec![PuppetPin {
            id: "p1".into(),
            name: "Drag".into(),
            rest_pos: [32.0, 32.0],
            deformed_pos: [44.0, 32.0],
            stiffness: 1.0,
        }];
        let warped = deform_puppet_pins(&src, &pins);
        assert!(warped.get_clamped(44, 32)[3] > 0.8);
    }

    #[test]
    fn sequence_transitions_and_node_graph_evaluate_end_to_end() {
        let mut proj = Project::new_starter("Seq + Nodes");
        // Verify starter sequence mid-clip and add a transition on track V1
        let seq_id = proj.active_sequence_id.clone().unwrap();
        let seq = proj.find_sequence_mut(&seq_id).unwrap();
        let v1_idx = seq.tracks.iter().position(|t| t.kind == TrackKind::Video && !t.clips.is_empty()).unwrap();
        let first_clip = seq.tracks[v1_idx].clips[0].clone();
        let second_clip_id = "clip_cut_b".to_string();
        let mut c2 = first_clip.clone();
        c2.id = second_clip_id.clone();
        c2.timeline_start = Tick::from_seconds(2.0);
        c2.source = ClipSource::ColorGenerator { color: [0.9, 0.15, 0.15, 1.0] };
        seq.tracks[v1_idx].clips.push(c2);
        seq.tracks[v1_idx].transitions.push(TransitionAttachment {
            id: "tr1".into(),
            left_clip_id: Some(first_clip.id.clone()),
            right_clip_id: Some(second_clip_id),
            kind: TransitionKind::CrossDissolve,
            duration: Tick::from_seconds(1.0),
            center_tick: Tick::from_seconds(2.0),
            feather: 0.1,
            angle_deg: 0.0,
        });
        let mid_seq = evaluate_sequence(&proj, &seq_id, Tick::from_seconds(2.0), &NullFrameSource, &RenderOptions::default());
        assert!(mid_seq.get_clamped(100, 100)[0] > 0.3);

        // Node graph DAG evaluation
        let graph_id = proj.active_graph_id.clone().unwrap();
        let out = evaluate_node_graph(&proj, &graph_id, Tick::from_seconds(1.0), &NullFrameSource, &RenderOptions::default());
        assert_eq!(out.width, 1280);
        assert_eq!(out.height, 720);
    }

    #[test]
    fn color_grade_curves_and_power_window_mask() {
        let src = PixelBuffer::filled(64, 64, [0.4, 0.4, 0.4, 1.0]);
        let mut grade = ColorGrade::default();
        grade.exposure_ev = 1.5;
        grade.power_window_enabled = true;
        grade.power_window_center = [0.5, 0.5];
        grade.power_window_radius = [0.25, 0.25];
        grade.power_window_softness = 0.05;
        let out = apply_color_grade(&src, &grade, None);
        // Inside center window must brighten strongly; corner outside must stay ~0.4
        assert!(out.get_clamped(32, 32)[0] > 0.85, "center={:?}", out.get_clamped(32, 32));
        assert!((out.get_clamped(2, 2)[0] - 0.4).abs() < 0.05, "corner={:?}", out.get_clamped(2, 2));
    }

    #[test]
    fn parenting_expressions_and_track_mattes_compose_correctly() {
        let mut proj = Project::new_starter("CompHierarchy");
        let comp = &mut proj.compositions[0];
        comp.width = 128;
        comp.height = 128;
        comp.layers.clear();
        let mut parent = test_layer("p1", "NullParent", 64.0, 64.0, LayerKind::Null);
        parent.transform.expressions.insert("position".into(), "[64 + time * 10, 64, 0]".into());
        let mut child = test_layer("c1", "ChildBox", 0.0, 0.0, LayerKind::Solid { color: [0.9, 0.2, 0.1, 1.0] });
        child.parent_id = Some("p1".into());
        child.masks.push(MaskPath::rect("cm", 0.25, 0.25, 0.75, 0.75));
        comp.layers.push(child);
        comp.layers.push(parent);

        let comp_id = comp.id.clone();
        let f0 = evaluate_composition(&proj, &comp_id, Tick::ZERO, &NullFrameSource, &RenderOptions::default(), 0);
        let f2 = evaluate_composition(&proj, &comp_id, Tick::from_seconds(2.0), &NullFrameSource, &RenderOptions::default(), 0);
        // Expression shifted parent+child by +20 px horizontally between t=0 and t=2
        assert!(f0.rmse(&f2) > 0.05);
    }

    #[test]
    fn default_color_grade_is_exact_identity() {
        let src = PixelBuffer::filled(32, 32, [0.35, 0.55, 0.75, 1.0]);
        let g = ColorGrade::default();
        assert_eq!(g.wheels.gamma, [0.0, 0.0, 0.0, 0.0]);
        let out = apply_color_grade(&src, &g, None);
        assert_eq!(out.rmse(&src), 0.0);
    }

    #[test]
    fn roto_brush_segments_decontaminates_and_propagates_strokes() {
        use prism_project::v2::{RotoBrushKind, RotoLayerData, RotoStroke};

        let make_scene = |cx: f32, cy: f32| -> PixelBuffer {
            let mut b = PixelBuffer::filled(128, 128, [0.05, 0.65, 0.08, 1.0]);
            for y in 0..128 {
                for x in 0..128 {
                    let dx = x as f32 - cx;
                    let dy = y as f32 - cy;
                    if dx * dx + dy * dy <= 22.0 * 22.0 {
                        let tex = 0.72 + 0.16 * (dx * 0.25).sin() + 0.10 * (dy * 0.3).cos();
                        b.data[y * 128 + x] = [tex, 0.22, 0.18, 1.0];
                    }
                }
            }
            b
        };
        let f0 = make_scene(64.0, 64.0);
        let f1 = make_scene(76.0, 66.0);
        let roto = RotoLayerData {
            enabled: true,
            feather_px: 1.5,
            decontaminate_colors: true,
            strokes: vec![
                RotoStroke {
                    id: "fg".into(),
                    kind: RotoBrushKind::Foreground,
                    frame_tick: Tick::ZERO,
                    radius_px: 6.0,
                    points: vec![[0.5, 0.5], [0.54, 0.52]],
                },
                RotoStroke {
                    id: "bg".into(),
                    kind: RotoBrushKind::Background,
                    frame_tick: Tick::ZERO,
                    radius_px: 8.0,
                    points: vec![[0.10, 0.12], [0.10, 0.88]],
                },
                RotoStroke {
                    id: "bg2".into(),
                    kind: RotoBrushKind::Background,
                    frame_tick: Tick::ZERO,
                    radius_px: 8.0,
                    points: vec![[0.90, 0.12], [0.90, 0.88]],
                },
            ],
            ..Default::default()
        };
        let out0 = apply_roto_segmentation(&f0, &roto);
        assert!(out0.get_clamped(64, 64)[3] > 0.85, "fg center={:?}", out0.get_clamped(64, 64));
        assert!(out0.get_clamped(14, 14)[3] < 0.15, "bg corner={:?}", out0.get_clamped(14, 14));

        // Optical-flow stroke propagation onto shifted object
        let prop = propagate_roto_strokes(&f0, &f1, &roto.strokes, Tick::from_seconds(1.0));
        assert_eq!(prop.len(), 3);
        assert!(prop[0].points[0][0] > 0.53, "propagated fg x={}", prop[0].points[0][0]);
    }

    #[test]
    fn pyramidal_planar_quad_and_auto_zoom_stabilizer_work() {
        use prism_project::v2::StabilizeMode;

        let make_tex_frame = |dx: f32, dy: f32| -> PixelBuffer {
            let mut b = PixelBuffer::filled(128, 128, [0.06, 0.06, 0.08, 1.0]);
            let markers = [
                (38.0, 38.0, 0.9),
                (90.0, 38.0, 0.7),
                (90.0, 90.0, 0.85),
                (38.0, 90.0, 0.65),
                (64.0, 64.0, 0.8),
            ];
            for y in 0..128 {
                for x in 0..128 {
                    let fx = x as f32 - dx;
                    let fy = y as f32 - dy;
                    let mut v = (fx / 128.0) * 0.18 + (fy / 128.0) * 0.12;
                    for &(mx, my, amp) in &markers {
                        let d2 = (fx - mx).powi(2) + (fy - my).powi(2);
                        let g = (-d2 / 64.0).exp();
                        let cross = if (fx - mx).abs() < 3.0 || (fy - my).abs() < 3.0 { 1.0 } else { 0.4 };
                        v += amp * g * cross;
                    }
                    b.data[y * 128 + x] = [v.clamp(0.0, 1.0), (v * 0.85).clamp(0.0, 1.0), (0.2 + v * 0.5).clamp(0.0, 1.0), 1.0];
                }
            }
            b
        };
        let frames = vec![
            make_tex_frame(0.0, 0.0),
            make_tex_frame(5.0, -3.0),
            make_tex_frame(-4.0, 4.0),
            make_tex_frame(1.0, 0.0),
        ];
        // Planar 4-point quad tracker
        let quad = track_planar_quad_sequence(
            &frames[..2],
            0,
            [[0.30, 0.30], [0.70, 0.30], [0.70, 0.70], [0.30, 0.70]],
            18,
        );
        assert_eq!(quad.len(), 2);
        let q1 = quad.get(&1).unwrap();
        assert!(q1.corners[0][0] > 0.31, "planar quad did not shift: {:?}", q1.corners);

        // TRS Stabilizer + warp
        let stab = solve_video_stabilization(&frames, StabilizeMode::TranslationRotationScale, 0.8, true, 1.3);
        assert_eq!(stab.len(), 4);
        let comp1 = stab.get(&1).copied().unwrap();
        assert!(comp1[3] >= 1.0, "auto-zoom should zoom >= 1.0, got {}", comp1[3]);
        let warped = apply_stabilization_warp(&frames[1], comp1);
        assert_eq!(warped.width, 128);
    }

    #[test]
    fn scene3d_extruded_text_near_clipping_and_svg_multi_subpath() {
        let mut proj = Project::new_starter("3D Text & Clipping");
        let comp = &mut proj.compositions[0];
        comp.width = 240;
        comp.height = 160;
        comp.layers.clear();
        let mut t3d = test_layer(
            "t3d",
            "Hollow O",
            120.0,
            80.0,
            LayerKind::Mesh3D {
                primitive: Primitive3D::ExtrudedText {
                    text: "O".into(),
                    depth: 28.0,
                },
                base_color: [0.95, 0.75, 0.25, 1.0],
                metallic: 0.7,
                roughness: 0.25,
                wireframe: false,
            },
        );
        t3d.is_3d = true;
        t3d.transform.position = PropertyTrack::constant(Vec3::new(120.0, 80.0, 0.0));
        comp.layers.push(t3d);

        // Multi-contour SVG parsing ("M ... Z M ... Z")
        let subpaths = shapes::parse_svg_paths_multi("M 10 10 L 50 10 L 50 50 Z M 60 10 L 90 10 L 90 50 Z", 100.0, 100.0);
        assert_eq!(subpaths.len(), 2);

        let cid = comp.id.clone();
        let out = evaluate_composition(&proj, &cid, Tick::ZERO, &NullFrameSource, &RenderOptions::default(), 0);
        let lit = out.data.iter().filter(|p| p[0] > 0.2 && p[3] > 0.5).count();
        assert!(lit > 40, "3D extruded O produced too few lit pixels: {lit}");
    }

    #[test]
    fn compositor_guides_interleaved_3d_echo_color_nodes_and_adjustment_clip() {
        use prism_project::v2::{ColorGradeNode, ColorNodeGraph, ColorNodeKind, LayerExt};
        use prism_time::SpeedRampPoint;

        let mut proj = Project::new_starter("Stage4C Pipeline");
        let cid = proj.compositions[0].id.clone();
        {
            let comp = &mut proj.compositions[0];
            comp.width = 160;
            comp.height = 120;
            comp.layers.clear();
            // Layer 0 (Topmost): Guide layer in bright green
            let guide = test_layer("g1", "GuideGrid", 80.0, 60.0, LayerKind::Solid { color: [0.0, 1.0, 0.0, 1.0] });
            // Layer 1 (Mid): 3D Cube
            let mut cube = test_layer(
                "m1",
                "MidCube",
                80.0,
                60.0,
                LayerKind::Mesh3D {
                    primitive: Primitive3D::Cube,
                    base_color: [0.2, 0.4, 0.95, 1.0],
                    metallic: 0.3,
                    roughness: 0.4,
                    wireframe: false,
                },
            );
            cube.is_3d = true;
            cube.transform.position = PropertyTrack::constant(Vec3::new(80.0, 60.0, 0.0));
            cube.transform.scale = PropertyTrack::constant(Vec3::new(25.0, 25.0, 25.0));
            // Layer 2 (Bottom): Solid dark red + ColorNodeGraph boost
            let bot = test_layer("b1", "BottomRed", 80.0, 60.0, LayerKind::Solid { color: [0.3, 0.05, 0.05, 1.0] });

            comp.layers.push(guide);
            comp.layers.push(cube);
            comp.layers.push(bot);
        }
        proj.layer_ext.insert("g1".into(), LayerExt { is_guide: true, ..Default::default() });
        let mut node_g = ColorGrade::default();
        node_g.exposure_ev = 1.0;
        proj.color_nodes.insert("b1".into(), ColorNodeGraph {
            nodes: vec![ColorGradeNode {
                id: "cn1".into(),
                label: "Boost".into(),
                kind: ColorNodeKind::Serial,
                enabled: true,
                pos: [0.0, 0.0],
                grade: node_g,
                key_gain: 1.0,
                key_invert: false,
            }],
            connections: Vec::new(),
        });

        let preview = evaluate_composition(&proj, &cid, Tick::ZERO, &NullFrameSource, &RenderOptions::default(), 0);
        let export = evaluate_composition(
            &proj,
            &cid,
            Tick::ZERO,
            &NullFrameSource,
            &RenderOptions { render_guides: false, ..Default::default() },
            0,
        );
        // Preview shows green guide; export skips guide cleanly so bottom red/cube remain visible
        assert!(preview.get_clamped(5, 5)[1] > 0.8);
        assert!(export.get_clamped(5, 5)[1] < 0.2 && export.get_clamped(5, 5)[0] > 0.4);

        // Sequence AdjustmentLayer clip + SpeedRamp extension
        let seq_id = proj.active_sequence_id.clone().unwrap();
        let base_clip = proj
            .find_sequence(&seq_id)
            .unwrap()
            .tracks
            .iter()
            .find(|t| t.kind == TrackKind::Video && !t.clips.is_empty())
            .unwrap()
            .clips[0]
            .clone();
        {
            let seq = proj.find_sequence_mut(&seq_id).unwrap();
            seq.width = 128;
            seq.height = 96;
            // Ensure bottom track has a mid-grey solid and top track has an AdjustmentLayer brightening it
            let mut bot_clip = base_clip.clone();
            bot_clip.timeline_start = Tick::ZERO;
            bot_clip.timeline_duration = Tick::from_seconds(4.0);
            bot_clip.transform = prism_project::AnimatedTransform::centered_at(64.0, 48.0);
            bot_clip.source = ClipSource::ColorGenerator { color: [0.3, 0.3, 0.3, 1.0] };
            seq.tracks[1].clips = vec![bot_clip];

            let mut adj_clip = base_clip;
            adj_clip.id = "adj_top".into();
            adj_clip.timeline_start = Tick::ZERO;
            adj_clip.timeline_duration = Tick::from_seconds(4.0);
            adj_clip.transform = prism_project::AnimatedTransform::centered_at(64.0, 48.0);
            adj_clip.source = ClipSource::AdjustmentLayer;
            adj_clip.grade.exposure_ev = 1.5;
            seq.tracks[0].clips = vec![adj_clip];
        }
        proj.clip_ext.insert("adj_top".into(), prism_project::v2::TimelineClipExt {
            speed_ramp: vec![
                SpeedRampPoint { timeline_offset: Tick::ZERO, speed_multiplier: 1.0 },
                SpeedRampPoint { timeline_offset: Tick::from_seconds(2.0), speed_multiplier: 2.0 },
            ],
            ..Default::default()
        });
        let seq_out = evaluate_sequence(&proj, &seq_id, Tick::from_seconds(0.5), &NullFrameSource, &RenderOptions::default());
        assert_eq!(seq_out.width, 128);
        assert!(seq_out.get_clamped(64, 48)[0] > 0.65, "Adjustment clip did not brighten underlying clip: {:?}", seq_out.get_clamped(64, 48));
    }

    #[test]
    fn scene3d_aovs_torus_and_satin_style_work() {
        let cam = SceneCamera3D::default_for_comp(96, 96);
        let item = Mesh3DItem {
            world_matrix: prism_math::Mat4::translation(prism_math::Vec3::new(48.0, 48.0, 0.0)),
            texture: None,
            primitive: Some(Primitive3D::Torus { radius: 28.0, tube_radius: 10.0 }),
            card_size: [64.0, 64.0],
            base_color: [0.3, 0.8, 0.9, 1.0],
            metallic: 0.4,
            roughness: 0.3,
            wireframe: false,
        };
        let aov = render_3d_scene_with_aovs(96, 96, &[item], &cam, &[], CameraViewPreset::ActiveCamera, false);
        assert!(aov.object_ids.iter().any(|&id| id == 1), "missing torus Object ID AOV");
        assert!(aov.depth.iter().any(|&d| d.is_finite()), "missing finite Z-depth AOV");
        assert!(aov.normals.iter().any(|n| n[0] != 0.0 || n[1] != 0.0 || n[2] != 0.0));

        let mut styles = LayerStyles::default();
        styles.satin_enabled = true;
        styles.satin_opacity = 0.85;
        styles.satin_color = [1.0, 0.2, 0.2];
        let styled = apply_layer_styles(&aov.rgba, &styles);
        assert!(styled.rmse(&aov.rgba) > 0.002, "satin style made no visual contour");
    }
}

