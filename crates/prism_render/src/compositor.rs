//! Hierarchical 2D/3D Layer Compositor, Expression Evaluator,
//! Multi-Track Sequence Evaluator (with Speed, Reverse, Freeze & Transitions),
//! and Topological VFX Node Graph Evaluator.

use crate::grade::{apply_color_grade, apply_color_node_graph};
use crate::masks::{apply_masks_to_buffer, rasterize_mask_stack};
use crate::roto::apply_roto_segmentation;
use crate::scene3d::{render_3d_scene_with_aovs, Mesh3DItem, Scene3dAovOutput, SceneCamera3D, SceneLight3D};
use crate::shapes::{rasterize_shape_layer_at};
use crate::styles::apply_layer_styles;
use crate::text::{rasterize_text_layer_at, rasterize_text_layer_with_ext};
use crate::tracking::{apply_stabilization_warp, deform_puppet_pins};
use crate::{resample_buffer, FrameSource, RenderOptions};
use prism_color::{blend_pixel, BlendMode, PixelBuffer};
use prism_effects::{
    optical_flow_interpolate, process_effect_with_context, EffectCatalog,
    EffectEvalContext, ParamMap, ParamValue, TransitionParams,
};
use prism_gpu::{
    apply_deep_glow_with_fallback, apply_effect_gpu_with_fallback,
    apply_transition_with_fallback, blend_layers_with_fallback, GpuContext,
};
use prism_math::{eval_expression, ExprContext, ExprValue, LayerTransform3D, Mat4, Quat, Vec3};
use prism_project::v2::{CameraSolveData, LayerExt, PaintBrushMode, PaintStroke, RetimeMode};
use prism_project::{
    ClipSource, Composition, EffectInstance, Layer, LayerKind, Project, TimelineClip, TrackKind,
    TrackMatteMode, VfxNodeKind,
};
use prism_time::{integrate_speed_ramp, Tick};
use rayon::prelude::*;
use std::collections::{BTreeMap, HashSet};
use std::sync::OnceLock;

static BUILTIN_CATALOG: OnceLock<EffectCatalog> = OnceLock::new();

pub fn builtin_catalog() -> &'static EffectCatalog {
    BUILTIN_CATALOG.get_or_init(EffectCatalog::builtin)
}

/// Evaluates `AnimatedTransform` + attached sandboxed expressions at `tick`.
struct LayerExprCtx<'a> {
    comp: &'a Composition,
    layer_idx: usize,
    tick: Tick,
    base: ExprValue,
}

impl<'a> ExprContext for LayerExprCtx<'a> {
    fn time(&self) -> f64 {
        self.tick.to_seconds()
    }

    fn frame(&self) -> f64 {
        self.tick.to_seconds() * self.comp.fps.as_f64()
    }

    fn duration(&self) -> f64 {
        self.comp.duration.to_seconds().max(0.001)
    }

    fn comp_width(&self) -> f64 {
        self.comp.width as f64
    }

    fn comp_height(&self) -> f64 {
        self.comp.height as f64
    }

    fn base_value(&self) -> ExprValue {
        self.base.clone()
    }

    fn layer_index(&self) -> f64 {
        (self.layer_idx + 1) as f64
    }

    fn lookup_layer_prop(&self, layer_name: &str, prop_path: &str) -> Option<ExprValue> {
        let target = self
            .comp
            .layers
            .iter()
            .find(|l| l.name == layer_name || l.id == layer_name)?;
        let tf = target.transform.evaluate(self.tick);
        let lp = prop_path.to_lowercase();
        if lp.contains("position") {
            Some(ExprValue::Vec(vec![tf.position.x, tf.position.y, tf.position.z]))
        } else if lp.contains("scale") {
            Some(ExprValue::Vec(vec![tf.scale_pct.x, tf.scale_pct.y, tf.scale_pct.z]))
        } else if lp.contains("rotation") {
            Some(ExprValue::Scalar(tf.rotation_z_deg))
        } else if lp.contains("opacity") {
            Some(ExprValue::Scalar(tf.opacity_pct))
        } else {
            None
        }
    }

    fn eval_loop_out(&self, mode: &str) -> Option<ExprValue> {
        let layer = self.comp.layers.get(self.layer_idx)?;
        let track = &layer.transform.position;
        if track.keyframes.len() < 2 {
            return None;
        }
        let first_t = track.keyframes.first()?.time;
        let last_t = track.keyframes.last()?.time;
        let span = (last_t.0 - first_t.0).max(1);
        if self.tick <= last_t {
            let p = track.evaluate(self.tick);
            return Some(ExprValue::Vec(vec![p.x, p.y, p.z]));
        }
        let m = mode.to_lowercase();
        let rel = self.tick.0 - first_t.0;
        let cyc = rel.rem_euclid(span);
        let sample_t = if m.contains("pingpong") && ((rel / span) % 2 == 1) {
            Tick(last_t.0 - cyc)
        } else {
            Tick(first_t.0 + cyc)
        };
        let p = track.evaluate(sample_t);
        Some(ExprValue::Vec(vec![p.x, p.y, p.z]))
    }
}

fn eval_layer_transform(comp: &Composition, layer_idx: usize, tick: Tick) -> LayerTransform3D {
    let layer = &comp.layers[layer_idx];
    let mut tf = layer.transform.evaluate(tick);

    for (prop, expr_src) in &layer.transform.expressions {
        if expr_src.trim().is_empty() {
            continue;
        }
        let base = match prop.as_str() {
            "position" => ExprValue::Vec(vec![tf.position.x, tf.position.y, tf.position.z]),
            "anchor" | "anchor_point" => ExprValue::Vec(vec![tf.anchor.x, tf.anchor.y, tf.anchor.z]),
            "scale" => ExprValue::Vec(vec![tf.scale_pct.x, tf.scale_pct.y, tf.scale_pct.z]),
            "rotation" | "rotation_z" => ExprValue::Scalar(tf.rotation_z_deg),
            "rotation_x" => ExprValue::Scalar(tf.rotation_x_deg),
            "rotation_y" => ExprValue::Scalar(tf.rotation_y_deg),
            "opacity" => ExprValue::Scalar(tf.opacity_pct),
            _ => ExprValue::Scalar(0.0),
        };
        let ctx = LayerExprCtx { comp, layer_idx, tick, base };
        if let Ok(val) = eval_expression(expr_src, &ctx) {
            match prop.as_str() {
                "position" => {
                    let v = val.as_vec(3);
                    tf.position = Vec3::new(v[0], v[1], v[2]);
                }
                "anchor" | "anchor_point" => {
                    let v = val.as_vec(3);
                    tf.anchor = Vec3::new(v[0], v[1], v[2]);
                }
                "scale" => {
                    let v = val.as_vec(3);
                    tf.scale_pct = Vec3::new(v[0], v[1], v[2]);
                }
                "rotation" | "rotation_z" => tf.rotation_z_deg = val.as_scalar(),
                "rotation_x" => tf.rotation_x_deg = val.as_scalar(),
                "rotation_y" => tf.rotation_y_deg = val.as_scalar(),
                "opacity" => tf.opacity_pct = val.as_scalar().clamp(0.0, 100.0),
                _ => {}
            }
        }
    }
    tf
}

fn resolve_world_matrix(comp: &Composition, layer_idx: usize, tick: Tick) -> (Mat4, LayerTransform3D) {
    let tf = eval_layer_transform(comp, layer_idx, tick);
    let mut local = tf.to_matrix();
    let mut cur_parent = comp.layers[layer_idx].parent_id.clone();
    let mut visited = HashSet::new();
    visited.insert(comp.layers[layer_idx].id.clone());

    while let Some(pid) = cur_parent {
        if !visited.insert(pid.clone()) {
            break; // cycle guard
        }
        if let Some((p_idx, p_layer)) = comp.layers.iter().enumerate().find(|(_, l)| l.id == pid) {
            let p_tf = eval_layer_transform(comp, p_idx, tick);
            local = p_tf.to_matrix().mul(local);
            cur_parent = p_layer.parent_id.clone();
        } else {
            break;
        }
    }
    (local, tf)
}

/// Evaluates an `EffectInstance` with animated scalar/vec2 tracks, expressions, and GPU fallback.
pub fn apply_effect_instance(
    inst: &EffectInstance,
    src: &PixelBuffer,
    tick: Tick,
    fps: f64,
    gpu: Option<&GpuContext>,
) -> PixelBuffer {
    apply_effect_instance_with_context(inst, src, tick, fps, gpu, None, None)
}

fn needs_audio_window(id: &str) -> bool {
    matches!(id, "fx.gen.audio_spectrum" | "fx.gen.audio_waveform" | "fx.audio.spectrum")
}

/// Extended `EffectInstance` evaluator supporting GPU kernels as well as temporal/multi-input/audio callbacks.
pub fn apply_effect_instance_with_context(
    inst: &EffectInstance,
    src: &PixelBuffer,
    tick: Tick,
    fps: f64,
    gpu: Option<&GpuContext>,
    temporal_frame: Option<&dyn Fn(f64) -> Option<PixelBuffer>>,
    secondary_layer: Option<&dyn Fn(usize) -> Option<PixelBuffer>>,
) -> PixelBuffer {
    apply_effect_instance_full(inst, src, tick, fps, gpu, temporal_frame, secondary_layer, None, None)
}

fn apply_effect_instance_full(
    inst: &EffectInstance,
    src: &PixelBuffer,
    tick: Tick,
    fps: f64,
    gpu: Option<&GpuContext>,
    temporal_frame: Option<&dyn Fn(f64) -> Option<PixelBuffer>>,
    secondary_layer: Option<&dyn Fn(usize) -> Option<PixelBuffer>>,
    audio_window: Option<&[f32]>,
    aov: Option<&Scene3dAovOutput>,
) -> PixelBuffer {
    if !inst.enabled || src.width == 0 || src.height == 0 {
        return src.clone();
    }
    let time_sec = tick.to_seconds();
    let frame_idx = (time_sec * fps).round().max(0.0) as u32;

    let mut params: ParamMap = inst.params.clone();
    for (k, track) in &inst.animated_scalars {
        params.insert(k.clone(), ParamValue::Float(track.evaluate(tick)));
    }
    for (k, track) in &inst.animated_vec2 {
        let v = track.evaluate(tick);
        params.insert(k.clone(), ParamValue::Vec2([v.x, v.y]));
    }

    // Optional per-effect scalar expression override
    struct SimpleTimeCtx {
        t: f64,
        f: f64,
        base: ExprValue,
        w: f64,
        h: f64,
    }
    impl ExprContext for SimpleTimeCtx {
        fn time(&self) -> f64 { self.t }
        fn frame(&self) -> f64 { self.f }
        fn duration(&self) -> f64 { 10.0 }
        fn comp_width(&self) -> f64 { self.w }
        fn comp_height(&self) -> f64 { self.h }
        fn base_value(&self) -> ExprValue { self.base.clone() }
        fn layer_index(&self) -> f64 { 1.0 }
        fn lookup_layer_prop(&self, _: &str, _: &str) -> Option<ExprValue> { None }
        fn eval_loop_out(&self, _: &str) -> Option<ExprValue> { None }
    }

    for (k, expr_src) in &inst.expressions {
        if expr_src.trim().is_empty() {
            continue;
        }
        let base_val = match params.get(k) {
            Some(ParamValue::Float(x)) => ExprValue::Scalar(*x),
            Some(ParamValue::Vec2(v)) => ExprValue::Vec(vec![v[0], v[1]]),
            _ => ExprValue::Scalar(0.0),
        };
        let ctx = SimpleTimeCtx {
            t: time_sec,
            f: time_sec * fps,
            base: base_val,
            w: src.width as f64,
            h: src.height as f64,
        };
        if let Ok(val) = eval_expression(expr_src, &ctx) {
            match val {
                ExprValue::Scalar(s) => {
                    params.insert(k.clone(), ParamValue::Float(s));
                }
                ExprValue::Vec(v) if v.len() >= 2 => {
                    params.insert(k.clone(), ParamValue::Vec2([v[0], v[1]]));
                }
                _ => {}
            }
        }
    }

    let cat = builtin_catalog();

    // Preserve explicit composite_mode for Deep Glow GPU path
    if inst.effect_id == "fx.glow.deep" && gpu.is_some() {
        if let Some(desc) = cat.find("fx.glow.deep") {
            let fval = |key: &str| -> f32 {
                match params.get(key).or_else(|| desc.params.iter().find(|p| p.id == key).map(|p| &p.default)) {
                    Some(ParamValue::Float(v)) => *v as f32,
                    _ => 0.0,
                }
            };
            let tint = match params.get("tint").or_else(|| desc.params.iter().find(|p| p.id == "tint").map(|p| &p.default)) {
                Some(ParamValue::Color(c)) => [c[0] as f32, c[1] as f32, c[2] as f32],
                _ => [1.0, 1.0, 1.0],
            };
            let mode = match params.get("composite_mode") {
                Some(ParamValue::Enum(m)) => *m,
                _ => 0,
            };
            return apply_deep_glow_with_fallback(
                gpu,
                src,
                &prism_effects::DeepGlowParams {
                    threshold: fval("threshold"),
                    soft_knee: fval("soft_knee"),
                    exposure: fval("exposure"),
                    intensity: fval("intensity"),
                    radius_px: fval("radius"),
                    spread: fval("spread"),
                    saturation: fval("saturation"),
                    tint_color: tint,
                    tint_mix: fval("tint_mix"),
                    highlight_preserve: fval("highlight_preserve"),
                    composite_mode: mode,
                },
            );
        }
    }

    // Dispatch all GPU-accelerated effects (blur, color, keying, distort) when GPU context exists
    if gpu.is_some() && cat.find(&inst.effect_id).is_some_and(|d| d.gpu_supported) {
        return apply_effect_gpu_with_fallback(
            gpu,
            cat,
            &inst.effect_id,
            &params,
            src,
            time_sec,
            frame_idx,
        );
    }

    let eval_ctx = EffectEvalContext {
        time_sec,
        fps: fps.round().clamp(1.0, 240.0) as u32,
        frame_index: frame_idx,
        temporal_frame,
        secondary_layer,
        audio_window,
        mask_matte: None,
        aov_depth: aov.map(|a| a.depth.as_slice()),
        aov_normals: aov.map(|a| a.normals.as_slice()),
        aov_object_id: aov.map(|a| a.object_ids.as_slice()),
    };
    process_effect_with_context(cat, &inst.effect_id, &params, src, &eval_ctx)
}

fn fetch_retimed_media(
    project: &Project,
    asset_id: &str,
    src_sec: f64,
    fps: f64,
    rw: u32,
    rh: u32,
    source: &dyn FrameSource,
    retime_mode: RetimeMode,
) -> Option<PixelBuffer> {
    let clamped_sec = src_sec.max(0.0);
    if retime_mode == RetimeMode::FrameSampling || fps <= 1.0 {
        return source
            .fetch_frame(asset_id, clamped_sec, rw, rh)
            .or_else(|| {
                project.find_asset(asset_id).map(|a| {
                    PixelBuffer::filled(rw, rh, a.solid_color.unwrap_or([0.0, 0.0, 0.0, 1.0]))
                })
            });
    }
    let f_pos = clamped_sec * fps;
    let f0 = f_pos.floor();
    let frac = (f_pos - f0) as f32;
    let t0 = f0 / fps;
    let b0 = source.fetch_frame(asset_id, t0, rw, rh);
    if frac < 0.02 || frac > 0.98 {
        return b0.or_else(|| {
            project.find_asset(asset_id).map(|a| {
                PixelBuffer::filled(rw, rh, a.solid_color.unwrap_or([0.0, 0.0, 0.0, 1.0]))
            })
        });
    }
    let t1 = (f0 + 1.0) / fps;
    let b1 = source.fetch_frame(asset_id, t1, rw, rh);
    match (b0, b1) {
        (Some(a), Some(b)) => {
            if retime_mode == RetimeMode::OpticalFlow {
                Some(optical_flow_interpolate(&a, &b, frac))
            } else {
                let mut out = PixelBuffer::new(rw, rh);
                let w1 = frac;
                let w0 = 1.0 - frac;
                out.data
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(i, dst)| {
                        let pa = a.data[i];
                        let pb = b.data[i];
                        *dst = [
                            pa[0] * w0 + pb[0] * w1,
                            pa[1] * w0 + pb[1] * w1,
                            pa[2] * w0 + pb[2] * w1,
                            pa[3] * w0 + pb[3] * w1,
                        ];
                    });
                Some(out)
            }
        }
        (Some(a), None) => Some(a),
        _ => project.find_asset(asset_id).map(|a| {
            PixelBuffer::filled(rw, rh, a.solid_color.unwrap_or([0.0, 0.0, 0.0, 1.0]))
        }),
    }
}

/// Composites `fg` (size `fw x fh`, centered in local comp coordinates) transformed by `world_mat`
/// (in full comp pixel coordinates) over `dst` (`dw x dh`, rendered at `quality_scale`).
fn warp_and_blend(
    dst: &PixelBuffer,
    fg: &PixelBuffer,
    world_mat: &Mat4,
    opacity: f32,
    blend_mode: BlendMode,
    quality_scale: f32,
    gpu: Option<&GpuContext>,
) -> PixelBuffer {
    if fg.width == 0 || fg.height == 0 || opacity <= 1e-4 {
        return dst.clone();
    }
    let dw = dst.width;
    let dh = dst.height;
    let inv_q = 1.0 / quality_scale.max(0.05) as f64;
    let q = quality_scale.max(0.05) as f64;

    // Fast path: aligned pure translation / identity when at origin comp-center
    let is_unrotated = world_mat.m[1].abs() < 1e-5
        && world_mat.m[4].abs() < 1e-5
        && (world_mat.m[0] - 1.0).abs() < 1e-5
        && (world_mat.m[5] - 1.0).abs() < 1e-5;
    let exact_center_x = (dw as f64 * 0.5) * inv_q;
    let exact_center_y = (dh as f64 * 0.5) * inv_q;

    let warped = if is_unrotated
        && fg.width == dw
        && fg.height == dh
        && (world_mat.m[12] - exact_center_x).abs() < 0.05
        && (world_mat.m[13] - exact_center_y).abs() < 0.05
    {
        fg.clone()
    } else if let Some(inv_m) = world_mat.inverse_2d_affine() {
        let mut warped = PixelBuffer::new(dw, dh);
        let wu = dw as usize;
        let f_cx = fg.width as f64 * 0.5;
        let f_cy = fg.height as f64 * 0.5;
        warped.data.par_chunks_exact_mut(wu).enumerate().for_each(|(y, row)| {
            let cy = (y as f64 + 0.5) * inv_q;
            for x in 0..wu {
                let cx = (x as f64 + 0.5) * inv_q;
                let local = inv_m.transform_point(Vec3::new(cx, cy, 0.0));
                let sx = (local.x * q + f_cx - 0.5) as f32;
                let sy = (local.y * q + f_cy - 0.5) as f32;
                if sx >= -0.5 && sx < fg.width as f32 + 0.5 && sy >= -0.5 && sy < fg.height as f32 + 0.5 {
                    row[x] = fg.sample_bilinear(sx, sy, false);
                }
            }
        });
        warped
    } else {
        fg.clone()
    };

    blend_layers_with_fallback(gpu, dst, &warped, opacity, blend_mode)
}

fn apply_track_matte(fg: &mut PixelBuffer, matte_src: &PixelBuffer, mode: TrackMatteMode) {
    if mode == TrackMatteMode::None || fg.data.len() != matte_src.data.len() {
        return;
    }
    fg.data
        .par_iter_mut()
        .zip(matte_src.data.par_iter())
        .for_each(|(p, &m)| {
            let mv = match mode {
                TrackMatteMode::Alpha => m[3].clamp(0.0, 1.0),
                TrackMatteMode::AlphaInverted => (1.0 - m[3]).clamp(0.0, 1.0),
                TrackMatteMode::Luma => (0.2126 * m[0] + 0.7152 * m[1] + 0.0722 * m[2]).clamp(0.0, 1.0),
                TrackMatteMode::LumaInverted => {
                    (1.0 - (0.2126 * m[0] + 0.7152 * m[1] + 0.0722 * m[2])).clamp(0.0, 1.0)
                }
                TrackMatteMode::None => 1.0,
            };
            p[0] *= mv;
            p[1] *= mv;
            p[2] *= mv;
            p[3] *= mv;
        });
}

fn apply_solved_camera_frame(
    base: &SceneCamera3D,
    solve: &CameraSolveData,
    frame_idx: u32,
    comp_w: u32,
    comp_h: u32,
) -> SceneCamera3D {
    if solve.frames.is_empty() {
        return base.clone();
    }
    let sf = solve
        .frames
        .iter()
        .min_by_key(|f| f.frame_idx.abs_diff(frame_idx))
        .unwrap();

    // Map solved camera pose relative to composition 3D center
    let scale_px = comp_h.max(1) as f64 * 0.25;
    let fov = if sf.fov_deg > 1.0 && sf.fov_deg < 175.0 {
        sf.fov_deg
    } else {
        base.fov_deg
    };
    let default_dist = (comp_h.max(1) as f64 * 0.5) / (fov.to_radians() as f64 * 0.5).tan().max(1e-4);
    let eye = Vec3::new(
        comp_w as f64 * 0.5 + sf.position[0] as f64 * scale_px,
        comp_h as f64 * 0.5 + sf.position[1] as f64 * scale_px,
        default_dist + sf.position[2] as f64 * scale_px,
    );
    let rot_q = Quat::from_euler_zyx_deg(Vec3::new(
        sf.rotation_deg[0] as f64,
        sf.rotation_deg[1] as f64,
        sf.rotation_deg[2] as f64,
    ));
    let forward = rot_q.to_mat4().transform_point(Vec3::new(0.0, 0.0, -500.0));
    SceneCamera3D {
        position: eye,
        target: eye.add(forward),
        fov_deg: fov,
        depth_of_field: base.depth_of_field,
        aperture: base.aperture,
        focus_distance: base.focus_distance,
    }
}

/// Rasterizes non-destructive `PaintStroke`s (`Brush`, `Clone`, `Eraser`) onto `buf`
/// with soft hardness falloff, pressure-scaled radius, and spatial/temporal clone sampling.
pub fn apply_paint_strokes(
    buf: &mut PixelBuffer,
    strokes: &[PaintStroke],
    quality_scale: f32,
    temporal_frame: Option<&dyn Fn(f64) -> Option<PixelBuffer>>,
    layer_time_sec: f64,
    write_on_progress: Option<f32>,
) {
    if strokes.is_empty() || buf.width == 0 || buf.height == 0 {
        return;
    }
    let w = buf.width as usize;
    let h = buf.height as usize;
    let wf = w as f32;
    let hf = h as f32;
    let q = quality_scale.clamp(0.1, 1.0);

    for stroke in strokes {
        if stroke.points.is_empty() || stroke.opacity <= 1e-4 {
            continue;
        }
        let mut mask = vec![0.0f32; w * h];
        let base_r = (stroke.radius_px * q).max(0.5);
        let hardness = stroke.hardness.clamp(0.0, 0.999);

        let max_pts = if stroke.write_on {
            let p = write_on_progress.unwrap_or(1.0).clamp(0.0, 1.0);
            ((stroke.points.len() as f32) * p).ceil().max(1.0) as usize
        } else {
            stroke.points.len()
        };
        let pts = &stroke.points[..max_pts.min(stroke.points.len())];

        let mut stamp_dab = |cx: f32, cy: f32, pressure: f32| {
            let r = (base_r * pressure.clamp(0.1, 2.5)).max(0.5);
            let x0 = ((cx - r).floor() as i32).max(0);
            let y0 = ((cy - r).floor() as i32).max(0);
            let x1 = ((cx + r).ceil() as i32).min(w as i32 - 1);
            let y1 = ((cy + r).ceil() as i32).min(h as i32 - 1);
            for y in y0..=y1 {
                let dy = y as f32 - cy;
                for x in x0..=x1 {
                    let dx = x as f32 - cx;
                    let d = (dx * dx + dy * dy).sqrt() / r;
                    if d >= 1.0 {
                        continue;
                    }
                    let falloff = if d <= hardness {
                        1.0
                    } else {
                        let t = ((1.0 - d) / (1.0 - hardness).max(1e-4)).clamp(0.0, 1.0);
                        t * t * (3.0 - 2.0 * t)
                    };
                    let idx = (y as usize) * w + (x as usize);
                    if falloff > mask[idx] {
                        mask[idx] = falloff;
                    }
                }
            }
        };

        if pts.len() == 1 {
            stamp_dab(pts[0].pos[0] * wf, pts[0].pos[1] * hf, pts[0].pressure);
        } else {
            for seg in pts.windows(2) {
                let x0 = seg[0].pos[0] * wf;
                let y0 = seg[0].pos[1] * hf;
                let p0 = seg[0].pressure;
                let x1 = seg[1].pos[0] * wf;
                let y1 = seg[1].pos[1] * hf;
                let p1 = seg[1].pressure;
                let dist = (x1 - x0).hypot(y1 - y0);
                let step = (base_r * 0.25).max(1.0);
                let steps = (dist / step).ceil().max(1.0) as usize;
                for s in 0..=steps {
                    let u = s as f32 / steps as f32;
                    stamp_dab(x0 + (x1 - x0) * u, y0 + (y1 - y0) * u, p0 + (p1 - p0) * u);
                }
            }
        }

        let op = stroke.opacity.clamp(0.0, 1.0);
        match stroke.mode {
            PaintBrushMode::Brush => {
                let col = stroke.color;
                for (dst, &m) in buf.data.iter_mut().zip(mask.iter()) {
                    let a = (m * op * col[3]).clamp(0.0, 1.0);
                    if a <= 1e-5 {
                        continue;
                    }
                    let inv = 1.0 - a;
                    dst[0] = col[0] * a + dst[0] * inv;
                    dst[1] = col[1] * a + dst[1] * inv;
                    dst[2] = col[2] * a + dst[2] * inv;
                    dst[3] = a + dst[3] * inv;
                }
            }
            PaintBrushMode::Clone => {
                let clone_src_owned: PixelBuffer = if stroke.clone_time_offset_sec.abs() > 1e-4 {
                    temporal_frame
                        .and_then(|cb| cb(layer_time_sec + stroke.clone_time_offset_sec as f64))
                        .unwrap_or_else(|| buf.clone())
                } else {
                    buf.clone()
                };
                let ox = stroke.clone_offset[0] * q;
                let oy = stroke.clone_offset[1] * q;
                for y in 0..h {
                    for x in 0..w {
                        let idx = y * w + x;
                        let a = (mask[idx] * op).clamp(0.0, 1.0);
                        if a <= 1e-5 {
                            continue;
                        }
                        let src_px = clone_src_owned.sample_bilinear(x as f32 + ox, y as f32 + oy, true);
                        let dst = &mut buf.data[idx];
                        let inv = 1.0 - a;
                        dst[0] = src_px[0] * a + dst[0] * inv;
                        dst[1] = src_px[1] * a + dst[1] * inv;
                        dst[2] = src_px[2] * a + dst[2] * inv;
                        dst[3] = src_px[3] * a + dst[3] * inv;
                    }
                }
            }
            PaintBrushMode::Eraser => {
                for (dst, &m) in buf.data.iter_mut().zip(mask.iter()) {
                    let keep = (1.0 - m * op).clamp(0.0, 1.0);
                    if keep < 1.0 - 1e-5 {
                        dst[0] *= keep;
                        dst[1] *= keep;
                        dst[2] *= keep;
                        dst[3] *= keep;
                    }
                }
            }
        }
    }
}

/// Evaluates an entire `Composition` at `tick` (with hierarchical parenting, precomp recursion,
/// masks, track mattes, layer styles, effects, grading, motion blur, and integrated 3D scene).
pub fn evaluate_composition(
    project: &Project,
    comp_id: &str,
    tick: Tick,
    source: &dyn FrameSource,
    opts: &RenderOptions,
    recursion_depth: usize,
) -> PixelBuffer {
    let Some(comp) = project.find_comp(comp_id) else {
        return PixelBuffer::new(1, 1);
    };
    if recursion_depth > 8 {
        return PixelBuffer::new(comp.width.max(1), comp.height.max(1));
    }

    let q = opts.quality_scale.clamp(0.1, 1.0);
    let rw = ((comp.width as f32 * q).round() as u32).max(2);
    let rh = ((comp.height as f32 * q).round() as u32).max(2);

    // Sub-frame Motion Blur shutter integration when enabled
    let any_mb = opts.enable_motion_blur && comp.motion_blur_samples > 1 && comp.layers.iter().any(|l| l.enabled && l.motion_blur);
    if any_mb && recursion_depth == 0 {
        let samples = comp.motion_blur_samples.clamp(2, 8);
        let frame_sec = 1.0 / comp.fps.as_f64().max(1.0);
        let shutter_sec = frame_sec * (comp.motion_blur_shutter_deg as f64 / 360.0);
        let mut mb_opts = opts.clone();
        mb_opts.enable_motion_blur = false;
        let mut acc = PixelBuffer::new(rw, rh);
        for s in 0..samples {
            let offset_u = (s as f64 / (samples - 1) as f64) - 0.5;
            let st = Tick(tick.0 + Tick::from_seconds(offset_u * shutter_sec).0);
            let sub = evaluate_composition(project, comp_id, st, source, &mb_opts, recursion_depth + 1);
            let w = 1.0 / samples as f32;
            for (dst, &px) in acc.data.iter_mut().zip(sub.data.iter()) {
                dst[0] += px[0] * w;
                dst[1] += px[1] * w;
                dst[2] += px[2] * w;
                dst[3] += px[3] * w;
            }
        }
        return acc;
    }

    let bg = comp.background;
    let mut canvas = PixelBuffer::filled(rw, rh, [bg[0] * bg[3], bg[1] * bg[3], bg[2] * bg[3], bg[3]]);

    let any_solo = comp.layers.iter().any(|l| l.solo && l.enabled);

    // Track matte consumer indices: track i-1 can serve as matte for layer i (bottom-to-top or AE stack:
    // AE layers are ordered top-to-bottom visually, so index `i-1` is immediately ABOVE `i`!).
    // Wait: let's iterate layers in back-to-front order (`(0..comp.layers.len()).rev()`),
    // so index `0` is TOPMOST layer and `len - 1` is BOTTOMMOST layer!
    let mut matte_provider_indices = HashSet::new();
    for i in 1..comp.layers.len() {
        if comp.layers[i].track_matte != TrackMatteMode::None && comp.layers[i].enabled {
            matte_provider_indices.insert(i - 1);
        }
    }

    // Collect 3D camera, 3D lights, and 3D items
    let frame_idx = (tick.to_seconds() * comp.fps.as_f64()).round().max(0.0) as u32;
    let mut scene_camera = SceneCamera3D::default_for_comp(comp.width, comp.height);
    if let Some(ref comp_solve) = comp.camera_solve {
        scene_camera = apply_solved_camera_frame(&scene_camera, comp_solve, frame_idx, comp.width, comp.height);
    }
    let mut scene_lights: Vec<SceneLight3D> = Vec::new();
    let mut scene_3d_items: Vec<Mesh3DItem> = Vec::new();
    let mut last_3d_aov: Option<Scene3dAovOutput> = None;
    let mut had_camera_layer = false;

    for (idx, layer) in comp.layers.iter().enumerate() {
        if !layer.enabled || tick < layer.in_tick || tick >= layer.out_tick {
            continue;
        }
        let lex = project.layer_ext.get(&layer.id);
        match &layer.kind {
            &LayerKind::Camera3D { fov_deg, depth_of_field, aperture, focus_distance, .. } => {
                had_camera_layer = true;
                let (wmat, _) = resolve_world_matrix(comp, idx, tick);
                let eye = wmat.transform_point(Vec3::ZERO);
                let look_target = wmat.transform_point(Vec3::new(0.0, 0.0, -500.0));
                scene_camera = SceneCamera3D {
                    position: eye,
                    target: look_target,
                    fov_deg,
                    depth_of_field,
                    aperture,
                    focus_distance,
                };
                if let Some(solve) = lex.and_then(|e| e.camera_solve.as_ref()) {
                    scene_camera = apply_solved_camera_frame(&scene_camera, solve, frame_idx, comp.width, comp.height);
                }
            }
            &LayerKind::Light3D { kind, color, intensity, cone_angle_deg, casts_shadows } => {
                let (wmat, _) = resolve_world_matrix(comp, idx, tick);
                let pos = wmat.transform_point(Vec3::ZERO);
                let dir = wmat.transform_point(Vec3::new(0.0, 0.0, -1.0)).sub(pos).normalize();
                scene_lights.push(SceneLight3D {
                    kind,
                    position: pos,
                    direction: dir,
                    color,
                    intensity,
                    cone_angle_deg,
                    casts_shadows,
                });
            }
            _ => {
                if !had_camera_layer && comp.camera_solve.is_none() {
                    if let Some(solve) = lex.and_then(|e| e.camera_solve.as_ref()) {
                        scene_camera = apply_solved_camera_frame(&scene_camera, solve, frame_idx, comp.width, comp.height);
                    }
                }
            }
        }
    }

    // Helper to rasterize raw content (without effects/grade) at arbitrary composition seconds
    let render_layer_raw_at = |layer: &Layer, lex: Option<&LayerExt>, at_comp_sec: f64| -> Option<PixelBuffer> {
        let layer_t = at_comp_sec - layer.start_offset.to_seconds();
        let retime_mode = lex.map(|e| e.retime_mode).unwrap_or(RetimeMode::FrameSampling);
        let mut raw_opt: Option<PixelBuffer> = match &layer.kind {
            &LayerKind::Media { ref asset_id, trim_in, speed } => {
                let eff_t = if let Some(remap) = lex.and_then(|e| e.time_remap.as_ref()) {
                    remap.evaluate(Tick::from_seconds(layer_t.max(0.0)))
                } else {
                    trim_in.to_seconds() + (layer_t - layer.in_tick.to_seconds()) * speed
                };
                fetch_retimed_media(project, asset_id, eff_t, comp.fps.as_f64(), rw, rh, source, retime_mode)
            }
            LayerKind::Solid { color } => Some(PixelBuffer::filled(rw, rh, [
                color[0] * color[3],
                color[1] * color[3],
                color[2] * color[3],
                color[3],
            ])),
            LayerKind::Text(spec) => {
                let mut scaled_spec = spec.clone();
                scaled_spec.font_size_px *= q;
                scaled_spec.tracking_px *= q;
                scaled_spec.stroke_width_px *= q;
                scaled_spec.shadow_blur_px *= q;
                scaled_spec.shadow_offset = [spec.shadow_offset[0] * q, spec.shadow_offset[1] * q];
                Some(rasterize_text_layer_at(&scaled_spec, lex, rw, rh, layer_t.max(0.0)))
            }
            LayerKind::Shape(spec) => {
                let mut scaled_spec = spec.clone();
                scaled_spec.size = [spec.size[0] * q, spec.size[1] * q];
                scaled_spec.corner_radius *= q;
                scaled_spec.stroke_width_px *= q;
                scaled_spec.repeater_offset = [spec.repeater_offset[0] * q, spec.repeater_offset[1] * q];
                scaled_spec.round_corners_px *= q;
                scaled_spec.offset_px *= q;
                scaled_spec.wiggle_paths *= q;
                Some(rasterize_shape_layer_at(&scaled_spec, rw, rh, layer_t.max(0.0)))
            }
            LayerKind::Precomp { comp_id: sub_id } => {
                Some(evaluate_composition(project, sub_id, Tick::from_seconds(layer_t.max(0.0)), source, opts, recursion_depth + 1))
            }
            LayerKind::Null | LayerKind::Adjustment | LayerKind::Camera3D { .. } | LayerKind::Light3D { .. } | LayerKind::Mesh3D { .. } => None,
        };
        if let Some(ref mut buf) = raw_opt {
            if !layer.puppet_pins.is_empty() {
                *buf = deform_puppet_pins(buf, &layer.puppet_pins);
            }
            apply_masks_to_buffer(buf, &layer.masks);
            if let Some(roto) = project.roto_layers.get(&layer.id) {
                *buf = apply_roto_segmentation(buf, roto);
            }
        }
        raw_opt
    };

    // Helper to rasterize an arbitrary content layer into (rw, rh) local buffer + apply masks, roto, styles, fx, grade & color nodes
    let render_layer_local = |idx: usize, layer: &Layer| -> Option<(PixelBuffer, Mat4, f32)> {
        let lex = project.layer_ext.get(&layer.id);
        let (wmat, tf) = resolve_world_matrix(comp, idx, tick);
        let op = (tf.opacity_pct as f32 / 100.0).clamp(0.0, 1.0);

        let mut buf = render_layer_raw_at(layer, lex, tick.to_seconds())?;
        let temp_cb = |alt_sec: f64| -> Option<PixelBuffer> {
            render_layer_raw_at(layer, lex, alt_sec)
        };
        if let Some(strokes) = lex.map(|e| e.paint_strokes.as_slice()).filter(|s| !s.is_empty()) {
            let span = (layer.out_tick.0 - layer.in_tick.0).max(1) as f64;
            let write_on_p = ((tick.0 - layer.in_tick.0) as f64 / span).clamp(0.0, 1.0) as f32;
            apply_paint_strokes(&mut buf, strokes, q, Some(&temp_cb), tick.to_seconds(), Some(write_on_p));
        }
        let audio_win = layer
            .effects
            .iter()
            .any(|e| e.enabled && needs_audio_window(&e.effect_id))
            .then(|| source.fetch_audio_window(tick.to_seconds(), 256))
            .flatten();
        let sec_cb = |ref_idx: usize| -> Option<PixelBuffer> {
            let (s_idx, s_layer) = comp
                .layers
                .iter()
                .enumerate()
                .filter(|(i, l)| {
                    *i != idx
                        && l.enabled
                        && !matches!(
                            l.kind,
                            LayerKind::Null
                                | LayerKind::Camera3D { .. }
                                | LayerKind::Light3D { .. }
                                | LayerKind::Adjustment
                        )
                })
                .nth(ref_idx)?;
            let s_lex = project.layer_ext.get(&s_layer.id);
            let raw = render_layer_raw_at(s_layer, s_lex, tick.to_seconds())?;
            let (s_wmat, s_tf) = resolve_world_matrix(comp, s_idx, tick);
            let s_op = (s_tf.opacity_pct as f32 / 100.0).clamp(0.0, 1.0);
            let blank = PixelBuffer::new(rw, rh);
            Some(warp_and_blend(&blank, &raw, &s_wmat, s_op, BlendMode::Normal, q, opts.gpu.as_deref()))
        };

        for eff in &layer.effects {
            buf = apply_effect_instance_full(
                eff,
                &buf,
                tick,
                comp.fps.as_f64(),
                opts.gpu.as_deref(),
                Some(&temp_cb),
                Some(&sec_cb),
                audio_win.as_deref(),
                None,
            );
        }
        buf = apply_layer_styles(&buf, &layer.styles);
        buf = apply_color_grade(&buf, &layer.grade, opts.gpu.as_deref());
        if let Some(cgraph) = project.color_nodes.get(&layer.id) {
            buf = apply_color_node_graph(&buf, cgraph, opts.gpu.as_deref());
        }
        Some((buf, wmat, op))
    };

    // Pass 1: iterate back-to-front (`rev()`) rendering interleaved 2D bins and 3D depth-buffered bins
    for idx in (0..comp.layers.len()).rev() {
        let layer = &comp.layers[idx];
        let lex = project.layer_ext.get(&layer.id);
        if lex.is_some_and(|e| e.is_guide) && (!opts.render_guides || recursion_depth > 0) {
            continue;
        }
        if !layer.enabled || tick < layer.in_tick || tick >= layer.out_tick {
            continue;
        }
        if any_solo && !layer.solo {
            continue;
        }
        if matte_provider_indices.contains(&idx) {
            continue; // consumed directly by layer idx+1
        }

        let is_adjustment = matches!(layer.kind, LayerKind::Adjustment)
            || lex.is_some_and(|e| e.is_adjustment);

        if matches!(layer.kind, LayerKind::Null | LayerKind::Camera3D { .. } | LayerKind::Light3D { .. }) && !is_adjustment {
            continue;
        }

        if let LayerKind::Mesh3D { ref primitive, base_color, metallic, roughness, wireframe } = layer.kind {
            let (wmat, _) = resolve_world_matrix(comp, idx, tick);
            scene_3d_items.push(Mesh3DItem {
                world_matrix: wmat,
                texture: None,
                primitive: Some(primitive.clone()),
                card_size: [comp.width as f32 * 0.4, comp.height as f32 * 0.4],
                base_color,
                metallic,
                roughness,
                wireframe,
            });
            continue;
        }

        // Interleaved 2D/3D binning: when encountering a non-3D layer after 3D layers, flush 3D bin first!
        if (!layer.is_3d || is_adjustment) && !scene_3d_items.is_empty() {
            let pass_3d = render_3d_scene_with_aovs(
                rw,
                rh,
                &scene_3d_items,
                &scene_camera,
                &scene_lights,
                opts.camera_view,
                opts.force_wireframe_3d,
            );
            canvas = blend_layers_with_fallback(opts.gpu.as_deref(), &canvas, &pass_3d.rgba, 1.0, BlendMode::Normal);
            last_3d_aov = Some(pass_3d);
            scene_3d_items.clear();
        }

        if is_adjustment {
            // Adjustment layer processes composite-so-far through effects, color grade, color nodes & masks
            let mut adjusted = canvas.clone();
            let adj_audio = layer
                .effects
                .iter()
                .any(|e| e.enabled && needs_audio_window(&e.effect_id))
                .then(|| source.fetch_audio_window(tick.to_seconds(), 256))
                .flatten();
            for eff in &layer.effects {
                adjusted = apply_effect_instance_full(
                    eff,
                    &adjusted,
                    tick,
                    comp.fps.as_f64(),
                    opts.gpu.as_deref(),
                    None,
                    None,
                    adj_audio.as_deref(),
                    last_3d_aov.as_ref(),
                );
            }
            adjusted = apply_color_grade(&adjusted, &layer.grade, opts.gpu.as_deref());
            if let Some(cgraph) = project.color_nodes.get(&layer.id) {
                adjusted = apply_color_node_graph(&adjusted, cgraph, opts.gpu.as_deref());
            }
            let (_, tf) = resolve_world_matrix(comp, idx, tick);
            let op = (tf.opacity_pct as f32 / 100.0).clamp(0.0, 1.0);
            if let Some(mask_a) = rasterize_mask_stack(&layer.masks, rw, rh) {
                canvas.data.par_iter_mut().enumerate().for_each(|(i, dst)| {
                    let m = mask_a[i] * op;
                    let adj = adjusted.data[i];
                    *dst = blend_pixel(*dst, adj, m, layer.blend_mode, i as u32);
                });
            } else {
                canvas = blend_layers_with_fallback(opts.gpu.as_deref(), &canvas, &adjusted, op, layer.blend_mode);
            }
        } else if let Some((buf, wmat, op)) = render_layer_local(idx, layer) {
            if layer.track_matte != TrackMatteMode::None && idx > 0 {
                if let Some((matte_buf, matte_wmat, matte_op)) = render_layer_local(idx - 1, &comp.layers[idx - 1]) {
                    let blank = PixelBuffer::new(rw, rh);
                    let transformed_matte = warp_and_blend(&blank, &matte_buf, &matte_wmat, matte_op, BlendMode::Normal, q, opts.gpu.as_deref());
                    let transformed_fg = warp_and_blend(&blank, &buf, &wmat, op, BlendMode::Normal, q, opts.gpu.as_deref());
                    let mut matted_fg = transformed_fg;
                    apply_track_matte(&mut matted_fg, &transformed_matte, layer.track_matte);
                    canvas = blend_layers_with_fallback(opts.gpu.as_deref(), &canvas, &matted_fg, 1.0, layer.blend_mode);
                    continue;
                }
            }
            if layer.is_3d {
                scene_3d_items.push(Mesh3DItem {
                    world_matrix: wmat,
                    texture: Some(buf),
                    primitive: None,
                    card_size: [comp.width as f32, comp.height as f32],
                    base_color: [1.0, 1.0, 1.0, op],
                    metallic: 0.05,
                    roughness: 0.85,
                    wireframe: false,
                });
            } else {
                canvas = warp_and_blend(&canvas, &buf, &wmat, op, layer.blend_mode, q, opts.gpu.as_deref());
            }
        }
    }

    // Render any remaining 3D layers & primitives together into unified depth-buffered frame
    if !scene_3d_items.is_empty() {
        let pass_3d = render_3d_scene_with_aovs(
            rw,
            rh,
            &scene_3d_items,
            &scene_camera,
            &scene_lights,
            opts.camera_view,
            opts.force_wireframe_3d,
        );
        canvas = blend_layers_with_fallback(opts.gpu.as_deref(), &canvas, &pass_3d.rgba, 1.0, BlendMode::Normal);
        let _ = last_3d_aov.insert(pass_3d);
    }

    canvas
}

fn evaluate_clip_buffer(
    project: &Project,
    clip: &TimelineClip,
    seq_w: u32,
    seq_h: u32,
    rw: u32,
    rh: u32,
    q: f32,
    tick: Tick,
    fps: f64,
    source: &dyn FrameSource,
    opts: &RenderOptions,
) -> PixelBuffer {
    let ext = project.clip_ext.get(&clip.id);
    let retime_mode = ext.map(|e| e.retime_mode).unwrap_or(RetimeMode::FrameSampling);
    let local_elapsed = (tick.0 - clip.timeline_start.0).max(0);
    let dur = clip.timeline_duration.0.max(1);
    let compute_source_tick = |elapsed_ticks: i64| -> Tick {
        if let Some(ft) = clip.freeze_frame_tick {
            ft
        } else if let Some(remap) = ext.and_then(|e| e.time_remap.as_ref()) {
            Tick::from_seconds(remap.evaluate(Tick(elapsed_ticks)).max(0.0))
        } else if let Some(ramp) = ext.filter(|e| !e.speed_ramp.is_empty()) {
            let eff_elapsed = if clip.reverse { dur - elapsed_ticks } else { elapsed_ticks };
            let delta = integrate_speed_ramp(Tick(eff_elapsed.max(0)), clip.speed.abs(), &ramp.speed_ramp);
            Tick(clip.source_in.0 + delta.0)
        } else if clip.reverse {
            Tick(clip.source_in.0 + (((dur - elapsed_ticks) as f64) * clip.speed.abs()) as i64)
        } else {
            Tick(clip.source_in.0 + ((elapsed_ticks as f64) * clip.speed.abs()) as i64)
        }
    };
    let source_tick = compute_source_tick(local_elapsed);

    let eval_clip_source_raw = |s_tick: Tick| -> PixelBuffer {
        match &clip.source {
            ClipSource::MediaAsset { asset_id } => fetch_retimed_media(
                project,
                asset_id,
                s_tick.to_seconds().max(0.0),
                fps,
                rw,
                rh,
                source,
                retime_mode,
            )
            .unwrap_or_else(|| PixelBuffer::new(rw, rh)),
            ClipSource::Composition { comp_id } => {
                evaluate_composition(project, comp_id, s_tick, source, opts, 0)
            }
            ClipSource::Title(spec) => {
                let mut s = spec.clone();
                s.font_size_px *= q;
                s.tracking_px *= q;
                s.stroke_width_px *= q;
                s.shadow_blur_px *= q;
                s.shadow_offset = [spec.shadow_offset[0] * q, spec.shadow_offset[1] * q];
                rasterize_text_layer_with_ext(&s, None, rw, rh)
            }
            ClipSource::ColorGenerator { color } => PixelBuffer::filled(rw, rh, [
                color[0] * color[3],
                color[1] * color[3],
                color[2] * color[3],
                color[3],
            ]),
            ClipSource::Compound { sequence_id } => {
                evaluate_sequence(project, sequence_id, s_tick, source, opts)
            }
            ClipSource::AdjustmentLayer => PixelBuffer::new(rw, rh),
            ClipSource::Multicam {
                angles,
                active_angle,
            } => {
                let chosen = ext.map(|e| e.multicam_active_angle).unwrap_or(*active_angle);
                if let Some(asset_id) = angles.get(chosen).or_else(|| angles.first()) {
                    fetch_retimed_media(
                        project,
                        asset_id,
                        s_tick.to_seconds().max(0.0),
                        fps,
                        rw,
                        rh,
                        source,
                        retime_mode,
                    )
                    .unwrap_or_else(|| PixelBuffer::new(rw, rh))
                } else {
                    PixelBuffer::new(rw, rh)
                }
            }
        }
    };

    let mut buf = eval_clip_source_raw(source_tick);
    apply_masks_to_buffer(&mut buf, &clip.masks);
    if let Some(roto) = project.roto_layers.get(&clip.id) {
        buf = apply_roto_segmentation(&buf, roto);
    }

    let clip_audio = clip
        .effects
        .iter()
        .any(|e| e.enabled && needs_audio_window(&e.effect_id))
        .then(|| source.fetch_audio_window(tick.to_seconds(), 256))
        .flatten();
    let temp_cb = |alt_sec: f64| -> Option<PixelBuffer> {
        let alt_elapsed = (Tick::from_seconds(alt_sec).0 - clip.timeline_start.0).max(0);
        Some(eval_clip_source_raw(compute_source_tick(alt_elapsed)))
    };
    for eff in &clip.effects {
        buf = apply_effect_instance_full(
            eff,
            &buf,
            tick,
            fps,
            opts.gpu.as_deref(),
            Some(&temp_cb),
            None,
            clip_audio.as_deref(),
            None,
        );
    }
    buf = apply_layer_styles(&buf, &clip.styles);
    buf = apply_color_grade(&buf, &clip.grade, opts.gpu.as_deref());
    if let Some(cgraph) = project.color_nodes.get(&clip.id) {
        buf = apply_color_node_graph(&buf, cgraph, opts.gpu.as_deref());
    }
    if let Some(stab) = ext.and_then(|e| e.stabilize.as_ref()).filter(|s| s.enabled) {
        let local_frame = (Tick(local_elapsed).to_seconds() * fps).round() as i64;
        if let Some(&offset) = stab
            .solved_offsets
            .get(&local_frame)
            .or_else(|| stab.solved_offsets.values().next())
        {
            buf = apply_stabilization_warp(&buf, offset);
        }
    }

    let tf = clip.transform.evaluate(tick);
    let wmat = tf.to_matrix();
    let _ = (seq_w, seq_h);
    let blank = PixelBuffer::new(rw, rh);
    warp_and_blend(&blank, &buf, &wmat, clip.opacity, BlendMode::Normal, q, opts.gpu.as_deref())
}

/// Evaluates an NLE multi-track `Sequence` at `tick` (bottom-to-top video tracks + transitions + grades).
pub fn evaluate_sequence(
    project: &Project,
    seq_id: &str,
    tick: Tick,
    source: &dyn FrameSource,
    opts: &RenderOptions,
) -> PixelBuffer {
    let Some(seq) = project.find_sequence(seq_id) else {
        return PixelBuffer::new(1, 1);
    };
    let q = opts.quality_scale.clamp(0.1, 1.0);
    let rw = ((seq.width as f32 * q).round() as u32).max(2);
    let rh = ((seq.height as f32 * q).round() as u32).max(2);
    let mut canvas = PixelBuffer::filled(rw, rh, [0.0, 0.0, 0.0, 1.0]);

    let video_tracks: Vec<&prism_project::Track> = seq
        .tracks
        .iter()
        .filter(|t| t.kind == TrackKind::Video && t.enabled && !t.muted)
        .collect();
    let any_solo = video_tracks.iter().any(|t| t.solo);

    // Track 0 is topmost V2, last track is bottommost V1 -> iterate `.rev()` bottom-to-top
    for track in video_tracks.into_iter().rev() {
        if any_solo && !track.solo {
            continue;
        }
        // Check if an active transition covers `tick` on this track
        let active_tr = track.transitions.iter().find(|tr| {
            let half = tr.duration.0 / 2;
            tick.0 >= tr.center_tick.0 - half && tick.0 <= tr.center_tick.0 + half
        });

        if let Some(tr) = active_tr {
            let half = (tr.duration.0 / 2).max(1) as f64;
            let progress = ((tick.0 - (tr.center_tick.0 - tr.duration.0 / 2)) as f64 / (half * 2.0)).clamp(0.0, 1.0) as f32;
            let buf_a = tr
                .left_clip_id
                .as_ref()
                .and_then(|cid| track.clips.iter().find(|c| c.id == *cid))
                .map(|c| evaluate_clip_buffer(project, c, seq.width, seq.height, rw, rh, q, tick, seq.fps.as_f64(), source, opts))
                .unwrap_or_else(|| PixelBuffer::filled(rw, rh, [0.0, 0.0, 0.0, 1.0]));
            let buf_b = tr
                .right_clip_id
                .as_ref()
                .and_then(|cid| track.clips.iter().find(|c| c.id == *cid))
                .map(|c| evaluate_clip_buffer(project, c, seq.width, seq.height, rw, rh, q, tick, seq.fps.as_f64(), source, opts))
                .unwrap_or_else(|| PixelBuffer::filled(rw, rh, [0.0, 0.0, 0.0, 1.0]));
            let tr_res = apply_transition_with_fallback(
                opts.gpu.as_deref(),
                &buf_a,
                &buf_b,
                progress,
                &TransitionParams {
                    kind: tr.kind,
                    feather: tr.feather,
                    angle_deg: tr.angle_deg,
                    intensity: 1.0,
                },
            );
            canvas = blend_layers_with_fallback(opts.gpu.as_deref(), &canvas, &tr_res, 1.0, BlendMode::Normal);
            continue;
        }

        // Normal active clip(s) covering `tick` on this track
        for clip in &track.clips {
            if !clip.enabled {
                continue;
            }
            let end = clip.timeline_start.0 + clip.timeline_duration.0;
            if tick.0 >= clip.timeline_start.0 && tick.0 < end {
                if matches!(clip.source, ClipSource::AdjustmentLayer) {
                    let mut adj = canvas.clone();
                    let adj_audio = clip
                        .effects
                        .iter()
                        .any(|e| e.enabled && needs_audio_window(&e.effect_id))
                        .then(|| source.fetch_audio_window(tick.to_seconds(), 256))
                        .flatten();
                    for eff in &clip.effects {
                        adj = apply_effect_instance_full(
                            eff,
                            &adj,
                            tick,
                            seq.fps.as_f64(),
                            opts.gpu.as_deref(),
                            None,
                            None,
                            adj_audio.as_deref(),
                            None,
                        );
                    }
                    adj = apply_layer_styles(&adj, &clip.styles);
                    adj = apply_color_grade(&adj, &clip.grade, opts.gpu.as_deref());
                    if let Some(cgraph) = project.color_nodes.get(&clip.id) {
                        adj = apply_color_node_graph(&adj, cgraph, opts.gpu.as_deref());
                    }
                    let op = clip.opacity.clamp(0.0, 1.0);
                    if let Some(mask_a) = rasterize_mask_stack(&clip.masks, rw, rh) {
                        canvas.data.par_iter_mut().enumerate().for_each(|(i, dst)| {
                            let m = mask_a[i] * op;
                            let a = adj.data[i];
                            *dst = blend_pixel(*dst, a, m, clip.blend_mode, i as u32);
                        });
                    } else {
                        canvas = blend_layers_with_fallback(opts.gpu.as_deref(), &canvas, &adj, op, clip.blend_mode);
                    }
                } else {
                    let fg = evaluate_clip_buffer(
                        project,
                        clip,
                        seq.width,
                        seq.height,
                        rw,
                        rh,
                        q,
                        tick,
                        seq.fps.as_f64(),
                        source,
                        opts,
                    );
                    canvas = blend_layers_with_fallback(opts.gpu.as_deref(), &canvas, &fg, 1.0, clip.blend_mode);
                }
            }
        }
    }

    canvas
}

/// Evaluates a Fusion-style `NodeGraph` in topological DAG order, returning `MediaOut` frame.
pub fn evaluate_node_graph(
    project: &Project,
    graph_id: &str,
    tick: Tick,
    source: &dyn FrameSource,
    opts: &RenderOptions,
) -> PixelBuffer {
    let Some(graph) = project.find_graph(graph_id) else {
        return PixelBuffer::new(1, 1);
    };
    let Ok(order) = graph.topological_order() else {
        return PixelBuffer::new(graph.width.max(1), graph.height.max(1));
    };

    let q = opts.quality_scale.clamp(0.1, 1.0);
    let rw = ((graph.width as f32 * q).round() as u32).max(2);
    let rh = ((graph.height as f32 * q).round() as u32).max(2);
    let fps = project.fps.as_f64();

    let mut node_outputs: BTreeMap<String, PixelBuffer> = BTreeMap::new();
    let get_input = |node_id: &str, port: &str, outputs: &BTreeMap<String, PixelBuffer>| -> Option<PixelBuffer> {
        graph
            .edges
            .iter()
            .find(|e| e.to_node == node_id && e.to_port == port)
            .or_else(|| graph.edges.iter().find(|e| e.to_node == node_id))
            .and_then(|e| outputs.get(&e.from_node).cloned())
    };

    let mut media_out: Option<PixelBuffer> = None;

    for nid in order {
        let Some(node) = graph.nodes.iter().find(|n| n.id == nid) else {
            continue;
        };
        if node.bypass {
            if let Some(pass) = get_input(&nid, "input", &node_outputs) {
                node_outputs.insert(nid.clone(), pass);
                continue;
            }
        }

        let res = match &node.kind {
            VfxNodeKind::MediaIn { asset_id } => source
                .fetch_frame(asset_id, tick.to_seconds().max(0.0), rw, rh)
                .or_else(|| {
                    project
                        .find_asset(asset_id)
                        .map(|a| PixelBuffer::filled(rw, rh, a.solid_color.unwrap_or([0.0, 0.0, 0.0, 1.0])))
                })
                .unwrap_or_else(|| PixelBuffer::new(rw, rh)),
            VfxNodeKind::CompIn { comp_id } => {
                let sub = evaluate_composition(project, comp_id, tick, source, opts, 0);
                resample_buffer(&sub, rw, rh)
            }
            VfxNodeKind::Background { color } => PixelBuffer::filled(rw, rh, [
                color[0] * color[3],
                color[1] * color[3],
                color[2] * color[3],
                color[3],
            ]),
            VfxNodeKind::Merge { blend_mode, mix } => {
                let bg = get_input(&nid, "bg", &node_outputs)
                    .unwrap_or_else(|| PixelBuffer::new(rw, rh));
                let fg = get_input(&nid, "fg", &node_outputs)
                    .unwrap_or_else(|| PixelBuffer::new(rw, rh));
                blend_layers_with_fallback(opts.gpu.as_deref(), &bg, &fg, *mix, *blend_mode)
            }
            VfxNodeKind::Transform { translate, scale, rotation_deg } => {
                let inp = get_input(&nid, "input", &node_outputs)
                    .unwrap_or_else(|| PixelBuffer::new(rw, rh));
                prism_effects::extra::transform_2d(
                    &inp,
                    [(translate.x * q as f64) as f32, (translate.y * q as f64) as f32],
                    (scale.x as f32 * 100.0).max(1.0),
                    *rotation_deg,
                    1.0,
                )
            }
            VfxNodeKind::Effect { effect_id, params } => {
                let inp = get_input(&nid, "input", &node_outputs)
                    .unwrap_or_else(|| PixelBuffer::new(rw, rh));
                let inst = EffectInstance {
                    id: nid.clone(),
                    effect_id: effect_id.clone(),
                    display_name: node.name.clone(),
                    enabled: true,
                    preset_id: None,
                    params: params.clone(),
                    animated_scalars: BTreeMap::new(),
                    animated_vec2: BTreeMap::new(),
                    expressions: BTreeMap::new(),
                };
                apply_effect_instance(&inst, &inp, tick, fps, opts.gpu.as_deref())
            }
            VfxNodeKind::ColorCorrect(grade) => {
                let inp = get_input(&nid, "input", &node_outputs)
                    .unwrap_or_else(|| PixelBuffer::new(rw, rh));
                apply_color_grade(&inp, grade, opts.gpu.as_deref())
            }
            VfxNodeKind::MaskShape(mask) => {
                let mut inp = get_input(&nid, "input", &node_outputs)
                    .unwrap_or_else(|| PixelBuffer::filled(rw, rh, [1.0; 4]));
                apply_masks_to_buffer(&mut inp, std::slice::from_ref(mask));
                inp
            }
            VfxNodeKind::Keyer { key_color, tolerance, softness, spill } => {
                let inp = get_input(&nid, "input", &node_outputs)
                    .unwrap_or_else(|| PixelBuffer::new(rw, rh));
                prism_effects::keying::chroma_key(&inp, *key_color, *tolerance, *softness, *spill)
            }
            VfxNodeKind::Blur { radius_x, radius_y, directional_deg } => {
                let inp = get_input(&nid, "input", &node_outputs)
                    .unwrap_or_else(|| PixelBuffer::new(rw, rh));
                if directional_deg.abs() > 0.01 {
                    prism_effects::blur::directional_blur(&inp, *directional_deg, (radius_x * q).max(0.0))
                } else {
                    prism_gpu::apply_gaussian_blur_with_fallback(
                        opts.gpu.as_deref(),
                        &inp,
                        (*radius_x * q).max(0.0),
                        (*radius_y * q).max(0.0),
                    )
                }
            }
            VfxNodeKind::Glow { threshold, intensity, radius_px, tint } => {
                let inp = get_input(&nid, "input", &node_outputs)
                    .unwrap_or_else(|| PixelBuffer::new(rw, rh));
                let gp = prism_effects::glow::DeepGlowParams {
                    threshold: *threshold,
                    intensity: *intensity,
                    radius_px: (*radius_px * q).max(1.0),
                    tint_color: *tint,
                    tint_mix: if *tint == [1.0, 1.0, 1.0] { 0.0 } else { 0.65 },
                    ..Default::default()
                };
                apply_deep_glow_with_fallback(opts.gpu.as_deref(), &inp, &gp)
            }
            VfxNodeKind::Curves { luma, red, green, blue } => {
                let inp = get_input(&nid, "input", &node_outputs)
                    .unwrap_or_else(|| PixelBuffer::new(rw, rh));
                let mut cg = prism_project::ColorGrade::default();
                cg.luma_curve = luma.clone();
                cg.red_curve = red.clone();
                cg.green_curve = green.clone();
                cg.blue_curve = blue.clone();
                apply_color_grade(&inp, &cg, opts.gpu.as_deref())
            }
            VfxNodeKind::Distortion { mode, amount, frequency } => {
                let inp = get_input(&nid, "input", &node_outputs)
                    .unwrap_or_else(|| PixelBuffer::new(rw, rh));
                let t_sec = tick.to_seconds() as f32;
                match mode.as_str() {
                    "wave" => prism_effects::distort::wave_warp(&inp, *amount * q, (*frequency * 40.0).max(4.0), 0.0, t_sec * 4.0),
                    "twirl" => prism_effects::distort::twirl(&inp, [0.5, 0.5], (rw.min(rh) as f32) * 0.45, *amount * 4.0),
                    "glitch" => prism_effects::distort::digital_glitch(&inp, (*amount * 0.04).clamp(0.0, 1.0), *amount * q, t_sec * 5.0),
                    "rgb_split" => prism_effects::distort::rgb_split(&inp, [*amount * q, 0.0], [-*amount * q, 0.0]),
                    _ => prism_effects::distort::ripple(&inp, [0.5, 0.5], (rw.max(rh) as f32) * 0.6, (*frequency * 25.0).max(4.0), *amount * q, t_sec * 5.0),
                }
            }
            VfxNodeKind::Text(spec) => {
                let rendered = rasterize_text_layer_at(spec, None, rw, rh, tick.to_seconds());
                if let Some(bg) = get_input(&nid, "input", &node_outputs) {
                    blend_layers_with_fallback(opts.gpu.as_deref(), &bg, &rendered, 1.0, BlendMode::Normal)
                } else {
                    rendered
                }
            }
            VfxNodeKind::Shape(spec) => {
                let rendered = rasterize_shape_layer_at(spec, rw, rh, tick.to_seconds());
                if let Some(bg) = get_input(&nid, "input", &node_outputs) {
                    blend_layers_with_fallback(opts.gpu.as_deref(), &bg, &rendered, 1.0, BlendMode::Normal)
                } else {
                    rendered
                }
            }
            VfxNodeKind::Particles { preset_kind, birth_rate, velocity, gravity, size_px, color, seed } => {
                let inp = get_input(&nid, "input", &node_outputs)
                    .unwrap_or_else(|| PixelBuffer::new(rw, rh));
                let pp = prism_effects::particles::ParticleParams {
                    seed: *seed,
                    preset_kind: *preset_kind,
                    birth_rate: *birth_rate,
                    velocity: *velocity * q,
                    gravity: *gravity * q,
                    size_px: (*size_px * q).max(1.5),
                    color_birth: *color,
                    color_death: [color[0] * 0.6, color[1] * 0.3, color[2] * 0.2, 0.0],
                    ..Default::default()
                };
                prism_effects::particles::render_particles(&inp, tick.to_seconds(), &pp)
            }
            VfxNodeKind::Camera3D { .. } | VfxNodeKind::Light3D { .. } | VfxNodeKind::CommentBackdrop { .. } | VfxNodeKind::Group { .. } => {
                get_input(&nid, "input", &node_outputs).unwrap_or_else(|| PixelBuffer::new(rw, rh))
            }
            VfxNodeKind::Scene3D { primitive, base_color, roughness, metallic, rotation_deg } => {
                let cam = graph
                    .nodes
                    .iter()
                    .find_map(|n| match &n.kind {
                        VfxNodeKind::Camera3D { fov_deg, pos, target } if !n.bypass => Some(SceneCamera3D {
                            position: Vec3::new(pos[0] as f64, pos[1] as f64, pos[2] as f64),
                            target: Vec3::new(target[0] as f64, target[1] as f64, target[2] as f64),
                            fov_deg: *fov_deg,
                            depth_of_field: false,
                            aperture: 0.0,
                            focus_distance: 5.0,
                        }),
                        _ => None,
                    })
                    .unwrap_or(SceneCamera3D {
                        position: Vec3::new(0.0, 1.2, 4.2),
                        target: Vec3::ZERO,
                        fov_deg: 45.0,
                        depth_of_field: false,
                        aperture: 0.0,
                        focus_distance: 4.2,
                    });
                let mut lights: Vec<SceneLight3D> = graph
                    .nodes
                    .iter()
                    .filter_map(|n| match &n.kind {
                        VfxNodeKind::Light3D { color, intensity, pos } if !n.bypass => Some(SceneLight3D {
                            kind: prism_project::LightKind::Point,
                            position: Vec3::new(pos[0] as f64, pos[1] as f64, pos[2] as f64),
                            direction: Vec3::new(0.0, -1.0, -1.0),
                            color: *color,
                            intensity: *intensity,
                            cone_angle_deg: 45.0,
                            casts_shadows: true,
                        }),
                        _ => None,
                    })
                    .collect();
                if lights.is_empty() {
                    lights.push(SceneLight3D {
                        kind: prism_project::LightKind::Directional,
                        position: Vec3::new(3.0, 4.0, 4.0),
                        direction: Vec3::new(-0.5, -0.7, -0.6),
                        color: [1.0, 0.97, 0.92],
                        intensity: 2.2,
                        cone_angle_deg: 45.0,
                        casts_shadows: true,
                    });
                }
                let world_matrix = Mat4::rotation_z(rotation_deg[2] as f64)
                    .mul(Mat4::rotation_y(rotation_deg[1] as f64))
                    .mul(Mat4::rotation_x(rotation_deg[0] as f64));
                let item = Mesh3DItem {
                    world_matrix,
                    texture: None,
                    primitive: Some(primitive.clone()),
                    card_size: [2.0, 2.0],
                    base_color: [base_color[0], base_color[1], base_color[2], 1.0],
                    metallic: *metallic,
                    roughness: *roughness,
                    wireframe: false,
                };
                let aov = render_3d_scene_with_aovs(
                    rw,
                    rh,
                    &[item],
                    &cam,
                    &lights,
                    opts.camera_view,
                    false,
                );
                if let Some(bg) = get_input(&nid, "input", &node_outputs) {
                    blend_layers_with_fallback(opts.gpu.as_deref(), &bg, &aov.rgba, 1.0, BlendMode::Normal)
                } else {
                    aov.rgba
                }
            }
            VfxNodeKind::MediaOut => {
                let out = get_input(&nid, "input", &node_outputs)
                    .unwrap_or_else(|| PixelBuffer::new(rw, rh));
                media_out = Some(out.clone());
                out
            }
        };

        node_outputs.insert(nid, res);
    }

    media_out.unwrap_or_else(|| PixelBuffer::new(rw, rh))
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_project::v2::{PaintStrokePoint, SolvedCameraFrame};
    use prism_project::{AnimatedTransform, ColorGrade, LayerStyles, Primitive3D, TrackMatteMode};

    #[test]
    fn paint_strokes_brush_clone_and_eraser_rasterize_cleanly() {
        let mut buf = PixelBuffer::filled(96, 64, [0.1, 0.2, 0.6, 1.0]);
        // Paint a bright green dot at (0.25, 0.5)
        let brush = PaintStroke {
            id: "s_brush".into(),
            mode: PaintBrushMode::Brush,
            points: vec![PaintStrokePoint { pos: [0.25, 0.5], pressure: 1.0 }],
            radius_px: 8.0,
            hardness: 0.75,
            color: [0.1, 0.95, 0.2, 1.0],
            opacity: 1.0,
            ..Default::default()
        };
        // Clone from green dot (offset -0.5*96 = -48px -> 0.25) onto (0.75, 0.5), with temporal fallback
        let clone_s = PaintStroke {
            id: "s_clone".into(),
            mode: PaintBrushMode::Clone,
            points: vec![PaintStrokePoint { pos: [0.75, 0.5], pressure: 1.0 }],
            radius_px: 6.0,
            hardness: 0.9,
            opacity: 1.0,
            clone_offset: [-48.0, 0.0],
            clone_time_offset_sec: 0.0,
            ..Default::default()
        };
        // Erase center (0.5, 0.5)
        let erase_s = PaintStroke {
            id: "s_erase".into(),
            mode: PaintBrushMode::Eraser,
            points: vec![PaintStrokePoint { pos: [0.5, 0.5], pressure: 1.0 }],
            radius_px: 6.0,
            hardness: 1.0,
            opacity: 1.0,
            ..Default::default()
        };

        apply_paint_strokes(&mut buf, &[brush, clone_s, erase_s], 1.0, None, 0.0, None);
        let p_brush = buf.get_clamped(24, 32);
        let p_clone = buf.get_clamped(72, 32);
        let p_erase = buf.get_clamped(48, 32);
        assert!(p_brush[1] > 0.8 && p_brush[0] < 0.2, "brush pixel mismatch: {p_brush:?}");
        assert!(p_clone[1] > 0.7, "clone pixel did not sample green dab: {p_clone:?}");
        assert!(p_erase[3] < 0.05, "eraser pixel did not clear alpha: {p_erase:?}");

        // Temporal clone sampling test
        let mut t_buf = PixelBuffer::filled(64, 64, [0.0, 0.0, 0.0, 1.0]);
        let temp_cb = |_t: f64| Some(PixelBuffer::filled(64, 64, [0.9, 0.3, 0.1, 1.0]));
        let temp_clone = PaintStroke {
            id: "s_tclone".into(),
            mode: PaintBrushMode::Clone,
            points: vec![PaintStrokePoint { pos: [0.5, 0.5], pressure: 1.0 }],
            radius_px: 8.0,
            hardness: 1.0,
            opacity: 1.0,
            clone_offset: [0.0, 0.0],
            clone_time_offset_sec: -0.5,
            ..Default::default()
        };
        apply_paint_strokes(&mut t_buf, &[temp_clone], 1.0, Some(&temp_cb), 1.0, None);
        let p_tc = t_buf.get_clamped(32, 32);
        assert!(p_tc[0] > 0.8 && p_tc[2] < 0.2, "temporal clone failed: {p_tc:?}");
    }

    #[test]
    fn compositor_respects_layer_ext_camera_solve_on_camera3d() {
        let mut proj = Project::new_starter("CamSolve3D");
        let cid = proj.compositions[0].id.clone();
        {
            let comp = &mut proj.compositions[0];
            comp.width = 160;
            comp.height = 120;
            comp.layers.clear();
            let cam = Layer {
                id: "cam1".into(),
                name: "Solved Camera".into(),
                enabled: true,
                solo: false,
                locked: false,
                is_3d: true,
                parent_id: None,
                blend_mode: BlendMode::Normal,
                track_matte: TrackMatteMode::None,
                in_tick: Tick::ZERO,
                out_tick: Tick::from_seconds(5.0),
                start_offset: Tick::ZERO,
                motion_blur: false,
                kind: LayerKind::Camera3D {
                    fov_deg: 45.0,
                    focal_length_mm: 35.0,
                    depth_of_field: false,
                    aperture: 0.4,
                    focus_distance: 200.0,
                },
                transform: AnimatedTransform::centered_at(80.0, 60.0),
                masks: Vec::new(),
                effects: Vec::new(),
                grade: ColorGrade::default(),
                trackers: Vec::new(),
                styles: LayerStyles::default(),
                puppet_pins: Vec::new(),
            };
            let mut cube = cam.clone();
            cube.id = "cube1".into();
            cube.name = "Cube".into();
            cube.kind = LayerKind::Mesh3D {
                primitive: Primitive3D::Cube,
                base_color: [0.9, 0.4, 0.2, 1.0],
                metallic: 0.2,
                roughness: 0.5,
                wireframe: false,
            };
            cube.transform.scale = prism_math::PropertyTrack::constant(Vec3::new(30.0, 30.0, 30.0));
            comp.layers.push(cam);
            comp.layers.push(cube);
        }

        let no_solve = evaluate_composition(&proj, &cid, Tick::ZERO, &crate::NullFrameSource, &RenderOptions::default(), 0);
        proj.layer_ext.insert(
            "cam1".into(),
            LayerExt {
                camera_solve: Some(CameraSolveData {
                    frames: vec![SolvedCameraFrame {
                        frame_idx: 0,
                        position: [1.5, 0.0, 0.0],
                        rotation_deg: [0.0, -12.0, 0.0],
                        fov_deg: 55.0,
                    }],
                    points: Vec::new(),
                    avg_reproj_error_px: 0.2,
                    focal_length_mm: 35.0,
                }),
                ..Default::default()
            },
        );
        let with_solve = evaluate_composition(&proj, &cid, Tick::ZERO, &crate::NullFrameSource, &RenderOptions::default(), 0);
        assert!(with_solve.rmse(&no_solve) > 0.01, "camera_solve did not affect 3D camera render");
    }

    #[test]
    fn vfx_node_graph_evaluates_part14_blur_glow_text_particles_and_scene3d() {
        use prism_project::{NodeGraph, TextLayerSpec, VfxEdge, VfxNode};

        let mut proj = Project::new_starter("Part14 Node Graph Test");
        let graph = NodeGraph {
            id: "g_p14".into(),
            name: "Part14 Full Graph".into(),
            width: 128,
            height: 72,
            nodes: vec![
                VfxNode {
                    id: "bg".into(),
                    name: "BG".into(),
                    pos: [0.0, 0.0],
                    bypass: false,
                    kind: VfxNodeKind::Background { color: [0.05, 0.08, 0.14, 1.0] },
                },
                VfxNode {
                    id: "cam".into(),
                    name: "Camera3D".into(),
                    pos: [0.0, 80.0],
                    bypass: false,
                    kind: VfxNodeKind::Camera3D { fov_deg: 45.0, pos: [0.0, 1.0, 4.0], target: [0.0, 0.0, 0.0] },
                },
                VfxNode {
                    id: "lgt".into(),
                    name: "Light3D".into(),
                    pos: [0.0, 150.0],
                    bypass: false,
                    kind: VfxNodeKind::Light3D { color: [1.0, 0.95, 0.9], intensity: 2.5, pos: [2.5, 3.0, 3.0] },
                },
                VfxNode {
                    id: "s3d".into(),
                    name: "Scene3D".into(),
                    pos: [160.0, 0.0],
                    bypass: false,
                    kind: VfxNodeKind::Scene3D {
                        primitive: Primitive3D::Sphere,
                        base_color: [0.2, 0.7, 0.95],
                        roughness: 0.3,
                        metallic: 0.4,
                        rotation_deg: [15.0, 30.0, 0.0],
                    },
                },
                VfxNode {
                    id: "glw".into(),
                    name: "Glow".into(),
                    pos: [320.0, 0.0],
                    bypass: false,
                    kind: VfxNodeKind::Glow { threshold: 0.2, intensity: 1.2, radius_px: 12.0, tint: [0.4, 0.85, 1.0] },
                },
                VfxNode {
                    id: "txt".into(),
                    name: "Title".into(),
                    pos: [480.0, 0.0],
                    bypass: false,
                    kind: VfxNodeKind::Text(TextLayerSpec { text: "PRISM".into(), ..Default::default() }),
                },
                VfxNode {
                    id: "out".into(),
                    name: "MediaOut".into(),
                    pos: [640.0, 0.0],
                    bypass: false,
                    kind: VfxNodeKind::MediaOut,
                },
            ],
            edges: vec![
                VfxEdge { from_node: "bg".into(), from_port: "out".into(), to_node: "s3d".into(), to_port: "input".into() },
                VfxEdge { from_node: "s3d".into(), from_port: "out".into(), to_node: "glw".into(), to_port: "input".into() },
                VfxEdge { from_node: "glw".into(), from_port: "out".into(), to_node: "txt".into(), to_port: "input".into() },
                VfxEdge { from_node: "txt".into(), from_port: "out".into(), to_node: "out".into(), to_port: "input".into() },
            ],
        };
        proj.node_graphs.push(graph);
        let buf = evaluate_node_graph(
            &proj,
            "g_p14",
            Tick::from_seconds(0.5),
            &crate::NullFrameSource,
            &RenderOptions { quality_scale: 1.0, ..Default::default() },
        );
        assert_eq!(buf.width, 128);
        assert_eq!(buf.height, 72);
        let energy: f32 = buf.data.iter().map(|p| p[0] + p[1] + p[2]).sum();
        assert!(energy > 100.0, "Part 14 node graph should render non-empty 3D+Glow+Text image");
    }
}
