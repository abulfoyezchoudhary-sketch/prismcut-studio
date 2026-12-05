//! Full Primary & Secondary Color Grading Evaluator:
//! - Exposure EV, White Balance (Temp/Tint), Primary Wheels (Lift/Gamma/Gain/Offset) with GPU fallback
//! - Contrast/Pivot, Hue Shift & Saturation
//! - Luma + Per-Channel RGB Spline Curves (`luma_curve`, `red_curve`, `green_curve`, `blue_curve`)
//! - 3D `.cube` LUT file parser + cached lookup (`lut_path`, `lut_intensity`)
//! - Secondary HSL Qualifier (`qualifier_*`) & Elliptical Power Window (`power_window_*`)

use prism_color::{linear_to_srgb, srgb_to_linear, CubeLut, PixelBuffer};
use prism_effects::color_fx::{hsl_to_rgb, rgb_to_hsl, white_balance};
use prism_gpu::{apply_primary_wheels_with_fallback, GpuContext};
use prism_project::{ColorGrade, CurvePoint};
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

static LUT_CACHE: OnceLock<Mutex<HashMap<PathBuf, Arc<CubeLut>>>> = OnceLock::new();

fn load_cached_lut(path: &PathBuf) -> Option<Arc<CubeLut>> {
    let mutex = LUT_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = mutex.lock() {
        if let Some(lut) = guard.get(path) {
            return Some(Arc::clone(lut));
        }
    }
    let text = std::fs::read_to_string(path).ok()?;
    let lut = Arc::new(CubeLut::parse(&text).ok()?);
    if let Ok(mut guard) = mutex.lock() {
        guard.insert(path.clone(), Arc::clone(&lut));
    }
    Some(lut)
}

/// Evaluates a sorted monotone piecewise linear / smoothstep spline curve over `[0, 1]`.
pub fn evaluate_curve(points: &[CurvePoint], x: f32) -> f32 {
    if points.is_empty() {
        return x;
    }
    let mut pts = points.to_vec();
    pts.sort_by(|a, b| a.x.total_cmp(&b.x));
    let xv = x.clamp(0.0, 1.0);
    if xv <= pts[0].x {
        return pts[0].y;
    }
    if xv >= pts[pts.len() - 1].x {
        return pts[pts.len() - 1].y;
    }
    for i in 0..(pts.len() - 1) {
        let a = &pts[i];
        let b = &pts[i + 1];
        if xv >= a.x && xv <= b.x {
            let span = (b.x - a.x).max(1e-5);
            let t = ((xv - a.x) / span).clamp(0.0, 1.0);
            // Smooth Catmull-Rom tangent blend with clamped overshoot
            let y_prev = if i > 0 { pts[i - 1].y } else { a.y };
            let y_next = if i + 2 < pts.len() { pts[i + 2].y } else { b.y };
            let m0 = 0.5 * (b.y - y_prev);
            let m1 = 0.5 * (y_next - a.y);
            let t2 = t * t;
            let t3 = t2 * t;
            let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
            let h10 = t3 - 2.0 * t2 + t;
            let h01 = -2.0 * t3 + 3.0 * t2;
            let h11 = t3 - t2;
            let y = h00 * a.y + h10 * m0 + h01 * b.y + h11 * m1;
            return y.clamp(0.0, 2.0);
        }
    }
    xv
}

fn is_identity_curve(pts: &[CurvePoint]) -> bool {
    pts.is_empty()
        || (pts.len() == 2
            && (pts[0].x - 0.0).abs() < 1e-4
            && (pts[0].y - 0.0).abs() < 1e-4
            && (pts[1].x - 1.0).abs() < 1e-4
            && (pts[1].y - 1.0).abs() < 1e-4)
}

fn is_flat_mid_curve(pts: &[CurvePoint]) -> bool {
    pts.is_empty() || pts.iter().all(|p| (p.y - 0.5).abs() < 1e-4)
}

fn grade_pixel_is_identity(grade: &ColorGrade) -> bool {
    !grade.enabled
        || (grade.exposure_ev.abs() < 1e-4
            && (grade.contrast - 1.0).abs() < 1e-4
            && grade.temperature.abs() < 1e-4
            && grade.tint.abs() < 1e-4
            && (grade.saturation - 1.0).abs() < 1e-4
            && grade.hue_shift.abs() < 1e-4
            && grade.lut_path.is_none()
            && grade.wheels.lift == [0.0; 4]
            && grade.wheels.gamma == [0.0; 4]
            && grade.wheels.gain == [1.0; 4]
            && grade.wheels.offset == [0.0; 4]
            && is_identity_curve(&grade.luma_curve)
            && is_identity_curve(&grade.red_curve)
            && is_identity_curve(&grade.green_curve)
            && is_identity_curve(&grade.blue_curve)
            && is_flat_mid_curve(&grade.hue_vs_hue_curve)
            && is_flat_mid_curve(&grade.hue_vs_sat_curve)
            && is_flat_mid_curve(&grade.hue_vs_lum_curve)
            && is_flat_mid_curve(&grade.lum_vs_sat_curve)
            && is_flat_mid_curve(&grade.sat_vs_sat_curve))
}

fn soft_band_mask(val: f32, range: [f32; 2], softness: f32) -> f32 {
    let lo = range[0].min(range[1]);
    let hi = range[0].max(range[1]);
    let soft = softness.max(0.01);
    if val >= lo && val <= hi {
        1.0
    } else if val < lo {
        ((val - (lo - soft)) / soft).clamp(0.0, 1.0)
    } else {
        (((hi + soft) - val) / soft).clamp(0.0, 1.0)
    }
}

fn hue_band_mask(hue: f32, range_deg: [f32; 2], softness: f32) -> f32 {
    let h_deg = hue.rem_euclid(1.0) * 360.0;
    let lo = range_deg[0].rem_euclid(360.0);
    let hi = range_deg[1].rem_euclid(360.0);
    let soft_deg = (softness.max(0.01) * 90.0).max(2.0);
    let in_band = if lo <= hi {
        h_deg >= lo && h_deg <= hi
    } else {
        h_deg >= lo || h_deg <= hi
    };
    if in_band {
        1.0
    } else {
        let d_lo = ((h_deg - lo + 180.0).rem_euclid(360.0) - 180.0).abs();
        let d_hi = ((h_deg - hi + 180.0).rem_euclid(360.0) - 180.0).abs();
        let dist = d_lo.min(d_hi);
        (1.0 - dist / soft_deg).clamp(0.0, 1.0)
    }
}

/// Evaluates the full `ColorGrade` pipeline on a linear premultiplied `PixelBuffer`.
pub fn apply_color_grade(
    src: &PixelBuffer,
    grade: &ColorGrade,
    gpu: Option<&GpuContext>,
) -> PixelBuffer {
    if !grade.enabled || src.width == 0 || src.height == 0 || grade_pixel_is_identity(grade) {
        return src.clone();
    }

    let mut work = src.clone();

    // 1. White balance + Exposure EV
    if grade.temperature.abs() > 1e-4 || grade.tint.abs() > 1e-4 {
        work = white_balance(&work, grade.temperature, grade.tint);
    }
    if grade.exposure_ev.abs() > 1e-4 {
        let ev_mult = 2.0f32.powf(grade.exposure_ev.clamp(-6.0, 6.0));
        work.data.par_iter_mut().for_each(|p| {
            p[0] *= ev_mult;
            p[1] *= ev_mult;
            p[2] *= ev_mult;
        });
    }

    // 2. Primary Wheels (Lift/Gamma/Gain/Offset + Contrast/Pivot + Saturation) via GPU w/ CPU fallback
    let w = &grade.wheels;
    let lift = [w.lift[0] + w.lift[3], w.lift[1] + w.lift[3], w.lift[2] + w.lift[3]];
    let gamma = [
        (1.0 + w.gamma[0] + w.gamma[3]).clamp(0.1, 4.0),
        (1.0 + w.gamma[1] + w.gamma[3]).clamp(0.1, 4.0),
        (1.0 + w.gamma[2] + w.gamma[3]).clamp(0.1, 4.0),
    ];
    let gain = [w.gain[0] * w.gain[3], w.gain[1] * w.gain[3], w.gain[2] * w.gain[3]];
    let offset = [w.offset[0] + w.offset[3], w.offset[1] + w.offset[3], w.offset[2] + w.offset[3]];

    work = apply_primary_wheels_with_fallback(
        gpu,
        &work,
        lift,
        gamma,
        gain,
        offset,
        grade.contrast,
        grade.pivot,
        grade.saturation,
    );

    // 3. Hue shift
    if grade.hue_shift.abs() > 1e-3 {
        let d_hue = grade.hue_shift / 360.0;
        work.data.par_iter_mut().for_each(|p| {
            let a = p[3].clamp(0.0, 1.0);
            if a <= 1e-6 {
                return;
            }
            let inv = 1.0 / a;
            let srgb = [
                linear_to_srgb((p[0] * inv).clamp(0.0, 1.0)),
                linear_to_srgb((p[1] * inv).clamp(0.0, 1.0)),
                linear_to_srgb((p[2] * inv).clamp(0.0, 1.0)),
            ];
            let mut hsl = rgb_to_hsl(srgb);
            hsl[0] = (hsl[0] + d_hue).rem_euclid(1.0);
            let adj = hsl_to_rgb(hsl);
            p[0] = srgb_to_linear(adj[0]) * a;
            p[1] = srgb_to_linear(adj[1]) * a;
            p[2] = srgb_to_linear(adj[2]) * a;
        });
    }

    // 4. Luma + Per-channel RGB Curves (evaluated in perceptually linear sRGB domain then converted back)
    let has_luma_c = !is_identity_curve(&grade.luma_curve);
    let has_r_c = !is_identity_curve(&grade.red_curve);
    let has_g_c = !is_identity_curve(&grade.green_curve);
    let has_b_c = !is_identity_curve(&grade.blue_curve);
    if has_luma_c || has_r_c || has_g_c || has_b_c {
        let build_lut = |pts: &[CurvePoint], is_id: bool| -> Vec<f32> {
            if is_id {
                Vec::new()
            } else {
                (0..=256).map(|i| evaluate_curve(pts, i as f32 / 256.0)).collect()
            }
        };
        let lut_y = build_lut(&grade.luma_curve, !has_luma_c);
        let lut_r = build_lut(&grade.red_curve, !has_r_c);
        let lut_g = build_lut(&grade.green_curve, !has_g_c);
        let lut_b = build_lut(&grade.blue_curve, !has_b_c);

        let sample_lut = |lut: &[f32], x: f32| -> f32 {
            let t = x.clamp(0.0, 1.0) * 256.0;
            let i0 = (t.floor() as usize).min(255);
            let f = t - i0 as f32;
            lut[i0] + (lut[i0 + 1] - lut[i0]) * f
        };

        work.data.par_iter_mut().for_each(|p| {
            let a = p[3].clamp(0.0, 1.0);
            if a <= 1e-6 {
                return;
            }
            let inv = 1.0 / a;
            let mut sr = linear_to_srgb((p[0] * inv).clamp(0.0, 1.0));
            let mut sg = linear_to_srgb((p[1] * inv).clamp(0.0, 1.0));
            let mut sb = linear_to_srgb((p[2] * inv).clamp(0.0, 1.0));
            if has_luma_c {
                let l = (0.2126 * sr + 0.7152 * sg + 0.0722 * sb).clamp(0.0, 1.0);
                let l2 = sample_lut(&lut_y, l);
                let ratio = if l > 1e-4 { l2 / l } else { 1.0 };
                sr = (sr * ratio).clamp(0.0, 1.0);
                sg = (sg * ratio).clamp(0.0, 1.0);
                sb = (sb * ratio).clamp(0.0, 1.0);
            }
            if has_r_c { sr = sample_lut(&lut_r, sr).clamp(0.0, 1.0); }
            if has_g_c { sg = sample_lut(&lut_g, sg).clamp(0.0, 1.0); }
            if has_b_c { sb = sample_lut(&lut_b, sb).clamp(0.0, 1.0); }
            p[0] = srgb_to_linear(sr) * a;
            p[1] = srgb_to_linear(sg) * a;
            p[2] = srgb_to_linear(sb) * a;
        });
    }

    // 4b. Secondary Resolve-style HSL Curves (Hue vs Hue/Sat/Lum, Lum vs Sat, Sat vs Sat)
    let has_hvh = !is_flat_mid_curve(&grade.hue_vs_hue_curve);
    let has_hvs = !is_flat_mid_curve(&grade.hue_vs_sat_curve);
    let has_hvl = !is_flat_mid_curve(&grade.hue_vs_lum_curve);
    let has_lvs = !is_flat_mid_curve(&grade.lum_vs_sat_curve);
    let has_svs = !is_flat_mid_curve(&grade.sat_vs_sat_curve);
    if has_hvh || has_hvs || has_hvl || has_lvs || has_svs {
        let build_mid_lut = |pts: &[CurvePoint], active: bool| -> Vec<f32> {
            if !active {
                Vec::new()
            } else {
                (0..=256)
                    .map(|i| evaluate_curve(pts, i as f32 / 256.0).clamp(0.0, 1.0))
                    .collect()
            }
        };
        let lut_hvh = build_mid_lut(&grade.hue_vs_hue_curve, has_hvh);
        let lut_hvs = build_mid_lut(&grade.hue_vs_sat_curve, has_hvs);
        let lut_hvl = build_mid_lut(&grade.hue_vs_lum_curve, has_hvl);
        let lut_lvs = build_mid_lut(&grade.lum_vs_sat_curve, has_lvs);
        let lut_svs = build_mid_lut(&grade.sat_vs_sat_curve, has_svs);

        let sample_mid = |lut: &[f32], x: f32| -> f32 {
            let t = x.clamp(0.0, 1.0) * 256.0;
            let i0 = (t.floor() as usize).min(255);
            let f = t - i0 as f32;
            lut[i0] + (lut[i0 + 1] - lut[i0]) * f
        };

        work.data.par_iter_mut().for_each(|p| {
            let a = p[3].clamp(0.0, 1.0);
            if a <= 1e-6 {
                return;
            }
            let inv = 1.0 / a;
            let srgb = [
                linear_to_srgb((p[0] * inv).clamp(0.0, 1.0)),
                linear_to_srgb((p[1] * inv).clamp(0.0, 1.0)),
                linear_to_srgb((p[2] * inv).clamp(0.0, 1.0)),
            ];
            let mut hsl = rgb_to_hsl(srgb);
            let orig_h = hsl[0].rem_euclid(1.0);
            let orig_s = hsl[1].clamp(0.0, 1.0);
            let orig_l = hsl[2].clamp(0.0, 1.0);

            if has_hvh {
                // 0.0 -> -90 deg (-0.25), 0.5 -> 0, 1.0 -> +90 deg (+0.25)
                let delta_h = (sample_mid(&lut_hvh, orig_h) - 0.5) * 0.5;
                hsl[0] = (hsl[0] + delta_h).rem_euclid(1.0);
            }
            if has_hvs {
                // 0.0 -> 0x sat, 0.5 -> 1x sat, 1.0 -> 2x sat
                let mult = sample_mid(&lut_hvs, orig_h) * 2.0;
                hsl[1] = (hsl[1] * mult).clamp(0.0, 1.0);
            }
            if has_hvl {
                // 0.0 -> -0.45 luma, 0.5 -> 0, 1.0 -> +0.45 luma
                let delta_l = (sample_mid(&lut_hvl, orig_h) - 0.5) * 0.9;
                hsl[2] = (hsl[2] + delta_l).clamp(0.0, 1.0);
            }
            if has_lvs {
                let mult = sample_mid(&lut_lvs, orig_l) * 2.0;
                hsl[1] = (hsl[1] * mult).clamp(0.0, 1.0);
            }
            if has_svs {
                let mult = sample_mid(&lut_svs, orig_s) * 2.0;
                hsl[1] = (hsl[1] * mult).clamp(0.0, 1.0);
            }

            let adj = hsl_to_rgb(hsl);
            p[0] = srgb_to_linear(adj[0]) * a;
            p[1] = srgb_to_linear(adj[1]) * a;
            p[2] = srgb_to_linear(adj[2]) * a;
        });
    }

    // 5. 3D LUT file (`lut_path`)
    if let Some(path) = &grade.lut_path {
        if grade.lut_intensity > 1e-4 {
            if let Some(lut) = load_cached_lut(path) {
                let mix = grade.lut_intensity.clamp(0.0, 1.0);
                work.data.par_iter_mut().for_each(|p| {
                    let a = p[3].clamp(0.0, 1.0);
                    if a <= 1e-6 {
                        return;
                    }
                    let inv = 1.0 / a;
                    let srgb = [
                        linear_to_srgb((p[0] * inv).clamp(0.0, 1.0)),
                        linear_to_srgb((p[1] * inv).clamp(0.0, 1.0)),
                        linear_to_srgb((p[2] * inv).clamp(0.0, 1.0)),
                    ];
                    let mapped = lut.sample(srgb);
                    let lr = srgb_to_linear(mapped[0]) * a;
                    let lg = srgb_to_linear(mapped[1]) * a;
                    let lb = srgb_to_linear(mapped[2]) * a;
                    p[0] = p[0] * (1.0 - mix) + lr * mix;
                    p[1] = p[1] * (1.0 - mix) + lg * mix;
                    p[2] = p[2] * (1.0 - mix) + lb * mix;
                });
            }
        }
    }

    // 6. Secondary HSL Qualifier & Elliptical Power Window matte
    if grade.qualifier_enabled || grade.power_window_enabled {
        let w = src.width.max(1) as usize;
        let wf = src.width.max(1) as f32;
        let hf = src.height.max(1) as f32;
        work.data
            .par_chunks_exact_mut(w)
            .enumerate()
            .for_each(|(y, row)| {
                let ny = y as f32 / hf;
                for x in 0..w {
                    let orig = src.data[y * w + x];
                    let mut matte = 1.0f32;
                    if grade.power_window_enabled {
                        let rx = grade.power_window_radius[0].max(0.01);
                        let ry = grade.power_window_radius[1].max(0.01);
                        let dx = (x as f32 / wf - grade.power_window_center[0]) / rx;
                        let dy = (ny - grade.power_window_center[1]) / ry;
                        let d = (dx * dx + dy * dy).sqrt();
                        let soft = grade.power_window_softness.max(0.01);
                        let mut pm = (1.0 - ((d - 1.0) / soft)).clamp(0.0, 1.0);
                        if grade.power_window_invert {
                            pm = 1.0 - pm;
                        }
                        matte *= pm;
                    }
                    if grade.qualifier_enabled {
                        let a = orig[3].clamp(1e-4, 1.0);
                        let srgb = [
                            linear_to_srgb((orig[0] / a).clamp(0.0, 1.0)),
                            linear_to_srgb((orig[1] / a).clamp(0.0, 1.0)),
                            linear_to_srgb((orig[2] / a).clamp(0.0, 1.0)),
                        ];
                        let hsl = rgb_to_hsl(srgb);
                        let qh = hue_band_mask(hsl[0], grade.qualifier_hue, grade.qualifier_softness);
                        let qs = soft_band_mask(hsl[1], grade.qualifier_sat, grade.qualifier_softness);
                        let ql = soft_band_mask(hsl[2], grade.qualifier_luma, grade.qualifier_softness);
                        matte *= qh * qs * ql;
                    }
                    let g = row[x];
                    row[x] = [
                        orig[0] + (g[0] - orig[0]) * matte,
                        orig[1] + (g[1] - orig[1]) * matte,
                        orig[2] + (g[2] - orig[2]) * matte,
                        g[3],
                    ];
                }
            });
    }

    work
}

/// Evaluates a Resolve-style `ColorNodeGraph` (Serial, ParallelMixer, LayerMixer, OutsideNode, Lut3D)
/// over linear premultiplied `src`.
pub fn apply_color_node_graph(
    src: &PixelBuffer,
    graph: &prism_project::v2::ColorNodeGraph,
    gpu: Option<&GpuContext>,
) -> PixelBuffer {
    use prism_project::v2::ColorNodeKind;
    use std::collections::{BTreeMap, HashMap, VecDeque};

    if graph.nodes.is_empty() || src.width == 0 || src.height == 0 {
        return src.clone();
    }

    // Fallback: if no explicit connections exist, evaluate enabled nodes serially in list order.
    if graph.connections.is_empty() {
        let mut work = src.clone();
        for node in &graph.nodes {
            if !node.enabled {
                continue;
            }
            match node.kind {
                ColorNodeKind::OutsideNode => {
                    let graded = apply_color_grade(&work, &node.grade, gpu);
                    work.data
                        .par_iter_mut()
                        .zip(graded.data.par_iter())
                        .for_each(|(dst, &g)| {
                            let orig = *dst;
                            let k = node.key_gain.clamp(0.0, 2.0);
                            let w = if node.key_invert { 1.0 - k.clamp(0.0, 1.0) } else { k.clamp(0.0, 1.0) };
                            *dst = [
                                orig[0] + (g[0] - orig[0]) * w,
                                orig[1] + (g[1] - orig[1]) * w,
                                orig[2] + (g[2] - orig[2]) * w,
                                orig[3],
                            ];
                        });
                }
                _ => {
                    work = apply_color_grade(&work, &node.grade, gpu);
                }
            }
        }
        return work;
    }

    // Topological DAG evaluation
    let mut node_map: HashMap<&str, &prism_project::v2::ColorGradeNode> = HashMap::new();
    let mut indeg: BTreeMap<String, usize> = BTreeMap::new();
    let mut adj: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for n in &graph.nodes {
        node_map.insert(n.id.as_str(), n);
        indeg.insert(n.id.clone(), 0);
        adj.insert(n.id.clone(), Vec::new());
    }
    for c in &graph.connections {
        if node_map.contains_key(c.from_node.as_str()) && node_map.contains_key(c.to_node.as_str()) {
            *indeg.entry(c.to_node.clone()).or_insert(0) += 1;
            adj.entry(c.from_node.clone()).or_default().push(c.to_node.clone());
        }
    }

    let mut q: VecDeque<String> = indeg
        .iter()
        .filter_map(|(id, &d)| if d == 0 { Some(id.clone()) } else { None })
        .collect();
    let mut order = Vec::with_capacity(graph.nodes.len());
    while let Some(u) = q.pop_front() {
        order.push(u.clone());
        if let Some(nbrs) = adj.get(&u) {
            for v in nbrs {
                if let Some(d) = indeg.get_mut(v) {
                    *d = d.saturating_sub(1);
                    if *d == 0 {
                        q.push_back(v.clone());
                    }
                }
            }
        }
    }
    for n in &graph.nodes {
        if !order.contains(&n.id) {
            order.push(n.id.clone());
        }
    }

    let mut outputs: HashMap<String, PixelBuffer> = HashMap::new();
    let mut last_out: Option<PixelBuffer> = None;

    for nid in order {
        let Some(&node) = node_map.get(nid.as_str()) else {
            continue;
        };
        let incoming: Vec<(&str, PixelBuffer)> = graph
            .connections
            .iter()
            .filter(|c| c.to_node == nid)
            .filter_map(|c| outputs.get(&c.from_node).map(|buf| (c.to_port.as_str(), buf.clone())))
            .collect();

        let base_in = incoming
            .iter()
            .find(|(p, _)| *p == "src" || *p == "input")
            .or_else(|| incoming.first())
            .map(|(_, b)| b.clone())
            .unwrap_or_else(|| src.clone());

        let out = if !node.enabled {
            base_in
        } else {
            match node.kind {
                ColorNodeKind::ParallelMixer if incoming.len() > 1 => {
                    let count = incoming.len() as f32;
                    let mut mixed = PixelBuffer::new(base_in.width, base_in.height);
                    for (_, branch) in &incoming {
                        for (d, &s) in mixed.data.iter_mut().zip(branch.data.iter()) {
                            d[0] += s[0] / count;
                            d[1] += s[1] / count;
                            d[2] += s[2] / count;
                            d[3] += s[3] / count;
                        }
                    }
                    apply_color_grade(&mixed, &node.grade, gpu)
                }
                ColorNodeKind::LayerMixer if incoming.len() > 1 => {
                    let mut layered = incoming[0].1.clone();
                    for (_, over) in &incoming[1..] {
                        layered = prism_gpu::blend_layers_with_fallback(
                            gpu,
                            &layered,
                            over,
                            node.key_gain.clamp(0.0, 1.0),
                            prism_color::BlendMode::Normal,
                        );
                    }
                    apply_color_grade(&layered, &node.grade, gpu)
                }
                ColorNodeKind::OutsideNode => {
                    let graded = apply_color_grade(&base_in, &node.grade, gpu);
                    let key_buf = incoming
                        .iter()
                        .find(|(p, _)| *p == "key")
                        .map(|(_, b)| b);
                    let mut out = base_in.clone();
                    out.data.par_iter_mut().enumerate().for_each(|(i, dst)| {
                        let orig = base_in.data[i];
                        let g = graded.data[i];
                        let mut k = key_buf
                            .map(|kb| kb.data[i][3])
                            .unwrap_or(1.0)
                            * node.key_gain;
                        k = k.clamp(0.0, 1.0);
                        if node.key_invert {
                            k = 1.0 - k;
                        }
                        *dst = [
                            orig[0] + (g[0] - orig[0]) * k,
                            orig[1] + (g[1] - orig[1]) * k,
                            orig[2] + (g[2] - orig[2]) * k,
                            g[3],
                        ];
                    });
                    out
                }
                ColorNodeKind::Serial | ColorNodeKind::Lut3D | _ => {
                    apply_color_grade(&base_in, &node.grade, gpu)
                }
            }
        };

        last_out = Some(out.clone());
        outputs.insert(nid, out);
    }

    last_out.unwrap_or_else(|| src.clone())
}

#[cfg(test)]
mod secondary_curve_tests {
    use super::*;

    #[test]
    fn hue_vs_sat_targets_red_without_shifting_blue() {
        let mut buf = PixelBuffer::new(2, 1);
        // Pixel 0: moderately saturated red; Pixel 1: moderately saturated blue
        buf.data[0] = [srgb_to_linear(0.75), srgb_to_linear(0.35), srgb_to_linear(0.35), 1.0];
        buf.data[1] = [srgb_to_linear(0.35), srgb_to_linear(0.35), srgb_to_linear(0.75), 1.0];

        let mut grade = ColorGrade::default();
        // Boost saturation around hue=0.0 (Red) while keeping hue=0.66 (Blue) neutral at 0.5
        grade.hue_vs_sat_curve = vec![
            CurvePoint { x: 0.0, y: 0.95 },
            CurvePoint { x: 0.25, y: 0.5 },
            CurvePoint { x: 0.66, y: 0.5 },
            CurvePoint { x: 1.0, y: 0.5 },
        ];
        let out = apply_color_grade(&buf, &grade, None);
        let red_diff = (out.data[0][0] - buf.data[0][0]).abs() + (out.data[0][1] - buf.data[0][1]).abs();
        let blue_diff = (out.data[1][0] - buf.data[1][0]).abs() + (out.data[1][2] - buf.data[1][2]).abs();
        assert!(red_diff > 0.05, "red pixel should gain saturation, got diff={red_diff}");
        assert!(blue_diff < 0.01, "blue pixel should stay neutral, got diff={blue_diff}");
    }
}

