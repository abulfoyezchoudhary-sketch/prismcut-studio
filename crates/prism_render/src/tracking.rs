//! Conventional Computer Vision Motion Trackers & Stabilizers (zero generative AI):
//! - Reference-anchored 3-level Pyramidal Lucas-Kanade + NCC Sub-pixel Point Tracker
//! - 4-Point ESM / Projective Planar Homography Tracker (`PlanarPointQuad`)
//! - 2-Point Scale/Rotation Solver
//! - Similarity (Translation/Rotation/Scale + Auto-Zoom) Video Stabilizer
//! - Puppet Pin Mesh Deformer (Shepard IDW)

use prism_color::PixelBuffer;
use prism_effects::pro_fx::solve_homography_uv;
use prism_math::Vec2;
use prism_project::v2::{CameraSolveData, SolvedCameraFrame, SolvedFeaturePoint};
use prism_project::{PlanarPointQuad, PuppetPin, StabilizeMode};
use rayon::prelude::*;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy)]
pub struct TrackMatchResult {
    pub pos_px: Vec2,
    pub confidence: f32,
    pub lost: bool,
}

#[inline]
fn luma_at(buf: &PixelBuffer, x: f32, y: f32) -> f32 {
    let p = buf.sample_bilinear(x, y, true);
    0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]
}

fn downsample_half(src: &PixelBuffer) -> PixelBuffer {
    let nw = (src.width / 2).max(4);
    let nh = (src.height / 2).max(4);
    let mut out = PixelBuffer::new(nw, nh);
    let w = nw as usize;
    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let sy = (y as i32) * 2;
        for x in 0..w {
            let sx = (x as i32) * 2;
            let p0 = src.get_clamped(sx, sy);
            let p1 = src.get_clamped(sx + 1, sy);
            let p2 = src.get_clamped(sx, sy + 1);
            let p3 = src.get_clamped(sx + 1, sy + 1);
            row[x] = [
                0.25 * (p0[0] + p1[0] + p2[0] + p3[0]),
                0.25 * (p0[1] + p1[1] + p2[1] + p3[1]),
                0.25 * (p0[2] + p1[2] + p2[2] + p3[2]),
                0.25 * (p0[3] + p1[3] + p2[3] + p3[3]),
            ];
        }
    });
    out
}

fn lucas_kanade_refine(
    tmpl: &PixelBuffer,
    cur: &PixelBuffer,
    tmpl_pos: Vec2,
    init_cur_pos: Vec2,
    patch_radius: i32,
) -> (Vec2, f32) {
    let pr = patch_radius.clamp(3, 12);
    let tx = tmpl_pos.x as f32;
    let ty = tmpl_pos.y as f32;

    // Precompute template patch values and spatial gradients (inverse compositional)
    let side = (pr * 2 + 1) as usize;
    let mut t_vals = Vec::with_capacity(side * side);
    let mut ix_vals = Vec::with_capacity(side * side);
    let mut iy_vals = Vec::with_capacity(side * side);
    let (mut sxx, mut syy, mut sxy) = (0.0f32, 0.0f32, 0.0f32);
    for dy in -pr..=pr {
        for dx in -pr..=pr {
            let sx = tx + dx as f32;
            let sy = ty + dy as f32;
            let tv = luma_at(tmpl, sx, sy);
            let ix = 0.5 * (luma_at(tmpl, sx + 1.0, sy) - luma_at(tmpl, sx - 1.0, sy));
            let iy = 0.5 * (luma_at(tmpl, sx, sy + 1.0) - luma_at(tmpl, sx, sy - 1.0));
            t_vals.push(tv);
            ix_vals.push(ix);
            iy_vals.push(iy);
            sxx += ix * ix;
            syy += iy * iy;
            sxy += ix * iy;
        }
    }
    let reg = 0.005;
    let det = (sxx + reg) * (syy + reg) - sxy * sxy;
    if det.abs() < 1e-7 {
        return (init_cur_pos, 0.0);
    }

    let mut cx = init_cur_pos.x as f32;
    let mut cy = init_cur_pos.y as f32;

    for _ in 0..8 {
        let (mut b0, mut b1) = (0.0f32, 0.0f32);
        let mut idx = 0usize;
        for dy in -pr..=pr {
            for dx in -pr..=pr {
                let cv = luma_at(cur, cx + dx as f32, cy + dy as f32);
                let err = t_vals[idx] - cv;
                b0 += ix_vals[idx] * err;
                b1 += iy_vals[idx] * err;
                idx += 1;
            }
        }
        let vx = (((syy + reg) * b0 - sxy * b1) / det).clamp(-4.0, 4.0);
        let vy = (((sxx + reg) * b1 - sxy * b0) / det).clamp(-4.0, 4.0);
        cx = (cx + vx).clamp(0.0, (cur.width.saturating_sub(1)) as f32);
        cy = (cy + vy).clamp(0.0, (cur.height.saturating_sub(1)) as f32);
        if vx * vx + vy * vy < 1e-4 {
            break;
        }
    }

    // Verify zero-mean NCC score against template
    let t_mean = t_vals.iter().sum::<f32>() / t_vals.len() as f32;
    let mut c_vals = Vec::with_capacity(t_vals.len());
    for dy in -pr..=pr {
        for dx in -pr..=pr {
            c_vals.push(luma_at(cur, cx + dx as f32, cy + dy as f32));
        }
    }
    let c_mean = c_vals.iter().sum::<f32>() / c_vals.len() as f32;
    let (mut num, mut tv, mut cv_var) = (0.0f32, 0.0f32, 0.0f32);
    for i in 0..t_vals.len() {
        let dt = t_vals[i] - t_mean;
        let dc = c_vals[i] - c_mean;
        num += dt * dc;
        tv += dt * dt;
        cv_var += dc * dc;
    }
    let score = if tv > 1e-6 && cv_var > 1e-6 {
        num / (tv.sqrt() * cv_var.sqrt())
    } else {
        0.0
    };
    (Vec2::new(cx as f64, cy as f64), score)
}

/// 3-Level Pyramidal Lucas-Kanade + NCC search fallback point tracker.
pub fn track_point_pyramidal(
    prev_frame: &PixelBuffer,
    cur_frame: &PixelBuffer,
    prev_pos_px: Vec2,
    patch_radius_px: i32,
    search_radius_px: i32,
) -> TrackMatchResult {
    if prev_frame.width < 16 || prev_frame.height < 16 || cur_frame.width < 16 || cur_frame.height < 16 {
        return track_point_frame(prev_frame, cur_frame, prev_pos_px, patch_radius_px, search_radius_px);
    }
    // 1. Coarse NCC search handles large motion jumps reliably
    let ncc_coarse = track_point_frame(prev_frame, cur_frame, prev_pos_px, patch_radius_px, search_radius_px);
    let p_l1_prev = downsample_half(prev_frame);
    let p_l1_cur = downsample_half(cur_frame);
    let p_l2_prev = downsample_half(&p_l1_prev);
    let p_l2_cur = downsample_half(&p_l1_cur);

    // Seed pyramid either from coarse NCC hit (if strong) or direct identity position
    let mut est = if ncc_coarse.confidence > 0.55 {
        ncc_coarse.pos_px
    } else {
        prev_pos_px
    };

    // Level 2 refine
    let (e2, _) = lucas_kanade_refine(
        &p_l2_prev,
        &p_l2_cur,
        Vec2::new(prev_pos_px.x * 0.25, prev_pos_px.y * 0.25),
        Vec2::new(est.x * 0.25, est.y * 0.25),
        (patch_radius_px / 2).max(3),
    );
    est = Vec2::new(e2.x * 2.0, e2.y * 2.0);
    // Level 1 refine
    let (e1, _) = lucas_kanade_refine(
        &p_l1_prev,
        &p_l1_cur,
        Vec2::new(prev_pos_px.x * 0.5, prev_pos_px.y * 0.5),
        est,
        (patch_radius_px - 2).max(4),
    );
    est = Vec2::new(e1.x * 2.0, e1.y * 2.0);
    // Level 0 fine LK refine
    let (e0, lk_score) = lucas_kanade_refine(prev_frame, cur_frame, prev_pos_px, est, patch_radius_px);

    if ncc_coarse.confidence > lk_score {
        ncc_coarse
    } else {
        TrackMatchResult {
            pos_px: e0,
            confidence: lk_score.clamp(0.0, 1.0),
            lost: lk_score < 0.35,
        }
    }
}

/// Evaluates Normalized Cross-Correlation (NCC) matching a patch centered at `prev_pos_px`
/// inside `prev_frame` against candidate offsets in `cur_frame` within `search_radius_px`.
pub fn track_point_frame(
    prev_frame: &PixelBuffer,
    cur_frame: &PixelBuffer,
    prev_pos_px: Vec2,
    patch_radius_px: i32,
    search_radius_px: i32,
) -> TrackMatchResult {
    if prev_frame.width == 0
        || prev_frame.height == 0
        || cur_frame.width == 0
        || cur_frame.height == 0
    {
        return TrackMatchResult {
            pos_px: prev_pos_px,
            confidence: 0.0,
            lost: true,
        };
    }

    let pr = patch_radius_px.clamp(3, 16);
    let sr = search_radius_px.clamp(4, 64);

    let side = (pr * 2 + 1) as usize;
    let mut tmpl = Vec::with_capacity(side * side);
    let mut t_sum = 0.0f32;
    for dy in -pr..=pr {
        for dx in -pr..=pr {
            let v = luma_at(
                prev_frame,
                prev_pos_px.x as f32 + dx as f32,
                prev_pos_px.y as f32 + dy as f32,
            );
            tmpl.push(v);
            t_sum += v;
        }
    }
    let t_mean = t_sum / tmpl.len() as f32;
    let mut t_var = 0.0f32;
    for v in &mut tmpl {
        *v -= t_mean;
        t_var += *v * *v;
    }
    if t_var < 1e-6 {
        return TrackMatchResult {
            pos_px: prev_pos_px,
            confidence: 0.0,
            lost: true,
        };
    }
    let t_norm = t_var.sqrt();

    let stride = if sr > 16 { 2 } else { 1 };
    let mut best_score = -1.0f32;
    let mut best_dx = 0i32;
    let mut best_dy = 0i32;

    let eval_offset = |ox: i32, oy: i32| -> f32 {
        let cx = prev_pos_px.x as f32 + ox as f32;
        let cy = prev_pos_px.y as f32 + oy as f32;
        let mut c_vals = Vec::with_capacity(tmpl.len());
        let mut c_sum = 0.0f32;
        for dy in -pr..=pr {
            for dx in -pr..=pr {
                let v = luma_at(cur_frame, cx + dx as f32, cy + dy as f32);
                c_vals.push(v);
                c_sum += v;
            }
        }
        let c_mean = c_sum / c_vals.len() as f32;
        let mut num = 0.0f32;
        let mut c_var = 0.0f32;
        for (idx, &v) in c_vals.iter().enumerate() {
            let dv = v - c_mean;
            num += tmpl[idx] * dv;
            c_var += dv * dv;
        }
        if c_var < 1e-6 {
            return -1.0;
        }
        num / (t_norm * c_var.sqrt())
    };

    for oy in (-sr..=sr).step_by(stride as usize) {
        for ox in (-sr..=sr).step_by(stride as usize) {
            let sc = eval_offset(ox, oy);
            if sc > best_score {
                best_score = sc;
                best_dx = ox;
                best_dy = oy;
            }
        }
    }

    let rx0 = best_dx;
    let ry0 = best_dy;
    let mut scores = [[0.0f32; 3]; 3];
    for oy in (ry0 - 1)..=(ry0 + 1) {
        for ox in (rx0 - 1)..=(rx0 + 1) {
            let sc = eval_offset(ox, oy);
            if sc > best_score {
                best_score = sc;
                best_dx = ox;
                best_dy = oy;
            }
        }
    }
    for j in 0..3 {
        for i in 0..3 {
            scores[j][i] = eval_offset(best_dx + i as i32 - 1, best_dy + j as i32 - 1);
        }
    }
    let denom_x = 2.0 * (scores[1][0] - 2.0 * scores[1][1] + scores[1][2]);
    let denom_y = 2.0 * (scores[0][1] - 2.0 * scores[1][1] + scores[2][1]);
    let sub_x = if denom_x.abs() > 1e-4 {
        ((scores[1][0] - scores[1][2]) / denom_x).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    let sub_y = if denom_y.abs() > 1e-4 {
        ((scores[0][1] - scores[2][1]) / denom_y).clamp(-0.5, 0.5)
    } else {
        0.0
    };

    let lost = best_score < 0.35;
    TrackMatchResult {
        pos_px: Vec2::new(
            (prev_pos_px.x + best_dx as f64 + sub_x as f64)
                .clamp(0.0, (cur_frame.width.saturating_sub(1)) as f64),
            (prev_pos_px.y + best_dy as f64 + sub_y as f64)
                .clamp(0.0, (cur_frame.height.saturating_sub(1)) as f64),
        ),
        confidence: best_score.clamp(0.0, 1.0),
        lost,
    }
}

/// Tracks a point forward/backward across a sequence with reference-patch drift anchoring.
pub fn track_sequence(
    frames: &[PixelBuffer],
    start_index: usize,
    start_pos_px: Vec2,
    patch_radius_px: i32,
    search_radius_px: i32,
) -> Vec<TrackMatchResult> {
    if frames.is_empty() {
        return Vec::new();
    }
    let start = start_index.min(frames.len() - 1);
    let mut results = vec![
        TrackMatchResult {
            pos_px: start_pos_px,
            confidence: 1.0,
            lost: false,
        };
        frames.len()
    ];

    let ref_frame = &frames[start];
    let anchor_refine = |prev_f: &PixelBuffer, cur_f: &PixelBuffer, prev_p: Vec2| -> TrackMatchResult {
        let step = track_point_pyramidal(prev_f, cur_f, prev_p, patch_radius_px, search_radius_px);
        if !step.lost {
            // Re-lock against original reference frame patch to eliminate cumulative drift
            let (anchored, sc) = lucas_kanade_refine(ref_frame, cur_f, start_pos_px, step.pos_px, patch_radius_px);
            if sc > step.confidence.max(0.55) {
                return TrackMatchResult {
                    pos_px: anchored,
                    confidence: sc.clamp(0.0, 1.0),
                    lost: false,
                };
            }
        }
        step
    };

    let mut cur_pos = start_pos_px;
    for i in (start + 1)..frames.len() {
        let res = anchor_refine(&frames[i - 1], &frames[i], cur_pos);
        results[i] = res;
        if !res.lost {
            cur_pos = res.pos_px;
        }
    }

    cur_pos = start_pos_px;
    for i in (0..start).rev() {
        let res = anchor_refine(&frames[i + 1], &frames[i], cur_pos);
        results[i] = res;
        if !res.lost {
            cur_pos = res.pos_px;
        }
    }
    results
}

/// Tracks a 4-corner planar region from `prev_frame` to `cur_frame` and solves the projective 3x3 homography.
pub fn track_planar_quad_frame(
    prev_frame: &PixelBuffer,
    cur_frame: &PixelBuffer,
    prev_quad: &PlanarPointQuad,
    ref_quad: [[f32; 2]; 4],
    search_radius_px: u32,
) -> PlanarPointQuad {
    let wf = prev_frame.width.max(1) as f64;
    let hf = prev_frame.height.max(1) as f64;
    let sr = search_radius_px.clamp(6, 48) as i32;

    let mut next_corners = prev_quad.corners;
    let mut conf_sum = 0.0f32;
    for (i, c) in prev_quad.corners.iter().enumerate() {
        let p = Vec2::new(c[0] as f64 * wf, c[1] as f64 * hf);
        let m = track_point_pyramidal(prev_frame, cur_frame, p, 8, sr);
        conf_sum += m.confidence;
        if !m.lost {
            next_corners[i] = [
                (m.pos_px.x / wf).clamp(0.0, 1.0) as f32,
                (m.pos_px.y / hf).clamp(0.0, 1.0) as f32,
            ];
        }
    }

    let ref_d = ref_quad.map(|p| [p[0] as f64, p[1] as f64]);
    let cur_d = next_corners.map(|p| [p[0] as f64, p[1] as f64]);
    let hom_f64 = solve_homography_uv(ref_d, cur_d)
        .unwrap_or([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
    let hom = hom_f64.map(|v| v as f32);

    // Measure mean reprojection residual
    let mut err_acc = 0.0f64;
    for i in 0..4 {
        let u = ref_d[i][0];
        let v = ref_d[i][1];
        let den = (hom_f64[6] * u + hom_f64[7] * v + hom_f64[8]).max(1e-6);
        let px = (hom_f64[0] * u + hom_f64[1] * v + hom_f64[2]) / den;
        let py = (hom_f64[3] * u + hom_f64[4] * v + hom_f64[5]) / den;
        err_acc += (px - cur_d[i][0]).hypot(py - cur_d[i][1]);
    }

    PlanarPointQuad {
        corners: next_corners,
        homography: hom,
        confidence: (conf_sum * 0.25).clamp(0.0, 1.0),
        mean_error: (err_acc * 0.25) as f32,
    }
}

/// Tracks a planar 4-corner quad forward and backward across sequential frames.
pub fn track_planar_quad_sequence(
    frames: &[PixelBuffer],
    start_index: usize,
    initial_quad: [[f32; 2]; 4],
    search_radius_px: u32,
) -> BTreeMap<i64, PlanarPointQuad> {
    let mut map = BTreeMap::new();
    if frames.is_empty() {
        return map;
    }
    let start = start_index.min(frames.len() - 1);
    let ref_sample = PlanarPointQuad {
        corners: initial_quad,
        homography: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        confidence: 1.0,
        mean_error: 0.0,
    };
    map.insert(start as i64, ref_sample.clone());

    let mut cur = ref_sample.clone();
    for i in (start + 1)..frames.len() {
        cur = track_planar_quad_frame(&frames[i - 1], &frames[i], &cur, initial_quad, search_radius_px);
        map.insert(i as i64, cur.clone());
    }
    let mut cur_b = ref_sample;
    for i in (0..start).rev() {
        cur_b = track_planar_quad_frame(&frames[i + 1], &frames[i], &cur_b, initial_quad, search_radius_px);
        map.insert(i as i64, cur_b.clone());
    }
    map
}

/// Computes (translation_px, uniform_scale, rotation_deg) from two tracked reference pairs.
pub fn solve_two_point_transform(p1_ref: Vec2, p2_ref: Vec2, p1_cur: Vec2, p2_cur: Vec2) -> (Vec2, f64, f64) {
    let ref_v = Vec2::new(p2_ref.x - p1_ref.x, p2_ref.y - p1_ref.y);
    let cur_v = Vec2::new(p2_cur.x - p1_cur.x, p2_cur.y - p1_cur.y);
    let ref_len = ref_v.length().max(1e-4);
    let cur_len = cur_v.length().max(1e-4);
    let scale = cur_len / ref_len;
    let a0 = ref_v.y.atan2(ref_v.x);
    let a1 = cur_v.y.atan2(cur_v.x);
    let rot_deg = (a1 - a0).to_degrees();
    let mid_ref = Vec2::new((p1_ref.x + p2_ref.x) * 0.5, (p1_ref.y + p2_ref.y) * 0.5);
    let mid_cur = Vec2::new((p1_cur.x + p2_cur.x) * 0.5, (p1_cur.y + p2_cur.y) * 0.5);
    (Vec2::new(mid_cur.x - mid_ref.x, mid_cur.y - mid_ref.y), scale, rot_deg)
}

/// Computes smooth per-frame stabilization deltas (camera counter-motion) from raw tracked samples.
pub fn compute_stabilization_offsets(positions: &[Vec2], smoothing_radius: usize) -> Vec<Vec2> {
    let n = positions.len();
    if n == 0 {
        return Vec::new();
    }
    let rad = smoothing_radius.max(1);
    (0..n)
        .map(|i| {
            let lo = i.saturating_sub(rad);
            let hi = (i + rad).min(n - 1);
            let count = (hi - lo + 1) as f64;
            let mut sx = 0.0;
            let mut sy = 0.0;
            for p in &positions[lo..=hi] {
                sx += p.x;
                sy += p.y;
            }
            let smoothed = Vec2::new(sx / count, sy / count);
            Vec2::new(smoothed.x - positions[i].x, smoothed.y - positions[i].y)
        })
        .collect()
}

/// Multi-anchor Translation/Rotation/Scale camera motion estimator & smooth stabilizer with auto-zoom.
/// Returns per-frame compensation `[dx_px, dy_px, angle_rad, zoom_scale]`.
pub fn solve_video_stabilization(
    frames: &[PixelBuffer],
    mode: StabilizeMode,
    smoothness: f32,
    auto_zoom: bool,
    max_zoom: f32,
) -> BTreeMap<i64, [f32; 4]> {
    let mut out = BTreeMap::new();
    if frames.is_empty() {
        return out;
    }
    if frames.len() == 1 {
        out.insert(0, [0.0, 0.0, 0.0, 1.0]);
        return out;
    }
    let w = frames[0].width as f64;
    let h = frames[0].height as f64;
    let anchors = [
        Vec2::new(w * 0.25, h * 0.30),
        Vec2::new(w * 0.75, h * 0.30),
        Vec2::new(w * 0.25, h * 0.70),
        Vec2::new(w * 0.75, h * 0.70),
    ];

    // Estimate cumulative camera trajectory [tx, ty, theta_rad, log_scale]
    let mut traj = vec![[0.0f64; 4]; frames.len()];
    for i in 1..frames.len() {
        let mut p0s = Vec::new();
        let mut p1s = Vec::new();
        for &anc in &anchors {
            let m = track_point_pyramidal(&frames[i - 1], &frames[i], anc, 7, 24);
            if !m.lost && m.confidence > 0.45 {
                p0s.push(anc);
                p1s.push(m.pos_px);
            }
        }
        let (dx, dy, dtheta, dls) = if p0s.len() >= 2 && mode != StabilizeMode::Translation {
            let (tr, sc, deg) = solve_two_point_transform(p0s[0], p0s[p0s.len() - 1], p1s[0], p1s[p1s.len() - 1]);
            let ls = if matches!(mode, StabilizeMode::TranslationRotationScale | StabilizeMode::Perspective) {
                sc.clamp(0.85, 1.15).ln()
            } else {
                0.0
            };
            (tr.x, tr.y, deg.to_radians(), ls)
        } else if !p0s.is_empty() {
            let mx = p1s.iter().zip(p0s.iter()).map(|(b, a)| b.x - a.x).sum::<f64>() / p0s.len() as f64;
            let my = p1s.iter().zip(p0s.iter()).map(|(b, a)| b.y - a.y).sum::<f64>() / p0s.len() as f64;
            (mx, my, 0.0, 0.0)
        } else {
            (0.0, 0.0, 0.0, 0.0)
        };
        traj[i] = [
            traj[i - 1][0] + dx,
            traj[i - 1][1] + dy,
            traj[i - 1][2] + dtheta,
            traj[i - 1][3] + dls,
        ];
    }

    let rad = ((smoothness.clamp(0.05, 1.0) * 12.0).round() as usize).max(1);
    let mut comp = Vec::with_capacity(frames.len());
    let mut required_zoom = 1.0f64;
    for i in 0..frames.len() {
        let lo = i.saturating_sub(rad);
        let hi = (i + rad).min(frames.len() - 1);
        let cnt = (hi - lo + 1) as f64;
        let mut sm = [0.0f64; 4];
        for k in lo..=hi {
            for c in 0..4 {
                sm[c] += traj[k][c];
            }
        }
        for c in 0..4 {
            sm[c] /= cnt;
        }
        let cdx = sm[0] - traj[i][0];
        let cdy = sm[1] - traj[i][1];
        let cth = sm[2] - traj[i][2];
        let csc = (sm[3] - traj[i][3]).exp().clamp(0.8, 1.25);
        // Solve border-safe auto zoom factor to cover shift + rotation
        let zx = 1.0 + (2.0 * cdx.abs() / w.max(1.0));
        let zy = 1.0 + (2.0 * cdy.abs() / h.max(1.0));
        let zrot = cth.cos().abs() + (w / h.max(1.0)).max(h / w.max(1.0)) * cth.sin().abs();
        required_zoom = required_zoom.max(zx.max(zy).max(zrot));
        comp.push([cdx, cdy, cth, csc]);
    }

    let zoom_mul = if auto_zoom {
        required_zoom.clamp(1.0, max_zoom.max(1.0) as f64)
    } else {
        1.0
    };
    for (i, c) in comp.into_iter().enumerate() {
        out.insert(
            i as i64,
            [c[0] as f32, c[1] as f32, c[2] as f32, (c[3] * zoom_mul) as f32],
        );
    }
    out
}

/// Applies solved stabilization warp `[dx_px, dy_px, angle_rad, zoom_scale]` onto `src`.
pub fn apply_stabilization_warp(src: &PixelBuffer, offset: [f32; 4]) -> PixelBuffer {
    if offset[0].abs() < 0.05
        && offset[1].abs() < 0.05
        && offset[2].abs() < 1e-4
        && (offset[3] - 1.0).abs() < 1e-4
    {
        return src.clone();
    }
    let w = src.width as usize;
    let cx = src.width as f32 * 0.5;
    let cy = src.height as f32 * 0.5;
    let inv_scale = 1.0 / offset[3].max(0.2);
    let (sa, ca) = (-offset[2]).sin_cos();
    let mut out = PixelBuffer::new(src.width, src.height);
    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let dy = y as f32 - cy - offset[1];
        for x in 0..w {
            let dx = x as f32 - cx - offset[0];
            let sx = (dx * ca - dy * sa) * inv_scale + cx;
            let sy = (dx * sa + dy * ca) * inv_scale + cy;
            row[x] = src.sample_bilinear(sx, sy, true);
        }
    });
    out
}

/// Warps `src` smoothly using Inverse Distance Weighting (IDW / Shepard) across `PuppetPin`s.
pub fn deform_puppet_pins(src: &PixelBuffer, pins: &[PuppetPin]) -> PixelBuffer {
    if pins.is_empty() || src.width == 0 || src.height == 0 {
        return src.clone();
    }
    let any_moved = pins
        .iter()
        .any(|p| (p.deformed_pos[0] - p.rest_pos[0]).hypot(p.deformed_pos[1] - p.rest_pos[1]) > 0.25);
    if !any_moved {
        return src.clone();
    }

    let w = src.width as usize;
    let falloff_scale = (src.width.max(src.height) as f32 * 0.25).max(32.0);
    let mut out = PixelBuffer::new(src.width, src.height);
    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let py = y as f32;
        for x in 0..w {
            let px = x as f32;
            let mut w_sum = 0.0f32;
            let mut dx_acc = 0.0f32;
            let mut dy_acc = 0.0f32;
            for pin in pins {
                let dpx = px - pin.deformed_pos[0] as f32;
                let dpy = py - pin.deformed_pos[1] as f32;
                let dist2 = dpx * dpx + dpy * dpy + 16.0;
                let stiff = pin.stiffness.clamp(0.1, 3.0);
                let wt = 1.0 / (dist2 / (falloff_scale * falloff_scale)).powf(stiff);
                let move_x = (pin.deformed_pos[0] - pin.rest_pos[0]) as f32;
                let move_y = (pin.deformed_pos[1] - pin.rest_pos[1]) as f32;
                dx_acc += move_x * wt;
                dy_acc += move_y * wt;
                w_sum += wt;
            }
            let sx = px - dx_acc / w_sum.max(1.0);
            let sy = py - dy_acc / w_sum.max(1.0);
            row[x] = src.sample_bilinear(sx, sy, false);
        }
    });
    out
}

/// Extracts top `max_corners` Harris corners with 7x7 non-maximum suppression and `min_dist_px` spacing.
fn extract_harris_corners(frame: &PixelBuffer, max_corners: usize, min_dist_px: f32) -> Vec<Vec2> {
    let w = frame.width as usize;
    let h = frame.height as usize;
    if w < 24 || h < 24 {
        return Vec::new();
    }
    let mut luma = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let p = frame.data[y * w + x];
            luma[y * w + x] = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
        }
    }

    let margin = 10usize;
    let mut ix = vec![0.0f32; w * h];
    let mut iy = vec![0.0f32; w * h];
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            ix[y * w + x] = 0.5 * (luma[y * w + x + 1] - luma[y * w + x - 1]);
            iy[y * w + x] = 0.5 * (luma[(y + 1) * w + x] - luma[(y - 1) * w + x]);
        }
    }

    let mut resp = vec![0.0f32; w * h];
    let mut max_r = 0.0f32;
    for y in margin..(h - margin) {
        for x in margin..(w - margin) {
            let (mut sxx, mut syy, mut sxy) = (0.0f32, 0.0f32, 0.0f32);
            for dy in -1isize..=1 {
                for dx in -1isize..=1 {
                    let idx = ((y as isize + dy) as usize) * w + ((x as isize + dx) as usize);
                    let gx = ix[idx];
                    let gy = iy[idx];
                    sxx += gx * gx;
                    syy += gy * gy;
                    sxy += gx * gy;
                }
            }
            let det = sxx * syy - sxy * sxy;
            let tr = sxx + syy;
            let r = det - 0.04 * tr * tr;
            if r > 0.0 {
                resp[y * w + x] = r;
                if r > max_r {
                    max_r = r;
                }
            }
        }
    }
    if max_r <= 1e-8 {
        return Vec::new();
    }
    let thresh = max_r * 0.01;
    let mut candidates: Vec<(f32, usize, usize)> = Vec::new();
    for y in margin..(h - margin) {
        for x in margin..(w - margin) {
            let v = resp[y * w + x];
            if v < thresh {
                continue;
            }
            let mut is_peak = true;
            'nms: for dy in -3isize..=3 {
                for dx in -3isize..=3 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let ny = (y as isize + dy) as usize;
                    let nx = (x as isize + dx) as usize;
                    if resp[ny * w + nx] > v {
                        is_peak = false;
                        break 'nms;
                    }
                }
            }
            if is_peak {
                candidates.push((v, x, y));
            }
        }
    }
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));

    let min_d2 = min_dist_px * min_dist_px;
    let mut picked: Vec<Vec2> = Vec::with_capacity(max_corners);
    for (_, x, y) in candidates {
        let fx = x as f32;
        let fy = y as f32;
        if picked
            .iter()
            .all(|p| ((p.x as f32 - fx).powi(2) + (p.y as f32 - fy).powi(2)) >= min_d2)
        {
            picked.push(Vec2::new(x as f64, y as f64));
            if picked.len() >= max_corners {
                break;
            }
        }
    }
    picked
}

fn mat3_mul_vec(m: &[f64; 9], v: [f64; 3]) -> [f64; 3] {
    [
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    ]
}

fn euler_xyz_to_mat3(rx: f64, ry: f64, rz: f64) -> [f64; 9] {
    let (sx, cx) = rx.sin_cos();
    let (sy, cy) = ry.sin_cos();
    let (sz, cz) = rz.sin_cos();
    // R = Rz * Ry * Rx (row-major)
    [
        cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx,
        sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx,
        -sy,     cy * sx,                cy * cx,
    ]
}

fn mat3_transpose(m: &[f64; 9]) -> [f64; 9] {
    [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]]
}

fn mat3_mul(a: &[f64; 9], b: &[f64; 9]) -> [f64; 9] {
    let mut out = [0.0f64; 9];
    for r in 0..3 {
        for c in 0..3 {
            out[r * 3 + c] = a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c];
        }
    }
    out
}

/// Sampson epipolar residual in pixel units for a candidate essential matrix E = [t]_x R.
fn sampson_error_px(p0_n: [f64; 2], p1_n: [f64; 2], t_vec: [f64; 3], r_mat: &[f64; 9], f_px: f64) -> f64 {
    let tx = [
        0.0, -t_vec[2], t_vec[1],
        t_vec[2], 0.0, -t_vec[0],
        -t_vec[1], t_vec[0], 0.0,
    ];
    let e = mat3_mul(&tx, r_mat);
    let x0 = [p0_n[0], p0_n[1], 1.0];
    let x1 = [p1_n[0], p1_n[1], 1.0];
    let ex0 = mat3_mul_vec(&e, x0);
    let et = mat3_transpose(&e);
    let etx1 = mat3_mul_vec(&et, x1);
    let alg = x1[0] * ex0[0] + x1[1] * ex0[1] + x1[2] * ex0[2];
    let denom = (ex0[0] * ex0[0] + ex0[1] * ex0[1] + etx1[0] * etx1[0] + etx1[1] * etx1[1]).sqrt();
    if denom < 1e-9 {
        return 0.0;
    }
    (alg.abs() / denom) * f_px
}

/// Classical CV multi-frame 3D Camera Solver:
/// 1. Extracts Harris corners + tracks across frames via Pyramidal LK (`track_point_pyramidal`)
/// 2. Runs deterministic RANSAC pairwise similarity/epipolar filtering (`sampson_error_px`)
/// 3. Estimates smooth 6-DoF camera poses `(position, rotation_deg, fov_deg)`
/// 4. Triangulates 3D feature points via midpoint ray intersection + computes real `avg_reproj_error_px`.
pub fn solve_3d_camera_track(frames: &[&PixelBuffer], focal_length_mm: f32) -> CameraSolveData {
    let fl_mm = focal_length_mm.clamp(8.0, 300.0);
    if frames.is_empty() || frames[0].width < 16 || frames[0].height < 16 {
        return CameraSolveData {
            focal_length_mm: fl_mm,
            ..Default::default()
        };
    }

    let w = frames[0].width as f64;
    let h = frames[0].height as f64;
    let cx = w * 0.5;
    let cy = h * 0.5;
    // 35mm full-frame equivalent sensor width = 36mm
    let fov_x_rad = 2.0 * (18.0 / fl_mm as f64).atan();
    let f_px = (w * 0.5) / (fov_x_rad * 0.5).tan().max(1e-4);
    let fov_y_deg = (2.0 * ((h * 0.5) / f_px).atan()).to_degrees() as f32;

    if frames.len() == 1 {
        return CameraSolveData {
            frames: vec![SolvedCameraFrame {
                frame_idx: 0,
                position: [0.0, 0.0, 0.0],
                rotation_deg: [0.0, 0.0, 0.0],
                fov_deg: fov_y_deg,
            }],
            points: Vec::new(),
            avg_reproj_error_px: 0.0,
            focal_length_mm: fl_mm,
        };
    }

    // Extract initial Harris corners and maintain multi-frame tracks (replenishing if count drops)
    let mut tracks: Vec<Vec<Option<[f64; 2]>>> = Vec::new();
    let init_corners = extract_harris_corners(frames[0], 48, 12.0);
    for c in init_corners {
        let mut t = vec![None; frames.len()];
        t[0] = Some([c.x, c.y]);
        tracks.push(t);
    }

    let mut poses = vec![([0.0f64; 3], [0.0f64; 3]); frames.len()]; // (pos, rot_rad)
    let nominal_depth = 5.0f64;

    for fi in 1..frames.len() {
        let prev = frames[fi - 1];
        let cur = frames[fi];
        let mut pairs: Vec<(usize, Vec2, Vec2)> = Vec::new();

        for (ti, tr) in tracks.iter_mut().enumerate() {
            if let Some(p0) = tr[fi - 1] {
                let v0 = Vec2::new(p0[0], p0[1]);
                let m = track_point_pyramidal(prev, cur, v0, 6, 14);
                if !m.lost && m.confidence > 0.45 {
                    tr[fi] = Some([m.pos_px.x, m.pos_px.y]);
                    pairs.push((ti, v0, m.pos_px));
                }
            }
        }

        // Replenish corners on frame `fi - 1` if active tracks fell below 16
        if pairs.len() < 16 {
            let fresh = extract_harris_corners(prev, 32, 14.0);
            for fc in fresh {
                if pairs.iter().any(|(_, p, _)| (p.x - fc.x).hypot(p.y - fc.y) < 12.0) {
                    continue;
                }
                let m = track_point_pyramidal(prev, cur, fc, 6, 14);
                if !m.lost && m.confidence > 0.50 {
                    let mut tr = vec![None; frames.len()];
                    tr[fi - 1] = Some([fc.x, fc.y]);
                    tr[fi] = Some([m.pos_px.x, m.pos_px.y]);
                    let ti = tracks.len();
                    tracks.push(tr);
                    pairs.push((ti, fc, m.pos_px));
                    if pairs.len() >= 48 {
                        break;
                    }
                }
            }
        }

        // Deterministic RANSAC outlier rejection on 2-point similarity + epipolar Sampson residual
        let mut inlier_indices: Vec<usize> = (0..pairs.len()).collect();
        if pairs.len() >= 4 {
            let n_p = pairs.len();
            let mut best_inliers: Vec<usize> = Vec::new();
            let trials = 24.min(n_p * (n_p - 1) / 2);
            for k in 0..trials {
                let i0 = (k * 7) % n_p;
                let i1 = (i0 + 1 + (k * 3) % (n_p - 1)) % n_p;
                let (tr, sc, rot_deg) = solve_two_point_transform(pairs[i0].1, pairs[i1].1, pairs[i0].2, pairs[i1].2);
                let ang = rot_deg.to_radians();
                let (sa, ca) = ang.sin_cos();
                let mid0 = Vec2::new((pairs[i0].1.x + pairs[i1].1.x) * 0.5, (pairs[i0].1.y + pairs[i1].1.y) * 0.5);
                let mut cur_inliers = Vec::new();
                for (pi, (_, a, b)) in pairs.iter().enumerate() {
                    let dx = a.x - mid0.x;
                    let dy = a.y - mid0.y;
                    let px = mid0.x + tr.x + (dx * ca - dy * sa) * sc;
                    let py = mid0.y + tr.y + (dx * sa + dy * ca) * sc;
                    if (px - b.x).hypot(py - b.y) <= 2.2 {
                        cur_inliers.push(pi);
                    }
                }
                if cur_inliers.len() > best_inliers.len() {
                    best_inliers = cur_inliers;
                }
            }
            if best_inliers.len() >= 2 {
                for (pi, &(ti, _, _)) in pairs.iter().enumerate() {
                    if !best_inliers.contains(&pi) {
                        tracks[ti][fi] = None;
                    }
                }
                inlier_indices = best_inliers;
            }
        }

        // Estimate camera delta from RANSAC inliers
        let (dtx, dty, dtz, drx, dry, drz) = if !inlier_indices.is_empty() {
            let mut sum_dx = 0.0f64;
            let mut sum_dy = 0.0f64;
            for &pi in &inlier_indices {
                sum_dx += pairs[pi].2.x - pairs[pi].1.x;
                sum_dy += pairs[pi].2.y - pairs[pi].1.y;
            }
            let cnt = inlier_indices.len() as f64;
            let mean_dx = sum_dx / cnt;
            let mean_dy = sum_dy / cnt;

            // Estimate radial divergence (Z motion) and roll (Z rotation) from centered pairs
            let mut div_num = 0.0f64;
            let mut div_den = 0.0f64;
            let mut curl_num = 0.0f64;
            for &pi in &inlier_indices {
                let p0 = pairs[pi].1;
                let p1 = pairs[pi].2;
                let rx0 = p0.x - cx;
                let ry0 = p0.y - cy;
                let r2 = rx0 * rx0 + ry0 * ry0;
                if r2 > 16.0 {
                    let fx = (p1.x - p0.x) - mean_dx;
                    let fy = (p1.y - p0.y) - mean_dy;
                    div_num += rx0 * fx + ry0 * fy;
                    div_den += r2;
                    curl_num += rx0 * fy - ry0 * fx;
                }
            }
            let radial_scale = if div_den > 1e-3 {
                let rs = div_num / div_den;
                if rs.abs() > 0.012 { rs.clamp(-0.25, 0.25) } else { 0.0 }
            } else {
                0.0
            };
            let drz = if div_den > 1e-3 {
                let rz = curl_num / div_den;
                if rz.abs() > 0.015 { rz.clamp(-0.35, 0.35) } else { 0.0 }
            } else {
                0.0
            };

            // In image plane, camera +X translation produces -X pixel flow; camera +Z (forward) produces radial expansion.
            let tx_world = -(mean_dx / f_px) * nominal_depth;
            let ty_world = -(mean_dy / f_px) * nominal_depth;
            let tz_world = -(radial_scale * nominal_depth).clamp(-1.5, 1.5);

            // Refine inliers with Sampson epipolar check when baseline is non-trivial
            let r_delta = euler_xyz_to_mat3(0.0, 0.0, drz);
            let t_norm = {
                let m = (tx_world * tx_world + ty_world * ty_world + tz_world * tz_world).sqrt();
                if m > 1e-6 { [tx_world / m, ty_world / m, tz_world / m] } else { [0.0, 0.0, 0.0] }
            };
            if t_norm[0] != 0.0 || t_norm[1] != 0.0 || t_norm[2] != 0.0 {
                let mut epi_inliers = Vec::new();
                for &pi in &inlier_indices {
                    let a_n = [(pairs[pi].1.x - cx) / f_px, (pairs[pi].1.y - cy) / f_px];
                    let b_n = [(pairs[pi].2.x - cx) / f_px, (pairs[pi].2.y - cy) / f_px];
                    if sampson_error_px(a_n, b_n, t_norm, &r_delta, f_px) <= 4.0 {
                        epi_inliers.push(pi);
                    }
                }
                if epi_inliers.len() < inlier_indices.len() && epi_inliers.len() >= 3 {
                    // Drop outlier tracks from this frame
                    for &pi in &inlier_indices {
                        if !epi_inliers.contains(&pi) {
                            tracks[pairs[pi].0][fi] = None;
                        }
                    }
                }
            }

            // Keep rotation from curl (drz); avoid double-counting translation flow into yaw/pitch
            (tx_world, ty_world, tz_world, 0.0, 0.0, drz)
        } else {
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        };

        let (prev_pos, prev_rot) = poses[fi - 1];
        let r_prev = euler_xyz_to_mat3(prev_rot[0], prev_rot[1], prev_rot[2]);
        let world_delta = mat3_mul_vec(&r_prev, [dtx, dty, dtz]);
        poses[fi] = (
            [
                prev_pos[0] + world_delta[0],
                prev_pos[1] + world_delta[1],
                prev_pos[2] + world_delta[2],
            ],
            [prev_rot[0] + drx, prev_rot[1] + dry, prev_rot[2] + drz],
        );
    }

    // Smooth interior camera poses [0.25, 0.5, 0.25]
    if poses.len() >= 3 {
        let raw = poses.clone();
        for i in 1..(poses.len() - 1) {
            for k in 0..3 {
                poses[i].0[k] = 0.25 * raw[i - 1].0[k] + 0.5 * raw[i].0[k] + 0.25 * raw[i + 1].0[k];
                poses[i].1[k] = 0.25 * raw[i - 1].1[k] + 0.5 * raw[i].1[k] + 0.25 * raw[i + 1].1[k];
            }
        }
    }

    // Triangulate 3D feature points via closed-form multi-view least-squares ray depth + alternating BA refinement
    let mut solved_points: Vec<SolvedFeaturePoint> = Vec::new();
    let mut raw_points: Vec<(usize, [f64; 3], Vec<(usize, [f64; 2])>)> = Vec::new();

    for (tid, tr) in tracks.iter().enumerate() {
        let obs: Vec<(usize, [f64; 2])> = tr
            .iter()
            .enumerate()
            .filter_map(|(fi, o)| o.map(|uv| (fi, uv)))
            .collect();
        if obs.len() < 2 {
            continue;
        }
        let (f0, uv0) = obs[0];
        let r0_c2w = euler_xyz_to_mat3(poses[f0].1[0], poses[f0].1[1], poses[f0].1[2]);
        let dir0_c = [(uv0[0] - cx) / f_px, (uv0[1] - cy) / f_px, 1.0];
        let dir0_w = mat3_mul_vec(&r0_c2w, dir0_c);
        let len0 = (dir0_w[0] * dir0_w[0] + dir0_w[1] * dir0_w[1] + dir0_w[2] * dir0_w[2]).sqrt().max(1e-9);
        let d0 = [dir0_w[0] / len0, dir0_w[1] / len0, dir0_w[2] / len0];
        let o0 = poses[f0].0;
        let p3d = [
            o0[0] + nominal_depth * d0[0],
            o0[1] + nominal_depth * d0[1],
            o0[2] + nominal_depth * d0[2],
        ];
        raw_points.push((tid, p3d, obs));
    }

    // 4 alternating bundle-adjustment iterations: (1) closed-form multi-view depth & position, (2) camera translation
    for _iter in 0..4 {
        let cam_mats: Vec<([f64; 3], [f64; 9], [f64; 9])> = poses
            .iter()
            .map(|(p, r)| {
                let r_c2w = euler_xyz_to_mat3(r[0], r[1], r[2]);
                let r_w2c = mat3_transpose(&r_c2w);
                (*p, r_c2w, r_w2c)
            })
            .collect();

        for (_, p3d, obs) in &mut raw_points {
            let (f0, uv0) = obs[0];
            let (o0, r0_c2w, _) = &cam_mats[f0];
            let dir0_w = mat3_mul_vec(r0_c2w, [(uv0[0] - cx) / f_px, (uv0[1] - cy) / f_px, 1.0]);
            let len0 = (dir0_w[0] * dir0_w[0] + dir0_w[1] * dir0_w[1] + dir0_w[2] * dir0_w[2]).sqrt().max(1e-9);
            let d0 = [dir0_w[0] / len0, dir0_w[1] / len0, dir0_w[2] / len0];

            // Solve exact 1D least-squares depth `s` along ray `o0 + s * d0` across all frames `obs`
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            for &(fi, uv) in obs.iter().skip(1) {
                let (oi, _, ri_w2c) = &cam_mats[fi];
                let un = (uv[0] - cx) / f_px;
                let vn = (uv[1] - cy) / f_px;
                let a = mat3_mul_vec(ri_w2c, [o0[0] - oi[0], o0[1] - oi[1], o0[2] - oi[2]]);
                let b = mat3_mul_vec(ri_w2c, d0);
                let ax = a[0] - un * a[2];
                let bx = b[0] - un * b[2];
                let ay = a[1] - vn * a[2];
                let by = b[1] - vn * b[2];
                num += ax * bx + ay * by;
                den += bx * bx + by * by;
            }
            if den > 1e-7 {
                let s = (-num / den).clamp(1.5, 60.0);
                let cand = [o0[0] + s * d0[0], o0[1] + s * d0[1], o0[2] + s * d0[2]];
                let eval_err = |pt: [f64; 3]| -> f64 {
                    let mut esum = 0.0;
                    let mut ecnt = 0usize;
                    for &(fi, uv) in obs.iter() {
                        let (pos_c, _, r_w2c) = &cam_mats[fi];
                        let xc = mat3_mul_vec(r_w2c, [pt[0] - pos_c[0], pt[1] - pos_c[1], pt[2] - pos_c[2]]);
                        if xc[2] > 0.1 {
                            let pu = cx + f_px * (xc[0] / xc[2]);
                            let pv = cy + f_px * (xc[1] / xc[2]);
                            esum += (pu - uv[0]).hypot(pv - uv[1]);
                            ecnt += 1;
                        }
                    }
                    if ecnt > 0 { esum / ecnt as f64 } else { f64::INFINITY }
                };
                if eval_err(cand) <= eval_err(*p3d) {
                    *p3d = cand;
                }
            }
        }

        // Refine camera positions (anchor frame 0 and frame 1 scale magnitude)
        let base_step_norm = (poses[1].0[0].powi(2) + poses[1].0[1].powi(2) + poses[1].0[2].powi(2)).sqrt();
        for fi in 1..poses.len() {
            let r_c2w = euler_xyz_to_mat3(poses[fi].1[0], poses[fi].1[1], poses[fi].1[2]);
            let r_w2c = mat3_transpose(&r_c2w);
            let mut corr = [0.0f64; 3];
            let mut cnt = 0usize;
            for (_, p3d, obs) in &raw_points {
                if let Some(&(_, uv)) = obs.iter().find(|(f, _)| *f == fi) {
                    let rel = [p3d[0] - poses[fi].0[0], p3d[1] - poses[fi].0[1], p3d[2] - poses[fi].0[2]];
                    let xc = mat3_mul_vec(&r_w2c, rel);
                    if xc[2] > 0.1 {
                        let pu = cx + f_px * (xc[0] / xc[2]);
                        let pv = cy + f_px * (xc[1] / xc[2]);
                        let dx_c = ((pu - uv[0]) / f_px) * xc[2];
                        let dy_c = ((pv - uv[1]) / f_px) * xc[2];
                        let dw = mat3_mul_vec(&r_c2w, [dx_c, dy_c, 0.0]);
                        corr[0] += dw[0];
                        corr[1] += dw[1];
                        corr[2] += dw[2];
                        cnt += 1;
                    }
                }
            }
            if cnt > 0 {
                let inv = 0.65 / cnt as f64;
                poses[fi].0[0] += corr[0] * inv;
                poses[fi].0[1] += corr[1] * inv;
                poses[fi].0[2] += corr[2] * inv;
            }
        }
        // Preserve monocular baseline scale so BA cannot collapse scene depth toward zero
        let cur_step_norm = (poses[1].0[0].powi(2) + poses[1].0[1].powi(2) + poses[1].0[2].powi(2)).sqrt();
        if base_step_norm > 1e-5 && cur_step_norm > 1e-5 {
            let rescale = (base_step_norm / cur_step_norm).clamp(0.5, 2.0);
            for p in poses.iter_mut().skip(1) {
                p.0[0] *= rescale;
                p.0[1] *= rescale;
                p.0[2] *= rescale;
            }
            for (_, p3d, _) in &mut raw_points {
                p3d[0] *= rescale;
                p3d[1] *= rescale;
                p3d[2] *= rescale;
            }
        }
    }

    let final_mats: Vec<([f64; 3], [f64; 9])> = poses
        .iter()
        .map(|(p, r)| (*p, mat3_transpose(&euler_xyz_to_mat3(r[0], r[1], r[2]))))
        .collect();

    let mut reproj_sum = 0.0f64;
    let mut reproj_cnt = 0usize;
    for (tid, p3d, obs) in raw_points {
        let mut pt_err_sum = 0.0f64;
        let mut pt_err_n = 0usize;
        for &(fi, uv) in &obs {
            let (pos_c, r_w2c) = &final_mats[fi];
            let rel = [p3d[0] - pos_c[0], p3d[1] - pos_c[1], p3d[2] - pos_c[2]];
            let xc = mat3_mul_vec(r_w2c, rel);
            if xc[2] > 0.05 {
                let pu = cx + f_px * (xc[0] / xc[2]);
                let pv = cy + f_px * (xc[1] / xc[2]);
                pt_err_sum += (pu - uv[0]).hypot(pv - uv[1]);
                pt_err_n += 1;
            }
        }
        if pt_err_n > 0 {
            let mean_pt_err = pt_err_sum / pt_err_n as f64;
            if mean_pt_err < 10.0 {
                solved_points.push(SolvedFeaturePoint {
                    id: tid as u32,
                    pos_3d: [p3d[0] as f32, p3d[1] as f32, p3d[2] as f32],
                });
                reproj_sum += pt_err_sum;
                reproj_cnt += pt_err_n;
            }
        }
    }

    let solved_frames = poses
        .into_iter()
        .enumerate()
        .map(|(i, (pos, rot))| SolvedCameraFrame {
            frame_idx: i as u32,
            position: [pos[0] as f32, pos[1] as f32, pos[2] as f32],
            rotation_deg: [
                rot[0].to_degrees() as f32,
                rot[1].to_degrees() as f32,
                rot[2].to_degrees() as f32,
            ],
            fov_deg: fov_y_deg,
        })
        .collect();

    let avg_reproj_error_px = if reproj_cnt > 0 {
        (reproj_sum / reproj_cnt as f64) as f32
    } else {
        0.0
    };

    CameraSolveData {
        frames: solved_frames,
        points: solved_points,
        avg_reproj_error_px,
        focal_length_mm: fl_mm,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solve_3d_camera_track_recovers_synthetic_parallax_motion() {
        let w = 128u32;
        let h = 96u32;
        let f_px = 110.0f64;
        let cx = w as f64 * 0.5;
        let cy = h as f64 * 0.5;

        // 12 deterministic 3D feature landmarks at varying depths (Z in [4.0, 6.2])
        let world_pts: Vec<[f64; 3]> = (0..12)
            .map(|i| {
                let col = (i % 4) as f64 - 1.5;
                let row = (i / 4) as f64 - 1.0;
                [col * 1.0, row * 0.8, 4.0 + ((i % 3) as f64) * 1.1]
            })
            .collect();

        // Render 4 frames with rightward camera pan (+X camera translation)
        let mut owned_frames = Vec::new();
        for fi in 0..4 {
            let cam_x = fi as f64 * 0.12;
            let mut buf = PixelBuffer::filled(w, h, [0.05, 0.05, 0.07, 1.0]);
            for (pi, wp) in world_pts.iter().enumerate() {
                let u = cx + f_px * ((wp[0] - cam_x) / wp[2]);
                let v = cy + f_px * (wp[1] / wp[2]);
                // Draw high-contrast asymmetric corner marker unique per feature ID
                let col = [
                    0.55 + 0.4 * ((pi % 3) as f32 * 0.5),
                    0.85 - 0.3 * ((pi % 2) as f32),
                    0.45 + 0.5 * (((pi / 2) % 2) as f32),
                    1.0,
                ];
                let sx_dir = if pi % 2 == 0 { 1 } else { -1 };
                let sy_dir = if (pi / 2) % 2 == 0 { 1 } else { -1 };
                for dy in -3i32..=3 {
                    for dx in -3i32..=3 {
                        let is_arm = (dx * sx_dir >= 0 && dy.abs() <= 1) || (dy * sy_dir >= 0 && dx.abs() <= 1);
                        if !is_arm {
                            continue;
                        }
                        let px = u.round() as i32 + dx;
                        let py = v.round() as i32 + dy;
                        if px >= 0 && px < w as i32 && py >= 0 && py < h as i32 {
                            let idx = (py as u32 * w + px as u32) as usize;
                            buf.data[idx] = col;
                        }
                    }
                }
            }
            owned_frames.push(buf);
        }

        let refs: Vec<&PixelBuffer> = owned_frames.iter().collect();
        let solve = solve_3d_camera_track(&refs, 35.0);
        assert_eq!(solve.frames.len(), 4);
        assert!(!solve.points.is_empty(), "expected triangulated 3D feature points");
        assert!(solve.frames[3].position[0] > solve.frames[0].position[0] + 0.05,
            "expected positive X camera translation, got {:?}", solve.frames);
        assert!(solve.avg_reproj_error_px < 4.0,
            "reprojection error too high: {}", solve.avg_reproj_error_px);
    }
}

