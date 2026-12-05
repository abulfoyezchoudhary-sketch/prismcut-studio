//! Non-generative Roto Brush Foreground/Background Segmentation,
//! Optical-Flow Temporal Propagation, Guided Edge Refinement & Edge Color Decontamination.
//! Strictly deterministic classical computer vision (zero generative AI).

use prism_color::PixelBuffer;
use prism_effects::blur::gaussian_blur;
use prism_project::{RotoBrushKind, RotoLayerData, RotoStroke};
use rayon::prelude::*;

#[derive(Clone, Copy)]
struct ColorCluster {
    rgb: [f32; 3],
    xy: [f32; 2],
}

fn dist2_point_seg(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let abx = bx - ax;
    let aby = by - ay;
    let ab2 = (abx * abx + aby * aby).max(1e-6);
    let t = (((px - ax) * abx + (py - ay) * aby) / ab2).clamp(0.0, 1.0);
    let dx = px - (ax + abx * t);
    let dy = py - (ay + aby * t);
    dx * dx + dy * dy
}

/// Rasterizes user `RotoStroke` scribbles onto a grid (`gw x gh`), outputting `1` (FG seed),
/// `-1` (BG seed), or `0` (unknown).
fn rasterize_stroke_seeds(data: &RotoLayerData, frame_w: u32, frame_h: u32, gw: usize, gh: usize) -> Vec<i8> {
    let mut seeds = vec![0i8; gw * gh];
    let sx = gw as f32 / frame_w.max(1) as f32;
    let sy = gh as f32 / frame_h.max(1) as f32;
    let scale = sx.min(sy);

    for st in &data.strokes {
        let label = match st.kind {
            RotoBrushKind::Foreground => 1i8,
            RotoBrushKind::Background => -1i8,
            RotoBrushKind::RefineEdge => 0i8,
        };
        if label == 0 || st.points.is_empty() {
            continue;
        }
        let rad = (st.radius_px * scale).max(1.25);
        let r2 = rad * rad;
        for seg_idx in 0..st.points.len() {
            let a = st.points[seg_idx];
            let b = st.points.get(seg_idx + 1).copied().unwrap_or(a);
            let ax = a[0] * gw as f32;
            let ay = a[1] * gh as f32;
            let bx = b[0] * gw as f32;
            let by = b[1] * gh as f32;
            let min_x = (ax.min(bx) - rad).floor().max(0.0) as usize;
            let max_x = ((ax.max(bx) + rad).ceil() as usize).min(gw - 1);
            let min_y = (ay.min(by) - rad).floor().max(0.0) as usize;
            let max_y = ((ay.max(by) + rad).ceil() as usize).min(gh - 1);
            for y in min_y..=max_y {
                for x in min_x..=max_x {
                    if dist2_point_seg(x as f32 + 0.5, y as f32 + 0.5, ax, ay, bx, by) <= r2 {
                        seeds[y * gw + x] = label;
                    }
                }
            }
        }
    }
    seeds
}

fn sample_color_clusters(
    img: &[f32; 3],
    all_rgb: &[[f32; 3]],
    seeds: &[i8],
    gw: usize,
    gh: usize,
    target_label: i8,
) -> Vec<ColorCluster> {
    let _ = img;
    let mut sum = [0.0f32; 3];
    let mut sxy = [0.0f32; 2];
    let mut cnt = 0usize;
    let mut pts = Vec::new();
    for y in 0..gh {
        for x in 0..gw {
            let idx = y * gw + x;
            if seeds[idx] == target_label {
                let c = all_rgb[idx];
                sum[0] += c[0];
                sum[1] += c[1];
                sum[2] += c[2];
                let nx = x as f32 / gw.max(1) as f32;
                let ny = y as f32 / gh.max(1) as f32;
                sxy[0] += nx;
                sxy[1] += ny;
                cnt += 1;
                pts.push((c, [nx, ny]));
            }
        }
    }
    if cnt == 0 {
        return Vec::new();
    }
    let inv = 1.0 / cnt as f32;
    let mean = [sum[0] * inv, sum[1] * inv, sum[2] * inv];
    let mean_xy = [sxy[0] * inv, sxy[1] * inv];

    // Partition into up to 4 luminance-quartile sub-clusters for multi-modal textures
    let mut buckets: [([f32; 3], [f32; 2], usize); 4] = [([0.0; 3], [0.0; 2], 0); 4];
    for &(c, xy) in &pts {
        let l = (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]).clamp(0.0, 0.999);
        let b = (l * 4.0) as usize;
        buckets[b].0[0] += c[0];
        buckets[b].0[1] += c[1];
        buckets[b].0[2] += c[2];
        buckets[b].1[0] += xy[0];
        buckets[b].1[1] += xy[1];
        buckets[b].2 += 1;
    }

    let mut out = vec![ColorCluster {
        rgb: mean,
        xy: mean_xy,
    }];
    for (c, xy, n) in buckets {
        if n > 0 {
            let k = 1.0 / n as f32;
            out.push(ColorCluster {
                rgb: [c[0] * k, c[1] * k, c[2] * k],
                xy: [xy[0] * k, xy[1] * k],
            });
        }
    }
    out
}

fn min_cluster_cost(rgb: [f32; 3], nx: f32, ny: f32, clusters: &[ColorCluster]) -> f32 {
    if clusters.is_empty() {
        return 1e3;
    }
    let mut best = f32::INFINITY;
    for cl in clusters {
        let dc = (rgb[0] - cl.rgb[0]).powi(2)
            + (rgb[1] - cl.rgb[1]).powi(2)
            + (rgb[2] - cl.rgb[2]).powi(2);
        let ds = (nx - cl.xy[0]).powi(2) + (ny - cl.xy[1]).powi(2);
        let cost = dc * 18.0 + ds * 1.2;
        if cost < best {
            best = cost;
        }
    }
    best
}

/// Evaluates deterministic GrabCut-inspired FG/BG CRF segmentation from user brush strokes,
/// returning per-pixel soft alpha `[0..1]` at `frame` resolution.
pub fn segment_roto_alpha(frame: &PixelBuffer, data: &RotoLayerData) -> Vec<f32> {
    let w = frame.width as usize;
    let h = frame.height as usize;
    if w == 0 || h == 0 || !data.enabled || data.strokes.is_empty() {
        return vec![1.0; w * h];
    }

    let has_fg = data.strokes.iter().any(|s| s.kind == RotoBrushKind::Foreground);
    let has_bg = data.strokes.iter().any(|s| s.kind == RotoBrushKind::Background);
    if !has_fg {
        return vec![1.0; w * h];
    }

    // Coarse-grid CRF solve (<= 160 px on longer axis for instant interactive feel + smooth global topology)
    let scale = (160.0 / w.max(h) as f32).min(1.0);
    let gw = ((w as f32 * scale).round() as usize).clamp(16, 160);
    let gh = ((h as f32 * scale).round() as usize).clamp(16, 160);

    let mut small_rgb = vec![[0.0f32; 3]; gw * gh];
    for y in 0..gh {
        let sy = (y as f32 + 0.5) * h as f32 / gh as f32 - 0.5;
        for x in 0..gw {
            let sx = (x as f32 + 0.5) * w as f32 / gw as f32 - 0.5;
            let p = frame.sample_bilinear(sx, sy, true);
            small_rgb[y * gw + x] = [p[0], p[1], p[2]];
        }
    }

    let mut seeds = rasterize_stroke_seeds(data, frame.width, frame.height, gw, gh);
    // Border fallback BG seed if user only painted foreground object strokes
    if !has_bg {
        for x in 0..gw {
            if seeds[x] == 0 {
                seeds[x] = -1;
            }
            let bot = (gh - 1) * gw + x;
            if seeds[bot] == 0 {
                seeds[bot] = -1;
            }
        }
        for y in 0..gh {
            if seeds[y * gw] == 0 {
                seeds[y * gw] = -1;
            }
            if seeds[y * gw + gw - 1] == 0 {
                seeds[y * gw + gw - 1] = -1;
            }
        }
    }

    let fg_clusters = sample_color_clusters(&[0.0; 3], &small_rgb, &seeds, gw, gh, 1);
    let bg_clusters = sample_color_clusters(&[0.0; 3], &small_rgb, &seeds, gw, gh, -1);

    // Unary potential & initial probability map p_fg in [0, 1]
    let mut unary = vec![0.5f32; gw * gh];
    let mut prob = vec![0.5f32; gw * gh];
    for y in 0..gh {
        let ny = y as f32 / gh.max(1) as f32;
        for x in 0..gw {
            let idx = y * gw + x;
            match seeds[idx] {
                1 => {
                    unary[idx] = 1.0;
                    prob[idx] = 1.0;
                }
                -1 => {
                    unary[idx] = 0.0;
                    prob[idx] = 0.0;
                }
                _ => {
                    let df = min_cluster_cost(small_rgb[idx], x as f32 / gw as f32, ny, &fg_clusters);
                    let db = min_cluster_cost(small_rgb[idx], x as f32 / gw as f32, ny, &bg_clusters);
                    let logit = (db - df).clamp(-8.0, 8.0);
                    let p = 1.0 / (1.0 + (-logit).exp());
                    unary[idx] = p;
                    prob[idx] = p;
                }
            }
        }
    }

    // 14 pairwise edge-aware CRF message-passing relaxation iterations (Potts boundary snapping)
    let beta = 38.0f32;
    let mut next_prob = prob.clone();
    for _iter in 0..14 {
        for y in 0..gh {
            for x in 0..gw {
                let idx = y * gw + x;
                if seeds[idx] == 1 {
                    next_prob[idx] = 1.0;
                    continue;
                }
                if seeds[idx] == -1 {
                    next_prob[idx] = 0.0;
                    continue;
                }
                let c0 = small_rgb[idx];
                let mut sum_w = 0.65f32; // unary anchor
                let mut sum_p = 0.65f32 * unary[idx];
                for (dx, dy) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                    let nx = x as isize + dx;
                    let ny = y as isize + dy;
                    if nx >= 0 && nx < gw as isize && ny >= 0 && ny < gh as isize {
                        let nidx = ny as usize * gw + nx as usize;
                        let cn = small_rgb[nidx];
                        let dc2 = (c0[0] - cn[0]).powi(2) + (c0[1] - cn[1]).powi(2) + (c0[2] - cn[2]).powi(2);
                        let edge_w = (-beta * dc2).exp() * 1.4;
                        sum_w += edge_w;
                        sum_p += edge_w * prob[nidx];
                    }
                }
                next_prob[idx] = (sum_p / sum_w).clamp(0.0, 1.0);
            }
        }
        std::mem::swap(&mut prob, &mut next_prob);
    }

    // Guided full-res joint-bilateral upsample anchored to image edges
    let mut full_alpha = vec![0.0f32; w * h];
    full_alpha.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let gy_f = (y as f32 + 0.5) * gh as f32 / h as f32 - 0.5;
        let gy0 = (gy_f.floor() as isize).clamp(0, gh as isize - 1) as usize;
        let gy1 = (gy0 + 1).min(gh - 1);
        let ty = (gy_f - gy0 as f32).clamp(0.0, 1.0);
        for x in 0..w {
            let gx_f = (x as f32 + 0.5) * gw as f32 / w as f32 - 0.5;
            let gx0 = (gx_f.floor() as isize).clamp(0, gw as isize - 1) as usize;
            let gx1 = (gx0 + 1).min(gw - 1);
            let tx = (gx_f - gx0 as f32).clamp(0.0, 1.0);

            let pc = frame.data[y * w + x];
            let samples = [
                (prob[gy0 * gw + gx0], small_rgb[gy0 * gw + gx0], (1.0 - tx) * (1.0 - ty)),
                (prob[gy0 * gw + gx1], small_rgb[gy0 * gw + gx1], tx * (1.0 - ty)),
                (prob[gy1 * gw + gx0], small_rgb[gy1 * gw + gx0], (1.0 - tx) * ty),
                (prob[gy1 * gw + gx1], small_rgb[gy1 * gw + gx1], tx * ty),
            ];
            let mut ws = 0.0f32;
            let mut val = 0.0f32;
            for (pa, rgb, sw) in samples {
                let dc2 = (pc[0] - rgb[0]).powi(2) + (pc[1] - rgb[1]).powi(2) + (pc[2] - rgb[2]).powi(2);
                let gw_e = sw * (-dc2 * 24.0).exp().max(0.05);
                ws += gw_e;
                val += pa * gw_e;
            }
            let raw = (val / ws.max(1e-5)).clamp(0.0, 1.0);
            // Normalized S-curve contrast around 0.5 so raw=0 -> 0.0 and raw=1 -> 1.0 cleanly
            let k = (1.0 + data.contrast.clamp(0.0, 2.0) * 3.0) * 3.5;
            let sig = |v: f32| 1.0 / (1.0 + (-(v - 0.5) * k).exp());
            let s0 = sig(0.0);
            let s1 = sig(1.0);
            row[x] = ((sig(raw) - s0) / (s1 - s0).max(1e-5)).clamp(0.0, 1.0);
        }
    });

    full_alpha
}

/// Refines a segmented matte (`Choker`, `Shift Edge`, `Feather`, `Invert`) and applies
/// edge Color Decontamination onto `frame`, returning strictly premultiplied RGBA output.
pub fn apply_roto_segmentation(frame: &PixelBuffer, data: &RotoLayerData) -> PixelBuffer {
    if !data.enabled || data.strokes.is_empty() || frame.width == 0 || frame.height == 0 {
        return frame.clone();
    }
    let w = frame.width as usize;
    let h = frame.height as usize;
    let mut matte = segment_roto_alpha(frame, data);

    // 1. Shift Edge + Choker morphological grow/shrink
    let shift_px = (data.choker_px + data.shift_edge_pct * 0.08).round() as i32;
    if shift_px != 0 {
        let rad = shift_px.abs().clamp(1, 12);
        let erode = shift_px < 0;
        let orig = matte.clone();
        matte.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
            let yi = y as i32;
            for x in 0..w {
                let xi = x as i32;
                let mut v = orig[y * w + x];
                for dy in -rad..=rad {
                    let sy = (yi + dy).clamp(0, h as i32 - 1) as usize;
                    for dx in -rad..=rad {
                        if dx * dx + dy * dy <= rad * rad {
                            let sx = (xi + dx).clamp(0, w as i32 - 1) as usize;
                            let nv = orig[sy * w + sx];
                            v = if erode { v.min(nv) } else { v.max(nv) };
                        }
                    }
                }
                row[x] = v;
            }
        });
    }

    // 2. Guided edge feather
    if data.feather_px > 0.25 {
        let mut mbuf = PixelBuffer::new(frame.width, frame.height);
        for (dst, &a) in mbuf.data.iter_mut().zip(matte.iter()) {
            *dst = [a, a, a, a];
        }
        let blurred = gaussian_blur(&mbuf, data.feather_px, data.feather_px, true);
        for (dst, px) in matte.iter_mut().zip(blurred.data.iter()) {
            *dst = px[3].clamp(0.0, 1.0);
        }
    }

    if data.invert_matte {
        for a in &mut matte {
            *a = (1.0 - *a).clamp(0.0, 1.0);
        }
    }

    // 3. Apply matte + Color Decontamination along soft silhouette edges
    let mut out = PixelBuffer::new(frame.width, frame.height);
    let decontam = if data.decontaminate_colors {
        data.decontaminate_amount.clamp(0.0, 1.0)
    } else {
        0.0
    };

    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let idx = y * w + x;
            let p = frame.data[idx];
            let orig_a = p[3].clamp(0.0, 1.0);
            if orig_a <= 1e-6 {
                continue;
            }
            let na = (orig_a * matte[idx]).clamp(0.0, 1.0);
            if na <= 1e-4 {
                continue;
            }
            let inv_orig = 1.0 / orig_a;
            let mut rgb = [p[0] * inv_orig, p[1] * inv_orig, p[2] * inv_orig];

            // Color decontamination: blend soft boundary toward higher-alpha interior FG neighbor
            if decontam > 1e-3 && na > 0.03 && na < 0.96 {
                let mut best_a = na;
                let mut best_rgb = rgb;
                for (dx, dy) in [(-2isize, 0isize), (2, 0), (0, -2), (0, 2), (-4, 0), (4, 0), (0, -4), (0, 4)] {
                    let nx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                    let ny = (y as isize + dy).clamp(0, h as isize - 1) as usize;
                    let nidx = ny * w + nx;
                    if matte[nidx] > best_a && frame.data[nidx][3] > 0.1 {
                        best_a = matte[nidx];
                        let np = frame.data[nidx];
                        let inv_na = 1.0 / np[3];
                        best_rgb = [np[0] * inv_na, np[1] * inv_na, np[2] * inv_na];
                    }
                }
                let mix_f = ((0.96 - na) / 0.93).clamp(0.0, 1.0) * decontam;
                rgb[0] = rgb[0] * (1.0 - mix_f) + best_rgb[0] * mix_f;
                rgb[1] = rgb[1] * (1.0 - mix_f) + best_rgb[1] * mix_f;
                rgb[2] = rgb[2] * (1.0 - mix_f) + best_rgb[2] * mix_f;
            }

            row[x] = [rgb[0] * na, rgb[1] * na, rgb[2] * na, na];
        }
    });
    out
}

/// Propagates Roto Brush strokes from `src_frame` to `next_frame` using local pyramidal optical-flow
/// displacement (with median object-motion consensus for low-texture interior points)
/// so animated foreground objects stay tracked across frames.
pub fn propagate_roto_strokes(
    src_frame: &PixelBuffer,
    next_frame: &PixelBuffer,
    src_strokes: &[RotoStroke],
    next_frame_tick: prism_time::Tick,
) -> Vec<RotoStroke> {
    let mut out = Vec::with_capacity(src_strokes.len());
    let wf = src_frame.width.max(1) as f64;
    let hf = src_frame.height.max(1) as f64;

    // Pass 1: track all points with local texture & gather Foreground motion consensus
    let mut raw_tracks: Vec<Vec<(prism_math::Vec2, bool, RotoBrushKind)>> = Vec::with_capacity(src_strokes.len());
    let mut fg_dxs = Vec::new();
    let mut fg_dys = Vec::new();

    for st in src_strokes {
        let mut pts = Vec::with_capacity(st.points.len());
        for pt in &st.points {
            let p_px = prism_math::Vec2::new(pt[0] as f64 * wf, pt[1] as f64 * hf);
            let m = crate::tracking::track_point_pyramidal(
                src_frame,
                next_frame,
                p_px,
                7,
                20,
            );
            if !m.lost && st.kind != RotoBrushKind::Background {
                fg_dxs.push(m.pos_px.x - p_px.x);
                fg_dys.push(m.pos_px.y - p_px.y);
            }
            let pos = if !m.lost { m.pos_px } else { p_px };
            pts.push((pos, m.lost, st.kind));
        }
        raw_tracks.push(pts);
    }

    let (med_dx, med_dy) = if fg_dxs.is_empty() {
        (0.0, 0.0)
    } else {
        fg_dxs.sort_by(|a, b| a.total_cmp(b));
        fg_dys.sort_by(|a, b| a.total_cmp(b));
        (fg_dxs[fg_dxs.len() / 2], fg_dys[fg_dys.len() / 2])
    };

    for (idx, st) in src_strokes.iter().enumerate() {
        let mut moved_pts = Vec::with_capacity(st.points.len());
        for (p_idx, pt) in st.points.iter().enumerate() {
            let (pos, lost, kind) = raw_tracks[idx][p_idx];
            let new_px = if lost && kind != RotoBrushKind::Background {
                prism_math::Vec2::new(pt[0] as f64 * wf + med_dx, pt[1] as f64 * hf + med_dy)
            } else {
                pos
            };
            moved_pts.push([
                (new_px.x / wf).clamp(0.0, 1.0) as f32,
                (new_px.y / hf).clamp(0.0, 1.0) as f32,
            ]);
        }
        out.push(RotoStroke {
            id: format!("{}_prop_{idx}", st.id),
            kind: st.kind,
            frame_tick: next_frame_tick,
            radius_px: st.radius_px,
            points: moved_pts,
        });
    }
    out
}

