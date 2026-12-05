//! Professional Temporal, Multi-Input, Optical-Flow, Warping, Spill-Keying,
//! Channel Compositing, Procedural Plasma/Wave, Audio-FFT, and Expression Control Effects.

use crate::color_fx::{hsl_to_rgb, rgb_to_hsl};
use prism_color::{blend_pixel, BlendMode, PixelBuffer};
use rayon::prelude::*;
use std::f32::consts::TAU;

/// Multi-input & temporal execution context passed to `process_effect_with_context`.
pub struct EffectEvalContext<'a> {
    pub time_sec: f64,
    pub fps: u32,
    pub frame_index: u32,
    /// Optional callback fetching the layer/clip buffer at an arbitrary source timestamp `time_sec`.
    pub temporal_frame: Option<&'a dyn Fn(f64) -> Option<PixelBuffer>>,
    /// Optional callback fetching secondary input layers (0-based reference index) for displacement/mattes/calcs.
    pub secondary_layer: Option<&'a dyn Fn(usize) -> Option<PixelBuffer>>,
    /// Optional live stereo interleaved PCM audio slice for real FFT spectrum synthesis.
    pub audio_window: Option<&'a [f32]>,
    /// Optional per-effect mask matte (`alpha` controls effect wet mix per pixel).
    pub mask_matte: Option<&'a PixelBuffer>,
    /// Optional 3D camera Z-depth AOV buffer (`f32::INFINITY` = background).
    pub aov_depth: Option<&'a [f32]>,
    /// Optional 3D world-space normal AOV buffer.
    pub aov_normals: Option<&'a [[f32; 3]]>,
    /// Optional 1-based 3D Object ID AOV buffer (`0` = background).
    pub aov_object_id: Option<&'a [u32]>,
}

impl<'a> Default for EffectEvalContext<'a> {
    fn default() -> Self {
        Self {
            time_sec: 0.0,
            fps: 30,
            frame_index: 0,
            temporal_frame: None,
            secondary_layer: None,
            audio_window: None,
            mask_matte: None,
            aov_depth: None,
            aov_normals: None,
            aov_object_id: None,
        }
    }
}

#[inline]
fn to_straight(p: [f32; 4]) -> ([f32; 3], f32) {
    let a = p[3].clamp(0.0, 1.0);
    if a <= 1e-6 {
        ([0.0; 3], 0.0)
    } else {
        let inv = 1.0 / a;
        ([p[0] * inv, p[1] * inv, p[2] * inv], a)
    }
}

#[inline]
fn to_premul(rgb: [f32; 3], a: f32) -> [f32; 4] {
    [rgb[0] * a, rgb[1] * a, rgb[2] * a, a]
}

// ============================================================================
// RADIX-2 COOLEY-TUKEY AUDIO FFT + LIVE SPECTRUM
// ============================================================================

/// Computes logarithmic FFT magnitude spectrum bands `[0.0..=1.0]` from stereo interleaved PCM.
pub fn compute_fft_spectrum_bands(samples: &[f32], bands: usize) -> Vec<f32> {
    let n_bands = bands.clamp(4, 128);
    if samples.len() < 32 {
        return vec![0.0; n_bands];
    }
    let fft_n = 256usize;
    let mut re = [0.0f32; 256];
    let mut im = [0.0f32; 256];

    // Mono downmix + Hann window over up to 256 frames
    let total_frames = samples.len() / 2;
    let start_f = total_frames.saturating_sub(fft_n);
    for i in 0..fft_n {
        let idx = (start_f + i).min(total_frames - 1);
        let mono = 0.5 * (samples[idx * 2] + samples[idx * 2 + 1]);
        let hann = 0.5 * (1.0 - (TAU * i as f32 / (fft_n - 1) as f32).cos());
        re[i] = mono * hann;
    }

    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..fft_n {
        let mut bit = fft_n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    // Radix-2 butterflies
    let mut len = 2usize;
    while len <= fft_n {
        let ang = -TAU / (len as f32);
        let wlen_re = ang.cos();
        let wlen_im = ang.sin();
        for start in (0..fft_n).step_by(len) {
            let (mut w_re, mut w_im) = (1.0f32, 0.0f32);
            for k in 0..(len / 2) {
                let u_re = re[start + k];
                let u_im = im[start + k];
                let o = start + k + len / 2;
                let t_re = re[o] * w_re - im[o] * w_im;
                let t_im = re[o] * w_im + im[o] * w_re;
                re[start + k] = u_re + t_re;
                im[start + k] = u_im + t_im;
                re[o] = u_re - t_re;
                im[o] = u_im - t_im;
                let next_w_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_w_re;
            }
        }
        len <<= 1;
    }

    let half_bins = fft_n / 2;
    let mut out = vec![0.0f32; n_bands];
    for (b, slot) in out.iter_mut().enumerate() {
        let b0 = ((b as f32 / n_bands as f32).powf(1.5) * (half_bins - 1) as f32) as usize;
        let b1 = ((((b + 1) as f32 / n_bands as f32).powf(1.5) * (half_bins - 1) as f32) as usize)
            .max(b0 + 1)
            .min(half_bins);
        let mut max_mag = 0.0f32;
        for k in b0.max(1)..b1 {
            let mag = (re[k] * re[k] + im[k] * im[k]).sqrt() / (fft_n as f32 * 0.25);
            max_mag = max_mag.max(mag);
        }
        // Logarithmic compression to visually responsive [0..1]
        *slot = (max_mag.powf(0.6) * 1.4).clamp(0.02, 1.0);
    }
    out
}

pub fn generate_audio_spectrum_live(
    width: u32,
    height: u32,
    time_sec: f64,
    bars: usize,
    color_a: [f32; 4],
    color_b: [f32; 4],
    audio_window: Option<&[f32]>,
) -> PixelBuffer {
    if let Some(pcm) = audio_window {
        if pcm.len() >= 64 {
            let n = bars.clamp(8, 128);
            let bins = compute_fft_spectrum_bands(pcm, n);
            let mut out = PixelBuffer::new(width, height);
            let w = width.max(1) as usize;
            let hf = height.max(1) as f32;
            let bar_w = w as f32 / n as f32;
            out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                let ny = 1.0 - (y as f32 / hf);
                for x in 0..w {
                    let b_idx = ((x as f32 / bar_w).floor() as usize).min(n - 1);
                    let local_x = (x as f32 % bar_w) / bar_w;
                    let h = bins[b_idx];
                    if ny <= h && local_x > 0.14 && local_x < 0.86 {
                        let t = (ny / h.max(1e-3)).clamp(0.0, 1.0);
                        let col = [
                            color_a[0] + (color_b[0] - color_a[0]) * t,
                            color_a[1] + (color_b[1] - color_a[1]) * t,
                            color_a[2] + (color_b[2] - color_a[2]) * t,
                            color_a[3] + (color_b[3] - color_a[3]) * t,
                        ];
                        row[x] = [col[0] * col[3], col[1] * col[3], col[2] * col[3], col[3]];
                    }
                }
            });
            return out;
        }
    }
    crate::extra::generate_audio_visualizer(width, height, time_sec, bars, color_a, color_b)
}

// ============================================================================
// TEMPORAL & OPTICAL FLOW RETIME EFFECTS
// ============================================================================

/// True temporal Echo effect accumulating previous/future frames via `ctx.temporal_frame`.
pub fn echo_temporal(
    src: &PixelBuffer,
    ctx: &EffectEvalContext<'_>,
    echo_time_sec: f64,
    num_echoes: usize,
    start_intensity: f32,
    decay: f32,
    op_mode: usize,
) -> PixelBuffer {
    let count = num_echoes.clamp(1, 16);
    let Some(fetch) = ctx.temporal_frame else {
        return crate::extra::echo_trail(src, count, decay, [-6.0, -2.0]);
    };
    let mut out = PixelBuffer::new(src.width, src.height);
    let len = out.data.len();

    // Blend center frame first
    let si = start_intensity.clamp(0.0, 4.0);
    for (dst, &s) in out.data.iter_mut().zip(src.data.iter()) {
        *dst = [s[0] * si, s[1] * si, s[2] * si, (s[3] * si).clamp(0.0, 1.0)];
    }

    let mut weight = si * decay.clamp(0.05, 0.98);
    let step = if echo_time_sec.abs() < 1e-4 { -1.0 / (ctx.fps.max(1) as f64) } else { echo_time_sec };
    for k in 1..=count {
        let t = (ctx.time_sec + step * k as f64).max(0.0);
        if let Some(frame) = fetch(t) {
            if frame.width == src.width && frame.height == src.height && frame.data.len() == len {
                for i in 0..len {
                    let s = frame.data[i];
                    let d = &mut out.data[i];
                    match op_mode {
                        // Screen
                        1 => {
                            let sr = [
                                (s[0] * weight).clamp(0.0, 1.0),
                                (s[1] * weight).clamp(0.0, 1.0),
                                (s[2] * weight).clamp(0.0, 1.0),
                            ];
                            for c in 0..3 {
                                d[c] = d[c] + sr[c] - d[c] * sr[c];
                            }
                            d[3] = d[3].max((s[3] * weight).clamp(0.0, 1.0));
                        }
                        // Maximum
                        2 => {
                            for c in 0..3 {
                                d[c] = d[c].max(s[c] * weight);
                            }
                            d[3] = d[3].max((s[3] * weight).clamp(0.0, 1.0));
                        }
                        // Add (default)
                        _ => {
                            d[0] += s[0] * weight;
                            d[1] += s[1] * weight;
                            d[2] += s[2] * weight;
                            d[3] = (d[3] + s[3] * weight).clamp(0.0, 1.0);
                        }
                    }
                }
            }
        }
        weight *= decay.clamp(0.05, 0.98);
    }
    out
}

/// Temporal frame-rate quantization (`Posterize Time`).
pub fn posterize_time(src: &PixelBuffer, ctx: &EffectEvalContext<'_>, target_fps: f64) -> PixelBuffer {
    let fps = target_fps.clamp(0.5, 120.0);
    let snapped_t = (ctx.time_sec.max(0.0) * fps).floor() / fps;
    if let Some(fetch) = ctx.temporal_frame {
        if let Some(f) = fetch(snapped_t) {
            return f;
        }
    }
    src.clone()
}

/// Time Displacement driven by secondary layer or current luminance across [-max_disp_sec, +max_disp_sec].
pub fn time_displacement(
    src: &PixelBuffer,
    ctx: &EffectEvalContext<'_>,
    max_disp_sec: f64,
    time_resolution: usize,
) -> PixelBuffer {
    let Some(fetch) = ctx.temporal_frame else {
        return src.clone();
    };
    let map = ctx.secondary_layer.and_then(|f| f(0));
    let map_ref = map.as_ref().filter(|m| m.width == src.width && m.height == src.height).unwrap_or(src);

    let slices = time_resolution.clamp(3, 9);
    let max_d = max_disp_sec.clamp(0.02, 5.0);
    let mut frames = Vec::with_capacity(slices);
    for i in 0..slices {
        let u = (i as f64) / ((slices - 1) as f64) * 2.0 - 1.0; // -1..+1
        let t = (ctx.time_sec + u * max_d).max(0.0);
        frames.push(fetch(t).filter(|f| f.width == src.width && f.height == src.height).unwrap_or_else(|| src.clone()));
    }

    let mut out = PixelBuffer::new(src.width, src.height);
    let last = (slices - 1) as f32;
    out.data.par_iter_mut().enumerate().for_each(|(idx, dst)| {
        let m = map_ref.data[idx];
        let luma = (0.2126 * m[0] + 0.7152 * m[1] + 0.0722 * m[2]).clamp(0.0, 1.0);
        let pos = luma * last;
        let i0 = (pos.floor() as usize).min(slices - 1);
        let i1 = (i0 + 1).min(slices - 1);
        let f = pos - i0 as f32;
        let a = frames[i0].data[idx];
        let b = frames[i1].data[idx];
        *dst = [
            a[0] + (b[0] - a[0]) * f,
            a[1] + (b[1] - a[1]) * f,
            a[2] + (b[2] - a[2]) * f,
            a[3] + (b[3] - a[3]) * f,
        ];
    });
    out
}

/// Computes dense Lucas-Kanade gradient optical flow `(vx, vy)` per pixel and warps bi-directionally.
pub fn optical_flow_interpolate(prev: &PixelBuffer, next: &PixelBuffer, alpha: f32) -> PixelBuffer {
    if prev.width != next.width || prev.height != next.height || prev.width < 4 || prev.height < 4 {
        return prev.clone();
    }
    let t = alpha.clamp(0.0, 1.0);
    if t <= 1e-4 {
        return prev.clone();
    }
    if t >= 1.0 - 1e-4 {
        return next.clone();
    }

    let w = prev.width as usize;
    let h = prev.height as usize;
    let luma_of = |buf: &PixelBuffer| -> Vec<f32> {
        buf.data
            .iter()
            .map(|p| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2])
            .collect()
    };
    let l0 = luma_of(prev);
    let l1 = luma_of(next);

    let mut out = PixelBuffer::new(prev.width, prev.height);
    let rad = 3i32;

    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let yi = y as i32;
        for x in 0..w {
            let xi = x as i32;
            // Solve 2x2 Lucas-Kanade structure tensor in (2*rad+1)^2 window
            let (mut sxx, mut syy, mut sxy, mut sxt, mut syt) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for dy in -rad..=rad {
                let sy = (yi + dy).clamp(1, h as i32 - 2) as usize;
                for dx in -rad..=rad {
                    let sx = (xi + dx).clamp(1, w as i32 - 2) as usize;
                    let idx = sy * w + sx;
                    let ix = 0.5 * (l0[idx + 1] - l0[idx - 1]);
                    let iy = 0.5 * (l0[idx + w] - l0[idx - w]);
                    let it = l1[idx] - l0[idx];
                    sxx += ix * ix;
                    syy += iy * iy;
                    sxy += ix * iy;
                    sxt += ix * it;
                    syt += iy * it;
                }
            }
            // Tikhonov regularization for smooth uniform areas
            let reg = 0.025;
            let a11 = sxx + reg;
            let a22 = syy + reg;
            let det = a11 * a22 - sxy * sxy;
            let (mut vx, mut vy) = (0.0f32, 0.0f32);
            if det.abs() > 1e-6 {
                vx = (-(a22 * sxt - sxy * syt) / det).clamp(-16.0, 16.0);
                vy = (-(a11 * syt - sxy * sxt) / det).clamp(-16.0, 16.0);
            }
            let f0 = prev.sample_bilinear(x as f32 - vx * t, y as f32 - vy * t, true);
            let f1 = next.sample_bilinear(x as f32 + vx * (1.0 - t), y as f32 + vy * (1.0 - t), true);
            row[x] = [
                f0[0] * (1.0 - t) + f1[0] * t,
                f0[1] * (1.0 - t) + f1[1] * t,
                f0[2] * (1.0 - t) + f1[2] * t,
                f0[3] * (1.0 - t) + f1[3] * t,
            ];
        }
    });
    out
}

pub fn optical_flow_retime_fx(src: &PixelBuffer, ctx: &EffectEvalContext<'_>, phase: f32) -> PixelBuffer {
    let dt = 1.0 / (ctx.fps.max(1) as f64);
    if let Some(fetch) = ctx.temporal_frame {
        if let Some(next_f) = fetch(ctx.time_sec + dt) {
            return optical_flow_interpolate(src, &next_f, phase);
        }
    }
    src.clone()
}

// ============================================================================
// CORNER PIN HOMOGRAPHY, DISPLACEMENT MAP, MESH WARP & LIQUIFY
// ============================================================================

/// Solves 8x8 linear system `A x = b` via partial-pivoted Gaussian elimination.
fn solve_linear_8(mut a: [[f64; 9]; 8]) -> Option<[f64; 8]> {
    for col in 0..8 {
        let mut piv = col;
        let mut best = a[col][col].abs();
        for row in (col + 1)..8 {
            let v = a[row][col].abs();
            if v > best {
                best = v;
                piv = row;
            }
        }
        if best < 1e-12 {
            return None;
        }
        a.swap(col, piv);
        let div = a[col][col];
        for c in col..9 {
            a[col][c] /= div;
        }
        for row in 0..8 {
            if row != col {
                let f = a[row][col];
                for c in col..9 {
                    a[row][c] -= f * a[col][c];
                }
            }
        }
    }
    let mut x = [0.0f64; 8];
    for i in 0..8 {
        x[i] = a[i][8];
    }
    Some(x)
}

/// Computes inverse projective 3x3 homography mapping destination UV `[0..1]^2` back into source UV `[0..1]^2`.
pub fn solve_homography_uv(dst_quad: [[f64; 2]; 4], src_quad: [[f64; 2]; 4]) -> Option<[f64; 9]> {
    let mut mat = [[0.0f64; 9]; 8];
    for i in 0..4 {
        let (x, y) = (dst_quad[i][0], dst_quad[i][1]);
        let (u, v) = (src_quad[i][0], src_quad[i][1]);
        mat[2 * i] = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, u];
        mat[2 * i + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y, v];
    }
    let h = solve_linear_8(mat)?;
    Some([h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1.0])
}

/// Projective 4-Corner Pin homography warp (top-left, top-right, bottom-left, bottom-right normalized).
pub fn corner_pin(
    src: &PixelBuffer,
    tl: [f32; 2],
    tr: [f32; 2],
    bl: [f32; 2],
    br: [f32; 2],
) -> PixelBuffer {
    if src.width == 0 || src.height == 0 {
        return src.clone();
    }
    let dst_quad = [
        [tl[0] as f64, tl[1] as f64],
        [tr[0] as f64, tr[1] as f64],
        [br[0] as f64, br[1] as f64],
        [bl[0] as f64, bl[1] as f64],
    ];
    let src_quad = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let Some(h) = solve_homography_uv(dst_quad, src_quad) else {
        return src.clone();
    };
    let w = src.width as usize;
    let wf = src.width.max(1) as f64;
    let hf = src.height.max(1) as f64;
    let mut out = PixelBuffer::new(src.width, src.height);

    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let v = (y as f64 + 0.5) / hf;
        for x in 0..w {
            let u = (x as f64 + 0.5) / wf;
            let denom = h[6] * u + h[7] * v + h[8];
            if denom.abs() > 1e-6 {
                let su = (h[0] * u + h[1] * v + h[2]) / denom;
                let sv = (h[3] * u + h[4] * v + h[5]) / denom;
                if (0.0..=1.0).contains(&su) && (0.0..=1.0).contains(&sv) {
                    row[x] = src.sample_bilinear((su * wf - 0.5) as f32, (sv * hf - 0.5) as f32, false);
                }
            }
        }
    });
    out
}

/// Displacement Map using secondary layer (or self) R/G/Luma channels.
pub fn displacement_map(
    src: &PixelBuffer,
    map_buf: &PixelBuffer,
    max_h_px: f32,
    max_v_px: f32,
    wrap_edges: bool,
) -> PixelBuffer {
    if src.width == 0 || src.height == 0 || (max_h_px.abs() < 0.05 && max_v_px.abs() < 0.05) {
        return src.clone();
    }
    let w = src.width as usize;
    let wf = src.width.max(1) as f32;
    let hf = src.height.max(1) as f32;
    let mut out = PixelBuffer::new(src.width, src.height);
    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let ny = y as f32 / hf;
        for x in 0..w {
            let nx = x as f32 / wf;
            let m = map_buf.sample_bilinear(nx * map_buf.width as f32, ny * map_buf.height as f32, true);
            let dh = (m[0] - 0.5) * 2.0 * max_h_px;
            let dv = (m[1] - 0.5) * 2.0 * max_v_px;
            let mut sx = x as f32 + dh;
            let mut sy = y as f32 + dv;
            if wrap_edges {
                sx = sx.rem_euclid(wf);
                sy = sy.rem_euclid(hf);
            }
            row[x] = src.sample_bilinear(sx, sy, !wrap_edges);
        }
    });
    out
}

/// Smooth bicubic Mesh / Bezier lattice warp over center pull + twist + edge bend.
pub fn mesh_warp(src: &PixelBuffer, center_pull: f32, edge_bend: f32, twist: f32) -> PixelBuffer {
    if src.width == 0 || src.height == 0 {
        return src.clone();
    }
    let w = src.width as usize;
    let wf = src.width.max(1) as f32;
    let hf = src.height.max(1) as f32;
    let mut out = PixelBuffer::new(src.width, src.height);
    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let ny = (y as f32 / hf) * 2.0 - 1.0;
        for x in 0..w {
            let nx = (x as f32 / wf) * 2.0 - 1.0;
            let r2 = (nx * nx + ny * ny).clamp(0.0, 2.0);
            let env = (1.0 - r2 * 0.5).max(0.0).powi(2);
            let scale = 1.0 + center_pull * env * 0.65;
            let ang = twist * 0.0174533 * env;
            let (sa, ca) = ang.sin_cos();
            let rx = (nx * ca - ny * sa) * scale;
            let ry = (nx * sa + ny * ca) * scale + edge_bend * (1.0 - nx * nx) * 0.35;
            let sx = ((rx + 1.0) * 0.5) * wf;
            let sy = ((ry + 1.0) * 0.5) * hf;
            row[x] = src.sample_bilinear(sx, sy, false);
        }
    });
    out
}

/// Interactive Liquify brush warp (`0=Push`, `1=Bloat`, `2=Pinch`, `3=Twirl`).
pub fn liquify_warp(
    src: &PixelBuffer,
    center: [f32; 2],
    radius_norm: f32,
    amount: f32,
    angle_deg: f32,
    mode: usize,
) -> PixelBuffer {
    if src.width == 0 || src.height == 0 || amount.abs() < 1e-4 {
        return src.clone();
    }
    let w = src.width as usize;
    let wf = src.width.max(1) as f32;
    let hf = src.height.max(1) as f32;
    let cx = center[0] * wf;
    let cy = center[1] * hf;
    let rmax = (radius_norm.clamp(0.02, 1.0) * wf.min(hf)).max(4.0);
    let (sa, ca) = angle_deg.to_radians().sin_cos();
    let mut out = PixelBuffer::new(src.width, src.height);

    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let d = (dx * dx + dy * dy).sqrt();
            if d >= rmax {
                row[x] = src.data[y * w + x];
            } else {
                let u = 1.0 - d / rmax;
                let wgt = u * u * (3.0 - 2.0 * u);
                let (sx, sy) = match mode {
                    1 => {
                        let s = 1.0 - amount.clamp(-0.9, 0.9) * wgt * 0.65;
                        (cx + dx * s, cy + dy * s)
                    }
                    2 => {
                        let s = 1.0 + amount.clamp(-0.9, 0.9) * wgt * 0.65;
                        (cx + dx * s, cy + dy * s)
                    }
                    3 => {
                        let a = amount * 2.5 * wgt;
                        let (tsa, tca) = a.sin_cos();
                        (cx + dx * tca - dy * tsa, cy + dx * tsa + dy * tca)
                    }
                    _ => {
                        let disp = amount * rmax * 0.65 * wgt;
                        (x as f32 - ca * disp, y as f32 - sa * disp)
                    }
                };
                row[x] = src.sample_bilinear(sx, sy, true);
            }
        }
    });
    out
}

// ============================================================================
// SPILL, MATTE, CALCULATIONS, HLS, CURVES, LIGHTNING & RADIO WAVES
// ============================================================================

/// Targeted green/blue/custom hue Spill Suppressor preserving foreground luminance.
pub fn advanced_spill_suppress(src: &PixelBuffer, key_rgb: [f32; 3], strength: f32, luma_restore: f32) -> PixelBuffer {
    let str_k = strength.clamp(0.0, 1.5);
    let green_dom = key_rgb[1] >= key_rgb[0] && key_rgb[1] >= key_rgb[2];
    let mut out = PixelBuffer::new(src.width, src.height);
    out.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
        let (mut rgb, a) = to_straight(p);
        let orig_lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
        if green_dom {
            let limit = 0.5 * (rgb[0] + rgb[2]);
            if rgb[1] > limit {
                rgb[1] = rgb[1] - (rgb[1] - limit) * str_k.min(1.0);
            }
        } else {
            let limit = 0.5 * (rgb[0] + rgb[1]);
            if rgb[2] > limit {
                rgb[2] = rgb[2] - (rgb[2] - limit) * str_k.min(1.0);
            }
        }
        let new_lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
        let boost = (orig_lum - new_lum) * luma_restore.clamp(0.0, 1.0);
        rgb = [(rgb[0] + boost).max(0.0), (rgb[1] + boost).max(0.0), (rgb[2] + boost).max(0.0)];
        *dst = to_premul(rgb, a);
    });
    out
}

/// Set Matte: replaces or intersects source alpha with a secondary layer's Alpha/Luma in premul-safe space.
pub fn set_matte(src: &PixelBuffer, matte: &PixelBuffer, use_luma: bool, invert: bool) -> PixelBuffer {
    let w = src.width as usize;
    let mut out = PixelBuffer::new(src.width, src.height);
    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let s = src.data[y * w + x];
            let (rgb, sa) = to_straight(s);
            let m = matte.sample_bilinear(
                x as f32 * matte.width as f32 / src.width.max(1) as f32,
                y as f32 * matte.height as f32 / src.height.max(1) as f32,
                true,
            );
            let mut ma = if use_luma {
                (0.2126 * m[0] + 0.7152 * m[1] + 0.0722 * m[2]).clamp(0.0, 1.0)
            } else {
                m[3].clamp(0.0, 1.0)
            };
            if invert {
                ma = 1.0 - ma;
            }
            row[x] = to_premul(rgb, (sa * ma).clamp(0.0, 1.0));
        }
    });
    out
}

/// Multi-input channel blend (`Calculations`).
pub fn calculations_blend(src: &PixelBuffer, second: &PixelBuffer, mode_idx: usize, opacity: f32) -> PixelBuffer {
    let mode = BlendMode::ALL.get(mode_idx).copied().unwrap_or(BlendMode::Normal);
    let op = opacity.clamp(0.0, 1.0);
    let w = src.width as usize;
    let mut out = PixelBuffer::new(src.width, src.height);
    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let bg = src.data[y * w + x];
            let fg = second.sample_bilinear(
                x as f32 * second.width as f32 / src.width.max(1) as f32,
                y as f32 * second.height as f32 / src.height.max(1) as f32,
                true,
            );
            row[x] = blend_pixel(bg, fg, op, mode, (y * w + x) as u32);
        }
    });
    out
}

/// True Color Balance (HLS): shifts Hue (deg), Lightness (-1..1), and Saturation (-1..1) in HSL space.
pub fn color_balance_hls(src: &PixelBuffer, hue_deg: f32, lightness: f32, saturation: f32) -> PixelBuffer {
    let mut out = PixelBuffer::new(src.width, src.height);
    out.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
        let (rgb, a) = to_straight(p);
        let mut hsl = rgb_to_hsl([rgb[0].clamp(0.0, 1.0), rgb[1].clamp(0.0, 1.0), rgb[2].clamp(0.0, 1.0)]);
        hsl[0] = (hsl[0] + hue_deg / 360.0).rem_euclid(1.0);
        hsl[1] = (hsl[1] * (1.0 + saturation)).clamp(0.0, 1.0);
        hsl[2] = (hsl[2] + lightness * 0.5).clamp(0.0, 1.0);
        let res = hsl_to_rgb(hsl);
        *dst = to_premul(res, a);
    });
    out
}

/// 5-point piecewise-smooth RGB master tonal curve effect (`Curves FX`).
pub fn curves_fx(src: &PixelBuffer, pts_y: [f32; 5]) -> PixelBuffer {
    let mut lut = [0.0f32; 257];
    for i in 0..=256 {
        let x = (i as f32 / 256.0) * 4.0;
        let idx = (x.floor() as usize).min(3);
        let f = x - idx as f32;
        let y0 = pts_y[idx.saturating_sub(1)];
        let y1 = pts_y[idx];
        let y2 = pts_y[idx + 1];
        let y3 = pts_y[(idx + 2).min(4)];
        let f2 = f * f;
        let f3 = f2 * f;
        let val = 0.5
            * ((2.0 * y1)
                + (-y0 + y2) * f
                + (2.0 * y0 - 5.0 * y1 + 4.0 * y2 - y3) * f2
                + (-y0 + 3.0 * y1 - 3.0 * y2 + y3) * f3);
        lut[i] = val.clamp(0.0, 1.0);
    }
    let mut out = PixelBuffer::new(src.width, src.height);
    out.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
        let (rgb, a) = to_straight(p);
        let mut r = [0.0f32; 3];
        for c in 0..3 {
            let pos = rgb[c].clamp(0.0, 1.0) * 256.0;
            let i0 = (pos.floor() as usize).min(255);
            let frac = pos - i0 as f32;
            r[c] = lut[i0] + (lut[i0 + 1] - lut[i0]) * frac;
        }
        *dst = to_premul(r, a);
    });
    out
}

/// Procedural branching plasma lightning generator (`Advanced Lightning`).
pub fn advanced_lightning(
    src: &PixelBuffer,
    origin: [f32; 2],
    target: [f32; 2],
    chaos: f32,
    core_radius_px: f32,
    glow_color: [f32; 4],
    seed: u32,
) -> PixelBuffer {
    if src.width == 0 || src.height == 0 {
        return src.clone();
    }
    let wf = src.width as f32;
    let hf = src.height as f32;
    let p0 = [origin[0] * wf, origin[1] * hf];
    let p1 = [target[0] * wf, target[1] * hf];

    // Recursive midpoint displacement (4 subdivisions = 16 main segments + forks)
    let mut segs: Vec<([f32; 2], [f32; 2], f32)> = vec![(p0, p1, 1.0)];
    let mut disp = chaos.clamp(5.0, 200.0);
    for pass in 0..4 {
        let mut next = Vec::with_capacity(segs.len() * 3);
        for (idx, &(a, b, w)) in segs.iter().enumerate() {
            let mut h = seed
                ^ ((pass as u32 + 1).wrapping_mul(0x9e37_79b9))
                ^ ((idx as u32).wrapping_mul(0x85eb_ca6b));
            h ^= h >> 16;
            h = h.wrapping_mul(0x7feb_352d);
            h ^= h >> 15;
            let r = ((h & 0xffff) as f32 / 65535.0) * 2.0 - 1.0;
            let dx = b[0] - a[0];
            let dy = b[1] - a[1];
            let len = (dx * dx + dy * dy).sqrt().max(1.0);
            let nx = -dy / len;
            let ny = dx / len;
            let mid = [0.5 * (a[0] + b[0]) + nx * r * disp, 0.5 * (a[1] + b[1]) + ny * r * disp];
            next.push((a, mid, w));
            next.push((mid, b, w));
            if w > 0.7 && pass < 2 && (h & 3) == 0 {
                let fork_end = [mid[0] + (dx * 0.4 - ny * disp * 1.3), mid[1] + (dy * 0.4 + nx * disp * 1.3)];
                next.push((mid, fork_end, 0.5));
            }
        }
        segs = next;
        disp *= 0.52;
    }

    let mut out = src.clone();
    let w = src.width as usize;
    let rad = core_radius_px.clamp(1.0, 20.0);
    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let py = y as f32;
        for x in 0..w {
            let px = x as f32;
            let mut best = 1e6_f32;
            let mut bw = 1.0f32;
            for &(a, b, weight) in &segs {
                let abx = b[0] - a[0];
                let aby = b[1] - a[1];
                let ab2 = (abx * abx + aby * aby).max(1.0);
                let t = (((px - a[0]) * abx + (py - a[1]) * aby) / ab2).clamp(0.0, 1.0);
                let dist = ((px - (a[0] + abx * t)).powi(2) + (py - (a[1] + aby * t)).powi(2)).sqrt();
                if dist / weight < best {
                    best = dist / weight;
                    bw = weight;
                }
            }
            let core = (1.0 - (best / rad)).clamp(0.0, 1.0).powi(2);
            let halo = (-best / (rad * 3.5)).exp() * 0.85 * bw;
            row[x][0] += (glow_color[0] * halo + core * 1.8) * glow_color[3];
            row[x][1] += (glow_color[1] * halo + core * 1.8) * glow_color[3];
            row[x][2] += (glow_color[2] * halo + core * 1.8) * glow_color[3];
            row[x][3] = row[x][3].max((halo + core).clamp(0.0, 1.0));
        }
    });
    out
}

/// Animated concentric expanding sonar / shockwave generator (`Radio Waves`).
pub fn radio_waves(
    src: &PixelBuffer,
    time_sec: f64,
    center: [f32; 2],
    frequency: f32,
    speed: f32,
    ring_width_px: f32,
    color: [f32; 4],
) -> PixelBuffer {
    if src.width == 0 || src.height == 0 {
        return src.clone();
    }
    let w = src.width as usize;
    let wf = src.width as f32;
    let hf = src.height as f32;
    let cx = center[0] * wf;
    let cy = center[1] * hf;
    let max_d = (wf * wf + hf * hf).sqrt() * 0.65;
    let spacing = (speed.max(20.0) / frequency.max(0.25)).clamp(12.0, 400.0);
    let phase = (time_sec.max(0.0) as f32) * speed;
    let half_w = (ring_width_px * 0.5).max(1.0);

    let mut out = src.clone();
    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let dy = y as f32 - cy;
        for x in 0..w {
            let dx = x as f32 - cx;
            let dist = (dx * dx + dy * dy).sqrt();
            if dist <= max_d {
                let wave_pos = (phase - dist).rem_euclid(spacing);
                let edge_dist = wave_pos.min(spacing - wave_pos);
                let ring = (1.0 - (edge_dist / half_w)).clamp(0.0, 1.0);
                if ring > 1e-3 && phase >= dist {
                    let fade = (1.0 - dist / max_d).clamp(0.0, 1.0) * color[3] * ring;
                    row[x][0] += color[0] * fade;
                    row[x][1] += color[1] * fade;
                    row[x][2] += color[2] * fade;
                    row[x][3] = row[x][3].max(fade).clamp(0.0, 1.0);
                }
            }
        }
    });
    out
}

/// Applies per-effect mask composite: blends filtered `effect_out` onto `orig_src` by `mask_matte` alpha.
pub fn apply_effect_mask(orig_src: &PixelBuffer, effect_out: &PixelBuffer, mask: &PixelBuffer) -> PixelBuffer {
    if orig_src.width != effect_out.width || orig_src.height != effect_out.height {
        return effect_out.clone();
    }
    let w = orig_src.width as usize;
    let mut out = PixelBuffer::new(orig_src.width, orig_src.height);
    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let m = mask.sample_bilinear(
                x as f32 * mask.width as f32 / orig_src.width.max(1) as f32,
                y as f32 * mask.height as f32 / orig_src.height.max(1) as f32,
                true,
            )[3]
            .clamp(0.0, 1.0);
            let a = orig_src.data[y * w + x];
            let b = effect_out.data[y * w + x];
            row[x] = [
                a[0] + (b[0] - a[0]) * m,
                a[1] + (b[1] - a[1]) * m,
                a[2] + (b[2] - a[2]) * m,
                a[3] + (b[3] - a[3]) * m,
            ];
        }
    });
    out
}

