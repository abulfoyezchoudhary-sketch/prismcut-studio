//! Multi-pass HDR Deep-Glow-inspired lighting engine:
//! 1. Soft-knee threshold extraction + linear exposure
//! 2. Karis-averaged anti-firefly first downsample
//! 3. Multi-resolution 13-tap downsample pyramid
//! 4. 3x3 bilinear tent upsample with octave falloff & spread
//! 5. Highlight preservation roll-off + linear additive/screen compositing
//! 6. Plus Film Halation, Volumetric Light Rays, and Light Sweep.

use prism_color::PixelBuffer;
use rayon::prelude::*;

#[derive(Debug, Clone, Copy)]
pub struct DeepGlowParams {
    pub threshold: f32,
    pub soft_knee: f32,
    pub exposure: f32,
    pub intensity: f32,
    pub radius_px: f32,
    pub spread: f32,
    pub saturation: f32,
    pub tint_color: [f32; 3],
    pub tint_mix: f32,
    pub highlight_preserve: f32,
    /// 0 = Add, 1 = Screen, 2 = Glow Only
    pub composite_mode: usize,
}

impl Default for DeepGlowParams {
    fn default() -> Self {
        Self {
            threshold: 0.45,
            soft_knee: 0.35,
            exposure: 1.35,
            intensity: 1.25,
            radius_px: 48.0,
            spread: 0.88,
            saturation: 1.15,
            tint_color: [1.0, 1.0, 1.0],
            tint_mix: 0.0,
            highlight_preserve: 0.35,
            composite_mode: 0,
        }
    }
}

#[inline]
fn luma(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

/// Quadratic soft-knee threshold extraction (Jimenez 2014).
#[inline]
fn soft_threshold_weight(br: f32, threshold: f32, soft_knee: f32) -> f32 {
    if br <= 1e-6 {
        return 0.0;
    }
    let knee = threshold * soft_knee.clamp(0.0, 1.0) + 1e-5;
    let soft = (br - threshold + knee).clamp(0.0, 2.0 * knee);
    let rq = (soft * soft) / (4.0 * knee);
    let contrib = rq.max(br - threshold);
    contrib / br
}

fn karis_downsample(src: &PixelBuffer) -> PixelBuffer {
    let nw = (src.width / 2).max(1);
    let nh = (src.height / 2).max(1);
    let mut out = PixelBuffer::new(nw, nh);
    out.data.par_chunks_exact_mut(nw as usize).enumerate().for_each(|(y, row)| {
        let sy = (y as i32) * 2;
        for x in 0..nw as usize {
            let sx = (x as i32) * 2;
            let s0 = src.get_zero(sx, sy);
            let s1 = src.get_zero(sx + 1, sy);
            let s2 = src.get_zero(sx, sy + 1);
            let s3 = src.get_zero(sx + 1, sy + 1);
            // Karis anti-firefly weight per tap
            let w0 = 1.0 / (1.0 + luma([s0[0], s0[1], s0[2]]));
            let w1 = 1.0 / (1.0 + luma([s1[0], s1[1], s1[2]]));
            let w2 = 1.0 / (1.0 + luma([s2[0], s2[1], s2[2]]));
            let w3 = 1.0 / (1.0 + luma([s3[0], s3[1], s3[2]]));
            let inv_w = 1.0 / (w0 + w1 + w2 + w3).max(1e-6);
            row[x] = [
                (s0[0] * w0 + s1[0] * w1 + s2[0] * w2 + s3[0] * w3) * inv_w,
                (s0[1] * w0 + s1[1] * w1 + s2[1] * w2 + s3[1] * w3) * inv_w,
                (s0[2] * w0 + s1[2] * w1 + s2[2] * w2 + s3[2] * w3) * inv_w,
                (s0[3] * w0 + s1[3] * w1 + s2[3] * w2 + s3[3] * w3) * inv_w,
            ];
        }
    });
    out
}

/// 13-tap box-tent downsample (Call of Duty / Jimenez SIGGRAPH 2014).
fn pyramid_downsample(src: &PixelBuffer) -> PixelBuffer {
    let nw = (src.width / 2).max(1);
    let nh = (src.height / 2).max(1);
    let mut out = PixelBuffer::new(nw, nh);
    out.data.par_chunks_exact_mut(nw as usize).enumerate().for_each(|(y, row)| {
        let fy = (y as f32 + 0.5) * 2.0;
        for x in 0..nw as usize {
            let fx = (x as f32 + 0.5) * 2.0;
            let a = src.sample_bilinear(fx - 2.0, fy - 2.0, true);
            let b = src.sample_bilinear(fx,       fy - 2.0, true);
            let c = src.sample_bilinear(fx + 2.0, fy - 2.0, true);
            let d = src.sample_bilinear(fx - 1.0, fy - 1.0, true);
            let e = src.sample_bilinear(fx + 1.0, fy - 1.0, true);
            let f = src.sample_bilinear(fx - 2.0, fy,       true);
            let g = src.sample_bilinear(fx,       fy,       true);
            let h = src.sample_bilinear(fx + 2.0, fy,       true);
            let i = src.sample_bilinear(fx - 1.0, fy + 1.0, true);
            let j = src.sample_bilinear(fx + 1.0, fy + 1.0, true);
            let k = src.sample_bilinear(fx - 2.0, fy + 2.0, true);
            let l = src.sample_bilinear(fx,       fy + 2.0, true);
            let m = src.sample_bilinear(fx + 2.0, fy + 2.0, true);

            let mut acc = [0.0f32; 4];
            for ch in 0..4 {
                acc[ch] = g[ch] * 0.125
                    + (a[ch] + c[ch] + k[ch] + m[ch]) * 0.03125
                    + (b[ch] + f[ch] + h[ch] + l[ch]) * 0.0625
                    + (d[ch] + e[ch] + i[ch] + j[ch]) * 0.125;
            }
            row[x] = acc;
        }
    });
    out
}

/// 9-tap tent upsample from `lo` onto `hi`'s resolution, blending with octave weights.
fn tent_upsample_accumulate(lo: &PixelBuffer, hi: &PixelBuffer, lo_weight: f32, hi_weight: f32, filter_radius: f32) -> PixelBuffer {
    let mut out = PixelBuffer::new(hi.width, hi.height);
    let sx = lo.width as f32 / hi.width.max(1) as f32;
    let sy = lo.height as f32 / hi.height.max(1) as f32;
    let r = filter_radius;

    out.data.par_chunks_exact_mut(hi.width as usize).enumerate().for_each(|(y, row)| {
        let ly = (y as f32 + 0.5) * sy - 0.5;
        for x in 0..hi.width as usize {
            let lx = (x as f32 + 0.5) * sx - 0.5;
            let p00 = lo.sample_bilinear(lx - r, ly - r, true);
            let p10 = lo.sample_bilinear(lx,     ly - r, true);
            let p20 = lo.sample_bilinear(lx + r, ly - r, true);
            let p01 = lo.sample_bilinear(lx - r, ly,     true);
            let p11 = lo.sample_bilinear(lx,     ly,     true);
            let p21 = lo.sample_bilinear(lx + r, ly,     true);
            let p02 = lo.sample_bilinear(lx - r, ly + r, true);
            let p12 = lo.sample_bilinear(lx,     ly + r, true);
            let p22 = lo.sample_bilinear(lx + r, ly + r, true);

            let base = hi.data[y * hi.width as usize + x];
            let mut res = [0.0f32; 4];
            for ch in 0..4 {
                let tent = (p00[ch] + p20[ch] + p02[ch] + p22[ch]
                    + 2.0 * (p10[ch] + p01[ch] + p21[ch] + p12[ch])
                    + 4.0 * p11[ch])
                    * (1.0 / 16.0);
                res[ch] = base[ch] * hi_weight + tent * lo_weight;
            }
            row[x] = res;
        }
    });
    out
}

pub fn apply_deep_glow(src: &PixelBuffer, params: &DeepGlowParams) -> PixelBuffer {
    if src.width == 0 || src.height == 0 || params.intensity <= 1e-5 {
        return if params.composite_mode == 2 {
            PixelBuffer::new(src.width, src.height)
        } else {
            src.clone()
        };
    }

    // 1. Soft-knee threshold extraction in linear light
    let mut pre = PixelBuffer::new(src.width, src.height);
    pre.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, p)| {
        let a = p[3].max(0.0);
        if a <= 1e-6 {
            *dst = [0.0; 4];
            return;
        }
        let rgb = [p[0].max(0.0), p[1].max(0.0), p[2].max(0.0)];
        let max_c = rgb[0].max(rgb[1]).max(rgb[2]);
        let br = 0.65 * luma(rgb) + 0.35 * max_c;
        let w = soft_threshold_weight(br, params.threshold, params.soft_knee) * params.exposure;
        let mut g_rgb = [rgb[0] * w, rgb[1] * w, rgb[2] * w];

        // Saturation adjust
        let gl = luma(g_rgb);
        g_rgb = [
            (gl + (g_rgb[0] - gl) * params.saturation).max(0.0),
            (gl + (g_rgb[1] - gl) * params.saturation).max(0.0),
            (gl + (g_rgb[2] - gl) * params.saturation).max(0.0),
        ];

        // Optional chromatic tint blending
        if params.tint_mix > 1e-5 {
            let energy = luma(g_rgb).max(g_rgb[0].max(g_rgb[1]).max(g_rgb[2]) * 0.5);
            let tinted = [
                params.tint_color[0] * energy,
                params.tint_color[1] * energy,
                params.tint_color[2] * energy,
            ];
            let m = params.tint_mix.clamp(0.0, 1.0);
            g_rgb = [
                g_rgb[0] * (1.0 - m) + tinted[0] * m,
                g_rgb[1] * (1.0 - m) + tinted[1] * m,
                g_rgb[2] * (1.0 - m) + tinted[2] * m,
            ];
        }

        *dst = [g_rgb[0], g_rgb[1], g_rgb[2], a];
    });

    // 2. Build multi-resolution mip pyramid (levels proportional to log2(radius))
    let max_levels = ((params.radius_px.max(2.0).log2().ceil() as usize) + 1).clamp(2, 7);
    let mut mips = Vec::with_capacity(max_levels);
    mips.push(pre);

    for i in 1..max_levels {
        let prev = mips.last().unwrap();
        if prev.width <= 2 && prev.height <= 2 {
            break;
        }
        let next = if i == 1 {
            karis_downsample(prev)
        } else {
            pyramid_downsample(prev)
        };
        mips.push(next);
    }

    // 3. Upsample & accumulate with octave falloff
    let filter_r = (0.85 + (params.radius_px / 64.0).clamp(0.0, 1.4)).min(2.2);
    let n = mips.len();
    let mut accum = mips[n - 1].clone();
    let mut weight_sum = params.spread.powi((n - 1) as i32);

    for k in (0..n - 1).rev() {
        let wk = params.spread.powi(k as i32);
        accum = tent_upsample_accumulate(&accum, &mips[k], 1.0, wk, filter_r);
        weight_sum += wk;
    }

    let norm = params.intensity / weight_sum.max(1e-5);
    let hp = params.highlight_preserve.clamp(0.0, 3.0);

    // 4. Final HDR composite
    let mut out = PixelBuffer::new(src.width, src.height);
    out.data.par_iter_mut()
        .zip(src.data.par_iter())
        .zip(accum.data.par_iter())
        .for_each(|((dst, s), g)| {
            let mut gr = (g[0] * norm).max(0.0);
            let mut gg = (g[1] * norm).max(0.0);
            let mut gb = (g[2] * norm).max(0.0);
            let ga = (g[3] * norm).clamp(0.0, 1.0);

            if hp > 1e-5 {
                gr = gr / (1.0 + hp * gr * 0.25);
                gg = gg / (1.0 + hp * gg * 0.25);
                gb = gb / (1.0 + hp * gb * 0.25);
            }

            *dst = match params.composite_mode {
                // Screen-style soft glow
                1 => [
                    1.0 - (1.0 - s[0].clamp(0.0, 1.0)) * (1.0 - gr.clamp(0.0, 1.0)),
                    1.0 - (1.0 - s[1].clamp(0.0, 1.0)) * (1.0 - gg.clamp(0.0, 1.0)),
                    1.0 - (1.0 - s[2].clamp(0.0, 1.0)) * (1.0 - gb.clamp(0.0, 1.0)),
                    s[3].max(ga * 0.5).clamp(0.0, 1.0),
                ],
                // Glow Only
                2 => [gr, gg, gb, ga.max(luma([gr, gg, gb]).clamp(0.0, 1.0))],
                // Default: Linear HDR Add
                _ => [
                    s[0] + gr,
                    s[1] + gg,
                    s[2] + gb,
                    s[3].max(ga * 0.35).clamp(0.0, 1.0),
                ],
            };
        });
    out
}

/// Film Halation: bright highlights scatter warm red-orange light into surrounding regions.
pub fn apply_halation(src: &PixelBuffer, threshold: f32, radius_px: f32, strength: f32) -> PixelBuffer {
    let params = DeepGlowParams {
        threshold,
        soft_knee: 0.25,
        exposure: 1.5,
        intensity: strength,
        radius_px,
        spread: 0.78,
        saturation: 1.4,
        tint_color: [1.0, 0.22, 0.04],
        tint_mix: 0.88,
        highlight_preserve: 0.4,
        composite_mode: 0,
    };
    apply_deep_glow(src, &params)
}

/// Volumetric radial Light Rays emanating from `center` (normalized 0..1).
pub fn apply_light_rays(
    src: &PixelBuffer,
    center: [f32; 2],
    threshold: f32,
    length: f32,
    brightness: f32,
    tint: [f32; 3],
) -> PixelBuffer {
    if src.width == 0 || src.height == 0 || brightness <= 1e-5 {
        return src.clone();
    }
    let samples = 24usize;
    let cx = center[0] * src.width as f32;
    let cy = center[1] * src.height as f32;
    let density = length.clamp(0.05, 1.5) / samples as f32;

    let mut out = PixelBuffer::new(src.width, src.height);
    out.data.par_chunks_exact_mut(src.width as usize).enumerate().for_each(|(y, row)| {
        for x in 0..src.width as usize {
            let s = src.data[y * src.width as usize + x];
            let dx = (cx - x as f32) * density;
            let dy = (cy - y as f32) * density;
            let mut sx = x as f32;
            let mut sy = y as f32;
            let mut decay = 1.0f32;
            let mut acc = [0.0f32; 3];
            for _ in 0..samples {
                let p = src.sample_bilinear(sx, sy, false);
                let w = soft_threshold_weight(luma([p[0], p[1], p[2]]), threshold, 0.2);
                acc[0] += p[0] * w * decay;
                acc[1] += p[1] * w * decay;
                acc[2] += p[2] * w * decay;
                sx += dx;
                sy += dy;
                decay *= 0.92;
            }
            let scale = brightness / samples as f32 * 1.8;
            row[x] = [
                s[0] + acc[0] * tint[0] * scale,
                s[1] + acc[1] * tint[1] * scale,
                s[2] + acc[2] * tint[2] * scale,
                s[3],
            ];
        }
    });
    out
}

/// Directional Light Sweep across layer bounds.
pub fn apply_light_sweep(
    src: &PixelBuffer,
    center: [f32; 2],
    angle_deg: f32,
    width_px: f32,
    intensity: f32,
    color: [f32; 3],
) -> PixelBuffer {
    if src.width == 0 || src.height == 0 {
        return src.clone();
    }
    let (s_ang, c_ang) = angle_deg.to_radians().sin_cos();
    let cx = center[0] * src.width as f32;
    let cy = center[1] * src.height as f32;
    let inv_w = 1.0 / width_px.max(2.0);

    let mut out = PixelBuffer::new(src.width, src.height);
    out.data.par_chunks_exact_mut(src.width as usize).enumerate().for_each(|(y, row)| {
        for x in 0..src.width as usize {
            let p = src.data[y * src.width as usize + x];
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let dist = (dx * c_ang + dy * s_ang).abs() * inv_w;
            let falloff = (1.0 - dist.clamp(0.0, 1.0)).powi(2) * intensity * p[3];
            row[x] = [
                p[0] + color[0] * falloff,
                p[1] + color[1] * falloff,
                p[2] + color[2] * falloff,
                p[3],
            ];
        }
    });
    out
}

