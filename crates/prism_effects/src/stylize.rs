//! Noise, Grain, Stylize, Generate & Layer Style processors in linear-light f32.

use prism_color::{blend_pixel, linear_to_srgb, srgb_to_linear, BlendMode, PixelBuffer};
use prism_math::expr::value_noise_2d;
use rayon::prelude::*;

#[inline]
fn hash_u32(mut x: u32) -> f32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    (x as f32 / u32::MAX as f32) * 2.0 - 1.0
}

pub fn film_grain(src: &PixelBuffer, intensity: f32, size_px: f32, mono: bool, frame_seed: u32) -> PixelBuffer {
    if intensity <= 1e-4 || src.width == 0 || src.height == 0 {
        return src.clone();
    }
    let mut out = PixelBuffer::new(src.width, src.height);
    let w = src.width as usize;
    let inv_sz = 1.0 / size_px.max(1.0);
    let str_k = intensity * 0.15;

    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let gy = ((y as f32 * inv_sz).floor() as u32).wrapping_mul(19349663);
        for x in 0..w {
            let gx = ((x as f32 * inv_sz).floor() as u32).wrapping_mul(73856093);
            let seed = gx ^ gy ^ frame_seed.wrapping_mul(83492791);
            let p = src.data[y * w + x];
            let luma = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
            // Midtone-weighted film response
            let mid_w = 1.0 - (luma.clamp(0.0, 1.0) - 0.5).abs() * 1.3;
            let s = str_k * mid_w.max(0.2) * p[3];
            if mono {
                let n = hash_u32(seed) * s;
                row[x] = [(p[0] + n).max(0.0), (p[1] + n).max(0.0), (p[2] + n).max(0.0), p[3]];
            } else {
                let nr = hash_u32(seed) * s;
                let ng = hash_u32(seed ^ 0x9e37_79b9) * s;
                let nb = hash_u32(seed ^ 0x85eb_ca6b) * s;
                row[x] = [(p[0] + nr).max(0.0), (p[1] + ng).max(0.0), (p[2] + nb).max(0.0), p[3]];
            }
        }
    });
    out
}

pub fn fractal_noise(
    width: u32,
    height: u32,
    scale: f32,
    complexity: usize,
    contrast: f32,
    brightness: f32,
    evolution_deg: f32,
) -> PixelBuffer {
    let mut out = PixelBuffer::new(width, height);
    let w = width as usize;
    let inv_s = 1.0 / scale.max(4.0) as f64;
    let evo = evolution_deg as f64 * 0.02;
    let octs = complexity.clamp(1, 6);

    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let mut sum = 0.0f64;
            let mut norm = 0.0f64;
            let mut freq = inv_s;
            let mut amp = 1.0f64;
            for _ in 0..octs {
                sum += value_noise_2d(x as f64 * freq + evo, y as f64 * freq - evo) * amp;
                norm += amp;
                freq *= 2.0;
                amp *= 0.5;
            }
            let val = ((sum / norm.max(1e-6)) as f32 * 0.5 + 0.5 - 0.5) * contrast + 0.5 + brightness;
            let lin = srgb_to_linear(val.clamp(0.0, 1.0));
            row[x] = [lin, lin, lin, 1.0];
        }
    });
    out
}

pub fn posterize(src: &PixelBuffer, levels: f32) -> PixelBuffer {
    let n = levels.clamp(2.0, 64.0) - 1.0;
    let mut out = PixelBuffer::new(src.width, src.height);
    out.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
        let a = p[3].max(1e-6);
        let r = ((linear_to_srgb((p[0] / a).clamp(0.0, 1.0)) * n).round() / n).clamp(0.0, 1.0);
        let g = ((linear_to_srgb((p[1] / a).clamp(0.0, 1.0)) * n).round() / n).clamp(0.0, 1.0);
        let b = ((linear_to_srgb((p[2] / a).clamp(0.0, 1.0)) * n).round() / n).clamp(0.0, 1.0);
        *dst = [srgb_to_linear(r) * p[3], srgb_to_linear(g) * p[3], srgb_to_linear(b) * p[3], p[3]];
    });
    out
}

pub fn threshold_fx(src: &PixelBuffer, level: f32) -> PixelBuffer {
    let mut out = PixelBuffer::new(src.width, src.height);
    out.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
        let a = p[3].max(1e-6);
        let l = linear_to_srgb((0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]) / a);
        let v = if l >= level { 1.0 } else { 0.0 };
        *dst = [v * p[3], v * p[3], v * p[3], p[3]];
    });
    out
}

pub fn find_edges(src: &PixelBuffer, invert: bool, mix: f32) -> PixelBuffer {
    if src.width == 0 || src.height == 0 {
        return src.clone();
    }
    let mut out = PixelBuffer::new(src.width, src.height);
    let w = src.width as usize;
    let m = mix.clamp(0.0, 1.0);
    let lum_at = |x: i32, y: i32| -> f32 {
        let p = src.get_clamped(x, y);
        0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]
    };
    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let yi = y as i32;
        for x in 0..w {
            let xi = x as i32;
            let gx = -lum_at(xi - 1, yi - 1) + lum_at(xi + 1, yi - 1)
                - 2.0 * lum_at(xi - 1, yi) + 2.0 * lum_at(xi + 1, yi)
                - lum_at(xi - 1, yi + 1) + lum_at(xi + 1, yi + 1);
            let gy = -lum_at(xi - 1, yi - 1) - 2.0 * lum_at(xi, yi - 1) - lum_at(xi + 1, yi - 1)
                + lum_at(xi - 1, yi + 1) + 2.0 * lum_at(xi, yi + 1) + lum_at(xi + 1, yi + 1);
            let mut mag = (gx * gx + gy * gy).sqrt().clamp(0.0, 1.0);
            if invert { mag = 1.0 - mag; }
            let s = src.data[y * w + x];
            let e = srgb_to_linear(mag) * s[3];
            row[x] = [
                s[0] * (1.0 - m) + e * m,
                s[1] * (1.0 - m) + e * m,
                s[2] * (1.0 - m) + e * m,
                s[3],
            ];
        }
    });
    out
}

pub fn emboss(src: &PixelBuffer, angle_deg: f32, relief_px: f32, contrast: f32) -> PixelBuffer {
    let (s, c) = angle_deg.to_radians().sin_cos();
    let dx = c * relief_px.clamp(0.5, 10.0);
    let dy = s * relief_px.clamp(0.5, 10.0);
    let mut out = PixelBuffer::new(src.width, src.height);
    let w = src.width as usize;
    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let p1 = src.sample_bilinear(x as f32 + dx, y as f32 + dy, true);
            let p2 = src.sample_bilinear(x as f32 - dx, y as f32 - dy, true);
            let orig = src.data[y * w + x];
            row[x] = [
                (0.214 * orig[3] + (p1[0] - p2[0]) * contrast).max(0.0),
                (0.214 * orig[3] + (p1[1] - p2[1]) * contrast).max(0.0),
                (0.214 * orig[3] + (p1[2] - p2[2]) * contrast).max(0.0),
                orig[3],
            ];
        }
    });
    out
}

pub fn pixelate_mosaic(src: &PixelBuffer, block_w: u32, block_h: u32) -> PixelBuffer {
    let bw = block_w.max(1) as usize;
    let bh = block_h.max(1) as usize;
    if bw == 1 && bh == 1 {
        return src.clone();
    }
    let mut out = PixelBuffer::new(src.width, src.height);
    let w = src.width as usize;
    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let sy = ((y / bh) * bh + bh / 2).min(src.height.saturating_sub(1) as usize);
        for x in 0..w {
            let sx = ((x / bw) * bw + bw / 2).min(w.saturating_sub(1));
            row[x] = src.data[sy * w + sx];
        }
    });
    out
}

pub fn halftone(src: &PixelBuffer, dot_size: f32) -> PixelBuffer {
    let sz = dot_size.clamp(3.0, 64.0);
    let mut out = PixelBuffer::new(src.width, src.height);
    let w = src.width as usize;
    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let cy = ((y as f32 / sz).floor() + 0.5) * sz;
        for x in 0..w {
            let cx = ((x as f32 / sz).floor() + 0.5) * sz;
            let p = src.sample_bilinear(cx, cy, true);
            let luma = linear_to_srgb((0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]).clamp(0.0, 1.0));
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let dist = (dx * dx + dy * dy).sqrt() / (sz * 0.5);
            let on = if dist <= luma.sqrt() { 1.0 } else { 0.0 };
            row[x] = [p[0] * on, p[1] * on, p[2] * on, p[3]];
        }
    });
    out
}

pub fn vhs_crt(src: &PixelBuffer, scanline_strength: f32, chroma_bleed_px: f32, seed: f32) -> PixelBuffer {
    let mut out = PixelBuffer::new(src.width, src.height);
    let w = src.width as usize;
    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let scan = 1.0 - scanline_strength.clamp(0.0, 0.9) * if y % 2 == 0 { 0.0 } else { 1.0 };
        let jitter = (value_noise_2d(y as f64 * 0.35, seed as f64 * 9.0) as f32) * chroma_bleed_px * 0.5;
        for x in 0..w {
            let pr = src.sample_bilinear(x as f32 + chroma_bleed_px + jitter, y as f32, true);
            let pg = src.sample_bilinear(x as f32 + jitter, y as f32, true);
            let pb = src.sample_bilinear(x as f32 - chroma_bleed_px + jitter, y as f32, true);
            row[x] = [pr[0] * scan, pg[1] * scan, pb[2] * scan, pg[3]];
        }
    });
    out
}

pub fn generate_gradient_ramp(
    width: u32,
    height: u32,
    start: [f32; 2],
    end: [f32; 2],
    color_a: [f32; 4],
    color_b: [f32; 4],
    radial: bool,
) -> PixelBuffer {
    let mut out = PixelBuffer::new(width, height);
    let w = width as usize;
    let sx = start[0] * width as f32;
    let sy = start[1] * height as f32;
    let ex = end[0] * width as f32;
    let ey = end[1] * height as f32;
    let dx = ex - sx;
    let dy = ey - sy;
    let len2 = (dx * dx + dy * dy).max(1.0);
    let len = len2.sqrt();

    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let px = x as f32 - sx;
            let py = y as f32 - sy;
            let t = if radial {
                ((px * px + py * py).sqrt() / len).clamp(0.0, 1.0)
            } else {
                ((px * dx + py * dy) / len2).clamp(0.0, 1.0)
            };
            row[x] = [
                color_a[0] + (color_b[0] - color_a[0]) * t,
                color_a[1] + (color_b[1] - color_a[1]) * t,
                color_a[2] + (color_b[2] - color_a[2]) * t,
                color_a[3] + (color_b[3] - color_a[3]) * t,
            ];
        }
    });
    out
}

pub fn generate_four_color_gradient(
    width: u32,
    height: u32,
    c_tl: [f32; 4],
    c_tr: [f32; 4],
    c_bl: [f32; 4],
    c_br: [f32; 4],
) -> PixelBuffer {
    let mut out = PixelBuffer::new(width, height);
    let w = width.max(1) as usize;
    let inv_w = 1.0 / width.max(1) as f32;
    let inv_h = 1.0 / height.max(1) as f32;
    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let v = y as f32 * inv_h;
        for x in 0..w {
            let u = x as f32 * inv_w;
            let mut px = [0.0f32; 4];
            for ch in 0..4 {
                let top = c_tl[ch] + (c_tr[ch] - c_tl[ch]) * u;
                let bot = c_bl[ch] + (c_br[ch] - c_bl[ch]) * u;
                px[ch] = top + (bot - top) * v;
            }
            row[x] = px;
        }
    });
    out
}

pub fn generate_grid_checker(
    width: u32,
    height: u32,
    cell_px: f32,
    line_width: f32,
    color_a: [f32; 4],
    color_b: [f32; 4],
    is_grid: bool,
) -> PixelBuffer {
    let mut out = PixelBuffer::new(width, height);
    let w = width as usize;
    let csz = cell_px.max(4.0);
    let lw = line_width.max(1.0);
    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            if is_grid {
                let on_line = (x as f32 % csz) < lw || (y as f32 % csz) < lw;
                row[x] = if on_line { color_a } else { color_b };
            } else {
                let cx = (x as f32 / csz).floor() as i32;
                let cy = (y as f32 / csz).floor() as i32;
                row[x] = if (cx + cy) % 2 == 0 { color_a } else { color_b };
            }
        }
    });
    out
}

pub fn drop_shadow(
    src: &PixelBuffer,
    color: [f32; 3],
    opacity: f32,
    angle_deg: f32,
    distance_px: f32,
    softness_px: f32,
) -> PixelBuffer {
    let (s, c) = angle_deg.to_radians().sin_cos();
    let ox = c * distance_px;
    let oy = s * distance_px;
    let mut shadow = PixelBuffer::new(src.width, src.height);
    let w = src.width as usize;
    shadow.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let a = src.sample_bilinear(x as f32 - ox, y as f32 - oy, false)[3] * opacity.clamp(0.0, 1.0);
            row[x] = [color[0] * a, color[1] * a, color[2] * a, a];
        }
    });
    let blurred = crate::blur::gaussian_blur(&shadow, softness_px, softness_px, false);
    let mut out = blurred;
    out.data.par_iter_mut().zip(src.data.par_iter()).enumerate().for_each(|(i, (dst, &fg))| {
        *dst = blend_pixel(*dst, fg, 1.0, BlendMode::Normal, i as u32);
    });
    out
}

