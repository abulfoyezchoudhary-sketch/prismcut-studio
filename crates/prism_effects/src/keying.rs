//! Conventional Chroma Keying, Spill Suppression, Luma Keying & Matte Choker (zero AI).

use prism_color::{linear_to_srgb, PixelBuffer};
use rayon::prelude::*;

pub fn chroma_key(
    src: &PixelBuffer,
    key_rgb: [f32; 3],
    tolerance: f32,
    softness: f32,
    spill_suppress: f32,
) -> PixelBuffer {
    let mut out = PixelBuffer::new(src.width, src.height);
    let key_srgb = [
        linear_to_srgb(key_rgb[0].clamp(0.0, 1.0)),
        linear_to_srgb(key_rgb[1].clamp(0.0, 1.0)),
        linear_to_srgb(key_rgb[2].clamp(0.0, 1.0)),
    ];
    let key_cb = -0.1687 * key_srgb[0] - 0.3313 * key_srgb[1] + 0.5 * key_srgb[2];
    let key_cr = 0.5 * key_srgb[0] - 0.4187 * key_srgb[1] - 0.0813 * key_srgb[2];
    let tol = tolerance.clamp(0.01, 1.0);
    let soft = softness.clamp(0.005, 0.8);
    let green_dominant = key_srgb[1] >= key_srgb[0] && key_srgb[1] >= key_srgb[2];

    out.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
        let a = p[3].clamp(0.0, 1.0);
        if a <= 1e-6 {
            *dst = [0.0; 4];
            return;
        }
        let inv_a = 1.0 / a;
        let r = p[0] * inv_a;
        let mut g = p[1] * inv_a;
        let mut b = p[2] * inv_a;

        let sr = linear_to_srgb(r.clamp(0.0, 1.0));
        let sg = linear_to_srgb(g.clamp(0.0, 1.0));
        let sb = linear_to_srgb(b.clamp(0.0, 1.0));
        let cb = -0.1687 * sr - 0.3313 * sg + 0.5 * sb;
        let cr = 0.5 * sr - 0.4187 * sg - 0.0813 * sb;
        let dist = ((cb - key_cb).powi(2) + (cr - key_cr).powi(2)).sqrt();

        let mask = if dist <= tol {
            0.0
        } else if dist >= tol + soft {
            1.0
        } else {
            let t = (dist - tol) / soft;
            t * t * (3.0 - 2.0 * t)
        };

        if spill_suppress > 1e-4 {
            if green_dominant {
                let avg_rb = 0.5 * (r + b);
                if g > avg_rb {
                    g = g * (1.0 - spill_suppress) + avg_rb * spill_suppress;
                }
            } else {
                let avg_rg = 0.5 * (r + g);
                if b > avg_rg {
                    b = b * (1.0 - spill_suppress) + avg_rg * spill_suppress;
                }
            }
        }

        let na = a * mask;
        *dst = [r * na, g * na, b * na, na];
    });
    out
}

pub fn luma_key(src: &PixelBuffer, threshold: f32, tolerance: f32, invert: bool) -> PixelBuffer {
    let mut out = PixelBuffer::new(src.width, src.height);
    let tol = tolerance.max(0.01);
    out.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
        let a = p[3].clamp(0.0, 1.0);
        if a <= 1e-6 {
            *dst = [0.0; 4];
            return;
        }
        let inv_a = 1.0 / a;
        let r = p[0] * inv_a;
        let g = p[1] * inv_a;
        let b = p[2] * inv_a;
        let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        let mut matte = ((luma - threshold) / tol).clamp(0.0, 1.0);
        if invert { matte = 1.0 - matte; }
        let na = a * matte;
        *dst = [r * na, g * na, b * na, na];
    });
    out
}

pub fn simple_choker(src: &PixelBuffer, choke_px: i32) -> PixelBuffer {
    if choke_px == 0 || src.width == 0 || src.height == 0 {
        return src.clone();
    }
    let rad = choke_px.abs().clamp(1, 16);
    let erode = choke_px > 0;
    let w = src.width as usize;
    let mut out = PixelBuffer::new(src.width, src.height);

    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let yi = y as i32;
        for x in 0..w {
            let xi = x as i32;
            let p = src.data[y * w + x];
            let mut ext_a = p[3];
            for dy in -rad..=rad {
                for dx in -rad..=rad {
                    if dx * dx + dy * dy <= rad * rad {
                        let na = src.get_clamped(xi + dx, yi + dy)[3];
                        ext_a = if erode { ext_a.min(na) } else { ext_a.max(na) };
                    }
                }
            }
            let scale = if p[3] > 1e-6 { ext_a / p[3] } else { 0.0 };
            row[x] = [p[0] * scale, p[1] * scale, p[2] * scale, ext_a];
        }
    });
    out
}

