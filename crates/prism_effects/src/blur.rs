//! Real multi-kernel Blur & Sharpen processors in linear-light f32.

use prism_color::PixelBuffer;
use rayon::prelude::*;

/// Fast separable Gaussian blur via 3-pass sliding box approximation or exact 1D Gaussian kernel.
pub fn gaussian_blur(src: &PixelBuffer, radius_x: f32, radius_y: f32, repeat_edge: bool) -> PixelBuffer {
    if src.width == 0 || src.height == 0 || (radius_x <= 0.1 && radius_y <= 0.1) {
        return src.clone();
    }
    let rx = radius_x.clamp(0.0, 200.0);
    let ry = radius_y.clamp(0.0, 200.0);

    let w = src.width as usize;
    let h = src.height as usize;

    let build_kernel = |r: f32| -> (i32, Vec<f32>) {
        if r <= 0.1 {
            return (0, vec![1.0]);
        }
        let half = (r * 2.0).ceil().clamp(1.0, 128.0) as i32;
        let sigma = (r * 0.5).max(0.35);
        let two_s2 = 2.0 * sigma * sigma;
        let mut k = Vec::with_capacity((half * 2 + 1) as usize);
        let mut sum = 0.0f32;
        for d in -half..=half {
            let v = (-(d * d) as f32 / two_s2).exp();
            k.push(v);
            sum += v;
        }
        let inv = 1.0 / sum.max(1e-6);
        for v in &mut k { *v *= inv; }
        (half, k)
    };

    let (hx, kx) = build_kernel(rx);
    let (hy, ky) = build_kernel(ry);

    let mut tmp = PixelBuffer::new(src.width, src.height);
    if hx == 0 {
        tmp.data.copy_from_slice(&src.data);
    } else {
        tmp.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
            let yi = y as i32;
            for x in 0..w {
                let xi = x as i32;
                let mut acc = [0.0f32; 4];
                for (ki, &wt) in kx.iter().enumerate() {
                    let sx = xi + (ki as i32 - hx);
                    let p = if repeat_edge { src.get_clamped(sx, yi) } else { src.get_zero(sx, yi) };
                    acc[0] += p[0] * wt;
                    acc[1] += p[1] * wt;
                    acc[2] += p[2] * wt;
                    acc[3] += p[3] * wt;
                }
                row[x] = acc;
            }
        });
    }

    if hy == 0 {
        return tmp;
    }

    let mut out = PixelBuffer::new(src.width, src.height);
    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let yi = y as i32;
        for x in 0..w {
            let xi = x as i32;
            let mut acc = [0.0f32; 4];
            for (ki, &wt) in ky.iter().enumerate() {
                let sy = yi + (ki as i32 - hy);
                let p = if repeat_edge { tmp.get_clamped(xi, sy) } else { tmp.get_zero(xi, sy) };
                acc[0] += p[0] * wt;
                acc[1] += p[1] * wt;
                acc[2] += p[2] * wt;
                acc[3] += p[3] * wt;
            }
            row[x] = acc;
        }
    });
    let _ = h;
    out
}

pub fn box_blur(src: &PixelBuffer, radius: i32, iterations: usize) -> PixelBuffer {
    if radius <= 0 || src.width == 0 || src.height == 0 {
        return src.clone();
    }
    let r = radius.clamp(1, 100);
    let w = src.width as usize;
    let iters = iterations.clamp(1, 5);
    let mut cur = src.clone();

    for _ in 0..iters {
        let mut hbuf = PixelBuffer::new(src.width, src.height);
        let inv = 1.0 / (2 * r + 1) as f32;
        hbuf.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
            let yi = y as i32;
            for x in 0..w {
                let xi = x as i32;
                let mut acc = [0.0f32; 4];
                for dx in -r..=r {
                    let p = cur.get_clamped(xi + dx, yi);
                    acc[0] += p[0];
                    acc[1] += p[1];
                    acc[2] += p[2];
                    acc[3] += p[3];
                }
                row[x] = [acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv];
            }
        });
        let mut vbuf = PixelBuffer::new(src.width, src.height);
        vbuf.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
            let yi = y as i32;
            for x in 0..w {
                let xi = x as i32;
                let mut acc = [0.0f32; 4];
                for dy in -r..=r {
                    let p = hbuf.get_clamped(xi, yi + dy);
                    acc[0] += p[0];
                    acc[1] += p[1];
                    acc[2] += p[2];
                    acc[3] += p[3];
                }
                row[x] = [acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv];
            }
        });
        cur = vbuf;
    }
    cur
}

pub fn directional_blur(src: &PixelBuffer, angle_deg: f32, length_px: f32) -> PixelBuffer {
    if length_px <= 0.25 || src.width == 0 || src.height == 0 {
        return src.clone();
    }
    let (s, c) = angle_deg.to_radians().sin_cos();
    let samples = (length_px.ceil() as usize).clamp(3, 49) | 1;
    let half = (samples / 2) as isize;
    let step = length_px / samples as f32;
    let inv = 1.0 / samples as f32;

    let mut out = PixelBuffer::new(src.width, src.height);
    let w = src.width as usize;
    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let mut acc = [0.0f32; 4];
            for i in -half..=half {
                let d = i as f32 * step;
                let p = src.sample_bilinear(x as f32 + c * d, y as f32 + s * d, true);
                acc[0] += p[0];
                acc[1] += p[1];
                acc[2] += p[2];
                acc[3] += p[3];
            }
            row[x] = [acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv];
        }
    });
    out
}

pub fn radial_zoom_blur(src: &PixelBuffer, center: [f32; 2], amount: f32, is_zoom: bool) -> PixelBuffer {
    if amount.abs() <= 0.1 || src.width == 0 || src.height == 0 {
        return src.clone();
    }
    let cx = center[0] * src.width as f32;
    let cy = center[1] * src.height as f32;
    let samples = 17usize;
    let inv = 1.0 / samples as f32;
    let strength = (amount * 0.01).clamp(-0.6, 0.6);

    let mut out = PixelBuffer::new(src.width, src.height);
    let w = src.width as usize;
    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let mut acc = [0.0f32; 4];
            for i in 0..samples {
                let t = (i as f32 / (samples - 1) as f32) - 0.5;
                let (sx, sy) = if is_zoom {
                    let s = 1.0 + t * strength;
                    (cx + dx * s, cy + dy * s)
                } else {
                    let ang = t * strength;
                    let (sa, ca) = ang.sin_cos();
                    (cx + dx * ca - dy * sa, cy + dx * sa + dy * ca)
                };
                let p = src.sample_bilinear(sx, sy, true);
                acc[0] += p[0];
                acc[1] += p[1];
                acc[2] += p[2];
                acc[3] += p[3];
            }
            row[x] = [acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv];
        }
    });
    out
}

pub fn bilateral_surface_blur(src: &PixelBuffer, radius: i32, threshold: f32) -> PixelBuffer {
    if radius <= 0 || src.width == 0 || src.height == 0 {
        return src.clone();
    }
    let r = radius.clamp(1, 8);
    let sigma_s = (r as f32 * 0.6).max(0.5);
    let sigma_c = threshold.clamp(0.01, 1.0);
    let inv_s2 = 1.0 / (2.0 * sigma_s * sigma_s);
    let inv_c2 = 1.0 / (2.0 * sigma_c * sigma_c);

    let mut out = PixelBuffer::new(src.width, src.height);
    let w = src.width as usize;
    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let yi = y as i32;
        for x in 0..w {
            let xi = x as i32;
            let c = src.get_clamped(xi, yi);
            let mut acc = [0.0f32; 4];
            let mut wsum = 0.0f32;
            for dy in -r..=r {
                for dx in -r..=r {
                    let p = src.get_clamped(xi + dx, yi + dy);
                    let ds = (dx * dx + dy * dy) as f32;
                    let dc = (p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2);
                    let wt = (-ds * inv_s2 - dc * inv_c2).exp();
                    acc[0] += p[0] * wt;
                    acc[1] += p[1] * wt;
                    acc[2] += p[2] * wt;
                    acc[3] += p[3] * wt;
                    wsum += wt;
                }
            }
            let inv = 1.0 / wsum.max(1e-6);
            row[x] = [acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv];
        }
    });
    out
}

pub fn channel_blur(src: &PixelBuffer, rr: f32, rg: f32, rb: f32, ra: f32) -> PixelBuffer {
    let br = if rr > 0.1 { Some(gaussian_blur(src, rr, rr, true)) } else { None };
    let bg = if rg > 0.1 { Some(gaussian_blur(src, rg, rg, true)) } else { None };
    let bb = if rb > 0.1 { Some(gaussian_blur(src, rb, rb, true)) } else { None };
    let ba = if ra > 0.1 { Some(gaussian_blur(src, ra, ra, true)) } else { None };
    let mut out = src.clone();
    for i in 0..out.data.len() {
        if let Some(ref b) = br { out.data[i][0] = b.data[i][0]; }
        if let Some(ref b) = bg { out.data[i][1] = b.data[i][1]; }
        if let Some(ref b) = bb { out.data[i][2] = b.data[i][2]; }
        if let Some(ref b) = ba { out.data[i][3] = b.data[i][3]; }
    }
    out
}

pub fn unsharp_mask(src: &PixelBuffer, amount: f32, radius: f32, threshold: f32) -> PixelBuffer {
    if amount.abs() <= 1e-4 {
        return src.clone();
    }
    let blurred = gaussian_blur(src, radius.max(0.5), radius.max(0.5), true);
    let mut out = PixelBuffer::new(src.width, src.height);
    let gain = amount / 100.0;
    out.data.par_iter_mut()
        .zip(src.data.par_iter())
        .zip(blurred.data.par_iter())
        .for_each(|((dst, s), b)| {
            let mut res = *s;
            for ch in 0..3 {
                let diff = s[ch] - b[ch];
                if diff.abs() >= threshold {
                    res[ch] = (s[ch] + diff * gain).max(0.0);
                }
            }
            *dst = res;
        });
    out
}

pub fn high_pass(src: &PixelBuffer, radius: f32) -> PixelBuffer {
    let blurred = gaussian_blur(src, radius.max(0.5), radius.max(0.5), true);
    let mut out = PixelBuffer::new(src.width, src.height);
    out.data.par_iter_mut()
        .zip(src.data.par_iter())
        .zip(blurred.data.par_iter())
        .for_each(|((dst, s), b)| {
            let a = s[3];
            *dst = [
                (0.214 * a + (s[0] - b[0])).clamp(0.0, a.max(1.0)),
                (0.214 * a + (s[1] - b[1])).clamp(0.0, a.max(1.0)),
                (0.214 * a + (s[2] - b[2])).clamp(0.0, a.max(1.0)),
                a,
            ];
        });
    out
}

