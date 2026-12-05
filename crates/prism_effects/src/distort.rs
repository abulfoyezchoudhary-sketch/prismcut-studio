//! Distortion, Warping, Chromatic Aberration, Glitch & Optical Lens effects.

use prism_color::PixelBuffer;
use prism_math::expr::value_noise_2d;
use rayon::prelude::*;

pub fn turbulent_displace(src: &PixelBuffer, amount: f32, size: f32, evolution_deg: f32, complexity: usize) -> PixelBuffer {
    if amount.abs() <= 0.1 || src.width == 0 || src.height == 0 {
        return src.clone();
    }
    let mut out = PixelBuffer::new(src.width, src.height);
    let w = src.width as usize;
    let inv_sz = 1.0 / size.max(4.0) as f64;
    let evo = evolution_deg as f64 * 0.015;
    let octs = complexity.clamp(1, 5);

    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let mut nx = 0.0f64;
            let mut ny = 0.0f64;
            let mut freq = inv_sz;
            let mut amp = 1.0f64;
            for _ in 0..octs {
                nx += value_noise_2d(x as f64 * freq + evo, y as f64 * freq) * amp;
                ny += value_noise_2d(x as f64 * freq + 47.3, y as f64 * freq + evo) * amp;
                freq *= 2.0;
                amp *= 0.5;
            }
            let sx = x as f32 + (nx as f32) * amount;
            let sy = y as f32 + (ny as f32) * amount;
            row[x] = src.sample_bilinear(sx, sy, true);
        }
    });
    out
}

pub fn wave_warp(src: &PixelBuffer, height_px: f32, width_px: f32, angle_deg: f32, phase_cycles: f32) -> PixelBuffer {
    if height_px.abs() <= 0.1 || src.width == 0 || src.height == 0 {
        return src.clone();
    }
    let (sa, ca) = angle_deg.to_radians().sin_cos();
    let k = std::f32::consts::TAU / width_px.max(4.0);
    let phase = phase_cycles * std::f32::consts::TAU;
    let mut out = PixelBuffer::new(src.width, src.height);
    let w = src.width as usize;

    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let proj = x as f32 * ca + y as f32 * sa;
            let disp = (proj * k + phase).sin() * height_px;
            let sx = x as f32 - sa * disp;
            let sy = y as f32 + ca * disp;
            row[x] = src.sample_bilinear(sx, sy, true);
        }
    });
    out
}

pub fn ripple(src: &PixelBuffer, center: [f32; 2], radius_px: f32, wavelength: f32, amplitude: f32, phase: f32) -> PixelBuffer {
    if amplitude.abs() <= 0.1 || src.width == 0 || src.height == 0 {
        return src.clone();
    }
    let cx = center[0] * src.width as f32;
    let cy = center[1] * src.height as f32;
    let k = std::f32::consts::TAU / wavelength.max(2.0);
    let mut out = PixelBuffer::new(src.width, src.height);
    let w = src.width as usize;

    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let dist = (dx * dx + dy * dy).sqrt();
            if dist < radius_px && dist > 1e-3 {
                let env = 1.0 - (dist / radius_px);
                let wave = (dist * k - phase * std::f32::consts::TAU).sin() * amplitude * env;
                let sx = x as f32 + (dx / dist) * wave;
                let sy = y as f32 + (dy / dist) * wave;
                row[x] = src.sample_bilinear(sx, sy, true);
            } else {
                row[x] = src.data[y * w + x];
            }
        }
    });
    out
}

pub fn bulge_pinch(src: &PixelBuffer, center: [f32; 2], radius_px: f32, strength: f32) -> PixelBuffer {
    if strength.abs() <= 1e-3 || src.width == 0 || src.height == 0 {
        return src.clone();
    }
    let cx = center[0] * src.width as f32;
    let cy = center[1] * src.height as f32;
    let rmax = radius_px.max(4.0);
    let mut out = PixelBuffer::new(src.width, src.height);
    let w = src.width as usize;

    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let dist = (dx * dx + dy * dy).sqrt();
            if dist < rmax && dist > 1e-4 {
                let u = dist / rmax;
                let factor = if strength >= 0.0 {
                    u.powf(strength * 1.5)
                } else {
                    1.0 / (1.0 - strength * (1.0 - u))
                };
                let scale = factor.clamp(0.05, 8.0);
                row[x] = src.sample_bilinear(cx + dx * scale, cy + dy * scale, true);
            } else {
                row[x] = src.data[y * w + x];
            }
        }
    });
    out
}

pub fn twirl(src: &PixelBuffer, center: [f32; 2], angle_deg: f32, radius_px: f32) -> PixelBuffer {
    if angle_deg.abs() <= 0.1 || src.width == 0 || src.height == 0 {
        return src.clone();
    }
    let cx = center[0] * src.width as f32;
    let cy = center[1] * src.height as f32;
    let max_r = radius_px.max(4.0);
    let max_rad = angle_deg.to_radians();
    let mut out = PixelBuffer::new(src.width, src.height);
    let w = src.width as usize;

    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let dist = (dx * dx + dy * dy).sqrt();
            if dist < max_r {
                let falloff = (1.0 - dist / max_r).powi(2);
                let (s, c) = (max_rad * falloff).sin_cos();
                row[x] = src.sample_bilinear(cx + dx * c - dy * s, cy + dx * s + dy * c, true);
            } else {
                row[x] = src.data[y * w + x];
            }
        }
    });
    out
}

pub fn lens_distortion(src: &PixelBuffer, k1: f32, k2: f32) -> PixelBuffer {
    if k1.abs() <= 1e-4 && k2.abs() <= 1e-4 {
        return src.clone();
    }
    let cx = src.width as f32 * 0.5;
    let cy = src.height as f32 * 0.5;
    let norm = cx.max(cy).max(1.0);
    let mut out = PixelBuffer::new(src.width, src.height);
    let w = src.width as usize;

    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let ny = (y as f32 - cy) / norm;
        for x in 0..w {
            let nx = (x as f32 - cx) / norm;
            let r2 = nx * nx + ny * ny;
            let f = 1.0 + k1 * r2 + k2 * r2 * r2;
            row[x] = src.sample_bilinear(cx + nx * f * norm, cy + ny * f * norm, false);
        }
    });
    out
}

pub fn chromatic_aberration(src: &PixelBuffer, dispersion_px: f32, center: [f32; 2]) -> PixelBuffer {
    if dispersion_px.abs() <= 0.1 || src.width == 0 || src.height == 0 {
        return src.clone();
    }
    let cx = center[0] * src.width as f32;
    let cy = center[1] * src.height as f32;
    let max_d = (cx * cx + cy * cy).sqrt().max(1.0);
    let mut out = PixelBuffer::new(src.width, src.height);
    let w = src.width as usize;

    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let r_norm = (dx * dx + dy * dy).sqrt() / max_d;
            let shift = dispersion_px * r_norm;
            let dir_x = if r_norm > 1e-5 { dx / (r_norm * max_d) } else { 0.0 };
            let dir_y = if r_norm > 1e-5 { dy / (r_norm * max_d) } else { 0.0 };
            let pr = src.sample_bilinear(x as f32 + dir_x * shift, y as f32 + dir_y * shift, true);
            let pg = src.data[y * w + x];
            let pb = src.sample_bilinear(x as f32 - dir_x * shift, y as f32 - dir_y * shift, true);
            row[x] = [pr[0], pg[1], pb[2], pg[3].max(pr[3]).max(pb[3])];
        }
    });
    out
}

pub fn rgb_split(src: &PixelBuffer, r_off: [f32; 2], b_off: [f32; 2]) -> PixelBuffer {
    let mut out = PixelBuffer::new(src.width, src.height);
    let w = src.width as usize;
    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let pr = src.sample_bilinear(x as f32 + r_off[0], y as f32 + r_off[1], true);
            let pg = src.data[y * w + x];
            let pb = src.sample_bilinear(x as f32 + b_off[0], y as f32 + b_off[1], true);
            row[x] = [pr[0], pg[1], pb[2], pg[3]];
        }
    });
    out
}

pub fn digital_glitch(src: &PixelBuffer, amount: f32, rgb_split_px: f32, seed: f32) -> PixelBuffer {
    if amount <= 1e-3 || src.width == 0 || src.height == 0 {
        return src.clone();
    }
    let mut out = PixelBuffer::new(src.width, src.height);
    let w = src.width as usize;
    let band_h = 12usize;
    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let band = (y / band_h) as f64;
        let n = value_noise_2d(band * 3.7, seed as f64 * 11.3);
        let shift = if n.abs() > 0.35 { (n as f32) * amount * 40.0 } else { 0.0 };
        for x in 0..w {
            let sx = (x as f32 + shift).rem_euclid(src.width as f32);
            let pr = src.sample_bilinear(sx + rgb_split_px, y as f32, true);
            let pg = src.sample_bilinear(sx, y as f32, true);
            let pb = src.sample_bilinear(sx - rgb_split_px, y as f32, true);
            row[x] = [pr[0], pg[1], pb[2], pg[3]];
        }
    });
    out
}

pub fn mirror_offset(src: &PixelBuffer, offset_x: f32, offset_y: f32, mirror_h: bool) -> PixelBuffer {
    let mut out = PixelBuffer::new(src.width, src.height);
    let w = src.width as usize;
    let wf = src.width.max(1) as f32;
    let hf = src.height.max(1) as f32;
    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let sy = (y as f32 - offset_y).rem_euclid(hf);
        for x in 0..w {
            let mut sx = (x as f32 - offset_x).rem_euclid(wf);
            if mirror_h && sx > wf * 0.5 {
                sx = wf - sx;
            }
            row[x] = src.sample_bilinear(sx, sy, true);
        }
    });
    out
}

