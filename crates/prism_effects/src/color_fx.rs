//! Color Correction & Grading processors operating on linear-light f32 PixelBuffers.

use prism_color::{linear_to_srgb, srgb_to_linear, CubeLut, PixelBuffer};
use rayon::prelude::*;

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

pub fn brightness_contrast(src: &PixelBuffer, brightness: f32, contrast: f32) -> PixelBuffer {
    let mut out = PixelBuffer::new(src.width, src.height);
    let b_off = brightness / 100.0;
    let c_fac = if contrast >= 0.0 {
        1.0 + contrast / 50.0
    } else {
        (1.0 + contrast / 100.0).max(0.0)
    };
    out.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
        let (rgb, a) = to_straight(p);
        let mut r = [0.0f32; 3];
        for ch in 0..3 {
            let s = linear_to_srgb(rgb[ch].max(0.0));
            let adj = ((s - 0.5) * c_fac + 0.5 + b_off).clamp(0.0, 2.0);
            r[ch] = srgb_to_linear(adj);
        }
        *dst = to_premul(r, a);
    });
    out
}

pub fn exposure_gamma_offset(src: &PixelBuffer, exposure_ev: f32, offset: f32, gamma: f32) -> PixelBuffer {
    let mut out = PixelBuffer::new(src.width, src.height);
    let mul = 2.0f32.powf(exposure_ev);
    let inv_gamma = 1.0 / gamma.clamp(0.1, 5.0);
    out.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
        let (rgb, a) = to_straight(p);
        let r = [
            ((rgb[0] * mul + offset).max(0.0)).powf(inv_gamma),
            ((rgb[1] * mul + offset).max(0.0)).powf(inv_gamma),
            ((rgb[2] * mul + offset).max(0.0)).powf(inv_gamma),
        ];
        *dst = to_premul(r, a);
    });
    out
}

/// DaVinci Resolve-style Lift / Gamma / Gain / Offset primary grading + Contrast & Pivot.
pub fn primary_wheels(
    src: &PixelBuffer,
    lift: [f32; 3],
    gamma: [f32; 3],
    gain: [f32; 3],
    offset: [f32; 3],
    contrast: f32,
    pivot: f32,
    saturation: f32,
) -> PixelBuffer {
    let mut out = PixelBuffer::new(src.width, src.height);
    out.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
        let (rgb, a) = to_straight(p);
        let mut c = [0.0f32; 3];
        for ch in 0..3 {
            // Gain & Lift in linear/display-normalized space
            let x = rgb[ch] * gain[ch] + lift[ch] * (1.0 - rgb[ch].clamp(0.0, 1.0)) + offset[ch];
            let g = gamma[ch].clamp(0.2, 4.0);
            let mut v = x.max(0.0).powf(1.0 / g);
            // Contrast around pivot
            v = ((v - pivot) * contrast + pivot).max(0.0);
            c[ch] = v;
        }
        let luma = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        c[0] = (luma + (c[0] - luma) * saturation).max(0.0);
        c[1] = (luma + (c[1] - luma) * saturation).max(0.0);
        c[2] = (luma + (c[2] - luma) * saturation).max(0.0);
        *dst = to_premul(c, a);
    });
    out
}

pub fn levels_adjust(
    src: &PixelBuffer,
    in_black: f32,
    in_white: f32,
    gamma: f32,
    out_black: f32,
    out_white: f32,
) -> PixelBuffer {
    let mut out = PixelBuffer::new(src.width, src.height);
    let span = (in_white - in_black).max(1e-4);
    let inv_g = 1.0 / gamma.clamp(0.1, 6.0);
    out.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
        let (rgb, a) = to_straight(p);
        let mut r = [0.0f32; 3];
        for ch in 0..3 {
            let s = linear_to_srgb(rgb[ch].max(0.0));
            let n = ((s - in_black) / span).clamp(0.0, 1.0).powf(inv_g);
            let o = (out_black + n * (out_white - out_black)).clamp(0.0, 1.0);
            r[ch] = srgb_to_linear(o);
        }
        *dst = to_premul(r, a);
    });
    out
}

pub fn rgb_to_hsl(rgb: [f32; 3]) -> [f32; 3] {
    let max = rgb[0].max(rgb[1]).max(rgb[2]);
    let min = rgb[0].min(rgb[1]).min(rgb[2]);
    let l = 0.5 * (max + min);
    let d = max - min;
    if d <= 1e-6 {
        return [0.0, 0.0, l];
    }
    let s = if l > 0.5 { d / (2.0 - max - min).max(1e-6) } else { d / (max + min).max(1e-6) };
    let mut h = if (max - rgb[0]).abs() < 1e-6 {
        (rgb[1] - rgb[2]) / d + if rgb[1] < rgb[2] { 6.0 } else { 0.0 }
    } else if (max - rgb[1]).abs() < 1e-6 {
        (rgb[2] - rgb[0]) / d + 2.0
    } else {
        (rgb[0] - rgb[1]) / d + 4.0
    };
    h /= 6.0;
    [h, s, l]
}

pub fn hsl_to_rgb(hsl: [f32; 3]) -> [f32; 3] {
    let (h, s, l) = (hsl[0].rem_euclid(1.0), hsl[1].clamp(0.0, 1.0), hsl[2].clamp(0.0, 1.0));
    if s <= 1e-6 {
        return [l, l, l];
    }
    let q = if l < 0.5 { l * (1.0 + s) } else { l + s - l * s };
    let p = 2.0 * l - q;
    let hue2rgb = |t: f32| -> f32 {
        let t = t.rem_euclid(1.0);
        if t < 1.0 / 6.0 { return p + (q - p) * 6.0 * t; }
        if t < 0.5 { return q; }
        if t < 2.0 / 3.0 { return p + (q - p) * (2.0 / 3.0 - t) * 6.0; }
        p
    };
    [hue2rgb(h + 1.0 / 3.0), hue2rgb(h), hue2rgb(h - 1.0 / 3.0)]
}

pub fn hue_saturation(src: &PixelBuffer, hue_deg: f32, sat_offset: f32, light_offset: f32) -> PixelBuffer {
    let mut out = PixelBuffer::new(src.width, src.height);
    let dh = hue_deg / 360.0;
    let ds = sat_offset / 100.0;
    let dl = light_offset / 100.0;
    out.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
        let (rgb, a) = to_straight(p);
        let srgb = [
            linear_to_srgb(rgb[0].max(0.0)).clamp(0.0, 1.0),
            linear_to_srgb(rgb[1].max(0.0)).clamp(0.0, 1.0),
            linear_to_srgb(rgb[2].max(0.0)).clamp(0.0, 1.0),
        ];
        let mut hsl = rgb_to_hsl(srgb);
        hsl[0] += dh;
        hsl[1] = (hsl[1] * (1.0 + ds)).clamp(0.0, 1.0);
        hsl[2] = (hsl[2] + dl).clamp(0.0, 1.0);
        let adj = hsl_to_rgb(hsl);
        *dst = to_premul([srgb_to_linear(adj[0]), srgb_to_linear(adj[1]), srgb_to_linear(adj[2])], a);
    });
    out
}

pub fn white_balance(src: &PixelBuffer, temperature: f32, tint: f32) -> PixelBuffer {
    let mut out = PixelBuffer::new(src.width, src.height);
    let r_gain = (1.0 + temperature * 0.45 + tint * 0.15).max(0.1);
    let g_gain = (1.0 - tint * 0.35).max(0.1);
    let b_gain = (1.0 - temperature * 0.45 + tint * 0.15).max(0.1);
    out.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
        *dst = [p[0] * r_gain, p[1] * g_gain, p[2] * b_gain, p[3]];
    });
    out
}

pub fn vibrance(src: &PixelBuffer, amount: f32) -> PixelBuffer {
    let mut out = PixelBuffer::new(src.width, src.height);
    let amt = amount / 100.0;
    out.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
        let (rgb, a) = to_straight(p);
        let avg = (rgb[0] + rgb[1] + rgb[2]) / 3.0;
        let max_c = rgb[0].max(rgb[1]).max(rgb[2]);
        let factor = amt * (1.0 - (max_c - avg).clamp(0.0, 1.0) * 2.0);
        let r = [
            (rgb[0] + (rgb[0] - max_c) * (-factor)).max(0.0),
            (rgb[1] + (rgb[1] - max_c) * (-factor)).max(0.0),
            (rgb[2] + (rgb[2] - max_c) * (-factor)).max(0.0),
        ];
        *dst = to_premul(r, a);
    });
    out
}

pub fn tint_duotone(src: &PixelBuffer, dark: [f32; 3], light: [f32; 3], amount: f32) -> PixelBuffer {
    let mut out = PixelBuffer::new(src.width, src.height);
    let m = amount.clamp(0.0, 1.0);
    out.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
        let (rgb, a) = to_straight(p);
        let l = (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]).clamp(0.0, 1.0);
        let t = [
            dark[0] + (light[0] - dark[0]) * l,
            dark[1] + (light[1] - dark[1]) * l,
            dark[2] + (light[2] - dark[2]) * l,
        ];
        *dst = to_premul([
            rgb[0] * (1.0 - m) + t[0] * m,
            rgb[1] * (1.0 - m) + t[1] * m,
            rgb[2] * (1.0 - m) + t[2] * m,
        ], a);
    });
    out
}

pub fn vignette(src: &PixelBuffer, amount: f32, midpoint: f32, feather: f32) -> PixelBuffer {
    if src.width == 0 || src.height == 0 {
        return src.clone();
    }
    let mut out = PixelBuffer::new(src.width, src.height);
    let w = src.width as usize;
    let inv_w = 2.0 / src.width as f32;
    let inv_h = 2.0 / src.height as f32;
    let mid = midpoint.clamp(0.05, 1.5);
    let feath = feather.clamp(0.05, 1.5);

    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let ny = y as f32 * inv_h - 1.0;
        for x in 0..w {
            let nx = x as f32 * inv_w - 1.0;
            let dist = (nx * nx + ny * ny).sqrt();
            let t = ((dist - mid) / feath).clamp(0.0, 1.0);
            let smooth = t * t * (3.0 - 2.0 * t);
            let scale = (1.0 - smooth * amount).max(0.0);
            let p = src.data[y * w + x];
            row[x] = [p[0] * scale, p[1] * scale, p[2] * scale, p[3]];
        }
    });
    out
}

pub fn apply_lut(src: &PixelBuffer, lut: &CubeLut, intensity: f32) -> PixelBuffer {
    let mut out = PixelBuffer::new(src.width, src.height);
    let m = intensity.clamp(0.0, 1.0);
    out.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
        let (rgb, a) = to_straight(p);
        let srgb = [
            linear_to_srgb(rgb[0].max(0.0)),
            linear_to_srgb(rgb[1].max(0.0)),
            linear_to_srgb(rgb[2].max(0.0)),
        ];
        let mapped = lut.sample(srgb);
        let lin_mapped = [
            srgb_to_linear(mapped[0]),
            srgb_to_linear(mapped[1]),
            srgb_to_linear(mapped[2]),
        ];
        *dst = to_premul([
            rgb[0] * (1.0 - m) + lin_mapped[0] * m,
            rgb[1] * (1.0 - m) + lin_mapped[1] * m,
            rgb[2] * (1.0 - m) + lin_mapped[2] * m,
        ], a);
    });
    out
}

pub fn invert_colors(src: &PixelBuffer, include_alpha: bool) -> PixelBuffer {
    let mut out = PixelBuffer::new(src.width, src.height);
    out.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
        let (rgb, a) = to_straight(p);
        let na = if include_alpha { 1.0 - a } else { a };
        *dst = to_premul([
            (1.0 - rgb[0]).clamp(0.0, 1.0),
            (1.0 - rgb[1]).clamp(0.0, 1.0),
            (1.0 - rgb[2]).clamp(0.0, 1.0),
        ], na);
    });
    out
}

