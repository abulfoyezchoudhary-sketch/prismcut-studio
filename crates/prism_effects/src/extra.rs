//! Extended Effects & Layer Styles Kernels (Blur/Bokeh/Sharpen, Color/Channel,
//! Distortion, Keying/Spill, Noise/Film Damage, Stylize/Kuwahara/Cel,
//! Layer Styles, Perspective, Time, and Procedural Generators).

use crate::blur::gaussian_blur;
use crate::color_fx::{hsl_to_rgb, rgb_to_hsl};
use prism_color::{blend_pixel, linear_to_srgb, srgb_to_linear, BlendMode, PixelBuffer};
use prism_math::expr::value_noise_2d;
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

#[inline]
fn hash_u32(mut x: u32) -> f32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    (x as f32 / u32::MAX as f32) * 2.0 - 1.0
}

// ============================================================================
// GLOW & OPTICAL LIGHTING
// ============================================================================

/// Optical Lens Flare: bright source core + horizontal anamorphic streak + chromatic ghosts.
pub fn optical_lens_flare(
    src: &PixelBuffer,
    center: [f32; 2],
    brightness: f32,
    streak_length: f32,
    tint: [f32; 3],
    ghost_intensity: f32,
) -> PixelBuffer {
    if src.width == 0 || src.height == 0 || brightness <= 1e-4 {
        return src.clone();
    }
    let w = src.width as usize;
    let wf = src.width as f32;
    let hf = src.height as f32;
    let cx = center[0] * wf;
    let cy = center[1] * hf;
    let axis_x = wf * 0.5 - cx;
    let axis_y = hf * 0.5 - cy;
    let core_r = wf.min(hf) * 0.14;
    let streak_w = (streak_length.clamp(0.05, 2.0) * wf * 0.55).max(8.0);
    let streak_h = (wf.min(hf) * 0.012).max(2.0);

    // Ghost positions along optical axis through screen center
    let ghosts: [(f32, f32, [f32; 3]); 4] = [
        (0.45, core_r * 0.42, [0.2, 0.7, 1.0]),
        (0.95, core_r * 0.65, [0.95, 0.35, 0.75]),
        (1.45, core_r * 0.30, [0.3, 1.0, 0.65]),
        (1.85, core_r * 0.85, [1.0, 0.6, 0.2]),
    ];

    let mut out = PixelBuffer::new(src.width, src.height);
    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let yf = y as f32;
        for x in 0..w {
            let xf = x as f32;
            let s = src.data[y * w + x];
            let dx = xf - cx;
            let dy = yf - cy;
            let d = (dx * dx + dy * dy).sqrt();

            // Core sunburst + halo
            let core = (-d / (core_r * 0.22).max(1.0)).exp() * 1.4
                + (-d / (core_r * 1.1).max(1.0)).exp() * 0.45;
            let ang = dy.atan2(dx);
            let rays = ((ang * 6.0).cos().abs().powi(6) * 0.35 + 0.65)
                * (-d / (core_r * 1.5).max(1.0)).exp();

            // Anamorphic horizontal streak
            let sx = (dx.abs() / streak_w).clamp(0.0, 4.0);
            let sy = (dy.abs() / streak_h).clamp(0.0, 8.0);
            let streak = (-sx * 1.6).exp() * (-sy * sy * 0.8).exp() * 0.9;

            let mut fr = (core + rays + streak) * tint[0] * brightness;
            let mut fg = (core + rays + streak) * tint[1] * brightness;
            let mut fb = (core + rays + streak) * tint[2] * brightness;

            // Chromatic iris ghosts
            if ghost_intensity > 1e-4 {
                for &(t_pos, rad, gcol) in &ghosts {
                    let gx = cx + axis_x * t_pos;
                    let gy = cy + axis_y * t_pos;
                    let gd = ((xf - gx).powi(2) + (yf - gy).powi(2)).sqrt();
                    if gd < rad * 1.15 {
                        let ring = (gd / rad.max(1.0)).clamp(0.0, 1.15);
                        let shell = (1.0 - (ring - 0.8).abs() * 2.4).clamp(0.0, 1.0) * 0.35
                            + (1.0 - ring.clamp(0.0, 1.0)) * 0.14;
                        let g_w = shell * ghost_intensity * brightness;
                        fr += gcol[0] * g_w;
                        fg += gcol[1] * g_w;
                        fb += gcol[2] * g_w;
                    }
                }
            }

            row[x] = [s[0] + fr, s[1] + fg, s[2] + fb, s[3].max(0.0)];
        }
    });
    out
}

/// Procedural film Light Leak using smooth multi-octave warm flares along frame edges.
pub fn procedural_light_leak(
    src: &PixelBuffer,
    intensity: f32,
    warmth: f32,
    edge_spread: f32,
    seed: f32,
) -> PixelBuffer {
    if src.width == 0 || src.height == 0 || intensity <= 1e-4 {
        return src.clone();
    }
    let w = src.width as usize;
    let wf = src.width.max(1) as f32;
    let hf = src.height.max(1) as f32;
    let spread = edge_spread.clamp(0.1, 1.5);
    let warm_col = [1.0, 0.42 + warmth * 0.35, 0.08 + (1.0 - warmth) * 0.35];
    let cool_accent = [0.95, 0.18, 0.32];

    let mut out = PixelBuffer::new(src.width, src.height);
    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let ny = y as f32 / hf;
        for x in 0..w {
            let nx = x as f32 / wf;
            let edge_d = nx.min(1.0 - nx).min(ny * 1.4).min((1.0 - ny) * 1.4);
            let edge_mask = (1.0 - (edge_d / (0.45 * spread)).clamp(0.0, 1.0)).powi(2);
            let n1 = (value_noise_2d(nx as f64 * 2.8 + seed as f64, ny as f64 * 2.1) as f32) * 0.5 + 0.5;
            let n2 = (value_noise_2d(nx as f64 * 5.2 - seed as f64 * 0.7, ny as f64 * 4.5) as f32) * 0.5 + 0.5;
            let leak = (edge_mask * 0.7 + n1 * 0.3) * (n1 * 0.65 + n2 * 0.35) * intensity;
            let s = src.data[y * w + x];
            let mix = n2;
            let lr = (warm_col[0] * (1.0 - mix) + cool_accent[0] * mix) * leak;
            let lg = (warm_col[1] * (1.0 - mix) + cool_accent[1] * mix) * leak;
            let lb = (warm_col[2] * (1.0 - mix) + cool_accent[2] * mix) * leak;
            row[x] = [
                1.0 - (1.0 - s[0].clamp(0.0, 1.0)) * (1.0 - lr.clamp(0.0, 1.0)),
                1.0 - (1.0 - s[1].clamp(0.0, 1.0)) * (1.0 - lg.clamp(0.0, 1.0)),
                1.0 - (1.0 - s[2].clamp(0.0, 1.0)) * (1.0 - lb.clamp(0.0, 1.0)),
                s[3],
            ];
        }
    });
    out
}

/// Edge-isolated Neon Glow (Sobel edge energy fed into Deep Glow).
pub fn edge_glow(src: &PixelBuffer, sensitivity: f32, radius_px: f32, intensity: f32, color: [f32; 3]) -> PixelBuffer {
    if src.width == 0 || src.height == 0 || intensity <= 1e-4 {
        return src.clone();
    }
    let edges = crate::stylize::find_edges(src, false, 1.0);
    let mut tinted = PixelBuffer::new(src.width, src.height);
    for (dst, p) in tinted.data.iter_mut().zip(edges.data.iter()) {
        let m = ((0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]) * sensitivity).clamp(0.0, 4.0);
        *dst = [color[0] * m, color[1] * m, color[2] * m, p[3]];
    }
    let glow = gaussian_blur(&tinted, radius_px.max(1.0), radius_px.max(1.0), true);
    let mut out = src.clone();
    for (d, g) in out.data.iter_mut().zip(glow.data.iter()) {
        d[0] += g[0] * intensity;
        d[1] += g[1] * intensity;
        d[2] += g[2] * intensity;
    }
    out
}

/// Optical Black-Pro-Mist style highlight diffusion.
pub fn pro_diffusion(src: &PixelBuffer, mist_strength: f32, radius_px: f32, contrast_preserve: f32) -> PixelBuffer {
    if src.width == 0 || src.height == 0 || mist_strength <= 1e-4 {
        return src.clone();
    }
    let blurred = gaussian_blur(src, radius_px.max(2.0), radius_px.max(2.0), true);
    let k = mist_strength.clamp(0.0, 1.5);
    let cp = contrast_preserve.clamp(0.0, 1.0);
    let mut out = PixelBuffer::new(src.width, src.height);
    out.data.par_iter_mut().zip(src.data.par_iter()).zip(blurred.data.par_iter()).for_each(|((dst, s), b)| {
        let luma = (0.2126 * b[0] + 0.7152 * b[1] + 0.0722 * b[2]).clamp(0.0, 2.0);
        let soft_w = k * (0.35 + 0.65 * luma) * (1.0 - cp * 0.4);
        *dst = [
            s[0] * (1.0 - soft_w * 0.35) + b[0] * soft_w,
            s[1] * (1.0 - soft_w * 0.35) + b[1] * soft_w,
            s[2] * (1.0 - soft_w * 0.35) + b[2] * soft_w,
            s[3],
        ];
    });
    out
}

/// Light Wrap: wraps ambient bright edge glow inward across semi-transparent edges.
pub fn light_wrap(src: &PixelBuffer, wrap_width_px: f32, intensity: f32, tint: [f32; 3]) -> PixelBuffer {
    if src.width == 0 || src.height == 0 || intensity <= 1e-4 {
        return src.clone();
    }
    let mut inv_alpha = PixelBuffer::new(src.width, src.height);
    for (dst, s) in inv_alpha.data.iter_mut().zip(src.data.iter()) {
        let ia = (1.0 - s[3]).clamp(0.0, 1.0);
        *dst = [tint[0] * ia, tint[1] * ia, tint[2] * ia, 1.0];
    }
    let blurred = gaussian_blur(&inv_alpha, wrap_width_px.max(1.0), wrap_width_px.max(1.0), false);
    let mut out = src.clone();
    for (dst, (s, b)) in out.data.iter_mut().zip(src.data.iter().zip(blurred.data.iter())) {
        let inside = s[3].clamp(0.0, 1.0);
        dst[0] += b[0] * inside * intensity;
        dst[1] += b[1] * inside * intensity;
        dst[2] += b[2] * inside * intensity;
    }
    out
}

// ============================================================================
// BLUR & SHARPEN EXTENSIONS
// ============================================================================

/// Camera Lens Bokeh Blur with circular/polygonal iris & specular highlight boost.
pub fn lens_bokeh_blur(src: &PixelBuffer, radius_px: f32, blades: usize, specular_boost: f32) -> PixelBuffer {
    if radius_px <= 0.4 || src.width == 0 || src.height == 0 {
        return src.clone();
    }
    let r = radius_px.clamp(1.0, 24.0);
    let ri = r.ceil() as i32;
    let sides = blades.clamp(3, 16) as f32;
    let boost = specular_boost.clamp(0.0, 4.0);
    // Precompute bokeh kernel offsets inside N-gon iris
    let step = if ri > 10 { 2 } else { 1 };
    let mut offsets = Vec::new();
    for dy in (-ri..=ri).step_by(step) {
        for dx in (-ri..=ri).step_by(step) {
            let fx = dx as f32;
            let fy = dy as f32;
            let dist = (fx * fx + fy * fy).sqrt();
            let ang = fy.atan2(fx);
            let sector = std::f32::consts::TAU / sides;
            let poly_r = r * (sector * 0.5).cos()
                / ((ang.rem_euclid(sector) - sector * 0.5).cos()).max(0.2);
            if dist <= poly_r {
                offsets.push((dx, dy));
            }
        }
    }
    if offsets.is_empty() {
        offsets.push((0, 0));
    }

    let w = src.width as usize;
    let mut out = PixelBuffer::new(src.width, src.height);
    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let yi = y as i32;
        for x in 0..w {
            let xi = x as i32;
            let mut acc = [0.0f32; 4];
            let mut wsum = 0.0f32;
            for &(dx, dy) in &offsets {
                let p = src.get_clamped(xi + dx, yi + dy);
                let luma = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
                let wt = 1.0 + (luma - 0.5).max(0.0) * boost * 3.0;
                acc[0] += p[0] * wt;
                acc[1] += p[1] * wt;
                acc[2] += p[2] * wt;
                acc[3] += p[3] * wt;
                wsum += wt;
            }
            let inv = 1.0 / wsum.max(1e-6);
            row[x] = [acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv];
        }
    });
    out
}

/// Variable / Compound Blur driven by luminance gradient (edges or brightness map).
pub fn compound_variable_blur(src: &PixelBuffer, max_radius_px: f32, invert_map: bool) -> PixelBuffer {
    if max_radius_px <= 0.3 || src.width == 0 || src.height == 0 {
        return src.clone();
    }
    let half = gaussian_blur(src, max_radius_px * 0.5, max_radius_px * 0.5, true);
    let full = gaussian_blur(src, max_radius_px, max_radius_px, true);
    let mut out = PixelBuffer::new(src.width, src.height);
    out.data.par_iter_mut().enumerate().for_each(|(i, dst)| {
        let s = src.data[i];
        let mut t = (0.2126 * s[0] + 0.7152 * s[1] + 0.0722 * s[2]).clamp(0.0, 1.0);
        if invert_map {
            t = 1.0 - t;
        }
        let h = half.data[i];
        let f = full.data[i];
        if t < 0.5 {
            let u = t * 2.0;
            *dst = [
                s[0] + (h[0] - s[0]) * u,
                s[1] + (h[1] - s[1]) * u,
                s[2] + (h[2] - s[2]) * u,
                s[3] + (h[3] - s[3]) * u,
            ];
        } else {
            let u = (t - 0.5) * 2.0;
            *dst = [
                h[0] + (f[0] - h[0]) * u,
                h[1] + (f[1] - h[1]) * u,
                h[2] + (f[2] - h[2]) * u,
                h[3] + (f[3] - h[3]) * u,
            ];
        }
    });
    out
}

/// Basic 3x3 sharpening convolution (straight-alpha safe).
pub fn sharpen_basic(src: &PixelBuffer, amount: f32) -> PixelBuffer {
    if amount.abs() <= 1e-4 || src.width == 0 || src.height == 0 {
        return src.clone();
    }
    let k = amount.clamp(0.0, 4.0);
    let w = src.width as usize;
    let mut out = PixelBuffer::new(src.width, src.height);
    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let yi = y as i32;
        for x in 0..w {
            let xi = x as i32;
            let c = src.get_clamped(xi, yi);
            let a = c[3].clamp(0.0, 1.0);
            if a <= 1e-6 {
                row[x] = [0.0; 4];
                continue;
            }
            let (sc, _) = to_straight(c);
            let (sn, _) = to_straight(src.get_clamped(xi, yi - 1));
            let (ss, _) = to_straight(src.get_clamped(xi, yi + 1));
            let (sl, _) = to_straight(src.get_clamped(xi - 1, yi));
            let (sr, _) = to_straight(src.get_clamped(xi + 1, yi));
            let avg = [
                0.25 * (sn[0] + ss[0] + sl[0] + sr[0]),
                0.25 * (sn[1] + ss[1] + sl[1] + sr[1]),
                0.25 * (sn[2] + ss[2] + sl[2] + sr[2]),
            ];
            let res = [
                (sc[0] + (sc[0] - avg[0]) * k).max(0.0),
                (sc[1] + (sc[1] - avg[1]) * k).max(0.0),
                (sc[2] + (sc[2] - avg[2]) * k).max(0.0),
            ];
            row[x] = to_premul(res, a);
        }
    });
    out
}

/// Detail / Clarity local micro-contrast enhancement (straight-alpha safe).
pub fn detail_enhance(src: &PixelBuffer, clarity: f32, radius_px: f32) -> PixelBuffer {
    if clarity.abs() <= 1e-4 || src.width == 0 || src.height == 0 {
        return src.clone();
    }
    let low = gaussian_blur(src, radius_px.clamp(2.0, 48.0), radius_px.clamp(2.0, 48.0), true);
    let k = clarity.clamp(-1.0, 2.0);
    let mut out = PixelBuffer::new(src.width, src.height);
    out.data.par_iter_mut().zip(src.data.par_iter()).zip(low.data.par_iter()).for_each(|((dst, &s), &b)| {
        let (sc, a) = to_straight(s);
        let (sb, _) = to_straight(b);
        let res = [
            (sc[0] + (sc[0] - sb[0]) * k).max(0.0),
            (sc[1] + (sc[1] - sb[1]) * k).max(0.0),
            (sc[2] + (sc[2] - sb[2]) * k).max(0.0),
        ];
        *dst = to_premul(res, a);
    });
    out
}

// ============================================================================
// COLOR CORRECTION EXTENSIONS
// ============================================================================

/// Shadows / Midtones / Highlights RGB Color Balance.
pub fn color_balance_smh(
    src: &PixelBuffer,
    shadows: [f32; 3],
    midtones: [f32; 3],
    highlights: [f32; 3],
) -> PixelBuffer {
    let mut out = PixelBuffer::new(src.width, src.height);
    out.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
        let (rgb, a) = to_straight(p);
        let lum = (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]).clamp(0.0, 1.0);
        let sw = (1.0 - lum * 2.0).clamp(0.0, 1.0);
        let hw = ((lum - 0.5) * 2.0).clamp(0.0, 1.0);
        let mw = (1.0 - sw - hw).clamp(0.0, 1.0);
        let mut r = [0.0f32; 3];
        for ch in 0..3 {
            let delta = shadows[ch] * sw + midtones[ch] * mw + highlights[ch] * hw;
            r[ch] = (rgb[ch] + delta * 0.4).max(0.0);
        }
        *dst = to_premul(r, a);
    });
    out
}

/// 3x3 RGB Channel Mixer.
pub fn channel_mixer(src: &PixelBuffer, red_row: [f32; 3], green_row: [f32; 3], blue_row: [f32; 3]) -> PixelBuffer {
    let mut out = PixelBuffer::new(src.width, src.height);
    out.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
        let (rgb, a) = to_straight(p);
        let r = (rgb[0] * red_row[0] + rgb[1] * red_row[1] + rgb[2] * red_row[2]).max(0.0);
        let g = (rgb[0] * green_row[0] + rgb[1] * green_row[1] + rgb[2] * green_row[2]).max(0.0);
        let b = (rgb[0] * blue_row[0] + rgb[1] * blue_row[1] + rgb[2] * blue_row[2]).max(0.0);
        *dst = to_premul([r, g, b], a);
    });
    out
}

/// 3-stop Tritone luminance remap.
pub fn tritone_map(src: &PixelBuffer, shadow: [f32; 3], mid: [f32; 3], highlight: [f32; 3], blend: f32) -> PixelBuffer {
    let mut out = PixelBuffer::new(src.width, src.height);
    let m = blend.clamp(0.0, 1.0);
    out.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
        let (rgb, a) = to_straight(p);
        let l = linear_to_srgb((0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]).clamp(0.0, 1.0));
        let mapped = if l < 0.5 {
            let u = l * 2.0;
            [
                shadow[0] + (mid[0] - shadow[0]) * u,
                shadow[1] + (mid[1] - shadow[1]) * u,
                shadow[2] + (mid[2] - shadow[2]) * u,
            ]
        } else {
            let u = (l - 0.5) * 2.0;
            [
                mid[0] + (highlight[0] - mid[0]) * u,
                mid[1] + (highlight[1] - mid[1]) * u,
                mid[2] + (highlight[2] - mid[2]) * u,
            ]
        };
        *dst = to_premul([
            rgb[0] * (1.0 - m) + mapped[0] * m,
            rgb[1] * (1.0 - m) + mapped[1] * m,
            rgb[2] * (1.0 - m) + mapped[2] * m,
        ], a);
    });
    out
}

/// Selective Color Hue Range isolation + Hue/Saturation shift.
pub fn selective_color(
    src: &PixelBuffer,
    target_hue_deg: f32,
    hue_range_deg: f32,
    hue_shift_deg: f32,
    sat_boost: f32,
) -> PixelBuffer {
    let mut out = PixelBuffer::new(src.width, src.height);
    let target = (target_hue_deg / 360.0).rem_euclid(1.0);
    let half_w = (hue_range_deg.clamp(5.0, 180.0) / 360.0) * 0.5;
    let d_hue = hue_shift_deg / 360.0;
    out.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
        let (rgb, a) = to_straight(p);
        let srgb = [
            linear_to_srgb(rgb[0].clamp(0.0, 1.0)),
            linear_to_srgb(rgb[1].clamp(0.0, 1.0)),
            linear_to_srgb(rgb[2].clamp(0.0, 1.0)),
        ];
        let mut hsl = rgb_to_hsl(srgb);
        let dist = ((hsl[0] - target + 0.5).rem_euclid(1.0) - 0.5).abs();
        if dist < half_w && hsl[1] > 0.05 {
            let wt = 1.0 - dist / half_w;
            hsl[0] += d_hue * wt;
            hsl[1] = (hsl[1] * (1.0 + sat_boost * wt)).clamp(0.0, 1.0);
            let adj = hsl_to_rgb(hsl);
            *dst = to_premul([srgb_to_linear(adj[0]), srgb_to_linear(adj[1]), srgb_to_linear(adj[2])], a);
        } else {
            *dst = p;
        }
    });
    out
}

/// Shadow lift & Highlight compression recovery.
pub fn shadows_highlights(src: &PixelBuffer, shadow_lift: f32, highlight_recover: f32) -> PixelBuffer {
    let mut out = PixelBuffer::new(src.width, src.height);
    out.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
        let (rgb, a) = to_straight(p);
        let l = (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]).clamp(0.0, 2.0);
        let sh_w = (1.0 - l.clamp(0.0, 1.0)).powi(2) * shadow_lift;
        let hi_w = l.clamp(0.0, 1.0).powi(2) * highlight_recover;
        let gain = (1.0 + sh_w * 1.4 - hi_w * 0.45).max(0.05);
        *dst = to_premul([rgb[0] * gain, rgb[1] * gain, rgb[2] * gain], a);
    });
    out
}

/// Monochrome B&W conversion with per-channel RGB weighting.
pub fn monochrome_bw(src: &PixelBuffer, weights: [f32; 3], contrast: f32) -> PixelBuffer {
    let mut out = PixelBuffer::new(src.width, src.height);
    let wsum = (weights[0] + weights[1] + weights[2]).abs().max(1e-4);
    out.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
        let (rgb, a) = to_straight(p);
        let g = ((rgb[0] * weights[0] + rgb[1] * weights[1] + rgb[2] * weights[2]) / wsum).max(0.0);
        let c = ((g - 0.18) * contrast + 0.18).max(0.0);
        *dst = to_premul([c, c, c], a);
    });
    out
}

/// Film Look Emulation (S-curve contrast + split-toned cool shadows / warm highlights).
pub fn film_look_emulation(src: &PixelBuffer, strength: f32, warmth: f32) -> PixelBuffer {
    let mut out = PixelBuffer::new(src.width, src.height);
    let st = strength.clamp(0.0, 1.5);
    out.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
        let (rgb, a) = to_straight(p);
        let mut r = [0.0f32; 3];
        for ch in 0..3 {
            let s = linear_to_srgb(rgb[ch].clamp(0.0, 1.0));
            let sc = s * s * (3.0 - 2.0 * s);
            let adj = s + (sc - s) * (0.45 * st);
            r[ch] = srgb_to_linear(adj.clamp(0.0, 1.0));
        }
        let l = (0.2126 * r[0] + 0.7152 * r[1] + 0.0722 * r[2]).clamp(0.0, 1.0);
        let cool = (1.0 - l) * 0.03 * st;
        let warm = l * 0.06 * st * (0.5 + warmth * 0.5);
        r[0] = (r[0] + warm - cool * 0.4).max(0.0);
        r[1] = (r[1] + warm * 0.35 + cool * 0.25).max(0.0);
        r[2] = (r[2] + cool - warm * 0.35).max(0.0);
        *dst = to_premul(r, a);
    });
    out
}

// ============================================================================
// DISTORTION & CHANNEL EXTENSIONS
// ============================================================================

/// Spherical glass-globe refraction warp.
pub fn spherize(src: &PixelBuffer, center: [f32; 2], radius_px: f32, amount: f32) -> PixelBuffer {
    if amount.abs() <= 1e-3 || src.width == 0 || src.height == 0 {
        return src.clone();
    }
    let cx = center[0] * src.width as f32;
    let cy = center[1] * src.height as f32;
    let rmax = radius_px.max(4.0);
    let k = amount.clamp(-1.0, 1.0);
    let w = src.width as usize;
    let mut out = PixelBuffer::new(src.width, src.height);
    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let r = (dx * dx + dy * dy).sqrt();
            if r < rmax && r > 1e-4 {
                let u = r / rmax;
                let z = (1.0 - u * u).max(0.0).sqrt();
                let factor = if k >= 0.0 {
                    1.0 - k * z * 0.65
                } else {
                    1.0 + (-k) * (1.0 - z) * 0.85
                };
                row[x] = src.sample_bilinear(cx + dx * factor, cy + dy * factor, true);
            } else {
                row[x] = src.data[y * w + x];
            }
        }
    });
    out
}

/// Polar Coordinates warp (`to_polar = true`: Rect -> Polar; `false`: Polar -> Rect).
pub fn polar_coordinates(src: &PixelBuffer, interpolation: f32, to_polar: bool) -> PixelBuffer {
    let t = interpolation.clamp(0.0, 1.0);
    if t <= 1e-4 || src.width == 0 || src.height == 0 {
        return src.clone();
    }
    let w = src.width as usize;
    let wf = src.width.max(1) as f32;
    let hf = src.height.max(1) as f32;
    let cx = wf * 0.5;
    let cy = hf * 0.5;
    let max_r = cx.min(cy).max(1.0);
    let mut out = PixelBuffer::new(src.width, src.height);
    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let xf = x as f32;
            let yf = y as f32;
            let (px, py) = if to_polar {
                let dx = xf - cx;
                let dy = yf - cy;
                let ang = (dy.atan2(dx) + std::f32::consts::PI) / std::f32::consts::TAU;
                let rad = ((dx * dx + dy * dy).sqrt() / max_r).clamp(0.0, 1.0);
                (ang * (wf - 1.0), rad * (hf - 1.0))
            } else {
                let ang = (xf / wf) * std::f32::consts::TAU - std::f32::consts::PI;
                let rad = (yf / hf) * max_r;
                (cx + ang.cos() * rad, cy + ang.sin() * rad)
            };
            let sx = xf + (px - xf) * t;
            let sy = yf + (py - yf) * t;
            row[x] = src.sample_bilinear(sx, sy, true);
        }
    });
    out
}

/// 2D Affine / Perspective Tilt transform FX.
pub fn transform_2d(
    src: &PixelBuffer,
    offset_px: [f32; 2],
    scale_pct: f32,
    rotation_deg: f32,
    opacity: f32,
) -> PixelBuffer {
    let w = src.width as usize;
    let wf = src.width as f32;
    let hf = src.height as f32;
    let cx = wf * 0.5;
    let cy = hf * 0.5;
    let sc = (scale_pct / 100.0).max(0.02);
    let inv_sc = 1.0 / sc;
    let (s, c) = (-rotation_deg).to_radians().sin_cos();
    let op = opacity.clamp(0.0, 1.0);
    let mut out = PixelBuffer::new(src.width, src.height);
    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let dy = y as f32 - (cy + offset_px[1]);
        for x in 0..w {
            let dx = x as f32 - (cx + offset_px[0]);
            let rx = (dx * c - dy * s) * inv_sc + cx;
            let ry = (dx * s + dy * c) * inv_sc + cy;
            let p = src.sample_bilinear(rx, ry, false);
            row[x] = [p[0] * op, p[1] * op, p[2] * op, p[3] * op];
        }
    });
    out
}

/// Deterministic Camera Shake using smooth low-frequency value noise over `time_sec`.
pub fn camera_shake(src: &PixelBuffer, time_sec: f64, frequency: f32, amplitude_px: f32, rot_deg: f32) -> PixelBuffer {
    if amplitude_px.abs() <= 1e-2 && rot_deg.abs() <= 1e-2 {
        return src.clone();
    }
    let t = time_sec * frequency.max(0.1) as f64;
    let dx = (value_noise_2d(t, 11.7) as f32) * amplitude_px;
    let dy = (value_noise_2d(t, 53.1) as f32) * amplitude_px;
    let ang = (value_noise_2d(t, 97.3) as f32) * rot_deg;
    transform_2d(src, [dx, dy], 104.0, ang, 1.0)
}

/// Remove Black / Unmult (alpha derived from pixel max luminance, strictly premultiplied).
pub fn unmult_alpha(src: &PixelBuffer, softness: f32) -> PixelBuffer {
    let mut out = PixelBuffer::new(src.width, src.height);
    let soft = softness.clamp(0.1, 4.0);
    out.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
        let (rgb, a) = to_straight(p);
        let max_c = rgb[0].max(rgb[1]).max(rgb[2]).clamp(0.0, 1.0);
        let na = (max_c.powf(1.0 / soft) * a).clamp(0.0, 1.0);
        *dst = to_premul(rgb, na);
    });
    out
}

/// Channel swizzle (0=R, 1=G, 2=B, 3=A, 4=Luma, 5=Full), strictly premultiplied.
pub fn set_channels(src: &PixelBuffer, r_src: usize, g_src: usize, b_src: usize, a_src: usize) -> PixelBuffer {
    let mut out = PixelBuffer::new(src.width, src.height);
    let pick = |rgb: [f32; 3], a: f32, ch: usize| -> f32 {
        match ch {
            0 => rgb[0],
            1 => rgb[1],
            2 => rgb[2],
            3 => a,
            4 => 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2],
            _ => 1.0,
        }
    };
    out.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
        let (rgb, a) = to_straight(p);
        let na = pick(rgb, a, a_src).clamp(0.0, 1.0);
        let nr = pick(rgb, a, r_src).max(0.0);
        let ng = pick(rgb, a, g_src).max(0.0);
        let nb = pick(rgb, a, b_src).max(0.0);
        *dst = to_premul([nr, ng, nb], na);
    });
    out
}

// ============================================================================
// STYLIZE, NOISE & LAYER STYLES EXTENSIONS
// ============================================================================

/// Cel / Cartoon Shading: bilateral smoothing + quantized tonal steps + dark Sobel ink edges.
pub fn cartoon_cel(src: &PixelBuffer, levels: f32, edge_strength: f32) -> PixelBuffer {
    if src.width == 0 || src.height == 0 {
        return src.clone();
    }
    let smooth = crate::blur::bilateral_surface_blur(src, 2, 0.25);
    let post = crate::stylize::posterize(&smooth, levels.clamp(2.0, 16.0));
    let edges = crate::stylize::find_edges(&smooth, false, 1.0);
    let es = edge_strength.clamp(0.0, 3.0);
    let mut out = PixelBuffer::new(src.width, src.height);
    out.data.par_iter_mut().zip(post.data.par_iter()).zip(edges.data.par_iter()).for_each(|((dst, c), e)| {
        let edge_l = (0.2126 * e[0] + 0.7152 * e[1] + 0.0722 * e[2]) * es;
        let ink = (1.0 - edge_l).clamp(0.0, 1.0);
        *dst = [c[0] * ink, c[1] * ink, c[2] * ink, c[3]];
    });
    out
}

/// Sabattier Solarization curve fold around threshold.
pub fn solarize(src: &PixelBuffer, threshold: f32) -> PixelBuffer {
    let mut out = PixelBuffer::new(src.width, src.height);
    let th = threshold.clamp(0.05, 0.95);
    out.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
        let (rgb, a) = to_straight(p);
        let mut r = [0.0f32; 3];
        for ch in 0..3 {
            let s = linear_to_srgb(rgb[ch].clamp(0.0, 1.0));
            let folded = if s > th { 1.0 - s } else { s };
            r[ch] = srgb_to_linear((folded / th.max(0.5)).clamp(0.0, 1.0));
        }
        *dst = to_premul(r, a);
    });
    out
}

/// Kuwahara painterly oil-paint filter (4-quadrant minimum-variance region selection).
pub fn oil_paint_kuwahara(src: &PixelBuffer, radius: i32) -> PixelBuffer {
    if radius <= 0 || src.width == 0 || src.height == 0 {
        return src.clone();
    }
    let r = radius.clamp(1, 5);
    let w = src.width as usize;
    let mut out = PixelBuffer::new(src.width, src.height);
    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let yi = y as i32;
        for x in 0..w {
            let xi = x as i32;
            let quads = [(-r, 0, -r, 0), (0, r, -r, 0), (-r, 0, 0, r), (0, r, 0, r)];
            let mut best_var = f32::INFINITY;
            let mut best_mean = src.data[y * w + x];
            for &(x0, x1, y0, y1) in &quads {
                let mut sum = [0.0f32; 4];
                let mut sum_sq = 0.0f32;
                let mut cnt = 0.0f32;
                for qy in y0..=y1 {
                    for qx in x0..=x1 {
                        let p = src.get_clamped(xi + qx, yi + qy);
                        let lum = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
                        sum[0] += p[0];
                        sum[1] += p[1];
                        sum[2] += p[2];
                        sum[3] += p[3];
                        sum_sq += lum * lum;
                        cnt += 1.0;
                    }
                }
                let mean_l = (0.2126 * sum[0] + 0.7152 * sum[1] + 0.0722 * sum[2]) / cnt;
                let var = (sum_sq / cnt - mean_l * mean_l).max(0.0);
                if var < best_var {
                    best_var = var;
                    best_mean = [sum[0] / cnt, sum[1] / cnt, sum[2] / cnt, sum[3] / cnt];
                }
            }
            row[x] = best_mean;
        }
    });
    out
}

/// Old Film Damage (scratches, dust specks, flicker, warm sepia cast).
pub fn old_film_damage(src: &PixelBuffer, scratches: f32, dust: f32, flicker: f32, frame_idx: u32) -> PixelBuffer {
    if src.width == 0 || src.height == 0 {
        return src.clone();
    }
    let w = src.width as usize;
    let flk = 1.0 + hash_u32(frame_idx.wrapping_mul(1664525)) * 0.12 * flicker;
    let mut out = PixelBuffer::new(src.width, src.height);
    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let p = src.data[y * w + x];
            let mut r = p[0] * flk;
            let mut g = p[1] * flk;
            let mut b = p[2] * flk;
            // Vertical scratch lines
            if scratches > 1e-3 {
                let s_val = hash_u32((x as u32).wrapping_mul(73856093) ^ frame_idx.wrapping_mul(19349663));
                if s_val > 1.0 - scratches * 0.015 {
                    let bright = 0.35 * p[3];
                    r += bright;
                    g += bright;
                    b += bright;
                }
            }
            // Dust specks
            if dust > 1e-3 {
                let gx = (x / 3) as u32;
                let gy = (y / 3) as u32;
                let d_val = hash_u32(gx.wrapping_mul(83492791) ^ gy.wrapping_mul(2971215073) ^ frame_idx);
                if d_val > 1.0 - dust * 0.004 {
                    r *= 0.25;
                    g *= 0.25;
                    b *= 0.25;
                }
            }
            row[x] = [r.max(0.0), g.max(0.0), b.max(0.0), p[3]];
        }
    });
    out
}

/// Layer Style: Outer Glow around opaque alpha silhouette.
pub fn outer_glow_style(src: &PixelBuffer, color: [f32; 3], radius_px: f32, intensity: f32) -> PixelBuffer {
    if src.width == 0 || src.height == 0 || intensity <= 1e-4 {
        return src.clone();
    }
    let mut silhouette = PixelBuffer::new(src.width, src.height);
    for (dst, s) in silhouette.data.iter_mut().zip(src.data.iter()) {
        let a = s[3].clamp(0.0, 1.0);
        *dst = [color[0] * a * intensity, color[1] * a * intensity, color[2] * a * intensity, a];
    }
    let halo = gaussian_blur(&silhouette, radius_px.max(1.0), radius_px.max(1.0), false);
    let mut out = PixelBuffer::new(src.width, src.height);
    out.data.par_iter_mut().zip(halo.data.par_iter()).zip(src.data.par_iter()).enumerate().for_each(|(i, ((dst, h), s))| {
        *dst = blend_pixel(*h, *s, 1.0, BlendMode::Normal, i as u32);
    });
    out
}

/// Layer Style: Inner Glow / Inner Shadow along interior alpha boundary.
pub fn inner_glow_style(src: &PixelBuffer, color: [f32; 3], radius_px: f32, intensity: f32) -> PixelBuffer {
    if src.width == 0 || src.height == 0 || intensity <= 1e-4 {
        return src.clone();
    }
    let mut inv_alpha = PixelBuffer::new(src.width, src.height);
    for (dst, s) in inv_alpha.data.iter_mut().zip(src.data.iter()) {
        let ia = (1.0 - s[3]).clamp(0.0, 1.0);
        *dst = [ia, ia, ia, ia];
    }
    let blurred = gaussian_blur(&inv_alpha, radius_px.max(1.0), radius_px.max(1.0), false);
    let mut out = src.clone();
    for (dst, (s, b)) in out.data.iter_mut().zip(src.data.iter().zip(blurred.data.iter())) {
        let edge_m = (b[3] * s[3] * intensity).clamp(0.0, 1.0);
        dst[0] = dst[0] * (1.0 - edge_m) + color[0] * s[3] * edge_m;
        dst[1] = dst[1] * (1.0 - edge_m) + color[1] * s[3] * edge_m;
        dst[2] = dst[2] * (1.0 - edge_m) + color[2] * s[3] * edge_m;
    }
    out
}

/// Layer Style: Clean Outline Stroke around opaque alpha contours.
pub fn alpha_stroke_style(src: &PixelBuffer, color: [f32; 3], width_px: f32, opacity: f32) -> PixelBuffer {
    if width_px <= 0.25 || opacity <= 1e-4 || src.width == 0 || src.height == 0 {
        return src.clone();
    }
    let r = width_px.round().clamp(1.0, 24.0) as i32;
    let r2 = r * r;
    let op = opacity.clamp(0.0, 1.0);
    let w = src.width as usize;
    let mut out = PixelBuffer::new(src.width, src.height);
    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let yi = y as i32;
        for x in 0..w {
            let xi = x as i32;
            let fg = src.data[y * w + x];
            let mut max_a = fg[3];
            if max_a < 0.99 {
                for dy in -r..=r {
                    for dx in -r..=r {
                        if dx * dx + dy * dy <= r2 {
                            max_a = max_a.max(src.get_clamped(xi + dx, yi + dy)[3]);
                        }
                    }
                }
            }
            let sa = (max_a * op).clamp(0.0, 1.0);
            let bg = [color[0] * sa, color[1] * sa, color[2] * sa, sa];
            row[x] = blend_pixel(bg, fg, 1.0, BlendMode::Normal, (y * w + x) as u32);
        }
    });
    out
}

/// Layer Style: 3D Alpha Bevel & Emboss shading.
pub fn bevel_emboss_style(src: &PixelBuffer, angle_deg: f32, depth: f32, softness_px: f32) -> PixelBuffer {
    if src.width == 0 || src.height == 0 || depth <= 1e-3 {
        return src.clone();
    }
    let mut alpha_buf = PixelBuffer::new(src.width, src.height);
    for (dst, s) in alpha_buf.data.iter_mut().zip(src.data.iter()) {
        *dst = [s[3], s[3], s[3], s[3]];
    }
    let smooth_a = gaussian_blur(&alpha_buf, softness_px.max(1.0), softness_px.max(1.0), false);
    let (sl, cl) = angle_deg.to_radians().sin_cos();
    let w = src.width as usize;
    let mut out = PixelBuffer::new(src.width, src.height);
    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let yi = y as i32;
        for x in 0..w {
            let xi = x as i32;
            let s = src.data[y * w + x];
            if s[3] <= 1e-4 {
                row[x] = s;
                continue;
            }
            let gx = smooth_a.get_clamped(xi + 1, yi)[3] - smooth_a.get_clamped(xi - 1, yi)[3];
            let gy = smooth_a.get_clamped(xi, yi + 1)[3] - smooth_a.get_clamped(xi, yi - 1)[3];
            let lit = (gx * cl + gy * sl) * depth * 2.5;
            row[x] = [
                (s[0] + lit * s[3]).max(0.0),
                (s[1] + lit * s[3]).max(0.0),
                (s[2] + lit * s[3]).max(0.0),
                s[3],
            ];
        }
    });
    out
}

/// Procedural Animated Audio Spectrum / Waveform Bars Generator.
pub fn generate_audio_visualizer(
    width: u32,
    height: u32,
    time_sec: f64,
    bar_count: usize,
    color_a: [f32; 4],
    color_b: [f32; 4],
) -> PixelBuffer {
    let mut out = PixelBuffer::new(width, height);
    let w = width.max(1) as usize;
    let hf = height.max(1) as f32;
    let bars = bar_count.clamp(8, 128);
    let bar_w = w as f32 / bars as f32;
    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let ny = 1.0 - (y as f32 / hf);
        for x in 0..w {
            let b_idx = ((x as f32 / bar_w).floor() as usize).min(bars - 1);
            let local_u = (x as f32 / bar_w).fract();
            if local_u < 0.16 || local_u > 0.84 {
                continue;
            }
            let freq = (b_idx as f64 + 1.0) * 0.45;
            let amp = (0.18f32
                + 0.35 * ((time_sec * 4.2 + freq).sin().abs() as f32)
                + 0.30 * (value_noise_2d(b_idx as f64 * 0.6, time_sec * 3.5) as f32).abs())
                .clamp(0.06, 0.94);
            if ny <= amp {
                let grad = (ny / amp).clamp(0.0, 1.0);
                row[x] = [
                    color_a[0] + (color_b[0] - color_a[0]) * grad,
                    color_a[1] + (color_b[1] - color_a[1]) * grad,
                    color_a[2] + (color_b[2] - color_a[2]) * grad,
                    color_a[3] + (color_b[3] - color_a[3]) * grad,
                ];
            }
        }
    });
    out
}

/// Solid Color / Circle Ring Generator.
pub fn generate_circle_ring(
    width: u32,
    height: u32,
    center: [f32; 2],
    radius_norm: f32,
    thickness_px: f32,
    color: [f32; 4],
    filled: bool,
) -> PixelBuffer {
    let mut out = PixelBuffer::new(width, height);
    let w = width.max(1) as usize;
    let cx = center[0] * width as f32;
    let cy = center[1] * height as f32;
    let rad = radius_norm * width.min(height) as f32 * 0.5;
    let half_t = (thickness_px * 0.5).max(1.0);
    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let dy = y as f32 - cy;
        for x in 0..w {
            let dx = x as f32 - cx;
            let d = (dx * dx + dy * dy).sqrt();
            let cov = if filled {
                (rad + 1.0 - d).clamp(0.0, 1.0)
            } else {
                (half_t + 1.0 - (d - rad).abs()).clamp(0.0, 1.0)
            };
            if cov > 0.0 {
                let a = color[3] * cov;
                row[x] = [color[0] * a, color[1] * a, color[2] * a, a];
            }
        }
    });
    out
}


/// Projective 2D-in-3D Corner / Card Tilt warp.
pub fn perspective_tilt(src: &PixelBuffer, tilt_x_deg: f32, tilt_y_deg: f32, fov: f32) -> PixelBuffer {
    if tilt_x_deg.abs() <= 1e-2 && tilt_y_deg.abs() <= 1e-2 {
        return src.clone();
    }
    let w = src.width as usize;
    let wf = src.width.max(1) as f32;
    let hf = src.height.max(1) as f32;
    let cx = wf * 0.5;
    let cy = hf * 0.5;
    let fov_dist = fov.clamp(0.4, 5.0) * wf.max(hf);
    let (sx, cx_r) = tilt_x_deg.to_radians().sin_cos();
    let (sy, cy_r) = tilt_y_deg.to_radians().sin_cos();
    let mut out = PixelBuffer::new(src.width, src.height);
    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let ny = y as f32 - cy;
        for x in 0..w {
            let nx = x as f32 - cx;
            // Inverse raycast onto tilted z=0 card plane:
            // Plane normal rotated by Y then X
            let denom = (cx_r * cy_r * fov_dist + nx * sy - ny * sx * cy_r).max(12.0);
            let t = fov_dist / denom;
            let px = (nx * cy_r - 0.0) * t + cx;
            let py = (ny * cx_r + nx * sy * sx) * t + cy;
            row[x] = src.sample_bilinear(px, py, false);
        }
    });
    out
}

/// Optical Echo / Spatial Motion Ghost Trail.
pub fn echo_trail(src: &PixelBuffer, count: usize, decay: f32, step_px: [f32; 2]) -> PixelBuffer {
    let n = count.clamp(1, 12);
    let w = src.width as usize;
    let mut out = PixelBuffer::new(src.width, src.height);
    let dec = decay.clamp(0.1, 0.95);
    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let mut acc = src.data[y * w + x];
            let mut wt = dec;
            for k in 1..=n {
                let s = src.sample_bilinear(x as f32 - step_px[0] * k as f32, y as f32 - step_px[1] * k as f32, false);
                acc[0] = (acc[0] + s[0] * wt).min(4.0);
                acc[1] = (acc[1] + s[1] * wt).min(4.0);
                acc[2] = (acc[2] + s[2] * wt).min(4.0);
                acc[3] = (acc[3] + s[3] * wt).clamp(0.0, 1.0);
                wt *= dec;
            }
            row[x] = acc;
        }
    });
    out
}

/// Composite layer over a solid matte color (or replace background behind alpha).
pub fn solid_composite(src: &PixelBuffer, bg_color: [f32; 4], opacity: f32) -> PixelBuffer {
    let op = opacity.clamp(0.0, 1.0);
    let bg = [bg_color[0] * bg_color[3], bg_color[1] * bg_color[3], bg_color[2] * bg_color[3], bg_color[3]];
    let mut out = PixelBuffer::new(src.width, src.height);
    out.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &fg)| {
        let fga = (fg[3] * op).clamp(0.0, 1.0);
        let inv = 1.0 - fga;
        *dst = [
            fg[0] * op + bg[0] * inv,
            fg[1] * op + bg[1] * inv,
            fg[2] * op + bg[2] * inv,
            (fga + bg[3] * inv).clamp(0.0, 1.0),
        ];
    });
    out
}

/// Layer Style: Color Overlay (tints non-transparent pixels).
pub fn color_overlay_style(src: &PixelBuffer, color: [f32; 3], opacity: f32) -> PixelBuffer {
    let op = opacity.clamp(0.0, 1.0);
    let mut out = PixelBuffer::new(src.width, src.height);
    out.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
        let a = p[3].clamp(0.0, 1.0);
        let ov = [color[0] * a, color[1] * a, color[2] * a, a];
        *dst = [
            p[0] * (1.0 - op) + ov[0] * op,
            p[1] * (1.0 - op) + ov[1] * op,
            p[2] * (1.0 - op) + ov[2] * op,
            a,
        ];
    });
    out
}

/// Layer Style: Linear Gradient Overlay respecting layer alpha.
pub fn gradient_overlay_style(
    src: &PixelBuffer,
    color_a: [f32; 3],
    color_b: [f32; 3],
    angle_deg: f32,
    opacity: f32,
) -> PixelBuffer {
    let w = src.width.max(1) as usize;
    let wf = src.width.max(1) as f32;
    let hf = src.height.max(1) as f32;
    let (s, c) = angle_deg.to_radians().sin_cos();
    let op = opacity.clamp(0.0, 1.0);
    let mut out = PixelBuffer::new(src.width, src.height);
    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let ny = y as f32 / hf - 0.5;
        for x in 0..w {
            let p = src.data[y * w + x];
            let nx = x as f32 / wf - 0.5;
            let t = ((nx * c + ny * s) + 0.5).clamp(0.0, 1.0);
            let g = [
                color_a[0] + (color_b[0] - color_a[0]) * t,
                color_a[1] + (color_b[1] - color_a[1]) * t,
                color_a[2] + (color_b[2] - color_a[2]) * t,
            ];
            let a = p[3].clamp(0.0, 1.0);
            row[x] = [
                p[0] * (1.0 - op) + g[0] * a * op,
                p[1] * (1.0 - op) + g[1] * a * op,
                p[2] * (1.0 - op) + g[2] * a * op,
                a,
            ];
        }
    });
    out
}

/// Layer Style: Satin sinusoidal inverted edge contour overlay.
pub fn satin_style(
    src: &PixelBuffer,
    color: [f32; 3],
    opacity: f32,
    angle_deg: f32,
    distance_px: f32,
    size_px: f32,
) -> PixelBuffer {
    if src.width == 0 || src.height == 0 || opacity <= 1e-4 {
        return src.clone();
    }
    let w = src.width as usize;
    let (s, c) = angle_deg.to_radians().sin_cos();
    let dx = c * distance_px;
    let dy = s * distance_px;
    let mut sheen = PixelBuffer::new(src.width, src.height);
    for (i, p) in src.data.iter().enumerate() {
        let x = (i % w) as f32;
        let y = (i / w) as f32;
        let a1 = src.sample_bilinear(x + dx, y + dy, false)[3];
        let a2 = src.sample_bilinear(x - dx, y - dy, false)[3];
        let v = (a1 - a2).abs().clamp(0.0, 1.0) * p[3].clamp(0.0, 1.0);
        sheen.data[i] = [v, v, v, 1.0];
    }
    let blurred = gaussian_blur(&sheen, size_px.max(0.5), size_px.max(0.5), true);
    let op = opacity.clamp(0.0, 1.0);
    let mut out = PixelBuffer::new(src.width, src.height);
    out.data.par_iter_mut().enumerate().for_each(|(i, dst)| {
        let p = src.data[i];
        let a = p[3].clamp(0.0, 1.0);
        let sh = blurred.data[i][0].clamp(0.0, 1.0) * op * a;
        let inv = 1.0 - sh;
        *dst = [
            p[0] * inv + color[0] * sh,
            p[1] * inv + color[1] * sh,
            p[2] * inv + color[2] * sh,
            a,
        ];
    });
    out
}

/// Layer Style: Inner Shadow inside opaque alpha boundary.
pub fn inner_shadow_style(
    src: &PixelBuffer,
    color: [f32; 3],
    opacity: f32,
    angle_deg: f32,
    distance_px: f32,
    softness_px: f32,
) -> PixelBuffer {
    if src.width == 0 || src.height == 0 || opacity <= 1e-4 {
        return src.clone();
    }
    let w = src.width as usize;
    let (s, c) = angle_deg.to_radians().sin_cos();
    let dx = c * distance_px;
    let dy = s * distance_px;
    let mut inv_alpha = PixelBuffer::new(src.width, src.height);
    for (i, _p) in src.data.iter().enumerate() {
        let x = (i % w) as f32 - dx;
        let y = (i / w) as f32 - dy;
        let shifted = src.sample_bilinear(x, y, false)[3];
        let hole = (1.0 - shifted).clamp(0.0, 1.0);
        inv_alpha.data[i] = [hole, hole, hole, 1.0];
    }
    let blurred = gaussian_blur(&inv_alpha, softness_px, softness_px, true);
    let op = opacity.clamp(0.0, 1.0);
    let mut out = PixelBuffer::new(src.width, src.height);
    out.data.par_iter_mut().enumerate().for_each(|(i, dst)| {
        let p = src.data[i];
        let a = p[3].clamp(0.0, 1.0);
        let sh = blurred.data[i][0].clamp(0.0, 1.0) * op * a;
        let inv = 1.0 - sh;
        *dst = [
            p[0] * inv + color[0] * sh,
            p[1] * inv + color[1] * sh,
            p[2] * inv + color[2] * sh,
            a,
        ];
    });
    out
}

/// ASC-CDL / Lift-Gamma-Gain primary color grade filter.
pub fn gamma_lift_gain(src: &PixelBuffer, lift: [f32; 3], gamma: [f32; 3], gain: [f32; 3]) -> PixelBuffer {
    let mut out = PixelBuffer::new(src.width, src.height);
    out.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(dst, &p)| {
        let (rgb, a) = to_straight(p);
        let mut r = [0.0f32; 3];
        for c in 0..3 {
            let g = gamma[c].clamp(0.1, 4.0);
            let x = (rgb[c] * gain[c] + lift[c] * 0.25).max(0.0);
            r[c] = x.powf(1.0 / g);
        }
        *dst = to_premul(r, a);
    });
    out
}

/// Cinema Letterbox / Aspect Matte Bars (e.g., 2.39:1 or 1.85:1).
pub fn letterbox_crop(src: &PixelBuffer, target_aspect: f32, bar_opacity: f32) -> PixelBuffer {
    let w = src.width.max(1) as usize;
    let wf = src.width.max(1) as f32;
    let hf = src.height.max(1) as f32;
    let cur_aspect = wf / hf;
    let tgt = target_aspect.clamp(0.5, 4.0);
    let op = bar_opacity.clamp(0.0, 1.0);
    let mut out = src.clone();
    if cur_aspect < tgt {
        let active_h = (wf / tgt).min(hf);
        let pad_y = (hf - active_h) * 0.5;
        out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
            if (y as f32) < pad_y || (y as f32) > hf - pad_y {
                for px in row {
                    px[0] *= 1.0 - op;
                    px[1] *= 1.0 - op;
                    px[2] *= 1.0 - op;
                }
            }
        });
    } else if cur_aspect > tgt {
        let active_w = (hf * tgt).min(wf);
        let pad_x = (wf - active_w) * 0.5;
        out.data.par_chunks_exact_mut(w).for_each(|row| {
            for (x, px) in row.iter_mut().enumerate() {
                if (x as f32) < pad_x || (x as f32) > wf - pad_x {
                    px[0] *= 1.0 - op;
                    px[1] *= 1.0 - op;
                    px[2] *= 1.0 - op;
                }
            }
        });
    }
    out
}

/// Optical Radial Focus Vignette / Tilt-Shift Soft Edge Blur.
pub fn radial_lens_softness(src: &PixelBuffer, clear_radius: f32, blur_px: f32) -> PixelBuffer {
    if blur_px <= 0.1 {
        return src.clone();
    }
    let blurred = gaussian_blur(src, blur_px, blur_px, true);
    let w = src.width.max(1) as usize;
    let wf = src.width.max(1) as f32;
    let hf = src.height.max(1) as f32;
    let rad = clear_radius.clamp(0.05, 1.2);
    let mut out = PixelBuffer::new(src.width, src.height);
    out.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let ny = (y as f32 / hf - 0.5) * 2.0;
        for x in 0..w {
            let nx = (x as f32 / wf - 0.5) * 2.0;
            let d = (nx * nx + ny * ny).sqrt();
            let t = ((d - rad) / 0.45).clamp(0.0, 1.0);
            let a = src.data[y * w + x];
            let b = blurred.data[y * w + x];
            row[x] = [
                a[0] + (b[0] - a[0]) * t,
                a[1] + (b[1] - a[1]) * t,
                a[2] + (b[2] - a[2]) * t,
                a[3] + (b[3] - a[3]) * t,
            ];
        }
    });
    out
}

/// Channel Luma / Alpha Inverter & Choker.
pub fn invert_matte(src: &PixelBuffer, invert_alpha: bool) -> PixelBuffer {
    let mut out = src.clone();
    out.data.par_iter_mut().for_each(|p| {
        if invert_alpha {
            p[3] = (1.0 - p[3]).clamp(0.0, 1.0);
        } else {
            let a = p[3].clamp(0.0, 1.0);
            p[0] = (a - p[0]).max(0.0);
            p[1] = (a - p[1]).max(0.0);
            p[2] = (a - p[2]).max(0.0);
        }
    });
    out
}

