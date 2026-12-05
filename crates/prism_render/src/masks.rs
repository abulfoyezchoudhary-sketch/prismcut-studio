//! Cubic Bezier Mask Rasterizer, Expansion/Feathering & Boolean Mask Stack (`Add/Subtract/Intersect/Difference`).

use crate::pixmap_to_linear_buffer;
use prism_color::PixelBuffer;
use prism_effects::blur::gaussian_blur;
use prism_project::{MaskMode, MaskPath};
use rayon::prelude::*;
use vello_cpu::color::palette::css::WHITE;
use vello_cpu::kurbo::{BezPath, Point};
use vello_cpu::{Pixmap, RenderContext, Resources};

/// Converts a `MaskPath` (normalized [0,1] coords) to a pixel-space `kurbo::BezPath`.
pub fn mask_path_to_bezpath(mask: &MaskPath, width: u32, height: u32) -> BezPath {
    let mut path = BezPath::new();
    let n = mask.vertices.len();
    if n < 2 {
        return path;
    }
    let wf = width as f64;
    let hf = height as f64;
    let to_pt = |x: f64, y: f64| Point::new(x * wf, y * hf);

    let v0 = &mask.vertices[0];
    path.move_to(to_pt(v0.pos.x, v0.pos.y));

    let seg_count = if mask.closed { n } else { n - 1 };
    for i in 0..seg_count {
        let a = &mask.vertices[i];
        let b = &mask.vertices[(i + 1) % n];
        let has_handles = a.out_tangent.length() > 1e-6 || b.in_tangent.length() > 1e-6;
        if has_handles {
            let c1 = to_pt(a.pos.x + a.out_tangent.x, a.pos.y + a.out_tangent.y);
            let c2 = to_pt(b.pos.x + b.in_tangent.x, b.pos.y + b.in_tangent.y);
            path.curve_to(c1, c2, to_pt(b.pos.x, b.pos.y));
        } else {
            path.line_to(to_pt(b.pos.x, b.pos.y));
        }
    }
    if mask.closed {
        path.close_path();
    }
    path
}

/// Fast separable morphological dilate (`r > 0`) or erode (`r < 0`) over single-channel alpha `Vec<f32>`.
fn morph_alpha(alpha: &[f32], w: usize, h: usize, expansion_px: f32) -> Vec<f32> {
    let r = expansion_px.abs().round() as i32;
    if r == 0 || w == 0 || h == 0 {
        return alpha.to_vec();
    }
    let dilate = expansion_px > 0.0;
    let mut tmp = vec![0.0f32; w * h];
    let mut out = vec![0.0f32; w * h];
    let max_x = w as i32 - 1;
    let max_y = h as i32 - 1;

    tmp.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let base = y * w;
        for x in 0..w {
            let mut v = if dilate { 0.0f32 } else { 1.0f32 };
            for k in -r..=r {
                let sx = (x as i32 + k).clamp(0, max_x) as usize;
                let s = alpha[base + sx];
                v = if dilate { v.max(s) } else { v.min(s) };
            }
            row[x] = v;
        }
    });

    out.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let mut v = if dilate { 0.0f32 } else { 1.0f32 };
            for k in -r..=r {
                let sy = (y as i32 + k).clamp(0, max_y) as usize;
                let s = tmp[sy * w + x];
                v = if dilate { v.max(s) } else { v.min(s) };
            }
            row[x] = v;
        }
    });
    out
}

/// Rasterizes a single `MaskPath` with `expansion`, `feather`, `opacity`, and `inverted`.
pub fn rasterize_single_mask(mask: &MaskPath, width: u32, height: u32) -> Vec<f32> {
    let n_px = (width as usize) * (height as usize);
    if !mask.enabled || mask.vertices.len() < 3 || n_px == 0 {
        return vec![1.0; n_px];
    }

    let mut ctx = RenderContext::new(width as u16, height as u16);
    let path = mask_path_to_bezpath(mask, width, height);
    ctx.set_paint(WHITE);
    ctx.fill_path(&path);
    ctx.flush();
    let mut pix = Pixmap::new(width as u16, height as u16);
    let mut res = Resources::new();
    ctx.render(&mut pix, &mut res);

    let mut alpha: Vec<f32> = pix.data().iter().map(|p| p.a as f32 / 255.0).collect();

    if mask.expansion.abs() >= 0.5 {
        alpha = morph_alpha(&alpha, width as usize, height as usize, mask.expansion.clamp(-48.0, 48.0));
    }

    if mask.feather > 0.2 {
        let mut buf = PixelBuffer::new(width, height);
        for (dst, &a) in buf.data.iter_mut().zip(alpha.iter()) {
            *dst = [a, a, a, 1.0];
        }
        let blurred = gaussian_blur(&buf, mask.feather, mask.feather, true);
        for (dst, p) in alpha.iter_mut().zip(blurred.data.iter()) {
            *dst = p[0].clamp(0.0, 1.0);
        }
    }

    let op = mask.opacity.clamp(0.0, 1.0);
    for a in &mut alpha {
        let v = if mask.inverted { 1.0 - *a } else { *a };
        *a = (v * op).clamp(0.0, 1.0);
    }
    alpha
}

/// Evaluates an ordered mask stack using AE-style boolean `MaskMode` combinations.
pub fn rasterize_mask_stack(masks: &[MaskPath], width: u32, height: u32) -> Option<Vec<f32>> {
    let active: Vec<&MaskPath> = masks
        .iter()
        .filter(|m| m.enabled && m.vertices.len() >= 3)
        .collect();
    if active.is_empty() {
        return None;
    }

    let n_px = (width as usize) * (height as usize);
    let mut accum = if active[0].mode == MaskMode::Subtract {
        vec![1.0f32; n_px]
    } else {
        vec![0.0f32; n_px]
    };

    for m in active {
        let layer_a = rasterize_single_mask(m, width, height);
        match m.mode {
            MaskMode::Add => {
                for (dst, &s) in accum.iter_mut().zip(layer_a.iter()) {
                    *dst = (*dst + s * (1.0 - *dst)).clamp(0.0, 1.0);
                }
            }
            MaskMode::Subtract => {
                for (dst, &s) in accum.iter_mut().zip(layer_a.iter()) {
                    *dst = (*dst - s).clamp(0.0, 1.0);
                }
            }
            MaskMode::Intersect => {
                for (dst, &s) in accum.iter_mut().zip(layer_a.iter()) {
                    *dst = (*dst * s).clamp(0.0, 1.0);
                }
            }
            MaskMode::Difference => {
                for (dst, &s) in accum.iter_mut().zip(layer_a.iter()) {
                    *dst = (*dst - s).abs().clamp(0.0, 1.0);
                }
            }
        }
    }
    Some(accum)
}

/// Multiplies a premultiplied linear `PixelBuffer` by the combined mask stack alpha.
pub fn apply_masks_to_buffer(buf: &mut PixelBuffer, masks: &[MaskPath]) {
    if let Some(alpha) = rasterize_mask_stack(masks, buf.width, buf.height) {
        buf.data.par_iter_mut().zip(alpha.par_iter()).for_each(|(p, &m)| {
            p[0] *= m;
            p[1] *= m;
            p[2] *= m;
            p[3] *= m;
        });
    }
}

/// Converts any normalized mask into a viewable solid mask preview image.
pub fn preview_mask_buffer(mask: &MaskPath, width: u32, height: u32) -> PixelBuffer {
    let mut ctx = RenderContext::new(width as u16, height as u16);
    let path = mask_path_to_bezpath(mask, width, height);
    ctx.set_paint(WHITE);
    ctx.fill_path(&path);
    ctx.flush();
    let mut pix = Pixmap::new(width as u16, height as u16);
    let mut res = Resources::new();
    ctx.render(&mut pix, &mut res);
    pixmap_to_linear_buffer(&pix)
}

