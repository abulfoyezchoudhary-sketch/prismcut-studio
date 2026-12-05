use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::space::{aces_tonemap_channel, linear_to_srgb, srgb_to_linear};

/// Linear-light premultiplied RGBA 32-bit float image buffer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PixelBuffer {
    pub width: u32,
    pub height: u32,
    /// Row-major premultiplied `[r, g, b, a]` in linear light.
    pub data: Vec<[f32; 4]>,
}

impl PixelBuffer {
    pub fn new(width: u32, height: u32) -> Self {
        let len = (width as usize).saturating_mul(height as usize);
        Self { width, height, data: vec![[0.0; 4]; len] }
    }

    pub fn filled(width: u32, height: u32, color: [f32; 4]) -> Self {
        let len = (width as usize).saturating_mul(height as usize);
        Self { width, height, data: vec![color; len] }
    }

    pub fn from_srgb_rgba8(width: u32, height: u32, bytes: &[u8]) -> Self {
        let len = (width as usize).saturating_mul(height as usize);
        let mut data = vec![[0.0; 4]; len];
        data.par_iter_mut().enumerate().for_each(|(i, px)| {
            let base = i * 4;
            if base + 3 < bytes.len() {
                let a = bytes[base + 3] as f32 / 255.0;
                let r = srgb_to_linear(bytes[base] as f32 / 255.0) * a;
                let g = srgb_to_linear(bytes[base + 1] as f32 / 255.0) * a;
                let b = srgb_to_linear(bytes[base + 2] as f32 / 255.0) * a;
                *px = [r, g, b, a];
            }
        });
        Self { width, height, data }
    }

    /// Construct linear buffer from 16-bit little-endian straight RGBA (`rgba64le`) decoded frames.
    pub fn from_linear_rgba16le(width: u32, height: u32, bytes: &[u8], is_srgb_transfer: bool) -> Self {
        let len = (width as usize).saturating_mul(height as usize);
        let mut data = vec![[0.0; 4]; len];
        data.par_iter_mut().enumerate().for_each(|(i, px)| {
            let base = i * 8;
            if base + 7 < bytes.len() {
                let r_raw = u16::from_le_bytes([bytes[base], bytes[base + 1]]) as f32 / 65535.0;
                let g_raw = u16::from_le_bytes([bytes[base + 2], bytes[base + 3]]) as f32 / 65535.0;
                let b_raw = u16::from_le_bytes([bytes[base + 4], bytes[base + 5]]) as f32 / 65535.0;
                let a = (u16::from_le_bytes([bytes[base + 6], bytes[base + 7]]) as f32 / 65535.0).clamp(0.0, 1.0);
                let (r, g, b) = if is_srgb_transfer {
                    (srgb_to_linear(r_raw), srgb_to_linear(g_raw), srgb_to_linear(b_raw))
                } else {
                    (r_raw, g_raw, b_raw)
                };
                *px = [r * a, g * a, b * a, a];
            }
        });
        Self { width, height, data }
    }

    /// Encode to 8-bit sRGB straight RGBA bytes. When `tonemap_hdr` is true, applies continuous
    /// ACES filmic shoulder mapping smoothly from 0 upward (zero step discontinuity across 1.0).
    pub fn to_srgb_rgba8(&self, tonemap_hdr: bool) -> Vec<u8> {
        let mut out = vec![0u8; self.data.len() * 4];
        out.par_chunks_exact_mut(4).zip(self.data.par_iter()).for_each(|(dst, p)| {
            let a = p[3].clamp(0.0, 1.0);
            let inv_a = if a > 1e-6 { 1.0 / a } else { 0.0 };
            let mut r = p[0] * inv_a;
            let mut g = p[1] * inv_a;
            let mut b = p[2] * inv_a;
            if tonemap_hdr {
                r = aces_tonemap_channel(r);
                g = aces_tonemap_channel(g);
                b = aces_tonemap_channel(b);
            }
            dst[0] = (linear_to_srgb(r.clamp(0.0, 1.0)) * 255.0 + 0.5) as u8;
            dst[1] = (linear_to_srgb(g.clamp(0.0, 1.0)) * 255.0 + 0.5) as u8;
            dst[2] = (linear_to_srgb(b.clamp(0.0, 1.0)) * 255.0 + 0.5) as u8;
            dst[3] = (a * 255.0 + 0.5) as u8;
        });
        out
    }

    /// Encode to 16-bit little-endian sRGB RGBA (`rgba64le`) for 10-bit/ProRes export without banding.
    pub fn to_srgb_rgba16le(&self, tonemap_hdr: bool) -> Vec<u8> {
        let mut out = vec![0u8; self.data.len() * 8];
        out.par_chunks_exact_mut(8).zip(self.data.par_iter()).for_each(|(dst, p)| {
            let a = p[3].clamp(0.0, 1.0);
            let inv_a = if a > 1e-6 { 1.0 / a } else { 0.0 };
            let mut r = p[0] * inv_a;
            let mut g = p[1] * inv_a;
            let mut b = p[2] * inv_a;
            if tonemap_hdr {
                r = aces_tonemap_channel(r);
                g = aces_tonemap_channel(g);
                b = aces_tonemap_channel(b);
            }
            let vals = [
                (linear_to_srgb(r.clamp(0.0, 1.0)) * 65535.0 + 0.5) as u16,
                (linear_to_srgb(g.clamp(0.0, 1.0)) * 65535.0 + 0.5) as u16,
                (linear_to_srgb(b.clamp(0.0, 1.0)) * 65535.0 + 0.5) as u16,
                (a * 65535.0 + 0.5) as u16,
            ];
            for (c, v) in vals.into_iter().enumerate() {
                let le = v.to_le_bytes();
                dst[c * 2] = le[0];
                dst[c * 2 + 1] = le[1];
            }
        });
        out
    }

    #[inline]
    pub fn get_clamped(&self, x: i32, y: i32) -> [f32; 4] {
        if self.width == 0 || self.height == 0 {
            return [0.0; 4];
        }
        let cx = x.clamp(0, self.width as i32 - 1) as usize;
        let cy = y.clamp(0, self.height as i32 - 1) as usize;
        self.data[cy * self.width as usize + cx]
    }

    #[inline]
    pub fn get_zero(&self, x: i32, y: i32) -> [f32; 4] {
        if x < 0 || y < 0 || x >= self.width as i32 || y >= self.height as i32 {
            return [0.0; 4];
        }
        self.data[y as usize * self.width as usize + x as usize]
    }

    #[inline]
    pub fn sample_bilinear(&self, x: f32, y: f32, clamp_edges: bool) -> [f32; 4] {
        if self.width == 0 || self.height == 0 {
            return [0.0; 4];
        }
        let x0 = x.floor() as i32;
        let y0 = y.floor() as i32;
        let fx = x - x0 as f32;
        let fy = y - y0 as f32;
        let fetch = |px: i32, py: i32| {
            if clamp_edges { self.get_clamped(px, py) } else { self.get_zero(px, py) }
        };
        let c00 = fetch(x0, y0);
        let c10 = fetch(x0 + 1, y0);
        let c01 = fetch(x0, y0 + 1);
        let c11 = fetch(x0 + 1, y0 + 1);
        let w00 = (1.0 - fx) * (1.0 - fy);
        let w10 = fx * (1.0 - fy);
        let w01 = (1.0 - fx) * fy;
        let w11 = fx * fy;
        [
            c00[0] * w00 + c10[0] * w10 + c01[0] * w01 + c11[0] * w11,
            c00[1] * w00 + c10[1] * w10 + c01[1] * w01 + c11[1] * w11,
            c00[2] * w00 + c10[2] * w10 + c01[2] * w01 + c11[2] * w11,
            c00[3] * w00 + c10[3] * w10 + c01[3] * w01 + c11[3] * w11,
        ]
    }

    /// Catmull-Rom 16-tap bicubic sampler for crisp rotations/upscales cleanly preserving edges.
    pub fn sample_bicubic(&self, x: f32, y: f32, clamp_edges: bool) -> [f32; 4] {
        if self.width == 0 || self.height == 0 {
            return [0.0; 4];
        }
        let ix = x.floor() as i32;
        let iy = y.floor() as i32;
        let fx = x - ix as f32;
        let fy = y - iy as f32;
        let weights = |t: f32| -> [f32; 4] {
            let t2 = t * t;
            let t3 = t2 * t;
            [
                -0.5 * t3 + t2 - 0.5 * t,
                1.5 * t3 - 2.5 * t2 + 1.0,
                -1.5 * t3 + 2.0 * t2 + 0.5 * t,
                0.5 * t3 - 0.5 * t2,
            ]
        };
        let wx = weights(fx);
        let wy = weights(fy);
        let mut out = [0.0_f32; 4];
        for j in 0..4 {
            let py = iy - 1 + j as i32;
            let wyj = wy[j];
            for i in 0..4 {
                let px = ix - 1 + i as i32;
                let w = wyj * wx[i];
                let s = if clamp_edges { self.get_clamped(px, py) } else { self.get_zero(px, py) };
                for c in 0..4 {
                    out[c] += s[c] * w;
                }
            }
        }
        out[3] = out[3].clamp(0.0, 1.0);
        out[0] = out[0].max(0.0);
        out[1] = out[1].max(0.0);
        out[2] = out[2].max(0.0);
        out
    }

    /// Downsample by 2x using bilinear box averaging.
    pub fn downsample_half(&self) -> Self {
        let nw = (self.width / 2).max(1);
        let nh = (self.height / 2).max(1);
        let mut out = Self::new(nw, nh);
        out.data.par_chunks_exact_mut(nw as usize).enumerate().for_each(|(y, row)| {
            let sy = (y as i32) * 2;
            for x in 0..nw as usize {
                let sx = (x as i32) * 2;
                let a = self.get_clamped(sx, sy);
                let b = self.get_clamped(sx + 1, sy);
                let c = self.get_clamped(sx, sy + 1);
                let d = self.get_clamped(sx + 1, sy + 1);
                row[x] = [
                    0.25 * (a[0] + b[0] + c[0] + d[0]),
                    0.25 * (a[1] + b[1] + c[1] + d[1]),
                    0.25 * (a[2] + b[2] + c[2] + d[2]),
                    0.25 * (a[3] + b[3] + c[3] + d[3]),
                ];
            }
        });
        out
    }

    /// Compute RMSE against another buffer of equal dimensions.
    pub fn rmse(&self, other: &Self) -> f64 {
        if self.width != other.width || self.height != other.height || self.data.is_empty() {
            return f64::INFINITY;
        }
        let sum: f64 = self.data.iter().zip(other.data.iter()).map(|(a, b)| {
            let dr = (a[0] - b[0]) as f64;
            let dg = (a[1] - b[1]) as f64;
            let db = (a[2] - b[2]) as f64;
            let da = (a[3] - b[3]) as f64;
            0.25 * (dr * dr + dg * dg + db * db + da * da)
        }).sum();
        (sum / self.data.len() as f64).sqrt()
    }
}

