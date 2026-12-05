//! Adobe/Resolve `.cube` 1D, 3D, and combined 1D-Shaper + 3D LUT parser with tetrahedral interpolation.

use thiserror::Error;

#[derive(Debug, Error)]
pub enum LutError {
    #[error("Invalid .cube LUT: {0}")]
    Invalid(String),
}

#[derive(Debug, Clone)]
pub enum CubeLut {
    Lut1D { size: usize, domain_min: [f32; 3], domain_max: [f32; 3], table: Vec<[f32; 3]> },
    Lut3D { size: usize, domain_min: [f32; 3], domain_max: [f32; 3], table: Vec<[f32; 3]> },
    ShaperPlus3D {
        size_1d: usize,
        size_3d: usize,
        domain_min: [f32; 3],
        domain_max: [f32; 3],
        shaper: Vec<[f32; 3]>,
        table_3d: Vec<[f32; 3]>,
    },
}

impl CubeLut {
    pub fn parse(text: &str) -> Result<Self, LutError> {
        let mut size_1d: Option<usize> = None;
        let mut size_3d: Option<usize> = None;
        let mut domain_min = [0.0f32, 0.0, 0.0];
        let mut domain_max = [1.0f32, 1.0, 1.0];
        let mut table = Vec::new();

        for (line_no, raw_line) in text.lines().enumerate() {
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.is_empty() || line.starts_with("TITLE") {
                continue;
            }
            if let Some(rest) = line.strip_prefix("LUT_1D_SIZE") {
                size_1d = Some(rest.trim().parse().map_err(|_| LutError::Invalid("bad LUT_1D_SIZE".into()))?);
                continue;
            }
            if let Some(rest) = line.strip_prefix("LUT_3D_SIZE") {
                size_3d = Some(rest.trim().parse().map_err(|_| LutError::Invalid("bad LUT_3D_SIZE".into()))?);
                continue;
            }
            if let Some(rest) = line.strip_prefix("DOMAIN_MIN") {
                let p: Vec<f32> = rest.split_whitespace().filter_map(|s| s.parse().ok()).collect();
                if p.len() == 3 { domain_min = [p[0], p[1], p[2]]; }
                continue;
            }
            if let Some(rest) = line.strip_prefix("DOMAIN_MAX") {
                let p: Vec<f32> = rest.split_whitespace().filter_map(|s| s.parse().ok()).collect();
                if p.len() == 3 { domain_max = [p[0], p[1], p[2]]; }
                continue;
            }
            let nums: Vec<f32> = line.split_whitespace().filter_map(|s| s.parse().ok()).collect();
            if nums.len() == 3 {
                table.push([nums[0], nums[1], nums[2]]);
            } else if !line.starts_with("LUT_") && !line.starts_with("DOMAIN_") {
                return Err(LutError::Invalid(format!("Malformed LUT row at line {}", line_no + 1)));
            }
        }

        match (size_1d, size_3d) {
            (Some(n1), Some(n3)) => {
                let expected = n1 + n3 * n3 * n3;
                if n1 < 2 || n3 < 2 || table.len() != expected {
                    return Err(LutError::Invalid(format!("Expected {expected} shaper+3D entries, found {}", table.len())));
                }
                let shaper = table[..n1].to_vec();
                let table_3d = table[n1..].to_vec();
                Ok(Self::ShaperPlus3D { size_1d: n1, size_3d: n3, domain_min, domain_max, shaper, table_3d })
            }
            (None, Some(n)) => {
                let expected = n * n * n;
                if n < 2 || table.len() != expected {
                    return Err(LutError::Invalid(format!("Expected {expected} 3D entries, found {}", table.len())));
                }
                Ok(Self::Lut3D { size: n, domain_min, domain_max, table })
            }
            (Some(n), None) => {
                if n < 2 || table.len() != n {
                    return Err(LutError::Invalid(format!("Expected {n} 1D entries, found {}", table.len())));
                }
                Ok(Self::Lut1D { size: n, domain_min, domain_max, table })
            }
            (None, None) => Err(LutError::Invalid("Missing LUT_1D_SIZE or LUT_3D_SIZE".into())),
        }
    }

    fn sample_1d_slice(rgb: [f32; 3], size: usize, domain_min: [f32; 3], domain_max: [f32; 3], table: &[[f32; 3]]) -> [f32; 3] {
        let mut out = [0.0; 3];
        for c in 0..3 {
            let span = (domain_max[c] - domain_min[c]).max(1e-6);
            let u = ((rgb[c] - domain_min[c]) / span).clamp(0.0, 1.0) * (size - 1) as f32;
            let i0 = (u.floor() as usize).min(size - 2);
            let f = u - i0 as f32;
            out[c] = table[i0][c] + (table[i0 + 1][c] - table[i0][c]) * f;
        }
        out
    }

    /// Exact 6-tetrahedron simplex interpolation inside 3D LUT cube.
    fn sample_3d_tetrahedral(rgb: [f32; 3], n: usize, domain_min: [f32; 3], domain_max: [f32; 3], table: &[[f32; 3]]) -> [f32; 3] {
        let norm = |c: usize| -> f32 {
            let span = (domain_max[c] - domain_min[c]).max(1e-6);
            ((rgb[c] - domain_min[c]) / span).clamp(0.0, 1.0) * (n - 1) as f32
        };
        let rf = norm(0);
        let gf = norm(1);
        let bf = norm(2);
        let r0 = (rf.floor() as usize).min(n - 2);
        let g0 = (gf.floor() as usize).min(n - 2);
        let b0 = (bf.floor() as usize).min(n - 2);
        let fx = rf - r0 as f32;
        let fy = gf - g0 as f32;
        let fz = bf - b0 as f32;

        let idx = |r: usize, g: usize, b: usize| b * n * n + g * n + r;
        let c000 = table[idx(r0, g0, b0)];
        let c111 = table[idx(r0 + 1, g0 + 1, b0 + 1)];

        let (c_mid1, c_mid2, d1, d2, d3) = if fx >= fy && fy >= fz {
            (table[idx(r0 + 1, g0, b0)], table[idx(r0 + 1, g0 + 1, b0)], fx, fy, fz)
        } else if fx >= fz && fz >= fy {
            (table[idx(r0 + 1, g0, b0)], table[idx(r0 + 1, g0, b0 + 1)], fx, fz, fy)
        } else if fz >= fx && fx >= fy {
            (table[idx(r0, g0, b0 + 1)], table[idx(r0 + 1, g0, b0 + 1)], fz, fx, fy)
        } else if fz >= fy && fy >= fx {
            (table[idx(r0, g0, b0 + 1)], table[idx(r0, g0 + 1, b0 + 1)], fz, fy, fx)
        } else if fy >= fz && fz >= fx {
            (table[idx(r0, g0 + 1, b0)], table[idx(r0, g0 + 1, b0 + 1)], fy, fz, fx)
        } else {
            (table[idx(r0, g0 + 1, b0)], table[idx(r0 + 1, g0 + 1, b0)], fy, fx, fz)
        };

        let mut out = [0.0; 3];
        for ch in 0..3 {
            out[ch] = c000[ch] * (1.0 - d1)
                + c_mid1[ch] * (d1 - d2)
                + c_mid2[ch] * (d2 - d3)
                + c111[ch] * d3;
        }
        out
    }

    pub fn sample(&self, rgb: [f32; 3]) -> [f32; 3] {
        match self {
            Self::Lut1D { size, domain_min, domain_max, table } => {
                Self::sample_1d_slice(rgb, *size, *domain_min, *domain_max, table)
            }
            Self::Lut3D { size, domain_min, domain_max, table } => {
                Self::sample_3d_tetrahedral(rgb, *size, *domain_min, *domain_max, table)
            }
            Self::ShaperPlus3D { size_1d, size_3d, domain_min, domain_max, shaper, table_3d } => {
                let shaped = Self::sample_1d_slice(rgb, *size_1d, *domain_min, *domain_max, shaper);
                Self::sample_3d_tetrahedral(shaped, *size_3d, [0.0; 3], [1.0; 3], table_3d)
            }
        }
    }
}

