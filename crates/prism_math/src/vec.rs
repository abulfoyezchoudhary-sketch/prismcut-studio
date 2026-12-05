use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct Vec2 {
    pub x: f64,
    pub y: f64,
}

impl Vec2 {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0 };
    pub fn new(x: f64, y: f64) -> Self { Self { x, y } }
    pub fn dot(self, o: Self) -> f64 { self.x * o.x + self.y * o.y }
    pub fn add(self, o: Self) -> Self { Self { x: self.x + o.x, y: self.y + o.y } }
    pub fn sub(self, o: Self) -> Self { Self { x: self.x - o.x, y: self.y - o.y } }
    pub fn scale(self, s: f64) -> Self { Self { x: self.x * s, y: self.y * s } }
    pub fn lerp(self, other: Self, t: f64) -> Self {
        Self { x: self.x + (other.x - self.x) * t, y: self.y + (other.y - self.y) * t }
    }
    pub fn length(self) -> f64 { (self.x * self.x + self.y * self.y).sqrt() }
}

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vec3 {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0, z: 0.0 };
    pub const ONE: Self = Self { x: 1.0, y: 1.0, z: 1.0 };
    pub fn new(x: f64, y: f64, z: f64) -> Self { Self { x, y, z } }
    pub fn add(self, o: Self) -> Self { Self::new(self.x + o.x, self.y + o.y, self.z + o.z) }
    pub fn sub(self, o: Self) -> Self { Self::new(self.x - o.x, self.y - o.y, self.z - o.z) }
    pub fn scale(self, s: f64) -> Self { Self::new(self.x * s, self.y * s, self.z * s) }
    pub fn dot(self, o: Self) -> f64 { self.x * o.x + self.y * o.y + self.z * o.z }
    pub fn cross(self, o: Self) -> Self {
        Self::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }
    pub fn length(self) -> f64 { self.dot(self).sqrt() }
    pub fn normalize(self) -> Self {
        let len = self.length();
        if len > 1e-12 { self.scale(1.0 / len) } else { Self::ZERO }
    }
    pub fn lerp(self, o: Self, t: f64) -> Self {
        Self::new(
            self.x + (o.x - self.x) * t,
            self.y + (o.y - self.y) * t,
            self.z + (o.z - self.z) * t,
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct Vec4 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub w: f64,
}

impl Vec4 {
    pub fn new(x: f64, y: f64, z: f64, w: f64) -> Self { Self { x, y, z, w } }
}

/// Unit quaternion `[x, y, z, w]` for gimbal-free 3D orientation & SLERP interpolation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Quat {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub w: f64,
}

impl Default for Quat {
    fn default() -> Self { Self::IDENTITY }
}

impl Quat {
    pub const IDENTITY: Self = Self { x: 0.0, y: 0.0, z: 0.0, w: 1.0 };

    pub fn normalize(self) -> Self {
        let len = (self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w).sqrt();
        if len > 1e-12 {
            let inv = 1.0 / len;
            Self { x: self.x * inv, y: self.y * inv, z: self.z * inv, w: self.w * inv }
        } else {
            Self::IDENTITY
        }
    }

    pub fn dot(self, o: Self) -> f64 {
        self.x * o.x + self.y * o.y + self.z * o.z + self.w * o.w
    }

    pub fn from_axis_angle(axis: Vec3, angle_rad: f64) -> Self {
        let n = axis.normalize();
        let half = angle_rad * 0.5;
        let (s, c) = half.sin_cos();
        Self { x: n.x * s, y: n.y * s, z: n.z * s, w: c }.normalize()
    }

    /// Construct from XYZ intrinsic/extrinsic Euler degrees matching AE `Rz * Ry * Rx` composition.
    pub fn from_euler_zyx_deg(deg: Vec3) -> Self {
        let qz = Self::from_axis_angle(Vec3::new(0.0, 0.0, 1.0), deg.z.to_radians());
        let qy = Self::from_axis_angle(Vec3::new(0.0, 1.0, 0.0), deg.y.to_radians());
        let qx = Self::from_axis_angle(Vec3::new(1.0, 0.0, 0.0), deg.x.to_radians());
        qz.mul(qy).mul(qx).normalize()
    }

    pub fn mul(self, r: Self) -> Self {
        Self {
            w: self.w * r.w - self.x * r.x - self.y * r.y - self.z * r.z,
            x: self.w * r.x + self.x * r.w + self.y * r.z - self.z * r.y,
            y: self.w * r.y - self.x * r.z + self.y * r.w + self.z * r.x,
            z: self.w * r.z + self.x * r.y - self.y * r.x + self.z * r.w,
        }
    }

    pub fn slerp(self, mut other: Self, t: f64) -> Self {
        let a = self.normalize();
        other = other.normalize();
        let mut dot = a.dot(other);
        if dot < 0.0 {
            dot = -dot;
            other = Self { x: -other.x, y: -other.y, z: -other.z, w: -other.w };
        }
        if dot > 0.9995 {
            return Self {
                x: a.x + (other.x - a.x) * t,
                y: a.y + (other.y - a.y) * t,
                z: a.z + (other.z - a.z) * t,
                w: a.w + (other.w - a.w) * t,
            }
            .normalize();
        }
        let theta_0 = dot.clamp(-1.0, 1.0).acos();
        let theta = theta_0 * t;
        let sin_theta_0 = theta_0.sin();
        let s0 = (theta_0 - theta).sin() / sin_theta_0;
        let s1 = theta.sin() / sin_theta_0;
        Self {
            x: s0 * a.x + s1 * other.x,
            y: s0 * a.y + s1 * other.y,
            z: s0 * a.z + s1 * other.z,
            w: s0 * a.w + s1 * other.w,
        }
        .normalize()
    }

    pub fn to_mat4(self) -> Mat4 {
        let q = self.normalize();
        let xx = q.x * q.x;
        let yy = q.y * q.y;
        let zz = q.z * q.z;
        let xy = q.x * q.y;
        let xz = q.x * q.z;
        let yz = q.y * q.z;
        let wx = q.w * q.x;
        let wy = q.w * q.y;
        let wz = q.w * q.z;
        Mat4 {
            m: [
                1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz),       2.0 * (xz - wy),       0.0,
                2.0 * (xy - wz),       1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx),       0.0,
                2.0 * (xz + wy),       2.0 * (yz - wx),       1.0 - 2.0 * (xx + yy), 0.0,
                0.0,                   0.0,                   0.0,                   1.0,
            ],
        }
    }
}

/// Column-major 4x4 transformation matrix.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Mat4 {
    pub m: [f64; 16],
}

impl Default for Mat4 {
    fn default() -> Self { Self::IDENTITY }
}

impl Mat4 {
    pub const IDENTITY: Self = Self {
        m: [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ],
    };

    pub fn translation(t: Vec3) -> Self {
        let mut out = Self::IDENTITY;
        out.m[12] = t.x;
        out.m[13] = t.y;
        out.m[14] = t.z;
        out
    }

    pub fn scale(s: Vec3) -> Self {
        let mut out = Self::IDENTITY;
        out.m[0] = s.x;
        out.m[5] = s.y;
        out.m[10] = s.z;
        out
    }

    pub fn rotation_x(deg: f64) -> Self {
        let (s, c) = deg.to_radians().sin_cos();
        Self {
            m: [
                1.0, 0.0, 0.0, 0.0,
                0.0, c,   s,   0.0,
                0.0, -s,  c,   0.0,
                0.0, 0.0, 0.0, 1.0,
            ],
        }
    }

    pub fn rotation_y(deg: f64) -> Self {
        let (s, c) = deg.to_radians().sin_cos();
        Self {
            m: [
                c,   0.0, -s,  0.0,
                0.0, 1.0, 0.0, 0.0,
                s,   0.0, c,   0.0,
                0.0, 0.0, 0.0, 1.0,
            ],
        }
    }

    pub fn rotation_z(deg: f64) -> Self {
        let (s, c) = deg.to_radians().sin_cos();
        Self {
            m: [
                c,   s,   0.0, 0.0,
                -s,  c,   0.0, 0.0,
                0.0, 0.0, 1.0, 0.0,
                0.0, 0.0, 0.0, 1.0,
            ],
        }
    }

    pub fn mul(self, rhs: Self) -> Self {
        let mut r = [0.0; 16];
        for col in 0..4 {
            for row in 0..4 {
                r[col * 4 + row] =
                    self.m[0 * 4 + row] * rhs.m[col * 4 + 0]
                    + self.m[1 * 4 + row] * rhs.m[col * 4 + 1]
                    + self.m[2 * 4 + row] * rhs.m[col * 4 + 2]
                    + self.m[3 * 4 + row] * rhs.m[col * 4 + 3];
            }
        }
        Self { m: r }
    }

    pub fn transform_point(self, p: Vec3) -> Vec3 {
        let w = self.m[3] * p.x + self.m[7] * p.y + self.m[11] * p.z + self.m[15];
        let inv_w = if w.abs() > 1e-12 { 1.0 / w } else { 1.0 };
        Vec3::new(
            (self.m[0] * p.x + self.m[4] * p.y + self.m[8] * p.z + self.m[12]) * inv_w,
            (self.m[1] * p.x + self.m[5] * p.y + self.m[9] * p.z + self.m[13]) * inv_w,
            (self.m[2] * p.x + self.m[6] * p.y + self.m[10] * p.z + self.m[14]) * inv_w,
        )
    }

    /// Full 4x4 Gauss-Jordan matrix inverse.
    pub fn inverse(self) -> Option<Self> {
        let mut aug = [[0.0_f64; 8]; 4];
        for r in 0..4 {
            for c in 0..4 {
                aug[r][c] = self.m[c * 4 + r];
            }
            aug[r][r + 4] = 1.0;
        }
        for col in 0..4 {
            let mut pivot_row = col;
            let mut best = aug[col][col].abs();
            for r in (col + 1)..4 {
                if aug[r][col].abs() > best {
                    best = aug[r][col].abs();
                    pivot_row = r;
                }
            }
            if best < 1e-12 {
                return None;
            }
            aug.swap(col, pivot_row);
            let div = aug[col][col];
            for k in 0..8 {
                aug[col][k] /= div;
            }
            for r in 0..4 {
                if r == col { continue; }
                let factor = aug[r][col];
                if factor.abs() > 0.0 {
                    for k in 0..8 {
                        aug[r][k] -= factor * aug[col][k];
                    }
                }
            }
        }
        let mut out = [0.0_f64; 16];
        for r in 0..4 {
            for c in 0..4 {
                out[c * 4 + r] = aug[r][c + 4];
            }
        }
        Some(Self { m: out })
    }

    pub fn perspective(fov_y_rad: f64, aspect: f64, near: f64, far: f64) -> Self {
        let f = 1.0 / (fov_y_rad * 0.5).tan().max(1e-6);
        let nf = 1.0 / (near - far);
        Self {
            m: [
                f / aspect.max(1e-6), 0.0, 0.0, 0.0,
                0.0, f, 0.0, 0.0,
                0.0, 0.0, (far + near) * nf, -1.0,
                0.0, 0.0, 2.0 * far * near * nf, 0.0,
            ],
        }
    }

    pub fn look_at(eye: Vec3, target: Vec3, up: Vec3) -> Self {
        let f = target.sub(eye).normalize();
        let s = f.cross(up).normalize();
        let u = s.cross(f);
        Self {
            m: [
                s.x, u.x, -f.x, 0.0,
                s.y, u.y, -f.y, 0.0,
                s.z, u.z, -f.z, 0.0,
                -s.dot(eye), -u.dot(eye), f.dot(eye), 1.0,
            ],
        }
    }

    pub fn inverse_2d_affine(self) -> Option<Self> {
        let a = self.m[0];
        let b = self.m[4];
        let c = self.m[1];
        let d = self.m[5];
        let tx = self.m[12];
        let ty = self.m[13];
        let det = a * d - b * c;
        if det.abs() < 1e-12 {
            return None;
        }
        let inv = 1.0 / det;
        let ia = d * inv;
        let ib = -b * inv;
        let ic = -c * inv;
        let id = a * inv;
        let itx = -(ia * tx + ib * ty);
        let ity = -(ic * tx + id * ty);
        Some(Self {
            m: [
                ia, ic, 0.0, 0.0,
                ib, id, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.0,
                itx, ity, 0.0, 1.0,
            ],
        })
    }
}

/// Complete 2D/3D layer transform parameters matching AE/compositor conventions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LayerTransform3D {
    pub anchor: Vec3,
    pub position: Vec3,
    /// Percentage scale (100.0 = 1.0x).
    pub scale_pct: Vec3,
    pub orientation_deg: Vec3,
    pub rotation_x_deg: f64,
    pub rotation_y_deg: f64,
    pub rotation_z_deg: f64,
    pub skew_deg: f64,
    /// Opacity 0..100%.
    pub opacity_pct: f64,
}

impl Default for LayerTransform3D {
    fn default() -> Self {
        Self {
            anchor: Vec3::ZERO,
            position: Vec3::ZERO,
            scale_pct: Vec3::new(100.0, 100.0, 100.0),
            orientation_deg: Vec3::ZERO,
            rotation_x_deg: 0.0,
            rotation_y_deg: 0.0,
            rotation_z_deg: 0.0,
            skew_deg: 0.0,
            opacity_pct: 100.0,
        }
    }
}

impl LayerTransform3D {
    pub fn to_matrix(&self) -> Mat4 {
        self.to_matrix_with_quat(None, 0.0)
    }

    pub fn to_matrix_with_quat(&self, orient_quat: Option<Quat>, skew_axis_deg: f64) -> Mat4 {
        let s = Vec3::new(self.scale_pct.x / 100.0, self.scale_pct.y / 100.0, self.scale_pct.z / 100.0);
        let mut skew_m = Mat4::IDENTITY;
        skew_m.m[4] = self.skew_deg.to_radians().tan();
        let skew_total = if skew_axis_deg.abs() > 1e-6 {
            Mat4::rotation_z(skew_axis_deg).mul(skew_m).mul(Mat4::rotation_z(-skew_axis_deg))
        } else {
            skew_m
        };
        let orient_m = match orient_quat {
            Some(q) => q.to_mat4(),
            None => Mat4::rotation_z(self.orientation_deg.z)
                .mul(Mat4::rotation_y(self.orientation_deg.y))
                .mul(Mat4::rotation_x(self.orientation_deg.x)),
        };

        Mat4::translation(self.position)
            .mul(orient_m)
            .mul(Mat4::rotation_z(self.rotation_z_deg))
            .mul(Mat4::rotation_y(self.rotation_y_deg))
            .mul(Mat4::rotation_x(self.rotation_x_deg))
            .mul(skew_total)
            .mul(Mat4::scale(s))
            .mul(Mat4::translation(self.anchor.scale(-1.0)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mat4_inverse_and_quat_slerp_work() {
        let m = Mat4::translation(Vec3::new(120.0, -45.0, 300.0))
            .mul(Mat4::rotation_y(37.0))
            .mul(Mat4::rotation_x(-18.0))
            .mul(Mat4::scale(Vec3::new(1.5, 2.0, 0.75)));
        let inv = m.inverse().expect("invertible transform");
        let prod = m.mul(inv);
        for r in 0..4 {
            for c in 0..4 {
                let target = if r == c { 1.0 } else { 0.0 };
                assert!((prod.m[c * 4 + r] - target).abs() < 1e-8);
            }
        }
        let qa = Quat::from_euler_zyx_deg(Vec3::new(0.0, 0.0, 0.0));
        let qb = Quat::from_euler_zyx_deg(Vec3::new(0.0, 90.0, 0.0));
        let mid = qa.slerp(qb, 0.5);
        let pt = mid.to_mat4().transform_point(Vec3::new(0.0, 0.0, 1.0));
        assert!((pt.x - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-6);
        assert!((pt.z - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-6);
    }
}

