use crate::vec::{Quat, Vec2, Vec3};
use prism_time::Tick;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum InterpType {
    Linear,
    Hold,
    Bezier,
    AutoBezier,
    ContinuousBezier,
    EasyEase,
    EaseIn,
    EaseOut,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BezierHandle {
    /// Influence along time axis (0.01..1.0, typically 0.333 for Easy Ease).
    pub influence: f64,
    /// Normalized tangent slope factor (0.0 = flat velocity for Easy Ease, 1.0 = linear average velocity).
    pub speed_factor: f64,
}

impl Default for BezierHandle {
    fn default() -> Self {
        Self { influence: 0.3333, speed_factor: 0.0 }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Keyframe<T> {
    pub time: Tick,
    pub value: T,
    pub interp_in: InterpType,
    pub interp_out: InterpType,
    pub handle_in: BezierHandle,
    pub handle_out: BezierHandle,
    pub spatial_in: [f64; 3],
    pub spatial_out: [f64; 3],
    pub roving: bool,
}

impl<T> Keyframe<T> {
    pub fn new(time: Tick, value: T, interp: InterpType) -> Self {
        let (handle_in, handle_out) = match interp {
            InterpType::EasyEase => (
                BezierHandle { influence: 0.3333, speed_factor: 0.0 },
                BezierHandle { influence: 0.3333, speed_factor: 0.0 },
            ),
            InterpType::EaseIn => (
                BezierHandle { influence: 0.3333, speed_factor: 0.0 },
                BezierHandle { influence: 0.3333, speed_factor: 1.0 },
            ),
            InterpType::EaseOut => (
                BezierHandle { influence: 0.3333, speed_factor: 1.0 },
                BezierHandle { influence: 0.3333, speed_factor: 0.0 },
            ),
            _ => (
                BezierHandle { influence: 0.3333, speed_factor: 1.0 },
                BezierHandle { influence: 0.3333, speed_factor: 1.0 },
            ),
        };
        Self {
            time,
            value,
            interp_in: interp,
            interp_out: interp,
            handle_in,
            handle_out,
            spatial_in: [0.0; 3],
            spatial_out: [0.0; 3],
            roving: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LoopMode {
    Cycle,
    PingPong,
    Offset,
    Continue,
}

pub trait Interpolatable: Clone {
    fn lerp_val(&self, other: &Self, t: f64) -> Self;
    fn add_delta(&self, other_minus_base: &Self) -> Self;
    fn sub_val(&self, other: &Self) -> Self;
    fn scale_val(&self, s: f64) -> Self;
    fn scalar_magnitude(&self) -> f64;
}

impl Interpolatable for f64 {
    fn lerp_val(&self, other: &Self, t: f64) -> Self { self + (other - self) * t }
    fn add_delta(&self, delta: &Self) -> Self { self + delta }
    fn sub_val(&self, other: &Self) -> Self { self - other }
    fn scale_val(&self, s: f64) -> Self { self * s }
    fn scalar_magnitude(&self) -> f64 { self.abs() }
}

impl Interpolatable for [f64; 2] {
    fn lerp_val(&self, o: &Self, t: f64) -> Self {
        [self[0] + (o[0] - self[0]) * t, self[1] + (o[1] - self[1]) * t]
    }
    fn add_delta(&self, d: &Self) -> Self { [self[0] + d[0], self[1] + d[1]] }
    fn sub_val(&self, o: &Self) -> Self { [self[0] - o[0], self[1] - o[1]] }
    fn scale_val(&self, s: f64) -> Self { [self[0] * s, self[1] * s] }
    fn scalar_magnitude(&self) -> f64 { (self[0] * self[0] + self[1] * self[1]).sqrt() }
}

impl Interpolatable for [f64; 3] {
    fn lerp_val(&self, o: &Self, t: f64) -> Self {
        [
            self[0] + (o[0] - self[0]) * t,
            self[1] + (o[1] - self[1]) * t,
            self[2] + (o[2] - self[2]) * t,
        ]
    }
    fn add_delta(&self, d: &Self) -> Self { [self[0] + d[0], self[1] + d[1], self[2] + d[2]] }
    fn sub_val(&self, o: &Self) -> Self { [self[0] - o[0], self[1] - o[1], self[2] - o[2]] }
    fn scale_val(&self, s: f64) -> Self { [self[0] * s, self[1] * s, self[2] * s] }
    fn scalar_magnitude(&self) -> f64 {
        (self[0] * self[0] + self[1] * self[1] + self[2] * self[2]).sqrt()
    }
}

impl Interpolatable for [f64; 4] {
    fn lerp_val(&self, o: &Self, t: f64) -> Self {
        [
            self[0] + (o[0] - self[0]) * t,
            self[1] + (o[1] - self[1]) * t,
            self[2] + (o[2] - self[2]) * t,
            self[3] + (o[3] - self[3]) * t,
        ]
    }
    fn add_delta(&self, d: &Self) -> Self {
        [self[0] + d[0], self[1] + d[1], self[2] + d[2], self[3] + d[3]]
    }
    fn sub_val(&self, o: &Self) -> Self {
        [self[0] - o[0], self[1] - o[1], self[2] - o[2], self[3] - o[3]]
    }
    fn scale_val(&self, s: f64) -> Self { [self[0] * s, self[1] * s, self[2] * s, self[3] * s] }
    fn scalar_magnitude(&self) -> f64 {
        (self[0] * self[0] + self[1] * self[1] + self[2] * self[2] + self[3] * self[3]).sqrt()
    }
}

impl Interpolatable for Vec2 {
    fn lerp_val(&self, o: &Self, t: f64) -> Self { self.lerp(*o, t) }
    fn add_delta(&self, d: &Self) -> Self { Self::new(self.x + d.x, self.y + d.y) }
    fn sub_val(&self, o: &Self) -> Self { Self::new(self.x - o.x, self.y - o.y) }
    fn scale_val(&self, s: f64) -> Self { Self::new(self.x * s, self.y * s) }
    fn scalar_magnitude(&self) -> f64 { self.length() }
}

impl Interpolatable for Vec3 {
    fn lerp_val(&self, o: &Self, t: f64) -> Self { self.lerp(*o, t) }
    fn add_delta(&self, d: &Self) -> Self { self.add(*d) }
    fn sub_val(&self, o: &Self) -> Self { self.sub(*o) }
    fn scale_val(&self, s: f64) -> Self { self.scale(s) }
    fn scalar_magnitude(&self) -> f64 { self.length() }
}

impl Interpolatable for Quat {
    fn lerp_val(&self, o: &Self, t: f64) -> Self { self.slerp(*o, t) }
    fn add_delta(&self, d: &Self) -> Self { self.mul(*d).normalize() }
    fn sub_val(&self, o: &Self) -> Self {
        let inv = Quat { x: -o.x, y: -o.y, z: -o.z, w: o.w }.normalize();
        self.mul(inv).normalize()
    }
    fn scale_val(&self, s: f64) -> Self { Quat::IDENTITY.slerp(*self, s) }
    fn scalar_magnitude(&self) -> f64 {
        2.0 * self.w.abs().clamp(0.0, 1.0).acos()
    }
}

/// Evaluate cubic Bezier ease curve (x1, y1, x2, y2) at time fraction u in [0, 1].
pub fn eval_cubic_bezier_time(u: f64, x1: f64, y1: f64, x2: f64, y2: f64) -> f64 {
    let u = u.clamp(0.0, 1.0);
    if u <= 0.0 { return 0.0; }
    if u >= 1.0 { return 1.0; }

    let x1 = x1.clamp(0.001, 0.999);
    let x2 = x2.clamp(0.001, 0.999);

    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    let mut s = u;
    for _ in 0..16 {
        let inv = 1.0 - s;
        let xs = 3.0 * inv * inv * s * x1 + 3.0 * inv * s * s * x2 + s * s * s;
        let err = xs - u;
        if err.abs() < 1e-9 {
            break;
        }
        if err < 0.0 { lo = s; } else { hi = s; }
        let dx = 3.0 * inv * inv * x1 + 6.0 * inv * s * (x2 - x1) + 3.0 * s * s * (1.0 - x2);
        if dx.abs() > 1e-7 {
            let next = s - err / dx;
            s = if next > lo && next < hi { next } else { 0.5 * (lo + hi) };
        } else {
            s = 0.5 * (lo + hi);
        }
    }
    let inv = 1.0 - s;
    3.0 * inv * inv * s * y1 + 3.0 * inv * s * s * y2 + s * s * s
}

/// Evaluate a 3D cubic spatial Bezier segment `[p0, p0 + out_tan, p1 + in_tan, p1]` at `s in [0, 1]`.
pub fn eval_spatial_bezier(p0: Vec3, out_tan: Vec3, in_tan: Vec3, p1: Vec3, s: f64) -> Vec3 {
    let s = s.clamp(0.0, 1.0);
    let inv = 1.0 - s;
    let c1 = p0.add(out_tan);
    let c2 = p1.add(in_tan);
    let w0 = inv * inv * inv;
    let w1 = 3.0 * inv * inv * s;
    let w2 = 3.0 * inv * s * s;
    let w3 = s * s * s;
    Vec3::new(
        w0 * p0.x + w1 * c1.x + w2 * c2.x + w3 * p1.x,
        w0 * p0.y + w1 * c1.y + w2 * c2.y + w3 * p1.y,
        w0 * p0.z + w1 * c1.z + w2 * c2.z + w3 * p1.z,
    )
}

/// Computes the total arc length and builds a 32-sample cumulative arc-length LUT for constant-speed travel.
pub fn spatial_segment_arc_lut(p0: Vec3, out_tan: Vec3, in_tan: Vec3, p1: Vec3) -> [f64; 33] {
    let mut lut = [0.0_f64; 33];
    let mut prev = p0;
    let mut accum = 0.0_f64;
    for i in 1..=32 {
        let s = i as f64 / 32.0;
        let pt = eval_spatial_bezier(p0, out_tan, in_tan, p1, s);
        accum += pt.sub(prev).length();
        lut[i] = accum;
        prev = pt;
    }
    lut
}

pub fn arc_fraction_to_param(lut: &[f64; 33], alpha: f64) -> f64 {
    let alpha = alpha.clamp(0.0, 1.0);
    let total = lut[32];
    if total <= 1e-9 {
        return alpha;
    }
    let target = alpha * total;
    for i in 0..32 {
        if target <= lut[i + 1] {
            let span = (lut[i + 1] - lut[i]).max(1e-12);
            let frac = (target - lut[i]) / span;
            return (i as f64 + frac) / 32.0;
        }
    }
    1.0
}

fn auto_catmull_factor<T: Interpolatable>(
    keyframes: &[Keyframe<T>],
    idx: usize,
    seg_span: f64,
    seg_delta: f64,
) -> f64 {
    if idx == 0 || idx + 1 >= keyframes.len() || seg_delta <= 1e-9 {
        return 0.0;
    }
    let k_prev = &keyframes[idx - 1];
    let k_next = &keyframes[idx + 1];
    let total_dt = (k_next.time.0 - k_prev.time.0).max(1) as f64;
    let slope = k_next.value.sub_val(&k_prev.value).scalar_magnitude() / total_dt;
    let avg_slope = seg_delta / seg_span.max(1.0);
    if avg_slope <= 1e-12 { 0.0 } else { (slope / avg_slope).clamp(0.0, 2.5) }
}

/// Animatable property track storing base value, keyframes, and optional expression source.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PropertyTrack<T> {
    pub default_value: T,
    pub keyframes: Vec<Keyframe<T>>,
    pub expression: Option<String>,
}

impl<T: Interpolatable> PropertyTrack<T> {
    pub fn constant(value: T) -> Self {
        Self { default_value: value, keyframes: Vec::new(), expression: None }
    }

    pub fn insert_keyframe(&mut self, kf: Keyframe<T>) {
        if let Some(existing) = self.keyframes.iter_mut().find(|k| k.time == kf.time) {
            *existing = kf;
        } else {
            self.keyframes.push(kf);
            self.keyframes.sort_by_key(|k| k.time);
        }
    }

    fn segment_alpha(&self, idx: usize, u: f64) -> f64 {
        let k0 = &self.keyframes[idx];
        let k1 = &self.keyframes[idx + 1];
        if k0.interp_out == InterpType::Linear && k1.interp_in == InterpType::Linear {
            return u;
        }
        let span = (k1.time.0 - k0.time.0).max(1) as f64;
        let seg_delta = k1.value.sub_val(&k0.value).scalar_magnitude();

        let s0 = match k0.interp_out {
            InterpType::AutoBezier | InterpType::ContinuousBezier => {
                auto_catmull_factor(&self.keyframes, idx, span, seg_delta)
            }
            _ => k0.handle_out.speed_factor,
        };
        let s1 = match k1.interp_in {
            InterpType::AutoBezier | InterpType::ContinuousBezier => {
                auto_catmull_factor(&self.keyframes, idx + 1, span, seg_delta)
            }
            _ => k1.handle_in.speed_factor,
        };

        let x1 = k0.handle_out.influence.clamp(0.01, 0.99);
        let y1 = x1 * s0;
        let x2 = 1.0 - k1.handle_in.influence.clamp(0.01, 0.99);
        let y2 = 1.0 - (1.0 - x2) * s1;
        eval_cubic_bezier_time(u, x1, y1, x2, y2)
    }

    pub fn evaluate(&self, t: Tick) -> T {
        if self.keyframes.is_empty() {
            return self.default_value.clone();
        }
        if t <= self.keyframes[0].time {
            return self.keyframes[0].value.clone();
        }
        let last = self.keyframes.len() - 1;
        if t >= self.keyframes[last].time {
            return self.keyframes[last].value.clone();
        }
        let idx = self.keyframes.partition_point(|k| k.time <= t).saturating_sub(1);
        let k0 = &self.keyframes[idx];
        let k1 = &self.keyframes[idx + 1];

        if k0.interp_out == InterpType::Hold || k1.interp_in == InterpType::Hold {
            return k0.value.clone();
        }
        let span = (k1.time.0 - k0.time.0).max(1) as f64;
        let u = (t.0 - k0.time.0) as f64 / span;
        let alpha = self.segment_alpha(idx, u);
        k0.value.lerp_val(&k1.value, alpha)
    }

    /// Instantaneous rate of change (units per second) at tick `t` for Speed Graph & `velocityAtTime`.
    pub fn evaluate_velocity(&self, t: Tick) -> T {
        let eps = Tick::from_seconds(0.0005);
        let t0 = Tick(t.0 - eps.0);
        let t1 = Tick(t.0 + eps.0);
        let v0 = self.evaluate(t0);
        let v1 = self.evaluate(t1);
        let dt = (t1.0 - t0.0).max(1) as f64 / prism_time::TICKS_PER_SECOND as f64;
        v1.sub_val(&v0).scale_val(1.0 / dt)
    }

    /// Evaluate with `loopOut(mode)` post-last-keyframe behavior.
    pub fn evaluate_loop_out(&self, t: Tick, mode: LoopMode) -> T {
        if self.keyframes.len() < 2 {
            return self.evaluate(t);
        }
        let first = self.keyframes.first().unwrap();
        let last = self.keyframes.last().unwrap();
        if t <= last.time {
            return self.evaluate(t);
        }
        let span = (last.time.0 - first.time.0).max(1);
        let elapsed = t.0 - last.time.0;
        match mode {
            LoopMode::Cycle => {
                let phase = elapsed % span;
                self.evaluate(Tick(first.time.0 + phase))
            }
            LoopMode::PingPong => {
                let cycle = elapsed / span;
                let rem = elapsed % span;
                let sample = if cycle % 2 == 0 {
                    last.time.0 - rem
                } else {
                    first.time.0 + rem
                };
                self.evaluate(Tick(sample))
            }
            LoopMode::Offset => {
                let cycles = (elapsed / span) + 1;
                let phase = elapsed % span;
                let delta = last.value.sub_val(&first.value).scale_val(cycles as f64);
                self.evaluate(Tick(first.time.0 + phase)).add_delta(&delta)
            }
            LoopMode::Continue => {
                let dt_extra = elapsed as f64 / prism_time::TICKS_PER_SECOND as f64;
                let eps = Tick::from_seconds(0.0005).min(Tick((span / 4).max(1)));
                let v0 = self.evaluate(Tick(last.time.0 - eps.0));
                let dt_v = eps.to_seconds().max(1e-6);
                let vel = last.value.sub_val(&v0).scale_val(1.0 / dt_v);
                last.value.add_delta(&vel.scale_val(dt_extra))
            }
        }
    }

    /// Evaluate with `loopIn(mode)` pre-first-keyframe behavior.
    pub fn evaluate_loop_in(&self, t: Tick, mode: LoopMode) -> T {
        if self.keyframes.len() < 2 {
            return self.evaluate(t);
        }
        let first = self.keyframes.first().unwrap();
        let last = self.keyframes.last().unwrap();
        if t >= first.time {
            return self.evaluate(t);
        }
        let span = (last.time.0 - first.time.0).max(1);
        let before = first.time.0 - t.0;
        match mode {
            LoopMode::Cycle => {
                let phase = span - (before % span);
                self.evaluate(Tick(first.time.0 + (phase % span)))
            }
            LoopMode::PingPong => {
                let cycle = before / span;
                let rem = before % span;
                let sample = if cycle % 2 == 0 {
                    first.time.0 + rem
                } else {
                    last.time.0 - rem
                };
                self.evaluate(Tick(sample))
            }
            LoopMode::Offset => {
                let cycles = (before / span) + 1;
                let phase = span - (before % span);
                let delta = last.value.sub_val(&first.value).scale_val(-(cycles as f64));
                self.evaluate(Tick(first.time.0 + (phase % span))).add_delta(&delta)
            }
            LoopMode::Continue => {
                let dt_before = before as f64 / prism_time::TICKS_PER_SECOND as f64;
                let eps = Tick::from_seconds(0.0005).min(Tick((span / 4).max(1)));
                let v1 = self.evaluate(Tick(first.time.0 + eps.0));
                let dt_v = eps.to_seconds().max(1e-6);
                let vel = v1.sub_val(&first.value).scale_val(1.0 / dt_v);
                first.value.add_delta(&vel.scale_val(-dt_before))
            }
        }
    }
}

impl PropertyTrack<Vec3> {
    /// Redistributes timestamps on consecutive `roving: true` keyframes proportionally to 3D path arc lengths
    /// between anchor keyframes, guaranteeing uniform speed along complex multi-point motion paths.
    pub fn resolve_roving_times(&mut self) {
        let n = self.keyframes.len();
        if n < 3 {
            return;
        }
        let mut i = 0;
        while i < n {
            if !self.keyframes[i].roving {
                let mut j = i + 1;
                while j < n && self.keyframes[j].roving {
                    j += 1;
                }
                if j > i + 1 && j < n {
                    // Span [i..=j] has roving interior keys (i+1 .. j-1)
                    let mut cum_len = vec![0.0_f64; j - i + 1];
                    for k in i..j {
                        let lut = spatial_segment_arc_lut(
                            self.keyframes[k].value,
                            Vec3::new(self.keyframes[k].spatial_out[0], self.keyframes[k].spatial_out[1], self.keyframes[k].spatial_out[2]),
                            Vec3::new(self.keyframes[k + 1].spatial_in[0], self.keyframes[k + 1].spatial_in[1], self.keyframes[k + 1].spatial_in[2]),
                            self.keyframes[k + 1].value,
                        );
                        cum_len[k - i + 1] = cum_len[k - i] + lut[32];
                    }
                    let total = cum_len[j - i].max(1e-9);
                    let t0 = self.keyframes[i].time.0;
                    let dt = (self.keyframes[j].time.0 - t0).max(0) as f64;
                    for k in (i + 1)..j {
                        let frac = cum_len[k - i] / total;
                        self.keyframes[k].time = Tick(t0 + (dt * frac).round() as i64);
                    }
                }
                i = j;
            } else {
                i += 1;
            }
        }
    }

    /// Evaluates 3D spatial position using arc-length-parameterized cubic Bezier motion paths
    /// whenever `spatial_in` / `spatial_out` tangents are present.
    pub fn evaluate_spatial(&self, t: Tick) -> Vec3 {
        if self.keyframes.is_empty() {
            return self.default_value;
        }
        if t <= self.keyframes[0].time {
            return self.keyframes[0].value;
        }
        let last = self.keyframes.len() - 1;
        if t >= self.keyframes[last].time {
            return self.keyframes[last].value;
        }
        let idx = self.keyframes.partition_point(|k| k.time <= t).saturating_sub(1);
        let k0 = &self.keyframes[idx];
        let k1 = &self.keyframes[idx + 1];

        if k0.interp_out == InterpType::Hold || k1.interp_in == InterpType::Hold {
            return k0.value;
        }
        let span = (k1.time.0 - k0.time.0).max(1) as f64;
        let u = (t.0 - k0.time.0) as f64 / span;
        let alpha = self.segment_alpha(idx, u);

        let t_out = Vec3::new(k0.spatial_out[0], k0.spatial_out[1], k0.spatial_out[2]);
        let t_in = Vec3::new(k1.spatial_in[0], k1.spatial_in[1], k1.spatial_in[2]);
        if t_out.length() < 1e-9 && t_in.length() < 1e-9 {
            return k0.value.lerp(k1.value, alpha);
        }
        let lut = spatial_segment_arc_lut(k0.value, t_out, t_in, k1.value);
        let s = arc_fraction_to_param(&lut, alpha);
        eval_spatial_bezier(k0.value, t_out, t_in, k1.value, s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hold_and_linear_keyframes() {
        let mut track = PropertyTrack::constant(0.0);
        track.insert_keyframe(Keyframe::new(Tick::from_seconds(0.0), 10.0, InterpType::Linear));
        track.insert_keyframe(Keyframe::new(Tick::from_seconds(2.0), 50.0, InterpType::Linear));
        assert!((track.evaluate(Tick::from_seconds(1.0)) - 30.0).abs() < 1e-6);

        let mut hold_track = PropertyTrack::constant(0.0);
        hold_track.insert_keyframe(Keyframe::new(Tick::from_seconds(0.0), 10.0, InterpType::Hold));
        hold_track.insert_keyframe(Keyframe::new(Tick::from_seconds(2.0), 50.0, InterpType::Linear));
        assert!((hold_track.evaluate(Tick::from_seconds(1.9)) - 10.0).abs() < 1e-6);
    }

    #[test]
    fn easy_ease_symmetry_and_velocity() {
        let mid = eval_cubic_bezier_time(0.5, 0.3333, 0.0, 0.6667, 1.0);
        assert!((mid - 0.5).abs() < 1e-4, "mid={mid}");
        let slow_start = eval_cubic_bezier_time(0.15, 0.3333, 0.0, 0.6667, 1.0);
        assert!(slow_start < 0.10, "expected slow ease-out start, got {slow_start}");

        let mut tr = PropertyTrack::constant(0.0);
        tr.insert_keyframe(Keyframe::new(Tick::from_seconds(0.0), 0.0, InterpType::Linear));
        tr.insert_keyframe(Keyframe::new(Tick::from_seconds(2.0), 100.0, InterpType::Linear));
        assert!((tr.evaluate_velocity(Tick::from_seconds(1.0)) - 50.0).abs() < 0.1);
    }

    #[test]
    fn spatial_bezier_and_roving_paths_work() {
        let mut tr = PropertyTrack::constant(Vec3::ZERO);
        let mut k0 = Keyframe::new(Tick::from_seconds(0.0), Vec3::new(0.0, 0.0, 0.0), InterpType::Linear);
        k0.spatial_out = [0.0, 200.0, 0.0];
        let mut k1 = Keyframe::new(Tick::from_seconds(2.0), Vec3::new(200.0, 0.0, 0.0), InterpType::Linear);
        k1.spatial_in = [0.0, 200.0, 0.0];
        tr.insert_keyframe(k0);
        tr.insert_keyframe(k1);
        let mid = tr.evaluate_spatial(Tick::from_seconds(1.0));
        assert!(mid.y > 100.0 && (mid.x - 100.0).abs() < 1e-4, "curved arch y={}", mid.y);

        let mut rov = PropertyTrack::constant(Vec3::ZERO);
        rov.insert_keyframe(Keyframe::new(Tick::from_seconds(0.0), Vec3::ZERO, InterpType::Linear));
        let mut k_mid = Keyframe::new(Tick::from_seconds(0.1), Vec3::new(100.0, 0.0, 0.0), InterpType::Linear);
        k_mid.roving = true;
        rov.insert_keyframe(k_mid);
        rov.insert_keyframe(Keyframe::new(Tick::from_seconds(4.0), Vec3::new(400.0, 0.0, 0.0), InterpType::Linear));
        rov.resolve_roving_times();
        assert!((rov.keyframes[1].time.to_seconds() - 1.0).abs() < 1e-3);
    }

    #[test]
    fn loop_out_and_in_work() {
        let mut track = PropertyTrack::constant(0.0);
        track.insert_keyframe(Keyframe::new(Tick::from_seconds(0.0), 0.0, InterpType::Linear));
        track.insert_keyframe(Keyframe::new(Tick::from_seconds(1.0), 100.0, InterpType::Linear));
        assert!((track.evaluate_loop_out(Tick::from_seconds(1.5), LoopMode::Cycle) - 50.0).abs() < 1e-4);
        assert!((track.evaluate_loop_out(Tick::from_seconds(1.25), LoopMode::PingPong) - 75.0).abs() < 1e-4);
        assert!((track.evaluate_loop_out(Tick::from_seconds(1.5), LoopMode::Offset) - 150.0).abs() < 1e-4);
        assert!((track.evaluate_loop_out(Tick::from_seconds(2.0), LoopMode::Continue) - 200.0).abs() < 0.2);
        assert!((track.evaluate_loop_in(Tick::from_seconds(-0.5), LoopMode::Cycle) - 50.0).abs() < 1e-4);
    }
}

