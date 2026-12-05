//! Deterministic seeded particle simulation engine (Burst, Rain, Snow, Sparkles, Fire, Smoke)
//! with windowed continuous emission (unlimited timeline length), 2D curl turbulence,
//! floor bounce restitution, and velocity motion-streak trails.

use prism_color::{blend_pixel, BlendMode, PixelBuffer};
use prism_math::expr::value_noise_2d;

#[derive(Debug, Clone, Copy)]
pub struct ParticleParams {
    pub seed: u32,
    /// 0=Burst/Fountain, 1=Rain, 2=Snow, 3=Sparkles, 4=Fire, 5=Smoke
    pub preset_kind: usize,
    pub birth_rate: f32,
    pub lifetime_sec: f32,
    pub velocity: f32,
    pub gravity: f32,
    pub turbulence: f32,
    pub size_px: f32,
    pub emitter_pos: [f32; 2],
    pub color_birth: [f32; 4],
    pub color_death: [f32; 4],
    pub additive: bool,
    pub floor_bounce: f32,
    pub trail_steps: usize,
}

impl Default for ParticleParams {
    fn default() -> Self {
        Self {
            seed: 42,
            preset_kind: 0,
            birth_rate: 80.0,
            lifetime_sec: 2.0,
            velocity: 180.0,
            gravity: 160.0,
            turbulence: 40.0,
            size_px: 10.0,
            emitter_pos: [0.5, 0.5],
            color_birth: [1.0, 0.85, 0.4, 1.0],
            color_death: [0.9, 0.2, 0.05, 0.0],
            additive: true,
            floor_bounce: 0.35,
            trail_steps: 2,
        }
    }
}

#[inline]
fn rng_f32(seed: u32, idx: u32, salt: u32) -> f32 {
    let mut x = seed ^ idx.wrapping_mul(0x9e37_79b9) ^ salt.wrapping_mul(0x85eb_ca6b);
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    (x & 0x00ff_ffff) as f32 / 16_777_215.0
}

#[inline]
fn curl_offset_2d(x: f64, y: f64, scale: f64) -> (f32, f32) {
    let eps = 0.25;
    let psi_y1 = value_noise_2d(x * scale, (y + eps) * scale);
    let psi_y0 = value_noise_2d(x * scale, (y - eps) * scale);
    let psi_x1 = value_noise_2d((x + eps) * scale, y * scale);
    let psi_x0 = value_noise_2d((x - eps) * scale, y * scale);
    let u = ((psi_y1 - psi_y0) / (2.0 * eps)) as f32;
    let v = (-(psi_x1 - psi_x0) / (2.0 * eps)) as f32;
    (u, v)
}

fn eval_particle_pos(
    i: u32,
    age: f32,
    w: f32,
    h: f32,
    ex: f32,
    ey: f32,
    p: &ParticleParams,
) -> (f32, f32) {
    let r0 = rng_f32(p.seed, i, 1);
    let r1 = rng_f32(p.seed, i, 2);
    let r2 = rng_f32(p.seed, i, 3);
    let r3 = rng_f32(p.seed, i, 4);

    let (mut px, mut py) = match p.preset_kind {
        // 1 = Rain (angled fast streaks from top)
        1 => {
            let sx = r0 * w;
            let sy = -20.0 + (r1 * h * 0.2);
            (
                sx + age * p.velocity * 0.12,
                (sy + age * (p.velocity + p.gravity)).rem_euclid(h + 40.0) - 20.0,
            )
        }
        // 2 = Snow (drifting curl from top)
        2 => {
            let sx = r0 * w;
            let sy = (r1 * h + age * p.velocity * 0.35).rem_euclid(h + 20.0) - 10.0;
            let (cu, _cv) = curl_offset_2d(sx as f64 + age as f64 * 12.0, sy as f64, 0.015);
            (sx + cu * p.turbulence * 0.8 + (age * 2.2 + r2 * 6.28).sin() * 14.0, sy)
        }
        // 3 = Sparkles
        3 => {
            let bx = r0 * w;
            let by = r1 * h;
            let (cu, cv) = curl_offset_2d(bx as f64 + age as f64 * 8.0, by as f64 + r3 as f64 * 10.0, 0.02);
            (bx + cu * p.turbulence * 0.5, by + cv * p.turbulence * 0.5)
        }
        // 4/5 = Fire / Smoke rising plume with curl vortices
        4 | 5 => {
            let spread = (r0 - 0.5) * 60.0;
            let vx = (r1 - 0.5) * p.turbulence * 0.5;
            let vy = -(p.velocity * (0.6 + r2 * 0.6));
            let bx = ex + spread + vx * age;
            let by = ey + vy * age - 0.5 * p.gravity * 0.2 * age * age;
            let (cu, cv) = curl_offset_2d(bx as f64 + r3 as f64 * 30.0, by as f64, 0.02);
            (bx + cu * p.turbulence * age * 0.4, by + cv * p.turbulence * age * 0.2)
        }
        // 0 = Radial Burst / Fountain
        _ => {
            let ang = r0 * std::f32::consts::TAU;
            let spd = p.velocity * (0.35 + 0.65 * r1);
            let bx = ex + ang.cos() * spd * age;
            let by = ey + ang.sin() * spd * age + 0.5 * p.gravity * age * age;
            let (cu, cv) = curl_offset_2d(bx as f64 + r2 as f64 * 50.0, by as f64 + r3 as f64 * 50.0, 0.018);
            (bx + cu * p.turbulence * age * 0.45, by + cv * p.turbulence * age * 0.45)
        }
    };

    // Floor restitution bounce on Burst/Fountain (`y = h - 4`)
    let floor_y = h - 4.0;
    if p.preset_kind == 0 && p.floor_bounce > 0.01 && py > floor_y {
        let over = py - floor_y;
        py = floor_y - over * p.floor_bounce.clamp(0.05, 0.9);
        px += (r3 - 0.5) * over * 0.2;
    }

    (px, py)
}

pub fn render_particles(src: &PixelBuffer, time_sec: f64, p: &ParticleParams) -> PixelBuffer {
    if src.width == 0 || src.height == 0 || p.birth_rate <= 0.0 || p.lifetime_sec <= 0.01 {
        return src.clone();
    }
    let mut out = src.clone();
    let dt = time_sec.max(0.0) as f32;
    let rate = p.birth_rate.max(0.1);
    let life = p.lifetime_sec;

    // Windowed birth range: stays constant-work O(birth_rate * lifetime) even hours into the timeline!
    let birth_offset = life * 0.5;
    let i_min = (((dt - life + birth_offset) * rate).floor().max(0.0)) as u32;
    let i_max = (((dt + birth_offset) * rate).ceil().max(0.0)) as u32;
    let span = i_max.saturating_sub(i_min).min(6000);

    let w = src.width as f32;
    let h = src.height as f32;
    let ex = p.emitter_pos[0] * w;
    let ey = p.emitter_pos[1] * h;
    let trails = p.trail_steps.clamp(1, 5);
    let mode = if p.additive { BlendMode::Add } else { BlendMode::Normal };

    for offset in 0..=span {
        let i = i_min + offset;
        let birth_t = i as f32 / rate - birth_offset;
        let age = dt - birth_t;
        if age < 0.0 || age > life {
            continue;
        }
        let life_u = (age / life).clamp(0.0, 1.0);
        let r3 = rng_f32(p.seed, i, 4);
        let env = (life_u * 4.0).min(1.0) * (1.0 - life_u);
        let rad = (p.size_px * (0.4 + 0.6 * r3) * (0.6 + 0.4 * env)).max(1.0);
        let base_col = [
            p.color_birth[0] + (p.color_death[0] - p.color_birth[0]) * life_u,
            p.color_birth[1] + (p.color_death[1] - p.color_birth[1]) * life_u,
            p.color_birth[2] + (p.color_death[2] - p.color_birth[2]) * life_u,
            (p.color_birth[3] + (p.color_death[3] - p.color_birth[3]) * life_u) * env,
        ];

        for tr in 0..trails {
            let tr_age = (age - tr as f32 * 0.014).max(0.0);
            let tr_fade = 1.0 / (1.0 + tr as f32 * 1.4);
            let (px, py) = eval_particle_pos(i, tr_age, w, h, ex, ey, p);

            let min_x = ((px - rad).floor() as i32).max(0);
            let max_x = ((px + rad).ceil() as i32).min(src.width as i32 - 1);
            let min_y = ((py - rad).floor() as i32).max(0);
            let max_y = ((py + rad).ceil() as i32).min(src.height as i32 - 1);
            let inv_r2 = 1.0 / (rad * rad).max(1.0);

            for y in min_y..=max_y {
                let dy = y as f32 - py;
                for x in min_x..=max_x {
                    let dx = x as f32 - px;
                    let d2 = (dx * dx + dy * dy) * inv_r2;
                    if d2 < 1.0 {
                        let falloff = (1.0 - d2).powi(2) * tr_fade;
                        let a = (base_col[3] * falloff).clamp(0.0, 1.0);
                        let splat = [base_col[0] * a, base_col[1] * a, base_col[2] * a, a];
                        let idx = y as usize * src.width as usize + x as usize;
                        out.data[idx] = blend_pixel(out.data[idx], splat, 1.0, mode, idx as u32);
                    }
                }
            }
        }
    }
    out
}

