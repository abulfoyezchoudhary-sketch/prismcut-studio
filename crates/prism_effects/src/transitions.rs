//! Dual-input Transition Engine evaluating clip A -> clip B at progress t in [0.0, 1.0].

use crate::blur::{directional_blur, gaussian_blur, radial_zoom_blur};
use crate::distort::{digital_glitch, rgb_split, ripple};
use crate::extra::{procedural_light_leak, optical_lens_flare};
use crate::glow::{apply_deep_glow, apply_light_sweep, DeepGlowParams};
use crate::stylize::pixelate_mosaic;
use prism_color::PixelBuffer;
use prism_math::expr::value_noise_2d;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TransitionKind {
    CrossDissolve,
    DipToBlack,
    DipToWhite,
    AdditiveDissolve,
    LinearWipe,
    RadialWipe,
    ClockWipe,
    IrisWipe,
    VenetianBlinds,
    PushLeft,
    PushRight,
    SlideOver,
    ZoomIn,
    ZoomOut,
    Spin,
    CardFlip3D,
    BlurDissolve,
    ZoomBlurTransition,
    GlowDissolve,
    Flash,
    GlitchTransition,
    RgbSplitTransition,
    FilmBurn,
    FractalDissolve,
    DipToColor,
    SmoothFade,
    BoxWipe,
    DiamondWipe,
    CheckerboardWipe,
    SplitHorizontal,
    SplitVertical,
    PushUp,
    PushDown,
    WhipPan,
    Flip2DHorizontal,
    RadialBlurTransition,
    DirectionalBlurTransition,
    LightSweepTransition,
    LightLeakTransition,
    PixelDissolve,
    RippleTransition,
}

impl TransitionKind {
    pub const ALL: &'static [Self] = &[
        Self::CrossDissolve, Self::SmoothFade, Self::DipToBlack, Self::DipToWhite, Self::DipToColor, Self::AdditiveDissolve,
        Self::LinearWipe, Self::RadialWipe, Self::ClockWipe, Self::IrisWipe, Self::BoxWipe, Self::DiamondWipe, Self::VenetianBlinds, Self::CheckerboardWipe, Self::SplitHorizontal, Self::SplitVertical,
        Self::PushLeft, Self::PushRight, Self::PushUp, Self::PushDown, Self::WhipPan, Self::SlideOver, Self::ZoomIn, Self::ZoomOut, Self::Spin, Self::CardFlip3D, Self::Flip2DHorizontal,
        Self::BlurDissolve, Self::ZoomBlurTransition, Self::RadialBlurTransition, Self::DirectionalBlurTransition,
        Self::GlowDissolve, Self::Flash, Self::FilmBurn, Self::LightSweepTransition, Self::LightLeakTransition,
        Self::GlitchTransition, Self::RgbSplitTransition, Self::FractalDissolve, Self::PixelDissolve, Self::RippleTransition,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::CrossDissolve => "Cross Dissolve",
            Self::SmoothFade => "Smooth S-Curve Dissolve",
            Self::DipToBlack => "Dip to Black",
            Self::DipToWhite => "Dip to White",
            Self::DipToColor => "Dip to Warm Amber",
            Self::AdditiveDissolve => "Additive Dissolve",
            Self::LinearWipe => "Linear Wipe",
            Self::RadialWipe => "Radial Wipe",
            Self::ClockWipe => "Clock Wipe",
            Self::IrisWipe => "Iris Circle Wipe",
            Self::BoxWipe => "Center Box Wipe",
            Self::DiamondWipe => "Diamond Wipe",
            Self::VenetianBlinds => "Venetian Blinds",
            Self::CheckerboardWipe => "Checkerboard Reveal",
            Self::SplitHorizontal => "Barn Door Horizontal Split",
            Self::SplitVertical => "Barn Door Vertical Split",
            Self::PushLeft => "Push Left",
            Self::PushRight => "Push Right",
            Self::PushUp => "Push Up",
            Self::PushDown => "Push Down",
            Self::WhipPan => "Whip Pan",
            Self::SlideOver => "Slide Over",
            Self::ZoomIn => "Zoom In Transition",
            Self::ZoomOut => "Zoom Out Transition",
            Self::Spin => "Spin Transition",
            Self::CardFlip3D => "3D Card Flip",
            Self::Flip2DHorizontal => "2D Fold Flip",
            Self::BlurDissolve => "Blur Dissolve",
            Self::ZoomBlurTransition => "Zoom Blur Transition",
            Self::RadialBlurTransition => "Radial Spin Blur Cut",
            Self::DirectionalBlurTransition => "Motion Streak Cut",
            Self::GlowDissolve => "Glow Dissolve",
            Self::Flash => "Light Flash",
            Self::FilmBurn => "Film Burn",
            Self::LightSweepTransition => "HDR Light Sweep Cut",
            Self::LightLeakTransition => "Optical Light Leak Cut",
            Self::GlitchTransition => "Glitch Transition",
            Self::RgbSplitTransition => "RGB Split Transition",
            Self::FractalDissolve => "Fractal Noise Dissolve",
            Self::PixelDissolve => "Mosaic Pixel Dissolve",
            Self::RippleTransition => "Water Ripple Cut",
        }
    }

    pub fn category(self) -> &'static str {
        match self {
            Self::CrossDissolve | Self::SmoothFade | Self::DipToBlack | Self::DipToWhite | Self::DipToColor | Self::AdditiveDissolve => "Basic",
            Self::LinearWipe | Self::RadialWipe | Self::ClockWipe | Self::IrisWipe | Self::BoxWipe | Self::DiamondWipe | Self::VenetianBlinds | Self::CheckerboardWipe | Self::SplitHorizontal | Self::SplitVertical => "Wipe",
            Self::PushLeft | Self::PushRight | Self::PushUp | Self::PushDown | Self::WhipPan | Self::SlideOver | Self::ZoomIn | Self::ZoomOut | Self::Spin | Self::CardFlip3D | Self::Flip2DHorizontal => "Movement",
            Self::BlurDissolve | Self::ZoomBlurTransition | Self::RadialBlurTransition | Self::DirectionalBlurTransition => "Blur",
            Self::GlowDissolve | Self::Flash | Self::FilmBurn | Self::LightSweepTransition | Self::LightLeakTransition => "Light",
            Self::GlitchTransition | Self::RgbSplitTransition | Self::FractalDissolve | Self::PixelDissolve | Self::RippleTransition => "Distortion & Advanced",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransitionParams {
    pub kind: TransitionKind,
    pub feather: f32,
    pub angle_deg: f32,
    pub intensity: f32,
}

impl Default for TransitionParams {
    fn default() -> Self {
        Self {
            kind: TransitionKind::CrossDissolve,
            feather: 0.08,
            angle_deg: 0.0,
            intensity: 1.0,
        }
    }
}

#[inline]
fn lerp_px(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
        a[3] + (b[3] - a[3]) * t,
    ]
}

pub fn apply_transition(a: &PixelBuffer, b: &PixelBuffer, progress: f32, params: &TransitionParams) -> PixelBuffer {
    let t = progress.clamp(0.0, 1.0);
    if t <= 1e-5 { return a.clone(); }
    if t >= 1.0 - 1e-5 { return b.clone(); }

    let w = a.width.max(b.width);
    let h = a.height.max(b.height);
    let mut out = PixelBuffer::new(w, h);
    let wu = w as usize;
    let wf = w.max(1) as f32;
    let hf = h.max(1) as f32;
    let ease = t * t * (3.0 - 2.0 * t);

    match params.kind {
        TransitionKind::CrossDissolve => {
            out.data.par_iter_mut().enumerate().for_each(|(i, dst)| {
                let pa = a.data.get(i).copied().unwrap_or([0.0; 4]);
                let pb = b.data.get(i).copied().unwrap_or([0.0; 4]);
                *dst = lerp_px(pa, pb, t);
            });
        }
        TransitionKind::DipToBlack | TransitionKind::DipToWhite => {
            let dip = if params.kind == TransitionKind::DipToWhite { [1.0, 1.0, 1.0, 1.0] } else { [0.0, 0.0, 0.0, 1.0] };
            out.data.par_iter_mut().enumerate().for_each(|(i, dst)| {
                if t < 0.5 {
                    let pa = a.data.get(i).copied().unwrap_or([0.0; 4]);
                    *dst = lerp_px(pa, dip, t * 2.0);
                } else {
                    let pb = b.data.get(i).copied().unwrap_or([0.0; 4]);
                    *dst = lerp_px(dip, pb, (t - 0.5) * 2.0);
                }
            });
        }
        TransitionKind::AdditiveDissolve | TransitionKind::Flash => {
            let peak = (1.0 - (2.0 * t - 1.0).abs()).powi(2) * params.intensity * if params.kind == TransitionKind::Flash { 2.5 } else { 0.8 };
            out.data.par_iter_mut().enumerate().for_each(|(i, dst)| {
                let pa = a.data.get(i).copied().unwrap_or([0.0; 4]);
                let pb = b.data.get(i).copied().unwrap_or([0.0; 4]);
                let base = lerp_px(pa, pb, t);
                *dst = [base[0] + peak, base[1] + peak, base[2] + peak, base[3]];
            });
        }
        TransitionKind::LinearWipe => {
            let (s, c) = params.angle_deg.to_radians().sin_cos();
            let feath = params.feather.max(0.01);
            out.data.par_chunks_exact_mut(wu).enumerate().for_each(|(y, row)| {
                let ny = y as f32 / hf - 0.5;
                for x in 0..wu {
                    let nx = x as f32 / wf - 0.5;
                    let proj = (nx * c + ny * s) + 0.5;
                    let cutoff = t * (1.0 + feath * 2.0) - feath;
                    let m = ((cutoff - proj) / feath + 0.5).clamp(0.0, 1.0);
                    row[x] = lerp_px(a.get_clamped(x as i32, y as i32), b.get_clamped(x as i32, y as i32), m);
                }
            });
        }
        TransitionKind::RadialWipe | TransitionKind::ClockWipe => {
            let feath = params.feather.max(0.01) * 0.4;
            out.data.par_chunks_exact_mut(wu).enumerate().for_each(|(y, row)| {
                let ny = y as f32 / hf - 0.5;
                for x in 0..wu {
                    let nx = x as f32 / wf - 0.5;
                    let ang = ((ny.atan2(nx) + std::f32::consts::FRAC_PI_2).rem_euclid(std::f32::consts::TAU)) / std::f32::consts::TAU;
                    let m = ((t * (1.0 + feath) - ang) / feath).clamp(0.0, 1.0);
                    row[x] = lerp_px(a.get_clamped(x as i32, y as i32), b.get_clamped(x as i32, y as i32), m);
                }
            });
        }
        TransitionKind::IrisWipe => {
            let feath = params.feather.max(0.01);
            out.data.par_chunks_exact_mut(wu).enumerate().for_each(|(y, row)| {
                let ny = y as f32 / hf - 0.5;
                for x in 0..wu {
                    let nx = x as f32 / wf - 0.5;
                    let dist = (nx * nx + ny * ny).sqrt() * 1.42;
                    let m = ((t * (1.0 + feath) - dist) / feath).clamp(0.0, 1.0);
                    row[x] = lerp_px(a.get_clamped(x as i32, y as i32), b.get_clamped(x as i32, y as i32), m);
                }
            });
        }
        TransitionKind::VenetianBlinds => {
            let bands = 10.0f32;
            out.data.par_chunks_exact_mut(wu).enumerate().for_each(|(y, row)| {
                for x in 0..wu {
                    let u = ((x as f32 / wf) * bands).fract();
                    let m = if u <= t { 1.0 } else { 0.0 };
                    row[x] = lerp_px(a.get_clamped(x as i32, y as i32), b.get_clamped(x as i32, y as i32), m);
                }
            });
        }
        TransitionKind::PushLeft | TransitionKind::PushRight | TransitionKind::SlideOver => {
            let dir = if params.kind == TransitionKind::PushRight { -1.0 } else { 1.0 };
            let shift = ease * wf * dir;
            out.data.par_chunks_exact_mut(wu).enumerate().for_each(|(y, row)| {
                for x in 0..wu {
                    let xf = x as f32;
                    let in_b = if dir > 0.0 { xf >= wf - shift } else { xf <= -shift };
                    if in_b {
                        let bx = if dir > 0.0 { xf - (wf - shift) } else { xf + (wf + shift) };
                        row[x] = b.sample_bilinear(bx, y as f32, true);
                    } else if params.kind == TransitionKind::SlideOver {
                        row[x] = a.get_clamped(x as i32, y as i32);
                    } else {
                        row[x] = a.sample_bilinear(xf + shift, y as f32, true);
                    }
                }
            });
        }
        TransitionKind::ZoomIn | TransitionKind::ZoomOut => {
            let zoom_in = params.kind == TransitionKind::ZoomIn;
            let cx = wf * 0.5;
            let cy = hf * 0.5;
            let s_a = if zoom_in { 1.0 / (1.0 + ease * 1.5) } else { 1.0 + ease * 0.6 };
            let s_b = if zoom_in { 1.0 / (0.35 + 0.65 * ease) } else { 1.0 / (1.5 - 0.5 * ease) };
            out.data.par_chunks_exact_mut(wu).enumerate().for_each(|(y, row)| {
                let dy = y as f32 - cy;
                for x in 0..wu {
                    let dx = x as f32 - cx;
                    let pa = a.sample_bilinear(cx + dx * s_a, cy + dy * s_a, true);
                    let pb = b.sample_bilinear(cx + dx * s_b, cy + dy * s_b, true);
                    row[x] = lerp_px(pa, pb, ease);
                }
            });
        }
        TransitionKind::Spin => {
            let cx = wf * 0.5;
            let cy = hf * 0.5;
            let ang = ease * std::f32::consts::PI;
            let (sa, ca) = ang.sin_cos();
            let src = if t < 0.5 { a } else { b };
            let blur_amt = (1.0 - (2.0 * t - 1.0).abs()) * 25.0;
            let spun = radial_zoom_blur(src, [0.5, 0.5], blur_amt, false);
            out.data.par_chunks_exact_mut(wu).enumerate().for_each(|(y, row)| {
                let dy = y as f32 - cy;
                for x in 0..wu {
                    let dx = x as f32 - cx;
                    row[x] = spun.sample_bilinear(cx + dx * ca - dy * sa, cy + dx * sa + dy * ca, true);
                }
            });
        }
        TransitionKind::CardFlip3D => {
            let scale_x = (t * std::f32::consts::PI).cos().abs().max(0.02);
            let src = if t < 0.5 { a } else { b };
            let cx = wf * 0.5;
            out.data.par_chunks_exact_mut(wu).enumerate().for_each(|(y, row)| {
                for x in 0..wu {
                    let sx = cx + (x as f32 - cx) / scale_x;
                    row[x] = src.sample_bilinear(sx, y as f32, false);
                }
            });
        }
        TransitionKind::BlurDissolve => {
            let rad = (1.0 - (2.0 * t - 1.0).abs()) * 24.0 * params.intensity;
            let ba = gaussian_blur(a, rad, rad, true);
            let bb = gaussian_blur(b, rad, rad, true);
            out.data.par_iter_mut().enumerate().for_each(|(i, dst)| {
                *dst = lerp_px(ba.data[i], bb.data[i], ease);
            });
        }
        TransitionKind::ZoomBlurTransition => {
            let amt = (1.0 - (2.0 * t - 1.0).abs()) * 45.0 * params.intensity;
            let ba = radial_zoom_blur(a, [0.5, 0.5], amt, true);
            let bb = radial_zoom_blur(b, [0.5, 0.5], amt, true);
            out.data.par_iter_mut().enumerate().for_each(|(i, dst)| {
                *dst = lerp_px(ba.data[i], bb.data[i], ease);
            });
        }
        TransitionKind::GlowDissolve | TransitionKind::FilmBurn => {
            let peak = (1.0 - (2.0 * t - 1.0).abs()).powi(2);
            let tint = if params.kind == TransitionKind::FilmBurn { [1.0, 0.35, 0.08] } else { [1.0, 1.0, 1.0] };
            let gp = DeepGlowParams {
                threshold: 0.25,
                exposure: 1.5 + peak * 3.0 * params.intensity,
                intensity: 1.0 + peak * 2.5 * params.intensity,
                radius_px: 48.0,
                tint_color: tint,
                tint_mix: if params.kind == TransitionKind::FilmBurn { 0.85 } else { 0.0 },
                ..Default::default()
            };
            let mut mixed = PixelBuffer::new(w, h);
            mixed.data.par_iter_mut().enumerate().for_each(|(i, dst)| {
                *dst = lerp_px(a.data.get(i).copied().unwrap_or([0.0; 4]), b.data.get(i).copied().unwrap_or([0.0; 4]), ease);
            });
            return apply_deep_glow(&mixed, &gp);
        }
        TransitionKind::GlitchTransition => {
            let amt = (1.0 - (2.0 * t - 1.0).abs()) * params.intensity;
            let ga = digital_glitch(a, amt, amt * 12.0, t * 10.0);
            let gb = digital_glitch(b, amt, amt * 12.0, t * 10.0 + 3.0);
            out.data.par_iter_mut().enumerate().for_each(|(i, dst)| {
                *dst = lerp_px(ga.data[i], gb.data[i], if t < 0.5 { 0.2 * t } else { 1.0 - 0.2 * (1.0 - t) });
            });
        }
        TransitionKind::RgbSplitTransition => {
            let off = (1.0 - (2.0 * t - 1.0).abs()) * 22.0 * params.intensity;
            let sa = rgb_split(a, [off, 0.0], [-off, 0.0]);
            let sb = rgb_split(b, [off, 0.0], [-off, 0.0]);
            let ba = directional_blur(&sa, 0.0, off * 0.6);
            let bb = directional_blur(&sb, 0.0, off * 0.6);
            out.data.par_iter_mut().enumerate().for_each(|(i, dst)| {
                *dst = lerp_px(ba.data[i], bb.data[i], ease);
            });
        }
        TransitionKind::FractalDissolve => {
            let feath = params.feather.max(0.05);
            out.data.par_chunks_exact_mut(wu).enumerate().for_each(|(y, row)| {
                for x in 0..wu {
                    let n = (value_noise_2d(x as f64 * 0.03, y as f64 * 0.03) as f32) * 0.5 + 0.5;
                    let m = ((t * (1.0 + feath) - n) / feath).clamp(0.0, 1.0);
                    row[x] = lerp_px(a.get_clamped(x as i32, y as i32), b.get_clamped(x as i32, y as i32), m);
                }
            });
        }
        TransitionKind::SmoothFade => {
            out.data.par_iter_mut().enumerate().for_each(|(i, dst)| {
                let pa = a.data.get(i).copied().unwrap_or([0.0; 4]);
                let pb = b.data.get(i).copied().unwrap_or([0.0; 4]);
                *dst = lerp_px(pa, pb, ease);
            });
        }
        TransitionKind::DipToColor => {
            let dip = [0.65, 0.28, 0.06, 1.0];
            out.data.par_iter_mut().enumerate().for_each(|(i, dst)| {
                if t < 0.5 {
                    *dst = lerp_px(a.data.get(i).copied().unwrap_or([0.0; 4]), dip, t * 2.0);
                } else {
                    *dst = lerp_px(dip, b.data.get(i).copied().unwrap_or([0.0; 4]), (t - 0.5) * 2.0);
                }
            });
        }
        TransitionKind::BoxWipe | TransitionKind::DiamondWipe => {
            let feath = params.feather.max(0.01);
            let diamond = params.kind == TransitionKind::DiamondWipe;
            out.data.par_chunks_exact_mut(wu).enumerate().for_each(|(y, row)| {
                let ny = (y as f32 / hf - 0.5).abs() * 2.0;
                for x in 0..wu {
                    let nx = (x as f32 / wf - 0.5).abs() * 2.0;
                    let d = if diamond { (nx + ny) * 0.5 } else { nx.max(ny) };
                    let m = ((t * (1.0 + feath) - d) / feath).clamp(0.0, 1.0);
                    row[x] = lerp_px(a.get_clamped(x as i32, y as i32), b.get_clamped(x as i32, y as i32), m);
                }
            });
        }
        TransitionKind::CheckerboardWipe => {
            let cols = 8.0f32;
            out.data.par_chunks_exact_mut(wu).enumerate().for_each(|(y, row)| {
                let cy = (y as f32 / hf * cols).floor() as i32;
                for x in 0..wu {
                    let cx = (x as f32 / wf * cols).floor() as i32;
                    let checker = ((cx + cy) & 1) as f32 * 0.45;
                    let m = ((t - checker) / 0.55).clamp(0.0, 1.0);
                    row[x] = lerp_px(a.get_clamped(x as i32, y as i32), b.get_clamped(x as i32, y as i32), m);
                }
            });
        }
        TransitionKind::SplitHorizontal | TransitionKind::SplitVertical => {
            let feath = params.feather.max(0.01);
            let horiz = params.kind == TransitionKind::SplitHorizontal;
            out.data.par_chunks_exact_mut(wu).enumerate().for_each(|(y, row)| {
                let ny = (y as f32 / hf - 0.5).abs() * 2.0;
                for x in 0..wu {
                    let nx = (x as f32 / wf - 0.5).abs() * 2.0;
                    let d = if horiz { nx } else { ny };
                    let m = ((t * (1.0 + feath) - d) / feath).clamp(0.0, 1.0);
                    row[x] = lerp_px(a.get_clamped(x as i32, y as i32), b.get_clamped(x as i32, y as i32), m);
                }
            });
        }
        TransitionKind::PushUp | TransitionKind::PushDown => {
            let sign = if params.kind == TransitionKind::PushUp { -1.0f32 } else { 1.0 };
            let shift = sign * ease * hf;
            out.data.par_chunks_exact_mut(wu).enumerate().for_each(|(y, row)| {
                let fy = y as f32 - shift;
                for x in 0..wu {
                    if fy >= 0.0 && fy < hf {
                        row[x] = a.sample_bilinear(x as f32, fy, false);
                    } else {
                        let by = (fy - sign * hf).rem_euclid(hf);
                        row[x] = b.sample_bilinear(x as f32, by, true);
                    }
                }
            });
        }
        TransitionKind::WhipPan => {
            let peak_blur = (1.0 - (2.0 * t - 1.0).abs()) * 42.0 * params.intensity;
            let ba = directional_blur(a, 0.0, peak_blur);
            let bb = directional_blur(b, 0.0, peak_blur);
            let shift = -ease * wf;
            out.data.par_chunks_exact_mut(wu).enumerate().for_each(|(y, row)| {
                for x in 0..wu {
                    let fx = x as f32 - shift;
                    if fx >= 0.0 && fx < wf {
                        row[x] = ba.sample_bilinear(fx, y as f32, false);
                    } else {
                        row[x] = bb.sample_bilinear((fx - wf).clamp(0.0, wf - 1.0), y as f32, true);
                    }
                }
            });
        }
        TransitionKind::Flip2DHorizontal => {
            let scale_y = (1.0 - t * 2.0).abs().max(0.02);
            let src = if t < 0.5 { a } else { b };
            let cy = hf * 0.5;
            out.data.par_chunks_exact_mut(wu).enumerate().for_each(|(y, row)| {
                let sy = cy + (y as f32 - cy) / scale_y;
                for x in 0..wu {
                    row[x] = src.sample_bilinear(x as f32, sy, false);
                }
            });
        }
        TransitionKind::RadialBlurTransition => {
            let ang = (1.0 - (2.0 * t - 1.0).abs()) * 28.0 * params.intensity;
            let ba = radial_zoom_blur(a, [0.5, 0.5], ang, false);
            let bb = radial_zoom_blur(b, [0.5, 0.5], ang, false);
            out.data.par_iter_mut().enumerate().for_each(|(i, dst)| {
                *dst = lerp_px(ba.data[i], bb.data[i], ease);
            });
        }
        TransitionKind::DirectionalBlurTransition => {
            let len = (1.0 - (2.0 * t - 1.0).abs()) * 36.0 * params.intensity;
            let ba = directional_blur(a, params.angle_deg, len);
            let bb = directional_blur(b, params.angle_deg, len);
            out.data.par_iter_mut().enumerate().for_each(|(i, dst)| {
                *dst = lerp_px(ba.data[i], bb.data[i], ease);
            });
        }
        TransitionKind::LightSweepTransition => {
            let mut mixed = PixelBuffer::new(w, h);
            mixed.data.par_iter_mut().enumerate().for_each(|(i, dst)| {
                *dst = lerp_px(a.data.get(i).copied().unwrap_or([0.0; 4]), b.data.get(i).copied().unwrap_or([0.0; 4]), ease);
            });
            return apply_light_sweep(&mixed, [t, 0.5], params.angle_deg + 25.0, 0.28, params.intensity * 1.4, [1.0, 0.94, 0.8]);
        }
        TransitionKind::LightLeakTransition => {
            let peak = (1.0 - (2.0 * t - 1.0).abs()) * params.intensity * 1.6;
            let mut mixed = PixelBuffer::new(w, h);
            mixed.data.par_iter_mut().enumerate().for_each(|(i, dst)| {
                *dst = lerp_px(a.data.get(i).copied().unwrap_or([0.0; 4]), b.data.get(i).copied().unwrap_or([0.0; 4]), ease);
            });
            let leaked = procedural_light_leak(&mixed, peak, 0.7, 0.65, t * 5.0);
            return optical_lens_flare(&leaked, [t, 0.45], peak * 0.45, 0.8, [1.0, 0.72, 0.35], 0.5);
        }
        TransitionKind::PixelDissolve => {
            let blk = (1.0 + (1.0 - (2.0 * t - 1.0).abs()) * 22.0 * params.intensity).round() as u32;
            let pa = pixelate_mosaic(a, blk, blk);
            let pb = pixelate_mosaic(b, blk, blk);
            out.data.par_iter_mut().enumerate().for_each(|(i, dst)| {
                *dst = lerp_px(pa.data[i], pb.data[i], ease);
            });
        }
        TransitionKind::RippleTransition => {
            let amp = (1.0 - (2.0 * t - 1.0).abs()) * 16.0 * params.intensity;
            let rad = wf.max(hf) * 0.65;
            let ra = ripple(a, [0.5, 0.5], rad, 28.0, amp, t * 6.0);
            let rb = ripple(b, [0.5, 0.5], rad, 28.0, amp, t * 6.0);
            out.data.par_iter_mut().enumerate().for_each(|(i, dst)| {
                *dst = lerp_px(ra.data[i], rb.data[i], ease);
            });
        }
    }
    out
}

