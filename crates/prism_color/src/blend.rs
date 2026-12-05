use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum BlendMode {
    #[default]
    Normal,
    Dissolve,
    DancingDissolve,
    Darken,
    Multiply,
    ColorBurn,
    ClassicColorBurn,
    LinearBurn,
    DarkerColor,
    Lighten,
    Screen,
    ColorDodge,
    ClassicColorDodge,
    LinearDodge,
    Add,
    LighterColor,
    Overlay,
    SoftLight,
    HardLight,
    VividLight,
    LinearLight,
    PinLight,
    HardMix,
    Difference,
    ClassicDifference,
    Exclusion,
    Subtract,
    Divide,
    Hue,
    Saturation,
    Color,
    Luminosity,
    SilhouetteAlpha,
    StencilAlpha,
    SilhouetteLuma,
    StencilLuma,
    AlphaAdd,
    LuminescentPremul,
}

impl BlendMode {
    pub const ALL: &'static [BlendMode] = &[
        Self::Normal,
        Self::Dissolve,
        Self::DancingDissolve,
        Self::Darken,
        Self::Multiply,
        Self::ColorBurn,
        Self::ClassicColorBurn,
        Self::LinearBurn,
        Self::DarkerColor,
        Self::Lighten,
        Self::Screen,
        Self::ColorDodge,
        Self::ClassicColorDodge,
        Self::LinearDodge,
        Self::Add,
        Self::LighterColor,
        Self::Overlay,
        Self::SoftLight,
        Self::HardLight,
        Self::VividLight,
        Self::LinearLight,
        Self::PinLight,
        Self::HardMix,
        Self::Difference,
        Self::ClassicDifference,
        Self::Exclusion,
        Self::Subtract,
        Self::Divide,
        Self::Hue,
        Self::Saturation,
        Self::Color,
        Self::Luminosity,
        Self::SilhouetteAlpha,
        Self::StencilAlpha,
        Self::SilhouetteLuma,
        Self::StencilLuma,
        Self::AlphaAdd,
        Self::LuminescentPremul,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Normal => "Normal",
            Self::Dissolve => "Dissolve",
            Self::DancingDissolve => "Dancing Dissolve",
            Self::Darken => "Darken",
            Self::Multiply => "Multiply",
            Self::ColorBurn => "Color Burn",
            Self::ClassicColorBurn => "Classic Color Burn",
            Self::LinearBurn => "Linear Burn",
            Self::DarkerColor => "Darker Color",
            Self::Lighten => "Lighten",
            Self::Screen => "Screen",
            Self::ColorDodge => "Color Dodge",
            Self::ClassicColorDodge => "Classic Color Dodge",
            Self::LinearDodge => "Linear Dodge",
            Self::Add => "Add",
            Self::LighterColor => "Lighter Color",
            Self::Overlay => "Overlay",
            Self::SoftLight => "Soft Light",
            Self::HardLight => "Hard Light",
            Self::VividLight => "Vivid Light",
            Self::LinearLight => "Linear Light",
            Self::PinLight => "Pin Light",
            Self::HardMix => "Hard Mix",
            Self::Difference => "Difference",
            Self::ClassicDifference => "Classic Difference",
            Self::Exclusion => "Exclusion",
            Self::Subtract => "Subtract",
            Self::Divide => "Divide",
            Self::Hue => "Hue",
            Self::Saturation => "Saturation",
            Self::Color => "Color",
            Self::Luminosity => "Luminosity",
            Self::SilhouetteAlpha => "Silhouette Alpha",
            Self::StencilAlpha => "Stencil Alpha",
            Self::SilhouetteLuma => "Silhouette Luma",
            Self::StencilLuma => "Stencil Luma",
            Self::AlphaAdd => "Alpha Add",
            Self::LuminescentPremul => "Luminescent Premul",
        }
    }
}

/// Colorimetric Rec.709 luminance matching WGSL GPU pipelines identically.
#[inline]
pub fn lum(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

#[inline]
fn sat(c: [f32; 3]) -> f32 {
    c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2])
}

fn clip_color(mut c: [f32; 3]) -> [f32; 3] {
    let l = lum(c);
    let n = c[0].min(c[1]).min(c[2]);
    let x = c[0].max(c[1]).max(c[2]);
    if n < 0.0 {
        let denom = (l - n).max(1e-6);
        for ch in &mut c { *ch = l + ((*ch - l) * l) / denom; }
    }
    if x > 1.0 && l <= 1.0 {
        let denom = (x - l).max(1e-6);
        for ch in &mut c { *ch = l + ((*ch - l) * (1.0 - l)) / denom; }
    }
    c
}

fn set_lum(c: [f32; 3], l: f32) -> [f32; 3] {
    let d = l - lum(c);
    clip_color([c[0] + d, c[1] + d, c[2] + d])
}

fn set_sat(c: [f32; 3], s: f32) -> [f32; 3] {
    let mut idx = [0usize, 1, 2];
    idx.sort_by(|&a, &b| c[a].total_cmp(&c[b]));
    let (i_min, i_mid, i_max) = (idx[0], idx[1], idx[2]);
    let mut out = [0.0; 3];
    if c[i_max] > c[i_min] {
        out[i_mid] = ((c[i_mid] - c[i_min]) * s) / (c[i_max] - c[i_min]);
        out[i_max] = s;
    }
    out
}

#[inline]
fn blend_channel(mode: BlendMode, b: f32, s: f32) -> f32 {
    match mode {
        BlendMode::Darken => b.min(s),
        BlendMode::Multiply => b * s,
        BlendMode::ColorBurn | BlendMode::ClassicColorBurn => {
            if s <= 1e-6 { 0.0 } else { (1.0 - ((1.0 - b) / s)).max(0.0) }
        }
        BlendMode::LinearBurn => (b + s - 1.0).max(0.0),
        BlendMode::Lighten => b.max(s),
        BlendMode::Screen => b + s - b.clamp(0.0, 1.0) * s.clamp(0.0, 1.0),
        BlendMode::ColorDodge | BlendMode::ClassicColorDodge => {
            if s >= 1.0 - 1e-6 { 1.0 } else { (b / (1.0 - s)).min(1.0) }
        }
        BlendMode::Add | BlendMode::LinearDodge => b + s,
        BlendMode::Overlay => {
            if b <= 0.5 { 2.0 * b * s } else { 1.0 - 2.0 * (1.0 - b) * (1.0 - s) }
        }
        BlendMode::SoftLight => {
            if s <= 0.5 {
                b - (1.0 - 2.0 * s) * b * (1.0 - b)
            } else {
                let d = if b <= 0.25 { ((16.0 * b - 12.0) * b + 4.0) * b } else { b.max(0.0).sqrt() };
                b + (2.0 * s - 1.0) * (d - b)
            }
        }
        BlendMode::HardLight => {
            if s <= 0.5 { 2.0 * b * s } else { 1.0 - 2.0 * (1.0 - b) * (1.0 - s) }
        }
        BlendMode::VividLight => {
            if s <= 0.5 {
                if s <= 1e-6 { 0.0 } else { (1.0 - (1.0 - b) / (2.0 * s)).max(0.0) }
            } else if s >= 1.0 - 1e-6 {
                1.0
            } else {
                (b / (2.0 * (1.0 - s))).min(1.0)
            }
        }
        BlendMode::LinearLight => (b + 2.0 * s - 1.0).max(0.0),
        BlendMode::PinLight => {
            if s <= 0.5 { b.min(2.0 * s) } else { b.max(2.0 * s - 1.0) }
        }
        BlendMode::HardMix => if b + s >= 1.0 { 1.0 } else { 0.0 },
        BlendMode::Difference | BlendMode::ClassicDifference => (b - s).abs(),
        BlendMode::Exclusion => b + s - 2.0 * b * s,
        BlendMode::Subtract => (b - s).max(0.0),
        BlendMode::Divide => if s.abs() > 1e-6 { (b / s).min(32.0) } else { 32.0 },
        _ => s,
    }
}

/// Composite premultiplied `src` (scaled by `opacity` in 0..1) over premultiplied `dst`.
pub fn blend_pixel(dst: [f32; 4], src: [f32; 4], opacity: f32, mode: BlendMode, px_seed: u32) -> [f32; 4] {
    let op = opacity.clamp(0.0, 1.0);
    let s = [src[0] * op, src[1] * op, src[2] * op, (src[3] * op).clamp(0.0, 1.0)];

    if matches!(mode, BlendMode::Dissolve | BlendMode::DancingDissolve) {
        if s[3] <= 1e-7 {
            return dst;
        }
        let hash = (px_seed.wrapping_mul(747796405).wrapping_add(2891336453) >> 8) as f32 / 16777216.0;
        if hash >= s[3] {
            return dst;
        }
        let inv = 1.0 / s[3];
        return [s[0] * inv, s[1] * inv, s[2] * inv, 1.0];
    }

    if mode == BlendMode::SilhouetteAlpha {
        let keep = (1.0 - s[3]).clamp(0.0, 1.0);
        return [dst[0] * keep, dst[1] * keep, dst[2] * keep, dst[3] * keep];
    }
    if mode == BlendMode::StencilAlpha {
        let keep = s[3];
        return [dst[0] * keep, dst[1] * keep, dst[2] * keep, dst[3] * keep];
    }
    if mode == BlendMode::SilhouetteLuma {
        let keep = (1.0 - lum([s[0], s[1], s[2]])).clamp(0.0, 1.0);
        return [dst[0] * keep, dst[1] * keep, dst[2] * keep, dst[3] * keep];
    }
    if mode == BlendMode::StencilLuma {
        let keep = lum([s[0], s[1], s[2]]).clamp(0.0, 1.0);
        return [dst[0] * keep, dst[1] * keep, dst[2] * keep, dst[3] * keep];
    }

    if mode == BlendMode::Normal {
        let inv = 1.0 - s[3];
        return [
            s[0] + dst[0] * inv,
            s[1] + dst[1] * inv,
            s[2] + dst[2] * inv,
            s[3] + dst[3] * inv,
        ];
    }

    if mode == BlendMode::AlphaAdd {
        let out_a = (dst[3] + s[3]).clamp(0.0, 1.0);
        return [
            dst[0] + s[0],
            dst[1] + s[1],
            dst[2] + s[2],
            out_a,
        ];
    }

    if mode == BlendMode::LuminescentPremul {
        let inv = 1.0 - s[3];
        return [
            s[0] + dst[0] * inv,
            s[1] + dst[1] * inv,
            s[2] + dst[2] * inv,
            (dst[3] + s[3] * (1.0 - dst[3])).clamp(0.0, 1.0),
        ];
    }

    if matches!(mode, BlendMode::Add | BlendMode::LinearDodge) {
        return [
            dst[0] + s[0],
            dst[1] + s[1],
            dst[2] + s[2],
            (dst[3] + s[3] * (1.0 - dst[3])).clamp(0.0, 1.0),
        ];
    }

    let sa = s[3];
    let da = dst[3];
    if sa <= 1e-7 {
        return dst;
    }
    if da <= 1e-7 {
        return s;
    }

    let cs = [s[0] / sa, s[1] / sa, s[2] / sa];
    let cb = [dst[0] / da, dst[1] / da, dst[2] / da];

    let blended = match mode {
        BlendMode::DarkerColor => if lum(cb) <= lum(cs) { cb } else { cs },
        BlendMode::LighterColor => if lum(cb) >= lum(cs) { cb } else { cs },
        BlendMode::Hue => set_lum(set_sat(cs, sat(cb)), lum(cb)),
        BlendMode::Saturation => set_lum(set_sat(cb, sat(cs)), lum(cb)),
        BlendMode::Color => set_lum(cs, lum(cb)),
        BlendMode::Luminosity => set_lum(cb, lum(cs)),
        _ => [
            blend_channel(mode, cb[0], cs[0]),
            blend_channel(mode, cb[1], cs[1]),
            blend_channel(mode, cb[2], cs[2]),
        ],
    };

    let out_r = (1.0 - sa) * dst[0] + (1.0 - da) * s[0] + sa * da * blended[0];
    let out_g = (1.0 - sa) * dst[1] + (1.0 - da) * s[1] + sa * da * blended[1];
    let out_b = (1.0 - sa) * dst[2] + (1.0 - da) * s[2] + sa * da * blended[2];
    let out_a = (sa + da - sa * da).clamp(0.0, 1.0);
    [out_r, out_g, out_b, out_a]
}

