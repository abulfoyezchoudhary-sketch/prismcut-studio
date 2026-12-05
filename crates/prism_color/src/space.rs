use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ColorSpace {
    #[default]
    LinearSrgb,
    Srgb,
    Rec709,
    Rec2020,
    DisplayP3,
    ACEScg,
    DaVinciWideGamut,
    PqSt2084,
    HlgArib,
    SonySLog3,
    ArriLogC3,
}

impl ColorSpace {
    pub fn name(self) -> &'static str {
        match self {
            Self::LinearSrgb => "Linear sRGB / Rec.709",
            Self::Srgb => "sRGB IEC 61966-2-1",
            Self::Rec709 => "Rec.709 (Gamma 2.4)",
            Self::Rec2020 => "Rec.2020 Linear",
            Self::DisplayP3 => "Display P3",
            Self::ACEScg => "ACEScg (AP1 Linear)",
            Self::DaVinciWideGamut => "DaVinci Wide Gamut Linear",
            Self::PqSt2084 => "Rec.2020 PQ (ST 2084)",
            Self::HlgArib => "Rec.2020 HLG (ARIB STD-B67)",
            Self::SonySLog3 => "Sony S-Log3 / S-Gamut3",
            Self::ArriLogC3 => "ARRI LogC3 / Wide Gamut",
        }
    }
}

#[inline]
pub fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
pub fn linear_to_srgb(c: f32) -> f32 {
    let c = c.max(0.0);
    if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

#[inline]
pub fn rec709_to_linear(v: f32) -> f32 {
    v.max(0.0).powf(2.4)
}

#[inline]
pub fn linear_to_rec709(l: f32) -> f32 {
    l.max(0.0).powf(1.0 / 2.4)
}

/// SMPTE ST 2084 PQ EOTF: normalized signal `[0,1]` -> scene linear where `1.0 == 100 nits`.
#[inline]
pub fn pq_to_linear(n: f32) -> f32 {
    let n = n.clamp(0.0, 1.0);
    let m1 = 2610.0 / 16384.0;
    let m2 = 2523.0 / 4096.0 * 128.0;
    let c1 = 3424.0 / 4096.0;
    let c2 = 2413.0 / 4096.0 * 32.0;
    let c3 = 2392.0 / 4096.0 * 32.0;
    let np = n.powf(1.0 / m2);
    let num = (np - c1).max(0.0);
    let den = (c2 - c3 * np).max(1e-6);
    (num / den).powf(1.0 / m1) * 100.0
}

#[inline]
pub fn linear_to_pq(l: f32) -> f32 {
    let y = (l.max(0.0) / 100.0).clamp(0.0, 1.0);
    let m1 = 2610.0 / 16384.0;
    let m2 = 2523.0 / 4096.0 * 128.0;
    let c1 = 3424.0 / 4096.0;
    let c2 = 2413.0 / 4096.0 * 32.0;
    let c3 = 2392.0 / 4096.0 * 32.0;
    let ym = y.powf(m1);
    ((c1 + c2 * ym) / (1.0 + c3 * ym)).powf(m2).clamp(0.0, 1.0)
}

#[inline]
pub fn hlg_to_linear(e: f32) -> f32 {
    let e = e.clamp(0.0, 1.0);
    let a = 0.17883277;
    let b = 0.28466892;
    let c = 0.55991073;
    if e <= 0.5 {
        (e * e) / 3.0
    } else {
        (((e - c) / a).exp() + b) / 12.0
    }
}

#[inline]
pub fn linear_to_hlg(e: f32) -> f32 {
    let e = e.max(0.0);
    let a = 0.17883277;
    let b = 0.28466892;
    let c = 0.55991073;
    if e <= 1.0 / 12.0 {
        (3.0 * e).sqrt()
    } else {
        a * (12.0 * e - b).max(1e-6).ln() + c
    }
    .clamp(0.0, 1.0)
}

#[inline]
pub fn slog3_to_linear(v: f32) -> f32 {
    if v >= 171.2102946929 / 1023.0 {
        10.0_f32.powf((v * 1023.0 - 420.0) / 261.5) * (0.18 + 0.01) - 0.01
    } else {
        (v * 1023.0 - 95.0) * 0.01125 / (171.2102946929 - 95.0)
    }
}

#[inline]
pub fn linear_to_slog3(x: f32) -> f32 {
    if x >= 0.01125 {
        (420.0 + ((x + 0.01) / (0.18 + 0.01)).max(1e-6).log10() * 261.5) / 1023.0
    } else {
        (x * (171.2102946929 - 95.0) / 0.01125 + 95.0) / 1023.0
    }
}

#[inline]
pub fn logc3_to_linear(v: f32) -> f32 {
    let cut = 0.1496582;
    let a = 5.555556;
    let b = 0.052272;
    let c = 0.247190;
    let d = 0.385537;
    let e = 5.367655;
    let f = 0.092809;
    if v > cut {
        (10.0_f32.powf((v - d) / c) - b) / a
    } else {
        (v - f) / e
    }
}

#[inline]
pub fn linear_to_logc3(x: f32) -> f32 {
    let cut = 0.010591;
    let a = 5.555556;
    let b = 0.052272;
    let c = 0.247190;
    let d = 0.385537;
    let e = 5.367655;
    let f = 0.092809;
    if x > cut {
        c * (a * x + b).max(1e-6).log10() + d
    } else {
        e * x + f
    }
}

/// Narkowicz 2015 ACES Filmic approximation â€” continuous C-infinity mapping for [0, inf) -> [0, 1].
#[inline]
pub fn aces_tonemap_channel(x: f32) -> f32 {
    let x = x.max(0.0);
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    ((x * (a * x + b)) / (x * (c * x + d) + e)).clamp(0.0, 1.0)
}

#[inline]
pub fn aces_tonemap_rgb(rgb: [f32; 3]) -> [f32; 3] {
    [
        aces_tonemap_channel(rgb[0]),
        aces_tonemap_channel(rgb[1]),
        aces_tonemap_channel(rgb[2]),
    ]
}

#[inline]
pub fn luminance_rec709(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

fn to_xyz(rgb: [f32; 3], space: ColorSpace) -> [f32; 3] {
    match space {
        ColorSpace::LinearSrgb | ColorSpace::Srgb | ColorSpace::Rec709 | ColorSpace::SonySLog3 | ColorSpace::ArriLogC3 => mul3x3(
            [
                [0.4124564, 0.3575761, 0.1804375],
                [0.2126729, 0.7151522, 0.0721750],
                [0.0193339, 0.1191920, 0.9503041],
            ],
            rgb,
        ),
        ColorSpace::DisplayP3 => mul3x3(
            [
                [0.4865709, 0.2656677, 0.1982173],
                [0.2289746, 0.6917385, 0.0792869],
                [0.0000000, 0.0451134, 1.0439444],
            ],
            rgb,
        ),
        ColorSpace::Rec2020 | ColorSpace::PqSt2084 | ColorSpace::HlgArib => mul3x3(
            [
                [0.6369580, 0.1446169, 0.1688810],
                [0.2627002, 0.6779981, 0.0593017],
                [0.0000000, 0.0280727, 1.0609851],
            ],
            rgb,
        ),
        ColorSpace::ACEScg => mul3x3(
            [
                [0.6624542, 0.1340042, 0.1561877],
                [0.2722287, 0.6740818, 0.0536895],
                [-0.0055746, 0.0040607, 1.0103391],
            ],
            rgb,
        ),
        ColorSpace::DaVinciWideGamut => mul3x3(
            [
                [0.7006224, 0.1487748, 0.1010587],
                [0.2741185, 0.8736319, -0.1477504],
                [-0.0989629, -0.1378953, 1.3259160],
            ],
            rgb,
        ),
    }
}

fn from_xyz(xyz: [f32; 3], space: ColorSpace) -> [f32; 3] {
    match space {
        ColorSpace::LinearSrgb | ColorSpace::Srgb | ColorSpace::Rec709 | ColorSpace::SonySLog3 | ColorSpace::ArriLogC3 => mul3x3(
            [
                [ 3.2404542, -1.5371385, -0.4985314],
                [-0.9692660,  1.8760108,  0.0415560],
                [ 0.0556434, -0.2040259,  1.0572252],
            ],
            xyz,
        ),
        ColorSpace::DisplayP3 => mul3x3(
            [
                [ 2.4934969, -0.9313836, -0.4027108],
                [-0.8294890,  1.7626641,  0.0236247],
                [ 0.0358458, -0.0761724,  0.9568845],
            ],
            xyz,
        ),
        ColorSpace::Rec2020 | ColorSpace::PqSt2084 | ColorSpace::HlgArib => mul3x3(
            [
                [ 1.7166512, -0.3556708, -0.2533663],
                [-0.6666844,  1.6164812,  0.0157685],
                [ 0.0176399, -0.0427706,  0.9421031],
            ],
            xyz,
        ),
        ColorSpace::ACEScg => mul3x3(
            [
                [ 1.6410234, -0.3248033, -0.2364247],
                [-0.6636629,  1.6153316,  0.0167563],
                [ 0.0117219, -0.0082844,  0.9883948],
            ],
            xyz,
        ),
        ColorSpace::DaVinciWideGamut => mul3x3(
            [
                [ 1.5166762, -0.2814781, -0.1469636],
                [-0.4649171,  1.2514238,  0.1748846],
                [ 0.0648491,  0.1091393,  0.7614146],
            ],
            xyz,
        ),
    }
}

/// Convert linear RGB between color primaries.
pub fn convert_primaries(rgb: [f32; 3], src: ColorSpace, dst: ColorSpace) -> [f32; 3] {
    if src == dst {
        return rgb;
    }
    let xyz = to_xyz(rgb, src);
    from_xyz(xyz, dst)
}

/// Full color space conversion including EOTF decode -> 3x3 chromaticity transform -> OETF encode.
pub fn convert_color_space(rgb: [f32; 3], src: ColorSpace, dst: ColorSpace) -> [f32; 3] {
    if src == dst {
        return rgb;
    }
    let decode = |v: f32| match src {
        ColorSpace::Srgb => srgb_to_linear(v),
        ColorSpace::Rec709 => rec709_to_linear(v),
        ColorSpace::PqSt2084 => pq_to_linear(v),
        ColorSpace::HlgArib => hlg_to_linear(v),
        ColorSpace::SonySLog3 => slog3_to_linear(v),
        ColorSpace::ArriLogC3 => logc3_to_linear(v),
        _ => v,
    };
    let lin = [decode(rgb[0]), decode(rgb[1]), decode(rgb[2])];
    let converted = convert_primaries(lin, src, dst);
    let encode = |v: f32| match dst {
        ColorSpace::Srgb => linear_to_srgb(v),
        ColorSpace::Rec709 => linear_to_rec709(v),
        ColorSpace::PqSt2084 => linear_to_pq(v),
        ColorSpace::HlgArib => linear_to_hlg(v),
        ColorSpace::SonySLog3 => linear_to_slog3(v),
        ColorSpace::ArriLogC3 => linear_to_logc3(v),
        _ => v,
    };
    [encode(converted[0]), encode(converted[1]), encode(converted[2])]
}

#[inline]
fn mul3x3(m: [[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

