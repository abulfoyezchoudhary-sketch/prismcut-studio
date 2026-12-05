use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EffectCategory {
    GlowAndLighting,
    BlurAndSharpen,
    ColorCorrection,
    Distortion,
    Channel,
    KeyingAndMatte,
    NoiseAndGrain,
    Stylize,
    PerspectiveAnd3D,
    ParticlesAndSim,
    Time,
    Generate,
    Transitions,
    LayerStyles,
    Audio,
}

impl EffectCategory {
    pub const ALL: &'static [Self] = &[
        Self::GlowAndLighting,
        Self::BlurAndSharpen,
        Self::ColorCorrection,
        Self::Distortion,
        Self::Channel,
        Self::KeyingAndMatte,
        Self::NoiseAndGrain,
        Self::Stylize,
        Self::PerspectiveAnd3D,
        Self::ParticlesAndSim,
        Self::Time,
        Self::Generate,
        Self::Transitions,
        Self::LayerStyles,
        Self::Audio,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::GlowAndLighting => "Glow & Lighting",
            Self::BlurAndSharpen => "Blur & Sharpen",
            Self::ColorCorrection => "Color Correction",
            Self::Distortion => "Distortion",
            Self::Channel => "Channel",
            Self::KeyingAndMatte => "Keying & Matte",
            Self::NoiseAndGrain => "Noise & Grain",
            Self::Stylize => "Stylize",
            Self::PerspectiveAnd3D => "Perspective & 3D",
            Self::ParticlesAndSim => "Particles & Simulation",
            Self::Time => "Time",
            Self::Generate => "Generate",
            Self::Transitions => "Transitions",
            Self::LayerStyles => "Layer Styles",
            Self::Audio => "Audio",
        }
    }

    pub fn beginner_group(self) -> &'static str {
        match self {
            Self::GlowAndLighting => "Lighting",
            Self::ColorCorrection => "Cinematic",
            Self::BlurAndSharpen | Self::Time => "Motion",
            Self::ParticlesAndSim => "Fantasy",
            Self::Distortion | Self::Stylize | Self::NoiseAndGrain => "Stylized",
            Self::Transitions => "Transitions",
            Self::KeyingAndMatte => "Green Screen",
            Self::Generate | Self::LayerStyles | Self::PerspectiveAnd3D | Self::Channel => "Graphics",
            Self::Audio => "Audio",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ParamValue {
    Float(f64),
    Bool(bool),
    Enum(usize),
    Vec2([f64; 2]),
    Color([f64; 4]),
}

impl ParamValue {
    pub fn as_f64(&self) -> f64 {
        match self {
            Self::Float(v) => *v,
            Self::Bool(b) => if *b { 1.0 } else { 0.0 },
            Self::Enum(i) => *i as f64,
            Self::Vec2(v) => v[0],
            Self::Color(c) => c[0],
        }
    }
    pub fn as_bool(&self) -> bool {
        match self {
            Self::Bool(b) => *b,
            Self::Float(v) => *v > 0.5,
            _ => false,
        }
    }
    pub fn as_enum(&self) -> usize {
        match self {
            Self::Enum(i) => *i,
            Self::Float(v) => v.round().max(0.0) as usize,
            _ => 0,
        }
    }
    pub fn as_vec2(&self) -> [f64; 2] {
        match self {
            Self::Vec2(v) => *v,
            Self::Float(v) => [*v, *v],
            _ => [0.5, 0.5],
        }
    }
    pub fn as_color(&self) -> [f64; 4] {
        match self {
            Self::Color(c) => *c,
            _ => [1.0, 1.0, 1.0, 1.0],
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ParamKind {
    Float { min: f64, max: f64, step: f64, unit: String },
    Bool,
    Enum { options: Vec<String> },
    Vec2,
    Color,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParamSpec {
    pub id: String,
    pub label: String,
    pub kind: ParamKind,
    pub default: ParamValue,
    pub beginner_visible: bool,
    pub tooltip: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EffectPreset {
    pub id: String,
    pub name: String,
    pub effect_id: String,
    pub description: String,
    pub tags: Vec<String>,
    pub preview_swatch: [u8; 3],
    pub overrides: BTreeMap<String, ParamValue>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EffectDescriptor {
    pub id: String,
    pub name: String,
    pub category: EffectCategory,
    pub version: u32,
    pub description: String,
    pub when_to_use: String,
    pub tags: Vec<String>,
    pub gpu_supported: bool,
    pub supports_32bit_hdr: bool,
    pub supports_masks: bool,
    pub params: Vec<ParamSpec>,
}

impl EffectDescriptor {
    pub fn default_params(&self) -> BTreeMap<String, ParamValue> {
        self.params.iter().map(|p| (p.id.clone(), p.default.clone())).collect()
    }
}

pub type ParamMap = BTreeMap<String, ParamValue>;

pub fn param_f32(params: &ParamMap, desc: &EffectDescriptor, id: &str) -> f32 {
    params.get(id)
        .or_else(|| desc.params.iter().find(|p| p.id == id).map(|p| &p.default))
        .map(|v| v.as_f64() as f32)
        .unwrap_or(0.0)
}

pub fn param_bool(params: &ParamMap, desc: &EffectDescriptor, id: &str) -> bool {
    params.get(id)
        .or_else(|| desc.params.iter().find(|p| p.id == id).map(|p| &p.default))
        .map(|v| v.as_bool())
        .unwrap_or(false)
}

pub fn param_enum(params: &ParamMap, desc: &EffectDescriptor, id: &str) -> usize {
    params.get(id)
        .or_else(|| desc.params.iter().find(|p| p.id == id).map(|p| &p.default))
        .map(|v| v.as_enum())
        .unwrap_or(0)
}

pub fn param_vec2(params: &ParamMap, desc: &EffectDescriptor, id: &str) -> [f32; 2] {
    let v = params.get(id)
        .or_else(|| desc.params.iter().find(|p| p.id == id).map(|p| &p.default))
        .map(|v| v.as_vec2())
        .unwrap_or([0.5, 0.5]);
    [v[0] as f32, v[1] as f32]
}

pub fn param_color(params: &ParamMap, desc: &EffectDescriptor, id: &str) -> [f32; 4] {
    let c = params.get(id)
        .or_else(|| desc.params.iter().find(|p| p.id == id).map(|p| &p.default))
        .map(|v| v.as_color())
        .unwrap_or([1.0, 1.0, 1.0, 1.0]);
    [c[0] as f32, c[1] as f32, c[2] as f32, c[3] as f32]
}

pub(crate) fn f_param(id: &str, label: &str, def: f64, min: f64, max: f64, step: f64, unit: &'static str, beg: bool, tip: &str) -> ParamSpec {
    ParamSpec {
        id: id.into(),
        label: label.into(),
        kind: ParamKind::Float { min, max, step, unit: unit.into() },
        default: ParamValue::Float(def),
        beginner_visible: beg,
        tooltip: tip.into(),
    }
}

pub(crate) fn b_param(id: &str, label: &str, def: bool, beg: bool, tip: &str) -> ParamSpec {
    ParamSpec {
        id: id.into(),
        label: label.into(),
        kind: ParamKind::Bool,
        default: ParamValue::Bool(def),
        beginner_visible: beg,
        tooltip: tip.into(),
    }
}

pub(crate) fn e_param(id: &str, label: &str, def: usize, opts: Vec<&'static str>, beg: bool, tip: &str) -> ParamSpec {
    ParamSpec {
        id: id.into(),
        label: label.into(),
        kind: ParamKind::Enum { options: opts.into_iter().map(Into::into).collect() },
        default: ParamValue::Enum(def),
        beginner_visible: beg,
        tooltip: tip.into(),
    }
}

pub(crate) fn v2_param(id: &str, label: &str, def: [f64; 2], beg: bool, tip: &str) -> ParamSpec {
    ParamSpec {
        id: id.into(),
        label: label.into(),
        kind: ParamKind::Vec2,
        default: ParamValue::Vec2(def),
        beginner_visible: beg,
        tooltip: tip.into(),
    }
}

pub(crate) fn c_param(id: &str, label: &str, def: [f64; 4], beg: bool, tip: &str) -> ParamSpec {
    ParamSpec {
        id: id.into(),
        label: label.into(),
        kind: ParamKind::Color,
        default: ParamValue::Color(def),
        beginner_visible: beg,
        tooltip: tip.into(),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn make_desc(
    id: &str,
    name: &str,
    category: EffectCategory,
    description: &str,
    when_to_use: &str,
    tags: &[&str],
    gpu_supported: bool,
    params: Vec<ParamSpec>,
) -> EffectDescriptor {
    EffectDescriptor {
        id: id.into(),
        name: name.into(),
        category,
        version: 1,
        description: description.into(),
        when_to_use: when_to_use.into(),
        tags: tags.iter().map(|s| (*s).to_string()).collect(),
        gpu_supported,
        supports_32bit_hdr: true,
        supports_masks: true,
        params,
    }
}

#[inline]
pub(crate) fn to_straight_px(p: [f32; 4]) -> ([f32; 3], f32) {
    let a = p[3].clamp(0.0, 1.0);
    if a <= 1e-6 {
        ([0.0; 3], 0.0)
    } else {
        let inv = 1.0 / a;
        ([p[0] * inv, p[1] * inv, p[2] * inv], a)
    }
}

#[inline]
pub(crate) fn to_premul_px(rgb: [f32; 3], a: f32) -> [f32; 4] {
    [rgb[0] * a, rgb[1] * a, rgb[2] * a, a]
}

#[inline]
pub(crate) fn luma709(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

#[inline]
pub(crate) fn hash3_f32(x: i32, y: i32, seed: u32) -> f32 {
    let mut h = (x as u32).wrapping_mul(374_761_393)
        ^ (y as u32).wrapping_mul(668_265_263)
        ^ seed.wrapping_mul(2_246_822_519);
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    ((h ^ (h >> 16)) & 0x00ff_ffff) as f32 / 16_777_215.0
}

pub(crate) fn value_noise_2d(x: f32, y: f32, seed: u32) -> f32 {
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let fx = x - ix as f32;
    let fy = y - iy as f32;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let a = hash3_f32(ix, iy, seed);
    let b = hash3_f32(ix + 1, iy, seed);
    let c = hash3_f32(ix, iy + 1, seed);
    let d = hash3_f32(ix + 1, iy + 1, seed);
    let ab = a + (b - a) * ux;
    let cd = c + (d - c) * ux;
    ab + (cd - ab) * uy
}

pub(crate) fn fbm_2d(mut x: f32, mut y: f32, octaves: usize, seed: u32) -> f32 {
    let mut acc = 0.0f32;
    let mut amp = 0.5f32;
    let mut norm = 0.0f32;
    for i in 0..octaves.clamp(1, 8) {
        acc += amp * value_noise_2d(x, y, seed.wrapping_add(i as u32 * 131));
        norm += amp;
        x *= 2.03;
        y *= 2.03;
        amp *= 0.5;
    }
    if norm > 1e-6 { acc / norm } else { 0.0 }
}

