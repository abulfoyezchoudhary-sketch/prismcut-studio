use prism_color::{BlendMode, ColorSpace};
use prism_effects::{EffectPreset, ParamMap, TransitionKind};
use prism_math::{LayerTransform3D, PropertyTrack, Vec2, Vec3};
use prism_time::{FrameRate, Tick, TimeRange};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};

pub const PROJECT_FORMAT_VERSION: u32 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MediaKind {
    Video,
    Image,
    Audio,
    Solid,
    Lut,
    ImageSequence,
    Compound,
    Adjustment,
    Subtitle,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MediaStatus {
    Online,
    Missing,
    ProxyReady,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MediaAsset {
    pub id: String,
    pub name: String,
    pub path: PathBuf,
    pub proxy_path: Option<PathBuf>,
    pub kind: MediaKind,
    pub status: MediaStatus,
    pub width: u32,
    pub height: u32,
    pub fps: FrameRate,
    pub duration: Tick,
    pub has_audio: bool,
    pub audio_channels: u16,
    pub audio_sample_rate: u32,
    pub codec: String,
    pub color_space: ColorSpace,
    pub solid_color: Option<[f32; 4]>,
    pub tags: Vec<String>,
    pub metadata: BTreeMap<String, String>,
    pub waveform_peaks: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MediaBin {
    pub id: String,
    pub name: String,
    pub asset_ids: Vec<String>,
    pub children: Vec<MediaBin>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ColorWheelGrade {
    /// RGB + master luminance offset for shadows
    pub lift: [f32; 4],
    /// RGB + master multiplier for midtones
    pub gamma: [f32; 4],
    /// RGB + master multiplier for highlights
    pub gain: [f32; 4],
    /// RGB + master linear offset
    pub offset: [f32; 4],
}

impl Default for ColorWheelGrade {
    fn default() -> Self {
        Self {
            lift: [0.0, 0.0, 0.0, 0.0],
            gamma: [0.0, 0.0, 0.0, 0.0],
            gain: [1.0, 1.0, 1.0, 1.0],
            offset: [0.0, 0.0, 0.0, 0.0],
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct CurvePoint {
    pub x: f32,
    pub y: f32,
}

fn default_identity_curve() -> Vec<CurvePoint> {
    vec![CurvePoint { x: 0.0, y: 0.0 }, CurvePoint { x: 1.0, y: 1.0 }]
}

pub fn default_flat_mid_curve() -> Vec<CurvePoint> {
    vec![CurvePoint { x: 0.0, y: 0.5 }, CurvePoint { x: 1.0, y: 0.5 }]
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SavedColorGradeVersion {
    pub id: String,
    pub label: String,
    pub exposure_ev: f32,
    pub contrast: f32,
    pub saturation: f32,
    pub temperature: f32,
    pub tint: f32,
    pub wheels: ColorWheelGrade,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ColorGrade {
    pub enabled: bool,
    pub wheels: ColorWheelGrade,
    pub exposure_ev: f32,
    pub contrast: f32,
    pub pivot: f32,
    pub temperature: f32,
    pub tint: f32,
    pub saturation: f32,
    pub hue_shift: f32,
    pub lut_path: Option<PathBuf>,
    pub lut_intensity: f32,
    pub luma_curve: Vec<CurvePoint>,
    #[serde(default = "default_identity_curve")]
    pub red_curve: Vec<CurvePoint>,
    #[serde(default = "default_identity_curve")]
    pub green_curve: Vec<CurvePoint>,
    #[serde(default = "default_identity_curve")]
    pub blue_curve: Vec<CurvePoint>,
    /// Secondary HSL curves (neutral baseline y = 0.5).
    #[serde(default = "default_flat_mid_curve")]
    pub hue_vs_hue_curve: Vec<CurvePoint>,
    #[serde(default = "default_flat_mid_curve")]
    pub hue_vs_sat_curve: Vec<CurvePoint>,
    #[serde(default = "default_flat_mid_curve")]
    pub hue_vs_lum_curve: Vec<CurvePoint>,
    #[serde(default = "default_flat_mid_curve")]
    pub lum_vs_sat_curve: Vec<CurvePoint>,
    #[serde(default = "default_flat_mid_curve")]
    pub sat_vs_sat_curve: Vec<CurvePoint>,
    pub qualifier_enabled: bool,
    pub qualifier_hue: [f32; 2],
    pub qualifier_sat: [f32; 2],
    pub qualifier_luma: [f32; 2],
    pub qualifier_softness: f32,
    pub power_window_enabled: bool,
    pub power_window_center: [f32; 2],
    pub power_window_radius: [f32; 2],
    pub power_window_softness: f32,
    pub power_window_invert: bool,
    #[serde(default)]
    pub saved_versions: Vec<SavedColorGradeVersion>,
}

impl Default for ColorGrade {
    fn default() -> Self {
        Self {
            enabled: true,
            wheels: ColorWheelGrade::default(),
            exposure_ev: 0.0,
            contrast: 1.0,
            pivot: 0.18,
            temperature: 0.0,
            tint: 0.0,
            saturation: 1.0,
            hue_shift: 0.0,
            lut_path: None,
            lut_intensity: 1.0,
            luma_curve: vec![CurvePoint { x: 0.0, y: 0.0 }, CurvePoint { x: 1.0, y: 1.0 }],
            qualifier_enabled: false,
            qualifier_hue: [0.0, 1.0],
            qualifier_sat: [0.2, 1.0],
            qualifier_luma: [0.1, 0.9],
            qualifier_softness: 0.1,
            power_window_enabled: false,
            power_window_center: [0.5, 0.5],
            power_window_radius: [0.35, 0.35],
            power_window_softness: 0.15,
            power_window_invert: false,
            red_curve: default_identity_curve(),
            green_curve: default_identity_curve(),
            blue_curve: default_identity_curve(),
            hue_vs_hue_curve: default_flat_mid_curve(),
            hue_vs_sat_curve: default_flat_mid_curve(),
            hue_vs_lum_curve: default_flat_mid_curve(),
            lum_vs_sat_curve: default_flat_mid_curve(),
            sat_vs_sat_curve: default_flat_mid_curve(),
            saved_versions: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EffectInstance {
    pub id: String,
    pub effect_id: String,
    pub display_name: String,
    pub enabled: bool,
    pub preset_id: Option<String>,
    pub params: ParamMap,
    pub animated_scalars: BTreeMap<String, PropertyTrack<f64>>,
    pub animated_vec2: BTreeMap<String, PropertyTrack<Vec2>>,
    pub expressions: BTreeMap<String, String>,
}

impl EffectInstance {
    pub fn new(id: impl Into<String>, effect_id: impl Into<String>, name: impl Into<String>, params: ParamMap) -> Self {
        Self {
            id: id.into(),
            effect_id: effect_id.into(),
            display_name: name.into(),
            enabled: true,
            preset_id: None,
            params,
            animated_scalars: BTreeMap::new(),
            animated_vec2: BTreeMap::new(),
            expressions: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MaskMode {
    Add,
    Subtract,
    Intersect,
    Difference,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct MaskVertex {
    /// Normalized [0, 1] composition coordinates
    pub pos: Vec2,
    pub in_tangent: Vec2,
    pub out_tangent: Vec2,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MaskPath {
    pub id: String,
    pub name: String,
    pub enabled: bool,
    pub inverted: bool,
    pub mode: MaskMode,
    pub closed: bool,
    pub vertices: Vec<MaskVertex>,
    pub feather: f32,
    pub opacity: f32,
    pub expansion: f32,
}

impl MaskPath {
    pub fn rect(id: impl Into<String>, x0: f32, y0: f32, x1: f32, y1: f32) -> Self {
        let v = |x: f32, y: f32| MaskVertex {
            pos: Vec2::new(x as f64, y as f64),
            in_tangent: Vec2::ZERO,
            out_tangent: Vec2::ZERO,
        };
        Self {
            id: id.into(),
            name: "Mask 1".into(),
            enabled: true,
            inverted: false,
            mode: MaskMode::Add,
            closed: true,
            vertices: vec![v(x0, y0), v(x1, y0), v(x1, y1), v(x0, y1)],
            feather: 8.0,
            opacity: 1.0,
            expansion: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TextAlign {
    Left,
    Center,
    Right,
}

fn default_font_family() -> String {
    "Sans".into()
}

fn default_one_f32() -> f32 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TextLayerSpec {
    pub text: String,
    pub font_size_px: f32,
    #[serde(default = "default_font_family")]
    pub font_family: String,
    pub color: [f32; 4],
    pub stroke_color: [f32; 4],
    pub stroke_width_px: f32,
    pub align: TextAlign,
    pub tracking_px: f32,
    pub line_height: f32,
    pub bg_box: bool,
    pub bg_color: [f32; 4],
    #[serde(default)]
    pub shadow_enabled: bool,
    #[serde(default)]
    pub shadow_color: [f32; 4],
    #[serde(default)]
    pub shadow_offset: [f32; 2],
    #[serde(default)]
    pub shadow_blur_px: f32,
    #[serde(default)]
    pub gradient_enabled: bool,
    #[serde(default)]
    pub gradient_end_color: [f32; 4],
    /// Typewriter character reveal progress [0.0, 1.0].
    #[serde(default = "default_one_f32")]
    pub typewriter_progress: f32,
    /// Text Animator range [0, 1]
    pub animator_range_start: f32,
    pub animator_range_end: f32,
    pub animator_y_offset_px: f32,
    pub animator_opacity: f32,
    #[serde(default)]
    pub per_char_3d: bool,
    #[serde(default)]
    pub text_preset: String,
}

impl Default for TextLayerSpec {
    fn default() -> Self {
        Self {
            text: "PrismCut Title".into(),
            font_size_px: 72.0,
            font_family: default_font_family(),
            color: [1.0, 1.0, 1.0, 1.0],
            stroke_color: [0.0, 0.0, 0.0, 1.0],
            stroke_width_px: 0.0,
            align: TextAlign::Center,
            tracking_px: 2.0,
            line_height: 1.2,
            bg_box: false,
            bg_color: [0.0, 0.0, 0.0, 0.6],
            shadow_enabled: false,
            shadow_color: [0.0, 0.0, 0.0, 0.75],
            shadow_offset: [4.0, 6.0],
            shadow_blur_px: 8.0,
            gradient_enabled: false,
            gradient_end_color: [0.25, 0.75, 1.0, 1.0],
            typewriter_progress: 1.0,
            animator_range_start: 0.0,
            animator_range_end: 1.0,
            animator_y_offset_px: 0.0,
            animator_opacity: 1.0,
            per_char_3d: false,
            text_preset: String::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ShapeKind {
    Rectangle,
    Ellipse,
    Polygon,
    Star,
    CustomPath,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShapeLayerSpec {
    pub kind: ShapeKind,
    pub size: [f32; 2],
    pub corner_radius: f32,
    pub points: u32,
    pub inner_radius_ratio: f32,
    pub fill_enabled: bool,
    pub fill_color: [f32; 4],
    pub stroke_enabled: bool,
    pub stroke_color: [f32; 4],
    pub stroke_width_px: f32,
    pub trim_start: f32,
    pub trim_end: f32,
    pub trim_offset: f32,
    pub path: Vec<MaskVertex>,
    #[serde(default)]
    pub gradient_enabled: bool,
    #[serde(default)]
    pub gradient_end_color: [f32; 4],
    #[serde(default = "default_one_u32")]
    pub repeater_copies: u32,
    #[serde(default)]
    pub repeater_offset: [f32; 2],
    #[serde(default)]
    pub zigzag_ridges: u32,
    #[serde(default)]
    pub zigzag_size_px: f32,
    #[serde(default)]
    pub pucker_bloat: f32,
    #[serde(default)]
    pub twist_deg: f32,
    #[serde(default)]
    pub wiggle_paths: f32,
    #[serde(default)]
    pub round_corners_px: f32,
    #[serde(default)]
    pub offset_px: f32,
    #[serde(default)]
    pub merge_mode: u8,
}

fn default_one_u32() -> u32 {
    1
}

impl Default for ShapeLayerSpec {
    fn default() -> Self {
        Self {
            kind: ShapeKind::Rectangle,
            size: [360.0, 200.0],
            corner_radius: 16.0,
            points: 5,
            inner_radius_ratio: 0.45,
            fill_enabled: true,
            fill_color: [0.18, 0.55, 0.98, 1.0],
            stroke_enabled: true,
            stroke_color: [1.0, 1.0, 1.0, 1.0],
            stroke_width_px: 4.0,
            trim_start: 0.0,
            trim_end: 1.0,
            trim_offset: 0.0,
            path: Vec::new(),
            gradient_enabled: false,
            gradient_end_color: [0.65, 0.25, 0.98, 1.0],
            repeater_copies: 1,
            repeater_offset: [40.0, 0.0],
            zigzag_ridges: 0,
            zigzag_size_px: 0.0,
            pucker_bloat: 0.0,
            twist_deg: 0.0,
            wiggle_paths: 0.0,
            round_corners_px: 0.0,
            offset_px: 0.0,
            merge_mode: 0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LightKind {
    Point,
    Directional,
    Spot,
    Ambient,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Primitive3D {
    Cube,
    Plane,
    Sphere,
    Cylinder,
    Cone,
    Torus { radius: f32, tube_radius: f32 },
    Icosahedron,
    ExtrudedText { text: String, depth: f32 },
    ObjMesh { obj_path: PathBuf },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum LayerKind {
    Media { asset_id: String, trim_in: Tick, speed: f64 },
    Solid { color: [f32; 4] },
    Text(TextLayerSpec),
    Shape(ShapeLayerSpec),
    Adjustment,
    Precomp { comp_id: String },
    Null,
    Camera3D {
        fov_deg: f32,
        focal_length_mm: f32,
        depth_of_field: bool,
        aperture: f32,
        focus_distance: f32,
    },
    Light3D {
        kind: LightKind,
        color: [f32; 3],
        intensity: f32,
        cone_angle_deg: f32,
        casts_shadows: bool,
    },
    Mesh3D {
        primitive: Primitive3D,
        base_color: [f32; 4],
        metallic: f32,
        roughness: f32,
        wireframe: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum TrackMatteMode {
    #[default]
    None,
    Alpha,
    AlphaInverted,
    Luma,
    LumaInverted,
}

fn default_zero_vec3_track() -> PropertyTrack<Vec3> {
    PropertyTrack::constant(Vec3::ZERO)
}

fn default_zero_f64_track() -> PropertyTrack<f64> {
    PropertyTrack::constant(0.0)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnimatedTransform {
    pub position: PropertyTrack<Vec3>,
    pub anchor_point: PropertyTrack<Vec3>,
    pub scale: PropertyTrack<Vec3>,
    #[serde(default = "default_zero_vec3_track")]
    pub orientation_deg: PropertyTrack<Vec3>,
    pub rotation_deg: PropertyTrack<Vec3>,
    #[serde(default = "default_zero_f64_track")]
    pub skew_deg: PropertyTrack<f64>,
    pub opacity: PropertyTrack<f64>,
    pub expressions: BTreeMap<String, String>,
}

impl Default for AnimatedTransform {
    fn default() -> Self {
        Self::centered_at(0.0, 0.0)
    }
}

impl AnimatedTransform {
    pub fn centered_at(x: f32, y: f32) -> Self {
        Self {
            position: PropertyTrack::constant(Vec3::new(x as f64, y as f64, 0.0)),
            anchor_point: PropertyTrack::constant(Vec3::ZERO),
            scale: PropertyTrack::constant(Vec3::new(100.0, 100.0, 100.0)),
            orientation_deg: PropertyTrack::constant(Vec3::ZERO),
            rotation_deg: PropertyTrack::constant(Vec3::ZERO),
            skew_deg: PropertyTrack::constant(0.0),
            opacity: PropertyTrack::constant(100.0),
            expressions: BTreeMap::new(),
        }
    }

    pub fn evaluate(&self, t: Tick) -> LayerTransform3D {
        let rot = self.rotation_deg.evaluate(t);
        LayerTransform3D {
            anchor: self.anchor_point.evaluate(t),
            position: self.position.evaluate(t),
            scale_pct: self.scale.evaluate(t),
            orientation_deg: self.orientation_deg.evaluate(t),
            rotation_x_deg: rot.x,
            rotation_y_deg: rot.y,
            rotation_z_deg: rot.z,
            skew_deg: self.skew_deg.evaluate(t),
            opacity_pct: self.opacity.evaluate(t).clamp(0.0, 100.0),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrackPoint {
    pub id: String,
    pub name: String,
    pub start_frame: i64,
    pub search_radius_px: u32,
    pub samples: BTreeMap<i64, Vec2>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PuppetPin {
    pub id: String,
    pub name: String,
    pub rest_pos: [f64; 2],
    pub deformed_pos: [f64; 2],
    pub stiffness: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerStyles {
    pub global_light_angle_deg: f32,
    pub drop_shadow_enabled: bool,
    pub drop_shadow_color: [f32; 4],
    pub drop_shadow_angle_deg: f32,
    pub drop_shadow_distance_px: f32,
    pub drop_shadow_softness_px: f32,
    pub inner_shadow_enabled: bool,
    pub inner_shadow_color: [f32; 4],
    pub inner_shadow_distance_px: f32,
    pub inner_shadow_softness_px: f32,
    pub outer_glow_enabled: bool,
    pub outer_glow_color: [f32; 3],
    pub outer_glow_radius_px: f32,
    pub outer_glow_intensity: f32,
    pub inner_glow_enabled: bool,
    pub inner_glow_color: [f32; 3],
    pub inner_glow_radius_px: f32,
    pub inner_glow_intensity: f32,
    pub bevel_emboss_enabled: bool,
    pub bevel_depth: f32,
    pub bevel_softness_px: f32,
    pub satin_enabled: bool,
    pub satin_color: [f32; 3],
    pub satin_opacity: f32,
    pub stroke_enabled: bool,
    pub stroke_color: [f32; 3],
    pub stroke_width_px: f32,
    pub stroke_opacity: f32,
    pub color_overlay_enabled: bool,
    pub color_overlay_color: [f32; 3],
    pub color_overlay_opacity: f32,
    pub gradient_overlay_enabled: bool,
    pub gradient_overlay_a: [f32; 3],
    pub gradient_overlay_b: [f32; 3],
    pub gradient_overlay_angle_deg: f32,
    pub gradient_overlay_opacity: f32,
}

impl Default for LayerStyles {
    fn default() -> Self {
        Self {
            global_light_angle_deg: 135.0,
            drop_shadow_enabled: false,
            drop_shadow_color: [0.0, 0.0, 0.0, 0.75],
            drop_shadow_angle_deg: 135.0,
            drop_shadow_distance_px: 10.0,
            drop_shadow_softness_px: 12.0,
            inner_shadow_enabled: false,
            inner_shadow_color: [0.0, 0.0, 0.0, 0.7],
            inner_shadow_distance_px: 6.0,
            inner_shadow_softness_px: 8.0,
            outer_glow_enabled: false,
            outer_glow_color: [0.25, 0.85, 1.0],
            outer_glow_radius_px: 14.0,
            outer_glow_intensity: 1.2,
            inner_glow_enabled: false,
            inner_glow_color: [0.95, 0.45, 1.0],
            inner_glow_radius_px: 10.0,
            inner_glow_intensity: 0.9,
            bevel_emboss_enabled: false,
            bevel_depth: 0.9,
            bevel_softness_px: 4.0,
            satin_enabled: false,
            satin_color: [0.2, 0.25, 0.4],
            satin_opacity: 0.4,
            stroke_enabled: false,
            stroke_color: [1.0, 1.0, 1.0],
            stroke_width_px: 4.0,
            stroke_opacity: 1.0,
            color_overlay_enabled: false,
            color_overlay_color: [0.25, 0.65, 1.0],
            color_overlay_opacity: 0.8,
            gradient_overlay_enabled: false,
            gradient_overlay_a: [0.15, 0.85, 1.0],
            gradient_overlay_b: [0.78, 0.25, 1.0],
            gradient_overlay_angle_deg: 45.0,
            gradient_overlay_opacity: 0.9,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Layer {
    pub id: String,
    pub name: String,
    pub enabled: bool,
    pub solo: bool,
    pub locked: bool,
    pub is_3d: bool,
    pub parent_id: Option<String>,
    pub blend_mode: BlendMode,
    pub track_matte: TrackMatteMode,
    pub in_tick: Tick,
    pub out_tick: Tick,
    pub start_offset: Tick,
    pub motion_blur: bool,
    pub kind: LayerKind,
    pub transform: AnimatedTransform,
    pub masks: Vec<MaskPath>,
    pub effects: Vec<EffectInstance>,
    pub grade: ColorGrade,
    pub trackers: Vec<TrackPoint>,
    #[serde(default)]
    pub styles: LayerStyles,
    #[serde(default)]
    pub puppet_pins: Vec<PuppetPin>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EssentialControl {
    pub id: String,
    pub label: String,
    pub target_layer_id: String,
    pub property_path: String,
    #[serde(default)]
    pub min_val: f32,
    #[serde(default = "default_one_f32")]
    pub max_val: f32,
    #[serde(default)]
    pub value: f32,
}

impl Default for EssentialControl {
    fn default() -> Self {
        Self {
            id: String::new(),
            label: String::new(),
            target_layer_id: String::new(),
            property_path: String::new(),
            min_val: 0.0,
            max_val: 1.0,
            value: 0.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Composition {
    pub id: String,
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub fps: FrameRate,
    pub duration: Tick,
    pub background: [f32; 4],
    pub color_space: ColorSpace,
    pub motion_blur_shutter_deg: f32,
    pub motion_blur_samples: u8,
    pub layers: Vec<Layer>,
    pub work_area: TimeRange,
    #[serde(default)]
    pub camera_solve: Option<crate::v2::CameraSolveData>,
    #[serde(default)]
    pub essential_controls: Vec<EssentialControl>,
    #[serde(default)]
    pub work_in: Option<Tick>,
    #[serde(default)]
    pub work_out: Option<Tick>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ClipSource {
    MediaAsset { asset_id: String },
    Composition { comp_id: String },
    Title(TextLayerSpec),
    ColorGenerator { color: [f32; 4] },
    Compound { sequence_id: String },
    AdjustmentLayer,
    Multicam {
        angles: Vec<String>,
        active_angle: usize,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimelineClip {
    pub id: String,
    pub name: String,
    pub source: ClipSource,
    pub timeline_start: Tick,
    pub timeline_duration: Tick,
    pub source_in: Tick,
    pub speed: f64,
    pub enabled: bool,
    pub locked: bool,
    pub opacity: f32,
    pub blend_mode: BlendMode,
    pub transform: AnimatedTransform,
    pub effects: Vec<EffectInstance>,
    pub grade: ColorGrade,
    pub audio_gain_db: f32,
    pub audio_pan: f32,
    pub audio_mute: bool,
    pub audio_fade_in: Tick,
    pub audio_fade_out: Tick,
    pub linked_clip_id: Option<String>,
    #[serde(default)]
    pub reverse: bool,
    #[serde(default)]
    pub freeze_frame_tick: Option<Tick>,
    #[serde(default)]
    pub masks: Vec<MaskPath>,
    #[serde(default)]
    pub track_matte: TrackMatteMode,
    #[serde(default)]
    pub styles: LayerStyles,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransitionAttachment {
    pub id: String,
    pub left_clip_id: Option<String>,
    pub right_clip_id: Option<String>,
    pub kind: TransitionKind,
    pub duration: Tick,
    pub center_tick: Tick,
    pub feather: f32,
    pub angle_deg: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TrackKind {
    Video,
    Audio,
    Subtitle,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum AudioDspEffect {
    Eq3Band { low_db: f32, mid_db: f32, high_db: f32 },
    HighPass { cutoff_hz: f32 },
    LowPass { cutoff_hz: f32 },
    Compressor {
        threshold_db: f32,
        ratio: f32,
        attack_ms: f32,
        release_ms: f32,
        makeup_db: f32,
    },
    Limiter { ceiling_db: f32 },
    Delay { delay_ms: f32, feedback: f32, mix: f32 },
    Reverb { room_size: f32, damping: f32, mix: f32 },
    NoiseGate {
        threshold_db: f32,
        ratio: f32,
        attack_ms: f32,
        release_ms: f32,
    },
    StereoWidth { width: f32 },
    ParametricEq4 {
        /// `[freq_hz, gain_db, q]` per band (4 bands).
        bands: [[f32; 3]; 4],
    },
    ChorusFlange {
        rate_hz: f32,
        depth_ms: f32,
        mix: f32,
    },
    Distortion {
        drive_db: f32,
        tone_hz: f32,
        mix: f32,
    },
    /// Reverse audio block/clip playback.
    Backwards,
    /// Two-band Bass & Treble shelving equalizer.
    BassTreble { bass_db: f32, treble_db: f32 },
    /// Combined cascaded High-Pass and Low-Pass crossover filter.
    HighLowPass { high_pass_hz: f32, low_pass_hz: f32 },
    /// Amplitude / Frequency / Ring modulator with carrier oscillator.
    Modulator {
        mode: usize,
        waveform: usize,
        rate_hz: f32,
        depth: f32,
    },
    /// 2x2 Stereo channel matrix router & balance mixer.
    StereoMixer {
        left_to_left: f32,
        right_to_left: f32,
        left_to_right: f32,
        right_to_right: f32,
    },
    /// Procedural test/synth tone generator (Sine/Square/Triangle/Saw/Noise).
    Tone {
        waveform: usize,
        freq_hz: f32,
        level_db: f32,
        blend_original: bool,
    },
    /// ITU-R BS.1770 LUFS target loudness normalizer + ceiling limiter (CapCut LoudNorm pattern).
    LoudNorm { target_lufs: f32, true_peak_db: f32 },
    /// Dynamic sidechain-style envelope auto-ducker (CapCut Ducker pattern).
    AutoDuck {
        duck_db: f32,
        threshold_db: f32,
        attack_ms: f32,
        release_ms: f32,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Track {
    pub id: String,
    pub name: String,
    pub kind: TrackKind,
    pub enabled: bool,
    pub muted: bool,
    pub solo: bool,
    pub locked: bool,
    pub volume_db: f32,
    pub pan: f32,
    pub bus_id: String,
    pub clips: Vec<TimelineClip>,
    pub transitions: Vec<TransitionAttachment>,
    pub audio_fx: Vec<AudioDspEffect>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioBus {
    pub id: String,
    pub name: String,
    pub volume_db: f32,
    pub pan: f32,
    pub muted: bool,
    pub solo: bool,
    pub audio_fx: Vec<AudioDspEffect>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Marker {
    pub id: String,
    pub tick: Tick,
    pub label: String,
    pub color: [u8; 3],
    pub notes: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Sequence {
    pub id: String,
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub fps: FrameRate,
    pub duration: Tick,
    pub tracks: Vec<Track>,
    pub buses: Vec<AudioBus>,
    pub markers: Vec<Marker>,
    #[serde(default)]
    pub work_in: Option<Tick>,
    #[serde(default)]
    pub work_out: Option<Tick>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum VfxNodeKind {
    MediaIn { asset_id: String },
    CompIn { comp_id: String },
    Background { color: [f32; 4] },
    Merge { blend_mode: BlendMode, mix: f32 },
    Transform { translate: Vec2, scale: Vec2, rotation_deg: f32 },
    Effect { effect_id: String, params: ParamMap },
    ColorCorrect(ColorGrade),
    MaskShape(MaskPath),
    Keyer {
        key_color: [f32; 3],
        tolerance: f32,
        softness: f32,
        spill: f32,
    },
    Blur {
        radius_x: f32,
        radius_y: f32,
        directional_deg: f32,
    },
    Glow {
        threshold: f32,
        intensity: f32,
        radius_px: f32,
        tint: [f32; 3],
    },
    Curves {
        luma: Vec<CurvePoint>,
        red: Vec<CurvePoint>,
        green: Vec<CurvePoint>,
        blue: Vec<CurvePoint>,
    },
    Distortion {
        mode: String,
        amount: f32,
        frequency: f32,
    },
    Text(TextLayerSpec),
    Shape(ShapeLayerSpec),
    Particles {
        preset_kind: usize,
        birth_rate: f32,
        velocity: f32,
        gravity: f32,
        size_px: f32,
        color: [f32; 4],
        seed: u32,
    },
    Camera3D {
        fov_deg: f32,
        pos: [f32; 3],
        target: [f32; 3],
    },
    Light3D {
        color: [f32; 3],
        intensity: f32,
        pos: [f32; 3],
    },
    Scene3D {
        primitive: Primitive3D,
        base_color: [f32; 3],
        roughness: f32,
        metallic: f32,
        rotation_deg: [f32; 3],
    },
    CommentBackdrop {
        title: String,
        note: String,
        color: [u8; 3],
        size: [f32; 2],
    },
    Group {
        label: String,
        collapsed: bool,
        members: Vec<String>,
    },
    MediaOut,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VfxNode {
    pub id: String,
    pub name: String,
    pub pos: [f32; 2],
    pub bypass: bool,
    pub kind: VfxNodeKind,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VfxEdge {
    pub from_node: String,
    pub from_port: String,
    pub to_node: String,
    pub to_port: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeGraph {
    pub id: String,
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub nodes: Vec<VfxNode>,
    pub edges: Vec<VfxEdge>,
}

impl NodeGraph {
    /// Returns a cycle-free evaluation order (Kahn's topological sort).
    pub fn topological_order(&self) -> Result<Vec<String>, &'static str> {
        let mut indegree: BTreeMap<String, usize> =
            self.nodes.iter().map(|n| (n.id.clone(), 0)).collect();
        let mut adj: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for e in &self.edges {
            if let Some(d) = indegree.get_mut(&e.to_node) {
                *d += 1;
            }
            adj.entry(e.from_node.clone())
                .or_default()
                .push(e.to_node.clone());
        }
        let mut queue: VecDeque<String> = indegree
            .iter()
            .filter_map(|(id, &deg)| (deg == 0).then(|| id.clone()))
            .collect();
        let mut order = Vec::with_capacity(self.nodes.len());
        while let Some(u) = queue.pop_front() {
            order.push(u.clone());
            if let Some(nbrs) = adj.get(&u) {
                for v in nbrs {
                    if let Some(d) = indegree.get_mut(v) {
                        *d -= 1;
                        if *d == 0 {
                            queue.push_back(v.clone());
                        }
                    }
                }
            }
        }
        if order.len() != self.nodes.len() {
            Err("node graph contains a cycle")
        } else {
            Ok(order)
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExportCodec {
    H264,
    H265,
    Av1,
    ProRes422,
    Vp9WebM,
    PngSequence,
    JpegSequence,
    WavAudio,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ExportTarget {
    Sequence { sequence_id: String },
    Composition { comp_id: String },
    NodeGraph { graph_id: String },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum RenderJobStatus {
    Queued,
    Rendering { progress: f32 },
    Completed,
    Failed(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RenderJob {
    pub id: String,
    pub name: String,
    pub preset_name: String,
    pub target: ExportTarget,
    pub output_path: PathBuf,
    pub width: u32,
    pub height: u32,
    pub fps: FrameRate,
    pub codec: ExportCodec,
    pub crf_or_quality: u8,
    pub audio_bitrate_kbps: u32,
    pub include_alpha: bool,
    pub status: RenderJobStatus,
}

#[derive(Debug, Clone)]
pub struct DeliveryPreset {
    pub id: &'static str,
    pub name: &'static str,
    pub width: u32,
    pub height: u32,
    pub fps: FrameRate,
    pub codec: ExportCodec,
    pub crf_or_quality: u8,
    pub audio_bitrate_kbps: u32,
    pub include_alpha: bool,
    pub extension: &'static str,
}

impl RenderJob {
    /// Professional built-in delivery presets inspired by Resolve Deliver & AE Render Queue.
    pub fn delivery_presets() -> &'static [DeliveryPreset] {
        &[
            DeliveryPreset { id: "yt_1080p", name: "YouTube 1080p H.264", width: 1920, height: 1080, fps: FrameRate::FPS_30, codec: ExportCodec::H264, crf_or_quality: 18, audio_bitrate_kbps: 256, include_alpha: false, extension: "mp4" },
            DeliveryPreset { id: "master_4k", name: "4K 30fps Master H.265", width: 3840, height: 2160, fps: FrameRate::FPS_30, codec: ExportCodec::H265, crf_or_quality: 16, audio_bitrate_kbps: 320, include_alpha: false, extension: "mp4" },
            DeliveryPreset { id: "web_720p", name: "Web Fast MP4 720p", width: 1280, height: 720, fps: FrameRate::FPS_30, codec: ExportCodec::H264, crf_or_quality: 22, audio_bitrate_kbps: 192, include_alpha: false, extension: "mp4" },
            DeliveryPreset { id: "reels_vertical", name: "Vertical Reels / Shorts 9:16", width: 1080, height: 1920, fps: FrameRate::FPS_60, codec: ExportCodec::H264, crf_or_quality: 19, audio_bitrate_kbps: 256, include_alpha: false, extension: "mp4" },
            DeliveryPreset { id: "prores_hq", name: "Cinema ProRes 422 Master", width: 1920, height: 1080, fps: FrameRate::FPS_24, codec: ExportCodec::ProRes422, crf_or_quality: 3, audio_bitrate_kbps: 320, include_alpha: false, extension: "mov" },
            DeliveryPreset { id: "alpha_vp9", name: "Transparent Alpha WebM", width: 1280, height: 720, fps: FrameRate::FPS_30, codec: ExportCodec::Vp9WebM, crf_or_quality: 18, audio_bitrate_kbps: 192, include_alpha: true, extension: "webm" },
            DeliveryPreset { id: "png_seq", name: "PNG Image Sequence (RGBA)", width: 1920, height: 1080, fps: FrameRate::FPS_30, codec: ExportCodec::PngSequence, crf_or_quality: 0, audio_bitrate_kbps: 0, include_alpha: true, extension: "png" },
            DeliveryPreset { id: "wav_audio", name: "Uncompressed WAV Audio Master", width: 1280, height: 720, fps: FrameRate::FPS_30, codec: ExportCodec::WavAudio, crf_or_quality: 0, audio_bitrate_kbps: 1536, include_alpha: false, extension: "wav" },
            DeliveryPreset { id: "master_4k60", name: "4K 60fps Master H.265", width: 3840, height: 2160, fps: FrameRate::FPS_60, codec: ExportCodec::H265, crf_or_quality: 15, audio_bitrate_kbps: 320, include_alpha: false, extension: "mp4" },
            DeliveryPreset { id: "master_4k120", name: "4K 120fps Ultra Smooth H.265", width: 3840, height: 2160, fps: FrameRate::FPS_120, codec: ExportCodec::H265, crf_or_quality: 15, audio_bitrate_kbps: 320, include_alpha: false, extension: "mp4" },
            DeliveryPreset { id: "master_8k60", name: "8K Ultra Cinema H.265 (60fps)", width: 7680, height: 4320, fps: FrameRate::FPS_60, codec: ExportCodec::H265, crf_or_quality: 14, audio_bitrate_kbps: 320, include_alpha: false, extension: "mp4" },
            DeliveryPreset { id: "master_8k120", name: "8K 120fps Pro Extreme H.265", width: 7680, height: 4320, fps: FrameRate::FPS_120, codec: ExportCodec::H265, crf_or_quality: 14, audio_bitrate_kbps: 512, include_alpha: false, extension: "mp4" },
            DeliveryPreset { id: "prores_4k", name: "4K ProRes 422 Cinema Master", width: 3840, height: 2160, fps: FrameRate::FPS_24, codec: ExportCodec::ProRes422, crf_or_quality: 2, audio_bitrate_kbps: 320, include_alpha: false, extension: "mov" },
        ]
    }

    pub fn from_preset(id: String, preset: &DeliveryPreset, target: ExportTarget, output_path: PathBuf) -> Self {
        Self {
            id,
            name: preset.name.to_string(),
            preset_name: preset.name.to_string(),
            target,
            output_path,
            width: preset.width,
            height: preset.height,
            fps: preset.fps,
            codec: preset.codec,
            crf_or_quality: preset.crf_or_quality,
            audio_bitrate_kbps: preset.audio_bitrate_kbps,
            include_alpha: preset.include_alpha,
            status: RenderJobStatus::Queued,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Project {
    pub version: u32,
    pub name: String,
    pub fps: FrameRate,
    pub width: u32,
    pub height: u32,
    pub playhead: Tick,
    pub next_id: u64,
    pub active_sequence_id: Option<String>,
    pub active_comp_id: Option<String>,
    pub active_graph_id: Option<String>,
    pub bins: Vec<MediaBin>,
    pub assets: Vec<MediaAsset>,
    pub sequences: Vec<Sequence>,
    pub compositions: Vec<Composition>,
    pub node_graphs: Vec<NodeGraph>,
    pub render_queue: Vec<RenderJob>,
    pub custom_presets: Vec<EffectPreset>,
    #[serde(default)]
    pub color_pipeline: crate::v2::ColorPipelineSettings,
    #[serde(default)]
    pub roto_layers: BTreeMap<String, crate::v2::RotoLayerData>,
    #[serde(default)]
    pub planar_tracks: BTreeMap<String, Vec<crate::v2::PlanarTrackData>>,
    #[serde(default)]
    pub color_nodes: BTreeMap<String, crate::v2::ColorNodeGraph>,
    #[serde(default)]
    pub media_ext: BTreeMap<String, crate::v2::MediaAssetExt>,
    #[serde(default)]
    pub clip_ext: BTreeMap<String, crate::v2::TimelineClipExt>,
    #[serde(default)]
    pub layer_ext: BTreeMap<String, crate::v2::LayerExt>,
    #[serde(default)]
    pub track_ext: BTreeMap<String, crate::v2::TrackExt>,
}

impl Project {
    pub fn alloc_id(&mut self, prefix: &str) -> String {
        self.next_id += 1;
        format!("{prefix}_{}", self.next_id)
    }

    /// Creates a clean ready-to-edit project with one Sequence (V1/V2 + A1/A2), one Motion Comp, and one VFX Node Graph.
    pub fn new_starter(name: impl Into<String>) -> Self {
        let mut p = Self {
            version: PROJECT_FORMAT_VERSION,
            name: name.into(),
            fps: FrameRate::FPS_30,
            width: 1280,
            height: 720,
            playhead: Tick::ZERO,
            next_id: 100,
            active_sequence_id: None,
            active_comp_id: None,
            active_graph_id: None,
            bins: vec![MediaBin {
                id: "bin_root".into(),
                name: "Master Bin".into(),
                asset_ids: Vec::new(),
                children: Vec::new(),
            }],
            assets: Vec::new(),
            sequences: Vec::new(),
            compositions: Vec::new(),
            node_graphs: Vec::new(),
            render_queue: Vec::new(),
            custom_presets: Vec::new(),
            color_pipeline: crate::v2::ColorPipelineSettings::default(),
            roto_layers: BTreeMap::new(),
            planar_tracks: BTreeMap::new(),
            color_nodes: BTreeMap::new(),
            media_ext: BTreeMap::new(),
            clip_ext: BTreeMap::new(),
            layer_ext: BTreeMap::new(),
            track_ext: BTreeMap::new(),
        };

        let seq_id = p.alloc_id("seq");
        let dur_10s = Tick::from_seconds(10.0);
        let title_clip_id = p.alloc_id("clip");
        let bg_clip_id = p.alloc_id("clip");
        let seq = Sequence {
            id: seq_id.clone(),
            name: "Main Timeline".into(),
            width: p.width,
            height: p.height,
            fps: p.fps,
            duration: dur_10s,
            tracks: vec![
                Track {
                    id: p.alloc_id("trk"),
                    name: "V2 Titles & Overlays".into(),
                    kind: TrackKind::Video,
                    enabled: true,
                    muted: false,
                    solo: false,
                    locked: false,
                    volume_db: 0.0,
                    pan: 0.0,
                    bus_id: "bus_master".into(),
                    clips: vec![TimelineClip {
                        id: title_clip_id,
                        name: "Welcome Title".into(),
                        source: ClipSource::Title(TextLayerSpec {
                            text: "PrismCut Studio".into(),
                            font_size_px: 64.0,
                            ..Default::default()
                        }),
                        timeline_start: Tick::from_seconds(0.5),
                        timeline_duration: Tick::from_seconds(4.0),
                        source_in: Tick::ZERO,
                        speed: 1.0,
                        enabled: true,
                        locked: false,
                        opacity: 1.0,
                        blend_mode: BlendMode::Normal,
                        transform: AnimatedTransform::centered_at(640.0, 360.0),
                        effects: Vec::new(),
                        grade: ColorGrade::default(),
                        audio_gain_db: 0.0,
                        audio_pan: 0.0,
                        audio_mute: false,
                        audio_fade_in: Tick::ZERO,
                        audio_fade_out: Tick::ZERO,
                        linked_clip_id: None,
                        reverse: false,
                        freeze_frame_tick: None,
                        masks: Vec::new(),
                        track_matte: TrackMatteMode::None,
                        styles: LayerStyles::default(),
                    }],
                    transitions: Vec::new(),
                    audio_fx: Vec::new(),
                },
                Track {
                    id: p.alloc_id("trk"),
                    name: "V1 Main Video".into(),
                    kind: TrackKind::Video,
                    enabled: true,
                    muted: false,
                    solo: false,
                    locked: false,
                    volume_db: 0.0,
                    pan: 0.0,
                    bus_id: "bus_master".into(),
                    clips: vec![TimelineClip {
                        id: bg_clip_id,
                        name: "Deep Slate Plate".into(),
                        source: ClipSource::ColorGenerator {
                            color: [0.04, 0.07, 0.14, 1.0],
                        },
                        timeline_start: Tick::ZERO,
                        timeline_duration: Tick::from_seconds(5.0),
                        source_in: Tick::ZERO,
                        speed: 1.0,
                        enabled: true,
                        locked: false,
                        opacity: 1.0,
                        blend_mode: BlendMode::Normal,
                        transform: AnimatedTransform::centered_at(640.0, 360.0),
                        effects: Vec::new(),
                        grade: ColorGrade::default(),
                        audio_gain_db: 0.0,
                        audio_pan: 0.0,
                        audio_mute: false,
                        audio_fade_in: Tick::ZERO,
                        audio_fade_out: Tick::ZERO,
                        linked_clip_id: None,
                        reverse: false,
                        freeze_frame_tick: None,
                        masks: Vec::new(),
                        track_matte: TrackMatteMode::None,
                        styles: LayerStyles::default(),
                    }],
                    transitions: Vec::new(),
                    audio_fx: Vec::new(),
                },
                Track {
                    id: p.alloc_id("trk"),
                    name: "A1 Dialogue / Main".into(),
                    kind: TrackKind::Audio,
                    enabled: true,
                    muted: false,
                    solo: false,
                    locked: false,
                    volume_db: 0.0,
                    pan: 0.0,
                    bus_id: "bus_master".into(),
                    clips: Vec::new(),
                    transitions: Vec::new(),
                    audio_fx: Vec::new(),
                },
                Track {
                    id: p.alloc_id("trk"),
                    name: "A2 Music / SFX".into(),
                    kind: TrackKind::Audio,
                    enabled: true,
                    muted: false,
                    solo: false,
                    locked: false,
                    volume_db: -3.0,
                    pan: 0.0,
                    bus_id: "bus_master".into(),
                    clips: Vec::new(),
                    transitions: Vec::new(),
                    audio_fx: Vec::new(),
                },
            ],
            buses: vec![
                AudioBus {
                    id: "bus_master".into(),
                    name: "Master".into(),
                    volume_db: 0.0,
                    pan: 0.0,
                    muted: false,
                    solo: false,
                    audio_fx: vec![AudioDspEffect::Limiter { ceiling_db: -0.5 }],
                },
            ],
            markers: Vec::new(),
            work_in: None,
            work_out: None,
        };
        p.sequences.push(seq);
        p.active_sequence_id = Some(seq_id);

        let comp_id = p.alloc_id("comp");
        let comp = Composition {
            id: comp_id.clone(),
            name: "Main Motion Comp".into(),
            width: p.width,
            height: p.height,
            fps: p.fps,
            duration: dur_10s,
            background: [0.02, 0.03, 0.06, 1.0],
            color_space: ColorSpace::LinearSrgb,
            motion_blur_shutter_deg: 180.0,
            motion_blur_samples: 8,
            work_area: TimeRange::new(Tick::ZERO, dur_10s),
            camera_solve: None,
            essential_controls: Vec::new(),
            work_in: None,
            work_out: None,
            layers: vec![Layer {
                id: p.alloc_id("lyr"),
                name: "Hero Title".into(),
                enabled: true,
                solo: false,
                locked: false,
                is_3d: false,
                parent_id: None,
                blend_mode: BlendMode::Normal,
                track_matte: TrackMatteMode::None,
                in_tick: Tick::ZERO,
                out_tick: dur_10s,
                start_offset: Tick::ZERO,
                motion_blur: false,
                kind: LayerKind::Text(TextLayerSpec::default()),
                transform: AnimatedTransform::centered_at(640.0, 360.0),
                masks: Vec::new(),
                effects: Vec::new(),
                grade: ColorGrade::default(),
                trackers: Vec::new(),
                styles: LayerStyles::default(),
                puppet_pins: Vec::new(),
            }],
        };
        p.compositions.push(comp);
        p.active_comp_id = Some(comp_id);

        let graph_id = p.alloc_id("graph");
        let n_bg = p.alloc_id("node");
        let n_fx = p.alloc_id("node");
        let n_out = p.alloc_id("node");
        let graph = NodeGraph {
            id: graph_id.clone(),
            name: "VFX Compositor".into(),
            width: p.width,
            height: p.height,
            nodes: vec![
                VfxNode {
                    id: n_bg.clone(),
                    name: "Background1".into(),
                    pos: [80.0, 140.0],
                    bypass: false,
                    kind: VfxNodeKind::Background {
                        color: [0.05, 0.08, 0.16, 1.0],
                    },
                },
                VfxNode {
                    id: n_fx.clone(),
                    name: "DeepGlow1".into(),
                    pos: [280.0, 140.0],
                    bypass: false,
                    kind: VfxNodeKind::Effect {
                        effect_id: "fx.glow.deep".into(),
                        params: prism_effects::EffectCatalog::builtin()
                            .find("fx.glow.deep")
                            .map(|d| d.default_params())
                            .unwrap_or_default(),
                    },
                },
                VfxNode {
                    id: n_out.clone(),
                    name: "MediaOut1".into(),
                    pos: [480.0, 140.0],
                    bypass: false,
                    kind: VfxNodeKind::MediaOut,
                },
            ],
            edges: vec![
                VfxEdge {
                    from_node: n_bg,
                    from_port: "out".into(),
                    to_node: n_fx.clone(),
                    to_port: "in".into(),
                },
                VfxEdge {
                    from_node: n_fx,
                    from_port: "out".into(),
                    to_node: n_out,
                    to_port: "in".into(),
                },
            ],
        };
        p.node_graphs.push(graph);
        p.active_graph_id = Some(graph_id);

        p
    }

    pub fn add_solid_asset(&mut self, name: impl Into<String>, color: [f32; 4]) -> String {
        let id = self.alloc_id("asset");
        let asset = MediaAsset {
            id: id.clone(),
            name: name.into(),
            path: PathBuf::new(),
            proxy_path: None,
            kind: MediaKind::Solid,
            status: MediaStatus::Online,
            width: self.width,
            height: self.height,
            fps: self.fps,
            duration: Tick::from_seconds(10.0),
            has_audio: false,
            audio_channels: 0,
            audio_sample_rate: 48_000,
            codec: "solid".into(),
            color_space: ColorSpace::LinearSrgb,
            solid_color: Some(color),
            tags: vec!["solid".into()],
            metadata: BTreeMap::new(),
            waveform_peaks: Vec::new(),
        };
        self.assets.push(asset);
        if let Some(bin) = self.bins.first_mut() {
            bin.asset_ids.push(id.clone());
        }
        id
    }

    pub fn find_asset(&self, id: &str) -> Option<&MediaAsset> {
        self.assets.iter().find(|a| a.id == id)
    }

    pub fn find_asset_mut(&mut self, id: &str) -> Option<&mut MediaAsset> {
        self.assets.iter_mut().find(|a| a.id == id)
    }

    pub fn find_sequence(&self, id: &str) -> Option<&Sequence> {
        self.sequences.iter().find(|s| s.id == id)
    }

    pub fn find_sequence_mut(&mut self, id: &str) -> Option<&mut Sequence> {
        self.sequences.iter_mut().find(|s| s.id == id)
    }

    pub fn find_comp(&self, id: &str) -> Option<&Composition> {
        self.compositions.iter().find(|c| c.id == id)
    }

    pub fn find_comp_mut(&mut self, id: &str) -> Option<&mut Composition> {
        self.compositions.iter_mut().find(|c| c.id == id)
    }

    pub fn find_graph(&self, id: &str) -> Option<&NodeGraph> {
        self.node_graphs.iter().find(|g| g.id == id)
    }

    pub fn find_graph_mut(&mut self, id: &str) -> Option<&mut NodeGraph> {
        self.node_graphs.iter_mut().find(|g| g.id == id)
    }

    pub fn refresh_media_status(&mut self, base_dir: Option<&Path>) {
        let resolve = |p: &Path| -> PathBuf {
            if p.is_relative() {
                base_dir.map(|d| d.join(p)).unwrap_or_else(|| p.to_path_buf())
            } else {
                p.to_path_buf()
            }
        };
        for asset in &mut self.assets {
            if matches!(
                asset.kind,
                MediaKind::Solid | MediaKind::Compound | MediaKind::Adjustment | MediaKind::Subtitle
            ) {
                asset.status = MediaStatus::Online;
                continue;
            }
            let ext = self.media_ext.get(&asset.id);
            let lut_ok = ext
                .and_then(|e| e.lut_path.as_ref())
                .map(|p| resolve(p).exists())
                .unwrap_or(true);
            let ext_proxy_ok = ext
                .and_then(|e| e.proxy_path.as_ref())
                .map(|p| resolve(p).exists())
                .unwrap_or(false);
            let resolved = resolve(&asset.path);
            let source_exists = if asset.kind == MediaKind::ImageSequence {
                resolved.exists()
                    || ext
                        .and_then(|e| e.sequence_pattern.as_ref())
                        .and_then(|pat| {
                            let s = pat.as_str();
                            let start = ext.map(|e| e.sequence_start_frame).unwrap_or(0);
                            (start..=(start + 32)).find_map(|idx| {
                                let formatted = if s.contains("%04d") {
                                    s.replace("%04d", &format!("{idx:04}"))
                                } else if s.contains("%d") {
                                    s.replace("%d", &format!("{idx}"))
                                } else {
                                    s.to_string()
                                };
                                let p = resolve(Path::new(&formatted));
                                p.exists().then_some(p)
                            })
                        })
                        .is_some()
            } else {
                resolved.exists()
            };
            if source_exists && lut_ok {
                let direct_proxy_ok = asset
                    .proxy_path
                    .as_ref()
                    .map(|p| resolve(p).exists())
                    .unwrap_or(false);
                if direct_proxy_ok || ext_proxy_ok {
                    asset.status = MediaStatus::ProxyReady;
                } else {
                    asset.status = MediaStatus::Online;
                }
            } else {
                asset.status = MediaStatus::Missing;
            }
        }
    }

    pub fn missing_assets(&self) -> Vec<&MediaAsset> {
        self.assets
            .iter()
            .filter(|a| a.status == MediaStatus::Missing)
            .collect()
    }
}

#[cfg(test)]
mod extended_model_tests {
    use super::*;

    #[test]
    fn layer_styles_3d_primitives_and_delivery_presets_roundtrip() {
        let mut proj = Project::new_starter("Extended Test");
        let comp = proj.compositions.first_mut().unwrap();
        let mut lyr = comp.layers[0].clone();
        lyr.id = "lyr_3d_ext".into();
        lyr.is_3d = true;
        lyr.styles.drop_shadow_enabled = true;
        lyr.styles.outer_glow_enabled = true;
        lyr.puppet_pins.push(PuppetPin {
            id: "pin_1".into(),
            name: "Head Pin".into(),
            rest_pos: [100.0, 200.0],
            deformed_pos: [125.0, 180.0],
            stiffness: 0.7,
        });
        lyr.kind = LayerKind::Mesh3D {
            primitive: Primitive3D::ExtrudedText {
                text: "PRISM 3D".into(),
                depth: 18.0,
            },
            base_color: [0.9, 0.5, 0.2, 1.0],
            metallic: 0.8,
            roughness: 0.25,
            wireframe: false,
        };
        comp.layers.push(lyr);

        let presets = RenderJob::delivery_presets();
        assert!(presets.len() >= 6);
        let job = RenderJob::from_preset(
            "job_1".into(),
            &presets[0],
            ExportTarget::Sequence {
                sequence_id: proj.active_sequence_id.clone().unwrap(),
            },
            PathBuf::from("out.mp4"),
        );
        proj.render_queue.push(job);

        let json = serde_json::to_string_pretty(&proj).unwrap();
        let restored: Project = serde_json::from_str(&json).unwrap();
        assert_eq!(restored.render_queue.len(), 1);
        let r_lyr = &restored.compositions[0].layers[1];
        assert!(r_lyr.styles.drop_shadow_enabled);
        assert_eq!(r_lyr.puppet_pins.len(), 1);
        assert!(matches!(
            r_lyr.kind,
            LayerKind::Mesh3D {
                primitive: Primitive3D::ExtrudedText { .. },
                ..
            }
        ));
    }
}

