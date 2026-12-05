//! PrismCut Studio v2 schema extensions for `.prismproj` documents.
//!
//! Covers non-destructive extension maps keyed by entity ID (`#[serde(default)]`
//! on `Project`) for backward-compatible `v1 -> v2` loading while modeling:
//! - Roto Brush foreground/background strokes & edge refinement settings
//! - Planar 4-point Mocha-style tracking & stabilization
//! - Resolve-style multi-node color grading trees
//! - Retime / Optical Flow & speed ramp curves
//! - Proxy, LUT, color-space & image-sequence asset metadata
//! - Guide/Adjustment/Compound/Multicam & Fairlight bus/automation tracks

use prism_color::ColorSpace;
use prism_math::PropertyTrack;
use prism_time::{SpeedRampPoint, Tick};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::PathBuf;

use crate::model::{ColorGrade, Marker};

/// Temporal retiming algorithm when playback speed differs from `1.0x`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum RetimeMode {
    /// Nearest source frame sampling.
    #[default]
    FrameSampling,
    /// Linear blend between the two nearest adjacent source frames.
    FrameBlending,
    /// Motion-vector optical flow frame synthesis.
    OpticalFlow,
}

/// Roto Brush stroke intent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RotoBrushKind {
    Foreground,
    Background,
    RefineEdge,
}

/// A single Roto Brush painting stroke at a given composition/clip time.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RotoStroke {
    pub id: String,
    pub kind: RotoBrushKind,
    pub frame_tick: Tick,
    pub radius_px: f32,
    /// Normalized `[0..1, 0..1]` stroke points in layer/frame space.
    pub points: Vec<[f32; 2]>,
}

/// Roto Brush segmentation and Refine Edge configuration per layer/clip.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RotoLayerData {
    pub enabled: bool,
    pub feather_px: f32,
    pub contrast: f32,
    pub shift_edge_pct: f32,
    pub choker_px: f32,
    pub decontaminate_colors: bool,
    pub decontaminate_amount: f32,
    pub invert_matte: bool,
    pub strokes: Vec<RotoStroke>,
    /// Keyframe frame numbers where strokes/masks were explicitly frozen/propagated.
    #[serde(default)]
    pub propagated_frames: Vec<i64>,
}

impl Default for RotoLayerData {
    fn default() -> Self {
        Self {
            enabled: true,
            feather_px: 2.0,
            contrast: 0.15,
            shift_edge_pct: 0.0,
            choker_px: 0.0,
            decontaminate_colors: true,
            decontaminate_amount: 0.65,
            invert_matte: false,
            strokes: Vec::new(),
            propagated_frames: Vec::new(),
        }
    }
}

/// A 4-corner planar region & solved 3x3 homography at one frame.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanarPointQuad {
    /// Normalized `[0..1, 0..1]` corners: Top-Left, Top-Right, Bottom-Right, Bottom-Left.
    pub corners: [[f32; 2]; 4],
    /// Row-major 3x3 homography mapping reference frame coordinates to this frame.
    pub homography: [f32; 9],
    pub confidence: f32,
    pub mean_error: f32,
}

impl Default for PlanarPointQuad {
    fn default() -> Self {
        Self {
            corners: [[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]],
            homography: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            confidence: 1.0,
            mean_error: 0.0,
        }
    }
}

/// Persistent planar tracker attached to a clip or layer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanarTrackData {
    pub id: String,
    pub name: String,
    pub reference_frame: i64,
    pub initial_quad: [[f32; 2]; 4],
    pub search_radius_px: u32,
    pub min_confidence: f32,
    pub samples: BTreeMap<i64, PlanarPointQuad>,
    pub linked_target_id: Option<String>,
}

/// Clip stabilization solver mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum StabilizeMode {
    Translation,
    TranslationRotation,
    #[default]
    TranslationRotationScale,
    Perspective,
}

/// Camera stabilization parameters for a timeline clip or comp layer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StabilizeSettings {
    pub enabled: bool,
    pub mode: StabilizeMode,
    /// Smoothing strength in `[0.0..=1.0]`.
    pub smoothness: f32,
    pub auto_zoom: bool,
    pub max_zoom: f32,
    /// Solved `[dx, dy, angle_rad, scale]` compensation per frame index.
    #[serde(default)]
    pub solved_offsets: BTreeMap<i64, [f32; 4]>,
}

impl Default for StabilizeSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            mode: StabilizeMode::TranslationRotationScale,
            smoothness: 0.5,
            auto_zoom: true,
            max_zoom: 1.25,
            solved_offsets: BTreeMap::new(),
        }
    }
}

/// Kind of node inside a Resolve-style clip/layer color grading graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ColorNodeKind {
    #[default]
    Serial,
    ParallelMixer,
    LayerMixer,
    OutsideNode,
    Lut3D,
}

/// A single grading node inside a `ColorNodeGraph`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ColorGradeNode {
    pub id: String,
    pub label: String,
    pub kind: ColorNodeKind,
    pub enabled: bool,
    pub pos: [f32; 2],
    pub grade: ColorGrade,
    pub key_gain: f32,
    pub key_invert: bool,
}

/// Edge connecting output port of `from_node` to input port (`src`, `bg`, `key`) of `to_node`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ColorNodeConnection {
    pub from_node: String,
    pub to_node: String,
    pub to_port: String,
}

/// Multi-node Resolve-inspired color pipeline owned by a clip or layer.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ColorNodeGraph {
    pub nodes: Vec<ColorGradeNode>,
    pub connections: Vec<ColorNodeConnection>,
}

/// Project-wide color management pipeline settings.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ColorPipelineSettings {
    pub working_space: ColorSpace,
    pub output_space: ColorSpace,
    pub enable_color_management: bool,
}

impl Default for ColorPipelineSettings {
    fn default() -> Self {
        Self {
            working_space: ColorSpace::LinearSrgb,
            output_space: ColorSpace::Srgb,
            enable_color_management: true,
        }
    }
}

/// Extended per-asset metadata (proxies, LUTs, color space tags, image sequences).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MediaAssetExt {
    pub proxy_path: Option<PathBuf>,
    pub proxy_width: u32,
    pub proxy_height: u32,
    pub use_proxy_in_preview: bool,
    pub is_image_sequence: bool,
    pub sequence_pattern: Option<String>,
    pub sequence_start_frame: i64,
    pub sequence_end_frame: i64,
    pub source_color_space: ColorSpace,
    pub lut_path: Option<PathBuf>,
    pub quick_hash: Option<String>,
    pub bin_path: String,
    pub tags: Vec<String>,
}

impl Default for MediaAssetExt {
    fn default() -> Self {
        Self {
            proxy_path: None,
            proxy_width: 0,
            proxy_height: 0,
            use_proxy_in_preview: true,
            is_image_sequence: false,
            sequence_pattern: None,
            sequence_start_frame: 0,
            sequence_end_frame: 0,
            source_color_space: ColorSpace::Srgb,
            lut_path: None,
            quick_hash: None,
            bin_path: "/".into(),
            tags: Vec::new(),
        }
    }
}

/// Extended per-clip settings (optical flow retime, speed ramps, audio automation, stabilize).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimelineClipExt {
    pub retime_mode: RetimeMode,
    pub speed_ramp: Vec<SpeedRampPoint>,
    pub pitch_semitones: f32,
    pub preserve_pitch: bool,
    pub time_remap: Option<PropertyTrack<f64>>,
    pub audio_gain_automation_db: Option<PropertyTrack<f64>>,
    pub audio_pan_automation: Option<PropertyTrack<f64>>,
    pub stabilize: Option<StabilizeSettings>,
    pub clip_markers: Vec<Marker>,
    pub multicam_active_angle: usize,
}

impl Default for TimelineClipExt {
    fn default() -> Self {
        Self {
            retime_mode: RetimeMode::FrameSampling,
            speed_ramp: Vec::new(),
            pitch_semitones: 0.0,
            preserve_pitch: true,
            time_remap: None,
            audio_gain_automation_db: None,
            audio_pan_automation: None,
            stabilize: None,
            clip_markers: Vec::new(),
            multicam_active_angle: 0,
        }
    }
}

fn default_one_f32() -> f32 {
    1.0
}

fn default_paint_radius_px() -> f32 {
    12.0
}

fn default_paint_hardness() -> f32 {
    0.8
}

fn default_white_rgba() -> [f32; 4] {
    [1.0, 1.0, 1.0, 1.0]
}

/// Vector Paint brush mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum PaintBrushMode {
    #[default]
    Brush,
    Clone,
    Eraser,
}

/// A single sample along a vector paint stroke.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PaintStrokePoint {
    pub pos: [f32; 2],
    #[serde(default = "default_one_f32")]
    pub pressure: f32,
}

impl Default for PaintStrokePoint {
    fn default() -> Self {
        Self {
            pos: [0.0, 0.0],
            pressure: 1.0,
        }
    }
}

/// Non-destructive vector paint / clone / eraser stroke attached to a layer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PaintStroke {
    pub id: String,
    #[serde(default)]
    pub mode: PaintBrushMode,
    #[serde(default)]
    pub points: Vec<PaintStrokePoint>,
    #[serde(default = "default_paint_radius_px")]
    pub radius_px: f32,
    #[serde(default = "default_paint_hardness")]
    pub hardness: f32,
    #[serde(default = "default_white_rgba")]
    pub color: [f32; 4],
    #[serde(default = "default_one_f32")]
    pub opacity: f32,
    #[serde(default)]
    pub clone_offset: [f32; 2],
    #[serde(default)]
    pub clone_time_offset_sec: f32,
    #[serde(default)]
    pub write_on: bool,
}

impl Default for PaintStroke {
    fn default() -> Self {
        Self {
            id: String::new(),
            mode: PaintBrushMode::Brush,
            points: Vec::new(),
            radius_px: 12.0,
            hardness: 0.8,
            color: [1.0, 1.0, 1.0, 1.0],
            opacity: 1.0,
            clone_offset: [0.0, 0.0],
            clone_time_offset_sec: 0.0,
            write_on: false,
        }
    }
}

/// A triangulated 3D feature point produced by the classical 3D camera solver.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SolvedFeaturePoint {
    pub id: u32,
    pub pos_3d: [f32; 3],
}

/// Solved 3D camera pose for a single frame.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SolvedCameraFrame {
    pub frame_idx: u32,
    pub position: [f32; 3],
    pub rotation_deg: [f32; 3],
    pub fov_deg: f32,
}

/// Classical Structure-from-Motion / 3D camera solve result attached to a composition or layer.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct CameraSolveData {
    #[serde(default)]
    pub frames: Vec<SolvedCameraFrame>,
    #[serde(default)]
    pub points: Vec<SolvedFeaturePoint>,
    #[serde(default)]
    pub avg_reproj_error_px: f32,
    #[serde(default)]
    pub focal_length_mm: f32,
}

/// Per-character or per-word kinetic text range animator parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TextAnimatorSpec {
    pub id: String,
    pub name: String,
    pub enabled: bool,
    pub range_start_pct: f32,
    pub range_end_pct: f32,
    pub offset_pct: f32,
    pub pos_offset: [f32; 2],
    pub scale_pct: f32,
    pub rotation_deg: f32,
    pub opacity_pct: f32,
    pub tracking_px: f32,
    #[serde(default = "default_one_f32")]
    pub range_smoothness: f32,
    #[serde(default)]
    pub wiggly_amt: f32,
    #[serde(default)]
    pub skew_deg: f32,
    #[serde(default)]
    pub animate_mode: u8,
}

impl Default for TextAnimatorSpec {
    fn default() -> Self {
        Self {
            id: String::new(),
            name: "Animator 1".into(),
            enabled: true,
            range_start_pct: 0.0,
            range_end_pct: 100.0,
            offset_pct: 0.0,
            pos_offset: [0.0, 0.0],
            scale_pct: 100.0,
            rotation_deg: 0.0,
            opacity_pct: 100.0,
            tracking_px: 0.0,
            range_smoothness: 1.0,
            wiggly_amt: 0.0,
            skew_deg: 0.0,
            animate_mode: 0,
        }
    }
}

/// Extended per-layer settings (Guide, Adjustment, Collapse Transformations, 3D PBR/OBJ, Animators, Paint, Camera Solve).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerExt {
    pub is_guide: bool,
    pub is_adjustment: bool,
    pub collapse_transformations: bool,
    pub preserve_transparency: bool,
    pub shutter_angle_deg: f32,
    pub shutter_phase_deg: f32,
    pub retime_mode: RetimeMode,
    pub time_remap: Option<PropertyTrack<f64>>,
    pub pbr_ibl_env_path: Option<PathBuf>,
    pub obj_mesh_path: Option<PathBuf>,
    pub text_shadow_blur_px: f32,
    pub text_box_size: Option<[f32; 2]>,
    pub text_animators: Vec<TextAnimatorSpec>,
    #[serde(default)]
    pub paint_strokes: Vec<PaintStroke>,
    #[serde(default)]
    pub camera_solve: Option<CameraSolveData>,
}

impl Default for LayerExt {
    fn default() -> Self {
        Self {
            is_guide: false,
            is_adjustment: false,
            collapse_transformations: false,
            preserve_transparency: false,
            shutter_angle_deg: 180.0,
            shutter_phase_deg: -90.0,
            retime_mode: RetimeMode::FrameSampling,
            time_remap: None,
            pbr_ibl_env_path: None,
            obj_mesh_path: None,
            text_shadow_blur_px: 4.0,
            text_box_size: None,
            text_animators: Vec::new(),
            paint_strokes: Vec::new(),
            camera_solve: None,
        }
    }
}

/// Extended per-track settings (Fairlight bus routing, sends, track automation, label color).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrackExt {
    pub bus_id: String,
    pub sends: BTreeMap<String, f32>,
    pub automation_gain_db: Option<PropertyTrack<f64>>,
    pub automation_pan: Option<PropertyTrack<f64>>,
    pub track_color: [u8; 3],
    pub is_submix: bool,
}

impl Default for TrackExt {
    fn default() -> Self {
        Self {
            bus_id: "bus_master".into(),
            sends: BTreeMap::new(),
            automation_gain_db: None,
            automation_pan: None,
            track_color: [66, 135, 245],
            is_submix: false,
        }
    }
}

