//! Unified Command Pattern, Action Registry (for Command Palette), and Project Mutation Engine.

use prism_color::{BlendMode, ColorSpace};
use prism_effects::{EffectCatalog, ParamMap, ParamValue};
use prism_math::keyframe::InterpType;
use prism_math::{Keyframe, Vec2, Vec3};
use prism_project::v2::{
    CameraSolveData, ColorNodeGraph, ColorPipelineSettings, LayerExt, MediaAssetExt, PaintStroke,
    PlanarTrackData, RotoLayerData, RotoStroke, TimelineClipExt, TrackExt,
};
use prism_project::{
    AnimatedTransform, AudioBus, AudioDspEffect, ClipSource, ColorGrade, Composition,
    EffectInstance, EssentialControl, Layer, LayerKind, LayerStyles, Marker, MaskPath, MediaAsset,
    MediaBin, NodeGraph, Project, PuppetPin, RenderJob, Sequence, TimelineClip, Track, TrackKind,
    TrackMatteMode, TrackPoint, TransitionAttachment, VfxEdge, VfxNode, VfxNodeKind,
};
use prism_time::{FrameRate, Tick, TimeRange};
use std::collections::BTreeSet;

#[derive(Debug, Clone)]
pub enum EffectTarget {
    CompLayer { comp_id: String, layer_id: String },
    SequenceClip { sequence_id: String, track_id: String, clip_id: String },
}

#[derive(Debug, Clone)]
pub enum Command {
    SetPlayhead(Tick),
    AddMediaAsset { asset: MediaAsset },
    RelinkMediaAsset { asset_id: String, new_path: std::path::PathBuf },
    AddTimelineClip { sequence_id: String, track_id: String, clip: TimelineClip },
    TrimMoveClip {
        sequence_id: String,
        track_id: String,
        clip_id: String,
        timeline_start: Tick,
        timeline_duration: Tick,
        source_in: Tick,
    },
    SplitClipAt { sequence_id: String, track_id: String, clip_id: String, split_tick: Tick },
    RippleDeleteClip { sequence_id: String, track_id: String, clip_id: String },
    SetClipModifiers {
        sequence_id: String,
        track_id: String,
        clip_id: String,
        speed: f64,
        reverse: bool,
        freeze_frame_tick: Option<Tick>,
        opacity: f32,
        blend_mode: BlendMode,
    },
    AddClipTransition { sequence_id: String, track_id: String, transition: TransitionAttachment },
    RemoveClipTransition { sequence_id: String, track_id: String, transition_id: String },
    SetTrackEnabled { sequence_id: String, track_id: String, enabled: bool },
    AddLayer { comp_id: String, layer: Layer },
    RemoveLayer { comp_id: String, layer_id: String },
    SetLayerFlags {
        comp_id: String,
        layer_id: String,
        enabled: bool,
        solo: bool,
        is_3d: bool,
        locked: bool,
        parent_id: Option<String>,
        track_matte: TrackMatteMode,
    },
    UpdateLayerTransform {
        comp_id: String,
        layer_id: String,
        position: Vec3,
        scale: Vec3,
        rotation_deg: Vec3,
        opacity: f64,
    },
    AddLayerKeyframe {
        comp_id: String,
        layer_id: String,
        property: String,
        time: Tick,
        val_vec: Option<Vec3>,
        val_scalar: Option<f64>,
        easing: InterpType,
    },
    AddEffect { target: EffectTarget, effect: EffectInstance },
    RemoveEffect { target: EffectTarget, effect_instance_id: String },
    UpdateEffectParam {
        target: EffectTarget,
        effect_instance_id: String,
        param_id: String,
        value: ParamValue,
    },
    ApplyEffectPreset { target: EffectTarget, preset_id: String },
    AddMaskPath { comp_id: String, layer_id: String, mask: MaskPath },
    UpdateColorGrade { target: EffectTarget, grade: ColorGrade },
    SetTrackAudio {
        sequence_id: String,
        track_id: String,
        volume_db: f32,
        pan: f32,
        muted: bool,
        solo: bool,
    },
    AddVfxNode { graph_id: String, node: VfxNode },
    RemoveVfxNode { graph_id: String, node_id: String },
    ConnectVfxEdge { graph_id: String, edge: VfxEdge },
    ToggleVfxNodeBypass { graph_id: String, node_id: String },
    RecordTrackerSamples { comp_id: String, layer_id: String, tracker: TrackPoint },
    EnqueueRenderJob(RenderJob),
    RemoveRenderJob(String),

    // V2 Workstation Commands (Project, NLE 3-Point Editing, Roto, Planar, Color Nodes, Fairlight, Motion v2)
    RenameProject(String),
    CreateSequence { name: String, width: u32, height: u32, fps: FrameRate },
    CreateComposition { name: String, width: u32, height: u32, fps: FrameRate },
    CreateNodeGraph { name: String, width: u32, height: u32 },
    CreateMediaBin { name: String },
    UpdateMediaExt { asset_id: String, ext: MediaAssetExt },
    RemoveMediaAsset { asset_id: String },

    AddTrack { sequence_id: String, kind: TrackKind, name: String },
    SetTrackLocked { sequence_id: String, track_id: String, locked: bool },
    InsertClipAt { sequence_id: String, track_id: String, clip: TimelineClip },
    OverwriteClipAt { sequence_id: String, track_id: String, clip: TimelineClip },
    RollEdit { sequence_id: String, track_id: String, left_clip_id: String, right_clip_id: String, delta_tick: Tick },
    SlideClip { sequence_id: String, track_id: String, clip_id: String, delta_tick: Tick },
    LinkUnlinkClips { sequence_id: String, clip_a_id: String, clip_b_id: Option<String> },
    SetClipExt { clip_id: String, ext: TimelineClipExt },
    SetClipMulticamAngle { sequence_id: String, track_id: String, clip_id: String, angle: usize },

    SetLayerExt { comp_id: String, layer_id: String, ext: LayerExt },
    UpdateLayerSpec { comp_id: String, layer_id: String, kind: LayerKind },
    UpdateLayerStyles { comp_id: String, layer_id: String, styles: LayerStyles },
    UpdateClipStyles { sequence_id: String, track_id: String, clip_id: String, styles: LayerStyles },
    SetRotoLayerData { target_id: String, data: RotoLayerData },
    AddRotoStroke { target_id: String, stroke: RotoStroke },
    UndoLastRotoStroke { target_id: String },
    RecordPlanarTrack { target_id: String, track: PlanarTrackData },
    SetTransformExpression { comp_id: String, layer_id: String, property: String, expression: String },
    SetEffectExpression { target: EffectTarget, effect_instance_id: String, param_id: String, expression: String },
    SetEffectKeyframe { target: EffectTarget, effect_instance_id: String, param_id: String, time: Tick, scalar: f64, easing: InterpType },
    UpdatePuppetPin { comp_id: String, layer_id: String, pin: PuppetPin },

    UpdateColorNodeGraph { target_id: String, graph: ColorNodeGraph },
    UpdateColorPipeline(ColorPipelineSettings),
    UpdateTrackAudioFx { sequence_id: String, track_id: String, fx: Vec<AudioDspEffect> },
    SetAudioBus { sequence_id: String, bus: AudioBus },
    SetTrackExt { track_id: String, ext: TrackExt },
    MoveVfxNode { graph_id: String, node_id: String, pos: [f32; 2] },
    UpdateVfxNodeKind { graph_id: String, node_id: String, kind: VfxNodeKind },

    // Phase 2 AE / EffectCraft / CapCut / Resolve Workstation Commands
    SetWorkArea {
        comp_id: Option<String>,
        sequence_id: Option<String>,
        work_in: Option<Tick>,
        work_out: Option<Tick>,
    },
    TrimCompToWorkArea { comp_id: String },
    PrecomposeLayers {
        comp_id: String,
        layer_ids: Vec<String>,
        new_comp_name: String,
    },
    AlignLayers {
        comp_id: String,
        layer_ids: Vec<String>,
        mode: u8,
    },
    DistributeLayers {
        comp_id: String,
        layer_ids: Vec<String>,
        axis: u8,
    },
    AddPaintStroke {
        comp_id: String,
        layer_id: String,
        stroke: PaintStroke,
    },
    ClearPaintStrokes { comp_id: String, layer_id: String },
    SetCameraSolve {
        comp_id: String,
        layer_id: Option<String>,
        solve: CameraSolveData,
    },
    FreezeFrameClip {
        sequence_id: String,
        track_id: String,
        clip_id: String,
        at_tick: Tick,
    },
    TimeStretchClip {
        sequence_id: String,
        track_id: String,
        clip_id: String,
        stretch_pct: f64,
    },
    SlipClip {
        sequence_id: String,
        track_id: String,
        clip_id: String,
        delta_tick: Tick,
    },
    ExtractWorkArea { sequence_id: String },
    LiftWorkArea { sequence_id: String },
    ConsolidateUnusedMedia,
    ReduceProject {
        keep_seq_ids: Vec<String>,
        keep_comp_ids: Vec<String>,
    },
    UpsertEssentialControl {
        comp_id: String,
        control: EssentialControl,
    },
    UpdateEssentialValue {
        comp_id: String,
        control_id: String,
        value: f32,
    },
    ApplyTrackAutoLoudnorm {
        sequence_id: String,
        track_id: String,
        target_lufs: f32,
    },
    ApplyTrackAutoDuck {
        sequence_id: String,
        track_id: String,
        threshold_db: f32,
        reduction_db: f32,
    },
    AddMarker {
        sequence_id: String,
        clip_id: Option<String>,
        marker: Marker,
    },
    RemoveMarker {
        sequence_id: String,
        clip_id: Option<String>,
        marker_id: String,
    },
}

impl Command {
    pub fn label(&self) -> &'static str {
        match self {
            Self::SetPlayhead(_) => "Scrub Playhead",
            Self::AddMediaAsset { .. } => "Import Media Asset",
            Self::RelinkMediaAsset { .. } => "Relink Offline Media",
            Self::AddTimelineClip { .. } => "Add Clip to Timeline",
            Self::TrimMoveClip { .. } => "Trim / Move Clip",
            Self::SplitClipAt { .. } => "Split Clip (Razor)",
            Self::RippleDeleteClip { .. } => "Ripple Delete Clip",
            Self::SetClipModifiers { .. } => "Update Clip Speed / Blend / Opacity",
            Self::AddClipTransition { .. } => "Add Clip Transition",
            Self::RemoveClipTransition { .. } => "Remove Clip Transition",
            Self::SetTrackEnabled { .. } => "Toggle Track Visibility",
            Self::AddLayer { .. } => "Add Composition Layer",
            Self::RemoveLayer { .. } => "Delete Composition Layer",
            Self::SetLayerFlags { .. } => "Update Layer Properties",
            Self::UpdateLayerTransform { .. } => "Transform Layer",
            Self::AddLayerKeyframe { .. } => "Set Keyframe",
            Self::AddEffect { .. } => "Add Effect",
            Self::RemoveEffect { .. } => "Remove Effect",
            Self::UpdateEffectParam { .. } => "Adjust Effect Parameter",
            Self::ApplyEffectPreset { .. } => "Apply Creative Preset",
            Self::AddMaskPath { .. } => "Add Mask Path",
            Self::UpdateColorGrade { .. } => "Update Color Grade",
            Self::SetTrackAudio { .. } => "Adjust Track Mixer",
            Self::AddVfxNode { .. } => "Add VFX Node",
            Self::RemoveVfxNode { .. } => "Remove VFX Node",
            Self::ConnectVfxEdge { .. } => "Connect VFX Node Edge",
            Self::ToggleVfxNodeBypass { .. } => "Toggle Node Bypass",
            Self::RecordTrackerSamples { .. } => "Run Motion Tracker",
            Self::EnqueueRenderJob(_) => "Enqueue Render Job",
            Self::RemoveRenderJob(_) => "Remove Render Job",
            Self::RenameProject(_) => "Rename Project",
            Self::CreateSequence { .. } => "New Sequence",
            Self::CreateComposition { .. } => "New Composition",
            Self::CreateNodeGraph { .. } => "New VFX Node Graph",
            Self::CreateMediaBin { .. } => "New Media Bin",
            Self::UpdateMediaExt { .. } => "Update Media Properties",
            Self::RemoveMediaAsset { .. } => "Remove Media Asset",
            Self::AddTrack { .. } => "Add Timeline Track",
            Self::SetTrackLocked { .. } => "Toggle Track Lock",
            Self::InsertClipAt { .. } => "Insert Edit Clip",
            Self::OverwriteClipAt { .. } => "Overwrite Edit Clip",
            Self::RollEdit { .. } => "Roll Edit Point",
            Self::SlideClip { .. } => "Slide Edit Clip",
            Self::LinkUnlinkClips { .. } => "Link / Unlink Clips",
            Self::SetClipExt { .. } => "Update Clip Retime / Stabilize",
            Self::SetClipMulticamAngle { .. } => "Switch Multicam Angle",
            Self::SetLayerExt { .. } => "Update Layer Options / Animators",
            Self::UpdateLayerSpec { .. } => "Update Layer Content",
            Self::UpdateLayerStyles { .. } => "Update Layer Styles",
            Self::UpdateClipStyles { .. } => "Update Clip Layer Styles",
            Self::SetRotoLayerData { .. } => "Update Roto Brush Settings",
            Self::AddRotoStroke { .. } => "Paint Roto Brush Stroke",
            Self::UndoLastRotoStroke { .. } => "Undo Roto Stroke",
            Self::RecordPlanarTrack { .. } => "Track Planar Quad",
            Self::SetTransformExpression { .. } => "Edit Transform Expression",
            Self::SetEffectExpression { .. } => "Edit Effect Expression",
            Self::SetEffectKeyframe { .. } => "Set Effect Keyframe",
            Self::UpdatePuppetPin { .. } => "Move Puppet Pin",
            Self::UpdateColorNodeGraph { .. } => "Update Color Node Graph",
            Self::UpdateColorPipeline(_) => "Update Color Management Pipeline",
            Self::UpdateTrackAudioFx { .. } => "Update Track Audio DSP",
            Self::SetAudioBus { .. } => "Update Fairlight Audio Bus",
            Self::SetTrackExt { .. } => "Update Track Sends / Automation",
            Self::MoveVfxNode { .. } => "Move VFX Node",
            Self::UpdateVfxNodeKind { .. } => "Update VFX Node Parameters",
            Self::SetWorkArea { .. } => "Set Work Area In / Out",
            Self::TrimCompToWorkArea { .. } => "Trim Comp to Work Area",
            Self::PrecomposeLayers { .. } => "Pre-compose Layers",
            Self::AlignLayers { .. } => "Align Layers",
            Self::DistributeLayers { .. } => "Distribute Layers",
            Self::AddPaintStroke { .. } => "Paint Vector Brush Stroke",
            Self::ClearPaintStrokes { .. } => "Clear Vector Paint Strokes",
            Self::SetCameraSolve { .. } => "Apply 3D Camera Solve",
            Self::FreezeFrameClip { .. } => "Freeze Frame Clip",
            Self::TimeStretchClip { .. } => "Time Stretch Clip",
            Self::SlipClip { .. } => "Slip Clip Content",
            Self::ExtractWorkArea { .. } => "Extract Work Area",
            Self::LiftWorkArea { .. } => "Lift Work Area",
            Self::ConsolidateUnusedMedia => "Consolidate Unused Media",
            Self::ReduceProject { .. } => "Reduce Project",
            Self::UpsertEssentialControl { .. } => "Add / Update Essential Control",
            Self::UpdateEssentialValue { .. } => "Adjust Essential Control",
            Self::ApplyTrackAutoLoudnorm { .. } => "Apply Track Auto-Loudness",
            Self::ApplyTrackAutoDuck { .. } => "Apply Track Auto-Ducking",
            Self::AddMarker { .. } => "Add Marker",
            Self::RemoveMarker { .. } => "Remove Marker",
        }
    }

    pub fn is_undoable(&self) -> bool {
        !matches!(self, Self::SetPlayhead(_))
    }
}

/// Applies `cmd` to `proj` cleanly, mutating in place.
pub fn apply_command_to_project(proj: &mut Project, cmd: Command, catalog: &EffectCatalog) -> Result<(), String> {
    match cmd {
        Command::SetPlayhead(t) => {
            proj.playhead = Tick(t.0.max(0));
        }
        Command::AddMediaAsset { asset } => {
            if let Some(bin) = proj.bins.first_mut() {
                if !bin.asset_ids.contains(&asset.id) {
                    bin.asset_ids.push(asset.id.clone());
                }
            }
            proj.assets.push(asset);
        }
        Command::RelinkMediaAsset { asset_id, new_path } => {
            let asset = proj.assets.iter_mut().find(|a| a.id == asset_id).ok_or("asset not found")?;
            asset.path = new_path;
            proj.refresh_media_status(None);
        }
        Command::AddTimelineClip { sequence_id, track_id, mut clip } => {
            let nid = proj.next_id;
            proj.next_id = proj.next_id.saturating_add(1);
            let seq = proj.find_sequence_mut(&sequence_id).ok_or("sequence not found")?;
            let trk = seq.tracks.iter_mut().find(|t| t.id == track_id).ok_or("track not found")?;
            if trk.locked {
                return Err("track is locked".into());
            }
            if trk.clips.iter().any(|c| c.id == clip.id) {
                clip.id = format!("{}_{}", clip.id, nid);
            }
            let end = Tick(clip.timeline_start.0 + clip.timeline_duration.0);
            if end > seq.duration {
                seq.duration = end;
            }
            trk.clips.push(clip);
        }
        Command::TrimMoveClip {
            sequence_id,
            track_id,
            clip_id,
            timeline_start,
            timeline_duration,
            source_in,
        } => {
            let seq = proj.find_sequence_mut(&sequence_id).ok_or("sequence not found")?;
            let trk = seq.tracks.iter_mut().find(|t| t.id == track_id).ok_or("track not found")?;
            if trk.locked {
                return Err("track is locked".into());
            }
            let clip = trk.clips.iter_mut().find(|c| c.id == clip_id).ok_or("clip not found")?;
            if clip.locked {
                return Err("clip is locked".into());
            }
            clip.timeline_start = Tick(timeline_start.0.max(0));
            clip.timeline_duration = Tick(timeline_duration.0.max(1000));
            clip.source_in = Tick(source_in.0.max(0));
            let end = Tick(clip.timeline_start.0 + clip.timeline_duration.0);
            if end > seq.duration {
                seq.duration = end;
            }
        }
        Command::SplitClipAt { sequence_id, track_id, clip_id, split_tick } => {
            let new_id = proj.alloc_id("clp");
            let seq = proj.find_sequence_mut(&sequence_id).ok_or("sequence not found")?;
            let trk = seq.tracks.iter_mut().find(|t| t.id == track_id).ok_or("track not found")?;
            if trk.locked {
                return Err("track is locked".into());
            }
            let idx = trk.clips.iter().position(|c| c.id == clip_id).ok_or("clip not found")?;
            let orig = &mut trk.clips[idx];
            if orig.locked {
                return Err("clip is locked".into());
            }
            if split_tick <= orig.timeline_start
                || split_tick.0 >= orig.timeline_start.0 + orig.timeline_duration.0
            {
                return Err("split point outside clip bounds".into());
            }
            let left_dur = split_tick.0 - orig.timeline_start.0;
            let right_dur = orig.timeline_duration.0 - left_dur;
            let mut right = orig.clone();
            right.id = new_id;
            right.name = format!("{} (Part 2)", right.name);
            right.timeline_start = split_tick;
            right.timeline_duration = Tick(right_dur);
            right.source_in = Tick(orig.source_in.0 + ((left_dur as f64) * orig.speed.abs()) as i64);
            orig.timeline_duration = Tick(left_dur);
            trk.clips.insert(idx + 1, right);
        }
        Command::RippleDeleteClip { sequence_id, track_id, clip_id } => {
            let seq = proj.find_sequence_mut(&sequence_id).ok_or("sequence not found")?;
            let trk = seq.tracks.iter_mut().find(|t| t.id == track_id).ok_or("track not found")?;
            if trk.locked {
                return Err("track is locked".into());
            }
            if let Some(pos) = trk.clips.iter().position(|c| c.id == clip_id) {
                if trk.clips[pos].locked {
                    return Err("clip is locked".into());
                }
                let removed = trk.clips.remove(pos);
                let delta = removed.timeline_duration.0;
                for c in &mut trk.clips {
                    if c.timeline_start > removed.timeline_start {
                        c.timeline_start = Tick((c.timeline_start.0 - delta).max(0));
                    }
                }
            }
        }
        Command::SetClipModifiers {
            sequence_id,
            track_id,
            clip_id,
            speed,
            reverse,
            freeze_frame_tick,
            opacity,
            blend_mode,
        } => {
            let seq = proj.find_sequence_mut(&sequence_id).ok_or("sequence not found")?;
            let trk = seq.tracks.iter_mut().find(|t| t.id == track_id).ok_or("track not found")?;
            if trk.locked {
                return Err("track is locked".into());
            }
            let clip = trk.clips.iter_mut().find(|c| c.id == clip_id).ok_or("clip not found")?;
            clip.speed = speed.clamp(0.05, 16.0);
            clip.reverse = reverse;
            clip.freeze_frame_tick = freeze_frame_tick;
            clip.opacity = opacity.clamp(0.0, 1.0);
            clip.blend_mode = blend_mode;
        }
        Command::AddClipTransition { sequence_id, track_id, transition } => {
            let seq = proj.find_sequence_mut(&sequence_id).ok_or("sequence not found")?;
            let trk = seq.tracks.iter_mut().find(|t| t.id == track_id).ok_or("track not found")?;
            if trk.locked {
                return Err("track is locked".into());
            }
            trk.transitions.retain(|t| t.id != transition.id);
            trk.transitions.push(transition);
        }
        Command::RemoveClipTransition { sequence_id, track_id, transition_id } => {
            let seq = proj.find_sequence_mut(&sequence_id).ok_or("sequence not found")?;
            let trk = seq.tracks.iter_mut().find(|t| t.id == track_id).ok_or("track not found")?;
            if trk.locked {
                return Err("track is locked".into());
            }
            trk.transitions.retain(|t| t.id != transition_id);
        }
        Command::SetTrackEnabled { sequence_id, track_id, enabled } => {
            let seq = proj.find_sequence_mut(&sequence_id).ok_or("sequence not found")?;
            let trk = seq.tracks.iter_mut().find(|t| t.id == track_id).ok_or("track not found")?;
            trk.enabled = enabled;
        }
        Command::AddLayer { comp_id, mut layer } => {
            let nid = proj.next_id;
            proj.next_id = proj.next_id.saturating_add(1);
            let comp = proj.find_comp_mut(&comp_id).ok_or("comp not found")?;
            if comp.layers.iter().any(|l| l.id == layer.id) {
                layer.id = format!("{}_{}", layer.id, nid);
            }
            comp.layers.insert(0, layer);
        }
        Command::RemoveLayer { comp_id, layer_id } => {
            let comp = proj.find_comp_mut(&comp_id).ok_or("comp not found")?;
            if comp.layers.iter().any(|l| l.id == layer_id && l.locked) {
                return Err("layer is locked".into());
            }
            comp.layers.retain(|l| l.id != layer_id);
        }
        Command::SetLayerFlags {
            comp_id,
            layer_id,
            enabled,
            solo,
            is_3d,
            locked,
            parent_id,
            track_matte,
        } => {
            let comp = proj.find_comp_mut(&comp_id).ok_or("comp not found")?;
            let layer = comp.layers.iter_mut().find(|l| l.id == layer_id).ok_or("layer not found")?;
            layer.enabled = enabled;
            layer.solo = solo;
            layer.is_3d = is_3d;
            layer.locked = locked;
            layer.parent_id = parent_id.filter(|pid| pid != &layer.id);
            layer.track_matte = track_matte;
        }
        Command::UpdateLayerTransform { comp_id, layer_id, position, scale, rotation_deg, opacity } => {
            let comp = proj.find_comp_mut(&comp_id).ok_or("comp not found")?;
            let layer = comp.layers.iter_mut().find(|l| l.id == layer_id).ok_or("layer not found")?;
            if layer.locked {
                return Err("layer is locked".into());
            }
            layer.transform.position = prism_math::PropertyTrack::constant(position);
            layer.transform.scale = prism_math::PropertyTrack::constant(scale);
            layer.transform.rotation_deg = prism_math::PropertyTrack::constant(rotation_deg);
            layer.transform.opacity = prism_math::PropertyTrack::constant(opacity);
        }
        Command::AddLayerKeyframe { comp_id, layer_id, property, time, val_vec, val_scalar, easing } => {
            let comp = proj.find_comp_mut(&comp_id).ok_or("comp not found")?;
            let layer = comp.layers.iter_mut().find(|l| l.id == layer_id).ok_or("layer not found")?;
            if layer.locked {
                return Err("layer is locked".into());
            }
            match property.as_str() {
                "position" => {
                    let v = val_vec.unwrap_or_else(|| layer.transform.position.evaluate(time));
                    layer.transform.position.insert_keyframe(Keyframe::new(time, v, easing));
                }
                "scale" => {
                    let v = val_vec.unwrap_or_else(|| layer.transform.scale.evaluate(time));
                    layer.transform.scale.insert_keyframe(Keyframe::new(time, v, easing));
                }
                "rotation" | "rotation_z" => {
                    let v = val_vec.unwrap_or_else(|| layer.transform.rotation_deg.evaluate(time));
                    layer.transform.rotation_deg.insert_keyframe(Keyframe::new(time, v, easing));
                }
                "opacity" => {
                    let s = val_scalar.unwrap_or_else(|| layer.transform.opacity.evaluate(time));
                    layer.transform.opacity.insert_keyframe(Keyframe::new(time, s, easing));
                }
                _ => {}
            }
        }
        Command::AddEffect { target, mut effect } => {
            let nid = proj.next_id;
            proj.next_id = proj.next_id.saturating_add(1);
            mutate_target_fx(proj, &target, |fx, _| {
                if fx.iter().any(|e| e.id == effect.id) {
                    effect.id = format!("{}_{}", effect.id, nid);
                }
                fx.push(effect);
            })?;
        }
        Command::RemoveEffect { target, effect_instance_id } => {
            mutate_target_fx(proj, &target, |fx, _| fx.retain(|e| e.id != effect_instance_id))?;
        }
        Command::UpdateEffectParam { target, effect_instance_id, param_id, value } => {
            mutate_target_fx(proj, &target, |fx, _| {
                if let Some(inst) = fx.iter_mut().find(|e| e.id == effect_instance_id) {
                    inst.params.insert(param_id, value);
                }
            })?;
        }
        Command::ApplyEffectPreset { target, preset_id } => {
            let new_fx_id = proj.alloc_id("fx");
            let preset = catalog
                .presets
                .iter()
                .find(|p| p.id == preset_id)
                .ok_or("preset not found")?
                .clone();
            let desc = catalog.find(&preset.effect_id).ok_or("preset effect missing")?;
            let mut params: ParamMap = desc.default_params();
            for (k, v) in preset.overrides {
                params.insert(k, v);
            }
            let inst = EffectInstance {
                id: new_fx_id,
                effect_id: preset.effect_id,
                display_name: preset.name,
                enabled: true,
                preset_id: Some(preset.id),
                params,
                animated_scalars: Default::default(),
                animated_vec2: Default::default(),
                expressions: Default::default(),
            };
            mutate_target_fx(proj, &target, |fx, _| fx.push(inst))?;
        }
        Command::AddMaskPath { comp_id, layer_id, mask } => {
            let comp = proj.find_comp_mut(&comp_id).ok_or("comp not found")?;
            let layer = comp.layers.iter_mut().find(|l| l.id == layer_id).ok_or("layer not found")?;
            layer.masks.push(mask);
        }
        Command::UpdateColorGrade { target, grade } => {
            mutate_target_fx(proj, &target, |_, target_grade| *target_grade = grade)?;
        }
        Command::SetTrackAudio { sequence_id, track_id, volume_db, pan, muted, solo } => {
            let seq = proj.find_sequence_mut(&sequence_id).ok_or("sequence not found")?;
            let trk = seq.tracks.iter_mut().find(|t| t.id == track_id).ok_or("track not found")?;
            trk.volume_db = volume_db.clamp(-60.0, 12.0);
            trk.pan = pan.clamp(-1.0, 1.0);
            trk.muted = muted;
            trk.solo = solo;
        }
        Command::AddVfxNode { graph_id, mut node } => {
            let g = proj.node_graphs.iter_mut().find(|g| g.id == graph_id).ok_or("graph not found")?;
            if g.nodes.iter().any(|n| n.id == node.id) {
                node.id = format!("{}_{}", node.id, proj.next_id);
            }
            proj.next_id = proj.next_id.saturating_add(1);
            g.nodes.push(node);
        }
        Command::RemoveVfxNode { graph_id, node_id } => {
            let g = proj.node_graphs.iter_mut().find(|g| g.id == graph_id).ok_or("graph not found")?;
            g.nodes.retain(|n| n.id != node_id);
            g.edges.retain(|e| e.from_node != node_id && e.to_node != node_id);
        }
        Command::ConnectVfxEdge { graph_id, edge } => {
            let g = proj.node_graphs.iter_mut().find(|g| g.id == graph_id).ok_or("graph not found")?;
            g.edges.retain(|e| !(e.to_node == edge.to_node && e.to_port == edge.to_port));
            g.edges.push(edge);
            if g.topological_order().is_err() {
                g.edges.pop();
                return Err("connection would create cycle in DAG".into());
            }
        }
        Command::ToggleVfxNodeBypass { graph_id, node_id } => {
            let g = proj.node_graphs.iter_mut().find(|g| g.id == graph_id).ok_or("graph not found")?;
            if let Some(n) = g.nodes.iter_mut().find(|n| n.id == node_id) {
                n.bypass = !n.bypass;
            }
        }
        Command::RecordTrackerSamples { comp_id, layer_id, tracker } => {
            let comp = proj.find_comp_mut(&comp_id).ok_or("comp not found")?;
            let layer = comp.layers.iter_mut().find(|l| l.id == layer_id).ok_or("layer not found")?;
            layer.trackers.retain(|t| t.id != tracker.id);
            layer.trackers.push(tracker);
        }
        Command::EnqueueRenderJob(job) => {
            proj.render_queue.push(job);
        }
        Command::RemoveRenderJob(id) => {
            proj.render_queue.retain(|j| j.id != id);
        }
        Command::RenameProject(name) => {
            proj.name = name;
        }
        Command::CreateSequence { name, width, height, fps } => {
            let id = proj.alloc_id("seq");
            let v1 = Track {
                id: proj.alloc_id("trk"),
                name: "V1 Video".into(),
                kind: TrackKind::Video,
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
            };
            let a1 = Track {
                id: proj.alloc_id("trk"),
                name: "A1 Audio".into(),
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
            };
            proj.sequences.push(Sequence {
                id: id.clone(),
                name,
                width: width.max(64),
                height: height.max(64),
                fps,
                duration: Tick::from_seconds(30.0),
                tracks: vec![v1, a1],
                buses: vec![AudioBus {
                    id: "bus_master".into(),
                    name: "Master Out".into(),
                    volume_db: 0.0,
                    pan: 0.0,
                    muted: false,
                    solo: false,
                    audio_fx: Vec::new(),
                }],
                markers: Vec::new(),
                work_in: None,
                work_out: None,
            });
            proj.active_sequence_id = Some(id);
        }
        Command::CreateComposition { name, width, height, fps } => {
            let id = proj.alloc_id("comp");
            let dur = Tick::from_seconds(10.0);
            proj.compositions.push(Composition {
                id: id.clone(),
                name,
                width: width.max(64),
                height: height.max(64),
                fps,
                duration: dur,
                background: [0.04, 0.05, 0.08, 1.0],
                color_space: ColorSpace::LinearSrgb,
                motion_blur_shutter_deg: 180.0,
                motion_blur_samples: 8,
                layers: Vec::new(),
                work_area: TimeRange::new(Tick::ZERO, dur),
                camera_solve: None,
                essential_controls: Vec::new(),
                work_in: None,
                work_out: None,
            });
            proj.active_comp_id = Some(id);
        }
        Command::CreateNodeGraph { name, width, height } => {
            let id = proj.alloc_id("ng");
            let mut n_in = VfxNode {
                id: proj.alloc_id("node"),
                name: "Background".into(),
                pos: [60.0, 120.0],
                bypass: false,
                kind: VfxNodeKind::Background { color: [0.05, 0.08, 0.14, 1.0] },
            };
            let n_out = VfxNode {
                id: proj.alloc_id("node"),
                name: "MediaOut".into(),
                pos: [380.0, 120.0],
                bypass: false,
                kind: VfxNodeKind::MediaOut,
            };
            let edge = VfxEdge {
                from_node: n_in.id.clone(),
                from_port: "out".into(),
                to_node: n_out.id.clone(),
                to_port: "input".into(),
            };
            n_in.pos = [60.0, 120.0];
            proj.node_graphs.push(NodeGraph {
                id: id.clone(),
                name,
                width: width.max(64),
                height: height.max(64),
                nodes: vec![n_in, n_out],
                edges: vec![edge],
            });
            proj.active_graph_id = Some(id);
        }
        Command::CreateMediaBin { name } => {
            let id = proj.alloc_id("bin");
            proj.bins.push(MediaBin {
                id,
                name,
                asset_ids: Vec::new(),
                children: Vec::new(),
            });
        }
        Command::UpdateMediaExt { asset_id, ext } => {
            proj.media_ext.insert(asset_id, ext);
        }
        Command::RemoveMediaAsset { asset_id } => {
            proj.assets.retain(|a| a.id != asset_id);
            proj.media_ext.remove(&asset_id);
            for b in &mut proj.bins {
                b.asset_ids.retain(|id| id != &asset_id);
            }
        }
        Command::AddTrack { sequence_id, kind, name } => {
            let id = proj.alloc_id("trk");
            let seq = proj.find_sequence_mut(&sequence_id).ok_or("sequence not found")?;
            let trk = Track {
                id,
                name,
                kind,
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
            };
            if kind == TrackKind::Video {
                seq.tracks.insert(0, trk);
            } else {
                seq.tracks.push(trk);
            }
        }
        Command::SetTrackLocked { sequence_id, track_id, locked } => {
            let seq = proj.find_sequence_mut(&sequence_id).ok_or("sequence not found")?;
            let trk = seq.tracks.iter_mut().find(|t| t.id == track_id).ok_or("track not found")?;
            trk.locked = locked;
        }
        Command::InsertClipAt { sequence_id, track_id, clip } => {
            let seq = proj.find_sequence_mut(&sequence_id).ok_or("sequence not found")?;
            let trk = seq.tracks.iter_mut().find(|t| t.id == track_id).ok_or("track not found")?;
            if trk.locked {
                return Err("track is locked".into());
            }
            let ins_start = clip.timeline_start.0;
            let ins_dur = clip.timeline_duration.0;
            for existing in &mut trk.clips {
                if existing.timeline_start.0 >= ins_start {
                    existing.timeline_start = Tick(existing.timeline_start.0 + ins_dur);
                } else if existing.timeline_start.0 + existing.timeline_duration.0 > ins_start {
                    existing.timeline_duration = Tick((ins_start - existing.timeline_start.0).max(1000));
                }
            }
            let end = Tick(ins_start + ins_dur);
            if end > seq.duration {
                seq.duration = end;
            }
            trk.clips.push(clip);
            trk.clips.sort_by_key(|c| c.timeline_start.0);
        }
        Command::OverwriteClipAt { sequence_id, track_id, clip } => {
            let mut next_split_id = proj.alloc_id("clp");
            let seq = proj.find_sequence_mut(&sequence_id).ok_or("sequence not found")?;
            let trk = seq.tracks.iter_mut().find(|t| t.id == track_id).ok_or("track not found")?;
            if trk.locked {
                return Err("track is locked".into());
            }
            let ow_start = clip.timeline_start.0;
            let ow_end = ow_start + clip.timeline_duration.0;
            let mut updated = Vec::with_capacity(trk.clips.len() + 2);
            for mut c in std::mem::take(&mut trk.clips) {
                let cs = c.timeline_start.0;
                let ce = cs + c.timeline_duration.0;
                if ce <= ow_start || cs >= ow_end {
                    updated.push(c);
                } else if cs < ow_start && ce > ow_end {
                    // Split tail portion after overwrite region
                    let mut tail = c.clone();
                    tail.id = std::mem::replace(&mut next_split_id, format!("{}_ow", c.id));
                    tail.timeline_start = Tick(ow_end);
                    tail.timeline_duration = Tick(ce - ow_end);
                    tail.source_in = Tick(c.source_in.0 + (((ow_end - cs) as f64) * c.speed.abs()) as i64);
                    c.timeline_duration = Tick(ow_start - cs);
                    updated.push(c);
                    updated.push(tail);
                } else if cs < ow_start {
                    c.timeline_duration = Tick(ow_start - cs);
                    updated.push(c);
                } else if ce > ow_end {
                    let cut = ow_end - cs;
                    c.timeline_start = Tick(ow_end);
                    c.timeline_duration = Tick(ce - ow_end);
                    c.source_in = Tick(c.source_in.0 + ((cut as f64) * c.speed.abs()) as i64);
                    updated.push(c);
                }
                // Completely covered clips are dropped cleanly
            }
            updated.push(clip);
            updated.sort_by_key(|c| c.timeline_start.0);
            trk.clips = updated;
            if Tick(ow_end) > seq.duration {
                seq.duration = Tick(ow_end);
            }
        }
        Command::RollEdit { sequence_id, track_id, left_clip_id, right_clip_id, delta_tick } => {
            let seq = proj.find_sequence_mut(&sequence_id).ok_or("sequence not found")?;
            let trk = seq.tracks.iter_mut().find(|t| t.id == track_id).ok_or("track not found")?;
            if trk.locked {
                return Err("track is locked".into());
            }
            let l_idx = trk.clips.iter().position(|c| c.id == left_clip_id).ok_or("left clip missing")?;
            let r_idx = trk.clips.iter().position(|c| c.id == right_clip_id).ok_or("right clip missing")?;
            let d = delta_tick.0;
            let new_l_dur = trk.clips[l_idx].timeline_duration.0 + d;
            let new_r_dur = trk.clips[r_idx].timeline_duration.0 - d;
            if new_l_dur >= 1000 && new_r_dur >= 1000 {
                trk.clips[l_idx].timeline_duration = Tick(new_l_dur);
                trk.clips[r_idx].timeline_start = Tick(trk.clips[r_idx].timeline_start.0 + d);
                trk.clips[r_idx].timeline_duration = Tick(new_r_dur);
                let src_delta = ((d as f64) * trk.clips[r_idx].speed.abs()) as i64;
                trk.clips[r_idx].source_in = Tick((trk.clips[r_idx].source_in.0 + src_delta).max(0));
            }
        }
        Command::SlideClip { sequence_id, track_id, clip_id, delta_tick } => {
            let seq = proj.find_sequence_mut(&sequence_id).ok_or("sequence not found")?;
            let trk = seq.tracks.iter_mut().find(|t| t.id == track_id).ok_or("track not found")?;
            if trk.locked {
                return Err("track is locked".into());
            }
            trk.clips.sort_by_key(|c| c.timeline_start.0);
            let idx = trk.clips.iter().position(|c| c.id == clip_id).ok_or("clip not found")?;
            if trk.clips[idx].locked {
                return Err("clip is locked".into());
            }
            let d = delta_tick.0;
            let new_start = trk.clips[idx].timeline_start.0 + d;
            if new_start < 0 {
                return Err("cannot slide clip before 0".into());
            }
            // Validate left and right adjacent clips if they touch
            let cur_start = trk.clips[idx].timeline_start.0;
            let cur_end = cur_start + trk.clips[idx].timeline_duration.0;
            let left_touch = idx > 0
                && (trk.clips[idx - 1].timeline_start.0 + trk.clips[idx - 1].timeline_duration.0 - cur_start).abs() <= 1000;
            let right_touch = idx + 1 < trk.clips.len()
                && (trk.clips[idx + 1].timeline_start.0 - cur_end).abs() <= 1000;

            if left_touch && trk.clips[idx - 1].timeline_duration.0 + d < 1000 {
                return Err("left neighbor would shrink below minimum duration".into());
            }
            if right_touch && trk.clips[idx + 1].timeline_duration.0 - d < 1000 {
                return Err("right neighbor would shrink below minimum duration".into());
            }
            if left_touch {
                trk.clips[idx - 1].timeline_duration = Tick(trk.clips[idx - 1].timeline_duration.0 + d);
            }
            if right_touch {
                trk.clips[idx + 1].timeline_start = Tick(trk.clips[idx + 1].timeline_start.0 + d);
                trk.clips[idx + 1].timeline_duration = Tick(trk.clips[idx + 1].timeline_duration.0 - d);
                let src_delta = ((d as f64) * trk.clips[idx + 1].speed.abs().max(0.01)) as i64;
                trk.clips[idx + 1].source_in = Tick((trk.clips[idx + 1].source_in.0 + src_delta).max(0));
            }
            trk.clips[idx].timeline_start = Tick(new_start);
            let end_tick = Tick(new_start + trk.clips[idx].timeline_duration.0);
            if end_tick > seq.duration {
                seq.duration = end_tick;
            }
        }
        Command::LinkUnlinkClips { sequence_id, clip_a_id, clip_b_id } => {
            let seq = proj.find_sequence_mut(&sequence_id).ok_or("sequence not found")?;
            for trk in &mut seq.tracks {
                for c in &mut trk.clips {
                    if c.id == clip_a_id {
                        c.linked_clip_id = clip_b_id.clone();
                    } else if clip_b_id.as_deref() == Some(c.id.as_str()) {
                        c.linked_clip_id = Some(clip_a_id.clone());
                    }
                }
            }
        }
        Command::SetClipExt { clip_id, ext } => {
            proj.clip_ext.insert(clip_id, ext);
        }
        Command::SetClipMulticamAngle { sequence_id, track_id, clip_id, angle } => {
            let seq = proj.find_sequence_mut(&sequence_id).ok_or("sequence not found")?;
            let trk = seq.tracks.iter_mut().find(|t| t.id == track_id).ok_or("track not found")?;
            let clip = trk.clips.iter_mut().find(|c| c.id == clip_id).ok_or("clip not found")?;
            if let prism_project::ClipSource::Multicam { ref angles, ref mut active_angle } = clip.source {
                *active_angle = angle.min(angles.len().saturating_sub(1));
            }
            proj.clip_ext.entry(clip_id).or_default().multicam_active_angle = angle;
        }
        Command::SetLayerExt { comp_id, layer_id, ext } => {
            let comp = proj.find_comp(&comp_id).ok_or("comp not found")?;
            if comp.layers.iter().any(|l| l.id == layer_id && l.locked) {
                return Err("layer is locked".into());
            }
            proj.layer_ext.insert(layer_id, ext);
        }
        Command::UpdateLayerSpec { comp_id, layer_id, kind } => {
            let comp = proj.find_comp_mut(&comp_id).ok_or("comp not found")?;
            let lyr = comp.layers.iter_mut().find(|l| l.id == layer_id).ok_or("layer not found")?;
            if lyr.locked {
                return Err("layer is locked".into());
            }
            lyr.kind = kind;
        }
        Command::UpdateLayerStyles { comp_id, layer_id, styles } => {
            let comp = proj.find_comp_mut(&comp_id).ok_or("comp not found")?;
            let lyr = comp.layers.iter_mut().find(|l| l.id == layer_id).ok_or("layer not found")?;
            lyr.styles = styles;
        }
        Command::UpdateClipStyles { sequence_id, track_id, clip_id, styles } => {
            let seq = proj.find_sequence_mut(&sequence_id).ok_or("sequence not found")?;
            let trk = seq.tracks.iter_mut().find(|t| t.id == track_id).ok_or("track not found")?;
            let clip = trk.clips.iter_mut().find(|c| c.id == clip_id).ok_or("clip not found")?;
            clip.styles = styles;
        }
        Command::SetRotoLayerData { target_id, data } => {
            proj.roto_layers.insert(target_id, data);
        }
        Command::AddRotoStroke { target_id, stroke } => {
            let r = proj.roto_layers.entry(target_id).or_default();
            r.enabled = true;
            r.decontaminate_colors = true;
            r.strokes.push(stroke);
        }
        Command::UndoLastRotoStroke { target_id } => {
            if let Some(r) = proj.roto_layers.get_mut(&target_id) {
                r.strokes.pop();
            }
        }
        Command::RecordPlanarTrack { target_id, track } => {
            let list = proj.planar_tracks.entry(target_id).or_default();
            list.retain(|t| t.id != track.id);
            list.push(track);
        }
        Command::SetTransformExpression { comp_id, layer_id, property, expression } => {
            let comp = proj.find_comp_mut(&comp_id).ok_or("comp not found")?;
            let lyr = comp.layers.iter_mut().find(|l| l.id == layer_id).ok_or("layer not found")?;
            if lyr.locked {
                return Err("layer is locked".into());
            }
            if expression.trim().is_empty() {
                lyr.transform.expressions.remove(&property);
            } else {
                lyr.transform.expressions.insert(property, expression);
            }
        }
        Command::SetEffectExpression { target, effect_instance_id, param_id, expression } => {
            mutate_target_fx(proj, &target, |fx, _| {
                if let Some(inst) = fx.iter_mut().find(|e| e.id == effect_instance_id) {
                    if expression.trim().is_empty() {
                        inst.expressions.remove(&param_id);
                    } else {
                        inst.expressions.insert(param_id, expression);
                    }
                }
            })?;
        }
        Command::SetEffectKeyframe { target, effect_instance_id, param_id, time, scalar, easing } => {
            mutate_target_fx(proj, &target, |fx, _| {
                if let Some(inst) = fx.iter_mut().find(|e| e.id == effect_instance_id) {
                    inst.animated_scalars
                        .entry(param_id)
                        .or_insert_with(|| prism_math::PropertyTrack::constant(scalar))
                        .insert_keyframe(Keyframe::new(time, scalar, easing));
                }
            })?;
        }
        Command::UpdatePuppetPin { comp_id, layer_id, pin } => {
            let comp = proj.find_comp_mut(&comp_id).ok_or("comp not found")?;
            let lyr = comp.layers.iter_mut().find(|l| l.id == layer_id).ok_or("layer not found")?;
            if lyr.locked {
                return Err("layer is locked".into());
            }
            if let Some(existing) = lyr.puppet_pins.iter_mut().find(|p| p.id == pin.id) {
                *existing = pin;
            } else {
                lyr.puppet_pins.push(pin);
            }
        }
        Command::UpdateColorNodeGraph { target_id, graph } => {
            proj.color_nodes.insert(target_id, graph);
        }
        Command::UpdateColorPipeline(cfg) => {
            proj.color_pipeline = cfg;
        }
        Command::UpdateTrackAudioFx { sequence_id, track_id, fx } => {
            let seq = proj.find_sequence_mut(&sequence_id).ok_or("sequence not found")?;
            let trk = seq.tracks.iter_mut().find(|t| t.id == track_id).ok_or("track not found")?;
            trk.audio_fx = fx;
        }
        Command::SetAudioBus { sequence_id, bus } => {
            let seq = proj.find_sequence_mut(&sequence_id).ok_or("sequence not found")?;
            seq.buses.retain(|b| b.id != bus.id);
            seq.buses.push(bus);
        }
        Command::SetTrackExt { track_id, ext } => {
            proj.track_ext.insert(track_id, ext);
        }
        Command::MoveVfxNode { graph_id, node_id, pos } => {
            let g = proj.node_graphs.iter_mut().find(|g| g.id == graph_id).ok_or("graph not found")?;
            if let Some(n) = g.nodes.iter_mut().find(|n| n.id == node_id) {
                n.pos = pos;
            }
        }
        Command::UpdateVfxNodeKind { graph_id, node_id, kind } => {
            let g = proj.node_graphs.iter_mut().find(|g| g.id == graph_id).ok_or("graph not found")?;
            if let Some(n) = g.nodes.iter_mut().find(|n| n.id == node_id) {
                n.kind = kind;
            }
        }
        Command::SetWorkArea { comp_id, sequence_id, work_in, work_out } => {
            if comp_id.is_none() && sequence_id.is_none() {
                return Err("comp_id or sequence_id required".into());
            }
            if let Some(cid) = comp_id {
                let comp = proj.find_comp_mut(&cid).ok_or("comp not found")?;
                let (wi, wo) = normalize_work_bounds(work_in, work_out, comp.duration);
                comp.work_in = wi;
                comp.work_out = wo;
                let range_start = wi.unwrap_or(Tick::ZERO);
                let range_end = wo.unwrap_or(comp.duration).max(range_start);
                comp.work_area = TimeRange::new(range_start, range_end);
            }
            if let Some(sid) = sequence_id {
                let seq = proj.find_sequence_mut(&sid).ok_or("sequence not found")?;
                let (wi, wo) = normalize_work_bounds(work_in, work_out, seq.duration);
                seq.work_in = wi;
                seq.work_out = wo;
            }
        }
        Command::TrimCompToWorkArea { comp_id } => {
            let comp = proj.find_comp_mut(&comp_id).ok_or("comp not found")?;
            let raw_in = comp.work_in.unwrap_or(comp.work_area.start).0.clamp(0, comp.duration.0);
            let raw_out = comp.work_out.unwrap_or(comp.work_area.end).0.clamp(raw_in, comp.duration.0);
            if raw_out <= raw_in {
                return Err("work area must have positive duration".into());
            }
            let new_dur = Tick(raw_out - raw_in);
            let delta = -raw_in;
            for lyr in &mut comp.layers {
                lyr.in_tick = Tick((lyr.in_tick.0 - raw_in).clamp(0, new_dur.0));
                lyr.out_tick = Tick((lyr.out_tick.0 - raw_in).clamp(0, new_dur.0));
                lyr.start_offset = Tick(lyr.start_offset.0 + raw_in);
                shift_track_ticks(&mut lyr.transform.position, delta, new_dur.0);
                shift_track_ticks(&mut lyr.transform.anchor_point, delta, new_dur.0);
                shift_track_ticks(&mut lyr.transform.scale, delta, new_dur.0);
                shift_track_ticks(&mut lyr.transform.orientation_deg, delta, new_dur.0);
                shift_track_ticks(&mut lyr.transform.rotation_deg, delta, new_dur.0);
                shift_track_ticks(&mut lyr.transform.skew_deg, delta, new_dur.0);
                shift_track_ticks(&mut lyr.transform.opacity, delta, new_dur.0);
                for fx in &mut lyr.effects {
                    for track in fx.animated_scalars.values_mut() {
                        shift_track_ticks(track, delta, new_dur.0);
                    }
                    for track in fx.animated_vec2.values_mut() {
                        shift_track_ticks(track, delta, new_dur.0);
                    }
                }
            }
            comp.duration = new_dur;
            comp.work_in = Some(Tick::ZERO);
            comp.work_out = Some(new_dur);
            comp.work_area = TimeRange::new(Tick::ZERO, new_dur);
        }
        Command::PrecomposeLayers { comp_id, layer_ids, new_comp_name } => {
            if layer_ids.is_empty() {
                return Err("no layers selected to precompose".into());
            }
            let new_comp_id = proj.alloc_id("comp");
            let precomp_layer_id = proj.alloc_id("lyr");
            let comp = proj.find_comp_mut(&comp_id).ok_or("comp not found")?;
            let id_set: BTreeSet<&str> = layer_ids.iter().map(String::as_str).collect();
            if comp.layers.iter().any(|l| id_set.contains(l.id.as_str()) && l.locked) {
                return Err("cannot precompose locked layer".into());
            }
            if !comp.layers.iter().any(|l| id_set.contains(l.id.as_str())) {
                return Err("no matching layers found".into());
            }
            let mut first_idx = None;
            let mut moved = Vec::new();
            let mut kept = Vec::with_capacity(comp.layers.len());
            for (idx, lyr) in comp.layers.drain(..).enumerate() {
                if id_set.contains(lyr.id.as_str()) {
                    if first_idx.is_none() {
                        first_idx = Some(idx);
                    }
                    moved.push(lyr);
                } else {
                    kept.push(lyr);
                }
            }
            let moved_ids: BTreeSet<String> = moved.iter().map(|l| l.id.clone()).collect();
            for lyr in &mut kept {
                if let Some(pid) = &lyr.parent_id {
                    if moved_ids.contains(pid) {
                        lyr.parent_id = None;
                    }
                }
            }
            let min_in = moved.iter().map(|l| l.in_tick).min().unwrap_or(Tick::ZERO);
            let max_out = moved.iter().map(|l| l.out_tick).max().unwrap_or(comp.duration);
            let precomp_layer = Layer {
                id: precomp_layer_id,
                name: new_comp_name.clone(),
                enabled: true,
                solo: false,
                locked: false,
                is_3d: false,
                parent_id: None,
                blend_mode: BlendMode::Normal,
                track_matte: TrackMatteMode::None,
                in_tick: min_in,
                out_tick: max_out,
                start_offset: Tick::ZERO,
                motion_blur: false,
                kind: LayerKind::Precomp { comp_id: new_comp_id.clone() },
                transform: AnimatedTransform::centered_at(comp.width as f32 * 0.5, comp.height as f32 * 0.5),
                masks: Vec::new(),
                effects: Vec::new(),
                grade: ColorGrade::default(),
                trackers: Vec::new(),
                styles: LayerStyles::default(),
                puppet_pins: Vec::new(),
            };
            let insert_at = first_idx.unwrap_or(0).min(kept.len());
            kept.insert(insert_at, precomp_layer);
            comp.layers = kept;
            let new_comp = Composition {
                id: new_comp_id,
                name: new_comp_name,
                width: comp.width,
                height: comp.height,
                fps: comp.fps,
                duration: comp.duration,
                background: [0.0, 0.0, 0.0, 0.0],
                color_space: comp.color_space,
                motion_blur_shutter_deg: comp.motion_blur_shutter_deg,
                motion_blur_samples: comp.motion_blur_samples,
                layers: moved,
                work_area: TimeRange::new(Tick::ZERO, comp.duration),
                camera_solve: None,
                essential_controls: Vec::new(),
                work_in: None,
                work_out: None,
            };
            proj.compositions.push(new_comp);
        }
        Command::AlignLayers { comp_id, layer_ids, mode } => {
            let playhead = proj.playhead;
            let comp = proj.find_comp_mut(&comp_id).ok_or("comp not found")?;
            let id_set: BTreeSet<&str> = layer_ids.iter().map(String::as_str).collect();
            let indices = collect_unlocked_layer_indices(&comp.layers, &id_set)?;
            if indices.is_empty() {
                return Ok(());
            }
            let comp_w = comp.width as f64;
            let comp_h = comp.height as f64;
            let (ref_min_x, ref_cx, ref_max_x, ref_min_y, ref_cy, ref_max_y) = if indices.len() == 1 {
                (0.0, comp_w * 0.5, comp_w, 0.0, comp_h * 0.5, comp_h)
            } else {
                let mut min_x = f64::INFINITY;
                let mut max_x = f64::NEG_INFINITY;
                let mut min_y = f64::INFINITY;
                let mut max_y = f64::NEG_INFINITY;
                for &idx in &indices {
                    let p = comp.layers[idx].transform.position.evaluate(playhead);
                    min_x = min_x.min(p.x);
                    max_x = max_x.max(p.x);
                    min_y = min_y.min(p.y);
                    max_y = max_y.max(p.y);
                }
                (min_x, (min_x + max_x) * 0.5, max_x, min_y, (min_y + max_y) * 0.5, max_y)
            };
            for idx in indices {
                let lyr = &mut comp.layers[idx];
                let mut pos = lyr.transform.position.evaluate(playhead);
                match mode {
                    0 => pos.x = ref_min_x,
                    1 => pos.x = ref_cx,
                    2 => pos.x = ref_max_x,
                    3 => pos.y = ref_min_y,
                    4 => pos.y = ref_cy,
                    5 => pos.y = ref_max_y,
                    _ => {
                        pos.x = ref_cx;
                        pos.y = ref_cy;
                    }
                }
                set_layer_position(lyr, playhead, pos);
            }
        }
        Command::DistributeLayers { comp_id, layer_ids, axis } => {
            let playhead = proj.playhead;
            let comp = proj.find_comp_mut(&comp_id).ok_or("comp not found")?;
            let id_set: BTreeSet<&str> = layer_ids.iter().map(String::as_str).collect();
            let indices = collect_unlocked_layer_indices(&comp.layers, &id_set)?;
            if indices.len() < 3 {
                return Ok(());
            }
            let horizontal = axis == 0;
            let mut items: Vec<(usize, Vec3)> = indices
                .into_iter()
                .map(|idx| (idx, comp.layers[idx].transform.position.evaluate(playhead)))
                .collect();
            items.sort_by(|a, b| {
                let va = if horizontal { a.1.x } else { a.1.y };
                let vb = if horizontal { b.1.x } else { b.1.y };
                va.total_cmp(&vb)
            });
            let first = if horizontal { items[0].1.x } else { items[0].1.y };
            let last = if horizontal { items[items.len() - 1].1.x } else { items[items.len() - 1].1.y };
            let denom = (items.len() - 1) as f64;
            for (step, (idx, mut pos)) in items.into_iter().enumerate() {
                let val = first + (last - first) * (step as f64 / denom);
                if horizontal {
                    pos.x = val;
                } else {
                    pos.y = val;
                }
                set_layer_position(&mut comp.layers[idx], playhead, pos);
            }
        }
        Command::AddPaintStroke { comp_id, layer_id, stroke } => {
            let comp = proj.find_comp(&comp_id).ok_or("comp not found")?;
            let lyr = comp.layers.iter().find(|l| l.id == layer_id).ok_or("layer not found")?;
            if lyr.locked {
                return Err("layer is locked".into());
            }
            proj.layer_ext.entry(layer_id).or_default().paint_strokes.push(stroke);
        }
        Command::ClearPaintStrokes { comp_id, layer_id } => {
            let comp = proj.find_comp(&comp_id).ok_or("comp not found")?;
            let lyr = comp.layers.iter().find(|l| l.id == layer_id).ok_or("layer not found")?;
            if lyr.locked {
                return Err("layer is locked".into());
            }
            if let Some(ext) = proj.layer_ext.get_mut(&layer_id) {
                ext.paint_strokes.clear();
            }
        }
        Command::SetCameraSolve { comp_id, layer_id, solve } => {
            let comp = proj.find_comp_mut(&comp_id).ok_or("comp not found")?;
            if let Some(lid) = layer_id {
                let lyr = comp.layers.iter().find(|l| l.id == lid).ok_or("layer not found")?;
                if lyr.locked {
                    return Err("layer is locked".into());
                }
                proj.layer_ext.entry(lid).or_default().camera_solve = Some(solve);
            } else {
                comp.camera_solve = Some(solve);
            }
        }
        Command::FreezeFrameClip { sequence_id, track_id, clip_id, at_tick } => {
            let seq = proj.find_sequence_mut(&sequence_id).ok_or("sequence not found")?;
            let trk = seq.tracks.iter_mut().find(|t| t.id == track_id).ok_or("track not found")?;
            if trk.locked {
                return Err("track is locked".into());
            }
            let clip = trk.clips.iter_mut().find(|c| c.id == clip_id).ok_or("clip not found")?;
            if clip.locked {
                return Err("clip is locked".into());
            }
            let dur = clip.timeline_duration.0.max(0);
            let local = (at_tick.0 - clip.timeline_start.0).clamp(0, dur);
            let eff = if clip.reverse { dur - local } else { local };
            let src_tick = Tick(clip.source_in.0 + ((eff as f64) * clip.speed.abs()) as i64);
            clip.freeze_frame_tick = Some(src_tick);
        }
        Command::TimeStretchClip { sequence_id, track_id, clip_id, stretch_pct } => {
            let seq = proj.find_sequence_mut(&sequence_id).ok_or("sequence not found")?;
            let trk = seq.tracks.iter_mut().find(|t| t.id == track_id).ok_or("track not found")?;
            if trk.locked {
                return Err("track is locked".into());
            }
            let clip = trk.clips.iter_mut().find(|c| c.id == clip_id).ok_or("clip not found")?;
            if clip.locked {
                return Err("clip is locked".into());
            }
            let clamped_pct = stretch_pct.clamp(6.25, 2000.0);
            let new_speed = (100.0 / clamped_pct).clamp(0.05, 16.0);
            let prev_speed = clip.speed.abs().max(0.05);
            let new_dur = ((clip.timeline_duration.0 as f64) * (prev_speed / new_speed)).round() as i64;
            clip.speed = new_speed;
            clip.timeline_duration = Tick(new_dur.max(1000));
            let end = Tick(clip.timeline_start.0 + clip.timeline_duration.0);
            if end > seq.duration {
                seq.duration = end;
            }
        }
        Command::SlipClip { sequence_id, track_id, clip_id, delta_tick } => {
            let seq = proj.find_sequence_mut(&sequence_id).ok_or("sequence not found")?;
            let trk = seq.tracks.iter_mut().find(|t| t.id == track_id).ok_or("track not found")?;
            if trk.locked {
                return Err("track is locked".into());
            }
            let clip = trk.clips.iter_mut().find(|c| c.id == clip_id).ok_or("clip not found")?;
            if clip.locked {
                return Err("clip is locked".into());
            }
            clip.source_in = Tick((clip.source_in.0 + delta_tick.0).max(0));
        }
        Command::ExtractWorkArea { sequence_id } => {
            apply_work_area_edit(proj, &sequence_id, true)?;
        }
        Command::LiftWorkArea { sequence_id } => {
            apply_work_area_edit(proj, &sequence_id, false)?;
        }
        Command::ConsolidateUnusedMedia => {
            consolidate_unused_media_in_project(proj);
        }
        Command::ReduceProject { keep_seq_ids, keep_comp_ids } => {
            reduce_project_entities(proj, &keep_seq_ids, &keep_comp_ids);
        }
        Command::UpsertEssentialControl { comp_id, control } => {
            let comp = proj.find_comp_mut(&comp_id).ok_or("comp not found")?;
            if let Some(existing) = comp.essential_controls.iter_mut().find(|c| c.id == control.id) {
                *existing = control;
            } else {
                comp.essential_controls.push(control);
            }
        }
        Command::UpdateEssentialValue { comp_id, control_id, value } => {
            let comp = proj.find_comp_mut(&comp_id).ok_or("comp not found")?;
            let ctrl = comp
                .essential_controls
                .iter_mut()
                .find(|c| c.id == control_id)
                .ok_or("essential control not found")?;
            let lo = ctrl.min_val.min(ctrl.max_val);
            let hi = ctrl.min_val.max(ctrl.max_val);
            ctrl.value = value.clamp(lo, hi);
        }
        Command::ApplyTrackAutoLoudnorm { sequence_id, track_id, target_lufs } => {
            let seq = proj.find_sequence_mut(&sequence_id).ok_or("sequence not found")?;
            let trk = seq.tracks.iter_mut().find(|t| t.id == track_id).ok_or("track not found")?;
            let eff = AudioDspEffect::LoudNorm {
                target_lufs: target_lufs.clamp(-36.0, -5.0),
                true_peak_db: -1.0,
            };
            if let Some(existing) = trk.audio_fx.iter_mut().find(|f| matches!(f, AudioDspEffect::LoudNorm { .. })) {
                *existing = eff;
            } else {
                trk.audio_fx.push(eff);
            }
        }
        Command::ApplyTrackAutoDuck { sequence_id, track_id, threshold_db, reduction_db } => {
            let seq = proj.find_sequence_mut(&sequence_id).ok_or("sequence not found")?;
            let trk = seq.tracks.iter_mut().find(|t| t.id == track_id).ok_or("track not found")?;
            let eff = AudioDspEffect::AutoDuck {
                duck_db: -reduction_db.abs().clamp(0.0, 36.0),
                threshold_db: threshold_db.clamp(-60.0, 0.0),
                attack_ms: 15.0,
                release_ms: 250.0,
            };
            if let Some(existing) = trk.audio_fx.iter_mut().find(|f| matches!(f, AudioDspEffect::AutoDuck { .. })) {
                *existing = eff;
            } else {
                trk.audio_fx.push(eff);
            }
        }
        Command::AddMarker { sequence_id, clip_id, marker } => {
            let seq = proj.find_sequence_mut(&sequence_id).ok_or("sequence not found")?;
            if let Some(cid) = clip_id {
                let exists = seq.tracks.iter().any(|t| t.clips.iter().any(|c| c.id == cid));
                if !exists {
                    return Err("clip not found".into());
                }
                let markers = &mut proj.clip_ext.entry(cid).or_default().clip_markers;
                markers.retain(|m| m.id != marker.id);
                markers.push(marker);
                markers.sort_by_key(|m| m.tick.0);
            } else {
                seq.markers.retain(|m| m.id != marker.id);
                seq.markers.push(marker);
                seq.markers.sort_by_key(|m| m.tick.0);
            }
        }
        Command::RemoveMarker { sequence_id, clip_id, marker_id } => {
            let seq = proj.find_sequence_mut(&sequence_id).ok_or("sequence not found")?;
            if let Some(cid) = clip_id {
                if let Some(ext) = proj.clip_ext.get_mut(&cid) {
                    ext.clip_markers.retain(|m| m.id != marker_id);
                }
            } else {
                seq.markers.retain(|m| m.id != marker_id);
            }
        }
    }
    Ok(())
}

fn normalize_work_bounds(
    work_in: Option<Tick>,
    work_out: Option<Tick>,
    max_duration: Tick,
) -> (Option<Tick>, Option<Tick>) {
    let max_t = max_duration.0.max(0);
    let wi = work_in.map(|t| Tick(t.0.clamp(0, max_t)));
    let wo = work_out.map(|t| Tick(t.0.clamp(0, max_t)));
    match (wi, wo) {
        (Some(i), Some(o)) if o < i => (Some(i), Some(i)),
        other => other,
    }
}

fn shift_track_ticks<T: prism_math::keyframe::Interpolatable>(
    track: &mut prism_math::PropertyTrack<T>,
    delta: i64,
    max_tick: i64,
) {
    for kf in &mut track.keyframes {
        kf.time = Tick((kf.time.0 + delta).clamp(0, max_tick));
    }
    track.keyframes.sort_by_key(|k| k.time.0);
}

fn collect_unlocked_layer_indices(layers: &[Layer], id_set: &BTreeSet<&str>) -> Result<Vec<usize>, String> {
    let mut indices = Vec::new();
    for (idx, lyr) in layers.iter().enumerate() {
        if id_set.contains(lyr.id.as_str()) {
            if lyr.locked {
                return Err("layer is locked".into());
            }
            indices.push(idx);
        }
    }
    Ok(indices)
}

fn set_layer_position(layer: &mut Layer, time: Tick, pos: Vec3) {
    if layer.transform.position.keyframes.is_empty() {
        layer.transform.position.default_value = pos;
    } else {
        layer.transform.position.insert_keyframe(Keyframe::new(time, pos, InterpType::Linear));
    }
}

fn apply_work_area_edit(proj: &mut Project, sequence_id: &str, extract: bool) -> Result<(), String> {
    let (wi, wo) = {
        let seq = proj.find_sequence(sequence_id).ok_or("sequence not found")?;
        let wi = seq.work_in.unwrap_or(Tick::ZERO).0.max(0);
        let wo = seq.work_out.ok_or("sequence work_out is not set")?.0.max(0);
        if wo <= wi {
            return Err("work area must have positive duration".into());
        }
        (wi, wo)
    };
    let delta = wo - wi;
    let split_count = proj
        .find_sequence(sequence_id)
        .map(|s| {
            s.tracks
                .iter()
                .filter(|t| !t.locked)
                .flat_map(|t| t.clips.iter())
                .filter(|c| !c.locked && c.timeline_start.0 < wi && c.timeline_start.0 + c.timeline_duration.0 > wo)
                .count()
        })
        .unwrap_or(0);
    let mut split_ids: Vec<String> = (0..split_count).map(|_| proj.alloc_id("clp")).collect();

    let seq = proj.find_sequence_mut(sequence_id).ok_or("sequence not found")?;
    let mut max_end = 0i64;
    for trk in &mut seq.tracks {
        if trk.locked {
            for c in &trk.clips {
                max_end = max_end.max(c.timeline_start.0 + c.timeline_duration.0);
            }
            continue;
        }
        let mut updated = Vec::with_capacity(trk.clips.len() + 2);
        for mut c in std::mem::take(&mut trk.clips) {
            let cs = c.timeline_start.0;
            let ce = cs + c.timeline_duration.0;
            if c.locked {
                updated.push(c);
                continue;
            }
            if ce <= wi {
                updated.push(c);
            } else if cs >= wo {
                if extract {
                    c.timeline_start = Tick((cs - delta).max(0));
                }
                updated.push(c);
            } else if cs < wi && ce > wo {
                let mut tail = c.clone();
                tail.id = split_ids.pop().unwrap_or_else(|| format!("{}_tail", c.id));
                tail.timeline_start = Tick(if extract { wi } else { wo });
                tail.timeline_duration = Tick(ce - wo);
                tail.source_in = Tick(c.source_in.0 + (((wo - cs) as f64) * c.speed.abs()) as i64);
                c.timeline_duration = Tick(wi - cs);
                updated.push(c);
                updated.push(tail);
            } else if cs < wi {
                c.timeline_duration = Tick(wi - cs);
                updated.push(c);
            } else if ce > wo {
                let cut = wo - cs;
                c.timeline_start = Tick(if extract { wi } else { wo });
                c.timeline_duration = Tick(ce - wo);
                c.source_in = Tick(c.source_in.0 + ((cut as f64) * c.speed.abs()) as i64);
                updated.push(c);
            }
        }
        updated.sort_by_key(|c| c.timeline_start.0);
        for c in &updated {
            max_end = max_end.max(c.timeline_start.0 + c.timeline_duration.0);
        }
        trk.clips = updated;
        trk.transitions.retain(|t| t.center_tick.0 <= wi || t.center_tick.0 >= wo);
        if extract {
            for t in &mut trk.transitions {
                if t.center_tick.0 >= wo {
                    t.center_tick = Tick((t.center_tick.0 - delta).max(0));
                }
            }
        }
    }
    if extract {
        seq.duration = Tick(max_end.max((seq.duration.0 - delta).max(0)));
    }
    Ok(())
}

fn prune_bin_assets(bin: &mut MediaBin, keep: &BTreeSet<String>) {
    bin.asset_ids.retain(|id| keep.contains(id));
    for child in &mut bin.children {
        prune_bin_assets(child, keep);
    }
}

fn consolidate_unused_media_in_project(proj: &mut Project) {
    let mut used = BTreeSet::new();
    for seq in &proj.sequences {
        for trk in &seq.tracks {
            for clip in &trk.clips {
                match &clip.source {
                    ClipSource::MediaAsset { asset_id } => {
                        used.insert(asset_id.clone());
                    }
                    ClipSource::Multicam { angles, .. } => {
                        for a in angles {
                            used.insert(a.clone());
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    for comp in &proj.compositions {
        for lyr in &comp.layers {
            if let LayerKind::Media { asset_id, .. } = &lyr.kind {
                used.insert(asset_id.clone());
            }
        }
    }
    for graph in &proj.node_graphs {
        for node in &graph.nodes {
            if let VfxNodeKind::MediaIn { asset_id } = &node.kind {
                used.insert(asset_id.clone());
            }
        }
    }
    proj.assets.retain(|a| used.contains(&a.id));
    proj.media_ext.retain(|id, _| used.contains(id));
    for bin in &mut proj.bins {
        prune_bin_assets(bin, &used);
    }
}

fn reduce_project_entities(proj: &mut Project, keep_seq_ids: &[String], keep_comp_ids: &[String]) {
    let mut keep_seqs: BTreeSet<String> = keep_seq_ids.iter().cloned().collect();
    let mut keep_comps: BTreeSet<String> = keep_comp_ids.iter().cloned().collect();

    loop {
        let prev_len = keep_seqs.len() + keep_comps.len();
        for seq in &proj.sequences {
            if !keep_seqs.contains(&seq.id) {
                continue;
            }
            for trk in &seq.tracks {
                for clip in &trk.clips {
                    match &clip.source {
                        ClipSource::Composition { comp_id } => {
                            keep_comps.insert(comp_id.clone());
                        }
                        ClipSource::Compound { sequence_id } => {
                            keep_seqs.insert(sequence_id.clone());
                        }
                        ClipSource::Multicam { angles, .. } => {
                            for id in angles {
                                if proj.sequences.iter().any(|s| &s.id == id) {
                                    keep_seqs.insert(id.clone());
                                }
                                if proj.compositions.iter().any(|c| &c.id == id) {
                                    keep_comps.insert(id.clone());
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        for comp in &proj.compositions {
            if !keep_comps.contains(&comp.id) {
                continue;
            }
            for lyr in &comp.layers {
                if let LayerKind::Precomp { comp_id } = &lyr.kind {
                    keep_comps.insert(comp_id.clone());
                }
            }
        }
        if keep_seqs.len() + keep_comps.len() == prev_len {
            break;
        }
    }

    proj.sequences.retain(|s| keep_seqs.contains(&s.id));
    proj.compositions.retain(|c| keep_comps.contains(&c.id));
    if proj.active_sequence_id.as_ref().is_some_and(|id| !keep_seqs.contains(id)) {
        proj.active_sequence_id = proj.sequences.first().map(|s| s.id.clone());
    }
    if proj.active_comp_id.as_ref().is_some_and(|id| !keep_comps.contains(id)) {
        proj.active_comp_id = proj.compositions.first().map(|c| c.id.clone());
    }

    let mut live_tracks = BTreeSet::new();
    let mut live_clips = BTreeSet::new();
    for seq in &proj.sequences {
        for trk in &seq.tracks {
            live_tracks.insert(trk.id.clone());
            for clip in &trk.clips {
                live_clips.insert(clip.id.clone());
            }
        }
    }
    let mut live_layers = BTreeSet::new();
    for comp in &proj.compositions {
        for lyr in &comp.layers {
            live_layers.insert(lyr.id.clone());
        }
    }
    proj.track_ext.retain(|id, _| live_tracks.contains(id));
    proj.clip_ext.retain(|id, _| live_clips.contains(id));
    proj.layer_ext.retain(|id, _| live_layers.contains(id));
    proj.roto_layers.retain(|id, _| live_clips.contains(id) || live_layers.contains(id));
    proj.planar_tracks.retain(|id, _| live_clips.contains(id) || live_layers.contains(id));
    proj.color_nodes.retain(|id, _| live_clips.contains(id) || live_layers.contains(id));

    consolidate_unused_media_in_project(proj);
}

fn mutate_target_fx(
    proj: &mut Project,
    target: &EffectTarget,
    f: impl FnOnce(&mut Vec<EffectInstance>, &mut ColorGrade),
) -> Result<(), String> {
    match target {
        EffectTarget::CompLayer { comp_id, layer_id } => {
            let comp = proj.find_comp_mut(comp_id).ok_or("comp not found")?;
            let lyr = comp.layers.iter_mut().find(|l| l.id == *layer_id).ok_or("layer not found")?;
            f(&mut lyr.effects, &mut lyr.grade);
        }
        EffectTarget::SequenceClip { sequence_id, track_id, clip_id } => {
            let seq = proj.find_sequence_mut(sequence_id).ok_or("sequence not found")?;
            let trk = seq.tracks.iter_mut().find(|t| t.id == *track_id).ok_or("track not found")?;
            let clip = trk.clips.iter_mut().find(|c| c.id == *clip_id).ok_or("clip not found")?;
            f(&mut clip.effects, &mut clip.grade);
        }
    }
    Ok(())
}

/// Command Palette searchable descriptor.
#[derive(Debug, Clone)]
pub struct PaletteAction {
    pub id: &'static str,
    pub label: &'static str,
    pub shortcut: &'static str,
    pub category: &'static str,
}

pub fn builtin_palette_actions() -> &'static [PaletteAction] {
    &[
        PaletteAction { id: "transport.play_pause", label: "Play / Pause Playback", shortcut: "Space", category: "Transport" },
        PaletteAction { id: "transport.step_fwd", label: "Step Forward 1 Frame", shortcut: "Right", category: "Transport" },
        PaletteAction { id: "transport.step_back", label: "Step Back 1 Frame", shortcut: "Left", category: "Transport" },
        PaletteAction { id: "source.mark_in", label: "Mark Source In Point", shortcut: "I", category: "Source" },
        PaletteAction { id: "source.mark_out", label: "Mark Source Out Point", shortcut: "O", category: "Source" },
        PaletteAction { id: "source.insert", label: "Insert Clip from Source Monitor", shortcut: "F9 / Insert", category: "Timeline" },
        PaletteAction { id: "source.overwrite", label: "Overwrite Clip from Source Monitor", shortcut: "F11 / Overwrite", category: "Timeline" },
        PaletteAction { id: "edit.split", label: "Split Clip at Playhead (Razor)", shortcut: "Ctrl+B", category: "Timeline" },
        PaletteAction { id: "edit.ripple_del", label: "Ripple Delete Selected Clip", shortcut: "Del", category: "Timeline" },
        PaletteAction { id: "edit.undo", label: "Undo Last Action", shortcut: "Ctrl+Z", category: "Edit" },
        PaletteAction { id: "edit.redo", label: "Redo Action", shortcut: "Ctrl+Y", category: "Edit" },
        PaletteAction { id: "file.save", label: "Save Project", shortcut: "Ctrl+S", category: "File" },
        PaletteAction { id: "file.import", label: "Import Media Files...", shortcut: "Ctrl+I", category: "File" },
        PaletteAction { id: "proj.new_seq", label: "Create New Timeline Sequence", shortcut: "Ctrl+N", category: "Project" },
        PaletteAction { id: "proj.new_comp", label: "Create New Motion Composition", shortcut: "Ctrl+Shift+N", category: "Project" },
        PaletteAction { id: "comp.add_title", label: "Add Text / Title Layer", shortcut: "Ctrl+T", category: "Motion" },
        PaletteAction { id: "comp.add_shape", label: "Add Shape Layer", shortcut: "Shift+S", category: "Motion" },
        PaletteAction { id: "comp.add_deep_glow", label: "Add Cinematic Deep Glow", shortcut: "Ctrl+G", category: "Effects" },
        PaletteAction { id: "roto.toggle", label: "Toggle Roto Brush Tool", shortcut: "Alt+W", category: "Mask & Roto" },
        PaletteAction { id: "view.toggle_guides", label: "Toggle Guide Layers in Preview", shortcut: "Ctrl+;", category: "View" },
        PaletteAction { id: "view.toggle_mode", label: "Toggle Beginner / Pro Mode", shortcut: "Shift+F9", category: "View" },
        PaletteAction { id: "view.split_compare", label: "Toggle Before / After Split Wipe", shortcut: "F10", category: "View" },
        PaletteAction { id: "export.render_all", label: "Render Queued Export Jobs", shortcut: "Ctrl+M", category: "Export" },
        PaletteAction { id: "comp.set_work_in", label: "Set Work Area Start (In)", shortcut: "B", category: "Composition" },
        PaletteAction { id: "comp.set_work_out", label: "Set Work Area End (Out)", shortcut: "N", category: "Composition" },
        PaletteAction { id: "comp.trim_to_work", label: "Trim Comp to Work Area", shortcut: "Ctrl+Shift+X", category: "Composition" },
        PaletteAction { id: "layer.precompose", label: "Pre-compose Selected Layers", shortcut: "Ctrl+Shift+C", category: "Layer" },
        PaletteAction { id: "layer.align_center", label: "Align Layers to Center", shortcut: "Ctrl+Shift+A", category: "Layer" },
        PaletteAction { id: "layer.distribute_horiz", label: "Distribute Layers Horizontally", shortcut: "Ctrl+Alt+H", category: "Layer" },
        PaletteAction { id: "layer.distribute_vert", label: "Distribute Layers Vertically", shortcut: "Ctrl+Alt+V", category: "Layer" },
        PaletteAction { id: "paint.clear", label: "Clear Vector Paint Strokes", shortcut: "Alt+Shift+P", category: "Paint" },
        PaletteAction { id: "camera.solve_3d", label: "Run 3D Camera Tracker Solve", shortcut: "Alt+Shift+3", category: "3D Camera" },
        PaletteAction { id: "clip.freeze_frame", label: "Insert Freeze Frame at Playhead", shortcut: "Shift+H", category: "Timeline" },
        PaletteAction { id: "clip.time_stretch_50", label: "Time Stretch Clip 50% (2x Speed)", shortcut: "Ctrl+Alt+T", category: "Timeline" },
        PaletteAction { id: "clip.time_stretch_200", label: "Time Stretch Clip 200% (0.5x Speed)", shortcut: "Ctrl+Shift+T", category: "Timeline" },
        PaletteAction { id: "timeline.extract_work", label: "Extract Work Area (Ripple)", shortcut: "Apostrophe", category: "Timeline" },
        PaletteAction { id: "timeline.lift_work", label: "Lift Work Area (Leave Gap)", shortcut: "Semicolon", category: "Timeline" },
        PaletteAction { id: "timeline.add_marker", label: "Add Timeline Marker at Playhead", shortcut: "M", category: "Timeline" },
        PaletteAction { id: "audio.loudnorm_14", label: "Apply Auto-Loudness (-14 LUFS)", shortcut: "Alt+L", category: "Audio" },
        PaletteAction { id: "audio.auto_duck", label: "Apply Auto-Ducking to Track", shortcut: "Alt+D", category: "Audio" },
        PaletteAction { id: "comp.add_essential_control", label: "Expose Essential Graphics Control", shortcut: "Ctrl+E", category: "Essential Graphics" },
        PaletteAction { id: "project.consolidate_media", label: "Consolidate Unused Media", shortcut: "Ctrl+Alt+U", category: "Project" },
        PaletteAction { id: "project.reduce", label: "Reduce Project to Active Items", shortcut: "Ctrl+Alt+R", category: "Project" },
    ]
}

#[allow(dead_code)]
fn _unused_vec2_ref(_v: Vec2) {}


#[cfg(test)]
mod nle_trim_tests {
    use super::*;
    use crate::EditorSession;
    use prism_project::{Project, TrackKind};

    #[test]
    fn slip_and_slide_edits_preserve_invariants_and_undo() {
        let mut sess = EditorSession::new(Project::new_starter("Trim Test"), None);
        let seq_id = sess.project.active_sequence_id.clone().unwrap();
        let (trk_id, clip_id) = {
            let seq = sess.project.find_sequence(&seq_id).unwrap();
            let trk = seq.tracks.iter().find(|t| t.kind == TrackKind::Video && !t.clips.is_empty()).unwrap();
            (trk.id.clone(), trk.clips[0].id.clone())
        };
        let orig_start = sess.project.find_sequence(&seq_id).unwrap().tracks.iter().find(|t| t.id == trk_id).unwrap().clips[0].timeline_start;
        let orig_dur = sess.project.find_sequence(&seq_id).unwrap().tracks.iter().find(|t| t.id == trk_id).unwrap().clips[0].timeline_duration;

        // Slip forward by 0.5s: source_in changes, timeline_start & duration stay identical
        sess.execute(Command::SlipClip {
            sequence_id: seq_id.clone(),
            track_id: trk_id.clone(),
            clip_id: clip_id.clone(),
            delta_tick: Tick::from_seconds(0.5),
        })
        .unwrap();
        let slipped = &sess.project.find_sequence(&seq_id).unwrap().tracks.iter().find(|t| t.id == trk_id).unwrap().clips[0];
        assert_eq!(slipped.timeline_start, orig_start);
        assert_eq!(slipped.timeline_duration, orig_dur);
        assert!(slipped.source_in.0 > 0);
        assert!(sess.undo());

        // Split into 3 contiguous clips relative to orig_start and Slide middle clip by +0.25s
        let t1 = Tick(orig_start.0 + Tick::from_seconds(1.0).0);
        let t2 = Tick(orig_start.0 + Tick::from_seconds(2.0).0);
        sess.execute(Command::SplitClipAt {
            sequence_id: seq_id.clone(),
            track_id: trk_id.clone(),
            clip_id: clip_id.clone(),
            split_tick: t1,
        })
        .unwrap();
        let mid_id = sess.project.find_sequence(&seq_id).unwrap().tracks.iter().find(|t| t.id == trk_id).unwrap().clips[1].id.clone();
        sess.execute(Command::SplitClipAt {
            sequence_id: seq_id.clone(),
            track_id: trk_id.clone(),
            clip_id: mid_id.clone(),
            split_tick: t2,
        })
        .unwrap();
        sess.execute(Command::SlideClip {
            sequence_id: seq_id.clone(),
            track_id: trk_id.clone(),
            clip_id: mid_id.clone(),
            delta_tick: Tick::from_seconds(0.25),
        })
        .unwrap();
        let clips = &sess.project.find_sequence(&seq_id).unwrap().tracks.iter().find(|t| t.id == trk_id).unwrap().clips;
        assert_eq!(clips[0].timeline_duration, Tick::from_seconds(1.25));
        assert_eq!(clips[1].timeline_start, Tick(orig_start.0 + Tick::from_seconds(1.25).0));
        assert_eq!(clips[1].timeline_duration, Tick::from_seconds(1.0));
        assert_eq!(clips[2].timeline_start, Tick(orig_start.0 + Tick::from_seconds(2.25).0));
    }
}
