//! PrismCut Studio â€” Native Desktop Video Editing, Motion Graphics,
//! 2D/3D Compositing, Color Grading, Audio & Visual Effects Workstation.

mod dialogs;
mod dock;
mod panels;
mod theme;

use crate::dock::{PanelStates, PrismDockManager};
use crate::panels::viewer::{insert_or_overwrite_source, ViewerTool};
use crate::theme::{apply_theme, UiTheme, ACCENT_CYAN, ACCENT_GREEN, ACCENT_VIOLET};
use eframe::egui;
use prism_effects::EffectCatalog;
use prism_engine::{
    builtin_palette_actions, Command, EditorSession, WorkspaceLayoutPrefs, WorkspaceMode,
    WorkspaceTab,
};
use prism_gpu::GpuContext;
use prism_math::keyframe::InterpType;
use prism_math::{PropertyTrack, Vec3};
use prism_project::{
    AnimatedTransform, EffectInstance, EssentialControl, Layer, LayerKind, LayerStyles, LightKind,
    Marker, Primitive3D, Project, ShapeLayerSpec, TextLayerSpec, TrackKind, TrackMatteMode,
};
use prism_render::{
    evaluate_composition, evaluate_sequence, solve_3d_camera_track, NullFrameSource, RenderOptions,
};
use prism_time::Tick;
use std::path::PathBuf;
use std::sync::Arc;

struct PrismCutApp {
    sess: EditorSession,
    dock: PrismDockManager,
    panels: PanelStates,
    theme: UiTheme,
    prefs: WorkspaceLayoutPrefs,
    palette_query: String,
    shortcuts_open: bool,
    shortcuts_filter: String,
    presets_hub_open: bool,
    presets_hub_section: String,
    presets_hub_status: String,
    recovery_prompt: Option<(PathBuf, PathBuf)>,
}

impl PrismCutApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let prefs = WorkspaceLayoutPrefs::load_default();
        let theme = if prefs.dark_theme { UiTheme::Dark } else { UiTheme::Light };
        apply_theme(&cc.egui_ctx, theme);

        // Reuse eframe's active wgpu device/queue cleanly to share VRAM within 256 MB cap
        let gpu = cc
            .wgpu_render_state
            .as_ref()
            .map(|rs| {
                Arc::new(GpuContext::from_existing(
                    Arc::new(rs.device.clone()),
                    Arc::new(rs.queue.clone()),
                    rs.adapter.get_info(),
                    rs.adapter.limits().max_texture_dimension_2d,
                ))
            })
            .or_else(|| GpuContext::new_headless().ok().map(Arc::new));

        let proj = Project::new_starter("PrismCut Studio Project");
        let mut sess = EditorSession::new(proj, gpu);
        sess.active_tab = prefs.active_tab;
        sess.workspace_mode = prefs.workspace_mode;
        sess.quality_scale = prefs.quality_scale.clamp(0.25, 1.0);
        sess.render_guides = prefs.render_guides;

        let mut panels = PanelStates::default();
        panels.timeline.zoom_px_per_sec = prefs.timeline_zoom.clamp(25.0, 250.0);
        panels.timeline.snap_enabled = prefs.snap_enabled;
        panels.home_media.recent_projects = prefs.recent_projects.clone();

        Self {
            sess,
            dock: PrismDockManager::default(),
            panels,
            theme,
            prefs,
            palette_query: String::new(),
            shortcuts_open: false,
            shortcuts_filter: String::new(),
            presets_hub_open: false,
            presets_hub_section: "All".into(),
            presets_hub_status: String::new(),
            recovery_prompt: None,
        }
    }

    fn save_layout_prefs(&mut self) {
        self.prefs.active_tab = self.sess.active_tab;
        self.prefs.workspace_mode = self.sess.workspace_mode;
        self.prefs.dark_theme = self.theme == UiTheme::Dark;
        self.prefs.quality_scale = self.sess.quality_scale;
        self.prefs.render_guides = self.sess.render_guides;
        self.prefs.timeline_zoom = self.panels.timeline.zoom_px_per_sec;
        self.prefs.snap_enabled = self.panels.timeline.snap_enabled;
        self.prefs.recent_projects = self.panels.home_media.recent_projects.clone();
        self.prefs.save_default();
    }

    fn open_project_with_recovery_check(&mut self, p: PathBuf) {
        if let Some(auto) = prism_project::check_autosave_newer(&p) {
            self.recovery_prompt = Some((p, auto));
        } else if self.sess.open_project_from(&p, false).is_ok() {
            self.prefs.push_recent(&p);
            self.panels.home_media.recent_projects = self.prefs.recent_projects.clone();
            self.save_layout_prefs();
        }
    }

    fn run_palette_action(&mut self, action_id: &str) {
        match action_id {
            "transport.play_pause" => self.sess.toggle_play(),
            "transport.step_fwd" => self.sess.step_frames(1),
            "transport.step_back" => self.sess.step_frames(-1),
            "source.mark_in" => {
                self.sess.source_in_tick = self.sess.source_playhead_tick;
            }
            "source.mark_out" => {
                self.sess.source_out_tick = Some(
                    self.sess.source_playhead_tick.max(Tick(self.sess.source_in_tick.0 + 1000)),
                );
            }
            "source.insert" => {
                if let Some(aid) = self.sess.source_asset_id.clone() {
                    if let Some(asset) = self.sess.project.find_asset(&aid).cloned() {
                        insert_or_overwrite_source(&mut self.sess, &asset, true);
                    }
                }
            }
            "source.overwrite" => {
                if let Some(aid) = self.sess.source_asset_id.clone() {
                    if let Some(asset) = self.sess.project.find_asset(&aid).cloned() {
                        insert_or_overwrite_source(&mut self.sess, &asset, false);
                    }
                }
            }
            "edit.split" => {
                if let (Some(sid), Some((tid, cid))) = (
                    self.sess.project.active_sequence_id.clone(),
                    self.sess.selected_clip.clone(),
                ) {
                    let _ = self.sess.execute(Command::SplitClipAt {
                        sequence_id: sid,
                        track_id: tid,
                        clip_id: cid,
                        split_tick: self.sess.project.playhead,
                    });
                }
            }
            "edit.ripple_del" => {
                if let (Some(sid), Some((tid, cid))) = (
                    self.sess.project.active_sequence_id.clone(),
                    self.sess.selected_clip.clone(),
                ) {
                    if self.sess.execute(Command::RippleDeleteClip {
                        sequence_id: sid,
                        track_id: tid,
                        clip_id: cid,
                    }).is_ok() {
                        self.sess.selected_clip = None;
                    }
                }
            }
            "edit.undo" => { self.sess.undo(); }
            "edit.redo" => { self.sess.redo(); }
            "file.save" => {
                if let Some(p) = self.sess.project_path.clone() {
                    let _ = self.sess.save_project_to(&p);
                } else if let Some(p) = crate::dialogs::FileDialog::new()
                    .set_file_name("project.prismproj")
                    .add_filter("PrismCut Project", &["prismproj"])
                    .save_file()
                {
                    if self.sess.save_project_to(&p).is_ok() {
                        self.prefs.push_recent(&p);
                        self.panels.home_media.recent_projects = self.prefs.recent_projects.clone();
                        self.save_layout_prefs();
                    }
                }
            }
            "file.import" => {
                if let Some(files) = crate::dialogs::FileDialog::new().pick_files() {
                    for p in files {
                        self.sess.enqueue_media_import_async(p);
                    }
                }
            }
            "proj.new_seq" => {
                let n = self.sess.project.sequences.len() + 1;
                let _ = self.sess.execute(Command::CreateSequence {
                    name: format!("Sequence {n}"),
                    width: self.sess.project.width,
                    height: self.sess.project.height,
                    fps: self.sess.project.fps,
                });
            }
            "proj.new_comp" => {
                let n = self.sess.project.compositions.len() + 1;
                let _ = self.sess.execute(Command::CreateComposition {
                    name: format!("Comp {n}"),
                    width: self.sess.project.width,
                    height: self.sess.project.height,
                    fps: self.sess.project.fps,
                });
            }
            "comp.add_title" => {
                if let Some(cid) = self.sess.project.active_comp_id.clone() {
                    let lid = format!("lyr_txt_{}", self.sess.project.next_id);
                    let mut spec = TextLayerSpec::default();
                    spec.text = "New Title".into();
                    let lyr = Layer {
                        id: lid.clone(),
                        name: "Title Layer".into(),
                        enabled: true,
                        solo: false,
                        locked: false,
                        is_3d: false,
                        parent_id: None,
                        blend_mode: prism_color::BlendMode::Normal,
                        track_matte: TrackMatteMode::None,
                        in_tick: Tick::ZERO,
                        out_tick: Tick::from_seconds(10.0),
                        start_offset: Tick::ZERO,
                        motion_blur: false,
                        kind: LayerKind::Text(spec),
                        transform: AnimatedTransform::centered_at(
                            self.sess.project.width as f32 * 0.5,
                            self.sess.project.height as f32 * 0.5,
                        ),
                        masks: Vec::new(),
                        effects: Vec::new(),
                        grade: Default::default(),
                        trackers: Vec::new(),
                        styles: LayerStyles::default(),
                        puppet_pins: Vec::new(),
                    };
                    let _ = self.sess.execute(Command::AddLayer { comp_id: cid, layer: lyr });
                    self.sess.selected_layer_id = Some(lid);
                }
            }
            "comp.add_shape" => {
                if let Some(cid) = self.sess.project.active_comp_id.clone() {
                    let lid = format!("lyr_shp_{}", self.sess.project.next_id);
                    let lyr = Layer {
                        id: lid.clone(),
                        name: "Shape Layer".into(),
                        enabled: true,
                        solo: false,
                        locked: false,
                        is_3d: false,
                        parent_id: None,
                        blend_mode: prism_color::BlendMode::Normal,
                        track_matte: TrackMatteMode::None,
                        in_tick: Tick::ZERO,
                        out_tick: Tick::from_seconds(10.0),
                        start_offset: Tick::ZERO,
                        motion_blur: false,
                        kind: LayerKind::Shape(ShapeLayerSpec::default()),
                        transform: AnimatedTransform::centered_at(
                            self.sess.project.width as f32 * 0.5,
                            self.sess.project.height as f32 * 0.5,
                        ),
                        masks: Vec::new(),
                        effects: Vec::new(),
                        grade: Default::default(),
                        trackers: Vec::new(),
                        styles: LayerStyles::default(),
                        puppet_pins: Vec::new(),
                    };
                    let _ = self.sess.execute(Command::AddLayer { comp_id: cid, layer: lyr });
                    self.sess.selected_layer_id = Some(lid);
                }
            }
            "comp.add_deep_glow" => {
                if let Some(tgt) = self.sess.selected_effect_target() {
                    if let Some(desc) = self.sess.catalog.find("fx.glow.deep").cloned() {
                        let inst = EffectInstance::new(
                            format!("fx_dg_{}", self.sess.project.next_id),
                            "fx.glow.deep",
                            "Deep Glow",
                            desc.default_params(),
                        );
                        let _ = self.sess.execute(Command::AddEffect { target: tgt, effect: inst });
                    }
                }
            }
            "roto.toggle" => {
                self.panels.viewer.tool = if self.panels.viewer.tool == ViewerTool::RotoBrushFg {
                    ViewerTool::SelectTransform
                } else {
                    ViewerTool::RotoBrushFg
                };
            }
            "view.toggle_guides" => {
                self.sess.render_guides = !self.sess.render_guides;
                self.sess.request_preview_refresh();
            }
            "view.toggle_mode" => {
                self.sess.workspace_mode = match self.sess.workspace_mode {
                    WorkspaceMode::Beginner => WorkspaceMode::Pro,
                    WorkspaceMode::Pro => WorkspaceMode::Beginner,
                };
            }
            "view.split_compare" => {
                self.sess.split_before_after = !self.sess.split_before_after;
                self.sess.request_preview_refresh();
            }
            "export.render_all" => {
                self.sess.active_tab = WorkspaceTab::Export;
                self.sess.start_next_queued_export();
            }
            "comp.set_work_in" => {
                let _ = self.sess.execute(Command::SetWorkArea {
                    comp_id: self.sess.project.active_comp_id.clone(),
                    sequence_id: self.sess.project.active_sequence_id.clone(),
                    work_in: Some(self.sess.project.playhead),
                    work_out: None,
                });
            }
            "comp.set_work_out" => {
                let _ = self.sess.execute(Command::SetWorkArea {
                    comp_id: self.sess.project.active_comp_id.clone(),
                    sequence_id: self.sess.project.active_sequence_id.clone(),
                    work_in: None,
                    work_out: Some(self.sess.project.playhead),
                });
            }
            "comp.trim_to_work" => {
                if let Some(cid) = self.sess.project.active_comp_id.clone() {
                    let _ = self.sess.execute(Command::TrimCompToWorkArea { comp_id: cid });
                }
            }
            "layer.precompose" => {
                if let Some(cid) = self.sess.project.active_comp_id.clone() {
                    let ids: Vec<String> = self.sess.selected_layer_id.clone().into_iter().collect();
                    if !ids.is_empty() {
                        let name = format!("Pre-Comp {}", self.sess.project.compositions.len() + 1);
                        let _ = self.sess.execute(Command::PrecomposeLayers {
                            comp_id: cid,
                            layer_ids: ids,
                            new_comp_name: name,
                        });
                    }
                }
            }
            "layer.align_center" => {
                if let Some(cid) = self.sess.project.active_comp_id.clone() {
                    let ids: Vec<String> = if let Some(lid) = self.sess.selected_layer_id.clone() {
                        vec![lid]
                    } else {
                        self.sess
                            .project
                            .find_comp(&cid)
                            .map(|c| c.layers.iter().map(|l| l.id.clone()).collect())
                            .unwrap_or_default()
                    };
                    if !ids.is_empty() {
                        let _ = self.sess.execute(Command::AlignLayers {
                            comp_id: cid.clone(),
                            layer_ids: ids.clone(),
                            mode: 1,
                        });
                        let _ = self.sess.execute(Command::AlignLayers {
                            comp_id: cid,
                            layer_ids: ids,
                            mode: 4,
                        });
                    }
                }
            }
            "layer.distribute_horiz" => {
                if let Some(cid) = self.sess.project.active_comp_id.clone() {
                    let ids: Vec<String> = self
                        .sess
                        .project
                        .find_comp(&cid)
                        .map(|c| c.layers.iter().map(|l| l.id.clone()).collect())
                        .unwrap_or_default();
                    if ids.len() >= 2 {
                        let _ = self.sess.execute(Command::DistributeLayers {
                            comp_id: cid,
                            layer_ids: ids,
                            axis: 0,
                        });
                    }
                }
            }
            "layer.distribute_vert" => {
                if let Some(cid) = self.sess.project.active_comp_id.clone() {
                    let ids: Vec<String> = self
                        .sess
                        .project
                        .find_comp(&cid)
                        .map(|c| c.layers.iter().map(|l| l.id.clone()).collect())
                        .unwrap_or_default();
                    if ids.len() >= 2 {
                        let _ = self.sess.execute(Command::DistributeLayers {
                            comp_id: cid,
                            layer_ids: ids,
                            axis: 1,
                        });
                    }
                }
            }
            "paint.clear" => {
                if let (Some(cid), Some(lid)) = (
                    self.sess.project.active_comp_id.clone(),
                    self.sess.selected_layer_id.clone(),
                ) {
                    let _ = self.sess.execute(Command::ClearPaintStrokes {
                        comp_id: cid,
                        layer_id: lid,
                    });
                }
            }
            "camera.solve_3d" => {
                if let Some(cid) = self.sess.project.active_comp_id.clone() {
                    let step = Tick::from_seconds(0.25);
                    let start = self.sess.project.playhead;
                    let opts = RenderOptions {
                        quality_scale: 0.25,
                        gpu: self.sess.gpu.clone(),
                        ..Default::default()
                    };
                    let frames: Vec<_> = (0..5)
                        .map(|i| {
                            evaluate_composition(
                                &self.sess.project,
                                &cid,
                                Tick(start.0 + step.0 * i),
                                &NullFrameSource,
                                &opts,
                                0,
                            )
                        })
                        .collect();
                    let refs: Vec<&_> = frames.iter().collect();
                    let solve = solve_3d_camera_track(&refs, 35.0);
                    let _ = self.sess.execute(Command::SetCameraSolve {
                        comp_id: cid,
                        layer_id: self.sess.selected_layer_id.clone(),
                        solve,
                    });
                }
            }
            "clip.freeze_frame" => {
                if let (Some(sid), Some((tid, cid))) = (
                    self.sess.project.active_sequence_id.clone(),
                    self.sess.selected_clip.clone(),
                ) {
                    let _ = self.sess.execute(Command::FreezeFrameClip {
                        sequence_id: sid,
                        track_id: tid,
                        clip_id: cid,
                        at_tick: self.sess.project.playhead,
                    });
                }
            }
            "clip.time_stretch_50" => {
                if let (Some(sid), Some((tid, cid))) = (
                    self.sess.project.active_sequence_id.clone(),
                    self.sess.selected_clip.clone(),
                ) {
                    let _ = self.sess.execute(Command::TimeStretchClip {
                        sequence_id: sid,
                        track_id: tid,
                        clip_id: cid,
                        stretch_pct: 50.0,
                    });
                }
            }
            "clip.time_stretch_200" => {
                if let (Some(sid), Some((tid, cid))) = (
                    self.sess.project.active_sequence_id.clone(),
                    self.sess.selected_clip.clone(),
                ) {
                    let _ = self.sess.execute(Command::TimeStretchClip {
                        sequence_id: sid,
                        track_id: tid,
                        clip_id: cid,
                        stretch_pct: 200.0,
                    });
                }
            }
            "timeline.extract_work" => {
                if let Some(sid) = self.sess.project.active_sequence_id.clone() {
                    let _ = self.sess.execute(Command::ExtractWorkArea { sequence_id: sid });
                }
            }
            "timeline.lift_work" => {
                if let Some(sid) = self.sess.project.active_sequence_id.clone() {
                    let _ = self.sess.execute(Command::LiftWorkArea { sequence_id: sid });
                }
            }
            "timeline.add_marker" => {
                if let Some(sid) = self.sess.project.active_sequence_id.clone() {
                    let marker = Marker {
                        id: format!("mrk_{}", self.sess.project.next_id),
                        tick: self.sess.project.playhead,
                        label: format!("Marker {:.2}s", self.sess.project.playhead.to_seconds()),
                        color: [0, 210, 255],
                        notes: String::new(),
                    };
                    let _ = self.sess.execute(Command::AddMarker {
                        sequence_id: sid,
                        clip_id: self.sess.selected_clip.as_ref().map(|(_, c)| c.clone()),
                        marker,
                    });
                }
            }
            "audio.loudnorm_14" => {
                if let Some(sid) = self.sess.project.active_sequence_id.clone() {
                    let target_tid = self
                        .sess
                        .selected_clip
                        .as_ref()
                        .map(|(t, _)| t.clone())
                        .or_else(|| {
                            self.sess.project.find_sequence(&sid).and_then(|s| {
                                s.tracks
                                    .iter()
                                    .find(|t| t.kind == TrackKind::Audio)
                                    .or_else(|| s.tracks.first())
                                    .map(|t| t.id.clone())
                            })
                        });
                    if let Some(tid) = target_tid {
                        let _ = self.sess.execute(Command::ApplyTrackAutoLoudnorm {
                            sequence_id: sid,
                            track_id: tid,
                            target_lufs: -14.0,
                        });
                    }
                }
            }
            "audio.auto_duck" => {
                if let Some(sid) = self.sess.project.active_sequence_id.clone() {
                    let target_tid = self
                        .sess
                        .selected_clip
                        .as_ref()
                        .map(|(t, _)| t.clone())
                        .or_else(|| {
                            self.sess.project.find_sequence(&sid).and_then(|s| {
                                s.tracks
                                    .iter()
                                    .find(|t| t.kind == TrackKind::Audio)
                                    .or_else(|| s.tracks.first())
                                    .map(|t| t.id.clone())
                            })
                        });
                    if let Some(tid) = target_tid {
                        let _ = self.sess.execute(Command::ApplyTrackAutoDuck {
                            sequence_id: sid,
                            track_id: tid,
                            threshold_db: -24.0,
                            reduction_db: -12.0,
                        });
                    }
                }
            }
            "comp.add_essential_control" => {
                if let Some(cid) = self.sess.project.active_comp_id.clone() {
                    let target_lid = self.sess.selected_layer_id.clone().or_else(|| {
                        self.sess
                            .project
                            .find_comp(&cid)
                            .and_then(|c| c.layers.first().map(|l| l.id.clone()))
                    });
                    if let Some(lid) = target_lid {
                        let ctrl = EssentialControl {
                            id: format!("ess_{}", self.sess.project.next_id),
                            label: "Master Opacity".into(),
                            target_layer_id: lid,
                            property_path: "transform.opacity".into(),
                            min_val: 0.0,
                            max_val: 100.0,
                            value: 100.0,
                        };
                        let _ = self.sess.execute(Command::UpsertEssentialControl {
                            comp_id: cid,
                            control: ctrl,
                        });
                    }
                }
            }
            "project.consolidate_media" => {
                let _ = self.sess.execute(Command::ConsolidateUnusedMedia);
            }
            "project.reduce" => {
                let keep_seq: Vec<String> = self.sess.project.active_sequence_id.clone().into_iter().collect();
                let keep_comp: Vec<String> = self.sess.project.active_comp_id.clone().into_iter().collect();
                let _ = self.sess.execute(Command::ReduceProject {
                    keep_seq_ids: keep_seq,
                    keep_comp_ids: keep_comp,
                });
            }
            "comp.add_null" => {
                if let Some(cid) = self.sess.project.active_comp_id.clone() {
                    let (cx, cy, dur) = self.sess.project.find_comp(&cid)
                        .map(|c| (c.width as f32 * 0.5, c.height as f32 * 0.5, c.duration))
                        .unwrap_or((640.0, 360.0, Tick::from_seconds(10.0)));
                    let lid = format!("lyr_null_{}", self.sess.project.next_id);
                    let lyr = Layer {
                        id: lid.clone(),
                        name: "Null Object".into(),
                        enabled: true, solo: false, locked: false, is_3d: true,
                        parent_id: None, blend_mode: prism_color::BlendMode::Normal,
                        track_matte: TrackMatteMode::None, in_tick: Tick::ZERO, out_tick: dur,
                        start_offset: Tick::ZERO, motion_blur: false,
                        kind: LayerKind::Null,
                        transform: AnimatedTransform::centered_at(cx, cy),
                        masks: Vec::new(), effects: Vec::new(), grade: Default::default(),
                        trackers: Vec::new(), styles: LayerStyles::default(), puppet_pins: Vec::new(),
                    };
                    let _ = self.sess.execute(Command::AddLayer { comp_id: cid, layer: lyr });
                    self.sess.selected_layer_id = Some(lid);
                    if !matches!(self.sess.active_tab, WorkspaceTab::Motion | WorkspaceTab::Scene3D) { self.sess.active_tab = WorkspaceTab::Scene3D; }
                    self.sess.status_banner = "Added 3D Null Object (Ctrl+Alt+Shift+Y)".into();
                }
            }
            "comp.add_camera3d" => {
                if let Some(cid) = self.sess.project.active_comp_id.clone() {
                    let (cx, cy, dur) = self.sess.project.find_comp(&cid)
                        .map(|c| (c.width as f32 * 0.5, c.height as f32 * 0.5, c.duration))
                        .unwrap_or((640.0, 360.0, Tick::from_seconds(10.0)));
                    let lid = format!("lyr_cam_{}", self.sess.project.next_id);
                    let mut tf = AnimatedTransform::centered_at(cx, cy);
                    tf.position = PropertyTrack::constant(Vec3::new(cx as f64, cy as f64, -900.0));
                    let lyr = Layer {
                        id: lid.clone(),
                        name: "3D Camera (35mm)".into(),
                        enabled: true, solo: false, locked: false, is_3d: true,
                        parent_id: None, blend_mode: prism_color::BlendMode::Normal,
                        track_matte: TrackMatteMode::None, in_tick: Tick::ZERO, out_tick: dur,
                        start_offset: Tick::ZERO, motion_blur: false,
                        kind: LayerKind::Camera3D {
                            fov_deg: 45.0,
                            focal_length_mm: 35.0,
                            depth_of_field: false,
                            aperture: 2.8,
                            focus_distance: 900.0,
                        },
                        transform: tf,
                        masks: Vec::new(), effects: Vec::new(), grade: Default::default(),
                        trackers: Vec::new(), styles: LayerStyles::default(), puppet_pins: Vec::new(),
                    };
                    let _ = self.sess.execute(Command::AddLayer { comp_id: cid, layer: lyr });
                    self.sess.selected_layer_id = Some(lid);
                    if !matches!(self.sess.active_tab, WorkspaceTab::Motion | WorkspaceTab::Scene3D) { self.sess.active_tab = WorkspaceTab::Scene3D; }
                    self.sess.status_banner = "Added 3D Camera (Ctrl+Alt+Shift+C)".into();
                }
            }
            "comp.add_light3d" => {
                if let Some(cid) = self.sess.project.active_comp_id.clone() {
                    let (cx, cy, dur) = self.sess.project.find_comp(&cid)
                        .map(|c| (c.width as f32 * 0.5, c.height as f32 * 0.5, c.duration))
                        .unwrap_or((640.0, 360.0, Tick::from_seconds(10.0)));
                    let lid = format!("lyr_lgt_{}", self.sess.project.next_id);
                    let lyr = Layer {
                        id: lid.clone(),
                        name: "3D Key Light".into(),
                        enabled: true, solo: false, locked: false, is_3d: true,
                        parent_id: None, blend_mode: prism_color::BlendMode::Normal,
                        track_matte: TrackMatteMode::None, in_tick: Tick::ZERO, out_tick: dur,
                        start_offset: Tick::ZERO, motion_blur: false,
                        kind: LayerKind::Light3D {
                            kind: LightKind::Point,
                            color: [1.0, 0.96, 0.9],
                            intensity: 1.6,
                            cone_angle_deg: 60.0,
                            casts_shadows: true,
                        },
                        transform: AnimatedTransform::centered_at(cx + 220.0, cy - 180.0),
                        masks: Vec::new(), effects: Vec::new(), grade: Default::default(),
                        trackers: Vec::new(), styles: LayerStyles::default(), puppet_pins: Vec::new(),
                    };
                    let _ = self.sess.execute(Command::AddLayer { comp_id: cid, layer: lyr });
                    self.sess.selected_layer_id = Some(lid);
                    if !matches!(self.sess.active_tab, WorkspaceTab::Motion | WorkspaceTab::Scene3D) { self.sess.active_tab = WorkspaceTab::Scene3D; }
                    self.sess.status_banner = "Added 3D Light (Ctrl+Alt+Shift+L)".into();
                }
            }
            "comp.add_solid" => {
                if let Some(cid) = self.sess.project.active_comp_id.clone() {
                    let (cx, cy, dur) = self.sess.project.find_comp(&cid)
                        .map(|c| (c.width as f32 * 0.5, c.height as f32 * 0.5, c.duration))
                        .unwrap_or((640.0, 360.0, Tick::from_seconds(10.0)));
                    let lid = format!("lyr_sld_{}", self.sess.project.next_id);
                    let lyr = Layer {
                        id: lid.clone(),
                        name: "Solid Layer".into(),
                        enabled: true, solo: false, locked: false, is_3d: false,
                        parent_id: None, blend_mode: prism_color::BlendMode::Normal,
                        track_matte: TrackMatteMode::None, in_tick: Tick::ZERO, out_tick: dur,
                        start_offset: Tick::ZERO, motion_blur: false,
                        kind: LayerKind::Solid { color: [0.14, 0.22, 0.38, 1.0] },
                        transform: AnimatedTransform::centered_at(cx, cy),
                        masks: Vec::new(), effects: Vec::new(), grade: Default::default(),
                        trackers: Vec::new(), styles: LayerStyles::default(), puppet_pins: Vec::new(),
                    };
                    let _ = self.sess.execute(Command::AddLayer { comp_id: cid, layer: lyr });
                    self.sess.selected_layer_id = Some(lid);
                    if !matches!(self.sess.active_tab, WorkspaceTab::Motion | WorkspaceTab::Scene3D) { self.sess.active_tab = WorkspaceTab::Motion; }
                    self.sess.status_banner = "Added Solid Layer (Ctrl+Y)".into();
                }
            }
            "comp.add_adjustment" => {
                if let Some(cid) = self.sess.project.active_comp_id.clone() {
                    let (cx, cy, dur) = self.sess.project.find_comp(&cid)
                        .map(|c| (c.width as f32 * 0.5, c.height as f32 * 0.5, c.duration))
                        .unwrap_or((640.0, 360.0, Tick::from_seconds(10.0)));
                    let lid = format!("lyr_adj_{}", self.sess.project.next_id);
                    let lyr = Layer {
                        id: lid.clone(),
                        name: "Adjustment Layer".into(),
                        enabled: true, solo: false, locked: false, is_3d: false,
                        parent_id: None, blend_mode: prism_color::BlendMode::Normal,
                        track_matte: TrackMatteMode::None, in_tick: Tick::ZERO, out_tick: dur,
                        start_offset: Tick::ZERO, motion_blur: false,
                        kind: LayerKind::Adjustment,
                        transform: AnimatedTransform::centered_at(cx, cy),
                        masks: Vec::new(), effects: Vec::new(), grade: Default::default(),
                        trackers: Vec::new(), styles: LayerStyles::default(), puppet_pins: Vec::new(),
                    };
                    let _ = self.sess.execute(Command::AddLayer { comp_id: cid, layer: lyr });
                    self.sess.selected_layer_id = Some(lid);
                    if !matches!(self.sess.active_tab, WorkspaceTab::Motion | WorkspaceTab::Scene3D) { self.sess.active_tab = WorkspaceTab::Motion; }
                    self.sess.status_banner = "Added Adjustment Layer (Ctrl+Alt+Y)".into();
                }
            }
            "comp.add_cube3d" => {
                if let Some(cid) = self.sess.project.active_comp_id.clone() {
                    let (cx, cy, dur) = self.sess.project.find_comp(&cid)
                        .map(|c| (c.width as f32 * 0.5, c.height as f32 * 0.5, c.duration))
                        .unwrap_or((640.0, 360.0, Tick::from_seconds(10.0)));
                    let lid = format!("lyr_cube_{}", self.sess.project.next_id);
                    let mut tf = AnimatedTransform::centered_at(cx, cy);
                    tf.rotation_deg = PropertyTrack::constant(Vec3::new(20.0, 32.0, 0.0));
                    let lyr = Layer {
                        id: lid.clone(),
                        name: "3D Cube".into(),
                        enabled: true, solo: false, locked: false, is_3d: true,
                        parent_id: None, blend_mode: prism_color::BlendMode::Normal,
                        track_matte: TrackMatteMode::None, in_tick: Tick::ZERO, out_tick: dur,
                        start_offset: Tick::ZERO, motion_blur: false,
                        kind: LayerKind::Mesh3D {
                            primitive: Primitive3D::Cube,
                            base_color: [0.22, 0.72, 1.0, 1.0],
                            metallic: 0.5,
                            roughness: 0.25,
                            wireframe: false,
                        },
                        transform: tf,
                        masks: Vec::new(), effects: Vec::new(), grade: Default::default(),
                        trackers: Vec::new(), styles: LayerStyles::default(), puppet_pins: Vec::new(),
                    };
                    let _ = self.sess.execute(Command::AddLayer { comp_id: cid, layer: lyr });
                    self.sess.selected_layer_id = Some(lid);
                }
            }
            "comp.duplicate_selected" => {
                if matches!(self.sess.active_tab, WorkspaceTab::Motion | WorkspaceTab::Scene3D) {
                    if let (Some(cid), Some(lid)) = (
                        self.sess.project.active_comp_id.clone(),
                        self.sess.selected_layer_id.clone(),
                    ) {
                        if let Some(orig) = self.sess.project.find_comp(&cid).and_then(|c| c.layers.iter().find(|l| l.id == lid)).cloned() {
                            let new_id = format!("lyr_dup_{}", self.sess.project.next_id);
                            let mut dup = orig;
                            dup.id = new_id.clone();
                            dup.name = format!("{} Copy", dup.name);
                            let _ = self.sess.execute(Command::AddLayer { comp_id: cid, layer: dup });
                            self.sess.selected_layer_id = Some(new_id);
                            self.sess.status_banner = "Duplicated Layer (Ctrl+D)".into();
                        }
                    }
                } else if let (Some(sid), Some((tid, cid))) = (
                    self.sess.project.active_sequence_id.clone(),
                    self.sess.selected_clip.clone(),
                ) {
                    if let Some(orig) = self.sess.project.find_sequence(&sid)
                        .and_then(|s| s.tracks.iter().find(|t| t.id == tid))
                        .and_then(|t| t.clips.iter().find(|c| c.id == cid))
                        .cloned()
                    {
                        let new_id = format!("clp_dup_{}", self.sess.project.next_id);
                        let mut dup = orig;
                        dup.id = new_id.clone();
                        dup.name = format!("{} Copy", dup.name);
                        dup.timeline_start = Tick(dup.timeline_start.0 + dup.timeline_duration.0);
                        let _ = self.sess.execute(Command::AddTimelineClip {
                            sequence_id: sid,
                            track_id: tid.clone(),
                            clip: dup,
                        });
                        self.sess.selected_clip = Some((tid, new_id));
                        self.sess.status_banner = "Duplicated Clip (Ctrl+D)".into();
                    }
                }
            }
            "comp.toggle_3d" => {
                if let (Some(cid), Some(lid)) = (
                    self.sess.project.active_comp_id.clone(),
                    self.sess.selected_layer_id.clone(),
                ) {
                    if let Some(lyr) = self.sess.project.find_comp(&cid).and_then(|c| c.layers.iter().find(|l| l.id == lid)).cloned() {
                        let _ = self.sess.execute(Command::SetLayerFlags {
                            comp_id: cid,
                            layer_id: lid,
                            enabled: lyr.enabled,
                            solo: lyr.solo,
                            is_3d: !lyr.is_3d,
                            locked: lyr.locked,
                            parent_id: lyr.parent_id,
                            track_matte: lyr.track_matte,
                        });
                    }
                }
            }
            "comp.delete_layer" => {
                if let (Some(cid), Some(lid)) = (
                    self.sess.project.active_comp_id.clone(),
                    self.sess.selected_layer_id.clone(),
                ) {
                    let _ = self.sess.execute(Command::RemoveLayer { comp_id: cid, layer_id: lid });
                    self.sess.selected_layer_id = None;
                }
            }
            "comp.easy_ease" => {
                if let (Some(cid), Some(lid)) = (
                    self.sess.project.active_comp_id.clone(),
                    self.sess.selected_layer_id.clone(),
                ) {
                    if let Some(lyr) = self.sess.project.find_comp(&cid).and_then(|c| c.layers.iter().find(|l| l.id == lid)).cloned() {
                        let t = self.sess.project.playhead;
                        let tf = lyr.transform.evaluate(t);
                        let (prop, val_vec, val_scalar) = match self.panels.timeline.ae_prop_filter.as_str() {
                            "S" => ("scale", Some(tf.scale_pct), None),
                            "R" => ("rotation", Some(Vec3::new(tf.rotation_x_deg, tf.rotation_y_deg, tf.rotation_z_deg)), None),
                            "T" => ("opacity", None, Some(tf.opacity_pct)),
                            _ => ("position", Some(tf.position), None),
                        };
                        let _ = self.sess.execute(Command::AddLayerKeyframe {
                            comp_id: cid,
                            layer_id: lid,
                            property: prop.into(),
                            time: t,
                            val_vec,
                            val_scalar,
                            easing: InterpType::EasyEase,
                        });
                        self.sess.status_banner = format!("Applied Easy Ease (F9) on {prop}");
                    }
                }
            }
            "transport.step_fwd_10" => self.sess.step_frames(10),
            "transport.step_back_10" => self.sess.step_frames(-10),
            "transport.home" => {
                let _ = self.sess.execute(Command::SetPlayhead(Tick::ZERO));
            }
            "transport.end" => {
                let dur = self.sess.project.active_sequence_id.as_deref()
                    .and_then(|id| self.sess.project.find_sequence(id))
                    .map(|s| s.duration)
                    .unwrap_or(Tick::from_seconds(10.0));
                let _ = self.sess.execute(Command::SetPlayhead(dur));
            }
            "capcut.trim_start" => {
                if let (Some(sid), Some((tid, cid))) = (
                    self.sess.project.active_sequence_id.clone(),
                    self.sess.selected_clip.clone(),
                ) {
                    if let Some(clp) = self.sess.project.find_sequence(&sid)
                        .and_then(|s| s.tracks.iter().find(|t| t.id == tid))
                        .and_then(|t| t.clips.iter().find(|c| c.id == cid))
                        .cloned()
                    {
                        let ph = self.sess.project.playhead;
                        let end = clp.timeline_start.0 + clp.timeline_duration.0;
                        if ph.0 > clp.timeline_start.0 && ph.0 < end - 1000 {
                            let delta = ph.0 - clp.timeline_start.0;
                            let _ = self.sess.execute(Command::TrimMoveClip {
                                sequence_id: sid,
                                track_id: tid,
                                clip_id: cid,
                                timeline_start: ph,
                                timeline_duration: Tick(end - ph.0),
                                source_in: Tick(clp.source_in.0 + delta),
                            });
                            self.sess.status_banner = "Trimmed Clip Start to Playhead (Q)".into();
                        }
                    }
                }
            }
            "capcut.trim_end" => {
                if let (Some(sid), Some((tid, cid))) = (
                    self.sess.project.active_sequence_id.clone(),
                    self.sess.selected_clip.clone(),
                ) {
                    if let Some(clp) = self.sess.project.find_sequence(&sid)
                        .and_then(|s| s.tracks.iter().find(|t| t.id == tid))
                        .and_then(|t| t.clips.iter().find(|c| c.id == cid))
                        .cloned()
                    {
                        let ph = self.sess.project.playhead;
                        if ph.0 > clp.timeline_start.0 + 1000 && ph.0 < clp.timeline_start.0 + clp.timeline_duration.0 {
                            let _ = self.sess.execute(Command::TrimMoveClip {
                                sequence_id: sid,
                                track_id: tid,
                                clip_id: cid,
                                timeline_start: clp.timeline_start,
                                timeline_duration: Tick(ph.0 - clp.timeline_start.0),
                                source_in: clp.source_in,
                            });
                            self.sess.status_banner = "Trimmed Clip End to Playhead (W)".into();
                        }
                    }
                }
            }
            "view.export_tab" => {
                self.sess.active_tab = WorkspaceTab::Export;
            }
            "view.shortcuts" => {
                self.shortcuts_open = !self.shortcuts_open;
            }
            _ => {}
        }
    }

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        let wants_kb = ctx.egui_wants_keyboard_input();
        let is_motion = matches!(self.sess.active_tab, WorkspaceTab::Motion | WorkspaceTab::Scene3D);
        let mut action: Option<&'static str> = None;
        if !wants_kb && ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Space)) {
            action = Some("transport.play_pause");
        }
        ctx.input(|i| {
            let ctrl = i.modifiers.ctrl || i.modifiers.command;
            let shift = i.modifiers.shift;
            let alt = i.modifiers.alt;

            if i.key_pressed(egui::Key::F1) {
                action = Some("view.shortcuts");
            }
            if ctrl && i.key_pressed(egui::Key::K) {
                self.sess.command_palette_open = !self.sess.command_palette_open;
            }
            if i.key_pressed(egui::Key::F9) && !shift {
                action = Some(if is_motion { "comp.easy_ease" } else { "source.insert" });
            }
            if i.key_pressed(egui::Key::F9) && shift {
                action = Some("view.toggle_mode");
            }
            if i.key_pressed(egui::Key::F10) {
                action = Some("view.split_compare");
            }

            // Ctrl + Shift + Alt (After Effects 3D / Null shortcuts)
            if ctrl && shift && alt {
                if i.key_pressed(egui::Key::Y) { action = Some("comp.add_null"); }
                else if i.key_pressed(egui::Key::C) { action = Some("comp.add_camera3d"); }
                else if i.key_pressed(egui::Key::L) { action = Some("comp.add_light3d"); }
            } else if ctrl && alt && !shift {
                if i.key_pressed(egui::Key::Y) { action = Some("comp.add_adjustment"); }
            } else if ctrl && shift && !alt {
                if i.key_pressed(egui::Key::Z) { action = Some("edit.redo"); }
                else if i.key_pressed(egui::Key::D) { action = Some("edit.split"); }
                else if i.key_pressed(egui::Key::C) { action = Some("layer.precompose"); }
            } else if ctrl && !shift && !alt {
                if i.key_pressed(egui::Key::S) { action = Some("file.save"); }
                else if i.key_pressed(egui::Key::I) { action = Some("file.import"); }
                else if i.key_pressed(egui::Key::B) { action = Some("edit.split"); }
                else if i.key_pressed(egui::Key::D) { action = Some("comp.duplicate_selected"); }
                else if i.key_pressed(egui::Key::T) { action = Some("comp.add_title"); }
                else if i.key_pressed(egui::Key::E) { action = Some("view.export_tab"); }
                else if i.key_pressed(egui::Key::Z) { action = Some("edit.undo"); }
                else if i.key_pressed(egui::Key::Y) {
                    action = Some(if is_motion { "comp.add_solid" } else { "edit.redo" });
                }
            }

            if !wants_kb && !ctrl && !alt {
                if i.key_pressed(egui::Key::ArrowRight) || i.key_pressed(egui::Key::PageDown) {
                    action = Some(if shift { "transport.step_fwd_10" } else { "transport.step_fwd" });
                } else if i.key_pressed(egui::Key::ArrowLeft) || i.key_pressed(egui::Key::PageUp) {
                    action = Some(if shift { "transport.step_back_10" } else { "transport.step_back" });
                } else if i.key_pressed(egui::Key::Home) { action = Some("transport.home"); }
                else if i.key_pressed(egui::Key::End) { action = Some("transport.end"); }
                else if i.key_pressed(egui::Key::J) { action = Some("transport.step_back_10"); }
                else if i.key_pressed(egui::Key::K) { self.sess.is_playing = false; }
                else if i.key_pressed(egui::Key::L) { self.sess.is_playing = true; }
                else if i.key_pressed(egui::Key::B) { action = Some("comp.set_work_in"); }
                else if i.key_pressed(egui::Key::N) { action = Some("comp.set_work_out"); }
                else if i.key_pressed(egui::Key::M) { action = Some("timeline.add_marker"); }
                else if i.key_pressed(egui::Key::I) { action = Some("source.mark_in"); }
                else if i.key_pressed(egui::Key::O) { action = Some("source.mark_out"); }
                else if i.key_pressed(egui::Key::Delete) || i.key_pressed(egui::Key::Backspace) {
                    action = Some(if is_motion { "comp.delete_layer" } else { "edit.ripple_del" });
                } else if i.key_pressed(egui::Key::Equals) {
                    self.panels.timeline.zoom_px_per_sec = (self.panels.timeline.zoom_px_per_sec * 1.2).clamp(25.0, 250.0);
                } else if i.key_pressed(egui::Key::Minus) {
                    self.panels.timeline.zoom_px_per_sec = (self.panels.timeline.zoom_px_per_sec / 1.2).clamp(25.0, 250.0);
                } else if shift && i.key_pressed(egui::Key::Z) {
                    self.panels.timeline.zoom_px_per_sec = 75.0;
                } else if !is_motion && i.key_pressed(egui::Key::Q) {
                    action = Some("capcut.trim_start");
                } else if !is_motion && i.key_pressed(egui::Key::W) {
                    action = Some("capcut.trim_end");
                } else if is_motion && i.key_pressed(egui::Key::P) {
                    self.panels.timeline.ae_prop_filter = "P".into();
                    self.sess.status_banner = "AE Property Focus: Position (P)".into();
                } else if is_motion && i.key_pressed(egui::Key::S) {
                    self.panels.timeline.ae_prop_filter = "S".into();
                    self.sess.status_banner = "AE Property Focus: Scale (S)".into();
                } else if is_motion && i.key_pressed(egui::Key::R) {
                    self.panels.timeline.ae_prop_filter = "R".into();
                    self.sess.status_banner = "AE Property Focus: Rotation (R)".into();
                } else if is_motion && i.key_pressed(egui::Key::T) {
                    self.panels.timeline.ae_prop_filter = "T".into();
                    self.sess.status_banner = "AE Property Focus: Opacity (T)".into();
                } else if is_motion && i.key_pressed(egui::Key::A) {
                    self.panels.timeline.ae_prop_filter = "A".into();
                    self.sess.status_banner = "AE Property Focus: Anchor Point (A)".into();
                } else if is_motion && i.key_pressed(egui::Key::U) {
                    self.panels.timeline.ae_prop_filter = if self.panels.timeline.ae_prop_filter == "U" { "All".into() } else { "U".into() };
                    self.sess.status_banner = "AE Property Focus: Keyframed Properties (U)".into();
                } else if i.key_pressed(egui::Key::V) { self.panels.viewer.tool = ViewerTool::SelectTransform; }
                else if i.key_pressed(egui::Key::G) { self.panels.viewer.tool = ViewerTool::MaskPen; }
                else if i.key_pressed(egui::Key::H) { self.panels.viewer.tool = ViewerTool::PanHand; }
                else if i.key_pressed(egui::Key::Z) { self.panels.viewer.tool = ViewerTool::Zoom; }
            }
        });
        if let Some(act) = action {
            self.run_palette_action(act);
        }
    }
    fn draw_presets_xml_page(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.heading(egui::RichText::new("Presets & XML Hub — Import & Auto-Route").color(crate::theme::ACCENT_AMBER));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("Back to Editor").clicked() {
                    self.presets_hub_open = false;
                }
            });
        });
        ui.separator();
        ui.label(
            egui::RichText::new("Import After Effects (.ffx) presets or Alight Motion (.xml) files. Items are automatically routed to Effects, Text & Titles, Color, Motion, and XML Compositions.")
                .small()
                .weak(),
        );
        ui.add_space(6.0);

        // Two prominent top action buttons: Import XML | Import Presets
        ui.horizontal_wrapped(|ui| {
            if ui
                .button(egui::RichText::new("Import XML (Alight Motion .xml)").strong().color(ACCENT_CYAN))
                .clicked()
            {
                if let Some(path) = crate::dialogs::FileDialog::new()
                    .add_filter("Alight Motion XML", &["xml"])
                    .pick_file()
                {
                    if let Ok(txt) = std::fs::read_to_string(&path) {
                        let stem = path.file_stem().and_then(|n| n.to_str()).unwrap_or("AlightMotion");
                        let cid = format!("comp_am_{}", self.sess.project.next_id);
                        match prism_project::import_alight_motion_xml(&txt, cid.clone(), stem) {
                            Ok(res) => {
                                let lc = res.comp.layers.len();
                                let mut c_fx = 0usize;
                                let mut c_txt = 0usize;
                                let mut c_col = 0usize;
                                let mut c_mot = 0usize;
                                {
                                    let proj_mut = Arc::make_mut(&mut self.sess.project);
                                    proj_mut.next_id += 1;
                                    for pr in &res.presets {
                                        match prism_project::classify_preset_route(pr) {
                                            "Text" => c_txt += 1,
                                            "Color" => c_col += 1,
                                            "Motion" => c_mot += 1,
                                            _ => c_fx += 1,
                                        }
                                        proj_mut.custom_presets.retain(|x| x.id != pr.id);
                                        proj_mut.custom_presets.push(pr.clone());
                                    }
                                    if lc > 0 {
                                        proj_mut.compositions.push(res.comp);
                                        proj_mut.active_comp_id = Some(cid);
                                    }
                                }
                                self.presets_hub_status = format!(
                                    "Imported XML '{stem}': routed {c_fx} Effects, {c_txt} Text, {c_col} Color, {c_mot} Motion, {lc} Comp layer(s)."
                                );
                                self.sess.status_banner = self.presets_hub_status.clone();
                                self.sess.request_preview_refresh();
                            }
                            Err(e) => self.presets_hub_status = format!("XML import error: {e}"),
                        }
                    }
                }
            }

            if ui
                .button(egui::RichText::new("Import Presets (After Effects .ffx)").strong().color(ACCENT_GREEN))
                .clicked()
            {
                if let Some(path) = crate::dialogs::FileDialog::new()
                    .add_filter("After Effects Preset", &["ffx"])
                    .pick_file()
                {
                    if let Ok(bytes) = std::fs::read(&path) {
                        let stem = path.file_stem().and_then(|n| n.to_str()).unwrap_or("AE_Preset");
                        match prism_project::import_ae_ffx_bytes(&bytes, stem) {
                            Ok(res) => {
                                let mut c_fx = 0usize;
                                let mut c_txt = 0usize;
                                let mut c_col = 0usize;
                                let mut c_mot = 0usize;
                                {
                                    let proj_mut = Arc::make_mut(&mut self.sess.project);
                                    for pr in &res.presets {
                                        match prism_project::classify_preset_route(pr) {
                                            "Text" => c_txt += 1,
                                            "Color" => c_col += 1,
                                            "Motion" => c_mot += 1,
                                            _ => c_fx += 1,
                                        }
                                        proj_mut.custom_presets.retain(|x| x.id != pr.id);
                                        proj_mut.custom_presets.push(pr.clone());
                                    }
                                }
                                self.presets_hub_status = format!(
                                    "Imported .ffx '{stem}': routed {c_fx} Effects, {c_txt} Text, {c_col} Color, {c_mot} Motion."
                                );
                                self.sess.status_banner = self.presets_hub_status.clone();
                            }
                            Err(e) => self.presets_hub_status = format!("FFX import error: {e}"),
                        }
                    }
                }
            }
        });

        if !self.presets_hub_status.is_empty() {
            ui.add_space(4.0);
            ui.colored_label(ACCENT_GREEN, &self.presets_hub_status);
        }

        ui.separator();

        // Section Filter Tabs
        ui.horizontal_wrapped(|ui| {
            for sec in ["All", "Effects", "Text", "Color", "Motion", "XML Comps"] {
                if ui.selectable_label(self.presets_hub_section == sec, sec).clicked() {
                    self.presets_hub_section = sec.into();
                }
            }
        });
        ui.separator();

        let all_custom = self.sess.project.custom_presets.clone();
        let all_comps: Vec<(String, String, usize)> = self
            .sess
            .project
            .compositions
            .iter()
            .filter(|c| c.id.starts_with("comp_am_") || c.id.starts_with("comp_lot_"))
            .map(|c| (c.id.clone(), c.name.clone(), c.layers.len()))
            .collect();

        let mut remove_preset_id: Option<String> = None;

        egui::ScrollArea::vertical().show(ui, |ui| {
            if self.presets_hub_section == "XML Comps" || (self.presets_hub_section == "All" && !all_comps.is_empty()) {
                ui.label(egui::RichText::new(format!("Imported XML / Lottie Compositions ({})", all_comps.len())).strong().color(ACCENT_VIOLET));
                if all_comps.is_empty() {
                    ui.label(egui::RichText::new("No imported XML compositions yet. Click 'Import XML' above.").small().weak());
                }
                for (cid, cname, lcount) in &all_comps {
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new(format!("{cname} ({lcount} layers)")).strong());
                        if ui.small_button("Open in Motion / 3D").clicked() {
                            let proj_mut = Arc::make_mut(&mut self.sess.project);
                            proj_mut.active_comp_id = Some(cid.clone());
                            self.sess.active_tab = WorkspaceTab::Motion;
                            self.sess.request_preview_refresh();
                            self.presets_hub_open = false;
                        }
                    });
                }
                ui.add_space(6.0);
                ui.separator();
            }

            if self.presets_hub_section != "XML Comps" {
                let filtered: Vec<_> = all_custom
                    .iter()
                    .filter(|pr| {
                        self.presets_hub_section == "All"
                            || prism_project::classify_preset_route(pr) == self.presets_hub_section
                    })
                    .collect();

                if filtered.is_empty() {
                    ui.label(
                        egui::RichText::new("No presets in this section yet. Click 'Import XML' or 'Import Presets (.ffx)' above.")
                            .small()
                            .weak(),
                    );
                } else {
                    for pr in filtered {
                        let route = prism_project::classify_preset_route(pr);
                        let sw = egui::Color32::from_rgb(pr.preview_swatch[0], pr.preview_swatch[1], pr.preview_swatch[2]);
                        ui.horizontal(|ui| {
                            let (sr, sp) = ui.allocate_painter(egui::Vec2::new(14.0, 14.0), egui::Sense::hover());
                            sp.rect_filled(sr.rect, egui::CornerRadius::same(3), sw);
                            ui.label(egui::RichText::new(format!("[{route}]")).small().color(ACCENT_CYAN));
                            ui.label(egui::RichText::new(&pr.name).strong());
                            let apply_lbl = match route {
                                "Text" => "Add Text Preset",
                                "Color" => "Apply Color Preset",
                                "Motion" => "Apply Motion Preset",
                                _ => "Apply Effect",
                            };
                            if ui.small_button(apply_lbl).clicked() {
                                if route == "Text" {
                                    // Route Text presets directly to active Comp (Motion/3D) or Timeline (Edit)
                                    let txt_body = pr.name
                                        .trim_start_matches("[AM Text] ")
                                        .trim_start_matches("[FFX Text] ")
                                        .to_string();
                                    if matches!(self.sess.active_tab, WorkspaceTab::Motion | WorkspaceTab::Scene3D) {
                                        if let Some(cid) = self.sess.project.active_comp_id.clone() {
                                            let (cx, cy, dur) = self.sess.project.find_comp(&cid)
                                                .map(|c| (c.width as f32 * 0.5, c.height as f32 * 0.5, c.duration))
                                                .unwrap_or((640.0, 360.0, Tick::from_seconds(10.0)));
                                            let lid = format!("lyr_prtxt_{}", self.sess.project.next_id);
                                            let mut spec = TextLayerSpec::default();
                                            spec.text = txt_body;
                                            let lyr = Layer {
                                                id: lid.clone(),
                                                name: pr.name.clone(),
                                                enabled: true, solo: false, locked: false, is_3d: false,
                                                parent_id: None, blend_mode: prism_color::BlendMode::Normal,
                                                track_matte: TrackMatteMode::None, in_tick: Tick::ZERO, out_tick: dur,
                                                start_offset: Tick::ZERO, motion_blur: false,
                                                kind: LayerKind::Text(spec),
                                                transform: AnimatedTransform::centered_at(cx, cy),
                                                masks: Vec::new(), effects: Vec::new(), grade: prism_project::ColorGrade::default(),
                                                trackers: Vec::new(), styles: LayerStyles::default(), puppet_pins: Vec::new(),
                                            };
                                            let _ = self.sess.execute(Command::AddLayer { comp_id: cid, layer: lyr });
                                            self.sess.selected_layer_id = Some(lid);
                                            self.sess.status_banner = format!("Added Text Preset '{}' to Motion Comp", pr.name);
                                        }
                                    } else if let Some(sid) = self.sess.project.active_sequence_id.clone() {
                                        if let Some(v_tid) = self.sess.project.find_sequence(&sid)
                                            .and_then(|seq| seq.tracks.iter().find(|t| t.kind == TrackKind::Video))
                                            .map(|t| t.id.clone())
                                        {
                                            let cid = format!("clp_prtxt_{}", self.sess.project.next_id);
                                            let mut spec = TextLayerSpec::default();
                                            spec.text = txt_body;
                                            let clip = prism_project::TimelineClip {
                                                id: cid.clone(),
                                                name: pr.name.clone(),
                                                source: prism_project::ClipSource::Title(spec),
                                                timeline_start: self.sess.project.playhead,
                                                timeline_duration: Tick::from_seconds(4.0),
                                                source_in: Tick::ZERO,
                                                speed: 1.0,
                                                enabled: true,
                                                locked: false,
                                                opacity: 1.0,
                                                blend_mode: prism_color::BlendMode::Normal,
                                                transform: AnimatedTransform::centered_at(640.0, 360.0),
                                                effects: Vec::new(),
                                                grade: prism_project::ColorGrade::default(),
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
                                            };
                                            let _ = self.sess.execute(Command::AddTimelineClip {
                                                sequence_id: sid,
                                                track_id: v_tid.clone(),
                                                clip,
                                            });
                                            self.sess.selected_clip = Some((v_tid, cid));
                                            self.sess.status_banner = format!("Added Text Preset '{}' to Timeline", pr.name);
                                        }
                                    }
                                } else if let Some(tgt) = self.sess.selected_effect_target() {
                                    let mut params = self
                                        .sess
                                        .catalog
                                        .find(&pr.effect_id)
                                        .map(|d| d.default_params())
                                        .unwrap_or_default();
                                    for (k, v) in &pr.overrides {
                                        params.insert(k.clone(), v.clone());
                                    }
                                    let eid = format!("fx_hub_{}", self.sess.project.next_id);
                                    let _ = self.sess.execute(Command::AddEffect {
                                        target: tgt,
                                        effect: EffectInstance {
                                            id: eid,
                                            effect_id: pr.effect_id.clone(),
                                            display_name: pr.name.clone(),
                                            enabled: true,
                                            preset_id: Some(pr.id.clone()),
                                            params,
                                            animated_scalars: std::collections::BTreeMap::new(),
                                            animated_vec2: std::collections::BTreeMap::new(),
                                            expressions: std::collections::BTreeMap::new(),
                                        },
                                    });
                                    self.sess.status_banner = format!("Applied [{route}] preset '{}'", pr.name);
                                } else {
                                    self.presets_hub_status = "Select a clip or layer first to apply this preset.".into();
                                }
                            }
                            if ui.small_button("x").clicked() {
                                remove_preset_id = Some(pr.id.clone());
                            }
                        });
                        ui.label(egui::RichText::new(&pr.description).small().weak());
                    }
                }
            }
        });

        if let Some(rid) = remove_preset_id {
            let proj_mut = Arc::make_mut(&mut self.sess.project);
            proj_mut.custom_presets.retain(|x| x.id != rid);
        }
    }

}

impl eframe::App for PrismCutApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.sess.tick_frame();
        self.handle_shortcuts(ui.ctx());
        if self.sess.is_playing || self.sess.last_preview_received_id < self.sess.last_preview_sent_id {
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(16));
        }

        // Top Menu Bar + Workspace Switcher + Beginner/Pro Pill
        egui::Panel::top("prism_topbar").show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    egui::RichText::new("PRISMCUT STUDIO")
                        .strong()
                        .size(15.0)
                        .color(ACCENT_CYAN),
                );
                ui.separator();

                ui.menu_button("File", |ui| {
                    if ui.button("New Project").clicked() {
                        self.sess = EditorSession::new(
                            Project::new_starter("Untitled Project"),
                            self.sess.gpu.clone(),
                        );
                        ui.close();
                    }
                    if ui.button("Open Project...").clicked() {
                        if let Some(p) = crate::dialogs::FileDialog::new()
                            .add_filter("PrismCut Project", &["prismproj", "json"])
                            .pick_file()
                        {
                            self.open_project_with_recovery_check(p);
                        }
                        ui.close();
                    }
                    if ui.button("Save Project (Ctrl+S)").clicked() {
                        if let Some(p) = self.sess.project_path.clone() {
                            let _ = self.sess.save_project_to(&p);
                        } else if let Some(p) = crate::dialogs::FileDialog::new()
                            .set_file_name("project.prismproj")
                            .add_filter("PrismCut Project", &["prismproj"])
                            .save_file()
                        {
                            let _ = self.sess.save_project_to(&p);
                        }
                        ui.close();
                    }
                    if ui.button("Import Media...").clicked() {
                        if let Some(files) = crate::dialogs::FileDialog::new().pick_files() {
                            for p in files {
                                self.sess.enqueue_media_import_async(p);
                            }
                        }
                        ui.close();
                    }
                    ui.separator();
                    if ui.button("Import Alight Motion XML...").clicked() {
                        if let Some(p) = crate::dialogs::FileDialog::new()
                            .add_filter("Alight Motion XML", &["xml"])
                            .pick_file()
                        {
                            if let Ok(txt) = std::fs::read_to_string(&p) {
                                let stem = p.file_stem().and_then(|n| n.to_str()).unwrap_or("AlightMotion");
                                let cid = format!("comp_am_{}", self.sess.project.next_id);
                                match prism_project::import_alight_motion_xml(&txt, cid.clone(), stem) {
                                    Ok(res) => {
                                        let lc = res.comp.layers.len();
                                        let pc = res.presets.len();
                                        let proj_mut = Arc::make_mut(&mut self.sess.project);
                                        proj_mut.next_id += 1;
                                        for pr in res.presets {
                                            proj_mut.custom_presets.retain(|x| x.id != pr.id);
                                            proj_mut.custom_presets.push(pr);
                                        }
                                        proj_mut.compositions.push(res.comp);
                                        proj_mut.active_comp_id = Some(cid);
                                        self.sess.active_tab = WorkspaceTab::Motion;
                                        self.sess.status_banner = format!("Imported Alight Motion XML ({lc} layers, {pc} presets): {}", p.display());
                                        self.sess.request_preview_refresh();
                                    }
                                    Err(e) => self.sess.status_banner = format!("Alight Motion XML import failed: {e}"),
                                }
                            }
                        }
                        ui.close();
                    }
                    if ui.button("Import AE Preset (.ffx)...").clicked() {
                        if let Some(p) = crate::dialogs::FileDialog::new()
                            .add_filter("After Effects Preset", &["ffx"])
                            .pick_file()
                        {
                            if let Ok(bytes) = std::fs::read(&p) {
                                let stem = p.file_stem().and_then(|n| n.to_str()).unwrap_or("AE_Preset");
                                match prism_project::import_ae_ffx_bytes(&bytes, stem) {
                                    Ok(res) => {
                                        let pc = res.presets.len();
                                        let proj_mut = Arc::make_mut(&mut self.sess.project);
                                        for pr in res.presets {
                                            proj_mut.custom_presets.retain(|x| x.id != pr.id);
                                            proj_mut.custom_presets.push(pr);
                                        }
                                        self.sess.status_banner = format!("Imported AE .ffx '{stem}' ({pc} preset(s)) into Effects & Presets");
                                    }
                                    Err(e) => self.sess.status_banner = format!("FFX import failed: {e}"),
                                }
                            }
                        }
                        ui.close();
                    }
                    if ui.button("Import Lottie JSON...").clicked() {
                        if let Some(p) = crate::dialogs::FileDialog::new()
                            .add_filter("Lottie Animation", &["json"])
                            .pick_file()
                        {
                            if let Ok(txt) = std::fs::read_to_string(&p) {
                                let cid = format!("comp_lot_{}", self.sess.project.next_id);
                                match prism_project::import_lottie_json_to_comp(&txt, cid.clone()) {
                                    Ok(comp) => {
                                        let proj_mut = Arc::make_mut(&mut self.sess.project);
                                        proj_mut.next_id += 1;
                                        proj_mut.compositions.push(comp);
                                        proj_mut.active_comp_id = Some(cid);
                                        self.sess.active_tab = WorkspaceTab::Motion;
                                        self.sess.status_banner = format!("Imported Lottie JSON: {}", p.display());
                                        self.sess.request_preview_refresh();
                                    }
                                    Err(e) => self.sess.status_banner = format!("Lottie import failed: {e}"),
                                }
                            }
                        }
                        ui.close();
                    }
                    if ui.button("Export Active Comp to Lottie JSON...").clicked() {
                        if let Some(cid) = self.sess.project.active_comp_id.clone() {
                            if let Some(comp) = self.sess.project.find_comp(&cid).cloned() {
                                if let Some(p) = crate::dialogs::FileDialog::new()
                                    .set_file_name("animation.json")
                                    .add_filter("Lottie Animation", &["json"])
                                    .save_file()
                                {
                                    let (json_str, warnings) = prism_project::export_comp_to_lottie_json(&comp);
                                    if std::fs::write(&p, json_str).is_ok() {
                                        self.sess.status_banner = format!(
                                            "Exported Lottie JSON ({} warning(s)): {}",
                                            warnings.len(),
                                            p.display()
                                        );
                                    }
                                }
                            }
                        }
                        ui.close();
                    }
                });

                ui.menu_button("Edit", |ui| {
                    let undo_lbl = self
                        .sess
                        .can_undo()
                        .map(|s| format!("Undo: {s}"))
                        .unwrap_or_else(|| "Undo (None)".into());
                    if ui.button(undo_lbl).clicked() {
                        self.sess.undo();
                        ui.close();
                    }
                    let redo_lbl = self
                        .sess
                        .can_redo()
                        .map(|s| format!("Redo: {s}"))
                        .unwrap_or_else(|| "Redo (None)".into());
                    if ui.button(redo_lbl).clicked() {
                        self.sess.redo();
                        ui.close();
                    }
                    if ui.button("Command Palette (Ctrl+K)").clicked() {
                        self.sess.command_palette_open = true;
                        ui.close();
                    }
                    if ui.button("Reset Workspace Panels").clicked() {
                        self.dock.reset_tab(self.sess.active_tab);
                        ui.close();
                    }
                });

                ui.menu_button("Layer", |ui| {
                    ui.menu_button("New", |ui| {
                        if ui.button("Text Layer (Ctrl+T)").clicked() { self.run_palette_action("comp.add_title"); ui.close(); }
                        if ui.button("Solid Layer (Ctrl+Y)").clicked() { self.run_palette_action("comp.add_solid"); ui.close(); }
                        if ui.button("Shape Layer").clicked() { self.run_palette_action("comp.add_shape"); ui.close(); }
                        ui.separator();
                        if ui.button("Null Object (Ctrl+Alt+Shift+Y)").clicked() { self.run_palette_action("comp.add_null"); ui.close(); }
                        if ui.button("3D Camera (Ctrl+Alt+Shift+C)").clicked() { self.run_palette_action("comp.add_camera3d"); ui.close(); }
                        if ui.button("3D Light (Ctrl+Alt+Shift+L)").clicked() { self.run_palette_action("comp.add_light3d"); ui.close(); }
                        if ui.button("3D Cube Mesh").clicked() { self.run_palette_action("comp.add_cube3d"); ui.close(); }
                        ui.separator();
                        if ui.button("Adjustment Layer (Ctrl+Alt+Y)").clicked() { self.run_palette_action("comp.add_adjustment"); ui.close(); }
                    });
                    ui.separator();
                    if ui.button("Duplicate Selected (Ctrl+D)").clicked() { self.run_palette_action("comp.duplicate_selected"); ui.close(); }
                    if ui.button("Pre-compose Layer (Ctrl+Shift+C)").clicked() { self.run_palette_action("layer.precompose"); ui.close(); }
                    if ui.button("Toggle 3D Layer Switch").clicked() { self.run_palette_action("comp.toggle_3d"); ui.close(); }
                    if ui.button("Easy Ease Keyframe (F9)").clicked() { self.run_palette_action("comp.easy_ease"); ui.close(); }
                    ui.separator();
                    if ui.button("Solve 3D Camera Track").clicked() { self.run_palette_action("camera.solve_3d"); ui.close(); }
                });

                ui.separator();

                // All 10 Workspace Tabs cleanly accessible in the top bar
                let is_beg = self.sess.workspace_mode == WorkspaceMode::Beginner;
                for &tab in WorkspaceTab::ALL {
                    let sel = !self.presets_hub_open && self.sess.active_tab == tab;
                    if ui
                        .selectable_label(sel, tab.label(is_beg))
                        .clicked()
                    {
                        self.presets_hub_open = false;
                        self.sess.active_tab = tab;
                        self.sess.request_preview_refresh();
                    }
                }

                ui.separator();
                if ui
                    .selectable_label(self.shortcuts_open, egui::RichText::new("Shortcuts (F1)").color(ACCENT_CYAN))
                    .on_hover_text("View all After Effects, CapCut & 3D keyboard shortcuts")
                    .clicked()
                {
                    self.shortcuts_open = !self.shortcuts_open;
                }

                let mode_txt = if is_beg {
                    egui::RichText::new("Beginner").color(ACCENT_GREEN)
                } else {
                    egui::RichText::new("Pro").color(ACCENT_VIOLET)
                };
                if ui.small_button(mode_txt).on_hover_text("Switch Beginner / Pro Mode (Shift+F9)").clicked() {
                    self.sess.workspace_mode = if is_beg {
                        WorkspaceMode::Pro
                    } else {
                        WorkspaceMode::Beginner
                    };
                }

                if ui.small_button(if self.theme == UiTheme::Dark { "Light" } else { "Dark" }).clicked() {
                    self.theme = if self.theme == UiTheme::Dark {
                        UiTheme::Light
                    } else {
                        UiTheme::Dark
                    };
                    apply_theme(ui.ctx(), self.theme);
                }

                if ui.small_button("Ctrl+K").on_hover_text("Quick Command Palette").clicked() {
                    self.sess.command_palette_open = !self.sess.command_palette_open;
                }

                ui.separator();
                if ui
                    .selectable_label(self.presets_hub_open, egui::RichText::new("Presets & XML").strong().color(crate::theme::ACCENT_AMBER))
                    .on_hover_text("Dedicated Presets & XML section (Import Alight Motion .xml & After Effects .ffx)")
                    .clicked()
                {
                    self.presets_hub_open = !self.presets_hub_open;
                }
            });
        });

        // Bottom Status Bar
        egui::Panel::bottom("prism_statusbar").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(&self.sess.status_banner);
                ui.separator();
                ui.label(format!(
                    "{} | {}x{} @ {:.2}fps",
                    self.sess.project.name,
                    self.sess.project.width,
                    self.sess.project.height,
                    self.sess.project.fps.as_f64()
                ));
                if self.sess.dirty {
                    ui.colored_label(crate::theme::ACCENT_AMBER, "(Unsaved Changes)");
                }
            });
        });

        // Central Dockable Area (or Full-Page Dedicated Presets & XML Section)
        egui::CentralPanel::default().show(ui, |ui| {
            if self.presets_hub_open {
                self.draw_presets_xml_page(ui);
            } else {
                self.dock.show(ui, &mut self.sess, &mut self.panels);
            }
        });

        // Quick Command Palette Window
        if self.sess.command_palette_open {
            let mut open = true;
            egui::Window::new("Quick Command Palette (Ctrl+K)")
                .open(&mut open)
                .collapsible(false)
                .resizable(true)
                .show(ui.ctx(), |ui| {
                    ui.text_edit_singleline(&mut self.palette_query);
                    ui.separator();
                    let q = self.palette_query.to_lowercase();
                    for act in builtin_palette_actions() {
                        if !q.is_empty() && !act.label.to_lowercase().contains(&q) && !act.category.to_lowercase().contains(&q) {
                            continue;
                        }
                        if ui.button(format!("[{}] {}  ({})", act.category, act.label, act.shortcut)).clicked() {
                            self.run_palette_action(act.id);
                            self.sess.command_palette_open = false;
                        }
                    }
                });
            if !open {
                self.sess.command_palette_open = false;
            }
        }

        // Dedicated Keyboard Shortcuts Reference Window (After Effects + CapCut + 3D)
        if self.shortcuts_open {
            let mut open = true;
            egui::Window::new("Keyboard Shortcuts — After Effects, CapCut & 3D (F1)")
                .open(&mut open)
                .collapsible(false)
                .resizable(true)
                .default_size([560.0, 480.0])
                .show(ui.ctx(), |ui| {
                    ui.horizontal(|ui| {
                        ui.label("Search:");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.shortcuts_filter)
                                .desired_width(240.0)
                                .hint_text("Filter shortcuts (e.g. Null, Camera, Split)..."),
                        );
                        if ui.small_button("Clear").clicked() {
                            self.shortcuts_filter.clear();
                        }
                    });
                    ui.separator();
                    let q = self.shortcuts_filter.trim().to_lowercase();
                    const SHORTCUTS: &[(&str, &str, &str)] = &[
                        ("Playback", "Space", "Play / Pause"),
                        ("Playback", "J / K / L", "Step Back 10f / Pause / Play"),
                        ("Playback", "Left / Right (or PgUp/PgDn)", "Step -1 / +1 Frame (Shift = ±10f)"),
                        ("Playback", "Home / End", "Jump to Start / End"),
                        ("CapCut", "Ctrl + B", "Split Clip at Playhead"),
                        ("CapCut", "Q / W", "Trim Clip Start / End to Playhead"),
                        ("CapCut", "Ctrl + E", "Open Export / Deliver Tab"),
                        ("CapCut", "Shift + Z", "Zoom Timeline to Fit"),
                        ("CapCut", "Delete / Backspace", "Ripple Delete Clip (or Delete Layer)"),
                        ("After Effects", "Ctrl + Shift + D", "Split Clip at Playhead"),
                        ("After Effects", "Ctrl + D", "Duplicate Selected Layer or Clip"),
                        ("After Effects", "Ctrl + Shift + C", "Pre-compose Selected Layer"),
                        ("After Effects", "P / S / R / T / A / U", "Focus Position / Scale / Rotation / Opacity / Anchor / Keyframes"),
                        ("After Effects", "F9", "Easy Ease Keyframe (Motion/3D) or Insert Edit (Edit)"),
                        ("After Effects", "B / N", "Set Work Area In / Out"),
                        ("After Effects", "M", "Add Marker at Playhead"),
                        ("After Effects", "Ctrl + T", "New Text Layer"),
                        ("After Effects", "Ctrl + Y", "New Solid Layer (Motion/3D) or Redo"),
                        ("After Effects", "Ctrl + Alt + Y", "New Adjustment Layer"),
                        ("3D & Camera", "Ctrl + Alt + Shift + Y", "New 3D Null Object"),
                        ("3D & Camera", "Ctrl + Alt + Shift + C", "New 3D Camera (35mm)"),
                        ("3D & Camera", "Ctrl + Alt + Shift + L", "New 3D Key Light"),
                        ("3D & Camera", "Right-Click Layer / Viewer", "After Effects Context Menu (New 3D/Null, Camera Views, Transform)"),
                        ("Tools & View", "V / G / H / Z", "Select / Mask Pen / Hand Pan / Zoom Tool"),
                        ("Tools & View", "I / O", "Mark Source In / Out"),
                        ("Tools & View", "+ / -", "Zoom Timeline In / Out"),
                        ("Tools & View", "F10 / Shift + F9", "Split Before-After Wipe / Toggle Pro Mode"),
                        ("General", "Ctrl + Z / Ctrl + Shift + Z", "Undo / Redo"),
                        ("General", "Ctrl + S / Ctrl + I", "Save Project / Import Media"),
                        ("General", "Ctrl + K / F1", "Command Palette / This Shortcuts Window"),
                    ];
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        let mut last_cat = "";
                        for &(cat, keys, desc) in SHORTCUTS {
                            if !q.is_empty()
                                && !cat.to_lowercase().contains(&q)
                                && !keys.to_lowercase().contains(&q)
                                && !desc.to_lowercase().contains(&q)
                            {
                                continue;
                            }
                            if cat != last_cat {
                                if !last_cat.is_empty() {
                                    ui.add_space(6.0);
                                }
                                ui.label(egui::RichText::new(cat).strong().color(ACCENT_CYAN));
                                last_cat = cat;
                            }
                            ui.horizontal(|ui| {
                                ui.label(egui::RichText::new(format!("{keys:<28}")).monospace().color(ACCENT_GREEN));
                                ui.label(desc);
                            });
                        }
                    });
                });
            if !open {
                self.shortcuts_open = false;
            }
        }

        // Crash Recovery Autosave Modal
        if let Some((orig_path, auto_path)) = self.recovery_prompt.clone() {
            egui::Window::new("Autosave Recovery Found")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ui.ctx(), |ui| {
                    ui.label("A newer crash-recovery autosave was found for this project:");
                    ui.label(egui::RichText::new(auto_path.display().to_string()).monospace().small());
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        if ui.button(egui::RichText::new("Recover Newer Autosave").strong().color(ACCENT_GREEN)).clicked() {
                            if self.sess.open_project_from(&orig_path, true).is_ok() {
                                self.prefs.push_recent(&orig_path);
                                self.panels.home_media.recent_projects = self.prefs.recent_projects.clone();
                                self.save_layout_prefs();
                            }
                            self.recovery_prompt = None;
                        }
                        if ui.button("Open Saved Original").clicked() {
                            if self.sess.open_project_from(&orig_path, false).is_ok() {
                                self.prefs.push_recent(&orig_path);
                                self.panels.home_media.recent_projects = self.prefs.recent_projects.clone();
                                self.save_layout_prefs();
                            }
                            self.recovery_prompt = None;
                        }
                        if ui.button("Cancel").clicked() {
                            self.recovery_prompt = None;
                        }
                    });
                });
        }
    }

    fn on_exit(&mut self) {
        self.save_layout_prefs();
    }
}

fn run_headless_check() -> i32 {
    let gpu = GpuContext::new_headless().ok().map(Arc::new);
    match &gpu {
        Some(ctx) => println!("GPU OK: {} ({:?})", ctx.capabilities.adapter_name, ctx.capabilities.backend),
        None => println!("GPU fallback to CPU"),
    }
    let cat = EffectCatalog::builtin();
    let proj = Project::new_starter("Headless Check");
    let seq_id = proj.active_sequence_id.clone().unwrap();
    let frame = evaluate_sequence(
        &proj,
        &seq_id,
        Tick::from_seconds(1.0),
        &NullFrameSource,
        &RenderOptions {
            quality_scale: 0.25,
            gpu,
            ..Default::default()
        },
    );
    println!(
        "Engine OK: {} effects, {} presets, {} transitions | rendered check {}x{}",
        cat.descriptors.len(),
        cat.presets.len(),
        prism_effects::TransitionKind::ALL.len(),
        frame.width,
        frame.height
    );
    0
}

fn main() -> eframe::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--headless-check") {
        std::process::exit(run_headless_check());
    }
    if let Some(pos) = args.iter().position(|a| a == "--info") {
        if let Some(path) = args.get(pos + 1) {
            match prism_project::load_project(std::path::Path::new(path)) {
                Ok(proj) => {
                    println!("PrismCut Studio (Made by RivalogStudio)");
                    println!("Project: {} ({}x{} @ {:.2}fps)", proj.name, proj.width, proj.height, proj.fps.as_f64());
                    println!("Sequences: {} | Compositions: {} | NodeGraphs: {} | Assets: {}",
                        proj.sequences.len(), proj.compositions.len(), proj.node_graphs.len(), proj.assets.len());
                    std::process::exit(0);
                }
                Err(e) => {
                    eprintln!("Failed to load project: {e}");
                    std::process::exit(1);
                }
            }
        }
    }
    if let Some(pos) = args.iter().position(|a| a == "--export-lottie") {
        if let (Some(proj_path), Some(out_path)) = (args.get(pos + 1), args.get(pos + 2)) {
            match prism_project::load_project(std::path::Path::new(proj_path)) {
                Ok(proj) => {
                    let comp = proj
                        .active_comp_id
                        .as_deref()
                        .and_then(|id| proj.find_comp(id))
                        .or_else(|| proj.compositions.first());
                    if let Some(c) = comp {
                        let (json_str, warnings) = prism_project::export_comp_to_lottie_json(c);
                        if let Err(e) = std::fs::write(out_path, json_str) {
                            eprintln!("Write error: {e}");
                            std::process::exit(1);
                        }
                        println!("Exported Lottie JSON to {out_path} ({} warnings)", warnings.len());
                        std::process::exit(0);
                    }
                    eprintln!("No composition found in project");
                    std::process::exit(1);
                }
                Err(e) => {
                    eprintln!("Failed to load project: {e}");
                    std::process::exit(1);
                }
            }
        }
    }

    let icon_rgba = include_bytes!("../assets/prismcut_icon_64.rgba").to_vec();
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1360.0, 820.0])
            .with_min_inner_size([960.0, 620.0])
            .with_title("PrismCut Studio - Made by RivalogStudio")
            .with_icon(Arc::new(egui::IconData {
                rgba: icon_rgba,
                width: 64,
                height: 64,
            })),
        ..Default::default()
    };

    eframe::run_native(
        "PrismCut Studio",
        options,
        Box::new(|cc| Ok(Box::new(PrismCutApp::new(cc)))),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dock_builds_valid_trees_for_every_workspace_tab() {
        let mgr = PrismDockManager::default();
        for &tab in WorkspaceTab::ALL {
            assert!(mgr.layouts.contains_key(&tab));
            let tabs: Vec<_> = mgr.layouts[&tab].iter_all_tabs().map(|(_, t)| *t).collect();
            assert!(!tabs.is_empty(), "empty dock for {:?}", tab);
        }
    }

    #[test]
    fn headless_smoke_renders_starter_sequence_and_catalog() {
        assert_eq!(run_headless_check(), 0);
    }

    #[test]
    fn timeline_effects_transitions_layers_and_split_compare_end_to_end() {
        use prism_effects::TransitionKind;
        use prism_engine::{strip_fx_and_grade, EffectTarget};
        use prism_math::keyframe::InterpType;
        use prism_math::Vec3;
        use prism_project::{TrackKind, TrackMatteMode, TransitionAttachment};

        let mut sess = EditorSession::new(Project::new_starter("Timeline Audit"), None);
        let seq_id = sess.project.active_sequence_id.clone().unwrap();
        let (v_trk_id, first_clip_id) = {
            let seq = sess.project.find_sequence(&seq_id).unwrap();
            let trk = seq.tracks.iter().find(|t| t.kind == TrackKind::Video && !t.clips.is_empty()).unwrap();
            (trk.id.clone(), trk.clips[0].id.clone())
        };

        // 1. Split clip at 1.0s and trim duration of the second half
        let pre_count = sess.project.find_sequence(&seq_id).unwrap().tracks.iter().find(|t| t.id == v_trk_id).unwrap().clips.len();
        sess.execute(Command::SplitClipAt {
            sequence_id: seq_id.clone(),
            track_id: v_trk_id.clone(),
            clip_id: first_clip_id.clone(),
            split_tick: Tick::from_seconds(1.0),
        })
        .unwrap();
        let split_clips = sess.project.find_sequence(&seq_id).unwrap().tracks.iter().find(|t| t.id == v_trk_id).unwrap().clips.clone();
        assert_eq!(split_clips.len(), pre_count + 1);

        // 2. Apply creative preset effect + heavy color exposure to first clip -> verify Before vs After delta
        let preset_id = sess.catalog.presets[0].id.clone();
        let target = EffectTarget::SequenceClip {
            sequence_id: seq_id.clone(),
            track_id: v_trk_id.clone(),
            clip_id: first_clip_id.clone(),
        };
        sess.execute(Command::ApplyEffectPreset { target: target.clone(), preset_id }).unwrap();
        let mut grade = prism_project::ColorGrade::default();
        grade.exposure_ev = 1.6;
        grade.saturation = 1.8;
        sess.execute(Command::UpdateColorGrade { target, grade }).unwrap();

        let opts = RenderOptions { quality_scale: 0.25, ..Default::default() };
        let t_sample = Tick::from_seconds(0.5);
        let after_buf = evaluate_sequence(&sess.project, &seq_id, t_sample, &NullFrameSource, &opts);
        let before_proj = strip_fx_and_grade(&sess.project);
        let before_buf = evaluate_sequence(&before_proj, &seq_id, t_sample, &NullFrameSource, &opts);
        assert!(before_buf.rmse(&after_buf) > 0.01, "split Before vs After must render different pixels when clip has FX+Grade");

        // 3. Attach then remove transition cleanly
        let tr = TransitionAttachment {
            id: "tr_audit_1".into(),
            left_clip_id: Some(first_clip_id.clone()),
            right_clip_id: split_clips.get(1).map(|c| c.id.clone()),
            kind: TransitionKind::CrossDissolve,
            duration: Tick::from_seconds(0.8),
            center_tick: Tick::from_seconds(1.0),
            feather: 0.05,
            angle_deg: 0.0,
        };
        sess.execute(Command::AddClipTransition {
            sequence_id: seq_id.clone(),
            track_id: v_trk_id.clone(),
            transition: tr,
        })
        .unwrap();
        assert_eq!(sess.project.find_sequence(&seq_id).unwrap().tracks.iter().find(|t| t.id == v_trk_id).unwrap().transitions.len(), 1);
        sess.execute(Command::RemoveClipTransition {
            sequence_id: seq_id.clone(),
            track_id: v_trk_id.clone(),
            transition_id: "tr_audit_1".into(),
        })
        .unwrap();
        assert_eq!(sess.project.find_sequence(&seq_id).unwrap().tracks.iter().find(|t| t.id == v_trk_id).unwrap().transitions.len(), 0);

        // 4. Track enable toggle is undoable and cleanly updates Track.enabled
        sess.execute(Command::SetTrackEnabled {
            sequence_id: seq_id.clone(),
            track_id: v_trk_id.clone(),
            enabled: false,
        })
        .unwrap();
        assert!(!sess.project.find_sequence(&seq_id).unwrap().tracks.iter().find(|t| t.id == v_trk_id).unwrap().enabled);
        assert!(sess.undo());
        assert!(sess.project.find_sequence(&seq_id).unwrap().tracks.iter().find(|t| t.id == v_trk_id).unwrap().enabled);

        // 5. Comp layer flags (3D / Solo / Track Matte) & scale/rot/opacity keyframes
        let comp_id = sess.project.active_comp_id.clone().unwrap();
        let layer_id = sess.project.find_comp(&comp_id).unwrap().layers[0].id.clone();
        sess.execute(Command::SetLayerFlags {
            comp_id: comp_id.clone(),
            layer_id: layer_id.clone(),
            enabled: true,
            solo: true,
            is_3d: true,
            locked: false,
            parent_id: None,
            track_matte: TrackMatteMode::Alpha,
        })
        .unwrap();
        for (prop, v3, sc) in [
            ("scale", Some(Vec3::new(140.0, 140.0, 100.0)), None),
            ("rotation_z", Some(Vec3::new(0.0, 0.0, 35.0)), None),
            ("opacity", None, Some(75.0)),
        ] {
            sess.execute(Command::AddLayerKeyframe {
                comp_id: comp_id.clone(),
                layer_id: layer_id.clone(),
                property: prop.into(),
                time: Tick::from_seconds(1.5),
                val_vec: v3,
                val_scalar: sc,
                easing: InterpType::EasyEase,
            })
            .unwrap();
        }
        let lyr = &sess.project.find_comp(&comp_id).unwrap().layers[0];
        assert!(lyr.solo && lyr.is_3d && lyr.track_matte == TrackMatteMode::Alpha);
        assert!(!lyr.transform.scale.keyframes.is_empty());
        assert!(!lyr.transform.rotation_deg.keyframes.is_empty());
        assert!(!lyr.transform.opacity.keyframes.is_empty());
    }
}

