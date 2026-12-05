//! Unified Application Session State:
//! - Immutable `Arc<Project>` snapshots + Undo/Redo History
//! - Periodic Atomic Autosave & Crash Recovery
//! - Live Playback Timing & Audio `cpal` Feed
//! - Beginner / Pro Mode + 10 Integrated Workspaces + Selection Model

use crate::commands::{apply_command_to_project, Command, EffectTarget};
use crate::media_cache::SharedMediaCache;
use crate::plugins::PrismPluginRegistry;
use crate::tutorial::OnboardingState;
use crate::workers::{PreviewTarget, WorkerEvent, WorkerHub};
use prism_audio::{mix_project_sequence_window, AudioOutputPlayer, ChannelMeter, LoudnessReport};
use prism_color::{compute_scopes, PixelBuffer, ScopesData};
use prism_effects::EffectCatalog;
use prism_gpu::GpuContext;
use prism_media::{
    compute_waveform_peaks, decode_audio_f32, decode_video_frame, import_media_asset, ProbeInfo,
};
use prism_project::{
    autosave_path_for, check_autosave_newer, load_project, save_project_atomic, Composition,
    LayerKind, Marker, Project, RenderJobStatus, Sequence, TrackKind,
};
use prism_render::{CameraViewPreset, FrameSource, RenderOptions};
use prism_time::Tick;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WorkspaceMode {
    Beginner,
    Pro,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum WorkspaceTab {
    Home,
    Media,
    Cut,
    Edit,
    Motion,
    VfxNodes,
    Scene3D,
    Color,
    Audio,
    Export,
}

impl WorkspaceTab {
    pub const ALL: &'static [Self] = &[
        Self::Home,
        Self::Media,
        Self::Cut,
        Self::Edit,
        Self::Motion,
        Self::VfxNodes,
        Self::Scene3D,
        Self::Color,
        Self::Audio,
        Self::Export,
    ];

    pub fn label(self, beginner: bool) -> &'static str {
        match (self, beginner) {
            (Self::Home, _) => "Home",
            (Self::Media, true) => "Media Bin",
            (Self::Media, false) => "Media",
            (Self::Cut, true) => "Quick Cut",
            (Self::Cut, false) => "Cut",
            (Self::Edit, _) => "Edit",
            (Self::Motion, true) => "Effects & Titles",
            (Self::Motion, false) => "Motion",
            (Self::VfxNodes, _) => "VFX / Nodes",
            (Self::Scene3D, _) => "3D",
            (Self::Color, _) => "Color",
            (Self::Audio, _) => "Audio",
            (Self::Export, _) => "Export",
        }
    }
}

pub struct UndoEntry {
    pub label: String,
    pub snapshot: Arc<Project>,
}

pub struct EditorSession {
    pub project: Arc<Project>,
    pub project_path: Option<PathBuf>,
    pub dirty: bool,
    undo_stack: Vec<UndoEntry>,
    redo_stack: Vec<UndoEntry>,

    pub workspace_mode: WorkspaceMode,
    pub active_tab: WorkspaceTab,
    pub selected_asset_id: Option<String>,
    pub selected_clip: Option<(String, String)>, // (track_id, clip_id)
    pub selected_layer_id: Option<String>,
    pub selected_node_id: Option<String>,
    pub viewer_target_override: Option<PreviewTarget>,

    pub is_playing: bool,
    pub quality_scale: f32,
    pub split_before_after: bool,
    pub split_ratio: f32,
    pub show_checkerboard_alpha: bool,
    pub render_guides: bool,
    pub camera_view: CameraViewPreset,
    pub wireframe_3d: bool,

    pub source_asset_id: Option<String>,
    pub source_in_tick: Tick,
    pub source_out_tick: Option<Tick>,
    pub source_playhead_tick: Tick,
    pub source_preview: Option<Arc<PixelBuffer>>,

    pub catalog: Arc<EffectCatalog>,
    pub plugins: PrismPluginRegistry,
    pub onboarding: OnboardingState,
    pub media_cache: Arc<SharedMediaCache>,
    pub gpu: Option<Arc<GpuContext>>,
    pub audio_player: Option<AudioOutputPlayer>,
    pub workers: WorkerHub,

    pub latest_preview: Option<Arc<PixelBuffer>>,
    pub latest_before_preview: Option<Arc<PixelBuffer>>,
    pub latest_scopes: ScopesData,
    pub track_meters: BTreeMap<String, ChannelMeter>,
    pub bus_meters: BTreeMap<String, ChannelMeter>,
    pub master_meter: ChannelMeter,
    pub master_loudness: LoudnessReport,
    pub export_probes: BTreeMap<String, ProbeInfo>,
    pub status_banner: String,
    pub command_palette_open: bool,

    active_transaction: Option<(String, Arc<Project>)>,
    last_coalesce_key: Option<String>,
    next_preview_id: u64,
    pub last_preview_sent_id: u64,
    pub last_preview_received_id: u64,
    last_playback_tick: Instant,
    last_audio_feed_sec: f64,
    last_autosave: Instant,
}

impl EditorSession {
    pub fn new(project: Project, gpu: Option<Arc<GpuContext>>) -> Self {
        let project = Arc::new(project);
        let cache = Arc::new(SharedMediaCache::new(prism_media::DEFAULT_FRAME_CACHE_MB));
        cache.sync_from_project(&project);
        let workers = WorkerHub::spawn(Arc::clone(&cache));
        let catalog = Arc::new(EffectCatalog::builtin());
        let audio_player = AudioOutputPlayer::try_new().ok();
        let mut plugins = PrismPluginRegistry::default();
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                let pdir = dir.join("plugins");
                if pdir.is_dir() {
                    let _ = plugins.discover_from_dir(&pdir);
                }
            }
        }
        let cwd_plugins = std::path::PathBuf::from("plugins");
        if cwd_plugins.is_dir() {
            let _ = plugins.discover_from_dir(&cwd_plugins);
        }

        let sel_clip = project
            .sequences
            .first()
            .and_then(|s| s.tracks.first().and_then(|t| t.clips.first().map(|c| (t.id.clone(), c.id.clone()))));
        let sel_layer = project
            .compositions
            .first()
            .and_then(|c| c.layers.first().map(|l| l.id.clone()));

        let gpu_label = gpu
            .as_ref()
            .map(|g| format!("GPU Active: {}", g.capabilities.adapter_name))
            .unwrap_or_else(|| "CPU Engine Active (No GPU Adapter)".into());

        let mut sess = Self {
            project,
            project_path: None,
            dirty: false,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            workspace_mode: WorkspaceMode::Beginner,
            active_tab: WorkspaceTab::Edit,
            selected_asset_id: None,
            selected_clip: sel_clip,
            selected_layer_id: sel_layer,
            selected_node_id: None,
            viewer_target_override: None,
            is_playing: false,
            quality_scale: 0.5,
            split_before_after: false,
            split_ratio: 0.5,
            show_checkerboard_alpha: false,
            render_guides: true,
            camera_view: CameraViewPreset::ActiveCamera,
            wireframe_3d: false,
            source_asset_id: None,
            source_in_tick: Tick::ZERO,
            source_out_tick: None,
            source_playhead_tick: Tick::ZERO,
            source_preview: None,
            catalog,
            plugins,
            onboarding: OnboardingState::default(),
            media_cache: cache,
            gpu,
            audio_player,
            workers,
            latest_preview: None,
            latest_before_preview: None,
            latest_scopes: compute_scopes(&PixelBuffer::new(2, 2)),
            track_meters: BTreeMap::new(),
            bus_meters: BTreeMap::new(),
            master_meter: ChannelMeter::default(),
            master_loudness: LoudnessReport::default(),
            export_probes: BTreeMap::new(),
            status_banner: format!("Ready | {gpu_label}"),
            command_palette_open: false,
            active_transaction: None,
            last_coalesce_key: None,
            next_preview_id: 1,
            last_preview_sent_id: 0,
            last_preview_received_id: 0,
            last_playback_tick: Instant::now(),
            last_audio_feed_sec: -1.0,
            last_autosave: Instant::now(),
        };
        sess.request_preview_refresh();
        sess
    }

    pub fn active_preview_target(&self) -> PreviewTarget {
        if let Some(ov) = &self.viewer_target_override {
            return ov.clone();
        }
        match self.active_tab {
            WorkspaceTab::Motion | WorkspaceTab::Scene3D => {
                if let Some(cid) = &self.project.active_comp_id {
                    return PreviewTarget::Composition(cid.clone());
                }
            }
            WorkspaceTab::VfxNodes => {
                if let Some(gid) = &self.project.active_graph_id {
                    return PreviewTarget::NodeGraph(gid.clone());
                }
            }
            _ => {}
        }
        if let Some(sid) = &self.project.active_sequence_id {
            PreviewTarget::Sequence(sid.clone())
        } else if let Some(cid) = &self.project.active_comp_id {
            PreviewTarget::Composition(cid.clone())
        } else {
            PreviewTarget::Composition(String::new())
        }
    }

    pub fn selected_effect_target(&self) -> Option<EffectTarget> {
        match self.active_tab {
            WorkspaceTab::Motion | WorkspaceTab::Scene3D => {
                let comp_id = self.project.active_comp_id.clone()?;
                let layer_id = self.selected_layer_id.clone().or_else(|| {
                    self.project
                        .find_comp(&comp_id)
                        .and_then(|c| c.layers.first().map(|l| l.id.clone()))
                })?;
                Some(EffectTarget::CompLayer { comp_id, layer_id })
            }
            _ => {
                let seq_id = self.project.active_sequence_id.clone()?;
                if let Some((track_id, clip_id)) = &self.selected_clip {
                    return Some(EffectTarget::SequenceClip {
                        sequence_id: seq_id,
                        track_id: track_id.clone(),
                        clip_id: clip_id.clone(),
                    });
                }
                let seq = self.project.find_sequence(&seq_id)?;
                for trk in &seq.tracks {
                    if trk.kind == TrackKind::Video {
                        if let Some(clip) = trk.clips.first() {
                            return Some(EffectTarget::SequenceClip {
                                sequence_id: seq_id,
                                track_id: trk.id.clone(),
                                clip_id: clip.id.clone(),
                            });
                        }
                    }
                }
                None
            }
        }
    }

    /// Opens an atomic undo transaction so continuous drags/strokes undo in one single step.
    pub fn begin_transaction(&mut self, label: impl Into<String>) {
        if self.active_transaction.is_none() {
            self.active_transaction = Some((label.into(), Arc::clone(&self.project)));
        }
    }

    pub fn commit_transaction(&mut self) {
        if let Some((label, snapshot)) = self.active_transaction.take() {
            if !Arc::ptr_eq(&snapshot, &self.project) {
                if self.undo_stack.len() >= 128 {
                    self.undo_stack.remove(0);
                }
                self.undo_stack.push(UndoEntry { label, snapshot });
                self.redo_stack.clear();
                self.dirty = true;
            }
        }
        self.last_coalesce_key = None;
    }

    pub fn rollback_transaction(&mut self) {
        if let Some((_, snapshot)) = self.active_transaction.take() {
            self.project = snapshot;
            self.media_cache.sync_from_project(&self.project);
            self.request_preview_refresh();
        }
        self.last_coalesce_key = None;
    }

    /// Executes a command while coalescing repeated slider edits with the same `coalesce_key` into one Undo step.
    pub fn execute_coalesced(&mut self, coalesce_key: &str, cmd: Command) -> Result<(), String> {
        if self.active_transaction.is_some() {
            return self.execute(cmd);
        }
        let same_key = self.last_coalesce_key.as_deref() == Some(coalesce_key);
        let res = if same_key && !self.undo_stack.is_empty() && cmd.is_undoable() {
            let proj_mut = Arc::make_mut(&mut self.project);
            let r = apply_command_to_project(proj_mut, cmd, &self.catalog);
            if r.is_ok() {
                self.media_cache.sync_from_project(&self.project);
                self.dirty = true;
                self.request_preview_refresh();
            }
            r
        } else {
            self.execute(cmd)
        };
        self.last_coalesce_key = Some(coalesce_key.to_string());
        res
    }

    /// Executes a command against `project` with full copy-on-write Undo capture.
    pub fn execute(&mut self, cmd: Command) -> Result<(), String> {
        let capture_undo = cmd.is_undoable() && self.active_transaction.is_none();
        let prev_snap = if capture_undo {
            self.last_coalesce_key = None;
            Some((cmd.label().to_string(), Arc::clone(&self.project)))
        } else {
            None
        };

        // Advance onboarding milestones when corresponding actions run
        match &cmd {
            Command::AddMediaAsset { .. } => self.onboarding.mark_done(0),
            Command::AddTimelineClip { .. } | Command::InsertClipAt { .. } | Command::OverwriteClipAt { .. } => {
                self.onboarding.mark_done(1)
            }
            Command::SplitClipAt { .. }
            | Command::TrimMoveClip { .. }
            | Command::RollEdit { .. }
            | Command::TrimCompToWorkArea { .. }
            | Command::PrecomposeLayers { .. }
            | Command::FreezeFrameClip { .. }
            | Command::TimeStretchClip { .. }
            | Command::SlipClip { .. }
            | Command::ExtractWorkArea { .. }
            | Command::LiftWorkArea { .. } => self.onboarding.mark_done(2),
            Command::AddEffect { .. } | Command::ApplyEffectPreset { .. } => self.onboarding.mark_done(3),
            Command::AddClipTransition { .. } => self.onboarding.mark_done(4),
            Command::AddLayer { layer, .. } if matches!(layer.kind, LayerKind::Text(_)) => {
                self.onboarding.mark_done(5);
            }
            Command::UpdateColorGrade { .. } | Command::UpdateColorNodeGraph { .. } => {
                self.onboarding.mark_done(6)
            }
            Command::SetTrackAudio { .. }
            | Command::UpdateTrackAudioFx { .. }
            | Command::SetAudioBus { .. }
            | Command::ApplyTrackAutoLoudnorm { .. }
            | Command::ApplyTrackAutoDuck { .. } => self.onboarding.mark_done(7),
            Command::EnqueueRenderJob(_) => self.onboarding.mark_done(8),
            _ => {}
        }

        let is_undoable = cmd.is_undoable();
        let proj_mut = Arc::make_mut(&mut self.project);
        let res = apply_command_to_project(proj_mut, cmd, &self.catalog);
        if let Err(err) = res {
            self.status_banner = format!("Action error: {err}");
            return Err(err);
        }

        if let Some((label, snapshot)) = prev_snap {
            if self.undo_stack.len() >= 128 {
                self.undo_stack.remove(0);
            }
            self.undo_stack.push(UndoEntry { label, snapshot });
            self.redo_stack.clear();
            self.dirty = true;
        } else if is_undoable {
            self.dirty = true;
        }
        self.media_cache.sync_from_project(&self.project);
        self.request_preview_refresh();
        Ok(())
    }

    pub fn undo(&mut self) -> bool {
        self.commit_transaction();
        if let Some(prev) = self.undo_stack.pop() {
            self.redo_stack.push(UndoEntry {
                label: prev.label.clone(),
                snapshot: Arc::clone(&self.project),
            });
            self.project = prev.snapshot;
            self.media_cache.sync_from_project(&self.project);
            self.dirty = true;
            self.status_banner = format!("Undid: {}", prev.label);
            self.request_preview_refresh();
            return true;
        }
        false
    }

    pub fn redo(&mut self) -> bool {
        if let Some(next) = self.redo_stack.pop() {
            self.undo_stack.push(UndoEntry {
                label: next.label.clone(),
                snapshot: Arc::clone(&self.project),
            });
            self.project = next.snapshot;
            self.media_cache.sync_from_project(&self.project);
            self.dirty = true;
            self.status_banner = format!("Redid: {}", next.label);
            self.request_preview_refresh();
            return true;
        }
        false
    }

    pub fn set_source_asset(&mut self, asset_id: String) {
        let dur = self
            .project
            .find_asset(&asset_id)
            .map(|a| a.duration)
            .unwrap_or(Tick::from_seconds(5.0));
        self.source_asset_id = Some(asset_id);
        self.source_in_tick = Tick::ZERO;
        self.source_out_tick = Some(dur);
        self.source_playhead_tick = Tick::ZERO;
        self.refresh_source_monitor_frame();
    }

    pub fn refresh_source_monitor_frame(&mut self) {
        if let Some(aid) = &self.source_asset_id {
            self.source_preview = self
                .media_cache
                .fetch_frame(aid, self.source_playhead_tick.to_seconds(), 480, 270)
                .map(Arc::new);
        } else {
            self.source_preview = None;
        }
    }

    pub fn can_undo(&self) -> Option<&str> {
        self.undo_stack.last().map(|u| u.label.as_str())
    }

    pub fn can_redo(&self) -> Option<&str> {
        self.redo_stack.last().map(|u| u.label.as_str())
    }

    pub fn request_preview_refresh(&mut self) {
        let id = self.next_preview_id;
        self.next_preview_id += 1;
        self.last_preview_sent_id = id;
        let target = self.active_preview_target();
        let opts = RenderOptions {
            quality_scale: self.quality_scale,
            gpu: self.gpu.clone(),
            camera_view: self.camera_view,
            enable_motion_blur: !self.is_playing,
            force_wireframe_3d: self.wireframe_3d,
            render_guides: self.render_guides,
        };
        self.workers.request_preview(
            id,
            Arc::clone(&self.project),
            target,
            self.project.playhead,
            opts,
            self.split_before_after,
        );
    }

    /// Blocking media import helper (for synchronous test or immediate workflows); UI normally uses `workers.request_import`.
    pub fn import_media_blocking(&mut self, path: &Path) -> Result<String, String> {
        let id = Arc::make_mut(&mut self.project).alloc_id("ast");
        let mut asset = import_media_asset(path, id.clone()).map_err(|e| e.to_string())?;
        if let Ok(thumb) = decode_video_frame(path, 0.25, 240, 135) {
            self.media_cache.store_thumbnail(id.clone(), thumb);
        }
        if asset.has_audio {
            if let Ok(pcm) = decode_audio_f32(path, 48_000, 2) {
                asset.waveform_peaks = compute_waveform_peaks(&pcm, 2, 160);
                self.media_cache.store_audio(
                    id.clone(),
                    prism_audio::DecodedAudioBuffer {
                        samples: Arc::new(pcm),
                        channels: 2,
                        sample_rate: 48_000,
                    },
                );
            }
        }
        self.execute(Command::AddMediaAsset { asset })?;
        self.selected_asset_id = Some(id.clone());
        Ok(id)
    }

    pub fn enqueue_media_import_async(&mut self, path: PathBuf) {
        let id = Arc::make_mut(&mut self.project).alloc_id("ast");
        self.workers.request_import(path, id);
        self.status_banner = "Importing media in background...".into();
    }

    pub fn save_project_to(&mut self, path: &Path) -> Result<(), String> {
        save_project_atomic(&self.project, path).map_err(|e| e.to_string())?;
        self.project_path = Some(path.to_path_buf());
        self.dirty = false;
        // Remove stale autosave once cleanly saved
        let auto = autosave_path_for(path);
        if auto.exists() {
            let _ = std::fs::remove_file(auto);
        }
        self.status_banner = format!("Saved {}", path.display());
        Ok(())
    }

    pub fn open_project_from(&mut self, path: &Path, prefer_recovery: bool) -> Result<(), String> {
        let target = if prefer_recovery {
            check_autosave_newer(path).unwrap_or_else(|| path.to_path_buf())
        } else {
            path.to_path_buf()
        };
        let mut proj = load_project(&target).map_err(|e| e.to_string())?;
        proj.refresh_media_status(path.parent());
        self.project = Arc::new(proj);
        self.project_path = Some(path.to_path_buf());
        self.dirty = target != path;
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.media_cache.clear_frames();
        self.media_cache.sync_from_project(&self.project);
        self.status_banner = format!("Opened {}", path.display());
        self.request_preview_refresh();
        Ok(())
    }

    /// Periodic UI tick: advances real-time playback, audio mix meters/cpal output, background worker events, and autosave.
    pub fn tick_frame(&mut self) {
        // 1. Drain worker events
        for ev in self.workers.poll_events() {
            match ev {
                WorkerEvent::PreviewReady { request_id, frame, before_frame, scopes, .. } => {
                    if request_id >= self.last_preview_received_id {
                        self.last_preview_received_id = request_id;
                        self.latest_preview = Some(frame);
                        self.latest_before_preview = before_frame;
                        self.latest_scopes = scopes;
                    }
                }
                WorkerEvent::MediaImported { asset, .. } => {
                    let name = asset.name.clone();
                    let id = asset.id.clone();
                    let _ = self.execute(Command::AddMediaAsset { asset });
                    self.selected_asset_id = Some(id);
                    self.status_banner = format!("Imported {name}");
                }
                WorkerEvent::MediaImportFailed { path, error } => {
                    self.status_banner = format!("Import failed ({}): {error}", path.display());
                }
                WorkerEvent::ProxyGenerated { asset_id, proxy_path } => {
                    let p = Arc::make_mut(&mut self.project);
                    if let Some(a) = p.assets.iter_mut().find(|a| a.id == asset_id) {
                        a.proxy_path = Some(proxy_path);
                    }
                    p.refresh_media_status(None);
                    self.media_cache.sync_from_project(&self.project);
                    self.status_banner = "Proxy media generated".into();
                }
                WorkerEvent::ExportProgress { job_id, progress, frame_idx, total_frames } => {
                    let p = Arc::make_mut(&mut self.project);
                    if let Some(j) = p.render_queue.iter_mut().find(|j| j.id == job_id) {
                        j.status = RenderJobStatus::Rendering { progress };
                    }
                    self.status_banner = format!("Rendering frame {frame_idx}/{total_frames}...");
                }
                WorkerEvent::ExportFinished { job_id, output_path, probe, error } => {
                    let p = Arc::make_mut(&mut self.project);
                    if let Some(j) = p.render_queue.iter_mut().find(|j| j.id == job_id) {
                        j.status = match &error {
                            Some(e) => RenderJobStatus::Failed(e.clone()),
                            None => RenderJobStatus::Completed,
                        };
                    }
                    if let Some(pr) = probe {
                        self.export_probes.insert(job_id, pr);
                    }
                    self.status_banner = match error {
                        Some(e) => format!("Export failed: {e}"),
                        None => format!("Export completed: {}", output_path.display()),
                    };
                }
            }
        }

        // 2. Real-time playback & audio mixer window
        if self.is_playing {
            let now = Instant::now();
            let dt = (now - self.last_playback_tick).as_secs_f64().clamp(0.0, 0.25);
            if dt >= 0.015 {
                self.last_playback_tick = now;
                let dur = if matches!(self.active_tab, WorkspaceTab::Motion | WorkspaceTab::Scene3D) {
                    self.project
                        .active_comp_id
                        .as_ref()
                        .and_then(|id| self.project.find_comp(id))
                        .map(|c| c.duration.to_seconds())
                        .unwrap_or(10.0)
                        .max(0.5)
                } else {
                    self.project
                        .active_sequence_id
                        .as_ref()
                        .and_then(|id| self.project.find_sequence(id))
                        .map(|s| s.duration.to_seconds())
                        .unwrap_or(10.0)
                        .max(0.5)
                };
                let mut next_t = self.project.playhead.to_seconds() + dt;
                if next_t >= dur {
                    next_t = 0.0;
                    self.last_audio_feed_sec = -1.0;
                    if let Some(ap) = &self.audio_player {
                        ap.clear();
                    }
                }
                let p_mut = Arc::make_mut(&mut self.project);
                p_mut.playhead = Tick::from_seconds(next_t);
                // Backpressure: only queue next preview frame when worker has caught up
                if self.last_preview_sent_id <= self.last_preview_received_id + 1 {
                    self.request_preview_refresh();
                }

                // Feed 100ms audio slice when crossing boundary
                if self.last_audio_feed_sec < 0.0 || next_t - self.last_audio_feed_sec >= 0.08 {
                    self.last_audio_feed_sec = next_t;
                    if let Some(sid) = &self.project.active_sequence_id {
                        if let Some(seq) = self.project.find_sequence(sid) {
                            let mix = mix_project_sequence_window(
                                &self.project,
                                seq,
                                &self.media_cache.snapshot_audio_map(),
                                Tick::from_seconds(next_t),
                                Tick::from_seconds(0.1),
                                48_000,
                            );
                            self.track_meters = mix.track_meters;
                            self.bus_meters = mix.bus_meters;
                            self.master_meter = mix.master_meter;
                            self.master_loudness = mix.master_loudness;
                            if let Some(ap) = &self.audio_player {
                                ap.push_stereo(&mix.interleaved_stereo);
                            }
                        }
                    }
                }
            }
        } else {
            self.last_playback_tick = Instant::now();
        }

        // 3. Periodic atomic autosave every 30s when dirty
        if self.dirty && self.last_autosave.elapsed().as_secs() >= 30 {
            self.last_autosave = Instant::now();
            if let Some(p) = &self.project_path {
                let _ = save_project_atomic(&self.project, &autosave_path_for(p));
            }
        }
    }

    pub fn toggle_play(&mut self) {
        self.is_playing = !self.is_playing;
        self.last_playback_tick = Instant::now();
        if !self.is_playing {
            if let Some(ap) = &self.audio_player {
                ap.clear();
            }
        }
        self.request_preview_refresh();
    }

    pub fn step_frames(&mut self, delta: i64) {
        self.is_playing = false;
        let fps = self.project.fps.as_f64().max(1.0);
        let cur = self.project.playhead.to_seconds();
        let next = (cur + delta as f64 / fps).max(0.0);
        let _ = self.execute(Command::SetPlayhead(Tick::from_seconds(next)));
    }

    pub fn start_next_queued_export(&mut self) {
        if let Some(job) = self
            .project
            .render_queue
            .iter()
            .find(|j| j.status == RenderJobStatus::Queued)
            .cloned()
        {
            self.workers.request_export(job, Arc::clone(&self.project));
        }
    }

    pub fn active_sequence(&self) -> Option<&Sequence> {
        self.project
            .active_sequence_id
            .as_deref()
            .and_then(|id| self.project.find_sequence(id))
    }

    pub fn active_comp(&self) -> Option<&Composition> {
        self.project
            .active_comp_id
            .as_deref()
            .and_then(|id| self.project.find_comp(id))
    }

    fn set_active_work_area_bound(&mut self, is_in: bool) -> Result<(), String> {
        let playhead = self.project.playhead;
        match self.active_preview_target() {
            PreviewTarget::Composition(comp_id) => {
                let comp = self.project.find_comp(&comp_id).ok_or("comp not found")?;
                let work_in = if is_in { Some(playhead) } else { comp.work_in };
                let work_out = if is_in { comp.work_out } else { Some(playhead) };
                self.execute(Command::SetWorkArea {
                    comp_id: Some(comp_id),
                    sequence_id: None,
                    work_in,
                    work_out,
                })
            }
            PreviewTarget::Sequence(sequence_id) => {
                let seq = self.project.find_sequence(&sequence_id).ok_or("sequence not found")?;
                let work_in = if is_in { Some(playhead) } else { seq.work_in };
                let work_out = if is_in { seq.work_out } else { Some(playhead) };
                self.execute(Command::SetWorkArea {
                    comp_id: None,
                    sequence_id: Some(sequence_id),
                    work_in,
                    work_out,
                })
            }
            PreviewTarget::NodeGraph(_) => Err("work area does not apply to node graphs".into()),
        }
    }

    pub fn set_active_work_in_at_playhead(&mut self) -> Result<(), String> {
        self.set_active_work_area_bound(true)
    }

    pub fn set_active_work_out_at_playhead(&mut self) -> Result<(), String> {
        self.set_active_work_area_bound(false)
    }

    pub fn add_marker_at_playhead(
        &mut self,
        label: impl Into<String>,
        color: [u8; 3],
    ) -> Result<String, String> {
        let seq_id = self
            .project
            .active_sequence_id
            .clone()
            .ok_or("no active sequence")?;
        let marker_id = Arc::make_mut(&mut self.project).alloc_id("mrk");
        let tick = self.project.playhead;
        self.execute(Command::AddMarker {
            sequence_id: seq_id,
            clip_id: None,
            marker: Marker {
                id: marker_id.clone(),
                tick,
                label: label.into(),
                color,
                notes: String::new(),
            },
        })?;
        Ok(marker_id)
    }

    pub fn freeze_selected_clip_at_playhead(&mut self) -> Result<(), String> {
        let sequence_id = self
            .project
            .active_sequence_id
            .clone()
            .ok_or("no active sequence")?;
        let (track_id, clip_id) = self
            .selected_clip
            .clone()
            .ok_or("no clip selected")?;
        let at_tick = self.project.playhead;
        self.execute(Command::FreezeFrameClip {
            sequence_id,
            track_id,
            clip_id,
            at_tick,
        })
    }

    pub fn precompose_selected_layer(&mut self, new_comp_name: impl Into<String>) -> Result<(), String> {
        let comp_id = self
            .project
            .active_comp_id
            .clone()
            .ok_or("no active composition")?;
        let layer_id = self
            .selected_layer_id
            .clone()
            .ok_or("no layer selected")?;
        self.execute(Command::PrecomposeLayers {
            comp_id,
            layer_ids: vec![layer_id],
            new_comp_name: new_comp_name.into(),
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkspaceLayoutPrefs {
    pub active_tab: WorkspaceTab,
    pub workspace_mode: WorkspaceMode,
    pub dark_theme: bool,
    pub quality_scale: f32,
    pub render_guides: bool,
    pub timeline_zoom: f32,
    pub snap_enabled: bool,
    pub recent_projects: Vec<PathBuf>,
}

impl Default for WorkspaceLayoutPrefs {
    fn default() -> Self {
        Self {
            active_tab: WorkspaceTab::Edit,
            workspace_mode: WorkspaceMode::Beginner,
            dark_theme: true,
            quality_scale: 0.5,
            render_guides: true,
            timeline_zoom: 90.0,
            snap_enabled: true,
            recent_projects: Vec::new(),
        }
    }
}

impl WorkspaceLayoutPrefs {
    pub fn prefs_path() -> PathBuf {
        if let Some(local) = std::env::var_os("LOCALAPPDATA").or_else(|| std::env::var_os("HOME")) {
            PathBuf::from(local).join("PrismCutStudio").join("workspace_layout.json")
        } else {
            std::env::temp_dir().join("prismcut_workspace_layout.json")
        }
    }

    pub fn load_default() -> Self {
        let p = Self::prefs_path();
        if let Ok(txt) = std::fs::read_to_string(&p) {
            if let Ok(parsed) = serde_json::from_str::<Self>(&txt) {
                return parsed;
            }
        }
        Self::default()
    }

    pub fn save_default(&self) {
        let p = Self::prefs_path();
        if let Some(parent) = p.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(json) = serde_json::to_string_pretty(self) {
            let _ = std::fs::write(p, json);
        }
    }

    pub fn push_recent(&mut self, path: &Path) {
        let pb = path.to_path_buf();
        self.recent_projects.retain(|x| x != &pb);
        self.recent_projects.insert(0, pb);
        self.recent_projects.truncate(10);
    }
}

