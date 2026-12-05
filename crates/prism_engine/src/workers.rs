//! Background Async Worker Threads for Responsive Desktop UI:
//! - Preview & Scopes Worker (evaluates sequences, compositions, and VFX node graphs)
//! - Media Import, Thumbnail, Waveform & Proxy Generation Worker
//! - Export Render Queue Worker (frames + audio WAV mix -> `FfmpegVideoWriter` + `ffprobe` check)

use crate::media_cache::SharedMediaCache;
use prism_color::{compute_scopes, PixelBuffer, ScopesData};
use prism_gpu::GpuContext;
use prism_media::{
    compute_waveform_peaks, decode_audio_f32, decode_video_frame, ffprobe_inspect,
    generate_proxy_clip, import_media_asset, write_wav_pcm16, FfmpegVideoWriter, ProbeInfo,
};
use prism_project::{
    ClipSource, ExportCodec, ExportTarget, LayerKind, LayerStyles, MediaAsset, MediaKind, Project,
    RenderJob, VfxNodeKind,
};
use prism_render::{
    evaluate_composition, evaluate_node_graph, evaluate_sequence, resample_buffer,
    CameraViewPreset, RenderOptions,
};
use prism_time::Tick;
use serde::Serialize;
use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;

/// Default memory budget for rendered preview frames (`128 MB`), leaving headroom within the 256 MB RAM/VRAM discipline.
pub const DEFAULT_PRE_RENDER_CACHE_BYTES: usize = 128 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SegmentCacheKey {
    pub target_id: String,
    pub tick_0: i64,
    pub width: u32,
    pub height: u32,
    pub revision_hash: u64,
}

impl SegmentCacheKey {
    pub fn new(
        target_id: impl Into<String>,
        tick: Tick,
        width: u32,
        height: u32,
        revision_hash: u64,
    ) -> Self {
        Self {
            target_id: target_id.into(),
            tick_0: tick.0,
            width,
            height,
            revision_hash,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SegmentCacheStats {
    pub entries: usize,
    pub used_bytes: usize,
    pub max_bytes: usize,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

struct SegmentLruNode {
    key: SegmentCacheKey,
    bytes: usize,
    frame: Arc<PixelBuffer>,
    prev: Option<usize>,
    next: Option<usize>,
}

/// CapCut-inspired background segment pre-render LRU cache (`SegmentPreRenderCacheManager`).
/// Keyed by `(target_id, tick.0, width, height, revision_hash)` with a strict byte budget.
pub struct SegmentPreRenderCache {
    max_bytes: usize,
    used_bytes: usize,
    nodes: Vec<Option<SegmentLruNode>>,
    free_slots: Vec<usize>,
    index: HashMap<SegmentCacheKey, usize>,
    head: Option<usize>,
    tail: Option<usize>,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl Default for SegmentPreRenderCache {
    fn default() -> Self {
        Self::new(DEFAULT_PRE_RENDER_CACHE_BYTES)
    }
}

impl SegmentPreRenderCache {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            used_bytes: 0,
            nodes: Vec::new(),
            free_slots: Vec::new(),
            index: HashMap::new(),
            head: None,
            tail: None,
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.index.len()
    }

    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    pub fn stats(&self) -> SegmentCacheStats {
        SegmentCacheStats {
            entries: self.index.len(),
            used_bytes: self.used_bytes,
            max_bytes: self.max_bytes,
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
        }
    }

    pub fn invalidate_all(&mut self) {
        self.nodes.clear();
        self.free_slots.clear();
        self.index.clear();
        self.head = None;
        self.tail = None;
        self.used_bytes = 0;
    }

    fn unlink(&mut self, idx: usize) {
        let (prev, next) = match &self.nodes[idx] {
            Some(n) => (n.prev, n.next),
            None => return,
        };
        if let Some(p) = prev {
            if let Some(pn) = self.nodes[p].as_mut() {
                pn.next = next;
            }
        } else {
            self.head = next;
        }
        if let Some(n) = next {
            if let Some(nn) = self.nodes[n].as_mut() {
                nn.prev = prev;
            }
        } else {
            self.tail = prev;
        }
        if let Some(cur) = self.nodes[idx].as_mut() {
            cur.prev = None;
            cur.next = None;
        }
    }

    fn push_tail(&mut self, idx: usize) {
        let old_tail = self.tail;
        if let Some(cur) = self.nodes[idx].as_mut() {
            cur.prev = old_tail;
            cur.next = None;
        }
        if let Some(ot) = old_tail {
            if let Some(tn) = self.nodes[ot].as_mut() {
                tn.next = Some(idx);
            }
        } else {
            self.head = Some(idx);
        }
        self.tail = Some(idx);
    }

    fn remove_slot(&mut self, idx: usize) {
        self.unlink(idx);
        if let Some(node) = self.nodes[idx].take() {
            self.used_bytes = self.used_bytes.saturating_sub(node.bytes);
            self.index.remove(&node.key);
            self.free_slots.push(idx);
        }
    }

    pub fn get(&mut self, key: &SegmentCacheKey) -> Option<Arc<PixelBuffer>> {
        let idx = match self.index.get(key).copied() {
            Some(i) => i,
            None => {
                self.misses += 1;
                return None;
            }
        };
        self.unlink(idx);
        self.push_tail(idx);
        self.hits += 1;
        self.nodes[idx].as_ref().map(|n| Arc::clone(&n.frame))
    }

    pub fn insert(&mut self, key: SegmentCacheKey, frame: Arc<PixelBuffer>) {
        let bytes = frame.data.len().saturating_mul(std::mem::size_of::<[f32; 4]>());
        if let Some(existing_idx) = self.index.get(&key).copied() {
            self.remove_slot(existing_idx);
        }
        if self.max_bytes == 0 || bytes > self.max_bytes {
            return;
        }
        while self.used_bytes.saturating_add(bytes) > self.max_bytes {
            let Some(oldest) = self.head else {
                break;
            };
            self.remove_slot(oldest);
            self.evictions += 1;
        }
        let slot = if let Some(free) = self.free_slots.pop() {
            self.nodes[free] = Some(SegmentLruNode {
                key: key.clone(),
                bytes,
                frame,
                prev: None,
                next: None,
            });
            free
        } else {
            let free = self.nodes.len();
            self.nodes.push(Some(SegmentLruNode {
                key: key.clone(),
                bytes,
                frame,
                prev: None,
                next: None,
            }));
            free
        };
        self.used_bytes += bytes;
        self.index.insert(key, slot);
        self.push_tail(slot);
    }
}

struct Fnv1aHasher {
    state: u64,
}

impl Fnv1aHasher {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0100_0000_01b3;

    fn new() -> Self {
        Self {
            state: Self::OFFSET_BASIS,
        }
    }

    #[inline]
    fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.state ^= b as u64;
            self.state = self.state.wrapping_mul(Self::PRIME);
        }
    }

    #[inline]
    fn write_u8(&mut self, v: u8) {
        self.write_bytes(&[v]);
    }

    #[inline]
    fn write_u32(&mut self, v: u32) {
        self.write_bytes(&v.to_le_bytes());
    }

    #[inline]
    fn write_str(&mut self, s: &str) {
        self.write_u32(s.len() as u32);
        self.write_bytes(s.as_bytes());
    }

    fn hash_serde<T: Serialize + ?Sized>(&mut self, value: &T) {
        let _ = serde_json::to_writer(&mut *self, value);
        self.write_u8(0xff);
    }

    fn finish(self) -> u64 {
        self.state
    }
}

impl Write for Fnv1aHasher {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.write_bytes(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn target_cache_id(target: &PreviewTarget) -> String {
    match target {
        PreviewTarget::Sequence(id) => format!("seq:{id}"),
        PreviewTarget::Composition(id) => format!("comp:{id}"),
        PreviewTarget::NodeGraph(id) => format!("graph:{id}"),
    }
}

fn compute_target_dimensions(
    project: &Project,
    target: &PreviewTarget,
    options: &RenderOptions,
) -> (u32, u32) {
    let q = options.quality_scale.clamp(0.1, 1.0);
    let scaled = |w: u32, h: u32| {
        (
            ((w as f32 * q).round() as u32).max(2),
            ((h as f32 * q).round() as u32).max(2),
        )
    };
    match target {
        PreviewTarget::Sequence(id) => project
            .find_sequence(id)
            .map(|s| scaled(s.width, s.height))
            .unwrap_or((1, 1)),
        PreviewTarget::Composition(id) => project
            .find_comp(id)
            .map(|c| scaled(c.width, c.height))
            .unwrap_or((1, 1)),
        PreviewTarget::NodeGraph(id) => project
            .find_graph(id)
            .map(|g| {
                if g.topological_order().is_ok() {
                    scaled(g.width, g.height)
                } else {
                    (g.width.max(1), g.height.max(1))
                }
            })
            .unwrap_or((1, 1)),
    }
}

/// Computes a deterministic, playhead-independent revision hash for `target` and `options`.
/// Any edit to active timeline clips, composition layers, effects, grades, transforms,
/// masks, roto/color-node graphs, LUT/color pipeline settings, or preview quality changes the hash.
pub fn compute_target_revision_hash(
    project: &Project,
    target: &PreviewTarget,
    options: &RenderOptions,
    use_proxies: bool,
    is_before: bool,
) -> u64 {
    let mut h = Fnv1aHasher::new();
    h.write_u8(if is_before { 1 } else { 0 });

    match target {
        PreviewTarget::Sequence(id) => {
            h.write_u8(1);
            h.write_str(id);
            if let Some(seq) = project.find_sequence(id) {
                h.hash_serde(seq);
                let has_comp = seq.tracks.iter().any(|t| {
                    t.clips
                        .iter()
                        .any(|c| matches!(c.source, ClipSource::Composition { .. }))
                });
                let has_compound = seq.tracks.iter().any(|t| {
                    t.clips
                        .iter()
                        .any(|c| matches!(c.source, ClipSource::Compound { .. }))
                });
                if has_comp {
                    h.hash_serde(&project.compositions);
                }
                if has_compound {
                    h.hash_serde(&project.sequences);
                }
            }
        }
        PreviewTarget::Composition(id) => {
            h.write_u8(2);
            h.write_str(id);
            if let Some(comp) = project.find_comp(id) {
                h.hash_serde(comp);
                let has_precomp = comp
                    .layers
                    .iter()
                    .any(|l| matches!(l.kind, LayerKind::Precomp { .. }));
                if has_precomp {
                    h.hash_serde(&project.compositions);
                }
            }
        }
        PreviewTarget::NodeGraph(id) => {
            h.write_u8(3);
            h.write_str(id);
            h.hash_serde(&project.fps);
            if let Some(graph) = project.find_graph(id) {
                h.hash_serde(graph);
                let has_comp_in = graph
                    .nodes
                    .iter()
                    .any(|n| matches!(n.kind, VfxNodeKind::CompIn { .. }));
                if has_comp_in {
                    h.hash_serde(&project.compositions);
                }
            }
        }
    }

    h.hash_serde(&project.assets);
    h.hash_serde(&project.color_pipeline);
    h.hash_serde(&project.roto_layers);
    h.hash_serde(&project.planar_tracks);
    h.hash_serde(&project.color_nodes);
    h.hash_serde(&project.media_ext);
    h.hash_serde(&project.clip_ext);
    h.hash_serde(&project.layer_ext);
    h.hash_serde(&project.track_ext);

    h.write_u32(options.quality_scale.clamp(0.1, 1.0).to_bits());
    let cam_tag = match options.camera_view {
        CameraViewPreset::ActiveCamera => 0,
        CameraViewPreset::Perspective => 1,
        CameraViewPreset::Front => 2,
        CameraViewPreset::Top => 3,
        CameraViewPreset::Left => 4,
    };
    h.write_u8(cam_tag);
    h.write_u8(options.enable_motion_blur as u8);
    h.write_u8(options.force_wireframe_3d as u8);
    h.write_u8(options.render_guides as u8);
    h.write_u8(use_proxies as u8);

    h.finish()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PreviewTarget {
    Sequence(String),
    Composition(String),
    NodeGraph(String),
}

pub enum WorkerCommand {
    RenderPreview {
        request_id: u64,
        project: Arc<Project>,
        target: PreviewTarget,
        tick: Tick,
        options: RenderOptions,
        include_before: bool,
    },
    ImportMedia {
        path: PathBuf,
        asset_id: String,
    },
    GenerateProxy {
        asset_id: String,
        src_path: PathBuf,
        out_mp4: PathBuf,
    },
    RunExportJob {
        job: RenderJob,
        project: Arc<Project>,
        cancel_flag: Arc<AtomicBool>,
    },
}

pub enum WorkerEvent {
    PreviewReady {
        request_id: u64,
        tick: Tick,
        frame: Arc<PixelBuffer>,
        before_frame: Option<Arc<PixelBuffer>>,
        scopes: ScopesData,
    },
    MediaImported {
        asset: MediaAsset,
        thumbnail: Option<Arc<PixelBuffer>>,
    },
    MediaImportFailed {
        path: PathBuf,
        error: String,
    },
    ProxyGenerated {
        asset_id: String,
        proxy_path: PathBuf,
    },
    ExportProgress {
        job_id: String,
        progress: f32,
        frame_idx: u32,
        total_frames: u32,
    },
    ExportFinished {
        job_id: String,
        output_path: PathBuf,
        probe: Option<ProbeInfo>,
        error: Option<String>,
    },
}

pub struct WorkerHub {
    preview_tx: mpsc::Sender<WorkerCommand>,
    media_tx: mpsc::Sender<WorkerCommand>,
    export_tx: mpsc::Sender<WorkerCommand>,
    event_rx: mpsc::Receiver<WorkerEvent>,
    pub export_cancel: Arc<AtomicBool>,
    pre_render_cache: Arc<Mutex<SegmentPreRenderCache>>,
}

impl WorkerHub {
    pub fn spawn(cache: Arc<SharedMediaCache>) -> Self {
        let (event_tx, event_rx) = mpsc::channel();
        let (preview_tx, preview_rx) = mpsc::channel::<WorkerCommand>();
        let (media_tx, media_rx) = mpsc::channel::<WorkerCommand>();
        let (export_tx, export_rx) = mpsc::channel::<WorkerCommand>();
        let export_cancel = Arc::new(AtomicBool::new(false));
        let pre_render_cache = Arc::new(Mutex::new(SegmentPreRenderCache::default()));

        // 1. Preview thread (coalesces queued RenderPreview messages so fast scrubbing never stalls)
        {
            let tx = event_tx.clone();
            let c = Arc::clone(&cache);
            let pre_cache = Arc::clone(&pre_render_cache);
            thread::Builder::new()
                .name("prism-preview".into())
                .spawn(move || {
                    while let Ok(mut cmd) = preview_rx.recv() {
                        // Drain stale queued preview requests, keeping only the latest
                        while let Ok(newer) = preview_rx.try_recv() {
                            cmd = newer;
                        }
                        if let WorkerCommand::RenderPreview {
                            request_id,
                            project,
                            target,
                            tick,
                            options,
                            include_before,
                        } = cmd
                        {
                            let eval_target = |proj: &Project, tgt: &PreviewTarget| match tgt {
                                PreviewTarget::Sequence(id) => {
                                    evaluate_sequence(proj, id, tick, c.as_ref(), &options)
                                }
                                PreviewTarget::Composition(id) => evaluate_composition(
                                    proj,
                                    id,
                                    tick,
                                    c.as_ref(),
                                    &options,
                                    0,
                                ),
                                PreviewTarget::NodeGraph(id) => {
                                    evaluate_node_graph(proj, id, tick, c.as_ref(), &options)
                                }
                            };
                            let use_proxies = c.use_proxies.load(Ordering::Relaxed);
                            let target_id = target_cache_id(&target);
                            let (rw, rh) = compute_target_dimensions(&project, &target, &options);

                            let rev_hash = compute_target_revision_hash(
                                &project,
                                &target,
                                &options,
                                use_proxies,
                                false,
                            );
                            let cache_key =
                                SegmentCacheKey::new(target_id.clone(), tick, rw, rh, rev_hash);
                            let cached_frame = pre_cache
                                .lock()
                                .ok()
                                .and_then(|mut guard| guard.get(&cache_key));
                            let frame = if let Some(hit) = cached_frame {
                                hit
                            } else {
                                let rendered = Arc::new(eval_target(&project, &target));
                                let insert_key = SegmentCacheKey::new(
                                    target_id.clone(),
                                    tick,
                                    rendered.width,
                                    rendered.height,
                                    rev_hash,
                                );
                                if let Ok(mut guard) = pre_cache.lock() {
                                    guard.insert(insert_key, Arc::clone(&rendered));
                                }
                                rendered
                            };

                            let before_frame = if include_before {
                                let before_hash = compute_target_revision_hash(
                                    &project,
                                    &target,
                                    &options,
                                    use_proxies,
                                    true,
                                );
                                let before_key = SegmentCacheKey::new(
                                    target_id,
                                    tick,
                                    rw,
                                    rh,
                                    before_hash,
                                );
                                let cached_before = pre_cache
                                    .lock()
                                    .ok()
                                    .and_then(|mut guard| guard.get(&before_key));
                                if let Some(hit) = cached_before {
                                    Some(hit)
                                } else {
                                    let raw_proj = strip_fx_and_grade(&project);
                                    let raw_rendered = Arc::new(eval_target(&raw_proj, &target));
                                    let insert_before_key = SegmentCacheKey::new(
                                        before_key.target_id,
                                        tick,
                                        raw_rendered.width,
                                        raw_rendered.height,
                                        before_hash,
                                    );
                                    if let Ok(mut guard) = pre_cache.lock() {
                                        guard.insert(insert_before_key, Arc::clone(&raw_rendered));
                                    }
                                    Some(raw_rendered)
                                }
                            } else {
                                None
                            };

                            let scopes = compute_scopes(&frame);
                            let _ = tx.send(WorkerEvent::PreviewReady {
                                request_id,
                                tick,
                                frame,
                                before_frame,
                                scopes,
                            });
                        }
                    }
                })
                .ok();
        }

        // 2. Media import & proxy thread
        {
            let tx = event_tx.clone();
            let c = Arc::clone(&cache);
            thread::Builder::new()
                .name("prism-media".into())
                .spawn(move || {
                    while let Ok(cmd) = media_rx.recv() {
                        match cmd {
                            WorkerCommand::ImportMedia { path, asset_id } => {
                                match import_media_asset(&path, asset_id.clone()) {
                                    Ok(mut asset) => {
                                        let thumb = if matches!(
                                            asset.kind,
                                            MediaKind::Video | MediaKind::Image
                                        ) {
                                            decode_video_frame(&path, 0.25, 240, 135).ok().map(|b| {
                                                c.store_thumbnail(asset_id.clone(), b.clone());
                                                Arc::new(b)
                                            })
                                        } else {
                                            None
                                        };
                                        if asset.has_audio {
                                            if let Ok(pcm) = decode_audio_f32(&path, 48_000, 2) {
                                                asset.waveform_peaks =
                                                    compute_waveform_peaks(&pcm, 2, 160);
                                                c.store_audio(
                                                    asset_id,
                                                    prism_audio::DecodedAudioBuffer {
                                                        samples: Arc::new(pcm),
                                                        channels: 2,
                                                        sample_rate: 48_000,
                                                    },
                                                );
                                            }
                                        }
                                        let _ = tx.send(WorkerEvent::MediaImported {
                                            asset,
                                            thumbnail: thumb,
                                        });
                                    }
                                    Err(err) => {
                                        let _ = tx.send(WorkerEvent::MediaImportFailed {
                                            path,
                                            error: err.to_string(),
                                        });
                                    }
                                }
                            }
                            WorkerCommand::GenerateProxy {
                                asset_id,
                                src_path,
                                out_mp4,
                            } => {
                                if generate_proxy_clip(&src_path, &out_mp4, 480).is_ok() {
                                    let _ = tx.send(WorkerEvent::ProxyGenerated {
                                        asset_id,
                                        proxy_path: out_mp4,
                                    });
                                }
                            }
                            _ => {}
                        }
                    }
                })
                .ok();
        }

        // 3. Dedicated Export Render Queue thread
        {
            let tx = event_tx;
            let c = cache;
            thread::Builder::new()
                .name("prism-export".into())
                .spawn(move || {
                    let export_gpu = prism_gpu::GpuContext::new_headless().ok().map(Arc::new);
                    while let Ok(cmd) = export_rx.recv() {
                        if let WorkerCommand::RunExportJob {
                            job,
                            project,
                            cancel_flag,
                        } = cmd
                        {
                            let res = execute_export_job_blocking(
                                &project,
                                &job,
                                c.as_ref(),
                                export_gpu.clone(),
                                cancel_flag.as_ref(),
                                |frame_idx, total_frames| {
                                    let _ = tx.send(WorkerEvent::ExportProgress {
                                        job_id: job.id.clone(),
                                        progress: frame_idx as f32 / total_frames.max(1) as f32,
                                        frame_idx,
                                        total_frames,
                                    });
                                },
                            );
                            match res {
                                Ok((actual_path, probe)) => {
                                    let _ = tx.send(WorkerEvent::ExportFinished {
                                        job_id: job.id,
                                        output_path: actual_path,
                                        probe,
                                        error: None,
                                    });
                                }
                                Err(err) => {
                                    let _ = tx.send(WorkerEvent::ExportFinished {
                                        job_id: job.id,
                                        output_path: job.output_path,
                                        probe: None,
                                        error: Some(err),
                                    });
                                }
                            }
                        }
                    }
                })
                .ok();
        }

        Self {
            preview_tx,
            media_tx,
            export_tx,
            event_rx,
            export_cancel,
            pre_render_cache,
        }
    }

    pub fn pre_render_cache_stats(&self) -> SegmentCacheStats {
        self.pre_render_cache
            .lock()
            .map(|c| c.stats())
            .unwrap_or_default()
    }

    pub fn invalidate_pre_render_cache(&self) {
        if let Ok(mut c) = self.pre_render_cache.lock() {
            c.invalidate_all();
        }
    }

    pub fn request_preview(
        &self,
        request_id: u64,
        project: Arc<Project>,
        target: PreviewTarget,
        tick: Tick,
        options: RenderOptions,
        include_before: bool,
    ) {
        let _ = self.preview_tx.send(WorkerCommand::RenderPreview {
            request_id,
            project,
            target,
            tick,
            options,
            include_before,
        });
    }

    pub fn request_import(&self, path: PathBuf, asset_id: String) {
        let _ = self
            .media_tx
            .send(WorkerCommand::ImportMedia { path, asset_id });
    }

    pub fn request_proxy(&self, asset_id: String, src_path: PathBuf, out_mp4: PathBuf) {
        let _ = self.media_tx.send(WorkerCommand::GenerateProxy {
            asset_id,
            src_path,
            out_mp4,
        });
    }

    pub fn request_export(&self, job: RenderJob, project: Arc<Project>) {
        self.export_cancel.store(false, Ordering::SeqCst);
        let _ = self.export_tx.send(WorkerCommand::RunExportJob {
            job,
            project,
            cancel_flag: Arc::clone(&self.export_cancel),
        });
    }

    pub fn poll_events(&self) -> Vec<WorkerEvent> {
        let mut out = Vec::new();
        while let Ok(ev) = self.event_rx.try_recv() {
            out.push(ev);
        }
        out
    }
}

/// Returns a cloned project with effects, color grades, layer styles, and filter/color VFX nodes bypassed
/// so Before/After split compare shows authentic source vs processed pixels.
pub fn strip_fx_and_grade(project: &Project) -> Project {
    let mut raw = project.clone();
    for seq in &mut raw.sequences {
        for trk in &mut seq.tracks {
            for clip in &mut trk.clips {
                clip.effects.clear();
                clip.grade.enabled = false;
                clip.styles = LayerStyles::default();
            }
        }
    }
    for comp in &mut raw.compositions {
        for layer in &mut comp.layers {
            layer.effects.clear();
            layer.grade.enabled = false;
            layer.styles = LayerStyles::default();
        }
    }
    for graph in &mut raw.node_graphs {
        for node in &mut graph.nodes {
            if matches!(
                node.kind,
                VfxNodeKind::Effect { .. } | VfxNodeKind::ColorCorrect(_) | VfxNodeKind::Keyer { .. }
            ) {
                node.bypass = true;
            }
        }
    }
    raw.color_nodes.clear();
    raw.roto_layers.clear();
    raw
}

/// Synchronous blocking export helper used by the background export thread and headless tests.
/// Renders all video frames + audio mix, encodes via `FfmpegVideoWriter`, and inspects output via `ffprobe`.
pub fn execute_export_job_blocking(
    project: &Project,
    job: &RenderJob,
    cache: &SharedMediaCache,
    gpu: Option<Arc<GpuContext>>,
    cancel_flag: &AtomicBool,
    mut on_progress: impl FnMut(u32, u32),
) -> Result<(PathBuf, Option<ProbeInfo>), String> {
    let target_dur = match &job.target {
        ExportTarget::Sequence { sequence_id } => project
            .find_sequence(sequence_id)
            .map(|s| s.duration)
            .ok_or("target sequence not found")?,
        ExportTarget::Composition { comp_id } => project
            .find_comp(comp_id)
            .map(|c| c.duration)
            .ok_or("target composition not found")?,
        ExportTarget::NodeGraph { .. } => project
            .compositions
            .first()
            .map(|c| c.duration)
            .unwrap_or(Tick::from_seconds(3.0)),
    };

    let dur_sec = target_dur.to_seconds().clamp(0.1, 3600.0);
    let fps_f = job.fps.as_f64().max(1.0);
    let total_frames = (dur_sec * fps_f).round().max(1.0) as u32;

    // 1. Audio mix (when exporting Sequence)
    let mut temp_wav: Option<PathBuf> = None;
    if let ExportTarget::Sequence { sequence_id } = &job.target {
        if let Some(seq) = project.find_sequence(sequence_id) {
            let audio_map = cache.snapshot_audio_map();
            let mix = prism_audio::mix_project_sequence_window(project, seq, &audio_map, Tick::ZERO, target_dur, 48_000);
            if !mix.interleaved_stereo.is_empty() {
                if job.codec == ExportCodec::WavAudio {
                    write_wav_pcm16(&job.output_path, &mix.interleaved_stereo, 2, 48_000)
                        .map_err(|e| e.to_string())?;
                    on_progress(total_frames, total_frames);
                    let probe = ffprobe_inspect(&job.output_path).ok();
                    return Ok((job.output_path.clone(), probe));
                }
                let wav_p = std::env::temp_dir().join(format!("prism_export_{}.wav", job.id));
                write_wav_pcm16(&wav_p, &mix.interleaved_stereo, 2, 48_000)
                    .map_err(|e| e.to_string())?;
                temp_wav = Some(wav_p);
            }
        }
    } else if job.codec == ExportCodec::WavAudio {
        let silent = vec![0.0f32; ((dur_sec * 48_000.0) as usize) * 2];
        write_wav_pcm16(&job.output_path, &silent, 2, 48_000).map_err(|e| e.to_string())?;
        on_progress(total_frames, total_frames);
        let probe = ffprobe_inspect(&job.output_path).ok();
        return Ok((job.output_path.clone(), probe));
    }

    // Resolve image sequence printf pattern if user supplied e.g. `frame.png` for multi-frame export
    let (writer_path, probe_target) = if matches!(job.codec, ExportCodec::PngSequence | ExportCodec::JpegSequence) {
        let s = job.output_path.to_string_lossy();
        if !s.contains('%') && total_frames > 1 {
            let stem = job.output_path.file_stem().and_then(|x| x.to_str()).unwrap_or("frame");
            let ext = job.output_path.extension().and_then(|x| x.to_str()).unwrap_or("png");
            let parent = job.output_path.parent().unwrap_or_else(|| std::path::Path::new("."));
            (
                parent.join(format!("{stem}_%04d.{ext}")),
                parent.join(format!("{stem}_0001.{ext}")),
            )
        } else {
            (job.output_path.clone(), job.output_path.clone())
        }
    } else {
        (job.output_path.clone(), job.output_path.clone())
    };

    let mut writer = FfmpegVideoWriter::spawn(
        &writer_path,
        job.width,
        job.height,
        job.fps,
        job.codec,
        job.crf_or_quality,
        temp_wav.as_deref(),
        job.audio_bitrate_kbps,
    )
    .map_err(|e| {
        if let Some(w) = &temp_wav {
            let _ = std::fs::remove_file(w);
        }
        e.to_string()
    })?;

    let opts = RenderOptions {
        quality_scale: 1.0,
        gpu,
        render_guides: false,
        ..Default::default()
    };

    for idx in 0..total_frames {
        if cancel_flag.load(Ordering::SeqCst) {
            if let Some(w) = &temp_wav {
                let _ = std::fs::remove_file(w);
            }
            return Err("export cancelled by user".into());
        }
        let tick = Tick::from_seconds(idx as f64 / fps_f);
        let frame = match &job.target {
            ExportTarget::Sequence { sequence_id } => {
                evaluate_sequence(project, sequence_id, tick, cache, &opts)
            }
            ExportTarget::Composition { comp_id } => {
                evaluate_composition(project, comp_id, tick, cache, &opts, 0)
            }
            ExportTarget::NodeGraph { graph_id } => {
                evaluate_node_graph(project, graph_id, tick, cache, &opts)
            }
        };
        let sized = if frame.width == job.width && frame.height == job.height {
            frame
        } else {
            resample_buffer(&frame, job.width, job.height)
        };
        writer.write_frame(&sized).map_err(|e| e.to_string())?;
        on_progress(idx + 1, total_frames);
    }

    writer.finish().map_err(|e| {
        if let Some(w) = &temp_wav {
            let _ = std::fs::remove_file(w);
        }
        e.to_string()
    })?;

    if let Some(w) = &temp_wav {
        let _ = std::fs::remove_file(w);
    }

    let probe = ffprobe_inspect(&probe_target).ok();
    Ok((probe_target, probe))
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_project::EffectInstance;
    use std::collections::BTreeMap;
    use std::time::{Duration, Instant};

    #[test]
    fn segment_pre_render_cache_hit_and_invalidate() {
        let mut cache = SegmentPreRenderCache::new(1024 * 1024);
        let frame = Arc::new(PixelBuffer::filled(64, 64, [0.25, 0.5, 0.75, 1.0]));
        let expected_bytes = 64 * 64 * std::mem::size_of::<[f32; 4]>();

        let k1 = SegmentCacheKey::new("seq:seq_1", Tick::from_seconds(1.0), 64, 64, 0xCAFE_BABE);
        cache.insert(k1.clone(), Arc::clone(&frame));

        let stats = cache.stats();
        assert_eq!(stats.entries, 1);
        assert_eq!(stats.used_bytes, expected_bytes);

        let hit = cache.get(&k1).expect("expected cache hit");
        assert_eq!(hit.data[0], [0.25, 0.5, 0.75, 1.0]);

        let k_stale_rev = SegmentCacheKey::new("seq:seq_1", Tick::from_seconds(1.0), 64, 64, 0xDEAD_BEEF);
        assert!(cache.get(&k_stale_rev).is_none());

        let k_other_tick = SegmentCacheKey::new("seq:seq_1", Tick::from_seconds(2.0), 64, 64, 0xCAFE_BABE);
        assert!(cache.get(&k_other_tick).is_none());

        let stats = cache.stats();
        assert_eq!(stats.hits, 1);
        assert_eq!(stats.misses, 2);

        cache.invalidate_all();
        let stats = cache.stats();
        assert_eq!(stats.entries, 0);
        assert_eq!(stats.used_bytes, 0);
        assert!(cache.get(&k1).is_none());
    }

    #[test]
    fn segment_pre_render_cache_lru_eviction_respects_byte_budget() {
        let frame_bytes = 64 * 64 * std::mem::size_of::<[f32; 4]>();
        let mut cache = SegmentPreRenderCache::new(frame_bytes * 2);

        let ka = SegmentCacheKey::new("seq:s1", Tick(1), 64, 64, 1);
        let kb = SegmentCacheKey::new("seq:s1", Tick(2), 64, 64, 1);
        let kc = SegmentCacheKey::new("seq:s1", Tick(3), 64, 64, 1);

        cache.insert(ka.clone(), Arc::new(PixelBuffer::filled(64, 64, [1.0, 0.0, 0.0, 1.0])));
        cache.insert(kb.clone(), Arc::new(PixelBuffer::filled(64, 64, [0.0, 1.0, 0.0, 1.0])));
        assert_eq!(cache.stats().evictions, 0);
        assert_eq!(cache.used_bytes(), frame_bytes * 2);

        // Touch `ka` so `kb` becomes least-recently-used.
        assert!(cache.get(&ka).is_some());

        // Inserting `kc` must evict `kb` (LRU) while keeping `ka` and `kc`.
        cache.insert(kc.clone(), Arc::new(PixelBuffer::filled(64, 64, [0.0, 0.0, 1.0, 1.0])));
        assert!(cache.used_bytes() <= cache.max_bytes());
        assert_eq!(cache.stats().evictions, 1);
        assert!(cache.get(&kb).is_none(), "LRU entry kb should have been evicted");
        assert!(cache.get(&ka).is_some(), "MRU entry ka should remain");
        assert!(cache.get(&kc).is_some(), "newly inserted kc should remain");

        // Oversized frame must not be stored or evict valid entries.
        let k_huge = SegmentCacheKey::new("seq:s1", Tick(4), 128, 128, 1);
        cache.insert(k_huge.clone(), Arc::new(PixelBuffer::new(128, 128)));
        assert!(cache.get(&k_huge).is_none());
        assert!(cache.get(&ka).is_some());
        assert!(cache.get(&kc).is_some());
    }

    #[test]
    fn revision_hash_ignores_playhead_and_invalidates_on_edits() {
        let mut proj = Project::new_starter("Hash Discipline");
        let seq_id = proj.active_sequence_id.clone().unwrap();
        let comp_id = proj.active_comp_id.clone().unwrap();
        let graph_id = proj.active_graph_id.clone().unwrap();

        let opts = RenderOptions::default();
        let seq_target = PreviewTarget::Sequence(seq_id.clone());
        let h_initial = compute_target_revision_hash(&proj, &seq_target, &opts, true, false);

        // Moving playhead must NOT invalidate cached frames.
        proj.playhead = Tick::from_seconds(2.5);
        assert_eq!(
            compute_target_revision_hash(&proj, &seq_target, &opts, true, false),
            h_initial
        );

        // Editing a clip's color grade MUST change the revision hash.
        proj.sequences[0].tracks[0].clips[0].grade.enabled = true;
        proj.sequences[0].tracks[0].clips[0].grade.exposure_ev = 0.75;
        let h_graded = compute_target_revision_hash(&proj, &seq_target, &opts, true, false);
        assert_ne!(h_graded, h_initial);

        // Editing a clip's effect stack MUST change the revision hash.
        proj.sequences[0].tracks[0].clips[0].effects.push(EffectInstance {
            id: "fx_1".into(),
            effect_id: "fx.blur.gaussian".into(),
            display_name: "Gaussian Blur".into(),
            enabled: true,
            preset_id: None,
            params: BTreeMap::new(),
            animated_scalars: BTreeMap::new(),
            animated_vec2: BTreeMap::new(),
            expressions: BTreeMap::new(),
        });
        let h_fx = compute_target_revision_hash(&proj, &seq_target, &opts, true, false);
        assert_ne!(h_fx, h_graded);

        // Changing quality scale or proxy mode MUST change the revision hash.
        let mut half_opts = opts.clone();
        half_opts.quality_scale = 0.5;
        assert_ne!(
            compute_target_revision_hash(&proj, &seq_target, &half_opts, true, false),
            h_fx
        );
        assert_ne!(
            compute_target_revision_hash(&proj, &seq_target, &opts, false, false),
            h_fx
        );
        // Before vs After split frame hashes must differ.
        assert_ne!(
            compute_target_revision_hash(&proj, &seq_target, &opts, true, true),
            h_fx
        );

        // Composition & NodeGraph targets also respond to layer/node edits.
        let comp_target = PreviewTarget::Composition(comp_id);
        let h_comp0 = compute_target_revision_hash(&proj, &comp_target, &opts, true, false);
        proj.compositions[0].layers[0].grade.exposure_ev = -0.5;
        assert_ne!(
            compute_target_revision_hash(&proj, &comp_target, &opts, true, false),
            h_comp0
        );

        let graph_target = PreviewTarget::NodeGraph(graph_id);
        let h_graph0 = compute_target_revision_hash(&proj, &graph_target, &opts, true, false);
        proj.node_graphs[0].nodes[0].bypass = true;
        assert_ne!(
            compute_target_revision_hash(&proj, &graph_target, &opts, true, false),
            h_graph0
        );
    }

    #[test]
    fn worker_hub_preview_populates_and_hits_segment_cache() {
        let cache = Arc::new(SharedMediaCache::new(16));
        let mut proj = Project::new_starter("Worker Cache Integration");
        let seq_id = proj.active_sequence_id.clone().unwrap();
        let target = PreviewTarget::Sequence(seq_id);
        let opts = RenderOptions {
            quality_scale: 0.25,
            ..Default::default()
        };

        let hub = WorkerHub::spawn(cache);

        let wait_preview = |expected_id: u64| -> (Arc<PixelBuffer>, Option<Arc<PixelBuffer>>) {
            let deadline = Instant::now() + Duration::from_secs(5);
            while Instant::now() < deadline {
                for ev in hub.poll_events() {
                    if let WorkerEvent::PreviewReady {
                        request_id,
                        frame,
                        before_frame,
                        ..
                    } = ev
                    {
                        if request_id == expected_id {
                            return (frame, before_frame);
                        }
                    }
                }
                thread::sleep(Duration::from_millis(10));
            }
            panic!("timed out waiting for PreviewReady id={expected_id}");
        };

        // 1. Cold miss populates cache.
        hub.request_preview(1, Arc::new(proj.clone()), target.clone(), Tick::ZERO, opts.clone(), false);
        let (f1, b1) = wait_preview(1);
        assert!(b1.is_none());
        let s1 = hub.pre_render_cache_stats();
        assert_eq!(s1.misses, 1);
        assert_eq!(s1.hits, 0);
        assert_eq!(s1.entries, 1);

        // 2. Scrubbing back to Tick::ZERO with playhead moved hits cache!
        proj.playhead = Tick::from_seconds(1.5);
        hub.request_preview(2, Arc::new(proj.clone()), target.clone(), Tick::ZERO, opts.clone(), false);
        let (f2, _) = wait_preview(2);
        assert_eq!(f1.width, f2.width);
        assert_eq!(f1.height, f2.height);
        let s2 = hub.pre_render_cache_stats();
        assert_eq!(s2.hits, 1);
        assert_eq!(s2.misses, 1);

        // 3. Split Before/After hits post-fx frame and caches before_frame separately.
        hub.request_preview(3, Arc::new(proj), target, Tick::ZERO, opts, true);
        let (_f3, b3) = wait_preview(3);
        assert!(b3.is_some());
        let s3 = hub.pre_render_cache_stats();
        assert_eq!(s3.hits, 2);
        assert_eq!(s3.misses, 2);
        assert_eq!(s3.entries, 2);

        hub.invalidate_pre_render_cache();
        let s4 = hub.pre_render_cache_stats();
        assert_eq!(s4.entries, 0);
        assert_eq!(s4.used_bytes, 0);
    }
}

