//! Shared RAM-Capped Frame/Audio/Thumbnail Cache implementing `prism_render::FrameSource`.
//! Strictly caps decoded frame memory (`<= 96 MB` by default) to run smoothly on 3.4 GB RAM systems,
//! and synthesizes safe offline bars for missing media instead of failing or crashing.

use prism_audio::DecodedAudioBuffer;
use prism_color::PixelBuffer;
use prism_media::{decode_video_frame, FrameCache, FrameCacheKey};
use prism_project::v2::MediaAssetExt;
use prism_project::{MediaAsset, MediaKind, Project};
use prism_render::{resample_buffer, FrameSource};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

#[derive(Clone, Debug)]
struct AssetMediaRef {
    kind: MediaKind,
    path: PathBuf,
    proxy_path: Option<PathBuf>,
    solid_color: Option<[f32; 4]>,
    ext: Option<MediaAssetExt>,
}

pub struct SharedMediaCache {
    assets: Mutex<BTreeMap<String, AssetMediaRef>>,
    frame_cache: Mutex<FrameCache>,
    audio_buffers: Mutex<BTreeMap<String, DecodedAudioBuffer>>,
    thumbnails: Mutex<BTreeMap<String, Arc<PixelBuffer>>>,
    fps_hint: Mutex<f64>,
    pub use_proxies: std::sync::atomic::AtomicBool,
}

impl Default for SharedMediaCache {
    fn default() -> Self {
        Self::new(prism_media::DEFAULT_FRAME_CACHE_MB)
    }
}

impl SharedMediaCache {
    pub fn new(max_mb: usize) -> Self {
        Self {
            assets: Mutex::new(BTreeMap::new()),
            frame_cache: Mutex::new(FrameCache::with_max_mb(max_mb)),
            audio_buffers: Mutex::new(BTreeMap::new()),
            thumbnails: Mutex::new(BTreeMap::new()),
            fps_hint: Mutex::new(30.0),
            use_proxies: std::sync::atomic::AtomicBool::new(true),
        }
    }

    pub fn sync_from_project(&self, proj: &Project) {
        if let Ok(mut fps) = self.fps_hint.lock() {
            *fps = proj.fps.as_f64().max(1.0);
        }
        if let Ok(mut g) = self.assets.lock() {
            g.clear();
            for a in &proj.assets {
                g.insert(
                    a.id.clone(),
                    AssetMediaRef {
                        kind: a.kind,
                        path: a.path.clone(),
                        proxy_path: a.proxy_path.clone(),
                        solid_color: a.solid_color,
                        ext: proj.media_ext.get(&a.id).cloned(),
                    },
                );
            }
        }
    }

    pub fn sync_from_assets(&self, list: &[MediaAsset]) {
        if let Ok(mut g) = self.assets.lock() {
            g.clear();
            for a in list {
                g.insert(
                    a.id.clone(),
                    AssetMediaRef {
                        kind: a.kind,
                        path: a.path.clone(),
                        proxy_path: a.proxy_path.clone(),
                        solid_color: a.solid_color,
                        ext: None,
                    },
                );
            }
        }
    }

    pub fn store_audio(&self, asset_id: String, buf: DecodedAudioBuffer) {
        if let Ok(mut g) = self.audio_buffers.lock() {
            g.insert(asset_id, buf);
        }
    }

    pub fn snapshot_audio_map(&self) -> BTreeMap<String, DecodedAudioBuffer> {
        self.audio_buffers
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    pub fn store_thumbnail(&self, asset_id: String, thumb: PixelBuffer) {
        if let Ok(mut g) = self.thumbnails.lock() {
            g.insert(asset_id, Arc::new(thumb));
        }
    }

    pub fn get_thumbnail(&self, asset_id: &str) -> Option<Arc<PixelBuffer>> {
        self.thumbnails.lock().ok()?.get(asset_id).cloned()
    }

    pub fn cache_used_bytes(&self) -> usize {
        self.frame_cache.lock().map(|c| c.used_bytes()).unwrap_or(0)
    }

    pub fn clear_frames(&self) {
        if let Ok(mut c) = self.frame_cache.lock() {
            c.clear();
        }
    }
}

fn offline_pattern_plate(width: u32, height: u32) -> PixelBuffer {
    let mut buf = PixelBuffer::new(width.max(1), height.max(1));
    let w = buf.width as usize;
    let h = buf.height as usize;
    for y in 0..h {
        for x in 0..w {
            let stripe = ((x + y) / 16) % 2 == 0;
            buf.data[y * w + x] = if stripe {
                [0.24, 0.04, 0.05, 1.0]
            } else {
                [0.10, 0.03, 0.04, 1.0]
            };
        }
    }
    buf
}

impl FrameSource for SharedMediaCache {
    fn fetch_frame(
        &self,
        asset_id: &str,
        source_time_sec: f64,
        width: u32,
        height: u32,
    ) -> Option<PixelBuffer> {
        let info = self.assets.lock().ok()?.get(asset_id)?.clone();

        if info.kind == MediaKind::Solid {
            let c = info.solid_color.unwrap_or([0.1, 0.2, 0.5, 1.0]);
            return Some(PixelBuffer::filled(width, height, [c[0] * c[3], c[1] * c[3], c[2] * c[3], c[3]]));
        }

        let use_proxy = self.use_proxies.load(std::sync::atomic::Ordering::Relaxed);
        let fps_hint = self.fps_hint.lock().map(|f| *f).unwrap_or(30.0);

        let is_seq = info.kind == MediaKind::ImageSequence
            || info.ext.as_ref().is_some_and(|e| e.is_image_sequence);

        let (target_path, decode_time_sec) = if is_seq {
            if let Some(ext) = info.ext.as_ref().filter(|e| e.sequence_pattern.is_some()) {
                let pat = ext.sequence_pattern.as_deref().unwrap_or("");
                let idx = ext.sequence_start_frame
                    + (source_time_sec.max(0.0) * fps_hint).round() as i64;
                let clamped = if ext.sequence_end_frame >= ext.sequence_start_frame {
                    idx.clamp(ext.sequence_start_frame, ext.sequence_end_frame)
                } else {
                    idx.max(0)
                };
                let resolved = resolve_sequence_pattern_path(pat, clamped);
                if resolved.exists() {
                    (resolved, 0.0)
                } else {
                    (info.path.clone(), 0.0)
                }
            } else {
                (info.path.clone(), source_time_sec.max(0.0))
            }
        } else {
            let p = if use_proxy {
                info.proxy_path
                    .filter(|p| p.exists())
                    .unwrap_or_else(|| info.path.clone())
            } else {
                info.path.clone()
            };
            (p, source_time_sec.max(0.0))
        };

        if !target_path.exists() {
            return Some(offline_pattern_plate(width, height));
        }

        // Quantize video timestamp to ~1/30s bucket (images always bucket 0)
        let bucket = if info.kind == MediaKind::Image {
            0
        } else {
            (source_time_sec.max(0.0) * fps_hint).round() as i64
        };
        let key = FrameCacheKey {
            asset_id: asset_id.to_string(),
            frame_bucket: bucket,
            width,
            height,
            is_proxy: !is_seq && use_proxy && target_path != info.path,
        };

        if let Ok(mut cache) = self.frame_cache.lock() {
            if let Some(hit) = cache.get(&key) {
                return Some((*hit).clone());
            }
        }

        // Decode with FFmpeg at requested preview dimensions
        if let Ok(decoded) = decode_video_frame(&target_path, decode_time_sec, width, height) {
            let final_buf = if decoded.width == width && decoded.height == height {
                decoded
            } else {
                resample_buffer(&decoded, width, height)
            };
            if let Ok(mut cache) = self.frame_cache.lock() {
                cache.insert(key, final_buf.clone());
            }
            return Some(final_buf);
        }

        Some(offline_pattern_plate(width, height))
    }

    fn fetch_audio_window(&self, time_sec: f64, frames: usize) -> Option<Vec<f32>> {
        let guard = self.audio_buffers.lock().ok()?;
        let buf = guard.values().next()?;
        if buf.samples.is_empty() || buf.sample_rate == 0 {
            return None;
        }
        let ch = buf.channels.max(1) as usize;
        let start_frame = (time_sec.max(0.0) * buf.sample_rate as f64).round() as usize;
        let mut out = vec![0.0f32; frames * 2];
        let avail_frames = buf.samples.len() / ch;
        for f in 0..frames {
            let sf = start_frame + f;
            if sf >= avail_frames {
                break;
            }
            let l = buf.samples[sf * ch];
            let r = if ch >= 2 { buf.samples[sf * ch + 1] } else { l };
            out[f * 2] = l;
            out[f * 2 + 1] = r;
        }
        Some(out)
    }
}

fn resolve_sequence_pattern_path(pattern: &str, frame_num: i64) -> PathBuf {
    for digits in 1..=8usize {
        let tag = format!("%0{digits}d");
        if pattern.contains(&tag) {
            let num = format!("{frame_num:0width$}", width = digits);
            return PathBuf::from(pattern.replace(&tag, &num));
        }
    }
    PathBuf::from(pattern.replace("%d", &frame_num.to_string()))
}

