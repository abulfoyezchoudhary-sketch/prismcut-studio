use crate::probe::{find_binary, MediaError};
use prism_color::{convert_color_space, srgb_to_linear, ColorSpace, PixelBuffer};
use std::collections::HashMap;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};
use std::sync::{Arc, Mutex, OnceLock};

/// Default RAM frame cache budget: `512 MB` (accommodates 4K linear frames & scrub bursts).
pub const DEFAULT_FRAME_CACHE_MB: usize = 512;

/// Sequential read-ahead threshold before closing & respawning a seek stream.
pub const STREAM_READAHEAD_MAX_SKIP_FRAMES: i64 = 8;

/// Converts decoded sRGB/HDR/Log 16-bit RGBA bytes into a linear premultiplied `PixelBuffer`.
fn buffer_from_rgba16le_with_space(
    width: u32,
    height: u32,
    rgba16_bytes: &[u8],
    source_space: ColorSpace,
) -> PixelBuffer {
    let mut out = PixelBuffer::new(width, height);
    let expected = (width as usize) * (height as usize);
    let inv_u16 = 1.0_f32 / 65535.0_f32;
    for (dst, px) in out
        .data
        .iter_mut()
        .zip(rgba16_bytes.chunks_exact(8).take(expected))
    {
        let r_n = u16::from_le_bytes([px[0], px[1]]) as f32 * inv_u16;
        let g_n = u16::from_le_bytes([px[2], px[3]]) as f32 * inv_u16;
        let b_n = u16::from_le_bytes([px[4], px[5]]) as f32 * inv_u16;
        let a = (u16::from_le_bytes([px[6], px[7]]) as f32 * inv_u16).clamp(0.0, 1.0);
        let lin = match source_space {
            ColorSpace::LinearSrgb => [r_n, g_n, b_n],
            ColorSpace::Srgb => [srgb_to_linear(r_n), srgb_to_linear(g_n), srgb_to_linear(b_n)],
            other => convert_color_space([r_n, g_n, b_n], other, ColorSpace::LinearSrgb),
        };
        *dst = [lin[0] * a, lin[1] * a, lin[2] * a, a];
    }
    out
}

fn apply_source_space_to_buffer(buf: &mut PixelBuffer, source_space: ColorSpace) {
    if matches!(source_space, ColorSpace::Srgb | ColorSpace::LinearSrgb) {
        return;
    }
    // `from_srgb_rgba8` converted encoded sRGB->Linear; recover normalized signal via `linear_to_srgb`
    // and transform from `source_space` -> `LinearSrgb`.
    for px in &mut buf.data {
        let a = px[3];
        if a <= 1e-6 {
            continue;
        }
        let inv = 1.0 / a;
        let encoded = [
            prism_color::linear_to_srgb((px[0] * inv).clamp(0.0, 1.0)),
            prism_color::linear_to_srgb((px[1] * inv).clamp(0.0, 1.0)),
            prism_color::linear_to_srgb((px[2] * inv).clamp(0.0, 1.0)),
        ];
        let lin = convert_color_space(encoded, source_space, ColorSpace::LinearSrgb);
        px[0] = lin[0] * a;
        px[1] = lin[1] * a;
        px[2] = lin[2] * a;
    }
}

/// Persistent FFmpeg rawvideo stream reader that keeps one warm child pipe open across sequential frames,
/// respawning only when seeking backward or jumping further than `STREAM_READAHEAD_MAX_SKIP_FRAMES`.
pub struct PersistentFrameReader {
    path: PathBuf,
    width: u32,
    height: u32,
    fps: f64,
    high_bit_depth: bool,
    source_space: ColorSpace,
    child: Option<Child>,
    stdout: Option<BufReader<ChildStdout>>,
    next_frame_idx: i64,
    last_frame_idx: i64,
    last_frame: Option<PixelBuffer>,
    pub spawn_count: u64,
    pub sequential_reads: u64,
}

impl PersistentFrameReader {
    pub fn new(
        path: &Path,
        width: u32,
        height: u32,
        fps: f64,
        high_bit_depth: bool,
        source_space: ColorSpace,
    ) -> Self {
        Self {
            path: path.to_path_buf(),
            width,
            height,
            fps: fps.max(1.0),
            high_bit_depth,
            source_space,
            child: None,
            stdout: None,
            next_frame_idx: -1,
            last_frame_idx: -1,
            last_frame: None,
            spawn_count: 0,
            sequential_reads: 0,
        }
    }

    fn close_stream(&mut self) {
        self.stdout = None;
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
        self.next_frame_idx = -1;
    }

    fn frame_bytes(&self) -> usize {
        let bpp = if self.high_bit_depth { 8usize } else { 4usize };
        (self.width as usize) * (self.height as usize) * bpp
    }

    fn open_stream_at(&mut self, start_frame: i64) -> Result<(), MediaError> {
        self.close_stream();
        let ffmpeg = find_binary("ffmpeg")?;
        let start_sec = (start_frame.max(0) as f64) / self.fps;
        let seek_str = format!("{:.6}", start_sec);
        let scale = format!("scale={}:{}:flags=bicubic", self.width, self.height);
        let pix_fmt = if self.high_bit_depth { "rgba64le" } else { "rgba" };

        let mut cmd = Command::new(ffmpeg);
        if start_frame > 0 {
            cmd.args(["-v", "error", "-ss", &seek_str, "-i"]);
        } else {
            cmd.args(["-v", "error", "-i"]);
        }
        let mut child = cmd
            .arg(&self.path)
            .args([
                "-vf",
                &scale,
                "-f",
                "rawvideo",
                "-pix_fmt",
                pix_fmt,
                "pipe:1",
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()?;

        let out = child.stdout.take().ok_or_else(|| {
            MediaError::ProcessFailed("failed to attach ffmpeg stdout pipe".into())
        })?;
        self.stdout = Some(BufReader::with_capacity(self.frame_bytes().min(4 * 1024 * 1024), out));
        self.child = Some(child);
        self.next_frame_idx = start_frame.max(0);
        self.spawn_count += 1;
        Ok(())
    }

    fn read_next_raw(&mut self, scratch: &mut [u8]) -> Result<bool, MediaError> {
        let Some(reader) = self.stdout.as_mut() else {
            return Ok(false);
        };
        let mut read = 0usize;
        while read < scratch.len() {
            let n = reader.read(&mut scratch[read..])?;
            if n == 0 {
                return Ok(false);
            }
            read += n;
        }
        self.next_frame_idx += 1;
        Ok(true)
    }

    fn bytes_to_buffer(&self, bytes: &[u8]) -> PixelBuffer {
        if self.high_bit_depth {
            buffer_from_rgba16le_with_space(self.width, self.height, bytes, self.source_space)
        } else {
            let mut buf = PixelBuffer::from_srgb_rgba8(self.width, self.height, bytes);
            apply_source_space_to_buffer(&mut buf, self.source_space);
            buf
        }
    }

    /// Reads the video frame corresponding to `time_sec`, reusing the active stream when possible.
    pub fn read_frame_at(&mut self, time_sec: f64) -> Result<PixelBuffer, MediaError> {
        if self.width == 0 || self.height == 0 {
            return Err(MediaError::NoStreams(self.path.display().to_string()));
        }
        let target_idx = (time_sec.max(0.0) * self.fps).round() as i64;
        if target_idx == self.last_frame_idx {
            if let Some(ref cached) = self.last_frame {
                return Ok(cached.clone());
            }
        }

        let need_reopen = self.stdout.is_none()
            || target_idx < self.next_frame_idx
            || (target_idx - self.next_frame_idx) > STREAM_READAHEAD_MAX_SKIP_FRAMES;

        if need_reopen {
            self.open_stream_at(target_idx)?;
        }

        let frame_len = self.frame_bytes();
        let mut scratch = vec![0u8; frame_len];

        // Skip intermediate frames or advance through target frame.
        while self.next_frame_idx <= target_idx {
            let ok = self.read_next_raw(&mut scratch)?;
            if !ok {
                // Retry once from frame 0 if `-ss` overshot a short clip or single still image.
                if let Some(prev) = self.last_frame.clone() {
                    self.close_stream();
                    return Ok(prev);
                }
                self.open_stream_at(0)?;
                if !self.read_next_raw(&mut scratch)? {
                    return Err(MediaError::ProcessFailed(format!(
                        "short frame decode for {}",
                        self.path.display()
                    )));
                }
                let buf = self.bytes_to_buffer(&scratch);
                self.last_frame_idx = target_idx;
                self.last_frame = Some(buf.clone());
                self.close_stream();
                return Ok(buf);
            }
        }

        self.sequential_reads += 1;
        let buf = self.bytes_to_buffer(&scratch);
        self.last_frame_idx = target_idx;
        self.last_frame = Some(buf.clone());
        Ok(buf)
    }
}

impl Drop for PersistentFrameReader {
    fn drop(&mut self) {
        self.close_stream();
    }
}

#[derive(Clone, PartialEq, Eq)]
struct ReaderKey {
    path: PathBuf,
    width: u32,
    height: u32,
    high_bit_depth: bool,
}

static STREAM_POOL: OnceLock<Mutex<Vec<(ReaderKey, PersistentFrameReader)>>> = OnceLock::new();

/// Decodes a single frame at `time_sec` scaled to `width x height` as a linear premultiplied `PixelBuffer`,
/// backed by a pooled `PersistentFrameReader` to avoid spawning `ffmpeg.exe` per sequential frame.
pub fn decode_video_frame_ex(
    path: &Path,
    time_sec: f64,
    width: u32,
    height: u32,
    high_bit_depth: bool,
    source_space: ColorSpace,
    fps: f64,
) -> Result<PixelBuffer, MediaError> {
    if width == 0 || height == 0 {
        return Err(MediaError::NoStreams(path.display().to_string()));
    }
    let key = ReaderKey {
        path: path.to_path_buf(),
        width,
        height,
        high_bit_depth,
    };
    let pool = STREAM_POOL.get_or_init(|| Mutex::new(Vec::new()));
    let mut reader = {
        let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = guard.iter().position(|(k, _)| k == &key) {
            let (_, mut r) = guard.remove(pos);
            r.fps = fps.max(1.0);
            r.source_space = source_space;
            r
        } else {
            PersistentFrameReader::new(path, width, height, fps, high_bit_depth, source_space)
        }
    };

    let res = reader.read_frame_at(time_sec);
    {
        let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
        if guard.len() >= 8 {
            guard.remove(0);
        }
        guard.push((key, reader));
    }
    res
}

/// Decodes a single frame at `time_sec` scaled to `width x height` as linear RGBA `PixelBuffer`.
pub fn decode_video_frame(
    path: &Path,
    time_sec: f64,
    width: u32,
    height: u32,
) -> Result<PixelBuffer, MediaError> {
    decode_video_frame_ex(path, time_sec, width, height, false, ColorSpace::Srgb, 30.0)
}

/// Decodes a single 16-bit-per-channel HDR/Log frame at `time_sec` and converts it from `source_space`
/// to `LinearSrgb`.
pub fn decode_video_frame_16bit(
    path: &Path,
    time_sec: f64,
    width: u32,
    height: u32,
    source_space: ColorSpace,
) -> Result<PixelBuffer, MediaError> {
    decode_video_frame_ex(path, time_sec, width, height, true, source_space, 30.0)
}

/// Decodes a numbered image sequence frame (`%04d`, `%05d`, `%d`) corresponding to `time_sec`.
pub fn decode_image_sequence_frame(
    pattern: &str,
    start_frame: i64,
    end_frame: i64,
    fps: f64,
    time_sec: f64,
    width: u32,
    height: u32,
    source_space: ColorSpace,
) -> Result<PixelBuffer, MediaError> {
    let idx = (start_frame + (time_sec.max(0.0) * fps.max(1.0)).round() as i64)
        .clamp(start_frame, end_frame.max(start_frame));
    let resolved = if let Some(pos) = pattern.find("%0") {
        if let Some(d_rel) = pattern[pos + 2..].find('d') {
            let w: usize = pattern[pos + 2..pos + 2 + d_rel].parse().unwrap_or(4);
            let token = &pattern[pos..=pos + 2 + d_rel];
            pattern.replace(token, &format!("{idx:0width$}", width = w))
        } else {
            pattern.to_string()
        }
    } else if pattern.contains("%d") {
        pattern.replace("%d", &idx.to_string())
    } else {
        pattern.to_string()
    };
    decode_video_frame_ex(
        Path::new(&resolved),
        0.0,
        width,
        height,
        false,
        source_space,
        fps,
    )
}

/// Decodes full audio stream from a media file as interleaved `f32` PCM.
pub fn decode_audio_f32(
    path: &Path,
    sample_rate: u32,
    channels: u16,
) -> Result<Vec<f32>, MediaError> {
    let ffmpeg = find_binary("ffmpeg")?;
    let sr = sample_rate.to_string();
    let ch = channels.max(1).to_string();
    let out = Command::new(ffmpeg)
        .args(["-v", "error", "-i"])
        .arg(path)
        .args([
            "-vn",
            "-acodec",
            "pcm_f32le",
            "-f",
            "f32le",
            "-ar",
            &sr,
            "-ac",
            &ch,
            "pipe:1",
        ])
        .output()?;
    if !out.status.success() {
        return Err(MediaError::ProcessFailed(
            String::from_utf8_lossy(&out.stderr).into_owned(),
        ));
    }
    let samples = out
        .stdout
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    Ok(samples)
}

/// Computes normalized peak envelope buckets `[0.0, 1.0]` for timeline waveform visualization.
pub fn compute_waveform_peaks(samples: &[f32], channels: u16, buckets: usize) -> Vec<f32> {
    if samples.is_empty() || buckets == 0 {
        return Vec::new();
    }
    let ch = channels.max(1) as usize;
    let total_frames = samples.len() / ch;
    if total_frames == 0 {
        return vec![0.0; buckets];
    }
    let mut peaks = vec![0.0_f32; buckets];
    for (b_idx, peak_slot) in peaks.iter_mut().enumerate() {
        let f_start = b_idx * total_frames / buckets;
        let f_end = ((b_idx + 1) * total_frames / buckets)
            .max(f_start + 1)
            .min(total_frames);
        let mut max_amp = 0.0_f32;
        for f in f_start..f_end {
            for c in 0..ch {
                max_amp = max_amp.max(samples[f * ch + c].abs());
            }
        }
        *peak_slot = max_amp.clamp(0.0, 1.0);
    }
    peaks
}

pub fn generate_thumbnail(
    path: &Path,
    out_png: &Path,
    time_sec: f64,
    width: u32,
) -> Result<(), MediaError> {
    if let Some(parent) = out_png.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let ffmpeg = find_binary("ffmpeg")?;
    let vf = format!("scale={}:-2", width.max(64));
    let out = Command::new(ffmpeg)
        .args(["-y", "-v", "error", "-ss", &format!("{:.3}", time_sec.max(0.0)), "-i"])
        .arg(path)
        .args(["-frames:v", "1", "-vf", &vf])
        .arg(out_png)
        .output()?;
    if !out.status.success() {
        return Err(MediaError::ProcessFailed(
            String::from_utf8_lossy(&out.stderr).into_owned(),
        ));
    }
    Ok(())
}

pub fn generate_proxy_clip(src: &Path, out_mp4: &Path, max_height: u32) -> Result<(), MediaError> {
    if let Some(parent) = out_mp4.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let ffmpeg = find_binary("ffmpeg")?;
    let vf = format!("scale=-2:{}", max_height.max(180));
    let out = Command::new(ffmpeg)
        .args(["-y", "-v", "error", "-i"])
        .arg(src)
        .args([
            "-vf",
            &vf,
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "23",
            "-g",
            "12",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
        ])
        .arg(out_mp4)
        .output()?;
    if !out.status.success() {
        return Err(MediaError::ProcessFailed(
            String::from_utf8_lossy(&out.stderr).into_owned(),
        ));
    }
    Ok(())
}

#[derive(Debug, Clone, Hash, PartialEq, Eq)]
pub struct FrameCacheKey {
    pub asset_id: String,
    pub frame_bucket: i64,
    pub width: u32,
    pub height: u32,
    pub is_proxy: bool,
}

impl FrameCacheKey {
    pub fn new(asset_id: impl Into<String>, frame_bucket: i64, width: u32, height: u32, is_proxy: bool) -> Self {
        Self {
            asset_id: asset_id.into(),
            frame_bucket,
            width,
            height,
            is_proxy,
        }
    }
}

struct LruNode {
    key: FrameCacheKey,
    bytes: usize,
    frame: Arc<PixelBuffer>,
    prev: Option<usize>,
    next: Option<usize>,
}

/// O(1) exact LRU RAM cache (`512 MB` default, configurable) for decoded full-res and proxy video frames.
pub struct FrameCache {
    max_bytes: usize,
    used_bytes: usize,
    nodes: Vec<Option<LruNode>>,
    free_slots: Vec<usize>,
    index: HashMap<FrameCacheKey, usize>,
    head: Option<usize>,
    tail: Option<usize>,
    pub hits: u64,
    pub misses: u64,
}

impl Default for FrameCache {
    fn default() -> Self {
        Self::with_max_mb(DEFAULT_FRAME_CACHE_MB)
    }
}

impl FrameCache {
    pub fn with_max_mb(mb: usize) -> Self {
        Self {
            max_bytes: mb.saturating_mul(1024 * 1024),
            used_bytes: 0,
            nodes: Vec::new(),
            free_slots: Vec::new(),
            index: HashMap::new(),
            head: None,
            tail: None,
            hits: 0,
            misses: 0,
        }
    }

    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    pub fn set_max_mb(&mut self, mb: usize) {
        self.max_bytes = mb.saturating_mul(1024 * 1024);
        self.evict_to_budget();
    }

    pub fn len(&self) -> usize {
        self.index.len()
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

    fn evict_to_budget(&mut self) {
        while self.used_bytes > self.max_bytes {
            let Some(oldest) = self.head else {
                break;
            };
            self.remove_slot(oldest);
        }
    }

    pub fn get(&mut self, key: &FrameCacheKey) -> Option<Arc<PixelBuffer>> {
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
        self.nodes[idx].as_ref().map(|n| n.frame.clone())
    }

    pub fn insert(&mut self, key: FrameCacheKey, frame: PixelBuffer) -> Arc<PixelBuffer> {
        let bytes = frame.data.len() * std::mem::size_of::<[f32; 4]>();
        let arc = Arc::new(frame);
        if bytes > self.max_bytes {
            return arc;
        }
        if let Some(existing_idx) = self.index.get(&key).copied() {
            self.remove_slot(existing_idx);
        }
        while self.used_bytes + bytes > self.max_bytes {
            let Some(oldest) = self.head else {
                break;
            };
            self.remove_slot(oldest);
        }
        let slot = if let Some(free) = self.free_slots.pop() {
            self.nodes[free] = Some(LruNode {
                key: key.clone(),
                bytes,
                frame: arc.clone(),
                prev: None,
                next: None,
            });
            free
        } else {
            let free = self.nodes.len();
            self.nodes.push(Some(LruNode {
                key: key.clone(),
                bytes,
                frame: arc.clone(),
                prev: None,
                next: None,
            }));
            free
        };
        self.used_bytes += bytes;
        self.index.insert(key, slot);
        self.push_tail(slot);
        arc
    }

    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    pub fn clear(&mut self) {
        self.nodes.clear();
        self.free_slots.clear();
        self.index.clear();
        self.head = None;
        self.tail = None;
        self.used_bytes = 0;
    }
}

