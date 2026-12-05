use prism_color::ColorSpace;
use prism_project::{MediaAsset, MediaAssetExt, MediaKind, MediaStatus};
use prism_time::{FrameRate, Tick};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum MediaError {
    #[error("required binary `{0}` not found on PATH or application bin directory")]
    BinaryMissing(&'static str),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("FFmpeg/FFprobe failed: {0}")]
    ProcessFailed(String),
    #[error("invalid JSON from ffprobe: {0}")]
    Json(#[from] serde_json::Error),
    #[error("unsupported or empty media stream in {0}")]
    NoStreams(String),
}

static FFMPEG_CACHE: OnceLock<PathBuf> = OnceLock::new();
static FFPROBE_CACHE: OnceLock<PathBuf> = OnceLock::new();

fn search_binary(name: &'static str) -> Option<PathBuf> {
    let candidates = if cfg!(windows) {
        vec![format!("{name}.exe"), name.to_string()]
    } else {
        vec![name.to_string()]
    };

    // 1. Check alongside the running executable (for self-contained desktop builds/installers)
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for rel in ["", "bin", "ffmpeg", "..\\bin", "../bin"] {
                let probe_dir = if rel.is_empty() {
                    dir.to_path_buf()
                } else {
                    dir.join(rel)
                };
                for c in &candidates {
                    let p = probe_dir.join(c);
                    if p.is_file() {
                        return Some(p);
                    }
                }
            }
        }
    }

    // 2. Fall back to environment PATH
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            for c in &candidates {
                let p = dir.join(c);
                if p.is_file() {
                    return Some(p);
                }
            }
        }
    }
    None
}

/// Resolves `ffmpeg` or `ffprobe` (`ffmpeg.exe` / `ffprobe.exe` on Windows),
/// checking the portable executable directory before `PATH`.
pub fn find_binary(name: &'static str) -> Result<PathBuf, MediaError> {
    let slot = match name {
        "ffmpeg" => Some(&FFMPEG_CACHE),
        "ffprobe" => Some(&FFPROBE_CACHE),
        _ => None,
    };
    if let Some(cell) = slot {
        if let Some(cached) = cell.get() {
            if cached.is_file() {
                return Ok(cached.clone());
            }
        }
        if let Some(found) = search_binary(name) {
            let _ = cell.set(found.clone());
            return Ok(found);
        }
        return Err(MediaError::BinaryMissing(name));
    }
    search_binary(name).ok_or(MediaError::BinaryMissing(name))
}

/// Computes a fast O(1)-I/O 64-bit FNV-1a fingerprint over file length and head/middle/tail 64 KB chunks.
pub fn compute_quick_hash(path: &Path) -> Result<String, MediaError> {
    let mut f = File::open(path)?;
    let len = f.metadata()?.len();
    let mut h: u64 = 0xcbf29ce484222325;
    let fnv_step = |acc: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *acc ^= b as u64;
            *acc = acc.wrapping_mul(0x100000001b3);
        }
    };
    fnv_step(&mut h, &len.to_le_bytes());

    let chunk = 65_536usize;
    let mut buf = vec![0u8; chunk];
    let offsets = if len <= (chunk as u64) * 3 {
        vec![0u64]
    } else {
        vec![0u64, len / 2 - (chunk as u64 / 2), len - chunk as u64]
    };

    for off in offsets {
        f.seek(SeekFrom::Start(off))?;
        let n = f.read(&mut buf)?;
        if n > 0 {
            fnv_step(&mut h, &buf[..n]);
        }
    }
    Ok(format!("{h:016x}"))
}

#[derive(Debug, Clone)]
pub struct ImageSequenceInfo {
    pub directory: PathBuf,
    /// Printf-style pattern such as `<dir>/frame_%04d.png`.
    pub pattern: String,
    pub start_frame: i64,
    pub end_frame: i64,
    pub frame_count: usize,
    pub digit_width: usize,
    pub prefix: String,
    pub extension: String,
}

impl ImageSequenceInfo {
    /// Resolves the concrete path on disk for frame number `frame_num`.
    pub fn frame_path(&self, frame_num: i64) -> PathBuf {
        let clamped = frame_num.clamp(self.start_frame, self.end_frame.max(self.start_frame));
        let num_str = if self.digit_width > 0 {
            format!("{:0width$}", clamped, width = self.digit_width)
        } else {
            clamped.to_string()
        };
        let dot_ext = if self.extension.is_empty() {
            String::new()
        } else {
            format!(".{}", self.extension)
        };
        self.directory
            .join(format!("{}{}{}", self.prefix, num_str, dot_ext))
    }
}

/// Inspects whether `first_frame` belongs to a numbered image sequence (e.g., `frame_0001.png`..`frame_0120.png`).
pub fn detect_image_sequence(first_frame: &Path) -> Option<ImageSequenceInfo> {
    let dir = first_frame.parent()?;
    let ext = first_frame.extension()?.to_str()?;
    let ext_lower = ext.to_ascii_lowercase();
    if !matches!(
        ext_lower.as_str(),
        "png" | "jpg" | "jpeg" | "tif" | "tiff" | "bmp" | "webp" | "exr" | "dpx"
    ) {
        return None;
    }
    let stem = first_frame.file_stem()?.to_str()?;
    let digit_start = stem
        .char_indices()
        .rev()
        .take_while(|(_, c)| c.is_ascii_digit())
        .last()
        .map(|(idx, _)| idx)?;
    let prefix = &stem[..digit_start];
    let digits = &stem[digit_start..];
    if digits.is_empty() {
        return None;
    }
    let digit_width = digits.len();

    let mut frame_nums = Vec::new();
    for entry in std::fs::read_dir(dir).ok()?.flatten() {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let Some(e) = p.extension().and_then(|x| x.to_str()) else {
            continue;
        };
        if !e.eq_ignore_ascii_case(ext) {
            continue;
        }
        let Some(s) = p.file_stem().and_then(|x| x.to_str()) else {
            continue;
        };
        if let Some(rest) = s.strip_prefix(prefix) {
            if !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()) {
                if let Ok(idx) = rest.parse::<i64>() {
                    frame_nums.push(idx);
                }
            }
        }
    }

    frame_nums.sort_unstable();
    frame_nums.dedup();
    if frame_nums.len() < 2 {
        return None;
    }

    let start_frame = *frame_nums.first()?;
    let end_frame = *frame_nums.last()?;
    let pattern = dir
        .join(format!("{prefix}%0{digit_width}d.{ext}"))
        .to_string_lossy()
        .into_owned();

    Some(ImageSequenceInfo {
        directory: dir.to_path_buf(),
        pattern,
        start_frame,
        end_frame,
        frame_count: frame_nums.len(),
        digit_width,
        prefix: prefix.to_string(),
        extension: ext.to_string(),
    })
}

#[derive(Debug, Clone)]
pub struct ProbeInfo {
    pub width: u32,
    pub height: u32,
    pub fps: FrameRate,
    pub duration_sec: f64,
    pub has_video: bool,
    pub is_image: bool,
    pub has_audio: bool,
    pub audio_channels: u16,
    pub audio_sample_rate: u32,
    pub video_codec: String,
    pub audio_codec: String,
    pub color_space: ColorSpace,
    pub bit_depth: u8,
    pub metadata: BTreeMap<String, String>,
}

#[derive(Deserialize)]
struct RawFfprobe {
    #[serde(default)]
    streams: Vec<RawStream>,
    format: Option<RawFormat>,
}

#[derive(Deserialize)]
struct RawStream {
    codec_type: Option<String>,
    codec_name: Option<String>,
    pix_fmt: Option<String>,
    width: Option<u32>,
    height: Option<u32>,
    r_frame_rate: Option<String>,
    avg_frame_rate: Option<String>,
    duration: Option<String>,
    channels: Option<u16>,
    sample_rate: Option<String>,
    color_transfer: Option<String>,
    color_primaries: Option<String>,
    color_space: Option<String>,
    bits_per_raw_sample: Option<String>,
}

#[derive(Deserialize)]
struct RawFormat {
    format_name: Option<String>,
    duration: Option<String>,
    tags: Option<BTreeMap<String, String>>,
}

fn parse_rational_fps(s: &str) -> Option<FrameRate> {
    let parts: Vec<&str> = s.split('/').collect();
    if parts.len() == 2 {
        let n: u32 = parts[0].trim().parse().ok()?;
        let d: u32 = parts[1].trim().parse().ok()?;
        if n > 0 && d > 0 {
            return Some(FrameRate {
                num: n,
                den: d,
                drop_frame: (n == 30_000 && d == 1001) || (n == 60_000 && d == 1001),
            });
        }
    } else if let Ok(v) = s.trim().parse::<f64>() {
        if v > 0.0 && v.is_finite() {
            return Some(FrameRate {
                num: (v * 1000.0).round() as u32,
                den: 1000,
                drop_frame: false,
            });
        }
    }
    None
}

fn detect_stream_color_space(st: &RawStream, metadata: &BTreeMap<String, String>) -> ColorSpace {
    for (k, v) in metadata {
        let kl = k.to_ascii_lowercase();
        let vl = v.to_ascii_lowercase();
        if vl.contains("slog3") || vl.contains("s-log3") || kl.contains("slog3") {
            return ColorSpace::SonySLog3;
        }
        if vl.contains("logc") || vl.contains("arri") {
            return ColorSpace::ArriLogC3;
        }
        if vl.contains("acescg") {
            return ColorSpace::ACEScg;
        }
        if vl.contains("davinci") && vl.contains("wide") {
            return ColorSpace::DaVinciWideGamut;
        }
    }
    if let Some(tr) = st.color_transfer.as_deref() {
        let tl = tr.to_ascii_lowercase();
        if tl.contains("smpte2084") || tl.contains("pq") {
            return ColorSpace::PqSt2084;
        }
        if tl.contains("arib-std-b67") || tl.contains("hlg") {
            return ColorSpace::HlgArib;
        }
        if tl == "linear" {
            return ColorSpace::LinearSrgb;
        }
        if tl.contains("smpte432") || tl.contains("display-p3") {
            return ColorSpace::DisplayP3;
        }
        if tl.contains("bt709") || tl.contains("bt1361") {
            return ColorSpace::Rec709;
        }
    }
    if let Some(pr) = st.color_primaries.as_deref() {
        let pl = pr.to_ascii_lowercase();
        if pl.contains("bt2020") {
            return ColorSpace::Rec2020;
        }
        if pl.contains("smpte432") || pl.contains("display") {
            return ColorSpace::DisplayP3;
        }
    }
    if let Some(cs) = st.color_space.as_deref() {
        let cl = cs.to_ascii_lowercase();
        if cl.contains("bt2020") {
            return ColorSpace::Rec2020;
        }
        if cl.contains("bt709") {
            return ColorSpace::Rec709;
        }
    }
    ColorSpace::Srgb
}

fn detect_bit_depth(st: &RawStream) -> u8 {
    if let Some(b) = st.bits_per_raw_sample.as_deref().and_then(|s| s.parse::<u8>().ok()) {
        if b >= 8 {
            return b;
        }
    }
    if let Some(pf) = st.pix_fmt.as_deref() {
        if pf.contains("16") || pf.contains("64") || pf.contains("f32") || pf.contains("gbrpf") {
            return 16;
        }
        if pf.contains("12") || pf.contains("48") {
            return 12;
        }
        if pf.contains("10") {
            return 10;
        }
    }
    8
}

/// Inspects a local media file with `ffprobe`, including HDR/Log color tags and bit depth.
pub fn ffprobe_inspect(path: &Path) -> Result<ProbeInfo, MediaError> {
    let ffprobe = find_binary("ffprobe")?;
    let out = Command::new(ffprobe)
        .args([
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
        ])
        .arg(path)
        .output()?;
    if !out.status.success() {
        return Err(MediaError::ProcessFailed(
            String::from_utf8_lossy(&out.stderr).into_owned(),
        ));
    }
    let parsed: RawFfprobe = serde_json::from_slice(&out.stdout)?;
    if parsed.streams.is_empty() {
        return Err(MediaError::NoStreams(path.display().to_string()));
    }

    let mut info = ProbeInfo {
        width: 0,
        height: 0,
        fps: FrameRate::FPS_30,
        duration_sec: 0.0,
        has_video: false,
        is_image: false,
        has_audio: false,
        audio_channels: 0,
        audio_sample_rate: 48_000,
        video_codec: String::new(),
        audio_codec: String::new(),
        color_space: ColorSpace::Srgb,
        bit_depth: 8,
        metadata: BTreeMap::new(),
    };

    if let Some(fmt) = &parsed.format {
        if let Some(d) = &fmt.duration {
            info.duration_sec = d.parse().unwrap_or(0.0);
        }
        if let Some(tags) = &fmt.tags {
            info.metadata = tags.clone();
        }
        if let Some(name) = &fmt.format_name {
            if name.contains("image2") || name.contains("png_pipe") || name.contains("jpeg_pipe") {
                info.is_image = true;
            }
        }
    }

    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    if matches!(
        ext.as_str(),
        "png" | "jpg" | "jpeg" | "bmp" | "webp" | "tif" | "tiff" | "exr" | "dpx"
    ) {
        info.is_image = true;
    }

    for st in &parsed.streams {
        match st.codec_type.as_deref() {
            Some("video") if !info.has_video => {
                info.has_video = true;
                info.width = st.width.unwrap_or(0);
                info.height = st.height.unwrap_or(0);
                info.video_codec = st.codec_name.clone().unwrap_or_default();
                if let Some(rate) = st.avg_frame_rate.as_deref().and_then(parse_rational_fps) {
                    info.fps = rate;
                } else if let Some(rate) = st.r_frame_rate.as_deref().and_then(parse_rational_fps) {
                    info.fps = rate;
                }
                if info.duration_sec <= 0.0 {
                    if let Some(d) = &st.duration {
                        info.duration_sec = d.parse().unwrap_or(0.0);
                    }
                }
                info.color_space = detect_stream_color_space(st, &info.metadata);
                info.bit_depth = detect_bit_depth(st);
            }
            Some("audio") if !info.has_audio => {
                info.has_audio = true;
                info.audio_channels = st.channels.unwrap_or(2);
                info.audio_sample_rate = st
                    .sample_rate
                    .as_deref()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(48_000);
                info.audio_codec = st.codec_name.clone().unwrap_or_default();
                if info.duration_sec <= 0.0 {
                    if let Some(d) = &st.duration {
                        info.duration_sec = d.parse().unwrap_or(0.0);
                    }
                }
            }
            _ => {}
        }
    }

    if info.is_image && info.duration_sec <= 0.0 {
        info.duration_sec = 5.0;
    }

    Ok(info)
}

/// Probes a file or numbered image sequence and builds both `MediaAsset` and `MediaAssetExt`.
pub fn import_media_asset_with_ext(
    path: &Path,
    id: String,
    detect_sequence: bool,
) -> Result<(MediaAsset, MediaAssetExt), MediaError> {
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("Media")
        .to_string();
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    let quick_hash = compute_quick_hash(path).ok();

    if ext == "cube" {
        let asset = MediaAsset {
            id,
            name,
            path: path.to_path_buf(),
            proxy_path: None,
            kind: MediaKind::Lut,
            status: if path.exists() {
                MediaStatus::Online
            } else {
                MediaStatus::Missing
            },
            width: 0,
            height: 0,
            fps: FrameRate::FPS_30,
            duration: Tick::ZERO,
            has_audio: false,
            audio_channels: 0,
            audio_sample_rate: 48_000,
            codec: "cube_lut".into(),
            color_space: ColorSpace::LinearSrgb,
            solid_color: None,
            tags: vec!["lut".into()],
            metadata: BTreeMap::new(),
            waveform_peaks: Vec::new(),
        };
        let asset_ext = MediaAssetExt {
            lut_path: Some(path.to_path_buf()),
            quick_hash,
            source_color_space: ColorSpace::LinearSrgb,
            ..Default::default()
        };
        return Ok((asset, asset_ext));
    }

    if detect_sequence {
        if let Some(seq_info) = detect_image_sequence(path) {
            let first = seq_info.frame_path(seq_info.start_frame);
            let info = ffprobe_inspect(&first)?;
            let fps = FrameRate::FPS_24;
            let frame_span = (seq_info.end_frame - seq_info.start_frame + 1).max(1) as f64;
            let mut metadata = info.metadata;
            metadata.insert("sequence_pattern".into(), seq_info.pattern.clone());
            metadata.insert("bit_depth".into(), info.bit_depth.to_string());
            let asset = MediaAsset {
                id,
                name: format!(
                    "{}[{}-{}].{}",
                    seq_info.prefix, seq_info.start_frame, seq_info.end_frame, seq_info.extension
                ),
                path: first,
                proxy_path: None,
                kind: MediaKind::ImageSequence,
                status: MediaStatus::Online,
                width: info.width,
                height: info.height,
                fps,
                duration: Tick::from_seconds(frame_span / fps.as_f64()),
                has_audio: false,
                audio_channels: 0,
                audio_sample_rate: 48_000,
                codec: info.video_codec,
                color_space: info.color_space,
                solid_color: None,
                tags: vec!["sequence".into()],
                metadata,
                waveform_peaks: Vec::new(),
            };
            let asset_ext = MediaAssetExt {
                is_image_sequence: true,
                sequence_pattern: Some(seq_info.pattern),
                sequence_start_frame: seq_info.start_frame,
                sequence_end_frame: seq_info.end_frame,
                source_color_space: info.color_space,
                quick_hash,
                ..Default::default()
            };
            return Ok((asset, asset_ext));
        }
    }

    let info = ffprobe_inspect(path)?;
    let kind = if info.has_video {
        if info.is_image {
            MediaKind::Image
        } else {
            MediaKind::Video
        }
    } else if info.has_audio {
        MediaKind::Audio
    } else {
        return Err(MediaError::NoStreams(path.display().to_string()));
    };

    let mut metadata = info.metadata;
    metadata.insert("bit_depth".into(), info.bit_depth.to_string());
    let asset = MediaAsset {
        id,
        name,
        path: path.to_path_buf(),
        proxy_path: None,
        kind,
        status: MediaStatus::Online,
        width: info.width,
        height: info.height,
        fps: info.fps,
        duration: Tick::from_seconds(info.duration_sec.max(0.05)),
        has_audio: info.has_audio,
        audio_channels: info.audio_channels,
        audio_sample_rate: info.audio_sample_rate,
        codec: if info.has_video {
            info.video_codec
        } else {
            info.audio_codec
        },
        color_space: info.color_space,
        solid_color: None,
        tags: Vec::new(),
        metadata,
        waveform_peaks: Vec::new(),
    };
    let asset_ext = MediaAssetExt {
        source_color_space: info.color_space,
        quick_hash,
        ..Default::default()
    };
    Ok((asset, asset_ext))
}

/// Probes a file on disk (or recognizes `.cube` LUT files) and builds a `MediaAsset`.
pub fn import_media_asset(path: &Path, id: String) -> Result<MediaAsset, MediaError> {
    Ok(import_media_asset_with_ext(path, id, false)?.0)
}

