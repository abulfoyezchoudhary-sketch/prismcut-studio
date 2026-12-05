use crate::probe::{find_binary, MediaError};
use prism_color::{ColorSpace, PixelBuffer};
use prism_project::ExportCodec;
use prism_time::FrameRate;
use std::io::Write;
use std::path::Path;
use std::process::{Child, ChildStdin, Command, Stdio};

/// Options controlling 10-bit pipe precision and HDR color signaling during FFmpeg export.
#[derive(Debug, Clone, Copy)]
pub struct SpawnEncodeOptions {
    pub high_bit_depth_10bit: bool,
    pub color_space: ColorSpace,
}

impl Default for SpawnEncodeOptions {
    fn default() -> Self {
        Self {
            high_bit_depth_10bit: false,
            color_space: ColorSpace::Srgb,
        }
    }
}

/// Queries available video/audio encoders supported by the installed `ffmpeg.exe`.
pub fn available_ffmpeg_encoders() -> Vec<String> {
    let Ok(ffmpeg) = find_binary("ffmpeg") else {
        return Vec::new();
    };
    let Ok(out) = Command::new(ffmpeg).args(["-v", "error", "-encoders"]).output() else {
        return Vec::new();
    };
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|line| {
            let trimmed = line.trim_start();
            let mut parts = trimmed.split_whitespace();
            let flags = parts.next()?;
            let name = parts.next()?;
            if (flags.starts_with('V') || flags.starts_with('A')) && flags.len() >= 6 {
                Some(name.to_string())
            } else {
                None
            }
        })
        .collect()
}

/// Writes an uncompressed 16-bit PCM WAV file directly in pure Rust.
pub fn write_wav_pcm16(
    path: &Path,
    samples: &[f32],
    channels: u16,
    sample_rate: u32,
) -> Result<(), MediaError> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let ch = channels.max(1);
    let data_bytes = (samples.len() * 2) as u32;
    let riff_size = 36u32.saturating_add(data_bytes);
    let byte_rate = sample_rate * (ch as u32) * 2;
    let block_align = ch * 2;

    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    f.write_all(b"RIFF")?;
    f.write_all(&riff_size.to_le_bytes())?;
    f.write_all(b"WAVEfmt ")?;
    f.write_all(&16u32.to_le_bytes())?;
    f.write_all(&1u16.to_le_bytes())?; // PCM
    f.write_all(&ch.to_le_bytes())?;
    f.write_all(&sample_rate.to_le_bytes())?;
    f.write_all(&byte_rate.to_le_bytes())?;
    f.write_all(&block_align.to_le_bytes())?;
    f.write_all(&16u16.to_le_bytes())?;
    f.write_all(b"data")?;
    f.write_all(&data_bytes.to_le_bytes())?;
    for &s in samples {
        let clamped = s.clamp(-1.0, 1.0);
        let i = (clamped * 32767.0).round() as i16;
        f.write_all(&i.to_le_bytes())?;
    }
    f.flush()?;
    Ok(())
}

/// Streaming FFmpeg child process that receives 8-bit `rgba` or 16-bit `rgba64le` frames
/// and optional muxed WAV audio.
pub struct FfmpegVideoWriter {
    child: Child,
    stdin: Option<ChildStdin>,
    rgba_scratch: Vec<u8>,
    options: SpawnEncodeOptions,
}

impl FfmpegVideoWriter {
    pub fn spawn(
        output_path: &Path,
        width: u32,
        height: u32,
        fps: FrameRate,
        codec: ExportCodec,
        crf_or_quality: u8,
        audio_wav_path: Option<&Path>,
        audio_bitrate_kbps: u32,
    ) -> Result<Self, MediaError> {
        let default_10bit = matches!(codec, ExportCodec::ProRes422);
        Self::spawn_with_options(
            output_path,
            width,
            height,
            fps,
            codec,
            crf_or_quality,
            audio_wav_path,
            audio_bitrate_kbps,
            SpawnEncodeOptions {
                high_bit_depth_10bit: default_10bit,
                color_space: ColorSpace::Srgb,
            },
        )
    }

    pub fn spawn_with_options(
        output_path: &Path,
        width: u32,
        height: u32,
        fps: FrameRate,
        codec: ExportCodec,
        crf_or_quality: u8,
        audio_wav_path: Option<&Path>,
        audio_bitrate_kbps: u32,
        options: SpawnEncodeOptions,
    ) -> Result<Self, MediaError> {
        if let Some(parent) = output_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let ffmpeg = find_binary("ffmpeg")?;
        let mut cmd = Command::new(ffmpeg);
        let size = format!("{width}x{height}");
        let rate = format!("{}/{}", fps.num, fps.den);
        let in_pix_fmt = if options.high_bit_depth_10bit {
            "rgba64le"
        } else {
            "rgba"
        };

        cmd.args([
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            in_pix_fmt,
            "-s",
            &size,
            "-r",
            &rate,
            "-i",
            "pipe:0",
        ]);

        if let Some(wav) = audio_wav_path {
            cmd.arg("-i").arg(wav);
        }

        let crf = crf_or_quality.to_string();
        match codec {
            ExportCodec::H264 => {
                cmd.args([
                    "-c:v",
                    "libx264",
                    "-preset",
                    "medium",
                    "-crf",
                    &crf,
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                ]);
            }
            ExportCodec::H265 => {
                let out_fmt = if options.high_bit_depth_10bit {
                    "yuv420p10le"
                } else {
                    "yuv420p"
                };
                cmd.args([
                    "-c:v",
                    "libx265",
                    "-crf",
                    &crf,
                    "-pix_fmt",
                    out_fmt,
                    "-tag:v",
                    "hvc1",
                    "-movflags",
                    "+faststart",
                ]);
            }
            ExportCodec::Av1 => {
                let encoders = available_ffmpeg_encoders();
                let out_fmt = if options.high_bit_depth_10bit {
                    "yuv420p10le"
                } else {
                    "yuv420p"
                };
                if encoders.iter().any(|e| e == "libsvtav1") {
                    cmd.args(["-c:v", "libsvtav1", "-crf", &crf, "-pix_fmt", out_fmt]);
                } else {
                    cmd.args([
                        "-c:v",
                        "libaom-av1",
                        "-crf",
                        &crf,
                        "-cpu-used",
                        "6",
                        "-pix_fmt",
                        out_fmt,
                    ]);
                }
            }
            ExportCodec::ProRes422 => {
                cmd.args(["-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le"]);
            }
            ExportCodec::Vp9WebM => {
                cmd.args([
                    "-c:v",
                    "libvpx-vp9",
                    "-crf",
                    &crf,
                    "-b:v",
                    "0",
                    "-pix_fmt",
                    "yuva420p",
                ]);
            }
            ExportCodec::PngSequence => {
                cmd.args(["-c:v", "png"]);
            }
            ExportCodec::JpegSequence => {
                cmd.args(["-c:v", "mjpeg", "-q:v", "2"]);
            }
            ExportCodec::WavAudio => {}
        }

        if !matches!(
            codec,
            ExportCodec::PngSequence | ExportCodec::JpegSequence | ExportCodec::WavAudio
        ) {
            match options.color_space {
                ColorSpace::PqSt2084 => {
                    cmd.args([
                        "-color_primaries",
                        "bt2020",
                        "-color_trc",
                        "smpte2084",
                        "-colorspace",
                        "bt2020nc",
                    ]);
                }
                ColorSpace::HlgArib => {
                    cmd.args([
                        "-color_primaries",
                        "bt2020",
                        "-color_trc",
                        "arib-std-b67",
                        "-colorspace",
                        "bt2020nc",
                    ]);
                }
                ColorSpace::Rec2020 => {
                    cmd.args([
                        "-color_primaries",
                        "bt2020",
                        "-color_trc",
                        "bt2020-10",
                        "-colorspace",
                        "bt2020nc",
                    ]);
                }
                _ => {
                    cmd.args([
                        "-color_primaries",
                        "bt709",
                        "-color_trc",
                        "bt709",
                        "-colorspace",
                        "bt709",
                    ]);
                }
            }
        }

        if audio_wav_path.is_some()
            && !matches!(codec, ExportCodec::PngSequence | ExportCodec::JpegSequence)
        {
            let ab = format!("{}k", audio_bitrate_kbps.max(64));
            match codec {
                ExportCodec::Vp9WebM => cmd.args(["-c:a", "libopus", "-b:a", &ab]),
                ExportCodec::ProRes422 => cmd.args(["-c:a", "pcm_s16le"]),
                _ => cmd.args(["-c:a", "aac", "-b:a", &ab]),
            };
            cmd.arg("-shortest");
        }

        cmd.arg(output_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());

        let mut child = cmd.spawn()?;
        let stdin = child.stdin.take();
        let cap = (width as usize) * (height as usize) * if options.high_bit_depth_10bit { 8 } else { 4 };
        Ok(Self {
            child,
            stdin,
            rgba_scratch: Vec::with_capacity(cap),
            options,
        })
    }

    pub fn write_frame(&mut self, buf: &PixelBuffer) -> Result<(), MediaError> {
        let Some(stdin) = self.stdin.as_mut() else {
            return Err(MediaError::ProcessFailed("ffmpeg stdin closed".into()));
        };
        if self.options.high_bit_depth_10bit {
            self.rgba_scratch = buf.to_srgb_rgba16le(true);
        } else {
            self.rgba_scratch = buf.to_srgb_rgba8(true);
        }
        stdin.write_all(&self.rgba_scratch)?;
        Ok(())
    }

    pub fn finish(mut self) -> Result<(), MediaError> {
        drop(self.stdin.take());
        let output = self.child.wait_with_output()?;
        if !output.status.success() {
            return Err(MediaError::ProcessFailed(
                String::from_utf8_lossy(&output.stderr).into_owned(),
            ));
        }
        Ok(())
    }
}

