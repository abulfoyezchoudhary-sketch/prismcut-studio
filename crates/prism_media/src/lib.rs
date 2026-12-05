//! PrismCut Studio media engine: FFprobe metadata inspection, persistent FFmpeg stream reader,
//! 16-bit HDR/Log decoding, image-sequence import, quick-hash deduplication,
//! O(1) configurable 512+ MB RAM LRU frame cache, proxy/thumbnail generation, and 8/10-bit export.

pub mod decode;
pub mod encode;
pub mod probe;

pub use decode::{
    compute_waveform_peaks, decode_audio_f32, decode_image_sequence_frame, decode_video_frame,
    decode_video_frame_16bit, decode_video_frame_ex, generate_proxy_clip, generate_thumbnail,
    FrameCache, FrameCacheKey, PersistentFrameReader, DEFAULT_FRAME_CACHE_MB,
    STREAM_READAHEAD_MAX_SKIP_FRAMES,
};
pub use encode::{available_ffmpeg_encoders, write_wav_pcm16, FfmpegVideoWriter, SpawnEncodeOptions};
pub use probe::{
    compute_quick_hash, detect_image_sequence, ffprobe_inspect, find_binary, import_media_asset,
    import_media_asset_with_ext, ImageSequenceInfo, MediaError, ProbeInfo,
};

#[cfg(test)]
mod tests {
    use super::*;
    use prism_color::PixelBuffer;
    use prism_project::MediaKind;
    use std::process::Command;

    #[test]
    fn probe_decode_and_audio_roundtrip_via_ffmpeg() {
        let dir = std::env::temp_dir().join("prismcut_media_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mp4 = dir.join("synthetic.mp4");
        let thumb = dir.join("thumb.png");

        let ffmpeg = find_binary("ffmpeg").expect("ffmpeg.exe required on PATH");
        let status = Command::new(&ffmpeg)
            .args([
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=320x180:rate=30:duration=1.0",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=48000:duration=1.0,volume=4.0",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                mp4.to_str().unwrap(),
            ])
            .status()
            .expect("spawn ffmpeg");
        assert!(status.success(), "ffmpeg synthetic generation failed");

        let (asset, ext) = import_media_asset_with_ext(&mp4, "asset_test_1".into(), false)
            .expect("import media");
        assert_eq!(asset.kind, MediaKind::Video);
        assert_eq!(asset.width, 320);
        assert_eq!(asset.height, 180);
        assert!(asset.has_audio);
        assert!(asset.duration.to_seconds() >= 0.85);
        assert!(ext.quick_hash.as_deref().map(|h| h.len()) == Some(16));

        // Persistent reader reuses single process across sequential frames
        let mut reader = PersistentFrameReader::new(
            &mp4,
            320,
            180,
            30.0,
            false,
            prism_color::ColorSpace::Srgb,
        );
        let f0 = reader.read_frame_at(0.1).expect("decode sequential frame 0");
        let f1 = reader.read_frame_at(0.1333).expect("decode sequential frame 1");
        let f2 = reader.read_frame_at(0.2).expect("decode sequential frame 2");
        assert_eq!(reader.spawn_count, 1, "sequential read should only spawn once");
        assert!(reader.sequential_reads >= 3);
        assert!(f0.rmse(&f2) > 0.001, "sequential frames should advance");

        let p0 = f1.get_clamped(10, 10);
        let p1 = f1.get_clamped(200, 100);
        assert!(
            (p0[0] - p1[0]).abs() + (p0[1] - p1[1]).abs() + (p0[2] - p1[2]).abs() > 0.02,
            "decoded frame appears uniform"
        );

        // 16-bit decode path works
        let f16 = decode_video_frame_16bit(&mp4, 0.4, 160, 90, prism_color::ColorSpace::Srgb)
            .expect("16bit decode");
        assert_eq!(f16.width, 160);

        let pcm = decode_audio_f32(&mp4, 48_000, 2).expect("decode audio");
        assert!(pcm.len() > 40_000);
        let peaks = compute_waveform_peaks(&pcm, 2, 64);
        assert_eq!(peaks.len(), 64);
        assert!(peaks.iter().any(|&v| v > 0.2));

        generate_thumbnail(&mp4, &thumb, 0.3, 160).expect("thumbnail");
        assert!(thumb.exists());

        // ProRes 10-bit encode roundtrip check
        let mov = dir.join("prores_out.mov");
        let mut writer = FfmpegVideoWriter::spawn(
            &mov,
            64,
            64,
            prism_time::FrameRate::FPS_24,
            prism_project::ExportCodec::ProRes422,
            3,
            None,
            0,
        )
        .expect("spawn prores writer");
        let plate = PixelBuffer::filled(64, 64, [0.25, 0.65, 0.9, 1.0]);
        for _ in 0..4 {
            writer.write_frame(&plate).expect("write prores frame");
        }
        writer.finish().expect("finish prores");
        let p_info = ffprobe_inspect(&mov).expect("probe prores");
        assert!(p_info.bit_depth >= 10, "expected >=10bit prores, got {}", p_info.bit_depth);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn o1_lru_frame_cache_distinguishes_proxy_and_evicts() {
        let mut cache = FrameCache::with_max_mb(1); // 1 MB budget
        assert_eq!(cache.max_bytes(), 1024 * 1024);
        let big = PixelBuffer::new(256, 256); // ~1 MB exactly (256*256*16 bytes)
        let k_full = FrameCacheKey::new("a1", 5, 256, 256, false);
        let k_proxy = FrameCacheKey::new("a1", 5, 256, 256, true);
        cache.insert(k_full.clone(), big.clone());
        assert!(cache.get(&k_full).is_some());
        assert!(cache.get(&k_proxy).is_none());

        cache.insert(k_proxy.clone(), big);
        // Full should be evicted since budget is 1 MB
        assert!(cache.get(&k_full).is_none());
        assert!(cache.get(&k_proxy).is_some());
    }
}

