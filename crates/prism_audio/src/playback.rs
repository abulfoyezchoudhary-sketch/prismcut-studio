use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::Arc;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum AudioError {
    #[error("no audio output device available")]
    NoOutputDevice,
    #[error("audio device configuration error: {0}")]
    DeviceConfig(String),
    #[error("audio stream error: {0}")]
    Stream(String),
}

/// Wait-free lock-free SPSC stereo ring buffer (`AtomicU32` slots storing `f32::to_bits()`),
/// eliminating mutex contention and priority inversion inside `cpal` real-time audio callbacks.
struct LockFreeAudioRing {
    buf: Box<[AtomicU32]>,
    capacity: usize,
    read_pos: AtomicUsize,
    write_pos: AtomicUsize,
}

impl LockFreeAudioRing {
    fn new(max_floats: usize) -> Self {
        let cap = (max_floats.max(4096) / 2) * 2;
        let vec: Vec<AtomicU32> = (0..cap).map(|_| AtomicU32::new(0.0_f32.to_bits())).collect();
        Self {
            buf: vec.into_boxed_slice(),
            capacity: cap,
            read_pos: AtomicUsize::new(0),
            write_pos: AtomicUsize::new(0),
        }
    }

    #[inline]
    fn available_read(&self) -> usize {
        self.write_pos
            .load(Ordering::Acquire)
            .saturating_sub(self.read_pos.load(Ordering::Relaxed))
    }

    #[inline]
    fn available_write(&self) -> usize {
        let used = self
            .write_pos
            .load(Ordering::Relaxed)
            .saturating_sub(self.read_pos.load(Ordering::Acquire));
        self.capacity.saturating_sub(used + 2)
    }

    fn push_stereo(&self, interleaved: &[f32]) {
        let even_len = (interleaved.len() / 2) * 2;
        if even_len == 0 {
            return;
        }
        // Drop oldest frames cleanly if producer outpaces consumer beyond cap.
        let need = even_len.min(self.capacity - 2);
        let avail = self.available_write();
        if need > avail {
            let skip = ((need - avail + 1) / 2) * 2;
            self.read_pos.fetch_add(skip, Ordering::AcqRel);
        }
        let start = self.write_pos.load(Ordering::Relaxed);
        let offset = even_len - need;
        for i in 0..need {
            let slot = (start + i) % self.capacity;
            self.buf[slot].store(interleaved[offset + i].to_bits(), Ordering::Relaxed);
        }
        self.write_pos.store(start + need, Ordering::Release);
    }

    #[inline]
    fn pop_stereo(&self) -> Option<[f32; 2]> {
        let r = self.read_pos.load(Ordering::Relaxed);
        let w = self.write_pos.load(Ordering::Acquire);
        if w.saturating_sub(r) < 2 {
            return None;
        }
        let l = f32::from_bits(self.buf[r % self.capacity].load(Ordering::Relaxed));
        let ri = f32::from_bits(self.buf[(r + 1) % self.capacity].load(Ordering::Relaxed));
        self.read_pos.store(r + 2, Ordering::Release);
        Some([l, ri])
    }

    fn clear(&self) {
        let w = self.write_pos.load(Ordering::Acquire);
        self.read_pos.store(w, Ordering::Release);
    }
}

/// Real-time lock-free stereo ring-buffer audio player powered by `cpal` with automatic rate matching.
pub struct AudioOutputPlayer {
    ring: Arc<LockFreeAudioRing>,
    _stream: cpal::Stream,
    pub sample_rate: u32,
}

impl AudioOutputPlayer {
    pub fn try_new() -> Result<Self, AudioError> {
        let host = cpal::default_host();
        let device = host
            .default_output_device()
            .ok_or(AudioError::NoOutputDevice)?;
        let default_cfg = device
            .default_output_config()
            .map_err(|e| AudioError::DeviceConfig(e.to_string()))?;

        let sample_rate = default_cfg.sample_rate();
        let channels = default_cfg.channels().max(1) as usize;
        // ~1.5s stereo float capacity
        let ring = Arc::new(LockFreeAudioRing::new((sample_rate as usize) * 3));
        let ring_cb = Arc::clone(&ring);

        let err_fn = |err| {
            eprintln!("Audio output stream warning: {err}");
        };

        let config: cpal::StreamConfig = default_cfg.into();
        let stream = device
            .build_output_stream(
                config,
                move |data: &mut [f32], _: &cpal::OutputCallbackInfo| {
                    for frame in data.chunks_mut(channels) {
                        let [l, r] = ring_cb.pop_stereo().unwrap_or([0.0, 0.0]);
                        if channels == 1 {
                            frame[0] = 0.5 * (l + r);
                        } else {
                            frame[0] = l;
                            frame[1] = r;
                            for extra in frame.iter_mut().skip(2) {
                                *extra = 0.0;
                            }
                        }
                    }
                },
                err_fn,
                None,
            )
            .map_err(|e| AudioError::Stream(e.to_string()))?;

        stream.play().map_err(|e| AudioError::Stream(e.to_string()))?;

        Ok(Self {
            ring,
            _stream: stream,
            sample_rate,
        })
    }

    pub fn push_stereo(&self, interleaved: &[f32]) {
        self.ring.push_stereo(interleaved);
    }

    /// Resamples interleaved stereo from `src_sample_rate` to `self.sample_rate` before pushing.
    pub fn push_stereo_resampled(&self, interleaved: &[f32], src_sample_rate: u32) {
        if src_sample_rate == self.sample_rate || src_sample_rate == 0 || interleaved.len() < 4 {
            self.push_stereo(interleaved);
            return;
        }
        let src_frames = interleaved.len() / 2;
        let ratio = self.sample_rate as f64 / src_sample_rate as f64;
        let dst_frames = ((src_frames as f64) * ratio).round().max(1.0) as usize;
        let mut out = Vec::with_capacity(dst_frames * 2);
        for d in 0..dst_frames {
            let sp = (d as f64) / ratio;
            let i0 = (sp.floor() as usize).min(src_frames - 1);
            let i1 = (i0 + 1).min(src_frames - 1);
            let t = (sp - i0 as f64) as f32;
            let l0 = interleaved[i0 * 2];
            let r0 = interleaved[i0 * 2 + 1];
            let l1 = interleaved[i1 * 2];
            let r1 = interleaved[i1 * 2 + 1];
            out.push(l0 + (l1 - l0) * t);
            out.push(r0 + (r1 - r0) * t);
        }
        self.push_stereo(&out);
    }

    pub fn buffered_frames(&self) -> usize {
        self.ring.available_read() / 2
    }

    pub fn clear(&self) {
        self.ring.clear();
    }
}

