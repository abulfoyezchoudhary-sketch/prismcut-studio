//! PrismCut Studio GPU compute & texture pipeline powered by `wgpu` with safe CPU fallback.

use bytemuck::{Pod, Zeroable};
pub mod kernels;
pub mod pipelines;
pub mod pool;
pub use kernels::{apply_effect_gpu_with_fallback, apply_transition_with_fallback};
pub use pipelines::{
    apply_deep_glow_with_fallback, apply_gaussian_blur_with_fallback, blend_layers_with_fallback,
};
pub use pool::GpuResourcePool;

use prism_color::PixelBuffer;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use thiserror::Error;

/// Maximum GPU pool budget (kept <= 256 MB to stay safe on 512 MB VRAM integrated GPUs).
pub const DEFAULT_GPU_POOL_BUDGET_BYTES: usize = 256 * 1024 * 1024;

#[derive(Debug, Error)]
pub enum GpuError {
    #[error("no suitable GPU adapter found")]
    NoAdapter,
    #[error("failed to request GPU device: {0}")]
    DeviceRequest(String),
    #[error("buffer dimension overflow or empty frame")]
    InvalidDimensions,
    #[error("GPU readback failed")]
    ReadbackFailed,
    #[error("requested GPU memory ({requested} bytes) exceeds VRAM budget ({budget} bytes)")]
    VramBudgetExceeded { requested: usize, budget: usize },
    #[error("GPU device encountered an uncaptured driver or validation error")]
    DeviceError,
}

#[derive(Debug, Clone)]
pub struct GpuCapabilities {
    pub adapter_name: String,
    pub backend: wgpu::Backend,
    pub device_type: wgpu::DeviceType,
    pub max_texture_dimension_2d: u32,
    pub vram_budget_bytes: usize,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ColorGradeUniforms {
    width: u32,
    height: u32,
    pivot: f32,
    contrast: f32,
    saturation: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    lift: [f32; 4],
    gamma: [f32; 4],
    gain: [f32; 4],
    offset: [f32; 4],
}

const COLOR_ADJUST_WGSL: &str = r#"
struct Params {
    width: u32,
    height: u32,
    pivot: f32,
    contrast: f32,
    saturation: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    lift: vec4<f32>,
    gamma: vec4<f32>,
    gain: vec4<f32>,
    offset: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> src_buf: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_buf: array<vec4<f32>>;

@compute @workgroup_size(8, 8, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let idx = gid.y * params.width + gid.x;
    let p = src_buf[idx];
    let a = clamp(p.a, 0.0, 1.0);
    if (a <= 1e-6) {
        dst_buf[idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return;
    }
    let inv_a = 1.0 / a;
    let rgb = p.rgb * inv_a;
    let clamped_rgb = clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    let x = rgb * params.gain.xyz + params.lift.xyz * (vec3<f32>(1.0) - clamped_rgb) + params.offset.xyz;
    let g_clamped = clamp(params.gamma.xyz, vec3<f32>(0.2), vec3<f32>(4.0));
    var c = pow(max(x, vec3<f32>(0.0)), vec3<f32>(1.0) / g_clamped);
    c = max((c - vec3<f32>(params.pivot)) * params.contrast + vec3<f32>(params.pivot), vec3<f32>(0.0));
    let luma = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    c = max(vec3<f32>(luma) + (c - vec3<f32>(luma)) * params.saturation, vec3<f32>(0.0));
    dst_buf[idx] = vec4<f32>(c * a, a);
}
"#;

pub struct GpuContext {
    pub device: Arc<wgpu::Device>,
    pub queue: Arc<wgpu::Queue>,
    pub capabilities: GpuCapabilities,
    color_pipeline: wgpu::ComputePipeline,
    color_bind_group_layout: wgpu::BindGroupLayout,
    pub(crate) compute_cache: pipelines::ComputeCacheSlot,
    pub(crate) fx_cache: std::sync::OnceLock<pipelines::FxComputePipelines>,
    pub pool: pool::GpuResourcePool,
    pub(crate) device_healthy: Arc<AtomicBool>,
}

impl GpuContext {
    /// Probes the host GPU using DX12 / Vulkan / GL via `wgpu` and builds core compute pipelines.
    pub fn new_headless() -> Result<Self, GpuError> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .map_err(|_| GpuError::NoAdapter)?;

        let info = adapter.get_info();
        let limits = adapter.limits();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("prism_gpu_headless_device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::downlevel_defaults().using_resolution(limits.clone()),
            memory_hints: wgpu::MemoryHints::MemoryUsage,
            ..Default::default()
        }))
        .map_err(|e| GpuError::DeviceRequest(e.to_string()))?;

        Ok(Self::from_existing(
            Arc::new(device),
            Arc::new(queue),
            info,
            limits.max_texture_dimension_2d,
        ))
    }

    pub fn from_existing(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        info: wgpu::AdapterInfo,
        max_texture_dimension_2d: u32,
    ) -> Self {
        let device_healthy = Arc::new(AtomicBool::new(true));
        let health_flag = Arc::clone(&device_healthy);
        device.on_uncaptured_error(Arc::new(move |_err| {
            health_flag.store(false, Ordering::Release);
        }));
        let lost_flag = Arc::clone(&device_healthy);
        device.set_device_lost_callback(move |_reason, _msg| {
            lost_flag.store(false, Ordering::Release);
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("prism_color_adjust_wgsl"),
            source: wgpu::ShaderSource::Wgsl(COLOR_ADJUST_WGSL.into()),
        });

        let color_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("prism_color_adjust_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("prism_color_adjust_pl"),
            bind_group_layouts: &[Some(&color_bind_group_layout)],
            immediate_size: 0,
        });

        let color_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("prism_color_adjust_pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("cs_main"),
            compilation_options: Default::default(),
            cache: None,
        });

        Self {
            device,
            queue,
            capabilities: GpuCapabilities {
                adapter_name: info.name,
                backend: info.backend,
                device_type: info.device_type,
                max_texture_dimension_2d,
                vram_budget_bytes: DEFAULT_GPU_POOL_BUDGET_BYTES,
            },
            color_pipeline,
            color_bind_group_layout,
            compute_cache: std::sync::OnceLock::new(),
            fx_cache: std::sync::OnceLock::new(),
            pool: pool::GpuResourcePool::new(192 * 1024 * 1024),
            device_healthy,
        }
    }

    pub fn is_healthy(&self) -> bool {
        self.device_healthy.load(Ordering::Acquire)
    }

    pub(crate) fn make_init_buffer(
        &self,
        label: &str,
        contents: &[u8],
        usage: wgpu::BufferUsages,
    ) -> wgpu::Buffer {
        let aligned = (contents.len() as u64).max(4);
        let padded = (aligned + 3) & !3;
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: padded,
            usage: usage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if !contents.is_empty() {
            self.queue.write_buffer(&buf, 0, contents);
        }
        buf
    }

    /// Runs linear RGBA primary color wheels + contrast + saturation on the GPU.
    pub fn apply_primary_wheels(
        &self,
        src: &PixelBuffer,
        lift: [f32; 3],
        gamma: [f32; 3],
        gain: [f32; 3],
        offset: [f32; 3],
        contrast: f32,
        pivot: f32,
        saturation: f32,
    ) -> Result<PixelBuffer, GpuError> {
        if !self.is_healthy() {
            return Err(GpuError::DeviceError);
        }
        if src.width == 0 || src.height == 0 || src.data.is_empty() {
            return Err(GpuError::InvalidDimensions);
        }
        let byte_len = std::mem::size_of_val(src.data.as_slice()) as u64;
        let uniforms = ColorGradeUniforms {
            width: src.width,
            height: src.height,
            pivot,
            contrast,
            saturation,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
            lift: [lift[0], lift[1], lift[2], 0.0],
            gamma: [gamma[0], gamma[1], gamma[2], 1.0],
            gain: [gain[0], gain[1], gain[2], 1.0],
            offset: [offset[0], offset[1], offset[2], 0.0],
        };

        let uniform_buf = self.make_init_buffer(
            "color_uniforms",
            bytemuck::bytes_of(&uniforms),
            wgpu::BufferUsages::UNIFORM,
        );
        let budget = self.capabilities.vram_budget_bytes.min(DEFAULT_GPU_POOL_BUDGET_BYTES);
        let src_guard = self.pool.acquire_storage(&self.device, byte_len, budget, "color_src")?;
        let dst_guard = self.pool.acquire_storage(&self.device, byte_len, budget, "color_dst")?;
        let readback_guard = self.pool.acquire_readback(&self.device, byte_len);
        self.queue.write_buffer(src_guard.as_buffer(), 0, bytemuck::cast_slice(&src.data));

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("color_bg"),
            layout: &self.color_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: src_guard.as_buffer(),
                        offset: 0,
                        size: std::num::NonZeroU64::new(byte_len),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: dst_guard.as_buffer(),
                        offset: 0,
                        size: std::num::NonZeroU64::new(byte_len),
                    }),
                },
            ],
        });

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("color_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("color_compute_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.color_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(src.width.div_ceil(8), src.height.div_ceil(8), 1);
        }
        encoder.copy_buffer_to_buffer(dst_guard.as_buffer(), 0, readback_guard.as_buffer(), 0, byte_len);
        self.queue.submit(Some(encoder.finish()));

        let readback_buf = readback_guard.as_buffer();
        let slice = readback_buf.slice(..byte_len);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|_| GpuError::ReadbackFailed)?
            .map_err(|_| GpuError::ReadbackFailed)?;

        let mapped = slice.get_mapped_range().map_err(|_| GpuError::ReadbackFailed)?;
        let pixels: &[[f32; 4]] = bytemuck::cast_slice(&mapped);
        let out = PixelBuffer {
            width: src.width,
            height: src.height,
            data: pixels.to_vec(),
        };
        drop(mapped);
        readback_buf.unmap();
        Ok(out)
    }
}

/// Unified GPU-or-CPU primary wheels entry point (automatic CPU fallback when GPU unavailable).
pub fn apply_primary_wheels_with_fallback(
    gpu: Option<&GpuContext>,
    src: &PixelBuffer,
    lift: [f32; 3],
    gamma: [f32; 3],
    gain: [f32; 3],
    offset: [f32; 3],
    contrast: f32,
    pivot: f32,
    saturation: f32,
) -> PixelBuffer {
    if let Some(ctx) = gpu {
        if let Ok(out) = ctx.apply_primary_wheels(src, lift, gamma, gain, offset, contrast, pivot, saturation) {
            return out;
        }
    }
    prism_effects::color_fx::primary_wheels(src, lift, gamma, gain, offset, contrast, pivot, saturation)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_compute_matches_cpu_or_falls_back_cleanly() {
        let mut src = PixelBuffer::new(32, 32);
        for y in 0..32usize {
            for x in 0..32usize {
                src.data[y * 32 + x] = [
                    (x as f32 + 1.0) / 33.0,
                    (y as f32 + 1.0) / 33.0,
                    0.45,
                    1.0,
                ];
            }
        }
        let lift = [0.02, 0.0, -0.01];
        let gamma = [1.05, 1.0, 0.96];
        let gain = [1.2, 1.15, 1.1];
        let offset = [0.0, 0.01, 0.0];
        let cpu = prism_effects::color_fx::primary_wheels(&src, lift, gamma, gain, offset, 1.15, 0.18, 1.1);
        match GpuContext::new_headless() {
            Ok(gpu) => {
                eprintln!(
                    "Detected GPU adapter: {} ({:?}, {:?})",
                    gpu.capabilities.adapter_name,
                    gpu.capabilities.backend,
                    gpu.capabilities.device_type
                );
                let out = gpu
                    .apply_primary_wheels(&src, lift, gamma, gain, offset, 1.15, 0.18, 1.1)
                    .expect("gpu compute pass");
                let err = out.rmse(&cpu);
                assert!(err < 1e-4, "GPU vs CPU RMSE too high: {err}");
            }
            Err(e) => {
                eprintln!("No GPU adapter in test env ({e}); verifying CPU fallback");
                let out = apply_primary_wheels_with_fallback(None, &src, lift, gamma, gain, offset, 1.15, 0.18, 1.1);
                assert_eq!(out.rmse(&cpu), 0.0);
            }
        }
    }

    #[test]
    fn gpu_transition_matches_cpu_or_falls_back_cleanly() {
        use prism_effects::{apply_transition, TransitionKind, TransitionParams};

        let a = PixelBuffer::filled(32, 32, [0.8, 0.2, 0.1, 1.0]);
        let b = PixelBuffer::filled(32, 32, [0.1, 0.6, 0.9, 1.0]);
        let gpu = GpuContext::new_headless().ok();
        for kind in [
            TransitionKind::CrossDissolve,
            TransitionKind::SmoothFade,
            TransitionKind::LinearWipe,
            TransitionKind::IrisWipe,
            TransitionKind::DiamondWipe,
            TransitionKind::PushLeft,
            TransitionKind::ZoomIn,
            TransitionKind::CardFlip3D,
        ] {
            let params = TransitionParams {
                kind,
                feather: 0.08,
                angle_deg: 25.0,
                intensity: 1.0,
            };
            let cpu = apply_transition(&a, &b, 0.45, &params);
            let res = apply_transition_with_fallback(gpu.as_ref(), &a, &b, 0.45, &params);
            assert!(
                res.rmse(&cpu) < 1e-3,
                "GPU transition {:?} diverged from CPU: rmse={}",
                kind,
                res.rmse(&cpu)
            );
        }
    }
}

