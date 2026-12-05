//! Extended GPU Compute Pipelines (`wgpu` WGSL):
//! - Separable GPU Gaussian Blur (Horizontal + Vertical)
//! - Multi-Pass HDR Deep Glow Pyramid (Soft-Knee Threshold, Downsample/Blur/Upsample, Composite)
//! - Full 29-Mode Layer Blend / Alpha Composite
//!
//! All passes strictly enforce `GpuCapabilities::vram_budget_bytes` (`<= 256 MB`)
//! and provide transparent CPU fallbacks.

use crate::{GpuContext, GpuError};
use bytemuck::{Pod, Zeroable};
use prism_color::{blend_pixel, BlendMode, PixelBuffer};
use prism_effects::glow::DeepGlowParams;
use rayon::prelude::*;
use std::sync::OnceLock;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct BlurUniforms {
    width: u32,
    height: u32,
    radius: u32,
    pass_axis: u32, // 0 = Horizontal, 1 = Vertical
    sigma: f32,
    _pad: [f32; 3],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct GlowUniforms {
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    threshold: f32,
    soft_knee: f32,
    exposure: f32,
    intensity: f32,
    level_weight: f32,
    saturation: f32,
    tint_mix: f32,
    highlight_preserve: f32,
    tint_r: f32,
    tint_g: f32,
    tint_b: f32,
    composite_mode: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct BlendUniforms {
    width: u32,
    height: u32,
    mode: u32,
    opacity: f32,
}

pub(crate) struct ComputePipelines {
    blur_bgl: wgpu::BindGroupLayout,
    blur_pipeline: wgpu::ComputePipeline,
    quad_bgl: wgpu::BindGroupLayout,
    glow_threshold: wgpu::ComputePipeline,
    glow_downsample: wgpu::ComputePipeline,
    glow_upsample: wgpu::ComputePipeline,
    glow_composite: wgpu::ComputePipeline,
    blend_pipeline: wgpu::ComputePipeline,
}

impl ComputePipelines {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        // Blur layout (binding 0 = uniform, 1 = ro storage, 2 = rw storage)
        let blur_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("prism_blur_bgl"),
            entries: &[
                bgl_uniform(0),
                bgl_storage_ro(1),
                bgl_storage_rw(2),
            ],
        });
        let blur_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("prism_blur_pl"),
            bind_group_layouts: &[Some(&blur_bgl)],
            immediate_size: 0,
        });
        let blur_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("prism_blur_wgsl"),
            source: wgpu::ShaderSource::Wgsl(BLUR_WGSL.into()),
        });
        let blur_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("prism_blur_pipe"),
            layout: Some(&blur_pl),
            module: &blur_mod,
            entry_point: Some("cs_blur"),
            compilation_options: Default::default(),
            cache: None,
        });

        // 4-binding layout shared by Glow passes and Layer Blend (0=uniform, 1=in_a, 2=in_b, 3=out)
        let quad_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("prism_quad_bgl"),
            entries: &[
                bgl_uniform(0),
                bgl_storage_ro(1),
                bgl_storage_ro(2),
                bgl_storage_rw(3),
            ],
        });
        let quad_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("prism_quad_pl"),
            bind_group_layouts: &[Some(&quad_bgl)],
            immediate_size: 0,
        });

        let glow_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("prism_glow_wgsl"),
            source: wgpu::ShaderSource::Wgsl(GLOW_WGSL.into()),
        });
        let make_glow = |label: &str, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&quad_pl),
                module: &glow_mod,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let glow_threshold = make_glow("prism_glow_thresh", "cs_threshold");
        let glow_downsample = make_glow("prism_glow_down", "cs_downsample");
        let glow_upsample = make_glow("prism_glow_up", "cs_upsample_accum");
        let glow_composite = make_glow("prism_glow_comp", "cs_composite");

        let blend_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("prism_blend_wgsl"),
            source: wgpu::ShaderSource::Wgsl(BLEND_WGSL.into()),
        });
        let blend_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("prism_blend_pipe"),
            layout: Some(&quad_pl),
            module: &blend_mod,
            entry_point: Some("cs_blend"),
            compilation_options: Default::default(),
            cache: None,
        });

        Self {
            blur_bgl,
            blur_pipeline,
            quad_bgl,
            glow_threshold,
            glow_downsample,
            glow_upsample,
            glow_composite,
            blend_pipeline,
        }
    }
}

fn bgl_uniform(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn bgl_storage_ro(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn bgl_storage_rw(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn blend_mode_to_u32(mode: BlendMode) -> u32 {
    match mode {
        BlendMode::Normal => 0,
        BlendMode::Dissolve => 1,
        BlendMode::Darken => 2,
        BlendMode::Multiply => 3,
        BlendMode::ColorBurn => 4,
        BlendMode::LinearBurn => 5,
        BlendMode::DarkerColor => 6,
        BlendMode::Lighten => 7,
        BlendMode::Screen => 8,
        BlendMode::ColorDodge => 9,
        BlendMode::Add => 10,
        BlendMode::LighterColor => 11,
        BlendMode::Overlay => 12,
        BlendMode::SoftLight => 13,
        BlendMode::HardLight => 14,
        BlendMode::VividLight => 15,
        BlendMode::LinearLight => 16,
        BlendMode::PinLight => 17,
        BlendMode::HardMix => 18,
        BlendMode::Difference => 19,
        BlendMode::Exclusion => 20,
        BlendMode::Subtract => 21,
        BlendMode::Divide => 22,
        BlendMode::Hue => 23,
        BlendMode::Saturation => 24,
        BlendMode::Color => 25,
        BlendMode::Luminosity => 26,
        BlendMode::SilhouetteAlpha => 27,
        BlendMode::StencilAlpha => 28,
        BlendMode::DancingDissolve => 29,
        BlendMode::ClassicColorBurn => 30,
        BlendMode::ClassicColorDodge => 31,
        BlendMode::LinearDodge => 32,
        BlendMode::ClassicDifference => 33,
        BlendMode::SilhouetteLuma => 34,
        BlendMode::StencilLuma => 35,
        BlendMode::AlphaAdd => 36,
        BlendMode::LuminescentPremul => 37,
    }
}

impl GpuContext {
    fn pipelines(&self) -> &ComputePipelines {
        self.compute_cache
            .get_or_init(|| ComputePipelines::new(&self.device))
    }

    /// Ensures estimated temporary GPU allocation stays within the capped VRAM budget (`<= 256 MB`).
    pub fn check_vram_budget(&self, requested_bytes: usize) -> Result<(), GpuError> {
        let budget = self
            .capabilities
            .vram_budget_bytes
            .min(crate::DEFAULT_GPU_POOL_BUDGET_BYTES);
        if requested_bytes > budget {
            return Err(GpuError::VramBudgetExceeded {
                requested: requested_bytes,
                budget,
            });
        }
        Ok(())
    }

    fn readback_rgba_f32(
        &self,
        mut encoder: wgpu::CommandEncoder,
        src_buf: &wgpu::Buffer,
        width: u32,
        height: u32,
        byte_len: u64,
    ) -> Result<PixelBuffer, GpuError> {
        let readback_guard = self.pool.acquire_readback(&self.device, byte_len);
        let readback_buf = readback_guard.as_buffer();
        encoder.copy_buffer_to_buffer(src_buf, 0, readback_buf, 0, byte_len);
        self.queue.submit(Some(encoder.finish()));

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
            width,
            height,
            data: pixels.to_vec(),
        };
        drop(mapped);
        readback_buf.unmap();
        Ok(out)
    }

    fn encode_blur_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipes: &ComputePipelines,
        src: &wgpu::Buffer,
        dst: &wgpu::Buffer,
        width: u32,
        height: u32,
        radius: u32,
        pass_axis: u32,
        sigma: f32,
    ) {
        let uniform = BlurUniforms {
            width,
            height,
            radius: radius.min(64),
            pass_axis,
            sigma,
            _pad: [0.0; 3],
        };
        let u_buf = self.make_init_buffer(
            "blur_uniform",
            bytemuck::bytes_of(&uniform),
            wgpu::BufferUsages::UNIFORM,
        );
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("blur_bg"),
            layout: &pipes.blur_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: src.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: dst.as_entire_binding() },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("prism_blur_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipes.blur_pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(width.div_ceil(16), height.div_ceil(16), 1);
    }

    fn needs_warp_sync(&self) -> bool {
        self.capabilities.backend == wgpu::Backend::Dx12
            && self.capabilities.device_type == wgpu::DeviceType::Cpu
    }

    fn sync_encoder_if_warp(&self, encoder: wgpu::CommandEncoder) -> wgpu::CommandEncoder {
        if self.needs_warp_sync() {
            self.queue.submit(Some(encoder.finish()));
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("prism_warp_sync_enc"),
            })
        } else {
            encoder
        }
    }

    /// Separable 2-pass Gaussian blur executed on GPU compute shaders.
    pub fn apply_gaussian_blur(
        &self,
        src: &PixelBuffer,
        radius_x: f32,
        radius_y: f32,
    ) -> Result<PixelBuffer, GpuError> {
        if !self.is_healthy() {
            return Err(GpuError::DeviceError);
        }
        if src.width == 0 || src.height == 0 {
            return Err(GpuError::InvalidDimensions);
        }
        let rx_c = radius_x.clamp(0.0, 64.0);
        let ry_c = radius_y.clamp(0.0, 64.0);
        if rx_c <= 0.1 && ry_c <= 0.1 {
            return Ok(src.clone());
        }
        let hx = if rx_c <= 0.1 {
            0
        } else {
            (rx_c * 2.0).ceil().clamp(1.0, 128.0) as u32
        };
        let hy = if ry_c <= 0.1 {
            0
        } else {
            (ry_c * 2.0).ceil().clamp(1.0, 128.0) as u32
        };
        let px_bytes = (src.width as usize)
            .checked_mul(src.height as usize)
            .and_then(|n| n.checked_mul(16))
            .ok_or(GpuError::InvalidDimensions)?;
        // Src + Temp + Dst + Readback = 4 buffers (pooled in GpuResourcePool)
        let budget = self
            .capabilities
            .vram_budget_bytes
            .min(crate::DEFAULT_GPU_POOL_BUDGET_BYTES);
        self.check_vram_budget(px_bytes * 4)?;

        let byte_len = px_bytes as u64;
        let pipes = self.pipelines();
        let src_buf = self
            .pool
            .acquire_storage(&self.device, byte_len, budget, "blur_src")?;
        let tmp_buf = self
            .pool
            .acquire_storage(&self.device, byte_len, budget, "blur_tmp")?;
        let dst_buf = self
            .pool
            .acquire_storage(&self.device, byte_len, budget, "blur_dst")?;
        self.queue
            .write_buffer(src_buf.as_buffer(), 0, bytemuck::cast_slice(&src.data));

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("blur_enc"),
        });
        let sx = (rx_c * 0.5).max(0.35);
        let sy = (ry_c * 0.5).max(0.35);
        self.encode_blur_pass(
            &mut encoder,
            pipes,
            src_buf.as_buffer(),
            tmp_buf.as_buffer(),
            src.width,
            src.height,
            hx,
            0,
            sx,
        );
        let mut encoder = self.sync_encoder_if_warp(encoder);
        self.encode_blur_pass(
            &mut encoder,
            pipes,
            tmp_buf.as_buffer(),
            dst_buf.as_buffer(),
            src.width,
            src.height,
            hy,
            1,
            sy,
        );

        self.readback_rgba_f32(encoder, dst_buf.as_buffer(), src.width, src.height, byte_len)
    }

    /// Multi-pass HDR Deep Glow pyramid on GPU compute shaders.
    pub fn apply_deep_glow(
        &self,
        src: &PixelBuffer,
        params: &DeepGlowParams,
    ) -> Result<PixelBuffer, GpuError> {
        if !self.is_healthy() {
            return Err(GpuError::DeviceError);
        }
        if src.width == 0 || src.height == 0 {
            return Err(GpuError::InvalidDimensions);
        }
        if params.intensity <= 1e-4 {
            return Ok(src.clone());
        }
        let base_bytes = (src.width as usize)
            .checked_mul(src.height as usize)
            .and_then(|n| n.checked_mul(16))
            .ok_or(GpuError::InvalidDimensions)?;
        // Pyramid buffers take roughly <= 6x base frame bytes
        self.check_vram_budget(base_bytes * 6)?;

        let pipes = self.pipelines();
        let src_buf = self.make_init_buffer(
            "glow_src",
            bytemuck::cast_slice(&src.data),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );

        // Build up to 5 pyramid mip dimensions
        let mut mip_dims = Vec::with_capacity(5);
        let (mut mw, mut mh) = (src.width, src.height);
        for _ in 0..5 {
            mip_dims.push((mw, mh));
            if mw <= 8 || mh <= 8 {
                break;
            }
            mw = (mw / 2).max(1);
            mh = (mh / 2).max(1);
        }

        let make_buf = |label: &str, w: u32, h: u32, extra_usage: wgpu::BufferUsages| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (w as u64) * (h as u64) * 16,
                usage: wgpu::BufferUsages::STORAGE | extra_usage,
                mapped_at_creation: false,
            })
        };

        let mut down_bufs: Vec<wgpu::Buffer> = mip_dims
            .iter()
            .enumerate()
            .map(|(i, &(w, h))| make_buf(&format!("glow_down_{i}"), w, h, wgpu::BufferUsages::empty()))
            .collect();
        let mut up_bufs: Vec<wgpu::Buffer> = mip_dims
            .iter()
            .enumerate()
            .map(|(i, &(w, h))| make_buf(&format!("glow_up_{i}"), w, h, wgpu::BufferUsages::COPY_DST))
            .collect();
        let tmp_blur_bufs: Vec<wgpu::Buffer> = mip_dims
            .iter()
            .enumerate()
            .map(|(i, &(w, h))| make_buf(&format!("glow_btmp_{i}"), w, h, wgpu::BufferUsages::empty()))
            .collect();
        let blurred_bufs: Vec<wgpu::Buffer> = mip_dims
            .iter()
            .enumerate()
            .map(|(i, &(w, h))| make_buf(&format!("glow_blur_{i}"), w, h, wgpu::BufferUsages::COPY_SRC))
            .collect();
        let out_buf = make_buf("glow_out", src.width, src.height, wgpu::BufferUsages::COPY_SRC);

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("glow_enc"),
        });
        let dummy_b = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("glow_dummy_b"),
            size: 64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let dispatch_quad = |enc: &mut wgpu::CommandEncoder,
                             pipe: &wgpu::ComputePipeline,
                             in_a: &wgpu::Buffer,
                             in_b: &wgpu::Buffer,
                             out: &wgpu::Buffer,
                             uni: &GlowUniforms| {
            let u_buf = self.make_init_buffer(
                "glow_u",
                bytemuck::bytes_of(uni),
                wgpu::BufferUsages::UNIFORM,
            );
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("glow_bg"),
                layout: &pipes.quad_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: in_a.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: in_b.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: out.as_entire_binding() },
                ],
            });
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("glow_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(uni.dst_w.div_ceil(16), uni.dst_h.div_ceil(16), 1);
        };

        let base_uni = |sw: u32, sh: u32, dw: u32, dh: u32, lvl_w: f32| GlowUniforms {
            src_w: sw,
            src_h: sh,
            dst_w: dw,
            dst_h: dh,
            threshold: params.threshold,
            soft_knee: params.soft_knee,
            exposure: params.exposure,
            intensity: params.intensity,
            level_weight: lvl_w,
            saturation: params.saturation,
            tint_mix: params.tint_mix,
            highlight_preserve: params.highlight_preserve,
            tint_r: params.tint_color[0],
            tint_g: params.tint_color[1],
            tint_b: params.tint_color[2],
            composite_mode: params.composite_mode as u32,
        };

        // 1. Threshold extract mip 0
        dispatch_quad(
            &mut encoder,
            &pipes.glow_threshold,
            &src_buf,
            &dummy_b,
            &down_bufs[0],
            &base_uni(src.width, src.height, src.width, src.height, 1.0),
        );
        let mut encoder = self.sync_encoder_if_warp(encoder);

        // 2. Karis mip0 downsample + 13-tap box-tent pyramid + separable Gaussian blur (sigma = 0.5 * r)
        let rad_base = (params.radius_px / 12.0).clamp(2.0, 12.0);
        for i in 1..mip_dims.len() {
            let (sw, sh) = mip_dims[i - 1];
            let (dw, dh) = mip_dims[i];
            let mut ds_u = base_uni(sw, sh, dw, dh, 1.0);
            if i == 1 {
                ds_u.composite_mode = (ds_u.composite_mode & 0xff) | 0x100;
            }
            dispatch_quad(
                &mut encoder,
                &pipes.glow_downsample,
                &down_bufs[i - 1],
                &dummy_b,
                &down_bufs[i],
                &ds_u,
            );
            encoder = self.sync_encoder_if_warp(encoder);
        }
        for i in 0..mip_dims.len() {
            let (w, h) = mip_dims[i];
            let r = (rad_base * 2.0).ceil().clamp(2.0, 32.0) as u32;
            let sig = rad_base * 0.5;
            self.encode_blur_pass(&mut encoder, pipes, &down_bufs[i], &tmp_blur_bufs[i], w, h, r, 0, sig);
            encoder = self.sync_encoder_if_warp(encoder);
            self.encode_blur_pass(&mut encoder, pipes, &tmp_blur_bufs[i], &blurred_bufs[i], w, h, r, 1, sig);
            encoder = self.sync_encoder_if_warp(encoder);
        }

        // 3. Upsample + falloff accumulation from coarsest -> mip 0
        let last = mip_dims.len() - 1;
        let (lw, lh) = mip_dims[last];
        encoder.copy_buffer_to_buffer(&blurred_bufs[last], 0, &up_bufs[last], 0, (lw as u64) * (lh as u64) * 16);
        let mut encoder = self.sync_encoder_if_warp(encoder);
        let spread = params.spread.clamp(0.1, 3.0);
        for i in (0..last).rev() {
            let (sw, sh) = mip_dims[i + 1];
            let (dw, dh) = mip_dims[i];
            let lvl_w = spread.powf((i as f32 + 1.0) * 0.35);
            dispatch_quad(
                &mut encoder,
                &pipes.glow_upsample,
                &blurred_bufs[i],
                &up_bufs[i + 1],
                &up_bufs[i],
                &base_uni(sw, sh, dw, dh, lvl_w),
            );
            encoder = self.sync_encoder_if_warp(encoder);
        }

        // 4. Final linear HDR composite
        dispatch_quad(
            &mut encoder,
            &pipes.glow_composite,
            &src_buf,
            &up_bufs[0],
            &out_buf,
            &base_uni(src.width, src.height, src.width, src.height, 1.0),
        );

        let _ = (&mut down_bufs, &mut up_bufs);
        self.readback_rgba_f32(encoder, &out_buf, src.width, src.height, base_bytes as u64)
    }

    /// Blends `src` (foreground) over `dst` (background) using any of the 29 `BlendMode`s on GPU.
    pub fn blend_layers(
        &self,
        dst: &PixelBuffer,
        src: &PixelBuffer,
        opacity: f32,
        mode: BlendMode,
    ) -> Result<PixelBuffer, GpuError> {
        if !self.is_healthy() {
            return Err(GpuError::DeviceError);
        }
        if dst.width == 0 || dst.height == 0 || dst.width != src.width || dst.height != src.height {
            return Err(GpuError::InvalidDimensions);
        }
        let px_bytes = (dst.width as usize)
            .checked_mul(dst.height as usize)
            .and_then(|n| n.checked_mul(16))
            .ok_or(GpuError::InvalidDimensions)?;
        self.check_vram_budget(px_bytes * 4)?;

        let byte_len = px_bytes as u64;
        let pipes = self.pipelines();
        let uni = BlendUniforms {
            width: dst.width,
            height: dst.height,
            mode: blend_mode_to_u32(mode),
            opacity: opacity.clamp(0.0, 1.0),
        };
        let u_buf = self.make_init_buffer(
            "blend_u",
            bytemuck::bytes_of(&uni),
            wgpu::BufferUsages::UNIFORM,
        );
        let dst_in = self.make_init_buffer(
            "blend_dst_in",
            bytemuck::cast_slice(&dst.data),
            wgpu::BufferUsages::STORAGE,
        );
        let src_in = self.make_init_buffer(
            "blend_src_in",
            bytemuck::cast_slice(&src.data),
            wgpu::BufferUsages::STORAGE,
        );
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("blend_out"),
            size: byte_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("blend_bg"),
            layout: &pipes.quad_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: dst_in.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: src_in.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: out_buf.as_entire_binding() },
            ],
        });
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("blend_enc"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("blend_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipes.blend_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(dst.width.div_ceil(16), dst.height.div_ceil(16), 1);
        }

        self.readback_rgba_f32(encoder, &out_buf, dst.width, dst.height, byte_len)
    }
}

/// GPU Gaussian Blur with automatic CPU fallback.
pub fn apply_gaussian_blur_with_fallback(
    gpu: Option<&GpuContext>,
    src: &PixelBuffer,
    radius_x: f32,
    radius_y: f32,
) -> PixelBuffer {
    if let Some(ctx) = gpu {
        if let Ok(out) = ctx.apply_gaussian_blur(src, radius_x, radius_y) {
            return out;
        }
    }
    prism_effects::blur::gaussian_blur(src, radius_x, radius_y, true)
}

/// GPU Deep Glow with automatic CPU fallback.
pub fn apply_deep_glow_with_fallback(
    gpu: Option<&GpuContext>,
    src: &PixelBuffer,
    params: &DeepGlowParams,
) -> PixelBuffer {
    if let Some(ctx) = gpu {
        if let Ok(out) = ctx.apply_deep_glow(src, params) {
            return out;
        }
    }
    prism_effects::glow::apply_deep_glow(src, params)
}

/// GPU Layer Blend Composite with automatic CPU fallback.
pub fn blend_layers_with_fallback(
    gpu: Option<&GpuContext>,
    dst: &PixelBuffer,
    src: &PixelBuffer,
    opacity: f32,
    mode: BlendMode,
) -> PixelBuffer {
    if let Some(ctx) = gpu {
        if let Ok(out) = ctx.blend_layers(dst, src, opacity, mode) {
            return out;
        }
    }
    let mut out = dst.clone();
    out.data
        .par_iter_mut()
        .enumerate()
        .for_each(|(i, d)| {
            let s = src.data.get(i).copied().unwrap_or([0.0; 4]);
            *d = blend_pixel(*d, s, opacity, mode, i as u32);
        });
    out
}

pub(crate) type ComputeCacheSlot = OnceLock<ComputePipelines>;

const BLUR_WGSL: &str = r#"
struct BlurUniforms {
    width: u32,
    height: u32,
    radius: u32,
    pass_axis: u32,
    sigma: f32,
    pad0: f32,
    pad1: f32,
    pad2: f32,
};

@group(0) @binding(0) var<uniform> u: BlurUniforms;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;

@compute @workgroup_size(16, 16, 1)
fn cs_blur(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }
    let r = i32(min(u.radius, 128u));
    if (r <= 0) {
        dst[gid.y * u.width + gid.x] = src[gid.y * u.width + gid.x];
        return;
    }
    let sig = max(u.sigma, 0.35);
    let inv_2s2 = 0.5 / (sig * sig);
    let max_x = i32(u.width) - 1;
    let max_y = i32(u.height) - 1;
    var acc = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var wsum = 0.0;
    for (var k: i32 = -r; k <= r; k = k + 1) {
        let fk = f32(k);
        let wt = exp(-fk * fk * inv_2s2);
        var sx = i32(gid.x);
        var sy = i32(gid.y);
        if (u.pass_axis == 0u) {
            sx = clamp(sx + k, 0, max_x);
        } else {
            sy = clamp(sy + k, 0, max_y);
        }
        acc = acc + src[u32(sy) * u.width + u32(sx)] * wt;
        wsum = wsum + wt;
    }
    dst[gid.y * u.width + gid.x] = acc / max(wsum, 1e-6);
}
"#;

const GLOW_WGSL: &str = r#"
struct GlowUniforms {
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    threshold: f32,
    soft_knee: f32,
    exposure: f32,
    intensity: f32,
    level_weight: f32,
    saturation: f32,
    tint_mix: f32,
    highlight_preserve: f32,
    tint_r: f32,
    tint_g: f32,
    tint_b: f32,
    composite_mode: u32,
};

@group(0) @binding(0) var<uniform> u: GlowUniforms;
@group(0) @binding(1) var<storage, read> src_a: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> src_b: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> dst: array<vec4<f32>>;

fn sample_b_bilinear(x: f32, y: f32, w: u32, h: u32) -> vec4<f32> {
    let fx = clamp(x, 0.0, f32(w) - 1.0);
    let fy = clamp(y, 0.0, f32(h) - 1.0);
    let x0 = u32(floor(fx));
    let y0 = u32(floor(fy));
    let x1 = min(x0 + 1u, w - 1u);
    let y1 = min(y0 + 1u, h - 1u);
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);
    let p00 = src_b[y0 * w + x0];
    let p10 = src_b[y0 * w + x1];
    let p01 = src_b[y1 * w + x0];
    let p11 = src_b[y1 * w + x1];
    return mix(mix(p00, p10, tx), mix(p01, p11, tx), ty);
}

fn sample_a_clamped(x: i32, y: i32, w: u32, h: u32) -> vec4<f32> {
    let cx = u32(clamp(x, 0, i32(w) - 1));
    let cy = u32(clamp(y, 0, i32(h) - 1));
    return src_a[cy * w + cx];
}

fn sample_a_bilinear(x: f32, y: f32, w: u32, h: u32) -> vec4<f32> {
    let fx = clamp(x, 0.0, f32(w) - 1.0);
    let fy = clamp(y, 0.0, f32(h) - 1.0);
    let x0 = u32(floor(fx));
    let y0 = u32(floor(fy));
    let x1 = min(x0 + 1u, w - 1u);
    let y1 = min(y0 + 1u, h - 1u);
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);
    let p00 = src_a[y0 * w + x0];
    let p10 = src_a[y0 * w + x1];
    let p01 = src_a[y1 * w + x0];
    let p11 = src_a[y1 * w + x1];
    return mix(mix(p00, p10, tx), mix(p01, p11, tx), ty);
}

@compute @workgroup_size(16, 16, 1)
fn cs_threshold(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.dst_w || gid.y >= u.dst_h) {
        return;
    }
    let idx = gid.y * u.dst_w + gid.x;
    let p = src_a[idx];
    let rgb = max(p.rgb, vec3<f32>(0.0));
    let lum = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let br = 0.65 * lum + 0.35 * max(rgb.r, max(rgb.g, rgb.b));
    let knee = max(u.soft_knee, 1e-4) * max(u.threshold, 0.1);
    let rq = clamp(br - u.threshold + knee, 0.0, 2.0 * knee);
    let soft = (rq * rq) / (4.0 * knee + 1e-5);
    let contrib = max(soft, br - u.threshold) / max(br, 1e-5);
    var col = rgb * max(contrib, 0.0) * u.exposure;
    col = col / (vec3<f32>(1.0) + col * 0.05);
    dst[idx] = vec4<f32>(col, 0.0);
}

@compute @workgroup_size(16, 16, 1)
fn cs_downsample(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.dst_w || gid.y >= u.dst_h) {
        return;
    }
    if ((u.composite_mode & 0x100u) != 0u) {
        // Mip 0 Karis anti-firefly average
        let sx = i32(gid.x * 2u);
        let sy = i32(gid.y * 2u);
        let c0 = sample_a_clamped(sx, sy, u.src_w, u.src_h);
        let c1 = sample_a_clamped(sx + 1, sy, u.src_w, u.src_h);
        let c2 = sample_a_clamped(sx, sy + 1, u.src_w, u.src_h);
        let c3 = sample_a_clamped(sx + 1, sy + 1, u.src_w, u.src_h);
        let w0 = 1.0 / (1.0 + dot(c0.rgb, vec3<f32>(0.2126, 0.7152, 0.0722)));
        let w1 = 1.0 / (1.0 + dot(c1.rgb, vec3<f32>(0.2126, 0.7152, 0.0722)));
        let w2 = 1.0 / (1.0 + dot(c2.rgb, vec3<f32>(0.2126, 0.7152, 0.0722)));
        let w3 = 1.0 / (1.0 + dot(c3.rgb, vec3<f32>(0.2126, 0.7152, 0.0722)));
        let inv_w = 1.0 / max(w0 + w1 + w2 + w3, 1e-6);
        dst[gid.y * u.dst_w + gid.x] = (c0 * w0 + c1 * w1 + c2 * w2 + c3 * w3) * inv_w;
    } else {
        // 13-tap box-tent filter (Jimenez SIGGRAPH 2014)
        let fx = (f32(gid.x) + 0.5) * 2.0;
        let fy = (f32(gid.y) + 0.5) * 2.0;
        let a = sample_a_bilinear(fx - 2.0, fy - 2.0, u.src_w, u.src_h);
        let b = sample_a_bilinear(fx,       fy - 2.0, u.src_w, u.src_h);
        let c = sample_a_bilinear(fx + 2.0, fy - 2.0, u.src_w, u.src_h);
        let d = sample_a_bilinear(fx - 1.0, fy - 1.0, u.src_w, u.src_h);
        let e = sample_a_bilinear(fx + 1.0, fy - 1.0, u.src_w, u.src_h);
        let f = sample_a_bilinear(fx - 2.0, fy,       u.src_w, u.src_h);
        let g = sample_a_bilinear(fx,       fy,       u.src_w, u.src_h);
        let h = sample_a_bilinear(fx + 2.0, fy,       u.src_w, u.src_h);
        let i = sample_a_bilinear(fx - 1.0, fy + 1.0, u.src_w, u.src_h);
        let j = sample_a_bilinear(fx + 1.0, fy + 1.0, u.src_w, u.src_h);
        let k = sample_a_bilinear(fx - 2.0, fy + 2.0, u.src_w, u.src_h);
        let l = sample_a_bilinear(fx,       fy + 2.0, u.src_w, u.src_h);
        let m = sample_a_bilinear(fx + 2.0, fy + 2.0, u.src_w, u.src_h);
        dst[gid.y * u.dst_w + gid.x] = g * 0.125
            + (a + c + k + m) * 0.03125
            + (b + f + h + l) * 0.0625
            + (d + e + i + j) * 0.125;
    }
}

@compute @workgroup_size(16, 16, 1)
fn cs_upsample_accum(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.dst_w || gid.y >= u.dst_h) {
        return;
    }
    let idx = gid.y * u.dst_w + gid.x;
    let cur = src_a[idx];
    let lx = ((f32(gid.x) + 0.5) / f32(u.dst_w)) * f32(u.src_w) - 0.5;
    let ly = ((f32(gid.y) + 0.5) / f32(u.dst_h)) * f32(u.src_h) - 0.5;
    let r = 1.0;
    let p00 = sample_b_bilinear(lx - r, ly - r, u.src_w, u.src_h);
    let p10 = sample_b_bilinear(lx,     ly - r, u.src_w, u.src_h);
    let p20 = sample_b_bilinear(lx + r, ly - r, u.src_w, u.src_h);
    let p01 = sample_b_bilinear(lx - r, ly,     u.src_w, u.src_h);
    let p11 = sample_b_bilinear(lx,     ly,     u.src_w, u.src_h);
    let p21 = sample_b_bilinear(lx + r, ly,     u.src_w, u.src_h);
    let p02 = sample_b_bilinear(lx - r, ly + r, u.src_w, u.src_h);
    let p12 = sample_b_bilinear(lx,     ly + r, u.src_w, u.src_h);
    let p22 = sample_b_bilinear(lx + r, ly + r, u.src_w, u.src_h);
    let tent = ((p00 + p20 + p02 + p22) + 2.0 * (p10 + p01 + p21 + p12) + 4.0 * p11) * (1.0 / 16.0);
    dst[idx] = cur + tent * u.level_weight;
}

@compute @workgroup_size(16, 16, 1)
fn cs_composite(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.dst_w || gid.y >= u.dst_h) {
        return;
    }
    let idx = gid.y * u.dst_w + gid.x;
    let base = src_a[idx];
    var g = src_b[idx].rgb * (u.intensity * 0.28);
    let g_lum = dot(g, vec3<f32>(0.2126, 0.7152, 0.0722));
    g = mix(vec3<f32>(g_lum), g, u.saturation);
    let tint = vec3<f32>(u.tint_r, u.tint_g, u.tint_b);
    let lum_g = max(g.r, max(g.g, g.b));
    g = mix(g, tint * lum_g, clamp(u.tint_mix, 0.0, 1.0));
    let roll = 1.0 - clamp(u.highlight_preserve, 0.0, 1.0) * 0.35 * clamp(dot(base.rgb, vec3<f32>(0.333)), 0.0, 1.0);
    g = g * roll;

    let cmode = u.composite_mode & 0xffu;
    var res = base.rgb;
    if (cmode == 1u) {
        // Screen
        let gc = g / (vec3<f32>(1.0) + g);
        let bc = clamp(base.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
        res = base.rgb + gc - bc * gc;
    } else if (cmode == 2u) {
        // Lighten
        res = max(base.rgb, g);
    } else {
        // Add
        res = base.rgb + g;
    }
    dst[idx] = vec4<f32>(max(res, vec3<f32>(0.0)), base.a);
}
"#;

const BLEND_WGSL: &str = r#"
struct BlendUniforms {
    width: u32,
    height: u32,
    mode: u32,
    opacity: f32,
};

@group(0) @binding(0) var<uniform> u: BlendUniforms;
@group(0) @binding(1) var<storage, read> dst_in: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> src_in: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<vec4<f32>>;

fn lum_rec709(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn sat_c(c: vec3<f32>) -> f32 {
    return max(c.r, max(c.g, c.b)) - min(c.r, min(c.g, c.b));
}

fn clip_color(c_in: vec3<f32>) -> vec3<f32> {
    var c = c_in;
    let l = lum_rec709(c);
    let n = min(c.r, min(c.g, c.b));
    let x = max(c.r, max(c.g, c.b));
    if (n < 0.0) {
        let d = max(l - n, 1e-5);
        c = vec3<f32>(l) + ((c - vec3<f32>(l)) * l) / d;
    }
    if (x > 1.0) {
        let d = max(x - l, 1e-5);
        c = vec3<f32>(l) + ((c - vec3<f32>(l)) * (1.0 - l)) / d;
    }
    return clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn set_lum(c: vec3<f32>, l: f32) -> vec3<f32> {
    let d = l - lum_rec709(c);
    return clip_color(c + vec3<f32>(d));
}

fn set_sat_chan(c_min: f32, c_mid: f32, c_max: f32, s: f32) -> vec3<f32> {
    if (c_max > c_min) {
        let mid = ((c_mid - c_min) * s) / (c_max - c_min);
        return vec3<f32>(0.0, mid, s);
    }
    return vec3<f32>(0.0, 0.0, 0.0);
}

fn set_sat(c: vec3<f32>, s: f32) -> vec3<f32> {
    let mn = min(c.r, min(c.g, c.b));
    let mx = max(c.r, max(c.g, c.b));
    if (mx <= mn) {
        return vec3<f32>(0.0);
    }
    return (c - vec3<f32>(mn)) * (s / (mx - mn));
}

fn overlay_ch(b: f32, s: f32) -> f32 {
    if (b < 0.5) { return 2.0 * b * s; }
    return 1.0 - 2.0 * (1.0 - b) * (1.0 - s);
}

fn soft_light_ch(b: f32, s: f32) -> f32 {
    if (s <= 0.5) {
        return b - (1.0 - 2.0 * s) * b * (1.0 - b);
    }
    var d = 0.0;
    if (b <= 0.25) {
        d = ((16.0 * b - 12.0) * b + 4.0) * b;
    } else {
        d = sqrt(max(b, 0.0));
    }
    return b + (2.0 * s - 1.0) * (d - b);
}

fn hash_unit(x: u32, y: u32) -> f32 {
    var h = (x * 73856093u) ^ (y * 19349663u);
    h = h ^ (h >> 16u);
    h = h * 0x7feb352du;
    h = h ^ (h >> 15u);
    return f32(h & 0xFFFFu) / 65535.0;
}

@compute @workgroup_size(16, 16, 1)
fn cs_blend(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }
    let idx = gid.y * u.width + gid.x;
    let d_in = dst_in[idx];
    let s_in = src_in[idx];

    let sa = clamp(s_in.a * clamp(u.opacity, 0.0, 1.0), 0.0, 1.0);
    let da = clamp(d_in.a, 0.0, 1.0);

    // Special alpha / luma modes
    if (u.mode == 27u) {
        // SilhouetteAlpha
        let na = clamp(da * (1.0 - sa), 0.0, 1.0);
        let scale = select(0.0, na / max(da, 1e-6), da > 1e-6);
        out_buf[idx] = vec4<f32>(d_in.rgb * scale, na);
        return;
    }
    if (u.mode == 28u) {
        // StencilAlpha
        let na = clamp(da * sa, 0.0, 1.0);
        let scale = select(0.0, na / max(da, 1e-6), da > 1e-6);
        out_buf[idx] = vec4<f32>(d_in.rgb * scale, na);
        return;
    }
    if (u.mode == 34u) {
        // SilhouetteLuma
        let keep = clamp(1.0 - lum_rec709(s_in.rgb * clamp(u.opacity, 0.0, 1.0)), 0.0, 1.0);
        out_buf[idx] = d_in * keep;
        return;
    }
    if (u.mode == 35u) {
        // StencilLuma
        let keep = clamp(lum_rec709(s_in.rgb * clamp(u.opacity, 0.0, 1.0)), 0.0, 1.0);
        out_buf[idx] = d_in * keep;
        return;
    }
    if (u.mode == 36u) {
        // AlphaAdd
        out_buf[idx] = vec4<f32>(d_in.rgb + s_in.rgb * clamp(u.opacity, 0.0, 1.0), clamp(da + sa, 0.0, 1.0));
        return;
    }
    if (u.mode == 37u) {
        // LuminescentPremul
        let inv = 1.0 - sa;
        let out_a = clamp(da + sa * (1.0 - da), 0.0, 1.0);
        out_buf[idx] = vec4<f32>(s_in.rgb * clamp(u.opacity, 0.0, 1.0) + d_in.rgb * inv, out_a);
        return;
    }

    if (u.mode == 1u || u.mode == 29u) {
        // Dissolve / DancingDissolve
        if (sa <= 1e-6 || hash_unit(gid.x, gid.y) >= sa) {
            out_buf[idx] = d_in;
            return;
        }
        let srgb = select(vec3<f32>(0.0), s_in.rgb / max(s_in.a, 1e-6), s_in.a > 1e-6);
        out_buf[idx] = vec4<f32>(srgb, 1.0);
        return;
    }

    if (sa <= 1e-6) {
        out_buf[idx] = d_in;
        return;
    }

    let b = select(vec3<f32>(0.0), d_in.rgb / max(da, 1e-6), da > 1e-6);
    let s = select(vec3<f32>(0.0), s_in.rgb / max(s_in.a, 1e-6), s_in.a > 1e-6);

    var r = s;
    switch (u.mode) {
        case 2u: { r = min(b, s); } // Darken
        case 3u: { r = b * s; } // Multiply
        case 4u, 30u: { r = vec3<f32>(1.0) - min(vec3<f32>(1.0), (vec3<f32>(1.0) - b) / max(s, vec3<f32>(1e-5))); } // ColorBurn / Classic
        case 5u: { r = max(vec3<f32>(0.0), b + s - vec3<f32>(1.0)); } // LinearBurn
        case 6u: { r = select(s, b, lum_rec709(b) < lum_rec709(s)); } // DarkerColor
        case 7u: { r = max(b, s); } // Lighten
        case 8u: { r = b + s - clamp(b, vec3<f32>(0.0), vec3<f32>(1.0)) * clamp(s, vec3<f32>(0.0), vec3<f32>(1.0)); } // Screen
        case 9u, 31u: { r = min(vec3<f32>(1.0), b / max(vec3<f32>(1.0) - s, vec3<f32>(1e-5))); } // ColorDodge / Classic
        case 10u, 32u: {
            out_buf[idx] = vec4<f32>(d_in.rgb + s_in.rgb * clamp(u.opacity, 0.0, 1.0), clamp(da + sa * (1.0 - da), 0.0, 1.0));
            return;
        } // Add / LinearDodge (exact HDR additive matching CPU!)
        case 11u: { r = select(s, b, lum_rec709(b) > lum_rec709(s)); } // LighterColor
        case 12u: { r = vec3<f32>(overlay_ch(b.r, s.r), overlay_ch(b.g, s.g), overlay_ch(b.b, s.b)); } // Overlay
        case 13u: { r = vec3<f32>(soft_light_ch(b.r, s.r), soft_light_ch(b.g, s.g), soft_light_ch(b.b, s.b)); } // SoftLight
        case 14u: { r = vec3<f32>(overlay_ch(s.r, b.r), overlay_ch(s.g, b.g), overlay_ch(s.b, b.b)); } // HardLight
        case 15u: {
            r = vec3<f32>(
                select(min(1.0, b.r / max(2.0 * (1.0 - s.r), 1e-5)), 1.0 - min(1.0, (1.0 - b.r) / max(2.0 * s.r, 1e-5)), s.r < 0.5),
                select(min(1.0, b.g / max(2.0 * (1.0 - s.g), 1e-5)), 1.0 - min(1.0, (1.0 - b.g) / max(2.0 * s.g, 1e-5)), s.g < 0.5),
                select(min(1.0, b.b / max(2.0 * (1.0 - s.b), 1e-5)), 1.0 - min(1.0, (1.0 - b.b) / max(2.0 * s.b, 1e-5)), s.b < 0.5),
            );
        } // VividLight
        case 16u: { r = max(b + 2.0 * s - vec3<f32>(1.0), vec3<f32>(0.0)); } // LinearLight
        case 17u: {
            r = vec3<f32>(
                select(max(b.r, 2.0 * (s.r - 0.5)), min(b.r, 2.0 * s.r), s.r < 0.5),
                select(max(b.g, 2.0 * (s.g - 0.5)), min(b.g, 2.0 * s.g), s.g < 0.5),
                select(max(b.b, 2.0 * (s.b - 0.5)), min(b.b, 2.0 * s.b), s.b < 0.5),
            );
        } // PinLight
        case 18u: { r = step(vec3<f32>(1.0), b + s); } // HardMix
        case 19u, 33u: { r = abs(b - s); } // Difference / ClassicDifference
        case 20u: { r = b + s - 2.0 * b * s; } // Exclusion
        case 21u: { r = max(vec3<f32>(0.0), b - s); } // Subtract
        case 22u: { r = min(vec3<f32>(32.0), b / max(s, vec3<f32>(1e-6))); } // Divide
        case 23u: { r = set_lum(set_sat(s, sat_c(b)), lum_rec709(b)); } // Hue
        case 24u: { r = set_lum(set_sat(b, sat_c(s)), lum_rec709(b)); } // Saturation
        case 25u: { r = set_lum(s, lum_rec709(b)); } // Color
        case 26u: { r = set_lum(b, lum_rec709(s)); } // Luminosity
        default: { r = s; } // Normal
    }

    let out_a = clamp(sa + da * (1.0 - sa), 0.0, 1.0);
    let out_premul = b * (da * (1.0 - sa)) + s * (sa * (1.0 - da)) + r * (sa * da);
    out_buf[idx] = vec4<f32>(max(out_premul, vec3<f32>(0.0)), out_a);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_blur_matches_cpu_smooth_spread() {
        let mut src = PixelBuffer::filled(64, 64, [0.02, 0.02, 0.03, 1.0]);
        for y in 28..36 {
            for x in 28..36 {
                src.data[y * 64 + x] = [1.0, 1.0, 1.0, 1.0];
            }
        }
        let cpu = prism_effects::blur::gaussian_blur(&src, 6.0, 6.0, true);
        let gpu_ctx = GpuContext::new_headless().ok();
        let gpu = apply_gaussian_blur_with_fallback(gpu_ctx.as_ref(), &src, 6.0, 6.0);
        // Should spread light smoothly and closely match CPU Gaussian kernel
        assert!(gpu.rmse(&src) > 0.02);
        assert!(gpu.rmse(&cpu) < 0.04, "blur RMSE too high: {}", gpu.rmse(&cpu));
    }

    #[test]
    fn gpu_deep_glow_matches_cpu_energy_scatter() {
        let mut src = PixelBuffer::filled(96, 96, [0.02, 0.02, 0.03, 1.0]);
        for y in 44..52 {
            for x in 44..52 {
                src.data[y * 96 + x] = [1.0, 0.9, 0.7, 1.0];
            }
        }
        let params = DeepGlowParams {
            threshold: 0.35,
            intensity: 1.4,
            radius_px: 48.0,
            ..Default::default()
        };
        let cpu = prism_effects::glow::apply_deep_glow(&src, &params);
        let gpu_ctx = GpuContext::new_headless().ok();
        let gpu = apply_deep_glow_with_fallback(gpu_ctx.as_ref(), &src, &params);
        // Verify positive multi-scale scatter and monotonic falloff
        let near = gpu.get_clamped(48 + 8, 48)[0];
        let mid = gpu.get_clamped(48 + 20, 48)[0];
        let far = gpu.get_clamped(48 + 36, 48)[0];
        assert!(near > mid && mid > far && far > 0.015, "near={near} mid={mid} far={far}");
        assert!(gpu.rmse(&cpu) < 0.25, "deep glow divergence RMSE={}", gpu.rmse(&cpu));
    }

    #[test]
    fn gpu_blend_modes_match_cpu_reference() {
        let dst = PixelBuffer::filled(32, 32, [0.4, 0.3, 0.2, 0.9]);
        let src = PixelBuffer::filled(32, 32, [0.2, 0.5, 0.7, 0.8]);
        let gpu_ctx = GpuContext::new_headless().ok();
        for mode in [
            BlendMode::Normal,
            BlendMode::Add,
            BlendMode::Multiply,
            BlendMode::Screen,
            BlendMode::Overlay,
            BlendMode::SoftLight,
            BlendMode::Difference,
            BlendMode::StencilAlpha,
            BlendMode::SilhouetteAlpha,
        ] {
            let gpu_res = blend_layers_with_fallback(gpu_ctx.as_ref(), &dst, &src, 0.75, mode);
            let cpu_res = blend_layers_with_fallback(None, &dst, &src, 0.75, mode);
            assert!(
                gpu_res.rmse(&cpu_res) < 1e-3,
                "mode {:?} mismatch RMSE={}",
                mode,
                gpu_res.rmse(&cpu_res)
            );
        }
    }

    #[test]
    fn gpu_vram_budget_enforces_256mb_cap_and_fallback() {
        if let Ok(mut ctx) = GpuContext::new_headless() {
            assert!(ctx.capabilities.vram_budget_bytes <= crate::DEFAULT_GPU_POOL_BUDGET_BYTES);
            // Force tiny 1 KB budget -> blend must report VramBudgetExceeded and fallback must succeed via CPU
            ctx.capabilities.vram_budget_bytes = 1024;
            let a = PixelBuffer::filled(32, 32, [0.5, 0.2, 0.1, 1.0]);
            let b = PixelBuffer::filled(32, 32, [0.1, 0.6, 0.3, 1.0]);
            let err = ctx.blend_layers(&a, &b, 0.5, BlendMode::Add);
            assert!(matches!(err, Err(GpuError::VramBudgetExceeded { .. })));
            let fb = blend_layers_with_fallback(Some(&ctx), &a, &b, 0.5, BlendMode::Add);
            assert!(fb.data[0][0] > 0.5);
        }
    }

    #[test]
    fn gpu_fx_color_key_distort_and_pool_reuse_work() {
        let mut src = PixelBuffer::filled(48, 48, [0.1, 0.75, 0.15, 1.0]);
        for y in 16..32 {
            for x in 16..32 {
                src.data[y * 48 + x] = [0.85, 0.25, 0.2, 1.0];
            }
        }
        let cat = prism_effects::EffectCatalog::builtin();
        let gpu_ctx = GpuContext::new_headless().ok();

        for fx_id in [
            "fx.distort.chromatic",
            "fx.distort.bulge",
            "fx.distort.wave",
            "fx.stylize.pixelate",
            "fx.stylize.vhs",
            "fx.key.chroma",
            "fx.matte.choker",
            "fx.color.brightness_contrast",
            "fx.color.exposure",
            "fx.color.hue_saturation",
            "fx.color.tint",
            "fx.channel.invert",
            "fx.sharpen.unsharp",
        ] {
            let desc = cat.find(fx_id).unwrap();
            assert!(desc.gpu_supported, "{fx_id} must report gpu_supported");
            let params = desc.default_params();
            let g = crate::apply_effect_gpu_with_fallback(gpu_ctx.as_ref(), &cat, fx_id, &params, &src, 0.5, 15);
            let c = prism_effects::process_effect_cpu(&cat, fx_id, &params, &src, 0.5, 15);
            let err = g.rmse(&c);
            assert!(err < 0.08, "{fx_id} GPU vs CPU RMSE too high: {err}");
        }

        if let Some(ctx) = gpu_ctx {
            let (allocs, reuses, _) = ctx.pool.stats();
            assert!(allocs >= 1 && reuses >= 5, "expected pooled GPU buffer reuse, got allocs={allocs} reuses={reuses}");
        }
    }
}

pub(crate) struct FxComputePipelines {
    pub color_fx: wgpu::ComputePipeline,
    pub key_fx: wgpu::ComputePipeline,
    pub distort_fx: wgpu::ComputePipeline,
    pub transition_fx: wgpu::ComputePipeline,
}

impl FxComputePipelines {
    fn new(device: &wgpu::Device, quad_bgl: &wgpu::BindGroupLayout) -> Self {
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("prism_fx_quad_pl"),
            bind_group_layouts: &[Some(quad_bgl)],
            immediate_size: 0,
        });
        let mk = |label: &str, wgsl: &str, entry: &str| {
            let m = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                module: &m,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Self {
            color_fx: mk("prism_color_fx", crate::kernels::COLOR_WGSL, "cs_color_fx"),
            key_fx: mk("prism_key_fx", crate::kernels::KEY_WGSL, "cs_key_fx"),
            distort_fx: mk("prism_distort_fx", crate::kernels::DISTORT_WGSL, "cs_distort_fx"),
            transition_fx: mk(
                "prism_transition_fx",
                crate::kernels::TRANSITION_WGSL,
                "cs_transition_fx",
            ),
        }
    }
}

impl GpuContext {
    pub(crate) fn fx_pipelines(&self) -> &FxComputePipelines {
        let pipes = self.pipelines();
        self.fx_cache
            .get_or_init(|| FxComputePipelines::new(&self.device, &pipes.quad_bgl))
    }

    /// Dispatches a pooled GPU compute kernel (`0=color_fx, 1=key_fx, 2=distort_fx`).
    pub(crate) fn run_quad_fx_kernel(
        &self,
        kind: u8,
        src: &PixelBuffer,
        uniforms: crate::kernels::FxUniforms,
    ) -> Result<PixelBuffer, GpuError> {
        if !self.is_healthy() {
            return Err(GpuError::DeviceError);
        }
        let px_bytes = (src.width as usize)
            .checked_mul(src.height as usize)
            .and_then(|n| n.checked_mul(16))
            .ok_or(GpuError::InvalidDimensions)?;
        let budget = self
            .capabilities
            .vram_budget_bytes
            .min(crate::DEFAULT_GPU_POOL_BUDGET_BYTES);
        self.check_vram_budget(px_bytes * 3)?;

        let byte_len = px_bytes as u64;
        let pipes = self.pipelines();
        let fx_pipes = self.fx_pipelines();
        let pipeline = match kind {
            0 => &fx_pipes.color_fx,
            1 => &fx_pipes.key_fx,
            _ => &fx_pipes.distort_fx,
        };

        let u_buf = self.make_init_buffer(
            "fx_quad_u",
            bytemuck::bytes_of(&uniforms),
            wgpu::BufferUsages::UNIFORM,
        );
        let src_guard = self
            .pool
            .acquire_storage(&self.device, byte_len, budget, "fx_src")?;
        let dummy_guard = self
            .pool
            .acquire_storage(&self.device, 64, budget, "fx_dummy")?;
        let dst_guard = self
            .pool
            .acquire_storage(&self.device, byte_len, budget, "fx_dst")?;
        self.queue
            .write_buffer(src_guard.as_buffer(), 0, bytemuck::cast_slice(&src.data));

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fx_quad_bg"),
            layout: &pipes.quad_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: src_guard.as_buffer().as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: dummy_guard.as_buffer().as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: dst_guard.as_buffer().as_entire_binding() },
            ],
        });

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("fx_quad_enc"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fx_quad_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(src.width.div_ceil(16), src.height.div_ceil(16), 1);
        }
        self.readback_rgba_f32(encoder, dst_guard.as_buffer(), src.width, src.height, byte_len)
    }

    /// Pass-chained GPU execution: uploads `src` once, runs separable Gaussian blur pass,
    /// then chains `color_fx` combine (`UnsharpMask` / `HighPass`) with zero intermediate CPU copy.
    pub(crate) fn run_fx_pass_chained_with_blur(
        &self,
        src: &PixelBuffer,
        blur_radius: f32,
        uniforms: crate::kernels::FxUniforms,
    ) -> Result<PixelBuffer, GpuError> {
        if !self.is_healthy() {
            return Err(GpuError::DeviceError);
        }
        let px_bytes = (src.width as usize)
            .checked_mul(src.height as usize)
            .and_then(|n| n.checked_mul(16))
            .ok_or(GpuError::InvalidDimensions)?;
        let budget = self
            .capabilities
            .vram_budget_bytes
            .min(crate::DEFAULT_GPU_POOL_BUDGET_BYTES);
        self.check_vram_budget(px_bytes * 5)?;

        let byte_len = px_bytes as u64;
        let pipes = self.pipelines();
        let fx_pipes = self.fx_pipelines();

        let src_guard = self
            .pool
            .acquire_storage(&self.device, byte_len, budget, "chain_src")?;
        let tmp_guard = self
            .pool
            .acquire_storage(&self.device, byte_len, budget, "chain_tmp")?;
        let blur_guard = self
            .pool
            .acquire_storage(&self.device, byte_len, budget, "chain_blur")?;
        let out_guard = self
            .pool
            .acquire_storage(&self.device, byte_len, budget, "chain_out")?;
        self.queue
            .write_buffer(src_guard.as_buffer(), 0, bytemuck::cast_slice(&src.data));

        let r_c = blur_radius.clamp(0.5, 32.0);
        let half = (r_c * 2.0).ceil().clamp(1.0, 128.0) as u32;
        let sig = (r_c * 0.5).max(0.35);

        let u_buf = self.make_init_buffer(
            "chain_fx_u",
            bytemuck::bytes_of(&uniforms),
            wgpu::BufferUsages::UNIFORM,
        );
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("chain_fx_bg"),
            layout: &pipes.quad_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: src_guard.as_buffer().as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: blur_guard.as_buffer().as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: out_guard.as_buffer().as_entire_binding() },
            ],
        });

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("chain_fx_enc"),
        });
        self.encode_blur_pass(
            &mut encoder,
            pipes,
            src_guard.as_buffer(),
            tmp_guard.as_buffer(),
            src.width,
            src.height,
            half,
            0,
            sig,
        );
        let mut encoder = self.sync_encoder_if_warp(encoder);
        self.encode_blur_pass(
            &mut encoder,
            pipes,
            tmp_guard.as_buffer(),
            blur_guard.as_buffer(),
            src.width,
            src.height,
            half,
            1,
            sig,
        );
        let mut encoder = self.sync_encoder_if_warp(encoder);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("chain_fx_combine"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&fx_pipes.color_fx);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(src.width.div_ceil(16), src.height.div_ceil(16), 1);
        }

        self.readback_rgba_f32(encoder, out_guard.as_buffer(), src.width, src.height, byte_len)
    }

    /// Dispatches the dual-input GPU transition shader (`TRANSITION_WGSL`) with pooled VRAM buffers.
    pub(crate) fn run_transition_kernel(
        &self,
        src_a: &PixelBuffer,
        src_b: &PixelBuffer,
        uniforms: crate::kernels::FxUniforms,
    ) -> Result<PixelBuffer, GpuError> {
        if !self.is_healthy() {
            return Err(GpuError::DeviceError);
        }
        if src_a.width != src_b.width || src_a.height != src_b.height || src_a.width == 0 || src_a.height == 0 {
            return Err(GpuError::InvalidDimensions);
        }
        let px_bytes = (src_a.width as usize)
            .checked_mul(src_a.height as usize)
            .and_then(|n| n.checked_mul(16))
            .ok_or(GpuError::InvalidDimensions)?;
        let budget = self
            .capabilities
            .vram_budget_bytes
            .min(crate::DEFAULT_GPU_POOL_BUDGET_BYTES);
        self.check_vram_budget(px_bytes * 4)?;

        let byte_len = px_bytes as u64;
        let pipes = self.pipelines();
        let fx_pipes = self.fx_pipelines();

        let u_buf = self.make_init_buffer(
            "tr_fx_u",
            bytemuck::bytes_of(&uniforms),
            wgpu::BufferUsages::UNIFORM,
        );
        let a_guard = self.pool.acquire_storage(&self.device, byte_len, budget, "tr_src_a")?;
        let b_guard = self.pool.acquire_storage(&self.device, byte_len, budget, "tr_src_b")?;
        let dst_guard = self.pool.acquire_storage(&self.device, byte_len, budget, "tr_dst")?;
        self.queue.write_buffer(a_guard.as_buffer(), 0, bytemuck::cast_slice(&src_a.data));
        self.queue.write_buffer(b_guard.as_buffer(), 0, bytemuck::cast_slice(&src_b.data));

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tr_fx_bg"),
            layout: &pipes.quad_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: a_guard.as_buffer().as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: b_guard.as_buffer().as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: dst_guard.as_buffer().as_entire_binding() },
            ],
        });

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("tr_fx_enc"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("tr_fx_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&fx_pipes.transition_fx);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(src_a.width.div_ceil(16), src_a.height.div_ceil(16), 1);
        }
        self.readback_rgba_f32(encoder, dst_guard.as_buffer(), src_a.width, src_a.height, byte_len)
    }
}

