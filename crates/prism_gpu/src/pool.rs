//! Pooled `wgpu` storage & staging-readback buffer manager with VRAM budget enforcement.

use crate::GpuError;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

/// Pooled GPU storage buffer returned to `GpuResourcePool` when dropped.
pub struct PooledGpuBuffer {
    pub buffer: Option<wgpu::Buffer>,
    pub size: u64,
    pub is_readback: bool,
    pool: Arc<Mutex<PoolInner>>,
}

impl PooledGpuBuffer {
    pub fn as_buffer(&self) -> &wgpu::Buffer {
        self.buffer.as_ref().expect("pooled buffer active")
    }
}

impl Drop for PooledGpuBuffer {
    fn drop(&mut self) {
        if let Some(buf) = self.buffer.take() {
            if let Ok(mut guard) = self.pool.lock() {
                guard.recycle(self.size, self.is_readback, buf);
            }
        }
    }
}

#[derive(Default)]
struct PoolInner {
    storage_buckets: BTreeMap<u64, Vec<wgpu::Buffer>>,
    readback_buckets: BTreeMap<u64, Vec<wgpu::Buffer>>,
    cached_bytes: usize,
    max_cached_bytes: usize,
    pub allocations: u64,
    pub reuses: u64,
}

impl PoolInner {
    fn recycle(&mut self, bucket_size: u64, is_readback: bool, buf: wgpu::Buffer) {
        let size_u = bucket_size as usize;
        if size_u > self.max_cached_bytes / 2 {
            return;
        }
        while self.cached_bytes + size_u > self.max_cached_bytes {
            // Evict largest unused bucket first
            let evicted = if let Some((&k, vec)) = self.storage_buckets.iter_mut().next_back() {
                let b = vec.pop();
                if vec.is_empty() {
                    self.storage_buckets.remove(&k);
                }
                b.map(|_| k as usize)
            } else if let Some((&k, vec)) = self.readback_buckets.iter_mut().next_back() {
                let b = vec.pop();
                if vec.is_empty() {
                    self.readback_buckets.remove(&k);
                }
                b.map(|_| k as usize)
            } else {
                None
            };
            if let Some(bytes) = evicted {
                self.cached_bytes = self.cached_bytes.saturating_sub(bytes);
            } else {
                break;
            }
        }
        self.cached_bytes += size_u;
        let map = if is_readback {
            &mut self.readback_buckets
        } else {
            &mut self.storage_buckets
        };
        map.entry(bucket_size).or_default().push(buf);
    }
}

/// Persistent reusable GPU buffer pool preventing per-frame allocation churn across playback & export.
#[derive(Clone)]
pub struct GpuResourcePool {
    inner: Arc<Mutex<PoolInner>>,
}

impl GpuResourcePool {
    pub fn new(max_cached_bytes: usize) -> Self {
        Self {
            inner: Arc::new(Mutex::new(PoolInner {
                max_cached_bytes,
                ..Default::default()
            })),
        }
    }

    pub fn acquire_storage(
        &self,
        device: &wgpu::Device,
        min_bytes: u64,
        budget_limit: usize,
        label: &str,
    ) -> Result<PooledGpuBuffer, GpuError> {
        let bucket = min_bytes.next_power_of_two().max(4096);
        if bucket as usize > budget_limit {
            return Err(GpuError::VramBudgetExceeded {
                requested: bucket as usize,
                budget: budget_limit,
            });
        }
        let reused = {
            let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(vec) = g.storage_buckets.get_mut(&bucket) {
                if let Some(buf) = vec.pop() {
                    g.cached_bytes = g.cached_bytes.saturating_sub(bucket as usize);
                    g.reuses += 1;
                    Some(buf)
                } else {
                    None
                }
            } else {
                None
            }
        };
        let buffer = match reused {
            Some(b) => b,
            None => {
                if let Ok(mut g) = self.inner.lock() {
                    g.allocations += 1;
                }
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: bucket,
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_SRC
                        | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            }
        };
        Ok(PooledGpuBuffer {
            buffer: Some(buffer),
            size: bucket,
            is_readback: false,
            pool: Arc::clone(&self.inner),
        })
    }

    pub fn acquire_readback(
        &self,
        device: &wgpu::Device,
        min_bytes: u64,
    ) -> PooledGpuBuffer {
        let bucket = min_bytes.next_power_of_two().max(4096);
        let reused = {
            let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(vec) = g.readback_buckets.get_mut(&bucket) {
                if let Some(buf) = vec.pop() {
                    g.cached_bytes = g.cached_bytes.saturating_sub(bucket as usize);
                    g.reuses += 1;
                    Some(buf)
                } else {
                    None
                }
            } else {
                None
            }
        };
        let buffer = match reused {
            Some(b) => b,
            None => {
                if let Ok(mut g) = self.inner.lock() {
                    g.allocations += 1;
                }
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("prism_pooled_readback"),
                    size: bucket,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            }
        };
        PooledGpuBuffer {
            buffer: Some(buffer),
            size: bucket,
            is_readback: true,
            pool: Arc::clone(&self.inner),
        }
    }

    pub fn stats(&self) -> (u64, u64, usize) {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        (g.allocations, g.reuses, g.cached_bytes)
    }

    pub fn clear(&self) {
        if let Ok(mut g) = self.inner.lock() {
            g.storage_buckets.clear();
            g.readback_buckets.clear();
            g.cached_bytes = 0;
        }
    }
}

