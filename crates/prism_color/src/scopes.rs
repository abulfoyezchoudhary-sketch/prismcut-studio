//! Real pixel-sampled Video Scopes: Histogram, Luma Waveform, RGB Parade, and Vectorscope.
//! Convention: `wf_rows` stores row `0` = white `1.0` (top of plot) down to `wf_rows - 1` = black `0.0` (bottom).

use crate::buffer::PixelBuffer;
use crate::space::linear_to_srgb;

#[derive(Debug, Clone)]
pub struct ScopesData {
    /// 256-bin normalized RGB + Luma histograms (0..1).
    pub hist_r: [f32; 256],
    pub hist_g: [f32; 256],
    pub hist_b: [f32; 256],
    pub hist_luma: [f32; 256],
    /// Waveform / Parade grid: `cols` x `rows` density (row 0 = top white 1.0, bottom = black 0.0).
    pub wf_cols: usize,
    pub wf_rows: usize,
    pub luma_waveform: Vec<f32>,
    pub parade_r: Vec<f32>,
    pub parade_g: Vec<f32>,
    pub parade_b: Vec<f32>,
    /// Vectorscope 96x96 Cb/Cr density grid.
    pub vec_size: usize,
    pub vectorscope: Vec<f32>,
}

pub fn compute_scopes(buf: &PixelBuffer) -> ScopesData {
    let wf_cols = 128usize;
    let wf_rows = 64usize;
    let vec_size = 96usize;

    let mut hr = [0u32; 256];
    let mut hg = [0u32; 256];
    let mut hb = [0u32; 256];
    let mut hl = [0u32; 256];

    let mut wf = vec![0u32; wf_cols * wf_rows];
    let mut pr = vec![0u32; wf_cols * wf_rows];
    let mut pg = vec![0u32; wf_cols * wf_rows];
    let mut pb = vec![0u32; wf_cols * wf_rows];
    let mut vs = vec![0u32; vec_size * vec_size];

    let w = buf.width.max(1) as usize;
    let h = buf.height.max(1) as usize;
    // Bounded max stride of 2 keeps 4K responsive while never skipping highlights/clipping bands.
    let step_x = (w / 512).clamp(1, 2);
    let step_y = (h / 288).clamp(1, 2);

    for y in (0..h).step_by(step_y) {
        for x in (0..w).step_by(step_x) {
            let p = buf.data[y * w + x];
            let a = p[3].max(1e-6);
            let r = linear_to_srgb((p[0] / a).clamp(0.0, 1.0));
            let g = linear_to_srgb((p[1] / a).clamp(0.0, 1.0));
            let b = linear_to_srgb((p[2] / a).clamp(0.0, 1.0));
            let y_rec = (0.2126 * r + 0.7152 * g + 0.0722 * b).clamp(0.0, 1.0);

            hr[((r * 255.0).round() as usize).min(255)] += 1;
            hg[((g * 255.0).round() as usize).min(255)] += 1;
            hb[((b * 255.0).round() as usize).min(255)] += 1;
            hl[((y_rec * 255.0).round() as usize).min(255)] += 1;

            let col = ((x * wf_cols) / w).min(wf_cols - 1);
            let row_y = (((1.0 - y_rec) * (wf_rows - 1) as f32).round() as usize).min(wf_rows - 1);
            let row_r = (((1.0 - r) * (wf_rows - 1) as f32).round() as usize).min(wf_rows - 1);
            let row_g = (((1.0 - g) * (wf_rows - 1) as f32).round() as usize).min(wf_rows - 1);
            let row_b = (((1.0 - b) * (wf_rows - 1) as f32).round() as usize).min(wf_rows - 1);
            wf[row_y * wf_cols + col] += 1;
            pr[row_r * wf_cols + col] += 1;
            pg[row_g * wf_cols + col] += 1;
            pb[row_b * wf_cols + col] += 1;

            // Rec.709 Cb/Cr (-0.5..+0.5)
            let cb = -0.1146 * r - 0.3854 * g + 0.5 * b;
            let cr = 0.5 * r - 0.4542 * g - 0.0458 * b;
            let vx = (((cb + 0.5).clamp(0.0, 1.0)) * (vec_size - 1) as f32) as usize;
            let vy = (((0.5 - cr).clamp(0.0, 1.0)) * (vec_size - 1) as f32) as usize;
            vs[vy * vec_size + vx] += 1;
        }
    }

    let norm_hist = |src: &[u32; 256]| -> [f32; 256] {
        let m = src.iter().copied().max().unwrap_or(1).max(1) as f32;
        let mut out = [0.0; 256];
        for i in 0..256 { out[i] = src[i] as f32 / m; }
        out
    };
    let norm_grid = |src: &[u32]| -> Vec<f32> {
        let m = src.iter().copied().max().unwrap_or(1).max(1) as f32;
        src.iter().map(|&v| (v as f32 / m).sqrt()).collect()
    };

    ScopesData {
        hist_r: norm_hist(&hr),
        hist_g: norm_hist(&hg),
        hist_b: norm_hist(&hb),
        hist_luma: norm_hist(&hl),
        wf_cols,
        wf_rows,
        luma_waveform: norm_grid(&wf),
        parade_r: norm_grid(&pr),
        parade_g: norm_grid(&pg),
        parade_b: norm_grid(&pb),
        vec_size,
        vectorscope: norm_grid(&vs),
    }
}

