//! Linear-light f32 pixel buffers, wide-gamut/HDR color space transforms, 38 blend modes,
//! 1D+3D tetrahedral `.cube` LUTs, and accurate color scopes.

pub mod blend;
pub mod buffer;
pub mod lut;
pub mod scopes;
pub mod space;

pub use blend::{blend_pixel, lum, BlendMode};
pub use buffer::PixelBuffer;
pub use lut::{CubeLut, LutError};
pub use scopes::{compute_scopes, ScopesData};
pub use space::{
    aces_tonemap_rgb, convert_color_space, convert_primaries, hlg_to_linear, linear_to_hlg,
    linear_to_logc3, linear_to_pq, linear_to_rec709, linear_to_slog3, linear_to_srgb,
    logc3_to_linear, luminance_rec709, pq_to_linear, rec709_to_linear, slog3_to_linear,
    srgb_to_linear, ColorSpace,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn srgb_roundtrip_and_blend_38() {
        for i in 0..=255u8 {
            let lin = srgb_to_linear(i as f32 / 255.0);
            let back = (linear_to_srgb(lin) * 255.0 + 0.5) as u8;
            assert_eq!(back, i);
        }
        assert_eq!(BlendMode::ALL.len(), 38);
        let dst = [0.2, 0.3, 0.4, 1.0];
        let src = [0.5, 0.5, 0.5, 1.0];
        let mult = blend_pixel(dst, src, 1.0, BlendMode::Multiply, 0);
        assert!((mult[0] - 0.1).abs() < 1e-5);
        let add = blend_pixel(dst, src, 1.0, BlendMode::Add, 0);
        assert!((add[0] - 0.7).abs() < 1e-5);
        let st_luma = blend_pixel(dst, [1.0, 1.0, 1.0, 1.0], 1.0, BlendMode::StencilLuma, 0);
        assert!((st_luma[3] - 1.0).abs() < 1e-4);
    }

    #[test]
    fn smooth_hdr_tonemap_has_no_cliff() {
        let mut p_lo = PixelBuffer::filled(2, 2, [0.99, 0.99, 0.99, 1.0]);
        let p_hi = PixelBuffer::filled(2, 2, [1.01, 1.01, 1.01, 1.0]);
        let b_lo = p_lo.to_srgb_rgba8(true)[0];
        let b_hi = p_hi.to_srgb_rgba8(true)[0];
        assert!((b_hi as i32 - b_lo as i32).abs() <= 4, "tonemap discontinuity: {b_lo} vs {b_hi}");
        p_lo.data[0] = [0.5, 0.5, 0.5, 1.0];
        let _ = p_lo.sample_bicubic(0.5, 0.5, true);
    }

    #[test]
    fn cube_lut_3d_tetrahedral_and_shaper() {
        let lut_txt = "\
TITLE \"Test Shaper+3D\"\n\
LUT_1D_SIZE 2\n\
LUT_3D_SIZE 2\n\
0.0 0.0 0.0\n\
1.0 1.0 1.0\n\
0.0 0.0 0.0\n\
1.0 0.0 0.0\n\
0.0 1.0 0.0\n\
1.0 1.0 0.0\n\
0.0 0.0 1.0\n\
1.0 0.0 1.0\n\
0.0 1.0 1.0\n\
1.0 1.0 1.0\n";
        let lut = CubeLut::parse(lut_txt).unwrap();
        let out = lut.sample([0.25, 0.5, 0.75]);
        assert!((out[0] - 0.25).abs() < 1e-5);
        assert!((out[1] - 0.50).abs() < 1e-5);
        assert!((out[2] - 0.75).abs() < 1e-5);
    }

    #[test]
    fn color_space_hdr_and_scopes_orientation() {
        let acg = convert_color_space([0.8, 0.2, 0.1], ColorSpace::LinearSrgb, ColorSpace::ACEScg);
        let back = convert_color_space(acg, ColorSpace::ACEScg, ColorSpace::LinearSrgb);
        assert!((back[0] - 0.8).abs() < 1e-3 && (back[1] - 0.2).abs() < 1e-3);

        let pq = linear_to_pq(10.0);
        assert!((pq_to_linear(pq) - 10.0).abs() < 1e-2);

        let white = PixelBuffer::filled(32, 32, [1.0, 1.0, 1.0, 1.0]);
        let sw = compute_scopes(&white);
        // Row 0 in luma_waveform represents 1.0 (white at top)
        assert!(sw.luma_waveform[0] > 0.99);
        assert_eq!(sw.luma_waveform[(sw.wf_rows - 1) * sw.wf_cols], 0.0);
    }
}

