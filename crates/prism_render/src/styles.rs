//! Evaluates the per-layer `LayerStyles` stack (`DropShadow`, `InnerShadow`, `OuterGlow`, `InnerGlow`,
//! `BevelEmboss`, `Satin`, `Stroke`, `ColorOverlay`, `GradientOverlay`).

use prism_color::PixelBuffer;
use prism_effects::extra::{
    alpha_stroke_style, bevel_emboss_style, color_overlay_style, gradient_overlay_style,
    inner_glow_style, inner_shadow_style, outer_glow_style, satin_style,
};
use prism_effects::stylize::drop_shadow;
use prism_project::LayerStyles;

pub fn apply_layer_styles(src: &PixelBuffer, styles: &LayerStyles) -> PixelBuffer {
    let mut out = src.clone();

    if styles.color_overlay_enabled {
        out = color_overlay_style(&out, styles.color_overlay_color, styles.color_overlay_opacity);
    }
    if styles.gradient_overlay_enabled {
        out = gradient_overlay_style(
            &out,
            styles.gradient_overlay_a,
            styles.gradient_overlay_b,
            styles.gradient_overlay_angle_deg,
            styles.gradient_overlay_opacity,
        );
    }
    if styles.satin_enabled {
        let c = styles.satin_color;
        out = satin_style(
            &out,
            c,
            styles.satin_opacity,
            styles.global_light_angle_deg,
            8.0,
            6.0,
        );
    }
    if styles.inner_shadow_enabled {
        let c = styles.inner_shadow_color;
        out = inner_shadow_style(
            &out,
            [c[0], c[1], c[2]],
            c[3],
            styles.global_light_angle_deg,
            styles.inner_shadow_distance_px,
            styles.inner_shadow_softness_px,
        );
    }
    if styles.inner_glow_enabled {
        out = inner_glow_style(
            &out,
            styles.inner_glow_color,
            styles.inner_glow_radius_px,
            styles.inner_glow_intensity,
        );
    }
    if styles.bevel_emboss_enabled {
        out = bevel_emboss_style(
            &out,
            styles.global_light_angle_deg,
            styles.bevel_depth,
            styles.bevel_softness_px,
        );
    }
    if styles.stroke_enabled {
        out = alpha_stroke_style(
            &out,
            styles.stroke_color,
            styles.stroke_width_px,
            styles.stroke_opacity,
        );
    }
    if styles.outer_glow_enabled {
        out = outer_glow_style(
            &out,
            styles.outer_glow_color,
            styles.outer_glow_radius_px,
            styles.outer_glow_intensity,
        );
    }
    if styles.drop_shadow_enabled {
        let c = styles.drop_shadow_color;
        out = drop_shadow(
            &out,
            [c[0], c[1], c[2]],
            c[3],
            styles.drop_shadow_angle_deg,
            styles.drop_shadow_distance_px,
            styles.drop_shadow_softness_px,
        );
    }
    out
}

