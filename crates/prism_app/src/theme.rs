//! Studio Dark & Light Theme Palettes & Card Helpers (`egui 0.38`).

use egui::{Color32, CornerRadius, Frame, Margin, Stroke, Ui, Visuals};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UiTheme {
    Dark,
    Light,
}

pub const ACCENT_CYAN: Color32 = Color32::from_rgb(56, 189, 248);
pub const ACCENT_VIOLET: Color32 = Color32::from_rgb(168, 85, 247);
pub const ACCENT_AMBER: Color32 = Color32::from_rgb(245, 158, 11);
pub const ACCENT_GREEN: Color32 = Color32::from_rgb(34, 197, 94);
pub const ACCENT_RED: Color32 = Color32::from_rgb(239, 68, 68);

pub fn apply_theme(ctx: &egui::Context, theme: UiTheme) {
    let mut vis = match theme {
        UiTheme::Dark => Visuals::dark(),
        UiTheme::Light => Visuals::light(),
    };
    if theme == UiTheme::Dark {
        vis.panel_fill = Color32::from_rgb(20, 23, 30);
        vis.window_fill = Color32::from_rgb(24, 28, 37);
        vis.extreme_bg_color = Color32::from_rgb(13, 15, 20);
        vis.faint_bg_color = Color32::from_rgb(29, 34, 44);
        vis.widgets.inactive.bg_fill = Color32::from_rgb(34, 39, 51);
        vis.widgets.hovered.bg_fill = Color32::from_rgb(48, 56, 74);
        vis.widgets.active.bg_fill = Color32::from_rgb(56, 130, 195);
        vis.selection.bg_fill = Color32::from_rgba_unmultiplied(56, 189, 248, 80);
        vis.selection.stroke = Stroke::new(1.5, ACCENT_CYAN);
    }
    vis.window_corner_radius = CornerRadius::same(8);
    ctx.set_visuals(vis);
}

pub fn studio_card(ui: &Ui) -> Frame {
    let dark = ui.visuals().dark_mode;
    Frame::new()
        .fill(if dark {
            Color32::from_rgb(27, 31, 41)
        } else {
            Color32::from_rgb(242, 244, 248)
        })
        .stroke(Stroke::new(
            1.0,
            if dark {
                Color32::from_rgb(46, 53, 68)
            } else {
                Color32::from_rgb(208, 214, 224)
            },
        ))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::same(10))
}

