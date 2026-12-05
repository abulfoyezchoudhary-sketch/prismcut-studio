//! Color Grading Page (Interactive Color Wheels, Curves, Qualifiers, Power Windows, LUT, Versions),
//! Live Scopes (RGB Parade, Luma Waveform, Histogram, Vectorscope),
//! Multi-Track Audio Mixer & DSP, 3D Controls, and Deliver / Export Queue.

use crate::theme::{studio_card, ACCENT_AMBER, ACCENT_CYAN, ACCENT_GREEN, ACCENT_RED, ACCENT_VIOLET};
use egui::{pos2, Color32, CornerRadius, Rect, Sense, Stroke, Ui, Vec2};
use prism_color::ColorSpace;
use prism_engine::{Command, EditorSession, EffectTarget};
use prism_project::v2::{ColorGradeNode, ColorNodeConnection, ColorNodeGraph, ColorNodeKind};
use prism_project::{
    AudioBus, AudioDspEffect, ColorGrade, CurvePoint, ExportTarget, Layer, LayerKind,
    LayerStyles, LightKind, Primitive3D, RenderJob, RenderJobStatus, SavedColorGradeVersion,
    TrackMatteMode,
};
use prism_render::CameraViewPreset;
use prism_time::Tick;
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScopeViewKind {
    Parade,
    Waveform,
    Histogram,
    Vectorscope,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CurveChannel {
    Luma,
    Red,
    Green,
    Blue,
    HueVsHue,
    HueVsSat,
    HueVsLum,
    LumVsSat,
    SatVsSat,
}

pub struct ColorAudioExportState {
    pub scope_kind: ScopeViewKind,
    pub curve_chan: CurveChannel,
    pub dragging_curve_pt: Option<usize>,
    pub selected_color_node_id: Option<String>,
    pub selected_preset_idx: usize,
    pub export_path_text: String,
    pub export_target_comp: bool,
    pub grade_version_name: String,
    pub export_custom_override: bool,
    pub export_width: u32,
    pub export_height: u32,
    pub export_fps: u32,
    pub export_crf: u8,
    pub export_audio_kbps: u32,
    pub export_include_alpha: bool,
}

impl Default for ColorAudioExportState {
    fn default() -> Self {
        let out = std::env::temp_dir()
            .join("prismcut_export.mp4")
            .to_string_lossy()
            .to_string();
        Self {
            scope_kind: ScopeViewKind::Parade,
            curve_chan: CurveChannel::Luma,
            dragging_curve_pt: None,
            selected_color_node_id: None,
            selected_preset_idx: 2, // Web Fast MP4 720p default
            export_path_text: out,
            export_target_comp: false,
            grade_version_name: "Look v1".into(),
            export_custom_override: false,
            export_width: 3840,
            export_height: 2160,
            export_fps: 60,
            export_crf: 15,
            export_audio_kbps: 320,
            export_include_alpha: false,
        }
    }
}

fn color_wheel_widget(ui: &mut Ui, label: &str, rgba: &mut [f32; 4], is_gain: bool) -> bool {
    let mut changed = false;
    let default_val = if is_gain { 1.0 } else { 0.0 };
    ui.vertical(|ui| {
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new(label).strong());
            if ui.small_button("Reset").clicked() {
                *rgba = [default_val, default_val, default_val, default_val];
                changed = true;
            }
        });
        let radius = 42.0f32;
        let (r, painter) = ui.allocate_painter(Vec2::splat(radius * 2.0 + 10.0), Sense::click_and_drag());
        let center = r.rect.center();
        painter.circle_filled(center, radius, Color32::from_rgb(20, 24, 32));

        // Hue ring ticks (Red, Yellow, Green, Cyan, Blue, Magenta)
        let hues = [
            Color32::RED,
            Color32::YELLOW,
            Color32::GREEN,
            Color32::from_rgb(0, 255, 255),
            Color32::BLUE,
            Color32::from_rgb(255, 0, 255),
        ];
        for (i, &hc) in hues.iter().enumerate() {
            let a = (i as f32 / 6.0) * std::f32::consts::TAU;
            let p0 = pos2(center.x + a.cos() * (radius - 6.0), center.y + a.sin() * (radius - 6.0));
            let p1 = pos2(center.x + a.cos() * radius, center.y + a.sin() * radius);
            painter.line_segment([p0, p1], Stroke::new(2.5, hc));
        }
        painter.circle_stroke(center, radius, Stroke::new(1.5, Color32::from_gray(90)));

        // Compute current puck XY from RGB delta relative to default
        let dr = rgba[0] - default_val;
        let dg = rgba[1] - default_val;
        let db = rgba[2] - default_val;
        let px_dx = (dr - 0.5 * (dg + db)) * 45.0;
        let px_dy = ((dg - db) * 0.866) * 45.0;
        let puck = pos2(
            (center.x + px_dx).clamp(center.x - radius + 4.0, center.x + radius - 4.0),
            (center.y + px_dy).clamp(center.y - radius + 4.0, center.y + radius - 4.0),
        );
        painter.line_segment([center, puck], Stroke::new(1.0, Color32::from_gray(140)));
        painter.circle_filled(puck, 5.0, Color32::WHITE);

        if r.dragged() || r.clicked() {
            if let Some(pos) = r.interact_pointer_pos() {
                let mut vx = (pos.x - center.x) / radius;
                let mut vy = (pos.y - center.y) / radius;
                let mag = vx.hypot(vy);
                if mag > 1.0 {
                    vx /= mag;
                    vy /= mag;
                }
                let scale = 0.5;
                rgba[0] = default_val + vx * scale;
                rgba[1] = default_val + (-0.5 * vx + 0.866 * vy) * scale;
                rgba[2] = default_val + (-0.5 * vx - 0.866 * vy) * scale;
                changed = true;
            }
        }

        let (m_min, m_max) = if is_gain { (0.2, 2.5) } else { (-0.5, 0.5) };
        if ui
            .add(egui::Slider::new(&mut rgba[3], m_min..=m_max).text("Master"))
            .changed()
        {
            changed = true;
        }
    });
    changed
}

pub fn draw_color_page(ui: &mut Ui, sess: &mut EditorSession, state: &mut ColorAudioExportState) {
    let Some(target) = sess.selected_effect_target() else {
        ui.label("Select a Timeline Clip or Motion Layer to color grade.");
        return;
    };

    let mut grade: ColorGrade = match &target {
        EffectTarget::CompLayer { comp_id, layer_id } => sess
            .project
            .find_comp(comp_id)
            .and_then(|c| c.layers.iter().find(|l| l.id == *layer_id))
            .map(|l| l.grade.clone())
            .unwrap_or_default(),
        EffectTarget::SequenceClip { sequence_id, track_id, clip_id } => sess
            .project
            .find_sequence(sequence_id)
            .and_then(|s| s.tracks.iter().find(|t| t.id == *track_id))
            .and_then(|t| t.clips.iter().find(|c| c.id == *clip_id))
            .map(|c| c.grade.clone())
            .unwrap_or_default(),
    };

    let mut dirty = false;
    let entity_id = match &target {
        EffectTarget::CompLayer { layer_id, .. } => layer_id.clone(),
        EffectTarget::SequenceClip { clip_id, .. } => clip_id.clone(),
    };
    let mut node_graph: ColorNodeGraph = sess.project.color_nodes.get(&entity_id).cloned().unwrap_or_default();
    let mut ng_dirty = false;

    egui::ScrollArea::vertical().show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.heading("Resolve Color Grading & Node Tree");
            dirty |= ui.checkbox(&mut grade.enabled, "Enabled").changed();
            if ui.button("Reset Primary").clicked() {
                grade = ColorGrade::default();
                dirty = true;
            }
            ui.separator();
            ui.label("Working:");
            let mut pipeline = sess.project.color_pipeline.clone();
            let mut pipe_ch = false;
            egui::ComboBox::from_id_salt("clr_pipe_work")
                .width(105.0)
                .selected_text(format!("{:?}", pipeline.working_space))
                .show_ui(ui, |ui| {
                    for cs in [ColorSpace::LinearSrgb, ColorSpace::Srgb, ColorSpace::ACEScg, ColorSpace::Rec709, ColorSpace::Rec2020] {
                        if ui.selectable_value(&mut pipeline.working_space, cs, format!("{cs:?}")).clicked() {
                            pipe_ch = true;
                        }
                    }
                });
            if pipe_ch {
                let _ = sess.execute(Command::UpdateColorPipeline(pipeline));
            }
        });

        // Interactive Color Node Tree Strip (Serial / Parallel Mixer / Outside Node / LUT)
        studio_card(ui).show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(egui::RichText::new("Color Nodes:").strong().color(ACCENT_VIOLET));
                for (lbl, kind) in [
                    ("+ Serial", ColorNodeKind::Serial),
                    ("+ Parallel", ColorNodeKind::ParallelMixer),
                    ("+ Layer Mix", ColorNodeKind::LayerMixer),
                    ("+ Outside", ColorNodeKind::OutsideNode),
                    ("+ 3D LUT", ColorNodeKind::Lut3D),
                ] {
                    if ui.small_button(lbl).clicked() {
                        let nid = format!("cn_{}", node_graph.nodes.len() + 1);
                        let prev_id = node_graph.nodes.last().map(|n| n.id.clone());
                        let pos = [40.0 + node_graph.nodes.len() as f32 * 110.0, 20.0];
                        node_graph.nodes.push(ColorGradeNode {
                            id: nid.clone(),
                            label: format!("{} {}", lbl.trim_start_matches("+ "), node_graph.nodes.len() + 1),
                            kind,
                            enabled: true,
                            pos,
                            grade: ColorGrade::default(),
                            key_gain: 1.0,
                            key_invert: kind == ColorNodeKind::OutsideNode,
                        });
                        if let Some(pid) = prev_id {
                            node_graph.connections.push(ColorNodeConnection {
                                from_node: pid,
                                to_node: nid.clone(),
                                to_port: "src".into(),
                            });
                        }
                        state.selected_color_node_id = Some(nid);
                        ng_dirty = true;
                    }
                }
                if state.selected_color_node_id.is_some() && ui.small_button("Edit Clip Primary").clicked() {
                    state.selected_color_node_id = None;
                }
            });
            if !node_graph.nodes.is_empty() {
                ui.horizontal_wrapped(|ui| {
                    let mut remove_id: Option<String> = None;
                    for (idx, cn) in node_graph.nodes.iter_mut().enumerate() {
                        if idx > 0 {
                            ui.label("->");
                        }
                        let sel = state.selected_color_node_id.as_deref() == Some(cn.id.as_str());
                        if ui.selectable_label(sel, format!("[{}] {}{}", idx + 1, cn.label, if cn.enabled { "" } else { " (OFF)" })).clicked() {
                            state.selected_color_node_id = Some(cn.id.clone());
                        }
                        if sel {
                            ng_dirty |= ui.checkbox(&mut cn.enabled, "On").changed();
                            if ui.small_button("X").clicked() {
                                remove_id = Some(cn.id.clone());
                            }
                        }
                    }
                    if let Some(rid) = remove_id {
                        node_graph.nodes.retain(|n| n.id != rid);
                        node_graph.connections.retain(|c| c.from_node != rid && c.to_node != rid);
                        state.selected_color_node_id = None;
                        ng_dirty = true;
                    }
                });
            }
        });
        ui.separator();

        // Point active wheels/curves target either at the selected Color Node OR Clip Primary Grade
        let mut active_node_idx = state
            .selected_color_node_id
            .as_ref()
            .and_then(|sid| node_graph.nodes.iter().position(|n| n.id == *sid));
        let editing_node = active_node_idx.is_some();
        let edit_grade: &mut ColorGrade = match active_node_idx {
            Some(idx) => {
                ui.colored_label(ACCENT_AMBER, format!("Editing Node: {}", node_graph.nodes[idx].label));
                &mut node_graph.nodes[idx].grade
            }
            None => &mut grade,
        };
        let mut wheel_dirty = false;

        // 4 Primary Color Wheels (Lift, Gamma, Gain, Offset)
        ui.horizontal_wrapped(|ui| {
            wheel_dirty |= color_wheel_widget(ui, "Lift (Shadows)", &mut edit_grade.wheels.lift, false);
            wheel_dirty |= color_wheel_widget(ui, "Gamma (Midtones)", &mut edit_grade.wheels.gamma, false);
            wheel_dirty |= color_wheel_widget(ui, "Gain (Highlights)", &mut edit_grade.wheels.gain, true);
            wheel_dirty |= color_wheel_widget(ui, "Offset", &mut edit_grade.wheels.offset, false);
        });

        ui.separator();
        ui.horizontal_wrapped(|ui| {
            ui.vertical(|ui| {
                wheel_dirty |= ui.add(egui::Slider::new(&mut edit_grade.exposure_ev, -4.0..=4.0).text("Exposure EV")).changed();
                wheel_dirty |= ui.add(egui::Slider::new(&mut edit_grade.temperature, -1.0..=1.0).text("Temperature")).changed();
                wheel_dirty |= ui.add(egui::Slider::new(&mut edit_grade.tint, -1.0..=1.0).text("Tint")).changed();
            });
            ui.vertical(|ui| {
                wheel_dirty |= ui.add(egui::Slider::new(&mut edit_grade.contrast, 0.2..=2.5).text("Contrast")).changed();
                wheel_dirty |= ui.add(egui::Slider::new(&mut edit_grade.saturation, 0.0..=2.5).text("Saturation")).changed();
                wheel_dirty |= ui.add(egui::Slider::new(&mut edit_grade.hue_shift, -180.0..=180.0).text("Hue Shift")).changed();
            });
        });

        // Interactive Luma & RGB Curves (Click to Add, Drag to Move, Right-Click to Delete)
        ui.separator();
        ui.horizontal_wrapped(|ui| {
            ui.label(egui::RichText::new("Curves").strong());
            for (ch, lbl) in [
                (CurveChannel::Luma, "Y"),
                (CurveChannel::Red, "R"),
                (CurveChannel::Green, "G"),
                (CurveChannel::Blue, "B"),
                (CurveChannel::HueVsHue, "Hue v Hue"),
                (CurveChannel::HueVsSat, "Hue v Sat"),
                (CurveChannel::HueVsLum, "Hue v Lum"),
                (CurveChannel::LumVsSat, "Lum v Sat"),
                (CurveChannel::SatVsSat, "Sat v Sat"),
            ] {
                ui.selectable_value(&mut state.curve_chan, ch, lbl);
            }
            if ui.small_button("Reset Curve").clicked() {
                let id_c = vec![CurvePoint { x: 0.0, y: 0.0 }, CurvePoint { x: 1.0, y: 1.0 }];
                let mid_c = vec![CurvePoint { x: 0.0, y: 0.5 }, CurvePoint { x: 1.0, y: 0.5 }];
                match state.curve_chan {
                    CurveChannel::Luma => edit_grade.luma_curve = id_c,
                    CurveChannel::Red => edit_grade.red_curve = id_c,
                    CurveChannel::Green => edit_grade.green_curve = id_c,
                    CurveChannel::Blue => edit_grade.blue_curve = id_c,
                    CurveChannel::HueVsHue => edit_grade.hue_vs_hue_curve = mid_c,
                    CurveChannel::HueVsSat => edit_grade.hue_vs_sat_curve = mid_c,
                    CurveChannel::HueVsLum => edit_grade.hue_vs_lum_curve = mid_c,
                    CurveChannel::LumVsSat => edit_grade.lum_vs_sat_curve = mid_c,
                    CurveChannel::SatVsSat => edit_grade.sat_vs_sat_curve = mid_c,
                }
                wheel_dirty = true;
            }
        });

        let is_mid_curve = matches!(
            state.curve_chan,
            CurveChannel::HueVsHue
                | CurveChannel::HueVsSat
                | CurveChannel::HueVsLum
                | CurveChannel::LumVsSat
                | CurveChannel::SatVsSat
        );
        let is_hue_x = matches!(
            state.curve_chan,
            CurveChannel::HueVsHue | CurveChannel::HueVsSat | CurveChannel::HueVsLum
        );
        let active_curve = match state.curve_chan {
            CurveChannel::Luma => &mut edit_grade.luma_curve,
            CurveChannel::Red => &mut edit_grade.red_curve,
            CurveChannel::Green => &mut edit_grade.green_curve,
            CurveChannel::Blue => &mut edit_grade.blue_curve,
            CurveChannel::HueVsHue => &mut edit_grade.hue_vs_hue_curve,
            CurveChannel::HueVsSat => &mut edit_grade.hue_vs_sat_curve,
            CurveChannel::HueVsLum => &mut edit_grade.hue_vs_lum_curve,
            CurveChannel::LumVsSat => &mut edit_grade.lum_vs_sat_curve,
            CurveChannel::SatVsSat => &mut edit_grade.sat_vs_sat_curve,
        };
        let curve_col = match state.curve_chan {
            CurveChannel::Luma => Color32::WHITE,
            CurveChannel::Red => ACCENT_RED,
            CurveChannel::Green => ACCENT_GREEN,
            CurveChannel::Blue => ACCENT_CYAN,
            CurveChannel::HueVsHue => ACCENT_VIOLET,
            CurveChannel::HueVsSat => ACCENT_AMBER,
            CurveChannel::HueVsLum => Color32::from_rgb(220, 230, 255),
            CurveChannel::LumVsSat => Color32::from_rgb(130, 225, 195),
            CurveChannel::SatVsSat => Color32::from_rgb(255, 160, 210),
        };
        let (cr, cp) = ui.allocate_painter(Vec2::new(300.0, 130.0), Sense::click_and_drag());
        cp.rect_filled(cr.rect, CornerRadius::same(4), Color32::from_rgb(14, 17, 24));
        if is_mid_curve {
            let mid_y = cr.rect.center().y;
            cp.line_segment(
                [pos2(cr.rect.left(), mid_y), pos2(cr.rect.right(), mid_y)],
                Stroke::new(1.0, Color32::from_gray(70)),
            );
            if is_hue_x {
                // Draw subtle hue spectrum strip at bottom of curve box
                let segs = 24;
                let sw = cr.rect.width() / segs as f32;
                for s in 0..segs {
                    let h = s as f32 / segs as f32;
                    let rgb = prism_effects::color_fx::hsl_to_rgb([h, 0.85, 0.52]);
                    let col = Color32::from_rgb(
                        (rgb[0].clamp(0.0, 1.0) * 255.0) as u8,
                        (rgb[1].clamp(0.0, 1.0) * 255.0) as u8,
                        (rgb[2].clamp(0.0, 1.0) * 255.0) as u8,
                    );
                    let bar = Rect::from_min_size(
                        pos2(cr.rect.left() + s as f32 * sw, cr.rect.bottom() - 5.0),
                        Vec2::new(sw + 0.5, 5.0),
                    );
                    cp.rect_filled(bar, CornerRadius::ZERO, col);
                }
            }
        } else {
            cp.line_segment(
                [pos2(cr.rect.left(), cr.rect.bottom()), pos2(cr.rect.right(), cr.rect.top())],
                Stroke::new(1.0, Color32::from_gray(55)),
            );
        }
        let mut prev_p = None;
        for i in 0..=40 {
            let u = i as f32 / 40.0;
            let v = prism_render::evaluate_curve(active_curve, u).clamp(0.0, 1.0);
            let p = pos2(cr.rect.left() + u * cr.rect.width(), cr.rect.bottom() - v * cr.rect.height());
            if let Some(p0) = prev_p {
                cp.line_segment([p0, p], Stroke::new(2.0, curve_col));
            }
            prev_p = Some(p);
        }
        for (pi, pt) in active_curve.iter().enumerate() {
            let sp = pos2(cr.rect.left() + pt.x * cr.rect.width(), cr.rect.bottom() - pt.y * cr.rect.height());
            cp.circle_filled(sp, if state.dragging_curve_pt == Some(pi) { 6.0 } else { 4.5 }, ACCENT_AMBER);
        }
        if cr.drag_started() {
            if let Some(pos) = cr.interact_pointer_pos() {
                state.dragging_curve_pt = active_curve
                    .iter()
                    .enumerate()
                    .filter_map(|(i, pt)| {
                        let sp = pos2(cr.rect.left() + pt.x * cr.rect.width(), cr.rect.bottom() - pt.y * cr.rect.height());
                        let d = sp.distance(pos);
                        if d < 14.0 { Some((i, d)) } else { None }
                    })
                    .min_by(|a, b| a.1.total_cmp(&b.1))
                    .map(|(i, _)| i);
            }
        }
        if cr.dragged() {
            if let (Some(idx), Some(pos)) = (state.dragging_curve_pt, cr.interact_pointer_pos()) {
                if idx < active_curve.len() {
                    active_curve[idx].x = ((pos.x - cr.rect.left()) / cr.rect.width()).clamp(0.0, 1.0);
                    active_curve[idx].y = ((cr.rect.bottom() - pos.y) / cr.rect.height()).clamp(0.0, 1.0);
                    wheel_dirty = true;
                }
            }
        }
        if cr.drag_stopped() {
            state.dragging_curve_pt = None;
        }
        if cr.secondary_clicked() && active_curve.len() > 2 {
            if let Some(pos) = cr.interact_pointer_pos() {
                if let Some((idx, _)) = active_curve
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| i > 0 && i + 1 < active_curve.len())
                    .map(|(i, pt)| {
                        let sp = pos2(cr.rect.left() + pt.x * cr.rect.width(), cr.rect.bottom() - pt.y * cr.rect.height());
                        (i, sp.distance(pos))
                    })
                    .min_by(|a, b| a.1.total_cmp(&b.1))
                {
                    active_curve.remove(idx);
                    wheel_dirty = true;
                }
            }
        } else if cr.clicked() {
            if let Some(pos) = cr.interact_pointer_pos() {
                let x = ((pos.x - cr.rect.left()) / cr.rect.width()).clamp(0.05, 0.95);
                let y = ((cr.rect.bottom() - pos.y) / cr.rect.height()).clamp(0.0, 1.0);
                active_curve.push(CurvePoint { x, y });
                active_curve.sort_by(|a, b| a.x.total_cmp(&b.x));
                wheel_dirty = true;
            }
        }

        // Secondary HSL Qualifier, Power Window & .cube LUT
        ui.separator();
        ui.horizontal_wrapped(|ui| {
            wheel_dirty |= ui.checkbox(&mut edit_grade.qualifier_enabled, "HSL Qualifier").changed();
            wheel_dirty |= ui.checkbox(&mut edit_grade.power_window_enabled, "Power Window").changed();
            wheel_dirty |= ui.checkbox(&mut edit_grade.power_window_invert, "Invert Window").changed();
            if ui.button("Load .cube LUT...").clicked() {
                if let Some(p) = crate::dialogs::FileDialog::new().add_filter("3D LUT", &["cube"]).pick_file() {
                    edit_grade.lut_path = Some(p);
                    edit_grade.lut_intensity = 1.0;
                    wheel_dirty = true;
                }
            }
            if edit_grade.lut_path.is_some() {
                wheel_dirty |= ui.add(egui::Slider::new(&mut edit_grade.lut_intensity, 0.0..=1.0).text("LUT Mix")).changed();
            }
        });
        if edit_grade.qualifier_enabled {
            ui.horizontal(|ui| {
                wheel_dirty |= ui.add(egui::Slider::new(&mut edit_grade.qualifier_hue[0], 0.0..=360.0).text("Hue Min")).changed();
                wheel_dirty |= ui.add(egui::Slider::new(&mut edit_grade.qualifier_hue[1], 0.0..=360.0).text("Hue Max")).changed();
            });
        }
        if edit_grade.power_window_enabled {
            ui.horizontal(|ui| {
                wheel_dirty |= ui.add(egui::Slider::new(&mut edit_grade.power_window_center[0], 0.0..=1.0).text("Win X")).changed();
                wheel_dirty |= ui.add(egui::Slider::new(&mut edit_grade.power_window_center[1], 0.0..=1.0).text("Win Y")).changed();
                wheel_dirty |= ui.add(egui::Slider::new(&mut edit_grade.power_window_radius[0], 0.05..=1.0).text("Rad W")).changed();
            });
        }
        if wheel_dirty {
            if editing_node {
                ng_dirty = true;
            } else {
                dirty = true;
            }
        }
        let _ = &mut active_node_idx;

        // Grade Versions Snapshot switcher
        ui.separator();
        ui.horizontal(|ui| {
            ui.text_edit_singleline(&mut state.grade_version_name);
            if ui.button("+ Save Version").clicked() {
                let ver = SavedColorGradeVersion {
                    id: format!("ver_{}", grade.saved_versions.len() + 1),
                    label: state.grade_version_name.clone(),
                    exposure_ev: grade.exposure_ev,
                    contrast: grade.contrast,
                    saturation: grade.saturation,
                    temperature: grade.temperature,
                    tint: grade.tint,
                    wheels: grade.wheels.clone(),
                };
                grade.saved_versions.push(ver);
                dirty = true;
            }
            for ver in grade.saved_versions.clone() {
                if ui.small_button(&ver.label).clicked() {
                    grade.exposure_ev = ver.exposure_ev;
                    grade.contrast = ver.contrast;
                    grade.saturation = ver.saturation;
                    grade.temperature = ver.temperature;
                    grade.tint = ver.tint;
                    grade.wheels = ver.wheels;
                    dirty = true;
                }
            }
        });
    });

    if ng_dirty {
        let _ = sess.execute_coalesced(
            "color_nodes",
            Command::UpdateColorNodeGraph { target_id: entity_id, graph: node_graph },
        );
    }
    if dirty {
        let _ = sess.execute_coalesced("color_grade", Command::UpdateColorGrade { target, grade });
    }
}

pub fn draw_scopes_panel(ui: &mut Ui, sess: &EditorSession, state: &mut ColorAudioExportState) {
    ui.horizontal(|ui| {
        ui.heading("Scopes");
        for (k, lbl) in [
            (ScopeViewKind::Parade, "RGB Parade"),
            (ScopeViewKind::Waveform, "Waveform"),
            (ScopeViewKind::Histogram, "Histogram"),
            (ScopeViewKind::Vectorscope, "Vectorscope"),
        ] {
            ui.selectable_value(&mut state.scope_kind, k, lbl);
        }
    });

    let avail = ui.available_size();
    let (r, painter) = ui.allocate_painter(Vec2::new(avail.x.max(160.0), avail.y.max(130.0)), Sense::hover());
    painter.rect_filled(r.rect, CornerRadius::same(4), Color32::from_rgb(10, 12, 16));
    let sc = &sess.latest_scopes;

    match state.scope_kind {
        ScopeViewKind::Histogram => {
            let draw_hist = |bins: &[f32; 256], col: Color32| {
                let mut prev = None;
                for i in 0..256 {
                    let x = r.rect.left() + (i as f32 / 255.0) * r.rect.width();
                    let y = r.rect.bottom() - bins[i].clamp(0.0, 1.0) * (r.rect.height() - 10.0) - 4.0;
                    let p = pos2(x, y);
                    if let Some(p0) = prev {
                        painter.line_segment([p0, p], Stroke::new(1.5, col));
                    }
                    prev = Some(p);
                }
            };
            draw_hist(&sc.hist_r, ACCENT_RED);
            draw_hist(&sc.hist_g, ACCENT_GREEN);
            draw_hist(&sc.hist_b, ACCENT_CYAN);
        }
        ScopeViewKind::Waveform => {
            let cols = sc.wf_cols.max(1);
            let rows = sc.wf_rows.max(1);
            let cw = r.rect.width() / cols as f32;
            let ch = r.rect.height() / rows as f32;
            // Row 0 in luma_waveform is 1.0 white (top of scope -> r.rect.top())
            for ry in 0..rows {
                for cx in 0..cols {
                    let v = sc.luma_waveform.get(ry * cols + cx).copied().unwrap_or(0.0);
                    if v > 0.05 {
                        let a = (v.sqrt().clamp(0.1, 1.0) * 230.0) as u8;
                        let cell = Rect::from_min_size(
                            pos2(r.rect.left() + cx as f32 * cw, r.rect.top() + ry as f32 * ch),
                            Vec2::new(cw.max(1.5), ch.max(1.5)),
                        );
                        painter.rect_filled(cell, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(180, 235, 255, a));
                    }
                }
            }
        }
        ScopeViewKind::Parade => {
            let cols = sc.wf_cols.max(1);
            let rows = sc.wf_rows.max(1);
            let third_w = r.rect.width() / 3.0;
            let ch = r.rect.height() / rows as f32;
            let cw = third_w / cols as f32;
            for (ci, (buf, col_rgb)) in [
                (&sc.parade_r, [255u8, 70, 70]),
                (&sc.parade_g, [70, 240, 110]),
                (&sc.parade_b, [75, 165, 255]),
            ]
            .into_iter()
            .enumerate()
            {
                let x_off = r.rect.left() + ci as f32 * third_w;
                for ry in 0..rows {
                    for cx in 0..cols {
                        let v = buf.get(ry * cols + cx).copied().unwrap_or(0.0);
                        if v > 0.05 {
                            let a = (v.sqrt().clamp(0.1, 1.0) * 230.0) as u8;
                            let cell = Rect::from_min_size(
                                pos2(x_off + cx as f32 * cw, r.rect.top() + ry as f32 * ch),
                                Vec2::new(cw.max(1.2), ch.max(1.2)),
                            );
                            painter.rect_filled(
                                cell,
                                CornerRadius::ZERO,
                                Color32::from_rgba_unmultiplied(col_rgb[0], col_rgb[1], col_rgb[2], a),
                            );
                        }
                    }
                }
            }
        }
        ScopeViewKind::Vectorscope => {
            let sz = sc.vec_size.max(1);
            let rad = (r.rect.width().min(r.rect.height()) * 0.45).max(30.0);
            let c = r.rect.center();
            painter.circle_stroke(c, rad, Stroke::new(1.0, Color32::from_gray(75)));
            for y in 0..sz {
                for x in 0..sz {
                    let v = sc.vectorscope.get(y * sz + x).copied().unwrap_or(0.0);
                    if v > 0.04 {
                        let px = c.x + ((x as f32 / (sz - 1) as f32) - 0.5) * 2.0 * rad;
                        let py = c.y + ((y as f32 / (sz - 1) as f32) - 0.5) * 2.0 * rad;
                        let a = (v.sqrt().clamp(0.15, 1.0) * 240.0) as u8;
                        painter.circle_filled(pos2(px, py), 1.8, Color32::from_rgba_unmultiplied(90, 235, 255, a));
                    }
                }
            }
        }
    }
}

pub fn draw_audio_mixer(ui: &mut Ui, sess: &mut EditorSession) {
    let Some(seq_id) = sess.project.active_sequence_id.clone() else {
        ui.label("No active audio sequence.");
        return;
    };
    let Some(seq) = sess.project.find_sequence(&seq_id).cloned() else {
        return;
    };

    ui.horizontal_wrapped(|ui| {
        ui.heading("Fairlight Audio Console & DSP Rack");
        ui.separator();
        ui.label(
            egui::RichText::new(format!(
                "BS.1770 Integrated: {:.1} LUFS | Short: {:.1} LUFS | True Peak: {:.1}/{:.1} dBTP",
                sess.master_loudness.integrated_lufs,
                sess.master_loudness.short_term_lufs,
                sess.master_loudness.true_peak_l_dbtp,
                sess.master_loudness.true_peak_r_dbtp
            ))
            .monospace()
            .color(ACCENT_GREEN),
        );
        if ui.small_button("+ Add Reverb Bus").clicked() {
            let bus = AudioBus {
                id: format!("bus_rvb_{}", seq.buses.len() + 1),
                name: format!("Reverb Bus {}", seq.buses.len()),
                volume_db: -3.0,
                pan: 0.0,
                muted: false,
                solo: false,
                audio_fx: vec![AudioDspEffect::Reverb {
                    room_size: 0.72,
                    damping: 0.35,
                    mix: 1.0,
                }],
            };
            let _ = sess.execute(Command::SetAudioBus { sequence_id: seq_id.clone(), bus });
        }
    });
    ui.separator();

    egui::ScrollArea::horizontal().show(ui, |ui| {
        ui.horizontal(|ui| {
            // Track Channel Strips
            for trk in &seq.tracks {
                studio_card(ui).show(ui, |ui| {
                    ui.set_min_width(185.0);
                    ui.label(egui::RichText::new(&trk.name).strong().color(ACCENT_CYAN));
                    let mut vol = trk.volume_db;
                    let mut pan = trk.pan;
                    let mut muted = trk.muted;
                    let mut solo = trk.solo;
                    let mut ch = false;
                    ch |= ui.add(egui::Slider::new(&mut vol, -60.0..=12.0).text("dB")).changed();
                    ch |= ui.add(egui::Slider::new(&mut pan, -1.0..=1.0).text("Pan")).changed();
                    ui.horizontal(|ui| {
                        ch |= ui.checkbox(&mut muted, "Mute").changed();
                        ch |= ui.checkbox(&mut solo, "Solo").changed();
                    });
                    if ch {
                        let _ = sess.execute_coalesced(
                            &format!("aud_trk_{}", trk.id),
                            Command::SetTrackAudio {
                                sequence_id: seq_id.clone(),
                                track_id: trk.id.clone(),
                                volume_db: vol,
                                pan,
                                muted,
                                solo,
                            },
                        );
                    }

                    // Aux Bus Send
                    let mut text = sess.project.track_ext.get(&trk.id).cloned().unwrap_or_default();
                    if !seq.buses.is_empty() {
                        if let Some(first_aux) = seq.buses.iter().find(|b| b.id != "bus_master") {
                            let bid = first_aux.id.clone();
                            let mut send_lvl = text.sends.get(&bid).copied().unwrap_or(0.0);
                            if ui.add(egui::Slider::new(&mut send_lvl, 0.0..=1.0).text(format!("Send {}", first_aux.name))).changed() {
                                text.sends.insert(bid, send_lvl);
                                let _ = sess.execute_coalesced(
                                    &format!("aud_send_{}", trk.id),
                                    Command::SetTrackExt { track_id: trk.id.clone(), ext: text },
                                );
                            }
                        }
                    }

                    // Live L/R Level Meter
                    let meter = sess.track_meters.get(&trk.id).copied().unwrap_or_default();
                    let norm_l = ((meter.peak_l_db + 60.0) / 60.0).clamp(0.0, 1.0);
                    let norm_r = ((meter.peak_r_db + 60.0) / 60.0).clamp(0.0, 1.0);
                    let (mr, mp) = ui.allocate_painter(Vec2::new(150.0, 16.0), Sense::hover());
                    mp.rect_filled(mr.rect, CornerRadius::same(2), Color32::from_rgb(14, 18, 24));
                    mp.rect_filled(
                        Rect::from_min_size(mr.rect.min, Vec2::new(mr.rect.width() * norm_l, 7.0)),
                        CornerRadius::ZERO,
                        ACCENT_GREEN,
                    );
                    mp.rect_filled(
                        Rect::from_min_size(pos2(mr.rect.left(), mr.rect.top() + 9.0), Vec2::new(mr.rect.width() * norm_r, 7.0)),
                        CornerRadius::ZERO,
                        ACCENT_CYAN,
                    );

                    // Add Audio DSP Inserts via Undoable Command (all 20 Fairlight DSP effects)
                    let mut fx_list = trk.audio_fx.clone();
                    let mut fx_ch = false;
                    let mut fx_slider_ch = false;
                    ui.horizontal_wrapped(|ui| {
                        for (lbl, dsp) in [
                            ("+ 4-EQ", AudioDspEffect::ParametricEq4 { bands: [[100.0, 2.0, 0.9], [400.0, -1.5, 1.2], [2500.0, 2.5, 1.0], [9000.0, 3.0, 0.8]] }),
                            ("+ 3-EQ", AudioDspEffect::Eq3Band { low_db: 2.0, mid_db: 0.0, high_db: 1.5 }),
                            ("+ Bass/Treb", AudioDspEffect::BassTreble { bass_db: 3.0, treble_db: 2.0 }),
                            ("+ Hi/Lo", AudioDspEffect::HighLowPass { high_pass_hz: 80.0, low_pass_hz: 14000.0 }),
                            ("+ Comp", AudioDspEffect::Compressor { threshold_db: -18.0, ratio: 4.0, attack_ms: 8.0, release_ms: 90.0, makeup_db: 3.0 }),
                            ("+ Gate", AudioDspEffect::NoiseGate { threshold_db: -42.0, ratio: 8.0, attack_ms: 3.0, release_ms: 80.0 }),
                            ("+ Lim", AudioDspEffect::Limiter { ceiling_db: -1.0 }),
                            ("+ Verb", AudioDspEffect::Reverb { room_size: 0.55, damping: 0.4, mix: 0.28 }),
                            ("+ Delay", AudioDspEffect::Delay { delay_ms: 260.0, feedback: 0.35, mix: 0.25 }),
                            ("+ Chorus", AudioDspEffect::ChorusFlange { rate_hz: 1.2, depth_ms: 4.5, mix: 0.35 }),
                            ("+ Dist", AudioDspEffect::Distortion { drive_db: 12.0, tone_hz: 4500.0, mix: 0.4 }),
                            ("+ Mod", AudioDspEffect::Modulator { mode: 0, waveform: 0, rate_hz: 4.0, depth: 0.5 }),
                            ("+ Width", AudioDspEffect::StereoWidth { width: 1.35 }),
                            ("+ StMix", AudioDspEffect::StereoMixer { left_to_left: 1.0, right_to_left: 0.0, left_to_right: 0.0, right_to_right: 1.0 }),
                            ("+ Tone", AudioDspEffect::Tone { waveform: 0, freq_hz: 1000.0, level_db: -18.0, blend_original: true }),
                            ("+ Rev", AudioDspEffect::Backwards),
                            ("+ -14 LUFS", AudioDspEffect::LoudNorm { target_lufs: -14.0, true_peak_db: -1.0 }),
                            ("+ Duck", AudioDspEffect::AutoDuck { duck_db: -12.0, threshold_db: -24.0, attack_ms: 15.0, release_ms: 250.0 }),
                        ] {
                            if ui.small_button(lbl).clicked() {
                                fx_list.push(dsp);
                                fx_ch = true;
                            }
                        }
                    });
                    let mut rm_idx: Option<usize> = None;
                    for (fi, fx) in fx_list.iter_mut().enumerate() {
                        let tag = match fx {
                            AudioDspEffect::Eq3Band { .. } => "EQ 3-Band",
                            AudioDspEffect::ParametricEq4 { .. } => "Parametric 4-EQ",
                            AudioDspEffect::HighPass { .. } => "HighPass",
                            AudioDspEffect::LowPass { .. } => "LowPass",
                            AudioDspEffect::HighLowPass { .. } => "High/Low Pass",
                            AudioDspEffect::BassTreble { .. } => "Bass & Treble",
                            AudioDspEffect::Compressor { .. } => "Compressor",
                            AudioDspEffect::Limiter { .. } => "Lookahead Limiter",
                            AudioDspEffect::Delay { .. } => "Stereo Delay",
                            AudioDspEffect::Reverb { .. } => "Freeverb",
                            AudioDspEffect::NoiseGate { .. } => "Noise Gate",
                            AudioDspEffect::StereoWidth { .. } => "Stereo Width",
                            AudioDspEffect::StereoMixer { .. } => "Stereo Mixer",
                            AudioDspEffect::ChorusFlange { .. } => "Chorus/Flange",
                            AudioDspEffect::Distortion { .. } => "Distortion",
                            AudioDspEffect::Modulator { .. } => "Modulator",
                            AudioDspEffect::Tone { .. } => "Tone Generator",
                            AudioDspEffect::Backwards => "Backwards (Reverse)",
                            AudioDspEffect::LoudNorm { .. } => "Auto LoudNorm",
                            AudioDspEffect::AutoDuck { .. } => "Auto Duck",
                        };
                        ui.horizontal(|ui| {
                            ui.push_id((&trk.id, fi), |ui| {
                                egui::CollapsingHeader::new(egui::RichText::new(tag).small().strong())
                                    .default_open(false)
                                    .show(ui, |ui| {
                                        match fx {
                                            AudioDspEffect::Eq3Band { low_db, mid_db, high_db } => {
                                                fx_slider_ch |= ui.add(egui::Slider::new(low_db, -18.0..=18.0).text("Low dB")).changed();
                                                fx_slider_ch |= ui.add(egui::Slider::new(mid_db, -18.0..=18.0).text("Mid dB")).changed();
                                                fx_slider_ch |= ui.add(egui::Slider::new(high_db, -18.0..=18.0).text("High dB")).changed();
                                            }
                                            AudioDspEffect::ParametricEq4 { bands } => {
                                                for (bi, band) in bands.iter_mut().enumerate() {
                                                    ui.label(egui::RichText::new(format!("Band {}", bi + 1)).small());
                                                    fx_slider_ch |= ui.add(egui::Slider::new(&mut band[0], 30.0..=18000.0).logarithmic(true).text("Hz")).changed();
                                                    fx_slider_ch |= ui.add(egui::Slider::new(&mut band[1], -18.0..=18.0).text("dB")).changed();
                                                    fx_slider_ch |= ui.add(egui::Slider::new(&mut band[2], 0.3..=6.0).text("Q")).changed();
                                                }
                                            }
                                            AudioDspEffect::HighPass { cutoff_hz } => {
                                                fx_slider_ch |= ui.add(egui::Slider::new(cutoff_hz, 20.0..=4000.0).logarithmic(true).text("Hz")).changed();
                                            }
                                            AudioDspEffect::LowPass { cutoff_hz } => {
                                                fx_slider_ch |= ui.add(egui::Slider::new(cutoff_hz, 400.0..=20000.0).logarithmic(true).text("Hz")).changed();
                                            }
                                            AudioDspEffect::HighLowPass { high_pass_hz, low_pass_hz } => {
                                                fx_slider_ch |= ui.add(egui::Slider::new(high_pass_hz, 20.0..=4000.0).logarithmic(true).text("HP Hz")).changed();
                                                fx_slider_ch |= ui.add(egui::Slider::new(low_pass_hz, 500.0..=20000.0).logarithmic(true).text("LP Hz")).changed();
                                            }
                                            AudioDspEffect::BassTreble { bass_db, treble_db } => {
                                                fx_slider_ch |= ui.add(egui::Slider::new(bass_db, -18.0..=18.0).text("Bass dB")).changed();
                                                fx_slider_ch |= ui.add(egui::Slider::new(treble_db, -18.0..=18.0).text("Treble dB")).changed();
                                            }
                                            AudioDspEffect::Compressor { threshold_db, ratio, attack_ms, release_ms, makeup_db } => {
                                                fx_slider_ch |= ui.add(egui::Slider::new(threshold_db, -48.0..=0.0).text("Thresh")).changed();
                                                fx_slider_ch |= ui.add(egui::Slider::new(ratio, 1.0..=20.0).text("Ratio")).changed();
                                                fx_slider_ch |= ui.add(egui::Slider::new(attack_ms, 0.5..=100.0).text("Atk ms")).changed();
                                                fx_slider_ch |= ui.add(egui::Slider::new(release_ms, 10.0..=800.0).text("Rel ms")).changed();
                                                fx_slider_ch |= ui.add(egui::Slider::new(makeup_db, -6.0..=24.0).text("Gain dB")).changed();
                                            }
                                            AudioDspEffect::Limiter { ceiling_db } => {
                                                fx_slider_ch |= ui.add(egui::Slider::new(ceiling_db, -12.0..=0.0).text("Ceil dB")).changed();
                                            }
                                            AudioDspEffect::NoiseGate { threshold_db, ratio, attack_ms, release_ms } => {
                                                fx_slider_ch |= ui.add(egui::Slider::new(threshold_db, -70.0..=-6.0).text("Thresh")).changed();
                                                fx_slider_ch |= ui.add(egui::Slider::new(ratio, 1.5..=20.0).text("Ratio")).changed();
                                                fx_slider_ch |= ui.add(egui::Slider::new(attack_ms, 0.5..=50.0).text("Atk ms")).changed();
                                                fx_slider_ch |= ui.add(egui::Slider::new(release_ms, 10.0..=500.0).text("Rel ms")).changed();
                                            }
                                            AudioDspEffect::Delay { delay_ms, feedback, mix } => {
                                                fx_slider_ch |= ui.add(egui::Slider::new(delay_ms, 10.0..=1500.0).text("ms")).changed();
                                                fx_slider_ch |= ui.add(egui::Slider::new(feedback, 0.0..=0.92).text("Fdbk")).changed();
                                                fx_slider_ch |= ui.add(egui::Slider::new(mix, 0.0..=1.0).text("Mix")).changed();
                                            }
                                            AudioDspEffect::Reverb { room_size, damping, mix } => {
                                                fx_slider_ch |= ui.add(egui::Slider::new(room_size, 0.05..=0.98).text("Room")).changed();
                                                fx_slider_ch |= ui.add(egui::Slider::new(damping, 0.0..=1.0).text("Damp")).changed();
                                                fx_slider_ch |= ui.add(egui::Slider::new(mix, 0.0..=1.0).text("Mix")).changed();
                                            }
                                            AudioDspEffect::StereoWidth { width } => {
                                                fx_slider_ch |= ui.add(egui::Slider::new(width, 0.0..=2.5).text("Width")).changed();
                                            }
                                            AudioDspEffect::StereoMixer { left_to_left, right_to_left, left_to_right, right_to_right } => {
                                                fx_slider_ch |= ui.add(egui::Slider::new(left_to_left, -1.0..=1.5).text("L->L")).changed();
                                                fx_slider_ch |= ui.add(egui::Slider::new(right_to_left, -1.0..=1.5).text("R->L")).changed();
                                                fx_slider_ch |= ui.add(egui::Slider::new(left_to_right, -1.0..=1.5).text("L->R")).changed();
                                                fx_slider_ch |= ui.add(egui::Slider::new(right_to_right, -1.0..=1.5).text("R->R")).changed();
                                            }
                                            AudioDspEffect::ChorusFlange { rate_hz, depth_ms, mix } => {
                                                fx_slider_ch |= ui.add(egui::Slider::new(rate_hz, 0.1..=10.0).text("Rate Hz")).changed();
                                                fx_slider_ch |= ui.add(egui::Slider::new(depth_ms, 0.5..=15.0).text("Depth")).changed();
                                                fx_slider_ch |= ui.add(egui::Slider::new(mix, 0.0..=1.0).text("Mix")).changed();
                                            }
                                            AudioDspEffect::Distortion { drive_db, tone_hz, mix } => {
                                                fx_slider_ch |= ui.add(egui::Slider::new(drive_db, 0.0..=36.0).text("Drive")).changed();
                                                fx_slider_ch |= ui.add(egui::Slider::new(tone_hz, 500.0..=14000.0).logarithmic(true).text("Tone Hz")).changed();
                                                fx_slider_ch |= ui.add(egui::Slider::new(mix, 0.0..=1.0).text("Mix")).changed();
                                            }
                                            AudioDspEffect::Modulator { mode, waveform, rate_hz, depth } => {
                                                ui.horizontal(|ui| {
                                                    fx_slider_ch |= ui.selectable_value(mode, 0, "AM").changed();
                                                    fx_slider_ch |= ui.selectable_value(mode, 1, "Ring").changed();
                                                    fx_slider_ch |= ui.selectable_value(waveform, 0, "Sine").changed();
                                                    fx_slider_ch |= ui.selectable_value(waveform, 1, "Tri").changed();
                                                });
                                                fx_slider_ch |= ui.add(egui::Slider::new(rate_hz, 0.2..=40.0).text("Rate Hz")).changed();
                                                fx_slider_ch |= ui.add(egui::Slider::new(depth, 0.0..=1.0).text("Depth")).changed();
                                            }
                                            AudioDspEffect::Tone { waveform, freq_hz, level_db, blend_original } => {
                                                ui.horizontal(|ui| {
                                                    fx_slider_ch |= ui.selectable_value(waveform, 0, "Sine").changed();
                                                    fx_slider_ch |= ui.selectable_value(waveform, 1, "Sq").changed();
                                                    fx_slider_ch |= ui.selectable_value(waveform, 4, "Noise").changed();
                                                });
                                                fx_slider_ch |= ui.add(egui::Slider::new(freq_hz, 40.0..=8000.0).logarithmic(true).text("Hz")).changed();
                                                fx_slider_ch |= ui.add(egui::Slider::new(level_db, -48.0..=0.0).text("dB")).changed();
                                                fx_slider_ch |= ui.checkbox(blend_original, "Blend Original").changed();
                                            }
                                            AudioDspEffect::Backwards => {
                                                ui.label(egui::RichText::new("Reverses clip/block audio playback").small().weak());
                                            }
                                            AudioDspEffect::LoudNorm { target_lufs, true_peak_db } => {
                                                fx_slider_ch |= ui.add(egui::Slider::new(target_lufs, -24.0..=-8.0).text("LUFS")).changed();
                                                fx_slider_ch |= ui.add(egui::Slider::new(true_peak_db, -6.0..=-0.1).text("dBTP")).changed();
                                            }
                                            AudioDspEffect::AutoDuck { duck_db, threshold_db, attack_ms, release_ms } => {
                                                fx_slider_ch |= ui.add(egui::Slider::new(duck_db, -30.0..=0.0).text("Duck dB")).changed();
                                                fx_slider_ch |= ui.add(egui::Slider::new(threshold_db, -50.0..=-6.0).text("Thresh")).changed();
                                                fx_slider_ch |= ui.add(egui::Slider::new(attack_ms, 2.0..=100.0).text("Atk ms")).changed();
                                                fx_slider_ch |= ui.add(egui::Slider::new(release_ms, 30.0..=1000.0).text("Rel ms")).changed();
                                            }
                                        }
                                    });
                            });
                            if ui.small_button("x").clicked() {
                                rm_idx = Some(fi);
                            }
                        });
                    }
                    if let Some(i) = rm_idx {
                        fx_list.remove(i);
                        fx_ch = true;
                    }
                    if fx_ch {
                        let _ = sess.execute(Command::UpdateTrackAudioFx {
                            sequence_id: seq_id.clone(),
                            track_id: trk.id.clone(),
                            fx: fx_list,
                        });
                    } else if fx_slider_ch {
                        let _ = sess.execute_coalesced(
                            &format!("aud_fx_{}", trk.id),
                            Command::UpdateTrackAudioFx {
                                sequence_id: seq_id.clone(),
                                track_id: trk.id.clone(),
                                fx: fx_list,
                            },
                        );
                    }
                });
            }

            // Bus & Master Console Faders
            for bus in &seq.buses {
                studio_card(ui).show(ui, |ui| {
                    ui.set_min_width(170.0);
                    ui.label(egui::RichText::new(format!("BUS: {}", bus.name)).strong().color(ACCENT_AMBER));
                    let mut b = bus.clone();
                    let mut ch = false;
                    ch |= ui.add(egui::Slider::new(&mut b.volume_db, -60.0..=12.0).text("dB")).changed();
                    ch |= ui.add(egui::Slider::new(&mut b.pan, -1.0..=1.0).text("Pan")).changed();
                    ui.horizontal(|ui| {
                        ch |= ui.checkbox(&mut b.muted, "Mute").changed();
                        ch |= ui.checkbox(&mut b.solo, "Solo").changed();
                    });
                    if ch {
                        let _ = sess.execute_coalesced(
                            &format!("aud_bus_{}", b.id),
                            Command::SetAudioBus { sequence_id: seq_id.clone(), bus: b },
                        );
                    }
                    let meter = if bus.id == "bus_master" {
                        sess.master_meter
                    } else {
                        sess.bus_meters.get(&bus.id).copied().unwrap_or_default()
                    };
                    let nl = ((meter.peak_l_db + 60.0) / 60.0).clamp(0.0, 1.0);
                    let nr = ((meter.peak_r_db + 60.0) / 60.0).clamp(0.0, 1.0);
                    let (mr, mp) = ui.allocate_painter(Vec2::new(140.0, 16.0), Sense::hover());
                    mp.rect_filled(mr.rect, CornerRadius::same(2), Color32::from_rgb(14, 18, 24));
                    mp.rect_filled(Rect::from_min_size(mr.rect.min, Vec2::new(mr.rect.width() * nl, 7.0)), CornerRadius::ZERO, ACCENT_AMBER);
                    mp.rect_filled(Rect::from_min_size(pos2(mr.rect.left(), mr.rect.top() + 9.0), Vec2::new(mr.rect.width() * nr, 7.0)), CornerRadius::ZERO, ACCENT_RED);
                });
            }
        });
    });
}

pub fn draw_3d_scene_controls(ui: &mut Ui, sess: &mut EditorSession) {
    egui::ScrollArea::vertical().show(ui, |ui| {
    ui.heading("3D Studio Camera, PBR & Lighting");
    ui.separator();
    ui.label("Switch 3D Orthographic / Perspective Views:");
    ui.horizontal_wrapped(|ui| {
        for preset in [
            CameraViewPreset::ActiveCamera,
            CameraViewPreset::Perspective,
            CameraViewPreset::Front,
            CameraViewPreset::Top,
            CameraViewPreset::Left,
        ] {
            if ui.selectable_value(&mut sess.camera_view, preset, format!("{preset:?}")).clicked() {
                sess.request_preview_refresh();
            }
        }
    });
    if ui.checkbox(&mut sess.wireframe_3d, "Render Wireframe Meshes").changed() {
        sess.request_preview_refresh();
    }
    ui.separator();
    if let Some(cid) = sess.project.active_comp_id.clone() {
        let cx = sess.project.width as f32 * 0.5;
        let cy = sess.project.height as f32 * 0.5;
        let nid = sess.project.next_id;
        ui.horizontal_wrapped(|ui| {
            if ui.button("+ 3D Extruded Text").clicked() {
                let lyr = Layer {
                    id: format!("lyr_3dt_{nid}"),
                    name: "3D Text".into(),
                    enabled: true,
                    solo: false,
                    locked: false,
                    is_3d: true,
                    parent_id: None,
                    blend_mode: prism_color::BlendMode::Normal,
                    track_matte: TrackMatteMode::None,
                    in_tick: Tick::ZERO,
                    out_tick: Tick::from_seconds(10.0),
                    start_offset: Tick::ZERO,
                    motion_blur: false,
                    kind: LayerKind::Mesh3D {
                        primitive: Primitive3D::ExtrudedText { text: "PRISM 3D".into(), depth: 24.0 },
                        base_color: [0.96, 0.78, 0.22, 1.0],
                        metallic: 0.72,
                        roughness: 0.25,
                        wireframe: false,
                    },
                    transform: prism_project::AnimatedTransform::centered_at(cx, cy),
                    masks: Vec::new(),
                    effects: Vec::new(),
                    grade: ColorGrade::default(),
                    trackers: Vec::new(),
                    styles: LayerStyles::default(),
                    puppet_pins: Vec::new(),
                };
                let _ = sess.execute(Command::AddLayer { comp_id: cid.clone(), layer: lyr });
            }
            if ui.button("+ Import .OBJ Model...").clicked() {
                if let Some(obj_path) = crate::dialogs::FileDialog::new().add_filter("Wavefront OBJ", &["obj"]).pick_file() {
                    let lyr = Layer {
                        id: format!("lyr_obj_{nid}"),
                        name: obj_path.file_name().and_then(|n| n.to_str()).unwrap_or("OBJ Model").into(),
                        enabled: true,
                        solo: false,
                        locked: false,
                        is_3d: true,
                        parent_id: None,
                        blend_mode: prism_color::BlendMode::Normal,
                        track_matte: TrackMatteMode::None,
                        in_tick: Tick::ZERO,
                        out_tick: Tick::from_seconds(10.0),
                        start_offset: Tick::ZERO,
                        motion_blur: false,
                        kind: LayerKind::Mesh3D {
                            primitive: Primitive3D::ObjMesh { obj_path },
                            base_color: [0.85, 0.88, 0.94, 1.0],
                            metallic: 0.4,
                            roughness: 0.35,
                            wireframe: false,
                        },
                        transform: prism_project::AnimatedTransform::centered_at(cx, cy),
                        masks: Vec::new(),
                        effects: Vec::new(),
                        grade: ColorGrade::default(),
                        trackers: Vec::new(),
                        styles: LayerStyles::default(),
                        puppet_pins: Vec::new(),
                    };
                    let _ = sess.execute(Command::AddLayer { comp_id: cid.clone(), layer: lyr });
                }
            }
            if ui.button("+ Shadow Spot Light").clicked() {
                let lyr = Layer {
                    id: format!("lyr_spot_{nid}"),
                    name: "Key Spot Light".into(),
                    enabled: true,
                    solo: false,
                    locked: false,
                    is_3d: true,
                    parent_id: None,
                    blend_mode: prism_color::BlendMode::Normal,
                    track_matte: TrackMatteMode::None,
                    in_tick: Tick::ZERO,
                    out_tick: Tick::from_seconds(10.0),
                    start_offset: Tick::ZERO,
                    motion_blur: false,
                    kind: LayerKind::Light3D {
                        kind: LightKind::Spot,
                        color: [1.0, 0.95, 0.88],
                        intensity: 1.8,
                        cone_angle_deg: 55.0,
                        casts_shadows: true,
                    },
                    transform: prism_project::AnimatedTransform::centered_at(cx + 220.0, cy - 180.0),
                    masks: Vec::new(),
                    effects: Vec::new(),
                    grade: ColorGrade::default(),
                    trackers: Vec::new(),
                    styles: LayerStyles::default(),
                    puppet_pins: Vec::new(),
                };
                let _ = sess.execute(Command::AddLayer { comp_id: cid.clone(), layer: lyr });
            }
        });
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            if ui.button(egui::RichText::new("+ 3D Camera (35mm)").strong().color(ACCENT_CYAN)).clicked() {
                let mut tf = prism_project::AnimatedTransform::centered_at(cx, cy);
                tf.position = prism_math::PropertyTrack::constant(prism_math::Vec3::new(cx as f64, cy as f64, -900.0));
                let lyr = Layer {
                    id: format!("lyr_cam_{nid}"),
                    name: "3D Camera (35mm)".into(),
                    enabled: true, solo: false, locked: false, is_3d: true,
                    parent_id: None, blend_mode: prism_color::BlendMode::Normal,
                    track_matte: TrackMatteMode::None, in_tick: Tick::ZERO, out_tick: Tick::from_seconds(10.0),
                    start_offset: Tick::ZERO, motion_blur: false,
                    kind: LayerKind::Camera3D {
                        fov_deg: 45.0,
                        focal_length_mm: 35.0,
                        depth_of_field: false,
                        aperture: 2.8,
                        focus_distance: 900.0,
                    },
                    transform: tf,
                    masks: Vec::new(), effects: Vec::new(), grade: ColorGrade::default(),
                    trackers: Vec::new(), styles: LayerStyles::default(), puppet_pins: Vec::new(),
                };
                let lid = lyr.id.clone();
                let _ = sess.execute(Command::AddLayer { comp_id: cid.clone(), layer: lyr });
                sess.selected_layer_id = Some(lid);
            }
            if ui.button("+ 3D Null Object").clicked() {
                let lyr = Layer {
                    id: format!("lyr_null_{nid}"),
                    name: "3D Null Object".into(),
                    enabled: true, solo: false, locked: false, is_3d: true,
                    parent_id: None, blend_mode: prism_color::BlendMode::Normal,
                    track_matte: TrackMatteMode::None, in_tick: Tick::ZERO, out_tick: Tick::from_seconds(10.0),
                    start_offset: Tick::ZERO, motion_blur: false,
                    kind: LayerKind::Null,
                    transform: prism_project::AnimatedTransform::centered_at(cx, cy),
                    masks: Vec::new(), effects: Vec::new(), grade: ColorGrade::default(),
                    trackers: Vec::new(), styles: LayerStyles::default(), puppet_pins: Vec::new(),
                };
                let lid = lyr.id.clone();
                let _ = sess.execute(Command::AddLayer { comp_id: cid.clone(), layer: lyr });
                sess.selected_layer_id = Some(lid);
            }
            if ui.button("+ 3D Cube").clicked() {
                let lyr = Layer {
                    id: format!("lyr_cube_{nid}"),
                    name: "3D Cube".into(),
                    enabled: true, solo: false, locked: false, is_3d: true,
                    parent_id: None, blend_mode: prism_color::BlendMode::Normal,
                    track_matte: TrackMatteMode::None, in_tick: Tick::ZERO, out_tick: Tick::from_seconds(10.0),
                    start_offset: Tick::ZERO, motion_blur: false,
                    kind: LayerKind::Mesh3D {
                        primitive: Primitive3D::Cube,
                        base_color: [0.22, 0.72, 1.0, 1.0],
                        metallic: 0.5, roughness: 0.25, wireframe: false,
                    },
                    transform: prism_project::AnimatedTransform::centered_at(cx, cy),
                    masks: Vec::new(), effects: Vec::new(), grade: ColorGrade::default(),
                    trackers: Vec::new(), styles: LayerStyles::default(), puppet_pins: Vec::new(),
                };
                let lid = lyr.id.clone();
                let _ = sess.execute(Command::AddLayer { comp_id: cid.clone(), layer: lyr });
                sess.selected_layer_id = Some(lid);
            }
            if ui.button("+ 3D Sphere").clicked() {
                let lyr = Layer {
                    id: format!("lyr_sph_{nid}"),
                    name: "3D Sphere".into(),
                    enabled: true, solo: false, locked: false, is_3d: true,
                    parent_id: None, blend_mode: prism_color::BlendMode::Normal,
                    track_matte: TrackMatteMode::None, in_tick: Tick::ZERO, out_tick: Tick::from_seconds(10.0),
                    start_offset: Tick::ZERO, motion_blur: false,
                    kind: LayerKind::Mesh3D {
                        primitive: Primitive3D::Sphere,
                        base_color: [0.95, 0.35, 0.45, 1.0],
                        metallic: 0.4, roughness: 0.2, wireframe: false,
                    },
                    transform: prism_project::AnimatedTransform::centered_at(cx, cy),
                    masks: Vec::new(), effects: Vec::new(), grade: ColorGrade::default(),
                    trackers: Vec::new(), styles: LayerStyles::default(), puppet_pins: Vec::new(),
                };
                let lid = lyr.id.clone();
                let _ = sess.execute(Command::AddLayer { comp_id: cid.clone(), layer: lyr });
                sess.selected_layer_id = Some(lid);
            }
        });

        // Live 3D Camera Inspector (always visible in 3D tab!)
        ui.separator();
        ui.label(egui::RichText::new("3D Camera Controls").strong().color(ACCENT_CYAN));
        let cam_layer = sess.project.find_comp(&cid).and_then(|comp| {
            comp.layers.iter().find(|l| matches!(l.kind, LayerKind::Camera3D { .. })).cloned()
        });
        if let Some(cam) = cam_layer {
            let mut kind = cam.kind.clone();
            let mut spec_ch = false;
            if let LayerKind::Camera3D { fov_deg, focal_length_mm, depth_of_field, aperture, focus_distance } = &mut kind {
                spec_ch |= ui.add(egui::Slider::new(fov_deg, 15.0..=110.0).text("FOV (°)")).changed();
                spec_ch |= ui.add(egui::Slider::new(focal_length_mm, 14.0..=200.0).text("Lens (mm)")).changed();
                spec_ch |= ui.checkbox(depth_of_field, "Depth of Field (Bokeh)").changed();
                if *depth_of_field {
                    spec_ch |= ui.add(egui::Slider::new(aperture, 1.2..=22.0).text("Aperture (f)")).changed();
                    spec_ch |= ui.add(egui::Slider::new(focus_distance, 50.0..=3000.0).text("Focus Dist")).changed();
                }
            }
            if spec_ch {
                let _ = sess.execute_coalesced("cam3d_spec", Command::UpdateLayerSpec {
                    comp_id: cid.clone(),
                    layer_id: cam.id.clone(),
                    kind,
                });
            }
            let tf = cam.transform.evaluate(sess.project.playhead);
            let mut px = tf.position.x;
            let mut py = tf.position.y;
            let mut pz = tf.position.z;
            let mut rx = tf.rotation_x_deg;
            let mut ry = tf.rotation_y_deg;
            let mut rz = tf.rotation_z_deg;
            let mut tf_ch = false;
            tf_ch |= ui.add(egui::Slider::new(&mut px, -1500.0..=3000.0).text("Cam X")).changed();
            tf_ch |= ui.add(egui::Slider::new(&mut py, -1500.0..=3000.0).text("Cam Y")).changed();
            tf_ch |= ui.add(egui::Slider::new(&mut pz, -3000.0..=1000.0).text("Cam Z (Dolly)")).changed();
            tf_ch |= ui.add(egui::Slider::new(&mut rx, -180.0..=180.0).text("Pitch X")).changed();
            tf_ch |= ui.add(egui::Slider::new(&mut ry, -180.0..=180.0).text("Yaw Y")).changed();
            tf_ch |= ui.add(egui::Slider::new(&mut rz, -180.0..=180.0).text("Roll Z")).changed();
            if tf_ch {
                let _ = sess.execute_coalesced("cam3d_tf", Command::UpdateLayerTransform {
                    comp_id: cid,
                    layer_id: cam.id,
                    position: prism_math::Vec3::new(px, py, pz),
                    scale: tf.scale_pct,
                    rotation_deg: prism_math::Vec3::new(rx, ry, rz),
                    opacity: tf.opacity_pct,
                });
            }
        } else {
            ui.label(egui::RichText::new("No 3D Camera in comp yet — click '+ 3D Camera (35mm)' above to add one.").small().weak());
        }
    }
    ui.separator();
    ui.label("Cook-Torrance GGX PBR, Earcut Hollow Extruded Text, .OBJ/.MTL Materials, 3x3 PCF Soft Shadows & Near-Plane Clipping Active.");
    });
}

pub fn draw_export_deliver_page(ui: &mut Ui, sess: &mut EditorSession, state: &mut ColorAudioExportState) {
    let presets = RenderJob::delivery_presets();
    let sel_preset = &presets[state.selected_preset_idx.min(presets.len() - 1)];

    egui::ScrollArea::vertical().show(ui, |ui| {
        ui.heading("Deliver & Render Queue");
        ui.separator();

        ui.horizontal_wrapped(|ui| {
            for (idx, pr) in presets.iter().enumerate() {
                if ui.selectable_label(state.selected_preset_idx == idx, pr.name).clicked() {
                    state.selected_preset_idx = idx;
                    let p = PathBuf::from(&state.export_path_text);
                    let new_p = p.with_extension(pr.extension);
                    state.export_path_text = new_p.to_string_lossy().to_string();
                }
            }
        });

        ui.add_space(6.0);
        studio_card(ui).show(ui, |ui| {
            ui.label(egui::RichText::new(format!("Selected Preset: {} ({}x{} @ {:.0}fps, {:?})", sel_preset.name, sel_preset.width, sel_preset.height, sel_preset.fps.as_f64(), sel_preset.codec)).strong().color(ACCENT_CYAN));
            ui.checkbox(&mut state.export_target_comp, "Export Active Motion Composition instead of Timeline Sequence");
            ui.checkbox(&mut state.export_custom_override, "Enable Custom Pro Settings (Up to 8K 7680x4320 & 120/240 FPS)");
            if state.export_custom_override {
                ui.horizontal_wrapped(|ui| {
                    ui.label("Resolution:");
                    for (lbl, w, h) in [
                        ("720p", 1280u32, 720u32),
                        ("1080p", 1920, 1080),
                        ("9:16 Reels", 1080, 1920),
                        ("2K", 2560, 1440),
                        ("4K UHD", 3840, 2160),
                        ("8K Ultra", 7680, 4320),
                    ] {
                        if ui.selectable_label(state.export_width == w && state.export_height == h, lbl).clicked() {
                            state.export_width = w;
                            state.export_height = h;
                        }
                    }
                });
                ui.horizontal(|ui| {
                    ui.add(egui::DragValue::new(&mut state.export_width).range(128..=7680).prefix("W: "));
                    ui.add(egui::DragValue::new(&mut state.export_height).range(128..=4320).prefix("H: "));
                    ui.separator();
                    ui.label("FPS:");
                    for fps in [24u32, 30, 60, 120, 240] {
                        ui.selectable_value(&mut state.export_fps, fps, format!("{fps}"));
                    }
                });
                ui.horizontal_wrapped(|ui| {
                    ui.add(egui::Slider::new(&mut state.export_crf, 0..=32).text("CRF Quality (0=Lossless, 14=Cinema)"));
                    ui.label("Audio:");
                    for kbps in [192u32, 256, 320, 512] {
                        ui.selectable_value(&mut state.export_audio_kbps, kbps, format!("{kbps}k"));
                    }
                    ui.checkbox(&mut state.export_include_alpha, "Alpha");
                });
            }
            ui.horizontal(|ui| {
                ui.label("Output File:");
                ui.text_edit_singleline(&mut state.export_path_text);
                if ui.button("Browse...").clicked() {
                    if let Some(p) = crate::dialogs::FileDialog::new()
                        .set_file_name(format!("prismcut_render.{}", sel_preset.extension))
                        .save_file()
                    {
                        state.export_path_text = p.to_string_lossy().to_string();
                    }
                }
            });

            ui.horizontal(|ui| {
                if ui.button(egui::RichText::new("+ Add to Queue & Start Render").strong().color(ACCENT_GREEN)).clicked() {
                    let target = if state.export_target_comp {
                        ExportTarget::Composition {
                            comp_id: sess.project.active_comp_id.clone().unwrap_or_default(),
                        }
                    } else {
                        ExportTarget::Sequence {
                            sequence_id: sess.project.active_sequence_id.clone().unwrap_or_default(),
                        }
                    };
                    let id = format!("job_{}", sess.project.next_id);
                    let mut job = RenderJob::from_preset(
                        id,
                        sel_preset,
                        target,
                        PathBuf::from(&state.export_path_text),
                    );
                    if state.export_custom_override {
                        job.width = state.export_width.clamp(128, 7680);
                        job.height = state.export_height.clamp(128, 4320);
                        job.fps = prism_time::FrameRate::new(state.export_fps.clamp(1, 240), 1, false)
                            .unwrap_or(prism_time::FrameRate::FPS_60);
                        job.crf_or_quality = state.export_crf;
                        job.audio_bitrate_kbps = state.export_audio_kbps;
                        job.include_alpha = state.export_include_alpha;
                        job.name = format!("Custom {}x{} @ {}fps ({:?})", job.width, job.height, state.export_fps, job.codec);
                    }
                    let _ = sess.execute(Command::EnqueueRenderJob(job));
                    sess.start_next_queued_export();
                }
                if ui.button("Cancel Active Render").clicked() {
                    sess.workers.export_cancel.store(true, std::sync::atomic::Ordering::SeqCst);
                }
            });
        });

        ui.add_space(10.0);
        ui.label(egui::RichText::new("Render Queue & ffprobe Validation").strong());
        let jobs = sess.project.render_queue.clone();
        for job in jobs {
            studio_card(ui).show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new(&job.name).strong());
                    ui.label(job.output_path.display().to_string());
                    match &job.status {
                        RenderJobStatus::Queued => {
                            ui.colored_label(ACCENT_AMBER, "Queued");
                        }
                        RenderJobStatus::Rendering { progress } => {
                            ui.add(egui::ProgressBar::new(*progress).show_percentage());
                        }
                        RenderJobStatus::Completed => {
                            ui.colored_label(ACCENT_GREEN, "Completed");
                        }
                        RenderJobStatus::Failed(err) => {
                            ui.colored_label(ACCENT_RED, format!("Failed: {err}"));
                        }
                    }
                    if ui.small_button("Remove").clicked() {
                        let _ = sess.execute(Command::RemoveRenderJob(job.id.clone()));
                    }
                });
                if let Some(probe) = sess.export_probes.get(&job.id) {
                    ui.colored_label(
                        ACCENT_VIOLET,
                        format!(
                            "ffprobe verified: {}x{} @ {:.2}fps | {:.2}s | codec: {} | audio={}",
                            probe.width,
                            probe.height,
                            probe.fps.as_f64(),
                            probe.duration_sec,
                            probe.video_codec,
                            probe.has_audio
                        ),
                    );
                }
            });
        }
    });
}

