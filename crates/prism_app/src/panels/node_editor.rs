//! Interactive Fusion/Nuke-Style Node Compositor (Part 14 Complete):
//! - All 22 Node Types: MediaIn, CompIn, Background, Merge, Transform, Blur, Glow, ColorCorrect,
//!   Curves, MaskShape, Keyer, Distortion, Text, Shape, Particles, Camera3D, Light3D, Scene3D,
//!   Effect, CommentBackdrop, Group, and MediaOut
//! - Searchable Node Library, Canvas Zoom & Pan, Dot Grid, Auto-Arrange Layout, Port Wiring,
//!   Bypass, Delete, and Live Right-Side Node Parameter Inspector (undoable via Command::UpdateVfxNodeKind).

use crate::theme::{studio_card, ACCENT_AMBER, ACCENT_CYAN, ACCENT_GREEN, ACCENT_RED, ACCENT_VIOLET};
use egui::{pos2, Color32, CornerRadius, Rect, Sense, Stroke, Ui, Vec2};
use prism_color::BlendMode;
use prism_engine::{Command, EditorSession};
use prism_math::Vec2 as PVec2;
use prism_project::{
    ColorGrade, CurvePoint, MaskPath, Primitive3D, ShapeLayerSpec, TextLayerSpec, VfxEdge, VfxNode,
    VfxNodeKind,
};

pub struct NodeEditorState {
    pub pending_from_node: Option<String>,
    pub pan_offset: [f32; 2],
    pub zoom: f32,
    pub node_search: String,
    pub show_inspector: bool,
}

impl Default for NodeEditorState {
    fn default() -> Self {
        Self {
            pending_from_node: None,
            pan_offset: [0.0, 0.0],
            zoom: 1.0,
            node_search: String::new(),
            show_inspector: true,
        }
    }
}

fn make_default_node_kind(key: &str, sess: &EditorSession) -> (&'static str, VfxNodeKind) {
    match key {
        "media_in" => (
            "MediaIn",
            VfxNodeKind::MediaIn {
                asset_id: sess
                    .project
                    .assets
                    .first()
                    .map(|a| a.id.clone())
                    .unwrap_or_default(),
            },
        ),
        "comp_in" => (
            "CompIn",
            VfxNodeKind::CompIn {
                comp_id: sess
                    .project
                    .active_comp_id
                    .clone()
                    .unwrap_or_default(),
            },
        ),
        "background" => (
            "Background",
            VfxNodeKind::Background {
                color: [0.08, 0.12, 0.22, 1.0],
            },
        ),
        "transform" => (
            "Transform",
            VfxNodeKind::Transform {
                translate: PVec2::ZERO,
                scale: PVec2::new(1.0, 1.0),
                rotation_deg: 0.0,
            },
        ),
        "blur" => (
            "Blur",
            VfxNodeKind::Blur {
                radius_x: 10.0,
                radius_y: 10.0,
                directional_deg: 0.0,
            },
        ),
        "glow" => (
            "DeepGlow",
            VfxNodeKind::Glow {
                threshold: 0.45,
                intensity: 1.25,
                radius_px: 28.0,
                tint: [1.0, 0.92, 0.8],
            },
        ),
        "color" => ("ColorCorrect", VfxNodeKind::ColorCorrect(ColorGrade::default())),
        "curves" => (
            "Curves",
            VfxNodeKind::Curves {
                luma: vec![CurvePoint { x: 0.0, y: 0.0 }, CurvePoint { x: 1.0, y: 1.0 }],
                red: vec![CurvePoint { x: 0.0, y: 0.0 }, CurvePoint { x: 1.0, y: 1.0 }],
                green: vec![CurvePoint { x: 0.0, y: 0.0 }, CurvePoint { x: 1.0, y: 1.0 }],
                blue: vec![CurvePoint { x: 0.0, y: 0.0 }, CurvePoint { x: 1.0, y: 1.0 }],
            },
        ),
        "merge" => (
            "Merge",
            VfxNodeKind::Merge {
                blend_mode: BlendMode::Normal,
                mix: 1.0,
            },
        ),
        "mask" => (
            "MaskShape",
            VfxNodeKind::MaskShape(MaskPath::rect("nm", 0.2, 0.2, 0.8, 0.8)),
        ),
        "keyer" => (
            "ChromaKeyer",
            VfxNodeKind::Keyer {
                key_color: [0.1, 0.8, 0.15],
                tolerance: 0.25,
                softness: 0.12,
                spill: 0.6,
            },
        ),
        "distortion" => (
            "Distortion",
            VfxNodeKind::Distortion {
                mode: "ripple".into(),
                amount: 12.0,
                frequency: 0.6,
            },
        ),
        "text" => (
            "Text",
            VfxNodeKind::Text(TextLayerSpec {
                text: "Node Title".into(),
                ..Default::default()
            }),
        ),
        "shape" => ("Shape", VfxNodeKind::Shape(ShapeLayerSpec::default())),
        "particles" => (
            "Particles",
            VfxNodeKind::Particles {
                preset_kind: 3,
                birth_rate: 90.0,
                velocity: 140.0,
                gravity: 60.0,
                size_px: 8.0,
                color: [1.0, 0.85, 0.4, 1.0],
                seed: 42,
            },
        ),
        "camera3d" => (
            "Camera3D",
            VfxNodeKind::Camera3D {
                fov_deg: 45.0,
                pos: [0.0, 1.2, 4.2],
                target: [0.0, 0.0, 0.0],
            },
        ),
        "light3d" => (
            "Light3D",
            VfxNodeKind::Light3D {
                color: [1.0, 0.96, 0.9],
                intensity: 2.4,
                pos: [3.0, 4.0, 3.5],
            },
        ),
        "scene3d" => (
            "Scene3D",
            VfxNodeKind::Scene3D {
                primitive: Primitive3D::Sphere,
                base_color: [0.25, 0.72, 0.95],
                roughness: 0.35,
                metallic: 0.3,
                rotation_deg: [15.0, 25.0, 0.0],
            },
        ),
        "comment" => (
            "Comment",
            VfxNodeKind::CommentBackdrop {
                title: "Composite Group".into(),
                note: "Keying & Glow Pass".into(),
                color: [42, 62, 92],
                size: [360.0, 180.0],
            },
        ),
        "group" => (
            "Group",
            VfxNodeKind::Group {
                label: "FX Group".into(),
                collapsed: false,
                members: Vec::new(),
            },
        ),
        "media_out" => ("MediaOut", VfxNodeKind::MediaOut),
        _ => (
            "Effect",
            VfxNodeKind::Effect {
                effect_id: "fx.glow.deep".into(),
                params: sess
                    .catalog
                    .find("fx.glow.deep")
                    .map(|d| d.default_params())
                    .unwrap_or_default(),
            },
        ),
    }
}

const NODE_PALETTE_ITEMS: &[(&str, &str, &str)] = &[
    ("media_in", "Media Input", "Input"),
    ("comp_in", "Comp Input", "Input"),
    ("background", "Background", "Input"),
    ("transform", "Transform", "Transform"),
    ("blur", "Blur", "Filter"),
    ("glow", "Glow", "Filter"),
    ("color", "Color Grade", "Color"),
    ("curves", "Curves", "Color"),
    ("merge", "Merge", "Composite"),
    ("mask", "Mask", "Matte"),
    ("keyer", "Keyer", "Matte"),
    ("distortion", "Distortion", "Filter"),
    ("text", "Text", "Generate"),
    ("shape", "Shape", "Generate"),
    ("particles", "Particles", "Generate"),
    ("camera3d", "Camera 3D", "3D"),
    ("light3d", "Light 3D", "3D"),
    ("scene3d", "3D Scene", "3D"),
    ("comment", "Comment Box", "Utility"),
    ("group", "Node Group", "Utility"),
    ("media_out", "Output", "Output"),
];

pub fn draw_node_graph_editor(ui: &mut Ui, sess: &mut EditorSession, state: &mut NodeEditorState) {
    let Some(graph_id) = sess.project.active_graph_id.clone() else {
        ui.label("No active VFX Node Graph.");
        return;
    };
    let Some(graph) = sess.project.find_graph(&graph_id).cloned() else {
        return;
    };

    let nid = format!("node_{}", sess.project.next_id);
    let new_x = 160.0 + ((graph.nodes.len() % 5) as f32) * 165.0;
    let new_y = 80.0 + ((graph.nodes.len() / 5) as f32) * 100.0;

    // Top Toolbar: Node Search + Quick Add + Zoom + Auto-Arrange + Bypass/Delete
    ui.horizontal_wrapped(|ui| {
        ui.label(egui::RichText::new(format!("Node Graph: {}", graph.name)).strong().color(ACCENT_CYAN));
        ui.separator();
        ui.label("Add Node:");
        ui.add(
            egui::TextEdit::singleline(&mut state.node_search)
                .desired_width(130.0)
                .hint_text("Search 21 nodes..."),
        );

        let q_lower = state.node_search.trim().to_lowercase();
        let mut shown = 0usize;
        for &(key, label, cat) in NODE_PALETTE_ITEMS {
            if !q_lower.is_empty()
                && !label.to_lowercase().contains(&q_lower)
                && !cat.to_lowercase().contains(&q_lower)
            {
                continue;
            }
            if q_lower.is_empty() && shown >= 7 {
                break;
            }
            shown += 1;
            if ui.small_button(format!("+ {label}")).clicked() {
                let (name, kind) = make_default_node_kind(key, sess);
                let _ = sess.execute(Command::AddVfxNode {
                    graph_id: graph_id.clone(),
                    node: VfxNode {
                        id: nid.clone(),
                        name: name.into(),
                        pos: [new_x, new_y],
                        bypass: false,
                        kind,
                    },
                });
                sess.selected_node_id = Some(nid.clone());
            }
        }

        ui.menu_button("All Nodes...", |ui| {
            for &(key, label, cat) in NODE_PALETTE_ITEMS {
                if ui.button(format!("[{cat}] {label}")).clicked() {
                    let (name, kind) = make_default_node_kind(key, sess);
                    let _ = sess.execute(Command::AddVfxNode {
                        graph_id: graph_id.clone(),
                        node: VfxNode {
                            id: nid.clone(),
                            name: name.into(),
                            pos: [new_x, new_y],
                            bypass: false,
                            kind,
                        },
                    });
                    sess.selected_node_id = Some(nid.clone());
                    ui.close();
                }
            }
        });

        ui.separator();
        ui.add(egui::Slider::new(&mut state.zoom, 0.45..=2.0).text("Zoom"));
        if ui.small_button("Reset View").clicked() {
            state.pan_offset = [0.0, 0.0];
            state.zoom = 1.0;
        }
        if ui.small_button("Auto-Arrange").clicked() {
            if let Ok(order) = graph.topological_order() {
                for (idx, node_id) in order.iter().enumerate() {
                    let col = (idx % 5) as f32;
                    let row = (idx / 5) as f32;
                    let _ = sess.execute(Command::MoveVfxNode {
                        graph_id: graph_id.clone(),
                        node_id: node_id.clone(),
                        pos: [40.0 + col * 185.0, 60.0 + row * 105.0],
                    });
                }
            }
        }
        ui.checkbox(&mut state.show_inspector, "Inspector");

        if let Some(sel) = sess.selected_node_id.clone() {
            if ui.small_button("Bypass").clicked() {
                let _ = sess.execute(Command::ToggleVfxNodeBypass {
                    graph_id: graph_id.clone(),
                    node_id: sel.clone(),
                });
            }
            if ui.small_button("Delete").clicked() {
                let _ = sess.execute(Command::RemoveVfxNode {
                    graph_id: graph_id.clone(),
                    node_id: sel,
                });
                sess.selected_node_id = None;
            }
        }
        if let Some(src) = &state.pending_from_node {
            ui.colored_label(ACCENT_AMBER, format!("Wiring '{src}' -> click target input port"));
        }
    });

    ui.separator();

    let total_avail = ui.available_size();
    let insp_w = if state.show_inspector && total_avail.x > 520.0 { 245.0 } else { 0.0 };
    let canvas_w = (total_avail.x - insp_w - if insp_w > 0.0 { 10.0 } else { 0.0 }).max(240.0);
    let canvas_h = total_avail.y.max(200.0);

    ui.horizontal_top(|ui| {
        // Left: Interactive Zoom/Pan Node Canvas
        let (canvas_r, painter) = ui.allocate_painter(Vec2::new(canvas_w, canvas_h), Sense::click_and_drag());
        painter.rect_filled(canvas_r.rect, CornerRadius::same(4), Color32::from_rgb(12, 15, 20));

        if canvas_r.dragged() {
            let d = canvas_r.drag_delta();
            state.pan_offset[0] += d.x;
            state.pan_offset[1] += d.y;
        }

        let zoom = state.zoom.clamp(0.45, 2.0);
        // Subtle Fusion dot grid
        let step = (28.0 * zoom).max(12.0);
        let gx0 = canvas_r.rect.left() + (state.pan_offset[0].rem_euclid(step));
        let gy0 = canvas_r.rect.top() + (state.pan_offset[1].rem_euclid(step));
        let mut gx = gx0;
        while gx < canvas_r.rect.right() {
            let mut gy = gy0;
            while gy < canvas_r.rect.bottom() {
                painter.circle_filled(pos2(gx, gy), 1.0, Color32::from_rgb(32, 38, 50));
                gy += step;
            }
            gx += step;
        }

        let origin = pos2(
            canvas_r.rect.left() + state.pan_offset[0] + 24.0,
            canvas_r.rect.top() + state.pan_offset[1] + 24.0,
        );
        let node_size = Vec2::new(146.0 * zoom, 56.0 * zoom);

        // Pass 1: Comment Backdrops rendered behind edges & nodes
        for node in &graph.nodes {
            if let VfxNodeKind::CommentBackdrop { title, note, color, size } = &node.kind {
                let r = Rect::from_min_size(
                    pos2(origin.x + node.pos[0] * zoom, origin.y + node.pos[1] * zoom),
                    Vec2::new(size[0] * zoom, size[1] * zoom),
                );
                let bg = Color32::from_rgba_unmultiplied(color[0], color[1], color[2], 65);
                let border = Color32::from_rgb(color[0].saturating_add(40), color[1].saturating_add(40), color[2].saturating_add(40));
                painter.rect_filled(r, CornerRadius::same(8), bg);
                painter.rect_stroke(r, CornerRadius::same(8), Stroke::new(1.5, border), egui::StrokeKind::Inside);
                painter.text(
                    pos2(r.left() + 8.0, r.top() + 8.0),
                    egui::Align2::LEFT_TOP,
                    format!("{title} — {note}"),
                    egui::FontId::proportional((12.0 * zoom).clamp(9.0, 16.0)),
                    Color32::from_gray(220),
                );
            }
        }

        // Pass 2: Cubic Bezier edges
        for edge in &graph.edges {
            if let (Some(from_n), Some(to_n)) = (
                graph.nodes.iter().find(|n| n.id == edge.from_node),
                graph.nodes.iter().find(|n| n.id == edge.to_node),
            ) {
                let p0 = pos2(
                    origin.x + from_n.pos[0] * zoom + node_size.x,
                    origin.y + from_n.pos[1] * zoom + node_size.y * 0.5,
                );
                let p3 = pos2(
                    origin.x + to_n.pos[0] * zoom,
                    origin.y + to_n.pos[1] * zoom + node_size.y * 0.5,
                );
                let dx = ((p3.x - p0.x).abs() * 0.5).max(30.0 * zoom);
                let bez = egui::epaint::CubicBezierShape::from_points_stroke(
                    [p0, pos2(p0.x + dx, p0.y), pos2(p3.x - dx, p3.y), p3],
                    false,
                    Color32::TRANSPARENT,
                    Stroke::new((2.2 * zoom).clamp(1.2, 3.5), ACCENT_CYAN),
                );
                painter.add(bez);
            }
        }

        // Pass 3: Interactive Nodes
        for node in &graph.nodes {
            let is_backdrop = matches!(node.kind, VfxNodeKind::CommentBackdrop { .. });
            let n_rect = Rect::from_min_size(
                pos2(origin.x + node.pos[0] * zoom, origin.y + node.pos[1] * zoom),
                if is_backdrop { Vec2::new(146.0 * zoom, 24.0 * zoom) } else { node_size },
            );
            let selected = sess.selected_node_id.as_deref() == Some(&node.id);
            let header_col = match &node.kind {
                VfxNodeKind::MediaIn { .. } | VfxNodeKind::CompIn { .. } | VfxNodeKind::Background { .. } => Color32::from_rgb(38, 92, 145),
                VfxNodeKind::Merge { .. } | VfxNodeKind::Group { .. } => Color32::from_rgb(106, 56, 150),
                VfxNodeKind::ColorCorrect(_) | VfxNodeKind::Curves { .. } => Color32::from_rgb(156, 102, 28),
                VfxNodeKind::Blur { .. } | VfxNodeKind::Glow { .. } | VfxNodeKind::Distortion { .. } | VfxNodeKind::Effect { .. } => Color32::from_rgb(28, 114, 134),
                VfxNodeKind::Text(_) | VfxNodeKind::Shape(_) | VfxNodeKind::Particles { .. } => Color32::from_rgb(48, 120, 105),
                VfxNodeKind::Camera3D { .. } | VfxNodeKind::Light3D { .. } | VfxNodeKind::Scene3D { .. } => Color32::from_rgb(125, 48, 96),
                VfxNodeKind::MediaOut => Color32::from_rgb(38, 122, 82),
                VfxNodeKind::CommentBackdrop { .. } => Color32::from_rgb(65, 82, 110),
                _ => Color32::from_rgb(56, 70, 96),
            };
            let fill_col = if node.bypass { Color32::from_rgb(45, 45, 50) } else { Color32::from_rgb(26, 31, 41) };

            if !is_backdrop {
                painter.rect_filled(n_rect, CornerRadius::same(6), fill_col);
                let hdr_r = Rect::from_min_max(n_rect.min, pos2(n_rect.right(), n_rect.top() + 20.0 * zoom));
                painter.rect_filled(hdr_r, CornerRadius::same(4), header_col);
                painter.rect_stroke(
                    n_rect,
                    CornerRadius::same(6),
                    Stroke::new(if selected { 2.2 } else { 1.0 }, if selected { ACCENT_AMBER } else { Color32::from_rgb(72, 82, 102) }),
                    egui::StrokeKind::Inside,
                );
                painter.text(
                    pos2(hdr_r.left() + 6.0 * zoom, hdr_r.center().y),
                    egui::Align2::LEFT_CENTER,
                    format!("{}{}", node.name, if node.bypass { " (OFF)" } else { "" }),
                    egui::FontId::proportional((11.5 * zoom).clamp(8.5, 16.0)),
                    Color32::WHITE,
                );
                let sub = match &node.kind {
                    VfxNodeKind::Blur { radius_x, .. } => format!("r={radius_x:.1}px"),
                    VfxNodeKind::Glow { intensity, .. } => format!("int={intensity:.2}"),
                    VfxNodeKind::Distortion { mode, amount, .. } => format!("{mode} {amount:.1}"),
                    VfxNodeKind::Scene3D { primitive, .. } => format!("{primitive:?}"),
                    VfxNodeKind::Merge { blend_mode, mix } => format!("{blend_mode:?} {:.0}%", mix * 100.0),
                    VfxNodeKind::Particles { birth_rate, .. } => format!("{birth_rate:.0}/s"),
                    _ => node.id.clone(),
                };
                painter.text(
                    pos2(n_rect.left() + 8.0 * zoom, n_rect.bottom() - 14.0 * zoom),
                    egui::Align2::LEFT_CENTER,
                    sub,
                    egui::FontId::proportional((9.5 * zoom).clamp(7.5, 13.0)),
                    Color32::from_gray(175),
                );
            }

            let body_resp = ui.interact(n_rect, ui.scope_id().with(&node.id), Sense::click_and_drag());
            if body_resp.clicked() || body_resp.drag_started() {
                sess.selected_node_id = Some(node.id.clone());
            }
            if body_resp.dragged() {
                let d = body_resp.drag_delta();
                let new_pos = [node.pos[0] + d.x / zoom, node.pos[1] + d.y / zoom];
                let _ = sess.execute_coalesced(
                    "node_move",
                    Command::MoveVfxNode {
                        graph_id: graph_id.clone(),
                        node_id: node.id.clone(),
                        pos: new_pos,
                    },
                );
            }

            if !is_backdrop {
                let in_pt = pos2(n_rect.left(), n_rect.center().y);
                let out_pt = pos2(n_rect.right(), n_rect.center().y);
                painter.circle_filled(in_pt, 5.5 * zoom, ACCENT_GREEN);
                painter.circle_filled(out_pt, 5.5 * zoom, ACCENT_VIOLET);

                let in_r = Rect::from_center_size(in_pt, Vec2::splat((16.0 * zoom).max(12.0)));
                let out_r = Rect::from_center_size(out_pt, Vec2::splat((16.0 * zoom).max(12.0)));
                if ui.interact(out_r, ui.scope_id().with((&node.id, "out")), Sense::click()).clicked() {
                    state.pending_from_node = Some(node.id.clone());
                }
                if ui.interact(in_r, ui.scope_id().with((&node.id, "in")), Sense::click()).clicked() {
                    if let Some(from) = state.pending_from_node.take() {
                        if from != node.id {
                            let to_port = if matches!(node.kind, VfxNodeKind::Merge { .. }) {
                                "fg"
                            } else {
                                "input"
                            };
                            let _ = sess.execute(Command::ConnectVfxEdge {
                                graph_id: graph_id.clone(),
                                edge: VfxEdge {
                                    from_node: from,
                                    from_port: "out".into(),
                                    to_node: node.id.clone(),
                                    to_port: to_port.into(),
                                },
                            });
                        }
                    }
                }
            }
        }

        // Right: Live Selected Node Inspector
        if insp_w > 0.0 {
            ui.vertical(|ui| {
                ui.set_width(insp_w);
                studio_card(ui).show(ui, |ui| {
                    ui.label(egui::RichText::new("Node Inspector").strong().color(ACCENT_AMBER));
                    ui.separator();
                    let Some(sel_id) = sess.selected_node_id.clone() else {
                        ui.label("Select any node to edit its parameters.");
                        return;
                    };
                    let Some(sel_node) = graph.nodes.iter().find(|n| n.id == sel_id).cloned() else {
                        ui.label("Node not found.");
                        return;
                    };
                    ui.label(egui::RichText::new(&sel_node.name).strong());
                    let mut kind = sel_node.kind.clone();
                    let mut dirty = false;

                    egui::ScrollArea::vertical().max_height(canvas_h - 60.0).show(ui, |ui| {
                        match &mut kind {
                            VfxNodeKind::Blur { radius_x, radius_y, directional_deg } => {
                                dirty |= ui.add(egui::Slider::new(radius_x, 0.0..=80.0).text("Radius X")).changed();
                                dirty |= ui.add(egui::Slider::new(radius_y, 0.0..=80.0).text("Radius Y")).changed();
                                dirty |= ui.add(egui::Slider::new(directional_deg, -180.0..=180.0).text("Angle")).changed();
                            }
                            VfxNodeKind::Glow { threshold, intensity, radius_px, tint } => {
                                dirty |= ui.add(egui::Slider::new(threshold, 0.0..=1.5).text("Threshold")).changed();
                                dirty |= ui.add(egui::Slider::new(intensity, 0.0..=4.0).text("Intensity")).changed();
                                dirty |= ui.add(egui::Slider::new(radius_px, 2.0..=120.0).text("Radius")).changed();
                                dirty |= ui.color_edit_button_rgb(tint).changed();
                            }
                            VfxNodeKind::Distortion { mode, amount, frequency } => {
                                ui.horizontal_wrapped(|ui| {
                                    for m in ["ripple", "wave", "twirl", "glitch", "rgb_split"] {
                                        if ui.selectable_label(mode.as_str() == m, m).clicked() {
                                            *mode = m.into();
                                            dirty = true;
                                        }
                                    }
                                });
                                dirty |= ui.add(egui::Slider::new(amount, 0.0..=60.0).text("Amount")).changed();
                                dirty |= ui.add(egui::Slider::new(frequency, 0.05..=3.0).text("Freq")).changed();
                            }
                            VfxNodeKind::Merge { mix, .. } => {
                                dirty |= ui.add(egui::Slider::new(mix, 0.0..=1.0).text("Mix")).changed();
                            }
                            VfxNodeKind::Keyer { key_color, tolerance, softness, spill } => {
                                dirty |= ui.color_edit_button_rgb(key_color).changed();
                                dirty |= ui.add(egui::Slider::new(tolerance, 0.01..=0.8).text("Tol")).changed();
                                dirty |= ui.add(egui::Slider::new(softness, 0.0..=0.5).text("Soft")).changed();
                                dirty |= ui.add(egui::Slider::new(spill, 0.0..=1.0).text("Spill")).changed();
                            }
                            VfxNodeKind::Text(spec) => {
                                dirty |= ui.text_edit_singleline(&mut spec.text).changed();
                                dirty |= ui.add(egui::Slider::new(&mut spec.font_size_px, 12.0..=220.0).text("Size")).changed();
                            }
                            VfxNodeKind::Particles { preset_kind, birth_rate, velocity, gravity, size_px, .. } => {
                                ui.horizontal_wrapped(|ui| {
                                    for (idx, lbl) in [(0, "Burst"), (1, "Rain"), (2, "Snow"), (3, "Spark"), (4, "Fire")] {
                                        dirty |= ui.selectable_value(preset_kind, idx, lbl).changed();
                                    }
                                });
                                dirty |= ui.add(egui::Slider::new(birth_rate, 5.0..=300.0).text("Rate")).changed();
                                dirty |= ui.add(egui::Slider::new(velocity, 10.0..=400.0).text("Speed")).changed();
                                dirty |= ui.add(egui::Slider::new(gravity, -200.0..=400.0).text("Gravity")).changed();
                                dirty |= ui.add(egui::Slider::new(size_px, 2.0..=40.0).text("Size")).changed();
                            }
                            VfxNodeKind::Camera3D { fov_deg, pos, .. } => {
                                dirty |= ui.add(egui::Slider::new(fov_deg, 15.0..=110.0).text("FOV")).changed();
                                dirty |= ui.add(egui::Slider::new(&mut pos[0], -10.0..=10.0).text("Cam X")).changed();
                                dirty |= ui.add(egui::Slider::new(&mut pos[1], -10.0..=10.0).text("Cam Y")).changed();
                                dirty |= ui.add(egui::Slider::new(&mut pos[2], 0.5..=20.0).text("Cam Z")).changed();
                            }
                            VfxNodeKind::Light3D { color, intensity, pos } => {
                                dirty |= ui.color_edit_button_rgb(color).changed();
                                dirty |= ui.add(egui::Slider::new(intensity, 0.0..=8.0).text("Power")).changed();
                                dirty |= ui.add(egui::Slider::new(&mut pos[0], -10.0..=10.0).text("X")).changed();
                                dirty |= ui.add(egui::Slider::new(&mut pos[1], -10.0..=10.0).text("Y")).changed();
                            }
                            VfxNodeKind::Scene3D { primitive, base_color, roughness, metallic, rotation_deg } => {
                                ui.horizontal_wrapped(|ui| {
                                    for (p, lbl) in [
                                        (Primitive3D::Cube, "Cube"),
                                        (Primitive3D::Sphere, "Sphere"),
                                        (Primitive3D::Cylinder, "Cyl"),
                                        (Primitive3D::Cone, "Cone"),
                                        (Primitive3D::Torus { radius: 28.0, tube_radius: 10.0 }, "Torus"),
                                    ] {
                                        dirty |= ui.selectable_value(primitive, p, lbl).changed();
                                    }
                                });
                                dirty |= ui.color_edit_button_rgb(base_color).changed();
                                dirty |= ui.add(egui::Slider::new(roughness, 0.05..=1.0).text("Rough")).changed();
                                dirty |= ui.add(egui::Slider::new(metallic, 0.0..=1.0).text("Metal")).changed();
                                dirty |= ui.add(egui::Slider::new(&mut rotation_deg[1], -180.0..=180.0).text("Rot Y")).changed();
                            }
                            VfxNodeKind::CommentBackdrop { title, note, .. } => {
                                dirty |= ui.text_edit_singleline(title).changed();
                                dirty |= ui.text_edit_multiline(note).changed();
                            }
                            VfxNodeKind::Group { label, collapsed, .. } => {
                                dirty |= ui.text_edit_singleline(label).changed();
                                dirty |= ui.checkbox(collapsed, "Collapsed").changed();
                            }
                            VfxNodeKind::Background { color } => {
                                dirty |= ui.color_edit_button_rgba_unmultiplied(color).changed();
                            }
                            VfxNodeKind::Transform { translate, rotation_deg, .. } => {
                                dirty |= ui.add(egui::Slider::new(&mut translate.x, -500.0..=500.0).text("X")).changed();
                                dirty |= ui.add(egui::Slider::new(&mut translate.y, -500.0..=500.0).text("Y")).changed();
                                dirty |= ui.add(egui::Slider::new(rotation_deg, -180.0..=180.0).text("Rot")).changed();
                            }
                            _ => {
                                ui.label(egui::RichText::new("Connect ports to evaluate in graph.").small().weak());
                            }
                        }
                    });

                    if dirty {
                        let _ = sess.execute_coalesced(
                            &format!("node_kind_{sel_id}"),
                            Command::UpdateVfxNodeKind {
                                graph_id: graph_id.clone(),
                                node_id: sel_id,
                                kind,
                            },
                        );
                    }
                    let _ = ACCENT_RED;
                });
            });
        }
    });
}
