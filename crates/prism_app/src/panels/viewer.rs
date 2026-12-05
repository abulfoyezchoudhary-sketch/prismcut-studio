//! Live Program Monitor & Source Monitor:
//! - Workstation Tool Palette (Select, Anchor/PanBehind, Shape, Text, Paint Brush/Clone/Eraser,
//!   Roto Brush FG/BG, Mask Pen, Planar Quad Tracker, Puppet Pin, Razor, Camera Orbit, Hand, Zoom)
//! - Interactive Roto Brush strokes + Optical-Flow Propagation + Refine Edge
//! - Interactive Vector Paint (Brush / Clone Stamp / Eraser) & Puppet Warp Pins
//! - Classical Multi-Frame 3D Camera Tracker Solve + 2D/3D Feature Point Overlays
//! - Interactive 4-Corner Planar Mocha Quad Tracker + Corner Pin FX apply
//! - Source Monitor with I/O Marks and Real 3-Point Insert / Overwrite Editing
//! - Transport Controls, Quality Scaling, Checkerboard Alpha, Guides Toggle & Before/After Wipe

use crate::theme::{ACCENT_AMBER, ACCENT_CYAN, ACCENT_GREEN, ACCENT_RED, ACCENT_VIOLET};
use egui::{
    pos2, Color32, ColorImage, CornerRadius, Painter, Pos2, Rect, Sense, Stroke, TextureHandle,
    TextureOptions, Ui, Vec2 as EguiVec2,
};
use prism_color::{BlendMode, PixelBuffer};
use prism_effects::{ParamMap, ParamValue};
use prism_engine::{Command, EditorSession, PreviewTarget};
use prism_math::Vec2 as MathVec2;
use prism_project::v2::{
    CameraSolveData, PaintBrushMode, PaintStroke, PaintStrokePoint, PlanarTrackData, RotoBrushKind,
    RotoStroke,
};
use prism_project::{
    AnimatedTransform, ClipSource, ColorGrade, EffectInstance, Layer, LayerKind, LayerStyles, LightKind, Primitive3D,
    MaskMode, MaskPath, MaskVertex, PuppetPin, ShapeLayerSpec, TextLayerSpec, TimelineClip,
    TrackKind, TrackMatteMode,
};
use prism_render::{
    evaluate_composition, evaluate_sequence, propagate_roto_strokes, solve_3d_camera_track,
    track_planar_quad_sequence, CameraViewPreset, FrameSource, RenderOptions,
};
use prism_time::Tick;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViewerTool {
    SelectTransform,
    RotoBrushFg,
    RotoBrushBg,
    MaskPen,
    PlanarQuad,
    PanHand,
    Zoom,
    ShapeTool,
    TextTool,
    PaintBrush,
    CloneStamp,
    PaintEraser,
    PanBehind,
    PuppetPin,
    RazorBlade,
    CameraOrbit,
}

pub struct ViewerState {
    pub preview_tex: Option<TextureHandle>,
    pub before_tex: Option<TextureHandle>,
    pub source_tex: Option<TextureHandle>,
    pub tool: ViewerTool,
    pub zoom: f32,
    pub pan: [f32; 2],
    pub roto_radius_px: f32,
    pub roto_draft_pts: Vec<[f32; 2]>,
    pub draft_mask_pts: Vec<[f64; 2]>,
    pub planar_quad: [[f32; 2]; 4],
    pub planar_drag_corner: Option<usize>,
    pub paint_radius_px: f32,
    pub paint_color: [f32; 4],
    pub paint_write_on: bool,
    pub paint_clone_offset: [f32; 2],
    pub paint_draft_pts: Vec<[f32; 2]>,
    pub active_puppet_pin_id: Option<String>,
    pub show_camera_solve_overlay: bool,
    pub last_rendered_ptr: usize,
    pub last_before_ptr: usize,
    pub last_source_ptr: usize,
}

impl Default for ViewerState {
    fn default() -> Self {
        Self {
            preview_tex: None,
            before_tex: None,
            source_tex: None,
            tool: ViewerTool::SelectTransform,
            zoom: 1.0,
            pan: [0.0, 0.0],
            roto_radius_px: 14.0,
            roto_draft_pts: Vec::new(),
            draft_mask_pts: Vec::new(),
            planar_quad: [[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]],
            planar_drag_corner: None,
            paint_radius_px: 14.0,
            paint_color: [1.0, 0.28, 0.22, 1.0],
            paint_write_on: false,
            paint_clone_offset: [0.06, 0.0],
            paint_draft_pts: Vec::new(),
            active_puppet_pin_id: None,
            show_camera_solve_overlay: true,
            last_rendered_ptr: 0,
            last_before_ptr: 0,
            last_source_ptr: 0,
        }
    }
}

fn pixel_buf_to_color_image(buf: &PixelBuffer) -> ColorImage {
    let bytes = buf.to_srgb_rgba8(true);
    ColorImage::from_rgba_unmultiplied([buf.width as usize, buf.height as usize], &bytes)
}

fn paint_checkerboard(painter: &Painter, rect: Rect) {
    let cell = 14.0;
    let c0 = Color32::from_rgb(36, 40, 48);
    let c1 = Color32::from_rgb(52, 57, 68);
    painter.rect_filled(rect, CornerRadius::ZERO, c0);
    let cols = (rect.width() / cell).ceil() as usize;
    let rows = (rect.height() / cell).ceil() as usize;
    for r in 0..rows {
        for c in 0..cols {
            if (r + c) % 2 == 1 {
                let x0 = rect.left() + c as f32 * cell;
                let y0 = rect.top() + r as f32 * cell;
                let tile = Rect::from_min_max(
                    pos2(x0, y0),
                    pos2((x0 + cell).min(rect.right()), (y0 + cell).min(rect.bottom())),
                );
                painter.rect_filled(tile, CornerRadius::ZERO, c1);
            }
        }
    }
}

fn active_target_entity_id(sess: &EditorSession) -> Option<String> {
    if matches!(
        sess.active_tab,
        prism_engine::WorkspaceTab::Motion | prism_engine::WorkspaceTab::Scene3D
    ) {
        sess.selected_layer_id.clone().or_else(|| {
            sess.project
                .active_comp_id
                .as_ref()
                .and_then(|cid| sess.project.find_comp(cid))
                .and_then(|c| c.layers.first().map(|l| l.id.clone()))
        })
    } else {
        sess.selected_clip
            .as_ref()
            .map(|(_, cid)| cid.clone())
            .or_else(|| {
                let ph = sess.project.playhead;
                sess.project
                    .active_sequence_id
                    .as_ref()
                    .and_then(|sid| sess.project.find_sequence(sid))
                    .and_then(|seq| {
                        seq.tracks
                            .iter()
                            .filter(|t| t.kind == TrackKind::Video)
                            .flat_map(|t| t.clips.iter())
                            .find(|c| ph >= c.timeline_start && ph.0 <= c.timeline_start.0 + c.timeline_duration.0)
                            .or_else(|| {
                                seq.tracks
                                    .iter()
                                    .filter(|t| t.kind == TrackKind::Video)
                                    .flat_map(|t| t.clips.iter())
                                    .next()
                            })
                            .map(|c| c.id.clone())
                    })
            })
            .or_else(|| sess.selected_layer_id.clone())
    }
}

fn active_comp_and_layer_ids(sess: &EditorSession) -> (Option<String>, Option<String>) {
    let cid = sess
        .project
        .active_comp_id
        .clone()
        .or_else(|| sess.project.compositions.first().map(|c| c.id.clone()));
    let lid = cid.as_ref().and_then(|c_id| {
        let comp = sess.project.find_comp(c_id)?;
        if let Some(sel) = &sess.selected_layer_id {
            if comp.layers.iter().any(|l| l.id == *sel) {
                return Some(sel.clone());
            }
        }
        comp.layers.first().map(|l| l.id.clone())
    });
    (cid, lid)
}

fn active_camera_solve(sess: &EditorSession) -> Option<&CameraSolveData> {
    let cid = sess.project.active_comp_id.as_deref()?;
    if let Some(lid) = sess.selected_layer_id.as_deref() {
        if let Some(solve) = sess.project.layer_ext.get(lid).and_then(|e| e.camera_solve.as_ref()) {
            return Some(solve);
        }
    }
    sess.project.find_comp(cid).and_then(|c| c.camera_solve.as_ref())
}

/// Samples up to 5 frames around the current playhead and runs the classical 3D Camera Tracker.
pub fn run_camera_solve_for_session(sess: &mut EditorSession) {
    let Some(comp_id) = sess
        .project
        .active_comp_id
        .clone()
        .or_else(|| sess.project.compositions.first().map(|c| c.id.clone()))
    else {
        sess.status_banner = "Solve 3D Camera: no active composition found".into();
        return;
    };

    let fps = sess.project.fps.as_f64().max(1.0);
    let base_s = sess.project.playhead.to_seconds();
    let opts = RenderOptions {
        quality_scale: 0.25,
        render_guides: false,
        gpu: sess.gpu.clone(),
        ..Default::default()
    };

    let target = sess.active_preview_target();
    let mut frames: Vec<PixelBuffer> = Vec::with_capacity(5);
    for i in 0..5 {
        let t = Tick::from_seconds((base_s + i as f64 / fps).max(0.0));
        let buf = match &target {
            PreviewTarget::Sequence(sid) => {
                evaluate_sequence(&sess.project, sid, t, sess.media_cache.as_ref(), &opts)
            }
            PreviewTarget::Composition(cid) => {
                evaluate_composition(&sess.project, cid, t, sess.media_cache.as_ref(), &opts, 0)
            }
            PreviewTarget::NodeGraph(_) => {
                evaluate_composition(&sess.project, &comp_id, t, sess.media_cache.as_ref(), &opts, 0)
            }
        };
        if buf.width >= 16 && buf.height >= 16 {
            frames.push(buf);
        }
    }

    if frames.is_empty() {
        sess.status_banner = "Solve 3D Camera: unable to sample frames".into();
        return;
    }

    let frame_refs: Vec<&PixelBuffer> = frames.iter().collect();
    let solve = solve_3d_camera_track(&frame_refs, 35.0);
    let pts_count = solve.points.len();
    let reproj_err = solve.avg_reproj_error_px;

    match sess.execute(Command::SetCameraSolve {
        comp_id,
        layer_id: None,
        solve,
    }) {
        Ok(()) => {
            sess.status_banner = format!(
                "3D Camera Solved ({} frames): {} pts, avg reproj {:.2} px",
                frames.len(),
                pts_count,
                reproj_err
            );
        }
        Err(e) => {
            sess.status_banner = format!("3D Camera Solve failed: {e}");
        }
    }
}

fn project_solved_point_to_norm(
    pos_3d: [f32; 3],
    cam: &prism_project::v2::SolvedCameraFrame,
    aspect: f64,
) -> Option<[f32; 2]> {
    let fov_y_rad = (cam.fov_deg.clamp(10.0, 170.0) as f64).to_radians();
    let f_norm_y = 0.5 / (fov_y_rad * 0.5).tan().max(1e-4);
    let f_norm_x = f_norm_y / aspect.max(1e-4);

    let (sx, cx) = (cam.rotation_deg[0] as f64).to_radians().sin_cos();
    let (sy, cy) = (cam.rotation_deg[1] as f64).to_radians().sin_cos();
    let (sz, cz) = (cam.rotation_deg[2] as f64).to_radians().sin_cos();

    // R_c2w = Rz * Ry * Rx (matches tracking.rs euler_xyz_to_mat3)
    let r = [
        cy * cz,
        cz * sx * sy - cx * sz,
        cx * cz * sy + sx * sz,
        cy * sz,
        cx * cz + sx * sy * sz,
        cx * sy * sz - cz * sx,
        -sy,
        cy * sx,
        cx * cy,
    ];
    let dx = pos_3d[0] as f64 - cam.position[0] as f64;
    let dy = pos_3d[1] as f64 - cam.position[1] as f64;
    let dz = pos_3d[2] as f64 - cam.position[2] as f64;

    // R_w2c = R^T
    let xc = r[0] * dx + r[3] * dy + r[6] * dz;
    let yc = r[1] * dx + r[4] * dy + r[7] * dz;
    let zc = r[2] * dx + r[5] * dy + r[8] * dz;
    if zc <= 0.05 {
        return None;
    }
    let nx = 0.5 + f_norm_x * (xc / zc);
    let ny = 0.5 + f_norm_y * (yc / zc);
    if (0.0..=1.0).contains(&nx) && (0.0..=1.0).contains(&ny) {
        Some([nx as f32, ny as f32])
    } else {
        None
    }
}

fn spawn_comp_layer_at(sess: &mut EditorSession, name: &str, id_prefix: &str, kind: LayerKind, pos_xy: [f32; 2]) {
    let Some(cid) = sess
        .project
        .active_comp_id
        .clone()
        .or_else(|| sess.project.compositions.first().map(|c| c.id.clone()))
    else {
        sess.status_banner = format!("Cannot add {name}: no active composition");
        return;
    };
    let lid = format!("{id_prefix}_{}", sess.project.next_id);
    let out_tick = sess
        .project
        .find_comp(&cid)
        .map(|c| c.duration)
        .unwrap_or_else(|| Tick::from_seconds(10.0));
    let lyr = Layer {
        id: lid.clone(),
        name: name.into(),
        enabled: true,
        solo: false,
        locked: false,
        is_3d: false,
        parent_id: None,
        blend_mode: BlendMode::Normal,
        track_matte: TrackMatteMode::None,
        in_tick: Tick::ZERO,
        out_tick,
        start_offset: Tick::ZERO,
        motion_blur: false,
        kind,
        transform: AnimatedTransform::centered_at(pos_xy[0], pos_xy[1]),
        masks: Vec::new(),
        effects: Vec::new(),
        grade: ColorGrade::default(),
        trackers: Vec::new(),
        styles: LayerStyles::default(),
        puppet_pins: Vec::new(),
    };
    if sess.execute(Command::AddLayer { comp_id: cid, layer: lyr }).is_ok() {
        sess.selected_layer_id = Some(lid);
        sess.status_banner = format!("Added {name} at ({:.0}, {:.0})", pos_xy[0], pos_xy[1]);
    }
}

pub fn draw_preview_monitor(ui: &mut Ui, sess: &mut EditorSession, state: &mut ViewerState) {
    // Sync newest rendered frame + raw before frame only when pointer changes
    if let Some(frame) = &sess.latest_preview {
        let ptr = std::sync::Arc::as_ptr(frame) as usize;
        if ptr != state.last_rendered_ptr || state.preview_tex.is_none() {
            state.last_rendered_ptr = ptr;
            let img = pixel_buf_to_color_image(frame);
            if let Some(tex) = &mut state.preview_tex {
                tex.set(img, TextureOptions::LINEAR);
            } else {
                state.preview_tex =
                    Some(ui.ctx().load_texture("prism_preview", img, TextureOptions::LINEAR));
            }
        }
    }
    if let Some(before) = &sess.latest_before_preview {
        let ptr = std::sync::Arc::as_ptr(before) as usize;
        if ptr != state.last_before_ptr || state.before_tex.is_none() {
            state.last_before_ptr = ptr;
            let img = pixel_buf_to_color_image(before);
            if let Some(tex) = &mut state.before_tex {
                tex.set(img, TextureOptions::LINEAR);
            } else {
                state.before_tex =
                    Some(ui.ctx().load_texture("prism_preview_before", img, TextureOptions::LINEAR));
            }
        }
    }

    // Row 1: Workstation Tool Palette & Viewport Modes
    ui.horizontal_wrapped(|ui| {
        let tc = sess.project.fps.format_timecode(sess.project.playhead);
        ui.label(egui::RichText::new(tc).monospace().strong().color(ACCENT_CYAN));
        ui.separator();

        for (tool, lbl, tip) in [
            (ViewerTool::SelectTransform, "Select (V)", "Select & drag clip/layer position on screen"),
            (ViewerTool::RazorBlade, "Razor", "Click canvas to split clip at playhead"),
            (ViewerTool::TextTool, "Text", "Click canvas to place a Title/Text directly on screen"),
            (ViewerTool::RotoBrushFg, "Roto +", "Brush foreground subject to auto-remove background"),
            (ViewerTool::RotoBrushBg, "Roto -", "Brush background area to refine cutout"),
            (ViewerTool::MaskPen, "Mask (G)", "Click points to draw a Mask on clip or layer"),
            (ViewerTool::CameraOrbit, "3D Orbit", "Drag to orbit 3D camera / 3D layer rotation"),
            (ViewerTool::PanHand, "Hand (H)", "Pan viewport"),
        ] {
            if ui.selectable_label(state.tool == tool, lbl).on_hover_text(tip).clicked() {
                state.tool = tool;
            }
        }
        ui.menu_button("More Tools", |ui| {
            for (tool, lbl, tip) in [
                (ViewerTool::ShapeTool, "Shape Tool", "Click canvas to add a Shape"),
                (ViewerTool::PaintBrush, "Paint Brush", "Paint vector brush stroke"),
                (ViewerTool::CloneStamp, "Clone Stamp", "Paint vector clone stamp stroke"),
                (ViewerTool::PaintEraser, "Paint Eraser", "Erase vector paint strokes"),
                (ViewerTool::PlanarQuad, "Planar Tracker", "Drag 4-corner Planar Tracker quad"),
                (ViewerTool::PuppetPin, "Puppet Warp Pin", "Click to add or drag Puppet Warp pins"),
                (ViewerTool::PanBehind, "Anchor / Pan Behind", "Adjust layer anchor offset"),
                (ViewerTool::Zoom, "Zoom Tool (Z)", "Click to zoom in, right-click to zoom out"),
            ] {
                if ui.selectable_label(state.tool == tool, lbl).on_hover_text(tip).clicked() {
                    state.tool = tool;
                    ui.close();
                }
            }
        });
        if (state.zoom - 1.0).abs() > 0.01 || state.pan[0].abs() > 0.5 || state.pan[1].abs() > 0.5 {
            if ui.small_button("Fit").clicked() {
                state.zoom = 1.0;
                state.pan = [0.0, 0.0];
            }
        }

        ui.separator();
        ui.label("Qual:");
        for (lbl, q) in [("1/4", 0.25f32), ("1/2", 0.5), ("Full", 1.0)] {
            if ui.selectable_label((sess.quality_scale - q).abs() < 0.05, lbl).clicked() {
                sess.quality_scale = q;
                sess.request_preview_refresh();
            }
        }

        ui.separator();
        ui.checkbox(&mut sess.show_checkerboard_alpha, "Alpha");
        if ui.checkbox(&mut sess.render_guides, "Guides").changed() {
            sess.request_preview_refresh();
        }
        if ui.checkbox(&mut sess.split_before_after, "Split (F10)").changed() {
            sess.request_preview_refresh();
        }

        egui::ComboBox::from_id_salt("cam_view_combo")
            .width(96.0)
            .selected_text(format!("{:?}", sess.camera_view))
            .show_ui(ui, |ui| {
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

        ui.separator();
        if ui
            .small_button("Solve 3D Camera")
            .on_hover_text("Sample up to 5 frames and run classical 3D Camera Tracker (35mm)")
            .clicked()
        {
            run_camera_solve_for_session(sess);
        }
        if let Some(solve) = active_camera_solve(sess) {
            ui.checkbox(&mut state.show_camera_solve_overlay, "Track Pts");
            ui.label(
                egui::RichText::new(format!(
                    "{:.2} px err ({} pts)",
                    solve.avg_reproj_error_px,
                    solve.points.len()
                ))
                .monospace()
                .small()
                .color(ACCENT_GREEN),
            );
        }
    });

    // Contextual Tool Sub-Bar: Mask / Roto Brush / Planar Quad Controls
    if state.tool == ViewerTool::MaskPen && !state.draft_mask_pts.is_empty() {
        ui.horizontal_wrapped(|ui| {
            if ui.button(format!("Close Mask ({} pts)", state.draft_mask_pts.len())).clicked() {
                let verts: Vec<MaskVertex> = state
                    .draft_mask_pts
                    .iter()
                    .map(|&[x, y]| MaskVertex {
                        pos: MathVec2::new(x, y),
                        in_tangent: MathVec2::ZERO,
                        out_tangent: MathVec2::ZERO,
                    })
                    .collect();
                let mask = MaskPath {
                    id: format!("mask_{}", sess.project.next_id),
                    name: "Drawn Mask".into(),
                    enabled: true,
                    inverted: false,
                    mode: MaskMode::Add,
                    closed: true,
                    vertices: verts,
                    feather: 6.0,
                    opacity: 1.0,
                    expansion: 0.0,
                };
                let is_comp = matches!(
                    sess.active_tab,
                    prism_engine::WorkspaceTab::Motion | prism_engine::WorkspaceTab::Scene3D
                );
                if is_comp {
                    let (cid, lid) = active_comp_and_layer_ids(sess);
                    if let (Some(cid), Some(lid)) = (cid, lid) {
                        let _ = sess.execute(Command::AddMaskPath {
                            comp_id: cid,
                            layer_id: lid,
                            mask,
                        });
                        sess.status_banner = "Added Mask to active Motion layer".into();
                    }
                } else if let Some(sid) = sess.project.active_sequence_id.clone() {
                    let target_clip_id = active_target_entity_id(sess);
                    if let Some(cid) = target_clip_id {
                        let proj_mut = std::sync::Arc::make_mut(&mut sess.project);
                        proj_mut.next_id = proj_mut.next_id.saturating_add(1);
                        if let Some(seq) = proj_mut.find_sequence_mut(&sid) {
                            'outer: for trk in &mut seq.tracks {
                                for clp in &mut trk.clips {
                                    if clp.id == cid {
                                        clp.masks.push(mask.clone());
                                        break 'outer;
                                    }
                                }
                            }
                        }
                        sess.show_checkerboard_alpha = true;
                        sess.request_preview_refresh();
                        sess.status_banner = "Added Mask to active Timeline clip".into();
                    }
                }
                state.draft_mask_pts.clear();
            }
            if ui.button("Clear Points").clicked() {
                state.draft_mask_pts.clear();
            }
        });
    } else if matches!(state.tool, ViewerTool::RotoBrushFg | ViewerTool::RotoBrushBg) {
        if let Some(tid) = active_target_entity_id(sess) {
            let mut rdata = sess.project.roto_layers.get(&tid).cloned().unwrap_or_default();
            let mut rdirty = false;
            ui.horizontal_wrapped(|ui| {
                ui.label(egui::RichText::new("Roto Brush:").strong().color(ACCENT_GREEN));
                ui.add(egui::Slider::new(&mut state.roto_radius_px, 4.0..=48.0).text("Brush px"));
                rdirty |= ui.add(egui::Slider::new(&mut rdata.feather_px, 0.0..=24.0).text("Feather")).changed();
                rdirty |= ui.add(egui::Slider::new(&mut rdata.choker_px, -10.0..=10.0).text("Choker")).changed();
                rdirty |= ui.checkbox(&mut rdata.decontaminate_colors, "Decontam").changed();
                rdirty |= ui.checkbox(&mut rdata.invert_matte, "Invert").changed();
                if ui.small_button("Propagate +1f").clicked() && !rdata.strokes.is_empty() {
                    if let Some(cur) = sess.latest_preview.as_ref() {
                        let fps = sess.project.fps.as_f64().max(1.0);
                        let next_t = Tick::from_seconds(sess.project.playhead.to_seconds() + 1.0 / fps);
                        // Attempt optical flow stroke propagation using selected clip/layer source frame
                        let prop = propagate_roto_strokes(cur, cur, &rdata.strokes, next_t);
                        let f_idx = (next_t.to_seconds() * fps).round() as i64;
                        rdata.strokes = prop;
                        rdata.propagated_frames.push(f_idx);
                        let _ = sess.execute(Command::SetRotoLayerData {
                            target_id: tid.clone(),
                            data: rdata.clone(),
                        });
                        let _ = sess.execute(Command::SetPlayhead(next_t));
                    }
                }
                if ui.small_button("Undo Stroke").clicked() {
                    let _ = sess.execute(Command::UndoLastRotoStroke { target_id: tid.clone() });
                }
                if ui.small_button("Clear Roto").clicked() {
                    let mut clr = rdata.clone();
                    clr.strokes.clear();
                    let _ = sess.execute(Command::SetRotoLayerData {
                        target_id: tid.clone(),
                        data: clr,
                    });
                }
            });
            if rdirty {
                let _ = sess.execute_coalesced(
                    "roto_refine",
                    Command::SetRotoLayerData { target_id: tid, data: rdata },
                );
            }
        }
    } else if state.tool == ViewerTool::PlanarQuad {
        ui.horizontal_wrapped(|ui| {
            ui.label(egui::RichText::new("Planar 4-Point Quad:").strong().color(ACCENT_VIOLET));
            if ui.small_button("Reset Quad").clicked() {
                state.planar_quad = [[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]];
            }
            if ui.small_button("Track Forward 5f").clicked() {
                if let Some(tid) = active_target_entity_id(sess) {
                    if let Some(aid) = sess
                        .selected_asset_id
                        .clone()
                        .or_else(|| sess.project.assets.first().map(|a| a.id.clone()))
                    {
                        let fps = sess.project.fps.as_f64().max(1.0);
                        let base_t = sess.project.playhead.to_seconds();
                        let mut frames = Vec::new();
                        for fi in 0..5 {
                            if let Some(f) = sess.media_cache.fetch_frame(&aid, base_t + fi as f64 / fps, 320, 180) {
                                frames.push(f);
                            }
                        }
                        if frames.len() >= 2 {
                            let samples = track_planar_quad_sequence(&frames, 0, state.planar_quad, 20);
                            if let Some(last) = samples.values().last() {
                                state.planar_quad = last.corners;
                            }
                            let trk = PlanarTrackData {
                                id: format!("ptrk_{}", sess.project.next_id),
                                name: "Planar Surface 1".into(),
                                reference_frame: 0,
                                initial_quad: state.planar_quad,
                                search_radius_px: 20,
                                min_confidence: 0.4,
                                samples,
                                linked_target_id: Some(tid.clone()),
                            };
                            let _ = sess.execute(Command::RecordPlanarTrack { target_id: tid, track: trk });
                            sess.status_banner = format!("Tracked planar quad across {} frames", frames.len());
                        }
                    }
                }
            }
            if ui.small_button("Apply Corner Pin FX").clicked() {
                if let Some(tgt) = sess.selected_effect_target() {
                    let mut params = ParamMap::new();
                    params.insert("tl".into(), ParamValue::Vec2([state.planar_quad[0][0] as f64, state.planar_quad[0][1] as f64]));
                    params.insert("tr".into(), ParamValue::Vec2([state.planar_quad[1][0] as f64, state.planar_quad[1][1] as f64]));
                    params.insert("br".into(), ParamValue::Vec2([state.planar_quad[2][0] as f64, state.planar_quad[2][1] as f64]));
                    params.insert("bl".into(), ParamValue::Vec2([state.planar_quad[3][0] as f64, state.planar_quad[3][1] as f64]));
                    let inst = EffectInstance::new(
                        format!("fx_cpin_{}", sess.project.next_id),
                        "fx.distort.corner_pin",
                        "Planar Corner Pin",
                        params,
                    );
                    let _ = sess.execute(Command::AddEffect { target: tgt, effect: inst });
                }
            }
        });
    } else if matches!(
        state.tool,
        ViewerTool::PaintBrush | ViewerTool::CloneStamp | ViewerTool::PaintEraser
    ) {
        ui.horizontal_wrapped(|ui| {
            let lbl = match state.tool {
                ViewerTool::CloneStamp => "Clone Stamp:",
                ViewerTool::PaintEraser => "Paint Eraser:",
                _ => "Vector Brush:",
            };
            ui.label(egui::RichText::new(lbl).strong().color(ACCENT_AMBER));
            ui.add(egui::Slider::new(&mut state.paint_radius_px, 2.0..=64.0).text("Size px"));
            if state.tool == ViewerTool::PaintBrush {
                ui.color_edit_button_rgba_unmultiplied(&mut state.paint_color);
            } else if state.tool == ViewerTool::CloneStamp {
                ui.add(egui::DragValue::new(&mut state.paint_clone_offset[0]).speed(0.005).prefix("Offset X:"));
                ui.add(egui::DragValue::new(&mut state.paint_clone_offset[1]).speed(0.005).prefix("Y:"));
            }
            ui.checkbox(&mut state.paint_write_on, "Write-On");
            if ui.small_button("Clear Paint").clicked() {
                let (cid, lid) = active_comp_and_layer_ids(sess);
                if let (Some(comp_id), Some(layer_id)) = (cid, lid) {
                    let _ = sess.execute(Command::ClearPaintStrokes { comp_id, layer_id });
                } else {
                    sess.status_banner = "Select a composition layer to clear paint strokes".into();
                }
            }
        });
    } else if state.tool == ViewerTool::PuppetPin {
        let (cid, lid) = active_comp_and_layer_ids(sess);
        let pin_count = cid
            .as_deref()
            .and_then(|c| sess.project.find_comp(c))
            .and_then(|comp| lid.as_deref().and_then(|l| comp.layers.iter().find(|ly| ly.id == l)))
            .map(|l| l.puppet_pins.len())
            .unwrap_or(0);
        ui.horizontal_wrapped(|ui| {
            ui.label(egui::RichText::new("Puppet Warp:").strong().color(ACCENT_VIOLET));
            ui.label(format!("{pin_count} pins â€” click canvas to place pin, drag pin to warp"));
        });
    } else if matches!(
        state.tool,
        ViewerTool::ShapeTool | ViewerTool::TextTool | ViewerTool::PanBehind | ViewerTool::RazorBlade | ViewerTool::CameraOrbit
    ) {
        let hint = match state.tool {
            ViewerTool::ShapeTool => "Shape Tool: click anywhere on the canvas to place a Shape layer",
            ViewerTool::TextTool => "Text Tool: click anywhere on the canvas to place a Text layer",
            ViewerTool::PanBehind => "Pan Behind: drag on canvas to adjust active layer anchor/offset",
            ViewerTool::RazorBlade => "Razor Blade: click canvas to split timeline clip at playhead",
            ViewerTool::CameraOrbit => "Camera Orbit: drag on canvas to rotate 3D camera / active layer",
            _ => "",
        };
        ui.horizontal_wrapped(|ui| {
            ui.label(egui::RichText::new(hint).small().color(ACCENT_CYAN));
        });
    }

    // Transport Controls Bar
    ui.add_space(2.0);
    let seq_dur = sess
        .project
        .active_sequence_id
        .as_ref()
        .and_then(|id| sess.project.find_sequence(id))
        .map(|s| s.duration.to_seconds())
        .unwrap_or(5.0)
        .max(0.5);

    ui.horizontal(|ui| {
        if ui.button("|<").on_hover_text("Jump to Start (Home)").clicked() {
            let _ = sess.execute(Command::SetPlayhead(Tick::ZERO));
        }
        if ui.button("< 1f").on_hover_text("Step Back 1 Frame (Left)").clicked() {
            sess.step_frames(-1);
        }
        let play_txt = if sess.is_playing { "|| Pause" } else { "> Play" };
        if ui.button(egui::RichText::new(play_txt).strong()).clicked() {
            sess.toggle_play();
        }
        if ui.button("1f >").on_hover_text("Step Forward 1 Frame (Right)").clicked() {
            sess.step_frames(1);
        }
        if ui.button(">|").on_hover_text("Jump to End (End)").clicked() {
            let _ = sess.execute(Command::SetPlayhead(Tick::from_seconds(seq_dur - 0.04)));
        }

        let mut sec = sess.project.playhead.to_seconds();
        let slider = ui.add(
            egui::Slider::new(&mut sec, 0.0..=seq_dur)
                .text("Time (s)")
                .fixed_decimals(2),
        );
        if slider.changed() {
            sess.is_playing = false;
            let _ = sess.execute(Command::SetPlayhead(Tick::from_seconds(sec)));
        }
    });

    ui.separator();

    // Aspect-preserved zoomable viewport canvas
    let avail = ui.available_size();
    let canvas_w = avail.x.max(120.0);
    let canvas_h = avail.y.max(100.0);
    let (resp, painter) = ui.allocate_painter(EguiVec2::new(canvas_w, canvas_h), Sense::click_and_drag());
    painter.rect_filled(resp.rect, CornerRadius::same(4), Color32::from_rgb(10, 12, 16));

    // Wheel zoom when hovered
    if resp.hovered() {
        let scroll = ui.ctx().input(|i| i.smooth_scroll_delta.y);
        if scroll.abs() > 1.0 {
            let factor = if scroll > 0.0 { 1.1 } else { 0.9 };
            state.zoom = (state.zoom * factor).clamp(0.25, 6.0);
        }
    }

    // After Effects-style Right-Click Context Menu on Viewer Canvas
    if state.tool != ViewerTool::Zoom {
        resp.context_menu(|ui| {
            ui.label(egui::RichText::new("Viewer & Composition").strong().color(ACCENT_CYAN));
            ui.separator();
            if let Some(cid) = sess.project.active_comp_id.clone() {
                let (cx, cy, dur) = sess.project.find_comp(&cid)
                    .map(|c| (c.width as f32 * 0.5, c.height as f32 * 0.5, c.duration))
                    .unwrap_or((640.0, 360.0, Tick::from_seconds(10.0)));
                let next_n = sess.project.next_id;
                ui.menu_button("New Layer", |ui| {
                    if ui.button("Null Object (Ctrl+Alt+Shift+Y)").clicked() {
                        let lid = format!("lyr_null_{next_n}");
                        let lyr = Layer {
                            id: lid.clone(), name: "Null Object".into(), enabled: true, solo: false, locked: false, is_3d: true,
                            parent_id: None, blend_mode: BlendMode::Normal, track_matte: TrackMatteMode::None,
                            in_tick: Tick::ZERO, out_tick: dur, start_offset: Tick::ZERO, motion_blur: false,
                            kind: LayerKind::Null, transform: AnimatedTransform::centered_at(cx, cy),
                            masks: Vec::new(), effects: Vec::new(), grade: ColorGrade::default(),
                            trackers: Vec::new(), styles: LayerStyles::default(), puppet_pins: Vec::new(),
                        };
                        let _ = sess.execute(Command::AddLayer { comp_id: cid.clone(), layer: lyr });
                        sess.selected_layer_id = Some(lid);
                        ui.close();
                    }
                    if ui.button("3D Camera 35mm (Ctrl+Alt+Shift+C)").clicked() {
                        let lid = format!("lyr_cam_{next_n}");
                        let mut tf = AnimatedTransform::centered_at(cx, cy);
                        tf.position = prism_math::PropertyTrack::constant(prism_math::Vec3::new(cx as f64, cy as f64, -900.0));
                        let lyr = Layer {
                            id: lid.clone(), name: "3D Camera (35mm)".into(), enabled: true, solo: false, locked: false, is_3d: true,
                            parent_id: None, blend_mode: BlendMode::Normal, track_matte: TrackMatteMode::None,
                            in_tick: Tick::ZERO, out_tick: dur, start_offset: Tick::ZERO, motion_blur: false,
                            kind: LayerKind::Camera3D { fov_deg: 45.0, focal_length_mm: 35.0, depth_of_field: false, aperture: 2.8, focus_distance: 900.0 },
                            transform: tf, masks: Vec::new(), effects: Vec::new(), grade: ColorGrade::default(),
                            trackers: Vec::new(), styles: LayerStyles::default(), puppet_pins: Vec::new(),
                        };
                        let _ = sess.execute(Command::AddLayer { comp_id: cid.clone(), layer: lyr });
                        sess.selected_layer_id = Some(lid);
                        ui.close();
                    }
                    if ui.button("3D Light (Ctrl+Alt+Shift+L)").clicked() {
                        let lid = format!("lyr_lgt_{next_n}");
                        let lyr = Layer {
                            id: lid.clone(), name: "3D Key Light".into(), enabled: true, solo: false, locked: false, is_3d: true,
                            parent_id: None, blend_mode: BlendMode::Normal, track_matte: TrackMatteMode::None,
                            in_tick: Tick::ZERO, out_tick: dur, start_offset: Tick::ZERO, motion_blur: false,
                            kind: LayerKind::Light3D { kind: LightKind::Point, color: [1.0, 0.96, 0.9], intensity: 1.6, cone_angle_deg: 60.0, casts_shadows: true },
                            transform: AnimatedTransform::centered_at(cx + 220.0, cy - 180.0),
                            masks: Vec::new(), effects: Vec::new(), grade: ColorGrade::default(),
                            trackers: Vec::new(), styles: LayerStyles::default(), puppet_pins: Vec::new(),
                        };
                        let _ = sess.execute(Command::AddLayer { comp_id: cid.clone(), layer: lyr });
                        sess.selected_layer_id = Some(lid);
                        ui.close();
                    }
                    if ui.button("3D Cube Mesh").clicked() {
                        let lid = format!("lyr_cube_{next_n}");
                        let lyr = Layer {
                            id: lid.clone(), name: "3D Cube".into(), enabled: true, solo: false, locked: false, is_3d: true,
                            parent_id: None, blend_mode: BlendMode::Normal, track_matte: TrackMatteMode::None,
                            in_tick: Tick::ZERO, out_tick: dur, start_offset: Tick::ZERO, motion_blur: false,
                            kind: LayerKind::Mesh3D { primitive: Primitive3D::Cube, base_color: [0.22, 0.72, 1.0, 1.0], metallic: 0.5, roughness: 0.25, wireframe: false },
                            transform: AnimatedTransform::centered_at(cx, cy),
                            masks: Vec::new(), effects: Vec::new(), grade: ColorGrade::default(),
                            trackers: Vec::new(), styles: LayerStyles::default(), puppet_pins: Vec::new(),
                        };
                        let _ = sess.execute(Command::AddLayer { comp_id: cid.clone(), layer: lyr });
                        sess.selected_layer_id = Some(lid);
                        ui.close();
                    }
                    if ui.button("Text Layer (Ctrl+T)").clicked() {
                        let lid = format!("lyr_txt_{next_n}");
                        let lyr = Layer {
                            id: lid.clone(), name: "Title Layer".into(), enabled: true, solo: false, locked: false, is_3d: false,
                            parent_id: None, blend_mode: BlendMode::Normal, track_matte: TrackMatteMode::None,
                            in_tick: Tick::ZERO, out_tick: dur, start_offset: Tick::ZERO, motion_blur: false,
                            kind: LayerKind::Text(TextLayerSpec { text: "PrismCut Title".into(), ..Default::default() }),
                            transform: AnimatedTransform::centered_at(cx, cy),
                            masks: Vec::new(), effects: Vec::new(), grade: ColorGrade::default(),
                            trackers: Vec::new(), styles: LayerStyles::default(), puppet_pins: Vec::new(),
                        };
                        let _ = sess.execute(Command::AddLayer { comp_id: cid.clone(), layer: lyr });
                        sess.selected_layer_id = Some(lid);
                        ui.close();
                    }
                    if ui.button("Adjustment Layer (Ctrl+Alt+Y)").clicked() {
                        let lid = format!("lyr_adj_{next_n}");
                        let lyr = Layer {
                            id: lid.clone(), name: "Adjustment Layer".into(), enabled: true, solo: false, locked: false, is_3d: false,
                            parent_id: None, blend_mode: BlendMode::Normal, track_matte: TrackMatteMode::None,
                            in_tick: Tick::ZERO, out_tick: dur, start_offset: Tick::ZERO, motion_blur: false,
                            kind: LayerKind::Adjustment, transform: AnimatedTransform::centered_at(cx, cy),
                            masks: Vec::new(), effects: Vec::new(), grade: ColorGrade::default(),
                            trackers: Vec::new(), styles: LayerStyles::default(), puppet_pins: Vec::new(),
                        };
                        let _ = sess.execute(Command::AddLayer { comp_id: cid, layer: lyr });
                        sess.selected_layer_id = Some(lid);
                        ui.close();
                    }
                });
            }
            ui.menu_button("3D Camera View", |ui| {
                for (preset, lbl) in [
                    (prism_render::CameraViewPreset::ActiveCamera, "Active Camera"),
                    (prism_render::CameraViewPreset::Perspective, "Custom Perspective"),
                    (prism_render::CameraViewPreset::Front, "Front View"),
                    (prism_render::CameraViewPreset::Top, "Top View"),
                    (prism_render::CameraViewPreset::Left, "Left View"),
                ] {
                    if ui.selectable_label(sess.camera_view == preset, lbl).clicked() {
                        sess.camera_view = preset;
                        sess.request_preview_refresh();
                        ui.close();
                    }
                }
            });
            ui.separator();
            if ui.button(if sess.wireframe_3d { "Disable 3D Wireframe" } else { "Enable 3D Wireframe" }).clicked() {
                sess.wireframe_3d = !sess.wireframe_3d;
                sess.request_preview_refresh();
                ui.close();
            }
            if ui.button(if sess.render_guides { "Hide Guides" } else { "Show Guides" }).clicked() {
                sess.render_guides = !sess.render_guides;
                sess.request_preview_refresh();
                ui.close();
            }
            if ui.button("Toggle Split Before/After (F10)").clicked() {
                sess.split_before_after = !sess.split_before_after;
                sess.request_preview_refresh();
                ui.close();
            }
            if ui.button("Reset Zoom & Pan").clicked() {
                state.zoom = 1.0;
                state.pan = [0.0, 0.0];
                ui.close();
            }
        });
    }

    let comp_w = sess.project.width.max(1) as f32;
    let comp_h = sess.project.height.max(1) as f32;
    let aspect = comp_w / comp_h;
    let fit_w = (canvas_w - 16.0).min((canvas_h - 16.0) * aspect).max(32.0) * state.zoom;
    let fit_h = (fit_w / aspect).max(32.0);
    let center = pos2(resp.rect.center().x + state.pan[0], resp.rect.center().y + state.pan[1]);
    let img_rect = Rect::from_center_size(center, EguiVec2::new(fit_w, fit_h));

    let cpainter = painter.with_clip_rect(resp.rect);
    if sess.show_checkerboard_alpha {
        paint_checkerboard(&cpainter, img_rect);
    }

    if let Some(tex) = &state.preview_tex {
        if sess.split_before_after {
            let split_ratio = sess.split_ratio.clamp(0.05, 0.95);
            let split_x = img_rect.left() + img_rect.width() * split_ratio;
            let right_rect = Rect::from_min_max(pos2(split_x, img_rect.top()), img_rect.max);
            let left_rect = Rect::from_min_max(img_rect.min, pos2(split_x, img_rect.bottom()));

            let before_tex_id = state.before_tex.as_ref().map(|t| t.id()).unwrap_or_else(|| tex.id());
            cpainter.image(
                before_tex_id,
                left_rect,
                Rect::from_min_max(pos2(0.0, 0.0), pos2(split_ratio, 1.0)),
                Color32::WHITE,
            );
            cpainter.image(
                tex.id(),
                right_rect,
                Rect::from_min_max(pos2(split_ratio, 0.0), pos2(1.0, 1.0)),
                Color32::WHITE,
            );
            cpainter.line_segment(
                [pos2(split_x, img_rect.top()), pos2(split_x, img_rect.bottom())],
                Stroke::new(2.0, ACCENT_AMBER),
            );
            cpainter.circle_filled(pos2(split_x, img_rect.center().y), 6.0, ACCENT_AMBER);
            cpainter.text(
                pos2(img_rect.left() + 8.0, img_rect.top() + 8.0),
                egui::Align2::LEFT_TOP,
                "BEFORE (ORIGINAL)",
                egui::FontId::proportional(11.0),
                ACCENT_AMBER,
            );
            cpainter.text(
                pos2(img_rect.right() - 8.0, img_rect.top() + 8.0),
                egui::Align2::RIGHT_TOP,
                "AFTER (FX + COLOR)",
                egui::FontId::proportional(11.0),
                ACCENT_CYAN,
            );
        } else {
            cpainter.image(
                tex.id(),
                img_rect,
                Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
                Color32::WHITE,
            );
        }
    }

    cpainter.rect_stroke(
        img_rect,
        CornerRadius::ZERO,
        Stroke::new(1.0, Color32::from_rgb(56, 65, 82)),
        egui::StrokeKind::Inside,
    );

    // Paint persisted Roto Brush strokes overlay if enabled on target
    if matches!(state.tool, ViewerTool::RotoBrushFg | ViewerTool::RotoBrushBg) {
        if let Some(tid) = active_target_entity_id(sess) {
            if let Some(rdata) = sess.project.roto_layers.get(&tid) {
                for st in &rdata.strokes {
                    let col = match st.kind {
                        RotoBrushKind::Foreground => ACCENT_GREEN,
                        RotoBrushKind::Background => ACCENT_RED,
                        RotoBrushKind::RefineEdge => ACCENT_AMBER,
                    };
                    let spts: Vec<Pos2> = st
                        .points
                        .iter()
                        .map(|&[nx, ny]| {
                            pos2(img_rect.left() + nx * img_rect.width(), img_rect.top() + ny * img_rect.height())
                        })
                        .collect();
                    for w in spts.windows(2) {
                        cpainter.line_segment([w[0], w[1]], Stroke::new(2.5, col));
                    }
                    for p in spts {
                        cpainter.circle_filled(p, 2.5, col);
                    }
                }
            }
        }
    }

    // Solved 3D Camera feature crosses overlay
    if state.show_camera_solve_overlay {
        if let Some(solve) = active_camera_solve(sess) {
            if !solve.frames.is_empty() {
                let frame_idx = (sess.project.playhead.to_seconds() * sess.project.fps.as_f64())
                    .round()
                    .max(0.0) as u32;
                let cam = solve
                    .frames
                    .iter()
                    .min_by_key(|f| f.frame_idx.abs_diff(frame_idx))
                    .unwrap_or(&solve.frames[0]);
                let aspect = (comp_w / comp_h).max(0.1) as f64;
                for pt in &solve.points {
                    if let Some([nx, ny]) = project_solved_point_to_norm(pt.pos_3d, cam, aspect) {
                        let p = pos2(
                            img_rect.left() + nx * img_rect.width(),
                            img_rect.top() + ny * img_rect.height(),
                        );
                        let arm = 5.0;
                        cpainter.line_segment(
                            [pos2(p.x - arm, p.y), pos2(p.x + arm, p.y)],
                            Stroke::new(1.5, ACCENT_CYAN),
                        );
                        cpainter.line_segment(
                            [pos2(p.x, p.y - arm), pos2(p.x, p.y + arm)],
                            Stroke::new(1.5, ACCENT_CYAN),
                        );
                        cpainter.circle_filled(p, 1.5, ACCENT_AMBER);
                    }
                }
                let badge = format!(
                    "3D Solve: {} pts | Avg Error: {:.2} px",
                    solve.points.len(),
                    solve.avg_reproj_error_px
                );
                cpainter.text(
                    pos2(img_rect.left() + 8.0, img_rect.bottom() - 8.0),
                    egui::Align2::LEFT_BOTTOM,
                    badge,
                    egui::FontId::proportional(11.0),
                    ACCENT_GREEN,
                );
            }
        }
    }

    // Tool interactions inside viewport
    match state.tool {
        ViewerTool::ShapeTool => {
            if resp.clicked() {
                if let Some(pos) = resp.interact_pointer_pos() {
                    let nx = ((pos.x - img_rect.left()) / img_rect.width()).clamp(0.0, 1.0);
                    let ny = ((pos.y - img_rect.top()) / img_rect.height()).clamp(0.0, 1.0);
                    if !matches!(sess.active_tab, prism_engine::WorkspaceTab::Motion | prism_engine::WorkspaceTab::Scene3D) {
                        sess.active_tab = prism_engine::WorkspaceTab::Motion;
                    }
                    spawn_comp_layer_at(
                        sess,
                        "Shape Layer",
                        "lyr_shp",
                        LayerKind::Shape(ShapeLayerSpec::default()),
                        [nx * comp_w, ny * comp_h],
                    );
                }
            }
        }
        ViewerTool::TextTool => {
            if resp.clicked() {
                if let Some(pos) = resp.interact_pointer_pos() {
                    let nx = ((pos.x - img_rect.left()) / img_rect.width()).clamp(0.0, 1.0);
                    let ny = ((pos.y - img_rect.top()) / img_rect.height()).clamp(0.0, 1.0);
                    let mut spec = TextLayerSpec::default();
                    spec.text = "New Title".into();
                    if matches!(sess.active_tab, prism_engine::WorkspaceTab::Motion | prism_engine::WorkspaceTab::Scene3D) {
                        spawn_comp_layer_at(
                            sess,
                            "Text Layer",
                            "lyr_txt",
                            LayerKind::Text(spec),
                            [nx * comp_w, ny * comp_h],
                        );
                    } else if let Some(sid) = sess.project.active_sequence_id.clone() {
                        if let Some(v_tid) = sess.project.find_sequence(&sid)
                            .and_then(|seq| seq.tracks.iter().find(|t| t.kind == TrackKind::Video))
                            .map(|t| t.id.clone())
                        {
                            let cid = format!("clp_txt_{}", sess.project.next_id);
                            let clip = TimelineClip {
                                id: cid.clone(),
                                name: "New Title".into(),
                                source: ClipSource::Title(spec),
                                timeline_start: sess.project.playhead,
                                timeline_duration: Tick::from_seconds(4.0),
                                source_in: Tick::ZERO,
                                speed: 1.0,
                                enabled: true,
                                locked: false,
                                opacity: 1.0,
                                blend_mode: BlendMode::Normal,
                                transform: AnimatedTransform::centered_at(nx * comp_w, ny * comp_h),
                                effects: Vec::new(),
                                grade: ColorGrade::default(),
                                audio_gain_db: 0.0,
                                audio_pan: 0.0,
                                audio_mute: false,
                                audio_fade_in: Tick::ZERO,
                                audio_fade_out: Tick::ZERO,
                                linked_clip_id: None,
                                reverse: false,
                                freeze_frame_tick: None,
                                masks: Vec::new(),
                                track_matte: TrackMatteMode::None,
                                styles: LayerStyles::default(),
                            };
                            let _ = sess.execute(Command::AddTimelineClip {
                                sequence_id: sid,
                                track_id: v_tid.clone(),
                                clip,
                            });
                            sess.selected_clip = Some((v_tid, cid));
                            sess.status_banner = format!("Placed Title on Timeline at ({:.0}, {:.0})", nx * comp_w, ny * comp_h);
                        }
                    }
                }
            }
        }
        ViewerTool::PaintBrush | ViewerTool::CloneStamp | ViewerTool::PaintEraser => {
            if resp.dragged() || resp.clicked() {
                if let Some(pos) = resp.interact_pointer_pos() {
                    let nx = ((pos.x - img_rect.left()) / img_rect.width()).clamp(0.0, 1.0);
                    let ny = ((pos.y - img_rect.top()) / img_rect.height()).clamp(0.0, 1.0);
                    if state
                        .paint_draft_pts
                        .last()
                        .is_none_or(|p| (p[0] - nx).hypot(p[1] - ny) > 0.004)
                    {
                        state.paint_draft_pts.push([nx, ny]);
                    }
                }
            }
            let live_col = match state.tool {
                ViewerTool::CloneStamp => ACCENT_CYAN,
                ViewerTool::PaintEraser => ACCENT_RED,
                _ => Color32::from_rgba_unmultiplied(
                    (state.paint_color[0] * 255.0) as u8,
                    (state.paint_color[1] * 255.0) as u8,
                    (state.paint_color[2] * 255.0) as u8,
                    220,
                ),
            };
            let dpts: Vec<Pos2> = state
                .paint_draft_pts
                .iter()
                .map(|&[nx, ny]| {
                    pos2(
                        img_rect.left() + nx * img_rect.width(),
                        img_rect.top() + ny * img_rect.height(),
                    )
                })
                .collect();
            for w in dpts.windows(2) {
                cpainter.line_segment([w[0], w[1]], Stroke::new(3.0, live_col));
            }
            if (resp.drag_stopped() || resp.clicked()) && !state.paint_draft_pts.is_empty() {
                let (cid, lid) = active_comp_and_layer_ids(sess);
                if let (Some(comp_id), Some(layer_id)) = (cid, lid) {
                    let pts: Vec<PaintStrokePoint> = std::mem::take(&mut state.paint_draft_pts)
                        .into_iter()
                        .map(|pos| PaintStrokePoint { pos, pressure: 1.0 })
                        .collect();
                    let mode = match state.tool {
                        ViewerTool::CloneStamp => PaintBrushMode::Clone,
                        ViewerTool::PaintEraser => PaintBrushMode::Eraser,
                        _ => PaintBrushMode::Brush,
                    };
                    let stroke = PaintStroke {
                        id: format!("pst_{}", sess.project.next_id),
                        mode,
                        points: pts,
                        radius_px: state.paint_radius_px,
                        hardness: 0.8,
                        color: state.paint_color,
                        opacity: 1.0,
                        clone_offset: state.paint_clone_offset,
                        clone_time_offset_sec: 0.0,
                        write_on: state.paint_write_on,
                    };
                    let _ = sess.execute(Command::AddPaintStroke {
                        comp_id,
                        layer_id,
                        stroke,
                    });
                } else {
                    state.paint_draft_pts.clear();
                    sess.status_banner = "Select a composition and layer before painting".into();
                }
            }
        }
        ViewerTool::PuppetPin => {
            let (cid, lid) = active_comp_and_layer_ids(sess);
            if let (Some(comp_id), Some(layer_id)) = (cid, lid) {
                let pins = sess
                    .project
                    .find_comp(&comp_id)
                    .and_then(|c| c.layers.iter().find(|l| l.id == layer_id))
                    .map(|l| l.puppet_pins.clone())
                    .unwrap_or_default();

                let to_screen = |pt: [f64; 2]| -> Pos2 {
                    pos2(
                        img_rect.left() + (pt[0] as f32 / comp_w) * img_rect.width(),
                        img_rect.top() + (pt[1] as f32 / comp_h) * img_rect.height(),
                    )
                };
                for pin in &pins {
                    let rs = to_screen(pin.rest_pos);
                    let ds = to_screen(pin.deformed_pos);
                    cpainter.line_segment([rs, ds], Stroke::new(1.5, ACCENT_VIOLET));
                    cpainter.circle_stroke(rs, 4.0, Stroke::new(1.2, Color32::GRAY));
                    cpainter.circle_filled(ds, 5.5, ACCENT_AMBER);
                }

                if resp.drag_started() {
                    if let Some(pos) = resp.interact_pointer_pos() {
                        let best = pins
                            .iter()
                            .map(|p| (p.id.clone(), to_screen(p.deformed_pos).distance(pos)))
                            .min_by(|a, b| a.1.total_cmp(&b.1));
                        if let Some((pid, dist)) = best {
                            if dist < 24.0 {
                                state.active_puppet_pin_id = Some(pid);
                            }
                        }
                    }
                }
                if resp.clicked() && state.active_puppet_pin_id.is_none() {
                    if let Some(pos) = resp.interact_pointer_pos() {
                        let near = pins.iter().any(|p| to_screen(p.deformed_pos).distance(pos) < 18.0);
                        if !near {
                            let nx = ((pos.x - img_rect.left()) / img_rect.width()).clamp(0.0, 1.0) as f64;
                            let ny = ((pos.y - img_rect.top()) / img_rect.height()).clamp(0.0, 1.0) as f64;
                            let px = nx * comp_w as f64;
                            let py = ny * comp_h as f64;
                            let pin_id = format!("pin_{}", sess.project.next_id);
                            let pin = PuppetPin {
                                id: pin_id.clone(),
                                name: format!("Pin {}", pins.len() + 1),
                                rest_pos: [px, py],
                                deformed_pos: [px, py],
                                stiffness: 1.0,
                            };
                            if sess
                                .execute(Command::UpdatePuppetPin {
                                    comp_id: comp_id.clone(),
                                    layer_id: layer_id.clone(),
                                    pin,
                                })
                                .is_ok()
                            {
                                state.active_puppet_pin_id = Some(pin_id);
                            }
                        }
                    }
                }
                if resp.dragged() {
                    if let (Some(pid), Some(pos)) = (&state.active_puppet_pin_id, resp.interact_pointer_pos()) {
                        if let Some(mut pin) = pins.iter().find(|p| p.id == *pid).cloned() {
                            let nx = ((pos.x - img_rect.left()) / img_rect.width()).clamp(0.0, 1.0) as f64;
                            let ny = ((pos.y - img_rect.top()) / img_rect.height()).clamp(0.0, 1.0) as f64;
                            pin.deformed_pos = [nx * comp_w as f64, ny * comp_h as f64];
                            let _ = sess.execute_coalesced(
                                "puppet_pin_drag",
                                Command::UpdatePuppetPin {
                                    comp_id,
                                    layer_id,
                                    pin,
                                },
                            );
                        }
                    }
                }
                if resp.drag_stopped() {
                    state.active_puppet_pin_id = None;
                }
            }
        }
        ViewerTool::PanBehind => {
            let (cid, lid) = active_comp_and_layer_ids(sess);
            if let (Some(comp_id), Some(layer_id)) = (cid, lid) {
                if let Some(lyr) = sess
                    .project
                    .find_comp(&comp_id)
                    .and_then(|c| c.layers.iter().find(|l| l.id == layer_id))
                    .cloned()
                {
                    let tf = lyr.transform.evaluate(sess.project.playhead);
                    let ax = img_rect.left() + (tf.position.x as f32 / comp_w) * img_rect.width();
                    let ay = img_rect.top() + (tf.position.y as f32 / comp_h) * img_rect.height();
                    let ap = pos2(ax, ay);
                    cpainter.circle_stroke(ap, 8.0, Stroke::new(1.5, ACCENT_AMBER));
                    cpainter.line_segment([pos2(ap.x - 12.0, ap.y), pos2(ap.x + 12.0, ap.y)], Stroke::new(1.5, ACCENT_AMBER));
                    cpainter.line_segment([pos2(ap.x, ap.y - 12.0), pos2(ap.x, ap.y + 12.0)], Stroke::new(1.5, ACCENT_AMBER));

                    if resp.dragged() {
                        let delta = resp.drag_delta();
                        let sx = comp_w / img_rect.width();
                        let sy = comp_h / img_rect.height();
                        let new_pos = prism_math::Vec3::new(
                            tf.position.x - delta.x as f64 * sx as f64,
                            tf.position.y - delta.y as f64 * sy as f64,
                            tf.position.z,
                        );
                        let _ = sess.execute_coalesced(
                            "viewer_pan_behind",
                            Command::UpdateLayerTransform {
                                comp_id,
                                layer_id,
                                position: new_pos,
                                scale: tf.scale_pct,
                                rotation_deg: prism_math::Vec3::new(
                                    tf.rotation_x_deg,
                                    tf.rotation_y_deg,
                                    tf.rotation_z_deg,
                                ),
                                opacity: tf.opacity_pct,
                            },
                        );
                    }
                }
            }
        }
        ViewerTool::CameraOrbit => {
            if resp.dragged() {
                if let Some(comp_id) = sess
                    .project
                    .active_comp_id
                    .clone()
                    .or_else(|| sess.project.compositions.first().map(|c| c.id.clone()))
                {
                    if let Some(comp) = sess.project.find_comp(&comp_id) {
                        let target_layer = sess
                            .selected_layer_id
                            .as_ref()
                            .and_then(|lid| comp.layers.iter().find(|l| l.id == *lid))
                            .or_else(|| {
                                comp.layers
                                    .iter()
                                    .find(|l| matches!(l.kind, LayerKind::Camera3D { .. }))
                            })
                            .or_else(|| comp.layers.first())
                            .cloned();
                        if let Some(lyr) = target_layer {
                            let delta = resp.drag_delta();
                            let tf = lyr.transform.evaluate(sess.project.playhead);
                            let new_rot = prism_math::Vec3::new(
                                tf.rotation_x_deg - delta.y as f64 * 0.4,
                                tf.rotation_y_deg + delta.x as f64 * 0.4,
                                tf.rotation_z_deg,
                            );
                            let _ = sess.execute_coalesced(
                                "viewer_camera_orbit",
                                Command::UpdateLayerTransform {
                                    comp_id,
                                    layer_id: lyr.id,
                                    position: tf.position,
                                    scale: tf.scale_pct,
                                    rotation_deg: new_rot,
                                    opacity: tf.opacity_pct,
                                },
                            );
                        }
                    }
                }
            }
        }
        ViewerTool::RazorBlade => {
            if resp.hovered() {
                if let Some(pos) = resp.hover_pos() {
                    let x = pos.x.clamp(img_rect.left(), img_rect.right());
                    cpainter.line_segment(
                        [pos2(x, img_rect.top()), pos2(x, img_rect.bottom())],
                        Stroke::new(1.5, ACCENT_RED),
                    );
                }
            }
            if resp.clicked() {
                if let Some(sid) = sess.project.active_sequence_id.clone() {
                    let playhead = sess.project.playhead;
                    let target = sess.project.find_sequence(&sid).and_then(|seq| {
                        if let Some((tid, cid)) = &sess.selected_clip {
                            if let Some(trk) = seq.tracks.iter().find(|t| t.id == *tid && !t.locked) {
                                if let Some(clp) = trk.clips.iter().find(|c| c.id == *cid) {
                                    let end = Tick(clp.timeline_start.0 + clp.timeline_duration.0);
                                    if playhead > clp.timeline_start && playhead < end {
                                        return Some((tid.clone(), cid.clone()));
                                    }
                                }
                            }
                        }
                        for trk in &seq.tracks {
                            if trk.locked {
                                continue;
                            }
                            for clp in &trk.clips {
                                let end = Tick(clp.timeline_start.0 + clp.timeline_duration.0);
                                if playhead > clp.timeline_start && playhead < end {
                                    return Some((trk.id.clone(), clp.id.clone()));
                                }
                            }
                        }
                        None
                    });
                    if let Some((track_id, clip_id)) = target {
                        let _ = sess.execute(Command::SplitClipAt {
                            sequence_id: sid,
                            track_id,
                            clip_id,
                            split_tick: playhead,
                        });
                    } else {
                        sess.status_banner = "Razor: place playhead inside an unlocked clip to split".into();
                    }
                }
            }
        }
        ViewerTool::MaskPen => {
            if resp.clicked() {
                if let Some(pos) = resp.interact_pointer_pos() {
                    let nx = ((pos.x - img_rect.left()) / img_rect.width()).clamp(0.0, 1.0) as f64;
                    let ny = ((pos.y - img_rect.top()) / img_rect.height()).clamp(0.0, 1.0) as f64;
                    state.draft_mask_pts.push([nx, ny]);
                }
            }
            let pts: Vec<Pos2> = state
                .draft_mask_pts
                .iter()
                .map(|&[nx, ny]| {
                    pos2(
                        img_rect.left() + nx as f32 * img_rect.width(),
                        img_rect.top() + ny as f32 * img_rect.height(),
                    )
                })
                .collect();
            for w in pts.windows(2) {
                cpainter.line_segment([w[0], w[1]], Stroke::new(2.0, ACCENT_VIOLET));
            }
            for p in pts {
                cpainter.circle_filled(p, 4.5, ACCENT_CYAN);
            }
        }
        ViewerTool::RotoBrushFg | ViewerTool::RotoBrushBg => {
            if resp.dragged() || resp.clicked() {
                if let Some(pos) = resp.interact_pointer_pos() {
                    let nx = ((pos.x - img_rect.left()) / img_rect.width()).clamp(0.0, 1.0);
                    let ny = ((pos.y - img_rect.top()) / img_rect.height()).clamp(0.0, 1.0);
                    if state.roto_draft_pts.last().is_none_or(|p| (p[0] - nx).hypot(p[1] - ny) > 0.008) {
                        state.roto_draft_pts.push([nx, ny]);
                    }
                }
            }
            let live_col = if state.tool == ViewerTool::RotoBrushFg { ACCENT_GREEN } else { ACCENT_RED };
            let dpts: Vec<Pos2> = state
                .roto_draft_pts
                .iter()
                .map(|&[nx, ny]| {
                    pos2(img_rect.left() + nx * img_rect.width(), img_rect.top() + ny * img_rect.height())
                })
                .collect();
            for w in dpts.windows(2) {
                cpainter.line_segment([w[0], w[1]], Stroke::new(3.0, live_col));
            }
            if (resp.drag_stopped() || resp.clicked()) && !state.roto_draft_pts.is_empty() {
                if let Some(tid) = active_target_entity_id(sess) {
                    let pts = std::mem::take(&mut state.roto_draft_pts);
                    let stroke = RotoStroke {
                        id: format!("rst_{}", sess.project.next_id),
                        kind: if state.tool == ViewerTool::RotoBrushFg {
                            RotoBrushKind::Foreground
                        } else {
                            RotoBrushKind::Background
                        },
                        frame_tick: sess.project.playhead,
                        radius_px: state.roto_radius_px,
                        points: pts,
                    };
                    sess.show_checkerboard_alpha = true;
                    let _ = sess.execute(Command::AddRotoStroke { target_id: tid, stroke });
                    sess.status_banner = "Roto Brush matte updated (background removed — drag Roto - to refine)".into();
                } else {
                    state.roto_draft_pts.clear();
                }
            }
        }
        ViewerTool::PlanarQuad => {
            let mut spts = [Pos2::ZERO; 4];
            for (i, &c) in state.planar_quad.iter().enumerate() {
                spts[i] = pos2(
                    img_rect.left() + c[0] * img_rect.width(),
                    img_rect.top() + c[1] * img_rect.height(),
                );
            }
            for i in 0..4 {
                cpainter.line_segment([spts[i], spts[(i + 1) % 4]], Stroke::new(2.0, ACCENT_GREEN));
            }
            for (i, sp) in spts.iter().enumerate() {
                cpainter.circle_filled(*sp, 6.0, ACCENT_VIOLET);
                cpainter.text(pos2(sp.x + 8.0, sp.y - 8.0), egui::Align2::LEFT_BOTTOM, format!("{}", i + 1), egui::FontId::proportional(10.0), Color32::WHITE);
            }
            if resp.drag_started() {
                if let Some(pos) = resp.interact_pointer_pos() {
                    let mut best = 0;
                    let mut bd = f32::MAX;
                    for (i, sp) in spts.iter().enumerate() {
                        let d = sp.distance(pos);
                        if d < bd {
                            bd = d;
                            best = i;
                        }
                    }
                    if bd < 32.0 {
                        state.planar_drag_corner = Some(best);
                    }
                }
            }
            if resp.dragged() {
                if let (Some(idx), Some(pos)) = (state.planar_drag_corner, resp.interact_pointer_pos()) {
                    state.planar_quad[idx] = [
                        ((pos.x - img_rect.left()) / img_rect.width()).clamp(0.0, 1.0),
                        ((pos.y - img_rect.top()) / img_rect.height()).clamp(0.0, 1.0),
                    ];
                }
            }
            if resp.drag_stopped() {
                state.planar_drag_corner = None;
            }
        }
        ViewerTool::PanHand => {
            if resp.dragged() {
                let d = resp.drag_delta();
                state.pan[0] += d.x;
                state.pan[1] += d.y;
            }
        }
        ViewerTool::Zoom => {
            if resp.clicked() {
                state.zoom = (state.zoom * 1.25).clamp(0.25, 6.0);
            } else if resp.secondary_clicked() {
                state.zoom = (state.zoom / 1.25).clamp(0.25, 6.0);
            }
        }
        ViewerTool::SelectTransform => {
            if sess.split_before_after && resp.dragged() {
                if let Some(pos) = resp.interact_pointer_pos() {
                    sess.split_ratio = ((pos.x - img_rect.left()) / img_rect.width()).clamp(0.05, 0.95);
                }
            } else if resp.dragged() {
                let is_comp = matches!(
                    sess.active_tab,
                    prism_engine::WorkspaceTab::Motion | prism_engine::WorkspaceTab::Scene3D
                );
                if !is_comp {
                    if let (Some(sid), Some(clip_id)) = (sess.project.active_sequence_id.clone(), active_target_entity_id(sess)) {
                        let delta = resp.drag_delta();
                        let sx = comp_w / img_rect.width();
                        let sy = comp_h / img_rect.height();
                        let ph = sess.project.playhead;
                        let proj_mut = std::sync::Arc::make_mut(&mut sess.project);
                        if let Some(seq) = proj_mut.find_sequence_mut(&sid) {
                            'clip_move: for trk in &mut seq.tracks {
                                for clp in &mut trk.clips {
                                    if clp.id == clip_id && !clp.locked && !trk.locked {
                                        let tf = clp.transform.evaluate(ph);
                                        clp.transform.position = prism_math::PropertyTrack::constant(
                                            prism_math::Vec3::new(
                                                tf.position.x + delta.x as f64 * sx as f64,
                                                tf.position.y + delta.y as f64 * sy as f64,
                                                tf.position.z,
                                            ),
                                        );
                                        break 'clip_move;
                                    }
                                }
                            }
                        }
                        sess.request_preview_refresh();
                    }
                } else if let (Some(cid), Some(lid)) = (&sess.project.active_comp_id.clone(), &sess.selected_layer_id.clone()) {
                    if let Some(comp) = sess.project.find_comp(cid) {
                        if let Some(lyr) = comp.layers.iter().find(|l| l.id == *lid) {
                            let delta = resp.drag_delta();
                            let sx = comp_w / img_rect.width();
                            let sy = comp_h / img_rect.height();
                            let tf = lyr.transform.evaluate(sess.project.playhead);
                            let new_pos = prism_math::Vec3::new(
                                tf.position.x + delta.x as f64 * sx as f64,
                                tf.position.y + delta.y as f64 * sy as f64,
                                tf.position.z,
                            );
                            let _ = sess.execute_coalesced(
                                "viewer_move",
                                Command::UpdateLayerTransform {
                                    comp_id: cid.clone(),
                                    layer_id: lid.clone(),
                                    position: new_pos,
                                    scale: tf.scale_pct,
                                    rotation_deg: prism_math::Vec3::new(
                                        tf.rotation_x_deg,
                                        tf.rotation_y_deg,
                                        tf.rotation_z_deg,
                                    ),
                                    opacity: tf.opacity_pct,
                                },
                            );
                        }
                    }
                }
            }
        }
    }
}

/// Interactive Source Monitor: In/Out Marking + 3-Point Insert / Overwrite Editing.
pub fn draw_source_monitor(ui: &mut Ui, sess: &mut EditorSession, state: &mut ViewerState) {
    let Some(aid) = sess.source_asset_id.clone() else {
        ui.vertical_centered(|ui| {
            ui.add_space(24.0);
            ui.label(egui::RichText::new("Source Monitor").strong().size(15.0));
            ui.label("Click 'Load in Source' on any media asset in Media Pool to mark In/Out points and Insert/Overwrite into the timeline.");
        });
        return;
    };

    let Some(asset) = sess.project.find_asset(&aid).cloned() else {
        return;
    };
    let dur_s = asset.duration.to_seconds().max(0.5);

    if let Some(frame) = &sess.source_preview {
        let ptr = std::sync::Arc::as_ptr(frame) as usize;
        if ptr != state.last_source_ptr || state.source_tex.is_none() {
            state.last_source_ptr = ptr;
            let img = pixel_buf_to_color_image(frame);
            if let Some(tex) = &mut state.source_tex {
                tex.set(img, TextureOptions::LINEAR);
            } else {
                state.source_tex = Some(ui.ctx().load_texture("prism_source_preview", img, TextureOptions::LINEAR));
            }
        }
    }

    let in_s = sess.source_in_tick.to_seconds();
    let out_s = sess.source_out_tick.map(|t| t.to_seconds()).unwrap_or(dur_s).max(in_s + 0.1);

    ui.horizontal_wrapped(|ui| {
        ui.label(egui::RichText::new(format!("Source: {}", asset.name)).strong().color(ACCENT_GREEN));
        ui.separator();
        if ui.button("Mark In (I)").clicked() {
            sess.source_in_tick = sess.source_playhead_tick;
        }
        if ui.button("Mark Out (O)").clicked() {
            let out_t = sess.source_playhead_tick.max(Tick(sess.source_in_tick.0 + 1000));
            sess.source_out_tick = Some(out_t);
        }
        ui.label(format!("[In {:.2}s .. Out {:.2}s | {:.2}s]", in_s, out_s, out_s - in_s));
    });

    ui.horizontal(|ui| {
        if ui.button(egui::RichText::new("Insert Edit").strong().color(ACCENT_CYAN)).clicked() {
            insert_or_overwrite_source(sess, &asset, true);
        }
        if ui.button(egui::RichText::new("Overwrite Edit").strong().color(ACCENT_AMBER)).clicked() {
            insert_or_overwrite_source(sess, &asset, false);
        }
        if ui.button("+ Add to Comp").clicked() {
            if let Some(cid) = sess.project.active_comp_id.clone() {
                let lid = format!("lyr_src_{}", sess.project.next_id);
                let lyr = Layer {
                    id: lid.clone(),
                    name: asset.name.clone(),
                    enabled: true,
                    solo: false,
                    locked: false,
                    is_3d: false,
                    parent_id: None,
                    blend_mode: BlendMode::Normal,
                    track_matte: TrackMatteMode::None,
                    in_tick: Tick::ZERO,
                    out_tick: Tick::from_seconds((out_s - in_s).max(0.5)),
                    start_offset: Tick::ZERO,
                    motion_blur: false,
                    kind: LayerKind::Media {
                        asset_id: asset.id.clone(),
                        trim_in: sess.source_in_tick,
                        speed: 1.0,
                    },
                    transform: AnimatedTransform::centered_at(sess.project.width as f32 * 0.5, sess.project.height as f32 * 0.5),
                    masks: Vec::new(),
                    effects: Vec::new(),
                    grade: ColorGrade::default(),
                    trackers: Vec::new(),
                    styles: LayerStyles::default(),
                    puppet_pins: Vec::new(),
                };
                let _ = sess.execute(Command::AddLayer { comp_id: cid, layer: lyr });
                sess.selected_layer_id = Some(lid);
            }
        }
        let mut src_t = sess.source_playhead_tick.to_seconds();
        if ui.add(egui::Slider::new(&mut src_t, 0.0..=dur_s).text("Src")).changed() {
            sess.source_playhead_tick = Tick::from_seconds(src_t);
            sess.refresh_source_monitor_frame();
        }
    });

    let avail = ui.available_size();
    let (resp, painter) = ui.allocate_painter(EguiVec2::new(avail.x.max(100.0), avail.y.max(80.0)), Sense::hover());
    painter.rect_filled(resp.rect, CornerRadius::same(4), Color32::from_rgb(10, 12, 16));
    if let Some(tex) = &state.source_tex {
        let aspect = asset.width.max(1) as f32 / asset.height.max(1) as f32;
        let fw = (resp.rect.width() - 12.0).min((resp.rect.height() - 12.0) * aspect).max(24.0);
        let fh = (fw / aspect).max(24.0);
        let ir = Rect::from_center_size(resp.rect.center(), EguiVec2::new(fw, fh));
        painter.image(tex.id(), ir, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);
    }
}

pub fn insert_or_overwrite_source(sess: &mut EditorSession, asset: &prism_project::MediaAsset, is_insert: bool) {
    let Some(sid) = sess.project.active_sequence_id.clone() else {
        return;
    };
    let Some(trk_id) = sess
        .project
        .find_sequence(&sid)
        .and_then(|s| s.tracks.iter().find(|t| t.kind == TrackKind::Video))
        .map(|t| t.id.clone())
    else {
        return;
    };
    let in_t = sess.source_in_tick;
    let out_t = sess.source_out_tick.unwrap_or(asset.duration);
    let dur = Tick((out_t.0 - in_t.0).max(Tick::from_seconds(0.25).0));
    let cid = format!("clp_src_{}", sess.project.next_id);
    let clip = TimelineClip {
        id: cid.clone(),
        name: asset.name.clone(),
        source: ClipSource::MediaAsset { asset_id: asset.id.clone() },
        timeline_start: sess.project.playhead,
        timeline_duration: dur,
        source_in: in_t,
        speed: 1.0,
        enabled: true,
        locked: false,
        opacity: 1.0,
        blend_mode: BlendMode::Normal,
        transform: AnimatedTransform::centered_at(sess.project.width as f32 * 0.5, sess.project.height as f32 * 0.5),
        effects: Vec::new(),
        grade: ColorGrade::default(),
        audio_gain_db: 0.0,
        audio_pan: 0.0,
        audio_mute: false,
        audio_fade_in: Tick::ZERO,
        audio_fade_out: Tick::ZERO,
        linked_clip_id: None,
        reverse: false,
        freeze_frame_tick: None,
        masks: Vec::new(),
        track_matte: TrackMatteMode::None,
        styles: LayerStyles::default(),
    };
    let cmd = if is_insert {
        Command::InsertClipAt { sequence_id: sid, track_id: trk_id.clone(), clip }
    } else {
        Command::OverwriteClipAt { sequence_id: sid, track_id: trk_id.clone(), clip }
    };
    if sess.execute(cmd).is_ok() {
        sess.selected_clip = Some((trk_id, cid));
    }
}

