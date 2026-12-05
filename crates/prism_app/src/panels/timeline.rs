//! Cut / Edit Multi-Track Timeline, Clip Trimming/Split/Ripple/Transitions,
//! Motion Layer Stack, Keyframe Diamonds, Interactive Value/Speed Graph Editor,
//! Expression Bar, 3D Primitive/Light Creator, and 2D Feature Tracker.

use crate::theme::{ACCENT_AMBER, ACCENT_CYAN, ACCENT_RED, ACCENT_VIOLET};
use egui::{pos2, Color32, CornerRadius, Rect, Sense, Stroke, Ui, Vec2 as EguiVec2};
use prism_color::BlendMode;
use prism_effects::TransitionKind;
use prism_engine::{Command, EditorSession, WorkspaceTab};
use prism_math::keyframe::InterpType;
use prism_math::{PropertyTrack, Vec2 as MathVec2, Vec3};
use prism_project::{
    AnimatedTransform, ClipSource, ColorGrade, Layer, LayerKind, LayerStyles, LightKind, Marker,
    Primitive3D, Sequence, ShapeKind, ShapeLayerSpec, TextLayerSpec, TimelineClip, TrackKind,
    TrackPoint, TrackMatteMode, TransitionAttachment,
};
use prism_render::{track_point_pyramidal, CameraViewPreset};
use prism_time::Tick;

pub struct TimelineState {
    pub zoom_px_per_sec: f32,
    pub snap_enabled: bool,
    pub selected_transition_kind: TransitionKind,
    pub transition_category: String,
    pub transition_search: String,
    pub transition_duration_sec: f32,
    pub transition_feather: f32,
    pub transition_angle_deg: f32,
    pub trim_step_frames: i32,
    pub ae_prop_filter: String,
    pub beat_bpm: f32,
    pub expr_draft_prop: String,
    pub expr_draft_code: String,
    pub graph_prop: String,
    pub graph_speed_mode: bool,
    pub graph_easing: InterpType,
    pub dragging_kf_idx: Option<usize>,
}

impl Default for TimelineState {
    fn default() -> Self {
        Self {
            zoom_px_per_sec: 90.0,
            snap_enabled: true,
            selected_transition_kind: TransitionKind::CrossDissolve,
            transition_category: "All".into(),
            transition_search: String::new(),
            transition_duration_sec: 0.8,
            transition_feather: 0.08,
            transition_angle_deg: 0.0,
            trim_step_frames: 5,
            ae_prop_filter: "All".into(),
            beat_bpm: 128.0,
            expr_draft_prop: "position".into(),
            expr_draft_code: "wiggle(3, 25)".into(),
            graph_prop: "position.x".into(),
            graph_speed_mode: false,
            graph_easing: InterpType::EasyEase,
            dragging_kf_idx: None,
        }
    }
}

pub fn draw_timeline_or_layers(ui: &mut Ui, sess: &mut EditorSession, state: &mut TimelineState) {
    let is_comp_view = matches!(sess.active_tab, WorkspaceTab::Motion | WorkspaceTab::Scene3D);

    if is_comp_view {
        draw_comp_layer_stack(ui, sess, state);
    } else {
        draw_nle_timeline(ui, sess, state);
    }
}

fn draw_nle_timeline(ui: &mut Ui, sess: &mut EditorSession, state: &mut TimelineState) {
    let Some(seq_id) = sess.project.active_sequence_id.clone() else {
        ui.label("No active sequence.");
        return;
    };
    let Some(seq) = sess.project.find_sequence(&seq_id).cloned() else {
        return;
    };

    // Sleek Compact NLE Toolbar (secondary tools grouped into dropdown menus)
    ui.horizontal_wrapped(|ui| {
        ui.label(egui::RichText::new(if sess.active_tab == WorkspaceTab::Cut { "Cut" } else { "Timeline" }).strong().color(ACCENT_CYAN));
        ui.separator();

        if ui.small_button("Split").on_hover_text("Split Clip at Playhead (Ctrl+B / Ctrl+Shift+D)").clicked() {
            let ph = sess.project.playhead;
            let target = sess.selected_clip.clone().or_else(|| {
                seq.tracks.iter().find_map(|t| {
                    t.clips.iter()
                        .find(|c| ph.0 > c.timeline_start.0 && ph.0 < c.timeline_start.0 + c.timeline_duration.0)
                        .map(|c| (t.id.clone(), c.id.clone()))
                })
            });
            if let Some((trk_id, clip_id)) = target {
                match sess.execute(Command::SplitClipAt {
                    sequence_id: seq_id.clone(),
                    track_id: trk_id,
                    clip_id,
                    split_tick: ph,
                }) {
                    Ok(()) => sess.status_banner = format!("Split clip at {:.2}s", ph.to_seconds()),
                    Err(e) => sess.status_banner = format!("Split: {e}"),
                }
            } else {
                sess.status_banner = "Move playhead inside a clip to split".into();
            }
        }
        if ui.small_button("Del").on_hover_text("Ripple Delete Selected Clip (Delete)").clicked() {
            if let Some((trk_id, clip_id)) = sess.selected_clip.clone() {
                let _ = sess.execute(Command::RippleDeleteClip {
                    sequence_id: seq_id.clone(),
                    track_id: trk_id,
                    clip_id,
                });
                sess.selected_clip = None;
            }
        }

        ui.menu_button("+ Add", |ui| {
            if ui.button("Title Clip").clicked() {
                if let Some(v_trk) = seq.tracks.iter().find(|t| t.kind == TrackKind::Video) {
                    let cid = format!("clp_txt_{}", sess.project.next_id);
                    let mut tspec = TextLayerSpec::default();
                    tspec.text = "Timeline Title".into();
                    let mut clip = make_timeline_clip(
                        cid.clone(),
                        "Title Clip",
                        ClipSource::Title(tspec),
                        sess.project.playhead,
                        Tick::from_seconds(4.0),
                    );
                    clip.blend_mode = BlendMode::Normal;
                    let _ = sess.execute(Command::AddTimelineClip {
                        sequence_id: seq_id.clone(),
                        track_id: v_trk.id.clone(),
                        clip,
                    });
                    sess.selected_clip = Some((v_trk.id.clone(), cid));
                }
                ui.close();
            }
            if ui.button("Color Plate").clicked() {
                if let Some(v_trk) = seq.tracks.iter().find(|t| t.kind == TrackKind::Video) {
                    let cid = format!("clp_plt_{}", sess.project.next_id);
                    let clip = make_timeline_clip(
                        cid.clone(),
                        "Color Plate",
                        ClipSource::ColorGenerator { color: [0.16, 0.36, 0.72, 1.0] },
                        sess.project.playhead,
                        Tick::from_seconds(4.0),
                    );
                    let _ = sess.execute(Command::AddTimelineClip {
                        sequence_id: seq_id.clone(),
                        track_id: v_trk.id.clone(),
                        clip,
                    });
                    sess.selected_clip = Some((v_trk.id.clone(), cid));
                }
                ui.close();
            }
            if ui.button("Adjustment Clip").clicked() {
                if let Some(v_trk) = seq.tracks.iter().find(|t| t.kind == TrackKind::Video) {
                    let cid = format!("clp_adj_{}", sess.project.next_id);
                    let mut clip = make_timeline_clip(
                        cid.clone(),
                        "Adjustment Grade",
                        ClipSource::AdjustmentLayer,
                        sess.project.playhead,
                        Tick::from_seconds(4.0),
                    );
                    clip.grade.contrast = 1.15;
                    clip.grade.saturation = 1.1;
                    let _ = sess.execute(Command::AddTimelineClip {
                        sequence_id: seq_id.clone(),
                        track_id: v_trk.id.clone(),
                        clip,
                    });
                    sess.selected_clip = Some((v_trk.id.clone(), cid));
                }
                ui.close();
            }
            ui.separator();
            if ui.button("+ Video Track").clicked() {
                let n = seq.tracks.iter().filter(|t| t.kind == TrackKind::Video).count() + 1;
                let _ = sess.execute(Command::AddTrack {
                    sequence_id: seq_id.clone(),
                    kind: TrackKind::Video,
                    name: format!("V{n} Video"),
                });
                ui.close();
            }
            if ui.button("+ Audio Track").clicked() {
                let n = seq.tracks.iter().filter(|t| t.kind == TrackKind::Audio).count() + 1;
                let _ = sess.execute(Command::AddTrack {
                    sequence_id: seq_id.clone(),
                    kind: TrackKind::Audio,
                    name: format!("A{n} Audio"),
                });
                ui.close();
            }
            ui.separator();
            if ui.button("+ Marker at Playhead (M)").clicked() {
                let marker = Marker {
                    id: format!("mrk_{}", sess.project.next_id),
                    tick: sess.project.playhead,
                    label: format!("M{}", seq.markers.len() + 1),
                    color: [245, 185, 66],
                    notes: String::new(),
                };
                let _ = sess.execute(Command::AddMarker {
                    sequence_id: seq_id.clone(),
                    clip_id: None,
                    marker,
                });
                ui.close();
            }
        });

        ui.menu_button("Transitions (41)", |ui| {
            ui.horizontal(|ui| {
                egui::ComboBox::from_id_salt("tr_cat_combo")
                    .selected_text(&state.transition_category)
                    .width(96.0)
                    .show_ui(ui, |ui| {
                        for cat in ["All", "Basic", "Wipe", "Movement", "Blur", "Light", "Distortion & Advanced"] {
                            ui.selectable_value(&mut state.transition_category, cat.to_string(), cat);
                        }
                    });
                ui.add(
                    egui::TextEdit::singleline(&mut state.transition_search)
                        .desired_width(110.0)
                        .hint_text("Filter..."),
                );
            });
            ui.horizontal(|ui| {
                ui.add(egui::DragValue::new(&mut state.transition_duration_sec).range(0.1..=4.0).speed(0.05).suffix("s"));
                ui.add(egui::DragValue::new(&mut state.transition_feather).range(0.0..=0.5).speed(0.01).prefix("F:"));
                ui.add(egui::DragValue::new(&mut state.transition_angle_deg).range(-180.0..=180.0).speed(1.0).suffix("°"));
            });
            ui.separator();
            let tr_q = state.transition_search.trim().to_lowercase();
            egui::ScrollArea::vertical().max_height(240.0).show(ui, |ui| {
                for &k in TransitionKind::ALL {
                    if state.transition_category != "All" && k.category() != state.transition_category {
                        continue;
                    }
                    if !tr_q.is_empty() && !k.name().to_lowercase().contains(&tr_q) {
                        continue;
                    }
                    if ui.button(format!("[{}] {}", k.category(), k.name())).clicked() {
                        state.selected_transition_kind = k;
                        add_transition_to_selected_clip(
                            sess,
                            &seq,
                            &seq_id,
                            k,
                            state.transition_duration_sec,
                            state.transition_feather,
                            state.transition_angle_deg,
                        );
                        ui.close();
                    }
                }
            });
        });

        ui.menu_button("Trim", |ui| {
            let fps_f = seq.fps.as_f64().max(1.0);
            let step_ticks = Tick::from_seconds(state.trim_step_frames as f64 / fps_f);
            ui.horizontal(|ui| {
                ui.label("Step:");
                for f in [1, 5, 15, 30] {
                    ui.selectable_value(&mut state.trim_step_frames, f, format!("{f}f"));
                }
            });
            ui.separator();
            if ui.button("Slip Earlier (-)").clicked() {
                if let Some((trk_id, clip_id)) = sess.selected_clip.clone() {
                    let _ = sess.execute(Command::SlipClip { sequence_id: seq_id.clone(), track_id: trk_id, clip_id, delta_tick: Tick(-step_ticks.0) });
                }
            }
            if ui.button("Slip Later (+)").clicked() {
                if let Some((trk_id, clip_id)) = sess.selected_clip.clone() {
                    let _ = sess.execute(Command::SlipClip { sequence_id: seq_id.clone(), track_id: trk_id, clip_id, delta_tick: step_ticks });
                }
            }
            if ui.button("Slide Earlier (-)").clicked() {
                if let Some((trk_id, clip_id)) = sess.selected_clip.clone() {
                    let _ = sess.execute(Command::SlideClip { sequence_id: seq_id.clone(), track_id: trk_id, clip_id, delta_tick: Tick(-step_ticks.0) });
                }
            }
            if ui.button("Slide Later (+)").clicked() {
                if let Some((trk_id, clip_id)) = sess.selected_clip.clone() {
                    let _ = sess.execute(Command::SlideClip { sequence_id: seq_id.clone(), track_id: trk_id, clip_id, delta_tick: step_ticks });
                }
            }
            if ui.button("Roll Cut Earlier (-)").clicked() {
                apply_roll_to_selected(sess, &seq, &seq_id, Tick(-step_ticks.0));
            }
            if ui.button("Roll Cut Later (+)").clicked() {
                apply_roll_to_selected(sess, &seq, &seq_id, step_ticks);
            }
        });

        ui.menu_button("Retime & Work Area", |ui| {
            if ui.button("Freeze Frame at Playhead").clicked() {
                let _ = sess.freeze_selected_clip_at_playhead();
                ui.close();
            }
            if ui.button("Slow Motion 50% (0.5x)").clicked() {
                apply_time_stretch_to_selected(sess, &seq_id, 200.0);
                ui.close();
            }
            if ui.button("Fast Motion 200% (2.0x)").clicked() {
                apply_time_stretch_to_selected(sess, &seq_id, 50.0);
                ui.close();
            }
            ui.separator();
            if ui.button("Set Work Area In (B)").clicked() {
                let _ = sess.execute(Command::SetWorkArea {
                    comp_id: None,
                    sequence_id: Some(seq_id.clone()),
                    work_in: Some(sess.project.playhead),
                    work_out: seq.work_out,
                });
                ui.close();
            }
            if ui.button("Set Work Area Out (N)").clicked() {
                let _ = sess.execute(Command::SetWorkArea {
                    comp_id: None,
                    sequence_id: Some(seq_id.clone()),
                    work_in: seq.work_in,
                    work_out: Some(sess.project.playhead),
                });
                ui.close();
            }
            if ui.button("Lift Work Area").clicked() {
                let _ = sess.execute(Command::LiftWorkArea { sequence_id: seq_id.clone() });
                ui.close();
            }
            if ui.button("Extract Work Area").clicked() {
                let _ = sess.execute(Command::ExtractWorkArea { sequence_id: seq_id.clone() });
                ui.close();
            }
        });

        ui.menu_button("Signature Tools", |ui| {
            ui.label(egui::RichText::new("Beat-Sync Auto-Cutter").strong().color(ACCENT_AMBER));
            ui.add(egui::Slider::new(&mut state.beat_bpm, 60.0..=200.0).text("BPM"));
            if ui.button("Auto-Mark Beat Grid").clicked() {
                let beat_sec = 60.0 / (state.beat_bpm.clamp(60.0, 200.0) as f64);
                let dur_sec = seq.duration.to_seconds().clamp(1.0, 60.0);
                let mut t = 0.0;
                let mut idx = 1usize;
                while t < dur_sec && idx <= 64 {
                    let marker = Marker {
                        id: format!("beat_{}_{}", sess.project.next_id, idx),
                        tick: Tick::from_seconds(t),
                        label: format!("B{idx}"),
                        color: [168, 85, 247],
                        notes: format!("{:.0} BPM Beat", state.beat_bpm),
                    };
                    let _ = sess.execute(Command::AddMarker {
                        sequence_id: seq_id.clone(),
                        clip_id: None,
                        marker,
                    });
                    t += beat_sec;
                    idx += 1;
                }
                sess.status_banner = format!("Generated {} beat markers at {:.0} BPM", idx - 1, state.beat_bpm);
                ui.close();
            }
            if ui.button("Beat-Split Selected Clip (Next Beat)").clicked() {
                if let Some((trk_id, clip_id)) = sess.selected_clip.clone() {
                    let beat_sec = 60.0 / (state.beat_bpm.clamp(60.0, 200.0) as f64);
                    let ph = sess.project.playhead.to_seconds();
                    let next_beat = ((ph / beat_sec).floor() + 1.0) * beat_sec;
                    let _ = sess.execute(Command::SplitClipAt {
                        sequence_id: seq_id.clone(),
                        track_id: trk_id,
                        clip_id,
                        split_tick: Tick::from_seconds(next_beat),
                    });
                    sess.status_banner = format!("Beat-split clip at {:.2}s ({:.0} BPM)", next_beat, state.beat_bpm);
                }
                ui.close();
            }
            ui.separator();
            ui.label(egui::RichText::new("Kinetic Hook Captions").strong().color(ACCENT_CYAN));
            if ui.button("Generate 4-Part Viral Hook Captions").clicked() {
                if let Some(v_trk) = seq.tracks.iter().find(|t| t.kind == TrackKind::Video) {
                    let lines = ["WAIT FOR THIS...", "WATCH WHAT HAPPENS", "NEXT LEVEL EDIT", "MADE IN PRISMCUT"];
                    let mut cur = sess.project.playhead.to_seconds();
                    for (i, line) in lines.iter().enumerate() {
                        let cid = format!("clp_cap_{}_{}", sess.project.next_id, i);
                        let mut tspec = TextLayerSpec::default();
                        tspec.text = (*line).into();
                        tspec.font_size_px = 72.0;
                        tspec.bg_box = true;
                        let clip = make_timeline_clip(
                            cid,
                            &format!("Caption {}", i + 1),
                            ClipSource::Title(tspec),
                            Tick::from_seconds(cur),
                            Tick::from_seconds(1.5),
                        );
                        let _ = sess.execute(Command::AddTimelineClip {
                            sequence_id: seq_id.clone(),
                            track_id: v_trk.id.clone(),
                            clip,
                        });
                        cur += 1.5;
                    }
                    sess.status_banner = "Generated 4 timed kinetic hook captions on timeline".into();
                }
                ui.close();
            }
        });

        ui.separator();
        ui.checkbox(&mut state.snap_enabled, "Snap")
            .on_hover_text("Snap dragged clips to playhead and adjacent clip edges");
        ui.add(egui::Slider::new(&mut state.zoom_px_per_sec, 25.0..=250.0).show_value(false).text("Zoom"));
    });

    ui.separator();

    // Playhead ruler + dual Cut overview strip + virtualized tracks
    let playhead_sec = sess.project.playhead.to_seconds() as f32;
    let total_sec = (seq.duration.to_seconds() as f32).max(6.0);
    let zoom = state.zoom_px_per_sec;
    let label_col_w = 180.0;

    if sess.active_tab == WorkspaceTab::Cut {
        let ov_w = ui.available_width().max(200.0);
        let (ov_r, ov_p) = ui.allocate_painter(EguiVec2::new(ov_w, 26.0), Sense::click_and_drag());
        ov_p.rect_filled(ov_r.rect, CornerRadius::same(3), Color32::from_rgb(14, 17, 24));
        for trk in &seq.tracks {
            let y_top = if trk.kind == TrackKind::Video { ov_r.rect.top() + 3.0 } else { ov_r.rect.top() + 14.0 };
            for c in &trk.clips {
                let x0 = ov_r.rect.left() + (c.timeline_start.to_seconds() as f32 / total_sec).clamp(0.0, 1.0) * ov_r.rect.width();
                let x1 = ov_r.rect.left() + ((c.timeline_start.0 + c.timeline_duration.0) as f32 / (total_sec * prism_time::TICKS_PER_SECOND as f32)).clamp(0.0, 1.0) * ov_r.rect.width();
                let col = if trk.kind == TrackKind::Video { Color32::from_rgb(56, 130, 195) } else { Color32::from_rgb(42, 148, 112) };
                ov_p.rect_filled(Rect::from_min_max(pos2(x0, y_top), pos2(x1.max(x0 + 2.0), y_top + 8.0)), CornerRadius::ZERO, col);
            }
        }
        let ph_ov = ov_r.rect.left() + (playhead_sec / total_sec).clamp(0.0, 1.0) * ov_r.rect.width();
        ov_p.line_segment([pos2(ph_ov, ov_r.rect.top()), pos2(ph_ov, ov_r.rect.bottom())], Stroke::new(2.0, ACCENT_AMBER));
        if (ov_r.clicked() || ov_r.dragged()) && ov_r.interact_pointer_pos().is_some() {
            let u = ((ov_r.interact_pointer_pos().unwrap().x - ov_r.rect.left()) / ov_r.rect.width()).clamp(0.0, 1.0);
            let _ = sess.execute(Command::SetPlayhead(Tick::from_seconds(u as f64 * total_sec as f64)));
        }
        ui.add_space(2.0);
    }

    let vis_rect = ui.clip_rect();
    egui::ScrollArea::both().show(ui, |ui| {
        // Time Ruler + Work Area Span + Marker Lane
        let ruler_w = (total_sec * zoom + 200.0).max(ui.available_width());
        let (ruler_r, ruler_p) = ui.allocate_painter(EguiVec2::new(ruler_w, 28.0), Sense::click_and_drag());
        ruler_p.rect_filled(ruler_r.rect, CornerRadius::ZERO, Color32::from_rgb(16, 19, 25));

        if seq.work_in.is_some() || seq.work_out.is_some() {
            let wi = seq.work_in.unwrap_or(Tick::ZERO).to_seconds() as f32;
            let wo = seq.work_out.unwrap_or(seq.duration).to_seconds() as f32;
            if wo >= wi {
                let wx0 = ruler_r.rect.left() + label_col_w + wi * zoom;
                let wx1 = (ruler_r.rect.left() + label_col_w + wo * zoom).max(wx0 + 4.0);
                ruler_p.rect_filled(
                    Rect::from_min_max(pos2(wx0, ruler_r.rect.top()), pos2(wx1, ruler_r.rect.top() + 5.0)),
                    CornerRadius::same(1),
                    ACCENT_CYAN,
                );
            }
        }

        let max_tick_s = (total_sec.ceil() as usize).max(10);
        for s in 0..=max_tick_s {
            let x = ruler_r.rect.left() + label_col_w + s as f32 * zoom;
            if x > ruler_r.rect.right() {
                break;
            }
            ruler_p.line_segment(
                [pos2(x, ruler_r.rect.top() + 12.0), pos2(x, ruler_r.rect.bottom())],
                Stroke::new(1.0, Color32::from_rgb(90, 100, 115)),
            );
            ruler_p.text(
                pos2(x + 3.0, ruler_r.rect.top() + 5.0),
                egui::Align2::LEFT_TOP,
                format!("{s}s"),
                egui::FontId::proportional(10.0),
                Color32::from_gray(165),
            );
        }

        // Sequence Marker lane indicators on ruler
        for mrk in &seq.markers {
            let mx = ruler_r.rect.left() + label_col_w + (mrk.tick.to_seconds() as f32) * zoom;
            let mrect = Rect::from_center_size(pos2(mx, ruler_r.rect.bottom() - 7.0), EguiVec2::new(12.0, 12.0));
            let mcol = Color32::from_rgb(mrk.color[0], mrk.color[1], mrk.color[2]);
            ruler_p.rect_filled(mrect, CornerRadius::same(2), mcol);
            ruler_p.text(
                pos2(mx + 8.0, ruler_r.rect.bottom() - 8.0),
                egui::Align2::LEFT_CENTER,
                &mrk.label,
                egui::FontId::proportional(9.5),
                mcol,
            );
            let mresp = ui
                .interact(mrect, ui.scope_id().with(("seq_mrk", &mrk.id)), Sense::click())
                .on_hover_text(format!("Marker '{}' @ {:.2}s â€” Click to jump, Right-click to remove", mrk.label, mrk.tick.to_seconds()));
            if mresp.clicked() {
                let _ = sess.execute(Command::SetPlayhead(mrk.tick));
            } else if mresp.secondary_clicked() {
                let _ = sess.execute(Command::RemoveMarker {
                    sequence_id: seq_id.clone(),
                    clip_id: None,
                    marker_id: mrk.id.clone(),
                });
            }
        }

        if (ruler_r.clicked() || ruler_r.dragged()) && ruler_r.interact_pointer_pos().is_some() {
            let px = ruler_r.interact_pointer_pos().unwrap().x;
            let new_sec = ((px - (ruler_r.rect.left() + label_col_w)) / zoom).max(0.0) as f64;
            let _ = sess.execute(Command::SetPlayhead(Tick::from_seconds(new_sec)));
        }

        // Tracks
        for track in &seq.tracks {
            let row_h = if track.kind == TrackKind::Video { 42.0 } else { 34.0 };
            let (row_r, row_p) = ui.allocate_painter(EguiVec2::new(ruler_w, row_h), Sense::hover());
            let bg_col = if track.kind == TrackKind::Video {
                Color32::from_rgb(23, 27, 36)
            } else {
                Color32::from_rgb(19, 27, 29)
            };
            row_p.rect_filled(row_r.rect, CornerRadius::same(3), bg_col);

            // Track header box on left with interactive [E] Enable, [M] Mute, [S] Solo buttons
            let hdr_rect = Rect::from_min_max(row_r.rect.min, pos2(row_r.rect.left() + label_col_w - 4.0, row_r.rect.bottom()));
            row_p.rect_filled(hdr_rect, CornerRadius::same(3), Color32::from_rgb(31, 37, 48));
            row_p.text(
                pos2(hdr_rect.left() + 6.0, hdr_rect.center().y),
                egui::Align2::LEFT_CENTER,
                &track.name,
                egui::FontId::proportional(11.5),
                if track.enabled { Color32::WHITE } else { Color32::GRAY },
            );

            let btn_w = 17.0;
            let btn_h = 18.0;
            let btn_y = hdr_rect.center().y - btn_h * 0.5;
            let l_rect = Rect::from_min_size(pos2(hdr_rect.right() - 82.0, btn_y), EguiVec2::new(btn_w, btn_h));
            let e_rect = Rect::from_min_size(pos2(hdr_rect.right() - 62.0, btn_y), EguiVec2::new(btn_w, btn_h));
            let m_rect = Rect::from_min_size(pos2(hdr_rect.right() - 42.0, btn_y), EguiVec2::new(btn_w, btn_h));
            let s_rect = Rect::from_min_size(pos2(hdr_rect.right() - 22.0, btn_y), EguiVec2::new(btn_w, btn_h));

            for (rect, lbl, active, active_col, tip) in [
                (l_rect, "L", track.locked, Color32::from_rgb(245, 110, 66), "Lock / Unlock Track Editing"),
                (e_rect, "E", track.enabled, ACCENT_CYAN, "Toggle Track Visible / Enabled"),
                (m_rect, "M", track.muted, ACCENT_RED, "Toggle Track Mute"),
                (s_rect, "S", track.solo, ACCENT_AMBER, "Toggle Track Solo"),
            ] {
                row_p.rect_filled(
                    rect,
                    CornerRadius::same(3),
                    if active { active_col } else { Color32::from_rgb(45, 52, 66) },
                );
                row_p.text(
                    rect.center(),
                    egui::Align2::CENTER_CENTER,
                    lbl,
                    egui::FontId::proportional(10.0),
                    if active { Color32::BLACK } else { Color32::LIGHT_GRAY },
                );
                let resp = ui
                    .interact(rect, ui.scope_id().with((&track.id, lbl)), Sense::click())
                    .on_hover_text(tip);
                if resp.clicked() {
                    match lbl {
                        "L" => {
                            let _ = sess.execute(Command::SetTrackLocked {
                                sequence_id: seq_id.clone(),
                                track_id: track.id.clone(),
                                locked: !track.locked,
                            });
                        }
                        "E" => {
                            let _ = sess.execute(Command::SetTrackEnabled {
                                sequence_id: seq_id.clone(),
                                track_id: track.id.clone(),
                                enabled: !track.enabled,
                            });
                        }
                        "M" => {
                            let _ = sess.execute(Command::SetTrackAudio {
                                sequence_id: seq_id.clone(),
                                track_id: track.id.clone(),
                                volume_db: track.volume_db,
                                pan: track.pan,
                                muted: !track.muted,
                                solo: track.solo,
                            });
                        }
                        _ => {
                            let _ = sess.execute(Command::SetTrackAudio {
                                sequence_id: seq_id.clone(),
                                track_id: track.id.clone(),
                                volume_db: track.volume_db,
                                pan: track.pan,
                                muted: track.muted,
                                solo: !track.solo,
                            });
                        }
                    }
                }
            }

            // Clips inside track (virtualized against horizontal visible viewport)
            for clip in &track.clips {
                let cx0 = row_r.rect.left() + label_col_w + (clip.timeline_start.to_seconds() as f32) * zoom;
                let cw = ((clip.timeline_duration.to_seconds() as f32) * zoom).max(18.0);
                if cx0 + cw < vis_rect.left() - 120.0 || cx0 > vis_rect.right() + 120.0 {
                    continue;
                }
                let crect = Rect::from_min_max(
                    pos2(cx0, row_r.rect.top() + 3.0),
                    pos2(cx0 + cw, row_r.rect.bottom() - 3.0),
                );
                let is_sel = sess
                    .selected_clip
                    .as_ref()
                    .is_some_and(|(t, c)| t == &track.id && c == &clip.id);
                let fill = if !clip.enabled || !track.enabled {
                    Color32::from_rgb(48, 54, 66)
                } else if matches!(clip.source, ClipSource::AdjustmentLayer) {
                    Color32::from_rgb(104, 62, 136)
                } else if track.kind == TrackKind::Video {
                    Color32::from_rgb(37, 89, 138)
                } else {
                    Color32::from_rgb(34, 108, 88)
                };
                row_p.rect_filled(crect, CornerRadius::same(4), fill);

                // Audio waveform overlay on Audio clips when asset has peaks
                if track.kind == TrackKind::Audio && cw > 28.0 {
                    if let ClipSource::MediaAsset { ref asset_id } = clip.source {
                        if let Some(asset) = sess.project.find_asset(asset_id) {
                            if !asset.waveform_peaks.is_empty() {
                                let mid_y = crect.center().y;
                                let bars = ((cw / 3.0) as usize).clamp(4, asset.waveform_peaks.len());
                                for bi in 0..bars {
                                    let pi = (bi * asset.waveform_peaks.len()) / bars.max(1);
                                    let pk = asset.waveform_peaks[pi].clamp(0.05, 1.0);
                                    let bx = crect.left() + 4.0 + (bi as f32 / bars as f32) * (cw - 8.0);
                                    let bh = pk * (crect.height() * 0.4);
                                    row_p.line_segment(
                                        [pos2(bx, mid_y - bh), pos2(bx, mid_y + bh)],
                                        Stroke::new(1.5, Color32::from_rgba_unmultiplied(165, 255, 210, 175)),
                                    );
                                }
                            }
                        }
                    }
                }

                row_p.rect_stroke(
                    crect,
                    CornerRadius::same(4),
                    Stroke::new(if is_sel { 2.0 } else { 1.0 }, if is_sel { ACCENT_CYAN } else { Color32::from_rgb(80, 120, 165) }),
                    egui::StrokeKind::Inside,
                );

                // Left and right trim handle visual indicators
                let trim_w = (crect.width() * 0.22).min(7.0).max(3.0);
                let left_trim = Rect::from_min_max(crect.min, pos2(crect.left() + trim_w, crect.bottom()));
                let right_trim = Rect::from_min_max(pos2(crect.right() - trim_w, crect.top()), crect.max);
                let mid_rect = Rect::from_min_max(pos2(left_trim.right(), crect.top()), pos2(right_trim.left(), crect.bottom()));
                row_p.rect_filled(left_trim, CornerRadius::same(2), Color32::from_rgba_unmultiplied(255, 255, 255, 35));
                row_p.rect_filled(right_trim, CornerRadius::same(2), Color32::from_rgba_unmultiplied(255, 255, 255, 35));

                let fx_tag = if !clip.effects.is_empty() {
                    format!(" [FX:{}]", clip.effects.len())
                } else {
                    String::new()
                };
                let frz_tag = if clip.freeze_frame_tick.is_some() { " [FRZ]" } else { "" };
                let rev_tag = if clip.reverse { " [REV]" } else { "" };
                let stab_tag = if sess.project.clip_ext.get(&clip.id).is_some_and(|e| e.stabilize.as_ref().is_some_and(|s| s.enabled)) {
                    " [STAB]"
                } else {
                    ""
                };
                row_p.text(
                    pos2(crect.left() + 9.0, crect.center().y),
                    egui::Align2::LEFT_CENTER,
                    format!("{}{}{}{}{}", clip.name, fx_tag, frz_tag, rev_tag, stab_tag),
                    egui::FontId::proportional(11.0),
                    Color32::WHITE,
                );

                // Edge trim-in drag handle
                let lresp = ui
                    .interact(left_trim, ui.scope_id().with((&clip.id, "lt")), Sense::drag())
                    .on_hover_cursor(egui::CursorIcon::ResizeHorizontal)
                    .on_hover_text("Drag to trim clip In point");
                if lresp.dragged() {
                    let dt = (lresp.drag_delta().x / zoom) as f64;
                    let start_s = clip.timeline_start.to_seconds();
                    let dur_s = clip.timeline_duration.to_seconds();
                    let new_start = (start_s + dt).clamp(0.0, start_s + dur_s - 0.25);
                    let delta = new_start - start_s;
                    let new_dur = (dur_s - delta).max(0.25);
                    let new_src = (clip.source_in.to_seconds() + delta).max(0.0);
                    let _ = sess.execute_coalesced(
                        "clip_trim",
                        Command::TrimMoveClip {
                            sequence_id: seq_id.clone(),
                            track_id: track.id.clone(),
                            clip_id: clip.id.clone(),
                            timeline_start: Tick::from_seconds(new_start),
                            timeline_duration: Tick::from_seconds(new_dur),
                            source_in: Tick::from_seconds(new_src),
                        },
                    );
                }

                // Edge trim-out drag handle
                let rresp = ui
                    .interact(right_trim, ui.scope_id().with((&clip.id, "rt")), Sense::drag())
                    .on_hover_cursor(egui::CursorIcon::ResizeHorizontal)
                    .on_hover_text("Drag to trim clip Out point");
                if rresp.dragged() {
                    let dt = (rresp.drag_delta().x / zoom) as f64;
                    let new_dur = (clip.timeline_duration.to_seconds() + dt).max(0.25);
                    let _ = sess.execute_coalesced(
                        "clip_trim",
                        Command::TrimMoveClip {
                            sequence_id: seq_id.clone(),
                            track_id: track.id.clone(),
                            clip_id: clip.id.clone(),
                            timeline_start: clip.timeline_start,
                            timeline_duration: Tick::from_seconds(new_dur),
                            source_in: clip.source_in,
                        },
                    );
                }

                // Click or drag-move clip body interaction
                let resp = ui.interact(mid_rect, ui.scope_id().with(&clip.id), Sense::click_and_drag());
                if resp.clicked() || resp.drag_started() {
                    sess.selected_clip = Some((track.id.clone(), clip.id.clone()));
                }
                if resp.dragged() {
                    let dt = (resp.drag_delta().x / zoom) as f64;
                    let mut new_start = (clip.timeline_start.to_seconds() + dt).max(0.0);
                    if state.snap_enabled {
                        if (new_start - playhead_sec as f64).abs() < 0.12 {
                            new_start = playhead_sec as f64;
                        } else {
                            for other in &track.clips {
                                if other.id == clip.id {
                                    continue;
                                }
                                let os = other.timeline_start.to_seconds();
                                let oe = os + other.timeline_duration.to_seconds();
                                if (new_start - oe).abs() < 0.12 {
                                    new_start = oe;
                                    break;
                                } else if (new_start - os).abs() < 0.12 {
                                    new_start = os;
                                    break;
                                }
                            }
                        }
                    }
                    let _ = sess.execute_coalesced(
                        "clip_move",
                        Command::TrimMoveClip {
                            sequence_id: seq_id.clone(),
                            track_id: track.id.clone(),
                            clip_id: clip.id.clone(),
                            timeline_start: Tick::from_seconds(new_start),
                            timeline_duration: clip.timeline_duration,
                            source_in: clip.source_in,
                        },
                    );
                }
                resp.context_menu(|ui| {
                    sess.selected_clip = Some((track.id.clone(), clip.id.clone()));
                    ui.label(egui::RichText::new(&clip.name).strong().color(ACCENT_CYAN));
                    ui.separator();
                    if ui.button("Split at Playhead (Ctrl+B)").clicked() {
                        let _ = sess.execute(Command::SplitClipAt {
                            sequence_id: seq_id.clone(),
                            track_id: track.id.clone(),
                            clip_id: clip.id.clone(),
                            split_tick: sess.project.playhead,
                        });
                        ui.close();
                    }
                    if ui.button("Duplicate Clip (Ctrl+D)").clicked() {
                        let mut dup = clip.clone();
                        dup.id = format!("clp_dup_{}", sess.project.next_id);
                        dup.name = format!("{} Copy", dup.name);
                        dup.timeline_start = Tick(dup.timeline_start.0 + dup.timeline_duration.0);
                        let _ = sess.execute(Command::AddTimelineClip {
                            sequence_id: seq_id.clone(),
                            track_id: track.id.clone(),
                            clip: dup,
                        });
                        ui.close();
                    }
                    ui.separator();
                    if ui.button("Freeze Frame at Playhead").clicked() {
                        let _ = sess.freeze_selected_clip_at_playhead();
                        ui.close();
                    }
                    if ui.button("Speed 50% (Slow-Mo)").clicked() {
                        apply_time_stretch_to_selected(sess, &seq_id, 200.0);
                        ui.close();
                    }
                    if ui.button("Speed 200% (Fast)").clicked() {
                        apply_time_stretch_to_selected(sess, &seq_id, 50.0);
                        ui.close();
                    }
                    if ui.button("Add Cross Dissolve Transition").clicked() {
                        add_transition_to_selected_clip(
                            sess,
                            &seq,
                            &seq_id,
                            TransitionKind::CrossDissolve,
                            state.transition_duration_sec,
                            state.transition_feather,
                            state.transition_angle_deg,
                        );
                        ui.close();
                    }
                    ui.separator();
                    if ui.button("Add Marker (M)").clicked() {
                        let marker = Marker {
                            id: format!("mrk_{}", sess.project.next_id),
                            tick: sess.project.playhead,
                            label: format!("M{}", seq.markers.len() + 1),
                            color: [0, 210, 255],
                            notes: String::new(),
                        };
                        let _ = sess.execute(Command::AddMarker {
                            sequence_id: seq_id.clone(),
                            clip_id: Some(clip.id.clone()),
                            marker,
                        });
                        ui.close();
                    }
                    if ui.button(egui::RichText::new("Ripple Delete (Del)").color(ACCENT_RED)).clicked() {
                        let _ = sess.execute(Command::RippleDeleteClip {
                            sequence_id: seq_id.clone(),
                            track_id: track.id.clone(),
                            clip_id: clip.id.clone(),
                        });
                        sess.selected_clip = None;
                        ui.close();
                    }
                });
            }

            // Interactive Transition badges on track (click to remove)
            for tr in &track.transitions {
                let tx = row_r.rect.left() + label_col_w + (tr.center_tick.to_seconds() as f32) * zoom;
                let tw = ((tr.duration.to_seconds() as f32) * zoom).max(20.0);
                let trect = Rect::from_center_size(pos2(tx, row_r.rect.center().y), EguiVec2::new(tw, 20.0));
                row_p.rect_filled(trect, CornerRadius::same(4), ACCENT_VIOLET);
                let short_lbl: String = tr.kind.name().chars().take(4).collect();
                row_p.text(
                    trect.center(),
                    egui::Align2::CENTER_CENTER,
                    short_lbl,
                    egui::FontId::proportional(10.0),
                    Color32::WHITE,
                );
                let tr_resp = ui
                    .interact(trect, ui.scope_id().with(&tr.id), Sense::click())
                    .on_hover_text(format!("{} ({:.1}s) â€” Click to remove", tr.kind.name(), tr.duration.to_seconds()));
                if tr_resp.clicked() {
                    let _ = sess.execute(Command::RemoveClipTransition {
                        sequence_id: seq_id.clone(),
                        track_id: track.id.clone(),
                        transition_id: tr.id.clone(),
                    });
                }
            }

            // Playhead vertical line
            let ph_x = row_r.rect.left() + label_col_w + playhead_sec * zoom;
            row_p.line_segment(
                [pos2(ph_x, row_r.rect.top()), pos2(ph_x, row_r.rect.bottom())],
                Stroke::new(1.8, ACCENT_AMBER),
            );
            ui.add_space(2.0);
        }
    });
}

fn draw_comp_layer_stack(ui: &mut Ui, sess: &mut EditorSession, state: &mut TimelineState) {
    let Some(comp_id) = sess.project.active_comp_id.clone() else {
        ui.label("No active Motion Composition.");
        return;
    };
    let Some(comp) = sess.project.find_comp(&comp_id).cloned() else {
        return;
    };

    ui.horizontal_wrapped(|ui| {
        ui.label(egui::RichText::new(format!("Comp: {} ({}x{})", comp.name, comp.width, comp.height)).strong().color(ACCENT_CYAN));
        ui.separator();
        let cx = comp.width as f32 * 0.5;
        let cy = comp.height as f32 * 0.5;
        let next_n = sess.project.next_id;

        ui.menu_button("+ New Layer", |ui| {
            if ui.button("Text Layer (Ctrl+T)").clicked() {
                let lid = format!("lyr_txt_{next_n}");
                let mut spec = TextLayerSpec::default();
                spec.text = "Kinetic Title".into();
                let _ = sess.execute(Command::AddLayer {
                    comp_id: comp_id.clone(),
                    layer: make_layer(lid.clone(), "Title Layer", cx, cy, false, LayerKind::Text(spec)),
                });
                sess.selected_layer_id = Some(lid);
                ui.close();
            }
            if ui.button("Solid Layer (Ctrl+Y)").clicked() {
                let lid = format!("lyr_sld_{next_n}");
                let _ = sess.execute(Command::AddLayer {
                    comp_id: comp_id.clone(),
                    layer: make_layer(lid.clone(), "Solid Layer", cx, cy, false, LayerKind::Solid { color: [0.14, 0.22, 0.38, 1.0] }),
                });
                sess.selected_layer_id = Some(lid);
                ui.close();
            }
            if ui.button("Shape Layer (Star)").clicked() {
                let lid = format!("lyr_shp_{next_n}");
                let mut spec = ShapeLayerSpec::default();
                spec.kind = ShapeKind::Star;
                spec.points = 5;
                spec.size = [260.0, 260.0];
                spec.gradient_enabled = true;
                let _ = sess.execute(Command::AddLayer {
                    comp_id: comp_id.clone(),
                    layer: make_layer(lid.clone(), "Star Shape", cx, cy, false, LayerKind::Shape(spec)),
                });
                sess.selected_layer_id = Some(lid);
                ui.close();
            }
            if ui.button("Adjustment Layer (Ctrl+Alt+Y)").clicked() {
                let lid = format!("lyr_adj_{next_n}");
                let _ = sess.execute(Command::AddLayer {
                    comp_id: comp_id.clone(),
                    layer: make_layer(lid.clone(), "Adjustment Layer", cx, cy, false, LayerKind::Adjustment),
                });
                sess.selected_layer_id = Some(lid);
                ui.close();
            }
            ui.separator();
            if ui.button("Null Object (Ctrl+Alt+Shift+Y)").clicked() {
                let lid = format!("lyr_null_{next_n}");
                let _ = sess.execute(Command::AddLayer {
                    comp_id: comp_id.clone(),
                    layer: make_layer(lid.clone(), "Null Object", cx, cy, true, LayerKind::Null),
                });
                sess.selected_layer_id = Some(lid);
                ui.close();
            }
            if ui.button("3D Camera 35mm (Ctrl+Alt+Shift+C)").clicked() {
                let lid = format!("lyr_cam_{next_n}");
                let mut lyr = make_layer(
                    lid.clone(),
                    "3D Camera (35mm)",
                    cx,
                    cy,
                    true,
                    LayerKind::Camera3D {
                        fov_deg: 45.0,
                        focal_length_mm: 35.0,
                        depth_of_field: false,
                        aperture: 2.8,
                        focus_distance: 900.0,
                    },
                );
                lyr.transform.position = PropertyTrack::constant(Vec3::new(cx as f64, cy as f64, -900.0));
                let _ = sess.execute(Command::AddLayer { comp_id: comp_id.clone(), layer: lyr });
                sess.selected_layer_id = Some(lid);
                ui.close();
            }
            if ui.button("3D Key Light (Ctrl+Alt+Shift+L)").clicked() {
                let lid = format!("lyr_lgt_{next_n}");
                let lyr = make_layer(
                    lid.clone(),
                    "3D Key Light",
                    cx + 240.0,
                    cy - 220.0,
                    true,
                    LayerKind::Light3D {
                        kind: LightKind::Point,
                        color: [1.0, 0.94, 0.86],
                        intensity: 1.6,
                        cone_angle_deg: 60.0,
                        casts_shadows: true,
                    },
                );
                let _ = sess.execute(Command::AddLayer { comp_id: comp_id.clone(), layer: lyr });
                sess.selected_layer_id = Some(lid);
                ui.close();
            }
            ui.separator();
            if ui.button("3D Cube").clicked() {
                let lid = format!("lyr_3d_{next_n}");
                let mut lyr = make_layer(
                    lid.clone(),
                    "3D Cube",
                    cx,
                    cy,
                    true,
                    LayerKind::Mesh3D {
                        primitive: Primitive3D::Cube,
                        base_color: [0.22, 0.72, 1.0, 1.0],
                        metallic: 0.5,
                        roughness: 0.25,
                        wireframe: false,
                    },
                );
                lyr.transform.rotation_deg = PropertyTrack::constant(Vec3::new(20.0, 32.0, 0.0));
                let _ = sess.execute(Command::AddLayer { comp_id: comp_id.clone(), layer: lyr });
                sess.selected_layer_id = Some(lid);
                ui.close();
            }
            if ui.button("3D Sphere").clicked() {
                let lid = format!("lyr_sph_{next_n}");
                let lyr = make_layer(
                    lid.clone(),
                    "3D Sphere",
                    cx,
                    cy,
                    true,
                    LayerKind::Mesh3D {
                        primitive: Primitive3D::Sphere,
                        base_color: [0.95, 0.35, 0.45, 1.0],
                        metallic: 0.4,
                        roughness: 0.2,
                        wireframe: false,
                    },
                );
                let _ = sess.execute(Command::AddLayer { comp_id: comp_id.clone(), layer: lyr });
                sess.selected_layer_id = Some(lid);
                ui.close();
            }
            if ui.button("3D Torus").clicked() {
                let lid = format!("lyr_tor_{next_n}");
                let lyr = make_layer(
                    lid.clone(),
                    "3D Torus",
                    cx,
                    cy,
                    true,
                    LayerKind::Mesh3D {
                        primitive: Primitive3D::Torus { radius: 28.0, tube_radius: 10.0 },
                        base_color: [0.35, 0.9, 0.65, 1.0],
                        metallic: 0.6,
                        roughness: 0.25,
                        wireframe: false,
                    },
                );
                let _ = sess.execute(Command::AddLayer { comp_id: comp_id.clone(), layer: lyr });
                sess.selected_layer_id = Some(lid);
                ui.close();
            }
            if ui.button("3D Extruded Text").clicked() {
                let lid = format!("lyr_3dt_{next_n}");
                let mut lyr = make_layer(
                    lid.clone(),
                    "3D Extruded Text",
                    cx,
                    cy,
                    true,
                    LayerKind::Mesh3D {
                        primitive: Primitive3D::ExtrudedText {
                            text: "PRISM 3D".into(),
                            depth: 22.0,
                        },
                        base_color: [0.95, 0.75, 0.2, 1.0],
                        metallic: 0.75,
                        roughness: 0.2,
                        wireframe: false,
                    },
                );
                lyr.transform.rotation_deg = PropertyTrack::constant(Vec3::new(10.0, 22.0, 0.0));
                let _ = sess.execute(Command::AddLayer { comp_id: comp_id.clone(), layer: lyr });
                sess.selected_layer_id = Some(lid);
                ui.close();
            }
        });

        ui.menu_button("Camera", |ui| {
            for (preset, lbl) in [
                (CameraViewPreset::ActiveCamera, "Active Camera"),
                (CameraViewPreset::Perspective, "Custom Perspective"),
                (CameraViewPreset::Front, "Front View"),
                (CameraViewPreset::Top, "Top View"),
                (CameraViewPreset::Left, "Left View"),
            ] {
                if ui.selectable_label(sess.camera_view == preset, lbl).clicked() {
                    sess.camera_view = preset;
                    sess.request_preview_refresh();
                    ui.close();
                }
            }
            ui.separator();
            if ui.checkbox(&mut sess.wireframe_3d, "3D Wireframe").changed() {
                sess.request_preview_refresh();
            }
        });

        ui.menu_button("Work Area", |ui| {
            if ui.button("Set In (B)").clicked() {
                let _ = sess.execute(Command::SetWorkArea {
                    comp_id: Some(comp_id.clone()),
                    sequence_id: None,
                    work_in: Some(sess.project.playhead),
                    work_out: comp.work_out,
                });
                ui.close();
            }
            if ui.button("Set Out (N)").clicked() {
                let _ = sess.execute(Command::SetWorkArea {
                    comp_id: Some(comp_id.clone()),
                    sequence_id: None,
                    work_in: comp.work_in,
                    work_out: Some(sess.project.playhead),
                });
                ui.close();
            }
            if ui.button("Trim Comp to Work Area").clicked() {
                let _ = sess.execute(Command::TrimCompToWorkArea { comp_id: comp_id.clone() });
                ui.close();
            }
        });

        ui.separator();
        ui.label(egui::RichText::new("Props:").small().weak());
        for (code, tip) in [
            ("All", "Show all properties"),
            ("P", "Position (P)"),
            ("S", "Scale (S)"),
            ("R", "Rotation (R)"),
            ("T", "Opacity (T)"),
            ("A", "Anchor Point (A)"),
            ("U", "Keyframed Properties (U)"),
        ] {
            if ui.selectable_label(state.ae_prop_filter == code, code).on_hover_text(tip).clicked() {
                state.ae_prop_filter = code.into();
            }
        }
    });

    ui.separator();

    let layer_choices: Vec<(String, String)> = comp
        .layers
        .iter()
        .map(|l| (l.id.clone(), l.name.clone()))
        .collect();

    egui::ScrollArea::vertical().show(ui, |ui| {
        for layer in &comp.layers {
            let is_sel = sess.selected_layer_id.as_deref() == Some(&layer.id);
            ui.horizontal_wrapped(|ui| {
                // Eye / Solo / 3D / Lock layer switches
                if ui.small_button(if layer.enabled { "Eye" } else { "Off" }).clicked() {
                    let _ = sess.execute(Command::SetLayerFlags {
                        comp_id: comp_id.clone(),
                        layer_id: layer.id.clone(),
                        enabled: !layer.enabled,
                        solo: layer.solo,
                        is_3d: layer.is_3d,
                        locked: layer.locked,
                        parent_id: layer.parent_id.clone(),
                        track_matte: layer.track_matte,
                    });
                }
                if ui.selectable_label(layer.solo, "S").clicked() {
                    let _ = sess.execute(Command::SetLayerFlags {
                        comp_id: comp_id.clone(),
                        layer_id: layer.id.clone(),
                        enabled: layer.enabled,
                        solo: !layer.solo,
                        is_3d: layer.is_3d,
                        locked: layer.locked,
                        parent_id: layer.parent_id.clone(),
                        track_matte: layer.track_matte,
                    });
                }
                if ui.selectable_label(layer.is_3d, "3D").clicked() {
                    let _ = sess.execute(Command::SetLayerFlags {
                        comp_id: comp_id.clone(),
                        layer_id: layer.id.clone(),
                        enabled: layer.enabled,
                        solo: layer.solo,
                        is_3d: !layer.is_3d,
                        locked: layer.locked,
                        parent_id: layer.parent_id.clone(),
                        track_matte: layer.track_matte,
                    });
                }
                if ui.selectable_label(layer.locked, "L").on_hover_text("Lock / Unlock Layer").clicked() {
                    let _ = sess.execute(Command::SetLayerFlags {
                        comp_id: comp_id.clone(),
                        layer_id: layer.id.clone(),
                        enabled: layer.enabled,
                        solo: layer.solo,
                        is_3d: layer.is_3d,
                        locked: !layer.locked,
                        parent_id: layer.parent_id.clone(),
                        track_matte: layer.track_matte,
                    });
                }
                let lbl_resp = ui.selectable_label(is_sel, egui::RichText::new(&layer.name).strong().color(if is_sel { ACCENT_CYAN } else { Color32::WHITE }));
                if lbl_resp.clicked() {
                    sess.selected_layer_id = Some(layer.id.clone());
                }
                lbl_resp.context_menu(|ui| {
                    sess.selected_layer_id = Some(layer.id.clone());
                    let cx = comp.width as f32 * 0.5;
                    let cy = comp.height as f32 * 0.5;
                    let next_n = sess.project.next_id;
                    ui.label(egui::RichText::new(&layer.name).strong().color(ACCENT_CYAN));
                    ui.separator();
                    ui.menu_button("New", |ui| {
                        if ui.button("Null Object (Ctrl+Alt+Shift+Y)").clicked() {
                            let lid = format!("lyr_null_{next_n}");
                            let _ = sess.execute(Command::AddLayer { comp_id: comp_id.clone(), layer: make_layer(lid.clone(), "Null Object", cx, cy, true, LayerKind::Null) });
                            sess.selected_layer_id = Some(lid);
                            ui.close();
                        }
                        if ui.button("3D Camera (Ctrl+Alt+Shift+C)").clicked() {
                            let lid = format!("lyr_cam_{next_n}");
                            let mut lyr = make_layer(lid.clone(), "3D Camera (35mm)", cx, cy, true, LayerKind::Camera3D { fov_deg: 45.0, focal_length_mm: 35.0, depth_of_field: false, aperture: 2.8, focus_distance: 900.0 });
                            lyr.transform.position = PropertyTrack::constant(Vec3::new(cx as f64, cy as f64, -900.0));
                            let _ = sess.execute(Command::AddLayer { comp_id: comp_id.clone(), layer: lyr });
                            sess.selected_layer_id = Some(lid);
                            ui.close();
                        }
                        if ui.button("3D Light (Ctrl+Alt+Shift+L)").clicked() {
                            let lid = format!("lyr_lgt_{next_n}");
                            let lyr = make_layer(lid.clone(), "3D Key Light", cx + 220.0, cy - 180.0, true, LayerKind::Light3D { kind: LightKind::Point, color: [1.0, 0.96, 0.9], intensity: 1.6, cone_angle_deg: 60.0, casts_shadows: true });
                            let _ = sess.execute(Command::AddLayer { comp_id: comp_id.clone(), layer: lyr });
                            sess.selected_layer_id = Some(lid);
                            ui.close();
                        }
                        if ui.button("Adjustment Layer (Ctrl+Alt+Y)").clicked() {
                            let lid = format!("lyr_adj_{next_n}");
                            let _ = sess.execute(Command::AddLayer { comp_id: comp_id.clone(), layer: make_layer(lid.clone(), "Adjustment Layer", cx, cy, false, LayerKind::Adjustment) });
                            sess.selected_layer_id = Some(lid);
                            ui.close();
                        }
                        if ui.button("Solid Layer (Ctrl+Y)").clicked() {
                            let lid = format!("lyr_sld_{next_n}");
                            let _ = sess.execute(Command::AddLayer { comp_id: comp_id.clone(), layer: make_layer(lid.clone(), "Solid Layer", cx, cy, false, LayerKind::Solid { color: [0.14, 0.22, 0.38, 1.0] }) });
                            sess.selected_layer_id = Some(lid);
                            ui.close();
                        }
                    });
                    ui.menu_button("Transform", |ui| {
                        if ui.button("Center in Comp").clicked() {
                            let tf = layer.transform.evaluate(sess.project.playhead);
                            let _ = sess.execute(Command::UpdateLayerTransform {
                                comp_id: comp_id.clone(),
                                layer_id: layer.id.clone(),
                                position: Vec3::new(cx as f64, cy as f64, tf.position.z),
                                scale: tf.scale_pct,
                                rotation_deg: Vec3::new(tf.rotation_x_deg, tf.rotation_y_deg, tf.rotation_z_deg),
                                opacity: tf.opacity_pct,
                            });
                            ui.close();
                        }
                        if ui.button("Reset Transform").clicked() {
                            let _ = sess.execute(Command::UpdateLayerTransform {
                                comp_id: comp_id.clone(),
                                layer_id: layer.id.clone(),
                                position: Vec3::new(cx as f64, cy as f64, 0.0),
                                scale: Vec3::new(100.0, 100.0, 100.0),
                                rotation_deg: Vec3::ZERO,
                                opacity: 100.0,
                            });
                            ui.close();
                        }
                        if ui.button(if layer.is_3d { "Disable 3D Layer" } else { "Enable 3D Layer" }).clicked() {
                            let _ = sess.execute(Command::SetLayerFlags {
                                comp_id: comp_id.clone(),
                                layer_id: layer.id.clone(),
                                enabled: layer.enabled,
                                solo: layer.solo,
                                is_3d: !layer.is_3d,
                                locked: layer.locked,
                                parent_id: layer.parent_id.clone(),
                                track_matte: layer.track_matte,
                            });
                            ui.close();
                        }
                    });
                    ui.menu_button("Keyframe Assistant", |ui| {
                        if ui.button("Easy Ease Position (F9)").clicked() {
                            let tf = layer.transform.evaluate(sess.project.playhead);
                            let _ = sess.execute(Command::AddLayerKeyframe {
                                comp_id: comp_id.clone(),
                                layer_id: layer.id.clone(),
                                property: "position".into(),
                                time: sess.project.playhead,
                                val_vec: Some(tf.position),
                                val_scalar: None,
                                easing: InterpType::EasyEase,
                            });
                            ui.close();
                        }
                        if ui.button("Easy Ease Scale").clicked() {
                            let tf = layer.transform.evaluate(sess.project.playhead);
                            let _ = sess.execute(Command::AddLayerKeyframe {
                                comp_id: comp_id.clone(),
                                layer_id: layer.id.clone(),
                                property: "scale".into(),
                                time: sess.project.playhead,
                                val_vec: Some(tf.scale_pct),
                                val_scalar: None,
                                easing: InterpType::EasyEase,
                            });
                            ui.close();
                        }
                        if ui.button("Easy Ease Rotation").clicked() {
                            let tf = layer.transform.evaluate(sess.project.playhead);
                            let _ = sess.execute(Command::AddLayerKeyframe {
                                comp_id: comp_id.clone(),
                                layer_id: layer.id.clone(),
                                property: "rotation".into(),
                                time: sess.project.playhead,
                                val_vec: Some(Vec3::new(tf.rotation_x_deg, tf.rotation_y_deg, tf.rotation_z_deg)),
                                val_scalar: None,
                                easing: InterpType::EasyEase,
                            });
                            ui.close();
                        }
                        if ui.button("Easy Ease Opacity").clicked() {
                            let tf = layer.transform.evaluate(sess.project.playhead);
                            let _ = sess.execute(Command::AddLayerKeyframe {
                                comp_id: comp_id.clone(),
                                layer_id: layer.id.clone(),
                                property: "opacity".into(),
                                time: sess.project.playhead,
                                val_vec: None,
                                val_scalar: Some(tf.opacity_pct),
                                easing: InterpType::EasyEase,
                            });
                            ui.close();
                        }
                    });
                    ui.separator();
                    if ui.button("Pre-compose... (Ctrl+Shift+C)").clicked() {
                        let _ = sess.execute(Command::PrecomposeLayers {
                            comp_id: comp_id.clone(),
                            layer_ids: vec![layer.id.clone()],
                            new_comp_name: format!("{} Pre-Comp", layer.name),
                        });
                        ui.close();
                    }
                    if ui.button("Duplicate Layer (Ctrl+D)").clicked() {
                        let mut dup = layer.clone();
                        dup.id = format!("lyr_dup_{next_n}");
                        dup.name = format!("{} Copy", dup.name);
                        let _ = sess.execute(Command::AddLayer { comp_id: comp_id.clone(), layer: dup });
                        ui.close();
                    }
                    if ui.button(egui::RichText::new("Delete Layer (Del)").color(ACCENT_RED)).clicked() {
                        let _ = sess.execute(Command::RemoveLayer { comp_id: comp_id.clone(), layer_id: layer.id.clone() });
                        sess.selected_layer_id = None;
                        ui.close();
                    }
                });

                // Parent selector
                let parent_lbl = layer
                    .parent_id
                    .as_ref()
                    .and_then(|pid| layer_choices.iter().find(|(id, _)| id == pid))
                    .map(|(_, nm)| nm.as_str())
                    .unwrap_or("No Parent");
                egui::ComboBox::from_id_salt(("parent_cb", &layer.id))
                    .width(90.0)
                    .selected_text(parent_lbl)
                    .show_ui(ui, |ui| {
                        if ui.selectable_label(layer.parent_id.is_none(), "No Parent").clicked() {
                            let _ = sess.execute(Command::SetLayerFlags {
                                comp_id: comp_id.clone(),
                                layer_id: layer.id.clone(),
                                enabled: layer.enabled,
                                solo: layer.solo,
                                is_3d: layer.is_3d,
                                locked: layer.locked,
                                parent_id: None,
                                track_matte: layer.track_matte,
                            });
                        }
                        for (pid, pname) in &layer_choices {
                            if pid == &layer.id {
                                continue;
                            }
                            if ui.selectable_label(layer.parent_id.as_deref() == Some(pid), pname).clicked() {
                                let _ = sess.execute(Command::SetLayerFlags {
                                    comp_id: comp_id.clone(),
                                    layer_id: layer.id.clone(),
                                    enabled: layer.enabled,
                                    solo: layer.solo,
                                    is_3d: layer.is_3d,
                                    locked: layer.locked,
                                    parent_id: Some(pid.clone()),
                                    track_matte: layer.track_matte,
                                });
                            }
                        }
                    });

                // Track Matte selector
                let mut tm = layer.track_matte;
                let tm_lbl = match tm {
                    TrackMatteMode::None => "Matte:Off",
                    TrackMatteMode::Alpha => "Matte:Alpha",
                    TrackMatteMode::AlphaInverted => "Matte:A-Inv",
                    TrackMatteMode::Luma => "Matte:Luma",
                    TrackMatteMode::LumaInverted => "Matte:L-Inv",
                };
                egui::ComboBox::from_id_salt(("tm_cb", &layer.id))
                    .width(82.0)
                    .selected_text(tm_lbl)
                    .show_ui(ui, |ui| {
                        let mut changed = false;
                        changed |= ui.selectable_value(&mut tm, TrackMatteMode::None, "None").clicked();
                        changed |= ui.selectable_value(&mut tm, TrackMatteMode::Alpha, "Alpha Matte").clicked();
                        changed |= ui.selectable_value(&mut tm, TrackMatteMode::AlphaInverted, "Alpha Inv").clicked();
                        changed |= ui.selectable_value(&mut tm, TrackMatteMode::Luma, "Luma Matte").clicked();
                        changed |= ui.selectable_value(&mut tm, TrackMatteMode::LumaInverted, "Luma Inv").clicked();
                        if changed {
                            let _ = sess.execute(Command::SetLayerFlags {
                                comp_id: comp_id.clone(),
                                layer_id: layer.id.clone(),
                                enabled: layer.enabled,
                                solo: layer.solo,
                                is_3d: layer.is_3d,
                                locked: layer.locked,
                                parent_id: layer.parent_id.clone(),
                                track_matte: tm,
                            });
                        }
                    });

                ui.label(format!("fx:{} m:{}", layer.effects.len(), layer.masks.len()));
                let tf = layer.transform.evaluate(sess.project.playhead);
                if ui.small_button("Key Pos").clicked() {
                    let _ = sess.execute(Command::AddLayerKeyframe {
                        comp_id: comp_id.clone(),
                        layer_id: layer.id.clone(),
                        property: "position".into(),
                        time: sess.project.playhead,
                        val_vec: Some(tf.position),
                        val_scalar: None,
                        easing: InterpType::EasyEase,
                    });
                }
                if ui.small_button("Key Scale").clicked() {
                    let _ = sess.execute(Command::AddLayerKeyframe {
                        comp_id: comp_id.clone(),
                        layer_id: layer.id.clone(),
                        property: "scale".into(),
                        time: sess.project.playhead,
                        val_vec: Some(tf.scale_pct),
                        val_scalar: None,
                        easing: InterpType::EasyEase,
                    });
                }
                if ui.small_button("Key Rot").clicked() {
                    let _ = sess.execute(Command::AddLayerKeyframe {
                        comp_id: comp_id.clone(),
                        layer_id: layer.id.clone(),
                        property: "rotation_z".into(),
                        time: sess.project.playhead,
                        val_vec: Some(Vec3::new(tf.rotation_x_deg, tf.rotation_y_deg, tf.rotation_z_deg)),
                        val_scalar: None,
                        easing: InterpType::EasyEase,
                    });
                }
                if ui.small_button("Key Op").clicked() {
                    let _ = sess.execute(Command::AddLayerKeyframe {
                        comp_id: comp_id.clone(),
                        layer_id: layer.id.clone(),
                        property: "opacity".into(),
                        time: sess.project.playhead,
                        val_vec: None,
                        val_scalar: Some(tf.opacity_pct),
                        easing: InterpType::EasyEase,
                    });
                }
                if ui.small_button("Delete").clicked() {
                    let _ = sess.execute(Command::RemoveLayer {
                        comp_id: comp_id.clone(),
                        layer_id: layer.id.clone(),
                    });
                }
            });

            // Keyframe timeline bar per layer
            let (kr, kp) = ui.allocate_painter(EguiVec2::new(ui.available_width().max(200.0), 14.0), Sense::click());
            kp.rect_filled(kr.rect, CornerRadius::same(2), Color32::from_rgb(18, 22, 30));
            let comp_dur = comp.duration.to_seconds().max(1.0) as f32;
            let bar_x0 = kr.rect.left() + (layer.in_tick.to_seconds() as f32 / comp_dur).clamp(0.0, 1.0) * kr.rect.width();
            let bar_x1 = kr.rect.left() + (layer.out_tick.to_seconds() as f32 / comp_dur).clamp(0.0, 1.0) * kr.rect.width();
            kp.rect_filled(
                Rect::from_min_max(pos2(bar_x0, kr.rect.top() + 2.0), pos2(bar_x1.max(bar_x0 + 6.0), kr.rect.bottom() - 2.0)),
                CornerRadius::same(2),
                Color32::from_rgb(48, 86, 130),
            );
            for kf in &layer.transform.position.keyframes {
                let kx = kr.rect.left() + (kf.time.to_seconds() as f32 / comp_dur).clamp(0.0, 1.0) * kr.rect.width();
                kp.circle_filled(pos2(kx, kr.rect.center().y), 4.0, ACCENT_AMBER);
            }
            let ph_x = kr.rect.left() + (sess.project.playhead.to_seconds() as f32 / comp_dur).clamp(0.0, 1.0) * kr.rect.width();
            kp.line_segment([pos2(ph_x, kr.rect.top()), pos2(ph_x, kr.rect.bottom())], Stroke::new(1.5, ACCENT_RED));
        }
    });
    let _ = state;
}

/// Interactive Value & Speed Graph Editor, Expression Box & Conventional Pyramidal LK Tracker.
pub fn draw_motion_graph_panel(ui: &mut Ui, sess: &mut EditorSession, state: &mut TimelineState) {
    let Some(comp_id) = sess.project.active_comp_id.clone() else {
        ui.label("Open a Motion Composition to view Graph Editor.");
        return;
    };
    let Some(comp) = sess.project.find_comp(&comp_id).cloned() else {
        return;
    };
    let Some(layer_id) = sess.selected_layer_id.clone() else {
        ui.label("Select a layer to inspect keyframes & expressions.");
        return;
    };
    let Some(layer) = comp.layers.iter().find(|l| l.id == layer_id) else {
        return;
    };

    ui.horizontal_wrapped(|ui| {
        ui.label(egui::RichText::new("Graph Editor & Expressions").strong());
        ui.separator();
        ui.selectable_value(&mut state.graph_speed_mode, false, "Value Graph");
        ui.selectable_value(&mut state.graph_speed_mode, true, "Speed Graph");
        ui.separator();
        ui.label("Expr:");
        egui::ComboBox::from_id_salt("expr_prop_cb")
            .width(88.0)
            .selected_text(&state.expr_draft_prop)
            .show_ui(ui, |ui| {
                for p in ["position", "rotation_z", "scale", "opacity"] {
                    ui.selectable_value(&mut state.expr_draft_prop, p.into(), p);
                }
            });
        ui.text_edit_singleline(&mut state.expr_draft_code);
        if ui.button("Apply Expr").clicked() {
            let _ = sess.execute(Command::SetTransformExpression {
                comp_id: comp_id.clone(),
                layer_id: layer_id.clone(),
                property: state.expr_draft_prop.clone(),
                expression: state.expr_draft_code.clone(),
            });
        }
        if ui.button("Track Motion Center (Pyramidal LK)").clicked() {
            if let Some(cur) = sess.latest_preview.as_ref() {
                let res = track_point_pyramidal(
                    cur,
                    cur,
                    MathVec2::new(cur.width as f64 * 0.5, cur.height as f64 * 0.5),
                    8,
                    20,
                );
                let fps = comp.fps.as_f64().max(1.0);
                let f_idx = (sess.project.playhead.to_seconds() * fps).round() as i64;
                let mut tp = TrackPoint {
                    id: format!("tp_{}", layer.trackers.len() + 1),
                    name: "Point Tracker 1".into(),
                    start_frame: f_idx,
                    search_radius_px: 20,
                    samples: Default::default(),
                };
                tp.samples.insert(f_idx, res.pos_px);
                let _ = sess.execute(Command::RecordTrackerSamples {
                    comp_id: comp_id.clone(),
                    layer_id: layer_id.clone(),
                    tracker: tp,
                });
                sess.status_banner = format!(
                    "Pyramidal LK Locked: ({:.1}, {:.1}) conf={:.2}",
                    res.pos_px.x, res.pos_px.y, res.confidence
                );
            }
        }
        ui.separator();
        ui.label("Prop:");
        egui::ComboBox::from_id_salt("graph_prop_cb")
            .width(86.0)
            .selected_text(&state.graph_prop)
            .show_ui(ui, |ui| {
                for p in ["position.x", "position.y", "scale.x", "rotation_z", "opacity"] {
                    ui.selectable_value(&mut state.graph_prop, p.into(), p);
                }
            });
        ui.label("Ease:");
        egui::ComboBox::from_id_salt("graph_ease_cb")
            .width(80.0)
            .selected_text(format!("{:?}", state.graph_easing))
            .show_ui(ui, |ui| {
                for e in [InterpType::Linear, InterpType::EasyEase, InterpType::EaseIn, InterpType::EaseOut, InterpType::Hold] {
                    ui.selectable_value(&mut state.graph_easing, e, format!("{e:?}"));
                }
            });
    });

    // Interactive Curve Plot with Draggable Keyframe Nodes (Value or Speed Derivative)
    let avail = ui.available_size();
    let (r, painter) = ui.allocate_painter(
        EguiVec2::new(avail.x.max(160.0), avail.y.clamp(85.0, 190.0)),
        Sense::click_and_drag(),
    );
    painter.rect_filled(r.rect, CornerRadius::same(4), Color32::from_rgb(13, 16, 22));
    let dur = comp.duration.to_seconds().max(1.0);
    let eval_norm = |t: Tick| -> f32 {
        match state.graph_prop.as_str() {
            "position.y" => (layer.transform.position.evaluate(t).y / comp.height.max(1) as f64).clamp(0.0, 1.0) as f32,
            "scale.x" => (layer.transform.scale.evaluate(t).x / 300.0).clamp(0.0, 1.0) as f32,
            "rotation_z" => ((layer.transform.rotation_deg.evaluate(t).z + 180.0) / 360.0).clamp(0.0, 1.0) as f32,
            "opacity" => (layer.transform.opacity.evaluate(t) / 100.0).clamp(0.0, 1.0) as f32,
            _ => (layer.transform.position.evaluate(t).x / comp.width.max(1) as f64).clamp(0.0, 1.0) as f32,
        }
    };
    let steps = 56usize;
    let dt_s = 1.0 / 60.0;
    let mut prev_pt = None;
    for i in 0..=steps {
        let u = i as f64 / steps as f64;
        let t_sec = u * dur;
        let t = Tick::from_seconds(t_sec);
        let ny = if state.graph_speed_mode {
            let v0 = eval_norm(Tick::from_seconds((t_sec - dt_s).max(0.0)));
            let v1 = eval_norm(Tick::from_seconds((t_sec + dt_s).min(dur)));
            ((v1 - v0).abs() / (2.0 * dt_s as f32)).clamp(0.0, 1.0)
        } else {
            eval_norm(t)
        };
        let pt = pos2(
            r.rect.left() + u as f32 * r.rect.width(),
            r.rect.bottom() - ny * (r.rect.height() - 16.0) - 8.0,
        );
        if let Some(p0) = prev_pt {
            painter.line_segment([p0, pt], Stroke::new(2.0, if state.graph_speed_mode { ACCENT_AMBER } else { ACCENT_CYAN }));
        }
        prev_pt = Some(pt);
    }
    let kf_times: Vec<Tick> = match state.graph_prop.as_str() {
        "scale.x" => layer.transform.scale.keyframes.iter().map(|k| k.time).collect(),
        "rotation_z" => layer.transform.rotation_deg.keyframes.iter().map(|k| k.time).collect(),
        "opacity" => layer.transform.opacity.keyframes.iter().map(|k| k.time).collect(),
        _ => layer.transform.position.keyframes.iter().map(|k| k.time).collect(),
    };
    let mut kf_pts = Vec::with_capacity(kf_times.len());
    for (ki, kt) in kf_times.iter().enumerate() {
        let u = (kt.to_seconds() / dur).clamp(0.0, 1.0) as f32;
        let ny = eval_norm(*kt);
        let pt = pos2(
            r.rect.left() + u * r.rect.width(),
            r.rect.bottom() - ny * (r.rect.height() - 16.0) - 8.0,
        );
        kf_pts.push(pt);
        let rad = if state.dragging_kf_idx == Some(ki) { 7.0 } else { 5.0 };
        painter.circle_filled(pt, rad, ACCENT_VIOLET);
    }

    if r.drag_started() {
        if let Some(pos) = r.interact_pointer_pos() {
            state.dragging_kf_idx = kf_pts
                .iter()
                .enumerate()
                .filter_map(|(i, p)| {
                    let d = p.distance(pos);
                    if d < 18.0 { Some((i, d)) } else { None }
                })
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(i, _)| i);
        }
    }
    if r.dragged() && !state.graph_speed_mode {
        if let (Some(idx), Some(pos)) = (state.dragging_kf_idx, r.interact_pointer_pos()) {
            let new_t = Tick::from_seconds(((pos.x - r.rect.left()) / r.rect.width()).clamp(0.0, 1.0) as f64 * dur);
            let ny = ((r.rect.bottom() - 8.0 - pos.y) / (r.rect.height() - 16.0).max(1.0)).clamp(0.0, 1.0) as f64;
            let tf = layer.transform.evaluate(new_t);
            let old_t = kf_times.get(idx).copied().unwrap_or(new_t);
            let (prop_name, v_opt, s_opt) = match state.graph_prop.as_str() {
                "position.y" => ("position", Some(Vec3::new(tf.position.x, ny * comp.height.max(1) as f64, tf.position.z)), None),
                "scale.x" => ("scale", Some(Vec3::new(ny * 300.0, tf.scale_pct.y, tf.scale_pct.z)), None),
                "rotation_z" => ("rotation_z", Some(Vec3::new(tf.rotation_x_deg, tf.rotation_y_deg, ny * 360.0 - 180.0)), None),
                "opacity" => ("opacity", None, Some(ny * 100.0)),
                _ => ("position", Some(Vec3::new(ny * comp.width.max(1) as f64, tf.position.y, tf.position.z)), None),
            };
            let _ = sess.execute_coalesced(
                "graph_kf_drag",
                Command::AddLayerKeyframe {
                    comp_id: comp_id.clone(),
                    layer_id: layer_id.clone(),
                    property: prop_name.into(),
                    time: old_t,
                    val_vec: v_opt,
                    val_scalar: s_opt,
                    easing: state.graph_easing,
                },
            );
        }
    }
    if r.drag_stopped() {
        state.dragging_kf_idx = None;
    }
}

fn add_transition_to_selected_clip(
    sess: &mut EditorSession,
    seq: &Sequence,
    seq_id: &str,
    kind: TransitionKind,
    duration_sec: f32,
    feather: f32,
    angle_deg: f32,
) {
    let Some((trk_id, clip_id)) = sess.selected_clip.clone() else {
        return;
    };
    let Some(trk) = seq.tracks.iter().find(|t| t.id == trk_id) else {
        return;
    };
    let Some(clip) = trk.clips.iter().find(|c| c.id == clip_id) else {
        return;
    };
    let neighbor = trk
        .clips
        .iter()
        .find(|c| c.id != clip_id && c.timeline_start >= clip.timeline_start);
    let tr = TransitionAttachment {
        id: format!("tr_{}_{}", clip_id, sess.project.next_id),
        left_clip_id: Some(clip.id.clone()),
        right_clip_id: neighbor.map(|n| n.id.clone()),
        kind,
        duration: Tick::from_seconds(duration_sec.clamp(0.1, 4.0) as f64),
        center_tick: Tick(clip.timeline_start.0 + clip.timeline_duration.0),
        feather: feather.clamp(0.0, 0.5),
        angle_deg,
    };
    let _ = sess.execute(Command::AddClipTransition {
        sequence_id: seq_id.to_string(),
        track_id: trk_id,
        transition: tr,
    });
}

fn apply_roll_to_selected(sess: &mut EditorSession, seq: &Sequence, seq_id: &str, delta_tick: Tick) {
    let Some((trk_id, clip_id)) = sess.selected_clip.clone() else {
        return;
    };
    let Some(trk) = seq.tracks.iter().find(|t| t.id == trk_id) else {
        return;
    };
    let Some(clip) = trk.clips.iter().find(|c| c.id == clip_id) else {
        return;
    };
    let Some(right) = trk
        .clips
        .iter()
        .filter(|c| c.id != clip_id && c.timeline_start >= clip.timeline_start)
        .min_by_key(|c| c.timeline_start.0)
    else {
        return;
    };
    let _ = sess.execute(Command::RollEdit {
        sequence_id: seq_id.to_string(),
        track_id: trk_id,
        left_clip_id: clip_id,
        right_clip_id: right.id.clone(),
        delta_tick,
    });
}

fn apply_time_stretch_to_selected(sess: &mut EditorSession, seq_id: &str, stretch_pct: f64) {
    let Some((track_id, clip_id)) = sess.selected_clip.clone() else {
        return;
    };
    let _ = sess.execute(Command::TimeStretchClip {
        sequence_id: seq_id.to_string(),
        track_id,
        clip_id,
        stretch_pct,
    });
}

fn make_timeline_clip(
    id: String,
    name: &str,
    source: ClipSource,
    timeline_start: Tick,
    timeline_duration: Tick,
) -> TimelineClip {
    TimelineClip {
        id,
        name: name.into(),
        source,
        timeline_start,
        timeline_duration,
        source_in: Tick::ZERO,
        speed: 1.0,
        enabled: true,
        locked: false,
        opacity: 1.0,
        blend_mode: BlendMode::Normal,
        transform: AnimatedTransform::default(),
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
    }
}

fn make_layer(id: String, name: &str, cx: f32, cy: f32, is_3d: bool, kind: LayerKind) -> Layer {
    Layer {
        id,
        name: name.into(),
        enabled: true,
        solo: false,
        locked: false,
        is_3d,
        parent_id: None,
        blend_mode: BlendMode::Normal,
        track_matte: TrackMatteMode::None,
        in_tick: Tick::ZERO,
        out_tick: Tick::from_seconds(10.0),
        start_offset: Tick::ZERO,
        motion_blur: false,
        kind,
        transform: AnimatedTransform::centered_at(cx, cy),
        masks: Vec::new(),
        effects: Vec::new(),
        grade: ColorGrade::default(),
        trackers: Vec::new(),
        styles: LayerStyles::default(),
        puppet_pins: Vec::new(),
    }
}

