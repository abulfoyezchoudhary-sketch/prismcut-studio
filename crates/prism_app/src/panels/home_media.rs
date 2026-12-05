//! Home Workspace (Quick Start Templates, Recent/Open, Onboarding Tutorial) &
//! Media Page (Bins, Native File Import Dialog, Thumbnail Cards, Waveform Strip, Proxy & Relink).

use crate::theme::{studio_card, ACCENT_AMBER, ACCENT_CYAN, ACCENT_GREEN, ACCENT_RED, ACCENT_VIOLET};
use egui::{Color32, ColorImage, CornerRadius, Sense, TextureHandle, TextureOptions, Ui, Vec2};
use prism_color::BlendMode;
use prism_engine::{Command, EditorSession, WorkspaceTab, ONBOARDING_STEPS};
use prism_math::PropertyTrack;
use prism_project::{
    AnimatedTransform, ClipSource, ColorGrade, Layer, LayerKind, LayerStyles,
    MediaStatus, Primitive3D, Project, TimelineClip, TrackKind, TrackMatteMode,
};
use prism_time::Tick;
use std::collections::BTreeMap;

pub struct HomeMediaState {
    pub thumb_textures: BTreeMap<String, TextureHandle>,
    pub project_title_buf: String,
    pub recent_projects: Vec<std::path::PathBuf>,
    pub new_proj_name: String,
    pub new_proj_res_idx: usize,
    pub new_proj_fps: u32,
    pub recent_search: String,
}

impl Default for HomeMediaState {
    fn default() -> Self {
        Self {
            thumb_textures: BTreeMap::new(),
            project_title_buf: String::new(),
            recent_projects: Vec::new(),
            new_proj_name: "Untitled Project".into(),
            new_proj_res_idx: 0,
            new_proj_fps: 30,
            recent_search: String::new(),
        }
    }
}

pub fn draw_home_workspace(ui: &mut Ui, sess: &mut EditorSession, state: &mut HomeMediaState) {
    if state.project_title_buf.is_empty() {
        state.project_title_buf = sess.project.name.clone();
    }

    egui::ScrollArea::vertical().show(ui, |ui| {
        ui.add_space(6.0);
        ui.heading(
            egui::RichText::new("Welcome to PrismCut Studio")
                .size(24.0)
                .strong()
                .color(ACCENT_CYAN),
        );
        ui.label("Professional Video Editing, Motion Graphics, 2D/3D Compositing, Color Grading, Audio & Visual Effects.");
        ui.label(egui::RichText::new("Made by RivalogStudio  |  Copyright (c) 2026 RivalogStudio").small().weak());
        ui.add_space(10.0);

        ui.columns(2, |cols| {
            let (left_col, right_col) = cols.split_at_mut(1);
            studio_card(&left_col[0]).show(&mut left_col[0], |ui| {
                ui.heading(egui::RichText::new("Project Manager — New Project").color(ACCENT_CYAN));
                ui.add_space(6.0);

                ui.horizontal(|ui| {
                    ui.label("Name:");
                    ui.add(egui::TextEdit::singleline(&mut state.new_proj_name).desired_width(210.0));
                });
                const RES_PRESETS: &[(&str, u32, u32)] = &[
                    ("1920x1080 — 16:9 YouTube / HD", 1920, 1080),
                    ("1080x1920 — 9:16 Reels / Shorts", 1080, 1920),
                    ("3840x2160 — 4K Cinema Master", 3840, 2160),
                    ("1080x1080 — 1:1 Square", 1080, 1080),
                ];
                let res_idx = state.new_proj_res_idx.min(RES_PRESETS.len() - 1);
                ui.horizontal(|ui| {
                    ui.label("Format:");
                    egui::ComboBox::from_id_salt("home_res_preset")
                        .selected_text(RES_PRESETS[res_idx].0)
                        .width(210.0)
                        .show_ui(ui, |ui| {
                            for (i, &(lbl, _, _)) in RES_PRESETS.iter().enumerate() {
                                ui.selectable_value(&mut state.new_proj_res_idx, i, lbl);
                            }
                        });
                });
                ui.horizontal(|ui| {
                    ui.label("FPS:");
                    for fps in [24u32, 30, 60] {
                        ui.selectable_value(&mut state.new_proj_fps, fps, format!("{fps} fps"));
                    }
                });
                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    if ui.button(egui::RichText::new("+ Create New Project").strong().color(ACCENT_GREEN)).clicked() {
                        let (_, w, h) = RES_PRESETS[res_idx];
                        let nm = if state.new_proj_name.trim().is_empty() {
                            "Untitled Project"
                        } else {
                            state.new_proj_name.trim()
                        };
                        let mut p = Project::new_starter(nm);
                        p.width = w;
                        p.height = h;
                        p.fps = prism_time::FrameRate::new(state.new_proj_fps, 1, false).unwrap_or(prism_time::FrameRate::FPS_30);
                        if let Some(seq) = p.sequences.first_mut() {
                            seq.width = w;
                            seq.height = h;
                            seq.fps = p.fps;
                        }
                        if let Some(comp) = p.compositions.first_mut() {
                            comp.width = w;
                            comp.height = h;
                            comp.fps = p.fps;
                        }
                        *sess = EditorSession::new(p, sess.gpu.clone());
                        sess.active_tab = WorkspaceTab::Edit;
                    }
                    if ui.button("Open .prismproj...").clicked() {
                        if let Some(p) = crate::dialogs::FileDialog::new()
                            .add_filter("PrismCut Project", &["prismproj", "json"])
                            .pick_file()
                        {
                            let prefer_auto = prism_project::check_autosave_newer(&p).is_some();
                            let _ = sess.open_project_from(&p, prefer_auto);
                            if !state.recent_projects.contains(&p) {
                                state.recent_projects.insert(0, p);
                            }
                            sess.active_tab = WorkspaceTab::Edit;
                        }
                    }
                    if ui.button("+ Import Media...").clicked() {
                        if let Some(files) = crate::dialogs::FileDialog::new()
                            .add_filter("Media", &["mp4", "mov", "mkv", "avi", "png", "jpg", "jpeg", "wav", "mp3"])
                            .pick_files()
                        {
                            for path in files {
                                sess.enqueue_media_import_async(path);
                            }
                            sess.active_tab = WorkspaceTab::Media;
                        }
                    }
                    if ui.button("Import Alight Motion .xml...").clicked() {
                        if let Some(p) = crate::dialogs::FileDialog::new()
                            .add_filter("Alight Motion XML", &["xml"])
                            .pick_file()
                        {
                            if let Ok(txt) = std::fs::read_to_string(&p) {
                                let stem = p.file_stem().and_then(|n| n.to_str()).unwrap_or("AlightMotion");
                                let cid = format!("comp_am_{}", sess.project.next_id);
                                if let Ok(res) = prism_project::import_alight_motion_xml(&txt, cid.clone(), stem) {
                                    let proj_mut = std::sync::Arc::make_mut(&mut sess.project);
                                    proj_mut.next_id += 1;
                                    for pr in res.presets {
                                        proj_mut.custom_presets.push(pr);
                                    }
                                    proj_mut.compositions.push(res.comp);
                                    proj_mut.active_comp_id = Some(cid);
                                    sess.active_tab = WorkspaceTab::Motion;
                                    sess.request_preview_refresh();
                                }
                            }
                        }
                    }
                });

                ui.add_space(8.0);
                ui.separator();
                ui.label(egui::RichText::new("Quick Starter Templates:").strong().color(ACCENT_VIOLET));
                ui.horizontal_wrapped(|ui| {
                    if ui.small_button("1080p YouTube").clicked() {
                        let mut p = Project::new_starter("YouTube 1080p Starter");
                        p.width = 1920; p.height = 1080;
                        *sess = EditorSession::new(p, sess.gpu.clone());
                        sess.active_tab = WorkspaceTab::Edit;
                    }
                    if ui.small_button("9:16 Reels / Shorts").clicked() {
                        let mut p = Project::new_starter("Vertical Reels 9:16");
                        p.width = 1080; p.height = 1920;
                        if let Some(seq) = p.sequences.first_mut() { seq.width = 1080; seq.height = 1920; }
                        if let Some(comp) = p.compositions.first_mut() { comp.width = 1080; comp.height = 1920; }
                        *sess = EditorSession::new(p, sess.gpu.clone());
                        sess.active_tab = WorkspaceTab::Edit;
                    }
                    if ui.small_button("3D Neon Showcase").clicked() {
                        let mut p = Project::new_starter("3D Deep Glow Showcase");
                        if let Some(comp) = p.compositions.first_mut() {
                            comp.layers.push(Layer {
                                id: "lyr_showcase_cube".into(), name: "3D Neon Prism".into(),
                                enabled: true, solo: false, locked: false, is_3d: true,
                                parent_id: None, blend_mode: BlendMode::Normal, track_matte: TrackMatteMode::None,
                                in_tick: Tick::ZERO, out_tick: Tick::from_seconds(10.0), start_offset: Tick::ZERO, motion_blur: false,
                                kind: LayerKind::Mesh3D {
                                    primitive: Primitive3D::Cube, base_color: [0.22, 0.72, 1.0, 1.0],
                                    metallic: 0.65, roughness: 0.25, wireframe: false,
                                },
                                transform: {
                                    let mut t = AnimatedTransform::centered_at(640.0, 360.0);
                                    t.rotation_deg = PropertyTrack::constant(prism_math::Vec3::new(22.0, 34.0, 0.0));
                                    t
                                },
                                masks: Vec::new(), effects: Vec::new(), grade: ColorGrade::default(),
                                trackers: Vec::new(), styles: LayerStyles::default(), puppet_pins: Vec::new(),
                            });
                        }
                        *sess = EditorSession::new(p, sess.gpu.clone());
                        sess.active_tab = WorkspaceTab::Motion;
                    }
                    if ui.small_button("Retro VHS Look").clicked() {
                        let mut p = Project::new_starter("Retro VHS Look");
                        if let Some(seq) = p.sequences.first_mut() {
                            if let Some(trk) = seq.tracks.first_mut() {
                                if let Some(clp) = trk.clips.first_mut() {
                                    clp.grade.temperature = 0.22;
                                    clp.grade.contrast = 1.18;
                                    clp.grade.saturation = 1.25;
                                }
                            }
                        }
                        *sess = EditorSession::new(p, sess.gpu.clone());
                        sess.active_tab = WorkspaceTab::Color;
                    }
                    if ui.small_button("4K Cinema Master").clicked() {
                        let mut p = Project::new_starter("4K Cinema Master");
                        p.width = 3840; p.height = 2160;
                        *sess = EditorSession::new(p, sess.gpu.clone());
                        sess.active_tab = WorkspaceTab::Media;
                    }
                });
            });

            studio_card(&right_col[0]).show(&mut right_col[0], |ui| {
                ui.horizontal(|ui| {
                    ui.heading(egui::RichText::new("Recent Projects").color(ACCENT_AMBER));
                    ui.add(
                        egui::TextEdit::singleline(&mut state.recent_search)
                            .desired_width(140.0)
                            .hint_text("Search projects..."),
                    );
                });
                ui.add_space(4.0);
                if state.recent_projects.is_empty() {
                    ui.label(egui::RichText::new("No saved projects yet. Save a project (Ctrl+S) and it will appear here like CapCut / DaVinci Resolve.").small().weak());
                } else {
                    let rq = state.recent_search.trim().to_lowercase();
                    egui::ScrollArea::vertical().max_height(155.0).show(ui, |ui| {
                        for rp in state.recent_projects.clone() {
                            let lbl = rp.file_stem().and_then(|n| n.to_str()).unwrap_or("Project");
                            if !rq.is_empty() && !lbl.to_lowercase().contains(&rq) {
                                continue;
                            }
                            egui::Frame::new()
                                .fill(Color32::from_rgb(22, 26, 35))
                                .corner_radius(CornerRadius::same(6))
                                .inner_margin(egui::Margin::same(6))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.vertical(|ui| {
                                            ui.label(egui::RichText::new(lbl).strong().color(ACCENT_CYAN));
                                            ui.label(egui::RichText::new(rp.display().to_string()).small().weak());
                                        });
                                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                            if ui.button("Open").clicked() {
                                                let prefer_auto = prism_project::check_autosave_newer(&rp).is_some();
                                                let _ = sess.open_project_from(&rp, prefer_auto);
                                                sess.active_tab = WorkspaceTab::Edit;
                                            }
                                        });
                                    });
                                });
                            ui.add_space(4.0);
                        }
                    });
                }

                ui.add_space(8.0);
                ui.separator();
                ui.label(egui::RichText::new("Workstation Status").strong());
                if let Some(g) = &sess.gpu {
                    ui.colored_label(
                        ACCENT_GREEN,
                        format!(
                            "GPU: {} ({:?}, {} MB VRAM)",
                            g.capabilities.adapter_name,
                            g.capabilities.backend,
                            g.capabilities.vram_budget_bytes / (1024 * 1024)
                        ),
                    );
                } else {
                    ui.colored_label(ACCENT_AMBER, "CPU Rendering Active");
                }
                let encoders = prism_media::available_ffmpeg_encoders();
                ui.label(format!(
                    "FFmpeg Encoders: {} | {} FX | {} Presets | {} Transitions",
                    if encoders.is_empty() { "Ready".into() } else { encoders.iter().take(3).cloned().collect::<Vec<_>>().join(", ") },
                    sess.catalog.descriptors.len(),
                    sess.catalog.presets.len() + sess.project.custom_presets.len(),
                    prism_effects::TransitionKind::ALL.len()
                ));
            });
        });

        ui.add_space(12.0);
        studio_card(ui).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.heading(format!(
                    "Beginner Quick-Start Walkthrough ({}/9 Steps Done)",
                    sess.onboarding.completed_count()
                ));
                if ui.button(if sess.onboarding.visible { "Hide Guide" } else { "Show Guide" }).clicked() {
                    sess.onboarding.visible = !sess.onboarding.visible;
                }
            });
            if sess.onboarding.visible {
                ui.add_space(4.0);
                for step in ONBOARDING_STEPS {
                    let done = sess.onboarding.completed[step.index];
                    let active = sess.onboarding.current_step == step.index;
                    ui.horizontal(|ui| {
                        let badge = if done { "[DONE]" } else if active { "[NEXT]" } else { "[    ]" };
                        let col = if done { ACCENT_GREEN } else if active { ACCENT_CYAN } else { Color32::GRAY };
                        ui.label(egui::RichText::new(badge).monospace().color(col));
                        ui.label(egui::RichText::new(step.title).strong());
                        ui.label(format!("â€” {}", step.instruction));
                        if ui.small_button(format!("Open {}", step.recommended_workspace)).clicked() {
                            sess.active_tab = match step.recommended_workspace {
                                "Media" => WorkspaceTab::Media,
                                "Motion" => WorkspaceTab::Motion,
                                "Color" => WorkspaceTab::Color,
                                "Audio" => WorkspaceTab::Audio,
                                "Export" => WorkspaceTab::Export,
                                _ => WorkspaceTab::Edit,
                            };
                        }
                    });
                }
            }
        });
    });
}

pub fn draw_media_bins(ui: &mut Ui, sess: &mut EditorSession, state: &mut HomeMediaState) {
    ui.horizontal_wrapped(|ui| {
        ui.heading("Media Pool");
        if ui.button("+ Import Media...").clicked() {
            if let Some(files) = crate::dialogs::FileDialog::new()
                .add_filter("Media", &["mp4", "mov", "mkv", "png", "jpg", "jpeg", "wav", "mp3"])
                .pick_files()
            {
                for p in files {
                    sess.enqueue_media_import_async(p);
                }
            }
        }
        if ui.button("+ Image Seq...").clicked() {
            if let Some(first_file) = crate::dialogs::FileDialog::new()
                .add_filter("Images", &["png", "jpg", "jpeg", "tiff", "exr"])
                .pick_file()
            {
                if let Some(seq_info) = prism_media::detect_image_sequence(&first_file).filter(|s| s.frame_count > 1) {
                    let id = format!("ast_seq_{}", sess.project.next_id);
                    if let Ok(mut asset) = prism_media::import_media_asset(&first_file, id.clone()) {
                        asset.kind = prism_project::MediaKind::ImageSequence;
                        asset.name = format!("{} [{}f]", asset.name, seq_info.frame_count);
                        let fps = sess.project.fps.as_f64().max(1.0);
                        asset.duration = Tick::from_seconds(seq_info.frame_count as f64 / fps);
                        let ext = prism_project::v2::MediaAssetExt {
                            is_image_sequence: true,
                            sequence_pattern: Some(seq_info.pattern),
                            sequence_start_frame: seq_info.start_frame,
                            sequence_end_frame: seq_info.end_frame,
                            ..Default::default()
                        };
                        let _ = sess.execute(Command::AddMediaAsset { asset });
                        let _ = sess.execute(Command::UpdateMediaExt { asset_id: id, ext });
                    }
                } else {
                    sess.enqueue_media_import_async(first_file);
                }
            }
        }
        if ui.small_button("+ New Seq").clicked() {
            let n = sess.project.sequences.len() + 1;
            let _ = sess.execute(Command::CreateSequence {
                name: format!("Sequence {n}"),
                width: sess.project.width,
                height: sess.project.height,
                fps: sess.project.fps,
            });
        }
        if ui.small_button("+ New Comp").clicked() {
            let n = sess.project.compositions.len() + 1;
            let _ = sess.execute(Command::CreateComposition {
                name: format!("Comp {n}"),
                width: sess.project.width,
                height: sess.project.height,
                fps: sess.project.fps,
            });
        }
        if ui.small_button("+ New Node Graph").clicked() {
            let n = sess.project.node_graphs.len() + 1;
            let _ = sess.execute(Command::CreateNodeGraph {
                name: format!("VFX Comp {n}"),
                width: sess.project.width,
                height: sess.project.height,
            });
        }
        let mut use_proxy = sess.media_cache.use_proxies.load(std::sync::atomic::Ordering::Relaxed);
        if ui.checkbox(&mut use_proxy, "Proxies").changed() {
            sess.media_cache
                .use_proxies
                .store(use_proxy, std::sync::atomic::Ordering::Relaxed);
            sess.request_preview_refresh();
        }
    });
    ui.separator();

    let assets = sess.project.assets.clone();
    if assets.is_empty() {
        ui.label("No media assets yet. Click '+ Import Media...' above to add footage.");
        return;
    }

    egui::ScrollArea::vertical().show(ui, |ui| {
        for asset in assets {
            // Sync thumbnail texture if cached
            if !state.thumb_textures.contains_key(&asset.id) {
                if let Some(tb) = sess.media_cache.get_thumbnail(&asset.id) {
                    let rgba = tb.to_srgb_rgba8(true);
                    let img = ColorImage::from_rgba_unmultiplied([tb.width as usize, tb.height as usize], &rgba);
                    let tex = ui.ctx().load_texture(format!("thumb_{}", asset.id), img, TextureOptions::LINEAR);
                    state.thumb_textures.insert(asset.id.clone(), tex);
                }
            }

            let selected = sess.selected_asset_id.as_deref() == Some(&asset.id);
            studio_card(ui).show(ui, |ui| {
                ui.horizontal(|ui| {
                    if let Some(tex) = state.thumb_textures.get(&asset.id) {
                        ui.image((tex.id(), Vec2::new(88.0, 50.0)));
                    } else {
                        let (r, painter) = ui.allocate_painter(Vec2::new(88.0, 50.0), Sense::click());
                        let col = asset.solid_color.unwrap_or([0.2, 0.4, 0.8, 1.0]);
                        painter.rect_filled(
                            r.rect,
                            CornerRadius::same(4),
                            Color32::from_rgb((col[0] * 255.0) as u8, (col[1] * 255.0) as u8, (col[2] * 255.0) as u8),
                        );
                    }

                    ui.vertical(|ui| {
                        let title = if selected {
                            egui::RichText::new(&asset.name).strong().color(ACCENT_CYAN)
                        } else {
                            egui::RichText::new(&asset.name).strong()
                        };
                        if ui.selectable_label(selected, title).clicked() {
                            sess.selected_asset_id = Some(asset.id.clone());
                        }
                        let st_col = match asset.status {
                            MediaStatus::Online => ACCENT_GREEN,
                            MediaStatus::ProxyReady => ACCENT_VIOLET,
                            MediaStatus::Missing => ACCENT_RED,
                        };
                        ui.horizontal(|ui| {
                            ui.colored_label(st_col, format!("{:?}", asset.status));
                            ui.label(format!(
                                "{}x{} | {:.1}s | {}",
                                asset.width,
                                asset.height,
                                asset.duration.to_seconds(),
                                asset.codec
                            ));
                        });

                        // Mini audio waveform preview if asset has waveform peaks
                        if !asset.waveform_peaks.is_empty() {
                            let (wr, wp) = ui.allocate_painter(Vec2::new(220.0, 18.0), Sense::hover());
                            wp.rect_filled(wr.rect, CornerRadius::same(2), Color32::from_rgb(16, 20, 28));
                            let cy = wr.rect.center().y;
                            let step = wr.rect.width() / asset.waveform_peaks.len().max(1) as f32;
                            for (i, &pk) in asset.waveform_peaks.iter().enumerate() {
                                let x = wr.rect.left() + i as f32 * step;
                                let hh = (pk.clamp(0.0, 1.0) * 8.0).max(1.0);
                                wp.line_segment(
                                    [egui::pos2(x, cy - hh), egui::pos2(x, cy + hh)],
                                    egui::Stroke::new(1.5, ACCENT_CYAN),
                                );
                            }
                        }

                        ui.horizontal_wrapped(|ui| {
                            if ui.small_button("Load in Source").clicked() {
                                sess.set_source_asset(asset.id.clone());
                                sess.active_tab = WorkspaceTab::Edit;
                            }
                            if ui.small_button("+ To Timeline").clicked() {
                                if let Some(sid) = sess.project.active_sequence_id.clone() {
                                    if let Some(seq) = sess.project.find_sequence(&sid) {
                                        if let Some(trk) = seq.tracks.iter().find(|t| t.kind == TrackKind::Video) {
                                            let end_t = trk.clips.iter().map(|c| c.timeline_start.0 + c.timeline_duration.0).max().unwrap_or(0);
                                            let trk_id = trk.id.clone();
                                            let clip_id = format!("clp_{}_{}", asset.id, sess.project.next_id);
                                            let clip = TimelineClip {
                                                id: clip_id.clone(),
                                                name: asset.name.clone(),
                                                source: ClipSource::MediaAsset { asset_id: asset.id.clone() },
                                                timeline_start: Tick(end_t),
                                                timeline_duration: if asset.duration.0 > 0 { asset.duration } else { Tick::from_seconds(3.0) },
                                                source_in: Tick::ZERO,
                                                speed: 1.0,
                                                enabled: true,
                                                locked: false,
                                                opacity: 1.0,
                                                blend_mode: BlendMode::Normal,
                                                transform: AnimatedTransform::centered_at(
                                                    sess.project.width as f32 * 0.5,
                                                    sess.project.height as f32 * 0.5,
                                                ),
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
                                                track_id: trk_id.clone(),
                                                clip,
                                            });
                                            sess.selected_clip = Some((trk_id, clip_id));
                                        }
                                    }
                                }
                            }
                            if ui.small_button("+ To Comp").clicked() {
                                if let Some(cid) = sess.project.active_comp_id.clone() {
                                    let lid = format!("lyr_{}_{}", asset.id, sess.project.next_id);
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
                                        out_tick: Tick::from_seconds(10.0),
                                        start_offset: Tick::ZERO,
                                        motion_blur: false,
                                        kind: LayerKind::Media {
                                            asset_id: asset.id.clone(),
                                            trim_in: Tick::ZERO,
                                            speed: 1.0,
                                        },
                                        transform: AnimatedTransform::centered_at(
                                            sess.project.width as f32 * 0.5,
                                            sess.project.height as f32 * 0.5,
                                        ),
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
                            if asset.status == MediaStatus::Missing && ui.small_button("Relink...").clicked() {
                                if let Some(new_p) = crate::dialogs::FileDialog::new().pick_file() {
                                    let _ = sess.execute(Command::RelinkMediaAsset {
                                        asset_id: asset.id.clone(),
                                        new_path: new_p,
                                    });
                                }
                            }
                            if asset.status == MediaStatus::Online && asset.proxy_path.is_none() && ui.small_button("Proxy").clicked() {
                                let proxy_out = std::env::temp_dir().join(format!("prism_proxy_{}.mp4", asset.id));
                                sess.workers.request_proxy(asset.id.clone(), asset.path.clone(), proxy_out);
                            }
                        });
                    });
                });
            });
            ui.add_space(4.0);
        }
    });
}

