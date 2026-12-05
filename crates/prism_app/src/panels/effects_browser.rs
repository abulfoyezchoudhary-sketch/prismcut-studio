//! Effects & Presets Browser (Creative Keyword Search, Live Effect Thumbnails, Help Cards) &
//! Contextual Effect/Layer/Clip Inspector (Beginner Simplified vs Pro Full Controls + Layer Styles).

use crate::theme::{studio_card, ACCENT_AMBER, ACCENT_CYAN, ACCENT_GREEN, ACCENT_VIOLET};
use egui::{Color32, ColorImage, TextureHandle, TextureOptions, Ui, Vec2};
use prism_color::{BlendMode, PixelBuffer};
use prism_effects::{process_effect_cpu, EffectCategory, ParamKind, ParamValue};
use prism_engine::{Command, EditorSession, EffectTarget, WorkspaceMode};
use prism_math::keyframe::InterpType;
use prism_math::Vec3;
use prism_project::v2::{RetimeMode, StabilizeMode, TextAnimatorSpec};
use prism_project::{ClipSource, EffectInstance, EssentialControl, LayerKind, LayerStyles};
use prism_render::{solve_video_stabilization, FrameSource};
use prism_time::Tick;
use std::collections::BTreeMap;

const TEXT_PRESETS: &[&str] = &[
    "typewriter",
    "fade_up",
    "bounce",
    "tracking",
    "scramble",
    "blur_in",
    "jitter",
    "drop_in",
];

pub struct EffectsBrowserState {
    pub search_query: String,
    pub selected_category: Option<EffectCategory>,
    pub show_premade_only: bool,
    pub show_all_params_override: bool,
    pub open_help_id: Option<String>,
    pub thumb_cache: BTreeMap<String, TextureHandle>,
    pub expr_drafts: BTreeMap<String, String>,
    pub essential_label_draft: String,
    pub essential_prop_idx: usize,
    sample_plate: PixelBuffer,
}

impl Default for EffectsBrowserState {
    fn default() -> Self {
        // 48x30 high-contrast studio sample plate used to render real live FX preview thumbnails
        let w = 48u32;
        let h = 30u32;
        let mut plate = PixelBuffer::filled(w, h, [0.06, 0.09, 0.16, 1.0]);
        for y in 0..h {
            for x in 0..w {
                let dx = (x as f32 - 24.0) / 14.0;
                let dy = (y as f32 - 15.0) / 10.0;
                let d = (dx * dx + dy * dy).sqrt();
                if d < 0.75 {
                    plate.data[(y * w + x) as usize] = [1.0, 0.85, 0.35, 1.0];
                } else if y > 20 {
                    plate.data[(y * w + x) as usize] = [0.15, 0.45, 0.85, 1.0];
                }
            }
        }
        Self {
            search_query: String::new(),
            selected_category: None,
            show_premade_only: false,
            show_all_params_override: false,
            open_help_id: None,
            thumb_cache: BTreeMap::new(),
            expr_drafts: BTreeMap::new(),
            essential_label_draft: "Master Control".into(),
            essential_prop_idx: 0,
            sample_plate: plate,
        }
    }
}

pub fn draw_effects_browser(ui: &mut Ui, sess: &mut EditorSession, state: &mut EffectsBrowserState) {
    ui.horizontal(|ui| {
        ui.heading("Effects & Presets");
        if ui.small_button("Reset").clicked() {
            state.search_query.clear();
            state.selected_category = None;
        }
    });

    ui.horizontal(|ui| {
        ui.label("Search:");
        ui.text_edit_singleline(&mut state.search_query)
            .on_hover_text("Try natural descriptions: 'blue cinematic glow', 'warm sunset', 'anime', 'vhs', 'bokeh'");
    });

    ui.horizontal_wrapped(|ui| {
        for tag in ["soft dreamy light", "blue cinematic glow", "warm sunset", "anime", "cyberpunk", "bokeh"] {
            if ui.small_button(tag).clicked() {
                state.search_query = tag.to_string();
            }
        }
    });

    ui.horizontal_wrapped(|ui| {
        if ui.selectable_label(!state.show_premade_only && state.selected_category.is_none(), "All").clicked() {
            state.show_premade_only = false;
            state.selected_category = None;
        }
        if ui
            .selectable_label(state.show_premade_only, egui::RichText::new("Pre-Made (CapCut / DaVinci / AE)").strong().color(ACCENT_AMBER))
            .clicked()
        {
            state.show_premade_only = !state.show_premade_only;
            state.selected_category = None;
        }
        for &cat in EffectCategory::ALL {
            if ui.selectable_label(!state.show_premade_only && state.selected_category == Some(cat), cat.label()).clicked() {
                state.show_premade_only = false;
                state.selected_category = Some(cat);
            }
        }
    });
    ui.separator();

    let catalog = std::sync::Arc::clone(&sess.catalog);
    let (descs, presets) = catalog.search(&state.search_query);
    let target = sess.selected_effect_target();

    let custom_presets = sess.project.custom_presets.clone();
    let q_low = state.search_query.trim().to_lowercase();

    egui::ScrollArea::vertical().show(ui, |ui| {
        if state.show_premade_only {
            studio_card(ui).show(ui, |ui| {
                ui.label(egui::RichText::new("After Effects Essentials (1-Click)").strong().color(ACCENT_CYAN));
                ui.horizontal_wrapped(|ui| {
                    for (lbl, fx_id) in [
                        ("Deep Glow (AE)", "fx.glow.deep"),
                        ("Optical Lens Flare", "fx.glow.lens_flare"),
                        ("CC Light Rays", "fx.glow.light_rays"),
                        ("Directional Motion Blur", "fx.blur.directional"),
                        ("Radial Zoom Blur", "fx.blur.zoom"),
                        ("Turbulent Displace", "fx.distort.turbulent"),
                        ("Chromatic RGB Split", "fx.distort.rgb_split"),
                        ("Camera Shake (Wiggle)", "fx.distort.camera_shake"),
                        ("Echo Trail", "fx.time.echo"),
                    ] {
                        if ui.small_button(lbl).clicked() {
                            if let Some(tgt) = &target {
                                let params = sess.catalog.find(fx_id).map(|d| d.default_params()).unwrap_or_default();
                                let eid = format!("fx_ae_{}", sess.project.next_id);
                                let _ = sess.execute(Command::AddEffect {
                                    target: tgt.clone(),
                                    effect: EffectInstance {
                                        id: eid, effect_id: fx_id.into(), display_name: lbl.into(),
                                        enabled: true, preset_id: None, params,
                                        animated_scalars: BTreeMap::new(), animated_vec2: BTreeMap::new(), expressions: BTreeMap::new(),
                                    },
                                });
                                sess.status_banner = format!("Added AE Effect: {lbl} (adjust sliders in Effect Controls)");
                            } else {
                                sess.status_banner = "Select a clip or layer first to apply effect".into();
                            }
                        }
                    }
                });
                ui.add_space(4.0);
                ui.label(egui::RichText::new("CapCut & DaVinci Pre-Made Packs").strong().color(ACCENT_VIOLET));
                ui.horizontal_wrapped(|ui| {
                    const PACKS: &[(&str, &[&str])] = &[
                        ("CapCut Velocity Shake", &["fx.distort.camera_shake", "fx.blur.zoom", "fx.glow.deep"]),
                        ("CapCut Flash Glow", &["fx.glow.bloom", "fx.color.exposure"]),
                        ("CapCut Retro VHS", &["fx.stylize.vhs", "fx.distort.rgb_split", "fx.noise.film_grain"]),
                        ("CapCut Anime Cel", &["fx.stylize.cartoon_cel", "fx.glow.deep", "fx.sharpen.unsharp"]),
                        ("DaVinci Film Halation", &["fx.glow.halation", "fx.color.film_look", "fx.noise.film_grain"]),
                        ("DaVinci Pro Diffusion", &["fx.glow.pro_diffusion", "fx.color.lift_gamma_gain", "fx.color.vignette"]),
                    ];
                    for &(pack_name, stack) in PACKS {
                        if ui.small_button(pack_name).clicked() {
                            if let Some(tgt) = &target {
                                for &fx_id in stack {
                                    let params = sess.catalog.find(fx_id).map(|d| d.default_params()).unwrap_or_default();
                                    let eid = format!("fx_pm_{}", sess.project.next_id);
                                    let _ = sess.execute(Command::AddEffect {
                                        target: tgt.clone(),
                                        effect: EffectInstance {
                                            id: eid, effect_id: fx_id.into(), display_name: format!("{pack_name} ({fx_id})"),
                                            enabled: true, preset_id: None, params,
                                            animated_scalars: BTreeMap::new(), animated_vec2: BTreeMap::new(), expressions: BTreeMap::new(),
                                        },
                                    });
                                }
                                sess.status_banner = format!("Applied Pre-Made Pack: {pack_name}");
                            }
                        }
                    }
                });
                ui.add_space(4.0);
                ui.label(egui::RichText::new("Pre-Made Text Animations (CapCut & AE)").strong().color(ACCENT_GREEN));
                ui.horizontal_wrapped(|ui| {
                    for &(preset_key, lbl) in &[
                        ("typewriter", "Typewriter"),
                        ("fade_up", "Fade Up"),
                        ("bounce", "Bounce Pop"),
                        ("tracking", "Tracking Expand"),
                        ("scramble", "Scramble Glitch"),
                        ("blur_in", "Blur In"),
                        ("jitter", "Jitter Shake"),
                        ("drop_in", "Drop In"),
                    ] {
                        if ui.small_button(lbl).clicked() {
                            if let (Some(cid), Some(lid)) = (sess.project.active_comp_id.clone(), sess.selected_layer_id.clone()) {
                                if let Some(lyr) = sess.project.find_comp(&cid).and_then(|c| c.layers.iter().find(|l| l.id == lid)).cloned() {
                                    if let LayerKind::Text(mut spec) = lyr.kind {
                                        spec.text_preset = preset_key.into();
                                        let _ = sess.execute(Command::UpdateLayerSpec {
                                            comp_id: cid,
                                            layer_id: lid,
                                            kind: LayerKind::Text(spec),
                                        });
                                        sess.status_banner = format!("Applied Text Animation: {lbl}");
                                    }
                                }
                            } else {
                                sess.status_banner = "Select a Text layer in Motion tab to apply text animation".into();
                            }
                        }
                    }
                });
            });
            ui.add_space(4.0);
        }

        // Unique PrismCut Studio Tools: One-Click Smart BG Remover, Pro Chroma Key, and Signature Multi-FX Looks
        studio_card(ui).show(ui, |ui| {
            ui.label(egui::RichText::new("PrismCut Signature Studio").strong().color(ACCENT_AMBER));
            ui.horizontal_wrapped(|ui| {
                if ui.small_button("Smart BG Remover (Auto Cutout)")
                    .on_hover_text("Automatically seeds foreground subject + 4-corner background Roto Brush matte with color decontamination")
                    .clicked()
                {
                    let target_id = sess
                        .selected_layer_id
                        .clone()
                        .or_else(|| sess.selected_clip.as_ref().map(|(_, c)| c.clone()));
                    if let Some(tid) = target_id {
                        let roto = prism_project::v2::RotoLayerData {
                            enabled: true,
                            feather_px: 1.8,
                            contrast: 1.15,
                            shift_edge_pct: 0.0,
                            choker_px: 0.5,
                            decontaminate_colors: true,
                            decontaminate_amount: 0.75,
                            invert_matte: false,
                            strokes: vec![
                                prism_project::v2::RotoStroke {
                                    id: "auto_fg".into(),
                                    kind: prism_project::v2::RotoBrushKind::Foreground,
                                    frame_tick: sess.project.playhead,
                                    radius_px: 10.0,
                                    points: vec![[0.50, 0.35], [0.50, 0.55], [0.50, 0.75]],
                                },
                                prism_project::v2::RotoStroke {
                                    id: "auto_bg_l".into(),
                                    kind: prism_project::v2::RotoBrushKind::Background,
                                    frame_tick: sess.project.playhead,
                                    radius_px: 12.0,
                                    points: vec![[0.06, 0.08], [0.06, 0.92]],
                                },
                                prism_project::v2::RotoStroke {
                                    id: "auto_bg_r".into(),
                                    kind: prism_project::v2::RotoBrushKind::Background,
                                    frame_tick: sess.project.playhead,
                                    radius_px: 12.0,
                                    points: vec![[0.94, 0.08], [0.94, 0.92]],
                                },
                            ],
                            propagated_frames: Vec::new(),
                        };
                        let _ = sess.execute(Command::SetRotoLayerData { target_id: tid, data: roto });
                        sess.status_banner = "Applied Smart BG Remover (refine anytime with Roto Brush in Viewer)".into();
                    } else {
                        sess.status_banner = "Select a clip or layer first to apply Smart BG Remover".into();
                    }
                }
                if ui.small_button("Pro Green Screen Keyer")
                    .on_hover_text("Stacks Chroma Key + Advanced Spill Suppressor in one click")
                    .clicked()
                {
                    if let Some(tgt) = &target {
                        for (fx_id, nm) in [
                            ("fx.key.chroma", "Chroma Keyer"),
                            ("fx.key.advanced_spill", "Advanced Spill Suppressor"),
                        ] {
                            let params = sess.catalog.find(fx_id).map(|d| d.default_params()).unwrap_or_default();
                            let eid = format!("fx_key_{}", sess.project.next_id);
                            let _ = sess.execute(Command::AddEffect {
                                target: tgt.clone(),
                                effect: EffectInstance {
                                    id: eid,
                                    effect_id: fx_id.into(),
                                    display_name: nm.into(),
                                    enabled: true,
                                    preset_id: None,
                                    params,
                                    animated_scalars: BTreeMap::new(),
                                    animated_vec2: BTreeMap::new(),
                                    expressions: BTreeMap::new(),
                                },
                            });
                        }
                        sess.status_banner = "Applied Pro Green Screen Keyer + Spill Suppressor".into();
                    }
                }
            });
            ui.horizontal_wrapped(|ui| {
                ui.label(egui::RichText::new("Multi-FX Look Lab:").small().weak());
                const LOOKS: &[(&str, &[&str])] = &[
                    ("Cyberpunk Neon", &["fx.glow.deep", "fx.distort.rgb_split", "fx.color.vignette"]),
                    ("Anime Impact", &["fx.distort.camera_shake", "fx.blur.radial", "fx.glow.bloom", "fx.sharpen.unsharp"]),
                    ("Doc Evidence Film", &["fx.color.film_look", "fx.noise.film_grain", "fx.color.vignette"]),
                    ("Dreamy Halation", &["fx.glow.halation", "fx.glow.pro_diffusion", "fx.color.lift_gamma_gain"]),
                    ("Retro VHS Glitch", &["fx.stylize.vhs", "fx.distort.glitch", "fx.distort.chromatic"]),
                ];
                for &(look_name, fx_stack) in LOOKS {
                    if ui.small_button(look_name).clicked() {
                        if let Some(tgt) = &target {
                            for &fx_id in fx_stack {
                                let params = sess.catalog.find(fx_id).map(|d| d.default_params()).unwrap_or_default();
                                let eid = format!("fx_look_{}", sess.project.next_id);
                                let _ = sess.execute(Command::AddEffect {
                                    target: tgt.clone(),
                                    effect: EffectInstance {
                                        id: eid,
                                        effect_id: fx_id.into(),
                                        display_name: format!("{look_name} ({fx_id})"),
                                        enabled: true,
                                        preset_id: None,
                                        params,
                                        animated_scalars: BTreeMap::new(),
                                        animated_vec2: BTreeMap::new(),
                                        expressions: BTreeMap::new(),
                                    },
                                });
                            }
                            sess.status_banner = format!("Applied Signature Look: {look_name} ({} stacked FX)", fx_stack.len());
                        }
                    }
                }
            });
        });
        ui.add_space(4.0);
        if !custom_presets.is_empty() {
            ui.label(
                egui::RichText::new(format!("Imported Presets (.ffx / .xml) ({})", custom_presets.len()))
                    .strong()
                    .color(ACCENT_GREEN),
            );
            let mut remove_custom_id: Option<String> = None;
            for pr in &custom_presets {
                if prism_project::classify_preset_route(pr) == "Text" {
                    continue;
                }
                if !q_low.is_empty()
                    && !pr.name.to_lowercase().contains(&q_low)
                    && !pr.description.to_lowercase().contains(&q_low)
                {
                    continue;
                }
                let swatch = Color32::from_rgb(pr.preview_swatch[0], pr.preview_swatch[1], pr.preview_swatch[2]);
                ui.horizontal(|ui| {
                    let (sr, sp) = ui.allocate_painter(Vec2::new(14.0, 14.0), egui::Sense::hover());
                    sp.rect_filled(sr.rect, egui::CornerRadius::same(3), swatch);
                    ui.label(egui::RichText::new(&pr.name).strong());
                    if ui.small_button("Apply").clicked() {
                        if let Some(tgt) = &target {
                            let mut params = sess
                                .catalog
                                .find(&pr.effect_id)
                                .map(|d| d.default_params())
                                .unwrap_or_default();
                            for (k, v) in &pr.overrides {
                                params.insert(k.clone(), v.clone());
                            }
                            let eid = format!("fx_imp_{}", sess.project.next_id);
                            let _ = sess.execute(Command::AddEffect {
                                target: tgt.clone(),
                                effect: EffectInstance {
                                    id: eid,
                                    effect_id: pr.effect_id.clone(),
                                    display_name: pr.name.clone(),
                                    enabled: true,
                                    preset_id: Some(pr.id.clone()),
                                    params,
                                    animated_scalars: std::collections::BTreeMap::new(),
                                    animated_vec2: std::collections::BTreeMap::new(),
                                    expressions: std::collections::BTreeMap::new(),
                                },
                            });
                        }
                    }
                    if ui.small_button("x").clicked() {
                        remove_custom_id = Some(pr.id.clone());
                    }
                });
                ui.label(egui::RichText::new(&pr.description).small().color(Color32::GRAY));
            }
            if let Some(rid) = remove_custom_id {
                let proj_mut = std::sync::Arc::make_mut(&mut sess.project);
                proj_mut.custom_presets.retain(|x| x.id != rid);
            }
            ui.add_space(6.0);
            ui.separator();
        }
        if !presets.is_empty() && state.selected_category.is_none() {
            ui.label(egui::RichText::new(format!("Creative Presets ({})", presets.len())).strong().color(ACCENT_VIOLET));
            for pr in &presets {
                let preset_id = pr.id.clone();
                let swatch = Color32::from_rgb(pr.preview_swatch[0], pr.preview_swatch[1], pr.preview_swatch[2]);
                ui.horizontal(|ui| {
                    let (sr, sp) = ui.allocate_painter(Vec2::new(14.0, 14.0), egui::Sense::hover());
                    sp.rect_filled(sr.rect, egui::CornerRadius::same(3), swatch);
                    ui.label(egui::RichText::new(&pr.name).strong());
                    if ui.small_button("Apply Preset").clicked() {
                        if let Some(tgt) = &target {
                            let _ = sess.execute(Command::ApplyEffectPreset {
                                target: tgt.clone(),
                                preset_id,
                            });
                        }
                    }
                });
                ui.label(egui::RichText::new(&pr.description).small().color(Color32::GRAY));
            }
            ui.add_space(6.0);
            ui.separator();
        }

        let filtered: Vec<_> = descs
            .into_iter()
            .filter(|d| state.selected_category.is_none() || state.selected_category == Some(d.category))
            .collect();

        ui.label(egui::RichText::new(format!("Effects Library ({})", filtered.len())).strong().color(ACCENT_CYAN));
        let mut generated_this_frame = 0usize;
        for desc in filtered {
            // Progressive lazy live preview thumbnail generation (max 6/frame -> covers all 330 FX smoothly at 60fps)
            if !state.thumb_cache.contains_key(&desc.id) && generated_this_frame < 6 {
                let preview_buf = process_effect_cpu(
                    &sess.catalog,
                    &desc.id,
                    &desc.default_params(),
                    &state.sample_plate,
                    1.2,
                    30,
                );
                let rgba = preview_buf.to_srgb_rgba8(true);
                let img = ColorImage::from_rgba_unmultiplied([preview_buf.width as usize, preview_buf.height as usize], &rgba);
                let tex = ui.ctx().load_texture(format!("fx_{}", desc.id), img, TextureOptions::LINEAR);
                state.thumb_cache.insert(desc.id.clone(), tex);
                generated_this_frame += 1;
                ui.ctx().request_repaint();
            }

            studio_card(ui).show(ui, |ui| {
                ui.horizontal(|ui| {
                    if let Some(tex) = state.thumb_cache.get(&desc.id) {
                        ui.image((tex.id(), Vec2::new(48.0, 30.0)));
                    } else {
                        let (pr, pp) = ui.allocate_painter(Vec2::new(48.0, 30.0), egui::Sense::hover());
                        pp.rect_filled(pr.rect, egui::CornerRadius::same(2), Color32::from_rgb(24, 28, 38));
                    }
                    ui.vertical(|ui| {
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new(&desc.name).strong());
                            if ui.small_button("?").on_hover_text(&desc.when_to_use).clicked() {
                                if state.open_help_id.as_deref() == Some(&desc.id) {
                                    state.open_help_id = None;
                                } else {
                                    state.open_help_id = Some(desc.id.clone());
                                }
                            }
                            if ui.small_button("+ Add").clicked() {
                                if let Some(tgt) = &target {
                                    let id = format!("fx_{}_{}", desc.id, sess.project.next_id);
                                    let inst = EffectInstance {
                                        id,
                                        effect_id: desc.id.clone(),
                                        display_name: desc.name.clone(),
                                        enabled: true,
                                        preset_id: None,
                                        params: desc.default_params(),
                                        animated_scalars: Default::default(),
                                        animated_vec2: Default::default(),
                                        expressions: Default::default(),
                                    };
                                    let _ = sess.execute(Command::AddEffect {
                                        target: tgt.clone(),
                                        effect: inst,
                                    });
                                }
                            }
                        });
                        ui.label(egui::RichText::new(desc.category.label()).small().color(ACCENT_AMBER));
                    });
                });
                if state.open_help_id.as_deref() == Some(&desc.id) {
                    ui.add_space(4.0);
                    ui.label(format!("How it works: {}", desc.description));
                    ui.label(egui::RichText::new(format!("Best used for: {}", desc.when_to_use)).italics());
                }
            });
            ui.add_space(3.0);
        }

        // Community/Built-in Plugins section
        ui.separator();
        ui.label(egui::RichText::new("Installed Plugins (PrismPluginV1)").strong());
        let plugin_ids: Vec<(String, String, bool)> = sess
            .plugins
            .plugins
            .iter()
            .map(|p| (p.plugin_id.clone(), p.name.clone(), p.enabled))
            .collect();
        for (pid, pname, enabled) in plugin_ids {
            ui.horizontal(|ui| {
                let mut en = enabled;
                if ui.checkbox(&mut en, &pname).changed() {
                    sess.plugins.set_enabled(&pid, en);
                }
                if enabled && ui.small_button("Apply").clicked() {
                    if let (Some(tgt), Some((fx_id, fx_name, map))) = (&target, sess.plugins.build_param_map(&pid)) {
                        let inst = EffectInstance {
                            id: format!("plg_{}", sess.project.next_id),
                            effect_id: fx_id,
                            display_name: fx_name,
                            enabled: true,
                            preset_id: None,
                            params: map,
                            animated_scalars: Default::default(),
                            animated_vec2: Default::default(),
                            expressions: Default::default(),
                        };
                        let _ = sess.execute(Command::AddEffect {
                            target: tgt.clone(),
                            effect: inst,
                        });
                    }
                }
            });
        }
    });
}

pub fn draw_inspector_panel(ui: &mut Ui, sess: &mut EditorSession, state: &mut EffectsBrowserState) {
    let beginner = sess.workspace_mode == WorkspaceMode::Beginner;
    ui.horizontal(|ui| {
        ui.heading("Effect Controls & Inspector");
        if beginner {
            ui.checkbox(&mut state.show_all_params_override, "Show Pro Params");
        }
    });
    ui.separator();

    let Some(target) = sess.selected_effect_target() else {
        ui.label("Select a clip on the Timeline or a Layer in Motion to inspect controls.");
        return;
    };

    let show_advanced = !beginner || state.show_all_params_override;

    egui::ScrollArea::vertical().show(ui, |ui| {
        // Transform / Blend / Clip or Layer controls
        match &target {
            EffectTarget::CompLayer { comp_id, layer_id } => {
                if let Some(comp) = sess.project.find_comp(comp_id) {
                    if let Some(lyr) = comp.layers.iter().find(|l| l.id == *layer_id).cloned() {
                        let essential_controls = comp.essential_controls.clone();
                        ui.label(egui::RichText::new(format!("Layer: {}", lyr.name)).strong().color(ACCENT_CYAN));
                        let tf = lyr.transform.evaluate(sess.project.playhead);
                        let mut pos_x = tf.position.x as f32;
                        let mut pos_y = tf.position.y as f32;
                        let mut scale_x = tf.scale_pct.x as f32;
                        let mut rot_z = tf.rotation_z_deg as f32;
                        let mut op = tf.opacity_pct as f32;
                        let mut changed = false;
                        changed |= ui.add(egui::Slider::new(&mut pos_x, -1000.0..=3000.0).text("Pos X")).changed();
                        changed |= ui.add(egui::Slider::new(&mut pos_y, -1000.0..=3000.0).text("Pos Y")).changed();
                        changed |= ui.add(egui::Slider::new(&mut scale_x, 5.0..=400.0).text("Scale %")).changed();
                        changed |= ui.add(egui::Slider::new(&mut rot_z, -360.0..=360.0).text("Rotation")).changed();
                        changed |= ui.add(egui::Slider::new(&mut op, 0.0..=100.0).text("Opacity %")).changed();
                        if changed {
                            let _ = sess.execute_coalesced(
                                "insp_lyr_tf",
                                Command::UpdateLayerTransform {
                                    comp_id: comp_id.clone(),
                                    layer_id: layer_id.clone(),
                                    position: Vec3::new(pos_x as f64, pos_y as f64, tf.position.z),
                                    scale: Vec3::new(scale_x as f64, scale_x as f64, tf.scale_pct.z),
                                    rotation_deg: Vec3::new(tf.rotation_x_deg, tf.rotation_y_deg, rot_z as f64),
                                    opacity: op as f64,
                                },
                            );
                        }

                        // Layer Extended Switches (Guide Layer, Collapse Transforms, Retime, Text Animators)
                        let mut lex = sess.project.layer_ext.get(layer_id).cloned().unwrap_or_default();
                        let mut lex_ch = false;
                        ui.horizontal_wrapped(|ui| {
                            lex_ch |= ui.checkbox(&mut lex.is_guide, "Guide Layer").on_hover_text("Visible in preview, skipped during final Export").changed();
                            lex_ch |= ui.checkbox(&mut lex.is_adjustment, "Adjustment").changed();
                            lex_ch |= ui.checkbox(&mut lex.collapse_transformations, "Collapse 3D").changed();
                        });

                        // Text editing if Text layer
                        if let LayerKind::Text(mut tspec) = lyr.kind.clone() {
                            ui.separator();
                            ui.label(egui::RichText::new("Text Content, Presets & Animators").strong());
                            let mut tc = false;
                            tc |= ui.text_edit_singleline(&mut tspec.text).changed();
                            tc |= ui.add(egui::Slider::new(&mut tspec.font_size_px, 12.0..=240.0).text("Size px")).changed();
                            tc |= ui.add(egui::Slider::new(&mut tspec.typewriter_progress, 0.0..=1.0).text("Typewriter")).changed();
                            ui.horizontal_wrapped(|ui| {
                                tc |= ui.checkbox(&mut tspec.per_char_3d, "Per-Char 3D").changed();
                                tc |= ui.checkbox(&mut tspec.shadow_enabled, "Drop Shadow").changed();
                                tc |= ui.checkbox(&mut tspec.gradient_enabled, "Gradient Fill").changed();
                            });
                            if tspec.shadow_enabled {
                                lex_ch |= ui.add(egui::Slider::new(&mut lex.text_shadow_blur_px, 0.0..=24.0).text("Shadow Blur")).changed();
                            }
                            ui.horizontal(|ui| {
                                ui.label("Text Preset:");
                                let sel_lbl = if tspec.text_preset.is_empty() {
                                    "None"
                                } else {
                                    tspec.text_preset.as_str()
                                };
                                egui::ComboBox::from_id_salt(("txt_preset_cb", layer_id))
                                    .selected_text(sel_lbl)
                                    .show_ui(ui, |ui| {
                                        if ui.selectable_label(tspec.text_preset.is_empty(), "None").clicked() {
                                            tspec.text_preset.clear();
                                            tc = true;
                                        }
                                        for &preset in TEXT_PRESETS {
                                            if ui.selectable_label(tspec.text_preset == preset, preset).clicked() {
                                                tspec.text_preset = preset.into();
                                                tc = true;
                                            }
                                        }
                                    });
                            });
                            if ui.small_button("+ Add Range Animator Bounce").clicked() {
                                lex.text_animators.push(TextAnimatorSpec {
                                    id: format!("ta_{}", lex.text_animators.len() + 1),
                                    name: "Wave Reveal".into(),
                                    enabled: true,
                                    range_start_pct: 0.0,
                                    range_end_pct: 40.0,
                                    offset_pct: 0.0,
                                    pos_offset: [0.0, -24.0],
                                    scale_pct: 120.0,
                                    rotation_deg: 0.0,
                                    opacity_pct: 100.0,
                                    tracking_px: 4.0,
                                    ..Default::default()
                                });
                                lex_ch = true;
                            }
                            for (ai, anim) in lex.text_animators.iter_mut().enumerate() {
                                studio_card(ui).show(ui, |ui| {
                                    ui.horizontal_wrapped(|ui| {
                                        lex_ch |= ui.checkbox(&mut anim.enabled, format!("Anim {}: {}", ai + 1, anim.name)).changed();
                                        let mode_lbl = match anim.animate_mode {
                                            1 => "Word",
                                            2 => "Line",
                                            _ => "Char",
                                        };
                                        egui::ComboBox::from_id_salt(("anim_mode_cb", layer_id, ai))
                                            .width(68.0)
                                            .selected_text(mode_lbl)
                                            .show_ui(ui, |ui| {
                                                for (m_val, m_lbl) in [(0u8, "Char"), (1u8, "Word"), (2u8, "Line")] {
                                                    if ui.selectable_value(&mut anim.animate_mode, m_val, m_lbl).clicked() {
                                                        lex_ch = true;
                                                    }
                                                }
                                            });
                                    });
                                    lex_ch |= ui.add(egui::Slider::new(&mut anim.range_start_pct, 0.0..=100.0).text("Start %")).changed();
                                    lex_ch |= ui.add(egui::Slider::new(&mut anim.range_end_pct, 0.0..=100.0).text("End %")).changed();
                                    lex_ch |= ui.add(egui::Slider::new(&mut anim.offset_pct, -50.0..=100.0).text("Offset %")).changed();
                                    lex_ch |= ui.add(egui::Slider::new(&mut anim.range_smoothness, 0.0..=2.0).text("Smoothness")).changed();
                                    lex_ch |= ui.add(egui::Slider::new(&mut anim.pos_offset[1], -120.0..=120.0).text("Y px")).changed();
                                    lex_ch |= ui.add(egui::Slider::new(&mut anim.wiggly_amt, 0.0..=40.0).text("Wiggly")).changed();
                                    lex_ch |= ui.add(egui::Slider::new(&mut anim.skew_deg, -45.0..=45.0).text("Skew deg")).changed();
                                });
                            }
                            if tc {
                                let _ = sess.execute_coalesced(
                                    "insp_txt_spec",
                                    Command::UpdateLayerSpec {
                                        comp_id: comp_id.clone(),
                                        layer_id: layer_id.clone(),
                                        kind: LayerKind::Text(tspec),
                                    },
                                );
                            }
                        }

                        // Shape Layer AE Path Operators
                        if let LayerKind::Shape(mut sspec) = lyr.kind.clone() {
                            ui.separator();
                            ui.label(egui::RichText::new("Shape Path & AE Operators").strong());
                            let mut sc = false;
                            ui.horizontal_wrapped(|ui| {
                                sc |= ui.checkbox(&mut sspec.fill_enabled, "Fill").changed();
                                sc |= ui.checkbox(&mut sspec.stroke_enabled, "Stroke").changed();
                                sc |= ui.checkbox(&mut sspec.gradient_enabled, "Gradient").changed();
                            });
                            if sspec.stroke_enabled {
                                sc |= ui.add(egui::Slider::new(&mut sspec.stroke_width_px, 0.5..=40.0).text("Stroke px")).changed();
                            }
                            sc |= ui.add(egui::Slider::new(&mut sspec.corner_radius, 0.0..=120.0).text("Corner Rad")).changed();
                            sc |= ui.add(egui::Slider::new(&mut sspec.trim_start, 0.0..=1.0).text("Trim Start")).changed();
                            sc |= ui.add(egui::Slider::new(&mut sspec.trim_end, 0.0..=1.0).text("Trim End")).changed();
                            let mut copies = sspec.repeater_copies as i32;
                            if ui.add(egui::Slider::new(&mut copies, 1..=16).text("Repeater Copies")).changed() {
                                sspec.repeater_copies = copies.max(1) as u32;
                                sc = true;
                            }
                            sc |= ui.add(egui::Slider::new(&mut sspec.pucker_bloat, -1.0..=1.0).text("Pucker & Bloat")).changed();
                            sc |= ui.add(egui::Slider::new(&mut sspec.twist_deg, -360.0..=360.0).text("Twist deg")).changed();
                            sc |= ui.add(egui::Slider::new(&mut sspec.wiggle_paths, 0.0..=50.0).text("Wiggle Paths")).changed();
                            sc |= ui.add(egui::Slider::new(&mut sspec.round_corners_px, 0.0..=80.0).text("Round Corners px")).changed();
                            sc |= ui.add(egui::Slider::new(&mut sspec.offset_px, -80.0..=80.0).text("Offset Paths px")).changed();
                            ui.horizontal(|ui| {
                                ui.label("Merge Paths:");
                                let merge_lbl = match sspec.merge_mode {
                                    1 => "Add (Union)",
                                    2 => "Subtract",
                                    3 => "Intersect",
                                    4 => "Exclude (XOR)",
                                    _ => "Over (Normal)",
                                };
                                egui::ComboBox::from_id_salt(("shp_merge_cb", layer_id))
                                    .selected_text(merge_lbl)
                                    .show_ui(ui, |ui| {
                                        for (m_val, m_lbl) in [
                                            (0u8, "Over (Normal)"),
                                            (1u8, "Add (Union)"),
                                            (2u8, "Subtract"),
                                            (3u8, "Intersect"),
                                            (4u8, "Exclude (XOR)"),
                                        ] {
                                            if ui.selectable_value(&mut sspec.merge_mode, m_val, m_lbl).clicked() {
                                                sc = true;
                                            }
                                        }
                                    });
                            });
                            if sc {
                                let _ = sess.execute_coalesced(
                                    "insp_shp_spec",
                                    Command::UpdateLayerSpec {
                                        comp_id: comp_id.clone(),
                                        layer_id: layer_id.clone(),
                                        kind: LayerKind::Shape(sspec),
                                    },
                                );
                            }
                        }

                        if lex_ch {
                            let _ = sess.execute_coalesced(
                                "insp_lyr_ext",
                                Command::SetLayerExt {
                                    comp_id: comp_id.clone(),
                                    layer_id: layer_id.clone(),
                                    ext: lex,
                                },
                            );
                        }

                        // Layer Styles (Undoable!)
                        ui.separator();
                        ui.label(egui::RichText::new("Layer Styles").strong());
                        let mut styles = lyr.styles.clone();
                        if draw_layer_styles_ui(ui, &mut styles) {
                            let _ = sess.execute(Command::UpdateLayerStyles {
                                comp_id: comp_id.clone(),
                                layer_id: layer_id.clone(),
                                styles,
                            });
                        }

                        // Essential Graphics Inspector Card
                        ui.separator();
                        studio_card(ui).show(ui, |ui| {
                            ui.label(egui::RichText::new("Essential Graphics").strong().color(ACCENT_AMBER));
                            if essential_controls.is_empty() {
                                ui.label(egui::RichText::new("No exposed controls yet.").small().color(Color32::GRAY));
                            } else {
                                for ctrl in &essential_controls {
                                    let lo = ctrl.min_val.min(ctrl.max_val);
                                    let hi = ctrl.min_val.max(ctrl.max_val);
                                    let mut val = ctrl.value.clamp(lo, hi);
                                    let resp = ui
                                        .add(egui::Slider::new(&mut val, lo..=hi).text(&ctrl.label))
                                        .on_hover_text(format!("{} -> {}", ctrl.target_layer_id, ctrl.property_path));
                                    if resp.changed() {
                                        let _ = sess.execute_coalesced(
                                            &format!("ess_{}", ctrl.id),
                                            Command::UpdateEssentialValue {
                                                comp_id: comp_id.clone(),
                                                control_id: ctrl.id.clone(),
                                                value: val,
                                            },
                                        );
                                    }
                                }
                            }
                            const ESS_PROPS: &[(&str, f32, f32, f32)] = &[
                                ("opacity", 0.0, 100.0, 100.0),
                                ("scale.x", 5.0, 400.0, 100.0),
                                ("position.x", -1000.0, 3000.0, 960.0),
                                ("position.y", -1000.0, 3000.0, 540.0),
                                ("rotation_z", -360.0, 360.0, 0.0),
                                ("typewriter_progress", 0.0, 1.0, 1.0),
                            ];
                            let prop_idx = state.essential_prop_idx.min(ESS_PROPS.len() - 1);
                            ui.horizontal_wrapped(|ui| {
                                ui.add(egui::TextEdit::singleline(&mut state.essential_label_draft).desired_width(110.0).hint_text("Control label"));
                                egui::ComboBox::from_id_salt(("ess_prop_cb", layer_id))
                                    .width(105.0)
                                    .selected_text(ESS_PROPS[prop_idx].0)
                                    .show_ui(ui, |ui| {
                                        for (pi, (pname, _, _, _)) in ESS_PROPS.iter().enumerate() {
                                            ui.selectable_value(&mut state.essential_prop_idx, pi, *pname);
                                        }
                                    });
                                if ui.small_button("+ Expose").clicked() {
                                    let (prop_path, min_val, max_val, def_val) = ESS_PROPS[prop_idx];
                                    let cid_ctrl = format!("ess_{}_{}", essential_controls.len() + 1, sess.project.next_id);
                                    let lbl = if state.essential_label_draft.trim().is_empty() {
                                        format!("{} ({})", lyr.name, prop_path)
                                    } else {
                                        state.essential_label_draft.trim().to_string()
                                    };
                                    let _ = sess.execute(Command::UpsertEssentialControl {
                                        comp_id: comp_id.clone(),
                                        control: EssentialControl {
                                            id: cid_ctrl,
                                            label: lbl,
                                            target_layer_id: layer_id.clone(),
                                            property_path: prop_path.into(),
                                            min_val,
                                            max_val,
                                            value: def_val,
                                        },
                                    });
                                }
                            });
                        });
                    }
                }
            }
            EffectTarget::SequenceClip { sequence_id, track_id, clip_id } => {
                if let Some(seq) = sess.project.find_sequence(sequence_id) {
                    if let Some(trk) = seq.tracks.iter().find(|t| t.id == *track_id) {
                        if let Some(clip) = trk.clips.iter().find(|c| c.id == *clip_id).cloned() {
                            ui.label(egui::RichText::new(format!("Clip: {}", clip.name)).strong().color(ACCENT_CYAN));
                            let mut sp = clip.speed as f32;
                            let mut rev = clip.reverse;
                            let mut op = clip.opacity;
                            let mut bm = clip.blend_mode;
                            let mut freeze_on = clip.freeze_frame_tick.is_some();
                            let mut freeze_val = clip.freeze_frame_tick;
                            let mut mod_ch = false;
                            mod_ch |= ui.add(egui::Slider::new(&mut op, 0.0..=1.0).text("Opacity")).changed();
                            mod_ch |= ui.add(egui::Slider::new(&mut sp, 0.1..=8.0).text("Speed x")).changed();
                            mod_ch |= ui.checkbox(&mut rev, "Reverse Playback").changed();
                            if ui.checkbox(&mut freeze_on, "Freeze Frame at Playhead").changed() {
                                freeze_val = if freeze_on {
                                    let local = (sess.project.playhead.0 - clip.timeline_start.0).max(0);
                                    Some(Tick(clip.source_in.0 + local))
                                } else {
                                    None
                                };
                                mod_ch = true;
                            }
                            egui::ComboBox::from_id_salt("clip_bm_cb")
                                .selected_text(bm.name())
                                .show_ui(ui, |ui| {
                                    for &m in BlendMode::ALL {
                                        if ui.selectable_value(&mut bm, m, m.name()).clicked() {
                                            mod_ch = true;
                                        }
                                    }
                                });
                            if mod_ch {
                                let _ = sess.execute_coalesced(
                                    "insp_clip_mod",
                                    Command::SetClipModifiers {
                                        sequence_id: sequence_id.clone(),
                                        track_id: track_id.clone(),
                                        clip_id: clip_id.clone(),
                                        speed: sp as f64,
                                        reverse: rev,
                                        freeze_frame_tick: freeze_val,
                                        opacity: op,
                                        blend_mode: bm,
                                    },
                                );
                            }

                            // Retime Optical Flow / Frame Blending, Video Stabilizer & Multicam
                            let mut cext = sess.project.clip_ext.get(clip_id).cloned().unwrap_or_default();
                            let mut cext_ch = false;
                            ui.horizontal(|ui| {
                                ui.label("Retime:");
                                egui::ComboBox::from_id_salt("clip_retime_cb")
                                    .selected_text(format!("{:?}", cext.retime_mode))
                                    .show_ui(ui, |ui| {
                                        for rm in [RetimeMode::FrameSampling, RetimeMode::FrameBlending, RetimeMode::OpticalFlow] {
                                            if ui.selectable_value(&mut cext.retime_mode, rm, format!("{rm:?}")).clicked() {
                                                cext_ch = true;
                                            }
                                        }
                                    });
                            });

                            if let ClipSource::Multicam { angles, active_angle } = &clip.source {
                                ui.horizontal_wrapped(|ui| {
                                    ui.label("Multicam Angle:");
                                    for (ai, _) in angles.iter().enumerate() {
                                        if ui.selectable_label(*active_angle == ai, format!("Cam {}", ai + 1)).clicked() {
                                            let _ = sess.execute(Command::SetClipMulticamAngle {
                                                sequence_id: sequence_id.clone(),
                                                track_id: track_id.clone(),
                                                clip_id: clip_id.clone(),
                                                angle: ai,
                                            });
                                        }
                                    }
                                });
                            }

                            let mut stab = cext.stabilize.clone().unwrap_or_default();
                            ui.horizontal_wrapped(|ui| {
                                if ui.checkbox(&mut stab.enabled, "Auto Stabilize").changed() {
                                    cext.stabilize = Some(stab.clone());
                                    cext_ch = true;
                                }
                                if ui.small_button("Analyze Motion").clicked() {
                                    if let ClipSource::MediaAsset { asset_id } = &clip.source {
                                        let fps = sess.project.fps.as_f64().max(1.0);
                                        let n_samples = ((clip.timeline_duration.to_seconds() * fps).round() as usize).clamp(4, 30);
                                        let mut frames = Vec::with_capacity(n_samples);
                                        for fi in 0..n_samples {
                                            let t_s = clip.source_in.to_seconds() + fi as f64 / fps;
                                            if let Some(b) = sess.media_cache.fetch_frame(asset_id, t_s, 160, 90) {
                                                frames.push(b);
                                            }
                                        }
                                        if frames.len() >= 2 {
                                            stab.enabled = true;
                                            stab.mode = StabilizeMode::TranslationRotationScale;
                                            stab.solved_offsets = solve_video_stabilization(
                                                &frames,
                                                stab.mode,
                                                stab.smoothness,
                                                stab.auto_zoom,
                                                stab.max_zoom,
                                            );
                                            cext.stabilize = Some(stab.clone());
                                            cext_ch = true;
                                            sess.status_banner = format!("Stabilized {} frames (Auto-Zoom)", frames.len());
                                        }
                                    }
                                }
                            });
                            if stab.enabled {
                                if ui.add(egui::Slider::new(&mut stab.smoothness, 0.0..=1.0).text("Stab Smooth")).changed() {
                                    cext.stabilize = Some(stab.clone());
                                    cext_ch = true;
                                }
                            }
                            if cext_ch {
                                let _ = sess.execute_coalesced(
                                    "insp_clip_ext",
                                    Command::SetClipExt { clip_id: clip_id.clone(), ext: cext },
                                );
                            }

                            // Precise Trim & Duration controls
                            ui.separator();
                            let mut start_s = clip.timeline_start.to_seconds() as f32;
                            let mut dur_s = clip.timeline_duration.to_seconds() as f32;
                            let mut src_s = clip.source_in.to_seconds() as f32;
                            let mut trim_ch = false;
                            trim_ch |= ui.add(egui::DragValue::new(&mut start_s).speed(0.05).range(0.0..=3600.0).prefix("Start: ").suffix("s")).changed();
                            trim_ch |= ui.add(egui::DragValue::new(&mut dur_s).speed(0.05).range(0.05..=3600.0).prefix("Dur: ").suffix("s")).changed();
                            trim_ch |= ui.add(egui::DragValue::new(&mut src_s).speed(0.05).range(0.0..=3600.0).prefix("Src In: ").suffix("s")).changed();
                            if trim_ch {
                                let _ = sess.execute_coalesced(
                                    "insp_clip_trim",
                                    Command::TrimMoveClip {
                                        sequence_id: sequence_id.clone(),
                                        track_id: track_id.clone(),
                                        clip_id: clip_id.clone(),
                                        timeline_start: Tick::from_seconds(start_s as f64),
                                        timeline_duration: Tick::from_seconds(dur_s as f64),
                                        source_in: Tick::from_seconds(src_s as f64),
                                    },
                                );
                            }

                            // Clip Layer Styles (Undoable via UpdateClipStyles)
                            ui.separator();
                            ui.label(egui::RichText::new("Clip Layer Styles").strong());
                            let mut styles = clip.styles.clone();
                            if draw_layer_styles_ui(ui, &mut styles) {
                                let _ = sess.execute(Command::UpdateClipStyles {
                                    sequence_id: sequence_id.clone(),
                                    track_id: track_id.clone(),
                                    clip_id: clip_id.clone(),
                                    styles,
                                });
                            }
                        }
                    }
                }
            }
        }

        // Active Applied Effects Stack
        ui.separator();
        ui.label(egui::RichText::new("Applied Effect Stack").strong().color(ACCENT_VIOLET));

        let fx_list: Vec<EffectInstance> = match &target {
            EffectTarget::CompLayer { comp_id, layer_id } => sess
                .project
                .find_comp(comp_id)
                .and_then(|c| c.layers.iter().find(|l| l.id == *layer_id))
                .map(|l| l.effects.clone())
                .unwrap_or_default(),
            EffectTarget::SequenceClip { sequence_id, track_id, clip_id } => sess
                .project
                .find_sequence(sequence_id)
                .and_then(|s| s.tracks.iter().find(|t| t.id == *track_id))
                .and_then(|t| t.clips.iter().find(|c| c.id == *clip_id))
                .map(|c| c.effects.clone())
                .unwrap_or_default(),
        };

        if fx_list.is_empty() {
            ui.label("No effects added yet. Pick one from Effects & Presets.");
        }

        for eff in fx_list {
            let desc_opt = sess.catalog.find(&eff.effect_id).cloned();
            studio_card(ui).show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new(&eff.display_name).strong());
                    if ui.small_button("Remove").clicked() {
                        let _ = sess.execute(Command::RemoveEffect {
                            target: target.clone(),
                            effect_instance_id: eff.id.clone(),
                        });
                    }
                });
                if let Some(desc) = desc_opt {
                    for p in &desc.params {
                        if !p.beginner_visible && !show_advanced {
                            continue;
                        }
                        let cur = eff.params.get(&p.id).unwrap_or(&p.default);
                        match (&p.kind, cur) {
                            (ParamKind::Float { min, max, unit, .. }, ParamValue::Float(v)) => {
                                let mut f = *v as f32;
                                ui.horizontal(|ui| {
                                    let resp = ui
                                        .add(egui::Slider::new(&mut f, (*min as f32)..=(*max as f32)).text(format!("{} ({})", p.label, unit)))
                                        .on_hover_text(&p.tooltip);
                                    if resp.changed() {
                                        let key = format!("fx_{}_{}", eff.id, p.id);
                                        let _ = sess.execute_coalesced(
                                            &key,
                                            Command::UpdateEffectParam {
                                                target: target.clone(),
                                                effect_instance_id: eff.id.clone(),
                                                param_id: p.id.clone(),
                                                value: ParamValue::Float(f as f64),
                                            },
                                        );
                                    }
                                    if ui.small_button("Key").on_hover_text("Insert keyframe at current playhead").clicked() {
                                        let _ = sess.execute(Command::SetEffectKeyframe {
                                            target: target.clone(),
                                            effect_instance_id: eff.id.clone(),
                                            param_id: p.id.clone(),
                                            time: sess.project.playhead,
                                            scalar: f as f64,
                                            easing: InterpType::EasyEase,
                                        });
                                    }
                                });
                                let expr_key = format!("{}:{}", eff.id, p.id);
                                if show_advanced {
                                    let entry = state.expr_drafts.entry(expr_key.clone()).or_insert_with(|| {
                                        eff.expressions.get(&p.id).cloned().unwrap_or_default()
                                    });
                                    ui.horizontal(|ui| {
                                        ui.label(egui::RichText::new("fx=").small().monospace().color(ACCENT_VIOLET));
                                        if ui.add(egui::TextEdit::singleline(entry).desired_width(140.0).hint_text("e.g. value + sin(time*3)*10")).lost_focus() {
                                            let _ = sess.execute(Command::SetEffectExpression {
                                                target: target.clone(),
                                                effect_instance_id: eff.id.clone(),
                                                param_id: p.id.clone(),
                                                expression: entry.clone(),
                                            });
                                        }
                                    });
                                }
                            }
                            (ParamKind::Vec2, ParamValue::Vec2(v)) => {
                                let mut xy = [v[0] as f32, v[1] as f32];
                                let mut vch = false;
                                ui.horizontal(|ui| {
                                    ui.label(&p.label).on_hover_text(&p.tooltip);
                                    vch |= ui.add(egui::DragValue::new(&mut xy[0]).speed(0.01).prefix("X: ")).changed();
                                    vch |= ui.add(egui::DragValue::new(&mut xy[1]).speed(0.01).prefix("Y: ")).changed();
                                });
                                if vch {
                                    let key = format!("fx_v2_{}_{}", eff.id, p.id);
                                    let _ = sess.execute_coalesced(
                                        &key,
                                        Command::UpdateEffectParam {
                                            target: target.clone(),
                                            effect_instance_id: eff.id.clone(),
                                            param_id: p.id.clone(),
                                            value: ParamValue::Vec2([xy[0] as f64, xy[1] as f64]),
                                        },
                                    );
                                }
                            }
                            (ParamKind::Bool, ParamValue::Bool(b)) => {
                                let mut val = *b;
                                if ui.checkbox(&mut val, &p.label).on_hover_text(&p.tooltip).changed() {
                                    let _ = sess.execute(Command::UpdateEffectParam {
                                        target: target.clone(),
                                        effect_instance_id: eff.id.clone(),
                                        param_id: p.id.clone(),
                                        value: ParamValue::Bool(val),
                                    });
                                }
                            }
                            (ParamKind::Color, ParamValue::Color(c)) => {
                                let mut rgb = [c[0] as f32, c[1] as f32, c[2] as f32];
                                ui.horizontal(|ui| {
                                    ui.label(&p.label);
                                    if ui.color_edit_button_rgb(&mut rgb).changed() {
                                        let _ = sess.execute(Command::UpdateEffectParam {
                                            target: target.clone(),
                                            effect_instance_id: eff.id.clone(),
                                            param_id: p.id.clone(),
                                            value: ParamValue::Color([rgb[0] as f64, rgb[1] as f64, rgb[2] as f64, c[3]]),
                                        });
                                    }
                                });
                            }
                            (ParamKind::Enum { options }, ParamValue::Enum(idx)) => {
                                let mut cur_idx = (*idx).min(options.len().saturating_sub(1));
                                let label_txt = options.get(cur_idx).map(String::as_str).unwrap_or("");
                                egui::ComboBox::from_label(&p.label)
                                    .selected_text(label_txt)
                                    .show_ui(ui, |ui| {
                                        for (oi, opt) in options.iter().enumerate() {
                                            if ui.selectable_value(&mut cur_idx, oi, opt).clicked() {
                                                let _ = sess.execute(Command::UpdateEffectParam {
                                                    target: target.clone(),
                                                    effect_instance_id: eff.id.clone(),
                                                    param_id: p.id.clone(),
                                                    value: ParamValue::Enum(cur_idx),
                                                });
                                            }
                                        }
                                    });
                            }
                            _ => {}
                        }
                    }
                }
            });
            ui.add_space(4.0);
        }
    });
}

fn draw_layer_styles_ui(ui: &mut Ui, styles: &mut LayerStyles) -> bool {
    let mut ch = false;
    ui.horizontal_wrapped(|ui| {
        ch |= ui.checkbox(&mut styles.drop_shadow_enabled, "Drop Shadow").changed();
        ch |= ui.checkbox(&mut styles.inner_shadow_enabled, "Inner Shadow").changed();
        ch |= ui.checkbox(&mut styles.outer_glow_enabled, "Outer Glow").changed();
        ch |= ui.checkbox(&mut styles.inner_glow_enabled, "Inner Glow").changed();
        ch |= ui.checkbox(&mut styles.bevel_emboss_enabled, "Bevel & Emboss").changed();
        ch |= ui.checkbox(&mut styles.satin_enabled, "Satin").changed();
        ch |= ui.checkbox(&mut styles.stroke_enabled, "Alpha Stroke").changed();
        ch |= ui.checkbox(&mut styles.color_overlay_enabled, "Color Overlay").changed();
        ch |= ui.checkbox(&mut styles.gradient_overlay_enabled, "Gradient Overlay").changed();
    });
    if styles.satin_enabled {
        ui.horizontal(|ui| {
            ch |= ui.add(egui::Slider::new(&mut styles.satin_opacity, 0.0..=1.0).text("Satin Opacity")).changed();
            ch |= ui.color_edit_button_rgb(&mut styles.satin_color).changed();
        });
    }
    ch
}

