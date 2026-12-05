//! Text Layout, Font Resolution (`fontique` + `skrifa` + geometric fallback),
//! Typewriter & Per-Character Range Animator, Gradient/Shadow/Stroke Text Rendering (`vello_cpu`),
//! and 3D Extrudable Glyph Outlines.

use crate::pixmap_to_linear_buffer;
use fontique::{Collection, CollectionOptions, QueryFamily, SourceCache};
use prism_color::{linear_to_srgb, PixelBuffer};
use prism_project::{TextAlign, TextLayerSpec};
use skrifa::font::glyph::outline::PathSink;
use skrifa::font::Font;
use skrifa::{DrawMemory, ScalerFont};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};
use vello_cpu::color::{AlphaColor, Srgb};
use vello_cpu::kurbo::{Affine, BezPath, Point, Rect, RoundedRect, Shape, Stroke};
use vello_cpu::peniko::{ColorStop, ColorStops, Extend, Gradient, LinearGradientPosition};
use vello_cpu::{Pixmap, RenderContext, Resources};

static FONT_CACHE: OnceLock<Mutex<HashMap<String, Option<Arc<Vec<u8>>>>>> = OnceLock::new();

struct KurboSink {
    path: BezPath,
    ox: f64,
    oy: f64,
}

impl PathSink for KurboSink {
    fn move_to(&mut self, x: f32, y: f32) {
        self.path.move_to((self.ox + x as f64, self.oy - y as f64));
    }

    fn line_to(&mut self, x: f32, y: f32) {
        self.path.line_to((self.ox + x as f64, self.oy - y as f64));
    }

    fn quad_to(&mut self, cx0: f32, cy0: f32, x: f32, y: f32) {
        self.path.quad_to(
            (self.ox + cx0 as f64, self.oy - cy0 as f64),
            (self.ox + x as f64, self.oy - y as f64),
        );
    }

    fn curve_to(&mut self, cx0: f32, cy0: f32, cx1: f32, cy1: f32, x: f32, y: f32) {
        self.path.curve_to(
            (self.ox + cx0 as f64, self.oy - cy0 as f64),
            (self.ox + cx1 as f64, self.oy - cy1 as f64),
            (self.ox + x as f64, self.oy - y as f64),
        );
    }

    fn close(&mut self) {
        self.path.close_path();
    }
}

fn load_font_bytes(family: &str) -> Option<Arc<Vec<u8>>> {
    let key = family.trim().to_lowercase();
    let cache = FONT_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(g) = cache.lock() {
        if let Some(hit) = g.get(&key) {
            return hit.clone();
        }
    }

    let mut found: Option<Arc<Vec<u8>>> = None;

    // 1. Try fontique system font discovery
    let mut collection = Collection::new(CollectionOptions {
        shared: false,
        system_fonts: true,
    });
    let mut source_cache = SourceCache::default();
    let mut query = collection.query(&mut source_cache);
    if !family.trim().is_empty() && !key.eq_ignore_ascii_case("sans") {
        query.set_families([QueryFamily::Named(family.trim()), QueryFamily::Named("Segoe UI"), QueryFamily::Named("Arial")]);
    } else {
        query.set_families([QueryFamily::Named("Segoe UI"), QueryFamily::Named("Arial"), QueryFamily::Named("Liberation Sans")]);
    }
    if let Some(qf) = query.first_available_font() {
        let data: Vec<u8> = qf.blob.data().to_vec();
        if Font::new(data.clone(), qf.index).is_some() {
            found = Some(Arc::new(data));
        }
    }

    // 2. Fallback direct Windows Fonts lookup if fontique returned empty
    if found.is_none() {
        for path in [
            r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\arial.ttf",
            r"C:\Windows\Fonts\calibri.ttf",
            r"C:\Windows\Fonts\consola.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ] {
            if let Ok(bytes) = std::fs::read(path) {
                if Font::new(bytes.clone(), 0).is_some() {
                    found = Some(Arc::new(bytes));
                    break;
                }
            }
        }
    }

    if let Ok(mut g) = cache.lock() {
        g.insert(key, found.clone());
    }
    found
}

fn fallback_block_glyph(ch: char, ox: f64, oy: f64, size: f64) -> (BezPath, f64) {
    let mut p = BezPath::new();
    let w = size * 0.52;
    let h = size * 0.70;
    if ch != ' ' {
        p.move_to((ox + w * 0.1, oy - h));
        p.line_to((ox + w * 0.9, oy - h));
        p.line_to((ox + w * 0.9, oy));
        p.line_to((ox + w * 0.1, oy));
        p.close_path();
    }
    (p, size * 0.62)
}

/// Built-in deterministic kinetic text presets supported by `TextLayerSpec::text_preset`.
pub const TEXT_PRESET_NAMES: &[&str] = &[
    "typewriter",
    "fade_up",
    "bounce",
    "tracking",
    "scramble",
    "blur_in",
    "jitter",
    "drop_in",
];

#[derive(Clone)]
struct ShapedGlyph {
    path: BezPath,
    char_norm: f32,
    word_norm: f32,
    line_norm: f32,
    char_idx: usize,
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let span = (edge1 - edge0).max(1e-5);
    let t = ((x - edge0) / span).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn scramble_char(ch: char, char_idx: usize, time_sec: f64, progress: f32) -> char {
    if ch.is_whitespace() || ch.is_control() {
        return ch;
    }
    const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789#@%*";
    let step = (time_sec * 18.0).floor() as usize;
    let hash = char_idx
        .wrapping_mul(1_664_525)
        .wrapping_add(step.wrapping_mul(1_013_904_223))
        .wrapping_add((progress * 100.0) as usize);
    ALPHABET[hash % ALPHABET.len()] as char
}

fn shape_text_glyphs_at(
    spec: &TextLayerSpec,
    max_width: f64,
    canvas_cx: f64,
    canvas_cy: f64,
    time_sec: f64,
) -> (Vec<ShapedGlyph>, Rect) {
    let font_bytes = load_font_bytes(&spec.font_family);
    let font_opt = font_bytes.as_ref().and_then(|b| Font::new(b.as_ref().clone(), 0));
    let scaler_opt = font_opt
        .as_ref()
        .map(|f| ScalerFont::unhinted(f.clone(), Some(spec.font_size_px.max(6.0))));
    let charmap_opt = font_opt.as_ref().map(|f| f.charmap());

    let preset_lc = spec.text_preset.trim().to_ascii_lowercase();
    let chars_all: Vec<char> = spec.text.chars().collect();
    let total_raw = chars_all.len().max(1);
    let eff_progress = if time_sec > 0.0 && preset_lc == "typewriter" && spec.typewriter_progress >= 0.999 {
        (time_sec / 1.5).clamp(0.0, 1.0) as f32
    } else {
        spec.typewriter_progress.clamp(0.0, 1.0)
    };
    let keep_count = ((chars_all.len() as f32) * eff_progress).round() as usize;
    let visible_text: String = if preset_lc == "scramble" {
        let settle = if time_sec > 0.0 {
            (time_sec / 1.5).clamp(0.0, 1.0) as f32
        } else if spec.typewriter_progress < 0.999 {
            spec.typewriter_progress
        } else {
            0.5
        };
        chars_all
            .into_iter()
            .enumerate()
            .map(|(idx, ch)| {
                let norm = idx as f32 / (total_raw.saturating_sub(1).max(1)) as f32;
                if norm <= settle {
                    ch
                } else {
                    scramble_char(ch, idx, time_sec, settle)
                }
            })
            .collect()
    } else {
        chars_all.into_iter().take(keep_count).collect()
    };
    if visible_text.is_empty() {
        return (Vec::new(), Rect::ZERO);
    }

    // Wrap into explicit lines + rough word wrapping when exceeding canvas width
    let mut lines: Vec<String> = Vec::new();
    for raw_line in visible_text.split('\n') {
        let mut cur = String::new();
        for word in raw_line.split_inclusive(' ') {
            let est_w = (cur.chars().count() + word.chars().count()) as f64
                * (spec.font_size_px as f64 * 0.56 + spec.tracking_px as f64);
            if !cur.is_empty() && est_w > max_width {
                lines.push(cur);
                cur = word.to_string();
            } else {
                cur.push_str(word);
            }
        }
        lines.push(cur);
    }

    let line_step = (spec.font_size_px * spec.line_height.max(0.7)) as f64;
    let total_h = (lines.len() as f64) * line_step;
    let start_y = canvas_cy - total_h * 0.5 + spec.font_size_px as f64 * 0.8;

    let total_visible_chars = visible_text.chars().filter(|c| !c.is_control()).count().max(1);
    let total_words = visible_text.split_whitespace().count().max(1);
    let total_lines = lines.len().max(1);

    let mut char_counter = 0usize;
    let mut word_counter = 0usize;
    let mut in_word = false;
    let mut shaped = Vec::new();
    let mut overall_bbox = Rect::new(f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);

    for (line_idx, line) in lines.iter().enumerate() {
        let baseline_y = start_y + line_idx as f64 * line_step;
        let line_norm = if total_lines <= 1 {
            0.0
        } else {
            line_idx as f32 / (total_lines - 1) as f32
        };
        let mut line_glyphs: Vec<(BezPath, f32, f32, f32, usize)> = Vec::new();
        let mut pen_x = 0.0f64;

        for ch in line.chars() {
            let norm = if total_visible_chars <= 1 {
                0.0
            } else {
                char_counter as f32 / (total_visible_chars - 1) as f32
            };
            if ch.is_whitespace() {
                if in_word {
                    word_counter += 1;
                    in_word = false;
                }
            } else {
                in_word = true;
            }
            let word_norm = if total_words <= 1 {
                0.0
            } else {
                (word_counter.min(total_words - 1)) as f32 / (total_words - 1) as f32
            };
            let cur_idx = char_counter;
            char_counter += 1;

            let (glyph_path, adv) = if let (Some(scaler), Some(cmap)) = (&scaler_opt, &charmap_opt) {
                let gid = cmap.map_unicode(ch).unwrap_or_default();
                if let Some(outline) = scaler.outline(gid) {
                    let mut sink = KurboSink {
                        path: BezPath::new(),
                        ox: pen_x,
                        oy: baseline_y,
                    };
                    if let Ok(metrics) = outline.draw(DrawMemory::Scratch, &mut sink) {
                        (sink.path, metrics.h_advance.unwrap_or(spec.font_size_px * 0.5) as f64)
                    } else {
                        fallback_block_glyph(ch, pen_x, baseline_y, spec.font_size_px as f64)
                    }
                } else {
                    fallback_block_glyph(ch, pen_x, baseline_y, spec.font_size_px as f64)
                }
            } else {
                fallback_block_glyph(ch, pen_x, baseline_y, spec.font_size_px as f64)
            };

            line_glyphs.push((glyph_path, norm, word_norm, line_norm, cur_idx));
            pen_x += adv + spec.tracking_px as f64;
        }
        if in_word {
            word_counter += 1;
            in_word = false;
        }

        let line_width = (pen_x - spec.tracking_px as f64).max(0.0);
        let shift_x = match spec.align {
            TextAlign::Left => canvas_cx - max_width * 0.5,
            TextAlign::Center => canvas_cx - line_width * 0.5,
            TextAlign::Right => canvas_cx + max_width * 0.5 - line_width,
        };

        for (mut gp, norm, w_norm, l_norm, c_idx) in line_glyphs {
            gp.apply_affine(Affine::translate((shift_x, 0.0)));
            let b = gp.bounding_box();
            if b.width() > 0.0 || b.height() > 0.0 {
                overall_bbox = overall_bbox.union(b);
            }
            shaped.push(ShapedGlyph {
                path: gp,
                char_norm: norm,
                word_norm: w_norm,
                line_norm: l_norm,
                char_idx: c_idx,
            });
        }
    }

    if !overall_bbox.x0.is_finite() {
        overall_bbox = Rect::new(canvas_cx - 40.0, canvas_cy - 20.0, canvas_cx + 40.0, canvas_cy + 20.0);
    }
    (shaped, overall_bbox)
}

fn shape_text_glyphs(
    spec: &TextLayerSpec,
    max_width: f64,
    canvas_cx: f64,
    canvas_cy: f64,
) -> (Vec<ShapedGlyph>, Rect) {
    shape_text_glyphs_at(spec, max_width, canvas_cx, canvas_cy, 0.0)
}

fn to_vello_srgb(c: [f32; 4], alpha_mul: f32) -> AlphaColor<Srgb> {
    AlphaColor::new([
        linear_to_srgb(c[0].clamp(0.0, 1.0)),
        linear_to_srgb(c[1].clamp(0.0, 1.0)),
        linear_to_srgb(c[2].clamp(0.0, 1.0)),
        (c[3] * alpha_mul).clamp(0.0, 1.0),
    ])
}

struct GlyphEval {
    dx: f64,
    dy: f64,
    sx: f64,
    sy: f64,
    rot_deg: f64,
    skew_x: f64,
    opacity: f32,
}

/// Renders a `TextLayerSpec` at `time_sec` (with `LayerExt` animators, presets, 3D per-char, and blurred shadow).
pub fn rasterize_text_layer_at(
    spec: &TextLayerSpec,
    ext: Option<&prism_project::LayerExt>,
    width: u32,
    height: u32,
    time_sec: f64,
) -> PixelBuffer {
    if width == 0 || height == 0 {
        return PixelBuffer::new(1, 1);
    }
    let wf = width as f64;
    let hf = height as f64;
    let box_w = ext
        .and_then(|e| e.text_box_size.map(|s| s[0] as f64))
        .unwrap_or(wf * 0.86)
        .max(24.0);
    let (glyphs, bbox) = shape_text_glyphs_at(spec, box_w, wf * 0.5, hf * 0.5, time_sec);
    if glyphs.is_empty() && !spec.bg_box {
        return PixelBuffer::new(width, height);
    }

    let animators = ext.map(|e| e.text_animators.as_slice()).unwrap_or(&[]);
    let shadow_blur = ext
        .map(|e| e.text_shadow_blur_px.max(spec.shadow_blur_px))
        .unwrap_or(spec.shadow_blur_px);

    let preset_lc = spec.text_preset.trim().to_ascii_lowercase();
    let preset_prog = if time_sec > 0.0 {
        (time_sec / 1.5).clamp(0.0, 1.0) as f32
    } else if spec.typewriter_progress < 0.999 {
        spec.typewriter_progress
    } else {
        0.5
    };

    let eval_glyph_offset = |g: &ShapedGlyph| -> GlyphEval {
        let lo = spec.animator_range_start.min(spec.animator_range_end);
        let hi = spec.animator_range_start.max(spec.animator_range_end);
        let in_base = g.char_norm >= lo && g.char_norm <= hi;
        let mut dx = 0.0f64;
        let mut dy = if in_base { spec.animator_y_offset_px as f64 } else { 0.0 };
        let mut sx = 1.0f64;
        let mut sy = 1.0f64;
        let mut rot = 0.0f64;
        let mut skew_x = 0.0f64;
        let mut op = if in_base { spec.animator_opacity.clamp(0.0, 1.0) } else { 1.0 };

        // Apply deterministic text_preset driver
        let local_t = ((preset_prog * 1.4 - g.char_norm * 0.4) / 1.0).clamp(0.0, 1.0);
        let inv_t = 1.0 - local_t;
        let font_sz = spec.font_size_px.max(6.0) as f64;
        match preset_lc.as_str() {
            "fade_up" => {
                dy += (inv_t as f64) * font_sz * 0.55;
                op *= smoothstep(0.0, 0.85, local_t);
            }
            "bounce" => {
                let damp = (-local_t as f64 * 4.5).exp() * (local_t as f64 * std::f64::consts::TAU * 2.0).sin();
                dy -= damp.abs() * font_sz * 0.5;
                let s = (1.0 + damp * 0.35).clamp(0.3, 1.8);
                sx *= s;
                sy *= s;
            }
            "tracking" => {
                dx += (g.char_norm as f64 - 0.5) * (inv_t as f64) * font_sz * 2.2;
                op *= smoothstep(0.0, 0.4, local_t.max(0.25));
            }
            "scramble" => {
                dy += ((g.char_idx as f64 * 3.1 + time_sec * 11.0).sin()) * (inv_t as f64) * 3.0;
            }
            "blur_in" => {
                let s = 1.0 + (inv_t as f64) * 0.35;
                sx *= s;
                sy *= s;
                op *= (0.25 + 0.75 * local_t).clamp(0.0, 1.0);
            }
            "jitter" => {
                let idx_f = g.char_idx as f64 + 1.0;
                dx += (idx_f * 12.9898 + time_sec * 17.0).sin() * font_sz * 0.09;
                dy += (idx_f * 78.233 + time_sec * 19.0).cos() * font_sz * 0.09;
                rot += (idx_f * 45.164 + time_sec * 13.0).sin() * 9.0;
            }
            "drop_in" => {
                dy -= (inv_t * inv_t) as f64 * font_sz * 1.4;
                let s = 1.0 + (inv_t as f64) * 0.45;
                sx *= s;
                sy *= s;
                rot += (inv_t as f64) * if g.char_idx % 2 == 0 { -18.0 } else { 18.0 };
                op *= smoothstep(0.0, 0.35, local_t.max(0.15));
            }
            _ => {}
        }

        for anim in animators {
            if !anim.enabled {
                continue;
            }
            let unit_u = match anim.animate_mode {
                1 => g.word_norm,
                2 => g.line_norm,
                _ => g.char_norm,
            };
            let a0 = (anim.range_start_pct + anim.offset_pct) / 100.0;
            let a1 = (anim.range_end_pct + anim.offset_pct) / 100.0;
            let alo = a0.min(a1);
            let ahi = a0.max(a1);

            let w = if anim.range_smoothness <= 0.01 {
                if unit_u >= alo && unit_u <= ahi { 1.0f32 } else { 0.0f32 }
            } else {
                let feather = 0.22 * anim.range_smoothness.clamp(0.01, 2.0);
                let rise = smoothstep(alo - feather, alo + feather * 0.25, unit_u);
                let fall = 1.0 - smoothstep(ahi - feather * 0.25, ahi + feather, unit_u);
                (rise * fall).clamp(0.0, 1.0)
            };

            if w > 1e-4 {
                let wf64 = w as f64;
                dx += anim.pos_offset[0] as f64 * wf64 + (unit_u as f64 - 0.5) * anim.tracking_px as f64 * wf64;
                dy += anim.pos_offset[1] as f64 * wf64;
                let sc = 1.0 + ((anim.scale_pct as f64 / 100.0).max(0.05) - 1.0) * wf64;
                sx *= sc;
                sy *= sc;
                rot += anim.rotation_deg as f64 * wf64;
                skew_x += (anim.skew_deg as f64).to_radians().tan() * wf64;
                let op_mul = 1.0 + ((anim.opacity_pct / 100.0).clamp(0.0, 1.0) - 1.0) * w;
                op *= op_mul;

                if anim.wiggly_amt.abs() > 1e-3 {
                    let idx_f = g.char_idx as f64 + 1.0;
                    let amp = anim.wiggly_amt as f64 * wf64;
                    dx += (idx_f * 12.9898 + time_sec * 4.1).sin() * amp;
                    dy += (idx_f * 78.233 + time_sec * 3.7).cos() * amp;
                    rot += (idx_f * 37.719 + time_sec * 5.3).sin() * amp * 0.5;
                }
            }
        }

        // Per-character 3D foreshortening & perspective keystone tilt
        if spec.per_char_3d {
            let yaw_rad = (rot * 0.65 + (g.char_norm as f64 - 0.5) * 28.0).to_radians();
            let foreshorten = yaw_rad.cos().abs().max(0.25);
            sx *= foreshorten;
            skew_x += yaw_rad.sin() * 0.18;
            let depth_scale = (1.0 + yaw_rad.sin() * 0.12).clamp(0.65, 1.35);
            sx *= depth_scale;
            sy *= depth_scale;
        }

        GlyphEval { dx, dy, sx, sy, rot_deg: rot, skew_x, opacity: op.clamp(0.0, 1.0) }
    };

    let glyph_affine = |gb: Rect, ev: &GlyphEval, extra_x: f64, extra_y: f64| -> Affine {
        let gcx = (gb.x0 + gb.x1) * 0.5;
        let gcy = (gb.y0 + gb.y1) * 0.5;
        let shear = Affine::new([1.0, 0.0, ev.skew_x, 1.0, 0.0, 0.0]);
        Affine::translate((extra_x + ev.dx + gcx, extra_y + ev.dy + gcy))
            * Affine::rotate(ev.rot_deg.to_radians())
            * shear
            * Affine::scale_non_uniform(ev.sx, ev.sy)
            * Affine::translate((-gcx, -gcy))
    };

    // Optional blurred drop shadow rendered into an isolated shadow layer
    let shadow_buf = if spec.shadow_enabled && shadow_blur > 0.25 && !glyphs.is_empty() {
        let mut sctx = RenderContext::new(width as u16, height as u16);
        for g in &glyphs {
            let ev = eval_glyph_offset(g);
            if ev.opacity <= 1e-3 || g.path.elements().is_empty() {
                continue;
            }
            let xf = glyph_affine(g.path.bounding_box(), &ev, spec.shadow_offset[0] as f64, spec.shadow_offset[1] as f64);
            sctx.set_paint(to_vello_srgb(spec.shadow_color, ev.opacity));
            sctx.set_transform(xf);
            sctx.fill_path(&g.path);
        }
        sctx.flush();
        let mut spix = Pixmap::new(width as u16, height as u16);
        let mut sres = Resources::new();
        sctx.render(&mut spix, &mut sres);
        let raw_shadow = pixmap_to_linear_buffer(&spix);
        Some(prism_effects::blur::gaussian_blur(&raw_shadow, shadow_blur, shadow_blur, false))
    } else {
        None
    };

    let mut ctx = RenderContext::new(width as u16, height as u16);

    if spec.bg_box {
        let pad_x = (spec.font_size_px * 0.35) as f64;
        let pad_y = (spec.font_size_px * 0.25) as f64;
        let box_rect = RoundedRect::new(
            (bbox.x0 - pad_x).max(0.0),
            (bbox.y0 - pad_y).max(0.0),
            (bbox.x1 + pad_x).min(wf),
            (bbox.y1 + pad_y).min(hf),
            10.0,
        );
        ctx.set_paint(to_vello_srgb(spec.bg_color, 1.0));
        ctx.fill_path(&box_rect.to_path(0.2));
    }

    // Crisp unblurred shadow fast path
    if spec.shadow_enabled && shadow_buf.is_none() {
        for g in &glyphs {
            let ev = eval_glyph_offset(g);
            if ev.opacity <= 1e-3 || g.path.elements().is_empty() {
                continue;
            }
            let xf = glyph_affine(g.path.bounding_box(), &ev, spec.shadow_offset[0] as f64, spec.shadow_offset[1] as f64);
            ctx.set_paint(to_vello_srgb(spec.shadow_color, ev.opacity));
            ctx.set_transform(xf);
            ctx.fill_path(&g.path);
        }
    }

    for g in &glyphs {
        if g.path.elements().is_empty() {
            continue;
        }
        let ev = eval_glyph_offset(g);
        if ev.opacity <= 1e-3 {
            continue;
        }
        let xf = glyph_affine(g.path.bounding_box(), &ev, 0.0, 0.0);
        ctx.set_transform(xf);

        if spec.gradient_enabled {
            let grad = Gradient {
                kind: LinearGradientPosition {
                    start: Point::new(bbox.x0, bbox.y0),
                    end: Point::new(bbox.x0, bbox.y1.max(bbox.y0 + 1.0)),
                }
                .into(),
                stops: ColorStops::from(&[
                    ColorStop::from((0.0, to_vello_srgb(spec.color, ev.opacity))),
                    ColorStop::from((1.0, to_vello_srgb(spec.gradient_end_color, ev.opacity))),
                ][..]),
                extend: Extend::Pad,
                ..Default::default()
            };
            ctx.set_paint(grad);
        } else {
            ctx.set_paint(to_vello_srgb(spec.color, ev.opacity));
        }
        ctx.fill_path(&g.path);

        if spec.stroke_width_px > 0.1 {
            ctx.set_paint(to_vello_srgb(spec.stroke_color, ev.opacity));
            ctx.set_stroke(Stroke::new(spec.stroke_width_px as f64));
            ctx.stroke_path(&g.path);
        }
    }

    ctx.flush();
    let mut pix = Pixmap::new(width as u16, height as u16);
    let mut res = Resources::new();
    ctx.render(&mut pix, &mut res);
    let mut fg_buf = pixmap_to_linear_buffer(&pix);
    if preset_lc == "blur_in" {
        let blur_rad = ((1.0 - preset_prog).max(0.0) * 8.0).clamp(0.0, 10.0);
        if blur_rad > 0.35 {
            fg_buf = prism_effects::blur::gaussian_blur(&fg_buf, blur_rad, blur_rad, false);
        }
    }
    if let Some(mut s_buf) = shadow_buf {
        for (idx, (dst, &fg)) in s_buf.data.iter_mut().zip(fg_buf.data.iter()).enumerate() {
            *dst = prism_color::blend_pixel(*dst, fg, 1.0, prism_color::BlendMode::Normal, idx as u32);
        }
        s_buf
    } else {
        fg_buf
    }
}

/// Renders a `TextLayerSpec` (with optional `LayerExt` range animators & blurred shadow) into linear `PixelBuffer`.
pub fn rasterize_text_layer_with_ext(
    spec: &TextLayerSpec,
    ext: Option<&prism_project::LayerExt>,
    width: u32,
    height: u32,
) -> PixelBuffer {
    rasterize_text_layer_at(spec, ext, width, height, 0.0)
}

/// Renders a `TextLayerSpec` (background plate, drop shadow, fill/gradient, stroke, range animator) into linear `PixelBuffer`.
pub fn rasterize_text_layer(spec: &TextLayerSpec, width: u32, height: u32) -> PixelBuffer {
    rasterize_text_layer_with_ext(spec, None, width, height)
}

/// Extracts centered 2D glyph outlines used by `scene3d.rs` to generate extruded 3D text meshes.
pub fn extract_text_outlines_for_3d(text: &str, font_size_px: f32) -> Vec<BezPath> {
    let spec = TextLayerSpec {
        text: text.to_string(),
        font_size_px,
        ..Default::default()
    };
    let (glyphs, _) = shape_text_glyphs(&spec, 2000.0, 0.0, 0.0);
    glyphs
        .into_iter()
        .filter(|g| !g.path.elements().is_empty())
        .map(|g| g.path)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_project::v2::{LayerExt, TextAnimatorSpec};

    #[test]
    fn text_presets_and_extended_animators_render_distinctly() {
        let base_spec = TextLayerSpec {
            text: "PRISM CUT".into(),
            font_size_px: 38.0,
            ..Default::default()
        };
        let base_img = rasterize_text_layer_at(&base_spec, None, 256, 96, 0.5);

        for preset in TEXT_PRESET_NAMES {
            let mut ps = base_spec.clone();
            ps.text_preset = (*preset).into();
            if *preset == "typewriter" {
                ps.typewriter_progress = 0.45;
            }
            let img = rasterize_text_layer_at(&ps, None, 256, 96, 0.4);
            let lit = img.data.iter().filter(|p| p[3] > 0.1).count();
            assert!(lit > 20, "preset {preset} rendered empty");
            assert!(img.rmse(&base_img) > 0.002, "preset {preset} made no visual difference");
        }

        // Test TextAnimatorSpec extensions: range_smoothness, wiggly_amt, skew_deg, animate_mode, per_char_3d
        let mut spec_3d = base_spec.clone();
        spec_3d.per_char_3d = true;
        let lex = LayerExt {
            text_animators: vec![TextAnimatorSpec {
                id: "ta_ext".into(),
                name: "Word Skew Wiggle".into(),
                enabled: true,
                range_start_pct: 0.0,
                range_end_pct: 60.0,
                range_smoothness: 0.8,
                wiggly_amt: 6.0,
                skew_deg: 22.0,
                animate_mode: 1, // Word mode
                pos_offset: [0.0, -8.0],
                ..Default::default()
            }],
            ..Default::default()
        };
        let ext_img_0 = rasterize_text_layer_at(&spec_3d, Some(&lex), 256, 96, 0.0);
        let ext_img_1 = rasterize_text_layer_at(&spec_3d, Some(&lex), 256, 96, 0.7);
        assert!(ext_img_0.rmse(&base_img) > 0.01);
        assert!(ext_img_0.rmse(&ext_img_1) > 0.002, "wiggly_amt should animate over time");
    }
}

