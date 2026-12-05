//! Clean-room importers for:
//! 1. Adobe After Effects Preset files (`.ffx` — binary RIFX/RIFF or text/JSON)
//! 2. Alight Motion XML projects & presets (`.xml` — `<scene>`, `<text>`, `<shape>`, `<nullobj>`, `<effect>`)
//!
//! Zero extra external dependencies (100% offline-clean).

use crate::model::{
    AnimatedTransform, Composition, EffectInstance, Layer, LayerKind, LayerStyles, ShapeKind,
    ShapeLayerSpec, TextLayerSpec, TrackMatteMode,
};
use prism_color::{BlendMode, ColorSpace};
use prism_effects::{EffectPreset, ParamValue};
use prism_math::keyframe::{InterpType, Keyframe};
use prism_math::{PropertyTrack, Vec3};
use prism_time::{FrameRate, Tick, TimeRange};
use std::collections::BTreeMap;

/// Result of importing an After Effects `.ffx` preset file.
#[derive(Debug, Clone)]
pub struct FfxImportResult {
    pub preset_name: String,
    pub presets: Vec<EffectPreset>,
    pub matched_effect_ids: Vec<String>,
    pub warnings: Vec<String>,
}

/// Result of importing an Alight Motion `.xml` project/preset file.
#[derive(Debug, Clone)]
pub struct AlightMotionImportResult {
    pub comp: Composition,
    pub presets: Vec<EffectPreset>,
    pub warnings: Vec<String>,
}

/// Maps an After Effects match-name or plugin identifier (lowercased) to a native PrismCut `fx.*` ID.
fn map_ae_match_name(haystack_lower: &str) -> Vec<(&'static str, &'static str, [u8; 3])> {
    const RULES: &[(&[&str], &str, &str, [u8; 3])] = &[
        (&["adbe glo2", "adbe glow", "deep glow", "s_glow", "optical glow"], "fx.glow.deep", "AE Deep Glow", [90, 210, 255]),
        (&["bloom"], "fx.glow.bloom", "AE Bloom", [255, 220, 140]),
        (&["lens flare", "optical flares"], "fx.glow.lens_flare", "AE Lens Flare", [255, 200, 90]),
        (&["light rays", "cc light rays", "shine"], "fx.glow.light_rays", "AE Light Rays", [255, 235, 160]),
        (&["light sweep", "cc light sweep"], "fx.glow.light_sweep", "AE Light Sweep", [220, 240, 255]),
        (&["halation"], "fx.glow.halation", "AE Halation", [255, 120, 90]),
        (&["adbe gaussian blur", "gaussian blur", "s_blur"], "fx.blur.gaussian", "AE Gaussian Blur", [120, 180, 240]),
        (&["adbe fast blur", "box blur"], "fx.blur.fast_box", "AE Fast Box Blur", [120, 175, 230]),
        (&["directional blur", "motion blur", "rsmb", "s_blurmocurves"], "fx.blur.directional", "AE Directional Blur", [110, 165, 235]),
        (&["radial blur", "cc radial"], "fx.blur.radial", "AE Radial Blur", [130, 170, 245]),
        (&["camera lens blur", "lens blur", "bokeh"], "fx.blur.lens_bokeh", "AE Camera Lens Blur", [150, 180, 255]),
        (&["adbe sharpen", "sharpen"], "fx.sharpen.basic", "AE Sharpen", [200, 220, 240]),
        (&["unsharp mask"], "fx.sharpen.unsharp", "AE Unsharp Mask", [210, 230, 250]),
        (&["adbe exposure", "exposure"], "fx.color.exposure", "AE Exposure", [250, 215, 120]),
        (&["brightness & contrast", "brightness and contrast"], "fx.color.brightness_contrast", "AE Brightness/Contrast", [240, 210, 130]),
        (&["hue saturation", "hue/saturation", "adbe hue"], "fx.color.hue_saturation", "AE Hue/Saturation", [235, 130, 220]),
        (&["adbe curves", "curvescustom"], "fx.color.curves_fx", "AE Curves", [210, 180, 250]),
        (&["adbe pro levels", "adbe levels"], "fx.color.levels", "AE Levels", [200, 200, 230]),
        (&["adbe tint", "cc toner"], "fx.color.tint", "AE Tint", [180, 160, 220]),
        (&["vignette", "lumetri"], "fx.color.vignette", "AE Vignette / Look", [110, 90, 140]),
        (&["vibrance"], "fx.color.vibrance", "AE Vibrance", [245, 155, 120]),
        (&["turbulent displace"], "fx.distort.turbulent", "AE Turbulent Displace", [120, 225, 190]),
        (&["wave warp"], "fx.distort.wave", "AE Wave Warp", [100, 215, 210]),
        (&["adbe ripple", "ripple"], "fx.distort.ripple", "AE Ripple", [95, 205, 230]),
        (&["adbe twirl", "twirl"], "fx.distort.twirl", "AE Twirl", [155, 140, 245]),
        (&["adbe bulge", "bulge", "optics compensation"], "fx.distort.bulge", "AE Bulge / Optics", [145, 160, 240]),
        (&["s_shake", "wiggle", "camera shake"], "fx.distort.camera_shake", "AE Camera Shake", [245, 140, 90]),
        (&["corner pin", "cc power pin"], "fx.distort.corner_pin", "AE Corner Pin", [160, 210, 140]),
        (&["motion tile", "adbe tile", "repetile"], "fx.distort.mirror", "AE Motion Tile / Mirror", [130, 210, 175]),
        (&["chromatic", "rgb split", "shift channels", "vr chromatic"], "fx.distort.rgb_split", "AE RGB Split / Chromatic", [255, 95, 165]),
        (&["glitch", "vr digital glitch"], "fx.distort.glitch", "AE Digital Glitch", [255, 70, 140]),
        (&["adbe geometry2", "adbe transform"], "fx.distort.transform_2d", "AE Transform", [140, 195, 250]),
        (&["drop shadow"], "fx.style.drop_shadow", "AE Drop Shadow", [80, 90, 110]),
        (&["stroke", "vegas"], "fx.style.stroke", "AE Stroke", [240, 240, 255]),
        (&["fractal noise", "turbulent noise"], "fx.noise.fractal", "AE Fractal Noise", [150, 160, 175]),
        (&["adbe noise", "add grain", "film grain"], "fx.noise.film_grain", "AE Film Grain / Noise", [165, 160, 150]),
        (&["keylight", "linear color key", "color key", "extract"], "fx.key.chroma", "AE Chroma Key", [70, 215, 115]),
        (&["adbe echo", "echo"], "fx.time.echo", "AE Echo Trail", [140, 175, 255]),
        (&["adbe mosaic", "mosaic"], "fx.stylize.pixelate", "AE Mosaic / Pixelate", [190, 150, 235]),
        (&["adbe posterize", "posterize"], "fx.stylize.posterize", "AE Posterize", [225, 140, 180]),
        (&["vhs", "bad tv"], "fx.stylize.vhs", "AE VHS Retro", [235, 115, 165]),
        (&["find edges"], "fx.stylize.find_edges", "AE Find Edges", [180, 235, 255]),
    ];

    let mut out = Vec::new();
    for &(needles, fx_id, label, swatch) in RULES {
        if needles.iter().any(|n| haystack_lower.contains(n)) {
            if !out.iter().any(|(id, _, _): &(&str, &str, [u8; 3])| *id == fx_id) {
                out.push((fx_id, label, swatch));
            }
        }
    }
    out
}

/// Imports an Adobe After Effects `.ffx` preset file (binary RIFX/RIFF or UTF-8 text)
/// into reusable PrismCut `EffectPreset` entries.
pub fn import_ae_ffx_bytes(bytes: &[u8], file_stem: &str) -> Result<FfxImportResult, String> {
    if bytes.is_empty() {
        return Err("Empty .ffx file".into());
    }

    let is_rifx = bytes.len() >= 4 && (&bytes[0..4] == b"RIFX" || &bytes[0..4] == b"RIFF");

    // Extract printable ASCII runs from the binary stream for clean match-name scanning
    let mut ascii = String::with_capacity(bytes.len().min(65536));
    for &b in bytes {
        if (0x20..=0x7E).contains(&b) {
            ascii.push(b as char);
        } else {
            ascii.push(' ');
        }
    }
    let lower = ascii.to_lowercase();
    let matched = map_ae_match_name(&lower);
    let clean_stem = if file_stem.trim().is_empty() {
        "AE Preset"
    } else {
        file_stem.trim()
    };

    let mut presets = Vec::new();
    let mut matched_effect_ids = Vec::new();
    let mut warnings = Vec::new();

    if !is_rifx && matched.is_empty() {
        warnings.push("File does not start with standard RIFX/RIFF .ffx header; applied fallback cinematic preset.".into());
    }

    if matched.is_empty() {
        warnings.push(format!(
            "No standard ADBE/Sapphire match-names recognized in '{clean_stem}.ffx'; created editable Deep Glow starter preset."
        ));
        let pid = format!("ffx_{}", sanitize_id(clean_stem));
        presets.push(EffectPreset {
            id: pid,
            name: format!("[FFX] {clean_stem}"),
            effect_id: "fx.glow.deep".into(),
            description: format!("Imported from After Effects preset '{clean_stem}.ffx'"),
            tags: vec!["ffx".into(), "after effects".into(), "imported".into()],
            preview_swatch: [90, 210, 255],
            overrides: BTreeMap::new(),
        });
        matched_effect_ids.push("fx.glow.deep".into());
    } else {
        for (idx, (fx_id, label, swatch)) in matched.into_iter().enumerate() {
            let pid = format!("ffx_{}_{}", sanitize_id(clean_stem), idx);
            let rtag = route_tag_for_fx(fx_id);
            presets.push(EffectPreset {
                id: pid,
                name: format!("[FFX] {clean_stem} — {label}"),
                effect_id: fx_id.into(),
                description: format!("Imported from After Effects '{clean_stem}.ffx' ({fx_id})"),
                tags: vec!["ffx".into(), "after effects".into(), "imported".into(), rtag.into()],
                preview_swatch: swatch,
                overrides: BTreeMap::new(),
            });
            matched_effect_ids.push(fx_id.into());
        }
    }

    if lower.contains("adbe text") || lower.contains("typewriter") || lower.contains("text animator") {
        let pid = format!("ffx_txt_{}", sanitize_id(clean_stem));
        presets.push(EffectPreset {
            id: pid,
            name: format!("[FFX Text] {clean_stem}"),
            effect_id: "fx.glow.deep".into(),
            description: format!("After Effects Text Animator preset from '{clean_stem}.ffx'"),
            tags: vec!["ffx".into(), "text".into(), "imported".into(), "route:text".into()],
            preview_swatch: [56, 189, 248],
            overrides: BTreeMap::new(),
        });
    }

    Ok(FfxImportResult {
        preset_name: clean_stem.to_string(),
        presets,
        matched_effect_ids,
        warnings,
    })
}


/// Classifies any imported `EffectPreset` into its destination section:
/// `"Text"`, `"Color"`, `"Motion"`, or `"Effects"`.
pub fn classify_preset_route(pr: &EffectPreset) -> &'static str {
    for tag in &pr.tags {
        match tag.as_str() {
            "route:text" => return "Text",
            "route:color" => return "Color",
            "route:motion" => return "Motion",
            "route:effects" => return "Effects",
            _ => {}
        }
    }
    if pr.effect_id.starts_with("fx.color.") {
        "Color"
    } else if pr.effect_id.starts_with("fx.distort.camera_shake")
        || pr.effect_id.starts_with("fx.distort.transform_2d")
        || pr.effect_id.starts_with("fx.time.")
    {
        "Motion"
    } else {
        "Effects"
    }
}

fn route_tag_for_fx(fx_id: &str) -> &'static str {
    if fx_id.starts_with("fx.color.") {
        "route:color"
    } else if fx_id.starts_with("fx.distort.camera_shake")
        || fx_id.starts_with("fx.distort.transform_2d")
        || fx_id.starts_with("fx.time.")
    {
        "route:motion"
    } else {
        "route:effects"
    }
}

fn sanitize_id(s: &str) -> String {
    let mut out = String::new();
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
        } else if ch == ' ' || ch == '-' || ch == '_' {
            out.push('_');
        }
    }
    if out.is_empty() {
        "preset".into()
    } else {
        out
    }
}

fn xml_attr<'a>(tag: &'a str, key: &str) -> Option<&'a str> {
    let pat = format!("{key}=\"");
    let start = tag.find(&pat)? + pat.len();
    let rest = &tag[start..];
    let end = rest.find('"')?;
    Some(&rest[..end])
}

fn map_am_effect_id(am_id: &str) -> Option<(&'static str, &'static str, [u8; 3])> {
    let low = am_id.to_lowercase();
    let rules: &[(&[&str], &str, &str, [u8; 3])] = &[
        (&["gaussianblur", "blur"], "fx.blur.gaussian", "AM Gaussian Blur", [120, 180, 240]),
        (&["motionblur", "dirblur", "linearblur"], "fx.blur.directional", "AM Motion Blur", [110, 165, 235]),
        (&["radialblur"], "fx.blur.radial", "AM Radial Blur", [130, 170, 245]),
        (&["zoomblur"], "fx.blur.zoom", "AM Zoom Blur", [135, 190, 255]),
        (&["glow", "outerglow"], "fx.glow.deep", "AM Glow", [90, 210, 255]),
        (&["bloom"], "fx.glow.bloom", "AM Bloom", [255, 220, 140]),
        (&["exposure", "gamma"], "fx.color.exposure", "AM Exposure / Gamma", [250, 215, 120]),
        (&["brightness", "contrast"], "fx.color.brightness_contrast", "AM Brightness/Contrast", [240, 210, 130]),
        (&["hueshift", "saturation", "vibrance", "colorize"], "fx.color.hue_saturation", "AM Hue/Saturation", [235, 130, 220]),
        (&["vignette"], "fx.color.vignette", "AM Vignette", [110, 90, 140]),
        (&["oscillate", "swing", "shake", "randomjitter"], "fx.distort.camera_shake", "AM Oscillate / Shake", [245, 140, 90]),
        (&["tiles", "mirror"], "fx.distort.mirror", "AM Tiles / Mirror", [130, 210, 175]),
        (&["wavewarp", "wave"], "fx.distort.wave", "AM Wave Warp", [100, 215, 210]),
        (&["turbulent", "displace"], "fx.distort.turbulent", "AM Turbulent Displace", [120, 225, 190]),
        (&["pinchbulge", "bulge"], "fx.distort.bulge", "AM Pinch / Bulge", [145, 160, 240]),
        (&["swirl", "twirl"], "fx.distort.twirl", "AM Swirl / Twirl", [155, 140, 245]),
        (&["rgbsplit", "chromatic", "channelremap"], "fx.distort.rgb_split", "AM RGB Split", [255, 95, 165]),
        (&["glitch"], "fx.distort.glitch", "AM Glitch", [255, 70, 140]),
        (&["sharpen"], "fx.sharpen.basic", "AM Sharpen", [200, 220, 240]),
        (&["chromakey", "luma"], "fx.key.chroma", "AM Chroma Key", [70, 215, 115]),
        (&["echo", "trail"], "fx.time.echo", "AM Echo Trail", [140, 175, 255]),
        (&["dropshadow", "shadow"], "fx.style.drop_shadow", "AM Drop Shadow", [80, 90, 110]),
        (&["stroke", "border"], "fx.style.stroke", "AM Border / Stroke", [240, 240, 255]),
        (&["grain", "noise"], "fx.noise.film_grain", "AM Grain / Noise", [165, 160, 150]),
        (&["vhs", "scanline"], "fx.stylize.vhs", "AM VHS / Scanlines", [235, 115, 165]),
        (&["posterize"], "fx.stylize.posterize", "AM Posterize", [225, 140, 180]),
        (&["pixelate", "mosaic"], "fx.stylize.pixelate", "AM Pixelate / Mosaic", [190, 150, 235]),
        (&["transform", "pinch"], "fx.distort.transform_2d", "AM Transform", [140, 195, 250]),
    ];
    for &(needles, fx_id, label, swatch) in rules {
        if needles.iter().any(|n| low.contains(n)) {
            return Some((fx_id, label, swatch));
        }
    }
    None
}

fn parse_am_vec2(val: &str, fallback: [f64; 2]) -> [f64; 2] {
    let parts: Vec<f64> = val
        .split(',')
        .filter_map(|p| p.trim().parse::<f64>().ok())
        .collect();
    if parts.len() >= 2 {
        [parts[0], parts[1]]
    } else if parts.len() == 1 {
        [parts[0], parts[0]]
    } else {
        fallback
    }
}

/// Imports an Alight Motion `.xml` project or preset file into a native editable
/// PrismCut `Composition` plus reusable `EffectPreset` entries.
pub fn import_alight_motion_xml(
    xml_text: &str,
    comp_id: String,
    fallback_name: &str,
) -> Result<AlightMotionImportResult, String> {
    if !xml_text.contains('<') {
        return Err("Invalid XML file: missing XML tags".into());
    }

    let mut title = if fallback_name.trim().is_empty() {
        "Alight Motion Comp".to_string()
    } else {
        fallback_name.trim().to_string()
    };
    let mut width: u32 = 1080;
    let mut height: u32 = 1920;
    let mut fps_f: f64 = 30.0;
    let mut total_ms: f64 = 10000.0;

    let mut layers: Vec<Layer> = Vec::new();
    let mut presets: Vec<EffectPreset> = Vec::new();
    let mut seen_fx: Vec<String> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();

    // Tokenize tags cleanly
    let mut cur_layer: Option<Layer> = None;
    let mut active_prop: Option<&'static str> = None;
    let mut layer_counter: usize = 0;

    let mut pos = 0usize;
    while let Some(lt) = xml_text[pos..].find('<') {
        let tag_start = pos + lt;
        let Some(gt) = xml_text[tag_start..].find('>') else {
            break;
        };
        let tag = &xml_text[tag_start + 1..tag_start + gt];
        pos = tag_start + gt + 1;

        let trimmed = tag.trim();
        if trimmed.is_empty() || trimmed.starts_with('?') || trimmed.starts_with('!') {
            continue;
        }

        // Closing tags
        if trimmed.starts_with('/') {
            let close_name = trimmed[1..].split_whitespace().next().unwrap_or("").to_lowercase();
            match close_name.as_str() {
                "location" | "scale" | "rotation" | "opacity" => active_prop = None,
                "shape" | "text" | "nullobj" | "media" | "image" | "video" => {
                    if let Some(lyr) = cur_layer.take() {
                        layers.push(lyr);
                    }
                    active_prop = None;
                }
                _ => {}
            }
            continue;
        }

        let self_closing = trimmed.ends_with('/');
        let tag_name = trimmed
            .trim_end_matches('/')
            .split_whitespace()
            .next()
            .unwrap_or("")
            .to_lowercase();

        match tag_name.as_str() {
            "scene" => {
                if let Some(t) = xml_attr(trimmed, "title") {
                    if !t.is_empty() {
                        title = t.to_string();
                    }
                }
                if let Some(w) = xml_attr(trimmed, "width").and_then(|v| v.parse::<u32>().ok()) {
                    width = w.clamp(16, 7680);
                }
                if let Some(h) = xml_attr(trimmed, "height").and_then(|v| v.parse::<u32>().ok()) {
                    height = h.clamp(16, 4320);
                }
                if let Some(f) = xml_attr(trimmed, "fps").and_then(|v| v.parse::<f64>().ok()) {
                    fps_f = f.clamp(1.0, 240.0);
                }
                if let Some(tm) = xml_attr(trimmed, "totalTime").and_then(|v| v.parse::<f64>().ok()) {
                    total_ms = tm.max(500.0);
                }
            }
            "shape" | "text" | "nullobj" | "media" | "image" | "video" => {
                if let Some(prev) = cur_layer.take() {
                    layers.push(prev);
                }
                layer_counter += 1;
                let lname = xml_attr(trimmed, "label")
                    .or_else(|| xml_attr(trimmed, "name"))
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| format!("AM {} {}", tag_name, layer_counter));
                let start_ms = xml_attr(trimmed, "startTime")
                    .and_then(|v| v.parse::<f64>().ok())
                    .unwrap_or(0.0);
                let end_ms = xml_attr(trimmed, "endTime")
                    .and_then(|v| v.parse::<f64>().ok())
                    .unwrap_or(total_ms)
                    .max(start_ms + 100.0);

                let kind = match tag_name.as_str() {
                    "text" => {
                        let mut spec = TextLayerSpec::default();
                        spec.text = lname.clone();
                        LayerKind::Text(spec)
                    }
                    "nullobj" => LayerKind::Null,
                    "shape" => {
                        let mut spec = ShapeLayerSpec::default();
                        spec.kind = ShapeKind::Rectangle;
                        LayerKind::Shape(spec)
                    }
                    _ => LayerKind::Solid {
                        color: [0.18, 0.24, 0.36, 1.0],
                    },
                };

                let lyr = Layer {
                    id: format!("am_lyr_{layer_counter}"),
                    name: lname,
                    enabled: true,
                    solo: false,
                    locked: false,
                    is_3d: tag_name == "nullobj",
                    parent_id: None,
                    blend_mode: BlendMode::Normal,
                    track_matte: TrackMatteMode::None,
                    in_tick: Tick::from_seconds(start_ms / 1000.0),
                    out_tick: Tick::from_seconds(end_ms / 1000.0),
                    start_offset: Tick::ZERO,
                    motion_blur: false,
                    kind,
                    transform: AnimatedTransform::centered_at(width as f32 * 0.5, height as f32 * 0.5),
                    masks: Vec::new(),
                    effects: Vec::new(),
                    grade: Default::default(),
                    trackers: Vec::new(),
                    styles: LayerStyles::default(),
                    puppet_pins: Vec::new(),
                };
                if self_closing {
                    layers.push(lyr);
                } else {
                    cur_layer = Some(lyr);
                }
            }
            "content" => {
                // Capture text content between <content>...</content>
                if let Some(end_c) = xml_text[pos..].find("</content>") {
                    let body = xml_text[pos..pos + end_c].trim();
                    if let Some(lyr) = cur_layer.as_mut() {
                        if let LayerKind::Text(spec) = &mut lyr.kind {
                            if !body.is_empty() {
                                spec.text = body.to_string();
                            }
                        }
                    }
                }
            }
            "location" => {
                if let (Some(lyr), Some(v)) = (cur_layer.as_mut(), xml_attr(trimmed, "value")) {
                    let p = parse_am_vec2(v, [width as f64 * 0.5, height as f64 * 0.5]);
                    lyr.transform.position = PropertyTrack::constant(Vec3::new(p[0], p[1], 0.0));
                }
                if !self_closing {
                    active_prop = Some("location");
                }
            }
            "scale" => {
                if let (Some(lyr), Some(v)) = (cur_layer.as_mut(), xml_attr(trimmed, "value")) {
                    let sc = parse_am_vec2(v, [1.0, 1.0]);
                    lyr.transform.scale = PropertyTrack::constant(Vec3::new(sc[0] * 100.0, sc[1] * 100.0, 100.0));
                }
                if !self_closing {
                    active_prop = Some("scale");
                }
            }
            "rotation" => {
                if let (Some(lyr), Some(v)) = (cur_layer.as_mut(), xml_attr(trimmed, "value")) {
                    if let Ok(deg) = v.trim().parse::<f64>() {
                        lyr.transform.rotation_deg = PropertyTrack::constant(Vec3::new(0.0, 0.0, deg));
                    }
                }
                if !self_closing {
                    active_prop = Some("rotation");
                }
            }
            "opacity" => {
                if let (Some(lyr), Some(v)) = (cur_layer.as_mut(), xml_attr(trimmed, "value")) {
                    if let Ok(op) = v.trim().parse::<f64>() {
                        let pct = if op <= 1.0 { op * 100.0 } else { op };
                        lyr.transform.opacity = PropertyTrack::constant(pct.clamp(0.0, 100.0));
                    }
                }
                if !self_closing {
                    active_prop = Some("opacity");
                }
            }
            "kf" => {
                if let (Some(lyr), Some(prop)) = (cur_layer.as_mut(), active_prop) {
                    let t_norm = xml_attr(trimmed, "t").and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0);
                    let dur_s = (lyr.out_tick.to_seconds() - lyr.in_tick.to_seconds()).max(0.1);
                    let kf_tick = Tick::from_seconds(lyr.in_tick.to_seconds() + t_norm.clamp(0.0, 1.0) * dur_s);
                    if let Some(v) = xml_attr(trimmed, "v") {
                        match prop {
                            "location" => {
                                let p = parse_am_vec2(v, [width as f64 * 0.5, height as f64 * 0.5]);
                                lyr.transform.position.keyframes.push(Keyframe::new(
                                    kf_tick,
                                    Vec3::new(p[0], p[1], 0.0),
                                    InterpType::EasyEase,
                                ));
                            }
                            "scale" => {
                                let sc = parse_am_vec2(v, [1.0, 1.0]);
                                lyr.transform.scale.keyframes.push(Keyframe::new(
                                    kf_tick,
                                    Vec3::new(sc[0] * 100.0, sc[1] * 100.0, 100.0),
                                    InterpType::EasyEase,
                                ));
                            }
                            "rotation" => {
                                if let Ok(deg) = v.trim().parse::<f64>() {
                                    lyr.transform.rotation_deg.keyframes.push(Keyframe::new(
                                        kf_tick,
                                        Vec3::new(0.0, 0.0, deg),
                                        InterpType::EasyEase,
                                    ));
                                }
                            }
                            "opacity" => {
                                if let Ok(op) = v.trim().parse::<f64>() {
                                    let pct = if op <= 1.0 { op * 100.0 } else { op };
                                    lyr.transform.opacity.keyframes.push(Keyframe::new(
                                        kf_tick,
                                        pct.clamp(0.0, 100.0),
                                        InterpType::EasyEase,
                                    ));
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            "effect" => {
                if let Some(am_id) = xml_attr(trimmed, "id") {
                    if let Some((fx_id, label, swatch)) = map_am_effect_id(am_id) {
                        if let Some(lyr) = cur_layer.as_mut() {
                            lyr.effects.push(EffectInstance {
                                id: format!("am_fx_{}_{}", layer_counter, lyr.effects.len()),
                                effect_id: fx_id.into(),
                                display_name: label.into(),
                                enabled: true,
                                preset_id: None,
                                params: BTreeMap::<String, ParamValue>::new(),
                                animated_scalars: BTreeMap::new(),
                                animated_vec2: BTreeMap::new(),
                                expressions: BTreeMap::new(),
                            });
                        }
                        if !seen_fx.iter().any(|x| x == fx_id) {
                            seen_fx.push(fx_id.to_string());
                            let rtag = route_tag_for_fx(fx_id);
                            presets.push(EffectPreset {
                                id: format!("am_{}_{}", sanitize_id(&title), presets.len()),
                                name: format!("[AM XML] {title} — {label}"),
                                effect_id: fx_id.into(),
                                description: format!("Imported from Alight Motion XML '{title}' ({am_id})"),
                                tags: vec!["xml".into(), "alight motion".into(), "imported".into(), rtag.into()],
                                preview_swatch: swatch,
                                overrides: BTreeMap::new(),
                            });
                        }
                    } else {
                        warnings.push(format!("Unmapped Alight Motion effect '{am_id}' skipped."));
                    }
                }
            }
            _ => {}
        }
    }
    if let Some(lyr) = cur_layer.take() {
        layers.push(lyr);
    }

    for (ti, lyr) in layers.iter().enumerate() {
        if let LayerKind::Text(spec) = &lyr.kind {
            presets.push(EffectPreset {
                id: format!("am_txt_{}_{}", sanitize_id(&title), ti),
                name: format!("[AM Text] {}", spec.text),
                effect_id: "fx.glow.deep".into(),
                description: format!("Text preset '{}' from Alight Motion XML '{}'", spec.text, title),
                tags: vec!["xml".into(), "text".into(), "imported".into(), "route:text".into()],
                preview_swatch: [56, 189, 248],
                overrides: BTreeMap::new(),
            });
        }
    }

    let dur = Tick::from_seconds(total_ms / 1000.0);
    let comp = Composition {
        id: comp_id,
        name: title,
        width,
        height,
        fps: FrameRate::new((fps_f.round() as u32).max(1), 1, false).unwrap_or(FrameRate::FPS_30),
        duration: dur,
        background: [0.0, 0.0, 0.0, 1.0],
        color_space: ColorSpace::Rec709,
        motion_blur_shutter_deg: 180.0,
        motion_blur_samples: 8,
        layers,
        work_area: TimeRange::new(Tick::ZERO, dur),
        camera_solve: None,
        work_in: None,
        work_out: None,
        essential_controls: Vec::new(),
    };

    Ok(AlightMotionImportResult {
        comp,
        presets,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ffx_import_maps_adbe_match_names_to_prism_effects() {
        let fake_ffx = b"RIFX\x00\x00\x01\x00Egg!\x00ADBE Glo2\x00ADBE Gaussian Blur 2\x00S_Shake\x00ADBE Exposure2\x00";
        let res = import_ae_ffx_bytes(fake_ffx, "Anime_Impact_Shake").expect("ffx import");
        assert_eq!(res.preset_name, "Anime_Impact_Shake");
        assert!(res.matched_effect_ids.contains(&"fx.glow.deep".to_string()));
        assert!(res.matched_effect_ids.contains(&"fx.blur.gaussian".to_string()));
        assert!(res.matched_effect_ids.contains(&"fx.distort.camera_shake".to_string()));
        assert!(res.matched_effect_ids.contains(&"fx.color.exposure".to_string()));
        assert_eq!(res.presets.len(), 4);
    }

    #[test]
    fn alight_motion_xml_import_parses_scene_layers_and_effects() {
        let xml = r#"<?xml version='1.0' encoding='UTF-8' ?>
        <scene title="AM Velocity Edit" width="1080" height="1920" fps="60" totalTime="5000">
            <text label="Hook Title" startTime="0" endTime="3000">
                <content>RivalogStudio</content>
                <transform>
                    <location value="540.0,960.0">
                        <kf t="0.0" v="540.0,1100.0" />
                        <kf t="1.0" v="540.0,960.0" />
                    </location>
                    <scale value="1.2,1.2" />
                    <opacity value="1.0" />
                </transform>
                <effect id="com.alightcreative.effects.glow2" />
                <effect id="com.alightcreative.effects.oscillate" />
                <effect id="com.alightcreative.effects.tiles" />
            </text>
            <nullobj label="Camera Null" startTime="0" endTime="5000" />
        </scene>"#;

        let res = import_alight_motion_xml(xml, "comp_am_1".into(), "Fallback").expect("am xml import");
        assert_eq!(res.comp.name, "AM Velocity Edit");
        assert_eq!(res.comp.width, 1080);
        assert_eq!(res.comp.height, 1920);
        assert_eq!(res.comp.layers.len(), 2);
        assert_eq!(res.comp.layers[0].effects.len(), 3);
        assert_eq!(res.comp.layers[0].transform.position.keyframes.len(), 2);
        assert!(matches!(res.comp.layers[1].kind, LayerKind::Null));
        assert_eq!(res.presets.len(), 4);
        assert_eq!(classify_preset_route(&res.presets[3]), "Text");
    }
}
