//! EffectCraft-inspired Lottie v5 JSON Export & Import for PrismCut Studio Compositions.
//! Converts compositions, layers (Solid, Shape, Text, Null), and animated transform keyframes
//! (Position, Scale, Rotation, Opacity) to/from standard Lottie v5.9.0 JSON with a warnings list.

use crate::model::{
    AnimatedTransform, Composition, Layer, LayerKind, LayerStyles, ShapeKind, ShapeLayerSpec,
    TextLayerSpec, TrackMatteMode,
};
use prism_color::{BlendMode, ColorSpace};
use prism_math::keyframe::{InterpType, Keyframe, PropertyTrack};
use prism_math::Vec3;
use prism_time::{FrameRate, Tick, TimeRange};
use serde_json::{json, Value};

fn hex_from_rgb(rgb: [f32; 3]) -> String {
    let r = (rgb[0].clamp(0.0, 1.0) * 255.0).round() as u8;
    let g = (rgb[1].clamp(0.0, 1.0) * 255.0).round() as u8;
    let b = (rgb[2].clamp(0.0, 1.0) * 255.0).round() as u8;
    format!("#{r:02x}{g:02x}{b:02x}")
}

fn rgb_from_hex(s: &str) -> [f32; 4] {
    let h = s.trim().trim_start_matches('#');
    if h.len() == 6 {
        let r = u8::from_str_radix(&h[0..2], 16).unwrap_or(128) as f32 / 255.0;
        let g = u8::from_str_radix(&h[2..4], 16).unwrap_or(128) as f32 / 255.0;
        let b = u8::from_str_radix(&h[4..6], 16).unwrap_or(128) as f32 / 255.0;
        return [r, g, b, 1.0];
    }
    [0.2, 0.4, 0.8, 1.0]
}

fn export_vec3_prop(track: &PropertyTrack<Vec3>, fps: f64) -> Value {
    if track.keyframes.is_empty() {
        let v = track.default_value;
        json!({ "a": 0, "k": [v.x, v.y, v.z] })
    } else {
        let kfs: Vec<Value> = track
            .keyframes
            .iter()
            .map(|kf| {
                json!({
                    "t": (kf.time.to_seconds() * fps).round(),
                    "s": [kf.value.x, kf.value.y, kf.value.z],
                    "i": { "x": [0.42], "y": [1.0] },
                    "o": { "x": [0.58], "y": [0.0] }
                })
            })
            .collect();
        json!({ "a": 1, "k": kfs })
    }
}

fn export_scalar_prop(track: &PropertyTrack<f64>, fps: f64) -> Value {
    if track.keyframes.is_empty() {
        json!({ "a": 0, "k": track.default_value })
    } else {
        let kfs: Vec<Value> = track
            .keyframes
            .iter()
            .map(|kf| {
                json!({
                    "t": (kf.time.to_seconds() * fps).round(),
                    "s": [kf.value],
                    "i": { "x": [0.42], "y": [1.0] },
                    "o": { "x": [0.58], "y": [0.0] }
                })
            })
            .collect();
        json!({ "a": 1, "k": kfs })
    }
}

/// Exports a PrismCut `Composition` to standard Lottie v5.9.0 JSON + compatibility warnings.
pub fn export_comp_to_lottie_json(comp: &Composition) -> (String, Vec<String>) {
    let fps = comp.fps.as_f64().max(1.0);
    let op = (comp.duration.to_seconds() * fps).round().max(1.0);
    let mut warnings = Vec::new();
    let mut lottie_layers = Vec::new();

    for (idx, lyr) in comp.layers.iter().enumerate() {
        if !lyr.enabled {
            continue;
        }
        if lyr.is_3d {
            warnings.push(format!("Layer '{}': 3D lighting/PBR flattened to 2D Lottie transform", lyr.name));
        }
        if !lyr.effects.is_empty() {
            warnings.push(format!("Layer '{}': {} raster effect(s) omitted in vector Lottie", lyr.name, lyr.effects.len()));
        }

        let ip_f = (lyr.in_tick.to_seconds() * fps).round();
        let op_f = (lyr.out_tick.to_seconds() * fps).round().max(ip_f + 1.0);
        let rot_z = PropertyTrack {
            default_value: lyr.transform.rotation_deg.default_value.z,
            keyframes: lyr
                .transform
                .rotation_deg
                .keyframes
                .iter()
                .map(|k| Keyframe::new(k.time, k.value.z, k.interp_out))
                .collect(),
            expression: None,
        };

        let ks = json!({
            "o": export_scalar_prop(&lyr.transform.opacity, fps),
            "r": export_scalar_prop(&rot_z, fps),
            "p": export_vec3_prop(&lyr.transform.position, fps),
            "a": export_vec3_prop(&lyr.transform.anchor_point, fps),
            "s": export_vec3_prop(&lyr.transform.scale, fps),
        });

        let mut obj = match &lyr.kind {
            LayerKind::Solid { color } => json!({
                "ddd": 0,
                "ind": idx + 1,
                "ty": 1,
                "nm": lyr.name,
                "sr": 1,
                "ks": ks,
                "sc": hex_from_rgb([color[0], color[1], color[2]]),
                "sw": comp.width,
                "sh": comp.height,
                "ip": ip_f,
                "op": op_f,
                "st": 0,
            }),
            LayerKind::Null => json!({
                "ddd": 0,
                "ind": idx + 1,
                "ty": 3,
                "nm": lyr.name,
                "sr": 1,
                "ks": ks,
                "ip": ip_f,
                "op": op_f,
                "st": 0,
            }),
            LayerKind::Shape(spec) => {
                let shape_item = match spec.kind {
                    ShapeKind::Ellipse => json!({
                        "ty": "el",
                        "nm": "Ellipse",
                        "p": { "a": 0, "k": [0, 0] },
                        "s": { "a": 0, "k": [spec.size[0], spec.size[1]] }
                    }),
                    _ => json!({
                        "ty": "rc",
                        "nm": "Rect",
                        "p": { "a": 0, "k": [0, 0] },
                        "s": { "a": 0, "k": [spec.size[0], spec.size[1]] },
                        "r": { "a": 0, "k": spec.corner_radius }
                    }),
                };
                json!({
                    "ddd": 0,
                    "ind": idx + 1,
                    "ty": 4,
                    "nm": lyr.name,
                    "sr": 1,
                    "ks": ks,
                    "shapes": [{
                        "ty": "gr",
                        "nm": "Group 1",
                        "it": [
                            shape_item,
                            {
                                "ty": "fl",
                                "nm": "Fill",
                                "c": { "a": 0, "k": [spec.fill_color[0], spec.fill_color[1], spec.fill_color[2], spec.fill_color[3]] },
                                "o": { "a": 0, "k": 100 }
                            },
                            {
                                "ty": "tr",
                                "p": { "a": 0, "k": [0, 0] },
                                "a": { "a": 0, "k": [0, 0] },
                                "s": { "a": 0, "k": [100, 100] },
                                "r": { "a": 0, "k": 0 },
                                "o": { "a": 0, "k": 100 }
                            }
                        ]
                    }],
                    "ip": ip_f,
                    "op": op_f,
                    "st": 0,
                })
            }
            LayerKind::Text(spec) => json!({
                "ddd": 0,
                "ind": idx + 1,
                "ty": 5,
                "nm": lyr.name,
                "sr": 1,
                "ks": ks,
                "t": {
                    "d": {
                        "k": [{
                            "s": {
                                "s": spec.font_size_px,
                                "f": spec.font_family,
                                "t": spec.text,
                                "j": 2,
                                "fc": [spec.color[0], spec.color[1], spec.color[2]]
                            },
                            "t": 0
                        }]
                    }
                },
                "ip": ip_f,
                "op": op_f,
                "st": 0,
            }),
            _ => {
                warnings.push(format!("Layer '{}': exported as placeholder Null in Lottie JSON", lyr.name));
                json!({
                    "ddd": 0,
                    "ind": idx + 1,
                    "ty": 3,
                    "nm": lyr.name,
                    "sr": 1,
                    "ks": ks,
                    "ip": ip_f,
                    "op": op_f,
                    "st": 0,
                })
            }
        };

        if let Some(map) = obj.as_object_mut() {
            map.insert("bm".into(), json!(0));
        }
        lottie_layers.push(obj);
    }

    let doc = json!({
        "v": "5.9.0",
        "meta": { "g": "PrismCut Studio by RivalogStudio" },
        "fr": fps,
        "ip": 0,
        "op": op,
        "w": comp.width,
        "h": comp.height,
        "nm": comp.name,
        "ddd": 0,
        "assets": [],
        "layers": lottie_layers,
    });

    let serialized = serde_json::to_string_pretty(&doc).unwrap_or_else(|_| "{}".into());
    (serialized, warnings)
}

fn parse_vec3_prop(val: Option<&Value>, fallback: Vec3, fps: f64) -> PropertyTrack<Vec3> {
    let Some(v) = val else {
        return PropertyTrack::constant(fallback);
    };
    let animated = v.get("a").and_then(|a| a.as_i64()).unwrap_or(0) == 1;
    let Some(k) = v.get("k") else {
        return PropertyTrack::constant(fallback);
    };
    if !animated {
        if let Some(arr) = k.as_array() {
            let x = arr.first().and_then(|n| n.as_f64()).unwrap_or(fallback.x);
            let y = arr.get(1).and_then(|n| n.as_f64()).unwrap_or(fallback.y);
            let z = arr.get(2).and_then(|n| n.as_f64()).unwrap_or(fallback.z);
            return PropertyTrack::constant(Vec3::new(x, y, z));
        }
    } else if let Some(arr) = k.as_array() {
        let mut kfs = Vec::new();
        for item in arr {
            let t_f = item.get("t").and_then(|n| n.as_f64()).unwrap_or(0.0);
            if let Some(s) = item.get("s").and_then(|s| s.as_array()) {
                let x = s.first().and_then(|n| n.as_f64()).unwrap_or(fallback.x);
                let y = s.get(1).and_then(|n| n.as_f64()).unwrap_or(fallback.y);
                let z = s.get(2).and_then(|n| n.as_f64()).unwrap_or(fallback.z);
                kfs.push(Keyframe::new(Tick::from_seconds(t_f / fps), Vec3::new(x, y, z), InterpType::EasyEase));
            }
        }
        if !kfs.is_empty() {
            return PropertyTrack {
                default_value: kfs[0].value,
                keyframes: kfs,
                expression: None,
            };
        }
    }
    PropertyTrack::constant(fallback)
}

fn parse_scalar_prop(val: Option<&Value>, fallback: f64, fps: f64) -> PropertyTrack<f64> {
    let Some(v) = val else {
        return PropertyTrack::constant(fallback);
    };
    let animated = v.get("a").and_then(|a| a.as_i64()).unwrap_or(0) == 1;
    let Some(k) = v.get("k") else {
        return PropertyTrack::constant(fallback);
    };
    if !animated {
        if let Some(n) = k.as_f64() {
            return PropertyTrack::constant(n);
        }
    } else if let Some(arr) = k.as_array() {
        let mut kfs = Vec::new();
        for item in arr {
            let t_f = item.get("t").and_then(|n| n.as_f64()).unwrap_or(0.0);
            let s_val = item
                .get("s")
                .and_then(|s| s.as_array().and_then(|a| a.first()).and_then(|n| n.as_f64()))
                .or_else(|| item.get("s").and_then(|n| n.as_f64()));
            if let Some(n) = s_val {
                kfs.push(Keyframe::new(Tick::from_seconds(t_f / fps), n, InterpType::EasyEase));
            }
        }
        if !kfs.is_empty() {
            return PropertyTrack {
                default_value: kfs[0].value,
                keyframes: kfs,
                expression: None,
            };
        }
    }
    PropertyTrack::constant(fallback)
}

/// Imports a Lottie v5 JSON animation into a native editable PrismCut `Composition`.
pub fn import_lottie_json_to_comp(json_text: &str, comp_id: String) -> Result<Composition, String> {
    let root: Value = serde_json::from_str(json_text).map_err(|e| format!("Invalid Lottie JSON: {e}"))?;
    let w = root.get("w").and_then(|v| v.as_u64()).unwrap_or(1920).clamp(16, 7680) as u32;
    let h = root.get("h").and_then(|v| v.as_u64()).unwrap_or(1080).clamp(16, 4320) as u32;
    let fr = root.get("fr").and_then(|v| v.as_f64()).unwrap_or(30.0).clamp(1.0, 240.0);
    let ip = root.get("ip").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let op = root.get("op").and_then(|v| v.as_f64()).unwrap_or(fr * 5.0).max(ip + 1.0);
    let name = root
        .get("nm")
        .and_then(|v| v.as_str())
        .unwrap_or("Imported Lottie Comp")
        .to_string();

    let mut layers = Vec::new();
    if let Some(arr) = root.get("layers").and_then(|v| v.as_array()) {
        for (i, lv) in arr.iter().enumerate() {
            let ty = lv.get("ty").and_then(|v| v.as_i64()).unwrap_or(3);
            let lname = lv
                .get("nm")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("Lottie Layer {}", i + 1));
            let lip = lv.get("ip").and_then(|v| v.as_f64()).unwrap_or(ip);
            let lop = lv.get("op").and_then(|v| v.as_f64()).unwrap_or(op).max(lip + 1.0);
            let ks = lv.get("ks");

            let pos = parse_vec3_prop(ks.and_then(|k| k.get("p")), Vec3::new(w as f64 * 0.5, h as f64 * 0.5, 0.0), fr);
            let anc = parse_vec3_prop(ks.and_then(|k| k.get("a")), Vec3::ZERO, fr);
            let scl = parse_vec3_prop(ks.and_then(|k| k.get("s")), Vec3::new(100.0, 100.0, 100.0), fr);
            let opa = parse_scalar_prop(ks.and_then(|k| k.get("o")), 100.0, fr);
            let rot_s = parse_scalar_prop(ks.and_then(|k| k.get("r")), 0.0, fr);
            let rot = PropertyTrack {
                default_value: Vec3::new(0.0, 0.0, rot_s.default_value),
                keyframes: rot_s
                    .keyframes
                    .into_iter()
                    .map(|kf| Keyframe::new(kf.time, Vec3::new(0.0, 0.0, kf.value), kf.interp_out))
                    .collect(),
                expression: None,
            };

            let kind = match ty {
                1 => {
                    let hex = lv.get("sc").and_then(|v| v.as_str()).unwrap_or("#3366cc");
                    LayerKind::Solid { color: rgb_from_hex(hex) }
                }
                4 => LayerKind::Shape(ShapeLayerSpec::default()),
                5 => {
                    let mut spec = TextLayerSpec::default();
                    if let Some(d) = lv.pointer("/t/d/k/0/s") {
                        if let Some(txt) = d.get("t").and_then(|v| v.as_str()) {
                            spec.text = txt.to_string();
                        }
                        if let Some(sz) = d.get("s").and_then(|v| v.as_f64()) {
                            spec.font_size_px = sz as f32;
                        }
                        if let Some(fc) = d.get("fc").and_then(|v| v.as_array()) {
                            spec.color = [
                                fc.first().and_then(|v| v.as_f64()).unwrap_or(1.0) as f32,
                                fc.get(1).and_then(|v| v.as_f64()).unwrap_or(1.0) as f32,
                                fc.get(2).and_then(|v| v.as_f64()).unwrap_or(1.0) as f32,
                                1.0,
                            ];
                        }
                    }
                    LayerKind::Text(spec)
                }
                _ => LayerKind::Null,
            };

            layers.push(Layer {
                id: format!("lot_lyr_{i}"),
                name: lname,
                enabled: true,
                solo: false,
                locked: false,
                is_3d: false,
                parent_id: None,
                blend_mode: BlendMode::Normal,
                track_matte: TrackMatteMode::None,
                in_tick: Tick::from_seconds((lip - ip).max(0.0) / fr),
                out_tick: Tick::from_seconds((lop - ip).max(1.0) / fr),
                start_offset: Tick::ZERO,
                motion_blur: false,
                kind,
                transform: AnimatedTransform {
                    anchor_point: anc,
                    position: pos,
                    scale: scl,
                    rotation_deg: rot,
                    opacity: opa,
                    ..AnimatedTransform::default()
                },
                masks: Vec::new(),
                effects: Vec::new(),
                grade: Default::default(),
                trackers: Vec::new(),
                styles: LayerStyles::default(),
                puppet_pins: Vec::new(),
            });
        }
    }

    let dur = Tick::from_seconds((op - ip) / fr);
    Ok(Composition {
        id: comp_id,
        name,
        width: w,
        height: h,
        fps: FrameRate::new((fr.round() as u32).max(1), 1, false).unwrap_or(FrameRate::FPS_30),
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
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Project;

    #[test]
    fn lottie_export_and_import_roundtrip_preserves_comp_and_layers() {
        let proj = Project::new_starter("Lottie Test");
        let comp = proj.compositions.first().expect("starter comp");
        let (json_str, _warnings) = export_comp_to_lottie_json(comp);
        assert!(json_str.contains("\"v\": \"5.9.0\""));
        assert!(json_str.contains("RivalogStudio"));

        let imported = import_lottie_json_to_comp(&json_str, "comp_lot_1".into()).expect("import lottie");
        assert_eq!(imported.width, comp.width);
        assert_eq!(imported.height, comp.height);
        assert_eq!(imported.layers.len(), comp.layers.iter().filter(|l| l.enabled).count());
    }
}
