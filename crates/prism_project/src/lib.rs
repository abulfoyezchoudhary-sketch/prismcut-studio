//! PrismCut Studio unified project document model (`.prismproj`), timeline/comp/node schemas, and atomic persistence.

pub mod io;
pub mod lottie;
pub mod model;
pub mod preset_import;
pub mod v2;

pub use io::{
    autosave_path_for, check_autosave_newer, collect_project_package, load_project,
    save_project_atomic, write_autosave, ProjectIoError, ProjectPackageReport,
};
pub use lottie::{export_comp_to_lottie_json, import_lottie_json_to_comp};
pub use preset_import::{classify_preset_route, import_ae_ffx_bytes, import_alight_motion_xml, AlightMotionImportResult, FfxImportResult};
pub use model::*;
pub use v2::*;

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn project_roundtrip_and_node_toposort() {
        let mut proj = Project::new_starter("Demo Edit");
        let asset_id = proj.add_solid_asset("NeonPlate", [0.1, 0.2, 0.9, 1.0]);
        assert!(proj.find_asset(&asset_id).is_some());

        let seq_id = proj.active_sequence_id.clone().unwrap();
        let seq = proj.find_sequence(&seq_id).unwrap();
        assert!(!seq.tracks.is_empty());

        let graph_id = proj.active_graph_id.clone().unwrap();
        let graph = proj.find_graph(&graph_id).unwrap();
        let order = graph.topological_order().expect("DAG should sort");
        assert!(order.len() >= 2);
        assert_eq!(order.last().unwrap(), &graph.nodes.last().unwrap().id);

        let dir = std::env::temp_dir().join("prismcut_project_test");
        let _ = std::fs::create_dir_all(&dir);
        let path: PathBuf = dir.join("roundtrip_test.prismproj");
        save_project_atomic(&proj, &path).expect("atomic save");
        let loaded = load_project(&path).expect("load back");
        assert_eq!(loaded.name, "Demo Edit");
        assert_eq!(loaded.version, PROJECT_FORMAT_VERSION);
        assert_eq!(loaded.assets.len(), proj.assets.len());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn node_graph_rejects_cycles() {
        let mut g = NodeGraph {
            id: "g1".into(),
            name: "Cyclic".into(),
            width: 1920,
            height: 1080,
            nodes: vec![
                VfxNode {
                    id: "n1".into(),
                    name: "A".into(),
                    pos: [0.0, 0.0],
                    bypass: false,
                    kind: VfxNodeKind::Background {
                        color: [0.0, 0.0, 0.0, 1.0],
                    },
                },
                VfxNode {
                    id: "n2".into(),
                    name: "B".into(),
                    pos: [120.0, 0.0],
                    bypass: false,
                    kind: VfxNodeKind::MediaOut,
                },
            ],
            edges: vec![
                VfxEdge {
                    from_node: "n1".into(),
                    from_port: "out".into(),
                    to_node: "n2".into(),
                    to_port: "in".into(),
                },
                VfxEdge {
                    from_node: "n2".into(),
                    from_port: "out".into(),
                    to_node: "n1".into(),
                    to_port: "in".into(),
                },
            ],
        };
        assert!(g.topological_order().is_err());
        g.edges.pop();
        assert_eq!(g.topological_order().unwrap(), vec!["n1", "n2"]);
    }

    #[test]
    fn v1_migration_atomic_backups_and_package_collect_work() {
        let mut p1 = Project::new_starter("Legacy V1");
        p1.version = 1;
        p1.sequences[0].tracks[0].clips[0].grade.wheels.gamma = [1.0, 1.0, 1.0, 1.0];

        let dir = std::env::temp_dir().join("prismcut_v2_io_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let proj_path = dir.join("demo.prismproj");

        // Save twice to exercise rolling .bak.1 / .bak.2 rotation without deleting target first.
        save_project_atomic(&p1, &proj_path).unwrap();
        p1.name = "Legacy V1 Updated".into();
        save_project_atomic(&p1, &proj_path).unwrap();
        assert!(dir.join("demo.prismproj.bak.1").exists());
        p1.name = "Legacy V1 Third".into();
        save_project_atomic(&p1, &proj_path).unwrap();
        assert!(dir.join("demo.prismproj.bak.2").exists());

        // Autosave creation and detection.
        std::thread::sleep(std::time::Duration::from_millis(25));
        let auto = write_autosave(&p1, &proj_path).unwrap();
        assert!(auto.exists());
        assert_eq!(check_autosave_newer(&proj_path), Some(auto));

        // Load v1 -> migrates gamma [1.0; 4] to [0.0; 4] and promotes version = 2.
        let mut loaded = load_project(&proj_path).unwrap();
        assert_eq!(loaded.version, PROJECT_FORMAT_VERSION);
        assert_eq!(loaded.sequences[0].tracks[0].clips[0].grade.wheels.gamma, [0.0; 4]);

        // Attach a real file asset and test Collect Files packaging.
        let sample_media = dir.join("plate.raw");
        std::fs::write(&sample_media, b"FAKEFRAME").unwrap();
        loaded.assets.push(MediaAsset {
            id: "asset_plate".into(),
            name: "plate.raw".into(),
            path: sample_media,
            proxy_path: None,
            kind: MediaKind::Image,
            status: MediaStatus::Online,
            width: 64,
            height: 64,
            fps: prism_time::FrameRate::FPS_30,
            duration: prism_time::Tick::from_seconds(1.0),
            audio_channels: 0,
            audio_sample_rate: 0,
            has_audio: false,
            codec: "raw".into(),
            color_space: prism_color::ColorSpace::LinearSrgb,
            solid_color: None,
            tags: Vec::new(),
            metadata: std::collections::BTreeMap::new(),
            waveform_peaks: Vec::new(),
        });
        let pkg_dir = dir.join("collected");
        let rep = collect_project_package(&loaded, &pkg_dir).unwrap();
        assert_eq!(rep.copied_files.len(), 1);
        assert!(rep.project_file.exists());
        let pkg_loaded = load_project(&rep.project_file).unwrap();
        assert!(pkg_loaded.missing_assets().is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn v2_ae_capcut_resolve_schema_roundtrip_and_legacy_compat() {
        // 1. Legacy JSON missing all newly added v2 fields must deserialize cleanly with safe defaults.
        let base = Project::new_starter("Legacy Compat");
        let mut root: serde_json::Value = serde_json::to_value(&base).unwrap();

        // Strip new fields from Sequence & Composition
        if let Some(seq) = root["sequences"].get_mut(0).and_then(|v| v.as_object_mut()) {
            seq.remove("work_in");
            seq.remove("work_out");
        }
        if let Some(comp) = root["compositions"].get_mut(0).and_then(|v| v.as_object_mut()) {
            comp.remove("camera_solve");
            comp.remove("essential_controls");
            comp.remove("work_in");
            comp.remove("work_out");
            if let Some(lyr) = comp["layers"].get_mut(0).and_then(|v| v.as_object_mut()) {
                if let Some(txt) = lyr["kind"].get_mut("Text").and_then(|v| v.as_object_mut()) {
                    txt.remove("per_char_3d");
                    txt.remove("text_preset");
                }
            }
        }
        let legacy_json = serde_json::to_string(&root).unwrap();
        let legacy_proj: Project = serde_json::from_str(&legacy_json).unwrap();
        assert_eq!(legacy_proj.sequences[0].work_in, None);
        assert_eq!(legacy_proj.sequences[0].work_out, None);
        assert_eq!(legacy_proj.compositions[0].camera_solve, None);
        assert!(legacy_proj.compositions[0].essential_controls.is_empty());
        assert_eq!(legacy_proj.compositions[0].work_in, None);
        assert_eq!(legacy_proj.compositions[0].work_out, None);
        if let LayerKind::Text(ref tspec) = legacy_proj.compositions[0].layers[0].kind {
            assert!(!tspec.per_char_3d);
            assert!(tspec.text_preset.is_empty());
        } else {
            panic!("expected Text layer");
        }

        // Legacy ShapeLayerSpec without new operator fields
        let legacy_shape_json = serde_json::to_value(ShapeLayerSpec::default()).unwrap();
        let mut shape_obj = legacy_shape_json.as_object().unwrap().clone();
        for k in [
            "pucker_bloat",
            "twist_deg",
            "wiggle_paths",
            "round_corners_px",
            "offset_px",
            "merge_mode",
        ] {
            shape_obj.remove(k);
        }
        let shape_from_legacy: ShapeLayerSpec =
            serde_json::from_value(serde_json::Value::Object(shape_obj)).unwrap();
        assert_eq!(shape_from_legacy.pucker_bloat, 0.0);
        assert_eq!(shape_from_legacy.twist_deg, 0.0);
        assert_eq!(shape_from_legacy.wiggle_paths, 0.0);
        assert_eq!(shape_from_legacy.round_corners_px, 0.0);
        assert_eq!(shape_from_legacy.offset_px, 0.0);
        assert_eq!(shape_from_legacy.merge_mode, 0);

        // Legacy LayerExt & TextAnimatorSpec without new fields
        let legacy_anim_json = serde_json::json!({
            "id": "ta_legacy",
            "name": "Legacy",
            "enabled": true,
            "range_start_pct": 0.0,
            "range_end_pct": 50.0,
            "offset_pct": 10.0,
            "pos_offset": [0.0, -10.0],
            "scale_pct": 100.0,
            "rotation_deg": 0.0,
            "opacity_pct": 100.0,
            "tracking_px": 0.0
        });
        let legacy_anim: TextAnimatorSpec = serde_json::from_value(legacy_anim_json).unwrap();
        assert_eq!(legacy_anim.range_smoothness, 1.0);
        assert_eq!(legacy_anim.wiggly_amt, 0.0);
        assert_eq!(legacy_anim.skew_deg, 0.0);
        assert_eq!(legacy_anim.animate_mode, 0);

        let legacy_lex_json = serde_json::json!({
            "is_guide": false,
            "is_adjustment": false,
            "collapse_transformations": false,
            "preserve_transparency": false,
            "shutter_angle_deg": 180.0,
            "shutter_phase_deg": -90.0,
            "retime_mode": "FrameSampling",
            "time_remap": null,
            "pbr_ibl_env_path": null,
            "obj_mesh_path": null,
            "text_shadow_blur_px": 4.0,
            "text_box_size": null,
            "text_animators": []
        });
        let legacy_lex: LayerExt = serde_json::from_value(legacy_lex_json).unwrap();
        assert!(legacy_lex.paint_strokes.is_empty());
        assert_eq!(legacy_lex.camera_solve, None);

        // 2. Full round-trip serialization/deserialization with all new fields populated.
        let mut proj = Project::new_starter("AE CapCut Resolve V2");
        proj.sequences[0].work_in = Some(prism_time::Tick::from_seconds(1.0));
        proj.sequences[0].work_out = Some(prism_time::Tick::from_seconds(7.5));

        let comp = &mut proj.compositions[0];
        comp.work_in = Some(prism_time::Tick::from_seconds(0.5));
        comp.work_out = Some(prism_time::Tick::from_seconds(8.0));
        comp.camera_solve = Some(CameraSolveData {
            frames: vec![SolvedCameraFrame {
                frame_idx: 0,
                position: [0.0, 1.5, -5.0],
                rotation_deg: [2.0, -1.5, 0.25],
                fov_deg: 48.0,
            }],
            points: vec![SolvedFeaturePoint {
                id: 42,
                pos_3d: [1.25, -0.5, 3.0],
            }],
            avg_reproj_error_px: 0.42,
            focal_length_mm: 35.0,
        });
        comp.essential_controls.push(EssentialControl {
            id: "ctrl_1".into(),
            label: "Title Scale".into(),
            target_layer_id: comp.layers[0].id.clone(),
            property_path: "transform.scale.x".into(),
            min_val: 50.0,
            max_val: 200.0,
            value: 115.0,
        });

        if let LayerKind::Text(ref mut tspec) = comp.layers[0].kind {
            tspec.per_char_3d = true;
            tspec.text_preset = "Typewriter Bounce".into();
        }
        let shape_layer = Layer {
            id: "lyr_shape_ops".into(),
            name: "Shape Ops".into(),
            enabled: true,
            solo: false,
            locked: false,
            is_3d: false,
            parent_id: None,
            blend_mode: prism_color::BlendMode::Normal,
            track_matte: TrackMatteMode::None,
            in_tick: prism_time::Tick::ZERO,
            out_tick: prism_time::Tick::from_seconds(5.0),
            start_offset: prism_time::Tick::ZERO,
            motion_blur: false,
            kind: LayerKind::Shape(ShapeLayerSpec {
                pucker_bloat: 0.35,
                twist_deg: 45.0,
                wiggle_paths: 12.0,
                round_corners_px: 18.0,
                offset_px: -4.5,
                merge_mode: 2,
                ..Default::default()
            }),
            transform: AnimatedTransform::default(),
            masks: Vec::new(),
            effects: Vec::new(),
            grade: ColorGrade::default(),
            trackers: Vec::new(),
            styles: LayerStyles::default(),
            puppet_pins: Vec::new(),
        };
        comp.layers.push(shape_layer);

        let hero_id = comp.layers[0].id.clone();
        proj.layer_ext.insert(
            hero_id.clone(),
            LayerExt {
                text_animators: vec![TextAnimatorSpec {
                    id: "ta_1".into(),
                    name: "Wiggly Skew".into(),
                    range_smoothness: 0.65,
                    wiggly_amt: 8.5,
                    skew_deg: 14.0,
                    animate_mode: 1,
                    ..Default::default()
                }],
                paint_strokes: vec![PaintStroke {
                    id: "ps_1".into(),
                    mode: PaintBrushMode::Clone,
                    points: vec![
                        PaintStrokePoint {
                            pos: [0.2, 0.3],
                            pressure: 0.75,
                        },
                        PaintStrokePoint {
                            pos: [0.6, 0.7],
                            pressure: 1.0,
                        },
                    ],
                    radius_px: 16.0,
                    hardness: 0.9,
                    color: [1.0, 0.25, 0.5, 0.9],
                    opacity: 0.85,
                    clone_offset: [24.0, -12.0],
                    clone_time_offset_sec: -0.5,
                    write_on: true,
                }],
                camera_solve: comp.camera_solve.clone(),
                ..Default::default()
            },
        );

        let json = serde_json::to_string_pretty(&proj).unwrap();
        let rt: Project = serde_json::from_str(&json).unwrap();

        assert_eq!(rt.sequences[0].work_in, Some(prism_time::Tick::from_seconds(1.0)));
        assert_eq!(rt.sequences[0].work_out, Some(prism_time::Tick::from_seconds(7.5)));
        let rt_comp = &rt.compositions[0];
        assert_eq!(rt_comp.work_in, Some(prism_time::Tick::from_seconds(0.5)));
        assert_eq!(rt_comp.work_out, Some(prism_time::Tick::from_seconds(8.0)));
        assert_eq!(rt_comp.camera_solve, proj.compositions[0].camera_solve);
        assert_eq!(rt_comp.essential_controls, proj.compositions[0].essential_controls);

        if let LayerKind::Text(ref tspec) = rt_comp.layers[0].kind {
            assert!(tspec.per_char_3d);
            assert_eq!(tspec.text_preset, "Typewriter Bounce");
        } else {
            panic!("expected Text layer");
        }
        if let LayerKind::Shape(ref sspec) = rt_comp.layers[1].kind {
            assert_eq!(sspec.pucker_bloat, 0.35);
            assert_eq!(sspec.twist_deg, 45.0);
            assert_eq!(sspec.wiggle_paths, 12.0);
            assert_eq!(sspec.round_corners_px, 18.0);
            assert_eq!(sspec.offset_px, -4.5);
            assert_eq!(sspec.merge_mode, 2);
        } else {
            panic!("expected Shape layer");
        }

        let rt_lex = rt.layer_ext.get(&hero_id).unwrap();
        assert_eq!(rt_lex.text_animators[0].range_smoothness, 0.65);
        assert_eq!(rt_lex.text_animators[0].wiggly_amt, 8.5);
        assert_eq!(rt_lex.text_animators[0].skew_deg, 14.0);
        assert_eq!(rt_lex.text_animators[0].animate_mode, 1);
        assert_eq!(rt_lex.paint_strokes.len(), 1);
        assert_eq!(rt_lex.paint_strokes[0].mode, PaintBrushMode::Clone);
        assert_eq!(rt_lex.paint_strokes[0].points.len(), 2);
        assert_eq!(rt_lex.paint_strokes[0].clone_offset, [24.0, -12.0]);
        assert_eq!(rt_lex.paint_strokes[0].clone_time_offset_sec, -0.5);
        assert!(rt_lex.paint_strokes[0].write_on);
        assert_eq!(rt_lex.camera_solve, rt_comp.camera_solve);
    }
}

