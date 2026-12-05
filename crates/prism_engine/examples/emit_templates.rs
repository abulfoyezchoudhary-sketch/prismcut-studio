use prism_color::BlendMode;
use prism_engine::{Command, EditorSession, EffectTarget};
use prism_math::keyframe::InterpType;
use prism_math::Vec3;
use prism_project::{
    load_project, save_project_atomic, AnimatedTransform, EffectInstance, Layer, LayerKind,
    LayerStyles, LightKind, Primitive3D, Project, TextLayerSpec, TrackMatteMode, VfxEdge, VfxNode,
    VfxNodeKind,
};
use prism_time::{FrameRate, Tick};
use std::path::PathBuf;

fn main() {
    let out_dir = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("packaging/dist/PrismCutStudio/resources/templates"));
    std::fs::create_dir_all(&out_dir).expect("create templates dir");

    // 1. Cinema Title Showcase (1920x1080 @ 24fps)
    {
        let mut p = Project::new_starter("01 Cinema Title Showcase");
        p.width = 1920;
        p.height = 1080;
        p.fps = FrameRate::FPS_24;
        let mut sess = EditorSession::new(p, None);
        let comp_id = sess.project.active_comp_id.clone().unwrap();
        let layer_id = sess.project.find_comp(&comp_id).unwrap().layers[0].id.clone();

        let mut spec = TextLayerSpec::default();
        spec.text = "PRISMCUT CINEMA".into();
        spec.font_size_px = 92.0;
        let _ = sess.execute(Command::UpdateLayerSpec {
            comp_id: comp_id.clone(),
            layer_id: layer_id.clone(),
            kind: LayerKind::Text(spec),
        });
        let _ = sess.execute(Command::AddLayerKeyframe {
            comp_id: comp_id.clone(),
            layer_id: layer_id.clone(),
            property: "scale".into(),
            time: Tick::ZERO,
            val_vec: Some(Vec3::new(82.0, 82.0, 100.0)),
            val_scalar: None,
            easing: InterpType::EasyEase,
        });
        let _ = sess.execute(Command::AddLayerKeyframe {
            comp_id: comp_id.clone(),
            layer_id: layer_id.clone(),
            property: "scale".into(),
            time: Tick::from_seconds(2.0),
            val_vec: Some(Vec3::new(105.0, 105.0, 100.0)),
            val_scalar: None,
            easing: InterpType::EasyEase,
        });
        let _ = sess.execute(Command::ApplyEffectPreset {
            target: EffectTarget::CompLayer {
                comp_id: comp_id.clone(),
                layer_id: layer_id.clone(),
            },
            preset_id: "preset.glow.soft_cinematic".into(),
        });
        let mut styles = LayerStyles::default();
        styles.drop_shadow_enabled = true;
        let _ = sess.execute(Command::UpdateLayerStyles {
            comp_id: comp_id.clone(),
            layer_id,
            styles,
        });

        let target_path = out_dir.join("01_Cinema_Title_Showcase.prismproj");
        save_project_atomic(&sess.project, &target_path).expect("save template 1");
        let loaded = load_project(&target_path).expect("verify template 1");
        assert_eq!(loaded.width, 1920);
        println!("Generated {}", target_path.display());
    }

    // 2. Short-Form 9:16 Vertical Cut (1080x1920 @ 30fps)
    {
        let mut p = Project::new_starter("02 Short-Form Vertical Cut");
        p.width = 1080;
        p.height = 1920;
        p.fps = FrameRate::FPS_30;
        let mut sess = EditorSession::new(p, None);
        let seq_id = sess.project.active_sequence_id.clone().unwrap();
        let (v_trk, clip_id) = {
            let seq = sess.project.find_sequence(&seq_id).unwrap();
            let t = &seq.tracks[1];
            (t.id.clone(), t.clips[0].id.clone())
        };
        let _ = sess.execute(Command::SplitClipAt {
            sequence_id: seq_id.clone(),
            track_id: v_trk.clone(),
            clip_id: clip_id.clone(),
            split_tick: Tick::from_seconds(2.5),
        });
        let _ = sess.execute(Command::ApplyEffectPreset {
            target: EffectTarget::SequenceClip {
                sequence_id: seq_id,
                track_id: v_trk,
                clip_id,
            },
            preset_id: "preset.distort.rgb_cyber".into(),
        });

        let comp_id = sess.project.active_comp_id.clone().unwrap();
        let lyr_id = sess.project.find_comp(&comp_id).unwrap().layers[0].id.clone();
        let mut cap = TextLayerSpec::default();
        cap.text = "FAST 9:16 REEL".into();
        cap.font_size_px = 76.0;
        let _ = sess.execute(Command::UpdateLayerSpec {
            comp_id,
            layer_id: lyr_id,
            kind: LayerKind::Text(cap),
        });

        let target_path = out_dir.join("02_Short_Form_Vertical_Cut.prismproj");
        save_project_atomic(&sess.project, &target_path).expect("save template 2");
        let loaded = load_project(&target_path).expect("verify template 2");
        assert_eq!(loaded.height, 1920);
        println!("Generated {}", target_path.display());
    }

    // 3. VFX 3D & Color Node Graph Showcase (1920x1080 @ 30fps)
    {
        let mut p = Project::new_starter("03 VFX 3D & Color Comp");
        p.width = 1920;
        p.height = 1080;
        p.fps = FrameRate::FPS_30;
        let mut sess = EditorSession::new(p, None);
        let comp_id = sess.project.active_comp_id.clone().unwrap();

        let l_3d = Layer {
            id: "lyr_tmpl_3d_text".into(),
            name: "Extruded 3D Logo".into(),
            enabled: true,
            solo: false,
            locked: false,
            is_3d: true,
            parent_id: None,
            blend_mode: BlendMode::Normal,
            track_matte: TrackMatteMode::None,
            in_tick: Tick::ZERO,
            out_tick: Tick::from_seconds(10.0),
            start_offset: Tick::ZERO,
            motion_blur: false,
            kind: LayerKind::Mesh3D {
                primitive: Primitive3D::ExtrudedText {
                    text: "PRISM".into(),
                    depth: 18.0,
                },
                base_color: [0.2, 0.78, 1.0, 1.0],
                metallic: 0.75,
                roughness: 0.25,
                wireframe: false,
            },
            transform: AnimatedTransform::centered_at(960.0, 540.0),
            masks: Vec::new(),
            effects: Vec::new(),
            grade: Default::default(),
            trackers: Vec::new(),
            styles: LayerStyles::default(),
            puppet_pins: Vec::new(),
        };
        let l_light = Layer {
            id: "lyr_tmpl_key_light".into(),
            name: "Studio Key Light".into(),
            enabled: true,
            solo: false,
            locked: false,
            is_3d: true,
            parent_id: None,
            blend_mode: BlendMode::Normal,
            track_matte: TrackMatteMode::None,
            in_tick: Tick::ZERO,
            out_tick: Tick::from_seconds(10.0),
            start_offset: Tick::ZERO,
            motion_blur: false,
            kind: LayerKind::Light3D {
                kind: LightKind::Spot,
                color: [1.0, 0.94, 0.85],
                intensity: 2.2,
                cone_angle_deg: 55.0,
                casts_shadows: true,
            },
            transform: AnimatedTransform::centered_at(640.0, 260.0),
            masks: Vec::new(),
            effects: Vec::new(),
            grade: Default::default(),
            trackers: Vec::new(),
            styles: LayerStyles::default(),
            puppet_pins: Vec::new(),
        };
        let _ = sess.execute(Command::AddLayer { comp_id: comp_id.clone(), layer: l_light });
        let _ = sess.execute(Command::AddLayer { comp_id: comp_id.clone(), layer: l_3d });
        let _ = sess.execute(Command::AddEffect {
            target: EffectTarget::CompLayer {
                comp_id,
                layer_id: "lyr_tmpl_3d_text".into(),
            },
            effect: EffectInstance::new(
                "fx_tmpl_glow",
                "fx.glow.deep",
                "Cinematic Deep Glow",
                sess.catalog.find("fx.glow.deep").unwrap().default_params(),
            ),
        });

        let gid = sess.project.active_graph_id.clone().unwrap();
        let _ = sess.execute(Command::UpdateVfxNodeKind {
            graph_id: gid,
            node_id: sess.project.node_graphs[0].nodes[0].id.clone(),
            kind: VfxNodeKind::Background {
                color: [0.03, 0.05, 0.11, 1.0],
            },
        });
        let _ = VfxNode {
            id: "unused_check".into(),
            name: "check".into(),
            pos: [0.0, 0.0],
            bypass: false,
            kind: VfxNodeKind::MediaOut,
        };
        let _ = VfxEdge {
            from_node: "a".into(),
            from_port: "out".into(),
            to_node: "b".into(),
            to_port: "in".into(),
        };

        let target_path = out_dir.join("03_VFX_3D_Grade_Comp.prismproj");
        save_project_atomic(&sess.project, &target_path).expect("save template 3");
        let loaded = load_project(&target_path).expect("verify template 3");
        assert!(loaded.compositions[0].layers.len() >= 3);
        println!("Generated {}", target_path.display());
    }
}

