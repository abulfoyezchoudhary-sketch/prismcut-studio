//! End-to-End Integration Test Suite Covering All 8 Section Y Creative & Engineering Workflows.

use prism_audio::mix_sequence_window;
use prism_color::{compute_scopes, BlendMode, PixelBuffer};
use prism_effects::{EffectCatalog, TransitionKind};
use prism_engine::{execute_export_job_blocking, Command, EditorSession, EffectTarget};
use prism_gpu::{
    apply_deep_glow_with_fallback, apply_gaussian_blur_with_fallback, apply_primary_wheels_with_fallback,
    GpuContext,
};
use prism_math::keyframe::InterpType;
use prism_math::{PropertyTrack, Vec2, Vec3};
use prism_media::{available_ffmpeg_encoders, decode_video_frame, find_binary};
use prism_project::{
    AnimatedTransform, AudioDspEffect, ClipSource, ColorGrade, CurvePoint, EffectInstance,
    ExportTarget, Layer, LayerKind, LayerStyles, LightKind, MaskPath, MediaStatus, Primitive3D,
    Project, RenderJob, ShapeKind, ShapeLayerSpec, TextLayerSpec, TimelineClip, TrackKind,
    TrackMatteMode, TransitionAttachment, VfxEdge, VfxNode, VfxNodeKind,
};
use prism_render::{
    evaluate_composition, evaluate_node_graph, shapes::parse_svg_path, CameraViewPreset,
    NullFrameSource, RenderOptions,
};
use prism_time::{FrameRate, Tick};
use std::collections::BTreeMap;
use std::process::Command as SysCommand;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

fn make_layer(id: &str, name: &str, cx: f32, cy: f32, kind: LayerKind) -> Layer {
    Layer {
        id: id.into(),
        name: name.into(),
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

fn generate_test_mp4(path: &std::path::Path) -> bool {
    let Ok(ffmpeg) = find_binary("ffmpeg") else {
        return false;
    };
    let status = SysCommand::new(ffmpeg)
        .args([
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x180:rate=15:duration=1.0",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=1.0,volume=3.0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
        ])
        .arg(path)
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);
    status && path.exists()
}

#[test]
fn workflow_1_beginner_import_cut_title_glow_transition_export_ffprobe() {
    if available_ffmpeg_encoders().is_empty() {
        return;
    }
    let tmp = std::env::temp_dir().join("prism_wf1");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let src_mp4 = tmp.join("source.mp4");
    assert!(generate_test_mp4(&src_mp4), "failed to create test fixture mp4");

    let mut proj = Project::new_starter("WF1 Edit");
    proj.width = 320;
    proj.height = 180;
    if let Some(s) = proj.sequences.first_mut() {
        s.width = 320;
        s.height = 180;
        s.duration = Tick::from_seconds(1.0);
        s.tracks[0].clips.clear();
        s.tracks[1].clips.clear();
    }

    let mut sess = EditorSession::new(proj, None);
    let ast_id = sess.import_media_blocking(&src_mp4).unwrap();
    let seq_id = sess.project.active_sequence_id.clone().unwrap();
    let v1_id = sess.project.find_sequence(&seq_id).unwrap().tracks[1].id.clone();

    // Add imported clip to V1, split at 0.5s, apply Blue Cinematic Glow preset + GlowDissolve cut transition
    let clip_a = TimelineClip {
        id: "clip_a".into(),
        name: "Src Clip".into(),
        source: ClipSource::MediaAsset { asset_id: ast_id },
        timeline_start: Tick::ZERO,
        timeline_duration: Tick::from_seconds(1.0),
        source_in: Tick::ZERO,
        speed: 1.0,
        enabled: true,
        locked: false,
        opacity: 1.0,
        blend_mode: BlendMode::Normal,
        transform: AnimatedTransform::centered_at(160.0, 90.0),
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
    sess.execute(Command::AddTimelineClip {
        sequence_id: seq_id.clone(),
        track_id: v1_id.clone(),
        clip: clip_a,
    })
    .unwrap();
    sess.execute(Command::SplitClipAt {
        sequence_id: seq_id.clone(),
        track_id: v1_id.clone(),
        clip_id: "clip_a".into(),
        split_tick: Tick::from_seconds(0.5),
    })
    .unwrap();
    sess.execute(Command::ApplyEffectPreset {
        target: EffectTarget::SequenceClip {
            sequence_id: seq_id.clone(),
            track_id: v1_id.clone(),
            clip_id: "clip_a".into(),
        },
        preset_id: "preset.glow.blue_cinematic".into(),
    })
    .unwrap();
    let part2_id = sess.project.find_sequence(&seq_id).unwrap().tracks[1].clips[1].id.clone();
    sess.execute(Command::AddClipTransition {
        sequence_id: seq_id.clone(),
        track_id: v1_id,
        transition: TransitionAttachment {
            id: "tr_wf1".into(),
            left_clip_id: Some("clip_a".into()),
            right_clip_id: Some(part2_id),
            kind: TransitionKind::GlowDissolve,
            duration: Tick::from_seconds(0.4),
            center_tick: Tick::from_seconds(0.5),
            feather: 0.1,
            angle_deg: 0.0,
        },
    })
    .unwrap();

    // Real MP4 export & ffprobe check
    let out_mp4 = tmp.join("final_wf1.mp4");
    let mut job = RenderJob::from_preset(
        "job_wf1".into(),
        &RenderJob::delivery_presets()[2],
        ExportTarget::Sequence { sequence_id: seq_id },
        out_mp4.clone(),
    );
    job.width = 320;
    job.height = 180;
    job.fps = FrameRate { num: 15, den: 1, drop_frame: false };
    let (actual_path, probe_opt) = execute_export_job_blocking(
        &sess.project,
        &job,
        &sess.media_cache,
        None,
        &AtomicBool::new(false),
        |_, _| {},
    )
    .expect("WF1 render should succeed");
    let probe = probe_opt.expect("WF1 ffprobe must succeed");
    assert_eq!(probe.width, 320);
    assert_eq!(probe.height, 180);
    assert!(probe.duration_sec >= 0.7);
    let check_frame = decode_video_frame(&actual_path, 0.4, 320, 180).unwrap();
    let max_luma = check_frame.data.iter().map(|p| p[0].max(p[1]).max(p[2])).fold(0.0f32, f32::max);
    assert!(max_luma > 0.15, "exported frame unexpectedly black: {max_luma}");

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn workflow_2_motion_text_shape_hierarchy_keyframes_expressions() {
    let mut proj = Project::new_starter("WF2 Motion");
    let cid = proj.active_comp_id.clone().unwrap();
    let comp = proj.find_comp_mut(&cid).unwrap();
    comp.width = 256;
    comp.height = 144;
    comp.layers.clear();

    let mut null_parent = make_layer("n1", "ParentNull", 128.0, 72.0, LayerKind::Null);
    null_parent.transform.expressions.insert("position".into(), "[128 + time * 15, 72, 0]".into());

    let mut tspec = TextLayerSpec::default();
    tspec.text = "PRISMCUT".into();
    tspec.font_size_px = 36.0;
    tspec.typewriter_progress = 0.85;
    tspec.shadow_enabled = true;
    let mut text_lyr = make_layer("t1", "Title", 0.0, -18.0, LayerKind::Text(tspec));
    text_lyr.parent_id = Some("n1".into());
    text_lyr.transform.opacity.insert_keyframe(prism_math::Keyframe::new(Tick::ZERO, 20.0, InterpType::Linear));
    text_lyr.transform.opacity.insert_keyframe(prism_math::Keyframe::new(Tick::from_seconds(1.0), 100.0, InterpType::EasyEase));

    let verts = parse_svg_path("M 64 32 L 192 32 L 128 112 Z", 256.0, 144.0);
    assert_eq!(verts.len(), 3);
    let mut sspec = ShapeLayerSpec::default();
    sspec.kind = ShapeKind::Star;
    sspec.points = 5;
    sspec.size = [80.0, 80.0];
    sspec.trim_start = 0.1;
    sspec.trim_end = 0.85;
    let mut shape_lyr = make_layer("s1", "Shape", 0.0, 22.0, LayerKind::Shape(sspec));
    shape_lyr.parent_id = Some("n1".into());

    comp.layers.push(text_lyr);
    comp.layers.push(shape_lyr);
    comp.layers.push(null_parent);

    let f0 = evaluate_composition(&proj, &cid, Tick::ZERO, &NullFrameSource, &RenderOptions::default(), 0);
    let f1 = evaluate_composition(&proj, &cid, Tick::from_seconds(1.0), &NullFrameSource, &RenderOptions::default(), 0);
    assert!(f0.rmse(&f1) > 0.03);
}

#[test]
fn workflow_3_masks_track_mattes_and_layer_styles() {
    let mut proj = Project::new_starter("WF3 Compositing");
    let cid = proj.active_comp_id.clone().unwrap();
    let comp = proj.find_comp_mut(&cid).unwrap();
    comp.width = 128;
    comp.height = 128;
    comp.background = [0.0, 0.0, 0.0, 0.0];
    comp.layers.clear();

    let matte_shape = make_layer(
        "m_prov",
        "MatteBox",
        64.0,
        64.0,
        LayerKind::Shape(ShapeLayerSpec {
            kind: ShapeKind::Rectangle,
            size: [48.0, 48.0],
            fill_enabled: true,
            fill_color: [1.0, 1.0, 1.0, 1.0],
            ..Default::default()
        }),
    );

    let mut subject = make_layer(
        "subj",
        "StyledSolid",
        64.0,
        64.0,
        LayerKind::Solid { color: [0.1, 0.7, 1.0, 1.0] },
    );
    subject.track_matte = TrackMatteMode::AlphaInverted;
    subject.masks.push(MaskPath::rect("mk", 0.1, 0.1, 0.9, 0.9));
    subject.styles.drop_shadow_enabled = true;
    subject.styles.outer_glow_enabled = true;

    comp.layers.push(matte_shape); // idx 0 above idx 1
    comp.layers.push(subject);

    let out = evaluate_composition(&proj, &cid, Tick::ZERO, &NullFrameSource, &RenderOptions::default(), 0);
    // Center knocked out by AlphaInverted track matte, while ring inside mask keeps glowed cyan plate
    assert!(out.get_clamped(64, 64)[3] < 0.25, "center should be cut out: {:?}", out.get_clamped(64, 64));
    assert!(out.get_clamped(25, 64)[2] > 0.5, "outer ring should shine cyan: {:?}", out.get_clamped(25, 64));
}

#[test]
fn workflow_4_effects_catalog_particles_and_presets() {
    let cat = EffectCatalog::builtin();
    assert!(cat.descriptors.len() >= 90);
    assert!(cat.presets.len() >= 36);
    assert!(TransitionKind::ALL.len() >= 36);

    let mut proj = Project::new_starter("WF4 Effects");
    let cid = proj.active_comp_id.clone().unwrap();
    let comp = proj.find_comp_mut(&cid).unwrap();
    comp.width = 160;
    comp.height = 90;
    comp.layers.clear();

    let mut fx_lyr = make_layer("fx1", "GlowBox", 80.0, 45.0, LayerKind::Solid { color: [0.02, 0.02, 0.04, 1.0] });
    fx_lyr.effects.push(EffectInstance {
        id: "p_part".into(),
        effect_id: "fx.sim.particles".into(),
        display_name: "Particles".into(),
        enabled: true,
        preset_id: None,
        params: cat.find("fx.sim.particles").unwrap().default_params(),
        animated_scalars: BTreeMap::new(),
        animated_vec2: BTreeMap::new(),
        expressions: BTreeMap::new(),
    });
    fx_lyr.effects.push(EffectInstance {
        id: "p_glow".into(),
        effect_id: "fx.glow.deep".into(),
        display_name: "Deep Glow".into(),
        enabled: true,
        preset_id: None,
        params: cat.find("fx.glow.deep").unwrap().default_params(),
        animated_scalars: BTreeMap::new(),
        animated_vec2: BTreeMap::new(),
        expressions: BTreeMap::new(),
    });
    comp.layers.push(fx_lyr);

    let res = evaluate_composition(&proj, &cid, Tick::from_seconds(1.5), &NullFrameSource, &RenderOptions::default(), 0);
    let max_rgb = res.data.iter().map(|p| p[0].max(p[1]).max(p[2])).fold(0.0f32, f32::max);
    assert!(max_rgb > 0.25, "particle + deep glow rendered dark: {max_rgb}");
}

#[test]
fn workflow_5_3d_primitives_extruded_text_lighting_and_camera_views() {
    let mut proj = Project::new_starter("WF5 3D");
    let cid = proj.active_comp_id.clone().unwrap();
    let comp = proj.find_comp_mut(&cid).unwrap();
    comp.width = 240;
    comp.height = 160;
    comp.layers.clear();

    let mut mesh = make_layer(
        "m1",
        "ExtrudedText3D",
        120.0,
        80.0,
        LayerKind::Mesh3D {
            primitive: Primitive3D::ExtrudedText { text: "3D".into(), depth: 18.0 },
            base_color: [0.95, 0.72, 0.2, 1.0],
            metallic: 0.65,
            roughness: 0.25,
            wireframe: false,
        },
    );
    mesh.is_3d = true;
    mesh.transform.rotation_deg = PropertyTrack::constant(Vec3::new(15.0, 28.0, 0.0));

    let mut cam = make_layer(
        "cam",
        "Cam",
        120.0,
        80.0,
        LayerKind::Camera3D {
            fov_deg: 45.0,
            focal_length_mm: 50.0,
            depth_of_field: true,
            aperture: 0.2,
            focus_distance: 200.0,
        },
    );
    cam.transform.position = PropertyTrack::constant(Vec3::new(120.0, 80.0, 260.0));

    let mut light = make_layer(
        "lgt",
        "SpotKey",
        240.0,
        -20.0,
        LayerKind::Light3D {
            kind: LightKind::Spot,
            color: [1.0, 0.96, 0.9],
            intensity: 1.8,
            cone_angle_deg: 75.0,
            casts_shadows: true,
        },
    );
    light.transform.position = PropertyTrack::constant(Vec3::new(240.0, -20.0, 320.0));

    comp.layers.push(mesh);
    comp.layers.push(cam);
    comp.layers.push(light);

    let v_act = evaluate_composition(&proj, &cid, Tick::ZERO, &NullFrameSource, &RenderOptions::default(), 0);
    let v_top = evaluate_composition(
        &proj,
        &cid,
        Tick::ZERO,
        &NullFrameSource,
        &RenderOptions { camera_view: CameraViewPreset::Top, ..Default::default() },
        0,
    );
    assert!(v_act.rmse(&v_top) > 0.01);
}

#[test]
fn workflow_6_color_grade_cube_lut_power_window_and_scopes() {
    let tmp = std::env::temp_dir().join("prism_wf6");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let lut_path = tmp.join("warm.cube");
    std::fs::write(
        &lut_path,
        "LUT_3D_SIZE 2\n0.1 0.0 0.0\n1.0 0.2 0.0\n0.1 0.9 0.1\n1.0 0.95 0.2\n0.1 0.1 0.8\n1.0 0.3 0.8\n0.2 0.95 0.9\n1.0 0.95 0.85\n",
    )
    .unwrap();

    let mut proj = Project::new_starter("WF6 Color");
    let cid = proj.active_comp_id.clone().unwrap();
    let comp = proj.find_comp_mut(&cid).unwrap();
    comp.width = 64;
    comp.height = 64;
    comp.layers.clear();

    let mut graded = make_layer("cg1", "Plate", 32.0, 32.0, LayerKind::Solid { color: [0.35, 0.35, 0.35, 1.0] });
    graded.grade.lut_path = Some(lut_path);
    graded.grade.lut_intensity = 1.0;
    graded.grade.red_curve = vec![
        CurvePoint { x: 0.0, y: 0.0 },
        CurvePoint { x: 0.5, y: 0.72 },
        CurvePoint { x: 1.0, y: 1.0 },
    ];
    graded.grade.power_window_enabled = true;
    graded.grade.power_window_center = [0.5, 0.5];
    graded.grade.power_window_radius = [0.3, 0.3];
    comp.layers.push(graded);

    let out = evaluate_composition(&proj, &cid, Tick::ZERO, &NullFrameSource, &RenderOptions::default(), 0);
    let scopes = compute_scopes(&out);
    assert!(out.get_clamped(32, 32)[0] > out.get_clamped(2, 2)[0] + 0.05);
    assert!(scopes.hist_luma.iter().copied().fold(0.0f32, f32::max) > 0.1);

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn workflow_7_vfx_node_graph_chroma_key_and_merge() {
    let mut proj = Project::new_starter("WF7 Nodes");
    let gid = proj.active_graph_id.clone().unwrap();
    let g = proj.node_graphs.iter_mut().find(|g| g.id == gid).unwrap();
    g.width = 64;
    g.height = 64;
    g.nodes = vec![
        VfxNode { id: "fg_green".into(), name: "GreenPlate".into(), pos: [0.0, 0.0], bypass: false, kind: VfxNodeKind::Background { color: [0.05, 0.9, 0.1, 1.0] } },
        VfxNode { id: "keyer".into(), name: "Keyer".into(), pos: [100.0, 0.0], bypass: false, kind: VfxNodeKind::Keyer { key_color: [0.05, 0.9, 0.1], tolerance: 0.3, softness: 0.1, spill: 0.8 } },
        VfxNode { id: "bg_blue".into(), name: "BlueBG".into(), pos: [0.0, 100.0], bypass: false, kind: VfxNodeKind::Background { color: [0.1, 0.25, 0.95, 1.0] } },
        VfxNode { id: "merge".into(), name: "Merge".into(), pos: [200.0, 50.0], bypass: false, kind: VfxNodeKind::Merge { blend_mode: BlendMode::Normal, mix: 1.0 } },
        VfxNode { id: "out".into(), name: "Out".into(), pos: [300.0, 50.0], bypass: false, kind: VfxNodeKind::MediaOut },
    ];
    g.edges = vec![
        VfxEdge { from_node: "fg_green".into(), from_port: "out".into(), to_node: "keyer".into(), to_port: "input".into() },
        VfxEdge { from_node: "bg_blue".into(), from_port: "out".into(), to_node: "merge".into(), to_port: "bg".into() },
        VfxEdge { from_node: "keyer".into(), from_port: "out".into(), to_node: "merge".into(), to_port: "fg".into() },
        VfxEdge { from_node: "merge".into(), from_port: "out".into(), to_node: "out".into(), to_port: "input".into() },
    ];

    let img = evaluate_node_graph(&proj, &gid, Tick::ZERO, &NullFrameSource, &RenderOptions::default());
    let px = img.get_clamped(32, 32);
    // Green plate keyed transparent -> background blue shows cleanly (B > G)
    assert!(px[2] > px[1] + 0.3, "expected keyed blue background, got {:?}", px);
}

#[test]
fn workflow_8_audio_dsp_offline_relink_recovery_and_gpu_cpu_parity() {
    let tmp = std::env::temp_dir().join("prism_wf8");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // 1. Audio DSP + Mix meters check
    let sr = 48_000u32;
    let tone: Vec<f32> = (0..sr as usize * 2)
        .map(|i| ((i / 2) as f32 * 440.0 * std::f32::consts::TAU / sr as f32).sin() * 0.4)
        .collect();
    let mut sess = EditorSession::new(Project::new_starter("WF8 Reliability"), None);
    let ast = prism_project::MediaAsset {
        id: "aud_1".into(),
        name: "tone.wav".into(),
        path: tmp.join("tone.wav"),
        proxy_path: None,
        kind: prism_project::MediaKind::Audio,
        status: MediaStatus::Online,
        width: 0,
        height: 0,
        fps: FrameRate::FPS_30,
        duration: Tick::from_seconds(1.0),
        has_audio: true,
        audio_channels: 2,
        audio_sample_rate: sr,
        codec: "pcm_s16le".into(),
        color_space: prism_color::ColorSpace::Srgb,
        solid_color: None,
        tags: Vec::new(),
        metadata: BTreeMap::new(),
        waveform_peaks: vec![0.4; 32],
    };
    std::fs::write(&ast.path, b"placeholder").unwrap();
    sess.execute(Command::AddMediaAsset { asset: ast }).unwrap();
    sess.media_cache.store_audio(
        "aud_1".into(),
        prism_audio::DecodedAudioBuffer {
            samples: Arc::new(tone),
            channels: 2,
            sample_rate: sr,
        },
    );
    let seq_id = sess.project.active_sequence_id.clone().unwrap();
    let a1_id = sess
        .project
        .find_sequence(&seq_id)
        .unwrap()
        .tracks
        .iter()
        .find(|t| t.kind == TrackKind::Audio)
        .unwrap()
        .id
        .clone();
    {
        let p = Arc::make_mut(&mut sess.project);
        let s = p.find_sequence_mut(&seq_id).unwrap();
        let t = s.tracks.iter_mut().find(|t| t.id == a1_id).unwrap();
        t.clips.push(TimelineClip {
            id: "aclp".into(),
            name: "Tone".into(),
            source: ClipSource::MediaAsset { asset_id: "aud_1".into() },
            timeline_start: Tick::ZERO,
            timeline_duration: Tick::from_seconds(1.0),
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
        });
        t.audio_fx.push(AudioDspEffect::Eq3Band { low_db: 3.0, mid_db: 0.0, high_db: 4.0 });
    }
    let mix = mix_sequence_window(
        sess.project.find_sequence(&seq_id).unwrap(),
        &sess.media_cache.snapshot_audio_map(),
        Tick::ZERO,
        Tick::from_seconds(0.25),
        sr,
    );
    assert!(mix.bus_meters["bus_master"].peak_l_db > -25.0);

    // 2. Offline detection + Relink
    let moved_path = tmp.join("tone_moved.wav");
    std::fs::rename(tmp.join("tone.wav"), &moved_path).unwrap();
    Arc::make_mut(&mut sess.project).refresh_media_status(None);
    assert_eq!(sess.project.find_asset("aud_1").unwrap().status, MediaStatus::Missing);
    let offline_plate = prism_render::FrameSource::fetch_frame(sess.media_cache.as_ref(), "aud_1", 0.0, 32, 32).unwrap();
    assert!(offline_plate.data[0][0] > 0.05);
    sess.execute(Command::RelinkMediaAsset { asset_id: "aud_1".into(), new_path: moved_path }).unwrap();
    assert_eq!(sess.project.find_asset("aud_1").unwrap().status, MediaStatus::Online);

    // 3. GPU vs CPU parity
    let gpu = GpuContext::new_headless().ok();
    let sample = PixelBuffer::filled(48, 48, [0.5, 0.3, 0.2, 1.0]);
    let w_gpu = apply_primary_wheels_with_fallback(gpu.as_ref(), &sample, [0.05; 3], [1.0; 3], [1.2; 3], [0.0; 3], 1.1, 0.18, 1.2);
    let w_cpu = apply_primary_wheels_with_fallback(None, &sample, [0.05; 3], [1.0; 3], [1.2; 3], [0.0; 3], 1.1, 0.18, 1.2);
    assert!(w_gpu.rmse(&w_cpu) < 1e-3);
    let b_gpu = apply_gaussian_blur_with_fallback(gpu.as_ref(), &sample, 4.0, 4.0);
    let b_cpu = apply_gaussian_blur_with_fallback(None, &sample, 4.0, 4.0);
    assert!(b_gpu.rmse(&b_cpu) < 0.03);
    let g_gpu = apply_deep_glow_with_fallback(gpu.as_ref(), &sample, &Default::default());
    let g_cpu = apply_deep_glow_with_fallback(None, &sample, &Default::default());
    assert!(g_gpu.rmse(&g_cpu) < 0.15);

    let _ = Vec2::ZERO;
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn workflow_9_v2_pro_pipeline_e2e() {
    use prism_audio::mix_project_sequence_window;
    use prism_effects::{ParamMap, ParamValue};
    use prism_media::{detect_image_sequence, ffprobe_inspect, write_wav_pcm16};
    use prism_project::v2::{
        ColorGradeNode, ColorNodeGraph, ColorNodeKind, LayerExt, MediaAssetExt, PlanarTrackData,
        RetimeMode, RotoBrushKind, RotoLayerData, RotoStroke, StabilizeMode, StabilizeSettings,
        TimelineClipExt, TrackExt,
    };
    use prism_project::{load_project, save_project_atomic, AudioBus};
    use prism_render::{
        shapes::parse_svg_paths_multi, solve_video_stabilization, track_planar_quad_sequence,
        FrameSource,
    };
    use prism_time::SpeedRampPoint;

    if available_ffmpeg_encoders().is_empty() {
        return;
    }

    let tmp = std::env::temp_dir().join("prism_wf9_pro_e2e");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // 1. Generate real MP4 fixture + multi-frame PNG image sequence via FFmpeg
    let src_mp4 = tmp.join("live_plate.mp4");
    assert!(generate_test_mp4(&src_mp4), "failed to create test fixture mp4");
    let seq_dir = tmp.join("imgseq");
    std::fs::create_dir_all(&seq_dir).unwrap();
    if let Ok(ff) = find_binary("ffmpeg") {
        let ok = SysCommand::new(ff)
            .args(["-y", "-f", "lavfi", "-i", "color=c=orange:s=96x96:d=0.15:r=20"])
            .arg(seq_dir.join("plate_%04d.png"))
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        assert!(ok, "ffmpeg should generate image sequence PNGs");
    }
    let seq_info = detect_image_sequence(&seq_dir.join("plate_0001.png")).expect("detect image sequence");
    assert!(seq_info.frame_count >= 2);

    // 2. Start EditorSession + import MP4 & image sequence + load Source Monitor -> InsertClipAt
    let mut sess = EditorSession::new(Project::new_starter("WF9 Pro E2E"), None);
    let mp4_id = sess.import_media_blocking(&src_mp4).unwrap();
    sess.set_source_asset(mp4_id.clone());
    assert!(sess.source_preview.is_some());

    let seq_asset_id = "ast_png_seq".to_string();
    let mut seq_ast = prism_media::import_media_asset(&seq_dir.join("plate_0001.png"), seq_asset_id.clone()).unwrap();
    seq_ast.kind = prism_project::MediaKind::ImageSequence;
    sess.execute(Command::AddMediaAsset { asset: seq_ast }).unwrap();
    sess.execute(Command::UpdateMediaExt {
        asset_id: seq_asset_id.clone(),
        ext: MediaAssetExt {
            is_image_sequence: true,
            sequence_pattern: Some(seq_info.pattern),
            sequence_start_frame: seq_info.start_frame,
            sequence_end_frame: seq_info.end_frame,
            ..Default::default()
        },
    })
    .unwrap();
    let fetched_seq_f = sess.media_cache.fetch_frame(&seq_asset_id, 0.05, 64, 64).unwrap();
    assert!(fetched_seq_f.get_clamped(32, 32)[0] > 0.5);

    let seq_id = sess.project.active_sequence_id.clone().unwrap();
    let (v1_id, a1_id) = {
        let s = sess.project.find_sequence(&seq_id).unwrap();
        let v = s.tracks.iter().find(|t| t.kind == TrackKind::Video).unwrap().id.clone();
        let a = s.tracks.iter().find(|t| t.kind == TrackKind::Audio).unwrap().id.clone();
        (v, a)
    };
    {
        let p = Arc::make_mut(&mut sess.project);
        let s = p.find_sequence_mut(&seq_id).unwrap();
        s.width = 320;
        s.height = 180;
        s.duration = Tick::from_seconds(0.8);
    }

    // Add real video clip via InsertClipAt + lock check + Stabilization + OpticalFlow Retime + Roto + Planar + CornerPin + ColorNodeGraph
    let mut clip = TimelineClip {
        id: "clp_hero".into(),
        name: "Hero Plate".into(),
        source: ClipSource::MediaAsset { asset_id: mp4_id.clone() },
        timeline_start: Tick::ZERO,
        timeline_duration: Tick::from_seconds(0.8),
        source_in: Tick::ZERO,
        speed: 1.0,
        enabled: true,
        locked: false,
        opacity: 1.0,
        blend_mode: BlendMode::Normal,
        transform: AnimatedTransform::centered_at(160.0, 90.0),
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
    clip.transform.scale = PropertyTrack::constant(Vec3::new(100.0, 100.0, 100.0));
    sess.execute(Command::InsertClipAt { sequence_id: seq_id.clone(), track_id: v1_id.clone(), clip }).unwrap();

    // Gather 3 frames from MP4 to test Stabilization + Planar 4-Point Tracking + Roto
    let frames: Vec<PixelBuffer> = (0..3)
        .filter_map(|i| sess.media_cache.fetch_frame(&mp4_id, i as f64 / 15.0, 160, 90))
        .collect();
    assert_eq!(frames.len(), 3);
    let stab_offsets = solve_video_stabilization(&frames, StabilizeMode::TranslationRotationScale, 0.7, true, 1.25);
    let planar_samples = track_planar_quad_sequence(&frames, 0, [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]], 14);
    assert_eq!(planar_samples.len(), 3);

    sess.execute(Command::RecordPlanarTrack {
        target_id: "clp_hero".into(),
        track: PlanarTrackData {
            id: "pt1".into(),
            name: "Hero Planar".into(),
            reference_frame: 0,
            initial_quad: [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]],
            search_radius_px: 14,
            min_confidence: 0.35,
            samples: planar_samples,
            linked_target_id: Some("clp_hero".into()),
        },
    })
    .unwrap();
    sess.execute(Command::SetClipExt {
        clip_id: "clp_hero".into(),
        ext: TimelineClipExt {
            retime_mode: RetimeMode::OpticalFlow,
            speed_ramp: vec![SpeedRampPoint { timeline_offset: Tick::ZERO, speed_multiplier: 1.0 }],
            stabilize: Some(StabilizeSettings {
                enabled: true,
                mode: StabilizeMode::TranslationRotationScale,
                smoothness: 0.7,
                auto_zoom: true,
                max_zoom: 1.25,
                solved_offsets: stab_offsets,
            }),
            ..Default::default()
        },
    })
    .unwrap();
    sess.execute(Command::SetRotoLayerData {
        target_id: "clp_hero".into(),
        data: RotoLayerData {
            enabled: true,
            feather_px: 1.5,
            strokes: vec![
                RotoStroke {
                    id: "fg1".into(),
                    kind: RotoBrushKind::Foreground,
                    frame_tick: Tick::ZERO,
                    radius_px: 10.0,
                    points: vec![[0.5, 0.5]],
                },
                RotoStroke {
                    id: "bg1".into(),
                    kind: RotoBrushKind::Background,
                    frame_tick: Tick::ZERO,
                    radius_px: 8.0,
                    points: vec![[0.08, 0.08]],
                },
            ],
            ..Default::default()
        },
    })
    .unwrap();
    let mut cpin_params = ParamMap::new();
    cpin_params.insert("tl".into(), ParamValue::Vec2([0.05, 0.05]));
    cpin_params.insert("tr".into(), ParamValue::Vec2([0.95, 0.05]));
    cpin_params.insert("br".into(), ParamValue::Vec2([0.95, 0.95]));
    cpin_params.insert("bl".into(), ParamValue::Vec2([0.05, 0.95]));
    sess.execute(Command::AddEffect {
        target: EffectTarget::SequenceClip { sequence_id: seq_id.clone(), track_id: v1_id.clone(), clip_id: "clp_hero".into() },
        effect: EffectInstance::new("fx_cpin", "fx.distort.corner_pin", "Corner Pin", cpin_params),
    })
    .unwrap();
    sess.execute(Command::AddEffect {
        target: EffectTarget::SequenceClip { sequence_id: seq_id.clone(), track_id: v1_id.clone(), clip_id: "clp_hero".into() },
        effect: EffectInstance::new("fx_dg", "fx.glow.deep", "Deep Glow", sess.catalog.find("fx.glow.deep").unwrap().default_params()),
    })
    .unwrap();

    // 3. ColorNodeGraph + Guide Layer Skip test in Composition
    let mut boost = ColorGrade::default();
    boost.exposure_ev = 0.6;
    sess.execute(Command::UpdateColorNodeGraph {
        target_id: "clp_hero".into(),
        graph: ColorNodeGraph {
            nodes: vec![ColorGradeNode {
                id: "n1".into(),
                label: "Exposure Node".into(),
                kind: ColorNodeKind::Serial,
                enabled: true,
                pos: [20.0, 20.0],
                grade: boost,
                key_gain: 1.0,
                key_invert: false,
            }],
            connections: Vec::new(),
        },
    })
    .unwrap();

    let subpaths = parse_svg_paths_multi("M 0 0 L 20 0 L 20 20 Z M 30 0 L 50 0 L 50 20 Z", 100.0, 100.0);
    assert_eq!(subpaths.len(), 2);

    // Comp Guide layer + 3D Hollow "O"
    let cid = sess.project.active_comp_id.clone().unwrap();
    let mut g_lyr = make_layer("lyr_guide", "Guide Overlay", 160.0, 90.0, LayerKind::Solid { color: [0.0, 1.0, 0.0, 1.0] });
    g_lyr.in_tick = Tick::ZERO;
    sess.execute(Command::AddLayer { comp_id: cid.clone(), layer: g_lyr }).unwrap();
    sess.execute(Command::SetLayerExt {
        comp_id: cid.clone(),
        layer_id: "lyr_guide".into(),
        ext: LayerExt { is_guide: true, ..Default::default() },
    })
    .unwrap();
    let mut o3d = make_layer("lyr_o3d", "Extruded O", 160.0, 90.0, LayerKind::Mesh3D {
        primitive: Primitive3D::ExtrudedText { text: "O".into(), depth: 20.0 },
        base_color: [0.95, 0.8, 0.25, 1.0],
        metallic: 0.6,
        roughness: 0.3,
        wireframe: false,
    });
    o3d.is_3d = true;
    sess.execute(Command::AddLayer { comp_id: cid.clone(), layer: o3d }).unwrap();
    let comp_export = evaluate_composition(&sess.project, &cid, Tick::ZERO, sess.media_cache.as_ref(), &RenderOptions { render_guides: false, quality_scale: 0.5, ..Default::default() }, 0);
    assert!(comp_export.get_clamped(5, 5)[1] < 0.2, "Guide layer must be skipped when render_guides=false");

    // 4. Fairlight Console: Audio Bus + Aux Reverb Send + ParametricEq4 + Limiter
    let aux_bus = AudioBus {
        id: "bus_aux_rvb".into(),
        name: "Hall Reverb".into(),
        volume_db: -4.0,
        pan: 0.0,
        muted: false,
        solo: false,
        audio_fx: vec![AudioDspEffect::Reverb { room_size: 0.65, damping: 0.4, mix: 1.0 }],
    };
    sess.execute(Command::SetAudioBus { sequence_id: seq_id.clone(), bus: aux_bus }).unwrap();
    sess.execute(Command::SetTrackExt {
        track_id: a1_id.clone(),
        ext: TrackExt {
            sends: BTreeMap::from([("bus_aux_rvb".into(), 0.35)]),
            ..Default::default()
        },
    })
    .unwrap();
    sess.execute(Command::UpdateTrackAudioFx {
        sequence_id: seq_id.clone(),
        track_id: a1_id.clone(),
        fx: vec![
            AudioDspEffect::ParametricEq4 { bands: [[120.0, 2.0, 0.9], [500.0, -1.0, 1.2], [3000.0, 2.5, 1.0], [8000.0, 2.0, 0.8]] },
            AudioDspEffect::Limiter { ceiling_db: -1.0 },
        ],
    })
    .unwrap();
    let wav_clip = TimelineClip {
        id: "aclp_src".into(),
        name: "Hero Audio".into(),
        source: ClipSource::MediaAsset { asset_id: mp4_id.clone() },
        timeline_start: Tick::ZERO,
        timeline_duration: Tick::from_seconds(0.8),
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
    };
    sess.execute(Command::InsertClipAt { sequence_id: seq_id.clone(), track_id: a1_id, clip: wav_clip }).unwrap();
    let mix = mix_project_sequence_window(
        &sess.project,
        sess.project.find_sequence(&seq_id).unwrap(),
        &sess.media_cache.snapshot_audio_map(),
        Tick::ZERO,
        Tick::from_seconds(0.3),
        48_000,
    );
    assert!(mix.master_loudness.integrated_lufs > -60.0);
    let wav_check = tmp.join("master_bus.wav");
    write_wav_pcm16(&wav_check, &mix.interleaved_stereo, 2, 48_000).unwrap();
    assert!(wav_check.exists());

    // 5. Real GPU-enabled MP4 Export + ffprobe validation + .prismproj v2 save/load roundtrip
    let out_mp4 = tmp.join("pro_master.mp4");
    let mut job = RenderJob::from_preset(
        "job_pro_mp4".into(),
        &RenderJob::delivery_presets()[2],
        ExportTarget::Sequence { sequence_id: seq_id },
        out_mp4.clone(),
    );
    job.width = 320;
    job.height = 180;
    job.fps = FrameRate { num: 15, den: 1, drop_frame: false };
    let gpu = GpuContext::new_headless().ok().map(Arc::new);
    let cancel = AtomicBool::new(false);
    let (actual_path, probe_opt) = execute_export_job_blocking(&sess.project, &job, &sess.media_cache, gpu, &cancel, |_, _| {})
        .expect("WF9 pro MP4 export must succeed");
    assert!(actual_path.exists());
    let probe = probe_opt.or_else(|| ffprobe_inspect(&actual_path).ok()).expect("ffprobe inspect");
    assert_eq!(probe.width, 320);
    assert_eq!(probe.height, 180);
    let dec = decode_video_frame(&actual_path, 0.2, 320, 180).unwrap();
    let avg_luma: f32 = dec.data.iter().map(|p| p[0] + p[1] + p[2]).sum::<f32>() / (dec.data.len() as f32 * 3.0);
    assert!(avg_luma > 0.02, "exported MP4 frame unexpectedly dark: {avg_luma}");

    let proj_file = tmp.join("pro_project.prismproj");
    save_project_atomic(&sess.project, &proj_file).unwrap();
    let loaded = load_project(&proj_file).unwrap();
    assert_eq!(loaded.version, 2);
    assert!(loaded.roto_layers.contains_key("clp_hero"));
    assert!(loaded.color_nodes.contains_key("clp_hero"));
    assert!(loaded.planar_tracks.contains_key("clp_hero"));
    assert!(loaded.clip_ext.contains_key("clp_hero"));
    assert!(loaded.layer_ext.contains_key("lyr_guide"));

    let _ = std::fs::remove_dir_all(&tmp);
}

fn make_solid_clip(id: &str, name: &str, start_s: f64, dur_s: f64) -> TimelineClip {
    TimelineClip {
        id: id.into(),
        name: name.into(),
        source: ClipSource::ColorGenerator { color: [0.2, 0.5, 0.8, 1.0] },
        timeline_start: Tick::from_seconds(start_s),
        timeline_duration: Tick::from_seconds(dur_s),
        source_in: Tick::ZERO,
        speed: 1.0,
        enabled: true,
        locked: false,
        opacity: 1.0,
        blend_mode: BlendMode::Normal,
        transform: AnimatedTransform::centered_at(640.0, 360.0),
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

#[test]
fn workflow_10_ae_comp_work_area_precomp_align_paint_camera_essential() {
    use prism_engine::builtin_palette_actions;
    use prism_project::v2::{
        CameraSolveData, PaintBrushMode, PaintStroke, PaintStrokePoint, SolvedCameraFrame,
        SolvedFeaturePoint,
    };
    use prism_project::EssentialControl;

    let mut sess = EditorSession::new(Project::new_starter("WF10 AE Comp"), None);
    sess.execute(Command::CreateComposition {
        name: "Motion Sub".into(),
        width: 800,
        height: 600,
        fps: FrameRate::FPS_30,
    })
    .unwrap();
    let cid = sess.project.active_comp_id.clone().unwrap();

    // Add 3 layers for align, distribute, paint, precomp, essential controls
    let mut l1 = make_layer("l1", "Box 1", 100.0, 120.0, LayerKind::Solid { color: [1.0, 0.0, 0.0, 1.0] });
    l1.transform.position.insert_keyframe(prism_math::Keyframe::new(Tick::from_seconds(3.0), Vec3::new(100.0, 120.0, 0.0), InterpType::Linear));
    let l2 = make_layer("l2", "Box 2", 400.0, 200.0, LayerKind::Solid { color: [0.0, 1.0, 0.0, 1.0] });
    let l3 = make_layer("l3", "Box 3", 700.0, 360.0, LayerKind::Solid { color: [0.0, 0.0, 1.0, 1.0] });
    sess.execute(Command::AddLayer { comp_id: cid.clone(), layer: l3 }).unwrap();
    sess.execute(Command::AddLayer { comp_id: cid.clone(), layer: l2 }).unwrap();
    sess.execute(Command::AddLayer { comp_id: cid.clone(), layer: l1 }).unwrap();

    // Work area & TrimCompToWorkArea (2s..6s -> 4s duration, l1 keyframe shifts 3s -> 1s)
    sess.execute(Command::SetWorkArea {
        comp_id: Some(cid.clone()),
        sequence_id: None,
        work_in: Some(Tick::from_seconds(2.0)),
        work_out: Some(Tick::from_seconds(6.0)),
    })
    .unwrap();
    {
        let c = sess.project.find_comp(&cid).unwrap();
        assert_eq!(c.work_in, Some(Tick::from_seconds(2.0)));
        assert_eq!(c.work_out, Some(Tick::from_seconds(6.0)));
    }
    sess.execute(Command::TrimCompToWorkArea { comp_id: cid.clone() }).unwrap();
    {
        let c = sess.project.find_comp(&cid).unwrap();
        assert_eq!(c.duration, Tick::from_seconds(4.0));
        let l1_ref = c.layers.iter().find(|l| l.id == "l1").unwrap();
        assert_eq!(l1_ref.start_offset, Tick::from_seconds(2.0));
        assert_eq!(l1_ref.transform.position.keyframes[0].time, Tick::from_seconds(1.0));
    }

    // Distribute horizontally -> l2 x becomes midpoint (100 + 700) / 2 = 400; move l2 first so it changes
    sess.execute(Command::UpdateLayerTransform {
        comp_id: cid.clone(),
        layer_id: "l2".into(),
        position: Vec3::new(220.0, 200.0, 0.0),
        scale: Vec3::new(100.0, 100.0, 100.0),
        rotation_deg: Vec3::ZERO,
        opacity: 100.0,
    })
    .unwrap();
    sess.execute(Command::DistributeLayers {
        comp_id: cid.clone(),
        layer_ids: vec!["l1".into(), "l2".into(), "l3".into()],
        axis: 0,
    })
    .unwrap();
    {
        let c = sess.project.find_comp(&cid).unwrap();
        let l2_pos = c.layers.iter().find(|l| l.id == "l2").unwrap().transform.position.evaluate(Tick::ZERO);
        assert!((l2_pos.x - 400.0).abs() < 1e-4);
    }

    // Align single layer to center & multi-layer to left
    sess.execute(Command::AlignLayers {
        comp_id: cid.clone(),
        layer_ids: vec!["l2".into()],
        mode: 6,
    })
    .unwrap();
    {
        let c = sess.project.find_comp(&cid).unwrap();
        let l2_pos = c.layers.iter().find(|l| l.id == "l2").unwrap().transform.position.evaluate(Tick::ZERO);
        assert!((l2_pos.x - 400.0).abs() < 1e-4 && (l2_pos.y - 300.0).abs() < 1e-4);
    }
    sess.execute(Command::AlignLayers {
        comp_id: cid.clone(),
        layer_ids: vec!["l1".into(), "l2".into()],
        mode: 0,
    })
    .unwrap();
    {
        let c = sess.project.find_comp(&cid).unwrap();
        let l2_pos = c.layers.iter().find(|l| l.id == "l2").unwrap().transform.position.evaluate(Tick::ZERO);
        assert!((l2_pos.x - 100.0).abs() < 1e-4);
    }

    // Paint strokes + clear
    sess.execute(Command::AddPaintStroke {
        comp_id: cid.clone(),
        layer_id: "l1".into(),
        stroke: PaintStroke {
            id: "ps1".into(),
            mode: PaintBrushMode::Brush,
            points: vec![PaintStrokePoint { pos: [0.2, 0.3], pressure: 0.9 }],
            radius_px: 14.0,
            ..Default::default()
        },
    })
    .unwrap();
    assert_eq!(sess.project.layer_ext["l1"].paint_strokes.len(), 1);
    sess.execute(Command::ClearPaintStrokes { comp_id: cid.clone(), layer_id: "l1".into() }).unwrap();
    assert!(sess.project.layer_ext["l1"].paint_strokes.is_empty());

    // 3D Camera Solve on comp & layer
    let solve = CameraSolveData {
        frames: vec![SolvedCameraFrame { frame_idx: 0, position: [0.0, 0.0, 500.0], rotation_deg: [0.0, 5.0, 0.0], fov_deg: 45.0 }],
        points: vec![SolvedFeaturePoint { id: 1, pos_3d: [10.0, 20.0, 0.0] }],
        avg_reproj_error_px: 0.42,
        focal_length_mm: 35.0,
    };
    sess.execute(Command::SetCameraSolve { comp_id: cid.clone(), layer_id: None, solve: solve.clone() }).unwrap();
    sess.execute(Command::SetCameraSolve { comp_id: cid.clone(), layer_id: Some("l1".into()), solve }).unwrap();
    assert!(sess.project.find_comp(&cid).unwrap().camera_solve.is_some());
    assert!(sess.project.layer_ext["l1"].camera_solve.is_some());

    // Essential Graphics controls upsert & clamped value update
    sess.execute(Command::UpsertEssentialControl {
        comp_id: cid.clone(),
        control: EssentialControl {
            id: "ec_glow".into(),
            label: "Glow Intensity".into(),
            target_layer_id: "l1".into(),
            property_path: "effects.0.intensity".into(),
            min_val: 0.0,
            max_val: 5.0,
            value: 1.5,
        },
    })
    .unwrap();
    sess.execute(Command::UpdateEssentialValue {
        comp_id: cid.clone(),
        control_id: "ec_glow".into(),
        value: 99.0,
    })
    .unwrap();
    assert!((sess.project.find_comp(&cid).unwrap().essential_controls[0].value - 5.0).abs() < 1e-6);

    // Precompose l1 + l2
    let comp_count_before = sess.project.compositions.len();
    sess.execute(Command::PrecomposeLayers {
        comp_id: cid.clone(),
        layer_ids: vec!["l1".into(), "l2".into()],
        new_comp_name: "Precomp Box".into(),
    })
    .unwrap();
    assert_eq!(sess.project.compositions.len(), comp_count_before + 1);
    let parent_comp = sess.project.find_comp(&cid).unwrap();
    assert_eq!(parent_comp.layers.len(), 2); // Precomp + l3
    let precomp_id = match &parent_comp.layers[0].kind {
        LayerKind::Precomp { comp_id } => comp_id.clone(),
        other => panic!("expected Precomp layer, got {other:?}"),
    };
    assert_eq!(sess.project.find_comp(&precomp_id).unwrap().layers.len(), 2);

    // Palette actions check
    let palette_ids: Vec<&str> = builtin_palette_actions().iter().map(|a| a.id).collect();
    for expected in [
        "comp.set_work_in",
        "comp.set_work_out",
        "comp.trim_to_work",
        "layer.precompose",
        "layer.align_center",
        "paint.clear",
        "camera.solve_3d",
        "clip.freeze_frame",
        "audio.loudnorm_14",
        "audio.auto_duck",
        "project.reduce",
    ] {
        assert!(palette_ids.contains(&expected), "missing palette action {expected}");
    }
}

#[test]
fn workflow_11_nle_retime_work_area_audio_markers_reduce_and_session_helpers() {
    use prism_project::Marker;

    let mut sess = EditorSession::new(Project::new_starter("WF11 NLE"), None);
    let seq_id = sess.project.active_sequence_id.clone().unwrap();
    let (v1_id, a1_id) = {
        let s = sess.active_sequence().unwrap();
        let v = s.tracks.iter().find(|t| t.kind == TrackKind::Video).unwrap().id.clone();
        let a = s.tracks.iter().find(|t| t.kind == TrackKind::Audio).unwrap().id.clone();
        (v, a)
    };

    // Add an extra asset that is unused vs one used in sequence
    let used_ast = Arc::make_mut(&mut sess.project).add_solid_asset("UsedSolid", [0.1, 0.2, 0.3, 1.0]);
    let unused_ast = Arc::make_mut(&mut sess.project).add_solid_asset("UnusedSolid", [0.9, 0.1, 0.1, 1.0]);

    let mut c_used = make_solid_clip("c_used", "Used", 0.0, 4.0);
    c_used.source = ClipSource::MediaAsset { asset_id: used_ast.clone() };
    let c_tail = make_solid_clip("c_tail", "Tail", 4.0, 2.0);
    sess.execute(Command::AddTimelineClip { sequence_id: seq_id.clone(), track_id: v1_id.clone(), clip: c_used }).unwrap();
    sess.execute(Command::AddTimelineClip { sequence_id: seq_id.clone(), track_id: v1_id.clone(), clip: c_tail }).unwrap();

    // FreezeFrameClip, TimeStretchClip, SlipClip
    sess.execute(Command::SlipClip {
        sequence_id: seq_id.clone(),
        track_id: v1_id.clone(),
        clip_id: "c_used".into(),
        delta_tick: Tick::from_seconds(0.5),
    })
    .unwrap();
    sess.execute(Command::FreezeFrameClip {
        sequence_id: seq_id.clone(),
        track_id: v1_id.clone(),
        clip_id: "c_used".into(),
        at_tick: Tick::from_seconds(1.5),
    })
    .unwrap();
    {
        let seq = sess.project.find_sequence(&seq_id).unwrap();
        let trk = seq.tracks.iter().find(|t| t.id == v1_id).unwrap();
        let clp = trk.clips.iter().find(|c| c.id == "c_used").unwrap();
        assert_eq!(clp.source_in, Tick::from_seconds(0.5));
        assert_eq!(clp.freeze_frame_tick, Some(Tick::from_seconds(2.0)));
    }

    sess.execute(Command::TimeStretchClip {
        sequence_id: seq_id.clone(),
        track_id: v1_id.clone(),
        clip_id: "c_tail".into(),
        stretch_pct: 200.0,
    })
    .unwrap();
    {
        let seq = sess.project.find_sequence(&seq_id).unwrap();
        let trk = seq.tracks.iter().find(|t| t.id == v1_id).unwrap();
        let clp = trk.clips.iter().find(|c| c.id == "c_tail").unwrap();
        assert!((clp.speed - 0.5).abs() < 1e-6);
        assert_eq!(clp.timeline_duration, Tick::from_seconds(4.0));
    }

    // LiftWorkArea [1s..3s] on c_used [0s..4s] -> splits into [0..1] and [3..4], c_tail stays at 4s
    sess.execute(Command::SetWorkArea {
        comp_id: None,
        sequence_id: Some(seq_id.clone()),
        work_in: Some(Tick::from_seconds(1.0)),
        work_out: Some(Tick::from_seconds(3.0)),
    })
    .unwrap();
    sess.execute(Command::LiftWorkArea { sequence_id: seq_id.clone() }).unwrap();
    {
        let seq = sess.project.find_sequence(&seq_id).unwrap();
        let trk = seq.tracks.iter().find(|t| t.id == v1_id).unwrap();
        let tail = trk.clips.iter().find(|c| c.id == "c_tail").unwrap();
        assert_eq!(tail.timeline_start, Tick::from_seconds(4.0));
    }

    // ExtractWorkArea [3s..4s] -> removes [3..4] and ripples c_tail back to 3s
    sess.execute(Command::SetWorkArea {
        comp_id: None,
        sequence_id: Some(seq_id.clone()),
        work_in: Some(Tick::from_seconds(3.0)),
        work_out: Some(Tick::from_seconds(4.0)),
    })
    .unwrap();
    sess.execute(Command::ExtractWorkArea { sequence_id: seq_id.clone() }).unwrap();
    {
        let seq = sess.project.find_sequence(&seq_id).unwrap();
        let trk = seq.tracks.iter().find(|t| t.id == v1_id).unwrap();
        let tail = trk.clips.iter().find(|c| c.id == "c_tail").unwrap();
        assert_eq!(tail.timeline_start, Tick::from_seconds(3.0));
    }

    // Track Auto Loudnorm & Auto Duck
    sess.execute(Command::ApplyTrackAutoLoudnorm {
        sequence_id: seq_id.clone(),
        track_id: a1_id.clone(),
        target_lufs: -14.0,
    })
    .unwrap();
    sess.execute(Command::ApplyTrackAutoDuck {
        sequence_id: seq_id.clone(),
        track_id: a1_id.clone(),
        threshold_db: -24.0,
        reduction_db: 12.0,
    })
    .unwrap();
    {
        let seq = sess.project.find_sequence(&seq_id).unwrap();
        let a1 = seq.tracks.iter().find(|t| t.id == a1_id).unwrap();
        assert!(a1.audio_fx.iter().any(|f| matches!(f, AudioDspEffect::LoudNorm { target_lufs, .. } if (*target_lufs + 14.0).abs() < 1e-4)));
        assert!(a1.audio_fx.iter().any(|f| matches!(f, AudioDspEffect::AutoDuck { duck_db, .. } if (*duck_db + 12.0).abs() < 1e-4)));
    }

    // Sequence & Clip Markers CRUD + EditorSession helpers
    sess.execute(Command::SetPlayhead(Tick::from_seconds(2.5))).unwrap();
    let mrk_id = sess.add_marker_at_playhead("Chorus Hit", [255, 180, 40]).unwrap();
    sess.execute(Command::AddMarker {
        sequence_id: seq_id.clone(),
        clip_id: Some("c_tail".into()),
        marker: Marker {
            id: "cm_1".into(),
            tick: Tick::from_seconds(0.5),
            label: "Beat".into(),
            color: [40, 200, 255],
            notes: "Sync".into(),
        },
    })
    .unwrap();
    assert_eq!(sess.active_sequence().unwrap().markers.len(), 1);
    assert_eq!(sess.project.clip_ext["c_tail"].clip_markers.len(), 1);
    sess.execute(Command::RemoveMarker {
        sequence_id: seq_id.clone(),
        clip_id: None,
        marker_id: mrk_id,
    })
    .unwrap();
    assert!(sess.active_sequence().unwrap().markers.is_empty());

    // Session work-in/out + freeze + precompose helpers
    sess.viewer_target_override = Some(prism_engine::PreviewTarget::Sequence(seq_id.clone()));
    sess.execute(Command::SetPlayhead(Tick::from_seconds(1.0))).unwrap();
    sess.set_active_work_in_at_playhead().unwrap();
    sess.execute(Command::SetPlayhead(Tick::from_seconds(3.5))).unwrap();
    sess.set_active_work_out_at_playhead().unwrap();
    assert_eq!(sess.active_sequence().unwrap().work_in, Some(Tick::from_seconds(1.0)));
    assert_eq!(sess.active_sequence().unwrap().work_out, Some(Tick::from_seconds(3.5)));

    sess.selected_clip = Some((v1_id.clone(), "c_tail".into()));
    sess.freeze_selected_clip_at_playhead().unwrap();
    assert!(sess.active_sequence().unwrap().tracks.iter().find(|t| t.id == v1_id).unwrap().clips.iter().find(|c| c.id == "c_tail").unwrap().freeze_frame_tick.is_some());

    // ConsolidateUnusedMedia & ReduceProject
    sess.execute(Command::ConsolidateUnusedMedia).unwrap();
    assert!(sess.project.find_asset(&used_ast).is_some());
    assert!(sess.project.find_asset(&unused_ast).is_none());

    sess.execute(Command::CreateSequence {
        name: "Extra Seq".into(),
        width: 640,
        height: 360,
        fps: FrameRate::FPS_30,
    })
    .unwrap();
    assert_eq!(sess.project.sequences.len(), 2);
    sess.execute(Command::ReduceProject {
        keep_seq_ids: vec![seq_id.clone()],
        keep_comp_ids: Vec::new(),
    })
    .unwrap();
    assert_eq!(sess.project.sequences.len(), 1);
    assert_eq!(sess.project.sequences[0].id, seq_id);
    assert!(sess.project.compositions.is_empty());
}

