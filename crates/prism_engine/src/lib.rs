//! PrismCut Studio Session, Undo/Redo, Command Architecture, Media Cache,
//! Background Preview/Import/Export Workers, Onboarding, and Plugin Registry.

pub mod commands;
pub mod media_cache;
pub mod plugins;
pub mod session;
pub mod tutorial;
pub mod workers;

pub use commands::{builtin_palette_actions, Command, EffectTarget, PaletteAction};
pub use media_cache::SharedMediaCache;
pub use plugins::{PrismPluginManifest, PrismPluginRegistry};
pub use session::{EditorSession, WorkspaceLayoutPrefs, WorkspaceMode, WorkspaceTab};
pub use tutorial::{OnboardingState, ONBOARDING_STEPS};
pub use workers::{
    execute_export_job_blocking, strip_fx_and_grade, PreviewTarget, WorkerEvent, WorkerHub,
};

#[cfg(test)]
mod tests {
    use super::*;
    use prism_media::{available_ffmpeg_encoders, decode_video_frame};
    use prism_project::{ExportTarget, Project, RenderJob};
    use prism_time::Tick;
    use std::sync::atomic::AtomicBool;

    #[test]
    fn session_undo_redo_and_autosave_recovery_work() {
        let tmp = std::env::temp_dir().join("prismcut_engine_undo_test");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let proj_path = tmp.join("demo.prismproj");

        let mut sess = EditorSession::new(Project::new_starter("Undo Test"), None);
        sess.save_project_to(&proj_path).unwrap();
        assert!(!sess.dirty);

        // Execute split or ripple or enqueue job and undo/redo it
        let job = RenderJob::from_preset(
            "j1".into(),
            &RenderJob::delivery_presets()[2],
            ExportTarget::Sequence {
                sequence_id: sess.project.active_sequence_id.clone().unwrap(),
            },
            tmp.join("out.mp4"),
        );
        sess.execute(Command::EnqueueRenderJob(job)).unwrap();
        assert_eq!(sess.project.render_queue.len(), 1);
        assert!(sess.dirty);

        assert!(sess.undo());
        assert_eq!(sess.project.render_queue.len(), 0);
        assert!(sess.redo());
        assert_eq!(sess.project.render_queue.len(), 1);

        // Simulate autosave recovery newer than disk file
        std::thread::sleep(std::time::Duration::from_millis(40));
        let auto = prism_project::autosave_path_for(&proj_path);
        prism_project::save_project_atomic(&sess.project, &auto).unwrap();
        assert!(prism_project::check_autosave_newer(&proj_path).is_some());

        let mut sess2 = EditorSession::new(Project::new_starter("Empty"), None);
        sess2.open_project_from(&proj_path, true).unwrap();
        assert_eq!(sess2.project.render_queue.len(), 1);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn headless_mp4_export_renders_and_validates_with_ffprobe() {
        if available_ffmpeg_encoders().is_empty() {
            return;
        }
        let tmp = std::env::temp_dir().join("prismcut_engine_export_test");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let out_mp4 = tmp.join("rendered.mp4");

        let mut proj = Project::new_starter("Export Test");
        // Keep test fast (0.5s at 15fps = 8 frames, 320x180)
        if let Some(seq) = proj.sequences.first_mut() {
            seq.duration = Tick::from_seconds(0.5);
        }
        let mut job = RenderJob::from_preset(
            "job_mp4".into(),
            &RenderJob::delivery_presets()[2],
            ExportTarget::Sequence {
                sequence_id: proj.active_sequence_id.clone().unwrap(),
            },
            out_mp4.clone(),
        );
        job.width = 320;
        job.height = 180;
        job.fps = prism_time::FrameRate { num: 15, den: 1, drop_frame: false };

        let cache = SharedMediaCache::new(32);
        cache.sync_from_assets(&proj.assets);
        let cancel = AtomicBool::new(false);
        let mut last_frame = 0u32;
        let (actual_path, probe_opt) =
            execute_export_job_blocking(&proj, &job, &cache, None, &cancel, |f, _tot| {
                last_frame = f;
            })
            .expect("FFmpeg export should succeed");

        assert!(last_frame >= 7);
        assert!(actual_path.exists());
        let probe = probe_opt.expect("ffprobe must validate generated mp4");
        assert_eq!(probe.width, 320);
        assert_eq!(probe.height, 180);
        assert!(probe.duration_sec > 0.3);

        // Decode frame back to confirm readable video pixels
        let dec = decode_video_frame(&actual_path, 0.2, 320, 180).unwrap();
        assert_eq!(dec.width, 320);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn plugin_discovery_handles_valid_and_corrupt_manifests_safely() {
        let tmp = std::env::temp_dir().join("prismcut_plugin_test");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        std::fs::write(tmp.join("bad.json"), "{ not valid json !!!").unwrap();
        let valid = PrismPluginManifest {
            schema_version: 1,
            plugin_id: "plugin.custom.test".into(),
            name: "Custom Test Glow".into(),
            author: "QA".into(),
            version: "1.0.0".into(),
            description: "Custom glow".into(),
            base_effect_id: "fx.glow.deep".into(),
            preset_params: Default::default(),
            enabled: true,
        };
        std::fs::write(tmp.join("ok.json"), serde_json::to_string(&valid).unwrap()).unwrap();

        let mut reg = PrismPluginRegistry::default();
        let rep = reg.discover_from_dir(&tmp);
        assert_eq!(rep.loaded, vec!["plugin.custom.test"]);
        assert_eq!(rep.errors.len(), 1);
        assert!(reg.build_param_map("plugin.custom.test").is_some());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn lock_enforcement_3point_edit_and_coalesced_undo_work() {
        use prism_project::v2::{RotoBrushKind, RotoStroke};
        use prism_project::{ClipSource, TrackKind};

        let mut sess = EditorSession::new(Project::new_starter("EngineV2"), None);
        let sid = sess.project.active_sequence_id.clone().unwrap();
        let (v1_id, orig_clip) = {
            let seq = sess.project.find_sequence(&sid).unwrap();
            let trk = seq.tracks.iter().find(|t| t.kind == TrackKind::Video && !t.clips.is_empty()).unwrap();
            (trk.id.clone(), trk.clips[0].clone())
        };

        // 1. Track lock rejects clip trim/split/insert
        sess.execute(Command::SetTrackLocked { sequence_id: sid.clone(), track_id: v1_id.clone(), locked: true }).unwrap();
        let err = sess.execute(Command::SplitClipAt {
            sequence_id: sid.clone(),
            track_id: v1_id.clone(),
            clip_id: orig_clip.id.clone(),
            split_tick: Tick::from_seconds(1.0),
        });
        assert!(err.is_err());

        // Unlock & perform 3-point InsertClipAt + OverwriteClipAt
        sess.execute(Command::SetTrackLocked { sequence_id: sid.clone(), track_id: v1_id.clone(), locked: false }).unwrap();
        let mut c_ins = orig_clip.clone();
        c_ins.id = "clp_ins".into();
        c_ins.timeline_start = Tick::from_seconds(0.5);
        c_ins.timeline_duration = Tick::from_seconds(1.0);
        c_ins.source = ClipSource::ColorGenerator { color: [0.9, 0.2, 0.1, 1.0] };
        sess.execute(Command::InsertClipAt { sequence_id: sid.clone(), track_id: v1_id.clone(), clip: c_ins }).unwrap();
        assert!(sess.project.find_sequence(&sid).unwrap().tracks.iter().find(|t| t.id == v1_id).unwrap().clips.len() >= 2);

        // 2. Coalesced UndoTransaction collapses 5 roto brush strokes into ONE undo step
        let cid = sess.project.active_comp_id.clone().unwrap();
        let lid = sess.project.find_comp(&cid).unwrap().layers[0].id.clone();
        sess.begin_transaction("Paint Roto Mask");
        for i in 0..5 {
            sess.execute(Command::AddRotoStroke {
                target_id: lid.clone(),
                stroke: RotoStroke {
                    id: format!("rs_{i}"),
                    kind: RotoBrushKind::Foreground,
                    frame_tick: Tick::ZERO,
                    radius_px: 8.0,
                    points: vec![[0.4 + i as f32 * 0.02, 0.5]],
                },
            }).unwrap();
        }
        sess.commit_transaction();
        assert_eq!(sess.project.roto_layers.get(&lid).unwrap().strokes.len(), 5);
        assert!(sess.undo());
        assert!(sess.project.roto_layers.get(&lid).is_none());
    }
}

