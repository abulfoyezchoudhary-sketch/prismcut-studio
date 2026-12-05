use crate::model::{ColorGrade, Project, PROJECT_FORMAT_VERSION};
use crate::v2::TrackExt;
use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ProjectIoError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("unsupported project format version {0} (max supported {1})")]
    UnsupportedVersion(u32, u32),
}

/// Summary report returned after packaging a project with all referenced media ("Collect Files").
#[derive(Debug, Clone)]
pub struct ProjectPackageReport {
    pub project_file: PathBuf,
    pub copied_files: Vec<PathBuf>,
    pub missing_files: Vec<PathBuf>,
}

pub fn autosave_path_for(project_path: &Path) -> PathBuf {
    let file_name = project_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("project.prismproj");
    project_path.with_file_name(format!(".{file_name}.autosave"))
}

fn backup_path_for(path: &Path, slot: u8) -> PathBuf {
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("project.prismproj");
    path.with_file_name(format!("{file_name}.bak.{slot}"))
}

fn save_atomic_core(project: &Project, path: &Path, rotate_backups: bool) -> Result<(), ProjectIoError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    if rotate_backups && path.exists() {
        let bak1 = backup_path_for(path, 1);
        let bak2 = backup_path_for(path, 2);
        if bak1.exists() {
            let _ = fs::copy(&bak1, &bak2);
        }
        let _ = fs::copy(path, &bak1);
    }

    let pid = std::process::id();
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("project.prismproj");
    let tmp_path = path.with_file_name(format!(".{file_name}.{pid}.tmp"));
    let json = serde_json::to_string_pretty(project)?;
    {
        let mut file = File::create(&tmp_path)?;
        file.write_all(json.as_bytes())?;
        file.sync_all()?;
    }

    // Atomic replacement (`MoveFileExW` MOVEFILE_REPLACE_EXISTING on Windows / `rename(2)` on POSIX).
    // Never delete `path` before renaming so a crash never leaves the user with zero project files.
    if let Err(err) = fs::rename(&tmp_path, path) {
        std::thread::sleep(std::time::Duration::from_millis(8));
        if let Err(retry_err) = fs::rename(&tmp_path, path) {
            let _ = fs::remove_file(&tmp_path);
            let _ = err;
            return Err(ProjectIoError::Io(retry_err));
        }
    }
    Ok(())
}

/// Atomically writes `project` to `path` via temp-file + `sync_all` + atomic rename,
/// rotating `.bak.1` / `.bak.2` snapshots beforehand if `path` already exists.
pub fn save_project_atomic(project: &Project, path: &Path) -> Result<(), ProjectIoError> {
    save_atomic_core(project, path, true)
}

/// Atomically writes a crash-recovery autosave companion file for `project_path`.
pub fn write_autosave(project: &Project, project_path: &Path) -> Result<PathBuf, ProjectIoError> {
    let auto = autosave_path_for(project_path);
    save_atomic_core(project, &auto, false)?;
    Ok(auto)
}

fn migrate_v1_grade_wheels(grade: &mut ColorGrade) {
    // v1 stored ColorWheelGrade default gamma as [1.0; 4] instead of 0.0-centered offset [0.0; 4].
    if grade
        .wheels
        .gamma
        .iter()
        .all(|&v| (v - 1.0).abs() < 1e-5)
    {
        grade.wheels.gamma = [0.0; 4];
    }
    for saved in &mut grade.saved_versions {
        if saved.wheels.gamma.iter().all(|&v| (v - 1.0).abs() < 1e-5) {
            saved.wheels.gamma = [0.0; 4];
        }
    }
}

/// Upgrades a loaded version-1 project document in-memory to `PROJECT_FORMAT_VERSION` (v2).
pub fn migrate_v1_to_v2(project: &mut Project) {
    if project.version >= PROJECT_FORMAT_VERSION {
        return;
    }
    for seq in &mut project.sequences {
        for trk in &mut seq.tracks {
            project
                .track_ext
                .entry(trk.id.clone())
                .or_insert_with(|| TrackExt {
                    bus_id: trk.bus_id.clone(),
                    ..Default::default()
                });
            for clip in &mut trk.clips {
                migrate_v1_grade_wheels(&mut clip.grade);
            }
        }
    }
    for comp in &mut project.compositions {
        for layer in &mut comp.layers {
            migrate_v1_grade_wheels(&mut layer.grade);
        }
    }
    project.version = PROJECT_FORMAT_VERSION;
}

pub fn load_project(path: &Path) -> Result<Project, ProjectIoError> {
    let raw = fs::read_to_string(path)?;
    let mut project: Project = serde_json::from_str(&raw)?;
    if project.version > PROJECT_FORMAT_VERSION {
        return Err(ProjectIoError::UnsupportedVersion(
            project.version,
            PROJECT_FORMAT_VERSION,
        ));
    }
    if project.version < PROJECT_FORMAT_VERSION {
        migrate_v1_to_v2(&mut project);
    }
    let base_dir = path.parent();
    project.refresh_media_status(base_dir);
    Ok(project)
}

/// Collects `project` and all referenced local media, proxy, and LUT files into `dest_dir`
/// (`dest_dir/media/...` + rewritten portable `.prismproj`).
pub fn collect_project_package(
    project: &Project,
    dest_dir: &Path,
) -> Result<ProjectPackageReport, ProjectIoError> {
    let media_dir = dest_dir.join("media");
    fs::create_dir_all(&media_dir)?;

    let mut packaged = project.clone();
    let mut copied_files = Vec::new();
    let mut missing_files = Vec::new();
    let mut used_names = BTreeSet::new();

    let mut copy_unique = |src: &Path, tag: &str| -> Result<Option<PathBuf>, ProjectIoError> {
        if !src.exists() {
            return Ok(None);
        }
        let base_name = src
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("asset.bin");
        let mut candidate = if tag.is_empty() {
            base_name.to_string()
        } else {
            format!("{tag}_{base_name}")
        };
        let mut suffix = 1usize;
        while used_names.contains(&candidate) {
            candidate = format!("{suffix}_{base_name}");
            suffix += 1;
        }
        used_names.insert(candidate.clone());
        let dst = media_dir.join(&candidate);
        fs::copy(src, &dst)?;
        copied_files.push(dst);
        Ok(Some(PathBuf::from("media").join(candidate)))
    };

    for asset in &mut packaged.assets {
        if asset.path.as_os_str().is_empty() {
            continue;
        }
        if let Some(rel) = copy_unique(&asset.path, "")? {
            asset.path = rel;
        } else {
            missing_files.push(asset.path.clone());
        }
        if let Some(proxy) = asset.proxy_path.clone() {
            if let Some(rel_p) = copy_unique(&proxy, "proxy")? {
                asset.proxy_path = Some(rel_p);
            }
        }
    }
    for ext in packaged.media_ext.values_mut() {
        if let Some(lut) = ext.lut_path.clone() {
            if let Some(rel_l) = copy_unique(&lut, "lut")? {
                ext.lut_path = Some(rel_l);
            }
        }
        if let Some(proxy) = ext.proxy_path.clone() {
            if let Some(rel_p) = copy_unique(&proxy, "proxy_ext")? {
                ext.proxy_path = Some(rel_p);
            }
        }
    }

    let safe_name: String = packaged
        .name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .collect();
    let proj_file = dest_dir.join(format!("{}.prismproj", safe_name.trim_matches('_')));
    packaged.refresh_media_status(Some(dest_dir));
    save_project_atomic(&packaged, &proj_file)?;

    Ok(ProjectPackageReport {
        project_file: proj_file,
        copied_files,
        missing_files,
    })
}

/// Returns `Some(autosave_path)` if a newer autosave recovery file exists on disk.
pub fn check_autosave_newer(project_path: &Path) -> Option<PathBuf> {
    let auto = autosave_path_for(project_path);
    if !auto.exists() {
        return None;
    }
    let auto_mod = fs::metadata(&auto).ok()?.modified().ok()?;
    match fs::metadata(project_path).and_then(|m| m.modified()) {
        Ok(proj_mod) => (auto_mod > proj_mod).then_some(auto),
        Err(_) => Some(auto),
    }
}

