use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=assets/prismcut.rc");
    println!("cargo:rerun-if-changed=assets/prismcut.ico");

    let target = std::env::var("TARGET").unwrap_or_default();
    if !target.contains("windows") {
        return;
    }

    let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let rc_path = manifest_dir.join("assets").join("prismcut.rc");
    if !rc_path.exists() {
        return;
    }

    let windres_candidates = [
        "x86_64-w64-mingw32-windres",
        "windres",
        r"F:\tools\w64devkit\bin\x86_64-w64-mingw32-windres.exe",
        r"F:\tools\w64devkit\bin\windres.exe",
    ];
    let mut windres_bin: Option<String> = None;
    for cand in &windres_candidates {
        if cand.contains('\\') || cand.contains('/') {
            if Path::new(cand).exists() {
                windres_bin = Some((*cand).to_string());
                break;
            }
        } else if Command::new(cand).arg("--version").output().is_ok() {
            windres_bin = Some((*cand).to_string());
            break;
        }
    }

    if let Some(bin) = windres_bin {
        let obj_path = out_dir.join("prismcut_res.o");
        let status = Command::new(&bin)
            .args([
                "-I",
                manifest_dir.join("assets").to_string_lossy().as_ref(),
                "-i",
                rc_path.to_string_lossy().as_ref(),
                "-o",
                obj_path.to_string_lossy().as_ref(),
                "--target=pe-x86-64",
            ])
            .status();
        if matches!(status, Ok(s) if s.success()) && obj_path.exists() {
            println!("cargo:rustc-link-arg={}", obj_path.display());
        }
    }
}

