use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let assets_dir = manifest_dir.join("..").join("..").join("crates").join("prism_app").join("assets");
    let rc_path = assets_dir.join("prismcut.rc");
    println!("cargo:rerun-if-changed={}", rc_path.display());

    if !std::env::var("TARGET").unwrap_or_default().contains("windows") || !rc_path.exists() {
        return;
    }

    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    for cand in [
        "x86_64-w64-mingw32-windres",
        "windres",
        r"F:\tools\w64devkit\bin\x86_64-w64-mingw32-windres.exe",
    ] {
        let ok = if cand.contains('\\') {
            Path::new(cand).exists()
        } else {
            Command::new(cand).arg("--version").output().is_ok()
        };
        if ok {
            let obj = out_dir.join("setup_res.o");
            if let Ok(st) = Command::new(cand)
                .args([
                    "-I",
                    assets_dir.to_string_lossy().as_ref(),
                    "-i",
                    rc_path.to_string_lossy().as_ref(),
                    "-o",
                    obj.to_string_lossy().as_ref(),
                    "--target=pe-x86-64",
                ])
                .status()
            {
                if st.success() && obj.exists() {
                    println!("cargo:rustc-link-arg={}", obj.display());
                    break;
                }
            }
        }
    }
}

