use std::ffi::OsStr;
use std::os::windows::ffi::OsStrExt;
use std::path::{Component, Path, PathBuf};
use std::process::Command;

pub const PACKAGE_MAGIC: &[u8; 10] = b"PRISMPKGV1";
pub const TRAILER_LEN: usize = 8 + 8 + 10;
pub const UNINSTALL_REG_KEY: &str =
    r"HKCU\Software\Microsoft\Windows\CurrentVersion\Uninstall\PrismCutStudio";

#[link(name = "user32")]
extern "system" {
    fn MessageBoxW(hwnd: usize, text: *const u16, caption: *const u16, utype: u32) -> i32;
}

pub fn msg_box(caption: &str, text: &str, flags: u32) -> i32 {
    let wtext: Vec<u16> = OsStr::new(text).encode_wide().chain(Some(0)).collect();
    let wcap: Vec<u16> = OsStr::new(caption).encode_wide().chain(Some(0)).collect();
    unsafe { MessageBoxW(0, wtext.as_ptr(), wcap.as_ptr(), flags) }
}

pub fn default_install_dir() -> PathBuf {
    let base = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(r"C:\Program Files"));
    base.join("Programs").join("PrismCutStudio")
}

pub fn start_menu_lnk_path() -> Option<PathBuf> {
    std::env::var_os("APPDATA").map(|a| {
        PathBuf::from(a)
            .join("Microsoft")
            .join("Windows")
            .join("Start Menu")
            .join("Programs")
            .join("PrismCut Studio.lnk")
    })
}

pub fn desktop_lnk_path() -> Option<PathBuf> {
    std::env::var_os("USERPROFILE").map(|u| PathBuf::from(u).join("Desktop").join("PrismCut Studio.lnk"))
}

pub fn sanitize_rel_path(rel: &str) -> Result<PathBuf, String> {
    if rel.is_empty() || rel.contains('\0') || rel.contains(':') {
        return Err(format!("unsafe archive path: {rel}"));
    }
    let p = Path::new(rel);
    let mut clean = PathBuf::new();
    for comp in p.components() {
        match comp {
            Component::Normal(s) => clean.push(s),
            _ => return Err(format!("invalid path traversal component in: {rel}")),
        }
    }
    if clean.as_os_str().is_empty() {
        return Err("empty relative path".into());
    }
    Ok(clean)
}

pub fn reg_add(key: &str, name: Option<&str>, ty: &str, val: &str) {
    let mut cmd = Command::new("reg.exe");
    cmd.arg("add").arg(key);
    match name {
        Some(n) => {
            cmd.arg("/v").arg(n);
        }
        None => {
            cmd.arg("/ve");
        }
    }
    let _ = cmd.args(["/t", ty, "/d", val, "/f"]).output();
}

pub fn reg_delete_tree(key: &str) {
    let _ = Command::new("reg.exe")
        .args(["delete", key, "/f"])
        .output();
}

pub fn create_shortcut(lnk_path: &Path, target_exe: &Path, work_dir: &Path, desc: &str) {
    if let Some(p) = lnk_path.parent() {
        let _ = std::fs::create_dir_all(p);
    }
    let esc = |s: &str| s.replace('\'', "''");
    let script = format!(
        "$s=(New-Object -ComObject WScript.Shell).CreateShortcut('{}');\
         $s.TargetPath='{}';\
         $s.WorkingDirectory='{}';\
         $s.IconLocation='{},0';\
         $s.Description='{}';\
         $s.Save()",
        esc(&lnk_path.to_string_lossy()),
        esc(&target_exe.to_string_lossy()),
        esc(&work_dir.to_string_lossy()),
        esc(&target_exe.to_string_lossy()),
        esc(desc),
    );
    let _ = Command::new("powershell.exe")
        .args(["-NoProfile", "-WindowStyle", "Hidden", "-Command", &script])
        .output();
}

pub fn register_installation(install_dir: &Path, total_bytes: u64) {
    let main_exe = install_dir.join("PrismCutStudio.exe");
    let uninst_exe = install_dir.join("Uninstall.exe");
    let size_kb = (total_bytes / 1024).max(1).to_string();

    reg_add(UNINSTALL_REG_KEY, Some("DisplayName"), "REG_SZ", "PrismCut Studio");
    reg_add(UNINSTALL_REG_KEY, Some("DisplayVersion"), "REG_SZ", "0.2.0");
    reg_add(UNINSTALL_REG_KEY, Some("Publisher"), "REG_SZ", "RivalogStudio");
    reg_add(UNINSTALL_REG_KEY, Some("InstallLocation"), "REG_SZ", &install_dir.to_string_lossy());
    reg_add(UNINSTALL_REG_KEY, Some("DisplayIcon"), "REG_SZ", &format!("{},0", main_exe.display()));
    reg_add(UNINSTALL_REG_KEY, Some("EstimatedSize"), "REG_DWORD", &size_kb);
    reg_add(UNINSTALL_REG_KEY, Some("NoModify"), "REG_DWORD", "1");
    reg_add(UNINSTALL_REG_KEY, Some("NoRepair"), "REG_DWORD", "1");
    reg_add(UNINSTALL_REG_KEY, Some("UninstallString"), "REG_SZ", &format!("\"{}\"", uninst_exe.display()));
    reg_add(UNINSTALL_REG_KEY, Some("QuietUninstallString"), "REG_SZ", &format!("\"{}\" --silent", uninst_exe.display()));

    // Register .prismproj file association cleanly in HKCU
    reg_add(r"HKCU\Software\Classes\.prismproj", None, "REG_SZ", "PrismCutStudio.Project");
    reg_add(r"HKCU\Software\Classes\PrismCutStudio.Project", None, "REG_SZ", "PrismCut Studio Project");
    reg_add(
        r"HKCU\Software\Classes\PrismCutStudio.Project\DefaultIcon",
        None,
        "REG_SZ",
        &format!("{},0", main_exe.display()),
    );
    reg_add(
        r"HKCU\Software\Classes\PrismCutStudio.Project\shell\open\command",
        None,
        "REG_SZ",
        &format!("\"{}\" \"%1\"", main_exe.display()),
    );

    if let Some(lnk) = start_menu_lnk_path() {
        create_shortcut(&lnk, &main_exe, install_dir, "PrismCut Studio Video & VFX Workstation");
    }
}

pub fn unregister_installation() {
    reg_delete_tree(UNINSTALL_REG_KEY);
    reg_delete_tree(r"HKCU\Software\Classes\.prismproj");
    reg_delete_tree(r"HKCU\Software\Classes\PrismCutStudio.Project");
    if let Some(lnk) = start_menu_lnk_path() {
        let _ = std::fs::remove_file(lnk);
    }
    if let Some(lnk) = desktop_lnk_path() {
        let _ = std::fs::remove_file(lnk);
    }
}
