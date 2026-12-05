//! Native OS File Dialog Wrapper (Zero extra external crate downloads, offline-clean).
//! On Windows uses PowerShell STA `System.Windows.Forms.OpenFileDialog` / `SaveFileDialog`.

use std::path::PathBuf;
use std::process::Command;

#[derive(Default)]
pub struct FileDialog {
    filters: Vec<(String, Vec<String>)>,
    default_name: Option<String>,
}

impl FileDialog {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_filter(mut self, name: &str, exts: &[&str]) -> Self {
        self.filters.push((
            name.to_string(),
            exts.iter().map(|s| s.to_string()).collect(),
        ));
        self
    }

    pub fn set_file_name(mut self, name: impl Into<String>) -> Self {
        self.default_name = Some(name.into());
        self
    }

    fn build_filter_string(&self) -> String {
        if self.filters.is_empty() {
            return "All Files (*.*)|*.*".to_string();
        }
        let mut parts = Vec::new();
        for (name, exts) in &self.filters {
            let pat = exts
                .iter()
                .map(|e| format!("*.{}", e.trim_start_matches('.')))
                .collect::<Vec<_>>()
                .join(";");
            parts.push(format!("{name} ({pat})|{pat}"));
        }
        parts.push("All Files (*.*)|*.*".to_string());
        parts.join("|")
    }

    pub fn pick_file(self) -> Option<PathBuf> {
        let filter = self.build_filter_string().replace('\'', "''");
        let script = format!(
            "Add-Type -AssemblyName System.Windows.Forms; \
             $d = New-Object System.Windows.Forms.OpenFileDialog; \
             $d.Filter = '{filter}'; \
             if ($d.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {{ Write-Output $d.FileName }}"
        );
        run_ps_dialog(&script).into_iter().next()
    }

    pub fn pick_files(self) -> Option<Vec<PathBuf>> {
        let filter = self.build_filter_string().replace('\'', "''");
        let script = format!(
            "Add-Type -AssemblyName System.Windows.Forms; \
             $d = New-Object System.Windows.Forms.OpenFileDialog; \
             $d.Multiselect = $true; \
             $d.Filter = '{filter}'; \
             if ($d.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {{ $d.FileNames | ForEach-Object {{ Write-Output $_ }} }}"
        );
        let list = run_ps_dialog(&script);
        if list.is_empty() { None } else { Some(list) }
    }

    pub fn save_file(self) -> Option<PathBuf> {
        let filter = self.build_filter_string().replace('\'', "''");
        let fname = self.default_name.unwrap_or_default().replace('\'', "''");
        let script = format!(
            "Add-Type -AssemblyName System.Windows.Forms; \
             $d = New-Object System.Windows.Forms.SaveFileDialog; \
             $d.Filter = '{filter}'; \
             $d.FileName = '{fname}'; \
             if ($d.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {{ Write-Output $d.FileName }}"
        );
        run_ps_dialog(&script).into_iter().next()
    }
}

fn run_ps_dialog(script: &str) -> Vec<PathBuf> {
    if !cfg!(windows) {
        return Vec::new();
    }
    let Ok(out) = Command::new("powershell")
        .args(["-NoProfile", "-STA", "-Command", script])
        .output()
    else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(PathBuf::from)
        .collect()
}

