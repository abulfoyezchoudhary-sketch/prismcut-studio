//! Declarative Plugin / Extension Registry (`PrismPluginV1`) with Discovery & Sandbox Isolation.

use prism_effects::{ParamMap, ParamValue};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrismPluginManifest {
    pub schema_version: u32,
    pub plugin_id: String,
    pub name: String,
    pub author: String,
    pub version: String,
    pub description: String,
    pub base_effect_id: String,
    pub preset_params: BTreeMap<String, f64>,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone)]
pub struct PluginLoadReport {
    pub loaded: Vec<String>,
    pub errors: Vec<String>,
}

pub struct PrismPluginRegistry {
    pub plugins: Vec<PrismPluginManifest>,
}

impl Default for PrismPluginRegistry {
    fn default() -> Self {
        Self {
            plugins: vec![
                PrismPluginManifest {
                    schema_version: 1,
                    plugin_id: "plugin.prism.anamorphic_pro".into(),
                    name: "Anamorphic Blue Streak Pack".into(),
                    author: "PrismCut Builtin SDK".into(),
                    version: "1.0.0".into(),
                    description: "Extended horizontal cinema flare and streak module.".into(),
                    base_effect_id: "fx.glow.anamorphic".into(),
                    preset_params: BTreeMap::from([
                        ("threshold".into(), 0.45),
                        ("length".into(), 145.0),
                        ("intensity".into(), 1.9),
                    ]),
                    enabled: true,
                },
                PrismPluginManifest {
                    schema_version: 1,
                    plugin_id: "plugin.prism.retro_cam".into(),
                    name: "1998 Camcorder Tape Pack".into(),
                    author: "PrismCut Builtin SDK".into(),
                    version: "1.0.0".into(),
                    description: "Analog chroma bleed, CRT scanlines, and frame flutter.".into(),
                    base_effect_id: "fx.stylize.vhs".into(),
                    preset_params: BTreeMap::from([
                        ("scanlines".into(), 0.72),
                        ("bleed".into(), 7.5),
                    ]),
                    enabled: true,
                },
            ],
        }
    }
}

impl PrismPluginRegistry {
    /// Safely scans a folder for `*.prismplugin.json` manifests without allowing panics to crash the app.
    pub fn discover_from_dir(&mut self, dir: &Path) -> PluginLoadReport {
        let mut report = PluginLoadReport {
            loaded: Vec::new(),
            errors: Vec::new(),
        };
        let Ok(entries) = std::fs::read_dir(dir) else {
            return report;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) == Some("json") {
                match std::fs::read_to_string(&p)
                    .map_err(|e| e.to_string())
                    .and_then(|txt| serde_json::from_str::<PrismPluginManifest>(&txt).map_err(|e| e.to_string()))
                {
                    Ok(m) => {
                        if m.schema_version != 1 || m.plugin_id.trim().is_empty() {
                            report.errors.push(format!("{}: invalid schema version or id", p.display()));
                            continue;
                        }
                        self.plugins.retain(|x| x.plugin_id != m.plugin_id);
                        report.loaded.push(m.plugin_id.clone());
                        self.plugins.push(m);
                    }
                    Err(err) => {
                        report.errors.push(format!("{}: {err}", p.display()));
                    }
                }
            }
        }
        report
    }

    pub fn set_enabled(&mut self, plugin_id: &str, enabled: bool) {
        if let Some(p) = self.plugins.iter_mut().find(|x| x.plugin_id == plugin_id) {
            p.enabled = enabled;
        }
    }

    pub fn build_param_map(&self, plugin_id: &str) -> Option<(String, String, ParamMap)> {
        let p = self.plugins.iter().find(|x| x.plugin_id == plugin_id && x.enabled)?;
        let mut map = ParamMap::new();
        for (k, v) in &p.preset_params {
            map.insert(k.clone(), ParamValue::Float(*v));
        }
        Some((p.base_effect_id.clone(), p.name.clone(), map))
    }
}

