//! Modular Workstation Panels (`prism_app`).

pub mod color_audio_export;
pub mod effects_browser;
pub mod home_media;
pub mod node_editor;
pub mod timeline;
pub mod viewer;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DockPanelId {
    Home,
    MediaBins,
    SourceMonitor,
    PreviewMonitor,
    Timeline,
    MotionGraph,
    EffectsBrowser,
    Inspector,
    NodeGraph,
    Scene3DControls,
    ColorWheels,
    Scopes,
    AudioMixer,
    ExportDeliver,
}

impl DockPanelId {
    pub fn title(self) -> &'static str {
        match self {
            Self::Home => "Welcome & Projects",
            Self::MediaBins => "Media Bins",
            Self::SourceMonitor => "Source Monitor",
            Self::PreviewMonitor => "Program Monitor",
            Self::Timeline => "Timeline / Layers",
            Self::MotionGraph => "Graph Editor & Tracking",
            Self::EffectsBrowser => "Effects & Presets",
            Self::Inspector => "Effect & Layer Controls",
            Self::NodeGraph => "VFX Node Compositor",
            Self::Scene3DControls => "3D Camera & Lights",
            Self::ColorWheels => "Color Wheels & Curves",
            Self::Scopes => "Video Scopes",
            Self::AudioMixer => "Audio Mixer",
            Self::ExportDeliver => "Deliver / Export Queue",
        }
    }
}

