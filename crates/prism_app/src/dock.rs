//! Dockable Multi-Workspace Layout (`egui_dock 0.23`) for all 10 Integrated Workspaces.

use crate::panels::color_audio_export::{
    draw_3d_scene_controls, draw_audio_mixer, draw_color_page, draw_export_deliver_page,
    draw_scopes_panel, ColorAudioExportState,
};
use crate::panels::effects_browser::{draw_effects_browser, draw_inspector_panel, EffectsBrowserState};
use crate::panels::home_media::{draw_home_workspace, draw_media_bins, HomeMediaState};
use crate::panels::node_editor::{draw_node_graph_editor, NodeEditorState};
use crate::panels::timeline::{draw_motion_graph_panel, draw_timeline_or_layers, TimelineState};
use crate::panels::viewer::{draw_preview_monitor, draw_source_monitor, ViewerState};
use crate::panels::DockPanelId;
use egui::{Ui, WidgetText};
use egui_dock::{DockArea, DockState, NodeIndex, Style, TabViewer};
use prism_engine::{EditorSession, WorkspaceTab};
use std::collections::BTreeMap;

#[derive(Default)]
pub struct PanelStates {
    pub viewer: ViewerState,
    pub home_media: HomeMediaState,
    pub timeline: TimelineState,
    pub effects: EffectsBrowserState,
    pub nodes: NodeEditorState,
    pub color_export: ColorAudioExportState,
}

pub struct PrismDockManager {
    pub layouts: BTreeMap<WorkspaceTab, DockState<DockPanelId>>,
}

impl Default for PrismDockManager {
    fn default() -> Self {
        let mut layouts = BTreeMap::new();
        for &tab in WorkspaceTab::ALL {
            layouts.insert(tab, build_default_dock(tab));
        }
        Self { layouts }
    }
}

impl PrismDockManager {
    pub fn reset_tab(&mut self, tab: WorkspaceTab) {
        self.layouts.insert(tab, build_default_dock(tab));
    }

    pub fn show(&mut self, ui: &mut Ui, sess: &mut EditorSession, panels: &mut PanelStates) {
        let dock_state = self
            .layouts
            .entry(sess.active_tab)
            .or_insert_with(|| build_default_dock(sess.active_tab));

        let mut viewer = DockViewerBridge { sess, panels };
        let style = Style::from_egui(ui.style().as_ref());
        DockArea::new(dock_state)
            .style(style)
            .show_inside(ui, &mut viewer);
    }
}

pub fn build_default_dock(tab: WorkspaceTab) -> DockState<DockPanelId> {
    match tab {
        WorkspaceTab::Home => DockState::new(vec![DockPanelId::Home]),
        WorkspaceTab::Media => {
            let mut ds = DockState::new(vec![DockPanelId::MediaBins]);
            let surface = ds.main_surface_mut();
            surface.split_right(NodeIndex::root(), 0.48, vec![DockPanelId::PreviewMonitor]);
            ds
        }
        WorkspaceTab::Cut => {
            let mut ds = DockState::new(vec![DockPanelId::PreviewMonitor, DockPanelId::SourceMonitor]);
            let surface = ds.main_surface_mut();
            let [top, _] = surface.split_below(NodeIndex::root(), 0.56, vec![DockPanelId::Timeline]);
            surface.split_left(top, 0.25, vec![DockPanelId::MediaBins]);
            surface.split_right(top, 0.72, vec![DockPanelId::EffectsBrowser]);
            ds
        }
        WorkspaceTab::Edit => {
            let mut ds = DockState::new(vec![DockPanelId::PreviewMonitor]);
            let surface = ds.main_surface_mut();
            let [top, _] = surface.split_below(NodeIndex::root(), 0.55, vec![DockPanelId::Timeline]);
            let [mid_right, _] = surface.split_left(top, 0.30, vec![DockPanelId::SourceMonitor, DockPanelId::MediaBins, DockPanelId::EffectsBrowser]);
            surface.split_right(mid_right, 0.68, vec![DockPanelId::Inspector]);
            ds
        }
        WorkspaceTab::Motion => {
            let mut ds = DockState::new(vec![DockPanelId::PreviewMonitor]);
            let surface = ds.main_surface_mut();
            let [top, bottom] = surface.split_below(NodeIndex::root(), 0.54, vec![DockPanelId::Timeline]);
            surface.split_right(bottom, 0.62, vec![DockPanelId::MotionGraph]);
            surface.split_left(top, 0.24, vec![DockPanelId::EffectsBrowser]);
            surface.split_right(top, 0.72, vec![DockPanelId::Inspector]);
            ds
        }
        WorkspaceTab::VfxNodes => {
            let mut ds = DockState::new(vec![DockPanelId::PreviewMonitor]);
            let surface = ds.main_surface_mut();
            let [top, _] = surface.split_below(NodeIndex::root(), 0.48, vec![DockPanelId::NodeGraph]);
            surface.split_right(top, 0.72, vec![DockPanelId::Inspector, DockPanelId::EffectsBrowser]);
            ds
        }
        WorkspaceTab::Scene3D => {
            let mut ds = DockState::new(vec![DockPanelId::PreviewMonitor]);
            let surface = ds.main_surface_mut();
            let [top, _] = surface.split_below(NodeIndex::root(), 0.56, vec![DockPanelId::Timeline]);
            surface.split_left(top, 0.25, vec![DockPanelId::Scene3DControls]);
            surface.split_right(top, 0.72, vec![DockPanelId::Inspector]);
            ds
        }
        WorkspaceTab::Color => {
            let mut ds = DockState::new(vec![DockPanelId::PreviewMonitor]);
            let surface = ds.main_surface_mut();
            let [top, _] = surface.split_below(NodeIndex::root(), 0.45, vec![DockPanelId::ColorWheels]);
            surface.split_right(top, 0.65, vec![DockPanelId::Scopes]);
            ds
        }
        WorkspaceTab::Audio => {
            let mut ds = DockState::new(vec![DockPanelId::AudioMixer]);
            let surface = ds.main_surface_mut();
            surface.split_above(NodeIndex::root(), 0.44, vec![DockPanelId::PreviewMonitor]);
            ds
        }
        WorkspaceTab::Export => {
            let mut ds = DockState::new(vec![DockPanelId::ExportDeliver]);
            let surface = ds.main_surface_mut();
            surface.split_right(NodeIndex::root(), 0.58, vec![DockPanelId::PreviewMonitor]);
            ds
        }
    }
}

struct DockViewerBridge<'a> {
    sess: &'a mut EditorSession,
    panels: &'a mut PanelStates,
}

impl<'a> TabViewer for DockViewerBridge<'a> {
    type Tab = DockPanelId;

    fn id(&mut self, tab: &mut Self::Tab) -> egui::Id {
        egui::Id::from(egui::ViewportId::ROOT).with(*tab)
    }

    fn title(&mut self, tab: &mut Self::Tab) -> WidgetText {
        tab.title().into()
    }

    fn ui(&mut self, ui: &mut Ui, tab: &mut Self::Tab) {
        match tab {
            DockPanelId::Home => draw_home_workspace(ui, self.sess, &mut self.panels.home_media),
            DockPanelId::MediaBins => draw_media_bins(ui, self.sess, &mut self.panels.home_media),
            DockPanelId::SourceMonitor => draw_source_monitor(ui, self.sess, &mut self.panels.viewer),
            DockPanelId::PreviewMonitor => draw_preview_monitor(ui, self.sess, &mut self.panels.viewer),
            DockPanelId::Timeline => draw_timeline_or_layers(ui, self.sess, &mut self.panels.timeline),
            DockPanelId::MotionGraph => draw_motion_graph_panel(ui, self.sess, &mut self.panels.timeline),
            DockPanelId::EffectsBrowser => draw_effects_browser(ui, self.sess, &mut self.panels.effects),
            DockPanelId::Inspector => draw_inspector_panel(ui, self.sess, &mut self.panels.effects),
            DockPanelId::NodeGraph => draw_node_graph_editor(ui, self.sess, &mut self.panels.nodes),
            DockPanelId::Scene3DControls => draw_3d_scene_controls(ui, self.sess),
            DockPanelId::ColorWheels => draw_color_page(ui, self.sess, &mut self.panels.color_export),
            DockPanelId::Scopes => draw_scopes_panel(ui, self.sess, &mut self.panels.color_export),
            DockPanelId::AudioMixer => draw_audio_mixer(ui, self.sess),
            DockPanelId::ExportDeliver => draw_export_deliver_page(ui, self.sess, &mut self.panels.color_export),
        }
    }
}

