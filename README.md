# PrismCut Studio

**Native Desktop Video Editing, Motion Graphics, 2D/3D Compositing, Color Grading, Audio & VFX Workstation**

Built in Rust by **RivalogStudio**

---

## Overview

PrismCut Studio combines a multi-track NLE timeline, an After Effects-style 2D/3D motion compositor, a 22-node Fusion-style VFX graph, a DaVinci Resolve-style color grading & scopes suite, and a Fairlight-style 20-DSP audio mixer into a single offline-first desktop application.

---

## Key Features

### Editing & Timeline
- **Project Manager (Home)**: Create projects with custom resolution (`16:9`, `9:16`, `4K`, `1:1`) and FPS (`24 / 30 / 60`), search recent `.prismproj` files with crash-recovery autosave, or start from guided templates.
- **Multi-Track NLE**: Split, Ripple Delete, **Slip / Slide / Roll** trimming, Work Area Lift/Extract, Freeze Frame, Time Stretch (`50% / 200%`), Speed Ramps, and Timeline Markers.
- **41 Transitions (26 GPU-Accelerated)**: Categorized and searchable transition library (Basic, Wipe, Movement, Blur, Light, Distortion & 3D) with duration, feather, and angle controls.
- **Signature Timeline Tools**: BPM Beat-Sync Auto-Cutter, Beat-Split, and one-click Kinetic Hook Captions.

### Motion Graphics, 3D Studio & VFX
- **3D Composition**: 3D Camera (FOV, lens mm, Depth of Field Bokeh, X/Y/Z Dolly, Pitch/Yaw/Roll), 3D Null Objects, 3D Point/Spot Lights with soft shadows, PBR 3D primitives, hollow extruded 3D text, and `.obj` model import.
- **22-Node VFX Compositor**: Fusion-style DAG node graph with `MediaIn`, `CompIn`, `Background`, `Merge`, `Transform`, `Blur`, `Glow`, `ColorCorrect`, `Curves`, `MaskShape`, `Keyer`, `Distortion`, `Text`, `Shape`, `Particles`, `Camera3D`, `Light3D`, `Scene3D`, `CommentBackdrop`, `Group`, and `MediaOut`.
- **Matting, Roto & Blending**: Interactive Roto Brush foreground/background segmentation with edge decontamination, Pro Green Screen Keyer + Spill Suppressor, Bezier Masks, Track Mattes, Layer Styles, and all **38 Blend Modes**.

### Effects, Color & Audio
- **Effects & Presets**: 110+ built-in effects (including **Deep Glow**, Optical Lens Flare, CC Light Rays, Turbulent Displace, Chromatic RGB Split, Camera Shake, Retro VHS), **Pre-Made (CapCut / DaVinci / AE)** packs, and live **Effect Controls & Inspector**.
- **Presets & XML Hub**: Import **Adobe After Effects (`.ffx`)** presets, **Alight Motion (`.xml`)** projects/presets (with automatic routing to Effects, Text, Color, Motion, and XML Comps), and **Lottie v5 (`.json`)** animations.
- **Color Grading & Scopes**: Primary Lift/Gamma/Gain/Offset wheels, 9-channel Curves (including **Secondary HSL Curves**: Hue vs Hue, Hue vs Sat, Hue vs Lum, Lum vs Sat, Sat vs Sat), 3D `.cube` LUTs, Qualifiers, Power Windows, and live RGB Parade, Luma Waveform, Histogram, and Vectorscope.
- **Fairlight Audio Mixer**: 20 real-time DSP effects (3-Band & 4-Band Parametric EQ, Compressor, Limiter, Noise Gate, Freeverb, Stereo Delay, Chorus/Flange, Distortion, Modulator, Stereo Width/Mixer, `-14 LUFS` LoudNorm, Auto-Ducking).

### Export & Shortcuts
- **High-Spec Delivery**: Export MP4 (H.264 / H.265), ProRes 422 `.mov`, Transparent Alpha WebM, RGBA PNG Sequences, and WAV Audio — supporting presets and custom overrides up to **4K 120fps** and **8K (`7680×4320`) 60/120fps**.
- **Hybrid Shortcuts**: Supports both **After Effects** (`P/S/R/T/A/U`, `F9` Easy Ease, `Ctrl+D`, `Ctrl+Shift+C`, `Ctrl+Alt+Shift+Y/C/L`) and **CapCut** (`Ctrl+B`, `Q/W`, `Shift+Z`, `Ctrl+E`) workflows, plus a searchable **`Shortcuts (F1)`** reference and **`Ctrl+K`** Command Palette.

---

## Download & Installation (Windows x64)

1. Open the [**Releases**](../../releases) page.
2. Download **`PrismCutStudio-Windows-x64-Release.zip`**.
3. Right-click the downloaded `.zip` file → **Extract All...**
4. Open the extracted `PrismCutStudio` folder and double-click **`PrismCutStudio.exe`**.

---

## Building from Source

### Prerequisites
- [Rust](https://rustup.rs/) (stable toolchain, 2021 edition)
- FFmpeg binaries placed in `packaging/dist/PrismCutStudio/`

### Test & Build
```powershell
cargo test --workspace --offline
cargo build --release --offline
