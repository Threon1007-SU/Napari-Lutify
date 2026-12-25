<div align="center">

# Napari-Lutify

**A Professional Fluorescence Microscopy Workstation Plugin for napari**

[English](README.md) | [简体中文](README_zh.md)

[![Python](https://img.shields.io/badge/python-%E2%89%A53.11-blue.svg)](https://www.python.org/)
[![napari](https://img.shields.io/badge/napari-0.9.2-44a8b3.svg)](https://napari.org/)
[![Qt](https://img.shields.io/badge/Qt-PySide6%20%7C%20PyQt5-41cd52.svg)](https://github.com/spyder-ide/qtpy)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

*Unified multichannel image browsing, real-time LUT histograms, Overlay Studio & publication scale bars, reactive ROI analysis, time-series kinetics, non-destructive image processing, segmentation, colocalization, figure/video export, project recovery, and resumable batch workflows.*

</div>

---

## Overview

**Napari-Lutify** transforms [napari](https://napari.org/) into an end-to-end fluorescence microscopy workstation designed for life science researchers. Built around native Nikon `.nd2` and OME-TIFF multichannel workflows, it keeps the main viewport clean and focused on your microscopy images while surfacing advanced quantitative analysis, publication styling, and batch automation on demand.

```text
┌───────────────────────────────────────────────────────────────────────────┐
│ File  Edit  View  Layers  Project  Process  Analyze  Export  Plugins      │
├───────┬──────────────────┬────────────────────────────────────────────────┤
│ Tools │ Layer Controls   │  Merge              │  488                     │
│  Sel  │  ⌄ 488           │                     │                          │
│  Lin  │    Histogram     │    Fluorescence     │     Channel View         │
│  Las  │    Opacity/Gamma │    Montage Canvas   │                          │
│  Rec  │    Colormap      │             10 µm   │             10 µm        │
│  Ell  │                  │          ━━━━━━━━   │          ━━━━━━━━        │
│  Wnd  ├──────────────────┼────────────────────────────────────────────────┤
│  Crp  │ Open Images…  ⚙  │  All   488   561   405  Compare Magnifier  Fit │
│  Ang  │ Files Hierarchy  ├────────────────────────────────────────────────┤
│  Cnt  │ ▸ Series         │  T / Z ▶ ━━━━━━━━●━━━━━━━━━━━━  120 / 600      │
│  Txt  │ ▸ ROI Manager    ├────────────────────────────────────────────────┤
│  Bsh  │ ▸ Results        │  Expandable Analysis Panel (Time Trace / Peaks)│
│  Eye  │ ▸ History        │  Floating / Dockable Overlay Studio (Right)    │
├───────┴──────────────────┴────────────────────────────────────────────────┤
│ X: 125.4 µm   Y: 81.2 µm   488: 1,240   561: 852              Zoom: 150% │
└───────────────────────────────────────────────────────────────────────────┘
```

---

## Key Features

### 1. Overlay Studio & Publication-Grade Scale Bar
A unified canvas annotation engine shared across live browsing, multichannel tiling, figure export, and video export:
- **Modular Scale Bar (`Bar`, `Value`, `Unit`)**: Independently style bar thickness, line cap (`Square` / `Round`), orientation (`Horizontal` / `Vertical`), end ticks, font family/size/weight, relative unit size (`50–120%` on a shared baseline), decimals, letter spacing, gap (accounting for glyph descenders such as `µ`), and optional background pill/outline/shadow.
- **6 Structural Styles & 9 Built-in Presets**: `Minimal` (default), `Classic` (slender end ticks), `Publication` (`Bar Only`), `Compact` (inline label), `Scientific` (graduated `0 — 5 — 10 µm` ticks), and `High Contrast` (soft rounded dark backdrop), plus `Lutify Default`, `Presentation`, custom user presets, JSON import/export, **Save as Default**, and `Ctrl+Z` / `Ctrl+Y` undo/redo.
- **Cross-Device Consistency (`Size Mode`)**: `Adaptive` (automatically scales typography, stroke, gap, and margins by visible tile width; auto-compacts or hides labels on tiny tiles while keeping hover tooltips), `Screen`, `Relative`, and `Publication (pt)`.
- **Auto & Fixed Length**: Automatic 1-2-5 sequence targeting balanced visual proportions, or exact **Fixed Length** (`nm`, `µm`, `mm`, `cm`, `px`) strictly locked to real physical calibration.
- **Smart Color System**: `White`, `Black`, `Auto Contrast` (local luminance sampling with hysteresis anti-flicker + `Lock Color`), `Channel Color`, and `Custom` — fully independent of Windows / napari Light or Dark UI themes.
- **Multi-Panel Visibility & Free Positioning**: Choose `All Panels`, `Merge Only`, `Channel Panels Only`, `Selected Panels`, or `None`; position via the **9-grid locator** or unlock / `Alt + Drag` directly on the canvas with magnetic edge & center snap guides.
- **Three Non-Intrusive Entry Points** (preserving the compact vertical toolbar):
  1. **Double-click** any scale bar on the canvas → opens `Overlay Studio` focused on `Scale Bar`.
  2. **Right-click** any scale bar → dedicated quick menu (`Style`, `Position`, `Color`, `Length`, toggles, `Save as Default`, `Reset`, `Hide`).
  3. **Top-bar Gear (`⚙`)** → expanded `View & Measurement Settings` menu (also available via `View / Analyze → Overlay Studio…`).
- **Complete Canvas Polish**:
  - **Channel Labels**: Top-left labels in channel colors (`Merge` white, `488` green, `561` red, `405` blue), inside or outside the panel; **click** to enter solo channel view, **double-click** to set display aliases (e.g., `488 → GFP`) without modifying raw metadata.
  - **All-Mode Panel Borders**: Pure `#000000` canvas with crisp 1 px 70%-opacity white square borders and configurable 8 px inter-panel spacing.
  - **Hover Pixel Inspector**: Lightweight floating intensity card (`Alt`-hold temporary preview by default, or optional 400 ms dwell).
  - **Additional Overlays**: Stylized ruler endpoints (`Ticks`, `Dots`, `Arrows`, `Engineering`) & ROI badges, **Time Stamp**, **Frame Counter**, **Crosshair**, **Physical/Pixel Grid**, and **Watermark**.
  - **Immersive Viewing Mode (`Ctrl+Shift+F` / `F11`)**: Hides side docks, menu bar, and status bar while keeping canvas overlays visible; move the cursor to the bottom edge to float the channel bar and dimension sliders.

### 2. Multichannel Display & File Management
- **Real Grayscale Histogram**: Plots live intensity distributions behind the gamma curve with **Linear / Log** scale, **Current Frame / Entire Stack / Selected ROI** scopes, **Percentile** auto-contrast presets, **Invert**, **Reset**, and **Saturation Warning** (blue = below black point, red = display clipping, magenta = true detector saturation such as 12-bit `4095` or 16-bit `65535`).
- **Link Views (Multi-File Comparison)**: `Ctrl`-select multiple open files and click **Compare** for synchronized side-by-side inspection with independent toggles for **Zoom**, **Pan**, **LUT**, **Time**, **Z**, **Channels**, **Crosshair**, and **Physical Scale Sync** across different objectives/pixel sizes.
- **Magnifier & Pixel Inspector**: Live floating zoom window displaying pixel/physical coordinates, raw channel intensities, local mean/SD, region freezing, and **Pin Region for Figure** inset capture.
- **Image Properties & Channel Mapping**: Right-click any file → **Properties** to inspect auto-extracted metadata (dimensions, bit depth, pixel size, Z step, time interval, frames, objective, exposure, laser power, acquisition date) with provenance tracking, manually fill missing calibration, or reassign misdetected channels (e.g., `488` read as `405`).
- **Upgraded File Hierarchy & Lutify Design System**: 2 px left color stripes on child layers, subtle hierarchy connectors, native lock SVG indicators, unsaved status dots, hover tooltips with full path + live thumbnail preview, top loading progress bar, and unified Dark/Light/Follow System themes.

### 3. Illustrator-Style Vertical Toolbar
Click any icon on the far-left single-column vertical toolbar to activate; **long-press**, click the corner indicator, or press `↓` to expand subtools to the right (scrolls vertically within the bar when window height is constrained):

| Tool | Subtools |
|---|---|
| **Select** | Single Select, Multi Select, Box Select |
| **Line** | Ruler (Length), Line Mean Intensity, Intensity Profile, Polyline Length, **Kymograph** |
| **Lasso** | Area, Area Mean Intensity, Perimeter & Mean, Integrated Density |
| **Rectangle** | Rectangle, Square, Fixed-Size Rectangle |
| **Ellipse** | Ellipse, Circle, Fixed-Radius Circle |
| **Magic Wand** | Similar-Intensity Flood, Connected Region → editable contour & ROI |
| **Crop** | Single Crop, Batch Crop (lazy Dask-aware slicing across open files) |
| **Angle** | 3-Point Angle Measurement |
| **Counter** | Manual Counter, Multi-Category Numbered Counter |
| **Text** | Text Label, Arrow Annotation, Auto-Numbered Callout |
| **Brush** | Paint, Eraser, Flood Fill (on Labels) |
| **Eyedropper** | Pixel Intensity, Local 5×5 Mean Intensity |

### 4. ROI Manager & Quantitative Measurements
- Collapsible **ROI Manager** supporting renaming, custom groups, independent colors, visibility toggles, locking, copy/paste, cross-file duplication, JSON import/export, and bidirectional conversion between **Shapes**, **Labels**, and **ROIs**.
- **Reactive Boolean & Morphological Operations**: `Union`, `Intersection`, `Subtract` (e.g., $ROI_{\mathrm{NonCrystal}} = ROI_{\mathrm{Cell}} \setminus ROI_{\mathrm{Crystal}}$), `XOR`, `Expand`, `Shrink`, `Ring` (physical µm annulus), and `Invert`. Derived ROIs automatically update when parent contours are edited.
- **Set Measurements**: Configurable ImageJ-style metrics spanning Geometry (`Area`, `Perimeter`, `Length`), Intensity (`Mean`, `Min`, `Max`, `Median`), Statistics (`SD`, `Variance`, `CV`), `Integrated Density`, Morphology (`Circularity`, `Solidity`, `Aspect Ratio`), Dimensions (`Feret Diameter`, `Major/Minor Axis`), Position (`Centroid`, `Center of Mass`), and Multichannel `Channel Ratio` / `Pearson Correlation`, exporting directly to **CSV** or **Excel (`.xlsx`)**.

### 5. Time-Series Analysis, Peak Kinetics, Events & Kymograph
- **Bidirectional Time Trace Panel**: Real-time fluorescence curves synchronized with napari's time slider (moving playback cursor + click any peak to jump to that frame), reading native ND2/OME per-frame acquisition timestamps, with **Overlay / Stacked** modes and interactive `Shift`-drag baseline $F_0$ selection.
- **7 Normalization Modes**: `Raw`, `Background Corrected` ($F_{\mathrm{ROI}}(t) - F_{\mathrm{background}}(t)$), $F/F_0$, $\Delta F/F_0$, $\Delta F$, `Z-score`, and `Channel Ratio`.
- **Peak Analysis**: Automatic oscillation peak detection (`find_peaks` + Savitzky-Golay smoothing) with manual click-to-add/remove peaks; computes Peak Count, Amplitude, Frequency, Period, Rise Time (10–90%), Decay Time (90–10%), FWHM, AUC, Inter-Peak Interval, and cross-ROI **Phase Difference** and **Time Lag**.
- **Experimental Event Markers**: Right-click the time axis to mark perfusion or drug application events (e.g., `Buffer Exchange`, `ATP`) with custom colors, start/end intervals, and notes.
- **Kymograph**: Space-time intensity mapping along lines or polylines with interactive tilted-line wave propagation velocity calculation.

### 6. Non-Destructive Image Processing (`Process` Menu)
Unified parameter dialog (`Source`, spatial units `µm / px`, `Current Frame / Entire Stack / Selected ROI`, `Live Preview`, `Create New Layer`) that **preserves raw channels by default** and attaches full provenance to every derived child layer (right-click → **Processing History…** to inspect or re-run):
- **Background**: Rolling Ball Subtraction, ROI Background Subtraction
- **Filters & Contrast**: Gaussian Blur, Median Filter, Unsharp Mask, Hot Pixel Removal, CLAHE
- **Projection & Transform**: Max / Mean / Min / Median / SD / Sum Intensity Projection; Rotate, Flip, Scale, Lazy Crop
- **Math & Correction**: Image Calculator & Channel Ratio, Time-Series Drift Correction, Multi-Channel Spatial Registration, Photobleaching Correction (Exponential / Ratio / Histogram), Flat-Field Correction, Richardson–Lucy Deconvolution

### 7. Three-Stage Automatic Segmentation
1. **Threshold & Watershed**: `Manual`, `Otsu`, `Triangle`, `Li`, `Yen`, `Local Gaussian`, and `Local Sauvola` with real-time red overlay mask, min/max area filters, hole filling, and watershed object separation.
2. **Analyze Particles**: Automatic multi-channel object numbering and morphometric quantification with interactive filtering and click-row-to-locate on the canvas.
3. **Extensible Model Segmentation**: Optional lazy-loaded backends for **Cellpose**, **StarDist**, **SAM**, and custom **PyTorch (`.pt`) / ONNX (`.onnx`)** models, plus a `register_segmentation_backend()` hook for custom laboratory models.

### 8. Multi-Channel Colocalization (`Analyze` Menu)
- Computes Pearson's $r$, Spearman's $\rho$, Manders' $M_1 / M_2$, and Costes automatic threshold.
- Interactive 2D intensity scatter plot / cytofluorogram (Linear/Log) with **bidirectional brushing** (select points on the scatter plot to highlight pixels on the image, or select an ROI on the image to highlight points on the plot), plus colocalization mask export and time-course curves.

### 9. Publication Figure & Synced Video Export (`Export` Menu)
- **Figure Composer & Original (1:1) Montage Export (`Match Viewer`)**: Supports both pixel-exact **`Original (1:1)`** layouts (identical RGB canvas for simultaneous **PNG + TIFF** export, exact pixel dividers/margins, zero hidden scaling) and **`Publication Layout`** (**PDF / SVG** with Adobe Illustrator-editable vector text, scale bars, and contours). Provides drag-reorderable panels, independent **`Show Panel`** and **`Include in Merge`** toggles, per-panel editable top-left labels & colors, non-destructive per-channel pseudocolors & export-only brightness/histogram/clipping controls, strict anisotropic X/Y scale bars, Merge geometry validation, reusable **Montage Presets** (auto-recalibrating across files with generic `Channel 1/2` confirmation), and a bottom-bar **`Export Montage`** one-click button.
- **Calibrated Raw OME-TIFF**: Streaming plane-by-plane export preserving multidimensional axes, calibration metadata, and untouched raw pixel intensities (zero burned-in overlays).
- **High-Speed Pixel-Exact Video Export (`MP4` / `MKV` / `GIF`)**: Defaults to **`Original (1:1)`** native pixel resolution with zero hidden downscaling, precomputed LUTs, persistent ND2 multi-channel reading, offscreen `QPainter` cached overlays, and a bounded background pipeline with `Auto` **NVIDIA NVENC** hardware encoding and transparent **CPU (`libx264`)** fallback. Supports **`High Quality`**, **`Fast Preview (50%)`**, **`Publication 4:4:4`** (sharp red/green fine structures), **`Lossless RGB (FFV1 MKV)`**, **`Full Image` / `Current View` / `Selected Region`** cropping, `Fit` / `100%` / `200%` live preview, **`Test Export`** side-by-side Original vs. Encoded PSNR/SSIM inspection, **`Full` / `Progressive`** synced fluorescence curves with experimental events, and **Batch Video Export** across multiple open files.

### 10. Project Persistence (`.lutify`) & Crash Recovery (`Project` Menu)
- Saves lightweight `.lutify` project manifests referencing original multi-GB `.nd2`/`.tif` files while deduplicating compressed Labels/derived child arrays into `.lutify.assets/`.
- Preserves files, channel overrides, LUTs, views, annotations, ROIs, events, operation history, pinned insets, notes, and full **`overlay_config`**.
- Includes periodic atomic auto-save, crash recovery dialog, recent projects, unsaved indicators, rolling version snapshots, missing-file relinking, and portable `.zip` archiving.

### 11. Operation History & Resumable Batch Workflows
- Collapsible **History** panel with one-click **Save as Workflow…**, visual **Workflow Editor** (toggle, edit, and reorder steps), and SQLite-checkpointed **Batch Runner** supporting progress tracking, Pause/Resume, Cancel, failure logs, per-file parameter provenance, and aggregated CSV/XLSX export.

---

## Quick Shortcuts & Interactions

| Action | Trigger |
|---|---|
| Open Overlay Studio (Scale Bar) | **Double-click** scale bar on canvas, or `View → Overlay Studio…` |
| Scale Bar Quick Menu | **Right-click** scale bar on canvas |
| Reposition Scale Bar (with edge snap) | Unlock position (or hold **`Alt` + Drag** scale bar) |
| Solo Channel / Rename Channel Alias | **Click** / **Double-click** top-left channel label |
| Temporary Hover Pixel Info Card | Hold **`Alt`** while hovering over image |
| Immersive Viewing Mode | **`Ctrl + Shift + F`** or **`F11`** |
| Undo / Redo in Overlay Studio | **`Ctrl + Z`** / **`Ctrl + Y`** |
| Reset Slider to Default | **Double-click** slider track/handle in Overlay Studio |
| Expand Tool Submenu | **Long-press** toolbar button, click corner arrow, or press **`↓`** |

---

## Installation

Napari-Lutify requires **Python 3.11+** and **napari 0.9.2** (compatible with both **PySide6** and **PyQt5**).

### Install from GitHub

```bash
python -m pip install "napari[pyside6]==0.9.2"
python -m pip install git+https://github.com/Threon1007-SU/Napari-Lutify.git
```

### Install from Local Clone (Recommended for Development)

```bash
git clone https://github.com/Threon1007-SU/Napari-Lutify.git
cd Napari-Lutify
python -m pip install -e .
```

### Optional Extras (Video Encoding & Deep Learning Segmentation)

```bash
# MP4 video encoding (FFmpeg)
python -m pip install ".[video]"

# Model segmentation backends (install on demand)
python -m pip install ".[cellpose]"
python -m pip install ".[stardist]"
python -m pip install ".[onnx]"
```

---

## Quick Start

1. **Launch from napari**: Start `napari` and open **`Plugins → napari-lutify`**.
2. **Launch directly with files**:
   ```bash
   python -m napari_lutify path/to/Experiment_01.nd2 path/to/Experiment_02.ome.tif
   ```
3. **Try the built-in multichannel demo**:
   ```bash
   python -m napari_lutify --demo
   ```

---

## Development & Verification

```bash
# Validate npe2 plugin manifest
python -m npe2 validate napari_lutify

# Run full automated test suite (89 tests: regressions, workstation, Overlay Studio, and audit checks)
python -m unittest discover -s tests -v
```

---

## License

Napari-Lutify is released under the [MIT License](LICENSE).
