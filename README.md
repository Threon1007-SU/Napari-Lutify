# Napari-Lutify

Napari-Lutify is a fluorescence microscopy workstation plugin for napari designed for life science researchers. It unifies multichannel image browsing, real-time LUT histogram display, professional ROI and time-series analysis, non-destructive image processing, segmentation, colocalization, publication figure/video export, project auto-recovery, and batch workflows in one clean interface.

## What's New in 0.3.0

### 1. Enhanced Image Display System
- **Real Grayscale Histogram**: Every channel card plots the live pixel intensity distribution directly behind the gamma transfer curve, with **Linear / Log** toggle, **Current Frame / Entire Stack / Selected ROI** sampling scopes, **Percentile** auto-contrast presets, **Invert**, **Reset**, and **Saturation Warning** (distinguishing under-black in blue, display clipping in red, and true detector/sensor saturation such as 12-bit 4095 or 16-bit 65535 in magenta).
- **Link Views (Multi-File Comparison)**: Ctrl-select multiple open files and click **Compare** to inspect them side-by-side with independent checkboxes for **Zoom**, **Pan**, **LUT**, **Time**, **Z**, **Channels**, **Crosshair**, and **Physical Scale Sync** (matching physical magnification across different objectives/pixel sizes).
- **Magnifier & Pixel Inspector**: Floating live magnifier showing pixel and physical coordinates, per-channel raw values and local neighborhood mean/SD, region freezing, and **Pin Region for Figure** inset capture.
- **Image Properties & Channel Mapping**: Right-click any file row → **Properties** to inspect auto-detected metadata (size, bit depth, significant bits, pixel size, Z step, time interval, frames, objective, exposure, laser power, acquisition date) with provenance source tracking, edit/override missing calibration, and manually correct misidentified channels (e.g., reassigning `488` misdetected as `405`).

### 2. Professional Illustrator-Style Toolbar
- Compact two-row icon toolbar with click-to-activate and long-press subtool menus:
  - **Select** (Single, Multi, Box)
  - **Line** (Ruler, Line Mean Intensity, Intensity Profile, Polyline Length, **Kymograph**)
  - **Lasso** (Area, Area Mean Intensity, Perimeter & Mean, Integrated Density)
  - **Rectangle** (Rectangle, Square, Fixed-Size Rectangle)
  - **Ellipse** (Ellipse, Circle, Fixed-Radius Circle)
  - **Brush** (Paint, Eraser, Flood Fill on Labels)
  - **Magic Wand** (Similar-Intensity Flood & Connected Region → editable polygon contour & ROI)
  - **Crop** (Single & Batch Crop across open files)
  - **Angle** (3-point angle measurement)
  - **Counter** (Manual & Multi-Category numbered counters)
  - **Text** (Text label, Arrow annotation, Auto-numbered callouts)
  - **Eyedropper** (Pixel & local 5×5 mean intensity sampler)

### 3. Complete ROI Manager & Set Measurements
- Collapsible **ROI Manager** below the file list supporting rename, groups/categories, individual colors, visibility toggles, locking, copy/paste, cross-file copy, JSON save/load, and conversions between **Shapes**, **Labels**, and ROIs.
- **Reactive Boolean & Morphological ROI Operations**: `Union`, `Intersection`, `Subtract` (e.g. \(ROI_{\text{NonCrystal}} = ROI_{\text{Cell}} \setminus ROI_{\text{Crystal}}\)), `XOR`, `Expand`, `Shrink`, `Ring` (physical µm annulus), and `Invert`. Derived ROIs automatically recompute when source contours change.
- **Set Measurements**: Configurable ImageJ-style quantitative metrics covering Geometry (Area, Perimeter, Length), Intensity (Mean, Min, Max, Median), Statistics (SD, Variance, CV), Integrated Density, Morphology (Circularity, Solidity, Aspect Ratio), Dimensions (Feret, Major/Minor Axis), Position (Centroid, Center of Mass), and Multichannel Ratio / Pearson Correlation, with CSV and Excel (`.xlsx`) export.

### 4. Time Series Analysis, Peak Kinetics, Events & Kymograph
- **Expandable Time Trace Panel**: Interactive fluorescence curve panel synced bidirectionally with napari's time slider (play sync cursor + click curve to jump frame), supporting real ND2/OME per-frame timestamps, **Overlay / Stacked** layout, interactive Shift-drag baseline \(F_0\) selection, and 7 normalization modes (`Raw`, `Background Corrected`, `F/F0`, `ΔF/F0`, `ΔF`, `Z-score`, `Channel Ratio`).
- **Peak Analysis**: Automatic oscillation peak detection (`find_peaks` + Savitzky-Golay smoothing) with manual click-to-add/remove peak editing, reporting Peak Count, Amplitude, Frequency, Period, Rise Time (10–90%), Decay Time (90–10%), FWHM, AUC, Inter-Peak Interval, and cross-ROI **Phase Difference** and **Time Lag**.
- **Experimental Event Markers**: Right-click the time axis to annotate perfusion/drug events (e.g., `Buffer Exchange`, `ATP`) with custom colors, durations, and notes.
- **Kymograph**: Space-time analysis along lines/polylines with interactive tilted-line wave propagation velocity measurement.

### 5. Non-Destructive Image Processing (`Process` Menu)
- Unified dialog (`Source`, spatial units `µm / px`, `Current Frame / Entire Stack / Selected ROI`, `Live Preview`, `Create New Layer`) preserving raw data by default and attaching full processing provenance (right-click child layer → **Processing History…** to inspect or re-run).
- Algorithms: Rolling Ball & ROI Background Subtraction, Gaussian Blur, Median Filter, Unsharp Mask, Hot Pixel Removal, CLAHE, Intensity Projections (Max/Mean/Min/Median/SD/Sum), Transform (Rotate/Flip/Crop/Scale), Image Math & Channel Ratio, Time-Series Drift Correction, Multi-Channel Spatial Registration, Photobleaching Correction (Exponential/Ratio/Histogram), Flat-Field Correction, and Richardson–Lucy Deconvolution.

### 6. Automatic Segmentation (3 Stages)
- **Threshold & Watershed**: Manual, Otsu, Triangle, Li, Yen, Local Gaussian, and Local Sauvola with live red canvas overlay, min/max area filtering, hole filling, and watershed separation.
- **Analyze Particles**: Multi-channel object quantification with live morphometric filtering and click-row-to-locate on the image canvas.
- **Extensible Model Segmentation**: Optional lazy-loaded backends for **Cellpose** (pretrained & custom weights), **StarDist**, **SAM**, and **Custom PyTorch (`.pt`) / ONNX (`.onnx`)** models, plus `register_segmentation_backend()` for lab-specific models.

### 7. Multi-Channel Colocalization
- Pearson's \(r\), Spearman's \(\rho\), Manders' \(M_1/M_2\), Costes automatic threshold, 2D density cytofluorogram (Linear/Log), colocalization mask layer, ROI-restricted & time-course colocalization, and **bidirectional scatter-plot brushing ↔ image pixel highlighting**.

### 8. Publication Figure & Synced Video Export
- **Figure Composer**: Custom channel ordering, Merge placement, rows/cols/spacing, black/white background, panel letters (`A, B, C`), calibrated scale bars, pinned magnifier insets, and vector ROI overlays. Exports **PNG**, **TIFF**, calibrated **OME-TIFF**, and **PDF / SVG** (full-res raster images + Illustrator-editable vector text, scale bars, and contours).
- **Video Export**: Exports **MP4** and **GIF** with custom FPS, timestamps, playback speed multiplier, scale bars, multi-channel tiling, ROI overlays, and **synchronized live fluorescence curves with experimental event markers**.

### 9. Project Persistence (`.lutify`) & Crash Recovery
- Lightweight `.lutify` project files referencing raw ND2/TIFF data (storing Labels/processed child arrays compressed in `.lutify.assets/`), preserving LUTs, channels, annotations, ROIs, events, history, pinned insets, and notes.
- Includes periodic atomic auto-save, crash recovery, recent projects, unsaved indicator, rolling version history snapshots, missing-file relinking, and portable zip packing.

### 10. Operation History & Resumable Batch Workflows
- Collapsible **History** panel with one-click **Save as Workflow…**, visual **Workflow Editor** (toggle/edit/reorder steps), and **Batch Runner** with progress, Pause/Resume, Cancel, error logging, checkpoint resume, per-file parameter logs, and combined CSV/XLSX output.

## Installation

Napari-Lutify supports Python 3.11 or later and napari 0.9.2.

```sh
python -m pip install "napari[pyside6]==0.9.2"
python -m pip install -e .
```

Optional model/video extras:

```sh
python -m pip install ".[video,cellpose]"
```

## Development & Testing

```sh
python -m pip install -e .
python -m napari_lutify --demo
python -m unittest discover -s tests -v
```

## License

Napari-Lutify is licensed under the [MIT License](LICENSE).
