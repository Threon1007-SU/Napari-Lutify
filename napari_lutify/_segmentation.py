"""Automatic segmentation (Thresholding, Analyze Particles, and extensible AI Model Backends — Section VI)."""

from __future__ import annotations

from importlib.util import find_spec
import math
from pathlib import Path

import numpy as np
from qtpy.QtCore import Qt, QTimer, Signal
from qtpy.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox,
    QPushButton, QSlider, QSpinBox, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)
from scipy.ndimage import binary_fill_holes, distance_transform_edt
from skimage.feature import peak_local_max
from skimage.filters import (
    threshold_li, threshold_local, threshold_otsu, threshold_sauvola,
    threshold_triangle, threshold_yen,
)
from skimage.measure import label as cc_label, regionprops
from skimage.segmentation import watershed

from ._display_tools import _layer_pixel_size_um, extract_2d_plane
from ._lut_controls import channel_presentation
from ._roi_manager import compute_physical_region_morphology, export_measurement_rows


THRESHOLD_METHODS = ('Otsu', 'Manual', 'Triangle', 'Li', 'Yen', 'Local (Gaussian)', 'Local (Sauvola)')


# ---------------------------------------------------------------------------
# Stage 1: Traditional Thresholding + Morphological Post-Processing + Watershed
# ---------------------------------------------------------------------------

def compute_auto_threshold(plane: np.ndarray, method: str = 'Otsu') -> float:
    arr = np.asarray(plane, dtype=np.float64)
    fin = arr[np.isfinite(arr)]
    m = str(method or '').strip().lower()
    if m not in ('otsu', 'triangle', 'li', 'yen'):
        raise ValueError(
            f'Unknown auto threshold method {method!r}. Expected one of: Otsu, Triangle, Li, Yen.'
        )
    if fin.size == 0 or fin.min() == fin.max():
        return float(fin.min()) if fin.size else 0.0
    if m == 'otsu':
        return float(threshold_otsu(fin))
    if m == 'triangle':
        return float(threshold_triangle(fin))
    if m == 'li':
        return float(threshold_li(fin))
    return float(threshold_yen(fin))


def segment_plane_threshold(
    plane: np.ndarray,
    *,
    method: str = 'Otsu',
    lower: float | None = None,
    upper: float | None = None,
    block_size: int = 35,
    min_area: float = 0.0,
    max_area: float = 0.0,
    area_unit: str = 'px',
    pixel_size_um: tuple[float | None, float | None] = (None, None),
    fill_holes: bool = True,
    remove_small: bool = True,
    separate_touching: bool = False,
    min_peak_dist: int = 5,
) -> np.ndarray:
    """Segment a 2D plane into an int32 instance Labels array.

    Auto-threshold methods return an empty label array on constant/blank inputs (Item 10),
    and reject unrecognized method names instead of falling back to median (Item 08).
    """
    arr = np.asarray(plane, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr[..., :3].mean(axis=-1)
    m = str(method or '').strip().lower()
    fin = arr[np.isfinite(arr)]
    if m != 'manual':
        if m not in ('otsu', 'triangle', 'li', 'yen', 'local (gaussian)', 'local (sauvola)'):
            raise ValueError(f'Unknown threshold method: {method!r}.')
        # Zero dynamic range (blank / constant image) -> return empty mask in auto mode (Item 10)!
        if fin.size == 0 or float(fin.min()) == float(fin.max()):
            return np.zeros(arr.shape, dtype=np.int32)

    if m == 'local (sauvola)':
        bs = max(3, int(block_size) | 1)
        thresh_map = threshold_sauvola(arr, window_size=bs)
        binary = arr >= thresh_map
    elif m == 'local (gaussian)':
        bs = max(3, int(block_size) | 1)
        thresh_map = threshold_local(arr, block_size=bs, method='gaussian')
        binary = arr >= thresh_map
    else:
        lo = compute_auto_threshold(arr, method) if (lower is None and m != 'manual') else float(lower or 0.0)
        hi = float(upper) if upper is not None else (float(fin.max()) if fin.size else 0.0)
        binary = (arr >= lo) & (arr <= hi)

    if fill_holes:
        binary = binary_fill_holes(binary)

    if separate_touching and binary.any():
        dist = distance_transform_edt(binary)
        coords = peak_local_max(dist, min_distance=max(1, int(min_peak_dist)), labels=binary)
        if len(coords) > 0:
            markers = np.zeros(binary.shape, dtype=np.int32)
            for idx, (r, c) in enumerate(coords, start=1):
                markers[r, c] = idx
            labels = watershed(-dist, markers, mask=binary).astype(np.int32)
        else:
            labels = cc_label(binary).astype(np.int32)
    else:
        labels = cc_label(binary).astype(np.int32)

    # Area filtering
    py, px = pixel_size_um
    px_area = (float(py) * float(px)) if (area_unit == 'um' and py and px and py > 0 and px > 0) else 1.0
    if (remove_small and min_area > 0) or max_area > 0:
        out = np.zeros_like(labels)
        next_id = 1
        for rp in regionprops(labels):
            area_val = rp.area * px_area
            if remove_small and min_area > 0 and area_val < min_area:
                continue
            if max_area > 0 and area_val > max_area:
                continue
            out[labels == rp.label] = next_id
            next_id += 1
        labels = out
    return labels


class ThresholdDialog(QDialog):
    """Interactive Threshold & Watershed segmentation dialog with live red preview overlay."""

    preview_updated = Signal(object, np.ndarray)   # (source_layer, binary_mask_uint8)
    preview_cleared = Signal()
    labels_requested = Signal(object, np.ndarray, str, bool)  # (source_layer, labels_arr, name, add_to_rois)

    def __init__(
        self,
        layers: list,
        *,
        current_t: int | None = None,
        current_z: int | None = None,
        axis_indices: dict[str, int] | None = None,
        layer_steps: dict | None = None,
        dims=None,
        parent=None,
    ):
        super().__init__(parent)
        self.layers = list(layers)
        self._current_t = current_t
        self._current_z = current_z
        self._axis_indices = dict(axis_indices or {})
        self._layer_steps = dict(layer_steps or {})
        self._dims = dims
        self.last_params: dict | None = None
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._update_preview)

        self.setWindowTitle('Threshold & Segmentation')
        self.resize(430, 440)
        layout = QVBoxLayout(self)
        form = QFormLayout()

        self.source_combo = QComboBox(self)
        for layer in self.layers:
            self.source_combo.addItem(channel_presentation(layer)[0], layer)
        self.source_combo.currentIndexChanged.connect(self._on_source_changed)
        form.addRow('Channel', self.source_combo)

        self.method_combo = QComboBox(self)
        self.method_combo.addItems(THRESHOLD_METHODS)
        self.method_combo.currentTextChanged.connect(self._on_method_changed)
        form.addRow('Method', self.method_combo)

        # Lower & Upper threshold sliders + spinboxes
        self.lower_spin = QDoubleSpinBox(self)
        self.upper_spin = QDoubleSpinBox(self)
        self.lower_slider = QSlider(Qt.Orientation.Horizontal, self)
        self.upper_slider = QSlider(Qt.Orientation.Horizontal, self)
        self.lower_slider.setRange(0, 1000)
        self.upper_slider.setRange(0, 1000)
        for sp in (self.lower_spin, self.upper_spin):
            sp.setDecimals(2)
            sp.setRange(-1e9, 1e9)
        lo_row = QHBoxLayout()
        lo_row.addWidget(self.lower_slider, 1)
        lo_row.addWidget(self.lower_spin)
        hi_row = QHBoxLayout()
        hi_row.addWidget(self.upper_slider, 1)
        hi_row.addWidget(self.upper_spin)
        form.addRow('Lower', lo_row)
        form.addRow('Upper', hi_row)

        self.block_spin = QSpinBox(self)
        self.block_spin.setRange(3, 255)
        self.block_spin.setSingleStep(2)
        self.block_spin.setValue(35)
        form.addRow('Local Block Size (px)', self.block_spin)

        # Area filters
        self.unit_combo = QComboBox(self)
        self.unit_combo.addItem('µm²', 'um')
        self.unit_combo.addItem('px²', 'px')
        self.min_area = QDoubleSpinBox(self)
        self.min_area.setRange(0.0, 1e8)
        self.min_area.setDecimals(2)
        self.min_area.setValue(0.5)
        self.max_area = QDoubleSpinBox(self)
        self.max_area.setRange(0.0, 1e8)
        self.max_area.setDecimals(2)
        self.max_area.setValue(0.0)
        self.max_area.setSpecialValueText('No limit')
        form.addRow('Area Units', self.unit_combo)
        form.addRow('Min Area', self.min_area)
        form.addRow('Max Area', self.max_area)

        self.fill_holes_cb = QCheckBox('Fill Holes')
        self.fill_holes_cb.setChecked(True)
        self.remove_small_cb = QCheckBox('Remove Small Objects')
        self.remove_small_cb.setChecked(True)
        self.watershed_cb = QCheckBox('Separate Touching Objects (Watershed)')
        self.entire_stack_cb = QCheckBox('Apply to Entire Stack')
        self.live_cb = QCheckBox('Live Red Mask Preview')
        self.live_cb.setChecked(True)
        self.add_rois_cb = QCheckBox('Also import objects into ROI Manager')
        for cb in (self.fill_holes_cb, self.remove_small_cb, self.watershed_cb,
                   self.entire_stack_cb, self.live_cb, self.add_rois_cb):
            form.addRow(cb)
        layout.addLayout(form)

        self.count_label = QLabel('Objects: —')
        layout.addWidget(self.count_label)

        btns = QHBoxLayout()
        preview_btn = QPushButton('Preview')
        preview_btn.clicked.connect(self._update_preview)
        create_btn = QPushButton('Create Labels')
        create_btn.setDefault(True)
        create_btn.clicked.connect(self._create_labels)
        cancel_btn = QPushButton('Cancel')
        cancel_btn.clicked.connect(self.reject)
        btns.addWidget(preview_btn)
        btns.addStretch(1)
        btns.addWidget(cancel_btn)
        btns.addWidget(create_btn)
        layout.addLayout(btns)

        self._plane_range = (0.0, 4095.0)
        self.lower_slider.valueChanged.connect(self._slider_to_spin_lo)
        self.upper_slider.valueChanged.connect(self._slider_to_spin_hi)
        self.lower_spin.valueChanged.connect(self._spin_changed)
        self.upper_spin.valueChanged.connect(self._spin_changed)
        for w in (self.block_spin, self.min_area, self.max_area):
            w.valueChanged.connect(self._schedule)
        self.unit_combo.currentIndexChanged.connect(self._schedule)
        for cb in (self.fill_holes_cb, self.remove_small_cb, self.watershed_cb, self.live_cb):
            cb.toggled.connect(self._schedule)

        self._on_source_changed()

    def _current_plane(self) -> tuple[object, np.ndarray]:
        layer = self.source_combo.currentData()
        step_ov = self._layer_steps.get(layer) if layer in self._layer_steps else self._layer_steps.get(id(layer))
        plane = extract_2d_plane(
            layer,
            t_index=self._current_t,
            z_index=self._current_z,
            axis_indices=self._axis_indices,
            step_override=step_ov,
            dims=self._dims,
        )
        if layer.rgb and plane.ndim == 3:
            plane = plane[..., :3].mean(axis=-1)
        return layer, plane

    def _on_source_changed(self):
        if not self.layers:
            return
        layer, plane = self._current_plane()
        py, px = _layer_pixel_size_um(layer)
        self.unit_combo.setCurrentIndex(0 if (py and px) else 1)
        fin = plane[np.isfinite(plane)]
        lo = float(fin.min()) if fin.size else 0.0
        hi = float(fin.max()) if fin.size else 1.0
        if hi <= lo:
            hi = lo + 1.0
        self._plane_range = (lo, hi)
        self._on_method_changed(self.method_combo.currentText())

    def _on_method_changed(self, method: str):
        is_local = 'local' in method.lower()
        self.block_spin.setEnabled(is_local)
        self.lower_slider.setEnabled(not is_local)
        self.upper_slider.setEnabled(not is_local)
        self.lower_spin.setEnabled(not is_local)
        self.upper_spin.setEnabled(not is_local)
        if not is_local and self.layers:
            _, plane = self._current_plane()
            lo, hi = self._plane_range
            t_val = compute_auto_threshold(plane, method) if method != 'Manual' else self.lower_spin.value()
            self.lower_spin.blockSignals(True)
            self.upper_spin.blockSignals(True)
            self.lower_spin.setValue(t_val)
            self.upper_spin.setValue(hi)
            self.lower_spin.blockSignals(False)
            self.upper_spin.blockSignals(False)
            self._sync_sliders()
        self._schedule()

    def _sync_sliders(self):
        lo, hi = self._plane_range
        span = max(hi - lo, 1e-12)
        self.lower_slider.blockSignals(True)
        self.upper_slider.blockSignals(True)
        self.lower_slider.setValue(int(np.clip((self.lower_spin.value() - lo) / span * 1000, 0, 1000)))
        self.upper_slider.setValue(int(np.clip((self.upper_spin.value() - lo) / span * 1000, 0, 1000)))
        self.lower_slider.blockSignals(False)
        self.upper_slider.blockSignals(False)

    def _slider_to_spin_lo(self, v: int):
        lo, hi = self._plane_range
        self.method_combo.blockSignals(True)
        self.method_combo.setCurrentText('Manual')
        self.method_combo.blockSignals(False)
        self.lower_spin.setValue(lo + v / 1000.0 * (hi - lo))

    def _slider_to_spin_hi(self, v: int):
        lo, hi = self._plane_range
        self.method_combo.blockSignals(True)
        self.method_combo.setCurrentText('Manual')
        self.method_combo.blockSignals(False)
        self.upper_spin.setValue(lo + v / 1000.0 * (hi - lo))

    def _spin_changed(self):
        self._sync_sliders()
        self._schedule()

    def _schedule(self):
        if self.live_cb.isChecked():
            self._timer.start(60)
        else:
            self.preview_cleared.emit()

    def _params_for_plane(self, layer) -> dict:
        method = self.method_combo.currentText()
        return {
            'method': method,
            'lower': self.lower_spin.value() if method == 'Manual' else None,
            'upper': self.upper_spin.value(),
            'block_size': self.block_spin.value(),
            'min_area': self.min_area.value(),
            'max_area': self.max_area.value(),
            'area_unit': self.unit_combo.currentData(),
            'pixel_size_um': _layer_pixel_size_um(layer),
            'fill_holes': self.fill_holes_cb.isChecked(),
            'remove_small': self.remove_small_cb.isChecked(),
            'separate_touching': self.watershed_cb.isChecked(),
        }

    def _update_preview(self):
        if not self.layers:
            return
        layer, plane = self._current_plane()
        labels = segment_plane_threshold(plane, **self._params_for_plane(layer))
        n_obj = int(labels.max())
        self.count_label.setText(f'Detected Objects (current frame): {n_obj}')
        if self.live_cb.isChecked():
            self.preview_updated.emit(layer, (labels > 0).astype(np.uint8))

    def _create_labels(self):
        if not self.layers:
            return
        layer = self.source_combo.currentData()
        kwargs = self._params_for_plane(layer)
        if self.entire_stack_cb.isChecked():
            raw = np.asarray(layer.data[0] if layer.multiscale else layer.data)
            if raw.ndim == 2:
                out = segment_plane_threshold(raw, **kwargs)
            else:
                lead = raw.shape[:-2]
                out = np.zeros(raw.shape, dtype=np.int32)
                for idx in np.ndindex(lead):
                    out[idx] = segment_plane_threshold(raw[idx], **kwargs)
        else:
            _, plane = self._current_plane()
            out = segment_plane_threshold(plane, **kwargs)
        self.last_params = {k: v for k, v in kwargs.items() if k != 'pixel_size_um'}
        ch_name = channel_presentation(layer)[0]
        self.labels_requested.emit(layer, out, f'{ch_name} - {kwargs["method"]} Labels', self.add_rois_cb.isChecked())
        self.accept()

    def done(self, result):
        self._timer.stop()
        self.preview_cleared.emit()
        super().done(result)


# ---------------------------------------------------------------------------
# Stage 2: Analyze Particles (Quantification, Filtering & Click-to-Locate)
# ---------------------------------------------------------------------------

def analyze_particles(
    labels_2d: np.ndarray,
    channel_planes: list[tuple[str, np.ndarray]],
    *,
    pixel_size_um: tuple[float | None, float | None] = (None, None),
    min_area: float = 0.0,
    max_area: float = 0.0,
    min_circularity: float = 0.0,
    max_aspect_ratio: float = 0.0,
) -> list[dict]:
    """Quantify every labeled object's physical-space morphology and multi-channel fluorescence (Item 10)."""
    lbl = np.asarray(labels_2d, dtype=np.int32)
    py, px = pixel_size_um
    calibrated = bool(py and px and py > 0 and px > 0)
    px_area = (float(py) * float(px)) if calibrated else 1.0
    area_col = 'Area (µm²)' if calibrated else 'Area (px²)'
    perim_col = 'Perimeter (µm)' if calibrated else 'Perimeter (px)'

    rows = []
    for rp in regionprops(lbl):
        mask = lbl == rp.label
        morph = compute_physical_region_morphology(mask, pixel_size_um)
        area = morph['area']
        circ = morph['circularity']
        ar = morph['aspect_ratio']
        if min_area > 0 and area < min_area:
            continue
        if max_area > 0 and area > max_area:
            continue
        if min_circularity > 0 and circ < min_circularity:
            continue
        if max_aspect_ratio > 0 and np.isfinite(ar) and ar > max_aspect_ratio:
            continue

        row = {
            'ID': int(rp.label),
            'N Pixels': morph['n_pixels'],
            area_col: area,
            perim_col: morph['perimeter'],
            'Circularity': circ,
            'Solidity': morph['solidity'],
            'Aspect Ratio': ar,
            'Major Axis': morph['major_axis'],
            'Minor Axis': morph['minor_axis'],
            'Feret': morph['feret'],
            'Centroid Y': morph['centroid_y_px'],
            'Centroid X': morph['centroid_x_px'],
        }
        for ch_name, plane in channel_planes:
            arr = np.asarray(plane, dtype=np.float64)
            if arr.ndim == 3:
                arr = arr[..., :3].mean(axis=-1)
            if arr.shape == mask.shape:
                vals = arr[mask]
                fin = vals[np.isfinite(vals)]
                if fin.size:
                    mean_v = float(fin.mean())
                    row[f'{ch_name} Mean'] = mean_v
                    row[f'{ch_name} Max'] = float(fin.max())
                    # Unified IntDen (area-weighted integral) & RawIntDen (pixel sum) matching ROI Manager (Item 10)
                    row[f'{ch_name} RawIntDen'] = float(fin.sum())
                    row[f'{ch_name} IntDen'] = mean_v * (fin.size * px_area)
        rows.append(row)
    return rows


class AnalyzeParticlesDialog(QDialog):
    """Interactive particle analyzer with live morphometric filtering and click-to-locate."""

    locate_requested = Signal(float, float, int)   # (y, x, label_id)
    send_to_rois = Signal(list)                    # list[int] filtered label IDs

    def __init__(self, labels_2d: np.ndarray, channel_planes: list[tuple[str, np.ndarray]],
                 pixel_size_um: tuple[float | None, float | None], parent=None):
        super().__init__(parent)
        self._labels = np.asarray(labels_2d, dtype=np.int32)
        self._channels = channel_planes
        self._px_um = pixel_size_um
        self._rows: list[dict] = []

        self.setWindowTitle('Analyze Particles')
        self.resize(880, 520)
        layout = QVBoxLayout(self)

        # Filter controls
        flt = QHBoxLayout()
        self.min_area = QDoubleSpinBox()
        self.min_area.setRange(0, 1e8)
        self.min_area.setPrefix('Min Area: ')
        self.max_area = QDoubleSpinBox()
        self.max_area.setRange(0, 1e8)
        self.max_area.setSpecialValueText('Max Area: ∞')
        self.max_area.setPrefix('Max Area: ')
        self.min_circ = QDoubleSpinBox()
        self.min_circ.setRange(0.0, 1.0)
        self.min_circ.setSingleStep(0.05)
        self.min_circ.setPrefix('Min Circ: ')
        self.max_ar = QDoubleSpinBox()
        self.max_ar.setRange(0.0, 100.0)
        self.max_ar.setSingleStep(0.5)
        self.max_ar.setSpecialValueText('Max AR: ∞')
        self.max_ar.setPrefix('Max AR: ')
        for sp in (self.min_area, self.max_area, self.min_circ, self.max_ar):
            sp.valueChanged.connect(self._recompute)
            flt.addWidget(sp)
        self.summary_label = QLabel()
        flt.addWidget(self.summary_label)
        flt.addStretch(1)
        layout.addLayout(flt)

        self.table = QTableWidget(0, 0, self)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.cellClicked.connect(self._on_row_clicked)
        layout.addWidget(self.table, 1)

        btns = QHBoxLayout()
        roi_btn = QPushButton('Import Filtered to ROI Manager')
        roi_btn.clicked.connect(lambda: self.send_to_rois.emit([r['ID'] for r in self._rows]))
        exp_btn = QPushButton('Export CSV / Excel…')
        exp_btn.clicked.connect(self._export)
        close_btn = QPushButton('Close')
        close_btn.clicked.connect(self.accept)
        btns.addWidget(roi_btn)
        btns.addWidget(exp_btn)
        btns.addStretch(1)
        btns.addWidget(close_btn)
        layout.addLayout(btns)
        self._recompute()

    def _recompute(self):
        self._rows = analyze_particles(
            self._labels, self._channels, pixel_size_um=self._px_um,
            min_area=self.min_area.value(), max_area=self.max_area.value(),
            min_circularity=self.min_circ.value(), max_aspect_ratio=self.max_ar.value(),
        )
        self.summary_label.setText(f'{len(self._rows)} objects')
        if not self._rows:
            self.table.setRowCount(0)
            return
        headers = list(self._rows[0].keys())
        self.table.setColumnCount(len(headers))
        self.table.setHorizontalHeaderLabels(headers)
        self.table.setRowCount(len(self._rows))
        for r_idx, row in enumerate(self._rows):
            for c_idx, key in enumerate(headers):
                v = row[key]
                txt = f'{v:.4g}' if isinstance(v, float) else str(v)
                self.table.setItem(r_idx, c_idx, QTableWidgetItem(txt))

    def _on_row_clicked(self, row: int, _col: int):
        if 0 <= row < len(self._rows):
            rec = self._rows[row]
            self.locate_requested.emit(rec['Centroid Y'], rec['Centroid X'], rec['ID'])

    def _export(self):
        if not self._rows:
            return
        path, _ = QFileDialog.getSaveFileName(self, 'Export Particle Measurements', 'particles.xlsx',
                                              'Excel Workbook (*.xlsx);;CSV File (*.csv)')
        if path:
            export_measurement_rows(path, self._rows)


# ---------------------------------------------------------------------------
# Stage 3: Extensible Model Segmentation Interface (Cellpose / StarDist / SAM / Custom)
# ---------------------------------------------------------------------------

class SegmentationBackend:
    name: str = 'Base'
    package_hint: str = ''

    def is_available(self) -> bool:
        return False

    def run(self, image_2d: np.ndarray, params: dict) -> np.ndarray:
        raise NotImplementedError


class CellposeBackend(SegmentationBackend):
    name = 'Cellpose'
    package_hint = 'pip install cellpose'

    def is_available(self) -> bool:
        return find_spec('cellpose') is not None

    def run(self, image_2d: np.ndarray, params: dict) -> np.ndarray:
        from cellpose import models
        custom_path = str(params.get('model_path', '')).strip()
        gpu = bool(params.get('use_gpu', False))
        diameter = float(params.get('diameter', 0.0)) or None
        flow_th = float(params.get('flow_threshold', 0.4))
        cellprob_th = float(params.get('cellprob_threshold', 0.0))

        if custom_path and Path(custom_path).exists():
            model = models.CellposeModel(gpu=gpu, pretrained_model=custom_path)
        else:
            model_type = str(params.get('pretrained', 'cpsam'))
            model = models.CellposeModel(gpu=gpu, pretrained_model=model_type)
        result = model.eval(image_2d, diameter=diameter, flow_threshold=flow_th, cellprob_threshold=cellprob_th)
        masks = result[0] if isinstance(result, tuple) else result
        return np.asarray(masks, dtype=np.int32)


class StarDistBackend(SegmentationBackend):
    name = 'StarDist'
    package_hint = 'pip install stardist'

    def is_available(self) -> bool:
        return find_spec('stardist') is not None

    def run(self, image_2d: np.ndarray, params: dict) -> np.ndarray:
        from stardist.models import StarDist2D
        from csbdeep.utils import normalize
        pretrained = str(params.get('pretrained', '2D_versatile_fluo'))
        model = StarDist2D.from_pretrained(pretrained)
        labels, _ = model.predict_instances(
            normalize(image_2d, 1, 99.8),
            prob_thresh=float(params.get('prob_thresh', 0.5)),
            nms_thresh=float(params.get('nms_thresh', 0.4)),
        )
        return np.asarray(labels, dtype=np.int32)


class SAMBackend(SegmentationBackend):
    name = 'SAM (Segment Anything)'
    package_hint = 'pip install segment-anything'

    def is_available(self) -> bool:
        return find_spec('segment_anything') is not None

    def run(self, image_2d: np.ndarray, params: dict) -> np.ndarray:
        from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
        ckpt = str(params.get('model_path', '')).strip()
        if not ckpt or not Path(ckpt).exists():
            raise ValueError('Provide a valid SAM checkpoint file (.pth).')
        model_type = str(params.get('pretrained', 'vit_b'))
        sam = sam_model_registry[model_type](checkpoint=ckpt)
        gen = SamAutomaticMaskGenerator(sam)
        norm = image_2d.astype(np.float64)
        lo, hi = np.percentile(norm, [1, 99.5])
        u8 = np.clip((norm - lo) / max(hi - lo, 1e-12) * 255, 0, 255).astype(np.uint8)
        rgb = np.stack([u8, u8, u8], axis=-1) if u8.ndim == 2 else u8[..., :3]
        masks = gen.generate(rgb)
        out = np.zeros(image_2d.shape[:2], dtype=np.int32)
        for idx, m in enumerate(masks, start=1):
            out[m['segmentation']] = idx
        return out


class CustomTorchONNXBackend(SegmentationBackend):
    name = 'Custom PyTorch / ONNX'
    package_hint = 'pip install torch onnxruntime'

    def is_available(self) -> bool:
        return find_spec('torch') is not None or find_spec('onnxruntime') is not None

    def run(self, image_2d: np.ndarray, params: dict) -> np.ndarray:
        model_path = Path(str(params.get('model_path', '')).strip())
        if not model_path.exists():
            raise ValueError('Select a valid .pt / .pth (TorchScript) or .onnx model file.')
        threshold = float(params.get('prob_thresh', 0.5))
        arr = image_2d.astype(np.float32)
        lo, hi = float(np.percentile(arr, 1)), float(np.percentile(arr, 99.5))
        norm = np.clip((arr - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        inp = norm[None, None, :, :]

        if model_path.suffix.lower() == '.onnx':
            import onnxruntime as ort
            sess = ort.InferenceSession(str(model_path))
            in_name = sess.get_inputs()[0].name
            pred = np.asarray(sess.run(None, {in_name: inp})[0])
        else:
            import torch
            model = torch.jit.load(str(model_path), map_location='cpu')
            model.eval()
            with torch.no_grad():
                pred = model(torch.from_numpy(inp)).cpu().numpy()

        pred_2d = np.squeeze(pred)
        if pred_2d.ndim == 3:
            # Multi-class logits/probs -> argmax or foreground channel
            if pred_2d.shape[0] <= 16:
                pred_2d = np.argmax(pred_2d, axis=0) if pred_2d.shape[0] > 2 else pred_2d[-1]
            else:
                pred_2d = pred_2d[..., 0]
        if np.issubdtype(pred_2d.dtype, np.floating):
            return cc_label(pred_2d >= threshold).astype(np.int32)
        return np.asarray(pred_2d, dtype=np.int32)


class SegmentationBackendRegistry:
    """Extensible registry of optional deep-learning segmentation backends."""

    def __init__(self):
        self._backends: dict[str, SegmentationBackend] = {}
        for backend in (CellposeBackend(), StarDistBackend(), SAMBackend(), CustomTorchONNXBackend()):
            self.register(backend)

    def register(self, backend: SegmentationBackend):
        self._backends[backend.name] = backend

    def list_backends(self) -> list[SegmentationBackend]:
        return list(self._backends.values())

    def get(self, name: str) -> SegmentationBackend | None:
        return self._backends.get(name)


SEGMENTATION_REGISTRY = SegmentationBackendRegistry()


def register_segmentation_backend(backend: SegmentationBackend):
    """Public API allowing custom user/lab models to plug into napari-lutify."""
    SEGMENTATION_REGISTRY.register(backend)


class ModelSegmentationDialog(QDialog):
    """Unified launcher for Cellpose, StarDist, SAM, and custom PyTorch/ONNX models."""

    def __init__(
        self,
        layers: list,
        *,
        current_t: int | None = None,
        current_z: int | None = None,
        axis_indices: dict[str, int] | None = None,
        layer_steps: dict | None = None,
        dims=None,
        parent=None,
    ):
        super().__init__(parent)
        self.layers = list(layers)
        self._current_t = current_t
        self._current_z = current_z
        self._axis_indices = dict(axis_indices or {})
        self._layer_steps = dict(layer_steps or {})
        self._dims = dims
        self.last_params: dict | None = None
        self.result_labels: np.ndarray | None = None
        self.result_layer = None
        self.result_name = ''

        self.setWindowTitle('Model Segmentation (Cellpose / StarDist / SAM / Custom)')
        self.resize(470, 340)
        layout = QVBoxLayout(self)
        form = QFormLayout()

        self.source_combo = QComboBox(self)
        for layer in self.layers:
            self.source_combo.addItem(channel_presentation(layer)[0], layer)
        form.addRow('Channel', self.source_combo)

        self.backend_combo = QComboBox(self)
        for b in SEGMENTATION_REGISTRY.list_backends():
            status = 'Available' if b.is_available() else 'Not installed'
            self.backend_combo.addItem(f'{b.name}  [{status}]', b.name)
        self.backend_combo.currentIndexChanged.connect(self._sync_backend)
        form.addRow('Backend', self.backend_combo)

        self.pretrained_edit = QLineEdit('cpsam')
        form.addRow('Pretrained Name', self.pretrained_edit)

        path_row = QHBoxLayout()
        self.model_path = QLineEdit()
        self.model_path.setPlaceholderText('Optional: custom Cellpose / PyTorch (.pt) / ONNX (.onnx) weights')
        browse = QPushButton('Browse…')
        browse.clicked.connect(self._browse_model)
        path_row.addWidget(self.model_path, 1)
        path_row.addWidget(browse)
        form.addRow('Custom Weights', path_row)

        self.diameter_spin = QDoubleSpinBox()
        self.diameter_spin.setRange(0.0, 500.0)
        self.diameter_spin.setSpecialValueText('Auto')
        form.addRow('Cell Diameter (px)', self.diameter_spin)

        self.thresh_spin = QDoubleSpinBox()
        self.thresh_spin.setRange(0.0, 1.0)
        self.thresh_spin.setSingleStep(0.05)
        self.thresh_spin.setValue(0.4)
        form.addRow('Flow / Prob Threshold', self.thresh_spin)

        self.gpu_cb = QCheckBox('Use GPU (CUDA) if available')
        form.addRow(self.gpu_cb)

        self.import_rois_cb = QCheckBox('Also create ROIs in ROI Manager')
        self.import_rois_cb.setChecked(True)
        form.addRow(self.import_rois_cb)

        layout.addLayout(form)
        self.hint_label = QLabel()
        self.hint_label.setWordWrap(True)
        layout.addWidget(self.hint_label)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel | QDialogButtonBox.StandardButton.Ok)
        self.run_btn = btns.button(QDialogButtonBox.StandardButton.Ok)
        self.run_btn.setText('Run Model')
        btns.accepted.connect(self._run_model)
        btns.rejected.connect(self.reject)
        layout.addWidget(btns)
        self._sync_backend()

    def _browse_model(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Select Model Weights', '', 'Models (*.pt *.pth *.onnx *);;All Files (*)')
        if path:
            self.model_path.setText(path)

    def _sync_backend(self):
        b = SEGMENTATION_REGISTRY.get(self.backend_combo.currentData())
        if b is None:
            return
        avail = b.is_available()
        self.run_btn.setEnabled(avail)
        if not avail:
            self.hint_label.setText(f'{b.name} is an optional dependency and is not installed. Install with: `{b.package_hint}`')
        else:
            self.hint_label.setText(f'{b.name} is ready. You can use a pretrained model or select custom weights.')

    def _run_model(self):
        b = SEGMENTATION_REGISTRY.get(self.backend_combo.currentData())
        layer = self.source_combo.currentData()
        if b is None or layer is None:
            return
        plane = extract_2d_plane(layer, t_index=self._current_t, z_index=self._current_z)
        if layer.rgb and plane.ndim == 3:
            plane = plane[..., :3].mean(axis=-1)
        params = {
            'pretrained': self.pretrained_edit.text().strip(),
            'model_path': self.model_path.text().strip(),
            'diameter': self.diameter_spin.value(),
            'flow_threshold': self.thresh_spin.value(),
            'prob_thresh': self.thresh_spin.value(),
            'use_gpu': self.gpu_cb.isChecked(),
        }
        try:
            labels = b.run(plane, params)
        except Exception as exc:
            QMessageBox.warning(self, 'Model Inference Failed', str(exc))
            return
        self.result_labels = labels
        self.result_layer = layer
        self.result_name = f'{channel_presentation(layer)[0]} - {b.name} Labels'
        self.accept()
