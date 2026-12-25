"""Multi-channel colocalization analysis with Costes threshold & bidirectional scatter-image linking (Section VII)."""

from __future__ import annotations

import math

import numpy as np
from qtpy.QtCore import QPointF, QRectF, Qt, Signal
from qtpy.QtGui import QColor, QImage, QPainter, QPalette, QPen
from qtpy.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QFileDialog, QHBoxLayout, QLabel, QMessageBox,
    QPushButton, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)
from scipy.stats import pearsonr, spearmanr

from ._display_tools import _axis_index, extract_2d_plane
from ._lut_controls import channel_presentation
from ._reader import get_frame_timestamps
from ._roi_manager import export_measurement_rows


# ---------------------------------------------------------------------------
# Pure Quantitative Colocalization Engine
# ---------------------------------------------------------------------------

def compute_costes_threshold(a: np.ndarray, b: np.ndarray, *, max_steps: int = 128) -> tuple[float, float, float, float]:
    """Compute Costes automatic intensity thresholds (t_a, t_b) via orthogonal regression.

    Returns (t_a, t_b, slope, intercept).
    """
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if x.size < 4 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0, 0.0, 1.0, 0.0

    # Orthogonal (Deming / PCA) linear regression: y = m*x + c
    mx, my = float(x.mean()), float(y.mean())
    dx, dy = x - mx, y - my
    sxx = float(np.dot(dx, dx))
    syy = float(np.dot(dy, dy))
    sxy = float(np.dot(dx, dy))
    if abs(sxy) < 1e-12:
        slope = 1.0
    else:
        slope = (syy - sxx + math.sqrt((syy - sxx) ** 2 + 4.0 * sxy * sxy)) / (2.0 * sxy)
        if slope <= 0:
            slope = max(1e-6, float(np.std(y) / np.std(x)))
    intercept = my - slope * mx

    lo_x, hi_x = float(np.min(x)), float(np.max(x))
    candidates = np.linspace(hi_x, lo_x, max_steps)
    best_ta, best_tb = lo_x, max(0.0, slope * lo_x + intercept)
    for ta in candidates:
        tb = slope * ta + intercept
        below = (x < ta) | (y < tb)
        n_below = int(np.count_nonzero(below))
        if n_below < 3:
            best_ta, best_tb = float(ta), float(tb)
            break
        xb, yb = x[below], y[below]
        if np.std(xb) < 1e-12 or np.std(yb) < 1e-12:
            best_ta, best_tb = float(ta), float(tb)
            break
        r_val = float(np.corrcoef(xb, yb)[0, 1])
        best_ta, best_tb = float(ta), float(tb)
        if r_val <= 0.0:
            break
    return best_ta, best_tb, float(slope), float(intercept)


def compute_colocalization(
    plane_a: np.ndarray,
    plane_b: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    thresh_a: float | None = None,
    thresh_b: float | None = None,
    use_costes: bool = True,
) -> dict:
    """Compute Pearson, Spearman, Manders M1/M2, Costes thresholds, and colocalization mask."""
    a = np.asarray(plane_a, dtype=np.float64)
    b = np.asarray(plane_b, dtype=np.float64)
    if a.ndim == 3:
        a = a[..., :3].mean(axis=-1)
    if b.ndim == 3:
        b = b[..., :3].mean(axis=-1)
    if a.shape != b.shape:
        raise ValueError(f'Channel shapes do not match: {a.shape} vs {b.shape}')

    roi_mask = np.ones(a.shape, dtype=bool) if mask is None else (np.asarray(mask, dtype=bool) & np.isfinite(a) & np.isfinite(b))
    roi_mask = roi_mask & np.isfinite(a) & np.isfinite(b)
    va = a[roi_mask]
    vb = b[roi_mask]
    n_px = int(va.size)

    if n_px < 3:
        return {
            'n_pixels': n_px, 'pearson_r': float('nan'), 'pearson_p': float('nan'),
            'spearman_r': float('nan'), 'spearman_p': float('nan'),
            'manders_m1': float('nan'), 'manders_m2': float('nan'),
            'costes_ta': 0.0, 'costes_tb': 0.0, 'slope': 1.0, 'intercept': 0.0,
            'overlap_pct': 0.0, 'coloc_mask': np.zeros(a.shape, dtype=bool),
        }

    if np.std(va) > 1e-12 and np.std(vb) > 1e-12:
        pr, pp = pearsonr(va, vb)
        sr, sp = spearmanr(va, vb)
    else:
        pr = pp = sr = sp = float('nan')

    costes_ta, costes_tb, slope, intercept = compute_costes_threshold(va, vb)
    ta = costes_ta if (use_costes or thresh_a is None) else float(thresh_a)
    tb = costes_tb if (use_costes or thresh_b is None) else float(thresh_b)

    # Manders split coefficients (thresholded)
    pos_a = np.maximum(0.0, va)
    pos_b = np.maximum(0.0, vb)
    sum_a = float(pos_a.sum())
    sum_b = float(pos_b.sum())
    m1 = float(pos_a[vb > tb].sum() / sum_a) if sum_a > 0 else float('nan')
    m2 = float(pos_b[va > ta].sum() / sum_b) if sum_b > 0 else float('nan')

    coloc_mask = roi_mask & (a > ta) & (b > tb)
    overlap_pct = float(coloc_mask.sum()) / max(1, n_px) * 100.0
    return {
        'n_pixels': n_px,
        'pearson_r': float(pr),
        'pearson_p': float(pp),
        'spearman_r': float(sr),
        'spearman_p': float(sp),
        'manders_m1': m1,
        'manders_m2': m2,
        'costes_ta': float(ta),
        'costes_tb': float(tb),
        'slope': slope,
        'intercept': intercept,
        'overlap_pct': overlap_pct,
        'coloc_mask': coloc_mask,
    }


def compute_colocalization_over_time(
    layer_a,
    layer_b,
    *,
    mask: np.ndarray | None = None,
    z_index: int | None = None,
    axis_indices: dict[str, int] | None = None,
    dims=None,
    use_costes: bool = True,
    allow_static_reference: bool = False,
) -> dict:
    """Compute Pearson r, Spearman rho, and Manders M1/M2 across valid paired T frames (Item 06).

    Validates spatial alignment (shape, scale, translate) and frame counts up front.
    Unpaired tail frames or TIFF missing pages are left as NaN rather than reusing the last frame.
    """
    from ._fluorescence import _contains_missing_plane
    from ._plane_cache import resolve_layer_lead_indices
    from ._reader import lutify_metadata

    data_a = layer_a.data[0] if getattr(layer_a, 'multiscale', False) else layer_a.data
    data_b = layer_b.data[0] if getattr(layer_b, 'multiscale', False) else layer_b.data
    shape_a = data_a.shape[-3:-1] if getattr(layer_a, 'rgb', False) else data_a.shape[-2:]
    shape_b = data_b.shape[-3:-1] if getattr(layer_b, 'rgb', False) else data_b.shape[-2:]
    if tuple(int(s) for s in shape_a) != tuple(int(s) for s in shape_b):
        raise ValueError(f'Colocalization spatial shape mismatch: {shape_a} vs {shape_b}.')
    s_a = np.asarray(getattr(layer_a, 'scale', (1.0, 1.0)), dtype=float)[-2:]
    s_b = np.asarray(getattr(layer_b, 'scale', (1.0, 1.0)), dtype=float)[-2:]
    if not np.allclose(s_a, s_b, rtol=1e-4, atol=1e-9):
        raise ValueError(f'Colocalization pixel calibration mismatch: {tuple(s_a)} vs {tuple(s_b)}.')
    t_a = np.asarray(getattr(layer_a, 'translate', (0.0, 0.0)), dtype=float)[-2:]
    t_b = np.asarray(getattr(layer_b, 'translate', (0.0, 0.0)), dtype=float)[-2:]
    if not np.allclose(t_a, t_b, rtol=1e-4, atol=1e-6):
        raise ValueError(f'Colocalization spatial origin/translate mismatch: {tuple(t_a)} vs {tuple(t_b)}.')

    t_ax_a = _axis_index(layer_a, ('t', 'time'))
    t_ax_b = _axis_index(layer_b, ('t', 'time'))
    n_t_a = int(data_a.shape[t_ax_a]) if t_ax_a is not None else 1
    n_t_b = int(data_b.shape[t_ax_b]) if t_ax_b is not None else 1
    n_t = max(n_t_a, n_t_b)
    times, time_unit = get_frame_timestamps(layer_a if n_t_a >= n_t_b else layer_b, n_t)

    mp_a = lutify_metadata(getattr(layer_a, 'metadata', {}) or {}, 'missing_tiff_planes', ()) or ()
    mp_b = lutify_metadata(getattr(layer_b, 'metadata', {}) or {}, 'missing_tiff_planes', ()) or ()

    pearson_arr = np.full(n_t, np.nan)
    m1_arr = np.full(n_t, np.nan)
    m2_arr = np.full(n_t, np.nan)
    spearman_arr = np.full(n_t, np.nan)
    missing_reasons: dict[int, str] = {}

    for t in range(n_t):
        a_in_range = (t < n_t_a) or (allow_static_reference and n_t_a == 1)
        b_in_range = (t < n_t_b) or (allow_static_reference and n_t_b == 1)
        if not a_in_range or not b_in_range:
            missing_reasons[t] = 'unpaired_frame'
            continue
        ta_idx = t if t < n_t_a else 0
        tb_idx = t if t < n_t_b else 0
        if mp_a:
            lead_a, _ = resolve_layer_lead_indices(layer_a, t_index=ta_idx, z_index=z_index, axis_indices=axis_indices, dims=dims)
            if _contains_missing_plane(mp_a, lead_a, tuple(int(s) for s in data_a.shape)):
                missing_reasons[t] = 'missing_page_a'
                continue
        if mp_b:
            lead_b, _ = resolve_layer_lead_indices(layer_b, t_index=tb_idx, z_index=z_index, axis_indices=axis_indices, dims=dims)
            if _contains_missing_plane(mp_b, lead_b, tuple(int(s) for s in data_b.shape)):
                missing_reasons[t] = 'missing_page_b'
                continue
        pa = extract_2d_plane(layer_a, t_index=ta_idx, z_index=z_index, axis_indices=axis_indices, dims=dims)
        pb = extract_2d_plane(layer_b, t_index=tb_idx, z_index=z_index, axis_indices=axis_indices, dims=dims)
        res = compute_colocalization(pa, pb, mask=mask, use_costes=use_costes)
        pearson_arr[t] = res['pearson_r']
        spearman_arr[t] = res['spearman_r']
        m1_arr[t] = res['manders_m1']
        m2_arr[t] = res['manders_m2']
    return {
        'frames': np.arange(n_t, dtype=int),
        'times': times,
        'time_unit': time_unit,
        'pearson_r': pearson_arr,
        'spearman_r': spearman_arr,
        'manders_m1': m1_arr,
        'manders_m2': m2_arr,
        'n_frames_a': n_t_a,
        'n_frames_b': n_t_b,
        'missing_reasons': missing_reasons,
    }


# ---------------------------------------------------------------------------
# Interactive 2D Scatter / Density Histogram with Bidirectional Brushing
# ---------------------------------------------------------------------------

class _CytofluorogramCanvas(QWidget):
    """2D intensity histogram / scatter plot supporting click-drag pixel brushing back onto the image."""

    brush_changed = Signal(float, float, float, float)  # (a_lo, a_hi, b_lo, b_hi)
    brush_cleared = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(360, 320)
        self._a = np.empty(0, dtype=np.float64)
        self._b = np.empty(0, dtype=np.float64)
        self._roi_a = np.empty(0, dtype=np.float64)
        self._roi_b = np.empty(0, dtype=np.float64)
        self._bounds = (0.0, 1.0, 0.0, 1.0)
        self._costes = (0.0, 0.0, 1.0, 0.0)
        self._names = ('Ch A', 'Ch B')
        self._log_density = True
        self._hist_qimg = QImage()
        self._brush_rect_data: tuple[float, float, float, float] | None = None
        self._drag_start: QPointF | None = None
        self._drag_end: QPointF | None = None

    def set_log_density(self, enabled: bool):
        self._log_density = bool(enabled)
        self._rebuild_hist_image()
        self.update()

    def set_data(self, plane_a: np.ndarray, plane_b: np.ndarray, name_a: str, name_b: str,
                 costes_tuple: tuple[float, float, float, float], roi_mask: np.ndarray | None = None):
        a = np.asarray(plane_a, dtype=np.float64)
        b = np.asarray(plane_b, dtype=np.float64)
        if a.ndim == 3:
            a = a[..., :3].mean(axis=-1)
        if b.ndim == 3:
            b = b[..., :3].mean(axis=-1)
        valid = np.isfinite(a) & np.isfinite(b)
        self._a = a[valid]
        self._b = b[valid]
        if roi_mask is not None and roi_mask.shape == a.shape and roi_mask.any():
            rm = valid & roi_mask
            self._roi_a = a[rm]
            self._roi_b = b[rm]
        else:
            self._roi_a = np.empty(0, dtype=np.float64)
            self._roi_b = np.empty(0, dtype=np.float64)
        self._names = (name_a, name_b)
        self._costes = costes_tuple
        if self._a.size:
            alo, ahi = float(self._a.min()), float(self._a.max())
            blo, bhi = float(self._b.min()), float(self._b.max())
            if ahi <= alo:
                ahi = alo + 1.0
            if bhi <= blo:
                bhi = blo + 1.0
            self._bounds = (alo, ahi, blo, bhi)
        self._rebuild_hist_image()
        self.update()

    def _rebuild_hist_image(self):
        bins = 128
        alo, ahi, blo, bhi = self._bounds
        if self._a.size == 0:
            self._hist_qimg = QImage()
            return
        H, _, _ = np.histogram2d(self._a, self._b, bins=bins, range=[[alo, ahi], [blo, bhi]])
        # Transpose so x=A, y=B (flipped vertically for screen coords)
        H = H.T[::-1, :]
        vals = np.log10(H + 1.0) if self._log_density else H
        vmax = float(vals.max())
        norm = vals / vmax if vmax > 0 else vals
        # Viridis-inspired dark-to-bright density colormap
        rgb = np.zeros((bins, bins, 3), dtype=np.uint8)
        nonzero = H > 0
        rgb[nonzero, 0] = np.clip(norm[nonzero] * 255 * 1.4 - 40, 20, 255).astype(np.uint8)
        rgb[nonzero, 1] = np.clip(norm[nonzero] * 255 * 1.1 + 30, 30, 255).astype(np.uint8)
        rgb[nonzero, 2] = np.clip((1.0 - norm[nonzero] * 0.6) * 200, 35, 220).astype(np.uint8)
        # Highlight ROI pixels in bright cyan/yellow when an ROI is active
        if self._roi_a.size > 0:
            Hr, _, _ = np.histogram2d(self._roi_a, self._roi_b, bins=bins, range=[[alo, ahi], [blo, bhi]])
            Hr = Hr.T[::-1, :] > 0
            rgb[Hr] = np.array([250, 204, 21], dtype=np.uint8)
        rgb = np.ascontiguousarray(rgb)
        self._hist_qimg = QImage(rgb.data, bins, bins, bins * 3, QImage.Format.Format_RGB888).copy()

    def _plot_rect(self) -> QRectF:
        return QRectF(56, 16, max(60, self.width() - 74), max(60, self.height() - 56))

    def _data_to_screen(self, va: float, vb: float, rect: QRectF) -> QPointF:
        alo, ahi, blo, bhi = self._bounds
        x = rect.left() + (va - alo) / max(ahi - alo, 1e-12) * rect.width()
        y = rect.bottom() - (vb - blo) / max(bhi - blo, 1e-12) * rect.height()
        return QPointF(x, y)

    def _screen_to_data(self, pos: QPointF, rect: QRectF) -> tuple[float, float]:
        alo, ahi, blo, bhi = self._bounds
        fx = float(np.clip((pos.x() - rect.left()) / max(rect.width(), 1.0), 0.0, 1.0))
        fy = float(np.clip((rect.bottom() - pos.y()) / max(rect.height(), 1.0), 0.0, 1.0))
        return alo + fx * (ahi - alo), blo + fy * (bhi - blo)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        pal = self.palette()
        painter.fillRect(self.rect(), pal.color(QPalette.ColorRole.Base))
        ink = pal.color(QPalette.ColorRole.Text)
        rect = self._plot_rect()
        painter.fillRect(rect, QColor('#0c0f14'))
        if not self._hist_qimg.isNull():
            painter.drawImage(rect, self._hist_qimg)

        # Costes threshold lines & regression line
        ta, tb, slope, intercept = self._costes
        alo, ahi, blo, bhi = self._bounds
        painter.save()
        painter.setClipRect(rect)
        p_t = self._data_to_screen(ta, tb, rect)
        painter.setPen(QPen(QColor('#f97316'), 1.2, Qt.PenStyle.DashLine))
        painter.drawLine(QPointF(p_t.x(), rect.top()), QPointF(p_t.x(), rect.bottom()))
        painter.drawLine(QPointF(rect.left(), p_t.y()), QPointF(rect.right(), p_t.y()))

        # Regression line
        p1 = self._data_to_screen(alo, slope * alo + intercept, rect)
        p2 = self._data_to_screen(ahi, slope * ahi + intercept, rect)
        painter.setPen(QPen(QColor('#38bdf8'), 1.3))
        painter.drawLine(p1, p2)

        # Brushed rectangle
        if self._brush_rect_data is not None:
            a0, a1, b0, b1 = self._brush_rect_data
            s0 = self._data_to_screen(a0, b1, rect)
            s1 = self._data_to_screen(a1, b0, rect)
            br = QRectF(s0, s1).normalized()
            fill = QColor('#22d3ee')
            fill.setAlpha(55)
            painter.fillRect(br, fill)
            painter.setPen(QPen(QColor('#22d3ee'), 1.8))
            painter.drawRect(br)
        elif self._drag_start is not None and self._drag_end is not None:
            dr = QRectF(self._drag_start, self._drag_end).normalized()
            painter.setPen(QPen(QColor('#22d3ee'), 1.5, Qt.PenStyle.DashLine))
            painter.drawRect(dr)
        painter.restore()

        painter.setPen(ink)
        painter.drawRect(rect)
        for frac in (0.0, 0.5, 1.0):
            gx = rect.left() + frac * rect.width()
            gy = rect.bottom() - frac * rect.height()
            painter.drawText(QRectF(gx - 28, rect.bottom() + 4, 56, 15), Qt.AlignmentFlag.AlignCenter,
                             f'{alo + frac * (ahi - alo):.4g}')
            painter.drawText(QRectF(2, gy - 8, 50, 16), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                             f'{blo + frac * (bhi - blo):.4g}')
        painter.drawText(QRectF(rect.left(), rect.bottom() + 20, rect.width(), 16), Qt.AlignmentFlag.AlignCenter,
                         f'{self._names[0]} (Drag box to highlight pixels on image)')
        painter.save()
        painter.translate(14, rect.center().y())
        painter.rotate(-90)
        painter.drawText(QRectF(-70, -8, 140, 16), Qt.AlignmentFlag.AlignCenter, self._names[1])
        painter.restore()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.RightButton:
            self._brush_rect_data = None
            self.brush_cleared.emit()
            self.update()
            return
        ev_pos = event.position() if hasattr(event, 'position') else event.localPos()
        if event.button() == Qt.MouseButton.LeftButton and self._plot_rect().contains(ev_pos):
            self._drag_start = ev_pos
            self._drag_end = ev_pos
            self._brush_rect_data = None
            self.update()

    def mouseMoveEvent(self, event):
        if self._drag_start is not None:
            self._drag_end = event.position() if hasattr(event, 'position') else event.localPos()
            self.update()

    def mouseReleaseEvent(self, event):
        if self._drag_start is not None and event.button() == Qt.MouseButton.LeftButton:
            rect = self._plot_rect()
            a0, b0 = self._screen_to_data(self._drag_start, rect)
            ev_pos = event.position() if hasattr(event, 'position') else event.localPos()
            a1, b1 = self._screen_to_data(ev_pos, rect)
            self._drag_start = self._drag_end = None
            lo_a, hi_a = sorted((a0, a1))
            lo_b, hi_b = sorted((b0, b1))
            if hi_a > lo_a and hi_b > lo_b:
                self._brush_rect_data = (lo_a, hi_a, lo_b, hi_b)
                self.brush_changed.emit(lo_a, hi_a, lo_b, hi_b)
            else:
                self._brush_rect_data = None
                self.brush_cleared.emit()
            self.update()


class ColocalizationDialog(QDialog):
    """Interactive Colocalization Analysis window with bidirectional Scatter <-> Image linking."""

    highlight_mask_changed = Signal(object, np.ndarray)  # (ref_layer, bool_mask)
    highlight_cleared = Signal()
    coloc_mask_layer_requested = Signal(object, np.ndarray, str)

    def __init__(self, layers: list, rois: list, *, current_t: int | None = None,
                 current_z: int | None = None, parent=None):
        super().__init__(parent)
        self.layers = list(layers)
        self.rois = list(rois)
        self._current_t = current_t
        self._current_z = current_z
        self._last_result: dict | None = None
        self._plane_a: np.ndarray | None = None
        self._plane_b: np.ndarray | None = None
        self._time_course: dict | None = None

        self.setWindowTitle('Multi-Channel Colocalization Analysis')
        self.resize(820, 560)
        root = QVBoxLayout(self)

        # Controls row
        top = QHBoxLayout()
        top.addWidget(QLabel('Channel A:'))
        self.ch_a = QComboBox()
        top.addWidget(self.ch_a)
        top.addWidget(QLabel('Channel B:'))
        self.ch_b = QComboBox()
        top.addWidget(self.ch_b)
        for layer in self.layers:
            cname = channel_presentation(layer)[0]
            self.ch_a.addItem(cname, layer)
            self.ch_b.addItem(cname, layer)
        if len(self.layers) >= 2:
            self.ch_b.setCurrentIndex(1)

        top.addWidget(QLabel('ROI:'))
        self.roi_combo = QComboBox()
        self.roi_combo.addItem('Full Image', None)
        for r in self.rois:
            self.roi_combo.addItem(f'{r.name} ({r.group})', r)
        top.addWidget(self.roi_combo)

        self.log_cb = QCheckBox('Log Density')
        self.log_cb.setChecked(True)
        top.addWidget(self.log_cb)
        top.addStretch(1)
        root.addLayout(top)

        # Main split: cytofluorogram + metrics table
        body = QHBoxLayout()
        self.scatter = _CytofluorogramCanvas(self)
        self.scatter.brush_changed.connect(self._on_scatter_brushed)
        self.scatter.brush_cleared.connect(self.highlight_cleared.emit)
        body.addWidget(self.scatter, 3)

        right = QVBoxLayout()
        self.metrics_table = QTableWidget(9, 2, self)
        self.metrics_table.setHorizontalHeaderLabels(('Metric', 'Value'))
        self.metrics_table.verticalHeader().hide()
        self.metrics_table.horizontalHeader().setStretchLastSection(True)
        right.addWidget(self.metrics_table, 1)

        add_mask_btn = QPushButton('Add Colocalization Mask Layer')
        add_mask_btn.clicked.connect(self._emit_coloc_layer)
        right.addWidget(add_mask_btn)

        tc_btn = QPushButton('Compute Time-Course Colocalization')
        tc_btn.clicked.connect(self._compute_time_course)
        right.addWidget(tc_btn)

        export_btn = QPushButton('Export Report (CSV / XLSX)…')
        export_btn.clicked.connect(self._export)
        right.addWidget(export_btn)
        body.addLayout(right, 2)
        root.addLayout(body, 1)

        self.status_label = QLabel('Tip: Drag a rectangle on the scatter plot to highlight those pixels on the image; right-click clears.')
        root.addWidget(self.status_label)

        self.ch_a.currentIndexChanged.connect(self._recompute)
        self.ch_b.currentIndexChanged.connect(self._recompute)
        self.roi_combo.currentIndexChanged.connect(self._recompute)
        self.log_cb.toggled.connect(self.scatter.set_log_density)
        self._recompute()

    def _recompute(self):
        la = self.ch_a.currentData()
        lb = self.ch_b.currentData()
        if la is None or lb is None:
            return
        pa = extract_2d_plane(la, t_index=self._current_t, z_index=self._current_z)
        pb = extract_2d_plane(lb, t_index=self._current_t, z_index=self._current_z)
        self._plane_a, self._plane_b = pa, pb
        roi = self.roi_combo.currentData()
        mask = roi.to_mask(pa.shape[:2]) if roi is not None else None
        res = compute_colocalization(pa, pb, mask=mask, use_costes=True)
        self._last_result = res

        self.scatter.set_data(
            pa, pb, channel_presentation(la)[0], channel_presentation(lb)[0],
            (res['costes_ta'], res['costes_tb'], res['slope'], res['intercept']),
            roi_mask=mask,
        )
        rows = (
            ("Pearson's r", self._fmt(res['pearson_r'])),
            ("Pearson p-value", self._fmt(res['pearson_p'])),
            ("Spearman's ρ", self._fmt(res['spearman_r'])),
            ("Manders' M1 (A in B)", self._fmt(res['manders_m1'])),
            ("Manders' M2 (B in A)", self._fmt(res['manders_m2'])),
            ("Costes Threshold A", self._fmt(res['costes_ta'])),
            ("Costes Threshold B", self._fmt(res['costes_tb'])),
            ("Colocalized Area (%)", f"{res['overlap_pct']:.2f}%"),
            ("Sampled Pixels", str(res['n_pixels'])),
        )
        for r, (k, v) in enumerate(rows):
            self.metrics_table.setItem(r, 0, QTableWidgetItem(k))
            self.metrics_table.setItem(r, 1, QTableWidgetItem(v))

    @staticmethod
    def _fmt(v: float) -> str:
        return '—' if not math.isfinite(v) else f'{v:.4g}'

    def _on_scatter_brushed(self, a0: float, a1: float, b0: float, b1: float):
        if self._plane_a is None or self._plane_b is None:
            return
        pa = self._plane_a[..., :3].mean(axis=-1) if self._plane_a.ndim == 3 else self._plane_a
        pb = self._plane_b[..., :3].mean(axis=-1) if self._plane_b.ndim == 3 else self._plane_b
        mask = (pa >= a0) & (pa <= a1) & (pb >= b0) & (pb <= b1)
        self.status_label.setText(f'Brushed selection: {int(mask.sum())} pixels highlighted on image canvas.')
        self.highlight_mask_changed.emit(self.ch_a.currentData(), mask)

    def _emit_coloc_layer(self):
        if self._last_result is None:
            return
        la, lb = self.ch_a.currentData(), self.ch_b.currentData()
        name = f'Coloc ({channel_presentation(la)[0]} & {channel_presentation(lb)[0]})'
        self.coloc_mask_layer_requested.emit(la, self._last_result['coloc_mask'].astype(np.uint8), name)

    def _compute_time_course(self):
        la, lb = self.ch_a.currentData(), self.ch_b.currentData()
        if la is None or lb is None:
            return
        roi = self.roi_combo.currentData()
        mask = roi.to_mask(self._plane_a.shape[:2]) if (roi is not None and self._plane_a is not None) else None
        tc = compute_colocalization_over_time(la, lb, mask=mask, z_index=self._current_z)
        self._time_course = tc
        dlg = QDialog(self)
        dlg.setWindowTitle('Colocalization Over Time')
        dlg.resize(560, 340)
        vbox = QVBoxLayout(dlg)
        tbl = QTableWidget(len(tc['frames']), 5, dlg)
        tbl.setHorizontalHeaderLabels(('Frame', f"Time ({tc['time_unit']})", "Pearson's r", 'M1', 'M2'))
        tbl.verticalHeader().hide()
        tbl.horizontalHeader().setStretchLastSection(True)
        for i in range(len(tc['frames'])):
            vals = (str(tc['frames'][i]), f"{tc['times'][i]:.4g}",
                    self._fmt(tc['pearson_r'][i]), self._fmt(tc['manders_m1'][i]), self._fmt(tc['manders_m2'][i]))
            for c, txt in enumerate(vals):
                tbl.setItem(i, c, QTableWidgetItem(txt))
        vbox.addWidget(tbl)
        dlg.exec()

    def _export(self):
        if self._last_result is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, 'Export Colocalization Report', 'colocalization.xlsx',
                                              'Excel Workbook (*.xlsx);;CSV File (*.csv)')
        if not path:
            return
        rows = [{
            'Channel A': self.ch_a.currentText(),
            'Channel B': self.ch_b.currentText(),
            'ROI': self.roi_combo.currentText(),
            'Pearson r': self._last_result['pearson_r'],
            'Pearson p': self._last_result['pearson_p'],
            'Spearman rho': self._last_result['spearman_r'],
            'Manders M1': self._last_result['manders_m1'],
            'Manders M2': self._last_result['manders_m2'],
            'Costes Thresh A': self._last_result['costes_ta'],
            'Costes Thresh B': self._last_result['costes_tb'],
            'Colocalized %': self._last_result['overlap_pct'],
            'Pixels': self._last_result['n_pixels'],
        }]
        export_measurement_rows(path, rows)

    def done(self, result):
        self.highlight_cleared.emit()
        super().done(result)
