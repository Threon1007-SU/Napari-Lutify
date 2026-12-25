"""Display workstation tools: Image Properties, Link Views comparison, and Magnifier."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
from math import ceil, floor, log10, sqrt

import numpy as np
from napari.utils.colormaps import Colormap
from qtpy.QtCore import QPointF, QRectF, Qt, Signal
from qtpy.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from qtpy.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QGridLayout,
    QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget, QListWidgetItem,
    QMessageBox, QPushButton, QSlider, QSpinBox, QTableWidget, QTableWidgetItem,
    QTabWidget, QToolButton, QVBoxLayout, QWidget,
)

from ._lut_controls import channel_presentation
from ._plane_cache import get_cached_2d_plane
from ._reader import (
    WAVELENGTHS, apply_calibration_override, apply_channel_override,
    extract_image_properties, lutify_metadata,
)


def _layer_pixel_size_um(layer) -> tuple[float | None, float | None]:
    """Return `(py_um, px_um)` for the last two spatial axes using live physical scale first (Item 02)."""
    if len(layer.scale) >= 2 and len(layer.units) >= 2:
        try:
            py_val = float((layer.scale[-2] * layer.units[-2]).to('micrometer').magnitude)
            px_val = float((layer.scale[-1] * layer.units[-1]).to('micrometer').magnitude)
            if py_val > 0 and px_val > 0 and np.isfinite(py_val) and np.isfinite(px_val):
                return py_val, px_val
        except Exception:
            pass
    px = lutify_metadata(layer.metadata, 'pixel_size_um')
    if px is not None and len(px) >= 2:
        py_val, px_val = px[-2], px[-1]
        if py_val and px_val and py_val > 0 and px_val > 0:
            return float(py_val), float(px_val)
    return None, None


def _axis_index(layer, names: tuple[str, ...]) -> int | None:
    for idx, label in enumerate(layer.axis_labels):
        if str(label).strip().casefold() in names:
            return idx
    return None


def extract_2d_plane(
    layer,
    t_index: int | None = None,
    z_index: int | None = None,
    *,
    axis_indices: dict[str, int] | None = None,
    step_override: tuple | None = None,
    dims=None,
    data_revision: int = 0,
) -> np.ndarray:
    """Slice a single 2D (or 2D RGB) plane using the shared raw-plane cache."""
    return get_cached_2d_plane(
        layer,
        t_index=t_index,
        z_index=z_index,
        axis_indices=axis_indices,
        step_override=step_override,
        dims=dims,
        data_revision=data_revision,
    )


@dataclass(frozen=True)
class ChannelLUTSpec:
    """Thread-safe immutable snapshot of one channel's visual display mapping (excluding histogram-only flags)."""

    layer_id: int
    channel_index: int
    name: str
    color_hex: str
    contrast_limits: tuple[float, float]
    gamma: float
    opacity: float
    visible: bool
    is_rgb: bool
    colormap_name: str
    colormap_colors: np.ndarray          # (N, 4) float32
    colormap_controls: np.ndarray        # (N,) float32
    colormap_interpolation: str          # 'linear' | 'zero'
    blending: str = 'additive'
    colormap_digest: str = ''

    def cache_key(self, dtype_str: str) -> tuple:
        return (
            str(dtype_str),
            round(float(self.contrast_limits[0]), 9),
            round(float(self.contrast_limits[1]), 9),
            round(float(self.gamma), 9),
            round(float(self.opacity), 9),
            bool(self.is_rgb),
            self.colormap_digest,
            self.colormap_interpolation,
        )


def snapshot_channel_lut_spec(layer, *, channel_index: int = 0) -> ChannelLUTSpec:
    """Capture an immutable, thread-safe display spec from a live napari Image layer."""
    cname, ccol = channel_presentation(layer)
    cmap = layer.colormap
    colors = np.ascontiguousarray(np.asarray(cmap.colors, dtype=np.float32))
    controls = np.ascontiguousarray(np.asarray(cmap.controls, dtype=np.float32))
    interp = str(getattr(cmap, 'interpolation', 'linear'))
    if '.' in interp:
        interp = interp.split('.')[-1].lower()
    h = hashlib.blake2b(digest_size=12)
    h.update(colors.tobytes())
    h.update(controls.tobytes())
    h.update(interp.encode('ascii', errors='ignore'))
    lo, hi = layer.contrast_limits
    return ChannelLUTSpec(
        layer_id=id(layer),
        channel_index=int(channel_index),
        name=str(cname),
        color_hex=str(ccol),
        contrast_limits=(float(lo), float(hi)),
        gamma=float(layer.gamma),
        opacity=float(layer.opacity),
        visible=bool(layer.visible),
        is_rgb=bool(getattr(layer, 'rgb', False)),
        colormap_name=str(getattr(cmap, 'name', 'gray')),
        colormap_colors=colors,
        colormap_controls=controls,
        colormap_interpolation=interp,
        blending=str(getattr(layer, 'blending', 'additive')),
        colormap_digest=h.hexdigest(),
    )


_LUT_CACHE: OrderedDict[tuple, np.ndarray] = OrderedDict()
_LUT_CACHE_MAX = 64


def _apply_cmap_1d(norm_1d: np.ndarray, spec: ChannelLUTSpec) -> np.ndarray:
    """Evaluate a snapshotted napari Colormap on 1D normalized [0, 1] values -> (N, 3) float32."""
    cmap = Colormap(
        colors=spec.colormap_colors,
        controls=spec.colormap_controls,
        interpolation=spec.colormap_interpolation,
        name=spec.colormap_name,
    )
    rgba = cmap.map(norm_1d)
    return np.ascontiguousarray(rgba[..., :3], dtype=np.float32)


def build_channel_lut(spec: ChannelLUTSpec, dtype) -> np.ndarray | None:
    """Precompute an exact 256-entry (uint8) or 65,536-entry (uint16) float32 RGB LUT.

    Returns None for float, signed/32-bit integer, or RGB inputs (which use exact direct mapping).
    """
    if spec.is_rgb:
        return None
    dt = np.dtype(dtype)
    if dt == np.uint8:
        n_entries = 256
    elif dt == np.uint16:
        n_entries = 65536
    else:
        return None

    key = spec.cache_key(dt.str)
    cached = _LUT_CACHE.get(key)
    if cached is not None:
        _LUT_CACHE.move_to_end(key)
        return cached

    lo, hi = spec.contrast_limits
    denom = max(float(hi) - float(lo), 1e-12)
    vals = np.arange(n_entries, dtype=np.float32)
    norm = np.clip((vals - np.float32(lo)) / np.float32(denom), 0.0, 1.0)
    gamma = float(spec.gamma)
    if gamma != 1.0:
        norm = np.power(norm, np.float32(gamma))
    rgb = _apply_cmap_1d(norm, spec)
    opacity = float(spec.opacity)
    if opacity != 1.0:
        rgb *= np.float32(opacity)

    _LUT_CACHE[key] = rgb
    while len(_LUT_CACHE) > _LUT_CACHE_MAX:
        _LUT_CACHE.popitem(last=False)
    return rgb


def map_single_channel_float(
    plane: np.ndarray,
    spec: ChannelLUTSpec,
    lut: np.ndarray | None = None,
) -> np.ndarray:
    """Map one 2D raw plane to float32 (H, W, 3) display contributions matching napari's pipeline."""
    arr = np.asarray(plane)
    if spec.is_rgb and arr.ndim == 3 and arr.shape[-1] >= 3:
        if np.issubdtype(arr.dtype, np.integer):
            hi = float(np.iinfo(arr.dtype).max)
            rgb = np.clip(arr[..., :3].astype(np.float32) / np.float32(max(hi, 1.0)), 0.0, 1.0)
        else:
            rgb = np.clip(arr[..., :3].astype(np.float32), 0.0, 1.0)
        if float(spec.opacity) != 1.0:
            rgb *= np.float32(spec.opacity)
        return rgb

    if lut is None:
        lut = build_channel_lut(spec, arr.dtype)
    if lut is not None:
        return lut[arr]

    lo, hi = spec.contrast_limits
    denom = max(float(hi) - float(lo), 1e-12)
    norm = np.clip((arr.astype(np.float32) - np.float32(lo)) / np.float32(denom), 0.0, 1.0)
    gamma = float(spec.gamma)
    if gamma != 1.0:
        norm = np.power(norm, np.float32(gamma))
    rgb = _apply_cmap_1d(norm.ravel(), spec).reshape(*norm.shape, 3)
    if float(spec.opacity) != 1.0:
        rgb *= np.float32(spec.opacity)
    return rgb


def composite_channel_contributions(
    contribs: list[np.ndarray],
    *,
    out_u8: np.ndarray | None = None,
    accum_buf: np.ndarray | None = None,
) -> np.ndarray:
    """Sum float32 channel contributions using additive merge, then clamp, round, and quantize to uint8."""
    if not contribs:
        return np.zeros((16, 16, 3), dtype=np.uint8)
    first = contribs[0]
    shape = first.shape
    if len(contribs) == 1:
        merged = first
    else:
        if accum_buf is not None and accum_buf.shape == shape and accum_buf.dtype == np.float32:
            np.copyto(accum_buf, first)
            merged = accum_buf
        else:
            merged = first.astype(np.float32, copy=True)
        for c in contribs[1:]:
            if c.shape[:2] == shape[:2]:
                np.add(merged, c, out=merged)
        np.clip(merged, 0.0, 1.0, out=merged)

    if out_u8 is not None and out_u8.shape == shape and out_u8.dtype == np.uint8:
        tmp = np.multiply(merged, np.float32(255.0))
        np.add(tmp, np.float32(0.5), out=tmp)
        np.clip(tmp, 0.0, 255.0, out=tmp)
        np.copyto(out_u8, tmp, casting='unsafe')
        return out_u8
    return np.clip(merged * np.float32(255.0) + np.float32(0.5), 0.0, 255.0).astype(np.uint8)


def render_channels_rgb(
    layers,
    *,
    t_index: int | None = None,
    z_index: int | None = None,
    axis_indices: dict[str, int] | None = None,
    layer_steps: dict | None = None,
    selected_channel_name: str | None = None,
    dims=None,
) -> np.ndarray:
    """Composite one or more napari Image layers into an uint8 (H, W, 3) RGB image."""
    active = []
    for idx, layer in enumerate(layers):
        if not layer.visible:
            continue
        cname = channel_presentation(layer)[0]
        if selected_channel_name and selected_channel_name != 'All' and cname != selected_channel_name:
            continue
        active.append((idx, layer))
    if not active and layers:
        active = [(0, layers[0])]
    if not active:
        return np.zeros((16, 16, 3), dtype=np.uint8)

    contribs = []
    for idx, layer in active:
        step_ov = None
        if layer_steps:
            step_ov = layer_steps.get(layer) if layer in layer_steps else layer_steps.get(id(layer))
        plane = extract_2d_plane(
            layer, t_index=t_index, z_index=z_index,
            axis_indices=axis_indices, step_override=step_ov, dims=dims,
        )
        spec = snapshot_channel_lut_spec(layer, channel_index=idx)
        contribs.append(map_single_channel_float(plane, spec))
    return composite_channel_contributions(contribs)


def _numpy_rgb_to_qimage(rgb: np.ndarray) -> QImage:
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w, _ = rgb.shape
    img = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888)
    return img.copy()


def _nice_scale_bar_um(max_um: float) -> float:
    if max_um <= 0 or not np.isfinite(max_um):
        return 1.0
    power = 10.0 ** floor(log10(max_um))
    for mult in (5, 2, 1):
        if mult * power <= max_um:
            return mult * power
    return power


def _format_um(um: float) -> str:
    if um >= 1000:
        return f'{um / 1000:.4g} mm'
    if um >= 1:
        return f'{um:.4g} µm'
    return f'{um * 1000:.4g} nm'


# ---------------------------------------------------------------------------
# Section I.4: Image Properties Dialog
# ---------------------------------------------------------------------------

class ImagePropertiesDialog(QDialog):
    """Display and edit microscopy metadata, calibration, and channel mappings."""

    _PROP_ROWS = (
        ('image_size', 'Image Size', False),
        ('bit_depth', 'Bit Depth', False),
        ('significant_bits', 'Significant Bits', True),
        ('pixel_size_x_um', 'Pixel Size X (µm)', True),
        ('pixel_size_y_um', 'Pixel Size Y (µm)', True),
        ('z_step_um', 'Z Step (µm)', True),
        ('time_interval_s', 'Time Interval (s)', True),
        ('frames', 'Frames (T)', False),
        ('z_slices', 'Z Slices', False),
        ('channels', 'Channels', False),
        ('objective', 'Objective', True),
        ('exposure', 'Exposure', True),
        ('laser_power', 'Laser Power', True),
        ('acquisition_date', 'Acquisition Date', True),
    )
    _COLORMAP_OPTIONS = ('green', 'red', 'blue', 'cyan', 'magenta', 'yellow', 'gray')

    def __init__(self, group_name: str, layers: list, parent=None):
        super().__init__(parent)
        self.layers = list(layers)
        self.setWindowTitle(f'Image Properties — {group_name}')
        self.resize(620, 500)
        layout = QVBoxLayout(self)

        tabs = QTabWidget(self)
        layout.addWidget(tabs, 1)

        # Tab 1: Properties
        prop_tab = QWidget()
        prop_layout = QVBoxLayout(prop_tab)
        info = QLabel('Auto-detected fields are labeled with their source. Edit any highlighted field to fill missing metadata or override calibration.')
        info.setWordWrap(True)
        prop_layout.addWidget(info)

        self.prop_table = QTableWidget(len(self._PROP_ROWS), 3, prop_tab)
        self.prop_table.setHorizontalHeaderLabels(('Parameter', 'Value', 'Source'))
        self.prop_table.verticalHeader().hide()
        hdr = self.prop_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)

        self._initial_props = extract_image_properties(self.layers)
        for row, (key, label, editable) in enumerate(self._PROP_ROWS):
            entry = self._initial_props.get(key, {'value': None, 'source': 'Not recorded'})
            val = entry.get('value')
            src = entry.get('source', 'Not recorded')
            name_item = QTableWidgetItem(label)
            name_item.setFlags(name_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.prop_table.setItem(row, 0, name_item)

            val_str = '' if val is None else (f'{val:.6g}' if isinstance(val, float) else str(val))
            val_item = QTableWidgetItem(val_str)
            if not editable:
                val_item.setFlags(val_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.prop_table.setItem(row, 1, val_item)

            src_item = QTableWidgetItem(str(src))
            src_item.setFlags(src_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.prop_table.setItem(row, 2, src_item)
        prop_layout.addWidget(self.prop_table, 1)
        tabs.addTab(prop_tab, 'Properties & Calibration')

        # Tab 2: Channels
        ch_tab = QWidget()
        ch_layout = QVBoxLayout(ch_tab)
        ch_hint = QLabel('Correct misidentified channels (for example, reassigning 488 misread as 405). Changing wavelength updates default name and colormap.')
        ch_hint.setWordWrap(True)
        ch_layout.addWidget(ch_hint)

        self.channel_table = QTableWidget(len(self.layers), 6, ch_tab)
        self.channel_table.setHorizontalHeaderLabels(
            ('#', 'Original Name', 'Excitation (nm)', 'Display Name', 'Wavelength', 'Colormap')
        )
        self.channel_table.verticalHeader().hide()
        ch_hdr = self.channel_table.horizontalHeader()
        ch_hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        ch_hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        ch_hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        ch_hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        ch_hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        ch_hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)

        self._ch_controls = []
        wl_choices = ['(Keep)', ''] + sorted(WAVELENGTHS.keys(), key=int)
        for row, layer in enumerate(self.layers):
            idx_item = QTableWidgetItem(str(row + 1))
            idx_item.setFlags(idx_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.channel_table.setItem(row, 0, idx_item)

            orig = str(layer.metadata.get('channel_original_name') or layer.name)
            orig_item = QTableWidgetItem(orig)
            orig_item.setFlags(orig_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.channel_table.setItem(row, 1, orig_item)

            exc = layer.metadata.get('channel_excitation_nm')
            exc_item = QTableWidgetItem('—' if exc is None else f'{float(exc):.4g}')
            exc_item.setFlags(exc_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.channel_table.setItem(row, 2, exc_item)

            name_edit = QLineEdit(lutify_metadata(layer.metadata, 'name') or layer.name)
            self.channel_table.setCellWidget(row, 3, name_edit)

            wl_combo = QComboBox()
            for wl in wl_choices:
                wl_combo.addItem('None' if wl == '' else wl, wl)
            cur_wl = layer.metadata.get('channel_wavelength')
            if cur_wl in WAVELENGTHS:
                wl_combo.setCurrentIndex(wl_combo.findData(cur_wl))
            else:
                wl_combo.setCurrentIndex(0)
            self.channel_table.setCellWidget(row, 4, wl_combo)

            cm_combo = QComboBox()
            cur_cm = layer.colormap.name
            opts = list(self._COLORMAP_OPTIONS)
            if cur_cm not in opts:
                opts.insert(0, cur_cm)
            cm_combo.addItems(opts)
            cm_combo.setCurrentText(cur_cm)
            self.channel_table.setCellWidget(row, 5, cm_combo)

            def _on_wl(index, ne=name_edit, wc=wl_combo, cc=cm_combo):
                wl_val = wc.itemData(index)
                if wl_val in WAVELENGTHS:
                    ne.setText(wl_val)
                    cc.setCurrentText(WAVELENGTHS[wl_val][0])

            wl_combo.currentIndexChanged.connect(_on_wl)
            self._ch_controls.append((layer, name_edit, wl_combo, cm_combo))
        ch_layout.addWidget(self.channel_table, 1)
        tabs.addTab(ch_tab, 'Channel Identification')

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._apply_and_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _parse_float(self, text: str) -> float | None:
        text = text.strip()
        if not text:
            return None
        try:
            v = float(text)
            return v if np.isfinite(v) and v > 0 else None
        except ValueError:
            return None

    def _apply_and_accept(self):
        edits = {}
        for row, (key, _label, editable) in enumerate(self._PROP_ROWS):
            if not editable:
                continue
            text = self.prop_table.item(row, 1).text().strip()
            old = self._initial_props.get(key, {}).get('value')
            old_str = '' if old is None else (f'{old:.6g}' if isinstance(old, float) else str(old))
            if text != old_str:
                edits[key] = text

        px_x = self._parse_float(edits['pixel_size_x_um']) if 'pixel_size_x_um' in edits else None
        px_y = self._parse_float(edits['pixel_size_y_um']) if 'pixel_size_y_um' in edits else None
        z_step = self._parse_float(edits['z_step_um']) if 'z_step_um' in edits else None
        t_int = self._parse_float(edits['time_interval_s']) if 'time_interval_s' in edits else None
        sig_bits = None
        if 'significant_bits' in edits:
            try:
                sig_bits = int(edits['significant_bits'])
            except ValueError:
                pass
        extra = {k: edits[k] for k in ('objective', 'exposure', 'laser_power', 'acquisition_date') if k in edits}
        if any(v is not None for v in (px_x, px_y, z_step, t_int, sig_bits)) or extra:
            apply_calibration_override(
                self.layers,
                pixel_size_x_um=px_x,
                pixel_size_y_um=px_y,
                z_step_um=z_step,
                time_interval_s=t_int,
                significant_bits=sig_bits,
                extra_properties=extra,
            )

        for layer, name_edit, wl_combo, cm_combo in self._ch_controls:
            new_name = name_edit.text().strip()
            wl_val = wl_combo.itemData(wl_combo.currentIndex())
            new_cm = cm_combo.currentText()
            cur_name = lutify_metadata(layer.metadata, 'name') or layer.name
            cur_wl = layer.metadata.get('channel_wavelength')
            cur_cm = layer.colormap.name
            wl_changed = wl_val != '(Keep)' and wl_val != cur_wl
            if new_name != cur_name or wl_changed or new_cm != cur_cm:
                apply_channel_override(
                    layer,
                    name=new_name if new_name else None,
                    wavelength=wl_val if wl_val != '(Keep)' else None,
                    colormap=new_cm if new_cm != cur_cm else None,
                )
        self.accept()


# ---------------------------------------------------------------------------
# Section I.2: Link Views (Synchronized Multi-File Comparison)
# ---------------------------------------------------------------------------

class _SyncedImagePane(QWidget):
    """Single interactive image viewport inside the Link Views comparison grid."""

    pan_changed = Signal(object, float, float)      # (pane, center_x_norm, center_y_norm)
    zoom_changed = Signal(object, float)            # (pane, screen_px_per_unit)
    cursor_moved = Signal(object, float, float)     # (pane, norm_x, norm_y)
    activated = Signal(object)

    def __init__(self, title: str, layers: list, parent=None):
        super().__init__(parent)
        self.title = title
        self.layers = list(layers)
        self.setMinimumSize(220, 180)
        self.setMouseTracking(True)
        self._rgb = np.zeros((16, 16, 3), dtype=np.uint8)
        self._qimage = _numpy_rgb_to_qimage(self._rgb)
        self._zoom = 1.0          # image pixels -> screen pixels scale
        self._center = np.array([0.5, 0.5], dtype=float)  # normalized [0..1] image coords
        self._crosshair = None    # (norm_x, norm_y) or None
        self._dragging = False
        self._last_pos = None
        self._t_index = 0
        self._z_index = 0
        self._channel_filter = 'All'
        self._show_crosshair = True
        self._active_border = False
        self._py_um, self._px_um = _layer_pixel_size_um(self.layers[0]) if self.layers else (None, None)
        self.rerender()

    @property
    def pixel_size_um(self) -> float | None:
        return self._px_um

    @property
    def image_shape(self) -> tuple[int, int]:
        return self._rgb.shape[0], self._rgb.shape[1]

    def set_active_border(self, active: bool):
        self._active_border = active
        self.update()

    def rerender(self):
        self._rgb = render_channels_rgb(
            self.layers, t_index=self._t_index, z_index=self._z_index,
            selected_channel_name=self._channel_filter,
        )
        self._qimage = _numpy_rgb_to_qimage(self._rgb)
        self.update()

    def fit_to_view(self):
        h, w = self.image_shape
        if w > 0 and h > 0 and self.width() > 20 and self.height() > 36:
            avail_w = max(1, self.width() - 8)
            avail_h = max(1, self.height() - 28)
            self._zoom = min(avail_w / w, avail_h / h)
            self._center = np.array([0.5, 0.5], dtype=float)
            self.update()

    def set_view(self, center=None, zoom=None):
        if center is not None:
            self._center = np.array(center, dtype=float)
        if zoom is not None and zoom > 0:
            self._zoom = float(zoom)
        self.update()

    def set_crosshair(self, pos):
        self._crosshair = pos
        self.update()

    def _image_rect(self) -> QRectF:
        h, w = self.image_shape
        view_w, view_h = self.width(), self.height() - 22
        draw_w = w * self._zoom
        draw_h = h * self._zoom
        left = view_w / 2.0 - self._center[0] * draw_w
        top = 22.0 + view_h / 2.0 - self._center[1] * draw_h
        return QRectF(left, top, draw_w, draw_h)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor('#101216'))

        # Title header
        header_rect = QRectF(0, 0, self.width(), 22)
        painter.fillRect(header_rect, QColor('#1f2430' if self._active_border else '#171a22'))
        painter.setPen(QColor('#f0f4fa'))
        painter.drawText(header_rect.adjusted(8, 0, -8, 0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self.title)
        if self._px_um:
            painter.setPen(QColor('#9ca3af'))
            painter.drawText(header_rect.adjusted(8, 0, -8, 0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                             f'{self._px_um:.3g} µm/px')

        # Image body
        body_rect = QRectF(0, 22, self.width(), max(1, self.height() - 22))
        painter.save()
        painter.setClipRect(body_rect)
        target = self._image_rect()
        painter.drawImage(target, self._qimage)

        # Synchronized crosshair
        if self._show_crosshair and self._crosshair is not None:
            cx = target.left() + self._crosshair[0] * target.width()
            cy = target.top() + self._crosshair[1] * target.height()
            pen = QPen(QColor('#38bdf8'), 1.0, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.drawLine(QPointF(body_rect.left(), cy), QPointF(body_rect.right(), cy))
            painter.drawLine(QPointF(cx, body_rect.top()), QPointF(cx, body_rect.bottom()))

        # Calibrated scale bar in bottom-right corner
        if self._px_um and self._zoom > 0:
            um_per_screen_px = self._px_um / self._zoom
            max_bar_px = min(110.0, body_rect.width() * 0.35)
            bar_um = _nice_scale_bar_um(max_bar_px * um_per_screen_px)
            bar_px = bar_um / um_per_screen_px
            if 12 <= bar_px <= body_rect.width() * 0.6:
                x2 = body_rect.right() - 12
                x1 = x2 - bar_px
                y = body_rect.bottom() - 12
                painter.setPen(QPen(QColor('#000000'), 4.5))
                painter.drawLine(QPointF(x1, y), QPointF(x2, y))
                painter.setPen(QPen(QColor('#ffffff'), 2.2))
                painter.drawLine(QPointF(x1, y), QPointF(x2, y))
                label = _format_um(bar_um)
                lbl_rect = QRectF(x1 - 20, y - 19, bar_px + 40, 16)
                painter.setPen(QColor('#000000'))
                painter.drawText(lbl_rect.translated(1, 1), Qt.AlignmentFlag.AlignHCenter, label)
                painter.setPen(QColor('#ffffff'))
                painter.drawText(lbl_rect, Qt.AlignmentFlag.AlignHCenter, label)
        painter.restore()

        border_color = QColor('#3b82f6') if self._active_border else QColor('#374151')
        painter.setPen(QPen(border_color, 2 if self._active_border else 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(self.rect().adjusted(0, 0, -1, -1))

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._last_pos = event.position() if hasattr(event, 'position') else event.localPos()
            self.activated.emit(self)
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        pos = event.position() if hasattr(event, 'position') else event.localPos()
        target = self._image_rect()
        if target.width() > 0 and target.height() > 0:
            nx = (pos.x() - target.left()) / target.width()
            ny = (pos.y() - target.top()) / target.height()
            if 0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0:
                self.cursor_moved.emit(self, float(nx), float(ny))
        if self._dragging and self._last_pos is not None:
            dx = pos.x() - self._last_pos.x()
            dy = pos.y() - self._last_pos.y()
            self._last_pos = pos
            h, w = self.image_shape
            if w > 0 and h > 0 and self._zoom > 0:
                self._center[0] -= dx / (w * self._zoom)
                self._center[1] -= dy / (h * self._zoom)
                self.update()
                self.pan_changed.emit(self, float(self._center[0]), float(self._center[1]))
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
            self._last_pos = None
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def wheelEvent(self, event):
        delta = event.angleDelta().y() / 120.0
        if not delta:
            return super().wheelEvent(event)
        factor = 1.2 ** delta
        new_zoom = float(np.clip(self._zoom * factor, 0.05, 64.0))
        self._zoom = new_zoom
        self.update()
        self.activated.emit(self)
        self.zoom_changed.emit(self, self._zoom)
        event.accept()


class LinkViewsDialog(QDialog):
    """Multi-file synchronized comparison window (Section I.2)."""

    def __init__(self, entries: list[tuple[str, list]], parent=None):
        """entries: list of (display_name, list_of_image_layers)."""
        super().__init__(parent)
        self.setWindowTitle('Link Views — Multi-File Comparison')
        self.resize(1060, 740)
        self._entries = entries
        self._panes: list[_SyncedImagePane] = []
        self._active_pane: _SyncedImagePane | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        # Top control bar: channels + actions
        top = QHBoxLayout()
        top.addWidget(QLabel('Channel:'))
        self.channel_combo = QComboBox()
        self.channel_combo.addItem('All')
        seen_ch = []
        for _, layers in entries:
            for layer in layers:
                cname = channel_presentation(layer)[0]
                if cname not in seen_ch:
                    seen_ch.append(cname)
                    self.channel_combo.addItem(cname)
        self.channel_combo.currentTextChanged.connect(self._on_channel_changed)
        top.addWidget(self.channel_combo)

        self.sync_lut_btn = QPushButton('Sync Active LUT to All')
        self.sync_lut_btn.setToolTip('Copy black/white limits, gamma, and colormap from the highlighted file to matching channels in all compared files')
        self.sync_lut_btn.clicked.connect(self.sync_luts_from_active)
        top.addWidget(self.sync_lut_btn)

        fit_btn = QPushButton('Fit All')
        fit_btn.clicked.connect(self._fit_all)
        top.addWidget(fit_btn)

        export_btn = QPushButton('Export Grid…')
        export_btn.clicked.connect(self._export_grid)
        top.addWidget(export_btn)
        top.addStretch(1)
        root.addLayout(top)

        # Grid of panes
        grid_host = QWidget()
        grid = QGridLayout(grid_host)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(6)
        cols = max(1, ceil(sqrt(len(entries))))
        for idx, (title, layers) in enumerate(entries):
            pane = _SyncedImagePane(title, layers, grid_host)
            pane.pan_changed.connect(self._on_pan)
            pane.zoom_changed.connect(self._on_zoom)
            pane.cursor_moved.connect(self._on_cursor)
            pane.activated.connect(self._set_active_pane)
            r, c = divmod(idx, cols)
            grid.addWidget(pane, r, c)
            self._panes.append(pane)
        root.addWidget(grid_host, 1)

        # Time & Z sliders if applicable
        max_t = 1
        max_z = 1
        for _, layers in entries:
            for layer in layers:
                data = layer.data[0] if layer.multiscale else layer.data
                t_ax = _axis_index(layer, ('t', 'time'))
                z_ax = _axis_index(layer, ('z', 'depth'))
                if t_ax is not None:
                    max_t = max(max_t, int(data.shape[t_ax]))
                if z_ax is not None:
                    max_z = max(max_z, int(data.shape[z_ax]))

        self.t_slider = None
        if max_t > 1:
            t_row = QHBoxLayout()
            t_row.addWidget(QLabel('T:'))
            self.t_slider = QSlider(Qt.Orientation.Horizontal)
            self.t_slider.setRange(0, max_t - 1)
            self.t_label = QLabel(f'0 / {max_t - 1}')
            self.t_slider.valueChanged.connect(self._on_t_changed)
            t_row.addWidget(self.t_slider, 1)
            t_row.addWidget(self.t_label)
            root.addLayout(t_row)

        self.z_slider = None
        if max_z > 1:
            z_row = QHBoxLayout()
            z_row.addWidget(QLabel('Z:'))
            self.z_slider = QSlider(Qt.Orientation.Horizontal)
            self.z_slider.setRange(0, max_z - 1)
            self.z_label = QLabel(f'0 / {max_z - 1}')
            self.z_slider.valueChanged.connect(self._on_z_changed)
            z_row.addWidget(self.z_slider, 1)
            z_row.addWidget(self.z_label)
            root.addLayout(z_row)

        # Sync checkboxes row
        sync_row = QHBoxLayout()
        self.sync_zoom = QCheckBox('Zoom')
        self.sync_pan = QCheckBox('Pan')
        self.sync_lut = QCheckBox('LUT')
        self.sync_time = QCheckBox('Time')
        self.sync_z = QCheckBox('Z')
        self.sync_channels = QCheckBox('Channels')
        self.sync_crosshair = QCheckBox('Crosshair')
        self.sync_physical = QCheckBox('Physical Scale Sync')
        for box, checked in (
            (self.sync_zoom, True),
            (self.sync_pan, True),
            (self.sync_lut, True),
            (self.sync_time, True),
            (self.sync_z, False),
            (self.sync_channels, True),
            (self.sync_crosshair, True),
            (self.sync_physical, True),
        ):
            box.setChecked(checked)
            sync_row.addWidget(box)
        self.sync_crosshair.toggled.connect(self._on_crosshair_toggle)
        sync_row.addStretch(1)
        root.addLayout(sync_row)

        if self._panes:
            self._set_active_pane(self._panes[0])

    def showEvent(self, event):
        super().showEvent(event)
        self._fit_all()

    def _set_active_pane(self, pane: _SyncedImagePane):
        self._active_pane = pane
        for p in self._panes:
            p.set_active_border(p is pane)

    def _fit_all(self):
        if not self._panes:
            return
        for p in self._panes:
            p.fit_to_view()
        if self.sync_physical.isChecked():
            self._apply_physical_zoom(self._panes[0], self._panes[0]._zoom)

    def _apply_physical_zoom(self, source: _SyncedImagePane, zoom: float):
        ref_um = source.pixel_size_um
        for pane in self._panes:
            if pane is source:
                continue
            if self.sync_physical.isChecked() and ref_um and pane.pixel_size_um:
                # Equalize physical um per screen pixel: px_um / zoom = ref_um / source_zoom
                target_zoom = zoom * (pane.pixel_size_um / ref_um)
            else:
                target_zoom = zoom
            pane.set_view(zoom=target_zoom)

    def _on_zoom(self, source: _SyncedImagePane, zoom: float):
        if not self.sync_zoom.isChecked():
            return
        self._apply_physical_zoom(source, zoom)

    def _on_pan(self, source: _SyncedImagePane, cx: float, cy: float):
        if not self.sync_pan.isChecked():
            return
        for pane in self._panes:
            if pane is not source:
                pane.set_view(center=(cx, cy))

    def _on_cursor(self, source: _SyncedImagePane, nx: float, ny: float):
        if not self.sync_crosshair.isChecked():
            return
        for pane in self._panes:
            pane.set_crosshair((nx, ny))

    def _on_crosshair_toggle(self, enabled: bool):
        for pane in self._panes:
            pane._show_crosshair = enabled
            if not enabled:
                pane._crosshair = None
            pane.update()

    def _on_t_changed(self, value: int):
        self.t_label.setText(f'{value} / {self.t_slider.maximum()}')
        targets = self._panes if self.sync_time.isChecked() else ([self._active_pane] if self._active_pane else [])
        for pane in targets:
            pane._t_index = value
            pane.rerender()

    def _on_z_changed(self, value: int):
        self.z_label.setText(f'{value} / {self.z_slider.maximum()}')
        targets = self._panes if self.sync_z.isChecked() else ([self._active_pane] if self._active_pane else [])
        for pane in targets:
            pane._z_index = value
            pane.rerender()

    def _on_channel_changed(self, name: str):
        targets = self._panes if self.sync_channels.isChecked() else ([self._active_pane] if self._active_pane else [])
        for pane in targets:
            pane._channel_filter = name
            pane.rerender()

    def sync_luts_from_active(self):
        if not self.sync_lut.isChecked() or self._active_pane is None:
            return
        src_map = {channel_presentation(l)[0].casefold(): l for l in self._active_pane.layers}
        for pane in self._panes:
            if pane is self._active_pane:
                continue
            for layer in pane.layers:
                key = channel_presentation(layer)[0].casefold()
                src = src_map.get(key)
                if src is not None:
                    layer.auto_contrast = False
                    layer._should_calc_clims = False
                    layer.contrast_limits = tuple(src.contrast_limits)
                    layer.gamma = src.gamma
                    layer.colormap = src.colormap
            pane.rerender()

    def _export_grid(self):
        path, _ = QFileDialog.getSaveFileName(self, 'Export Comparison Grid', 'comparison.png', 'PNG Image (*.png);;TIFF Image (*.tif)')
        if not path:
            return
        pix = self.grab()
        pix.save(path)


# ---------------------------------------------------------------------------
# Section I.3: Magnifier & Pinned Insets
# ---------------------------------------------------------------------------

@dataclass
class PinnedInset:
    name: str
    center_yx: tuple[float, float]
    radius_px: int
    zoom_factor: int
    border_color: str = '#facc15'
    rgb_preview: np.ndarray | None = None


class MagnifierDialog(QDialog):
    """Live local magnifier with raw/local-mean intensity readout and pinned insets."""

    pin_added = Signal(object)       # PinnedInset
    pins_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Magnifier & Pixel Inspector')
        self.setWindowFlag(Qt.WindowType.Tool, True)
        self.resize(360, 490)
        self.pinned = False
        self._last_state = None
        self.pinned_insets: list[PinnedInset] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        # Controls row
        ctrl = QHBoxLayout()
        ctrl.addWidget(QLabel('Zoom:'))
        self.zoom_combo = QComboBox()
        for z in (2, 4, 8, 12, 16):
            self.zoom_combo.addItem(f'{z}×', z)
        self.zoom_combo.setCurrentIndex(1)  # 4x
        self.zoom_combo.currentIndexChanged.connect(self._rerender_last)
        ctrl.addWidget(self.zoom_combo)

        ctrl.addWidget(QLabel('Box:'))
        self.box_spin = QSpinBox()
        self.box_spin.setRange(3, 51)
        self.box_spin.setSingleStep(2)
        self.box_spin.setValue(7)
        self.box_spin.setToolTip('Local mean neighborhood size (pixels)')
        self.box_spin.valueChanged.connect(self._rerender_last)
        ctrl.addWidget(self.box_spin)

        self.freeze_btn = QToolButton()
        self.freeze_btn.setText('Freeze')
        self.freeze_btn.setCheckable(True)
        self.freeze_btn.toggled.connect(self._toggle_freeze)
        ctrl.addWidget(self.freeze_btn)
        layout.addLayout(ctrl)

        # Zoom preview
        self.preview = QLabel('Hover over the image canvas')
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(220, 200)
        self.preview.setStyleSheet('background: #0c0e12; border: 1px solid #444; color: #aaa;')
        layout.addWidget(self.preview, 1)

        # Coordinates label
        self.coord_label = QLabel('Pixel: —   |   Physical: —')
        self.coord_label.setStyleSheet('font-weight: 600;')
        layout.addWidget(self.coord_label)

        # Per-channel intensity table
        self.table = QTableWidget(0, 4, self)
        self.table.setHorizontalHeaderLabels(('Channel', 'Raw', 'Local Mean', 'Local SD'))
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setMaximumHeight(120)
        layout.addWidget(self.table)

        # Pin / export actions
        pin_row = QHBoxLayout()
        self.pin_btn = QPushButton('Pin Region for Figure')
        self.pin_btn.clicked.connect(self.pin_current_region)
        pin_row.addWidget(self.pin_btn)
        self.unpin_btn = QPushButton('Remove Pin')
        self.unpin_btn.clicked.connect(self._remove_selected_pin)
        pin_row.addWidget(self.unpin_btn)
        self.export_btn = QPushButton('Export Inset…')
        self.export_btn.clicked.connect(self._export_inset)
        pin_row.addWidget(self.export_btn)
        layout.addLayout(pin_row)

        self.pin_list = QListWidget(self)
        self.pin_list.setMaximumHeight(72)
        layout.addWidget(self.pin_list)

    def _toggle_freeze(self, checked: bool):
        self.pinned = bool(checked)
        self.freeze_btn.setText('Unfreeze' if checked else 'Freeze')

    def update_from_layers(self, y: float, x: float, layers: list,
                           t_index: int | None = None, z_index: int | None = None,
                           force: bool = False, dims=None):
        if (self.pinned and not force) or not layers:
            return
        self._last_state = (float(y), float(x), list(layers), t_index, z_index, dims)
        self._rerender_last()

    def _rerender_last(self):
        if self._last_state is None:
            return
        y, x, layers, t_index, z_index, dims = self._last_state
        zoom = int(self.zoom_combo.currentData() or 4)
        half = max(8, int(round(110 / zoom)))
        rgb_full = render_channels_rgb(layers, t_index=t_index, z_index=z_index, dims=dims)
        h, w = rgb_full.shape[:2]
        iy, ix = int(round(y)), int(round(x))
        if not (0 <= iy < h and 0 <= ix < w):
            return

        # Extract padded patch around (iy, ix)
        y0, y1 = iy - half, iy + half + 1
        x0, x1 = ix - half, ix + half + 1
        patch = np.zeros((y1 - y0, x1 - x0, 3), dtype=np.uint8)
        sy0, sy1 = max(0, y0), min(h, y1)
        sx0, sx1 = max(0, x0), min(w, x1)
        patch[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = rgb_full[sy0:sy1, sx0:sx1]
        self._current_patch = patch

        qimg = _numpy_rgb_to_qimage(patch)
        pix = QPixmap.fromImage(qimg).scaled(
            self.preview.width() - 4, self.preview.height() - 4,
            Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.FastTransformation,
        )
        painter = QPainter(pix)
        cx, cy = pix.width() / 2.0, pix.height() / 2.0
        painter.setPen(QPen(QColor('#facc15'), 1.2))
        painter.drawLine(QPointF(cx - 10, cy), QPointF(cx + 10, cy))
        painter.drawLine(QPointF(cx, cy - 10), QPointF(cx, cy + 10))
        painter.end()
        self.preview.setPixmap(pix)

        py_um, px_um = _layer_pixel_size_um(layers[0])
        if py_um and px_um:
            phys = f'({x * px_um:.2f} µm, {y * py_um:.2f} µm)'
        else:
            phys = 'Uncalibrated'
        self.coord_label.setText(f'Pixel: ({ix}, {iy})   |   Physical: {phys}')

        r_box = self.box_spin.value() // 2
        self.table.setRowCount(len(layers))
        for row, layer in enumerate(layers):
            plane = extract_2d_plane(layer, t_index=t_index, z_index=z_index, dims=dims)
            if layer.rgb and plane.ndim == 3:
                plane = plane[..., :3].mean(axis=-1)
            ph, pw = plane.shape[:2]
            cname = channel_presentation(layer)[0]
            if 0 <= iy < ph and 0 <= ix < pw:
                raw_val = float(plane[iy, ix])
                sub = plane[max(0, iy - r_box):min(ph, iy + r_box + 1),
                            max(0, ix - r_box):min(pw, ix + r_box + 1)].astype(np.float64)
                mean_v = float(np.nanmean(sub))
                sd_v = float(np.nanstd(sub))
                vals = (cname, f'{raw_val:.5g}', f'{mean_v:.5g}', f'{sd_v:.4g}')
            else:
                vals = (cname, '—', '—', '—')
            for col, text in enumerate(vals):
                self.table.setItem(row, col, QTableWidgetItem(text))

    def pin_current_region(self) -> PinnedInset | None:
        if self._last_state is None:
            return None
        y, x, _layers, _t, _z, _dims = self._last_state
        zoom = int(self.zoom_combo.currentData() or 4)
        half = max(8, int(round(110 / zoom)))
        inset = PinnedInset(
            name=f'Inset {len(self.pinned_insets) + 1} ({int(round(x))}, {int(round(y))})',
            center_yx=(float(y), float(x)),
            radius_px=half,
            zoom_factor=zoom,
            rgb_preview=getattr(self, '_current_patch', None),
        )
        self.pinned_insets.append(inset)
        self.pin_list.addItem(QListWidgetItem(inset.name))
        self.pin_added.emit(inset)
        self.pins_changed.emit()
        return inset

    def _remove_selected_pin(self):
        row = self.pin_list.currentRow()
        if 0 <= row < len(self.pinned_insets):
            self.pinned_insets.pop(row)
            self.pin_list.takeItem(row)
            self.pins_changed.emit()

    def _export_inset(self):
        patch = getattr(self, '_current_patch', None)
        if patch is None:
            QMessageBox.information(self, 'Export Inset', 'Hover over an image first to capture a magnified region.')
            return
        path, _ = QFileDialog.getSaveFileName(self, 'Export Magnified Inset', 'inset.png', 'PNG Image (*.png);;TIFF Image (*.tif)')
        if not path:
            return
        qimg = _numpy_rgb_to_qimage(patch)
        zoom = int(self.zoom_combo.currentData() or 4)
        scaled = qimg.scaled(patch.shape[1] * zoom, patch.shape[0] * zoom,
                             Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.FastTransformation)
        scaled.save(path)
