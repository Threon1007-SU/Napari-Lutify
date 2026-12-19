from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from weakref import WeakKeyDictionary, WeakSet

import numpy as np
from napari._qt.layer_controls.widgets.qt_colormap_control import QtColormapControl
from napari.utils.colormaps import Colormap
from qtpy.QtCore import QEvent, QLocale, QPointF, QRectF, QSignalBlocker, QTimer, Qt, Signal
from qtpy.QtGui import QColor, QDoubleValidator, QPainter, QPainterPath, QPalette, QPen, QPixmap, QPolygonF
from qtpy.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QFrame, QGridLayout,
    QHBoxLayout, QLabel, QLineEdit, QMenu, QScrollArea, QScrollBar, QSizePolicy, QToolButton,
    QVBoxLayout, QWidget,
)
from superqt import QLabeledDoubleSlider

from ._plane_cache import PLANE_CACHE, get_cached_2d_plane
from ._reader import PLUGIN_NAME, WAVELENGTHS, known_wavelength, lutify_metadata


_INITIALIZED_RANGES = WeakSet()
_PLOT_DOMAINS = WeakKeyDictionary()
_INITIAL_STATE = WeakKeyDictionary()
_BASE_COLORMAPS = WeakKeyDictionary()
_DISPLAY_FLAGS = WeakKeyDictionary()
_SCROLL_TICKS = 1_000_000
_MAX_INACTIVE_CARDS = 6
_MAX_STACK_ELEMENTS = 2_000_000
_MAX_STACK_SLICES = 16


def _format_value(value):
    return f'{value:.9g}'


def _colormap_color(layer):
    base = _BASE_COLORMAPS.get(layer) or layer.colormap
    rgb = base.map([0.9])[0, :3]
    return QColor.fromRgbF(*np.clip(rgb * 0.75 + 0.25, 0, 1))


def readable_channel_color(color, palette):
    color = QColor(color)
    if palette.color(QPalette.ColorRole.Text).lightness() < 128:
        color = color.darker(175)
    return color.name()


def channel_presentation(layer):
    explicit = lutify_metadata(layer.metadata, 'name')
    name = explicit or layer.name
    wavelength = layer.metadata.get('channel_wavelength') or known_wavelength(name)
    color = (WAVELENGTHS[wavelength][1] if wavelength in WAVELENGTHS and not layer.metadata.get('channel_duplicate')
             else _colormap_color(layer).name())
    return (name if explicit else wavelength or name), color


def channel_presentations(layers):
    rows = [channel_presentation(layer) for layer in layers]
    counts = Counter(name for name, _ in rows)
    return {layer: (f'{name} · C{index + 1}', _colormap_color(layer).name()) if counts[name] > 1 else (name, color)
            for index, (layer, (name, color)) in enumerate(zip(layers, rows))}


def _set_limit(layer, index, value):
    limits = list(layer.contrast_limits)
    limits[index] = value
    if not np.isfinite(value) or limits[0] >= limits[1]:
        return
    if layer.auto_contrast:
        layer.auto_contrast = False
    if limits != layer.contrast_limits:
        layer.contrast_limits = tuple(limits)


def _sensor_saturation_threshold(layer) -> float | None:
    """Return the hardware acquisition saturation threshold if known for this layer."""
    explicit = lutify_metadata(layer.metadata, 'sensor_max')
    if explicit is not None:
        try:
            val = float(explicit)
            if np.isfinite(val):
                return val
        except (TypeError, ValueError):
            pass
    dtype = np.dtype(layer.dtype)
    if np.issubdtype(dtype, np.unsignedinteger) or np.issubdtype(dtype, np.signedinteger):
        return float(np.iinfo(dtype).max)
    return None


@dataclass
class _HistogramDistribution:
    """Cached intensity distribution enabling O(1) black/white drags & percentile lookups."""
    total: int
    bincounts: np.ndarray | None   # Exact 256- or 65536-bin counts for uint8 / uint16
    cdf: np.ndarray | None         # Cumulative sum of bincounts for instant stats/percentiles
    samples: np.ndarray | None     # Float/int32 fallback finite 1D samples
    sampled_planes: int | None = None
    total_planes: int | None = None

    def histogram_in_domain(self, lo: float, hi: float, bins: int = 128) -> tuple[np.ndarray, np.ndarray]:
        edges = np.linspace(float(lo), float(hi), bins + 1)
        if self.total == 0 or hi <= lo:
            return np.zeros(bins, dtype=np.int64), edges
        if self.bincounts is not None and self.cdf is not None:
            n_max = len(self.bincounts)
            # Rebin directly from exact uint8/uint16 CDF in O(bins) — zero pixel rescan!
            lo_idx = np.clip(np.ceil(edges[:-1]).astype(np.int64), 0, n_max)
            hi_idx = np.clip(np.ceil(edges[1:]).astype(np.int64), 0, n_max)
            # Include right boundary in the last bin just like np.histogram
            last_hi = int(np.clip(np.floor(edges[-1]) + 1, 0, n_max))
            hi_idx[-1] = max(hi_idx[-1], last_hi)
            hi_idx = np.maximum(hi_idx, lo_idx)
            c_hi = np.where(hi_idx > 0, self.cdf[np.minimum(hi_idx - 1, n_max - 1)], 0)
            c_lo = np.where(lo_idx > 0, self.cdf[np.minimum(lo_idx - 1, n_max - 1)], 0)
            return (c_hi - c_lo).astype(np.int64), edges
        if self.samples is not None and self.samples.size > 0:
            counts, _ = np.histogram(self.samples, bins=edges)
            return counts.astype(np.int64), edges
        return np.zeros(bins, dtype=np.int64), edges

    def saturation_stats(self, black: float, white: float, sensor_max: float | None) -> dict[str, float | None]:
        if self.total == 0:
            return {
                'total': 0, 'below_black_pct': 0.0, 'display_clipped_pct': 0.0,
                'sensor_saturated_pct': 0.0 if sensor_max is not None else None,
                'sensor_max': sensor_max,
            }
        if self.cdf is not None and self.bincounts is not None:
            n_max = len(self.bincounts)
            b_idx = int(np.floor(black))
            below = 0 if b_idx < 0 else (self.total if b_idx >= n_max else int(self.cdf[b_idx]))
            w_idx = int(np.ceil(white))
            if w_idx <= 0:
                clipped = self.total
            elif w_idx >= n_max:
                clipped = 0
            else:
                clipped = self.total - int(self.cdf[w_idx - 1])
            sensor_sat = None
            if sensor_max is not None:
                s_idx = int(np.ceil(sensor_max))
                if s_idx <= 0:
                    sat_n = self.total
                elif s_idx >= n_max:
                    sat_n = 0
                else:
                    sat_n = self.total - int(self.cdf[s_idx - 1])
                sensor_sat = sat_n / self.total * 100.0
            return {
                'total': self.total,
                'below_black_pct': below / self.total * 100.0,
                'display_clipped_pct': clipped / self.total * 100.0,
                'sensor_saturated_pct': sensor_sat,
                'sensor_max': sensor_max,
            }
        return compute_saturation_stats(self.samples if self.samples is not None else np.empty(0),
                                        black, white, sensor_max)

    def percentile_limits(self, low_pct: float, high_pct: float) -> tuple[float, float] | None:
        if self.total == 0:
            return None
        if self.cdf is not None:
            lo_target = max(1, int(round(low_pct / 100.0 * self.total)))
            hi_target = max(1, int(round(high_pct / 100.0 * self.total)))
            lo = float(np.searchsorted(self.cdf, lo_target, side='left'))
            hi = float(np.searchsorted(self.cdf, hi_target, side='left'))
            return lo, hi
        if self.samples is not None and self.samples.size > 0:
            lo, hi = np.percentile(self.samples, [low_pct, high_pct])
            return float(lo), float(hi)
        return None


def sample_layer_pixels(layer, scope: str = 'frame', roi_mask: np.ndarray | None = None) -> np.ndarray:
    """Extract 1D finite float64 pixel samples (public helper kept compatible for tests & callers)."""
    dist = _build_distribution(layer, scope=scope, roi_mask=roi_mask)
    if dist.samples is not None:
        return dist.samples
    if dist.bincounts is not None:
        vals = np.nonzero(dist.bincounts)[0]
        return np.repeat(vals.astype(np.float64), dist.bincounts[vals])
    return np.empty(0, dtype=np.float64)


def _build_distribution(layer, *, scope: str = 'frame', roi_mask: np.ndarray | None = None,
                        dims=None, data_revision: int = 0) -> _HistogramDistribution:
    """Build an exact uint8/uint16 65536-bin CDF distribution or float sample distribution."""
    dtype = np.dtype(layer.dtype)
    use_u16_bins = (not layer.rgb) and dtype in (np.dtype('uint8'), np.dtype('uint16'))
    n_bins = 256 if dtype == np.dtype('uint8') else 65536

    if scope in ('frame', 'roi'):
        raw = get_cached_2d_plane(layer, dims=dims, data_revision=data_revision)
        if layer.rgb and raw.ndim >= 3 and raw.shape[-1] in (3, 4):
            raw = raw[..., :3].mean(axis=-1)
        if scope == 'roi':
            if roi_mask is None or roi_mask.shape != raw.shape[:2]:
                return _HistogramDistribution(0, None, None, np.empty(0, dtype=np.float64))
            vals = raw[roi_mask]
        else:
            vals = raw.ravel()
        if use_u16_bins:
            counts = np.bincount(vals.astype(np.uint16, copy=False), minlength=n_bins).astype(np.int64)
            cdf = np.cumsum(counts, dtype=np.int64)
            return _HistogramDistribution(int(cdf[-1]), counts, cdf, None)
        arr_f = np.asarray(vals, dtype=np.float64)
        arr_f = arr_f[np.isfinite(arr_f)]
        return _HistogramDistribution(int(arr_f.size), None, None, arr_f)

    # Stack scope: 'stack' (sampled if large) or 'stack_exact' (all planes)
    exact = scope == 'stack_exact'
    data = layer.data[0] if layer.multiscale else layer.data
    spatial = 3 if layer.rgb else 2
    if data.ndim <= spatial:
        return _build_distribution(layer, scope='frame', dims=dims, data_revision=data_revision)

    lead_shape = data.shape[:-spatial]
    total_planes = int(np.prod(lead_shape))
    if exact or data.size <= _MAX_STACK_ELEMENTS:
        indices = range(total_planes)
        sampled_planes = total_planes
    else:
        indices = np.linspace(0, total_planes - 1, min(_MAX_STACK_SLICES, total_planes), dtype=int)
        sampled_planes = len(indices)

    if use_u16_bins:
        counts = np.zeros(n_bins, dtype=np.int64)
        for flat_idx in indices:
            multi = np.unravel_index(int(flat_idx), lead_shape)
            plane = np.asarray(data[multi])
            counts += np.bincount(plane.ravel().astype(np.uint16, copy=False), minlength=n_bins)
        cdf = np.cumsum(counts, dtype=np.int64)
        return _HistogramDistribution(int(cdf[-1]), counts, cdf, None,
                                      sampled_planes=sampled_planes, total_planes=total_planes)

    chunks = []
    for flat_idx in indices:
        multi = np.unravel_index(int(flat_idx), lead_shape)
        plane = np.asarray(data[multi])
        if layer.rgb and plane.ndim >= 3 and plane.shape[-1] in (3, 4):
            plane = plane[..., :3].mean(axis=-1)
        f = np.asarray(plane.ravel(), dtype=np.float64)
        chunks.append(f[np.isfinite(f)])
    cat = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float64)
    return _HistogramDistribution(int(cat.size), None, None, cat,
                                  sampled_planes=sampled_planes, total_planes=total_planes)


def compute_saturation_stats(values: np.ndarray, black: float, white: float,
                             sensor_max: float | None = None) -> dict[str, float | None]:
    """Compute display clipping vs true acquisition saturation percentages."""
    total = int(values.size)
    if total == 0:
        return {
            'total': 0,
            'below_black_pct': 0.0,
            'display_clipped_pct': 0.0,
            'sensor_saturated_pct': 0.0 if sensor_max is not None else None,
            'sensor_max': sensor_max,
        }
    below_black = float(np.count_nonzero(values <= black)) / total * 100.0
    clipped = float(np.count_nonzero(values >= white)) / total * 100.0
    sensor_sat = None
    if sensor_max is not None:
        sensor_sat = float(np.count_nonzero(values >= sensor_max)) / total * 100.0
    return {
        'total': total,
        'below_black_pct': below_black,
        'display_clipped_pct': clipped,
        'sensor_saturated_pct': sensor_sat,
        'sensor_max': sensor_max,
    }


def _build_display_colormap(base_cmap: Colormap, *, invert: bool, saturation_warning: bool,
                            contrast_limits: tuple[float, float], sensor_max: float | None) -> Colormap:
    """Build a derived colormap supporting inversion and saturation/clipping warning."""
    if not invert and not saturation_warning:
        return base_cmap
    n = 256
    t = np.linspace(0.0, 1.0, n)
    colors = np.asarray(base_cmap.map(t), dtype=np.float32).copy()
    if invert:
        colors[:, :3] = colors[::-1, :3]
    if saturation_warning:
        colors[0] = np.array([0.12, 0.42, 1.0, 1.0], dtype=np.float32)
        colors[-1] = np.array([1.0, 0.14, 0.14, 1.0], dtype=np.float32)
        black, white = contrast_limits
        if sensor_max is not None and white > black and black < sensor_max <= white:
            frac = (sensor_max - black) / (white - black)
            idx = int(np.clip(round(frac * (n - 1)), 1, n - 1))
            colors[idx:] = np.array([1.0, 0.0, 0.9, 1.0], dtype=np.float32)
    suffix = ('_inv' if invert else '') + ('_sat' if saturation_warning else '')
    return Colormap(colors=colors, name=f'{base_cmap.name}{suffix}')


class ContrastPlot(QLabel):
    """A real pixel intensity histogram combined with a draggable gamma transfer curve."""

    zoom_changed = Signal()
    stats_updated = Signal(dict)

    def __init__(self, layer, parent=None, *, roi_mask_provider=None, dims_provider=None):
        super().__init__(parent)
        self.layer = layer
        self._roi_mask_provider = roi_mask_provider
        self._dims_provider = dims_provider
        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.timeout.connect(self._render)
        self._drag_index = None
        self._drag_domain = None
        self._log_scale = False
        self._scope = 'frame'  # 'frame' | 'stack' | 'stack_exact' | 'roi'
        self._saturation_warning = False
        self._dist_dirty = True
        self._dist_key = None
        self._distribution: _HistogramDistribution | None = None
        self._hist_cache_key = None
        self._hist_counts = None
        self._hist_edges = None
        self._last_stats = None
        self._generation = 0
        self._data_revision = 0
        self.compute_calls = 0  # Observable counter for performance regression tests
        self.setFixedHeight(114)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setCursor(Qt.CursorShape.SizeHorCursor)
        self.setToolTip('Scroll to zoom the horizontal axis. Drag the black or white marker to adjust its limit.')

    @property
    def log_scale(self) -> bool:
        return self._log_scale

    def set_log_scale(self, enabled: bool):
        enabled = bool(enabled)
        if enabled != self._log_scale:
            self._log_scale = enabled
            self.request_render()

    @property
    def scope(self) -> str:
        return self._scope

    def set_scope(self, scope: str):
        if scope in ('frame', 'stack', 'stack_exact', 'roi') and scope != self._scope:
            self._scope = scope
            self.invalidate_histogram(bump_revision=False)
            self.request_render()

    def set_saturation_warning(self, enabled: bool):
        enabled = bool(enabled)
        if enabled != self._saturation_warning:
            self._saturation_warning = enabled
            self.request_render()

    def invalidate_histogram(self, *, bump_revision: bool = False):
        if bump_revision:
            self._data_revision += 1
            PLANE_CACHE.invalidate_layer(id(self.layer))
        self._dist_dirty = True
        self._hist_cache_key = None
        self._generation += 1

    def _current_distribution(self) -> _HistogramDistribution:
        dims = self._dims_provider() if self._dims_provider is not None else None
        roi_mask = None
        roi_id = None
        if self._scope == 'roi' and self._roi_mask_provider is not None:
            roi_mask, roi_id = self._roi_mask_provider(self.layer)
        step = tuple(dims.current_step) if dims is not None else ()
        key = (self._scope, step, id(self.layer.data), self._data_revision, roi_id)
        if self._dist_dirty or key != self._dist_key or self._distribution is None:
            self.compute_calls += 1
            self._distribution = _build_distribution(
                self.layer, scope=self._scope, roi_mask=roi_mask,
                dims=dims, data_revision=self._data_revision,
            )
            self._dist_key = key
            self._dist_dirty = False
            self._hist_cache_key = None
        return self._distribution

    def _compute_histogram(self, lo: float, hi: float, bins: int = 128):
        dist = self._current_distribution()
        key = (self._dist_key, round(float(lo), 9), round(float(hi), 9), bins)
        if key != self._hist_cache_key:
            self._hist_counts, self._hist_edges = dist.histogram_in_domain(lo, hi, bins=bins)
            self._hist_cache_key = key
        return self._hist_counts, self._hist_edges, dist

    def _plot_rect(self):
        return QRectF(7, 9, max(1, self.width() - 14), self.height() - 32)

    def _domain(self):
        return _PLOT_DOMAINS.get(self.layer) or tuple(self.layer.contrast_limits_range)

    def _navigation_bounds(self):
        range_lo, range_hi = self.layer.contrast_limits_range
        if np.issubdtype(self.layer.dtype, np.integer):
            dtype_range = np.iinfo(self.layer.dtype)
            return float(min(dtype_range.min, range_lo)), float(max(dtype_range.max, range_hi))
        lo, hi = self._domain()
        return min(float(range_lo), lo), max(float(range_hi), hi)

    def _set_domain(self, left, right):
        _INITIALIZED_RANGES.add(self.layer)
        _PLOT_DOMAINS[self.layer] = (left, right)
        self.request_render()

    def reset_zoom(self):
        _PLOT_DOMAINS.pop(self.layer, None)
        self.request_render()
        self.zoom_changed.emit()

    def _x_for_value(self, value, rect=None, domain=None):
        rect = self._plot_rect() if rect is None else rect
        lo, hi = self._domain() if domain is None else domain
        if hi == lo:
            return rect.left()
        return rect.left() + (value - lo) / (hi - lo) * rect.width()

    # Keep Qt's paint path native. On Windows, PySide can crash resolving a
    # Python paintEvent override while the channel cards are being replaced.
    def request_render(self, delay_ms: int = 0):
        if self.isVisible():
            if delay_ms > 0:
                if not self._render_timer.isActive():
                    self._render_timer.start(delay_ms)
            else:
                self._render_timer.start(0)

    def showEvent(self, event):
        super().showEvent(event)
        self.request_render()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.request_render()

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() in (QEvent.Type.PaletteChange, QEvent.Type.FontChange, QEvent.Type.StyleChange):
            self.request_render()

    def _render(self):
        if not self.isVisible() or self.size().isEmpty():
            return
        gen = self._generation
        ratio = self.devicePixelRatioF()
        pixmap = QPixmap(self.size() * ratio)
        pixmap.setDevicePixelRatio(ratio)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        try:
            self._draw_curve(painter)
        finally:
            painter.end()
        if gen == self._generation:
            self.setPixmap(pixmap)

    def _draw_curve(self, painter):
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self._plot_rect()
        lo, hi = self._domain()
        black, white = self.layer.contrast_limits
        palette = self.palette()
        background = palette.color(QPalette.ColorRole.Base)
        text = palette.color(QPalette.ColorRole.Text)
        color = QColor(readable_channel_color(_colormap_color(self.layer), palette))
        grid = QColor(text)
        grid.setAlpha(55)
        painter.fillRect(rect, background)

        counts, edges, dist = self._compute_histogram(lo, hi, bins=128)
        sensor_max = _sensor_saturation_threshold(self.layer)
        stats = dist.saturation_stats(black, white, sensor_max)
        if stats != self._last_stats:
            self._last_stats = stats
            self.stats_updated.emit(stats)

        if counts is not None and counts.size > 0 and counts.max() > 0:
            heights = np.log10(counts.astype(np.float64) + 1.0) if self._log_scale else counts.astype(np.float64)
            peak = float(heights.max())
            if peak > 0:
                norm_h = heights / peak
                hist_fill = QColor(color)
                hist_fill.setAlpha(85 if background.lightness() > 128 else 95)
                under_fill = QColor('#2563eb')
                under_fill.setAlpha(155)
                clip_fill = QColor('#ef4444')
                clip_fill.setAlpha(165)
                sat_fill = QColor('#d946ef')
                sat_fill.setAlpha(190)
                bin_w = rect.width() / len(norm_h)
                painter.setPen(Qt.PenStyle.NoPen)
                for idx, h_frac in enumerate(norm_h):
                    if h_frac <= 0:
                        continue
                    bx = rect.left() + idx * bin_w
                    bh = h_frac * (rect.height() - 2)
                    by = rect.bottom() - bh
                    mid = 0.5 * (edges[idx] + edges[idx + 1])
                    if self._saturation_warning:
                        if sensor_max is not None and edges[idx + 1] >= sensor_max:
                            painter.setBrush(sat_fill)
                        elif mid >= white:
                            painter.setBrush(clip_fill)
                        elif mid <= black:
                            painter.setBrush(under_fill)
                        else:
                            painter.setBrush(hist_fill)
                    else:
                        painter.setBrush(hist_fill)
                    painter.drawRect(QRectF(bx, by, max(1.0, bin_w + 0.35), bh))
        elif self._scope == 'roi' and dist.total == 0:
            hint = QColor(text)
            hint.setAlpha(130)
            painter.setPen(hint)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, 'No ROI selected')

        # Grid and frame
        painter.setPen(QPen(grid, 0.8))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(rect)
        for fraction in (0.25, 0.5, 0.75):
            x = rect.left() + fraction * rect.width()
            painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
        painter.drawLine(QPointF(rect.left(), rect.center().y()), QPointF(rect.right(), rect.center().y()))

        # Gamma transfer curve
        transition_start, transition_end = max(lo, black), min(hi, white)
        values = (np.r_[lo, np.linspace(transition_start, transition_end, 100), hi]
                  if transition_start < transition_end else np.array([lo, hi]))
        denom = max(white - black, 1e-12)
        y_values = np.clip((values - black) / denom, 0, 1) ** self.layer.gamma
        curve = QPainterPath()
        for index, (value, normalized) in enumerate(zip(values, y_values)):
            point = QPointF(self._x_for_value(value, rect, (lo, hi)), rect.bottom() - normalized * rect.height())
            if index == 0:
                curve.moveTo(point)
            else:
                curve.lineTo(point)
        painter.setPen(QPen(color, 1.8))
        painter.drawPath(curve)

        # True sensor max marker line if inside domain
        if sensor_max is not None and lo < sensor_max <= hi and self._saturation_warning:
            sx = self._x_for_value(sensor_max, rect, (lo, hi))
            painter.setPen(QPen(QColor('#d946ef'), 1.2, Qt.PenStyle.DashLine))
            painter.drawLine(QPointF(sx, rect.top()), QPointF(sx, rect.bottom()))

        # Black & white markers
        for value, fill in ((black, QColor('#161a20')), (white, QColor('#f4f6f8'))):
            if not lo <= value <= hi:
                continue
            x = self._x_for_value(value, rect, (lo, hi))
            painter.setPen(QPen(text, 1, Qt.PenStyle.DotLine))
            painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
            painter.setPen(QPen(text, 1))
            painter.setBrush(fill)
            painter.drawPolygon(QPolygonF([
                QPointF(x - 5, rect.top() - 4), QPointF(x + 5, rect.top() - 4), QPointF(x, rect.top() + 6),
            ]))

        # Mode & stack-sampling tag inside plot top-right
        font = painter.font()
        font.setPointSizeF(max(7.0, font.pointSizeF() - 1))
        painter.setFont(font)
        tag = 'Log' if self._log_scale else 'Lin'
        if self._scope == 'stack' and dist.sampled_planes and dist.total_planes and dist.sampled_planes < dist.total_planes:
            tag = f'~{dist.sampled_planes}/{dist.total_planes} · {tag}'
        elif self._scope == 'stack_exact' and dist.total_planes:
            tag = f'Exact({dist.total_planes}) · {tag}'
        tag_color = QColor(text)
        tag_color.setAlpha(140)
        painter.setPen(tag_color)
        painter.drawText(QRectF(rect.left() + 4, rect.top() + 2, rect.width() - 8, 13), Qt.AlignmentFlag.AlignRight, tag)

        # Axis labels
        painter.setPen(text)
        for fraction in (0.0, 0.5, 1.0):
            value = lo + fraction * (hi - lo)
            x = rect.left() + fraction * rect.width()
            label = _format_value(value)
            width = painter.fontMetrics().horizontalAdvance(label) + 4
            left = min(max(2.0, x - width / 2), self.width() - width - 2)
            painter.drawText(QRectF(left, rect.bottom() + 3, width, 17), Qt.AlignmentFlag.AlignCenter, label)

    def wheelEvent(self, event):
        steps = event.angleDelta().y() / 120 or event.pixelDelta().y() / 60
        if not steps:
            return super().wheelEvent(event)
        event.accept()
        if self._drag_index is not None:
            return

        rect = self._plot_rect()
        ev_pos = event.position() if hasattr(event, 'position') else event.posF()
        fraction = float(np.clip((ev_pos.x() - rect.left()) / rect.width(), 0, 1))
        lo, hi = self._domain()
        anchor = lo + fraction * (hi - lo)
        span = (hi - lo) * 1.4 ** -float(np.clip(steps, -8, 8))
        if np.issubdtype(self.layer.dtype, np.integer):
            lower, upper = self._navigation_bounds()
            span = min(max(span, min(1.0, hi - lo)), upper - lower)
        else:
            lower, upper = -np.inf, np.inf
            span = max(span, np.finfo(float).tiny, 8 * abs(np.spacing(anchor)))

        left = min(max(anchor - fraction * span, lower), upper - span)
        right = left + span
        if np.isfinite(left) and np.isfinite(right) and left < right:
            self._set_domain(left, right)
            self.zoom_changed.emit()

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            return super().mousePressEvent(event)
        lo, hi = self._domain()
        visible_limits = [(index, value) for index, value in enumerate(self.layer.contrast_limits)
                          if lo <= value <= hi]
        if not visible_limits:
            return super().mousePressEvent(event)
        _INITIALIZED_RANGES.add(self.layer)
        x = event.pos().x()
        self._drag_domain = (lo, hi)
        self._drag_index = min(visible_limits, key=lambda item: abs(self._x_for_value(item[1]) - x))[0]
        self._move_limit(x)
        event.accept()

    def mouseMoveEvent(self, event):
        if self._drag_index is not None:
            self._move_limit(event.pos().x())
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._drag_index is not None and event.button() == Qt.MouseButton.LeftButton:
            self._move_limit(event.pos().x())
            self._drag_index = None
            self._drag_domain = None
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def _move_limit(self, x):
        rect = self._plot_rect()
        low, high = self._drag_domain
        value = low + float(np.clip((x - rect.left()) / rect.width(), 0, 1)) * (high - low)
        other = self.layer.contrast_limits[1 - self._drag_index]
        gap = max((high - low) * 1e-6, abs(np.spacing(float(other))))
        if np.issubdtype(self.layer.dtype, np.integer):
            value = float(round(value))
            gap = 1.0
        if self._drag_index == 0:
            value = min(value, max(low, other - gap))
        else:
            value = max(value, min(high, other + gap))
        _set_limit(self.layer, self._drag_index, value)


class ChannelControls(QFrame):
    copy_requested = Signal(object)

    def __init__(self, layer, presentation, parent=None, *, roi_mask_provider=None, dims_provider=None,
                 is_playing_provider=None):
        super().__init__(parent)
        self.layer = layer
        self.presentation = presentation
        self._is_playing_provider = is_playing_provider
        self._updating_colormap = False
        if layer not in _INITIAL_STATE:
            _INITIAL_STATE[layer] = {
                'contrast_limits': tuple(layer.contrast_limits),
                'gamma': float(layer.gamma),
                'opacity': float(layer.opacity),
                'colormap': layer.colormap,
            }
        _BASE_COLORMAPS.setdefault(layer, layer.colormap)
        flags = _DISPLAY_FLAGS.setdefault(layer, {'invert': False, 'saturation': False, 'log': False, 'scope': 'frame'})

        self._initial_range_timer = QTimer(self)
        self._initial_range_timer.setSingleShot(True)
        self._initial_range_timer.timeout.connect(self._initialize_range)
        self.setObjectName('channelLutCard')
        self.setStyleSheet('''
            QFrame#channelLutCard { border: 1px solid palette(mid); border-radius: 5px; }
            QToolButton#channelLutHeader { border: 0; padding: 2px 2px; font-weight: 600; text-align: left; }
            QToolButton#channelLutHeader:hover { background: palette(alternate-base); }
            QLineEdit[limitField="true"] { border: 1px solid palette(mid); border-radius: 3px; padding: 2px 4px; }
            QLineEdit[limitField="true"]:focus { border-color: palette(highlight); }
            QToolButton[histToggle="true"] { font-size: 10px; padding: 1px 4px; border: 1px solid palette(mid); border-radius: 3px; }
            QToolButton[histToggle="true"]:checked { background: palette(highlight); color: palette(highlighted-text); }
        ''')
        layout = QVBoxLayout(self)
        layout.setContentsMargins(7, 5, 7, 6)
        layout.setSpacing(3)
        header = QHBoxLayout()
        header.setSpacing(2)
        self.header = QToolButton()
        self.header.setObjectName('channelLutHeader')
        self.header.setCheckable(True)
        self.header.setChecked(True)
        self.header.setArrowType(Qt.ArrowType.DownArrow)
        self.header.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.header.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        header.addWidget(self.header, 1)
        for text, tooltip, action in (
            ('Fit', 'Zoom to the current black and white limits', self._fit_plot),
            ('Full', 'Show the full intensity range', self._full_plot),
        ):
            button = QToolButton()
            button.setText(text)
            button.setToolTip(tooltip)
            button.clicked.connect(lambda _checked=False, action=action: action())
            header.addWidget(button)
        auto = QToolButton()
        auto.setText('Auto')
        auto.setToolTip('Automatically set the black and white limits for this channel')
        auto.clicked.connect(self._auto_contrast)
        header.addWidget(auto)
        copy = QToolButton()
        copy.setText('Copy…')
        copy.setToolTip('Copy black and white limits, gamma, and colormap to matching channels')
        copy.clicked.connect(lambda: self.copy_requested.emit(self.layer))
        header.addWidget(copy)
        layout.addLayout(header)

        self.body = QWidget()
        body_layout = QVBoxLayout(self.body)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(3)
        limits = QHBoxLayout()
        limits.setSpacing(5)
        self.limit_fields = []
        for index, title in enumerate(('Black', 'White')):
            limits.addWidget(QLabel(title))
            field = QLineEdit()
            field.setProperty('limitField', True)
            field.setAlignment(Qt.AlignmentFlag.AlignRight)
            validator = QDoubleValidator(field)
            validator.setLocale(QLocale.c())
            field.setValidator(validator)
            field.setToolTip('Enter a value and press Enter to apply it')
            field.editingFinished.connect(lambda i=index, box=field: self._edit_limit(i, box))
            limits.addWidget(field, 1)
            self.limit_fields.append(field)
        body_layout.addLayout(limits)

        self.plot = ContrastPlot(layer, roi_mask_provider=roi_mask_provider, dims_provider=dims_provider)
        self.plot.set_log_scale(flags['log'])
        self.plot.set_scope(flags['scope'])
        self.plot.set_saturation_warning(flags['saturation'])
        self.plot.stats_updated.connect(self._update_sat_badge)
        body_layout.addWidget(self.plot)

        self.pan_bar = QScrollBar(Qt.Orientation.Horizontal)
        self.pan_bar.setAccessibleName('LUT intensity range')
        self.pan_bar.setToolTip('Drag to move across the intensity range after zooming in')
        body_layout.addWidget(self.pan_bar)
        self.plot.zoom_changed.connect(self._sync_pan_bar)
        self.pan_bar.valueChanged.connect(self._pan_plot)
        self._sync_pan_bar()

        # Compact histogram & display options strip
        hist_row = QHBoxLayout()
        hist_row.setContentsMargins(0, 0, 0, 0)
        hist_row.setSpacing(3)

        self.log_button = QToolButton()
        self.log_button.setText('Log')
        self.log_button.setProperty('histToggle', True)
        self.log_button.setCheckable(True)
        self.log_button.setChecked(flags['log'])
        self.log_button.setToolTip('Switch histogram vertical axis between Linear and Log')
        self.log_button.toggled.connect(self._toggle_log)
        hist_row.addWidget(self.log_button)

        self.scope_combo = QComboBox()
        self.scope_combo.setAccessibleName('Histogram scope')
        self.scope_combo.setToolTip('Histogram sampling scope: Current Frame, Stack (fast sampled or exact), or Selected ROI')
        self.scope_combo.addItem('Frame', 'frame')
        self.scope_combo.addItem('Stack', 'stack')
        self.scope_combo.addItem('Stack (Exact)', 'stack_exact')
        self.scope_combo.addItem('ROI', 'roi')
        idx = self.scope_combo.findData(flags['scope'])
        if idx >= 0:
            self.scope_combo.setCurrentIndex(idx)
        self.scope_combo.setMaximumHeight(21)
        self.scope_combo.currentIndexChanged.connect(self._scope_changed)
        hist_row.addWidget(self.scope_combo)

        self.percentile_button = QToolButton()
        self.percentile_button.setText('%')
        self.percentile_button.setProperty('histToggle', True)
        self.percentile_button.setToolTip('Auto-contrast by intensity percentile')
        pct_menu = QMenu(self.percentile_button)
        for lo_p, hi_p in ((0.1, 99.9), (0.5, 99.5), (1.0, 99.0), (2.0, 98.0), (0.01, 99.99)):
            act = pct_menu.addAction(f'{lo_p:g}% – {hi_p:g}%')
            act.triggered.connect(lambda _c=False, a=lo_p, b=hi_p: self.apply_percentile(a, b))
        pct_menu.addSeparator()
        pct_menu.addAction('Custom Percentile…', self._custom_percentile)
        self.percentile_button.setMenu(pct_menu)
        self.percentile_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        hist_row.addWidget(self.percentile_button)

        self.sat_button = QToolButton()
        self.sat_button.setText('Sat')
        self.sat_button.setProperty('histToggle', True)
        self.sat_button.setCheckable(True)
        self.sat_button.setChecked(flags['saturation'])
        self.sat_button.setToolTip('Saturation Warning: highlight below-black (blue), display-clipped (red), and true sensor-saturated (magenta) pixels')
        self.sat_button.toggled.connect(self._toggle_saturation)
        hist_row.addWidget(self.sat_button)

        self.invert_button = QToolButton()
        self.invert_button.setText('Inv')
        self.invert_button.setProperty('histToggle', True)
        self.invert_button.setCheckable(True)
        self.invert_button.setChecked(flags['invert'])
        self.invert_button.setToolTip('Invert channel colormap')
        self.invert_button.toggled.connect(self._toggle_invert)
        hist_row.addWidget(self.invert_button)

        self.reset_button = QToolButton()
        self.reset_button.setText('Reset')
        self.reset_button.setProperty('histToggle', True)
        self.reset_button.setToolTip('Restore initial LUT limits, gamma, opacity, and colormap')
        self.reset_button.clicked.connect(self.reset_display)
        hist_row.addWidget(self.reset_button)

        hist_row.addStretch(1)
        body_layout.addLayout(hist_row)

        self.sat_label = QLabel()
        self.sat_label.setStyleSheet('font-size: 10px; padding: 1px 2px;')
        self.sat_label.hide()
        body_layout.addWidget(self.sat_label)

        parameters = QGridLayout()
        parameters.setContentsMargins(0, 0, 0, 0)
        parameters.setHorizontalSpacing(7)
        parameters.setVerticalSpacing(2)
        self.opacity = self._slider('opacity', 0, 1, 0.01)
        self.gamma = self._slider('gamma', 0.2, 2, 0.02)
        for row, (label, slider) in enumerate((('Opacity', self.opacity), ('Gamma', self.gamma))):
            parameters.addWidget(QLabel(label), row, 0)
            parameters.addWidget(slider, row, 1)
        self.colormap = QtColormapControl(self, layer)
        parameters.addWidget(QLabel('Colormap'), 2, 0)
        parameters.addWidget(self.colormap.colormapWidget, 2, 1)
        parameters.setColumnStretch(1, 1)
        body_layout.addLayout(parameters)
        layout.addWidget(self.body)
        self.header.toggled.connect(self._expand)

        self.layer.events.contrast_limits.connect(self._sync_limits)
        self.layer.events.contrast_limits_range.connect(self._refresh_range)
        self.layer.events.gamma.connect(self._sync_gamma)
        self.layer.events.opacity.connect(self._sync_opacity)
        self.layer.events.colormap.connect(self._sync_colormap)
        self.layer.events.data.connect(self._on_data_replaced)
        self.layer.events.set_data.connect(self._on_slice_updated)
        self.refresh_title()
        self._sync_limits()

    def _on_data_replaced(self, event=None):
        """Static or in-place layer.data update -> bump revision & schedule coalesced refresh."""
        self.plot.invalidate_histogram(bump_revision=True)
        self.plot.request_render(delay_ms=40)

    def _on_slice_updated(self, event=None):
        """Slice changed -> mark dirty only and coalesce refresh (throttled during playback)."""
        self.plot.invalidate_histogram(bump_revision=False)
        playing = bool(self._is_playing_provider and self._is_playing_provider())
        self.plot.request_render(delay_ms=120 if playing else 40)

    def refresh_histogram(self, *, immediate: bool = False):
        self.plot.invalidate_histogram(bump_revision=False)
        self.plot.request_render(delay_ms=0 if immediate else 40)

    def _toggle_log(self, checked):
        _DISPLAY_FLAGS[self.layer]['log'] = bool(checked)
        self.plot.set_log_scale(checked)

    def _scope_changed(self, index):
        scope = self.scope_combo.itemData(index) or 'frame'
        _DISPLAY_FLAGS[self.layer]['scope'] = scope
        self.plot.set_scope(scope)

    def _toggle_saturation(self, checked):
        _DISPLAY_FLAGS[self.layer]['saturation'] = bool(checked)
        self.plot.set_saturation_warning(checked)
        self._apply_display_colormap()
        if self.plot._last_stats is not None:
            self._update_sat_badge(self.plot._last_stats)

    def _toggle_invert(self, checked):
        _DISPLAY_FLAGS[self.layer]['invert'] = bool(checked)
        self._apply_display_colormap()

    def _apply_display_colormap(self):
        flags = _DISPLAY_FLAGS.get(self.layer, {'invert': False, 'saturation': False})
        base = _BASE_COLORMAPS.get(self.layer, self.layer.colormap)
        sensor_max = _sensor_saturation_threshold(self.layer)
        derived = _build_display_colormap(
            base,
            invert=flags['invert'],
            saturation_warning=flags['saturation'],
            contrast_limits=tuple(self.layer.contrast_limits),
            sensor_max=sensor_max,
        )
        if derived is not self.layer.colormap:
            self._updating_colormap = True
            try:
                self.layer.colormap = derived
            finally:
                self._updating_colormap = False

    def _update_sat_badge(self, stats: dict):
        show = self.sat_button.isChecked()
        if not show or stats.get('total', 0) == 0:
            self.sat_label.hide()
            return
        parts = [
            f"Under: {stats['below_black_pct']:.2f}%",
            f"Clip: {stats['display_clipped_pct']:.2f}%",
        ]
        sensor_sat = stats.get('sensor_saturated_pct')
        if sensor_sat is not None:
            smax = stats.get('sensor_max')
            bits_tag = f' ({int(round(np.log2(smax + 1)))}-bit)' if smax and smax > 0 else ''
            parts.append(f"Sensor Sat{bits_tag}: {sensor_sat:.2f}%")
        self.sat_label.setText(' · '.join(parts))
        if sensor_sat and sensor_sat > 0:
            self.sat_label.setStyleSheet('font-size: 10px; color: #d946ef; font-weight: 600; padding: 1px 2px;')
        elif stats['display_clipped_pct'] > 0:
            self.sat_label.setStyleSheet('font-size: 10px; color: #ef4444; padding: 1px 2px;')
        else:
            self.sat_label.setStyleSheet('font-size: 10px; padding: 1px 2px;')
        self.sat_label.show()

    def apply_percentile(self, low_pct: float, high_pct: float):
        dist = self.plot._current_distribution()
        limits = dist.percentile_limits(low_pct, high_pct)
        if limits is None:
            return
        lo, hi = limits
        if not np.isfinite(lo) or not np.isfinite(hi):
            return
        if hi <= lo:
            hi = lo + (1.0 if np.issubdtype(self.layer.dtype, np.integer) else max(1e-6, abs(lo) * 0.01))
        _INITIALIZED_RANGES.add(self.layer)
        if self.layer.auto_contrast:
            self.layer.auto_contrast = False
        self.layer.contrast_limits = (float(lo), float(hi))
        self._fit_plot()

    def _custom_percentile(self):
        dialog = QDialog(self)
        dialog.setWindowTitle('Percentile Auto-Contrast')
        form = QFormLayout(dialog)
        lo_spin = QDoubleSpinBox(dialog)
        lo_spin.setRange(0.0, 49.99)
        lo_spin.setDecimals(2)
        lo_spin.setValue(0.5)
        lo_spin.setSuffix(' %')
        hi_spin = QDoubleSpinBox(dialog)
        hi_spin.setRange(50.01, 100.0)
        hi_spin.setDecimals(2)
        hi_spin.setValue(99.5)
        hi_spin.setSuffix(' %')
        form.addRow('Low percentile', lo_spin)
        form.addRow('High percentile', hi_spin)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.apply_percentile(lo_spin.value(), hi_spin.value())

    def reset_display(self):
        state = _INITIAL_STATE.get(self.layer)
        with QSignalBlocker(self.sat_button), QSignalBlocker(self.invert_button):
            self.sat_button.setChecked(False)
            self.invert_button.setChecked(False)
        _DISPLAY_FLAGS[self.layer]['saturation'] = False
        _DISPLAY_FLAGS[self.layer]['invert'] = False
        self.plot.set_saturation_warning(False)
        self.sat_label.hide()
        if state is not None:
            _BASE_COLORMAPS[self.layer] = state['colormap']
            self._updating_colormap = True
            try:
                self.layer.colormap = state['colormap']
            finally:
                self._updating_colormap = False
            self.layer.gamma = state['gamma']
            self.layer.opacity = state['opacity']
            self.layer.contrast_limits = state['contrast_limits']
        else:
            self.layer.gamma = 1.0
            self.layer.opacity = 1.0
            self.layer.reset_contrast_limits(mode='slice')
        self._fit_plot()

    def refresh_title(self, presentation=None):
        if presentation is not None:
            self.presentation = presentation
        name, _ = self.presentation
        base, color = channel_presentation(self.layer)
        if name != base:
            color = _colormap_color(self.layer).name()
        self.header.setText(name)
        self.header.setStyleSheet(f'color: {readable_channel_color(color, self.palette())};')
        self.header.setToolTip(self.layer.metadata.get('channel_original_name') or self.layer.name)

    def _slider(self, attr, minimum, maximum, step):
        slider = QLabeledDoubleSlider(Qt.Orientation.Horizontal, self)
        value = getattr(self.layer, attr)
        slider.setRange(min(minimum, value), max(maximum, value))
        slider.setSingleStep(step)
        slider.setValue(value)
        entry = slider.findChild(QLineEdit)
        if entry is not None:
            entry.setToolTip('Enter a value and press Enter to apply it')
        slider.valueChanged.connect(lambda value: setattr(self.layer, attr, value))
        return slider

    def _expand(self, checked):
        self.body.setVisible(checked)
        self.header.setArrowType(Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow)

    def _auto_contrast(self):
        self.layer.reset_contrast_limits(mode='slice')
        self._fit_plot()

    def _fit_plot(self):
        _INITIALIZED_RANGES.add(self.layer)
        self.layer.contrast_limits_range = tuple(self.layer.contrast_limits)
        self.plot.reset_zoom()

    def _full_plot(self):
        _INITIALIZED_RANGES.add(self.layer)
        self.layer.reset_contrast_limits_range(mode='slice')
        self.plot.reset_zoom()

    def _initialize_range(self):
        if self.layer in _INITIALIZED_RANGES or self.layer._should_calc_clims:
            return
        _INITIAL_STATE[self.layer]['contrast_limits'] = tuple(self.layer.contrast_limits)
        self._fit_plot()

    def _edit_limit(self, index, field):
        _INITIALIZED_RANGES.add(self.layer)
        try:
            value = float(field.text())
        except ValueError:
            self._sync_limits()
            return
        _set_limit(self.layer, index, value)
        self._sync_limits()

    def _sync_limits(self, event=None):
        for field, value in zip(self.limit_fields, self.layer.contrast_limits):
            field.setText(_format_value(value))
        if _DISPLAY_FLAGS.get(self.layer, {}).get('saturation'):
            self._apply_display_colormap()
        self._refresh_plot()
        if self.layer.source.reader_plugin == PLUGIN_NAME and self.layer not in _INITIALIZED_RANGES:
            self._initial_range_timer.start(0)

    def _refresh_plot(self, event=None):
        self.plot.request_render()

    def _refresh_range(self, event=None):
        self._refresh_plot()
        self._sync_pan_bar()

    def _sync_pan_bar(self):
        lo, hi = self.plot._domain()
        lower, upper = self.plot._navigation_bounds()
        span = float(hi) - float(lo)
        width = upper - lower
        travel = width - span
        steps = 0
        page = _SCROLL_TICKS
        if np.isfinite(width) and travel > 0:
            page = min(_SCROLL_TICKS - 1, max(1, round(span / width * _SCROLL_TICKS)))
            steps = _SCROLL_TICKS - page
        self._pan_range = (lower, upper, span)
        with QSignalBlocker(self.pan_bar):
            self.pan_bar.setRange(0, steps)
            self.pan_bar.setPageStep(page)
            self.pan_bar.setSingleStep(max(1, page // 20))
            self.pan_bar.setValue(round((lo - lower) / travel * steps) if steps else 0)
        self.pan_bar.setEnabled(steps > 0)

    def _pan_plot(self, value):
        lower, upper, span = self._pan_range
        fraction = value / self.pan_bar.maximum()
        left = lower + (upper - lower - span) * fraction
        left = min(left, np.nextafter(upper, lower))
        right = min(upper, max(left + span, np.nextafter(left, upper)))
        self.plot._set_domain(left, right)

    def _sync_gamma(self, event=None):
        value = self.layer.gamma
        with QSignalBlocker(self.gamma):
            self.gamma.setRange(min(0.2, value), max(2.0, value))
            self.gamma.setValue(value)
        self._refresh_plot()

    def _sync_opacity(self, event=None):
        with QSignalBlocker(self.opacity):
            self.opacity.setValue(self.layer.opacity)

    def _sync_colormap(self, event=None):
        if not self._updating_colormap:
            _BASE_COLORMAPS[self.layer] = self.layer.colormap
            flags = _DISPLAY_FLAGS.get(self.layer, {})
            if flags.get('invert') or flags.get('saturation'):
                self._apply_display_colormap()
        self.refresh_title()
        self._refresh_plot()

    def disconnect(self):
        self._initial_range_timer.stop()
        self.plot._render_timer.stop()
        self.layer.events.contrast_limits.disconnect(self._sync_limits)
        self.layer.events.contrast_limits_range.disconnect(self._refresh_range)
        self.layer.events.gamma.disconnect(self._sync_gamma)
        self.layer.events.opacity.disconnect(self._sync_opacity)
        self.layer.events.colormap.disconnect(self._sync_colormap)
        self.layer.events.data.disconnect(self._on_data_replaced)
        self.layer.events.set_data.disconnect(self._on_slice_updated)
        self.colormap.disconnect_widget_controls()


class LutPanel(QScrollArea):
    """Scrollable, independent LUT controls for all channels in the current file."""

    copy_requested = Signal(object)

    def __init__(self, parent=None, *, roi_mask_provider=None, dims_provider=None, is_playing_provider=None):
        super().__init__(parent)
        self._roi_mask_provider = roi_mask_provider
        self._dims_provider = dims_provider
        self._is_playing_provider = is_playing_provider
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setMinimumHeight(160)
        self.setMinimumWidth(210)
        contents = QWidget()
        self._layout = QVBoxLayout(contents)
        self._layout.setContentsMargins(7, 4, 7, 6)
        self._layout.setSpacing(7)
        self._layout.addStretch(1)
        self.setWidget(contents)
        self._empty = QLabel('Open an image to view its channels')
        self._empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._layout.insertWidget(0, self._empty)
        self.cards = {}
        self._inactive = {}
        self._expanded = WeakKeyDictionary()

    def set_roi_mask_provider(self, provider):
        self._roi_mask_provider = provider
        for card in self.cards.values():
            card.plot._roi_mask_provider = provider

    def refresh_histograms(self, *, immediate: bool = False):
        for card in self.cards.values():
            card.refresh_histogram(immediate=immediate)

    def set_layers(self, layers, *, retained=()):
        layers = tuple(layers)
        presentations = channel_presentations(layers)
        changed = layers != tuple(self.cards)
        if changed:
            for layer, card in self.cards.items():
                self._layout.removeWidget(card)
                card.hide()
                self._inactive[layer] = card
            self.cards.clear()
            self._empty.setVisible(not layers)
        for layer in layers:
            card = self.cards.get(layer) or self._inactive.pop(layer, None)
            if card is None:
                card = ChannelControls(
                    layer, presentations[layer],
                    roi_mask_provider=self._roi_mask_provider,
                    dims_provider=self._dims_provider,
                    is_playing_provider=self._is_playing_provider,
                )
                card.copy_requested.connect(self.copy_requested.emit)
                card.header.setChecked(self._expanded.get(layer, True))
            else:
                card.plot._roi_mask_provider = self._roi_mask_provider
                card.plot._dims_provider = self._dims_provider
                card.refresh_title(presentations[layer])
            if changed:
                self.cards[layer] = card
                self._layout.insertWidget(self._layout.count() - 1, card)
                card.show()
        if changed:
            self.verticalScrollBar().setValue(0)

        recent = [layer for layer in self._inactive if layer in retained][-_MAX_INACTIVE_CARDS:]
        for layer in tuple(self._inactive):
            if layer not in recent:
                card = self._inactive.pop(layer)
                self._expanded[layer] = card.header.isChecked()
                card.disconnect()
                card.deleteLater()
