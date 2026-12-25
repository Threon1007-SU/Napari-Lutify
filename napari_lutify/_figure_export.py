"""Pixel-exact 1:1 Montage Engine, Merge/Scale-Bar Validation, Presets, and Render Cache."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
import math
from pathlib import Path
import re
import uuid

import numpy as np
import tifffile
from napari.utils.colormaps import AVAILABLE_COLORMAPS, Colormap, ensure_colormap
from PIL import Image as PILImage
from qtpy.QtCore import QPointF, QRectF, Qt
from qtpy.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter, QPainterPath, QPen, QPolygonF
from qtpy.QtWidgets import QApplication

_HEADLESS_QAPP = None


def _ensure_qapp():
    """Ensure a QGuiApplication/QApplication exists before offscreen QPainter/QFont rendering."""
    global _HEADLESS_QAPP
    app = QApplication.instance()
    if app is None:
        _HEADLESS_QAPP = QApplication([])
        app = _HEADLESS_QAPP
    return app

from ._display_tools import (
    _layer_pixel_size_um,
    composite_channel_contributions,
    extract_2d_plane,
    map_single_channel_float,
    snapshot_channel_lut_spec,
)
from ._lut_controls import channel_presentation, channel_presentations
from ._overlay_hud import draw_scale_bar_qpainter
from ._overlay_style import (
    OverlayConfig,
    ScaleBarComputation,
    ScaleBarRangeError,
    ScaleBarStyle,
    _atomic_write_json,
    anchor_box_in_tile,
    choose_scale_bar_length,
    format_timestamp_text,
    normalize_unit_symbol,
    overlay_config_dir,
    resolve_scale_bar_colors,
    resolve_scale_bar_metrics,
    system_ui_font_family,
    tile_shows_scale_bar,
    valid_scale_bar_range,
)
from ._plane_cache import resolve_layer_lead_indices


# ---------------------------------------------------------------------------
# Exceptions & Core Data Structures (P0-2, P0-3, P0-4)
# ---------------------------------------------------------------------------

class MergeCompatibilityError(ValueError):
    """Raised when channels selected for Merge disagree in shape, axes, calibration, or spatial transform."""

    def __init__(self, conflicts: list[str]):
        self.conflicts = list(conflicts)
        msg = 'Cannot merge incompatible channels:\n• ' + '\n• '.join(self.conflicts)
        super().__init__(msg)


class CalibrationMissingError(ValueError):
    """Raised when a physical scale bar is enabled on an uncalibrated panel."""


@dataclass(frozen=True)
class FigurePanelSpec:
    """Typed panel specification separating panel kind, source identity, and display label (P0-4)."""

    kind: str                                           # 'channel' | 'merge' | 'inset'
    panel_id: str                                       # unique internal ID, never overloaded with display text
    source_name: str                                    # original channel/source name
    label: str                                          # editable displayed title ('' hides label)
    color_hex: str = '#ffffff'                          # effective label/accent color
    layer: object | None = None                         # exact napari Layer for kind == 'channel'
    inset: object | None = None                         # exact PinnedInset for kind == 'inset'
    colormap: object | None = None                      # optional Colormap or colormap name override
    contrast_limits: tuple[float, float] | None = None  # optional export-only black/white override
    gamma: float | None = None                          # optional export-only gamma override
    opacity: float | None = None                        # optional export-only opacity override
    custom_label_color: str | None = None               # optional explicit label hex color


# ---------------------------------------------------------------------------
# Layer Geometry, Calibration, Colormap & Merge Compatibility Validation
# ---------------------------------------------------------------------------

_PREFERRED_EXPORT_COLORMAPS = (
    'green', 'red', 'blue', 'cyan', 'magenta', 'yellow', 'gray', 'gray_r',
    'fire', 'viridis', 'magma', 'inferno', 'plasma', 'turbo', 'ice', 'HiLo',
    'bop blue', 'bop orange', 'bop purple', 'I Forest', 'I Orange', 'I Purple',
    'I Blue', 'I Bordeaux', 'hsv', 'twilight', 'twilight_shifted', 'gist_earth', 'PiYG',
)

_GENERIC_CHANNEL_RE = re.compile(r'^(?:channel|ch|c)[\s_\-]*\d+$', re.IGNORECASE)


def ordered_export_colormaps() -> list[str]:
    names = [name for name in _PREFERRED_EXPORT_COLORMAPS if name in AVAILABLE_COLORMAPS]
    seen = set(names)
    for name in sorted(AVAILABLE_COLORMAPS):
        if name not in seen and name != 'nan':
            names.append(name)
            seen.add(name)
    return names


def resolve_export_colormap(cmap_or_name) -> Colormap:
    if isinstance(cmap_or_name, Colormap):
        return cmap_or_name
    if isinstance(cmap_or_name, dict) and 'colors' in cmap_or_name:
        return Colormap(
            colors=np.asarray(cmap_or_name['colors'], dtype=np.float32),
            controls=np.asarray(cmap_or_name.get('controls', [0.0, 1.0]), dtype=np.float32),
            interpolation=str(cmap_or_name.get('interpolation', 'linear')),
            name=str(cmap_or_name.get('name', 'custom')),
        )
    return ensure_colormap(str(cmap_or_name))


def serialize_colormap(cmap_or_name) -> str | dict | None:
    if cmap_or_name is None:
        return None
    if isinstance(cmap_or_name, str):
        return cmap_or_name
    if isinstance(cmap_or_name, Colormap):
        name = str(getattr(cmap_or_name, 'name', ''))
        if name in AVAILABLE_COLORMAPS:
            return name
        interp = str(getattr(cmap_or_name, 'interpolation', 'linear'))
        if '.' in interp:
            interp = interp.split('.')[-1].lower()
        return {
            'name': name or 'custom',
            'colors': np.asarray(cmap_or_name.colors, dtype=float).tolist(),
            'controls': np.asarray(cmap_or_name.controls, dtype=float).tolist(),
            'interpolation': interp,
        }
    return str(cmap_or_name)


def colormap_label_hex(cmap_or_name, *, bg_color: str = '#000000') -> str:
    """Derive a crisp readable label color matching a pseudocolor LUT."""
    is_dark = str(bg_color).lower() in ('#000000', 'black')
    if isinstance(cmap_or_name, str) and cmap_or_name in ('gray', 'gray_r'):
        return '#ffffff' if is_dark else '#111111'
    try:
        cmap = resolve_export_colormap(cmap_or_name)
        name = str(getattr(cmap, 'name', '')).lower()
        if name in ('gray', 'gray_r', 'grays', 'gray_inv'):
            return '#ffffff' if is_dark else '#111111'
        rgb = np.asarray(cmap.map(np.array([0.88], dtype=np.float32))[0, :3], dtype=float)
        if float(np.max(rgb) - np.min(rgb)) < 0.08:
            return '#ffffff' if is_dark else '#111111'
        if is_dark:
            rgb = np.clip(rgb * 0.78 + 0.22, 0.0, 1.0)
        else:
            rgb = np.clip(rgb * 0.72, 0.0, 1.0)
        return f'#{int(round(rgb[0] * 255)):02x}{int(round(rgb[1] * 255)):02x}{int(round(rgb[2] * 255)):02x}'
    except Exception:
        return '#ffffff' if is_dark else '#111111'


def layer_spatial_shape(layer) -> tuple[int, int]:
    """Return `(height, width)` directly from array shape without reading pixels (P2)."""
    data = layer.data[0] if getattr(layer, 'multiscale', False) else layer.data
    shape = tuple(int(s) for s in data.shape)
    if getattr(layer, 'rgb', False) and len(shape) >= 3:
        return (shape[-3], shape[-2])
    if len(shape) >= 2:
        return (shape[-2], shape[-1])
    if len(shape) == 1:
        return (1, shape[0])
    return (16, 16)


def layer_spatial_calibration(
    layer,
    *,
    manual_calibration_um: tuple[float | None, float | None] | None = None,
) -> tuple[float | None, float | None]:
    """Return `(py_um, px_um)` for `layer`, applying optional manual `(py_um, px_um)` override."""
    if manual_calibration_um is not None:
        my, mx = manual_calibration_um
        if my is not None and mx is not None and my > 0 and mx > 0:
            return (float(my), float(mx))
    return _layer_pixel_size_um(layer)


def _layer_spatial_axis_labels(layer) -> tuple[str, str]:
    raw = [str(a).strip().upper() for a in getattr(layer, 'axis_labels', ())]
    if len(raw) >= 2:
        return (raw[-2], raw[-1])
    return ('Y', 'X')


def _layer_spatial_transform_2d(layer) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Return `(scale_yx, translate_yx, affine_2d_3x3_or_None)` for a layer's last 2 spatial axes."""
    scale = np.asarray(getattr(layer, 'scale', (1.0, 1.0)), dtype=float)
    translate = np.asarray(getattr(layer, 'translate', (0.0, 0.0)), dtype=float)
    s_yx = scale[-2:] if len(scale) >= 2 else np.ones(2, dtype=float)
    t_yx = translate[-2:] if len(translate) >= 2 else np.zeros(2, dtype=float)
    aff_mat = None
    try:
        ndim = int(getattr(layer, 'ndim', len(scale)))
        if ndim >= 2 and hasattr(layer, '_data_to_world'):
            sliced = layer._data_to_world.set_slice((ndim - 2, ndim - 1))
            aff_mat = np.asarray(sliced.affine_matrix, dtype=float)
    except Exception:
        aff_mat = None
    return s_yx, t_yx, aff_mat


def validate_merge_compatibility(
    layers: list,
    *,
    manual_calibration_um: tuple[float | None, float | None] | None = None,
) -> list[str]:
    """Validate that all channels participating in Merge share shape, axes, calibration, and spatial transform (P0-3)."""
    if len(layers) <= 1:
        return []
    conflicts: list[str] = []
    ref = layers[0]
    ref_name = channel_presentation(ref)[0]
    ref_shape = layer_spatial_shape(ref)
    ref_axes = _layer_spatial_axis_labels(ref)
    ref_cal = layer_spatial_calibration(ref, manual_calibration_um=manual_calibration_um)
    ref_s, ref_t, ref_aff = _layer_spatial_transform_2d(ref)

    for layer in layers[1:]:
        name = channel_presentation(layer)[0]
        shp = layer_spatial_shape(layer)
        if shp != ref_shape:
            conflicts.append(
                f"'{name}' shape {shp[1]}×{shp[0]} differs from '{ref_name}' {ref_shape[1]}×{ref_shape[0]}"
            )
        ax = _layer_spatial_axis_labels(layer)
        if ax != ref_axes and all(a in ('X', 'Y', 'Z', 'T', 'P') for a in (*ax, *ref_axes)):
            conflicts.append(
                f"'{name}' spatial axes {ax} differ from '{ref_name}' {ref_axes}"
            )
        cal = layer_spatial_calibration(layer, manual_calibration_um=manual_calibration_um)
        if (ref_cal[0] is None) != (cal[0] is None) or (ref_cal[1] is None) != (cal[1] is None):
            conflicts.append(
                f"'{name}' pixel calibration {cal} differs from '{ref_name}' {ref_cal}"
            )
        elif ref_cal[0] is not None and cal[0] is not None:
            if not (math.isclose(ref_cal[0], cal[0], rel_tol=1e-4, abs_tol=1e-9)
                    and math.isclose(ref_cal[1], cal[1], rel_tol=1e-4, abs_tol=1e-9)):
                conflicts.append(
                    f"'{name}' pixel size ({cal[1]:.4g}×{cal[0]:.4g} µm) differs from "
                    f"'{ref_name}' ({ref_cal[1]:.4g}×{ref_cal[0]:.4g} µm)"
                )
        s_yx, t_yx, aff = _layer_spatial_transform_2d(layer)
        if not np.allclose(s_yx, ref_s, rtol=1e-4, atol=1e-6):
            conflicts.append(
                f"'{name}' spatial scale {tuple(np.round(s_yx, 5))} differs from "
                f"'{ref_name}' {tuple(np.round(ref_s, 5))}"
            )
        if not np.allclose(t_yx, ref_t, rtol=1e-4, atol=1e-5):
            conflicts.append(
                f"'{name}' spatial origin/translate {tuple(np.round(t_yx, 4))} differs from "
                f"'{ref_name}' {tuple(np.round(ref_t, 4))}"
            )
        elif ref_aff is not None and aff is not None and not np.allclose(aff, ref_aff, rtol=1e-4, atol=1e-5):
            conflicts.append(
                f"'{name}' 2D spatial affine transform differs from '{ref_name}'"
            )
    return conflicts


# ---------------------------------------------------------------------------
# Scale Bar Validation Helper (P0-2)
# ---------------------------------------------------------------------------

def effective_scale_bar_um_per_px(
    py_um: float | None,
    px_um: float | None,
    style: ScaleBarStyle,
) -> float | None:
    """Return the exact µm/px spacing along the scale bar's axis (Y for vertical, X for horizontal)."""
    is_px_mode = (
        normalize_unit_symbol(style.unit_mode) == 'px'
        or (str(style.length_mode).lower() == 'fixed' and normalize_unit_symbol(style.fixed_unit) == 'px')
    )
    if is_px_mode:
        return 1.0
    if style.orientation == 'vertical':
        return py_um if (py_um is not None and py_um > 0) else None
    return px_um if (px_um is not None and px_um > 0) else None


def validate_panel_scale_bar(
    panel_w_px: float,
    panel_h_px: float,
    py_um: float | None,
    px_um: float | None,
    style: ScaleBarStyle,
    *,
    panel_name: str = '',
    strict_missing: bool = True,
    strict_fixed: bool = True,
    hide_label_override: bool = False,
) -> ScaleBarComputation | None:
    """Validate and compute a panel's scale bar using the exact axis calibration (X or Y)."""
    if not style.visible:
        return None
    eff_um = effective_scale_bar_um_per_px(py_um, px_um, style)
    if eff_um is None or eff_um <= 0:
        if strict_missing:
            axis_txt = 'Y' if style.orientation == 'vertical' else 'X'
            who = f" for '{panel_name}'" if panel_name else ''
            raise CalibrationMissingError(
                f'Scale bar is enabled{who}, but {axis_txt} physical pixel size is missing. '
                'Enter pixel calibration, switch scale bar units to px, or turn off Show Scale Bars.'
            )
        return None
    return choose_scale_bar_length(
        float(panel_w_px),
        float(panel_h_px),
        float(eff_um),
        style,
        hide_label_override=hide_label_override,
        strict_fixed=strict_fixed,
    )


# ---------------------------------------------------------------------------
# Bounded Per-Dialog Channel Render Cache (P2)
# ---------------------------------------------------------------------------

def build_effective_channel_spec(
    layer,
    *,
    channel_index: int = 0,
    colormap_override=None,
    contrast_limits_override: tuple[float, float] | None = None,
    gamma_override: float | None = None,
    opacity_override: float | None = None,
    force_grayscale: bool = False,
):
    """Build a ChannelLUTSpec incorporating export-local pseudocolor and brightness overrides."""
    spec = snapshot_channel_lut_spec(layer, channel_index=channel_index)
    lo, hi = spec.contrast_limits
    if contrast_limits_override is not None:
        c_lo, c_hi = float(contrast_limits_override[0]), float(contrast_limits_override[1])
        if np.isfinite(c_lo) and np.isfinite(c_hi) and c_hi > c_lo:
            lo, hi = c_lo, c_hi
    gamma = float(gamma_override) if gamma_override is not None and gamma_override > 0 else spec.gamma
    opacity = float(np.clip(opacity_override, 0.0, 1.0)) if opacity_override is not None else spec.opacity

    cmap_target = 'gray' if (force_grayscale and not spec.is_rgb) else colormap_override
    if cmap_target is not None and not spec.is_rgb:
        cmap = resolve_export_colormap(cmap_target)
        colors = np.ascontiguousarray(np.asarray(cmap.colors, dtype=np.float32))
        controls = np.ascontiguousarray(np.asarray(cmap.controls, dtype=np.float32))
        interp = str(getattr(cmap, 'interpolation', 'linear'))
        if '.' in interp:
            interp = interp.split('.')[-1].lower()
        h = hashlib.blake2b(digest_size=12)
        h.update(colors.tobytes())
        h.update(controls.tobytes())
        h.update(interp.encode('ascii', errors='ignore'))
        return replace(
            spec,
            contrast_limits=(lo, hi),
            gamma=gamma,
            opacity=opacity,
            colormap_name=str(getattr(cmap, 'name', 'gray')),
            colormap_colors=colors,
            colormap_controls=controls,
            colormap_interpolation=interp,
            colormap_digest=h.hexdigest(),
        )
    return replace(spec, contrast_limits=(lo, hi), gamma=gamma, opacity=opacity)


class ChannelRenderCache:
    """Memory-bounded LRU cache for mapped float32 channel contributions during export/preview (P2)."""

    def __init__(self, max_bytes: int = 96 * 1024 * 1024):
        self.max_bytes = max(256 * 1024, int(max_bytes))
        self._entries: OrderedDict[tuple, np.ndarray] = OrderedDict()
        self._bytes = 0
        self.hits = 0
        self.misses = 0
        self.map_calls = 0

    @property
    def bytes_used(self) -> int:
        return self._bytes

    def clear(self, *, reset_stats: bool = False):
        self._entries.clear()
        self._bytes = 0
        if reset_stats:
            self.hits = 0
            self.misses = 0
            self.map_calls = 0

    def get_channel_float(
        self,
        layer,
        *,
        channel_index: int = 0,
        t_index: int | None = None,
        z_index: int | None = None,
        axis_indices: dict[str, int] | None = None,
        step_override: tuple | None = None,
        dims=None,
        colormap_override=None,
        contrast_limits_override: tuple[float, float] | None = None,
        gamma_override: float | None = None,
        opacity_override: float | None = None,
        force_grayscale: bool = False,
    ) -> np.ndarray:
        raw_data = layer.data[0] if getattr(layer, 'multiscale', False) else layer.data
        lead_indices, _ = resolve_layer_lead_indices(
            layer,
            t_index=t_index,
            z_index=z_index,
            axis_indices=axis_indices,
            step_override=step_override,
            dims=dims,
        )
        spec = build_effective_channel_spec(
            layer,
            channel_index=channel_index,
            colormap_override=colormap_override,
            contrast_limits_override=contrast_limits_override,
            gamma_override=gamma_override,
            opacity_override=opacity_override,
            force_grayscale=force_grayscale,
        )
        dtype_str = np.dtype(raw_data.dtype).str
        key = (id(layer), id(raw_data), lead_indices, spec.cache_key(dtype_str), bool(force_grayscale))
        cached = self._entries.get(key)
        if cached is not None:
            self.hits += 1
            self._entries.move_to_end(key)
            return cached

        self.misses += 1
        plane = extract_2d_plane(
            layer,
            t_index=t_index,
            z_index=z_index,
            axis_indices=axis_indices,
            step_override=lead_indices,
            dims=dims,
        )
        mapped = map_single_channel_float(plane, spec)
        self.map_calls += 1
        nbytes = int(mapped.nbytes)
        if nbytes <= self.max_bytes:
            while self._entries and self._bytes + nbytes > self.max_bytes:
                _, evicted = self._entries.popitem(last=False)
                self._bytes -= int(evicted.nbytes)
            self._entries[key] = mapped
            self._bytes += nbytes
        return mapped


# ---------------------------------------------------------------------------
# Original (1:1 Pixels) Montage Layout, QPainter Overlay Renderer & Writers (P1-2)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Montage1to1PanelRect:
    spec: FigurePanelSpec
    row: int
    col: int
    x: int
    y: int
    w: int
    h: int


@dataclass(frozen=True)
class Montage1to1Layout:
    final_w: int
    final_h: int
    rows: int
    cols: int
    cell_w: int
    cell_h: int
    gap_px: int
    outer_margin_px: int
    header_px: int
    panels: tuple[Montage1to1PanelRect, ...]


def compute_montage_1to1_layout(
    panel_specs: list[FigurePanelSpec],
    cell_w: int,
    cell_h: int,
    *,
    rows: int = 1,
    cols: int = 3,
    gap_px: int = 6,
    outer_margin_px: int = 0,
    header_px: int = 0,
) -> Montage1to1Layout:
    """Compute exact 1:1 integer pixel rectangles for a static multi-panel montage."""
    n_panels = max(1, len(panel_specs))
    r_cnt = max(1, int(rows))
    c_cnt = max(1, int(cols))
    if r_cnt * c_cnt < n_panels:
        r_cnt = math.ceil(n_panels / c_cnt)
    cw = max(1, int(cell_w))
    ch = max(1, int(cell_h))
    gap = max(0, int(gap_px))
    margin = max(0, int(outer_margin_px))
    hdr = max(0, int(header_px))

    final_w = 2 * margin + c_cnt * cw + max(0, c_cnt - 1) * gap
    final_h = 2 * margin + r_cnt * (ch + hdr) + max(0, r_cnt - 1) * gap

    rects: list[Montage1to1PanelRect] = []
    for idx, spec in enumerate(panel_specs):
        r = idx // c_cnt
        c = idx % c_cnt
        x = margin + c * (cw + gap)
        y = margin + r * (ch + hdr + gap) + hdr
        rects.append(Montage1to1PanelRect(spec=spec, row=r, col=c, x=x, y=y, w=cw, h=ch))
    return Montage1to1Layout(
        final_w=final_w,
        final_h=final_h,
        rows=r_cnt,
        cols=c_cnt,
        cell_w=cw,
        cell_h=ch,
        gap_px=gap,
        outer_margin_px=margin,
        header_px=hdr,
        panels=tuple(rects),
    )


def _sample_rgb_luminance(rgb: np.ndarray | None, position_key: str) -> float:
    if rgb is None or rgb.size == 0 or rgb.ndim < 2:
        return 0.0
    h, w = rgb.shape[:2]
    y0, y1 = (0, max(1, h // 4)) if 'top' in position_key else (
        (max(0, h - max(1, h // 4)), h) if 'bottom' in position_key else (h // 3, max(h // 3 + 1, 2 * h // 3))
    )
    x0, x1 = (0, max(1, w // 3)) if 'left' in position_key else (
        (max(0, w - max(1, w // 3)), w) if 'right' in position_key else (w // 3, max(w // 3 + 1, 2 * w // 3))
    )
    patch = np.asarray(rgb[y0:y1, x0:x1], dtype=float)
    if patch.size == 0:
        return 0.0
    if patch.max() > 1.5:
        patch = patch / 255.0
    if patch.ndim == 3 and patch.shape[2] >= 3:
        lum = 0.2126 * patch[..., 0] + 0.7152 * patch[..., 1] + 0.0722 * patch[..., 2]
        return float(np.mean(lum))
    return float(np.mean(patch))


def _paint_text_qpainter(
    painter: QPainter,
    text: str,
    x: float,
    y_baseline: float,
    *,
    font: QFont,
    color_hex: str,
    opacity: float = 1.0,
    outline: bool = True,
    bg_enabled: bool = False,
    bg_color: str = '#000000',
    bg_opacity: float = 0.55,
):
    if not text:
        return
    painter.save()
    painter.setFont(font)
    fm = QFontMetricsF(font)
    tw = fm.horizontalAdvance(text)
    ascent = fm.ascent()
    descent = fm.descent()
    if bg_enabled:
        pad_x, pad_y = 6.0, 3.0
        bg_c = QColor(bg_color)
        bg_c.setAlphaF(max(0.0, min(1.0, float(bg_opacity))))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(bg_c)
        painter.drawRoundedRect(
            QRectF(x - pad_x, y_baseline - ascent - pad_y, tw + 2.0 * pad_x, ascent + descent + 2.0 * pad_y),
            4.0, 4.0,
        )
    path = QPainterPath()
    path.addText(QPointF(x, y_baseline), font, text)
    if outline and not bg_enabled:
        oc = QColor('#000000')
        oc.setAlphaF(max(0.0, min(1.0, 0.82 * float(opacity))))
        pen = QPen(oc, max(1.5, font.pixelSize() * 0.14))
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)
    tc = QColor(color_hex)
    tc.setAlphaF(max(0.0, min(1.0, float(opacity))))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(tc)
    painter.drawPath(path)
    painter.restore()


def _qfont_px(family: str, px_size: float, weight_name: str = 'Bold') -> QFont:
    f = QFont(family or system_ui_font_family())
    f.setPixelSize(max(8, int(round(px_size))))
    wmap = {
        'Light': QFont.Weight.Light,
        'Regular': QFont.Weight.Normal,
        'Medium': QFont.Weight.Medium,
        'Bold': QFont.Weight.Bold,
    }
    f.setWeight(wmap.get(str(weight_name), QFont.Weight.Bold))
    return f


def _step_for_layer(layer, layer_steps: dict | None) -> tuple | None:
    if not layer_steps:
        return None
    if layer in layer_steps:
        return layer_steps[layer]
    return layer_steps.get(id(layer))


def render_publication_montage_rgb(
    layers: list,
    *,
    panel_specs: list[FigurePanelSpec],
    merge_layers: list | None = None,
    rows: int = 1,
    cols: int | None = None,
    gap_px: int = 6,
    outer_margin_px: int = 0,
    bg_color: str = '#000000',
    divider_color: str = '#aaaaaa',
    border_width: float = 0.0,
    border_color: str = '#ffffff',
    t_index: int | None = None,
    z_index: int | None = None,
    axis_indices: dict[str, int] | None = None,
    layer_steps: dict | None = None,
    dims=None,
    show_labels: bool = True,
    label_font_size: float = 14.0,
    label_placement: str = 'inside',
    label_position: str = 'top_left',
    panel_letters: str = 'none',
    show_scale_bar: bool = True,
    scale_bar_length: float = 0.0,
    scale_bar_unit: str = 'µm',
    scale_bar_orientation: str = 'horizontal',
    scale_bar_position: str = 'bottom_right',
    scale_bar_scope: str | None = None,
    manual_calibration_um: tuple[float | None, float | None] | None = None,
    rois: list | None = None,
    show_rois: bool = False,
    insets: list | None = None,
    show_insets: bool = False,
    overlay_config: OverlayConfig | None = None,
    match_viewer: bool = True,
    frame_time_s: float | None = None,
    total_frames: int | None = None,
    grayscale_channels: bool = False,
    channel_overrides: dict[object, dict] | None = None,
    render_cache: ChannelRenderCache | None = None,
    strict_scale_bar: bool = True,
) -> tuple[np.ndarray, Montage1to1Layout, dict]:
    """Render a pixel-exact 1:1 RGB montage with QPainter overlays (identical output for PNG & TIFF)."""
    panels = list(panel_specs)
    if show_insets and insets:
        for ins in insets:
            panels.append(FigurePanelSpec(
                kind='inset',
                panel_id=f'inset:{ins.name}',
                source_name=ins.name,
                label=ins.name,
                color_hex=ins.border_color,
                inset=ins,
            ))
    if not panels:
        raise ValueError('At least one panel must be selected for export.')

    has_merge = any(p.kind == 'merge' for p in panels)
    has_inset = any(p.kind == 'inset' for p in panels)
    eff_merge_layers = list(merge_layers) if merge_layers is not None else [l for l in layers if l.visible]
    if has_merge:
        if not eff_merge_layers:
            raise ValueError('Merge panel is enabled, but no channels are included in Merge.')
        conflicts = validate_merge_compatibility(eff_merge_layers, manual_calibration_um=manual_calibration_um)
        if conflicts:
            raise MergeCompatibilityError(conflicts)

    # Determine cell dimensions directly from array shape (P2: zero redundant LUT mapping!)
    shape_sources = [p.layer for p in panels if p.kind == 'channel' and p.layer is not None] or eff_merge_layers or list(layers)
    cell_h, cell_w = layer_spatial_shape(shape_sources[0]) if shape_sources else (16, 16)
    for src_layer in shape_sources[1:]:
        sh, sw = layer_spatial_shape(src_layer)
        cell_h = max(cell_h, sh)
        cell_w = max(cell_w, sw)

    use_overlay = overlay_config is not None and bool(match_viewer)
    cfg = overlay_config.clone() if use_overlay else None
    eff_placement = cfg.channel_labels.placement if (cfg is not None and label_placement not in ('inside', 'outside')) else (label_placement or 'inside')
    eff_position = label_position or (cfg.channel_labels.position if cfg is not None else 'top_left')
    has_letters = panel_letters in ('upper', 'lower')
    needs_header = has_letters or (show_labels and eff_placement == 'outside')
    # Scale typography gracefully relative to native pixel width (1x at ~600px, proportionally larger at 2048px)
    ui_scale = max(1.0, float(cell_w) / 640.0)
    lbl_px = max(10.0, float(label_font_size) * ui_scale)
    header_px = int(round(lbl_px * 1.55 + 10.0)) if needs_header else 0

    layout = compute_montage_1to1_layout(
        panels,
        cell_w,
        cell_h,
        rows=rows,
        cols=(cols if cols is not None else len(panels)),
        gap_px=gap_px,
        outer_margin_px=outer_margin_px,
        header_px=header_px,
    )

    # Prepare per-layer export overrides (shared across single panels and Merge!)
    ov_by_layer: dict[int, dict] = {}
    if channel_overrides:
        for k, val in channel_overrides.items():
            ov_by_layer[k if isinstance(k, int) else id(k)] = dict(val)
    for p in panels:
        if p.kind == 'channel' and p.layer is not None:
            rec = ov_by_layer.setdefault(id(p.layer), {})
            if p.colormap is not None:
                rec.setdefault('colormap', p.colormap)
            if p.contrast_limits is not None:
                rec.setdefault('contrast_limits', p.contrast_limits)
            if p.gamma is not None:
                rec.setdefault('gamma', p.gamma)
            if p.opacity is not None:
                rec.setdefault('opacity', p.opacity)

    cache = render_cache if render_cache is not None else ChannelRenderCache()
    layer_idx_map = {id(l): idx for idx, l in enumerate(layers)}

    def _get_float(layer, *, force_gray: bool = False) -> np.ndarray:
        rec = ov_by_layer.get(id(layer), {})
        return cache.get_channel_float(
            layer,
            channel_index=layer_idx_map.get(id(layer), 0),
            t_index=t_index,
            z_index=z_index,
            axis_indices=axis_indices,
            step_override=_step_for_layer(layer, layer_steps),
            dims=dims,
            colormap_override=rec.get('colormap'),
            contrast_limits_override=rec.get('contrast_limits'),
            gamma_override=rec.get('gamma'),
            opacity_override=rec.get('opacity'),
            force_grayscale=force_gray,
        )

    # Resolve scale bar style once
    if cfg is not None:
        sb_style = cfg.clone().scale_bar
    else:
        sb_style = ScaleBarStyle(
            style='minimal',
            font_size=max(12.0, float(label_font_size) * 1.15),
            bar_thickness=4.0,
            color_mode='white' if str(bg_color).lower() in ('#000000', 'black') else 'black',
            size_mode='relative',
        )
    sb_style.visible = bool(show_scale_bar)
    sb_style.orientation = 'vertical' if str(scale_bar_orientation).lower() == 'vertical' else 'horizontal'
    if scale_bar_position:
        sb_style.position = str(scale_bar_position)
    if scale_bar_scope:
        sb_style.visibility_scope = str(scale_bar_scope)
    if scale_bar_length > 0:
        sb_style.length_mode = 'fixed'
        sb_style.fixed_length = float(scale_bar_length)
        sb_style.fixed_unit = normalize_unit_symbol(scale_bar_unit)
    elif normalize_unit_symbol(scale_bar_unit) == 'px':
        sb_style.unit_mode = 'px'

    # Fill base canvas with background color, then paint inner gap strips in divider_color
    bg_q = QColor(bg_color)
    canvas_rgb = np.empty((layout.final_h, layout.final_w, 3), dtype=np.uint8)
    canvas_rgb[..., 0] = bg_q.red()
    canvas_rgb[..., 1] = bg_q.green()
    canvas_rgb[..., 2] = bg_q.blue()

    if layout.gap_px > 0 and (layout.cols > 1 or layout.rows > 1):
        div_q = QColor(divider_color)
        div_rgb = (div_q.red(), div_q.green(), div_q.blue())
        # Vertical dividers between columns
        for c in range(layout.cols - 1):
            x0 = layout.outer_margin_px + (c + 1) * layout.cell_w + c * layout.gap_px
            x1 = min(layout.final_w, x0 + layout.gap_px)
            y0 = layout.outer_margin_px
            y1 = layout.final_h - layout.outer_margin_px
            canvas_rgb[y0:y1, x0:x1, :] = div_rgb
        # Horizontal dividers between rows
        for r in range(layout.rows - 1):
            y0 = layout.outer_margin_px + (r + 1) * (layout.cell_h + layout.header_px) + r * layout.gap_px
            y1 = min(layout.final_h, y0 + layout.gap_px)
            x0 = layout.outer_margin_px
            x1 = layout.final_w - layout.outer_margin_px
            canvas_rgb[y0:y1, x0:x1, :] = div_rgb

    # Render each panel's RGB pixels directly (reusing cached float contributions!)
    merge_rgb_cached: np.ndarray | None = None
    panel_rgbs: list[np.ndarray] = []
    panel_cals: list[tuple[float | None, float | None]] = []

    def _get_merge_rgb() -> np.ndarray:
        nonlocal merge_rgb_cached
        if merge_rgb_cached is None:
            contribs = [_get_float(l, force_gray=False) for l in eff_merge_layers]
            merge_rgb_cached = composite_channel_contributions(contribs)
        return merge_rgb_cached

    for rect in layout.panels:
        spec = rect.spec
        if spec.kind == 'merge':
            rgb = _get_merge_rgb()
            cal = layer_spatial_calibration(eff_merge_layers[0], manual_calibration_um=manual_calibration_um)
        elif spec.kind == 'inset' and spec.inset is not None:
            ins = spec.inset
            full = _get_merge_rgb() if eff_merge_layers else composite_channel_contributions([_get_float(layers[0])])
            fh, fw = full.shape[:2]
            cy, cx = ins.center_yx
            rad = ins.radius_px
            y0, y1 = max(0, int(round(cy - rad))), min(fh, int(round(cy + rad + 1)))
            x0, x1 = max(0, int(round(cx - rad))), min(fw, int(round(cx + rad + 1)))
            crop = full[y0:y1, x0:x1]
            # Resize inset crop cleanly with nearest-neighbor to fill cell_w x cell_h
            pil_c = PILImage.fromarray(crop).resize((rect.w, rect.h), resample=PILImage.Resampling.NEAREST)
            rgb = np.asarray(pil_c, dtype=np.uint8)
            base_cal = layer_spatial_calibration(
                eff_merge_layers[0] if eff_merge_layers else layers[0],
                manual_calibration_um=manual_calibration_um,
            )
            scale_y = crop.shape[0] / max(1.0, float(rect.h))
            scale_x = crop.shape[1] / max(1.0, float(rect.w))
            cal = (
                base_cal[0] * scale_y if base_cal[0] else None,
                base_cal[1] * scale_x if base_cal[1] else None,
            )
        else:
            layer = spec.layer
            contrib = _get_float(layer, force_gray=bool(grayscale_channels))
            rgb = composite_channel_contributions([contrib])
            cal = layer_spatial_calibration(layer, manual_calibration_um=manual_calibration_um)

        # Center smaller panels inside cell if heterogeneous single panels are exported without Merge
        ph, pw = rgb.shape[:2]
        copy_h = min(ph, rect.h)
        copy_w = min(pw, rect.w)
        ox = rect.x + (rect.w - copy_w) // 2
        oy = rect.y + (rect.h - copy_h) // 2
        canvas_rgb[oy:oy + copy_h, ox:ox + copy_w, :] = rgb[:copy_h, :copy_w, :3]
        panel_rgbs.append(rgb)
        panel_cals.append(cal)

    # Validate scale bars across all panels BEFORE painting (raises immediately on invalid fixed bar or missing cal)
    panel_sb_comps: list[ScaleBarComputation | None] = []
    for idx, (rect, cal) in enumerate(zip(layout.panels, panel_cals)):
        spec = rect.spec
        is_merge = spec.kind == 'merge'
        is_inset = spec.kind == 'inset'
        want_sb = bool(show_scale_bar) and (
            is_inset
            or tile_shows_scale_bar(
                spec.panel_id,
                is_merge_tile=is_merge,
                is_selected_tile=(idx == 0),
                has_multiple_tiles=(len(layout.panels) > 1),
                style=sb_style,
            )
        )
        if want_sb:
            metrics_check = resolve_scale_bar_metrics(float(rect.w), float(rect.h), sb_style, dpi=96.0)
            comp = validate_panel_scale_bar(
                rect.w, rect.h, cal[0], cal[1], sb_style,
                panel_name=spec.label or spec.source_name,
                strict_missing=strict_scale_bar,
                strict_fixed=strict_scale_bar,
                hide_label_override=metrics_check.hide_label_auto,
            )
            panel_sb_comps.append(comp)
        else:
            panel_sb_comps.append(None)

    # Paint vector overlays onto exact 1:1 RGBA QImage then alpha-composite onto canvas_rgb
    panel_provenance = []
    for rect, cal in zip(layout.panels, panel_cals):
        spec = rect.spec
        rec_ov = ov_by_layer.get(id(spec.layer), {}) if spec.layer is not None else {}
        clims = rec_ov.get('contrast_limits') or (
            tuple(float(v) for v in getattr(spec.layer, 'contrast_limits', ()))
            if spec.layer is not None else None
        )
        panel_provenance.append({
            'kind': spec.kind,
            'panel_id': spec.panel_id,
            'source_name': spec.source_name,
            'label': spec.label,
            'colormap': serialize_colormap(rec_ov.get('colormap') or spec.colormap) if spec.kind == 'channel' else None,
            'contrast_limits': list(clims) if clims else None,
            'gamma': float(rec_ov.get('gamma', getattr(spec.layer, 'gamma', 1.0))) if spec.layer is not None else None,
            'opacity': float(rec_ov.get('opacity', getattr(spec.layer, 'opacity', 1.0))) if spec.layer is not None else None,
            'calibration_um': {'y': cal[0], 'x': cal[1]},
            'rect_px': {'x': rect.x, 'y': rect.y, 'w': rect.w, 'h': rect.h},
        })
    meta_info: dict = {
        'canvas_px': {'width': layout.final_w, 'height': layout.final_h},
        'axis_indices': dict(axis_indices or {}),
        't_index': t_index,
        'z_index': z_index,
        'panels': panel_provenance,
        'scale_bars': [],
        'labels': [],
        'panel_rects': list(layout.panels),
    }
    needs_paint = (
        show_labels
        or has_letters
        or any(c is not None for c in panel_sb_comps)
        or (show_rois and bool(rois))
        or (show_insets and bool(insets))
        or border_width > 0
        or (cfg is not None and (cfg.timestamp.visible or cfg.frame_counter.visible or cfg.watermark.visible))
    )
    if needs_paint:
        _ensure_qapp()
        qimg = QImage(
            canvas_rgb.data, layout.final_w, layout.final_h,
            layout.final_w * 3, QImage.Format.Format_RGB888,
        ).copy()
        painter = QPainter(qimg)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        text_on_bg = '#ffffff' if str(bg_color).lower() in ('#000000', 'black') else '#111111'
        ff = cfg.channel_labels.font_family if cfg is not None else system_ui_font_family()
        fw = cfg.channel_labels.font_weight if cfg is not None else 'Bold'

        for idx, (rect, rgb, comp) in enumerate(zip(layout.panels, panel_rgbs, panel_sb_comps)):
            spec = rect.spec
            tile_rect = (float(rect.x), float(rect.y), float(rect.x + rect.w), float(rect.y + rect.h))

            # Optional per-panel border
            if border_width > 0:
                bc = QColor(border_color)
                if cfg is not None:
                    bc.setAlphaF(max(0.0, min(1.0, float(cfg.panel_borders.opacity))))
                pen = QPen(bc, float(border_width))
                painter.setPen(pen)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                half = float(border_width) / 2.0
                painter.drawRect(QRectF(rect.x + half, rect.y + half, rect.w - border_width, rect.h - border_width))

            # Inset callout rectangles on non-inset panels
            if spec.kind != 'inset' and show_insets and insets:
                painter.save()
                painter.setClipRect(QRectF(rect.x, rect.y, rect.w, rect.h))
                for ins in insets:
                    cy, cx = ins.center_yx
                    r = ins.radius_px
                    pen = QPen(QColor(ins.border_color), max(1.5, ui_scale * 1.2), Qt.PenStyle.DashLine)
                    painter.setPen(pen)
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawRect(QRectF(rect.x + cx - r, rect.y + cy - r, 2 * r, 2 * r))
                painter.restore()

            # Vector ROIs
            if spec.kind != 'inset' and show_rois and rois:
                roi_lw = (cfg.roi_appearance.line_width if cfg is not None else 1.5) * ui_scale
                roi_fill = cfg.roi_appearance.fill_opacity if cfg is not None else 0.0
                painter.save()
                painter.setClipRect(QRectF(rect.x, rect.y, rect.w, rect.h))
                for roi in rois:
                    if not roi.visible:
                        continue
                    rc = QColor(roi.color)
                    pen = QPen(rc, max(1.0, float(roi_lw)))
                    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                    painter.setPen(pen)
                    if roi_fill > 0.005:
                        fc = QColor(rc)
                        fc.setAlphaF(max(0.0, min(1.0, float(roi_fill))))
                        painter.setBrush(fc)
                    else:
                        painter.setBrush(Qt.BrushStyle.NoBrush)
                    for pts in roi.display_contours():
                        if len(pts) >= 3:
                            poly = QPolygonF([QPointF(rect.x + float(p[1]), rect.y + float(p[0])) for p in pts])
                            painter.drawPolygon(poly)
                painter.restore()

            # Panel letter (A, B, C...)
            if has_letters and idx < 26:
                letter = chr((65 if panel_letters == 'upper' else 97) + idx)
                lfont = _qfont_px(ff, lbl_px * 1.12, 'Bold')
                fm = QFontMetricsF(lfont)
                _paint_text_qpainter(
                    painter, letter,
                    float(rect.x) + 4.0,
                    float(rect.y) - max(6.0, fm.descent() + 4.0),
                    font=lfont, color_hex=text_on_bg, outline=False,
                )

            # Channel / top-left label
            if show_labels and spec.label:
                lfont = _qfont_px(ff, lbl_px, fw)
                fm = QFontMetricsF(lfont)
                tw = fm.horizontalAdvance(spec.label)
                th = fm.ascent() + fm.descent()
                lbl_col = spec.custom_label_color or spec.color_hex or text_on_bg
                if eff_placement == 'outside':
                    if 'right' in eff_position:
                        lx = float(rect.x + rect.w) - tw - 6.0
                    elif 'center' in eff_position:
                        lx = float(rect.x) + (rect.w - tw) / 2.0
                    else:
                        lx = float(rect.x) + (lbl_px * 1.6 if has_letters else 4.0)
                    ly = float(rect.y) - max(6.0, fm.descent() + 4.0)
                    _paint_text_qpainter(painter, spec.label, lx, ly, font=lfont, color_hex=lbl_col, outline=False)
                else:
                    mx = max(12.0, (cfg.channel_labels.margin_x if cfg is not None else 12.0) * ui_scale)
                    my = max(10.0, (cfg.channel_labels.margin_y if cfg is not None else 10.0) * ui_scale)
                    bx, by = anchor_box_in_tile(tile_rect, tw, th, eff_position, mx, my)
                    _paint_text_qpainter(
                        painter, spec.label, bx, by + fm.ascent(),
                        font=lfont,
                        color_hex=lbl_col,
                        opacity=(cfg.channel_labels.opacity if cfg is not None else 1.0),
                        outline=(cfg.channel_labels.text_outline if cfg is not None else True),
                        bg_enabled=(cfg.channel_labels.bg_enabled if cfg is not None else False),
                        bg_color=(cfg.channel_labels.bg_color if cfg is not None else '#000000'),
                        bg_opacity=(cfg.channel_labels.bg_opacity if cfg is not None else 0.55),
                    )
                meta_info['labels'].append({'panel_id': spec.panel_id, 'text': spec.label, 'color': lbl_col})

            # Exact 1:1 Scale Bar (anisotropic X/Y verified!)
            if comp is not None:
                # For 1:1 large images (e.g. 2048 px), scale bar styling proportionally to panel size
                sb_draw = replace(sb_style)
                if sb_draw.size_mode == 'adaptive' and rect.w > 1200:
                    sb_draw.size_mode = 'relative'
                    sb_draw.font_size = max(float(sb_draw.font_size), 20.0)
                    sb_draw.bar_thickness = max(float(sb_draw.bar_thickness), 6.0)
                    sb_draw.margin_x = max(float(sb_draw.margin_x), 24.0)
                    sb_draw.margin_y = max(float(sb_draw.margin_y), 20.0)
                metrics = resolve_scale_bar_metrics(float(rect.w), float(rect.h), sb_draw, dpi=96.0)
                local_lum = _sample_rgb_luminance(rgb, sb_draw.position)
                bar_hex, lbl_hex = resolve_scale_bar_colors(
                    sb_draw,
                    channel_color=spec.color_hex if spec.kind != 'merge' else None,
                    local_luminance=local_lum,
                )
                handle = draw_scale_bar_qpainter(
                    painter, tile_rect, comp, metrics, sb_draw, bar_hex, lbl_hex, tile_key=spec.panel_id,
                )
                meta_info['scale_bars'].append({
                    'panel_id': spec.panel_id,
                    'full_label': comp.full_label,
                    'bar_px': comp.bar_px,
                    'length_um': comp.length_um,
                    'orientation': sb_draw.orientation,
                    'rect': (handle.rect.left(), handle.rect.top(), handle.rect.right(), handle.rect.bottom()),
                })

            # Optional Timestamp, Frame Counter, Watermark on primary panel
            if cfg is not None and idx == 0 and spec.kind != 'inset':
                if cfg.timestamp.visible and frame_time_s is not None:
                    ts_str = format_timestamp_text(frame_time_s, 's', cfg.timestamp.format_mode)
                    tfont = _qfont_px(cfg.timestamp.font_family, cfg.timestamp.font_size * ui_scale, cfg.timestamp.font_weight)
                    fm = QFontMetricsF(tfont)
                    bx, by = anchor_box_in_tile(
                        tile_rect, fm.horizontalAdvance(ts_str), fm.ascent() + fm.descent(),
                        cfg.timestamp.position, cfg.timestamp.margin_x * ui_scale, cfg.timestamp.margin_y * ui_scale,
                    )
                    _paint_text_qpainter(
                        painter, ts_str, bx, by + fm.ascent(),
                        font=tfont, color_hex=cfg.timestamp.color, opacity=cfg.timestamp.opacity,
                        bg_enabled=cfg.timestamp.bg_enabled, bg_opacity=cfg.timestamp.bg_opacity,
                    )
                if cfg.frame_counter.visible and t_index is not None and total_frames:
                    fc = cfg.frame_counter
                    fc_str = f'Frame {int(t_index) + 1} / {int(total_frames)}'
                    ffont = _qfont_px(fc.font_family, fc.font_size * ui_scale, fc.font_weight)
                    fm = QFontMetricsF(ffont)
                    bx, by = anchor_box_in_tile(
                        tile_rect, fm.horizontalAdvance(fc_str), fm.ascent() + fm.descent(),
                        fc.position, fc.margin_x * ui_scale, fc.margin_y * ui_scale,
                    )
                    _paint_text_qpainter(
                        painter, fc_str, bx, by + fm.ascent(),
                        font=ffont, color_hex=fc.color, opacity=fc.opacity,
                        bg_enabled=fc.bg_enabled, bg_opacity=fc.bg_opacity,
                    )
                if cfg.watermark.visible and cfg.watermark.text:
                    wm = cfg.watermark
                    wfont = _qfont_px(wm.font_family, wm.font_size * ui_scale, 'Regular')
                    fm = QFontMetricsF(wfont)
                    bx, by = anchor_box_in_tile(
                        tile_rect, fm.horizontalAdvance(wm.text), fm.ascent() + fm.descent(),
                        wm.position, wm.margin_x * ui_scale, wm.margin_y * ui_scale,
                    )
                    _paint_text_qpainter(
                        painter, wm.text, bx, by + fm.ascent(),
                        font=wfont, color_hex=wm.color, opacity=wm.opacity, outline=False,
                    )

        painter.end()
        qimg = qimg.convertToFormat(QImage.Format.Format_RGB888)
        bpl = qimg.bytesPerLine()
        ptr = qimg.constBits()
        arr = np.frombuffer(ptr, dtype=np.uint8, count=layout.final_h * bpl).reshape(layout.final_h, bpl)
        canvas_rgb = np.array(
            arr[:, :layout.final_w * 3].reshape(layout.final_h, layout.final_w, 3),
            dtype=np.uint8,
            copy=True,
        )

    return canvas_rgb, layout, meta_info


def save_montage_rgb_image(rgb: np.ndarray, path: str | Path) -> Path:
    """Save a `(H, W, 3)` uint8 RGB montage canvas identically to PNG or TIFF."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    arr = np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8))
    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = np.ascontiguousarray(arr[..., :3])
    ext = out.suffix.lower()
    if ext in ('.tif', '.tiff'):
        tifffile.imwrite(str(out), arr, photometric='rgb')
    elif ext == '.png':
        PILImage.fromarray(arr, mode='RGB').save(str(out), format='PNG')
    else:
        PILImage.fromarray(arr, mode='RGB').save(str(out))
    return out


def unique_output_paths(
    output_dir: str | Path,
    stem: str,
    formats: list[str],
    *,
    auto_number: bool = True,
) -> list[Path]:
    """Build target paths for all requested formats, auto-numbering cleanly to prevent overwrites."""
    base_dir = Path(output_dir)
    clean_stem = re.sub(r'[<>:"/\\|?*]+', '_', str(stem).strip()) or 'montage'
    exts = [f'.{str(f).lstrip(".").lower()}' for f in formats if str(f).strip()]
    if not exts:
        exts = ['.png']
    cand = [base_dir / f'{clean_stem}{ext}' for ext in exts]
    if not auto_number or not any(p.exists() for p in cand):
        return cand
    for idx in range(1, 10000):
        cand = [base_dir / f'{clean_stem}_{idx:03d}{ext}' for ext in exts]
        if not any(p.exists() for p in cand):
            return cand
    return [base_dir / f'{clean_stem}_{uuid.uuid4().hex[:6]}{ext}' for ext in exts]


def save_montage_outputs(
    rgb: np.ndarray,
    output_dir: str | Path,
    stem: str,
    formats: list[str],
    *,
    auto_number: bool = True,
) -> list[Path]:
    """Write identical RGB montage canvas to one or more raster formats (e.g. PNG + TIFF together)."""
    paths = unique_output_paths(output_dir, stem, formats, auto_number=auto_number)
    for p in paths:
        save_montage_rgb_image(rgb, p)
    return paths


# ---------------------------------------------------------------------------
# Montage Presets & Cross-File Channel Mapping Safety (P1-3)
# ---------------------------------------------------------------------------

DEFAULT_1TO1_PRESET_NAME = '1:1 Montage (PNG + TIFF)'


@dataclass
class MontagePreset:
    """Reusable static figure / 1:1 montage export preset."""

    name: str
    layout_mode: str = 'original_1to1'                  # 'original_1to1' | 'publication'
    rows: int = 1
    cols: int = 0                                       # 0 = auto match visible panel count
    gap_px: int = 6
    outer_margin_px: int = 0
    divider_color: str = '#aaaaaa'
    spacing: float = 0.05
    bg_color: str = '#000000'
    border_width: float = 0.0
    panel_entries: list[dict] = field(default_factory=list)
    intensity_mode: str = 'follow_layer'                # 'follow_layer' | 'fixed'
    grayscale_channels: bool = False
    show_labels: bool = False
    label_placement: str = 'inside'
    label_position: str = 'top_left'
    label_font_size: float = 14.0
    panel_letters: str = 'none'
    show_scale_bar: bool = True
    scale_bar_length: float = 20.0                      # 0 = auto
    scale_bar_unit: str = 'µm'
    scale_bar_orientation: str = 'horizontal'
    scale_bar_position: str = 'bottom_right'
    scale_bar_scope: str = 'merge_only'
    match_viewer: bool = True
    output_formats: list[str] = field(default_factory=lambda: ['png', 'tif'])
    output_dir: str = ''
    dpi: int = 300

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> 'MontagePreset':
        known = {k: v for k, v in dict(payload).items() if k in cls.__dataclass_fields__}
        return cls(**known)


BUILTIN_MONTAGE_PRESETS: dict[str, MontagePreset] = {
    DEFAULT_1TO1_PRESET_NAME: MontagePreset(
        name=DEFAULT_1TO1_PRESET_NAME,
        layout_mode='original_1to1',
        rows=1,
        cols=0,
        gap_px=6,
        outer_margin_px=0,
        divider_color='#aaaaaa',
        bg_color='#000000',
        border_width=0.0,
        intensity_mode='follow_layer',
        show_labels=False,
        panel_letters='none',
        show_scale_bar=True,
        scale_bar_length=20.0,
        scale_bar_unit='µm',
        scale_bar_orientation='horizontal',
        scale_bar_position='bottom_right',
        scale_bar_scope='merge_only',
        match_viewer=True,
        output_formats=['png', 'tif'],
    ),
}


def montage_presets_path(store_path: Path | None = None) -> Path:
    return Path(store_path) if store_path is not None else (overlay_config_dir() / 'montage_presets.json')


def load_montage_presets(store_path: Path | None = None) -> dict[str, MontagePreset]:
    p = montage_presets_path(store_path)
    if not p.is_file():
        return {}
    try:
        raw = json.loads(p.read_text(encoding='utf-8'))
        items = raw.get('presets', raw) if isinstance(raw, dict) else {}
        return {str(k): MontagePreset.from_dict(v) for k, v in items.items() if isinstance(v, dict)}
    except Exception:
        return {}


def save_montage_preset(preset: MontagePreset, store_path: Path | None = None) -> None:
    p = montage_presets_path(store_path)
    existing = load_montage_presets(p)
    existing[preset.name] = preset
    _atomic_write_json(p, {'version': 1, 'presets': {k: v.to_dict() for k, v in existing.items()}})


def delete_montage_preset(name: str, store_path: Path | None = None) -> bool:
    p = montage_presets_path(store_path)
    existing = load_montage_presets(p)
    if name not in existing:
        return False
    del existing[name]
    _atomic_write_json(p, {'version': 1, 'presets': {k: v.to_dict() for k, v in existing.items()}})
    return True


def is_generic_channel_name(name: str) -> bool:
    """Return True when a channel source name is generic (e.g. 'Channel 1', 'Ch2', 'C1')."""
    return bool(_GENERIC_CHANNEL_RE.match(str(name or '').strip()))


def preset_needs_channel_confirmation(preset: MontagePreset, layers: list) -> bool:
    """Return True when target layers have generic names (Channel 1/2) and preset carries channel-specific mappings/styling."""
    ch_entries = [e for e in preset.panel_entries if e.get('kind') == 'channel']
    if not ch_entries or not layers:
        return False
    layer_names = [channel_presentation(l)[0] for l in layers]
    has_generic_target = any(is_generic_channel_name(n) for n in layer_names)
    if not has_generic_target:
        return False
    # Prompt if any preset channel assigns a non-generic custom label/source name,
    # OR if multiple generic channels receive distinct preset colormaps/ranges.
    if any(
        (bool(str(e.get('label', '')).strip()) and not is_generic_channel_name(str(e.get('label', ''))))
        or (bool(str(e.get('source_name', '')).strip()) and not is_generic_channel_name(str(e.get('source_name', ''))))
        for e in ch_entries
    ):
        return True
    if len(layers) >= 2 and len(ch_entries) >= 2:
        cmaps = {json.dumps(e.get('colormap'), sort_keys=True) for e in ch_entries if e.get('colormap') is not None}
        if len(cmaps) >= 2:
            return True
    return False


def resolve_preset_channel_mapping(
    preset: MontagePreset,
    layers: list,
    *,
    explicit_mapping: dict[int, int] | None = None,
) -> list[tuple[dict, object]]:
    """Map preset channel entries to `layers` (honoring explicit user mapping, then exact name, then index)."""
    ch_entries = [e for e in preset.panel_entries if e.get('kind') == 'channel']
    if not ch_entries:
        return []
    used_layers: set[int] = set()
    matched: list[tuple[dict, object]] = []
    pres = channel_presentations(layers)
    by_name: dict[str, list[int]] = {}
    for idx, layer in enumerate(layers):
        base = channel_presentation(layer)[0]
        uniq = pres[layer][0]
        by_name.setdefault(base, []).append(idx)
        if uniq != base:
            by_name.setdefault(uniq, []).append(idx)

    for entry_idx, entry in enumerate(ch_entries):
        target_idx: int | None = None
        if explicit_mapping is not None and entry_idx in explicit_mapping:
            cand = int(explicit_mapping[entry_idx])
            if 0 <= cand < len(layers) and cand not in used_layers:
                target_idx = cand
        if target_idx is None:
            src = str(entry.get('source_name', ''))
            if src and not is_generic_channel_name(src):
                for cand in by_name.get(src, ()):
                    if cand not in used_layers:
                        target_idx = cand
                        break
        if target_idx is None:
            saved_idx = entry.get('channel_index')
            if isinstance(saved_idx, int) and 0 <= saved_idx < len(layers) and saved_idx not in used_layers:
                target_idx = saved_idx
        if target_idx is None:
            for cand in range(len(layers)):
                if cand not in used_layers:
                    target_idx = cand
                    break
        if target_idx is not None:
            used_layers.add(target_idx)
            matched.append((entry, layers[target_idx]))
    return matched


def build_panels_from_preset(
    preset: MontagePreset,
    layers: list,
    *,
    explicit_mapping: dict[int, int] | None = None,
) -> tuple[list[FigurePanelSpec], list, dict[object, dict]]:
    """Build `(shown_panel_specs, merge_layers, channel_overrides)` for `layers` from a `MontagePreset`."""
    pres = channel_presentations(layers)
    ch_entries = [e for e in preset.panel_entries if e.get('kind') == 'channel']

    # If preset has no saved channel entries (like the built-in generic 1:1 preset), build from current layers
    if not ch_entries:
        panels: list[FigurePanelSpec] = []
        for layer in layers:
            uniq, ccol = pres[layer]
            panels.append(FigurePanelSpec(
                kind='channel',
                panel_id=f'ch:{id(layer)}',
                source_name=uniq,
                label=uniq,
                color_hex=ccol,
                layer=layer,
                colormap=getattr(layer, 'colormap', None),
            ))
        if len(layers) > 1:
            panels.append(FigurePanelSpec(
                kind='merge',
                panel_id='merge',
                source_name='Merge',
                label='Merge',
                color_hex='#ffffff',
            ))
        return panels, list(layers), {}

    mapped_pairs = resolve_preset_channel_mapping(preset, layers, explicit_mapping=explicit_mapping)
    entry_to_layer = {id(entry): layer for entry, layer in mapped_pairs}
    shown_panels: list[FigurePanelSpec] = []
    merge_layers: list = []
    channel_overrides: dict[object, dict] = {}
    use_fixed_lut = str(preset.intensity_mode).lower() == 'fixed'

    for entry in preset.panel_entries:
        kind = entry.get('kind')
        if kind == 'merge':
            if entry.get('show_panel', True) and len(layers) > 1:
                shown_panels.append(FigurePanelSpec(
                    kind='merge',
                    panel_id='merge',
                    source_name='Merge',
                    label=str(entry.get('label', 'Merge')),
                    color_hex=str(entry.get('custom_label_color') or '#ffffff'),
                    custom_label_color=entry.get('custom_label_color'),
                ))
        elif kind == 'channel':
            layer = entry_to_layer.get(id(entry))
            if layer is None:
                continue
            uniq, ccol = pres[layer]
            cmap_raw = entry.get('colormap')
            cmap = resolve_export_colormap(cmap_raw) if cmap_raw is not None else getattr(layer, 'colormap', None)
            ov: dict = {'colormap': cmap}
            clims = None
            gamma = None
            opacity = None
            if use_fixed_lut:
                raw_clims = entry.get('contrast_limits')
                if isinstance(raw_clims, (list, tuple)) and len(raw_clims) == 2:
                    clims = (float(raw_clims[0]), float(raw_clims[1]))
                    ov['contrast_limits'] = clims
                if entry.get('gamma') is not None:
                    gamma = float(entry['gamma'])
                    ov['gamma'] = gamma
                if entry.get('opacity') is not None:
                    opacity = float(entry['opacity'])
                    ov['opacity'] = opacity
            channel_overrides[layer] = ov
            if entry.get('include_in_merge', True):
                merge_layers.append(layer)
            if entry.get('show_panel', True):
                eff_col = entry.get('custom_label_color') or colormap_label_hex(cmap, bg_color=preset.bg_color)
                shown_panels.append(FigurePanelSpec(
                    kind='channel',
                    panel_id=f'ch:{id(layer)}',
                    source_name=uniq,
                    label=str(entry.get('label', uniq)),
                    color_hex=eff_col,
                    layer=layer,
                    colormap=cmap,
                    contrast_limits=clims,
                    gamma=gamma,
                    opacity=opacity,
                    custom_label_color=entry.get('custom_label_color'),
                ))
    return shown_panels, merge_layers, channel_overrides
