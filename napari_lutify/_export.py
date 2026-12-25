"""Publication Figure Export (PNG/TIFF/OME-TIFF/PDF/SVG) and Synced Video Export (MP4/GIF) (Section VIII)."""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import io
import itertools
import math
import os
import queue
import threading
from pathlib import Path

import numpy as np
import tifffile
from matplotlib import patheffects as mpl_pe
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Polygon as MplPolygon, Rectangle as MplRect
from napari.utils.colormaps import AVAILABLE_COLORMAPS, Colormap, ensure_colormap
from qtpy.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from qtpy.QtGui import QColor, QIcon, QImage, QPainter, QPainterPath, QPen, QPixmap
from qtpy.QtWidgets import (
    QAbstractItemView, QCheckBox, QColorDialog, QComboBox, QDialog, QDialogButtonBox,
    QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QGridLayout, QGroupBox, QHBoxLayout,
    QHeaderView, QInputDialog, QLabel, QLineEdit, QMessageBox, QProgressDialog, QPushButton,
    QScrollArea, QSpinBox, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from ._display_tools import (
    _axis_index, _format_um, _layer_pixel_size_um, _nice_scale_bar_um,
    composite_channel_contributions, extract_2d_plane, map_single_channel_float,
    render_channels_rgb, snapshot_channel_lut_spec,
)
from ._reader import lutify_metadata
from ._figure_export import (
    BUILTIN_MONTAGE_PRESETS,
    DEFAULT_1TO1_PRESET_NAME,
    CalibrationMissingError,
    ChannelRenderCache,
    FigurePanelSpec,
    MergeCompatibilityError,
    Montage1to1Layout,
    Montage1to1PanelRect,
    MontagePreset,
    build_effective_channel_spec,
    build_panels_from_preset,
    colormap_label_hex,
    compute_montage_1to1_layout,
    delete_montage_preset,
    effective_scale_bar_um_per_px,
    is_generic_channel_name,
    layer_spatial_calibration,
    layer_spatial_shape,
    load_montage_presets,
    ordered_export_colormaps,
    preset_needs_channel_confirmation,
    render_publication_montage_rgb,
    resolve_export_colormap,
    resolve_preset_channel_mapping,
    save_montage_outputs,
    save_montage_preset,
    save_montage_rgb_image,
    serialize_colormap,
    unique_output_paths,
    validate_merge_compatibility,
    validate_panel_scale_bar,
)
from ._lut_controls import channel_presentation, channel_presentations, compute_saturation_stats
from ._overlay_style import (
    ChannelLabelStyle,
    FrameCounterStyle,
    OverlayConfig,
    ScaleBarRangeError,
    ScaleBarStyle,
    TimestampStyle,
    WatermarkStyle,
    choose_scale_bar_length,
    format_length_value_and_unit,
    format_timestamp_text,
    normalize_unit_symbol,
    resolve_scale_bar_colors,
    resolve_scale_bar_metrics,
    tile_shows_scale_bar,
    valid_scale_bar_range,
)
from ._plane_cache import resolve_layer_lead_indices
from ._reader import get_frame_timestamps


# ---------------------------------------------------------------------------
# OME-TIFF Multi-Dimensional Raw Export
# ---------------------------------------------------------------------------

def _normalize_ome_axes(layer, ndim: int) -> str:
    """Return an uppercase OME-compatible axis string of exact length ``ndim``."""
    raw = [str(a).strip().upper()[:1] for a in getattr(layer, 'axis_labels', ())]
    if len(raw) != ndim:
        defaults = ['T', 'Z', 'Y', 'X']
        if ndim <= len(defaults):
            raw = defaults[len(defaults) - ndim:]
        else:
            raw = ['Q'] * (ndim - len(defaults)) + defaults
    # Normalize common non-OME letters while keeping YX spatial tail intact
    mapped = []
    for idx, ch in enumerate(raw):
        if idx == ndim - 2:
            mapped.append('Y')
        elif idx == ndim - 1:
            mapped.append('X')
        elif ch in ('T', 'Z', 'C', 'Q', 'S'):
            mapped.append(ch)
        else:
            mapped.append('Q')
    return ''.join(mapped)


def export_ome_tiff(
    path: str | Path,
    layers: list,
    *,
    bigtiff: bool | None = None,
    progress_cb=None,
) -> bool:
    """Stream image channels plane-by-plane to a calibrated OME-TIFF without stacking in RAM."""
    if not layers:
        raise ValueError('No image layers to export.')
    path = Path(path)
    raw_arrays = [l.data[0] if l.multiscale else l.data for l in layers]
    ref = layers[0]
    ref_shape = tuple(int(s) for s in raw_arrays[0].shape)
    if len(ref_shape) < 2:
        raise ValueError('OME-TIFF export requires at least 2D image data.')
    if any(tuple(int(s) for s in a.shape) != ref_shape for a in raw_arrays[1:]):
        raise ValueError('All exported channels must share the same shape for OME-TIFF.')
    out_dtype = np.result_type(*(a.dtype for a in raw_arrays))

    base_axes = _normalize_ome_axes(ref, len(ref_shape))
    multi_channel = len(layers) > 1
    if multi_channel:
        c_pos = max(0, len(ref_shape) - 2)
        full_shape = ref_shape[:c_pos] + (len(layers),) + ref_shape[c_pos:]
        axes = base_axes[:c_pos] + 'C' + base_axes[c_pos:]
    else:
        c_pos = None
        full_shape = ref_shape
        axes = base_axes

    if len(axes) != len(full_shape):
        raise ValueError(f'Axis mismatch: axes={axes!r} vs shape={full_shape!r}')

    py_um, px_um = _layer_pixel_size_um(ref)
    meta = {'axes': axes, 'Channel': {'Name': [channel_presentation(l)[0] for l in layers]}}
    if px_um and py_um:
        meta['PhysicalSizeX'] = px_um
        meta['PhysicalSizeXUnit'] = 'µm'
        meta['PhysicalSizeY'] = py_um
        meta['PhysicalSizeYUnit'] = 'µm'
    z_ax = _axis_index(ref, ('z', 'depth'))
    if z_ax is not None and z_ax < len(ref.scale):
        try:
            meta['PhysicalSizeZ'] = float((ref.scale[z_ax] * ref.units[z_ax]).to('micrometer').magnitude)
            meta['PhysicalSizeZUnit'] = 'µm'
        except Exception:
            pass
    t_ax = _axis_index(ref, ('t', 'time'))
    if t_ax is not None and t_ax < len(ref.scale):
        try:
            meta['TimeIncrement'] = float((ref.scale[t_ax] * ref.units[t_ax]).to('second').magnitude)
            meta['TimeIncrementUnit'] = 's'
        except Exception:
            pass

    prefix_shape = full_shape[:-2]
    # Preserve exact per-plane DeltaT timestamps for non-uniform time series (Item 09)
    raw_ts = lutify_metadata(getattr(ref, 'metadata', {}) or {}, 'timestamps_s')
    if t_ax is not None and raw_ts is not None and 'T' in axes:
        t_pos_full = axes.index('T')
        n_t_full = full_shape[t_pos_full]
        if len(raw_ts) >= n_t_full and all(np.isfinite(float(v)) for v in raw_ts[:n_t_full]):
            ts_vals = [float(v) for v in raw_ts[:n_t_full]]
            plane_dt = [
                ts_vals[coords[t_pos_full]]
                for coords in itertools.product(*(range(s) for s in prefix_shape))
            ]
            meta['Plane'] = {'DeltaT': plane_dt, 'DeltaTUnit': ['s'] * len(plane_dt)}

    total_bytes = int(np.prod(full_shape, dtype=np.int64)) * np.dtype(out_dtype).itemsize
    use_bigtiff = bool(bigtiff) if bigtiff is not None else (total_bytes >= 3_500_000_000)

    total_planes = int(np.prod(prefix_shape, dtype=np.int64)) if prefix_shape else 1

    class _ExportCancelled(Exception):
        pass

    def _iter_planes():
        if not prefix_shape:
            if progress_cb is not None and not progress_cb(0, 1):
                raise _ExportCancelled()
            yield np.ascontiguousarray(np.asarray(raw_arrays[0]), dtype=out_dtype)
            return
        for plane_idx, coords in enumerate(itertools.product(*(range(s) for s in prefix_shape))):
            if progress_cb is not None and not progress_cb(plane_idx, total_planes):
                raise _ExportCancelled()
            if multi_channel:
                ch_i = coords[c_pos]
                layer_coords = coords[:c_pos] + coords[c_pos + 1:]
                arr = raw_arrays[ch_i]
            else:
                layer_coords = coords
                arr = raw_arrays[0]
            sliced = arr[layer_coords] if layer_coords else arr
            yield np.ascontiguousarray(np.asarray(sliced), dtype=out_dtype)

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f'.{path.name}.tmp')
    try:
        with tifffile.TiffWriter(str(tmp_path), ome=True, bigtiff=use_bigtiff) as writer:
            writer.write(
                _iter_planes(),
                shape=full_shape,
                dtype=out_dtype,
                photometric='minisblack',
                metadata=meta,
            )
        os.replace(tmp_path, path)
        return True
    except _ExportCancelled:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        return False
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


# ---------------------------------------------------------------------------
# Unified Overlay Studio -> Matplotlib Vector/Raster Renderers (Export Parity)
# ---------------------------------------------------------------------------

def _mpl_font_weight(weight: str) -> str:
    return {
        'Light': 'light',
        'Regular': 'normal',
        'Medium': 'medium',
        'Bold': 'bold',
    }.get(str(weight), 'normal')


def _mpl_path_effects(
    *,
    outline: bool = False,
    outline_color: str = '#000000',
    outline_width_pt: float = 1.0,
    outline_opacity: float = 0.85,
    shadow: bool = False,
) -> list:
    effects = []
    if shadow:
        effects.append(
            mpl_pe.withStroke(
                linewidth=max(2.2, outline_width_pt * 3.0 + 1.4),
                foreground='#000000',
                alpha=0.35,
            )
        )
    if outline and outline_width_pt > 0:
        effects.append(
            mpl_pe.withStroke(
                linewidth=max(0.6, outline_width_pt * 2.0),
                foreground=outline_color,
                alpha=max(0.0, min(1.0, float(outline_opacity))),
            )
        )
    if effects:
        effects.append(mpl_pe.Normal())
    return effects


def _sample_panel_luminance(rgb: np.ndarray | None, position_key: str) -> float:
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


def _axes_anchor_xy(position_key: str, margin_x_frac: float, margin_y_frac: float) -> tuple[float, float, str, str]:
    """Return (x_axes, y_axes, ha, va) in Matplotlib axes coordinates (0..1, bottom-left origin)."""
    if 'left' in position_key:
        x, ha = margin_x_frac, 'left'
    elif 'right' in position_key:
        x, ha = 1.0 - margin_x_frac, 'right'
    else:
        x, ha = 0.5, 'center'

    if 'top' in position_key:
        y, va = 1.0 - margin_y_frac, 'top'
    elif 'bottom' in position_key:
        y, va = margin_y_frac, 'bottom'
    else:
        y, va = 0.5, 'center'
    return x, y, ha, va


def draw_scale_bar_matplotlib(
    ax,
    img_w: int,
    img_h: int,
    um_per_px: float | None,
    style: ScaleBarStyle,
    *,
    um_per_px_y: float | None = None,
    panel_logical_w: float = 320.0,
    panel_logical_h: float | None = None,
    channel_color: str | None = None,
    rgb: np.ndarray | None = None,
    dpi: int = 300,
    strict_fixed: bool = True,
) -> str | None:
    """Render a publication-grade vector scale bar in Matplotlib matching live Overlay Studio.

    Uses `um_per_px` along X for horizontal bars and `um_per_px_y` along Y for vertical bars (P0-2).
    """
    if not style.visible or img_w <= 0 or img_h <= 0:
        return None
    eff_um_px = effective_scale_bar_um_per_px(
        um_per_px_y if um_per_px_y is not None else um_per_px,
        um_per_px,
        style,
    )
    if eff_um_px is None or eff_um_px <= 0:
        return None

    pl_w = max(32.0, float(panel_logical_w))
    pl_h = float(panel_logical_h) if panel_logical_h is not None else max(32.0, pl_w * (float(img_h) / max(1.0, float(img_w))))
    data_per_lpx_x = float(img_w) / pl_w
    data_per_lpx_y = float(img_h) / pl_h
    is_vertical = style.orientation == 'vertical'
    data_per_lpx = data_per_lpx_y if is_vertical else data_per_lpx_x
    um_per_lpx = float(eff_um_px) * data_per_lpx

    # Compute pixel-consistent metrics using the shared Overlay Studio math engine (96 logical px/in)
    metrics = resolve_scale_bar_metrics(pl_w, pl_h, style, dpi=96.0)
    comp = choose_scale_bar_length(
        pl_w, pl_h, um_per_lpx, style,
        hide_label_override=metrics.hide_label_auto,
        strict_fixed=strict_fixed,
        image_px_per_tile_px=data_per_lpx,
    )
    if comp is None:
        return None

    bar_data_len = float(comp.bar_px) * data_per_lpx
    axis_data_span = float(img_h) if is_vertical else float(img_w)
    if bar_data_len < 1.0 or bar_data_len > axis_data_span * 0.94:
        if strict_fixed and str(style.length_mode).lower() == 'fixed':
            f_unit = normalize_unit_symbol(style.fixed_unit)
            min_v, max_v = valid_scale_bar_range(axis_data_span, eff_um_px, unit=f_unit)
            raise ScaleBarRangeError(
                f'Fixed scale bar ({comp.full_label}) exceeds panel bounds '
                f'(valid range: {min_v:.4g}–{max_v:.4g} {f_unit}).',
                requested_value=float(style.fixed_length), min_value=min_v, max_value=max_v, unit=f_unit,
            )
        return None

    val_str = comp.display_value
    unit_str = comp.display_unit
    disp_label = comp.display_text
    show_text = bool(disp_label)
    label_pos = metrics.effective_label_position

    local_lum = _sample_panel_luminance(rgb, style.position)
    bar_hex, lbl_hex = resolve_scale_bar_colors(
        style,
        channel_color=channel_color,
        local_luminance=local_lum,
    )

    # Convert logical px (96 px/in) to Matplotlib typographic points (72 pt/in) and data px
    px_to_pt = 0.75
    font_pt = max(5.0, metrics.font_size_px * px_to_pt)
    unit_pt = max(4.5, metrics.unit_font_size_px * px_to_pt)
    thick_pt = max(0.5, metrics.bar_thickness_px * px_to_pt)
    thick_data = max(0.8, metrics.bar_thickness_px * data_per_lpx)
    gap_data = max(1.0, metrics.label_gap_px * data_per_lpx)
    mx_data = max(2.0, metrics.margin_x_px * data_per_lpx)
    my_data = max(2.0, metrics.margin_y_px * data_per_lpx)

    is_vertical = style.orientation == 'vertical'
    show_ticks = bool(style.end_ticks or style.style in ('classic', 'scientific'))
    tick_h_data = max(thick_data * 1.5, metrics.tick_height_px * data_per_lpx) if show_ticks else 0.0
    tick_lw_pt = max(0.5, metrics.tick_thickness_px * px_to_pt)

    # Estimate text bounds in data units so pill backgrounds and margins never clip or overlap
    char_w_data = metrics.font_size_px * 0.58 * data_per_lpx
    text_h_data = metrics.font_size_px * 1.18 * data_per_lpx
    text_w_data = max(char_w_data, len(disp_label) * char_w_data) if show_text else 0.0

    bar_box_w = max(thick_data, tick_h_data) if is_vertical else bar_data_len
    bar_box_h = bar_data_len if is_vertical else max(thick_data, tick_h_data)

    if show_text and style.style == 'scientific' and not is_vertical:
        content_w = max(bar_box_w, text_w_data * 1.45)
        content_h = bar_box_h + gap_data + text_h_data
    elif show_text and label_pos in ('above', 'below'):
        content_w = max(bar_box_w, text_w_data)
        content_h = bar_box_h + gap_data + text_h_data
    elif show_text and label_pos in ('left', 'right'):
        content_w = bar_box_w + gap_data + text_w_data
        content_h = max(bar_box_h, text_h_data)
    else:
        content_w = bar_box_w
        content_h = bar_box_h

    show_bg = bool(style.bg_enabled or style.style == 'contrast')
    pad_x = max(2.0, float(style.bg_padding_x) * data_per_lpx) if show_bg else 0.0
    pad_y = max(2.0, float(style.bg_padding_y) * data_per_lpx) if show_bg else 0.0
    total_w = content_w + 2.0 * pad_x
    total_h = content_h + 2.0 * pad_y

    # Anchor total box in image data coordinates (origin top-left, y down)
    if style.custom_offset_frac is not None:
        fx, fy = style.custom_offset_frac
        box_x = float(fx) * max(0.0, img_w - total_w)
        box_y = float(fy) * max(0.0, img_h - total_h)
    else:
        pos = style.position
        if 'left' in pos:
            box_x = mx_data
        elif 'right' in pos:
            box_x = img_w - mx_data - total_w
        else:
            box_x = (img_w - total_w) / 2.0

        if 'top' in pos:
            box_y = my_data
        elif 'bottom' in pos:
            box_y = img_h - my_data - total_h
        else:
            box_y = (img_h - total_h) / 2.0

    box_x = max(1.0, min(max(1.0, img_w - total_w - 1.0), box_x))
    box_y = max(1.0, min(max(1.0, img_h - total_h - 1.0), box_y))

    cx0 = box_x + pad_x
    cy0 = box_y + pad_y

    # Contrast / custom rounded background pill
    if show_bg:
        bg_alpha = max(0.0, min(1.0, float(style.bg_opacity if style.bg_enabled else max(0.55, style.bg_opacity))))
        r_data = max(1.0, float(style.bg_radius) * data_per_lpx)
        pill = FancyBboxPatch(
            (box_x, box_y),
            total_w,
            total_h,
            boxstyle=f'round,pad=0,rounding_size={r_data:.3f}',
            facecolor=style.bg_color,
            edgecolor='none',
            alpha=bg_alpha,
            zorder=20,
        )
        ax.add_patch(pill)

    # Compute bar & text placement inside (cx0, cy0, content_w, content_h)
    if show_text and style.style == 'scientific' and not is_vertical:
        bar_x = cx0 + (content_w - bar_box_w) / 2.0
        bar_y = cy0 + text_h_data + gap_data
    elif show_text and label_pos == 'above':
        bar_x = cx0 + (content_w - bar_box_w) / 2.0
        bar_y = cy0 + text_h_data + gap_data
    elif show_text and label_pos == 'below':
        bar_x = cx0 + (content_w - bar_box_w) / 2.0
        bar_y = cy0
    elif show_text and label_pos == 'left':
        bar_x = cx0 + content_w - bar_box_w
        bar_y = cy0 + (content_h - bar_box_h) / 2.0
    elif show_text and label_pos == 'right':
        bar_x = cx0
        bar_y = cy0 + (content_h - bar_box_h) / 2.0
    else:
        bar_x = cx0 + (content_w - bar_box_w) / 2.0
        bar_y = cy0 + (content_h - bar_box_h) / 2.0

    bar_alpha = max(0.0, min(1.0, float(style.bar_opacity)))
    lbl_alpha = max(0.0, min(1.0, float(style.label_opacity)))
    outline_on = (
        style.outline_mode == 'on'
        or (style.outline_mode == 'auto' and not show_bg)
    )
    bar_effects = _mpl_path_effects(
        outline=outline_on,
        outline_color=style.outline_color,
        outline_width_pt=style.outline_width * px_to_pt,
        outline_opacity=style.outline_opacity,
        shadow=style.shadow_enabled,
    )
    text_effects = _mpl_path_effects(
        outline=bool(style.text_outline and not show_bg),
        outline_color=style.outline_color,
        outline_width_pt=style.outline_width * px_to_pt,
        outline_opacity=style.outline_opacity,
        shadow=style.shadow_enabled,
    )
    cap = 'round' if style.line_cap == 'round' else 'butt'

    # Draw scale bar line (and optional end ticks / scientific midpoint tick)
    if is_vertical:
        bx = bar_x + bar_box_w / 2.0
        by1, by2 = bar_y, bar_y + bar_data_len
        line = Line2D([bx, bx], [by1, by2], color=bar_hex, linewidth=thick_pt,
                      solid_capstyle=cap, alpha=bar_alpha, zorder=22)
        if bar_effects:
            line.set_path_effects(bar_effects)
        ax.add_line(line)
        if show_ticks:
            ht = tick_h_data / 2.0
            for ty in ([by1, (by1 + by2) / 2.0, by2] if style.style == 'scientific' else [by1, by2]):
                tl = Line2D([bx - ht, bx + ht], [ty, ty], color=bar_hex, linewidth=tick_lw_pt,
                            solid_capstyle='butt', alpha=bar_alpha, zorder=22)
                if bar_effects:
                    tl.set_path_effects(bar_effects)
                ax.add_line(tl)
    else:
        by = bar_y + bar_box_h / 2.0
        bx1, bx2 = bar_x, bar_x + bar_data_len
        line = Line2D([bx1, bx2], [by, by], color=bar_hex, linewidth=thick_pt,
                      solid_capstyle=cap, alpha=bar_alpha, zorder=22)
        if bar_effects:
            line.set_path_effects(bar_effects)
        ax.add_line(line)
        if show_ticks:
            ht = tick_h_data / 2.0
            tick_xs = [bx1, (bx1 + bx2) / 2.0, bx2] if style.style == 'scientific' else [bx1, bx2]
            for tx in tick_xs:
                tl = Line2D([tx, tx], [by - ht, by + ht], color=bar_hex, linewidth=tick_lw_pt,
                            solid_capstyle='butt', alpha=bar_alpha, zorder=22)
                if bar_effects:
                    tl.set_path_effects(bar_effects)
                ax.add_line(tl)

    # Draw text label(s)
    if show_text:
        fw = _mpl_font_weight(style.font_weight)
        ff = style.font_family or 'sans-serif'
        if style.style == 'scientific' and not is_vertical:
            mid_val, _ = format_length_value_and_unit(
                comp.length_um / 2.0,
                unit_mode=style.unit_mode,
                decimal_places=style.decimal_places,
                pixel_length=comp.bar_px / 2.0,
            )
            sub_pt = max(4.5, font_pt * 0.85)
            for tx, tstr, ha_mode in (
                (bar_x, '0', 'left'),
                (bar_x + bar_data_len / 2.0, mid_val, 'center'),
                (bar_x + bar_data_len, disp_label, 'right'),
            ):
                t = ax.text(
                    tx, bar_y - gap_data * 0.7, tstr,
                    color=lbl_hex, alpha=lbl_alpha, fontsize=sub_pt,
                    fontfamily=ff, fontweight=fw, ha=ha_mode, va='bottom', zorder=23,
                )
                if text_effects:
                    t.set_path_effects(text_effects)
        else:
            if label_pos == 'above':
                ha_mode = style.label_alignment if style.label_alignment in ('left', 'center', 'right') else 'center'
                tx = bar_x if ha_mode == 'left' else (bar_x + bar_box_w if ha_mode == 'right' else bar_x + bar_box_w / 2.0)
                va_mode = 'bottom'
                ty = bar_y - gap_data
            elif label_pos == 'below':
                ha_mode = style.label_alignment if style.label_alignment in ('left', 'center', 'right') else 'center'
                tx = bar_x if ha_mode == 'left' else (bar_x + bar_box_w if ha_mode == 'right' else bar_x + bar_box_w / 2.0)
                va_mode = 'top'
                ty = bar_y + bar_box_h + gap_data
            elif label_pos == 'left':
                ha_mode = 'right'
                va_mode = 'center'
                tx = bar_x - gap_data
                ty = bar_y + bar_box_h / 2.0
            else:  # right
                ha_mode = 'left'
                va_mode = 'center'
                tx = bar_x + bar_box_w + gap_data
                ty = bar_y + bar_box_h / 2.0

            # If unit scale differs significantly from 100%, render Value and Unit separately on same baseline
            if val_str and unit_str and abs(float(style.unit_size_pct) - 100.0) >= 2.0:
                val_w = len(val_str) * (metrics.font_size_px * 0.56 * data_per_lpx)
                sp_w = metrics.font_size_px * 0.25 * data_per_lpx
                unit_w = len(unit_str) * (metrics.unit_font_size_px * 0.56 * data_per_lpx)
                tot_tw = val_w + sp_w + unit_w
                if ha_mode == 'center':
                    vx = tx - tot_tw / 2.0
                elif ha_mode == 'right':
                    vx = tx - tot_tw
                else:
                    vx = tx
                tv = ax.text(
                    vx, ty, val_str,
                    color=lbl_hex, alpha=lbl_alpha, fontsize=font_pt,
                    fontfamily=ff, fontweight=fw, ha='left', va=va_mode, zorder=23,
                )
                tu = ax.text(
                    vx + val_w + sp_w, ty, unit_str,
                    color=lbl_hex, alpha=lbl_alpha, fontsize=unit_pt,
                    fontfamily=ff, fontweight=fw, ha='left', va=va_mode, zorder=23,
                )
                if text_effects:
                    tv.set_path_effects(text_effects)
                    tu.set_path_effects(text_effects)
            else:
                t = ax.text(
                    tx, ty, disp_label,
                    color=lbl_hex, alpha=lbl_alpha, fontsize=font_pt,
                    fontfamily=ff, fontweight=fw, ha=ha_mode, va=va_mode, zorder=23,
                )
                if text_effects:
                    t.set_path_effects(text_effects)
    return comp.full_label


def draw_channel_label_matplotlib(
    ax,
    raw_name: str,
    channel_color: str,
    cstyle: ChannelLabelStyle,
    *,
    bg_color: str = '#000000',
    panel_logical_w: float = 320.0,
    override_text: str | None = None,
    override_color: str | None = None,
    has_panel_letter: bool = False,
):
    """Render a channel label inside or above a Matplotlib panel matching Overlay Studio."""
    if not cstyle.visible:
        return
    if override_text is not None:
        display_name = str(override_text)
        if not display_name:
            return
    else:
        base_name = cstyle.merge_text if raw_name == 'Merge' else raw_name
        display_name = cstyle.custom_names.get(raw_name, base_name)
    is_dark_bg = str(bg_color).lower() in ('#000000', 'black')
    if override_color:
        color = str(override_color)
    elif cstyle.use_channel_color:
        if raw_name == 'Merge':
            color = cstyle.merge_color if (cstyle.placement == 'inside' or is_dark_bg) else '#111111'
        else:
            color = channel_color
    else:
        color = cstyle.custom_color

    font_pt = max(6.0, float(cstyle.font_size) * 0.75)
    fw = _mpl_font_weight(cstyle.font_weight)
    ff = cstyle.font_family or 'sans-serif'

    if cstyle.placement == 'outside':
        ha = 'left' if 'left' in cstyle.position else ('right' if 'right' in cstyle.position else 'center')
        x_ax = (0.09 if has_panel_letter else 0.0) if ha == 'left' else (1.0 if ha == 'right' else 0.5)
        ax.text(
            x_ax, 1.02, display_name,
            transform=ax.transAxes,
            color=color,
            fontsize=font_pt,
            fontfamily=ff,
            fontweight=fw,
            ha=ha,
            va='bottom',
            alpha=max(0.0, min(1.0, float(cstyle.opacity))),
            zorder=24,
        )
        return

    mx_f = max(0.01, min(0.2, float(cstyle.margin_x) / max(80.0, panel_logical_w)))
    my_f = max(0.01, min(0.2, float(cstyle.margin_y) / max(80.0, panel_logical_w)))
    x_ax, y_ax, ha, va = _axes_anchor_xy(cstyle.position, mx_f, my_f)
    bbox = (
        {'facecolor': cstyle.bg_color, 'alpha': max(0.0, min(1.0, float(cstyle.bg_opacity))),
         'edgecolor': 'none', 'boxstyle': 'round,pad=0.22'}
        if cstyle.bg_enabled else None
    )
    t = ax.text(
        x_ax, y_ax, display_name,
        transform=ax.transAxes,
        color=color,
        fontsize=font_pt,
        fontfamily=ff,
        fontweight=fw,
        ha=ha,
        va=va,
        alpha=max(0.0, min(1.0, float(cstyle.opacity))),
        bbox=bbox,
        zorder=24,
    )
    if cstyle.text_outline:
        t.set_path_effects(_mpl_path_effects(outline=True, outline_color='#000000', outline_width_pt=0.85, outline_opacity=0.82))


def draw_text_badge_matplotlib(
    ax,
    text: str,
    *,
    position: str,
    font_family: str,
    font_size_px: float,
    font_weight: str,
    color: str,
    opacity: float,
    margin_x: float,
    margin_y: float,
    show_background: bool,
    bg_opacity: float,
    outline: bool,
    panel_logical_w: float = 320.0,
):
    if not text:
        return
    mx_f = max(0.01, min(0.25, float(margin_x) / max(80.0, panel_logical_w)))
    my_f = max(0.01, min(0.25, float(margin_y) / max(80.0, panel_logical_w)))
    x_ax, y_ax, ha, va = _axes_anchor_xy(position, mx_f, my_f)
    bbox = (
        {'facecolor': '#000000', 'alpha': max(0.0, min(1.0, float(bg_opacity))),
         'edgecolor': 'none', 'boxstyle': 'round,pad=0.22'}
        if show_background else None
    )
    t = ax.text(
        x_ax, y_ax, text,
        transform=ax.transAxes,
        color=color,
        fontsize=max(5.5, float(font_size_px) * 0.75),
        fontfamily=font_family or 'sans-serif',
        fontweight=_mpl_font_weight(font_weight),
        ha=ha,
        va=va,
        alpha=max(0.0, min(1.0, float(opacity))),
        bbox=bbox,
        zorder=24,
    )
    if outline:
        t.set_path_effects(_mpl_path_effects(outline=True, outline_color='#000000', outline_width_pt=0.8, outline_opacity=0.8))


# ---------------------------------------------------------------------------
# Publication Figure Composition (Vector Text/Annotations + Full-Res Raster)
# ---------------------------------------------------------------------------

_EXPORT_LABEL_POSITIONS = (
    ('Top-Left (Inside)', ('inside', 'top_left')),
    ('Top-Right (Inside)', ('inside', 'top_right')),
    ('Bottom-Left (Inside)', ('inside', 'bottom_left')),
    ('Bottom-Right (Inside)', ('inside', 'bottom_right')),
    ('Above Panel (Outside)', ('outside', 'top_left')),
)

_SCALE_BAR_POSITIONS = (
    ('Bottom-Right', 'bottom_right'),
    ('Bottom-Left', 'bottom_left'),
    ('Top-Right', 'top_right'),
    ('Top-Left', 'top_left'),
)

_SCALE_BAR_SCOPES = (
    ('All Panels', 'all'),
    ('Merge Only', 'merge_only'),
    ('Channels Only', 'channels_only'),
    ('First Panel Only', 'selected_only'),
)


def _colormap_swatch_icon(cmap_or_name, width: int = 36, height: int = 12) -> QIcon:
    """Build a small horizontal LUT ramp icon for colormap dropdowns."""
    try:
        cmap = resolve_export_colormap(cmap_or_name)
        ramp = np.linspace(0.0, 1.0, max(2, width - 2), dtype=np.float32)
        rgb = np.clip(cmap.map(ramp)[..., :3] * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
        img = np.full((height, width, 3), 68, dtype=np.uint8)
        img[1:height - 1, 1:width - 1, :] = rgb[None, :, :]
        qimg = QImage(img.data, width, height, width * 3, QImage.Format.Format_RGB888).copy()
        return QIcon(QPixmap.fromImage(qimg))
    except Exception:
        return QIcon()


def _lookup_colormap_override(layer, spec_name: str | None, colormap_overrides: dict | None):
    if not colormap_overrides:
        return None
    if layer in colormap_overrides:
        return colormap_overrides[layer]
    if id(layer) in colormap_overrides:
        return colormap_overrides[id(layer)]
    if spec_name is not None and spec_name in colormap_overrides:
        return colormap_overrides[spec_name]
    cname = channel_presentation(layer)[0]
    if cname in colormap_overrides:
        return colormap_overrides[cname]
    return None


def _normalize_panel_specs(
    panel_specs: list,
    layers: list,
    *,
    panel_layers: dict[str, object] | None = None,
    label_overrides: dict[str, str] | None = None,
    label_color_overrides: dict[str, str] | None = None,
    insets: list | None = None,
    show_insets: bool = False,
) -> list[FigurePanelSpec]:
    """Normalize either typed `FigurePanelSpec` items or legacy `(name, color)` tuples (P0-4)."""
    inset_map = {f'Inset:{ins.name}': ins for ins in (insets or [])}
    out: list[FigurePanelSpec] = []
    for raw in panel_specs:
        if isinstance(raw, FigurePanelSpec):
            ov_lbl = label_overrides.get(raw.panel_id) if (label_overrides and raw.panel_id in label_overrides) else None
            ov_col = label_color_overrides.get(raw.panel_id) if (label_color_overrides and raw.panel_id in label_color_overrides) else None
            if ov_lbl is not None or ov_col is not None:
                raw = replace(
                    raw,
                    label=(str(ov_lbl) if ov_lbl is not None else raw.label),
                    custom_label_color=(str(ov_col) if ov_col is not None else raw.custom_label_color),
                )
            out.append(raw)
        else:
            spec_name, spec_color = raw
            ov_lbl = label_overrides.get(spec_name) if (label_overrides and spec_name in label_overrides) else None
            ov_col = label_color_overrides.get(spec_name) if (label_color_overrides and spec_name in label_color_overrides) else None
            if spec_name in inset_map:
                ins = inset_map[spec_name]
                out.append(FigurePanelSpec(
                    kind='inset',
                    panel_id=spec_name,
                    source_name=ins.name,
                    label=(str(ov_lbl) if ov_lbl is not None else ins.name),
                    color_hex=spec_color,
                    inset=ins,
                    custom_label_color=ov_col,
                ))
            elif spec_name == 'Merge' and (panel_layers is None or spec_name not in panel_layers):
                out.append(FigurePanelSpec(
                    kind='merge',
                    panel_id='merge',
                    source_name='Merge',
                    label=(str(ov_lbl) if ov_lbl is not None else 'Merge'),
                    color_hex=spec_color,
                    custom_label_color=ov_col,
                ))
            else:
                target_layer = panel_layers.get(spec_name) if panel_layers else None
                if target_layer is None:
                    matches = [l for l in layers if l.visible and channel_presentation(l)[0] == spec_name]
                    if not matches:
                        matches = [l for l in layers if channel_presentation(l)[0] == spec_name]
                    target_layer = matches[0] if matches else (layers[0] if layers else None)
                out.append(FigurePanelSpec(
                    kind='channel',
                    panel_id=f'ch:{id(target_layer)}' if target_layer is not None else str(spec_name),
                    source_name=str(spec_name),
                    label=(str(ov_lbl) if ov_lbl is not None else str(spec_name)),
                    color_hex=spec_color,
                    layer=target_layer,
                    custom_label_color=ov_col,
                ))
    if show_insets and insets:
        existing_inset_ids = {p.panel_id for p in out if p.kind == 'inset'}
        for ins in insets:
            pid = f'Inset:{ins.name}'
            if pid not in existing_inset_ids:
                out.append(FigurePanelSpec(
                    kind='inset',
                    panel_id=pid,
                    source_name=ins.name,
                    label=ins.name,
                    color_hex=ins.border_color,
                    inset=ins,
                ))
    return out


def compose_publication_figure(
    layers: list,
    *,
    panel_specs: list[FigurePanelSpec] | list[tuple[str, str]],
    rows: int = 1,
    cols: int = 3,
    t_index: int | None = None,
    z_index: int | None = None,
    axis_indices: dict[str, int] | None = None,
    layer_steps: dict | None = None,
    dims=None,
    bg_color: str = '#000000',
    border_color: str = '#ffffff',
    border_width: float = 1.0,
    spacing: float = 0.05,
    show_labels: bool = True,
    label_font_size: float = 11.0,
    panel_letters: str = 'upper',          # 'none' | 'upper' | 'lower'
    show_scale_bar: bool = True,
    scale_bar_um: float = 0.0,             # 0 = auto
    scale_bar_unit: str = 'µm',
    scale_bar_orientation: str | None = None,
    scale_bar_position: str | None = None,
    scale_bar_scope: str | None = None,
    manual_calibration_um: tuple[float | None, float | None] | None = None,
    rois: list | None = None,
    show_rois: bool = False,
    insets: list | None = None,
    show_insets: bool = False,
    dpi: int = 300,
    overlay_config: OverlayConfig | None = None,
    match_viewer: bool = True,
    frame_time_s: float | None = None,
    total_frames: int | None = None,
    colormap_overrides: dict | None = None,
    channel_overrides: dict | None = None,
    label_overrides: dict[str, str] | None = None,
    label_color_overrides: dict[str, str] | None = None,
    panel_layers: dict[str, object] | None = None,
    merge_layers: list | None = None,
    grayscale_channels: bool = False,
    label_placement: str | None = None,
    label_position: str | None = None,
    render_cache: ChannelRenderCache | None = None,
    strict_scale_bar: bool = True,
) -> Figure:
    """Create a Matplotlib Figure with high-res raster images and editable vector annotations.

    Supports typed `FigurePanelSpec` (P0-4), full multi-axis slicing (P0-1), anisotropic X/Y
    scale bars with strict range validation (P0-2), Merge compatibility checks (P0-3),
    explicit empty-selection validation (P1-1), and single-pass channel LUT caching (P2).
    """
    panels = _normalize_panel_specs(
        list(panel_specs),
        layers,
        panel_layers=panel_layers,
        label_overrides=label_overrides,
        label_color_overrides=label_color_overrides,
        insets=insets,
        show_insets=show_insets,
    )
    if not panels:
        raise ValueError('At least one panel must be selected for export.')

    has_merge = any(p.kind == 'merge' for p in panels)
    eff_merge_layers = list(merge_layers) if merge_layers is not None else [l for l in layers if l.visible]
    if has_merge:
        if not eff_merge_layers:
            raise ValueError('Merge panel is enabled, but no channels are included in Merge.')
        conflicts = validate_merge_compatibility(eff_merge_layers, manual_calibration_um=manual_calibration_um)
        if conflicts:
            raise MergeCompatibilityError(conflicts)

    use_overlay = overlay_config is not None and bool(match_viewer)
    cfg = overlay_config.clone() if use_overlay else None
    if cfg is not None:
        if label_placement in ('inside', 'outside'):
            cfg.channel_labels.placement = label_placement
        if label_position:
            cfg.channel_labels.position = label_position

    eff_bg = cfg.panel_borders.canvas_bg if (cfg is not None and bg_color == '#000000') else bg_color
    eff_border_color = cfg.panel_borders.color if (cfg is not None and border_color == '#ffffff') else border_color
    eff_border_alpha = cfg.panel_borders.opacity if cfg is not None else 1.0
    eff_border_width = (
        (cfg.panel_borders.width if cfg.panel_borders.visible else 0.0)
        if (cfg is not None and border_width == 1.0)
        else border_width
    )

    n_panels = max(1, len(panels))
    r_cnt = max(1, int(rows))
    c_cnt = max(1, int(cols))
    if r_cnt * c_cnt < n_panels:
        r_cnt = math.ceil(n_panels / c_cnt)

    # P2: determine image aspect ratio directly from array shape (zero redundant pixel/LUT reads!)
    shape_sources = [p.layer for p in panels if p.kind == 'channel' and p.layer is not None] or eff_merge_layers or list(layers)
    img_h, img_w = layer_spatial_shape(shape_sources[0]) if shape_sources else (16, 16)
    aspect = img_w / max(1, img_h)
    cell_h = 3.0
    cell_w = cell_h * aspect
    eff_placement = cfg.channel_labels.placement if cfg is not None else (label_placement or 'inside')
    has_outside_top = (show_labels and eff_placement == 'outside') or panel_letters in ('upper', 'lower')
    top_pad = 0.92 if has_outside_top else 0.96
    fig = Figure(figsize=(cell_w * c_cnt + 0.4, cell_h * r_cnt + 0.4), dpi=dpi, facecolor=eff_bg)
    fig.subplots_adjust(left=0.02, right=0.98, top=top_pad, bottom=0.02, wspace=spacing, hspace=spacing)

    text_on_bg = '#ffffff' if eff_bg.lower() in ('#000000', 'black') else '#111111'
    panel_logical_w = max(180.0, cell_w * 96.0)
    panel_logical_h = max(180.0, cell_h * 96.0)
    has_letters = panel_letters in ('upper', 'lower')

    # Merge per-layer overrides (shared across single panels and Merge)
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

    def _step_for(layer):
        if not layer_steps:
            return None
        return layer_steps[layer] if layer in layer_steps else layer_steps.get(id(layer))

    def _get_float(layer, *, spec_name: str | None = None, force_gray: bool = False) -> np.ndarray:
        rec = ov_by_layer.get(id(layer), {})
        cmap_ov = rec.get('colormap')
        if cmap_ov is None:
            cmap_ov = _lookup_colormap_override(layer, spec_name, colormap_overrides)
        return cache.get_channel_float(
            layer,
            channel_index=layer_idx_map.get(id(layer), 0),
            t_index=t_index,
            z_index=z_index,
            axis_indices=axis_indices,
            step_override=_step_for(layer),
            dims=dims,
            colormap_override=cmap_ov,
            contrast_limits_override=rec.get('contrast_limits'),
            gamma_override=rec.get('gamma'),
            opacity_override=rec.get('opacity'),
            force_grayscale=force_gray,
        )

    merge_rgb_cached: np.ndarray | None = None

    def _get_merge_rgb() -> np.ndarray:
        nonlocal merge_rgb_cached
        if merge_rgb_cached is None:
            src_layers = eff_merge_layers if eff_merge_layers else ([layers[0]] if layers else [])
            contribs = [_get_float(l, force_gray=False) for l in src_layers]
            merge_rgb_cached = composite_channel_contributions(contribs)
        return merge_rgb_cached

    for idx, spec in enumerate(panels):
        ax = fig.add_subplot(r_cnt, c_cnt, idx + 1, facecolor=eff_bg)
        is_inset = spec.kind == 'inset'
        is_merge = spec.kind == 'merge'
        if is_inset and spec.inset is not None:
            ins = spec.inset
            cy, cx = ins.center_yx
            rad = ins.radius_px
            full = _get_merge_rgb()
            fh, fw = full.shape[:2]
            y0, y1 = max(0, int(round(cy - rad))), min(fh, int(round(cy + rad + 1)))
            x0, x1 = max(0, int(round(cx - rad))), min(fw, int(round(cx + rad + 1)))
            rgb = full[y0:y1, x0:x1]
            cal_layer = eff_merge_layers[0] if eff_merge_layers else (layers[0] if layers else None)
            panel_py_um, panel_px_um = (
                layer_spatial_calibration(cal_layer, manual_calibration_um=manual_calibration_um)
                if cal_layer is not None else (None, None)
            )
        elif is_merge:
            rgb = _get_merge_rgb()
            panel_py_um, panel_px_um = layer_spatial_calibration(
                eff_merge_layers[0], manual_calibration_um=manual_calibration_um,
            )
        else:
            layer = spec.layer
            contrib = _get_float(layer, spec_name=spec.source_name, force_gray=bool(grayscale_channels))
            rgb = composite_channel_contributions([contrib])
            panel_py_um, panel_px_um = (
                layer_spatial_calibration(layer, manual_calibration_um=manual_calibration_um)
                if layer is not None else (None, None)
            )

        ax.imshow(rgb, interpolation='nearest')
        ph, pw = rgb.shape[:2]
        ax.set_xlim(-0.5, pw - 0.5)
        ax.set_ylim(ph - 0.5, -0.5)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(eff_border_width > 0)
            spine.set_edgecolor(eff_border_color)
            spine.set_alpha(max(0.0, min(1.0, float(eff_border_alpha))))
            spine.set_linewidth(eff_border_width)

        # Draw inset box callouts on main panels
        if not is_inset and show_insets and insets:
            for ins in insets:
                cy, cx = ins.center_yx
                r = ins.radius_px
                rect = MplRect((cx - r, cy - r), 2 * r, 2 * r, fill=False,
                               edgecolor=ins.border_color, linewidth=1.2, linestyle='--')
                ax.add_patch(rect)

        # Draw vector ROIs if requested
        if not is_inset and show_rois and rois:
            roi_lw = cfg.roi_appearance.line_width if cfg is not None else 1.1
            roi_fill_a = cfg.roi_appearance.fill_opacity if cfg is not None else 0.0
            for roi in rois:
                if not roi.visible:
                    continue
                for pts in roi.display_contours():
                    if len(pts) >= 3:
                        xy = np.column_stack([pts[:, 1], pts[:, 0]])
                        if roi_fill_a > 0.005:
                            ax.add_patch(MplPolygon(xy, closed=True, fill=True, facecolor=roi.color,
                                                    edgecolor='none', alpha=roi_fill_a))
                        poly = MplPolygon(xy, closed=True, fill=False, edgecolor=roi.color,
                                          linewidth=roi_lw)
                        ax.add_patch(poly)

        # Channel / top-left panel label (vector text)
        if show_labels:
            # Explicit editable label vs Overlay Studio custom_names fallback
            has_explicit_lbl = isinstance(panel_specs[0], FigurePanelSpec) if panel_specs else False
            if has_explicit_lbl or (label_overrides is not None and (spec.panel_id in label_overrides or spec.source_name in label_overrides)):
                ov_text = spec.label
            else:
                ov_text = None
            ov_color = spec.custom_label_color
            if cfg is not None:
                draw_channel_label_matplotlib(
                    ax,
                    'Merge' if is_merge else spec.source_name,
                    spec.color_hex,
                    cfg.channel_labels,
                    bg_color=eff_bg,
                    panel_logical_w=panel_logical_w,
                    override_text=ov_text,
                    override_color=ov_color,
                    has_panel_letter=has_letters,
                )
            else:
                disp_title = spec.label if ov_text is None else str(ov_text)
                if disp_title:
                    if ov_color:
                        lbl_color = str(ov_color)
                    elif eff_bg.lower() in ('#000000', 'black') and not is_merge:
                        lbl_color = spec.color_hex
                    else:
                        lbl_color = text_on_bg
                    pos_key = label_position or 'top_left'
                    if eff_placement == 'outside':
                        ha = 'left' if 'left' in pos_key else ('right' if 'right' in pos_key else 'center')
                        x_ax = (0.09 if has_letters else 0.0) if ha == 'left' else (1.0 if ha == 'right' else 0.5)
                        ax.text(
                            x_ax, 1.02, disp_title, transform=ax.transAxes, color=lbl_color,
                            fontsize=label_font_size, fontweight='bold', va='bottom', ha=ha,
                        )
                    else:
                        x_ax, y_ax, ha, va = _axes_anchor_xy(pos_key, 0.03, 0.04)
                        ax.text(
                            x_ax, y_ax, disp_title, transform=ax.transAxes, color=lbl_color,
                            fontsize=label_font_size, fontweight='bold', va=va, ha=ha,
                            bbox={'facecolor': eff_bg, 'alpha': 0.55, 'edgecolor': 'none', 'pad': 1.5},
                        )

        # Panel letter A, B, C...
        if has_letters and idx < 26:
            letter = chr((65 if panel_letters == 'upper' else 97) + idx)
            ax.text(-0.02, 1.02, letter, transform=ax.transAxes, color=text_on_bg,
                    fontsize=label_font_size + 2, fontweight='bold', va='bottom', ha='left')

        # Vector calibrated scale bar (P0-2: per-panel X/Y anisotropic & strict bounds!)
        if show_scale_bar:
            if cfg is not None:
                sb_style = cfg.clone().scale_bar
            else:
                sb_style = ScaleBarStyle(
                    style='minimal',
                    font_size=max(8.0, label_font_size * 1.15),
                    color_mode='white' if eff_bg.lower() in ('#000000', 'black') else 'black',
                )
            sb_style.visible = True
            if scale_bar_orientation in ('horizontal', 'vertical'):
                sb_style.orientation = scale_bar_orientation
            if scale_bar_position:
                sb_style.position = scale_bar_position
            if scale_bar_scope:
                sb_style.visibility_scope = scale_bar_scope
            if scale_bar_um > 0:
                sb_style.length_mode = 'fixed'
                sb_style.fixed_length = float(scale_bar_um)
                sb_style.fixed_unit = normalize_unit_symbol(scale_bar_unit)
            elif normalize_unit_symbol(scale_bar_unit) == 'px':
                sb_style.unit_mode = 'px'

            show_this_panel = (
                is_inset
                or tile_shows_scale_bar(
                    spec.panel_id,
                    is_merge_tile=is_merge,
                    is_selected_tile=(idx == 0),
                    has_multiple_tiles=(len(panels) > 1),
                    style=sb_style,
                )
            )
            if show_this_panel:
                eff_um_axis = effective_scale_bar_um_per_px(panel_py_um, panel_px_um, sb_style)
                if eff_um_axis is None or eff_um_axis <= 0:
                    if strict_scale_bar:
                        axis_txt = 'Y' if sb_style.orientation == 'vertical' else 'X'
                        raise CalibrationMissingError(
                            f"Scale bar is enabled for '{spec.label or spec.source_name}', "
                            f'but {axis_txt} physical pixel size is missing. '
                            'Enter calibration, switch units to px, or disable Show Scale Bars.'
                        )
                else:
                    draw_scale_bar_matplotlib(
                        ax, pw, ph, panel_px_um, sb_style,
                        um_per_px_y=panel_py_um,
                        panel_logical_w=panel_logical_w,
                        panel_logical_h=panel_logical_h,
                        channel_color=spec.color_hex,
                        rgb=rgb,
                        dpi=dpi,
                        strict_fixed=strict_scale_bar,
                    )

        # Optional Overlay Studio Timestamp, Frame Counter, Watermark on primary/first panel
        if cfg is not None and idx == 0 and not is_inset:
            if cfg.timestamp.visible and frame_time_s is not None:
                ts_str = format_timestamp_text(frame_time_s, 's', cfg.timestamp.format_mode)
                draw_text_badge_matplotlib(
                    ax, ts_str,
                    position=cfg.timestamp.position,
                    font_family=cfg.timestamp.font_family,
                    font_size_px=cfg.timestamp.font_size,
                    font_weight=cfg.timestamp.font_weight,
                    color=cfg.timestamp.color,
                    opacity=cfg.timestamp.opacity,
                    margin_x=cfg.timestamp.margin_x,
                    margin_y=cfg.timestamp.margin_y,
                    show_background=cfg.timestamp.bg_enabled,
                    bg_opacity=cfg.timestamp.bg_opacity,
                    outline=True,
                    panel_logical_w=panel_logical_w,
                )
            if cfg.frame_counter.visible and t_index is not None and total_frames:
                fc = cfg.frame_counter
                fc_str = f'Frame {int(t_index) + 1} / {int(total_frames)}'
                draw_text_badge_matplotlib(
                    ax, fc_str,
                    position=fc.position,
                    font_family=fc.font_family,
                    font_size_px=fc.font_size,
                    font_weight=fc.font_weight,
                    color=fc.color,
                    opacity=fc.opacity,
                    margin_x=fc.margin_x,
                    margin_y=fc.margin_y,
                    show_background=fc.bg_enabled,
                    bg_opacity=fc.bg_opacity,
                    outline=True,
                    panel_logical_w=panel_logical_w,
                )
            if cfg.watermark.visible and cfg.watermark.text:
                wm = cfg.watermark
                draw_text_badge_matplotlib(
                    ax, wm.text,
                    position=wm.position,
                    font_family=wm.font_family,
                    font_size_px=wm.font_size,
                    font_weight='Regular',
                    color=wm.color,
                    opacity=wm.opacity,
                    margin_x=wm.margin_x,
                    margin_y=wm.margin_y,
                    show_background=False,
                    bg_opacity=0.0,
                    outline=False,
                    panel_logical_w=panel_logical_w,
                )
    return fig


def save_publication_figure(fig: Figure, path: str | Path, dpi: int = 300):
    """Save composed figure to PNG, TIFF (identical RGB canvas), PDF (vector), or SVG (vector)."""
    import matplotlib as mpl
    path = Path(path)
    ext = path.suffix.lower()
    if ext in ('.tif', '.tiff', '.png'):
        orig_dpi = fig.get_dpi()
        try:
            fig.set_dpi(dpi)
            canvas = FigureCanvasAgg(fig)
            canvas.draw()
            buf = np.ascontiguousarray(np.asarray(canvas.buffer_rgba())[:, :, :3])
        finally:
            fig.set_dpi(orig_dpi)
        save_montage_rgb_image(buf, path)
    else:
        with mpl.rc_context({'svg.fonttype': 'none', 'pdf.fonttype': 42, 'ps.fonttype': 42}):
            fig.savefig(str(path), dpi=dpi, facecolor=fig.get_facecolor(), bbox_inches='tight')


# ---------------------------------------------------------------------------
# Figure Export Dialog Helpers: Drag-Reorder Table, Brightness Histogram, Mapping Dialog
# ---------------------------------------------------------------------------

@dataclass
class _ExportPanelEntry:
    """Editable per-panel export configuration with explicit kind, panel visibility & merge membership."""

    kind: str                                           # 'channel' | 'merge'
    panel_id: str                                       # unique stable ID
    source_name: str
    layer: object | None
    show_panel: bool = True
    include_in_merge: bool = True
    label: str = ''
    default_label: str = ''
    colormap: object | None = None
    default_colormap: object | None = None
    default_color_hex: str = '#ffffff'
    custom_label_color: str | None = None
    contrast_limits: tuple[float, float] = (0.0, 65535.0)
    default_contrast_limits: tuple[float, float] = (0.0, 65535.0)
    gamma: float = 1.0
    default_gamma: float = 1.0
    opacity: float = 1.0
    default_opacity: float = 1.0

    @property
    def is_merge(self) -> bool:
        return self.kind == 'merge'

    @property
    def is_rgb(self) -> bool:
        return bool(self.layer is not None and getattr(self.layer, 'rgb', False))


class _ReorderablePanelTable(QTableWidget):
    """QTableWidget supporting drag-and-drop row reordering in addition to Up/Down buttons."""

    row_moved = Signal(int, int)

    def __init__(self, rows: int, cols: int, parent=None):
        super().__init__(rows, cols, parent)
        self.setDragEnabled(True)
        self.setAcceptDrops(True)
        self.viewport().setAcceptDrops(True)
        self.setDragDropOverwriteMode(False)
        self.setDropIndicatorShown(True)
        self.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)

    def dropEvent(self, event):
        if event.source() is not self:
            event.ignore()
            return
        src_row = self.currentRow()
        pos = event.position().toPoint() if hasattr(event, 'position') else event.pos()
        dst_row = self.indexAt(pos).row()
        if dst_row < 0:
            dst_row = self.rowCount() - 1
        event.accept()
        if 0 <= src_row < self.rowCount() and 0 <= dst_row < self.rowCount() and src_row != dst_row:
            self.row_moved.emit(src_row, dst_row)


class _MiniHistogramWidget(QWidget):
    """Lightweight histogram + Black/White/Gamma curve widget for per-channel export brightness."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(54)
        self._counts = np.zeros(64, dtype=np.float64)
        self._domain = (0.0, 1.0)
        self._clims = (0.0, 1.0)
        self._gamma = 1.0
        self._accent = '#93d4ff'

    def set_data(self, plane: np.ndarray | None, clims: tuple[float, float], gamma: float, accent: str = '#93d4ff'):
        self._clims = (float(clims[0]), float(clims[1]))
        self._gamma = max(0.05, float(gamma))
        self._accent = str(accent or '#93d4ff')
        if plane is None or plane.size == 0:
            self._counts = np.zeros(64, dtype=np.float64)
            self._domain = (0.0, 1.0)
            self.update()
            return
        arr = np.asarray(plane)
        if arr.ndim == 3:
            arr = arr[..., :3].mean(axis=-1)
        flat = arr.ravel()
        if flat.size > 262_144:
            step = max(1, flat.size // 262_144)
            flat = flat[::step]
        vals = flat.astype(np.float64, copy=False)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            self._counts = np.zeros(64, dtype=np.float64)
            self._domain = (0.0, 1.0)
        else:
            d_lo = min(float(np.min(vals)), self._clims[0])
            d_hi = max(float(np.max(vals)), self._clims[1])
            if d_hi <= d_lo:
                d_hi = d_lo + 1.0
            counts, _ = np.histogram(vals, bins=64, range=(d_lo, d_hi))
            self._counts = np.log1p(counts.astype(np.float64))
            mx = float(self._counts.max())
            if mx > 0:
                self._counts /= mx
            self._domain = (d_lo, d_hi)
        self.update()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = float(self.width()), float(self.height())
        p.fillRect(QRectF(0, 0, w, h), QColor('#181a1f'))
        p.setPen(QPen(QColor('#3c4047'), 1.0))
        p.drawRect(QRectF(0.5, 0.5, w - 1.0, h - 1.0))
        pad = 3.0
        pw = max(4.0, w - 2 * pad)
        ph = max(4.0, h - 2 * pad)
        n = len(self._counts)
        if n > 0:
            bw = pw / n
            bar_col = QColor('#64748b')
            bar_col.setAlpha(155)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(bar_col)
            for i, v in enumerate(self._counts):
                bh = float(v) * ph
                if bh > 0.5:
                    p.drawRect(QRectF(pad + i * bw, pad + ph - bh, max(1.0, bw - 0.4), bh))
        d_lo, d_hi = self._domain
        span = max(d_hi - d_lo, 1e-12)
        x0 = pad + np.clip((self._clims[0] - d_lo) / span, 0.0, 1.0) * pw
        x1 = pad + np.clip((self._clims[1] - d_lo) / span, 0.0, 1.0) * pw
        # Gamma transfer curve
        pts = []
        for k in range(33):
            frac = k / 32.0
            gx = x0 + frac * max(1.0, x1 - x0)
            gy = pad + ph * (1.0 - (frac ** self._gamma))
            pts.append(QPointF(float(gx), float(gy)))
        p.setPen(QPen(QColor(self._accent), 1.6))
        for a, b in zip(pts[:-1], pts[1:]):
            p.drawLine(a, b)
        p.setPen(QPen(QColor('#38bdf8'), 1.0, Qt.PenStyle.DashLine))
        p.drawLine(QPointF(float(x0), pad), QPointF(float(x0), pad + ph))
        p.setPen(QPen(QColor('#f87171'), 1.0, Qt.PenStyle.DashLine))
        p.drawLine(QPointF(float(x1), pad), QPointF(float(x1), pad + ph))
        p.end()


class _ChannelBrightnessWidget(QGroupBox):
    """Per-channel export-only brightness/contrast/gamma/opacity editor with clipping stats (P1-3)."""

    changed = Signal()

    def __init__(self, parent=None):
        super().__init__('Selected Channel Brightness (Export Copy)', parent)
        self._entry: _ExportPanelEntry | None = None
        self._plane: np.ndarray | None = None
        self._syncing = False

        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 6)
        lay.setSpacing(4)

        self.title_lbl = QLabel('Select a channel row above to adjust its export brightness.')
        self.title_lbl.setStyleSheet('font-size: 11px; color: #9aa0a6;')
        lay.addWidget(self.title_lbl)

        self.hist = _MiniHistogramWidget(self)
        lay.addWidget(self.hist)

        grid = QGridLayout()
        grid.setSpacing(4)
        self.black_spin = QDoubleSpinBox(self)
        self.black_spin.setRange(-1e9, 1e9)
        self.black_spin.setDecimals(2)
        self.white_spin = QDoubleSpinBox(self)
        self.white_spin.setRange(-1e9, 1e9)
        self.white_spin.setDecimals(2)
        self.gamma_spin = QDoubleSpinBox(self)
        self.gamma_spin.setRange(0.10, 5.00)
        self.gamma_spin.setSingleStep(0.05)
        self.gamma_spin.setDecimals(2)
        self.opacity_spin = QDoubleSpinBox(self)
        self.opacity_spin.setRange(0.00, 1.00)
        self.opacity_spin.setSingleStep(0.05)
        self.opacity_spin.setDecimals(2)

        grid.addWidget(QLabel('Black:'), 0, 0)
        grid.addWidget(self.black_spin, 0, 1)
        grid.addWidget(QLabel('White:'), 0, 2)
        grid.addWidget(self.white_spin, 0, 3)
        grid.addWidget(QLabel('Gamma:'), 1, 0)
        grid.addWidget(self.gamma_spin, 1, 1)
        grid.addWidget(QLabel('Opacity:'), 1, 2)
        grid.addWidget(self.opacity_spin, 1, 3)
        lay.addLayout(grid)

        row_b = QHBoxLayout()
        self.clip_lbl = QLabel('Below black: —  |  Above white: —')
        self.clip_lbl.setStyleSheet('font-size: 11px; color: #9aa0a6;')
        self.auto_btn = QPushButton('Auto 0.1–99.9%')
        self.reset_btn = QPushButton('Reset LUT')
        self.auto_btn.setFixedHeight(22)
        self.reset_btn.setFixedHeight(22)
        row_b.addWidget(self.clip_lbl, 1)
        row_b.addWidget(self.auto_btn)
        row_b.addWidget(self.reset_btn)
        lay.addLayout(row_b)

        for sp in (self.black_spin, self.white_spin, self.gamma_spin, self.opacity_spin):
            sp.valueChanged.connect(self._on_controls_changed)
        self.auto_btn.clicked.connect(self._apply_auto_percentile)
        self.reset_btn.clicked.connect(self._reset_current)
        self.set_entry(None, None)

    def set_entry(self, entry: _ExportPanelEntry | None, plane: np.ndarray | None, accent: str = '#93d4ff'):
        self._syncing = True
        try:
            self._entry = entry
            self._plane = plane
            editable = entry is not None and not entry.is_merge and not entry.is_rgb
            for w in (self.black_spin, self.white_spin, self.gamma_spin, self.opacity_spin, self.auto_btn, self.reset_btn):
                w.setEnabled(editable)
            if not editable:
                msg = (
                    'Merge composites each included channel using its export LUT.'
                    if (entry is not None and entry.is_merge)
                    else ('RGB layer uses direct RGB pixel values.' if entry is not None else 'Select a channel row above to adjust export brightness.')
                )
                self.title_lbl.setText(msg)
                self.clip_lbl.setText('Below black: —  |  Above white: —')
                self.hist.set_data(None, (0.0, 1.0), 1.0)
                return
            self.title_lbl.setText(f'Channel: {entry.source_name} (affects single panel & Merge; live viewer unchanged)')
            lo, hi = entry.contrast_limits
            step = max(1.0, (hi - lo) / 100.0) if (hi - lo) >= 10.0 else max(0.01, (hi - lo) / 50.0)
            self.black_spin.setSingleStep(step)
            self.white_spin.setSingleStep(step)
            self.black_spin.setValue(lo)
            self.white_spin.setValue(hi)
            self.gamma_spin.setValue(entry.gamma)
            self.opacity_spin.setValue(entry.opacity)
            self._refresh_stats_and_hist(accent)
        finally:
            self._syncing = False

    def _refresh_stats_and_hist(self, accent: str = '#93d4ff'):
        if self._entry is None:
            return
        lo, hi = self._entry.contrast_limits
        self.hist.set_data(self._plane, (lo, hi), self._entry.gamma, accent=accent)
        if self._plane is not None and self._plane.size > 0:
            arr = np.asarray(self._plane)
            if arr.ndim == 3:
                arr = arr[..., :3].mean(axis=-1)
            stats = compute_saturation_stats(arr, black=lo, white=hi)
            self.clip_lbl.setText(
                f"Low clip: {stats['below_black_pct']:.2f}%  |  High clip: {stats['display_clipped_pct']:.2f}%"
            )
        else:
            self.clip_lbl.setText('Low clip: —  |  High clip: —')

    def _on_controls_changed(self):
        if self._syncing or self._entry is None or self._entry.is_merge:
            return
        lo = float(self.black_spin.value())
        hi = float(self.white_spin.value())
        if hi <= lo:
            hi = lo + max(1e-3, abs(lo) * 1e-4, 1.0)
        self._entry.contrast_limits = (lo, hi)
        self._entry.gamma = float(self.gamma_spin.value())
        self._entry.opacity = float(self.opacity_spin.value())
        self._refresh_stats_and_hist(self._entry.default_color_hex)
        self.changed.emit()

    def _apply_auto_percentile(self):
        if self._entry is None or self._plane is None or self._plane.size == 0:
            return
        arr = np.asarray(self._plane, dtype=np.float64)
        if arr.ndim == 3:
            arr = arr[..., :3].mean(axis=-1)
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            return
        lo, hi = np.percentile(finite, [0.1, 99.9])
        if hi <= lo:
            hi = lo + 1.0
        self._syncing = True
        try:
            self._entry.contrast_limits = (float(lo), float(hi))
            self.black_spin.setValue(float(lo))
            self.white_spin.setValue(float(hi))
        finally:
            self._syncing = False
        self._refresh_stats_and_hist(self._entry.default_color_hex)
        self.changed.emit()

    def _reset_current(self):
        if self._entry is None:
            return
        self._syncing = True
        try:
            self._entry.contrast_limits = self._entry.default_contrast_limits
            self._entry.gamma = self._entry.default_gamma
            self._entry.opacity = self._entry.default_opacity
            self.black_spin.setValue(self._entry.contrast_limits[0])
            self.white_spin.setValue(self._entry.contrast_limits[1])
            self.gamma_spin.setValue(self._entry.gamma)
            self.opacity_spin.setValue(self._entry.opacity)
        finally:
            self._syncing = False
        self._refresh_stats_and_hist(self._entry.default_color_hex)
        self.changed.emit()


class ChannelMappingConfirmDialog(QDialog):
    """Confirm channel-to-preset mapping when source channels have generic names (Channel 1 / 2)."""

    def __init__(self, preset: MontagePreset, layers: list, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f'Confirm Channel Mapping — {preset.name}')
        self.resize(420, 220)
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(
            'Current file uses generic channel names (e.g. Channel 1 / 2).\n'
            'Confirm which image channel matches each preset role before applying labels & colors:'
        ))
        form = QFormLayout()
        self._combos: list[tuple[int, QComboBox]] = []
        ch_entries = [e for e in preset.panel_entries if e.get('kind') == 'channel']
        layer_labels = [f'{i + 1}: {channel_presentation(l)[0]}' for i, l in enumerate(layers)]
        for idx, entry in enumerate(ch_entries):
            combo = QComboBox(self)
            for l_i, l_txt in enumerate(layer_labels):
                combo.addItem(l_txt, l_i)
            default_i = entry.get('channel_index', idx)
            if isinstance(default_i, int) and 0 <= default_i < len(layers):
                combo.setCurrentIndex(default_i)
            role_txt = entry.get('label') or entry.get('source_name') or f'Preset Slot {idx + 1}'
            cmap_txt = entry.get('colormap')
            if isinstance(cmap_txt, dict):
                cmap_txt = cmap_txt.get('name', 'custom')
            form.addRow(f'{role_txt} ({cmap_txt or "auto"}):', combo)
            self._combos.append((idx, combo))
        lay.addLayout(form)
        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        lay.addWidget(btns)

    def mapping(self) -> dict[int, int]:
        return {idx: int(combo.currentData()) for idx, combo in self._combos}


class FigureExportDialog(QDialog):
    """Interactive scientific Figure Composer, 1:1 Montage Builder, and Multi-Format Exporter."""

    def __init__(
        self,
        layers: list,
        *,
        rois: list | None = None,
        insets: list | None = None,
        current_t: int | None = None,
        current_z: int | None = None,
        axis_indices: dict[str, int] | None = None,
        layer_steps: dict | None = None,
        dims=None,
        source_label: str = '',
        default_stem: str = 'figure',
        default_output_dir: str | Path = '',
        overlay_config: OverlayConfig | None = None,
        current_time_s: float | None = None,
        total_frames: int | None = None,
        preset_store_path: Path | None = None,
        initial_preset: MontagePreset | str | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self.layers = list(layers)
        self.rois = list(rois or [])
        self.insets = list(insets or [])
        self._current_t = current_t
        self._current_z = current_z
        self._axis_indices: dict[str, int] = dict(axis_indices or {})
        self._layer_steps: dict = dict(layer_steps or {})
        self._dims = dims
        self._source_label = str(source_label or '')
        self._default_stem = str(default_stem or 'figure')
        self._default_output_dir = str(default_output_dir or '')
        self._overlay_config = overlay_config.clone() if overlay_config is not None else None
        self._current_time_s = current_time_s
        self._total_frames = total_frames
        self._preset_store_path = preset_store_path
        self._available_cmaps = ordered_export_colormaps()
        self._cmap_icons: dict[str, QIcon] = {name: _colormap_swatch_icon(name) for name in self._available_cmaps}
        self._rebuilding_table = False
        self._divider_color = '#aaaaaa'
        self._render_cache = ChannelRenderCache(max_bytes=96 * 1024 * 1024)
        self._last_exported_paths: list[Path] = []
        self._unresolved_axis_spins: dict[str, QSpinBox] = {}
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(80)
        self._preview_timer.timeout.connect(self._update_preview)

        self.setWindowTitle('Scientific Figure & Montage Export')
        self.resize(1220, 760)
        root = QHBoxLayout(self)

        # Build typed editable panel entries (P0-4: kind & unique panel_id separated from display label!)
        pres = channel_presentations(self.layers)
        custom_names = (
            dict(self._overlay_config.channel_labels.custom_names)
            if self._overlay_config is not None else {}
        )
        self._entries: list[_ExportPanelEntry] = []
        for layer in self.layers:
            base_name, _ = channel_presentation(layer)
            unique_name, ccol = pres[layer]
            init_label = custom_names.get(base_name, custom_names.get(unique_name, unique_name))
            orig_cmap = getattr(layer, 'colormap', None)
            lo, hi = getattr(layer, 'contrast_limits', (0.0, 65535.0))
            gam = float(getattr(layer, 'gamma', 1.0))
            opa = float(getattr(layer, 'opacity', 1.0))
            self._entries.append(_ExportPanelEntry(
                kind='channel',
                panel_id=f'ch:{id(layer)}',
                source_name=unique_name,
                layer=layer,
                show_panel=True,
                include_in_merge=True,
                label=init_label,
                default_label=init_label,
                colormap=orig_cmap,
                default_colormap=orig_cmap,
                default_color_hex=ccol,
                custom_label_color=None,
                contrast_limits=(float(lo), float(hi)),
                default_contrast_limits=(float(lo), float(hi)),
                gamma=gam,
                default_gamma=gam,
                opacity=opa,
                default_opacity=opa,
            ))
        if len(self.layers) > 1:
            merge_txt = (
                self._overlay_config.channel_labels.merge_text
                if self._overlay_config is not None else 'Merge'
            )
            merge_txt = custom_names.get('Merge', merge_txt)
            self._entries.append(_ExportPanelEntry(
                kind='merge',
                panel_id='merge',
                source_name='Merge',
                layer=None,
                show_panel=True,
                include_in_merge=False,
                label=merge_txt,
                default_label=merge_txt,
                colormap=None,
                default_colormap=None,
                default_color_hex='#ffffff',
                custom_label_color=None,
            ))

        # Left column: scrollable controls
        left_wrap = QWidget(self)
        left = QVBoxLayout(left_wrap)
        left.setContentsMargins(0, 0, 6, 0)
        left.setSpacing(6)

        # Locked source / axis banner (P0-1)
        slice_parts = []
        if self._source_label:
            slice_parts.append(self._source_label)
        if self._axis_indices:
            slice_parts.append(', '.join(f'{k}={v}' for k, v in self._axis_indices.items()))
        else:
            if self._current_t is not None:
                slice_parts.append(f'T={self._current_t}')
            if self._current_z is not None:
                slice_parts.append(f'Z={self._current_z}')
        if slice_parts:
            src_lbl = QLabel('Locked Slice: ' + '  ·  '.join(slice_parts))
            src_lbl.setStyleSheet('font-size: 11px; color: #93d4ff; padding: 2px 0;')
            left.addWidget(src_lbl)

        # Detect any unresolved non-singleton leading axes across layers (P0-1)
        unresolved_map: dict[str, int] = {}
        for layer in self.layers:
            step_ov = self._layer_steps.get(layer) if layer in self._layer_steps else self._layer_steps.get(id(layer))
            _, unres = resolve_layer_lead_indices(
                layer,
                t_index=self._current_t,
                z_index=self._current_z,
                axis_indices=self._axis_indices,
                step_override=step_ov,
                dims=self._dims,
            )
            for _ax_i, ax_lbl, ax_sz in unres:
                unresolved_map[ax_lbl] = max(unresolved_map.get(ax_lbl, 0), ax_sz)
        if unresolved_map:
            ax_box = QGroupBox('Select Unmatched Slice Axes')
            ax_form = QFormLayout(ax_box)
            for ax_lbl, ax_sz in unresolved_map.items():
                sp = QSpinBox(ax_box)
                sp.setRange(0, max(0, ax_sz - 1))
                sp.setValue(0)
                self._axis_indices[ax_lbl] = 0
                sp.valueChanged.connect(lambda val, k=ax_lbl: self._on_unresolved_axis_changed(k, val))
                ax_form.addRow(f'Axis {ax_lbl} (0–{ax_sz - 1}):', sp)
                self._unresolved_axis_spins[ax_lbl] = sp
            left.addWidget(ax_box)

        # Preset Bar (P1-3)
        preset_row = QHBoxLayout()
        preset_row.addWidget(QLabel('Preset:'))
        self.preset_combo = QComboBox(self)
        self.preset_combo.setMinimumWidth(160)
        self.apply_preset_btn = QPushButton('Load')
        self.save_preset_btn = QPushButton('Save…')
        self.del_preset_btn = QPushButton('Delete')
        preset_row.addWidget(self.preset_combo, 1)
        preset_row.addWidget(self.apply_preset_btn)
        preset_row.addWidget(self.save_preset_btn)
        preset_row.addWidget(self.del_preset_btn)
        left.addLayout(preset_row)

        # 6-column Drag-Reorderable Panel Table (P0-4, P1-1)
        left.addWidget(QLabel('Panels (drag rows or Up/Down; Panel & In Merge are independent):'))
        self.panel_table = _ReorderablePanelTable(0, 6, self)
        self.panel_table.setHorizontalHeaderLabels(['Panel', 'In Merge', 'Channel', 'Top-Left Label', 'Pseudocolor', 'Color'])
        self.panel_table.verticalHeader().setVisible(False)
        self.panel_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.panel_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.panel_table.setMinimumHeight(130)
        self.panel_table.setMaximumHeight(200)
        hdr = self.panel_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.Interactive)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.Fixed)
        self.panel_table.setColumnWidth(0, 44)
        self.panel_table.setColumnWidth(1, 58)
        self.panel_table.setColumnWidth(4, 126)
        self.panel_table.setColumnWidth(5, 52)
        self.panel_table.itemChanged.connect(self._on_panel_item_changed)
        self.panel_table.row_moved.connect(self._on_row_drag_moved)
        self.panel_table.itemSelectionChanged.connect(self._sync_brightness_editor)
        left.addWidget(self.panel_table)

        ord_row = QHBoxLayout()
        up_btn = QPushButton('Move Up')
        dn_btn = QPushButton('Move Down')
        reset_btn = QPushButton('Reset Labels & Colors')
        up_btn.clicked.connect(lambda: self._move_item(-1))
        dn_btn.clicked.connect(lambda: self._move_item(1))
        reset_btn.clicked.connect(self._reset_panels)
        ord_row.addWidget(up_btn)
        ord_row.addWidget(dn_btn)
        ord_row.addWidget(reset_btn)
        left.addLayout(ord_row)

        # Independent Selected-Channel Brightness / Histogram Editor (P1-3)
        self.brightness_widget = _ChannelBrightnessWidget(self)
        self.brightness_widget.changed.connect(self._on_brightness_edited)
        left.addWidget(self.brightness_widget)

        # Layout & Scale Bar Controls
        form = QFormLayout()
        form.setSpacing(4)
        self.layout_mode_combo = QComboBox()
        self.layout_mode_combo.addItem('Original (1:1 Pixels — PNG / TIFF)', 'original_1to1')
        self.layout_mode_combo.addItem('Publication Layout (PDF / SVG / Scaled)', 'publication')
        self.layout_mode_combo.setCurrentIndex(0)

        self.rows_spin = QSpinBox()
        self.rows_spin.setRange(1, 10)
        self.rows_spin.setValue(1)
        self.cols_spin = QSpinBox()
        self.cols_spin.setRange(1, 10)
        self.cols_spin.setValue(max(1, len(self._entries)))
        self.gap_px_spin = QSpinBox()
        self.gap_px_spin.setRange(0, 200)
        self.gap_px_spin.setValue(6)
        self.gap_px_spin.setSuffix(' px')
        self.outer_margin_spin = QSpinBox()
        self.outer_margin_spin.setRange(0, 200)
        self.outer_margin_spin.setValue(0)
        self.outer_margin_spin.setSuffix(' px')
        self.divider_color_btn = QPushButton('#aaaaaa')
        self.divider_color_btn.setFixedHeight(24)
        self._style_divider_button()
        self.divider_color_btn.clicked.connect(self._pick_divider_color)

        self.spacing_spin = QDoubleSpinBox()
        self.spacing_spin.setRange(0.0, 0.5)
        self.spacing_spin.setSingleStep(0.02)
        self.spacing_spin.setValue(0.05)
        self.bg_combo = QComboBox()
        self.bg_combo.addItem('Black', '#000000')
        self.bg_combo.addItem('White', '#ffffff')
        if self._overlay_config is not None and str(self._overlay_config.panel_borders.canvas_bg).lower() in ('#ffffff', 'white'):
            self.bg_combo.setCurrentIndex(1)
        self.border_spin = QDoubleSpinBox()
        self.border_spin.setRange(0.0, 6.0)
        self.border_spin.setValue(0.0)
        self.label_pos_combo = QComboBox()
        for title, val in _EXPORT_LABEL_POSITIONS:
            self.label_pos_combo.addItem(title, val)
        if self._overlay_config is not None:
            init_pos = (self._overlay_config.channel_labels.placement, self._overlay_config.channel_labels.position)
            for idx in range(self.label_pos_combo.count()):
                if self.label_pos_combo.itemData(idx) == init_pos:
                    self.label_pos_combo.setCurrentIndex(idx)
                    break
        self.letters_combo = QComboBox()
        self.letters_combo.addItem('None', 'none')
        self.letters_combo.addItem('A, B, C…', 'upper')
        self.letters_combo.addItem('a, b, c…', 'lower')
        self.letters_combo.setCurrentIndex(0)

        # Scale bar row: Length + Unit + Orientation
        sb_row = QWidget(self)
        sb_hl = QHBoxLayout(sb_row)
        sb_hl.setContentsMargins(0, 0, 0, 0)
        sb_hl.setSpacing(4)
        self.scale_spin = QDoubleSpinBox(sb_row)
        self.scale_spin.setRange(0.0, 100000.0)
        self.scale_spin.setDecimals(2)
        self.scale_spin.setSpecialValueText('Auto')
        self.scale_unit_combo = QComboBox(sb_row)
        for u in ('µm', 'nm', 'mm', 'px'):
            self.scale_unit_combo.addItem(u, u)
        self.scale_orient_combo = QComboBox(sb_row)
        self.scale_orient_combo.addItem('Horizontal', 'horizontal')
        self.scale_orient_combo.addItem('Vertical', 'vertical')
        if self._overlay_config is not None:
            sb0 = self._overlay_config.scale_bar
            if sb0.length_mode == 'fixed':
                self.scale_spin.setValue(float(sb0.fixed_length))
                ui = self.scale_unit_combo.findData(normalize_unit_symbol(sb0.fixed_unit))
                if ui >= 0:
                    self.scale_unit_combo.setCurrentIndex(ui)
            if sb0.orientation == 'vertical':
                self.scale_orient_combo.setCurrentIndex(1)
        sb_hl.addWidget(self.scale_spin, 1)
        sb_hl.addWidget(self.scale_unit_combo)
        sb_hl.addWidget(self.scale_orient_combo)

        sb_pos_row = QWidget(self)
        sbp_hl = QHBoxLayout(sb_pos_row)
        sbp_hl.setContentsMargins(0, 0, 0, 0)
        sbp_hl.setSpacing(4)
        self.scale_pos_combo = QComboBox(sb_pos_row)
        for t, v in _SCALE_BAR_POSITIONS:
            self.scale_pos_combo.addItem(t, v)
        self.scale_scope_combo = QComboBox(sb_pos_row)
        for t, v in _SCALE_BAR_SCOPES:
            self.scale_scope_combo.addItem(t, v)
        if self._overlay_config is not None:
            pi = self.scale_pos_combo.findData(self._overlay_config.scale_bar.position)
            if pi >= 0:
                self.scale_pos_combo.setCurrentIndex(pi)
            si = self.scale_scope_combo.findData(self._overlay_config.scale_bar.visibility_scope)
            if si >= 0:
                self.scale_scope_combo.setCurrentIndex(si)
        sbp_hl.addWidget(self.scale_pos_combo, 1)
        sbp_hl.addWidget(self.scale_scope_combo, 1)

        # Optional manual pixel calibration override (shown prominently when calibration is missing!)
        cal_row = QWidget(self)
        cal_hl = QHBoxLayout(cal_row)
        cal_hl.setContentsMargins(0, 0, 0, 0)
        cal_hl.setSpacing(4)
        self.manual_px_x_spin = QDoubleSpinBox(cal_row)
        self.manual_px_x_spin.setRange(0.0, 1000.0)
        self.manual_px_x_spin.setDecimals(5)
        self.manual_px_x_spin.setSpecialValueText('From image')
        self.manual_px_x_spin.setSuffix(' µm')
        self.manual_px_y_spin = QDoubleSpinBox(cal_row)
        self.manual_px_y_spin.setRange(0.0, 1000.0)
        self.manual_px_y_spin.setDecimals(5)
        self.manual_px_y_spin.setSpecialValueText('= X')
        self.manual_px_y_spin.setSuffix(' µm')
        cal_hl.addWidget(QLabel('X:'))
        cal_hl.addWidget(self.manual_px_x_spin, 1)
        cal_hl.addWidget(QLabel('Y:'))
        cal_hl.addWidget(self.manual_px_y_spin, 1)

        self.dpi_combo = QComboBox()
        for d in (150, 300, 600):
            self.dpi_combo.addItem(f'{d} DPI', d)
        self.dpi_combo.setCurrentIndex(1)
        self.font_spin = QDoubleSpinBox()
        self.font_spin.setRange(6.0, 48.0)
        init_font = (
            float(self._overlay_config.channel_labels.font_size)
            if self._overlay_config is not None else 11.0
        )
        self.font_spin.setValue(init_font)

        # Output formats & folder for Quick Export / Presets (P1-2, P1-3)
        fmt_row = QWidget(self)
        fmt_hl = QHBoxLayout(fmt_row)
        fmt_hl.setContentsMargins(0, 0, 0, 0)
        fmt_hl.setSpacing(8)
        self.fmt_png_cb = QCheckBox('PNG', fmt_row)
        self.fmt_png_cb.setChecked(True)
        self.fmt_tif_cb = QCheckBox('TIFF', fmt_row)
        self.fmt_tif_cb.setChecked(True)
        self.intensity_mode_combo = QComboBox(fmt_row)
        self.intensity_mode_combo.addItem('Preset LUT: Follow Layer', 'follow_layer')
        self.intensity_mode_combo.addItem('Preset LUT: Fixed Range', 'fixed')
        fmt_hl.addWidget(self.fmt_png_cb)
        fmt_hl.addWidget(self.fmt_tif_cb)
        fmt_hl.addWidget(self.intensity_mode_combo, 1)

        dir_row = QWidget(self)
        dir_hl = QHBoxLayout(dir_row)
        dir_hl.setContentsMargins(0, 0, 0, 0)
        dir_hl.setSpacing(4)
        self.output_dir_edit = QLineEdit(self._default_output_dir, dir_row)
        self.output_dir_edit.setPlaceholderText('(Same folder as source image)')
        browse_dir_btn = QPushButton('Browse…', dir_row)
        browse_dir_btn.clicked.connect(self._browse_output_dir)
        dir_hl.addWidget(self.output_dir_edit, 1)
        dir_hl.addWidget(browse_dir_btn)

        form.addRow('Layout Mode', self.layout_mode_combo)
        form.addRow('Rows', self.rows_spin)
        form.addRow('Columns', self.cols_spin)
        form.addRow('Panel Gap (1:1)', self.gap_px_spin)
        form.addRow('Outer Margin (1:1)', self.outer_margin_spin)
        form.addRow('Divider Color', self.divider_color_btn)
        form.addRow('Spacing (Pub)', self.spacing_spin)
        form.addRow('Background', self.bg_combo)
        form.addRow('Panel Border', self.border_spin)
        form.addRow('Label Position', self.label_pos_combo)
        form.addRow('Panel Letters', self.letters_combo)
        form.addRow('Label Font Size', self.font_spin)
        form.addRow('Scale Bar', sb_row)
        form.addRow('Scale Placement', sb_pos_row)
        form.addRow('Calibration Override', cal_row)
        form.addRow('Resolution (Pub)', self.dpi_combo)
        form.addRow('Quick Formats', fmt_row)
        form.addRow('Output Folder', dir_row)
        left.addLayout(form)

        self.match_viewer_cb = QCheckBox('Match Viewer Style (Overlay Studio)')
        self.match_viewer_cb.setChecked(self._overlay_config is not None)
        self.match_viewer_cb.setEnabled(self._overlay_config is not None)
        self.show_labels_cb = QCheckBox('Show Top-Left Labels')
        self.show_labels_cb.setChecked(
            self._overlay_config.channel_labels.visible if self._overlay_config is not None else True
        )
        self.grayscale_channels_cb = QCheckBox('Grayscale Single Panels (Keep Colored Merge)')
        self.grayscale_channels_cb.setChecked(False)
        self.grayscale_channels_cb.setVisible(len(self.layers) > 1)
        self.show_scale_cb = QCheckBox('Show Scale Bars')
        self.show_scale_cb.setChecked(
            self._overlay_config.scale_bar.visible if self._overlay_config is not None else True
        )
        self.show_rois_cb = QCheckBox('Overlay ROIs')
        self.show_rois_cb.setEnabled(bool(self.rois))
        self.show_insets_cb = QCheckBox(f'Include Pinned Insets ({len(self.insets)})')
        self.show_insets_cb.setEnabled(bool(self.insets))
        for cb in (
            self.match_viewer_cb, self.show_labels_cb, self.grayscale_channels_cb,
            self.show_scale_cb, self.show_rois_cb, self.show_insets_cb,
        ):
            left.addWidget(cb)

        # Validation warning banner (P0-2, P0-3, P1-1)
        self.validation_label = QLabel('')
        self.validation_label.setWordWrap(True)
        self.validation_label.setStyleSheet(
            'QLabel { background: #3b1d1d; color: #fecaca; border: 1px solid #ef4444; '
            'border-radius: 4px; padding: 6px; font-size: 11px; }'
        )
        self.validation_label.hide()
        left.addWidget(self.validation_label)

        exp_row = QHBoxLayout()
        self.quick_export_btn = QPushButton('Quick Export (PNG/TIFF)')
        self.quick_export_btn.setDefault(True)
        self.quick_export_btn.clicked.connect(self._on_quick_export_clicked)
        self.export_btn = QPushButton('Export Figure As…')
        self.export_btn.clicked.connect(self._export_figure)
        self.ome_btn = QPushButton('Export OME-TIFF…')
        self.ome_btn.clicked.connect(self._export_ome)
        exp_row.addWidget(self.quick_export_btn)
        exp_row.addWidget(self.export_btn)
        exp_row.addWidget(self.ome_btn)
        left.addLayout(exp_row)
        left.addStretch(1)

        left_scroll = QScrollArea(self)
        left_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        left_scroll.setWidgetResizable(True)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        left_scroll.setMinimumWidth(520)
        left_scroll.setWidget(left_wrap)
        root.addWidget(left_scroll, 2)

        # Right column: live WYSIWYG preview + output dimensions info
        right = QVBoxLayout()
        self.preview_info_label = QLabel('')
        self.preview_info_label.setStyleSheet('font-size: 11px; color: #9aa0a6;')
        right.addWidget(self.preview_info_label)
        self.preview_label = QLabel('Preview')
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setMinimumSize(460, 440)
        self.preview_label.setStyleSheet('background: #14171d; border: 1px solid #444;')
        right.addWidget(self.preview_label, 1)
        refresh_btn = QPushButton('Update Preview')
        refresh_btn.clicked.connect(self._update_preview)
        right.addWidget(refresh_btn, alignment=Qt.AlignmentFlag.AlignRight)
        root.addLayout(right, 3)

        self._refresh_preset_combo()
        self._rebuild_panel_table(selected_row=0 if self._entries else None)
        self._sync_layout_mode_controls()

        self.apply_preset_btn.clicked.connect(self._on_load_selected_preset)
        self.save_preset_btn.clicked.connect(self._on_save_preset)
        self.del_preset_btn.clicked.connect(self._on_delete_preset)
        self.layout_mode_combo.currentIndexChanged.connect(self._on_layout_mode_changed)
        for w in (
            self.rows_spin, self.cols_spin, self.gap_px_spin, self.outer_margin_spin,
            self.spacing_spin, self.border_spin, self.scale_spin, self.font_spin,
            self.manual_px_x_spin, self.manual_px_y_spin,
        ):
            w.valueChanged.connect(self._update_preview)
        for w in (
            self.bg_combo, self.label_pos_combo, self.letters_combo,
            self.scale_unit_combo, self.scale_orient_combo, self.scale_pos_combo, self.scale_scope_combo,
        ):
            w.currentIndexChanged.connect(self._on_style_combo_changed)
        for cb in (
            self.match_viewer_cb, self.show_labels_cb,
            self.show_scale_cb, self.show_rois_cb, self.show_insets_cb,
        ):
            cb.toggled.connect(self._update_preview)
        self.grayscale_channels_cb.toggled.connect(self._on_style_combo_changed)
        if initial_preset is not None:
            resolved_preset = initial_preset
            if isinstance(initial_preset, str):
                resolved_preset = (
                    BUILTIN_MONTAGE_PRESETS.get(initial_preset)
                    or load_montage_presets(self._preset_store_path).get(initial_preset)
                )
            if isinstance(resolved_preset, MontagePreset):
                self._refresh_preset_combo(select_name=resolved_preset.name)
                self.apply_preset(resolved_preset, interactive_confirm=False)
            else:
                self._update_preview()
        else:
            self._update_preview()

    def selected_preset_name(self) -> str | None:
        data = self.preset_combo.currentData()
        return str(data) if data else None

    def closeEvent(self, event):
        self._render_cache.clear()
        super().closeEvent(event)

    def _on_unresolved_axis_changed(self, key: str, value: int):
        self._axis_indices[key] = int(value)
        self._sync_brightness_editor()
        self._update_preview()

    def _style_divider_button(self):
        lum = QColor(self._divider_color).lightness()
        fg = '#111111' if lum >= 145 else '#ffffff'
        self.divider_color_btn.setText(self._divider_color)
        self.divider_color_btn.setStyleSheet(
            f'QPushButton {{ background: {self._divider_color}; color: {fg}; border: 1px solid #666; border-radius: 3px; }}'
        )

    def _pick_divider_color(self):
        chosen = QColorDialog.getColor(QColor(self._divider_color), self, 'Panel Divider Color')
        if chosen.isValid():
            self._divider_color = chosen.name().lower()
            self._style_divider_button()
            self._update_preview()

    def _browse_output_dir(self):
        chosen = QFileDialog.getExistingDirectory(self, 'Choose Export Output Folder', self.output_dir_edit.text())
        if chosen:
            self.output_dir_edit.setText(chosen)

    def _manual_calibration_override(self) -> tuple[float | None, float | None] | None:
        x_val = float(self.manual_px_x_spin.value())
        y_val = float(self.manual_px_y_spin.value())
        if x_val <= 0 and y_val <= 0:
            return None
        px = x_val if x_val > 0 else y_val
        py = y_val if y_val > 0 else px
        return (py, px)

    def _sync_layout_mode_controls(self):
        is_1to1 = (self.layout_mode_combo.currentData() == 'original_1to1')
        self.gap_px_spin.setEnabled(is_1to1)
        self.outer_margin_spin.setEnabled(is_1to1)
        self.divider_color_btn.setEnabled(is_1to1)
        self.spacing_spin.setEnabled(not is_1to1)
        self.dpi_combo.setEnabled(not is_1to1)

    def _on_layout_mode_changed(self):
        self._sync_layout_mode_controls()
        self._update_preview()

    def _effective_entry_color(self, entry: _ExportPanelEntry) -> str:
        bg = self.bg_combo.currentData() or '#000000'
        if entry.custom_label_color:
            return entry.custom_label_color
        if entry.is_merge:
            return '#ffffff' if str(bg).lower() in ('#000000', 'black') else '#111111'
        if self.grayscale_channels_cb.isChecked():
            return '#ffffff' if str(bg).lower() in ('#000000', 'black') else '#111111'
        if entry.colormap is entry.default_colormap and entry.default_color_hex:
            if str(bg).lower() in ('#000000', 'black'):
                return entry.default_color_hex
        if entry.colormap is not None:
            return colormap_label_hex(entry.colormap, bg_color=bg)
        return entry.default_color_hex

    def _style_color_button(self, btn: QPushButton, entry: _ExportPanelEntry):
        col = self._effective_entry_color(entry)
        is_custom = entry.custom_label_color is not None
        lum = QColor(col).lightness()
        fg = '#111111' if lum >= 145 else '#ffffff'
        btn.setText('Custom' if is_custom else 'Auto')
        btn.setToolTip(
            f'Label color: {col} ({"Custom" if is_custom else "Auto from pseudocolor"})\n'
            'Left-click to choose color; right-click to reset to Auto.'
        )
        btn.setStyleSheet(
            f'QPushButton {{ background: {col}; color: {fg}; border: 1px solid #666; '
            f'border-radius: 3px; padding: 1px 4px; font-size: 11px; }}'
        )

    def _rebuild_panel_table(self, selected_row: int | None = None):
        self._rebuilding_table = True
        try:
            self.panel_table.setRowCount(len(self._entries))
            for row, entry in enumerate(self._entries):
                self.panel_table.setRowHeight(row, 28)
                # Col 0: Show Panel checkbox (independent of Merge!)
                show_item = QTableWidgetItem('')
                show_item.setFlags(
                    Qt.ItemFlag.ItemIsEnabled
                    | Qt.ItemFlag.ItemIsSelectable
                    | Qt.ItemFlag.ItemIsUserCheckable
                )
                show_item.setCheckState(Qt.CheckState.Checked if entry.show_panel else Qt.CheckState.Unchecked)
                show_item.setToolTip('Show this panel in the exported figure')
                self.panel_table.setItem(row, 0, show_item)

                # Col 1: Include in Merge checkbox (channels only, independent of Show Panel!)
                merge_item = QTableWidgetItem('—' if entry.is_merge else '')
                if entry.is_merge:
                    merge_item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                    merge_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                else:
                    merge_item.setFlags(
                        Qt.ItemFlag.ItemIsEnabled
                        | Qt.ItemFlag.ItemIsSelectable
                        | Qt.ItemFlag.ItemIsUserCheckable
                    )
                    merge_item.setCheckState(Qt.CheckState.Checked if entry.include_in_merge else Qt.CheckState.Unchecked)
                    merge_item.setToolTip('Include this channel in the Merge composite')
                self.panel_table.setItem(row, 1, merge_item)

                # Col 2: Read-only source channel name
                ch_item = QTableWidgetItem(entry.source_name)
                ch_item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                self.panel_table.setItem(row, 2, ch_item)

                # Col 3: Directly editable top-left label
                lbl_edit = QLineEdit(entry.label, self.panel_table)
                lbl_edit.setPlaceholderText('(hidden)')
                lbl_edit.setToolTip('Top-left label rendered on this panel (leave empty to hide)')
                lbl_edit.textChanged.connect(lambda text, e=entry: self._on_label_edited(e, text))
                self.panel_table.setCellWidget(row, 3, lbl_edit)

                # Col 4: Per-channel pseudocolor (colormap) dropdown with swatch ramp
                if entry.is_merge:
                    m_lbl = QLabel('Follow Channels', self.panel_table)
                    m_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
                    m_lbl.setStyleSheet('color: #9aa0a6; font-size: 11px;')
                    self.panel_table.setCellWidget(row, 4, m_lbl)
                elif entry.is_rgb:
                    r_lbl = QLabel('RGB', self.panel_table)
                    r_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
                    r_lbl.setStyleSheet('color: #9aa0a6; font-size: 11px;')
                    self.panel_table.setCellWidget(row, 4, r_lbl)
                else:
                    combo = QComboBox(self.panel_table)
                    combo.setIconSize(QSize(36, 12))
                    combo.setToolTip('Pseudocolor (LUT / Colormap) used when exporting this channel')
                    orig_name = str(getattr(entry.default_colormap, 'name', '')) if entry.default_colormap is not None else ''
                    if entry.default_colormap is not None and orig_name not in self._available_cmaps:
                        combo.addItem(
                            _colormap_swatch_icon(entry.default_colormap),
                            orig_name or 'Current',
                            entry.default_colormap,
                        )
                    for name in self._available_cmaps:
                        combo.addItem(self._cmap_icons.get(name, QIcon()), name, name)
                    combo.addItem('Custom Color…', '__custom__')
                    sel_idx = 0
                    cur_name = (
                        entry.colormap if isinstance(entry.colormap, str)
                        else str(getattr(entry.colormap, 'name', ''))
                    )
                    matched = False
                    for idx in range(combo.count() - 1):
                        data = combo.itemData(idx)
                        if (isinstance(data, str) and data == cur_name) or (data is entry.colormap):
                            sel_idx = idx
                            matched = True
                            break
                    if not matched and isinstance(entry.colormap, Colormap):
                        ins_idx = combo.count() - 1
                        combo.insertItem(
                            ins_idx,
                            _colormap_swatch_icon(entry.colormap),
                            cur_name or 'Custom',
                            entry.colormap,
                        )
                        sel_idx = ins_idx
                    combo.setCurrentIndex(sel_idx)
                    combo.setProperty('_prev_idx', sel_idx)
                    combo.currentIndexChanged.connect(
                        lambda _i, c=combo, e=entry, r=row: self._on_colormap_changed(e, c, r)
                    )
                    self.panel_table.setCellWidget(row, 4, combo)

                # Col 5: Clickable label color button (right-click resets to Auto)
                col_btn = QPushButton(self.panel_table)
                col_btn.setFixedHeight(22)
                col_btn.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
                self._style_color_button(col_btn, entry)
                col_btn.clicked.connect(lambda _c=False, e=entry, b=col_btn: self._pick_label_color(e, b))
                col_btn.customContextMenuRequested.connect(
                    lambda _pt, e=entry, b=col_btn: self._clear_label_color(e, b)
                )
                self.panel_table.setCellWidget(row, 5, col_btn)

            if selected_row is not None and 0 <= selected_row < len(self._entries):
                self.panel_table.selectRow(selected_row)
        finally:
            self._rebuilding_table = False
        self._sync_brightness_editor()

    def _refresh_color_buttons(self):
        for row, entry in enumerate(self._entries):
            btn = self.panel_table.cellWidget(row, 5)
            if isinstance(btn, QPushButton):
                self._style_color_button(btn, entry)

    def _sync_brightness_editor(self):
        row = self.panel_table.currentRow()
        if not (0 <= row < len(self._entries)):
            self.brightness_widget.set_entry(None, None)
            return
        entry = self._entries[row]
        if entry.is_merge or entry.layer is None:
            self.brightness_widget.set_entry(entry, None)
            return
        step_ov = self._layer_steps.get(entry.layer) if entry.layer in self._layer_steps else self._layer_steps.get(id(entry.layer))
        plane = extract_2d_plane(
            entry.layer,
            t_index=self._current_t,
            z_index=self._current_z,
            axis_indices=self._axis_indices,
            step_override=step_ov,
            dims=self._dims,
        )
        self.brightness_widget.set_entry(entry, plane, accent=self._effective_entry_color(entry))

    def _on_brightness_edited(self):
        if not self._rebuilding_table:
            self._preview_timer.start()

    def _on_panel_item_changed(self, item: QTableWidgetItem):
        if self._rebuilding_table:
            return
        row = item.row()
        if not (0 <= row < len(self._entries)):
            return
        if item.column() == 0:
            self._entries[row].show_panel = (item.checkState() == Qt.CheckState.Checked)
            self._update_preview()
        elif item.column() == 1 and not self._entries[row].is_merge:
            self._entries[row].include_in_merge = (item.checkState() == Qt.CheckState.Checked)
            self._update_preview()

    def _on_row_drag_moved(self, src_row: int, dst_row: int):
        if 0 <= src_row < len(self._entries) and 0 <= dst_row < len(self._entries) and src_row != dst_row:
            entry = self._entries.pop(src_row)
            self._entries.insert(dst_row, entry)
            self._rebuild_panel_table(selected_row=dst_row)
            self._update_preview()

    def _on_label_edited(self, entry: _ExportPanelEntry, text: str):
        entry.label = text
        if not self._rebuilding_table:
            self._preview_timer.start()

    def _on_colormap_changed(self, entry: _ExportPanelEntry, combo: QComboBox, row: int):
        data = combo.currentData()
        if data == '__custom__':
            cur_hex = colormap_label_hex(entry.colormap, bg_color='#000000') if entry.colormap is not None else '#00ffff'
            chosen = QColorDialog.getColor(QColor(cur_hex), self, f'Custom Pseudocolor — {entry.source_name}')
            if not chosen.isValid():
                prev = combo.property('_prev_idx')
                if isinstance(prev, int) and 0 <= prev < combo.count() - 1:
                    combo.blockSignals(True)
                    combo.setCurrentIndex(prev)
                    combo.blockSignals(False)
                return
            hex_col = chosen.name().lower()
            cmap = Colormap(
                [[0.0, 0.0, 0.0, 1.0], [chosen.redF(), chosen.greenF(), chosen.blueF(), 1.0]],
                name=f'custom_{hex_col}',
            )
            ins_idx = combo.count() - 1
            combo.blockSignals(True)
            combo.insertItem(ins_idx, _colormap_swatch_icon(cmap), f'Custom ({hex_col})', cmap)
            combo.setCurrentIndex(ins_idx)
            combo.blockSignals(False)
            data = cmap
        combo.setProperty('_prev_idx', combo.currentIndex())
        entry.colormap = data
        btn = self.panel_table.cellWidget(row, 5)
        if isinstance(btn, QPushButton):
            self._style_color_button(btn, entry)
        if not self._rebuilding_table:
            self._update_preview()

    def _pick_label_color(self, entry: _ExportPanelEntry, btn: QPushButton):
        cur = QColor(self._effective_entry_color(entry))
        chosen = QColorDialog.getColor(cur, self, f'Label Color — {entry.source_name}')
        if not chosen.isValid():
            return
        entry.custom_label_color = chosen.name().lower()
        self._style_color_button(btn, entry)
        self._update_preview()

    def _clear_label_color(self, entry: _ExportPanelEntry, btn: QPushButton):
        entry.custom_label_color = None
        self._style_color_button(btn, entry)
        self._update_preview()

    def _on_style_combo_changed(self):
        self._refresh_color_buttons()
        self._update_preview()

    def _reset_panels(self):
        for entry in self._entries:
            entry.show_panel = True
            if not entry.is_merge:
                entry.include_in_merge = True
            entry.label = entry.default_label
            entry.colormap = entry.default_colormap
            entry.custom_label_color = None
            entry.contrast_limits = entry.default_contrast_limits
            entry.gamma = entry.default_gamma
            entry.opacity = entry.default_opacity
        self._rebuild_panel_table(self.panel_table.currentRow())
        self._update_preview()

    # -- Programmatic setters (UI + testing API) --

    def set_panel_visible(self, row: int, visible: bool):
        if 0 <= row < len(self._entries):
            self._entries[row].show_panel = bool(visible)
            item = self.panel_table.item(row, 0)
            if item is not None:
                self._rebuilding_table = True
                item.setCheckState(Qt.CheckState.Checked if visible else Qt.CheckState.Unchecked)
                self._rebuilding_table = False
            self._update_preview()

    def set_channel_in_merge(self, row: int, included: bool):
        if 0 <= row < len(self._entries) and not self._entries[row].is_merge:
            self._entries[row].include_in_merge = bool(included)
            item = self.panel_table.item(row, 1)
            if item is not None:
                self._rebuilding_table = True
                item.setCheckState(Qt.CheckState.Checked if included else Qt.CheckState.Unchecked)
                self._rebuilding_table = False
            self._update_preview()

    def set_panel_label(self, row: int, text: str):
        """Programmatically set a panel's top-left label text."""
        if 0 <= row < len(self._entries):
            self._entries[row].label = str(text)
            edit = self.panel_table.cellWidget(row, 3)
            if isinstance(edit, QLineEdit):
                edit.blockSignals(True)
                edit.setText(str(text))
                edit.blockSignals(False)
            self._update_preview()

    def set_panel_colormap(self, row: int, colormap_name: str):
        """Programmatically select a channel panel's pseudocolor (colormap)."""
        if 0 <= row < len(self._entries):
            combo = self.panel_table.cellWidget(row, 4)
            if isinstance(combo, QComboBox):
                idx = combo.findData(colormap_name)
                if idx < 0:
                    idx = combo.findText(colormap_name)
                if idx >= 0:
                    combo.setCurrentIndex(idx)
                    return
            self._entries[row].colormap = colormap_name
            self._refresh_color_buttons()
            self._update_preview()

    def set_panel_label_color(self, row: int, color_hex: str | None):
        """Programmatically set or reset (None) a panel's top-left label color."""
        if 0 <= row < len(self._entries):
            self._entries[row].custom_label_color = str(color_hex) if color_hex else None
            self._refresh_color_buttons()
            self._update_preview()

    def set_channel_brightness(
        self,
        row: int,
        *,
        contrast_limits: tuple[float, float] | None = None,
        gamma: float | None = None,
        opacity: float | None = None,
    ):
        """Programmatically adjust a channel's export-only brightness/contrast/gamma/opacity."""
        if 0 <= row < len(self._entries) and not self._entries[row].is_merge:
            entry = self._entries[row]
            if contrast_limits is not None:
                entry.contrast_limits = (float(contrast_limits[0]), float(contrast_limits[1]))
            if gamma is not None:
                entry.gamma = float(gamma)
            if opacity is not None:
                entry.opacity = float(opacity)
            if self.panel_table.currentRow() == row:
                self._sync_brightness_editor()
            self._update_preview()

    def _move_item(self, delta: int):
        row = self.panel_table.currentRow()
        new_row = row + delta
        if 0 <= row < len(self._entries) and 0 <= new_row < len(self._entries):
            entry = self._entries.pop(row)
            self._entries.insert(new_row, entry)
            self._rebuild_panel_table(selected_row=new_row)
            self._update_preview()

    # -- Preset Management (P1-3) --

    def _refresh_preset_combo(self, select_name: str | None = None):
        self.preset_combo.blockSignals(True)
        try:
            self.preset_combo.clear()
            for name in BUILTIN_MONTAGE_PRESETS:
                self.preset_combo.addItem(f'{name} (Built-in)', name)
            user_presets = load_montage_presets(self._preset_store_path)
            for name in sorted(user_presets):
                if name not in BUILTIN_MONTAGE_PRESETS:
                    self.preset_combo.addItem(name, name)
            if select_name:
                idx = self.preset_combo.findData(select_name)
                if idx >= 0:
                    self.preset_combo.setCurrentIndex(idx)
        finally:
            self.preset_combo.blockSignals(False)

    def current_preset(self, name: str = 'Custom') -> MontagePreset:
        layer_idx = {id(l): i for i, l in enumerate(self.layers)}
        entries_payload = []
        for e in self._entries:
            entries_payload.append({
                'kind': e.kind,
                'source_name': e.source_name,
                'channel_index': layer_idx.get(id(e.layer)) if e.layer is not None else None,
                'show_panel': bool(e.show_panel),
                'include_in_merge': bool(e.include_in_merge),
                'label': e.label,
                'colormap': serialize_colormap(e.colormap) if not e.is_merge else None,
                'custom_label_color': e.custom_label_color,
                'contrast_limits': list(e.contrast_limits) if not e.is_merge else None,
                'gamma': float(e.gamma),
                'opacity': float(e.opacity),
            })
        placement, position = self.label_pos_combo.currentData() or ('inside', 'top_left')
        fmts = []
        if self.fmt_png_cb.isChecked():
            fmts.append('png')
        if self.fmt_tif_cb.isChecked():
            fmts.append('tif')
        if not fmts:
            fmts = ['png']
        return MontagePreset(
            name=name,
            layout_mode=str(self.layout_mode_combo.currentData() or 'original_1to1'),
            rows=int(self.rows_spin.value()),
            cols=int(self.cols_spin.value()),
            gap_px=int(self.gap_px_spin.value()),
            outer_margin_px=int(self.outer_margin_spin.value()),
            divider_color=self._divider_color,
            spacing=float(self.spacing_spin.value()),
            bg_color=str(self.bg_combo.currentData() or '#000000'),
            border_width=float(self.border_spin.value()),
            panel_entries=entries_payload,
            intensity_mode=str(self.intensity_mode_combo.currentData() or 'follow_layer'),
            grayscale_channels=bool(self.grayscale_channels_cb.isChecked()),
            show_labels=bool(self.show_labels_cb.isChecked()),
            label_placement=str(placement),
            label_position=str(position),
            label_font_size=float(self.font_spin.value()),
            panel_letters=str(self.letters_combo.currentData() or 'none'),
            show_scale_bar=bool(self.show_scale_cb.isChecked()),
            scale_bar_length=float(self.scale_spin.value()),
            scale_bar_unit=str(self.scale_unit_combo.currentData() or 'µm'),
            scale_bar_orientation=str(self.scale_orient_combo.currentData() or 'horizontal'),
            scale_bar_position=str(self.scale_pos_combo.currentData() or 'bottom_right'),
            scale_bar_scope=str(self.scale_scope_combo.currentData() or 'all'),
            match_viewer=bool(self.match_viewer_cb.isChecked()),
            output_formats=fmts,
            output_dir=self.output_dir_edit.text().strip(),
            dpi=int(self.dpi_combo.currentData() or 300),
        )

    def apply_preset(self, preset: MontagePreset, *, interactive_confirm: bool = True, explicit_mapping: dict[int, int] | None = None):
        if explicit_mapping is None and interactive_confirm and preset_needs_channel_confirmation(preset, self.layers):
            dlg = ChannelMappingConfirmDialog(preset, self.layers, parent=self)
            if dlg.exec() != QDialog.DialogCode.Accepted:
                return
            explicit_mapping = dlg.mapping()

        # Apply panel order, visibility, merge membership, labels, pseudocolors, and optional fixed LUT
        if preset.panel_entries:
            mapped_pairs = resolve_preset_channel_mapping(preset, self.layers, explicit_mapping=explicit_mapping)
            entry_to_layer = {id(pe): l for pe, l in mapped_pairs}
            by_layer = {id(e.layer): e for e in self._entries if e.layer is not None}
            merge_entry = next((e for e in self._entries if e.is_merge), None)
            new_entries: list[_ExportPanelEntry] = []
            used_ids: set[str] = set()
            use_fixed = str(preset.intensity_mode).lower() == 'fixed'

            for pe in preset.panel_entries:
                if pe.get('kind') == 'merge' and merge_entry is not None and merge_entry.panel_id not in used_ids:
                    merge_entry.show_panel = bool(pe.get('show_panel', True))
                    merge_entry.label = str(pe.get('label', merge_entry.default_label))
                    merge_entry.custom_label_color = pe.get('custom_label_color')
                    new_entries.append(merge_entry)
                    used_ids.add(merge_entry.panel_id)
                elif pe.get('kind') == 'channel':
                    layer = entry_to_layer.get(id(pe))
                    if layer is None or id(layer) not in by_layer:
                        continue
                    e = by_layer[id(layer)]
                    if e.panel_id in used_ids:
                        continue
                    e.show_panel = bool(pe.get('show_panel', True))
                    e.include_in_merge = bool(pe.get('include_in_merge', True))
                    e.label = str(pe.get('label', e.default_label))
                    if pe.get('colormap') is not None and not e.is_rgb:
                        e.colormap = resolve_export_colormap(pe['colormap'])
                    e.custom_label_color = pe.get('custom_label_color')
                    if use_fixed:
                        clims = pe.get('contrast_limits')
                        if isinstance(clims, (list, tuple)) and len(clims) == 2:
                            e.contrast_limits = (float(clims[0]), float(clims[1]))
                        if pe.get('gamma') is not None:
                            e.gamma = float(pe['gamma'])
                        if pe.get('opacity') is not None:
                            e.opacity = float(pe['opacity'])
                    else:
                        e.contrast_limits = e.default_contrast_limits
                        e.gamma = e.default_gamma
                        e.opacity = e.default_opacity
                    new_entries.append(e)
                    used_ids.add(e.panel_id)
            for e in self._entries:
                if e.panel_id not in used_ids:
                    new_entries.append(e)
            self._entries = new_entries

        # Apply layout, scale bar, and output format controls (never overwriting current file's calibration!)
        for combo, val in (
            (self.layout_mode_combo, preset.layout_mode),
            (self.bg_combo, preset.bg_color),
            (self.label_pos_combo, (preset.label_placement, preset.label_position)),
            (self.letters_combo, preset.panel_letters),
            (self.scale_unit_combo, normalize_unit_symbol(preset.scale_bar_unit)),
            (self.scale_orient_combo, preset.scale_bar_orientation),
            (self.scale_pos_combo, preset.scale_bar_position),
            (self.scale_scope_combo, preset.scale_bar_scope),
            (self.intensity_mode_combo, preset.intensity_mode),
            (self.dpi_combo, preset.dpi),
        ):
            idx = combo.findData(val)
            if idx >= 0:
                combo.blockSignals(True)
                combo.setCurrentIndex(idx)
                combo.blockSignals(False)
        shown_cnt = sum(1 for e in self._entries if e.show_panel)
        self.rows_spin.setValue(max(1, int(preset.rows)))
        self.cols_spin.setValue(int(preset.cols) if int(preset.cols) > 0 else max(1, shown_cnt))
        self.gap_px_spin.setValue(max(0, int(preset.gap_px)))
        self.outer_margin_spin.setValue(max(0, int(preset.outer_margin_px)))
        self._divider_color = str(preset.divider_color or '#aaaaaa')
        self._style_divider_button()
        self.spacing_spin.setValue(float(preset.spacing))
        self.border_spin.setValue(float(preset.border_width))
        self.font_spin.setValue(float(preset.label_font_size))
        self.scale_spin.setValue(float(preset.scale_bar_length))
        self.show_labels_cb.setChecked(bool(preset.show_labels))
        self.grayscale_channels_cb.setChecked(bool(preset.grayscale_channels))
        self.show_scale_cb.setChecked(bool(preset.show_scale_bar))
        if self._overlay_config is not None:
            self.match_viewer_cb.setChecked(bool(preset.match_viewer))
        fmts = {str(f).lower().lstrip('.') for f in (preset.output_formats or ['png', 'tif'])}
        self.fmt_png_cb.setChecked('png' in fmts)
        self.fmt_tif_cb.setChecked('tif' in fmts or 'tiff' in fmts)
        if preset.output_dir:
            self.output_dir_edit.setText(preset.output_dir)

        self._sync_layout_mode_controls()
        self._rebuild_panel_table(selected_row=0 if self._entries else None)
        self._update_preview()

    def _on_load_selected_preset(self):
        name = self.preset_combo.currentData()
        if not name:
            return
        preset = BUILTIN_MONTAGE_PRESETS.get(name) or load_montage_presets(self._preset_store_path).get(name)
        if preset is not None:
            self.apply_preset(preset, interactive_confirm=True)

    def _on_save_preset(self):
        cur_name = self.preset_combo.currentData() or 'My Montage Preset'
        if cur_name in BUILTIN_MONTAGE_PRESETS:
            cur_name = 'My Montage Preset'
        name, ok = QInputDialog.getText(self, 'Save Montage Preset', 'Preset name:', text=str(cur_name))
        if not ok or not name.strip():
            return
        clean = name.strip()
        if clean in BUILTIN_MONTAGE_PRESETS:
            QMessageBox.warning(self, 'Reserved Name', 'Choose a custom name other than a built-in preset.')
            return
        save_montage_preset(self.current_preset(clean), self._preset_store_path)
        self._refresh_preset_combo(select_name=clean)

    def _on_delete_preset(self):
        name = self.preset_combo.currentData()
        if not name or name in BUILTIN_MONTAGE_PRESETS:
            QMessageBox.information(self, 'Cannot Delete', 'Built-in presets cannot be deleted.')
            return
        if delete_montage_preset(name, self._preset_store_path):
            self._refresh_preset_combo()

    # -- Build Specs & Validation (P0-1..4, P1-1..2) --

    def _collect_export_specs(self) -> tuple[list[FigurePanelSpec], list, dict[object, dict]]:
        specs: list[FigurePanelSpec] = []
        merge_layers: list = []
        channel_overrides: dict[object, dict] = {}
        for entry in self._entries:
            eff_col = self._effective_entry_color(entry)
            if not entry.is_merge and entry.layer is not None:
                channel_overrides[entry.layer] = {
                    'colormap': entry.colormap if not entry.is_rgb else None,
                    'contrast_limits': entry.contrast_limits,
                    'gamma': entry.gamma,
                    'opacity': entry.opacity,
                }
                if entry.include_in_merge:
                    merge_layers.append(entry.layer)
            if entry.show_panel:
                specs.append(FigurePanelSpec(
                    kind=entry.kind,
                    panel_id=entry.panel_id,
                    source_name=entry.source_name,
                    label=entry.label,
                    color_hex=eff_col,
                    layer=entry.layer,
                    colormap=(entry.colormap if (not entry.is_merge and not entry.is_rgb) else None),
                    contrast_limits=(entry.contrast_limits if not entry.is_merge else None),
                    gamma=(entry.gamma if not entry.is_merge else None),
                    opacity=(entry.opacity if not entry.is_merge else None),
                    custom_label_color=eff_col,
                ))
        return specs, merge_layers, channel_overrides

    def _effective_overlay_config(self) -> OverlayConfig | None:
        if self._overlay_config is None or not self.match_viewer_cb.isChecked():
            return None
        bg = self.bg_combo.currentData() or '#000000'
        placement, position = self.label_pos_combo.currentData() or ('inside', 'top_left')
        eff_cfg = self._overlay_config.clone()
        eff_cfg.panel_borders.canvas_bg = bg
        eff_cfg.channel_labels.visible = self.show_labels_cb.isChecked()
        eff_cfg.channel_labels.font_size = float(self.font_spin.value())
        eff_cfg.channel_labels.placement = placement
        eff_cfg.channel_labels.position = position
        return eff_cfg

    def _build_montage_rgb(self) -> tuple[np.ndarray, Montage1to1Layout, dict]:
        specs, merge_layers, channel_overrides = self._collect_export_specs()
        bg = self.bg_combo.currentData() or '#000000'
        border_col = '#ffffff' if str(bg).lower() in ('#000000', 'black') else '#222222'
        placement, position = self.label_pos_combo.currentData() or ('inside', 'top_left')
        return render_publication_montage_rgb(
            self.layers,
            panel_specs=specs,
            merge_layers=merge_layers,
            rows=self.rows_spin.value(),
            cols=self.cols_spin.value(),
            gap_px=self.gap_px_spin.value(),
            outer_margin_px=self.outer_margin_spin.value(),
            bg_color=bg,
            divider_color=self._divider_color,
            border_width=self.border_spin.value(),
            border_color=border_col,
            t_index=self._current_t,
            z_index=self._current_z,
            axis_indices=self._axis_indices,
            layer_steps=self._layer_steps,
            dims=self._dims,
            show_labels=self.show_labels_cb.isChecked(),
            label_font_size=self.font_spin.value(),
            label_placement=placement,
            label_position=position,
            panel_letters=self.letters_combo.currentData(),
            show_scale_bar=self.show_scale_cb.isChecked(),
            scale_bar_length=self.scale_spin.value(),
            scale_bar_unit=self.scale_unit_combo.currentData(),
            scale_bar_orientation=self.scale_orient_combo.currentData(),
            scale_bar_position=self.scale_pos_combo.currentData(),
            scale_bar_scope=self.scale_scope_combo.currentData(),
            manual_calibration_um=self._manual_calibration_override(),
            rois=self.rois,
            show_rois=self.show_rois_cb.isChecked(),
            insets=self.insets,
            show_insets=self.show_insets_cb.isChecked(),
            overlay_config=self._effective_overlay_config(),
            match_viewer=self.match_viewer_cb.isChecked(),
            frame_time_s=self._current_time_s,
            total_frames=self._total_frames,
            grayscale_channels=self.grayscale_channels_cb.isChecked(),
            channel_overrides=channel_overrides,
            render_cache=self._render_cache,
            strict_scale_bar=True,
        )

    def _build_figure(self, dpi: int = 120) -> Figure:
        specs, merge_layers, channel_overrides = self._collect_export_specs()
        bg = self.bg_combo.currentData() or '#000000'
        border = '#ffffff' if str(bg).lower() in ('#000000', 'black') else '#222222'
        placement, position = self.label_pos_combo.currentData() or ('inside', 'top_left')
        return compose_publication_figure(
            self.layers,
            panel_specs=specs,
            rows=self.rows_spin.value(),
            cols=self.cols_spin.value(),
            t_index=self._current_t,
            z_index=self._current_z,
            axis_indices=self._axis_indices,
            layer_steps=self._layer_steps,
            dims=self._dims,
            bg_color=bg,
            border_color=border,
            border_width=self.border_spin.value(),
            spacing=self.spacing_spin.value(),
            show_labels=self.show_labels_cb.isChecked(),
            label_font_size=self.font_spin.value(),
            panel_letters=self.letters_combo.currentData(),
            show_scale_bar=self.show_scale_cb.isChecked(),
            scale_bar_um=self.scale_spin.value(),
            scale_bar_unit=self.scale_unit_combo.currentData(),
            scale_bar_orientation=self.scale_orient_combo.currentData(),
            scale_bar_position=self.scale_pos_combo.currentData(),
            scale_bar_scope=self.scale_scope_combo.currentData(),
            manual_calibration_um=self._manual_calibration_override(),
            rois=self.rois,
            show_rois=self.show_rois_cb.isChecked(),
            insets=self.insets,
            show_insets=self.show_insets_cb.isChecked(),
            dpi=dpi,
            overlay_config=self._effective_overlay_config(),
            match_viewer=self.match_viewer_cb.isChecked(),
            frame_time_s=self._current_time_s,
            total_frames=self._total_frames,
            channel_overrides=channel_overrides,
            merge_layers=merge_layers,
            grayscale_channels=self.grayscale_channels_cb.isChecked(),
            label_placement=placement,
            label_position=position,
            render_cache=self._render_cache,
            strict_scale_bar=True,
        )

    def _set_validation_error(self, message: str | None):
        if message:
            self.validation_label.setText(message)
            self.validation_label.show()
            self.quick_export_btn.setEnabled(False)
            self.export_btn.setEnabled(False)
        else:
            self.validation_label.clear()
            self.validation_label.hide()
            self.quick_export_btn.setEnabled(True)
            self.export_btn.setEnabled(True)

    def _update_preview(self):
        if not self.layers:
            self._set_validation_error('No image layers loaded.')
            return
        try:
            is_1to1 = (self.layout_mode_combo.currentData() == 'original_1to1')
            if is_1to1:
                rgb, layout, _meta = self._build_montage_rgb()
                h, w, _ = rgb.shape
                qimg = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
                self.preview_info_label.setText(
                    f'Original 1:1 Output: {w} × {h} px  ({len(layout.panels)} panel(s), gap {layout.gap_px} px)'
                )
            else:
                fig = self._build_figure(dpi=96)
                canvas = FigureCanvasAgg(fig)
                canvas.draw()
                rgba = np.ascontiguousarray(canvas.buffer_rgba())
                h, w, _ = rgba.shape
                qimg = QImage(rgba.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()
                self.preview_info_label.setText(
                    f'Publication Layout Preview ({self.dpi_combo.currentText()} vector/raster export)'
                )
            self._set_validation_error(None)
            pix = QPixmap.fromImage(qimg).scaled(
                max(200, self.preview_label.width() - 8),
                max(200, self.preview_label.height() - 8),
                Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation,
            )
            self.preview_label.setPixmap(pix)
        except (MergeCompatibilityError, CalibrationMissingError, ScaleBarRangeError, ValueError) as exc:
            self._set_validation_error(str(exc))
            self.preview_info_label.setText('Export paused — resolve the issue on the left panel.')
            self.preview_label.setPixmap(QPixmap())
            self.preview_label.setText(str(exc))

    def export_quick_montage(self, output_dir: str | Path | None = None, stem: str | None = None) -> list[Path]:
        """Directly export current montage to PNG and/or TIFF using auto-numbered filenames (P1-2, P1-3)."""
        out_dir = Path(output_dir or self.output_dir_edit.text().strip() or self._default_output_dir or Path.cwd())
        fmts = []
        if self.fmt_png_cb.isChecked():
            fmts.append('png')
        if self.fmt_tif_cb.isChecked():
            fmts.append('tif')
        if not fmts:
            fmts = ['png']
        base_stem = stem or self._default_stem
        if self.layout_mode_combo.currentData() == 'original_1to1':
            rgb, _layout, _meta = self._build_montage_rgb()
            paths = save_montage_outputs(rgb, out_dir, base_stem, fmts, auto_number=True)
        else:
            dpi = int(self.dpi_combo.currentData() or 300)
            fig = self._build_figure(dpi=dpi)
            paths = unique_output_paths(out_dir, base_stem, fmts, auto_number=True)
            for p in paths:
                save_publication_figure(fig, p, dpi=dpi)
        self._last_exported_paths = list(paths)
        return paths

    def _on_quick_export_clicked(self):
        out_dir = self.output_dir_edit.text().strip() or self._default_output_dir
        if not out_dir:
            out_dir = QFileDialog.getExistingDirectory(self, 'Choose Export Output Folder')
            if not out_dir:
                return
            self.output_dir_edit.setText(out_dir)
        try:
            paths = self.export_quick_montage(out_dir)
            QMessageBox.information(
                self, 'Montage Exported',
                'Saved:\n' + '\n'.join(str(p) for p in paths),
            )
        except Exception as exc:
            QMessageBox.warning(self, 'Montage Export Failed', str(exc))

    def _export_figure(self):
        is_1to1 = (self.layout_mode_combo.currentData() == 'original_1to1')
        default_name = f'{self._default_stem}.png' if is_1to1 else f'{self._default_stem}.pdf'
        filt = (
            'PNG + TIFF Together (*.png);;PNG Image (*.png);;TIFF Image (*.tif);;PDF Vector+Raster (*.pdf);;SVG Vector+Raster (*.svg)'
            if is_1to1
            else 'PDF Vector+Raster (*.pdf);;SVG Vector+Raster (*.svg);;PNG + TIFF Together (*.png);;PNG Image (*.png);;TIFF Image (*.tif)'
        )
        path, selected_filter = QFileDialog.getSaveFileName(self, 'Export Publication Figure', default_name, filt)
        if not path:
            return
        try:
            out_path = Path(path)
            ext = out_path.suffix.lower()
            saved: list[Path] = []
            if 'PNG + TIFF Together' in selected_filter:
                png_p = out_path.with_suffix('.png')
                tif_p = out_path.with_suffix('.tif')
                if is_1to1:
                    rgb, _layout, _meta = self._build_montage_rgb()
                    saved.append(save_montage_rgb_image(rgb, png_p))
                    saved.append(save_montage_rgb_image(rgb, tif_p))
                else:
                    dpi = int(self.dpi_combo.currentData() or 300)
                    fig = self._build_figure(dpi=dpi)
                    save_publication_figure(fig, png_p, dpi=dpi)
                    save_publication_figure(fig, tif_p, dpi=dpi)
                    saved.extend([png_p, tif_p])
            elif is_1to1 and ext in ('.png', '.tif', '.tiff'):
                rgb, _layout, _meta = self._build_montage_rgb()
                saved.append(save_montage_rgb_image(rgb, out_path))
            else:
                dpi = int(self.dpi_combo.currentData() or 300)
                fig = self._build_figure(dpi=dpi)
                save_publication_figure(fig, out_path, dpi=dpi)
                saved.append(out_path)
            self._last_exported_paths = list(saved)
            QMessageBox.information(self, 'Figure Exported', 'Saved figure to:\n' + '\n'.join(str(p) for p in saved))
        except Exception as exc:
            QMessageBox.warning(self, 'Figure Export Failed', str(exc))

    def _export_ome(self):
        path, _ = QFileDialog.getSaveFileName(self, 'Export OME-TIFF', 'image.ome.tif', 'OME-TIFF (*.ome.tif *.tif)')
        if not path:
            return
        try:
            export_ome_tiff(path, self.layers)
            QMessageBox.information(self, 'OME-TIFF Exported', f'Saved calibrated OME-TIFF to:\n{path}')
        except Exception as exc:
            QMessageBox.warning(self, 'OME-TIFF Export Failed', str(exc))


# ---------------------------------------------------------------------------
# Section VIII.3: Video Export (Pixel-Exact High-Speed MP4 / MKV / GIF Engine)
# ---------------------------------------------------------------------------

from ._video_export import (
    CropRegion,
    EncodingConfig,
    ExportStats,
    ResolutionSpec,
    VideoExportSnapshot,
    build_video_export_snapshot,
    compute_frame_quality_metrics,
    compute_video_layout,
    crop_from_roi_bounds,
    crop_from_viewer_camera,
    decode_video_frames_ffmpeg,
    estimate_output_size_mb,
    render_single_preview_frame,
    resolve_and_probe_encoder,
    run_video_export_snapshot,
)
from ._video_export_dialog import (
    BatchVideoExportDialog,
    TestExportCompareDialog,
    VideoExportDialog,
)


def render_video_frame(
    layers: list,
    frame_idx: int,
    *,
    z_index: int | None = None,
    layout_mode: str = 'merge',     # 'merge' | 'tiled' | 'channels_side_by_side' | 'channel_id:<id>' | channel_name
    show_timestamp: bool = True,
    time_value: float | None = None,
    time_unit: str | None = None,
    speed_label: str = '',
    show_scale_bar: bool = True,
    show_frame_counter: bool = False,
    show_channel_labels: bool | None = None,
    show_panel_borders: bool | None = None,
    rois: list | None = None,
    show_rois: bool = False,
    trace_snapshot: dict | None = None,
    trace_mode: str = 'full',
    trace_height: int = 0,
    dpi: int = 110,                 # retained for API compatibility; layout is pixel-exact 1:1
    overlay_config: OverlayConfig | None = None,
    match_viewer: bool = True,
    total_frames: int | None = None,
    crop: CropRegion | None = None,
    resolution: ResolutionSpec | None = None,
    encoding: EncodingConfig | None = None,
    panel_spacing: int | None = None,
    outer_margin: int = 0,
    explicit_channel_id: int | None = None,
) -> np.ndarray:
    """Render one pixel-exact composited RGB video frame using the unified high-speed video engine."""
    del dpi  # Video layout is driven strictly by output pixels (Original 1:1 default)
    snap = build_video_export_snapshot(
        layers,
        start_frame=int(frame_idx),
        end_frame=int(frame_idx),
        step=1,
        fps=10.0,
        z_index=z_index,
        layout_mode=layout_mode,
        explicit_channel_id=explicit_channel_id,
        crop=crop,
        resolution=resolution,
        encoding=encoding,
        panel_spacing=panel_spacing,
        outer_margin=outer_margin,
        show_timestamp=show_timestamp,
        show_speed=bool(speed_label),
        show_frame_counter=show_frame_counter,
        show_scale_bar=show_scale_bar,
        show_channel_labels=show_channel_labels,
        show_panel_borders=show_panel_borders,
        rois=rois,
        show_rois=show_rois,
        trace_snapshot=trace_snapshot,
        trace_mode=trace_mode,
        trace_height=trace_height,
        overlay_config=overlay_config,
        match_viewer=match_viewer,
    )
    # Honor explicit legacy overrides when provided directly to render_video_frame
    if time_value is not None or time_unit is not None or speed_label or total_frames is not None:
        from dataclasses import replace
        ts = snap.timestamps.copy()
        if time_value is not None and 0 <= int(frame_idx) < len(ts):
            ts[int(frame_idx)] = float(time_value)
        snap = replace(
            snap,
            timestamps=ts,
            time_unit=(time_unit if time_unit is not None else snap.time_unit),
            speed_label=(speed_label if speed_label else snap.speed_label),
            total_source_frames=(int(total_frames) if total_frames is not None else snap.total_source_frames),
        )
    return render_single_preview_frame(snap, int(frame_idx))


def export_video_file(
    path: str | Path,
    layers: list,
    *,
    start_frame: int,
    end_frame: int,
    step: int = 1,
    fps: float = 10.0,
    z_index: int | None = None,
    dims=None,
    layout_mode: str = 'merge',
    explicit_channel_id: int | None = None,
    crop: CropRegion | None = None,
    resolution: ResolutionSpec | None = None,
    encoding: EncodingConfig | None = None,
    panel_spacing: int | None = None,
    outer_margin: int = 0,
    show_timestamp: bool = True,
    show_speed: bool = True,
    show_frame_counter: bool = False,
    show_scale_bar: bool = True,
    show_channel_labels: bool | None = None,
    show_panel_borders: bool | None = None,
    rois: list | None = None,
    show_rois: bool = False,
    trace_snapshot: dict | None = None,
    trace_mode: str = 'full',
    trace_height: int = 0,
    progress_cb=None,
    queue_maxsize: int = 2,         # retained for API compatibility; pipeline bounds queues dynamically
    overlay_config: OverlayConfig | None = None,
    match_viewer: bool = True,
    cancel_event: threading.Event | None = None,
    return_stats: bool = False,
):
    """Export time-series video through the pixel-exact bounded multi-stage pipeline (MP4 / MKV / GIF)."""
    del queue_maxsize
    out_path = Path(path)
    ext = out_path.suffix.lower()
    if encoding is None:
        if ext == '.gif':
            encoding = EncodingConfig.from_preset('gif')
        elif ext == '.mkv':
            encoding = EncodingConfig.from_preset('lossless_rgb')
        else:
            encoding = EncodingConfig.from_preset('high_quality')

    snap = build_video_export_snapshot(
        layers,
        start_frame=int(start_frame),
        end_frame=int(end_frame),
        step=int(step),
        fps=float(fps),
        z_index=z_index,
        dims=dims,
        layout_mode=layout_mode,
        explicit_channel_id=explicit_channel_id,
        crop=crop,
        resolution=resolution,
        encoding=encoding,
        panel_spacing=panel_spacing,
        outer_margin=outer_margin,
        show_timestamp=show_timestamp,
        show_speed=show_speed,
        show_frame_counter=show_frame_counter,
        show_scale_bar=show_scale_bar,
        show_channel_labels=show_channel_labels,
        show_panel_borders=show_panel_borders,
        rois=rois,
        show_rois=show_rois,
        trace_snapshot=trace_snapshot,
        trace_mode=trace_mode,
        trace_height=trace_height,
        overlay_config=overlay_config,
        match_viewer=match_viewer,
    )

    wrapped_cb = None
    if progress_cb is not None:
        import inspect
        try:
            n_params = len(inspect.signature(progress_cb).parameters)
        except Exception:
            n_params = 2

        def _wrapped(done: int, total: int, stats: ExportStats) -> bool:
            if n_params >= 3:
                return bool(progress_cb(done, total, stats))
            return bool(progress_cb(done, total))

        wrapped_cb = _wrapped

    stats = run_video_export_snapshot(
        out_path,
        snap,
        progress_cb=wrapped_cb,
        cancel_event=cancel_event,
    )
    if return_stats:
        return stats
    return not stats.cancelled
