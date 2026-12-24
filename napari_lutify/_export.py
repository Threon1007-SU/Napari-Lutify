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
from qtpy.QtCore import QSize, Qt, QTimer
from qtpy.QtGui import QColor, QIcon, QImage, QPixmap
from qtpy.QtWidgets import (
    QAbstractItemView, QCheckBox, QColorDialog, QComboBox, QDialog, QDoubleSpinBox, QFileDialog,
    QFormLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox, QProgressDialog,
    QPushButton, QScrollArea, QSpinBox, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from ._display_tools import (
    _axis_index, _format_um, _layer_pixel_size_um, _nice_scale_bar_um,
    composite_channel_contributions, extract_2d_plane, map_single_channel_float,
    render_channels_rgb, snapshot_channel_lut_spec,
)
from ._lut_controls import channel_presentation, channel_presentations
from ._overlay_style import (
    ChannelLabelStyle,
    FrameCounterStyle,
    OverlayConfig,
    ScaleBarStyle,
    TimestampStyle,
    WatermarkStyle,
    choose_scale_bar_length,
    format_length_value_and_unit,
    format_timestamp_text,
    resolve_scale_bar_colors,
    resolve_scale_bar_metrics,
    tile_shows_scale_bar,
)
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

    total_bytes = int(np.prod(full_shape, dtype=np.int64)) * np.dtype(out_dtype).itemsize
    use_bigtiff = bool(bigtiff) if bigtiff is not None else (total_bytes >= 3_500_000_000)

    prefix_shape = full_shape[:-2]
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
    panel_logical_w: float = 320.0,
    panel_logical_h: float | None = None,
    channel_color: str | None = None,
    rgb: np.ndarray | None = None,
    dpi: int = 300,
) -> str | None:
    """Render a publication-grade vector scale bar in Matplotlib matching live Overlay Studio."""
    if not style.visible or um_per_px is None or um_per_px <= 0 or img_w <= 0 or img_h <= 0:
        return None

    pl_w = max(32.0, float(panel_logical_w))
    pl_h = float(panel_logical_h) if panel_logical_h is not None else max(32.0, pl_w * (float(img_h) / max(1.0, float(img_w))))
    data_per_lpx = float(img_w) / pl_w
    um_per_lpx = float(um_per_px) * data_per_lpx

    # Compute pixel-consistent metrics using the shared Overlay Studio math engine (96 logical px/in)
    metrics = resolve_scale_bar_metrics(pl_w, pl_h, style, dpi=96.0)
    comp = choose_scale_bar_length(
        pl_w, pl_h, um_per_lpx, style, hide_label_override=metrics.hide_label_auto,
    )
    if comp is None:
        return None

    bar_data_len = float(comp.bar_px) * data_per_lpx
    if bar_data_len < 2.0 or bar_data_len > max(img_w, img_h) * 0.94:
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

_PREFERRED_EXPORT_COLORMAPS = (
    'green', 'red', 'blue', 'cyan', 'magenta', 'yellow', 'gray', 'gray_r',
    'fire', 'viridis', 'magma', 'inferno', 'plasma', 'turbo', 'ice', 'HiLo',
    'bop blue', 'bop orange', 'bop purple', 'I Forest', 'I Orange', 'I Purple',
    'I Blue', 'I Bordeaux', 'hsv', 'twilight', 'twilight_shifted', 'gist_earth', 'PiYG',
)

_EXPORT_LABEL_POSITIONS = (
    ('Top-Left (Inside)', ('inside', 'top_left')),
    ('Top-Right (Inside)', ('inside', 'top_right')),
    ('Bottom-Left (Inside)', ('inside', 'bottom_left')),
    ('Bottom-Right (Inside)', ('inside', 'bottom_right')),
    ('Above Panel (Outside)', ('outside', 'top_left')),
)


def _ordered_export_colormaps() -> list[str]:
    names = [name for name in _PREFERRED_EXPORT_COLORMAPS if name in AVAILABLE_COLORMAPS]
    seen = set(names)
    for name in sorted(AVAILABLE_COLORMAPS):
        if name not in seen and name != 'nan':
            names.append(name)
            seen.add(name)
    return names


def _resolve_export_colormap(cmap_or_name) -> Colormap:
    if isinstance(cmap_or_name, Colormap):
        return cmap_or_name
    return ensure_colormap(str(cmap_or_name))


def _colormap_label_hex(cmap_or_name, *, bg_color: str = '#000000') -> str:
    """Derive a crisp readable label color matching a pseudocolor LUT."""
    is_dark = str(bg_color).lower() in ('#000000', 'black')
    if isinstance(cmap_or_name, str) and cmap_or_name in ('gray', 'gray_r'):
        return '#ffffff' if is_dark else '#111111'
    try:
        cmap = _resolve_export_colormap(cmap_or_name)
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


def _colormap_swatch_icon(cmap_or_name, width: int = 36, height: int = 12) -> QIcon:
    """Build a small horizontal LUT ramp icon for colormap dropdowns."""
    try:
        cmap = _resolve_export_colormap(cmap_or_name)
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


def _snapshot_with_colormap_override(layer, *, channel_index: int = 0, cmap_override=None):
    spec = snapshot_channel_lut_spec(layer, channel_index=channel_index)
    if cmap_override is None or spec.is_rgb:
        return spec
    cmap = _resolve_export_colormap(cmap_override)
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
        colormap_name=str(getattr(cmap, 'name', 'gray')),
        colormap_colors=colors,
        colormap_controls=controls,
        colormap_interpolation=interp,
        colormap_digest=h.hexdigest(),
    )


def _render_export_panel_rgb(
    layers: list,
    *,
    t_index: int | None = None,
    z_index: int | None = None,
    target_layers: list | None = None,
    selected_channel_name: str | None = None,
    colormap_overrides: dict | None = None,
    force_grayscale: bool = False,
) -> np.ndarray:
    """Render one panel (single channel or merged channels) honoring export pseudocolor overrides."""
    if target_layers is not None:
        active = [(idx, layer) for idx, layer in enumerate(target_layers)]
    elif selected_channel_name and selected_channel_name != 'All':
        active = [
            (idx, layer) for idx, layer in enumerate(layers)
            if layer.visible and channel_presentation(layer)[0] == selected_channel_name
        ]
        if not active:
            active = [
                (idx, layer) for idx, layer in enumerate(layers)
                if channel_presentation(layer)[0] == selected_channel_name
            ]
    else:
        active = [(idx, layer) for idx, layer in enumerate(layers) if layer.visible]
    if not active and layers:
        active = [(0, layers[0])]
    if not active:
        return np.zeros((16, 16, 3), dtype=np.uint8)

    contribs = []
    for idx, layer in active:
        plane = extract_2d_plane(layer, t_index=t_index, z_index=z_index)
        cmap_ov = 'gray' if force_grayscale else _lookup_colormap_override(layer, selected_channel_name, colormap_overrides)
        spec = _snapshot_with_colormap_override(layer, channel_index=idx, cmap_override=cmap_ov)
        contribs.append(map_single_channel_float(plane, spec))
    return composite_channel_contributions(contribs)


def compose_publication_figure(
    layers: list,
    *,
    panel_specs: list[tuple[str, str]],    # [('488', '#69e696'), ('561', '#ff8388'), ('Merge', '#ffffff')]
    rows: int = 1,
    cols: int = 3,
    t_index: int | None = None,
    z_index: int | None = None,
    bg_color: str = '#000000',
    border_color: str = '#ffffff',
    border_width: float = 1.0,
    spacing: float = 0.05,
    show_labels: bool = True,
    label_font_size: float = 11.0,
    panel_letters: str = 'upper',          # 'none' | 'upper' | 'lower'
    show_scale_bar: bool = True,
    scale_bar_um: float = 0.0,             # 0 = auto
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
    label_overrides: dict[str, str] | None = None,
    label_color_overrides: dict[str, str] | None = None,
    panel_layers: dict[str, object] | None = None,
    merge_layers: list | None = None,
    grayscale_channels: bool = False,
    label_placement: str | None = None,
    label_position: str | None = None,
) -> Figure:
    """Create a Matplotlib Figure with high-res raster images and editable vector annotations."""
    panels = list(panel_specs)
    if show_insets and insets:
        for ins in insets:
            panels.append((f'Inset:{ins.name}', ins.border_color))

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

    # Determine image aspect ratio from first layer
    sample_rgb = _render_export_panel_rgb(
        layers, t_index=t_index, z_index=z_index,
        target_layers=merge_layers, colormap_overrides=colormap_overrides,
    )
    img_h, img_w = sample_rgb.shape[:2]
    aspect = img_w / max(1, img_h)
    cell_h = 3.0
    cell_w = cell_h * aspect
    eff_placement = cfg.channel_labels.placement if cfg is not None else (label_placement or 'inside')
    has_outside_top = (show_labels and eff_placement == 'outside') or panel_letters in ('upper', 'lower')
    top_pad = 0.92 if has_outside_top else 0.96
    fig = Figure(figsize=(cell_w * c_cnt + 0.4, cell_h * r_cnt + 0.4), dpi=dpi, facecolor=eff_bg)
    fig.subplots_adjust(left=0.02, right=0.98, top=top_pad, bottom=0.02, wspace=spacing, hspace=spacing)

    py_um, px_um = _layer_pixel_size_um(layers[0]) if layers else (None, None)
    text_on_bg = '#ffffff' if eff_bg.lower() in ('#000000', 'black') else '#111111'
    inset_map = {f'Inset:{ins.name}': ins for ins in (insets or [])}
    panel_logical_w = max(180.0, cell_w * 96.0)
    has_letters = panel_letters in ('upper', 'lower')

    for idx, (spec_name, spec_color) in enumerate(panels):
        ax = fig.add_subplot(r_cnt, c_cnt, idx + 1, facecolor=eff_bg)
        is_inset = spec_name in inset_map
        is_merge = spec_name == 'Merge'
        if is_inset:
            ins = inset_map[spec_name]
            cy, cx = ins.center_yx
            rad = ins.radius_px
            full = _render_export_panel_rgb(
                layers, t_index=t_index, z_index=z_index,
                target_layers=merge_layers, colormap_overrides=colormap_overrides,
            )
            y0, y1 = max(0, int(round(cy - rad))), min(img_h, int(round(cy + rad + 1)))
            x0, x1 = max(0, int(round(cx - rad))), min(img_w, int(round(cx + rad + 1)))
            rgb = full[y0:y1, x0:x1]
            title = ins.name
            panel_px_um = px_um
        elif is_merge:
            rgb = _render_export_panel_rgb(
                layers, t_index=t_index, z_index=z_index,
                target_layers=merge_layers, selected_channel_name='All',
                colormap_overrides=colormap_overrides,
            )
            title = 'Merge'
            panel_px_um = px_um
        else:
            explicit_layer = panel_layers.get(spec_name) if panel_layers else None
            rgb = _render_export_panel_rgb(
                layers, t_index=t_index, z_index=z_index,
                target_layers=[explicit_layer] if explicit_layer is not None else None,
                selected_channel_name=spec_name,
                colormap_overrides=colormap_overrides,
                force_grayscale=bool(grayscale_channels),
            )
            title = spec_name
            panel_px_um = px_um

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
            ov_text = label_overrides.get(spec_name) if (label_overrides is not None and spec_name in label_overrides) else None
            ov_color = label_color_overrides.get(spec_name) if (label_color_overrides is not None and spec_name in label_color_overrides) else None
            if cfg is not None:
                draw_channel_label_matplotlib(
                    ax, title, spec_color, cfg.channel_labels,
                    bg_color=eff_bg, panel_logical_w=panel_logical_w,
                    override_text=ov_text, override_color=ov_color,
                    has_panel_letter=has_letters,
                )
            else:
                disp_title = title if ov_text is None else str(ov_text)
                if disp_title:
                    if ov_color:
                        lbl_color = str(ov_color)
                    elif eff_bg.lower() in ('#000000', 'black') and spec_name != 'Merge':
                        lbl_color = spec_color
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
        if panel_letters in ('upper', 'lower') and idx < 26:
            letter = chr((65 if panel_letters == 'upper' else 97) + idx)
            ax.text(-0.02, 1.02, letter, transform=ax.transAxes, color=text_on_bg,
                    fontsize=label_font_size + 2, fontweight='bold', va='bottom', ha='left')

        # Vector calibrated scale bar
        if show_scale_bar and panel_px_um and panel_px_um > 0:
            if cfg is not None:
                sb_style = cfg.clone().scale_bar
                sb_style.visible = True
                if scale_bar_um > 0:
                    sb_style.length_mode = 'fixed'
                    sb_style.fixed_length = float(scale_bar_um)
                    sb_style.fixed_unit = 'µm'
                show_this_panel = (
                    is_inset
                    or tile_shows_scale_bar(
                        spec_name,
                        is_merge_tile=is_merge,
                        is_selected_tile=(idx == 0),
                        has_multiple_tiles=(len(panels) > 1),
                        style=sb_style,
                    )
                )
                if show_this_panel:
                    draw_scale_bar_matplotlib(
                        ax, pw, ph, panel_px_um, sb_style,
                        panel_logical_w=panel_logical_w,
                        channel_color=spec_color,
                        rgb=rgb,
                        dpi=dpi,
                    )
            else:
                sb_default = ScaleBarStyle(
                    style='minimal',
                    length_mode='fixed' if scale_bar_um > 0 else 'auto',
                    fixed_length=float(scale_bar_um) if scale_bar_um > 0 else 10.0,
                    fixed_unit='µm',
                    font_size=max(8.0, label_font_size * 1.15),
                    color_mode='white' if eff_bg.lower() in ('#000000', 'black') else 'black',
                )
                draw_scale_bar_matplotlib(
                    ax, pw, ph, panel_px_um, sb_default,
                    panel_logical_w=panel_logical_w,
                    channel_color=spec_color,
                    rgb=rgb,
                    dpi=dpi,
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
    """Save composed figure to PNG, TIFF, PDF (editable vector text), or SVG (editable vector text)."""
    import matplotlib as mpl
    path = Path(path)
    ext = path.suffix.lower()
    if ext in ('.tif', '.tiff'):
        canvas = FigureCanvasAgg(fig)
        canvas.draw()
        buf = np.asarray(canvas.buffer_rgba())[:, :, :3]
        tifffile.imwrite(str(path), buf)
    else:
        with mpl.rc_context({'svg.fonttype': 'none', 'pdf.fonttype': 42, 'ps.fonttype': 42}):
            fig.savefig(str(path), dpi=dpi, facecolor=fig.get_facecolor(), bbox_inches='tight')


@dataclass
class _ExportPanelEntry:
    """Editable per-panel export configuration (label, pseudocolor, label color, visibility)."""

    key: str
    source_name: str
    layer: object | None
    checked: bool = True
    label: str = ''
    default_label: str = ''
    colormap: object | None = None
    default_colormap: object | None = None
    default_color_hex: str = '#ffffff'
    custom_label_color: str | None = None

    @property
    def is_merge(self) -> bool:
        return self.layer is None

    @property
    def is_rgb(self) -> bool:
        return bool(self.layer is not None and getattr(self.layer, 'rgb', False))


class FigureExportDialog(QDialog):
    """Interactive scientific Figure Composer and Multi-Format Exporter (Section VIII.1–2)."""

    def __init__(self, layers: list, *, rois: list | None = None, insets: list | None = None,
                 current_t: int | None = None, current_z: int | None = None,
                 overlay_config: OverlayConfig | None = None,
                 current_time_s: float | None = None, total_frames: int | None = None, parent=None):
        super().__init__(parent)
        self.layers = list(layers)
        self.rois = list(rois or [])
        self.insets = list(insets or [])
        self._current_t = current_t
        self._current_z = current_z
        self._overlay_config = overlay_config.clone() if overlay_config is not None else None
        self._current_time_s = current_time_s
        self._total_frames = total_frames
        self._available_cmaps = _ordered_export_colormaps()
        self._cmap_icons: dict[str, QIcon] = {name: _colormap_swatch_icon(name) for name in self._available_cmaps}
        self._rebuilding_table = False
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(80)
        self._preview_timer.timeout.connect(self._update_preview)

        self.setWindowTitle('Scientific Figure Export')
        self.resize(1100, 680)
        root = QHBoxLayout(self)

        # Build editable panel entries (one per channel + Merge if multi-channel)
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
            self._entries.append(_ExportPanelEntry(
                key=unique_name,
                source_name=unique_name,
                layer=layer,
                checked=True,
                label=init_label,
                default_label=init_label,
                colormap=orig_cmap,
                default_colormap=orig_cmap,
                default_color_hex=ccol,
                custom_label_color=None,
            ))
        if len(self.layers) > 1:
            merge_txt = (
                self._overlay_config.channel_labels.merge_text
                if self._overlay_config is not None else 'Merge'
            )
            merge_txt = custom_names.get('Merge', merge_txt)
            self._entries.append(_ExportPanelEntry(
                key='Merge',
                source_name='Merge',
                layer=None,
                checked=True,
                label=merge_txt,
                default_label=merge_txt,
                colormap=None,
                default_colormap=None,
                default_color_hex='#ffffff',
                custom_label_color=None,
            ))

        # Left column: scrollable controls for panel labels, pseudocolors, layout, and export
        left_wrap = QWidget(self)
        left = QVBoxLayout(left_wrap)
        left.setContentsMargins(0, 0, 4, 0)
        left.addWidget(QLabel('Panels — Top-Left Label & Pseudocolor (order via Up/Down):'))

        self.panel_table = QTableWidget(0, 4, self)
        self.panel_table.setHorizontalHeaderLabels(['Channel', 'Top-Left Label', 'Pseudocolor', 'Color'])
        self.panel_table.verticalHeader().setVisible(False)
        self.panel_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.panel_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.panel_table.setMinimumHeight(130)
        self.panel_table.setMaximumHeight(210)
        hdr = self.panel_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Interactive)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        self.panel_table.setColumnWidth(2, 132)
        self.panel_table.setColumnWidth(3, 56)
        self.panel_table.itemChanged.connect(self._on_panel_item_changed)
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

        form = QFormLayout()
        self.rows_spin = QSpinBox()
        self.rows_spin.setRange(1, 10)
        self.rows_spin.setValue(1)
        self.cols_spin = QSpinBox()
        self.cols_spin.setRange(1, 10)
        self.cols_spin.setValue(max(1, len(self._entries)))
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
        self.border_spin.setValue(1.0)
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
        self.letters_combo.setCurrentIndex(1)
        self.scale_spin = QDoubleSpinBox()
        self.scale_spin.setRange(0.0, 10000.0)
        self.scale_spin.setSpecialValueText('Auto')
        self.scale_spin.setSuffix(' µm')
        self.dpi_combo = QComboBox()
        for d in (150, 300, 600):
            self.dpi_combo.addItem(f'{d} DPI', d)
        self.dpi_combo.setCurrentIndex(1)
        self.font_spin = QDoubleSpinBox()
        self.font_spin.setRange(6.0, 36.0)
        init_font = (
            float(self._overlay_config.channel_labels.font_size)
            if self._overlay_config is not None else 11.0
        )
        self.font_spin.setValue(init_font)

        form.addRow('Rows', self.rows_spin)
        form.addRow('Columns', self.cols_spin)
        form.addRow('Spacing', self.spacing_spin)
        form.addRow('Background', self.bg_combo)
        form.addRow('Border Width', self.border_spin)
        form.addRow('Label Position', self.label_pos_combo)
        form.addRow('Panel Letters', self.letters_combo)
        form.addRow('Scale Bar', self.scale_spin)
        form.addRow('Label Font Size', self.font_spin)
        form.addRow('Resolution', self.dpi_combo)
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

        exp_row = QHBoxLayout()
        export_btn = QPushButton('Export Figure…')
        export_btn.setDefault(True)
        export_btn.clicked.connect(self._export_figure)
        ome_btn = QPushButton('Export OME-TIFF…')
        ome_btn.clicked.connect(self._export_ome)
        exp_row.addWidget(export_btn)
        exp_row.addWidget(ome_btn)
        left.addLayout(exp_row)
        left.addStretch(1)

        left_scroll = QScrollArea(self)
        left_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        left_scroll.setWidgetResizable(True)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        left_scroll.setMinimumWidth(440)
        left_scroll.setWidget(left_wrap)
        root.addWidget(left_scroll, 2)

        # Right column: live WYSIWYG preview
        right = QVBoxLayout()
        self.preview_label = QLabel('Preview')
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setMinimumSize(460, 420)
        self.preview_label.setStyleSheet('background: #14171d; border: 1px solid #444;')
        right.addWidget(self.preview_label, 1)
        refresh_btn = QPushButton('Update Preview')
        refresh_btn.clicked.connect(self._update_preview)
        right.addWidget(refresh_btn, alignment=Qt.AlignmentFlag.AlignRight)
        root.addLayout(right, 3)

        self._rebuild_panel_table()
        for w in (self.rows_spin, self.cols_spin, self.spacing_spin, self.border_spin, self.scale_spin, self.font_spin):
            w.valueChanged.connect(self._update_preview)
        for w in (self.bg_combo, self.label_pos_combo, self.letters_combo):
            w.currentIndexChanged.connect(self._on_style_combo_changed)
        for cb in (
            self.match_viewer_cb, self.show_labels_cb,
            self.show_scale_cb, self.show_rois_cb, self.show_insets_cb,
        ):
            cb.toggled.connect(self._update_preview)
        self.grayscale_channels_cb.toggled.connect(self._on_style_combo_changed)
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
            return _colormap_label_hex(entry.colormap, bg_color=bg)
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
                # Col 0: Checkable channel identifier
                ch_item = QTableWidgetItem(entry.source_name)
                ch_item.setFlags(
                    Qt.ItemFlag.ItemIsEnabled
                    | Qt.ItemFlag.ItemIsSelectable
                    | Qt.ItemFlag.ItemIsUserCheckable
                )
                ch_item.setCheckState(Qt.CheckState.Checked if entry.checked else Qt.CheckState.Unchecked)
                self.panel_table.setItem(row, 0, ch_item)

                # Col 1: Directly editable top-left label
                lbl_edit = QLineEdit(entry.label, self.panel_table)
                lbl_edit.setPlaceholderText('(hidden)')
                lbl_edit.setToolTip('Top-left label rendered on this panel (leave empty to hide)')
                lbl_edit.textChanged.connect(lambda text, e=entry: self._on_label_edited(e, text))
                self.panel_table.setCellWidget(row, 1, lbl_edit)

                # Col 2: Per-channel pseudocolor (colormap) dropdown with swatch ramp
                if entry.is_merge:
                    m_lbl = QLabel('Follow Channels', self.panel_table)
                    m_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
                    m_lbl.setStyleSheet('color: #9aa0a6; font-size: 11px;')
                    self.panel_table.setCellWidget(row, 2, m_lbl)
                elif entry.is_rgb:
                    r_lbl = QLabel('RGB', self.panel_table)
                    r_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
                    r_lbl.setStyleSheet('color: #9aa0a6; font-size: 11px;')
                    self.panel_table.setCellWidget(row, 2, r_lbl)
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
                    # Select current colormap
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
                    self.panel_table.setCellWidget(row, 2, combo)

                # Col 3: Clickable label color button (right-click resets to Auto)
                col_btn = QPushButton(self.panel_table)
                col_btn.setFixedHeight(22)
                col_btn.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
                self._style_color_button(col_btn, entry)
                col_btn.clicked.connect(lambda _c=False, e=entry, b=col_btn: self._pick_label_color(e, b))
                col_btn.customContextMenuRequested.connect(
                    lambda _pt, e=entry, b=col_btn: self._clear_label_color(e, b)
                )
                self.panel_table.setCellWidget(row, 3, col_btn)

            if selected_row is not None and 0 <= selected_row < len(self._entries):
                self.panel_table.selectRow(selected_row)
        finally:
            self._rebuilding_table = False

    def _refresh_color_buttons(self):
        for row, entry in enumerate(self._entries):
            btn = self.panel_table.cellWidget(row, 3)
            if isinstance(btn, QPushButton):
                self._style_color_button(btn, entry)

    def _on_panel_item_changed(self, item: QTableWidgetItem):
        if self._rebuilding_table or item.column() != 0:
            return
        row = item.row()
        if 0 <= row < len(self._entries):
            self._entries[row].checked = (item.checkState() == Qt.CheckState.Checked)
            self._update_preview()

    def _on_label_edited(self, entry: _ExportPanelEntry, text: str):
        entry.label = text
        if not self._rebuilding_table:
            self._preview_timer.start()

    def _on_colormap_changed(self, entry: _ExportPanelEntry, combo: QComboBox, row: int):
        data = combo.currentData()
        if data == '__custom__':
            cur_hex = _colormap_label_hex(entry.colormap, bg_color='#000000') if entry.colormap is not None else '#00ffff'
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
        btn = self.panel_table.cellWidget(row, 3)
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
            entry.label = entry.default_label
            entry.colormap = entry.default_colormap
            entry.custom_label_color = None
        self._rebuild_panel_table(self.panel_table.currentRow())
        self._update_preview()

    def set_panel_label(self, row: int, text: str):
        """Programmatically set a panel's top-left label text."""
        if 0 <= row < len(self._entries):
            self._entries[row].label = str(text)
            edit = self.panel_table.cellWidget(row, 1)
            if isinstance(edit, QLineEdit):
                edit.setText(str(text))
            self._update_preview()

    def set_panel_colormap(self, row: int, colormap_name: str):
        """Programmatically select a channel panel's pseudocolor (colormap)."""
        if 0 <= row < len(self._entries):
            combo = self.panel_table.cellWidget(row, 2)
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

    def _move_item(self, delta: int):
        row = self.panel_table.currentRow()
        new_row = row + delta
        if 0 <= row < len(self._entries) and 0 <= new_row < len(self._entries):
            entry = self._entries.pop(row)
            self._entries.insert(new_row, entry)
            self._rebuild_panel_table(selected_row=new_row)
            self._update_preview()

    def _build_figure(self, dpi: int = 120) -> Figure:
        specs = []
        label_overrides: dict[str, str] = {}
        label_color_overrides: dict[str, str] = {}
        colormap_overrides: dict[object, object] = {}
        panel_layers: dict[str, object] = {}

        for entry in self._entries:
            eff_col = self._effective_entry_color(entry)
            if not entry.is_merge and entry.layer is not None:
                panel_layers[entry.key] = entry.layer
                if entry.colormap is not None and not entry.is_rgb:
                    colormap_overrides[entry.layer] = entry.colormap
            label_overrides[entry.key] = entry.label
            label_color_overrides[entry.key] = eff_col
            if entry.checked:
                specs.append((entry.key, eff_col))

        if not specs:
            specs = [('Merge', '#ffffff')]

        bg = self.bg_combo.currentData() or '#000000'
        border = '#ffffff' if str(bg).lower() in ('#000000', 'black') else '#222222'
        placement, position = self.label_pos_combo.currentData() or ('inside', 'top_left')

        eff_cfg = None
        if self._overlay_config is not None and self.match_viewer_cb.isChecked():
            eff_cfg = self._overlay_config.clone()
            eff_cfg.panel_borders.canvas_bg = bg
            eff_cfg.channel_labels.visible = self.show_labels_cb.isChecked()
            eff_cfg.channel_labels.font_size = float(self.font_spin.value())
            eff_cfg.channel_labels.placement = placement
            eff_cfg.channel_labels.position = position

        # Include all scene channels in Merge (honoring checked channels if any channel rows exist)
        checked_channel_layers = [e.layer for e in self._entries if e.checked and e.layer is not None]
        merge_layers = checked_channel_layers if checked_channel_layers else list(self.layers)

        return compose_publication_figure(
            self.layers,
            panel_specs=specs,
            rows=self.rows_spin.value(),
            cols=self.cols_spin.value(),
            t_index=self._current_t,
            z_index=self._current_z,
            bg_color=bg,
            border_color=border,
            border_width=self.border_spin.value(),
            spacing=self.spacing_spin.value(),
            show_labels=self.show_labels_cb.isChecked(),
            label_font_size=self.font_spin.value(),
            panel_letters=self.letters_combo.currentData(),
            show_scale_bar=self.show_scale_cb.isChecked(),
            scale_bar_um=self.scale_spin.value(),
            rois=self.rois,
            show_rois=self.show_rois_cb.isChecked(),
            insets=self.insets,
            show_insets=self.show_insets_cb.isChecked(),
            dpi=dpi,
            overlay_config=eff_cfg,
            match_viewer=self.match_viewer_cb.isChecked(),
            frame_time_s=self._current_time_s,
            total_frames=self._total_frames,
            colormap_overrides=colormap_overrides,
            label_overrides=label_overrides,
            label_color_overrides=label_color_overrides,
            panel_layers=panel_layers,
            merge_layers=merge_layers,
            grayscale_channels=self.grayscale_channels_cb.isChecked(),
            label_placement=placement,
            label_position=position,
        )

    def _update_preview(self):
        if not self.layers:
            return
        fig = self._build_figure(dpi=96)
        canvas = FigureCanvasAgg(fig)
        canvas.draw()
        rgba = np.ascontiguousarray(canvas.buffer_rgba())
        h, w, _ = rgba.shape
        qimg = QImage(rgba.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()
        pix = QPixmap.fromImage(qimg).scaled(
            max(200, self.preview_label.width() - 8),
            max(200, self.preview_label.height() - 8),
            Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation,
        )
        self.preview_label.setPixmap(pix)

    def _export_figure(self):
        path, _ = QFileDialog.getSaveFileName(
            self, 'Export Publication Figure', 'figure.pdf',
            'PDF Vector+Raster (*.pdf);;SVG Vector+Raster (*.svg);;PNG Image (*.png);;TIFF Image (*.tif)',
        )
        if not path:
            return
        try:
            dpi = int(self.dpi_combo.currentData() or 300)
            fig = self._build_figure(dpi=dpi)
            save_publication_figure(fig, path, dpi=dpi)
            QMessageBox.information(self, 'Figure Exported', f'Saved figure to:\n{path}')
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
