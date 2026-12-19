"""Publication Figure Export (PNG/TIFF/OME-TIFF/PDF/SVG) and Synced Video Export (MP4/GIF) (Section VIII)."""

from __future__ import annotations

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
from qtpy.QtCore import Qt
from qtpy.QtGui import QImage, QPixmap
from qtpy.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QFormLayout,
    QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMessageBox, QProgressDialog,
    QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

from ._display_tools import (
    _axis_index, _format_um, _layer_pixel_size_um, _nice_scale_bar_um,
    extract_2d_plane, render_channels_rgb,
)
from ._lut_controls import channel_presentation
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
):
    """Render a channel label inside or above a Matplotlib panel matching Overlay Studio."""
    if not cstyle.visible:
        return
    base_name = cstyle.merge_text if raw_name == 'Merge' else raw_name
    display_name = cstyle.custom_names.get(raw_name, base_name)
    is_dark_bg = str(bg_color).lower() in ('#000000', 'black')
    if cstyle.use_channel_color:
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
        x_ax = 0.0 if ha == 'left' else (1.0 if ha == 'right' else 0.5)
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
) -> Figure:
    """Create a Matplotlib Figure with high-res raster images and editable vector annotations."""
    panels = list(panel_specs)
    if show_insets and insets:
        for ins in insets:
            panels.append((f'Inset:{ins.name}', ins.border_color))

    use_overlay = overlay_config is not None and bool(match_viewer)
    cfg = overlay_config.clone() if use_overlay else None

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
    sample_rgb = render_channels_rgb(layers, t_index=t_index, z_index=z_index)
    img_h, img_w = sample_rgb.shape[:2]
    aspect = img_w / max(1, img_h)
    cell_h = 3.0
    cell_w = cell_h * aspect
    top_pad = 0.92 if (cfg is not None and cfg.channel_labels.visible and cfg.channel_labels.placement == 'outside') else 0.96
    fig = Figure(figsize=(cell_w * c_cnt + 0.4, cell_h * r_cnt + 0.4), dpi=dpi, facecolor=eff_bg)
    fig.subplots_adjust(left=0.02, right=0.98, top=top_pad, bottom=0.02, wspace=spacing, hspace=spacing)

    py_um, px_um = _layer_pixel_size_um(layers[0]) if layers else (None, None)
    text_on_bg = '#ffffff' if eff_bg.lower() in ('#000000', 'black') else '#111111'
    inset_map = {f'Inset:{ins.name}': ins for ins in (insets or [])}
    panel_logical_w = max(180.0, cell_w * 96.0)

    for idx, (spec_name, spec_color) in enumerate(panels):
        ax = fig.add_subplot(r_cnt, c_cnt, idx + 1, facecolor=eff_bg)
        is_inset = spec_name in inset_map
        is_merge = spec_name == 'Merge'
        if is_inset:
            ins = inset_map[spec_name]
            cy, cx = ins.center_yx
            rad = ins.radius_px
            full = render_channels_rgb(layers, t_index=t_index, z_index=z_index)
            y0, y1 = max(0, int(round(cy - rad))), min(img_h, int(round(cy + rad + 1)))
            x0, x1 = max(0, int(round(cx - rad))), min(img_w, int(round(cx + rad + 1)))
            rgb = full[y0:y1, x0:x1]
            title = ins.name
            panel_px_um = px_um
        elif is_merge:
            rgb = render_channels_rgb(layers, t_index=t_index, z_index=z_index, selected_channel_name='All')
            title = 'Merge'
            panel_px_um = px_um
        else:
            rgb = render_channels_rgb(layers, t_index=t_index, z_index=z_index, selected_channel_name=spec_name)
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

        # Channel name label (vector text)
        if show_labels:
            if cfg is not None:
                draw_channel_label_matplotlib(
                    ax, title, spec_color, cfg.channel_labels,
                    bg_color=eff_bg, panel_logical_w=panel_logical_w,
                )
            else:
                lbl_color = spec_color if (eff_bg.lower() in ('#000000', 'black') and spec_name != 'Merge') else text_on_bg
                ax.text(0.03, 0.96, title, transform=ax.transAxes, color=lbl_color,
                        fontsize=label_font_size, fontweight='bold', va='top', ha='left',
                        bbox={'facecolor': eff_bg, 'alpha': 0.55, 'edgecolor': 'none', 'pad': 1.5})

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

        self.setWindowTitle('Scientific Figure Export')
        self.resize(960, 620)
        root = QHBoxLayout(self)

        # Left column: layout controls
        left = QVBoxLayout()
        left.addWidget(QLabel('Channel Panel Order (drag or use Up/Down):'))
        self.panel_list = QListWidget(self)
        self.panel_list.setMaximumHeight(130)
        for layer in self.layers:
            cname, ccol = channel_presentation(layer)
            item = QListWidgetItem(cname, self.panel_list)
            item.setData(Qt.ItemDataRole.UserRole, (cname, ccol))
            item.setCheckState(Qt.CheckState.Checked)
        if len(self.layers) > 1:
            m_item = QListWidgetItem('Merge', self.panel_list)
            m_item.setData(Qt.ItemDataRole.UserRole, ('Merge', '#ffffff'))
            m_item.setCheckState(Qt.CheckState.Checked)
        left.addWidget(self.panel_list)

        ord_row = QHBoxLayout()
        up_btn = QPushButton('Move Up')
        dn_btn = QPushButton('Move Down')
        up_btn.clicked.connect(lambda: self._move_item(-1))
        dn_btn.clicked.connect(lambda: self._move_item(1))
        ord_row.addWidget(up_btn)
        ord_row.addWidget(dn_btn)
        left.addLayout(ord_row)

        form = QFormLayout()
        self.rows_spin = QSpinBox()
        self.rows_spin.setRange(1, 10)
        self.rows_spin.setValue(1)
        self.cols_spin = QSpinBox()
        self.cols_spin.setRange(1, 10)
        self.cols_spin.setValue(max(1, self.panel_list.count()))
        self.spacing_spin = QDoubleSpinBox()
        self.spacing_spin.setRange(0.0, 0.5)
        self.spacing_spin.setSingleStep(0.02)
        self.spacing_spin.setValue(0.05)
        self.bg_combo = QComboBox()
        self.bg_combo.addItem('Black', '#000000')
        self.bg_combo.addItem('White', '#ffffff')
        self.border_spin = QDoubleSpinBox()
        self.border_spin.setRange(0.0, 6.0)
        self.border_spin.setValue(1.0)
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
        self.font_spin.setRange(6.0, 28.0)
        self.font_spin.setValue(11.0)

        form.addRow('Rows', self.rows_spin)
        form.addRow('Columns', self.cols_spin)
        form.addRow('Spacing', self.spacing_spin)
        form.addRow('Background', self.bg_combo)
        form.addRow('Border Width', self.border_spin)
        form.addRow('Panel Labels', self.letters_combo)
        form.addRow('Scale Bar', self.scale_spin)
        form.addRow('Font Size', self.font_spin)
        form.addRow('Resolution', self.dpi_combo)
        left.addLayout(form)

        self.match_viewer_cb = QCheckBox('Match Viewer Style (Overlay Studio)')
        self.match_viewer_cb.setChecked(self._overlay_config is not None)
        self.match_viewer_cb.setEnabled(self._overlay_config is not None)
        self.show_labels_cb = QCheckBox('Show Channel Names')
        self.show_labels_cb.setChecked(
            self._overlay_config.channel_labels.visible if self._overlay_config is not None else True
        )
        self.show_scale_cb = QCheckBox('Show Scale Bars')
        self.show_scale_cb.setChecked(
            self._overlay_config.scale_bar.visible if self._overlay_config is not None else True
        )
        self.show_rois_cb = QCheckBox('Overlay ROIs')
        self.show_rois_cb.setEnabled(bool(self.rois))
        self.show_insets_cb = QCheckBox(f'Include Pinned Insets ({len(self.insets)})')
        self.show_insets_cb.setEnabled(bool(self.insets))
        for cb in (self.match_viewer_cb, self.show_labels_cb, self.show_scale_cb, self.show_rois_cb, self.show_insets_cb):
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
        root.addLayout(left, 2)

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

        self.panel_list.itemChanged.connect(self._update_preview)
        for w in (self.rows_spin, self.cols_spin, self.spacing_spin, self.border_spin, self.scale_spin, self.font_spin):
            w.valueChanged.connect(self._update_preview)
        for w in (self.bg_combo, self.letters_combo):
            w.currentIndexChanged.connect(self._update_preview)
        for cb in (self.match_viewer_cb, self.show_labels_cb, self.show_scale_cb, self.show_rois_cb, self.show_insets_cb):
            cb.toggled.connect(self._update_preview)
        self._update_preview()

    def _move_item(self, delta: int):
        row = self.panel_list.currentRow()
        new_row = row + delta
        if 0 <= row < self.panel_list.count() and 0 <= new_row < self.panel_list.count():
            item = self.panel_list.takeItem(row)
            self.panel_list.insertItem(new_row, item)
            self.panel_list.setCurrentRow(new_row)
            self._update_preview()

    def _build_figure(self, dpi: int = 120) -> Figure:
        specs = []
        for i in range(self.panel_list.count()):
            item = self.panel_list.item(i)
            if item.checkState() == Qt.CheckState.Checked:
                specs.append(item.data(Qt.ItemDataRole.UserRole))
        if not specs:
            specs = [('Merge', '#ffffff')]
        bg = self.bg_combo.currentData()
        border = '#ffffff' if bg == '#000000' else '#222222'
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
            overlay_config=self._overlay_config,
            match_viewer=self.match_viewer_cb.isChecked(),
            frame_time_s=self._current_time_s,
            total_frames=self._total_frames,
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
# Section VIII.3: Video Export (MP4 / GIF with Synced Live Time Trace & Events)
# ---------------------------------------------------------------------------

def render_video_frame(
    layers: list,
    frame_idx: int,
    *,
    z_index: int | None = None,
    layout_mode: str = 'merge',     # 'merge' | 'tiled' | channel_name
    show_timestamp: bool = True,
    time_value: float = 0.0,
    time_unit: str = 's',
    speed_label: str = '',
    show_scale_bar: bool = True,
    rois: list | None = None,
    show_rois: bool = False,
    trace_snapshot: dict | None = None,
    dpi: int = 110,
    overlay_config: OverlayConfig | None = None,
    match_viewer: bool = True,
    total_frames: int | None = None,
) -> np.ndarray:
    """Render one composited RGB video frame (optionally with synced live trace & event markers)."""
    use_overlay = overlay_config is not None and bool(match_viewer)
    cfg = overlay_config.clone() if use_overlay else None
    bg_color = cfg.panel_borders.canvas_bg if cfg is not None else '#000000'
    border_col = cfg.panel_borders.color if cfg is not None else '#ffffff'
    border_alpha = cfg.panel_borders.opacity if cfg is not None else 0.70
    border_lw = (cfg.panel_borders.width if cfg.panel_borders.visible else 0.0) if cfg is not None else 0.0

    has_trace = bool(trace_snapshot and trace_snapshot.get('series'))
    if layout_mode == 'tiled' and len(layers) > 1:
        specs = [(channel_presentation(l)[0], channel_presentation(l)[1]) for l in layers] + [('Merge', '#ffffff')]
    elif layout_mode == 'merge':
        specs = [('Merge', '#ffffff')]
    else:
        specs = [(layout_mode, '#ffffff')]

    n_cols = len(specs)
    sample = render_channels_rgb(layers, t_index=frame_idx, z_index=z_index)
    img_h, img_w = sample.shape[:2]
    aspect = img_w / max(1, img_h)
    top_h = 3.2
    fig_w = max(4.2, top_h * aspect * n_cols)
    fig_h = top_h + (2.0 if has_trace else 0.0)
    panel_logical_w = max(180.0, (fig_w / max(1, n_cols)) * 96.0)
    fig = Figure(figsize=(fig_w, fig_h), dpi=dpi, facecolor=bg_color)
    gs = fig.add_gridspec(2 if has_trace else 1, n_cols,
                          height_ratios=[top_h, 2.0] if has_trace else [top_h],
                          left=0.04, right=0.98, top=0.95, bottom=0.08 if has_trace else 0.03,
                          wspace=0.05, hspace=0.18)

    py_um, px_um = _layer_pixel_size_um(layers[0]) if layers else (None, None)
    for col, (sname, scol) in enumerate(specs):
        ax = fig.add_subplot(gs[0, col], facecolor=bg_color)
        is_merge = sname == 'Merge'
        rgb = render_channels_rgb(layers, t_index=frame_idx, z_index=z_index,
                                  selected_channel_name='All' if is_merge else sname)
        ax.imshow(rgb, interpolation='nearest')
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(border_lw > 0)
            spine.set_edgecolor(border_col)
            spine.set_alpha(max(0.0, min(1.0, float(border_alpha))))
            spine.set_linewidth(border_lw)
        if show_rois and rois:
            roi_lw = cfg.roi_appearance.line_width if cfg is not None else 1.1
            for roi in rois:
                if not roi.visible:
                    continue
                for pts in roi.display_contours():
                    if len(pts) >= 3:
                        xy = np.column_stack([pts[:, 1], pts[:, 0]])
                        ax.add_patch(MplPolygon(xy, closed=True, fill=False, edgecolor=roi.color,
                                                linewidth=roi_lw))
        if len(specs) > 1:
            if cfg is not None and cfg.channel_labels.visible:
                draw_channel_label_matplotlib(
                    ax, sname, scol, cfg.channel_labels,
                    bg_color=bg_color, panel_logical_w=panel_logical_w,
                )
            elif col > 0 or not show_timestamp:
                ax.text(0.03, 0.96, sname, transform=ax.transAxes, color=scol, fontsize=9.5,
                        fontweight='bold', va='top', ha='left',
                        bbox={'facecolor': '#000000', 'alpha': 0.55, 'edgecolor': 'none', 'pad': 2})
        if col == 0 and show_timestamp:
            if cfg is not None:
                ts_base = format_timestamp_text(time_value, time_unit, cfg.timestamp.format_mode)
                ts = f'{ts_base}  ({speed_label})' if speed_label else ts_base
                ts_pos = cfg.timestamp.position
                # Avoid colliding with top-left channel label when tiled
                if len(specs) > 1 and cfg.channel_labels.visible and ts_pos == cfg.channel_labels.position:
                    ts_pos = 'top_right'
                draw_text_badge_matplotlib(
                    ax, ts,
                    position=ts_pos,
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
            else:
                ts = f'{time_value:.2f} {time_unit}' if time_unit == 's' else f'Frame {int(time_value)}'
                if speed_label:
                    ts = f'{ts}  ({speed_label})'
                ax.text(0.03, 0.96, ts, transform=ax.transAxes, color='#ffffff', fontsize=9.5,
                        fontweight='bold', va='top', ha='left',
                        bbox={'facecolor': '#000000', 'alpha': 0.55, 'edgecolor': 'none', 'pad': 2})
        if col == 0 and cfg is not None and cfg.frame_counter.visible and total_frames:
            fc = cfg.frame_counter
            fc_str = f'Frame {int(frame_idx) + 1} / {int(total_frames)}'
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
        if col == 0 and cfg is not None and cfg.watermark.visible and cfg.watermark.text:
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
        if show_scale_bar and px_um and px_um > 0:
            if cfg is not None:
                sb_style = cfg.clone().scale_bar
                sb_style.visible = True
                if tile_shows_scale_bar(
                    sname,
                    is_merge_tile=is_merge,
                    is_selected_tile=(col == 0),
                    has_multiple_tiles=(len(specs) > 1),
                    style=sb_style,
                ):
                    draw_scale_bar_matplotlib(
                        ax, img_w, img_h, px_um, sb_style,
                        panel_logical_w=panel_logical_w,
                        channel_color=scol,
                        rgb=rgb,
                        dpi=dpi,
                    )
            else:
                draw_scale_bar_matplotlib(
                    ax, img_w, img_h, px_um,
                    ScaleBarStyle(style='minimal', font_size=12.0, bar_thickness=2.5),
                    panel_logical_w=panel_logical_w,
                    channel_color=scol,
                    rgb=rgb,
                    dpi=dpi,
                )

    if has_trace:
        ax_t = fig.add_subplot(gs[1, :], facecolor='#101319')
        times = np.asarray(trace_snapshot['times'], dtype=float)
        frames = np.asarray(trace_snapshot['frames'], dtype=int)
        for s in trace_snapshot['series']:
            vals = s['smoothed'] if s.get('smoothed') is not None else s['raw']
            ax_t.plot(times, vals, color=s['color'], linewidth=1.6, label=s['label'])
        for ev in trace_snapshot.get('events', []):
            ax_t.axvline(ev.start_time, color=ev.color, linestyle='--', linewidth=1.2)
            if ev.end_time is not None:
                ax_t.axvspan(ev.start_time, ev.end_time, color=ev.color, alpha=0.18)
            ax_t.text(ev.start_time, 0.96, ev.name, color=ev.color, fontsize=8,
                      transform=ax_t.get_xaxis_transform(), ha='center', va='top', fontweight='bold')
        cur_pos = int(np.argmin(np.abs(frames - frame_idx))) if len(frames) else 0
        if len(times):
            ax_t.axvline(float(times[cur_pos]), color='#ef4444', linewidth=1.8)
        ax_t.set_ylabel(trace_snapshot.get('ylabel', 'F'), color='#e5e7eb', fontsize=8.5)
        ax_t.set_xlabel(trace_snapshot.get('time_unit', 'Frame'), color='#e5e7eb', fontsize=8.5)
        ax_t.tick_params(colors='#cbd5e1', labelsize=8)
        for sp in ax_t.spines.values():
            sp.set_color('#475569')
        if len(trace_snapshot['series']) <= 5:
            ax_t.legend(loc='upper right', fontsize=7.5, facecolor='#111827', edgecolor='#374151', labelcolor='#f3f4f6')

    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    rgb_out = np.asarray(canvas.buffer_rgba())[:, :, :3].copy()
    # Pad cleanly to multiples of 16 for H.264 MP4 codec compatibility without blurring resize
    h, w, _ = rgb_out.shape
    pad_h = (-h) % 16
    pad_w = (-w) % 16
    if pad_h or pad_w:
        rgb_out = np.pad(rgb_out, ((0, pad_h), (0, pad_w), (0, 0)), mode='constant', constant_values=0)
    return rgb_out


def export_video_file(
    path: str | Path,
    layers: list,
    *,
    start_frame: int,
    end_frame: int,
    step: int = 1,
    fps: float = 10.0,
    z_index: int | None = None,
    layout_mode: str = 'merge',
    show_timestamp: bool = True,
    show_speed: bool = True,
    show_scale_bar: bool = True,
    rois: list | None = None,
    show_rois: bool = False,
    trace_snapshot: dict | None = None,
    progress_cb=None,
    queue_maxsize: int = 2,
    overlay_config: OverlayConfig | None = None,
    match_viewer: bool = True,
):
    """Stream time-series video frames through a bounded queue to MP4 or GIF."""
    import imageio

    path = Path(path)
    t_ax = _axis_index(layers[0], ('t', 'time'))
    data0 = layers[0].data[0] if layers[0].multiscale else layers[0].data
    n_t = int(data0.shape[t_ax]) if t_ax is not None else 1
    times, unit = get_frame_timestamps(layers[0], n_t)
    speed_label = ''
    if show_speed and unit == 's' and len(times) > 1:
        dt = float(np.median(np.diff(times))) * max(1, int(step))
        if dt > 0:
            speed_label = f'{fps * dt:.2g}×'

    frame_list = list(range(max(0, start_frame), min(n_t, end_frame + 1), max(1, int(step))))
    if not frame_list:
        return False

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f'.{path.stem}.tmp{path.suffix}')
    is_gif = path.suffix.lower() == '.gif'
    writer_kwargs = (
        {'mode': 'I', 'duration': 1.0 / max(0.5, float(fps)), 'loop': 0}
        if is_gif
        else {'fps': max(1.0, float(fps)), 'codec': 'libx264', 'macro_block_size': 16}
    )

    frame_q: queue.Queue = queue.Queue(maxsize=max(1, int(queue_maxsize)))
    sentinel = object()
    writer_error: list[BaseException] = []
    stop_event = threading.Event()

    def _encoder_thread():
        try:
            with imageio.get_writer(str(tmp_path), **writer_kwargs) as writer:
                while True:
                    item = frame_q.get()
                    try:
                        if item is sentinel:
                            break
                        if not stop_event.is_set():
                            writer.append_data(item)
                    finally:
                        del item
                        frame_q.task_done()
        except BaseException as exc:
            writer_error.append(exc)
            stop_event.set()
            # Drain any remaining items so producer cannot deadlock
            while True:
                try:
                    rem = frame_q.get_nowait()
                    frame_q.task_done()
                    if rem is sentinel:
                        break
                except queue.Empty:
                    break

    encoder = threading.Thread(target=_encoder_thread, daemon=True)
    encoder.start()
    cancelled = False
    try:
        for idx, f in enumerate(frame_list):
            if writer_error:
                raise writer_error[0]
            if progress_cb is not None and not progress_cb(idx, len(frame_list)):
                cancelled = True
                stop_event.set()
                break
            t_val = float(times[f]) if f < len(times) else float(f)
            img = render_video_frame(
                layers, f, z_index=z_index, layout_mode=layout_mode,
                show_timestamp=show_timestamp, time_value=t_val, time_unit=unit,
                speed_label=speed_label, show_scale_bar=show_scale_bar,
                rois=rois, show_rois=show_rois, trace_snapshot=trace_snapshot,
                overlay_config=overlay_config, match_viewer=match_viewer, total_frames=n_t,
            )
            while not stop_event.is_set():
                try:
                    frame_q.put(img, timeout=0.1)
                    break
                except queue.Full:
                    continue
            del img
    except BaseException:
        stop_event.set()
        try:
            frame_q.put(sentinel, timeout=1.0)
        except queue.Full:
            pass
        encoder.join(timeout=5.0)
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    else:
        frame_q.put(sentinel)
        encoder.join()
        if writer_error:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise writer_error[0]
        if cancelled:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            return False
        os.replace(tmp_path, path)
        return True


class VideoExportDialog(QDialog):
    """Time-series MP4 / GIF exporter with synced fluorescence trace & event markers."""

    def __init__(self, layers: list, *, rois: list | None = None,
                 trace_snapshot: dict | None = None, current_z: int | None = None,
                 overlay_config: OverlayConfig | None = None, parent=None):
        super().__init__(parent)
        self.layers = list(layers)
        self.rois = list(rois or [])
        self.trace_snapshot = trace_snapshot
        self._current_z = current_z
        self._overlay_config = overlay_config.clone() if overlay_config is not None else None

        t_ax = _axis_index(self.layers[0], ('t', 'time')) if self.layers else None
        data0 = self.layers[0].data[0] if (self.layers and self.layers[0].multiscale) else (self.layers[0].data if self.layers else np.zeros((1, 16, 16)))
        n_t = int(data0.shape[t_ax]) if t_ax is not None else 1

        self.setWindowTitle('Export Time-Series Video (MP4 / GIF)')
        self.resize(420, 360)
        layout = QVBoxLayout(self)
        form = QFormLayout()

        self.layout_combo = QComboBox()
        self.layout_combo.addItem('Merged Image', 'merge')
        if len(self.layers) > 1:
            self.layout_combo.addItem('Multi-Channel Tiled + Merge', 'tiled')
        for l in self.layers:
            cname = channel_presentation(l)[0]
            self.layout_combo.addItem(f'Channel: {cname}', cname)
        form.addRow('Layout', self.layout_combo)

        self.start_spin = QSpinBox()
        self.start_spin.setRange(0, max(0, n_t - 1))
        self.end_spin = QSpinBox()
        self.end_spin.setRange(0, max(0, n_t - 1))
        self.end_spin.setValue(max(0, n_t - 1))
        self.step_spin = QSpinBox()
        self.step_spin.setRange(1, max(1, n_t))
        self.fps_spin = QDoubleSpinBox()
        self.fps_spin.setRange(1.0, 60.0)
        self.fps_spin.setValue(10.0)
        self.fps_spin.setSuffix(' fps')

        form.addRow('Start Frame', self.start_spin)
        form.addRow('End Frame', self.end_spin)
        form.addRow('Frame Step', self.step_spin)
        form.addRow('Playback FPS', self.fps_spin)
        layout.addLayout(form)

        self.match_viewer_cb = QCheckBox('Match Viewer Style (Overlay Studio)')
        self.match_viewer_cb.setChecked(self._overlay_config is not None)
        self.match_viewer_cb.setEnabled(self._overlay_config is not None)
        self.ts_cb = QCheckBox('Show Timestamp')
        self.ts_cb.setChecked(True)
        self.speed_cb = QCheckBox('Show Playback Speed Multiplier (e.g. 5×)')
        self.speed_cb.setChecked(True)
        self.scale_cb = QCheckBox('Show Scale Bar')
        self.scale_cb.setChecked(
            self._overlay_config.scale_bar.visible if self._overlay_config is not None else True
        )
        self.roi_cb = QCheckBox('Overlay ROIs & Contours')
        self.roi_cb.setChecked(bool(self.rois))
        self.roi_cb.setEnabled(bool(self.rois))
        has_trace = bool(trace_snapshot and trace_snapshot.get('series'))
        self.trace_cb = QCheckBox('Sync Live Fluorescence Curve & Event Markers')
        self.trace_cb.setChecked(has_trace)
        self.trace_cb.setEnabled(has_trace)
        for cb in (self.match_viewer_cb, self.ts_cb, self.speed_cb, self.scale_cb, self.roi_cb, self.trace_cb):
            layout.addWidget(cb)

        btns = QHBoxLayout()
        exp_btn = QPushButton('Export MP4 / GIF…')
        exp_btn.setDefault(True)
        exp_btn.clicked.connect(self._export)
        cancel_btn = QPushButton('Cancel')
        cancel_btn.clicked.connect(self.reject)
        btns.addStretch(1)
        btns.addWidget(cancel_btn)
        btns.addWidget(exp_btn)
        layout.addLayout(btns)

    def _export(self):
        path, _ = QFileDialog.getSaveFileName(self, 'Export Video', 'timelapse.mp4',
                                              'MP4 Video (*.mp4);;Animated GIF (*.gif)')
        if not path:
            return
        prog = QProgressDialog('Rendering video frames…', 'Cancel', 0, 100, self)
        prog.setWindowModality(Qt.WindowModality.WindowModal)

        def _cb(done, total):
            prog.setMaximum(max(1, total))
            prog.setValue(done)
            return not prog.wasCanceled()

        try:
            ok = export_video_file(
                path, self.layers,
                start_frame=self.start_spin.value(),
                end_frame=self.end_spin.value(),
                step=self.step_spin.value(),
                fps=self.fps_spin.value(),
                z_index=self._current_z,
                layout_mode=self.layout_combo.currentData(),
                show_timestamp=self.ts_cb.isChecked(),
                show_speed=self.speed_cb.isChecked(),
                show_scale_bar=self.scale_cb.isChecked(),
                rois=self.rois,
                show_rois=self.roi_cb.isChecked(),
                trace_snapshot=self.trace_snapshot if self.trace_cb.isChecked() else None,
                progress_cb=_cb,
                overlay_config=self._overlay_config,
                match_viewer=self.match_viewer_cb.isChecked(),
            )
            prog.close()
            if ok:
                QMessageBox.information(self, 'Video Exported', f'Saved video to:\n{path}')
                self.accept()
        except Exception as exc:
            prog.close()
            QMessageBox.warning(self, 'Video Export Failed', str(exc))
