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
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Polygon as MplPolygon, Rectangle as MplRect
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
) -> Figure:
    """Create a Matplotlib Figure with high-res raster images and editable vector annotations."""
    panels = list(panel_specs)
    if show_insets and insets:
        for ins in insets:
            panels.append((f'Inset:{ins.name}', ins.border_color))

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
    fig = Figure(figsize=(cell_w * c_cnt + 0.4, cell_h * r_cnt + 0.4), dpi=dpi, facecolor=bg_color)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.96, bottom=0.02, wspace=spacing, hspace=spacing)

    py_um, px_um = _layer_pixel_size_um(layers[0]) if layers else (None, None)
    text_on_bg = '#ffffff' if bg_color.lower() in ('#000000', 'black') else '#111111'
    inset_map = {f'Inset:{ins.name}': ins for ins in (insets or [])}

    for idx, (spec_name, spec_color) in enumerate(panels):
        ax = fig.add_subplot(r_cnt, c_cnt, idx + 1, facecolor=bg_color)
        is_inset = spec_name in inset_map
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
        elif spec_name == 'Merge':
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
            spine.set_edgecolor(border_color)
            spine.set_linewidth(border_width)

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
            for roi in rois:
                if not roi.visible:
                    continue
                for pts in roi.display_contours():
                    if len(pts) >= 3:
                        xy = np.column_stack([pts[:, 1], pts[:, 0]])
                        poly = MplPolygon(xy, closed=True, fill=False, edgecolor=roi.color, linewidth=1.1)
                        ax.add_patch(poly)

        # Channel name label (vector text)
        if show_labels:
            lbl_color = spec_color if (bg_color.lower() in ('#000000', 'black') and spec_name != 'Merge') else text_on_bg
            ax.text(0.03, 0.96, title, transform=ax.transAxes, color=lbl_color,
                    fontsize=label_font_size, fontweight='bold', va='top', ha='left',
                    bbox={'facecolor': bg_color, 'alpha': 0.55, 'edgecolor': 'none', 'pad': 1.5})

        # Panel letter A, B, C...
        if panel_letters in ('upper', 'lower') and idx < 26:
            letter = chr((65 if panel_letters == 'upper' else 97) + idx)
            ax.text(-0.02, 1.02, letter, transform=ax.transAxes, color=text_on_bg,
                    fontsize=label_font_size + 2, fontweight='bold', va='bottom', ha='left')

        # Vector calibrated scale bar
        if show_scale_bar and panel_px_um and panel_px_um > 0:
            bar_um = scale_bar_um if scale_bar_um > 0 else _nice_scale_bar_um(pw * 0.25 * panel_px_um)
            bar_px = bar_um / panel_px_um
            if 4 <= bar_px <= pw * 0.75:
                x2 = pw - max(6.0, pw * 0.04)
                x1 = x2 - bar_px
                y = ph - max(6.0, ph * 0.05)
                bar_h = max(1.5, ph * 0.015)
                ax.add_patch(MplRect((x1, y - bar_h), bar_px, bar_h, facecolor='#ffffff', edgecolor='none'))
                ax.text((x1 + x2) / 2.0, y - bar_h - max(2.0, ph * 0.018), _format_um(bar_um),
                        color='#ffffff', fontsize=max(7.0, label_font_size - 2), ha='center', va='bottom',
                        fontweight='bold')
    return fig


def save_publication_figure(fig: Figure, path: str | Path, dpi: int = 300):
    """Save composed figure to PNG, TIFF, PDF (vector annotations), or SVG (vector annotations)."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext in ('.tif', '.tiff'):
        canvas = FigureCanvasAgg(fig)
        canvas.draw()
        buf = np.asarray(canvas.buffer_rgba())[:, :, :3]
        tifffile.imwrite(str(path), buf)
    else:
        fig.savefig(str(path), dpi=dpi, facecolor=fig.get_facecolor(), bbox_inches='tight')


class FigureExportDialog(QDialog):
    """Interactive scientific Figure Composer and Multi-Format Exporter (Section VIII.1–2)."""

    def __init__(self, layers: list, *, rois: list | None = None, insets: list | None = None,
                 current_t: int | None = None, current_z: int | None = None, parent=None):
        super().__init__(parent)
        self.layers = list(layers)
        self.rois = list(rois or [])
        self.insets = list(insets or [])
        self._current_t = current_t
        self._current_z = current_z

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

        self.show_labels_cb = QCheckBox('Show Channel Names')
        self.show_labels_cb.setChecked(True)
        self.show_scale_cb = QCheckBox('Show Scale Bars')
        self.show_scale_cb.setChecked(True)
        self.show_rois_cb = QCheckBox('Overlay ROIs')
        self.show_rois_cb.setEnabled(bool(self.rois))
        self.show_insets_cb = QCheckBox(f'Include Pinned Insets ({len(self.insets)})')
        self.show_insets_cb.setEnabled(bool(self.insets))
        for cb in (self.show_labels_cb, self.show_scale_cb, self.show_rois_cb, self.show_insets_cb):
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
        for cb in (self.show_labels_cb, self.show_scale_cb, self.show_rois_cb, self.show_insets_cb):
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
) -> np.ndarray:
    """Render one composited RGB video frame (optionally with synced live trace & event markers)."""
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
    fig = Figure(figsize=(fig_w, fig_h), dpi=dpi, facecolor='#000000')
    gs = fig.add_gridspec(2 if has_trace else 1, n_cols,
                          height_ratios=[top_h, 2.0] if has_trace else [top_h],
                          left=0.04, right=0.98, top=0.95, bottom=0.08 if has_trace else 0.03,
                          wspace=0.05, hspace=0.18)

    py_um, px_um = _layer_pixel_size_um(layers[0]) if layers else (None, None)
    for col, (sname, scol) in enumerate(specs):
        ax = fig.add_subplot(gs[0, col], facecolor='#000000')
        rgb = render_channels_rgb(layers, t_index=frame_idx, z_index=z_index,
                                  selected_channel_name='All' if sname == 'Merge' else sname)
        ax.imshow(rgb, interpolation='nearest')
        ax.set_xticks([])
        ax.set_yticks([])
        if show_rois and rois:
            for roi in rois:
                if not roi.visible:
                    continue
                for pts in roi.display_contours():
                    if len(pts) >= 3:
                        xy = np.column_stack([pts[:, 1], pts[:, 0]])
                        ax.add_patch(MplPolygon(xy, closed=True, fill=False, edgecolor=roi.color, linewidth=1.1))
        if col == 0 and show_timestamp:
            ts = f'{time_value:.2f} {time_unit}' if time_unit == 's' else f'Frame {int(time_value)}'
            if speed_label:
                ts = f'{ts}  ({speed_label})'
            ax.text(0.03, 0.96, ts, transform=ax.transAxes, color='#ffffff', fontsize=9.5,
                    fontweight='bold', va='top', ha='left',
                    bbox={'facecolor': '#000000', 'alpha': 0.55, 'edgecolor': 'none', 'pad': 2})
        elif len(specs) > 1:
            ax.text(0.03, 0.96, sname, transform=ax.transAxes, color=scol, fontsize=9.5,
                    fontweight='bold', va='top', ha='left',
                    bbox={'facecolor': '#000000', 'alpha': 0.55, 'edgecolor': 'none', 'pad': 2})
        if show_scale_bar and px_um and px_um > 0:
            bar_um = _nice_scale_bar_um(img_w * 0.22 * px_um)
            bar_px = bar_um / px_um
            x2 = img_w - max(6, img_w * 0.04)
            x1 = x2 - bar_px
            y = img_h - max(6, img_h * 0.05)
            bh = max(1.5, img_h * 0.016)
            ax.add_patch(MplRect((x1, y - bh), bar_px, bh, facecolor='#ffffff', edgecolor='none'))
            ax.text((x1 + x2) / 2, y - bh - max(2, img_h * 0.02), _format_um(bar_um),
                    color='#ffffff', fontsize=8, ha='center', va='bottom', fontweight='bold')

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
                 trace_snapshot: dict | None = None, current_z: int | None = None, parent=None):
        super().__init__(parent)
        self.layers = list(layers)
        self.rois = list(rois or [])
        self.trace_snapshot = trace_snapshot
        self._current_z = current_z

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

        self.ts_cb = QCheckBox('Show Timestamp')
        self.ts_cb.setChecked(True)
        self.speed_cb = QCheckBox('Show Playback Speed Multiplier (e.g. 5×)')
        self.speed_cb.setChecked(True)
        self.scale_cb = QCheckBox('Show Scale Bar')
        self.scale_cb.setChecked(True)
        self.roi_cb = QCheckBox('Overlay ROIs & Contours')
        self.roi_cb.setChecked(bool(self.rois))
        self.roi_cb.setEnabled(bool(self.rois))
        has_trace = bool(trace_snapshot and trace_snapshot.get('series'))
        self.trace_cb = QCheckBox('Sync Live Fluorescence Curve & Event Markers')
        self.trace_cb.setChecked(has_trace)
        self.trace_cb.setEnabled(has_trace)
        for cb in (self.ts_cb, self.speed_cb, self.scale_cb, self.roi_cb, self.trace_cb):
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
            )
            prog.close()
            if ok:
                QMessageBox.information(self, 'Video Exported', f'Saved video to:\n{path}')
                self.accept()
        except Exception as exc:
            prog.close()
            QMessageBox.warning(self, 'Video Export Failed', str(exc))
