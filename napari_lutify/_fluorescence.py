from __future__ import annotations

from dataclasses import dataclass, replace
from math import ceil

import numpy as np
from napari.layers.image._slice import _ImageSliceRequest
from napari.layers.utils._slice_input import apply_units_to_transform
from qtpy.QtCore import QPointF, QRectF, Qt
from qtpy.QtGui import QColor, QPainter, QPainterPath, QPen
from qtpy.QtWidgets import QDialog, QVBoxLayout, QWidget
from scipy.ndimage import map_coordinates
from skimage.draw import polygon

from ._reader import lutify_metadata


def _contains_missing_plane(missing_planes, selection, shape):
    def selected(axis, value):
        index = selection[axis] if axis < len(selection) else slice(None)
        return value in range(*index.indices(shape[axis])) if isinstance(index, slice) else value == index

    return any(all(selected(axis, value) for axis, value in plane) for plane in missing_planes)


@dataclass(frozen=True)
class _Source:
    data: object
    axes: tuple
    shape: np.ndarray
    slice_input: object
    world_to_data: object
    projection: str
    missing_planes: tuple


def _source(calibration, dims):
    layer = calibration.layer
    return _Source(
        layer.data[0] if layer.multiscale else layer.data, calibration.axes, calibration.shape,
        layer._slicing_state.make_slice_input(dims),
        apply_units_to_transform(layer._data_to_world.inverse, dims.units),
        layer.projection_mode, lutify_metadata(layer.metadata, 'missing_tiff_planes', ()),
    )


def _region(calibration, dims, points):
    """Read the current plane or projection before display adjustments."""
    source = _source(calibration, dims)
    return _read_region(source, *_region_bounds(source, points))


def _region_bounds(source, points):
    lower = np.maximum(np.floor(points.min(axis=0)), 0).astype(int)
    upper = np.minimum(np.ceil(points.max(axis=0)) + 1, source.shape).astype(int)
    return lower, upper


def _read_region(source, lower, upper):
    data, axes, slice_input = source.data, source.axes, source.slice_input
    data_slice = slice_input.data_slice(source.world_to_data)
    project = source.projection != 'none'
    if project:
        selection = list(_ImageSliceRequest._data_slice_to_slices(data_slice, axes))
    else:
        selection = list(_ImageSliceRequest._point_to_slices(data_slice.point))
    if np.any(upper <= lower):
        return None, lower
    for axis, lo, hi in zip(axes, lower, upper):
        selection[axis] = slice(int(lo), int(hi))
    for index, size in zip(selection, data.shape):
        if isinstance(index, slice):
            if not range(*index.indices(size)):
                return None, lower
        elif not 0 <= index < size:
            return None, lower
    if _contains_missing_plane(source.missing_planes, selection, data.shape):
        return None, lower
    region = np.asarray(data[tuple(selection)])
    if project:
        region = _ImageSliceRequest._project_slice(region, tuple(slice_input.not_displayed), source.projection)
    if axes[0] > axes[1]:
        region = region.swapaxes(0, 1)
    return region, lower


def _channels(layer, region):
    if layer.rgb:
        return [(f'{layer.name} · {name}', region[..., index] if region is not None else None, color)
                for index, (name, color) in enumerate((('R', '#dd5252'), ('G', '#48a85a'), ('B', '#587cee')))]
    rgb = np.asarray(layer.colormap.map([0.9])[0, :3])
    return [(layer.name, region, QColor.fromRgbF(*np.clip(rgb, 0, 1)).name())]


def line_profile(calibrations, dims, world):
    endpoints = [item.to_data(world) for item in calibrations]
    count = max(2, max(ceil(np.linalg.norm(points[1] - points[0])) + 1 for points in endpoints))
    fractions = np.linspace(0.0, 1.0, count)
    results = []
    for item, points in zip(calibrations, endpoints):
        region, origin = _region(item, dims, points)
        coordinates = points[0] + fractions[:, None] * (points[1] - points[0])
        valid = np.all((coordinates >= -0.5) & (coordinates <= item.shape - 0.5), axis=1)
        for name, channel, color in _channels(item.layer, region):
            values = np.full(count, np.nan)
            if channel is not None and valid.any():
                if channel.dtype.kind == 'f' and channel.dtype.itemsize not in (4, 8):
                    channel = channel.astype(np.float64)
                values[valid] = map_coordinates(channel, (coordinates[valid] - origin).T,
                                                output=np.float64, order=1, mode='nearest')
            results.append((name, values, color))
    return fractions, results


def area_samples(calibrations, dims, world):
    results = []
    for item in calibrations:
        points = item.to_data(world)
        region, origin = _region(item, dims, points)
        if region is None:
            results.extend((name, np.empty(0), color) for name, _, color in _channels(item.layer, None))
        else:
            rows, cols = polygon(*(points - origin).T, shape=region.shape[:2])
            results.extend((name, channel[rows, cols], color) for name, channel, color in _channels(item.layer, region))
    return results


def _finite_mean(values):
    valid = values[np.isfinite(values)]
    return float(valid.mean(dtype=np.float64)) if len(valid) else None


def channel_means(results, names):
    return tuple((name, _finite_mean(values), 'a.u.')
                 for name, (_, values, _) in zip(names, results, strict=True))


def mean_label(results):
    labels = []
    for name, value, _ in results:
        if value is not None:
            prefix = f'{name} mean' if len(results) > 1 else 'Mean'
            labels.append(f'{prefix}: {value:.6g}')
        elif len(results) > 1:
            labels.append(f'{name}: No valid pixels')
    return '\n'.join(labels) if labels else 'No valid pixels'


def make_time_sampler(calibrations, dims, world, axis):
    """Freeze the source and geometry before sampling off the GUI thread."""
    sources = []
    for calibration in calibrations:
        source = _source(calibration, dims)
        points = calibration.to_data(world)
        lower, upper = _region_bounds(source, points)
        shape = np.maximum(upper - lower, 0)
        rows, cols = polygon(*(points - lower).T, shape=tuple(shape)) if shape.all() else ([], [])
        layer_axis = axis - dims.ndim + source.slice_input.ndim
        sources.append((source, lower, upper, rows, cols, layer_axis, calibration.layer.rgb))
    start, _, step = dims.range[axis]

    def sample(first, last):
        output = []
        for frame in range(first, last + 1):
            slot = 0
            for source, lower, upper, rows, cols, layer_axis, rgb in sources:
                request = source
                if layer_axis >= 0:
                    world_slice = source.slice_input.world_slice
                    point = list(world_slice.point)
                    point[layer_axis] = start + frame * step
                    request = replace(source, slice_input=replace(
                        source.slice_input, world_slice=world_slice.copy_with(point=tuple(point))
                    ))
                region, _ = _read_region(request, lower, upper)
                for index in range(3 if rgb else 1):
                    if region is None or len(rows) == 0:
                        values = np.empty(0)
                    else:
                        channel = region[..., index] if rgb else region
                        values = channel[rows, cols]
                    output.append((frame, slot, _finite_mean(values)))
                    slot += 1
            yield frame
        return tuple(output)

    return sample


class _ProfilePlot(QWidget):
    def __init__(self, distances, traces, unit):
        super().__init__()
        self.traces = traces
        self.setMinimumSize(440, 300)
        self.set_distances(distances, unit)

    def set_distances(self, distances, unit):
        self.distances, self.unit = distances, unit
        self.setAccessibleName(f'Fluorescence intensity versus distance from the first point ({unit})')
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        background, ink = self.palette().base().color(), self.palette().text().color()
        painter.fillRect(self.rect(), background)
        plot = QRectF(85, 28, self.width() - 111, self.height() - 119)
        finite = [values[np.isfinite(values)] for _, values, _ in self.traces if np.isfinite(values).any()]
        if not finite:
            painter.setPen(ink)
            painter.drawText(plot, Qt.AlignmentFlag.AlignCenter, 'No valid pixels')
            return
        low, high = min(values.min() for values in finite), max(values.max() for values in finite)
        padding = (high - low) * 0.06 if low != high else max(1.0, abs(low) * 0.05)
        low = max(0, low - padding) if low >= 0 else low - padding
        high += padding
        grid = QColor(ink)
        grid.setAlpha(38)
        for fraction in np.linspace(0, 1, 5):
            x, y = plot.left() + plot.width() * fraction, plot.bottom() - plot.height() * fraction
            painter.setPen(grid)
            painter.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            painter.setPen(ink)
            painter.drawText(QRectF(x - 27, plot.bottom() + 6, 54, 17),
                             Qt.AlignmentFlag.AlignHCenter, f'{self.distances[-1] * fraction:.4g}')
            painter.drawText(QRectF(21, y - 9, 58, 18), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                             f'{low + (high - low) * fraction:.4g}')
        painter.setPen(ink)
        painter.drawRect(plot)
        painter.drawText(QRectF(plot.left(), plot.bottom() + 28, plot.width(), 20),
                         Qt.AlignmentFlag.AlignHCenter, f'Distance from first point ({self.unit})')
        painter.save()
        painter.translate(15, plot.center().y())
        painter.rotate(-90)
        painter.drawText(QRectF(-plot.height() / 2, -10, plot.height(), 20),
                         Qt.AlignmentFlag.AlignCenter, 'Fluorescence intensity')
        painter.restore()
        painter.save()
        painter.setClipRect(plot)
        xl = plot.left() + self.distances / self.distances[-1] * plot.width()
        colors = []
        for _, values, color in self.traces:
            curve = QPainterPath()
            start = True
            for x, value in zip(xl, values):
                if not np.isfinite(value):
                    start = True
                    continue
                y = plot.bottom() - (value - low) / (high - low) * plot.height()
                if start:
                    curve.moveTo(float(x), float(y))
                    start = False
                else:
                    curve.lineTo(float(x), float(y))
            trace = QColor(color)
            if trace.saturation() < 25:
                trace = ink
            elif background.lightness() > 128:
                trace = trace.darker(150)
            colors.append(trace)
            painter.setPen(QPen(trace, 1.7))
            painter.drawPath(curve)
        painter.restore()
        x, y = plot.left(), plot.bottom() + 65
        for (name, _, _), color in zip(self.traces, colors):
            width = painter.fontMetrics().horizontalAdvance(name) + 31
            if x + width > plot.right() and x > plot.left():
                x, y = plot.left(), y + 18
            painter.setPen(QPen(color, 2))
            painter.drawLine(QPointF(x, y - 4), QPointF(x + 13, y - 4))
            painter.setPen(ink)
            painter.drawText(QPointF(x + 18, y), name)
            x += width


class ProfileDialog(QDialog):
    def __init__(self, distances, traces, unit, parent):
        super().__init__(parent)
        self.setWindowTitle('Fluorescence Intensity Profile')
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.plot = _ProfilePlot(distances, traces, unit)
        QVBoxLayout(self).addWidget(self.plot)
        self.resize(680, 425)
