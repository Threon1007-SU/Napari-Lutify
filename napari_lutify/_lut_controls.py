from __future__ import annotations

from collections import Counter
from weakref import WeakKeyDictionary, WeakSet

import numpy as np
from napari._qt.layer_controls.widgets.qt_colormap_control import QtColormapControl
from qtpy.QtCore import QEvent, QLocale, QPointF, QRectF, QSignalBlocker, QTimer, Qt, Signal
from qtpy.QtGui import QColor, QDoubleValidator, QPainter, QPainterPath, QPalette, QPen, QPixmap, QPolygonF
from qtpy.QtWidgets import (
    QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QScrollArea, QScrollBar,
    QSizePolicy, QToolButton, QVBoxLayout, QWidget,
)
from superqt import QLabeledDoubleSlider

from ._reader import PLUGIN_NAME, WAVELENGTHS, known_wavelength, lutify_metadata


_INITIALIZED_RANGES = WeakSet()
_PLOT_DOMAINS = WeakKeyDictionary()
_SCROLL_TICKS = 1_000_000
_MAX_INACTIVE_CARDS = 6


def _format_value(value):
    return f'{value:.9g}'


def _colormap_color(layer):
    rgb = layer.colormap.map([0.9])[0, :3]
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


class ContrastPlot(QLabel):
    """A transfer curve with two draggable intensity limits."""

    zoom_changed = Signal()

    def __init__(self, layer, parent=None):
        super().__init__(parent)
        self.layer = layer
        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.timeout.connect(self._render)
        self._drag_index = None
        self._drag_domain = None
        self.setFixedHeight(108)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setCursor(Qt.CursorShape.SizeHorCursor)
        self.setToolTip('Scroll to zoom the horizontal axis. Drag the black or white marker to adjust its limit.')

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
        return rect.left() + (value - lo) / (hi - lo) * rect.width()

    # Keep Qt's paint path native. On Windows, PySide can crash resolving a
    # Python paintEvent override while the channel cards are being replaced.
    def request_render(self):
        if self.isVisible():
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
        ratio = self.devicePixelRatioF()
        pixmap = QPixmap(self.size() * ratio)
        pixmap.setDevicePixelRatio(ratio)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        try:
            self._draw_curve(painter)
        finally:
            painter.end()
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
        grid.setAlpha(65)
        painter.fillRect(rect, background)
        painter.setPen(QPen(grid, 0.8))
        painter.drawRect(rect)
        for fraction in (0.25, 0.5, 0.75):
            x = rect.left() + fraction * rect.width()
            painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
        painter.drawLine(QPointF(rect.left(), rect.center().y()), QPointF(rect.right(), rect.center().y()))

        transition_start, transition_end = max(lo, black), min(hi, white)
        values = (np.r_[lo, np.linspace(transition_start, transition_end, 100), hi]
                  if transition_start < transition_end else np.array([lo, hi]))
        y_values = np.clip((values - black) / (white - black), 0, 1) ** self.layer.gamma
        curve = QPainterPath()
        for index, (value, normalized) in enumerate(zip(values, y_values)):
            point = QPointF(self._x_for_value(value, rect, (lo, hi)), rect.bottom() - normalized * rect.height())
            if index == 0:
                curve.moveTo(point)
            else:
                curve.lineTo(point)
        painter.setPen(QPen(color, 1.6))
        painter.drawPath(curve)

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

        painter.setPen(text)
        font = painter.font()
        font.setPointSizeF(max(7.0, font.pointSizeF() - 1))
        painter.setFont(font)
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
        fraction = float(np.clip((event.position().x() - rect.left()) / rect.width(), 0, 1))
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

    def __init__(self, layer, presentation, parent=None):
        super().__init__(parent)
        self.layer = layer
        self.presentation = presentation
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
        ''')
        layout = QVBoxLayout(self)
        layout.setContentsMargins(7, 5, 7, 6)
        layout.setSpacing(3)
        header = QHBoxLayout()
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
        self.plot = ContrastPlot(layer)
        body_layout.addWidget(self.plot)
        self.pan_bar = QScrollBar(Qt.Orientation.Horizontal)
        self.pan_bar.setAccessibleName('LUT intensity range')
        self.pan_bar.setToolTip('Drag to move across the intensity range after zooming in')
        body_layout.addWidget(self.pan_bar)
        self.plot.zoom_changed.connect(self._sync_pan_bar)
        self.pan_bar.valueChanged.connect(self._pan_plot)
        self._sync_pan_bar()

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
        self.refresh_title()
        self._sync_limits()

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
            # The page step gives the thumb the same proportion as the visible range.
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
        # At higher intensities a deeply zoomed span can be smaller than one float step.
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
        self.colormap.disconnect_widget_controls()


class LutPanel(QScrollArea):
    """Scrollable, independent LUT controls for all channels in the current file."""

    copy_requested = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setMinimumHeight(160)
        self.setMinimumWidth(300)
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
                card = ChannelControls(layer, presentations[layer])
                card.copy_requested.connect(self.copy_requested.emit)
                card.header.setChecked(self._expanded.get(layer, True))
            else:
                card.refresh_title(presentations[layer])
            if changed:
                self.cards[layer] = card
                self._layout.insertWidget(self._layout.count() - 1, card)
                card.show()
        if changed:
            self.verticalScrollBar().setValue(0)

        # Retain only recent, still-open channels. Closing a document or
        # restoring napari must release its controls and signal connections.
        recent = [layer for layer in self._inactive if layer in retained][-_MAX_INACTIVE_CARDS:]
        for layer in tuple(self._inactive):
            if layer not in recent:
                card = self._inactive.pop(layer)
                self._expanded[layer] = card.header.isChecked()
                card.disconnect()
                card.deleteLater()
