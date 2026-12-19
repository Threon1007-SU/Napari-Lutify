from __future__ import annotations

from dataclasses import dataclass, replace
from math import atan2, degrees, floor, log10
from weakref import WeakKeyDictionary

import numpy as np
import pint
from napari._vispy.visuals.text import Text
from napari.layers import Shapes
from napari.layers.shapes._shapes_utils import rdp
from napari.settings import get_settings
from napari.utils.notifications import show_warning
from napari.utils.theme import get_theme
from qtpy.QtCore import QEvent, QObject, QPointF, QSize, Qt, QTimer, Signal
from qtpy.QtGui import QPainterPath, QPolygonF
from qtpy.QtWidgets import QApplication, QHBoxLayout, QMenu, QToolButton, QWidget
from vispy.scene import Node
from vispy.scene.visuals import Line

from ._fluorescence import ProfileDialog, area_samples, channel_means, line_profile, mean_label
from ._icons import tool_icon
from ._reader import PLUGIN_NAME, lutify_metadata


_TOOL_GROUPS = {
    'line': ('Line', 'line', {
        'ruler': 'Ruler', 'line_mean': 'Line Mean Intensity', 'profile': 'Intensity Profile',
    }),
    'lasso': ('Lasso', 'polygon_lasso', {
        'area': 'Area', 'area_mean': 'Area Mean Intensity',
    }),
}
_LASSO_TOOLS = _TOOL_GROUPS['lasso'][2]
_INTENSITY_TOOLS = {'line_mean', 'profile', 'area_mean'}
_SELECTION_COLOR = '#55baff'

# Keep watching measured sources while the dock is hidden, without holding
# arrays or layer objects alive. A data event also covers notified in-place edits.
_DATA_REVISIONS = WeakKeyDictionary()


def _data_changed(event):
    _DATA_REVISIONS[event.source] += 1


def _revision(layer):
    if layer not in _DATA_REVISIONS:
        _DATA_REVISIONS[layer] = 0
        layer.events.data.connect(_data_changed, position='first')
    return _DATA_REVISIONS[layer]


def _pixel_sizes(layer):
    sizes = lutify_metadata(layer.metadata, 'pixel_size_um')
    if sizes is not None and len(sizes) == layer.ndim:
        return np.asarray(sizes, dtype=float)
    sizes = np.full(layer.ndim, np.nan)
    if layer.source.reader_plugin == PLUGIN_NAME and layer.source.path:
        # Older versions passed the file calibration through napari's layer units.
        for axis, (scale, unit) in enumerate(zip(layer.scale, layer.units)):
            try:
                sizes[axis] = (scale * unit).to('micrometer').magnitude
            except pint.errors.DimensionalityError:
                pass
    return sizes


def _physical_label(micrometers):
    for threshold, unit in ((1e6, 'm'), (1e3, 'mm'), (1, 'µm')):
        if micrometers >= threshold:
            return f'{micrometers / threshold:.4g} {unit}'
    return f'{micrometers * 1000:.4g} nm'


def _polygon_area(points):
    """Measure even-odd filled area, including separate lobes and holes."""
    path = QPainterPath()
    path.setFillRule(Qt.FillRule.OddEvenFill)
    path.addPolygon(QPolygonF([QPointF(x, y) for y, x in points - points[0]]))
    path.closeSubpath()
    contours = []
    for polygon in path.simplified().toSubpathPolygons():
        vertices = np.array([(point.x(), point.y()) for point in polygon])
        x, y = (vertices - vertices[0]).T
        area = abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2
        if area > 0:
            index = int(np.argmax(np.linalg.norm(np.diff(vertices, axis=0), axis=1)))
            midpoint = QPointF(*((vertices[index] + vertices[index + 1]) / 2))
            contours.append((polygon, area, midpoint))
    total = 0.0
    for _, area, midpoint in contours:
        depth = sum(other_area > area and other.containsPoint(midpoint, Qt.FillRule.OddEvenFill)
                    for other, other_area, _ in contours)
        total += area if depth % 2 == 0 else -area
    return total


class _Calibration:
    """Map between one displayed image plane and its original pixel coordinates."""

    def __init__(self, layer, axes, world_units):
        self.layer = layer
        self.axes = tuple(axes)
        data = layer.data[0] if layer.multiscale else layer.data
        self.shape = np.asarray(data.shape)[list(axes)]
        self.pixel_sizes = _pixel_sizes(layer)[list(axes)]
        affine = layer._data_to_world.set_slice(axes)
        if world_units is None:
            factors = np.ones(2)
        else:
            registry = pint.get_application_registry()
            factors = np.array([
                registry.get_base_units(layer.units[axis])[0] / registry.get_base_units(unit)[0]
                for axis, unit in zip(axes, world_units)
            ])
        self.matrix = factors[:, None] * affine.linear_matrix
        self.origin = factors * affine.translate
        self.inverse = np.linalg.inv(self.matrix)

    def to_data(self, world):
        return (world - self.origin) @ self.inverse.T

    def to_world(self, data):
        return data @ self.matrix.T + self.origin

    def physical_length(self, delta_world):
        delta = delta_world @ self.inverse.T
        known = np.isfinite(self.pixel_sizes) & (self.pixel_sizes > 0)
        if not known.any() or np.any(np.abs(delta[~known]) > np.linalg.norm(delta) * 1e-8):
            return None
        return float(np.linalg.norm(delta[known] * self.pixel_sizes[known]))


@dataclass
class _MeasuredTile:
    tile: object
    calibrations: tuple[_Calibration, ...]

    @property
    def reference(self):
        return self.calibrations[0]

    def physical_length(self, delta_world):
        lengths = [calibration.physical_length(delta_world) for calibration in self.calibrations]
        if all(length is not None for length in lengths) and np.allclose(lengths, lengths[0], rtol=1e-5, atol=0):
            return lengths[0]
        return None

    def physical_area(self, pixel_area):
        areas = []
        world_area = pixel_area * abs(np.linalg.det(self.reference.matrix))
        for calibration in self.calibrations:
            sizes = calibration.pixel_sizes
            if not np.all(np.isfinite(sizes) & (sizes > 0)):
                return None
            areas.append(world_area * abs(np.linalg.det(calibration.inverse)) * np.prod(sizes))
        return areas[0] if np.allclose(areas, areas[0], rtol=1e-5, atol=0) else None


@dataclass(eq=False)
class _Trace:
    tile_key: object
    calibration_layer: object
    axes: tuple
    points: np.ndarray
    mode: str
    slice_step: tuple = ()
    label: str = ''
    sample_context: tuple | None = None
    pixel_area: float = 0.0
    physical_size: float | None = None
    frame: tuple = ()
    frame_axes: tuple = ()
    frame_units: tuple = ()
    order: tuple = ()
    margins: tuple = ()
    values: tuple = ()
    profile: tuple | None = None
    source_names: tuple = ()
    channel_names: tuple = ()
    revisions: tuple = ()
    samples: tuple = ()

    @property
    def stale(self):
        return any(_revision(layer) != version for layer, version in self.revisions)

    @property
    def time_series(self):
        # Sample slots refer to the recorded layer order and RGB component,
        # never to mutable display names.
        return tuple((frame, self.channel_names[slot], value) for frame, slot, value in self.samples)

    def size(self, physical_units):
        area = self.mode == 'area'
        if physical_units and self.physical_size is not None:
            return self.physical_size, 'µm²' if area else 'µm'
        if area:
            return self.pixel_area, 'px²'
        return np.linalg.norm(self.points[1] - self.points[0]), 'px'

    def profile_data(self, physical_units):
        fractions, results = self.profile
        length, unit = self.size(physical_units)
        return fractions * length, results, unit


@dataclass
class _EndpointEdit:
    trace: _Trace
    index: int
    points: np.ndarray


@dataclass
class _PointerGesture:
    start: np.ndarray
    trace: _Trace | None
    draw_lasso: bool
    captured: bool
    dragged: bool = False


class _Mark:
    """A screen-space line with a high-contrast dimension label."""

    def __init__(self, root, font_info):
        self.node = Node(parent=root)
        self.outline = Line(parent=self.node, color='black', width=4, connect='segments', method='gl')
        self.line = Line(parent=self.node, color='white', width=2, connect='segments', method='gl')
        self.shadow = Text(parent=self.node, color='black', font_size=9, font_info=font_info)
        self.text = Text(parent=self.node, color='white', font_size=9, font_info=font_info)
        for order, visual in enumerate((self.outline, self.line, self.shadow, self.text)):
            visual.order = order
            visual.set_gl_state('translucent', depth_test=False)

    def set_data(self, segments, label, label_pos, angle=0, *, selected=False):
        color = _SELECTION_COLOR if selected else 'white'
        self.outline.set_data(pos=segments, width=5 if selected else 4)
        self.line.set_data(pos=segments, color=color, width=3 if selected else 2)
        self.text.text = self.shadow.text = label
        self.text.color = color
        self.text.rotation = self.shadow.rotation = angle
        self.text.pos = label_pos
        self.shadow.pos = label_pos + (1, 1)


class SuspendedMeasurements:
    """Keep completed work on the viewer while its Lutify panel is closed."""

    def __init__(self, layers, overlay):
        self.groups = [(list(traces), list(overlay._history.get(scene, ())))
                       for scene, traces in overlay.traces.items()]
        layers.events.removed.connect(self._removed)

    def _removed(self, event):
        def keep(trace):
            return all(layer is not event.value for layer, _ in trace.revisions)

        for traces, history in self.groups:
            traces[:] = filter(keep, traces)
            history[:] = [tuple(filter(keep, previous)) for previous in history]

    def restore(self, layers, overlay, membership):
        layers.events.removed.disconnect(self._removed)
        for traces, history in self.groups:
            all_traces = [*traces, *(t for previous in history for t in previous)]
            scenes = {membership.get(t.calibration_layer) for t in all_traces}
            for scene in scenes - {None}:
                def belongs(trace):
                    return all(membership.get(layer) is scene for layer, _ in trace.revisions)

                overlay.traces.setdefault(scene, []).extend(filter(belongs, traces))
                overlay._history.setdefault(scene, []).extend(tuple(filter(belongs, old)) for old in history)
        self.groups.clear()


class MeasurementOverlay(QObject):
    """Scale bars and temporary line or polygon measurements for the 2D viewer."""

    tile_requested = Signal(object, object)
    results_changed = Signal()

    def __init__(self, canvas, viewer, settings, toolbar):
        super().__init__(toolbar)
        self.canvas = canvas
        self.viewer = viewer
        self.settings = settings
        self.scene = None
        self._displayed = ()
        self.tiles = {}
        self.traces = WeakKeyDictionary()
        self._history = WeakKeyDictionary()
        self.pending = None
        self.preview = None
        self._lasso_vertex_screen = None
        self._lasso_dragging = False
        self._step = tuple(viewer.dims.current_step)
        self._projection_layers = set()
        self.selection_enabled = False
        self.selected_trace = None
        self._endpoint_edit = None
        self._gesture = None
        self._pan_key = False
        self._owns_delete_key = False
        self.cursor = None
        self._menu_alive = True
        self.bars = []
        self.dimensions = []
        self.handles = []
        self.root = Node(parent=canvas._scene_canvas.scene)
        self.root.order = 20000
        self.font_info = canvas.font_info()
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self._draw)

        self.tool_buttons = {}
        self.tool_actions = {}
        self.selected_tools = {}
        self.active_tool = None
        self.profile_window = None
        self._profile_trace = None
        self._split_buttons = []
        self.select_button = QToolButton(toolbar)
        self.select_button.setObjectName('lutifySelectTool')
        self.select_button.setAccessibleName('Select')
        self.select_button.setToolTip('Select a measurement line or outline. Press Delete to remove it.')
        self.select_button.setCheckable(True)
        self.select_button.setFixedSize(34, 30)
        self.select_button.setIconSize(QSize(18, 18))
        self.select_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.select_button.toggled.connect(self._toggle_selection)
        toolbar.layout().insertWidget(toolbar.layout().count() - 1, self.select_button)
        for group, (label, icon, tools) in _TOOL_GROUPS.items():
            pair = QWidget(toolbar)
            pair_layout = QHBoxLayout(pair)
            pair_layout.setContentsMargins(0, 0, 0, 0)
            pair_layout.setSpacing(0)
            button = self.tool_buttons[group] = QToolButton(pair)
            button.setObjectName(f'lutify{label}Tool')
            button.setAccessibleName(label)
            button.setCheckable(True)
            button.setFixedSize(34, 30)
            button.setIconSize(QSize(18, 18))
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setProperty('splitTool', True)
            menu = QMenu(button)
            button.setMenu(menu)
            button.setPopupMode(QToolButton.ToolButtonPopupMode.DelayedPopup)
            self.selected_tools[group] = next(iter(tools))
            button.clicked.connect(lambda checked, name=group:
                                   self._activate(self.selected_tools[name] if checked else None))
            for mode, title in tools.items():
                action = self.tool_actions[mode] = menu.addAction(title)
                action.setCheckable(True)
                action.triggered.connect(lambda _checked=False, name=group, tool=mode: self._choose_tool(name, tool))
            arrow = QToolButton(pair)
            arrow.setArrowType(Qt.ArrowType.DownArrow)
            arrow.setAccessibleName(f'{label} options')
            arrow.setToolTip(f'Show {label} tools')
            arrow.setCursor(Qt.CursorShape.PointingHandCursor)
            arrow.setFixedSize(17, 30)
            arrow.setProperty('splitTool', True)
            arrow.setMenu(menu)
            arrow.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
            pair_layout.addWidget(button)
            pair_layout.addWidget(arrow)
            self._split_buttons.append((pair, arrow))
            toolbar.layout().insertWidget(toolbar.layout().count() - 1, pair)
        self.options = QToolButton(toolbar)
        self.options.setObjectName('lutifyMeasurementSettings')
        self.options.setText('⚙')
        self.options.setFixedSize(34, 30)
        self.options.setToolTip('Measurement Settings')
        self.options.setAccessibleName('Measurement Settings')
        self.options.setCursor(Qt.CursorShape.PointingHandCursor)
        toolbar.layout().insertWidget(toolbar.layout().count() - 1, self.options)
        self.menu = QMenu(self.options)
        self.menu.destroyed.connect(self._stop_updates)
        self.options.setMenu(self.menu)
        self.options.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.undo_action = self.menu.addAction('Undo Measurement Change', self.undo)
        self.clear_action = self.menu.addAction('Clear Measurements', self.clear)
        self.menu.addSeparator()
        self.bar_action = self.menu.addAction('Show Scale Bars')
        self.bar_action.setCheckable(True)
        self.bar_action.triggered.connect(lambda value: setattr(settings, 'show_scale_bars', value))
        units_menu = self.menu.addMenu('Measurement Units')
        self.unit_actions = {}
        for units in ('Physical Length', 'Pixels'):
            action = units_menu.addAction(units)
            action.setCheckable(True)
            action.triggered.connect(lambda _checked=False, mode=units: self._set_units(mode))
            self.unit_actions[units] = action
        self._events = (
            canvas._scene_canvas.events.resize,
            viewer.scene.camera.events.zoom,
            viewer.scene.camera.events.center,
            viewer.scene.camera.events.orientation,
            settings.events.show_scale_bars,
        )
        for event in self._events:
            event.connect(self.schedule)
        settings.events.ruler_units.connect(self._units_changed, until=self.destroyed)
        viewer.events.theme.connect(self._sync_tool_icons)
        viewer.dims.events.point.connect(self._slice_changed)
        viewer.dims.events.margin_left.connect(self._projection_changed)
        viewer.dims.events.margin_right.connect(self._projection_changed)
        self._sync_tool_icons()
        self._mouse_tracking = self.canvas.native.hasMouseTracking()
        self.canvas.native.setMouseTracking(True)
        self.canvas.native.installEventFilter(self)
        self._draw()

    def _sync_tool_icons(self, event=None):
        theme = get_theme(self.viewer.theme)
        self.select_button.setIcon(tool_icon('select', theme.icon.as_hex(), 18))
        for name, (_, icon, _) in _TOOL_GROUPS.items():
            self.tool_buttons[name].setIcon(tool_icon(icon, theme.icon.as_hex(), 18))
        style = f'''
            QToolButton {{ border: 1px solid transparent; border-radius: 4px; padding: 2px 5px 2px 2px; }}
            QToolButton:enabled:hover {{ background: {theme.highlight.as_hex()}; }}
            QToolButton:checked, QToolButton:enabled:pressed {{ background: {theme.current.as_hex()}; }}
            QToolButton::menu-indicator {{
                subcontrol-origin: border; subcontrol-position: bottom right;
                width: 7px; height: 5px; right: 3px; bottom: 3px;
            }}
            QToolButton[splitTool="true"]::menu-indicator {{ image: none; width: 0; }}
        '''
        for button in (self.select_button, *self.tool_buttons.values(), self.options,
                       *(arrow for _, arrow in self._split_buttons)):
            button.setStyleSheet(style)

    def _choose_tool(self, group, mode):
        self.selected_tools[group] = mode
        self._activate(mode)

    def _set_units(self, mode):
        self.settings.ruler_units = mode

    @property
    def uses_physical_units(self):
        return self.settings.ruler_units == 'Physical Length'

    def _units_changed(self, event=None):
        if not self._menu_alive:
            return
        if self.profile_window is not None:
            distances, _, unit = self._profile_trace.profile_data(self.uses_physical_units)
            self.profile_window.plot.set_distances(distances, unit)
        self.results_changed.emit()
        self.schedule()

    def _sync_menu(self):
        self.select_button.setEnabled(bool(self.tiles))
        for _, arrow in self._split_buttons:
            arrow.setEnabled(bool(self.tiles))
        for group, (label, _, tools) in _TOOL_GROUPS.items():
            button = self.tool_buttons[group]
            button.setEnabled(bool(self.tiles))
            button.setChecked(self.active_tool in tools)
            button.setToolTip(f'{label}: {tools[self.selected_tools[group]]}\nHold to choose a tool. Esc cancels a drawing or exits the tool.')
            for mode in tools:
                self.tool_actions[mode].setChecked(mode == self.selected_tools[group])
        self.clear_action.setEnabled(self.scene is not None and bool(self.traces.get(self.scene)))
        self.undo_action.setEnabled(self.scene is not None and bool(self._history.get(self.scene)))
        self.bar_action.setChecked(self.settings.show_scale_bars)
        for mode, action in self.unit_actions.items():
            action.setChecked(mode == self.settings.ruler_units)

    def set_view(self, scene, tiles):
        displayed = self.viewer.dims.displayed
        if scene is not self.scene or self._displayed != displayed or set(self.tiles) != {tile.key for tile in tiles}:
            self._cancel_pending()
            self._gesture = None
            self._endpoint_edit = None
        if scene is not self.scene:
            self.selected_trace = None
        self.scene = scene
        self._displayed = displayed
        world_units = self.viewer.layers.extent.units if tiles else None
        active_units = tuple(world_units[axis] for axis in displayed) if world_units is not None else None
        measured_tiles = {}
        for tile in tiles:
            calibrations = []
            for layer in tile.layers:
                axes = tuple(axis - (self.viewer.dims.ndim - layer.ndim) for axis in displayed)
                if min(axes) < 0:
                    break
                try:
                    calibrations.append(_Calibration(layer, axes, active_units))
                except np.linalg.LinAlgError:
                    break
            if len(calibrations) == len(tile.layers):
                measured_tiles[tile.key] = _MeasuredTile(tile, tuple(calibrations))
        self.tiles = measured_tiles
        self._watch_projection({calibration.layer for tile in self.tiles.values() for calibration in tile.calibrations})
        if self._trace_tile(self.selected_trace) is None:
            self.selected_trace = None
        if not self.tiles:
            self._activate(None)
        self.schedule()

    def _cancel_pending(self):
        self.pending = None
        self.preview = None
        self._lasso_vertex_screen = None
        self._lasso_dragging = False

    def _slice_changed(self, event=None):
        step = tuple(self.viewer.dims.current_step)
        if step != self._step:
            self._step = step
            self._cancel_pending()
            self._gesture = None
            self._endpoint_edit = None
            if self._trace_tile(self.selected_trace) is None:
                self.selected_trace = None
            self.schedule()

    def _source_axes(self, measured):
        dims = self.viewer.dims
        offset = dims.ndim - max(c.layer.ndim for c in measured.calibrations)
        return tuple(axis for axis in dims.not_displayed if axis >= offset)

    def _slice_step(self, measured):
        return tuple(self.viewer.dims.current_step[axis] for axis in self._source_axes(measured))

    def _watch_projection(self, layers):
        for layer in self._projection_layers - layers:
            layer.events.projection_mode.disconnect(self._projection_changed)
        for layer in layers - self._projection_layers:
            layer.events.projection_mode.connect(self._projection_changed)
        self._projection_layers = layers

    def _sample_context(self, measured):
        modes = tuple((calibration.layer, calibration.layer.projection_mode) for calibration in measured.calibrations)
        axes = self._source_axes(measured)
        margins = tuple((self.viewer.dims.margin_left[axis], self.viewer.dims.margin_right[axis]) for axis in axes)
        return modes, margins

    def _projection_changed(self, event=None):
        if self.pending is not None and self._trace_tile(self.pending) is None:
            self._cancel_pending()
        if self._trace_tile(self.selected_trace) is None:
            self.selected_trace = None
        self.schedule()

    def source_changed(self):
        if self._profile_trace is not None and self._profile_trace.stale:
            self.profile_window.close()
        if self._endpoint_edit is not None and self._endpoint_edit.trace.stale:
            self._endpoint_edit = None
        self._projection_changed()

    def _activate(self, mode):
        self._cancel_pending()
        self._gesture = None
        self._endpoint_edit = None
        self.active_tool = mode
        if mode is not None and self.cursor is None:
            self.cursor = self.canvas.native.cursor()
            self.canvas.native.setCursor(Qt.CursorShape.CrossCursor)
        if mode is not None:
            self.canvas.native.setFocus()
        elif self.cursor is not None:
            self.canvas.native.setCursor(self.cursor)
            self.cursor = None
        self._sync_menu()
        self.schedule()

    def _toggle_selection(self, enabled):
        self.selection_enabled = enabled
        if enabled:
            self.canvas.native.setFocus()
        else:
            self.selected_trace = None
            self._endpoint_edit = None
        self.schedule()

    def eventFilter(self, watched, event):
        if not self._menu_alive:
            return False
        kind = event.type()
        if (kind == QEvent.Type.ShortcutOverride and event.key() == Qt.Key.Key_Delete
                and event.modifiers() == Qt.KeyboardModifier.NoModifier):
            if self._owns_delete_key or (self.selection_enabled and self._trace_tile(self.selected_trace) is not None):
                event.accept()
                return True
        if kind in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease):
            return self._key_event(event)
        if kind == QEvent.Type.FocusOut:
            self._pan_key = self._owns_delete_key = False
            self._gesture = None
            self._endpoint_edit = None
            self.schedule()
        if (kind in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonDblClick)
                and len(self.tiles) > 1 and not self._pan_key and self.active_tool is None
                and event.button() == Qt.MouseButton.LeftButton):
            active = self.viewer.layers.selection.active
            if isinstance(active, Shapes) and active.mode.startswith('add_'):
                # A channel preview has a display-only offset. Sending its
                # coordinates to napari would draw outside the source image.
                hit = self._image_position(self._mouse_position(event))
                if hit is not None and hit[0] is not None:
                    self.viewer.status = 'Draw on the merged image or switch to a single channel.'
                    return True
        if (kind == QEvent.Type.MouseButtonDblClick and self.active_tool is None
                and event.button() == Qt.MouseButton.LeftButton
                and event.modifiers() == Qt.KeyboardModifier.NoModifier and len(self.tiles) > 1):
            pos = self._mouse_position(event)
            hit = self._image_position(pos)
            if hit is not None and hit[0] is not None and not (self.selection_enabled and self._hit_trace(pos)):
                _, measured, point = hit
                self.tile_requested.emit(hit[0], measured.reference.to_world(point))
                return True
        if self._pan_key or (self.active_tool is None and not self.selection_enabled):
            return False
        if kind == QEvent.Type.MouseMove:
            return self._pointer_move(event)
        if kind in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease, QEvent.Type.MouseButtonDblClick):
            if event.button() == Qt.MouseButton.LeftButton:
                position = self._mouse_position(event)
                if kind == QEvent.Type.MouseButtonRelease:
                    return self._pointer_release(position)
                return self._pointer_press(position, event.modifiers())
        return super().eventFilter(watched, event)

    def _key_event(self, event):
        pressed = event.type() == QEvent.Type.KeyPress
        key = event.key()
        if key == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._pan_key = pressed and event.modifiers() == Qt.KeyboardModifier.NoModifier
        elif key == Qt.Key.Key_Delete:
            if pressed and not event.isAutoRepeat():
                self._owns_delete_key = (event.modifiers() == Qt.KeyboardModifier.NoModifier
                                         and self._delete_selected())
            handled = self._owns_delete_key
            if not pressed and not event.isAutoRepeat():
                self._owns_delete_key = False
            return handled
        elif key == Qt.Key.Key_Escape and pressed:
            if self._endpoint_edit is not None:
                self._endpoint_edit = None
                self.schedule()
                return True
            if self.pending is not None:
                self._cancel_pending()
                self.schedule()
                return True
            if self.active_tool is not None:
                self._activate(None)
                return True
            if self.selected_trace is not None:
                self.selected_trace = None
                self.schedule()
        return False

    def _pointer_press(self, position, modifiers):
        if modifiers != Qt.KeyboardModifier.NoModifier:
            self._gesture = None
            return False
        endpoint = self._line_endpoint_at(position)
        if endpoint is not None:
            self._endpoint_edit = endpoint
            return True
        trace = self._hit_trace(position) if self.selection_enabled else None
        drawing = trace is None and self.active_tool is not None and self._image_position(position) is not None
        draw_lasso = drawing and self.active_tool in _LASSO_TOOLS
        native_layer = self.viewer.layers.selection.active
        native_editing = getattr(native_layer, 'mode', 'pan_zoom') != 'pan_zoom'
        # Native edit modes act on press. Capture the paired events when this
        # gesture targets a measurement so it cannot edit an annotation too.
        captured = draw_lasso or native_editing and (drawing or trace is not None)
        self._gesture = _PointerGesture(position, trace, draw_lasso, captured)
        if draw_lasso:
            self._place_point(position)
        return captured

    def _pointer_move(self, event):
        position = self._mouse_position(event)
        if self._endpoint_edit is not None:
            self._move_endpoint(position)
            return True
        gesture = self._gesture
        if gesture is not None and np.linalg.norm(position - gesture.start) >= QApplication.startDragDistance():
            gesture.dragged = True
        tracking = gesture.draw_lasso if gesture is not None else event.buttons() == Qt.MouseButton.NoButton
        if self.pending is not None and tracking:
            self._track_cursor(position)
        elif self.preview is not None:
            self.preview = None
            self.schedule()
        return gesture is not None and gesture.captured

    def _pointer_release(self, position):
        if self._endpoint_edit is not None:
            self._move_endpoint(position)
            edit, self._endpoint_edit = self._endpoint_edit, None
            measured = self._trace_tile(edit.trace)
            if (measured is not None and not np.array_equal(edit.trace.points, edit.points)
                    and np.linalg.norm(np.diff(edit.points, axis=0)) > 1e-8):
                replacement = replace(edit.trace, points=edit.points)
                if self._measure(replacement, measured):
                    traces = self.traces[self.scene]
                    self._commit([replacement if trace is edit.trace else trace for trace in traces])
                    self.selected_trace = replacement
            self.schedule()
            return True
        gesture, self._gesture = self._gesture, None
        if gesture is None:
            return False
        dragged = gesture.dragged or np.linalg.norm(position - gesture.start) >= QApplication.startDragDistance()
        if gesture.draw_lasso and self._lasso_dragging and self.pending is not None:
            if len(self.pending.points) >= 3:
                self._finish_lasso(position)
            self._lasso_dragging = False
        if not dragged:
            if self.selection_enabled:
                self.selected_trace = gesture.trace if self._trace_tile(gesture.trace) is not None else None
                self.schedule()
            if gesture.trace is None and self.active_tool in _TOOL_GROUPS['line'][2]:
                self._place_point(position)
        # Let napari see the complete gesture for native canvas interactions.
        return gesture.captured

    def _line_endpoint_at(self, position):
        trace = self.selected_trace
        measured = self._trace_tile(trace)
        if not self.selection_enabled or measured is None or trace.mode in _LASSO_TOOLS:
            return None
        world = measured.reference.to_world(trace.points) + measured.tile.offset
        distances = np.linalg.norm(self._project(self._transform(), world) - position, axis=1)
        endpoint = int(np.argmin(distances))
        if distances[endpoint] <= 8:
            return _EndpointEdit(trace, endpoint, trace.points.copy())
        return None

    def _move_endpoint(self, position):
        edit = self._endpoint_edit
        measured = self._trace_tile(edit.trace)
        if measured is not None:
            world = self._transform().imap(position)[:2][::-1] - measured.tile.offset
            reference = measured.reference
            edit.points[edit.index] = np.clip(reference.to_data(world), -0.5, reference.shape - 0.5)
            self.schedule()

    @staticmethod
    def _mouse_position(event):
        point = event.position() if hasattr(event, 'position') else event.localPos()
        return np.array([point.x(), point.y()])

    def _transform(self):
        view = self.canvas.view
        return view.transform * view.scene.transform

    def _image_position(self, screen):
        world = self._transform().imap(screen)[:2][::-1]
        for key, measured in self.tiles.items():
            tile = measured.tile
            if np.any(world < tile.bounds[0]) or np.any(world > tile.bounds[1]):
                continue
            reference = measured.reference
            point = reference.to_data(world - tile.offset)
            if np.any(point < -0.5) or np.any(point > reference.shape - 0.5):
                continue
            return key, measured, point
        return None

    def _same_trace(self, key, measured):
        return self.pending is not None and not self.pending.stale and (
            self.pending.tile_key, self.pending.calibration_layer, self.pending.axes
        ) == (key, measured.reference.layer, measured.reference.axes)

    def _place_point(self, screen):
        hit = self._image_position(screen)
        if hit is None:
            return
        key, measured, point = hit
        if not self._same_trace(key, measured):
            reference = measured.reference
            self._cancel_pending()
            sample_context = self._sample_context(measured)
            dims = self.viewer.dims
            # napari right-aligns layer axes. Leading dimensions supplied only
            # by an annotation must not become part of an image measurement.
            layers = tuple(c.layer for c in measured.calibrations)
            channels = tuple(label for layer in layers for label in (
                [f'{layer.name} · {c}' for c in 'RGB'] if layer.rgb else [layer.name]))
            source = max(layers, key=lambda layer: layer.ndim)
            offset = dims.ndim - source.ndim
            units = tuple(map(str, dims.units[offset:])) if dims.units is not None else (None,) * source.ndim
            self.pending = _Trace(key, reference.layer, reference.axes, point[None, :],
                                  self.active_tool, self._slice_step(measured), sample_context=sample_context,
                                  source_names=tuple(layer.name for layer in layers),
                                  channel_names=channels,
                                  revisions=tuple((layer, _revision(layer)) for layer in layers),
                                  frame=tuple(dims.current_step[offset:]), frame_axes=tuple(source.axis_labels),
                                  frame_units=units, order=tuple(a - offset for a in dims.order if a >= offset),
                                  margins=(tuple(dims.margin_left[offset:]), tuple(dims.margin_right[offset:])))
            if self.active_tool in _LASSO_TOOLS:
                self._lasso_dragging = True
                self._lasso_vertex_screen = screen
            self.schedule()
        elif self.active_tool in _LASSO_TOOLS:
            self._finish_lasso(screen)
        elif np.linalg.norm(point - self.pending.points[0]) > 1e-8:
            self.pending.points = np.vstack((self.pending.points, point))
            self._finish_trace(measured)

    def _track_cursor(self, screen):
        hit = self._image_position(screen)
        self.preview = None
        if hit is not None and self._same_trace(*hit[:2]):
            self.preview = hit[2]
            if (self.active_tool in _LASSO_TOOLS and np.linalg.norm(screen - self._lasso_vertex_screen)
                    > get_settings().experimental.lasso_vertex_distance):
                self.pending.points = np.vstack((self.pending.points, self.preview))
                self._lasso_vertex_screen = screen
        self.schedule()

    def _finish_lasso(self, screen):
        trace = self.pending
        hit = self._image_position(screen)
        points = trace.points
        if hit is not None and self._same_trace(*hit[:2]) and np.linalg.norm(hit[2] - points[-1]) > 1e-8:
            points = np.vstack((points, hit[2]))
        if len(points) >= 3 and np.linalg.norm(points[-1] - points[0]) < 1e-8:
            points = points[:-1]
        if len(points) < 3:
            self._cancel_pending()
            self.schedule()
            return
        simplified = rdp(np.vstack((points, points[0])), epsilon=get_settings().experimental.rdp_epsilon)[:-1]
        trace.points = simplified if len(simplified) >= 3 else points
        trace.pixel_area = _polygon_area(trace.points)
        if trace.pixel_area <= 1e-8:
            self._cancel_pending()
            self.schedule()
            return
        self._finish_trace(self.tiles[trace.tile_key])

    def _finish_trace(self, measured):
        trace = self.pending
        self._cancel_pending()
        if self._measure(trace, measured):
            self._commit([*self.traces.get(self.scene, ()), trace])
        self.schedule()

    def _measure(self, trace, measured):
        if trace.stale:
            return False
        world = measured.reference.to_world(trace.points)
        try:
            if trace.mode == 'area_mean':
                results = area_samples(measured.calibrations, self.viewer.dims, world)
                trace.values = channel_means(results, trace.channel_names)
                trace.label = mean_label(trace.values)
            elif trace.mode in ('profile', 'line_mean'):
                fractions, results = line_profile(measured.calibrations, self.viewer.dims, world)
                if trace.mode == 'line_mean':
                    trace.values = channel_means(results, trace.channel_names)
                    trace.label = mean_label(trace.values)
                else:
                    trace.physical_size = measured.physical_length(world[1] - world[0])
                    trace.profile = (fractions, [(name, values, color) for name, (_, values, color)
                                                 in zip(trace.channel_names, results, strict=True)])
                    self._show_profile(trace)
            elif trace.mode == 'ruler':
                trace.physical_size = measured.physical_length(world[1] - world[0])
            else:
                trace.physical_size = measured.physical_area(trace.pixel_area)
        except (IndexError, OSError, RuntimeError, TypeError, ValueError) as error:
            show_warning(f'Could not measure fluorescence intensity: {error}')
            return False
        return True

    def _show_profile(self, trace):
        if self.profile_window is not None:
            self.profile_window.close()
        distance, results, unit = trace.profile_data(self.uses_physical_units)
        self._profile_trace = trace
        self.profile_window = ProfileDialog(distance, results, unit, self.canvas.native.window())
        self.profile_window.finished.connect(self._profile_closed)
        self.profile_window.show()

    def _profile_closed(self, result=None):
        self.profile_window = None
        self._profile_trace = None

    def clear(self):
        if self.scene is not None and self.traces.get(self.scene):
            self._commit([])
        self.selected_trace = None
        self._cancel_pending()
        self.schedule()

    def _delete_selected(self):
        trace = self.selected_trace
        if not self.selection_enabled or self._trace_tile(trace) is None:
            return False
        traces = self.traces.get(self.scene, ())
        if trace not in traces:
            return False
        self._commit([entry for entry in traces if entry is not trace])
        self.selected_trace = None
        self.schedule()
        return True

    def _commit(self, traces, scene=None):
        scene = self.scene if scene is None else scene
        history = self._history.setdefault(scene, [])
        history.append(tuple(self.traces.get(scene, ())))
        del history[:-40]
        self.traces[scene] = traces
        self.results_changed.emit()
        self.schedule()

    def record_time_series(self, scene, trace, rows):
        traces = self.traces.get(scene, ())
        if trace not in traces or trace.stale:
            return False
        samples = {(frame, slot): value for frame, slot, value in (*trace.samples, *rows)}
        replacement = replace(trace, samples=tuple((frame, slot, samples[(frame, slot)])
                                                    for frame, slot in sorted(samples)))
        if self.selected_trace is trace:
            self.selected_trace = replacement
        self._commit([replacement if entry is trace else entry for entry in traces], scene=scene)
        return True

    def undo(self):
        history = self._history.get(self.scene) if self.scene is not None else None
        if history:
            self.traces[self.scene] = list(history.pop())
            self.selected_trace = None
            self.results_changed.emit()
            self.schedule()

    def schedule(self, event=None):
        if self._menu_alive and not self.timer.isActive():
            self.timer.start(0)

    def _stop_updates(self):
        self._menu_alive = False
        self.timer.stop()

    @staticmethod
    def _project(transform, world):
        return transform.map(np.asarray(world)[..., ::-1])[..., :2]

    def _scale_bar_data(self, transform, measured):
        projected = self._project(transform, measured.tile.bounds)
        left, top = np.maximum(projected.min(axis=0), 0)
        right, bottom = np.minimum(projected.max(axis=0), self.canvas._scene_canvas.size)
        if right - left < 60 or bottom - top < 32:
            return None
        right -= 12
        bottom -= 11
        world = transform.imap(np.array([[right, bottom], [right + 1, bottom]]))[:, :2][:, ::-1]
        micrometers_per_pixel = measured.physical_length(world[1] - world[0])
        if not micrometers_per_pixel or not np.isfinite(micrometers_per_pixel):
            return None
        maximum = min(120, (right - left) * 0.45) * micrometers_per_pixel
        power = 10.0 ** floor(log10(maximum))
        length = max((value for value in (1, 2, 5) if value <= maximum / power), default=1) * power
        start = np.array([right - length / micrometers_per_pixel, bottom])
        end = np.array([right, bottom])
        return self._segments(start, end, (0, 1)), _physical_label(length), (start + end) / 2 - (0, 16)

    @staticmethod
    def _segments(start, end, normal):
        tick = np.asarray(normal) * 4
        return np.asarray([start, end, start - tick, start + tick, end - tick, end + tick])

    def _trace_tile(self, trace):
        if trace is None or trace.stale:
            return None
        measured = self.tiles.get(trace.tile_key)
        if measured is None:
            return None
        reference = measured.reference
        if reference.layer is not trace.calibration_layer or reference.axes != trace.axes:
            return None
        if trace.mode != 'ruler' and trace.slice_step != self._slice_step(measured):
            return None
        if trace.mode in _INTENSITY_TOOLS and trace.sample_context != self._sample_context(measured):
            return None
        return measured

    def _hit_trace(self, position):
        if self.scene is None:
            return None
        transform = self._transform()
        best, best_distance = None, 7.0
        for trace in reversed(self.traces.get(self.scene, ())):
            measured = self._trace_tile(trace)
            if measured is None:
                continue
            world = measured.reference.to_world(trace.points) + measured.tile.offset
            path = self._project(transform, world)
            if trace.mode in _LASSO_TOOLS:
                path = np.vstack((path, path[0]))
            starts, steps = path[:-1], np.diff(path, axis=0)
            delta = position - starts
            lengths_squared = np.einsum('ij,ij->i', steps, steps)
            projection = np.divide(np.einsum('ij,ij->i', delta, steps), lengths_squared,
                                   out=np.zeros_like(lengths_squared), where=lengths_squared > 0)
            offsets = delta - np.clip(projection, 0, 1)[:, None] * steps
            distance = np.min(np.linalg.norm(offsets, axis=1))
            if distance < best_distance:
                best, best_distance = trace, distance
        return best

    def _trace_data(self, transform, trace, *, pending=False):
        measured = self._trace_tile(trace)
        if measured is None:
            return None
        points = trace.points
        if pending and self.preview is not None:
            points = np.vstack((points, self.preview))
        world = measured.reference.to_world(points)
        screen = self._project(transform, world + measured.tile.offset)
        if len(screen) == 1:
            point = screen[0]
            cross = np.asarray([point - (4, 0), point + (4, 0), point - (0, 4), point + (0, 4)])
            return cross, '', point
        if trace.mode in _LASSO_TOOLS:
            path = screen if pending else np.vstack((screen, screen[0]))
            segments = np.stack((path[:-1], path[1:]), axis=1).reshape(-1, 2)
            label = '' if pending else trace.label
            if not pending and trace.mode == 'area':
                value, unit = trace.size(self.uses_physical_units)
                label = f'{value:.4g} {unit}'
            return segments, label, screen.mean(axis=0)
        start, end = screen
        direction = end - start
        length = np.linalg.norm(direction)
        if length == 0:
            return None
        direction /= length if direction[0] >= 0 else -length
        normal = np.array([direction[1], -direction[0]])
        label = '' if pending else trace.label
        if not pending and trace.mode == 'ruler':
            distance, unit = trace.size(self.uses_physical_units)
            label = _physical_label(distance) if unit == 'µm' else f'{distance:.4g} px'
        label_offset = 16 + 8 * label.count('\n')
        return (self._segments(start, end, normal), label, (start + end) / 2 + normal * label_offset,
                degrees(atan2(direction[1], direction[0])))

    def _set_marks(self, marks, data, *, selected_index=None):
        data = [mark for mark in data if mark is not None]
        while len(marks) > len(data):
            marks.pop().node.parent = None
        for index, mark in enumerate(data):
            if index == len(marks):
                marks.append(_Mark(self.root, self.font_info))
            marks[index].set_data(*mark, selected=index == selected_index)

    def _draw(self):
        self._sync_menu()
        transform = self._transform()
        bar_data = (self._scale_bar_data(transform, tile) for tile in self.tiles.values()) if self.settings.show_scale_bars else ()
        self._set_marks(self.bars, bar_data)
        traces = self.traces.get(self.scene, ()) if self.scene is not None else ()
        marks = []
        selected_index = None
        for trace in traces:
            edit = self._endpoint_edit
            preview = replace(trace, points=edit.points) if edit is not None and edit.trace is trace else trace
            mark = self._trace_data(transform, preview)
            if mark is not None and preview is not trace:
                mark = (mark[0], '', *mark[2:])
            if mark is not None:
                if trace is self.selected_trace:
                    selected_index = len(marks)
                marks.append(mark)
        if self.pending is not None:
            marks.append(self._trace_data(transform, self.pending, pending=True))
        self._set_marks(self.dimensions, marks, selected_index=selected_index)
        self._draw_handles(transform)
        self.canvas._scene_canvas.update()

    def _draw_handles(self, transform):
        trace = self.selected_trace
        measured = self._trace_tile(trace)
        data = []
        if self.selection_enabled and measured is not None and trace.mode not in _LASSO_TOOLS:
            points = self._endpoint_edit.points if self._endpoint_edit is not None else trace.points
            world = measured.reference.to_world(points) + measured.tile.offset
            square = np.array([[-4, -4], [4, -4], [4, -4], [4, 4], [4, 4], [-4, 4], [-4, 4], [-4, -4]])
            data = [(square + pos, '', pos) for pos in self._project(transform, world)]
        self._set_marks(self.handles, data)

    def close(self):
        self._activate(None)
        self._stop_updates()
        self.canvas.native.removeEventFilter(self)
        self.canvas.native.setMouseTracking(self._mouse_tracking)
        for event in self._events:
            event.disconnect(self.schedule)
        self.settings.events.ruler_units.disconnect(self._units_changed)
        self.viewer.events.theme.disconnect(self._sync_tool_icons)
        self.viewer.dims.events.point.disconnect(self._slice_changed)
        self.viewer.dims.events.margin_left.disconnect(self._projection_changed)
        self.viewer.dims.events.margin_right.disconnect(self._projection_changed)
        self._watch_projection(set())
        if self.profile_window is not None:
            self.profile_window.close()
        self.root.parent = None
        for button in (self.select_button, self.options, *(pair for pair, _ in self._split_buttons)):
            button.hide()
            button.deleteLater()
        self.deleteLater()
