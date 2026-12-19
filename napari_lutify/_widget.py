from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from os.path import abspath, normcase
from pathlib import Path
from sys import platform
from weakref import ReferenceType

import numpy as np
from napari import Viewer
from napari._app_model.actions._file import new_points, new_shapes
from napari._app_model.constants import MenuId
from napari._app_model.context import get_context
from napari._qt._qapp_model import build_qmodel_menu
from napari._qt.widgets.qt_viewer_dock_widget import QtViewerDockWidget
from napari.layers import Image, Labels, Layer, Shapes
from napari.layers._source import layer_source
from napari.layers.utils._link_layers import _UNLINKERS
from napari.qt import QtViewer
from napari.qt.threading import create_worker
from napari.settings import get_plugin_settings
from napari.utils.theme import get_system_theme, get_theme
from qtpy import QT6
from qtpy.QtCore import QItemSelectionModel, QRectF, QSignalBlocker, QSize, Qt, QTimer
from qtpy.QtGui import QPainter, QPalette, QPen
from qtpy.QtWidgets import (
    QAbstractItemView, QApplication, QButtonGroup, QComboBox, QDialog, QDialogButtonBox, QDockWidget, QFileDialog,
    QHBoxLayout, QHeaderView, QListWidget, QListWidgetItem, QMessageBox, QPushButton,
    QScrollArea, QStackedWidget, QStyle, QStyledItemDelegate,
    QStyleOptionViewItem, QToolButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from ._fluorescence import make_time_sampler
from ._icons import tool_icon
from ._lut_controls import LutPanel, channel_presentation, channel_presentations, readable_channel_color
from ._measurement_results import MeasurementRecord, MeasurementResults, time_range_dialog
from ._measurements import MeasurementOverlay, SuspendedMeasurements
from ._montage import ChannelMontage, ImageTile, displayed_bounds
from ._reader import PLUGIN_NAME, get_reader, lutify_metadata, read_microscopy


_APPEARANCES = ('Follow System', 'Light', 'Dark')
_CHILD_TYPES = ('Labels', 'Shapes', 'Points')


def _is_image_channel(layer):
    return isinstance(layer, Image) and not lutify_metadata(layer.metadata, 'child_image', False)


def _system_color_mode():
    if platform == 'win32':
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                                r'Software\Microsoft\Windows\CurrentVersion\Themes\Personalize') as key:
                use_light, _ = winreg.QueryValueEx(key, 'AppsUseLightTheme')
        except OSError:
            return 'light'
        return 'light' if use_light else 'dark'
    if QT6:
        return get_system_theme()
    background = QApplication.palette().color(QPalette.ColorRole.Window)
    return 'light' if background.lightness() >= 128 else 'dark'


class _VisibilityDelegate(QStyledItemDelegate):
    """Use a dot in the standard tree checkbox to indicate a visible layer."""

    def paint(self, painter, option, index):
        item = QStyleOptionViewItem(option)
        self.initStyleOption(item, index)
        if not item.features & QStyleOptionViewItem.ViewItemFeature.HasCheckIndicator:
            super().paint(painter, option, index)
            return
        style = item.widget.style()
        box = style.subElementRect(QStyle.SubElement.SE_ItemViewItemCheckIndicator, item, item.widget)
        visible = item.checkState == Qt.CheckState.Checked
        item.checkState = Qt.CheckState.Unchecked
        style.drawControl(QStyle.ControlElement.CE_ItemViewItem, item, painter, item.widget)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        ink = item.palette.color(QPalette.ColorRole.Text)
        border = item.palette.color(QPalette.ColorRole.Text)
        border.setAlpha(145)
        painter.setPen(QPen(border, 1))
        painter.setBrush(item.palette.color(QPalette.ColorRole.Base))
        painter.drawRoundedRect(QRectF(box).adjusted(0.5, 0.5, -0.5, -0.5), 3, 3)
        if visible:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(ink)
            painter.drawEllipse(box.center(), 3, 3)
        painter.restore()


@dataclass
class _ViewState:
    step: tuple
    order: tuple
    ndisplay: int
    margins: tuple
    center: tuple
    zoom: float
    angles: tuple


@dataclass(eq=False)
class _Scene:
    name: str
    layers: list[Layer] = field(default_factory=list)
    channel: Image | None = None
    active: Layer | None = None
    view: _ViewState | None = None
    montage_view: tuple | None = None

    @property
    def images(self):
        return [layer for layer in self.layers if _is_image_channel(layer)]

    @property
    def annotations(self):
        return [layer for layer in self.layers if not _is_image_channel(layer)]


@dataclass(eq=False)
class _FileGroup:
    name: str
    path: str | None
    scenes: dict = field(default_factory=dict)
    active_scene: object = None
    expanded: bool = False

    @property
    def scene(self):
        return self.scenes.get(self.active_scene)

    @property
    def layers(self):
        return self.scene.layers if self.scene is not None else []


class NapariLutify(QWidget):
    """A file browser with one active document in napari's native layer list."""

    def __init__(self, napari_viewer: Viewer):
        super().__init__()
        self.viewer = napari_viewer
        self._running = False
        self._sync = False
        self._groups = {}
        self._membership = {}
        self._layer_order = []
        self._visibility = {}
        self._blend_saved = {}
        self._suspended_links = {}
        self._layer_menu = None
        self._menu_scene = None
        self._child_menu_scene = None
        self._current = None
        self._pending = None
        self._result_worker = None
        self._result_request = None
        self._file_tree_rows = None
        self._file_items = {}
        self._child_items = {}
        self._show_timer = QTimer(self)
        self._show_timer.setSingleShot(True)
        self._show_timer.timeout.connect(self._start)
        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(self._stop_if_closed)
        self._appearance_timer = QTimer(self)
        self._appearance_timer.setInterval(1000)
        self._appearance_timer.timeout.connect(self._apply_appearance)
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.timeout.connect(self._refresh_files)
        self._view_timer = QTimer(self)
        self._view_timer.setSingleShot(True)
        self._view_timer.timeout.connect(self._refresh_geometry)

        self.setMinimumWidth(210)
        panel = QVBoxLayout(self)
        panel.setContentsMargins(10, 8, 10, 8)
        panel.setSpacing(5)
        toolbar = QHBoxLayout()
        open_button = QPushButton('Open Images…')
        open_button.clicked.connect(self._choose_files)
        toolbar.addWidget(open_button, 1)
        self.appearance = QComboBox()
        self.appearance.setAccessibleName('Appearance')
        self.appearance.setToolTip('Appearance')
        self.appearance.addItems(_APPEARANCES)
        self.appearance.activated.connect(self._set_appearance)
        toolbar.addWidget(self.appearance)
        panel.addLayout(toolbar)
        self.measurement_tools = QWidget()
        tools_layout = QHBoxLayout(self.measurement_tools)
        tools_layout.setContentsMargins(0, 0, 0, 0)
        tools_layout.setSpacing(3)
        tools_layout.addStretch(1)
        panel.addWidget(self.measurement_tools)
        self.file_list = QTreeWidget()
        self.file_list.setAccessibleName('Open image files and child layers')
        self.file_list.setColumnCount(2)
        self.file_list.setHeaderHidden(True)
        self.file_list.header().setStretchLastSection(False)
        self.file_list.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.file_list.header().setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        self.file_list.setColumnWidth(1, 82)
        self.file_list.setIndentation(17)
        self.file_list.setExpandsOnDoubleClick(False)
        self.file_list.setAlternatingRowColors(True)
        self.file_list.setItemDelegateForColumn(0, _VisibilityDelegate(self.file_list))
        self.file_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.file_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.file_list.customContextMenuRequested.connect(self._show_layer_menu)
        self._file_selection_timer = QTimer(self)
        self._file_selection_timer.setSingleShot(True)
        self._file_selection_timer.timeout.connect(self._select_file)
        self.file_list.itemSelectionChanged.connect(self._queue_file_selection)
        self.file_list.itemChanged.connect(self._toggle_child_visibility)
        self.file_list.itemExpanded.connect(self._remember_file_expansion)
        self.file_list.itemCollapsed.connect(self._remember_file_expansion)
        panel.addWidget(self.file_list, 1)

        self.series_box = QComboBox()
        self.series_box.setToolTip('Select a series or field of view')
        self.series_box.currentIndexChanged.connect(self._select_series)
        self.series_box.hide()
        panel.addWidget(self.series_box)
        self.results = MeasurementResults(self)
        self.results.jump_requested.connect(self._jump_to_result)
        self.results.profile_requested.connect(self._open_result_profile)
        self.results.time_requested.connect(self._request_t_range)
        self.results.cancel_requested.connect(self._cancel_t_range)
        panel.addWidget(self.results)

        actions = QHBoxLayout()
        self.close_file_button = QPushButton('Close File')
        self.close_file_button.clicked.connect(self._close_file)
        self.close_file_button.setEnabled(False)
        actions.addWidget(self.close_file_button)
        restore_button = QPushButton('Restore napari')
        restore_button.clicked.connect(self._close_browser)
        actions.addWidget(restore_button)
        panel.addLayout(actions)

        self.channel_bar = QWidget()
        bar_layout = QHBoxLayout(self.channel_bar)
        bar_layout.setContentsMargins(10, 4, 10, 4)
        self._channel_strip = QWidget()
        self._strip_layout = QHBoxLayout(self._channel_strip)
        self._strip_layout.setContentsMargins(0, 0, 0, 0)
        self._strip_layout.setSpacing(6)
        scroll = QScrollArea()
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setWidget(self._channel_strip)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFixedHeight(46)
        bar_layout.addWidget(scroll, 1)
        fit_button = QToolButton()
        fit_button.setText('Fit to View')
        fit_button.clicked.connect(self._fit)
        bar_layout.addWidget(fit_button)
        self.channel_bar.hide()

    @property
    def _scene(self):
        group = self._groups.get(self._current)
        return group.scene if group else None

    @property
    def _channel(self):
        return self._scene.channel if self._scene else None

    @contextmanager
    def _internal_change(self):
        previous = self._sync
        self._sync = True
        try:
            yield
        finally:
            self._sync = previous

    def showEvent(self, event):
        super().showEvent(event)
        self._show_timer.start(0)

    def hideEvent(self, event):
        super().hideEvent(event)
        self._hide_timer.start(0)

    def _dock(self):
        widget = self.parentWidget()
        while widget is not None and not isinstance(widget, QDockWidget):
            widget = widget.parentWidget()
        return widget

    def _start(self):
        if self._running or not self.isVisible():
            return
        dock = self._dock()
        main_window = dock.parentWidget() if dock is not None else None
        qt_viewer = main_window.findChild(QtViewer) if main_window is not None else None
        if qt_viewer is None:
            return
        canvas_layout = qt_viewer.dims.parentWidget().layout()
        dimensions_index = canvas_layout.indexOf(qt_viewer.dims)
        if dimensions_index < 0:
            return
        self.viewer = qt_viewer.viewer
        self._qt_viewer = qt_viewer
        self._running = True
        self._native_list = qt_viewer.dockLayerList
        self._native_list_hidden = self._native_list.isHidden()
        self._native_controls = qt_viewer.dockLayerControls
        self._native_controls_hidden = self._native_controls.isHidden()
        self._native_controls_action = self._native_controls.toggleViewAction()
        self._native_controls_action_visible = self._native_controls_action.isVisible()
        self._grid_enabled = self.viewer.canvas.grid.enabled
        prior_active = self.viewer.layers.selection.active
        main_window.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, dock)
        dock.setFloating(False)
        dock.title.title.setText(PLUGIN_NAME)
        self._native_list.hide()
        self._native_controls.hide()
        self._native_controls_action.setVisible(False)
        self.channel_controls = LutPanel()
        self.channel_controls.copy_requested.connect(self._copy_channel_settings)
        self._editing_page = QScrollArea()
        self._editing_page.setFrameShape(QScrollArea.Shape.NoFrame)
        self._editing_page.setWidgetResizable(True)
        self._editing_page.setMinimumSize(self.channel_controls.minimumSize())
        self._editing_page.setWidget(qt_viewer.controls)
        self._control_pages = QStackedWidget()
        self._control_pages.addWidget(self.channel_controls)
        self._control_pages.addWidget(self._editing_page)
        self._controls_dock = QtViewerDockWidget(
            qt_viewer, self._control_pages, name='Layer Controls',
            area='left', allowed_areas=['left', 'right'], close_btn=False,
            object_name='napari-lutify-controls', add_vertical_stretch=False,
        )
        main_window.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self._controls_dock)
        main_window.splitDockWidget(self._controls_dock, dock, Qt.Orientation.Vertical)
        self.viewer.window.window_menu.addAction(self._controls_dock.toggleViewAction())
        self._controls_dock.show()
        main_window.resizeDocks([self._controls_dock, dock], [720, 260], Qt.Orientation.Vertical)
        main_window.resizeDocks([dock], [325], Qt.Orientation.Horizontal)
        if canvas_layout.indexOf(self.channel_bar) < 0:
            canvas_layout.insertWidget(dimensions_index, self.channel_bar)
        self.viewer.canvas.grid.enabled = False
        self._montage = ChannelMontage(qt_viewer)
        self._native_scale_bar_visible = self.viewer.canvas.overlays.scale_bar.visible
        self.viewer.canvas.overlays.scale_bar.visible = False
        for layer in self.viewer.layers:
            key, series = self._register(layer)
            if isinstance(layer, Image):
                self._current = key
                self._groups[key].active_scene = series
        settings = get_plugin_settings(PLUGIN_NAME)
        self._measurements = MeasurementOverlay(qt_viewer.canvas, self.viewer, settings.measurements, self.measurement_tools)
        suspended = getattr(qt_viewer, '_lutify_measurements', None)
        if suspended is not None:
            suspended.restore(self.viewer.layers, self._measurements, {
                layer: self._groups[key].scenes[series] for layer, (key, series) in self._membership.items()
            })
            del qt_viewer._lutify_measurements
        self._measurements.tile_requested.connect(self._select_channel)
        self._measurements.results_changed.connect(self._refresh_results)
        self._appearance_settings = settings.appearance
        for emitter, callback in self._subscriptions():
            emitter.connect(callback)
        self._apply_appearance()
        target = self._membership.get(prior_active)
        if target is None and self._groups:
            key = next(iter(self._groups))
            target = (key, self._groups[key].active_scene)
        if target is not None:
            self._groups[target[0]].scenes[target[1]].active = prior_active
            self._current = None
            self._activate(*target, capture=False)
        else:
            self._refresh_ui()

    def _subscriptions(self):
        events = self.viewer.layers.events
        return (
            (events.inserting, self._before_layer_change),
            (events.removing, self._before_layer_change),
            (events.inserted, self._layer_inserted),
            (events.removed, self._layer_removed),
            (events.reordered, self._layers_reordered),
            (self.viewer.layers.selection.events.active, self._selection_changed),
            (self.viewer.events.theme, self._sync_appearance),
            (self._appearance_settings.events.mode, self._apply_appearance),
            (self.viewer.dims.events.order, self._geometry_changed),
            (self.viewer.dims.events.ndisplay, self._geometry_changed),
            (self.viewer.canvas.grid.events.enabled, self._grid_changed),
        )

    def _layer_subscriptions(self, layer):
        geometry = ('data', 'scale', 'translate', 'rotate', 'shear', 'affine', 'units', 'axis_labels')
        return tuple((getattr(layer.events, name), self._geometry_changed) for name in geometry) + (
            (layer.events.visible, self._visibility_changed),
            (layer.events.blending, self._blending_changed),
            (layer.events.name, self._name_changed),
        )

    def _register(self, layer, *, native_insert=False):
        if layer in self._membership:
            return self._membership[layer]
        parent = layer.source.parent
        if isinstance(parent, ReferenceType):
            parent = parent()
        inherited = self._membership.get(parent)
        path = layer.source.path
        associated_path = lutify_metadata(layer.metadata, 'document_path')
        if path:
            key = normcase(abspath(path))
            group = self._groups.setdefault(key, _FileGroup(Path(path).name, path))
            series = lutify_metadata(layer.metadata, 'scene', group.active_scene if group.active_scene is not None else 0)
        elif inherited is not None:
            key, series = inherited
            group = self._groups[key]
        elif associated_path:
            key = normcase(abspath(associated_path))
            group = self._groups.setdefault(key, _FileGroup(Path(associated_path).name, associated_path))
            series = lutify_metadata(layer.metadata, 'document_scene', 0)
        elif self._scene is not None and (
            not _is_image_channel(layer) or layer.source.widget is not None or self._menu_scene is self._scene
        ):
            key = self._current
            group = self._groups[key]
            series = group.active_scene
        else:
            key, series = id(layer), 0
            group = self._groups.setdefault(key, _FileGroup(layer.name, None))
        scene_name = lutify_metadata(layer.metadata, 'scene_name', f'Series {len(group.scenes) + 1}')
        scene = group.scenes.setdefault(series, _Scene(scene_name))
        if group.active_scene is None:
            group.active_scene = series
        if not path and group.path is not None:
            layer.metadata['napari_lutify_document_path'] = group.path
            layer.metadata['napari_lutify_document_scene'] = series
        if not path and isinstance(layer, Labels):
            self._align_derived_labels(layer, scene.images)
        if (isinstance(layer, Image) and scene.images
                and (scene is self._child_menu_scene or inherited and not _is_image_channel(parent))):
            # A converted mask stays a child unless it restores the only image.
            layer.metadata['napari_lutify_child_image'] = True
        next_layer = None
        if native_insert:
            layers = list(self.viewer.layers)
            next_layer = next((other for other in layers[layers.index(layer) + 1:] if other in scene.layers), None)
        if next_layer is not None:
            scene.layers.insert(scene.layers.index(next_layer), layer)
            self._layer_order.insert(self._layer_order.index(next_layer), layer)
        else:
            if native_insert and scene.layers:
                self._layer_order.insert(self._layer_order.index(scene.layers[-1]) + 1, layer)
            else:
                self._layer_order.append(layer)
            scene.layers.append(layer)
        self._membership[layer] = (key, series)
        self._visibility[layer] = layer.visible
        for emitter, callback in self._layer_subscriptions(layer):
            emitter.connect(callback)
        return key, series

    def _align_derived_labels(self, layer, images):
        """Default pixel-coordinate masks of matching shape inherit image geometry."""
        if (any(str(unit) != 'pixel' for unit in layer.units)
                or not np.allclose(layer.scale, 1) or not np.allclose(layer.translate, 0)
                or not np.allclose(layer.rotate, np.eye(layer.ndim)) or not np.allclose(layer.shear, 0)
                or not np.allclose(layer.affine.affine_matrix, np.eye(layer.ndim + 1))):
            return
        shape = tuple(layer.data.shape) if not layer.multiscale else tuple(layer.data[0].shape)
        matches = [image for image in images if image.ndim == layer.ndim and
                   tuple((image.data[0] if image.multiscale else image.data).shape[:image.ndim]) == shape]
        if not matches:
            return
        reference = matches[0]
        # Apply only when all same-shape channels share a common transform.
        if any(image.units != reference.units or not np.allclose(image.affine.affine_matrix, reference.affine.affine_matrix)
               or not np.allclose(image.scale, reference.scale) or not np.allclose(image.translate, reference.translate)
               or not np.allclose(image.rotate, reference.rotate) or not np.allclose(image.shear, reference.shear)
               for image in matches[1:]):
            return
        with self._internal_change():
            layer.units = reference.units
            layer.scale = reference.scale
            layer.translate = reference.translate
            layer.rotate = reference.rotate
            layer.shear = reference.shear
            layer.affine = reference.affine.affine_matrix.copy()
            if layer._has_default_axis_labels():
                layer.axis_labels = reference.axis_labels

    def _unregister(self, layer):
        target = self._membership.pop(layer, None)
        if target is None:
            return
        key, series = target
        group = self._groups[key]
        scene = group.scenes[series]
        scene.layers.remove(layer)
        for pair in tuple(self._suspended_links):
            if layer in pair:
                del self._suspended_links[pair]
        self._layer_order.remove(layer)
        self._visibility.pop(layer, None)
        for emitter, callback in self._layer_subscriptions(layer):
            emitter.disconnect(callback)
        if layer in self._blend_saved:
            layer.blending = self._blend_saved.pop(layer)
        if scene.channel is layer:
            scene.channel = None
        if scene.active is layer:
            scene.active = None
        # A native conversion or split can remove the last layer before
        # inserting its replacement. Keep its file and series until then.
        if scene is not self._menu_scene:
            self._prune_scene(key, series)

    def _prune_scene(self, key, series):
        group = self._groups[key]
        if not group.scenes[series].layers:
            del group.scenes[series]
            if group.active_scene == series:
                group.active_scene = next(iter(group.scenes), None)
        if not group.scenes:
            del self._groups[key]

    def _before_layer_change(self, event=None):
        if self._running and not self._sync and not self._refresh_timer.isActive():
            self._capture_view()

    def _layer_inserted(self, event):
        if self._sync or not self._running:
            return
        key, series = self._register(event.value, native_insert=True)
        if key != self._current:
            self._pending = (key, self._groups[key].active_scene)
        elif self._scene is not None and event.value in self._scene.annotations:
            self._scene.active = event.value
            self._groups[key].expanded = True
        self._refresh_timer.start(0)

    def _layer_removed(self, event):
        if self._sync or not self._running:
            return
        self._montage.discard(event.value)
        self._unregister(event.value)
        self._refresh_timer.start(0)

    def _layers_reordered(self, event=None):
        if self._sync or self._scene is None or not self._running:
            return
        scene = self._scene
        active = [layer for layer in self.viewer.layers if layer in scene.layers]
        if len(active) == len(scene.layers):
            scene.layers[:] = active
            order = iter(active)
            members = set(active)
            self._layer_order[:] = [next(order) if layer in members else layer for layer in self._layer_order]
        self._refresh_timer.start(0)

    def _name_changed(self, event):
        if self._sync or not self._running:
            return
        target = self._membership.get(event.source)
        if target is not None:
            group = self._groups[target[0]]
            if group.path is None and event.source is group.scene.layers[0]:
                group.name = event.source.name
        self._refresh_timer.start(0)

    def _capture_view(self):
        scene = self._scene
        if scene is None:
            return
        current = self.viewer.layers.selection.active
        if current in scene.layers:
            scene.active = current
        dims, camera = self.viewer.dims, self.viewer.scene.camera
        scene.view = _ViewState(tuple(dims.current_step), tuple(dims.order), dims.ndisplay,
                                (tuple(dims.margin_left), tuple(dims.margin_right)),
                                tuple(camera.center), camera.zoom, tuple(camera.angles))

    def _restore_view(self, scene):
        dims = self.viewer.dims
        state = scene.view
        if state is None:
            dims.ndisplay = 2
            dims.order = tuple(range(dims.ndim))
            dims.margin_left = dims.margin_right = (0.0,) * dims.ndim
            steps = [(count - 1) // 2 for count in dims.nsteps]
            group = self._groups[self._current]
            if group.path and Path(group.path).suffix.lower() == '.nd2' and scene.images:
                # Map the image's time axis onto napari's right-aligned axes.
                # A stack without a time axis starts at its first plane.
                image = scene.images[0]
                offset = dims.ndim - image.ndim
                hidden = [axis for axis in dims.not_displayed if axis >= offset]
                if hidden:
                    time = next((axis for axis in hidden
                                 if image.axis_labels[axis - offset].casefold() in ('t', 'time')), hidden[0])
                    steps[time] = 0
            dims.current_step = tuple(steps)
            return
        dims.ndisplay = state.ndisplay
        if len(state.order) == dims.ndim:
            dims.order = state.order
        steps = (0,) * max(0, dims.ndim - len(state.step)) + state.step[-dims.ndim:]
        steps = tuple(max(0, min(step, n - 1)) for step, n in zip(steps, dims.nsteps))
        dims.set_current_step(tuple(range(dims.ndim)), steps)
        dims.margin_left, dims.margin_right = (
            (0.0,) * max(0, dims.ndim - len(side)) + side[-dims.ndim:] for side in state.margins
        )

    def _remember_links(self, departing):
        # LayerList.remove unlinks the layer. In napari 0.9.2 only the link
        # registry exposes the actual attribute subset for each pair.
        if not departing:
            return
        for left, right, attribute in tuple(_UNLINKERS):
            a, b = left(), right()
            if (a in departing or b in departing) and a in self._membership and b in self._membership:
                pair = tuple(sorted((a, b), key=id))
                self._suspended_links.setdefault(pair, set()).add(attribute)

    def _restore_links(self):
        for pair, attributes in tuple(self._suspended_links.items()):
            if all(layer in self.viewer.layers for layer in pair):
                self.viewer.layers.link_layers(pair, attributes)
                del self._suspended_links[pair]

    def _refresh_files(self):
        if not self._running or self._sync:
            return
        self._refresh_timer.stop()
        target, self._pending = self._pending, None
        # A native import adds layers before its deferred tree refresh. If
        # the user already picked another file, honor that click directly,
        # keeping the view captured before the import changed the dimensions.
        if self._file_selection_timer.isActive():
            item = self._selected_file_item()
            if item is not None and self._switching_file(item):
                self._select_file(capture=False)
                return
        if target is None or target[0] not in self._groups:
            key = self._current if self._current in self._groups else next(iter(self._groups), None)
            target = (key, self._groups[key].active_scene) if key is not None else (None, None)
        self._activate(*target, capture=False)

    def _activate(self, key, series=None, *, capture=True, selected_layers=None):
        self._file_selection_timer.stop()
        self._refresh_timer.stop()
        self._pending = None
        previous = self._scene
        if capture:
            self._capture_view()
        group = self._groups.get(key)
        scene = group.scenes.get(series) if group else None
        changed = previous is not scene
        desired = scene.layers if scene is not None else []
        membership_changed = tuple(self.viewer.layers) != tuple(desired)
        if changed or membership_changed:
            self._view_timer.stop()
            if changed and self._qt_viewer.dims.is_playing:
                self._qt_viewer.dims.stop()
            self._montage.clear()
        with self._internal_change():
            if changed or membership_changed:
                self._restore_blending()
            departing = [layer for layer in self.viewer.layers if layer not in desired]
            self._remember_links(set(departing))
            # Let napari synchronize the GPU and collect resources once
            # for the departing scene before building the next one.
            if departing:
                with self.viewer.layers.batched_update():
                    for layer in departing:
                        layer.visible = self._visibility.get(layer, layer.visible)
                        self.viewer.layers.remove(layer)
            for layer in desired:
                if layer not in self.viewer.layers:
                    self.viewer.add_layer(layer)
            self._restore_links()
            self._current = key
            if group is not None:
                group.active_scene = series
            if scene is not None:
                if changed or membership_changed:
                    self._restore_view(scene)
                if selected_layers is not None:
                    self.viewer.layers.selection = selected_layers
                elif changed or scene.active is not None or len(self.viewer.layers.selection) <= 1:
                    if scene.active not in desired:
                        scene.active = scene.channel if scene.channel in desired else next(iter(desired), None)
                    self.viewer.layers.selection.active = scene.active
            else:
                self.viewer.layers.selection.clear()
        self._refresh_ui()
        self._apply_view(fit=changed or membership_changed)
        if (changed or membership_changed) and scene is not None and scene.view is not None:
            camera = self.viewer.scene.camera
            camera.center, camera.zoom, camera.angles = scene.view.center, scene.view.zoom, scene.view.angles

    def _refresh_ui(self):
        group = self._groups.get(self._current)
        scene = self._scene
        self._refresh_file_tree()
        with QSignalBlocker(self.series_box):
            self.series_box.clear()
            if group is not None:
                for index, (key, item) in enumerate(group.scenes.items(), start=1):
                    self.series_box.addItem(f'{index}. {item.name}', key)
                    if key == group.active_scene:
                        self.series_box.setCurrentIndex(index - 1)
        self.series_box.setVisible(group is not None and len(group.scenes) > 1)
        images = scene.images if scene is not None else []
        self.channel_controls.set_layers(images, retained=self._membership)
        self.close_file_button.setEnabled(group is not None)
        self._build_channel_bar(images)
        self._refresh_results()

    def _refresh_results(self):
        physical_units = self._measurements.uses_physical_units
        records = [
            MeasurementRecord(key, series, scene, group.path or group.name, scene.name, trace, physical_units,
                              trace.stale)
            for key, group in self._groups.items()
            for series, scene in group.scenes.items()
            for trace in self._measurements.traces.get(scene, ())
            if trace.calibration_layer in scene.images and (
                trace.sample_context is None or all(layer in scene.images for layer, _ in trace.sample_context[0])
            )
        ]
        self.results.set_records(records)

    def _jump_to_result(self, record):
        group = self._groups.get(record.key)
        if group is None or group.scenes.get(record.series) is not record.scene:
            return None
        trace = record.trace
        scene = record.scene
        if trace.stale:
            self.results.status.setText('Source changed. Draw a new measurement on the current image.')
            self.results.status.show()
            return None
        if not self.results.busy:
            self.results.status.hide()
        if trace.calibration_layer not in scene.images:
            return None
        if scene is not self._scene:
            self._activate(record.key, record.series)
        dims = self.viewer.dims
        with self._internal_change():
            dims.ndisplay = 2
            offset = dims.ndim - len(trace.order)
            if offset < 0:
                return None
            dims.order = tuple(range(offset)) + tuple(axis + offset for axis in trace.order)
            dims.margin_left = dims.margin_left[:offset] + trace.margins[0]
            dims.margin_right = dims.margin_right[:offset] + trace.margins[1]
            dims.set_current_step(tuple(range(offset, dims.ndim)), trace.frame)
        if trace.sample_context is not None:
            source_modes, _ = trace.sample_context
            for layer, mode in source_modes:
                if layer in scene.images:
                    layer.projection_mode = mode
            if trace.tile_key is None:
                visible = {layer for layer, _ in source_modes}
                for layer in scene.images:
                    self._visibility[layer] = layer in visible
        self._select_channel(trace.tile_key)
        self._view_timer.stop()
        measured = self._measurements._trace_tile(trace)
        if measured is not None:
            camera = self.viewer.scene.camera
            world = measured.reference.to_world(trace.points) + measured.tile.offset
            screen = self._measurements._project(self._measurements._transform(), world)
            span = np.maximum(np.ptp(screen, axis=0), 1)
            factor = (np.asarray(self._measurements.canvas._scene_canvas.size) * 0.8 / span).min()
            camera.zoom *= min(1, factor)
            center = (world.min(axis=0) + world.max(axis=0)) / 2
            camera.center = (*camera.center[:-2], *center)
            self._measurements.selected_trace = trace
            self._measurements.select_button.setChecked(True)
            self._measurements.schedule()
        return measured

    def _open_result_profile(self, record):
        if record.trace.profile is not None and not record.trace.stale:
            self._measurements._show_profile(record.trace)

    def _request_t_range(self, record):
        if self._result_worker is not None or record.trace.stale:
            return
        measured = self._jump_to_result(record)
        dims = self.viewer.dims
        axis = record.time_axis
        if axis is not None:
            axis += dims.ndim - len(record.trace.order)
        if measured is None or axis is None or axis not in dims.not_displayed or dims.nsteps[axis] < 2:
            QMessageBox.information(self, 'Measure T Range', 'Select an area on a 2D slice of a time series.')
            return
        frames = time_range_dialog(self, dims.nsteps[axis])
        if frames is not None and not record.trace.stale:
            self._start_t_range(record, measured, axis, *frames)

    def _start_t_range(self, record, measured, axis, first, last):
        world = measured.reference.to_world(record.trace.points)
        sample = make_time_sampler(measured.calibrations, self.viewer.dims, world, axis)
        worker = create_worker(sample, first, last, _start_thread=False, _ignore_errors=True)
        self._result_worker = worker
        self._result_request = (record, first, last)
        worker.yielded.connect(self._t_range_progress)
        worker.returned.connect(self._t_range_ready)
        worker.errored.connect(self._t_range_error)
        worker.aborted.connect(self._t_range_aborted)
        worker.finished.connect(self._t_range_finished)
        self.results.set_busy(True, f'Measuring T {first}–{last}…')
        worker.start()

    def _t_range_progress(self, frame):
        if self._running and self._result_request is not None:
            _, first, last = self._result_request
            self.results.set_busy(True, f'Measured {frame - first + 1}/{last - first + 1} frames')

    def _t_range_ready(self, rows):
        if self._running and self._result_request is not None:
            record, _, _ = self._result_request
            group = self._groups.get(record.key)
            if record.trace.stale:
                self.results.set_busy(False, 'Source changed. Time series discarded.')
            elif (group is not None and group.scenes.get(record.series) is record.scene
                    and self._measurements.record_time_series(record.scene, record.trace, rows)):
                self.results.set_busy(False, 'Time series added to results.')
            else:
                self.results.set_busy(False, 'The area was removed before sampling finished.')

    def _t_range_error(self, error):
        if self._running and self._result_request is not None:
            self.results.set_busy(False, f'Could not measure the time series: {error}')

    def _t_range_aborted(self):
        if self._running and self._result_request is not None:
            self.results.set_busy(False, 'Time series measurement cancelled.')

    def _t_range_finished(self):
        self._result_worker = None
        self._result_request = None

    def _cancel_t_range(self):
        if self._result_worker is not None:
            self._result_worker.quit()

    def _set_appearance(self, index):
        mode = self.appearance.itemText(index)
        if self._appearance_settings.mode == mode:
            self._apply_appearance()
        else:
            self._appearance_settings.mode = mode

    def _apply_appearance(self, event=None):
        mode = self._appearance_settings.mode
        self.appearance.setCurrentText(mode)
        if mode == 'Follow System':
            if not self._appearance_timer.isActive():
                self._appearance_timer.start()
            color_mode = _system_color_mode()
        else:
            self._appearance_timer.stop()
            color_mode = mode.lower()
        theme = f'lutify-windows-{color_mode}'
        if self.viewer.theme != theme:
            self.viewer.theme = theme

    def _sync_appearance(self, event=None):
        self._refresh_file_tree()
        if self._scene is not None:
            self._build_channel_bar(self._scene.images)
            self.channel_controls.set_layers(self._scene.images, retained=self._membership)

    def _refresh_file_tree(self):
        rows = []
        for key, group in self._groups.items():
            children = tuple(
                (layer, layer.name, scene.name if len(group.scenes) > 1 else '')
                for scene in group.scenes.values() for layer in scene.annotations
            )
            rows.append((key, group.name, bool(group.scene.images), children))
        theme_id = self.viewer.theme
        state = (theme_id, rows)
        previous = self._file_tree_rows
        if previous == state:
            self._sync_file_tree()
            return
        # Adding a child should not tear down the button that was just
        # clicked, or reset the scroll position of the entire file list.
        rebuild = (previous is None or previous[0] != theme_id
                   or [row[:3] for row in previous[1]] != [row[:3] for row in rows])
        if rebuild:
            theme = get_theme(theme_id)
            icons = {
                kind: tool_icon(f'new_{kind.lower()}', theme.icon.as_hex(), 15)
                for kind in _CHILD_TYPES
            }
            with QSignalBlocker(self.file_list):
                self.file_list.clear()
                self._file_items.clear()
                self._child_items.clear()
                for key, name, can_create, _ in rows:
                    item = QTreeWidgetItem(self.file_list, [name])
                    item.setData(0, Qt.ItemDataRole.UserRole, key)
                    item.setToolTip(0, self._groups[key].path or name)
                    item.setSizeHint(0, QSize(0, 30))
                    item.setChildIndicatorPolicy(QTreeWidgetItem.ChildIndicatorPolicy.ShowIndicator)
                    self._file_items[key] = item
                    actions = QWidget()
                    actions.setStyleSheet(f'''
                        QToolButton {{
                            background: transparent; border: 1px solid transparent;
                            border-radius: 4px; padding: 0;
                        }}
                        QToolButton:enabled:hover {{
                            background: {theme.highlight.as_hex()};
                            border-color: {theme.secondary.as_hex()};
                        }}
                        QToolButton:enabled:pressed {{ background: {theme.current.as_hex()}; }}
                        QToolButton:enabled:focus {{ border-color: {theme.current.as_hex()}; }}
                    ''')
                    layout = QHBoxLayout(actions)
                    layout.setContentsMargins(0, 0, 3, 0)
                    layout.setSpacing(2)
                    for kind, icon in icons.items():
                        button = QToolButton()
                        button.setObjectName(f'new{kind}')
                        button.setIcon(icon)
                        button.setIconSize(QSize(15, 15))
                        button.setFixedSize(24, 24)
                        button.setAutoRaise(True)
                        button.setEnabled(can_create)
                        if can_create:
                            button.setCursor(Qt.CursorShape.PointingHandCursor)
                        button.setAccessibleName(f'New {kind}')
                        button.setToolTip(f'New {kind} in {name}')
                        button.clicked.connect(lambda _checked=False, k=key, t=kind: self._create_child(k, t))
                        layout.addWidget(button)
                    self.file_list.setItemWidget(item, 1, actions)
        with QSignalBlocker(self.file_list):
            for index, (key, _, _, children) in enumerate(rows):
                if not rebuild and previous[1][index][3] == children:
                    continue
                item = self._file_items[key]
                for child in item.takeChildren():
                    self._child_items.pop(child.data(0, Qt.ItemDataRole.UserRole), None)
                for layer, layer_name, series_name in children:
                    title = f'{layer_name} · {series_name}' if series_name else layer_name
                    child = QTreeWidgetItem(item, [title])
                    child.setData(0, Qt.ItemDataRole.UserRole, layer)
                    child.setToolTip(0, title)
                    child.setSizeHint(0, QSize(0, 25))
                    self._child_items[layer] = child
        self._file_tree_rows = state
        self._sync_file_tree()

    def _sync_file_tree(self):
        with QSignalBlocker(self.file_list):
            for key, item in self._file_items.items():
                if key in self._groups:
                    item.setExpanded(self._groups[key].expanded)
            for layer, item in self._child_items.items():
                visible = self._visibility.get(layer, layer.visible)
                item.setCheckState(0, Qt.CheckState.Checked if visible else Qt.CheckState.Unchecked)
            selected = [item for layer, item in self._child_items.items()
                        if layer in self.viewer.layers.selection and item.parent().isExpanded()]
            if not selected and self._current in self._file_items:
                selected = [self._file_items[self._current]]
            current = self.file_list.currentItem()
            if current not in selected:
                current = selected[0] if selected else None
                self.file_list.setCurrentItem(current, 0, QItemSelectionModel.SelectionFlag.NoUpdate)
            for item in self.file_list.selectedItems():
                if item not in selected:
                    item.setSelected(False)
            for item in selected:
                item.setSelected(True)

    def _remember_file_expansion(self, item):
        self._groups[item.data(0, Qt.ItemDataRole.UserRole)].expanded = item.isExpanded()
        self._sync_file_tree()

    def _build_channel_bar(self, images):
        if hasattr(self, '_buttons'):
            self._buttons.deleteLater()
        while self._strip_layout.count():
            item = self._strip_layout.takeAt(0)
            if item.widget() is not None:
                item.widget().hide()
                item.widget().deleteLater()
        self._buttons = QButtonGroup(self.channel_bar)
        self._channel_buttons = {}
        self.channel_bar.setVisible(bool(images))
        if not images:
            return
        if self._scene.channel not in images:
            self._scene.channel = None
        self._add_channel_button('All', None, get_theme(self.viewer.theme).text.as_hex())
        for layer, (name, color) in channel_presentations(images).items():
            self._add_channel_button(name, layer, readable_channel_color(color, self.palette()))
        self._strip_layout.addStretch(1)

    def _add_channel_button(self, name, layer, color):
        button = QToolButton()
        button.setObjectName('lutifyChannelTab')
        button.setText(name)
        button.setCheckable(True)
        button.setChecked(layer is self._channel)
        button.setToolTip('Merged and tiled channels' if layer is None else (layer.metadata.get('channel_original_name') or layer.name))
        button.setStyleSheet(f'''
            QToolButton#lutifyChannelTab {{ color: {color}; font-weight: 600; padding: 4px 13px;
                border: 1px solid transparent; border-radius: 7px; }}
            QToolButton#lutifyChannelTab:hover {{ background: palette(mid); }}
            QToolButton#lutifyChannelTab:checked {{ background: palette(alternate-base); border-color: palette(midlight); }}
        ''')
        button.clicked.connect(lambda _checked=False: self._select_channel(layer))
        self._buttons.addButton(button)
        self._channel_buttons[layer] = button
        self._strip_layout.addWidget(button)

    def _selected_file_item(self):
        selected = self.file_list.selectedItems()
        item = self.file_list.currentItem()
        if not selected:
            return None
        return item if item in selected else selected[-1]

    def _switching_file(self, item):
        root = item.parent() or item
        key = root.data(0, Qt.ItemDataRole.UserRole)
        return key != self._current and key in self._groups

    def _queue_file_selection(self):
        item = self._selected_file_item()
        if item is None or not self._running:
            self._file_selection_timer.stop()
            return
        # Coalesce keyboard repeats and clicks queued during a slow import.
        # Keep selection within the current document immediate.
        self._file_selection_timer.start(35 if self._switching_file(item) else 0)

    def _select_file(self, *, capture=True):
        item = self._selected_file_item()
        if not self._running or item is None:
            return
        value = item.data(0, Qt.ItemDataRole.UserRole)
        if item.parent() is not None:
            self._select_children(item, capture=capture)
        elif value == self._current:
            self._select_channel(self._channel)
        else:
            group = self._groups.get(value)
            if group is None:
                return
            group.scene.active = group.scene.channel or next(iter(group.scene.images), None)
            self._activate(value, group.active_scene, capture=capture)

    def _select_children(self, item, *, capture=True):
        layer = item.data(0, Qt.ItemDataRole.UserRole)
        if layer not in self._membership:
            return
        key, series = target = self._membership[layer]
        scene = self._groups[key].scenes[series]
        selection = [layer]
        if item.isSelected():
            selection = [
                child for row in self.file_list.selectedItems() if row.parent() is not None
                if self._membership.get(child := row.data(0, Qt.ItemDataRole.UserRole)) == target
            ]
        if scene is self._scene and set(selection) == set(self.viewer.layers.selection):
            self._sync_file_tree()
            return
        if capture:
            self._capture_view()
        scene.active = selection[0] if len(selection) == 1 else None
        self._activate(key, series, capture=False, selected_layers=selection)

    def _show_layer_menu(self, position):
        item = self.file_list.itemAt(position)
        if not self._running or item is None:
            return
        self._file_selection_timer.stop()
        screen = self.file_list.viewport().mapToGlobal(position)
        is_file = item.parent() is None
        previous = self._current
        if is_file:
            key = item.data(0, Qt.ItemDataRole.UserRole)
            group = self._groups.get(key)
            if group is None:
                return
            # Resolve the same image as a left click on the file. A previously
            # selected annotation must not receive an image command.
            scene = group.scene
            image = scene.channel or next(iter(scene.images), None)
            self._capture_view()
            scene.active = image
            self._activate(key, group.active_scene, capture=False, selected_layers=[image] if image else [])
            can_delete = not any(layer.locked for s in group.scenes.values() for layer in s.layers)
        else:
            self._select_children(item)
            key = self._current
            group = self._groups[key]
            can_delete = any(not layer.locked for layer in self.viewer.layers.selection)

        series = group.active_scene
        scene = group.scene
        targets = tuple(self.viewer.layers.selection)
        self._menu_scene = scene
        self._child_menu_scene = None if is_file else scene
        try:
            delete_requested = self._exec_layer_menu(screen, can_delete)
        finally:
            self._menu_scene = None
            self._child_menu_scene = None
            if self._groups.get(key) is group and group.scenes.get(series) is scene:
                self._prune_scene(key, series)

        # Run deletion after the native menu closes and recheck the target.
        if not delete_requested or not self._running or self._scene is not scene:
            return
        if is_file:
            if previous != key and previous in self._groups:
                self._activate(previous, self._groups[previous].active_scene)
            self._remove_file(key, confirm=True)
        elif (targets and set(targets) == set(self.viewer.layers.selection)
              and all(layer in scene.annotations for layer in targets)):
            # remove_selected() selects the previous layer by index, which
            # can unexpectedly switch to a different, hidden image channel.
            with self.viewer.layers.batched_update():
                for layer in targets:
                    if not layer.locked:
                        self.viewer.layers.remove(layer)

    def _exec_layer_menu(self, screen, can_delete):
        """Use napari's current actions and append Delete for this popup only."""
        if self._layer_menu is None:
            self._layer_menu = build_qmodel_menu(MenuId.LAYERLIST_CONTEXT, parent=self.file_list)
        menu = self._layer_menu
        menu.update_from_context(get_context(self.viewer.layers))
        separator = menu.addSeparator()
        delete = menu.addAction('Delete')
        delete.setEnabled(can_delete)
        delete_requested = False

        def request_delete():
            nonlocal delete_requested
            delete_requested = True

        delete.triggered.connect(request_delete)
        try:
            menu.exec(screen)
        finally:
            for action in (separator, delete):
                menu.removeAction(action)
                action.deleteLater()
        return delete_requested

    def _select_series(self, index):
        if index >= 0 and self._current in self._groups:
            self._activate(self._current, self.series_box.itemData(index))

    def _select_channel(self, layer, target_center=None):
        scene = self._scene
        if scene is None:
            return
        camera = self.viewer.scene.camera
        center, zoom = tuple(camera.center), camera.zoom
        was_montage = self._montage.root.visible
        going_to_montage = layer is None and not was_montage
        if layer is not None and was_montage:
            scene.montage_view = (center, zoom)
            if target_center is None:
                point = np.asarray(center[-2:])
                focus = min(self._montage.tiles,
                            key=lambda tile: np.linalg.norm(point - np.clip(point, *tile.bounds)),
                            default=None)
                if focus is not None:
                    target_center = point - focus.offset
        if target_center is not None:
            center = (*center[:-2], *target_center)
        scene.channel = layer
        if layer in self._channel_buttons:
            self._channel_buttons[layer].setChecked(True)
        if layer is not None:
            self._visibility[layer] = True
        scene.active = layer if layer is not None else next(iter(scene.images), None)
        with self._internal_change():
            self.viewer.layers.selection.active = scene.active
        self._sync_file_tree()
        self._apply_view(fit=False, keep_camera=True)
        if going_to_montage and self._montage.root.visible:
            if scene.montage_view is not None:
                center, zoom = scene.montage_view
            elif len(self._montage.tiles) > 1:
                self._fit()
                return
        camera.center, camera.zoom = center, zoom

    def _lut_copy_targets(self, source):
        source_key, _ = self._membership[source]
        name = channel_presentation(source)[0].strip().casefold()
        targets = {}
        for key, group in self._groups.items():
            if key == source_key:
                continue
            layers = []
            for candidate in group.scenes.values():
                matches = [layer for layer in candidate.images
                           if channel_presentation(layer)[0].strip().casefold() == name]
                if len(matches) == 1:
                    layers.extend(matches)
            if layers:
                targets[key] = layers
        return targets

    def _apply_channel_settings(self, source, targets, keys):
        for key in keys:
            for target in targets[key]:
                target.auto_contrast = False
                # A lazy image can still be waiting for napari's first-slice limits.
                target._should_calc_clims = False
                target.contrast_limits = tuple(source.contrast_limits)
                target.gamma = source.gamma
                target.colormap = source.colormap

    def _copy_channel_settings(self, source):
        targets = self._lut_copy_targets(source)
        if not targets:
            QMessageBox.information(self, 'Copy LUT', 'No other open file has a matching channel.')
            return
        dialog = QDialog(self)
        dialog.setWindowTitle(f'Copy LUT — {source.name}')
        dialog.resize(420, 290)
        layout = QVBoxLayout(dialog)
        files = QListWidget(dialog)
        files.setAccessibleName('Files with a matching channel')
        layout.addWidget(files)
        for key, layers in targets.items():
            group = self._groups[key]
            item = QListWidgetItem(f'{group.name}  ·  {len(layers)}', files)
            item.setData(Qt.ItemDataRole.UserRole, key)
            item.setToolTip(group.path or group.name)
            item.setCheckState(Qt.CheckState.Unchecked)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        apply = buttons.button(QDialogButtonBox.StandardButton.Ok)
        apply.setText('Copy LUT')
        apply.setEnabled(False)
        files.itemChanged.connect(lambda: apply.setEnabled(any(
            files.item(index).checkState() == Qt.CheckState.Checked for index in range(files.count())
        )))
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            selected = [files.item(index).data(Qt.ItemDataRole.UserRole) for index in range(files.count())
                        if files.item(index).checkState() == Qt.CheckState.Checked]
            self._apply_channel_settings(source, targets, selected)

    def _toggle_child_visibility(self, item, column):
        if column != 0 or item.parent() is None:
            return
        layer = item.data(0, Qt.ItemDataRole.UserRole)
        layer.visible = item.checkState(0) == Qt.CheckState.Checked

    def _create_child(self, key, kind):
        group = self._groups[key]
        if key != self._current:
            self._activate(key, group.active_scene)
        scene = group.scene
        reference = scene.channel or next(iter(scene.images), None)
        if reference is None:
            return
        with self._internal_change():
            self.viewer.layers.selection.active = reference
        if kind == 'Labels':
            self.viewer._new_labels()
        elif kind == 'Shapes':
            new_shapes(self.viewer)
        else:
            new_points(self.viewer)

    def _selection_changed(self, event):
        scene = self._scene
        if self._sync or scene is None or (event.value is not None and event.value not in scene.layers):
            return
        scene.active = event.value
        if event.value in scene.images and scene.channel is not None:
            scene.channel = event.value
            self._visibility[event.value] = True
        self._refresh_timer.start(0)

    def _visibility_changed(self, event):
        if self._sync or not self._running:
            return
        layer = event.source
        self._visibility[layer] = layer.visible
        key, series = self._membership[layer]
        scene = self._groups[key].scenes[series]
        if layer in scene.annotations:
            if scene.active is layer and not layer.visible:
                scene.active = scene.channel or next(iter(scene.images), None)
                if scene is self._scene:
                    with self._internal_change():
                        self.viewer.layers.selection.active = scene.active
            self._sync_file_tree()
        if scene is self._scene:
            self._view_timer.start(0)

    def _blending_changed(self, event):
        if self._sync or not self._running:
            return
        if event.source in self._blend_saved:
            self._blend_saved[event.source] = event.source.blending
            self._view_timer.start(0)

    def _geometry_changed(self, event=None):
        if self._sync or not self._running:
            return
        if event is not None and isinstance(event.source, Layer):
            if event.type == 'data' and _is_image_channel(event.source):
                self._measurements.source_changed()
                self._refresh_results()
                if self._result_request is not None and self._result_request[0].trace.stale:
                    self._cancel_t_range()
            if self._scene is None or event.source not in self._scene.layers:
                return
            if not isinstance(event.source, Image) and event.type == 'data':
                return
        self._view_timer.start(0)

    def _grid_changed(self, event=None):
        if self._running and not self._sync and self.viewer.canvas.grid.enabled:
            with self._internal_change():
                self.viewer.canvas.grid.enabled = False
            self._view_timer.start(0)

    def _refresh_geometry(self):
        if self._running and not self._sync:
            self._apply_view(fit=True)

    def _restore_blending(self):
        for layer, blending in self._blend_saved.items():
            layer.blending = blending
        self._blend_saved.clear()

    def _set_merge_blending(self, layers):
        targets = set(layers)
        for layer in tuple(self._blend_saved):
            if layer not in targets:
                layer.blending = self._blend_saved.pop(layer)
        for layer in layers:
            self._blend_saved.setdefault(layer, layer.blending)
            if layer.blending != 'additive':
                layer.blending = 'additive'

    def _apply_view(self, *, fit, keep_camera=False):
        scene = self._scene
        was_montage = self._montage.root.visible
        camera = self.viewer.scene.camera
        with self._internal_change():
            if scene is None:
                self._restore_blending()
                self._montage.clear()
                self._measurements.set_view(None, ())
                self._control_pages.setCurrentWidget(self.channel_controls)
                return
            images = scene.images
            for layer in scene.layers:
                if layer in images and scene.channel is not None:
                    layer.visible = layer is scene.channel and self._visibility.get(layer, True)
                else:
                    layer.visible = self._visibility.get(layer, layer.visible)
            visible_images = [layer for layer in images if layer.visible]
            self._set_merge_blending(visible_images if scene.channel is None and len(visible_images) > 1 else ())
            editing = scene.active in scene.annotations
            if self.viewer.dims.ndisplay != 2:
                self._montage.clear()
            elif scene.channel is None and (not editing or isinstance(scene.active, Shapes)):
                # Shapes use the merge's original world coordinates. Keep
                # the same tiles and camera when only the controls change.
                self._montage.show(images)
            else:
                if was_montage and scene.channel is None:
                    scene.montage_view = (tuple(camera.center), camera.zoom)
                self._montage.hide()
            self._control_pages.setCurrentWidget(self._editing_page if editing else self.channel_controls)
        tiles = self._montage.tiles
        if not tiles and visible_images and self.viewer.dims.ndisplay == 2:
            key = None if scene.channel is None and len(images) > 1 else visible_images[0]
            tiles = [ImageTile(key, tuple(visible_images), displayed_bounds(self.viewer, visible_images))]
        self._measurements.set_view(scene, tiles)
        if fit or (not keep_camera and was_montage != self._montage.root.visible):
            self._fit()

    def _fit(self):
        layers = [layer for layer in self.viewer.layers if layer.visible]
        if not layers:
            return
        viewer = self.viewer
        extent = displayed_bounds(viewer, layers)
        montage_bounds = self._montage.bounds
        if montage_bounds is not None:
            extent = np.vstack([np.minimum(extent[0], montage_bounds[0]), np.maximum(extent[1], montage_bounds[1])])
        scene_size = extent[1] - extent[0]
        camera = viewer.scene.camera
        camera.center = viewer._calculate_view_center(extent[0], scene_size)
        if np.max(scene_size) == 0:
            camera.zoom = 0.94 * np.min(viewer.canvas.size)
        elif viewer.dims.ndisplay == 2:
            camera.zoom = viewer._get_2d_camera_zoom(scene_size, 0.94)
        else:
            camera.zoom = viewer._get_3d_camera_zoom(extent, 0.94)
        viewer.events.reset_view(center=camera.center, zoom=camera.zoom, angles=camera.angles)

    def _choose_files(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, 'Open Images', '', 'Images (*.nd2 *.tif *.tiff *.png *.jpg *.jpeg *.npy);;All Files (*)'
        )
        self.open_paths(paths)

    def open_paths(self, paths):
        self._file_selection_timer.stop()
        failures = []
        last_key = None
        if self._running and not self._refresh_timer.isActive():
            self._capture_view()
        for raw_path in paths:
            path = str(raw_path)
            key = normcase(abspath(path))
            try:
                if key not in self._groups:
                    if get_reader(path) is not None:
                        # Construct the document's real layer models before inserting
                        # only its selected series into the active napari viewer.
                        with layer_source(path=path, reader_plugin=PLUGIN_NAME):
                            layers = [Layer.create(data, options, kind) for data, options, kind in read_microscopy(path)]
                        for layer in layers:
                            self._register(layer)
                    elif Path(path).suffix.lower() in {'.png', '.jpg', '.jpeg', '.bmp', '.gif', '.npy'}:
                        self.viewer.open(path, plugin='napari')
                    else:
                        self.viewer.open(path, plugin=None)
                if key in self._groups:
                    last_key = key
            except Exception as error:
                failures.append(f'{Path(path).name}\n{error}')
        if last_key is not None and self._running:
            self._pending = (last_key, self._groups[last_key].active_scene)
            self._refresh_files()
        if failures:
            QMessageBox.warning(self, 'Could Not Open Some Files', '\n\n'.join(failures))

    def _close_file(self):
        self._remove_file(self._current)

    def _remove_file(self, key, *, confirm=False):
        group = self._groups.get(key)
        if group is None:
            return
        discarded = []
        if any(scene.annotations for scene in group.scenes.values()):
            discarded.append('unsaved child layers')
        has_measurements = any(self._measurements.traces.get(scene) for scene in group.scenes.values())
        if has_measurements:
            discarded.append('measurement results')
        if confirm or discarded:
            message = f'Remove "{group.name}" and all its layers from napari?\nThe file on disk will not be deleted.'
            if discarded:
                message += f'\n\nThis will discard {" and ".join(discarded)}.'
            if has_measurements:
                message += '\n\nUse Export CSV to keep the measurements.'
            answer = QMessageBox.question(self, 'Delete' if confirm else 'Close File', message,
                                          QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                          QMessageBox.StandardButton.No)
            if answer != QMessageBox.StandardButton.Yes or self._groups.get(key) is not group:
                return
        if self._result_request is not None and self._result_request[0].key == key:
            self._cancel_t_range()
        active = key == self._current
        if active:
            self._montage.clear()
        with self._internal_change(), (self.viewer.layers.batched_update() if active else nullcontext()):
            if active:
                self._restore_blending()
            for layer in [layer for scene in group.scenes.values() for layer in scene.layers]:
                if layer in self.viewer.layers:
                    self.viewer.layers.remove(layer)
                self._unregister(layer)
        if active:
            self._current = None
            self._refresh_files()
        else:
            self._refresh_ui()

    def _stop_if_closed(self):
        dock = self._dock()
        if self._running and (dock is None or dock.isHidden()):
            self._stop()

    def _close_browser(self):
        self._stop()
        dock = self._dock()
        if dock is not None:
            dock.hide()

    def _stop(self):
        if not self._running:
            return
        self._running = False
        self._cancel_t_range()
        self._result_request = None
        self.results.set_records([])
        self.results.set_busy(False)
        self._file_selection_timer.stop()
        self._refresh_timer.stop()
        self._view_timer.stop()
        self._appearance_timer.stop()
        for emitter, callback in self._subscriptions():
            emitter.disconnect(callback)
        active = self.viewer.layers.selection.active
        self.channel_controls.set_layers(())
        self._qt_viewer._lutify_measurements = SuspendedMeasurements(self.viewer.layers, self._measurements)
        self._measurements.close()
        self._montage.close()
        self.viewer.canvas.overlays.scale_bar.visible = self._native_scale_bar_visible
        self._native_controls.setWidget(self._editing_page.takeWidget())
        self._controls_dock.hide()
        self.viewer.window.window_menu.removeAction(self._controls_dock.toggleViewAction())
        self._controls_dock.parentWidget().removeDockWidget(self._controls_dock)
        self._controls_dock.deleteLater()
        with self._internal_change():
            self._restore_blending()
            for layer in self._layer_order:
                for emitter, callback in self._layer_subscriptions(layer):
                    emitter.disconnect(callback)
                if layer not in self.viewer.layers:
                    self.viewer.add_layer(layer)
                layer.visible = self._visibility[layer]
            for index, layer in enumerate(self._layer_order):
                current = self.viewer.layers.index(layer)
                if current != index:
                    self.viewer.layers.move(current, index)
            self._restore_links()
            self.viewer.canvas.grid.enabled = self._grid_enabled
            if active not in self.viewer.layers:
                active = next(iter(self.viewer.layers), None)
            self.viewer.layers.selection.active = active
        self._groups.clear()
        self._membership.clear()
        self._layer_order.clear()
        self._visibility.clear()
        self._current = None
        self._pending = None
        self._native_controls_action.setVisible(self._native_controls_action_visible)
        self._native_controls.setVisible(not self._native_controls_hidden)
        self._native_list.setVisible(not self._native_list_hidden)
        self.channel_bar.hide()
        self.viewer.fit_to_view()
