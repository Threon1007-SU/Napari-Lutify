from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from os.path import abspath, normcase
from pathlib import Path
from sys import platform
from weakref import ReferenceType

import numpy as np
from napari import Viewer
from napari._app_model.actions._file import new_points, new_shapes
from napari._qt.qt_resources import QColoredSVGIcon
from napari._qt.widgets.qt_viewer_dock_widget import QtViewerDockWidget
from napari.layers import Image, Labels, Layer
from napari.layers._source import layer_source
from napari.qt import QtViewer
from napari.settings import get_plugin_settings
from napari.utils.theme import get_system_theme, get_theme
from qtpy import QT6
from qtpy.QtCore import QRectF, QSignalBlocker, QSize, Qt, QTimer
from qtpy.QtGui import QPainter, QPalette, QPen
from qtpy.QtWidgets import (
    QApplication, QButtonGroup, QComboBox, QDockWidget, QFileDialog, QHBoxLayout, QHeaderView,
    QMessageBox, QPushButton, QScrollArea, QStyle, QStyledItemDelegate,
    QStyleOptionViewItem, QToolButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from ._lut_controls import LutPanel, channel_presentations, readable_channel_color
from ._montage import ChannelMontage, displayed_bounds
from ._reader import PLUGIN_NAME, get_reader, lutify_metadata, read_microscopy


_APPEARANCES = ('Follow System', 'Light', 'Dark')
_CHILD_TYPES = ('Labels', 'Shapes', 'Points')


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

    @property
    def images(self):
        return [layer for layer in self.layers if isinstance(layer, Image)]

    @property
    def annotations(self):
        return [layer for layer in self.layers if not isinstance(layer, Image)]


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
        self._current = None
        self._pending = None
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
        self.file_list.currentItemChanged.connect(self._select_file)
        self.file_list.itemChanged.connect(self._toggle_child_visibility)
        self.file_list.itemExpanded.connect(self._remember_file_expansion)
        self.file_list.itemCollapsed.connect(self._remember_file_expansion)
        panel.addWidget(self.file_list, 1)

        self.series_box = QComboBox()
        self.series_box.setToolTip('Select a series or field of view')
        self.series_box.currentIndexChanged.connect(self._select_series)
        self.series_box.hide()
        panel.addWidget(self.series_box)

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
        self._grid_enabled = self.viewer.canvas.grid.enabled
        prior_active = self.viewer.layers.selection.active
        main_window.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, dock)
        dock.setFloating(False)
        dock.title.title.setText(PLUGIN_NAME)
        self._native_list.hide()
        self._native_controls.hide()
        self.channel_controls = LutPanel()
        self._controls_dock = QtViewerDockWidget(
            qt_viewer, self.channel_controls, name='layer controls · LUTs',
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
        for layer in self.viewer.layers:
            key, series = self._register(layer)
            if isinstance(layer, Image):
                self._current = key
                self._groups[key].active_scene = series
        self._appearance_settings = get_plugin_settings(PLUGIN_NAME).appearance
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

    def _register(self, layer):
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
        elif self._scene is not None and (not isinstance(layer, Image) or layer.source.widget is not None):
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
        scene.layers.append(layer)
        self._membership[layer] = (key, series)
        self._layer_order.append(layer)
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
        if not scene.layers:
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
        key, series = self._register(event.value)
        if key != self._current:
            self._pending = (key, self._groups[key].active_scene)
        elif not isinstance(event.value, Image) and self._scene is not None:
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
                                tuple(camera.center), camera.zoom, tuple(camera.angles))

    def _restore_view(self, scene):
        dims = self.viewer.dims
        state = scene.view
        if state is None:
            dims.ndisplay = 2
            dims.order = tuple(range(dims.ndim))
            dims._go_to_center_step()
            return
        dims.ndisplay = state.ndisplay
        if len(state.order) == dims.ndim:
            dims.order = state.order
        steps = (0,) * max(0, dims.ndim - len(state.step)) + state.step[-dims.ndim:]
        steps = tuple(max(0, min(step, n - 1)) for step, n in zip(steps, dims.nsteps))
        dims.set_current_step(tuple(range(dims.ndim)), steps)

    def _refresh_files(self):
        if not self._running or self._sync:
            return
        self._refresh_timer.stop()
        target, self._pending = self._pending, None
        if target is None or target[0] not in self._groups:
            key = self._current if self._current in self._groups else next(iter(self._groups), None)
            target = (key, self._groups[key].active_scene) if key is not None else (None, None)
        self._activate(*target, capture=False)

    def _activate(self, key, series=None, *, capture=True):
        previous = self._scene
        if capture:
            self._capture_view()
        group = self._groups.get(key)
        scene = group.scenes.get(series) if group else None
        changed = previous is not scene
        desired = scene.layers if scene is not None else []
        membership_changed = tuple(self.viewer.layers) != tuple(desired)
        if changed or membership_changed:
            self._montage.clear()
        with self._internal_change():
            if changed or membership_changed:
                self._restore_blending()
            for layer in tuple(self.viewer.layers):
                if layer not in desired:
                    layer.visible = self._visibility.get(layer, layer.visible)
                    self.viewer.layers.remove(layer)
            for layer in desired:
                if layer not in self.viewer.layers:
                    self.viewer.add_layer(layer)
            self._current = key
            if group is not None:
                group.active_scene = series
            if scene is not None:
                if changed or membership_changed:
                    self._restore_view(scene)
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
        self.channel_controls.set_layers(images)
        self.close_file_button.setEnabled(group is not None)
        self._build_channel_bar(images)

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
            self.channel_controls.set_layers(self._scene.images)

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
        if state != self._file_tree_rows:
            theme = get_theme(theme_id)
            icons = {
                kind: QColoredSVGIcon.from_resources(f'new_{kind.lower()}').colored(color=theme.icon.as_hex())
                for kind in _CHILD_TYPES
            }
            self._file_tree_rows = state
            with QSignalBlocker(self.file_list):
                self.file_list.clear()
                self._file_items.clear()
                self._child_items.clear()
                for key, name, can_create, children in rows:
                    item = QTreeWidgetItem(self.file_list, [name])
                    item.setData(0, Qt.ItemDataRole.UserRole, key)
                    item.setToolTip(0, self._groups[key].path or name)
                    item.setSizeHint(0, QSize(0, 30))
                    item.setChildIndicatorPolicy(QTreeWidgetItem.ChildIndicatorPolicy.ShowIndicator)
                    self._file_items[key] = item
                    for layer, layer_name, series_name in children:
                        title = f'{layer_name} · {series_name}' if series_name else layer_name
                        child = QTreeWidgetItem(item, [title])
                        child.setData(0, Qt.ItemDataRole.UserRole, layer)
                        child.setToolTip(0, title)
                        child.setSizeHint(0, QSize(0, 25))
                        self._child_items[layer] = child
                    actions = QWidget()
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
                        button.setAccessibleName(f'New {kind}')
                        button.setToolTip(f'New {kind} in {name}')
                        button.clicked.connect(lambda _checked=False, k=key, t=kind: self._create_child(k, t))
                        layout.addWidget(button)
                    self.file_list.setItemWidget(item, 1, actions)
        self._sync_file_tree()

    def _sync_file_tree(self):
        scene = self._scene
        with QSignalBlocker(self.file_list):
            for key, item in self._file_items.items():
                if key in self._groups:
                    item.setExpanded(self._groups[key].expanded)
            for layer, item in self._child_items.items():
                visible = self._visibility.get(layer, layer.visible)
                item.setCheckState(0, Qt.CheckState.Checked if visible else Qt.CheckState.Unchecked)
            current = self._child_items.get(scene.active) if scene is not None else None
            if current is None or not current.parent().isExpanded():
                current = self._file_items.get(self._current)
            if current is not self.file_list.currentItem():
                self.file_list.setCurrentItem(current)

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
        self._strip_layout.addWidget(button)

    def _select_file(self, item, _previous):
        if item is None:
            return
        value = item.data(0, Qt.ItemDataRole.UserRole)
        if item.parent() is not None:
            key, series = self._membership[value]
            self._capture_view()
            self._groups[key].scenes[series].active = value
            self._activate(key, series, capture=False)
        elif value == self._current:
            self._select_channel(self._channel)
        else:
            group = self._groups[value]
            group.scene.active = group.scene.channel or next(iter(group.scene.images), None)
            self._activate(value, group.active_scene)

    def _select_series(self, index):
        if index >= 0 and self._current in self._groups:
            self._activate(self._current, self.series_box.itemData(index))

    def _select_channel(self, layer):
        scene = self._scene
        if scene is None:
            return
        scene.channel = layer
        if layer is not None:
            self._visibility[layer] = True
        scene.active = layer if layer is not None else next(iter(scene.images), None)
        with self._internal_change():
            self.viewer.layers.selection.active = scene.active
        self._sync_file_tree()
        self._apply_view(fit=True)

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
        if self._sync or scene is None or event.value not in scene.layers:
            return
        scene.active = event.value
        if isinstance(event.value, Image) and scene.channel is not None:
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
        if not isinstance(layer, Image):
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

    def _apply_view(self, *, fit):
        scene = self._scene
        was_montage = self._montage.root.visible
        with self._internal_change():
            if scene is None:
                self._restore_blending()
                self._montage.clear()
                self._native_controls.hide()
                self._controls_dock.show()
                return
            images = scene.images
            for layer in scene.layers:
                if isinstance(layer, Image) and scene.channel is not None:
                    layer.visible = layer is scene.channel and self._visibility.get(layer, True)
                else:
                    layer.visible = self._visibility.get(layer, layer.visible)
            visible_images = [layer for layer in images if layer.visible]
            self._set_merge_blending(visible_images if scene.channel is None and len(visible_images) > 1 else ())
            editing = scene.active in scene.annotations
            if self.viewer.dims.ndisplay != 2:
                self._montage.clear()
            elif scene.channel is None and not editing:
                self._montage.show(images)
            else:
                self._montage.hide()
            self._controls_dock.setVisible(not editing)
            self._native_controls.setVisible(editing)
        if fit or was_montage != self._montage.root.visible:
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
        group = self._groups.get(self._current)
        if group is None:
            return
        if any(scene.annotations for scene in group.scenes.values()):
            answer = QMessageBox.question(self, 'Close File', 'Close this file and discard any unsaved child layers?')
            if answer != QMessageBox.StandardButton.Yes:
                return
        self._montage.clear()
        with self._internal_change():
            self._restore_blending()
            for layer in [layer for scene in group.scenes.values() for layer in scene.layers]:
                if layer in self.viewer.layers:
                    self.viewer.layers.remove(layer)
                self._unregister(layer)
        self._current = None
        self._refresh_files()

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
        self._refresh_timer.stop()
        self._view_timer.stop()
        self._appearance_timer.stop()
        for emitter, callback in self._subscriptions():
            emitter.disconnect(callback)
        active = self.viewer.layers.selection.active
        self.channel_controls.set_layers(())
        self._montage.close()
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
        self._native_controls.setVisible(not self._native_controls_hidden)
        self._native_list.setVisible(not self._native_list_hidden)
        self.channel_bar.hide()
        self.viewer.fit_to_view()
