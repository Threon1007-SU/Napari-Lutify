from __future__ import annotations

from base64 import b64encode
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from datetime import datetime
import html
import json
import os
from os.path import abspath, normcase
from pathlib import Path
from sys import platform
import uuid
from weakref import ReferenceType

import numpy as np
from napari import Viewer
from napari._app_model.actions._file import new_points, new_shapes
from napari._app_model.constants import MenuId
from napari._app_model.context import get_context
from napari._qt._qapp_model import build_qmodel_menu
from napari._qt.widgets.qt_viewer_dock_widget import QtViewerDockWidget
from napari.layers import Image, Labels, Layer, Points, Shapes
from napari.layers._source import layer_source
from napari.layers.utils._link_layers import _UNLINKERS
from napari.qt import QtViewer
from napari.qt.threading import create_worker
from napari.settings import get_plugin_settings
from napari.utils.colormaps import Colormap
from napari.utils.notifications import show_info, show_warning
from napari.utils.theme import get_system_theme, get_theme
from qtpy import QT6
from qtpy.QtCore import QBuffer, QEvent, QIODevice, QItemSelectionModel, QObject, QRectF, QSignalBlocker, QSize, Qt, QTimer
from qtpy.QtGui import QColor, QFont, QImage, QKeySequence, QPainter, QPalette, QPen
from qtpy.QtWidgets import (
    QAbstractItemView, QApplication, QButtonGroup, QComboBox, QDialog, QDialogButtonBox,
    QDockWidget, QFileDialog, QFrame, QHBoxLayout, QHeaderView, QInputDialog, QLabel,
    QListWidget, QListWidgetItem, QMenu, QMessageBox, QProgressBar, QPushButton, QScrollArea,
    QShortcut, QSizePolicy, QStackedWidget, QStyle, QStyledItemDelegate, QStyleOptionViewItem,
    QToolBar, QToolButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from ._colocalization import ColocalizationDialog
from ._display_tools import (
    ImagePropertiesDialog, LinkViewsDialog, MagnifierDialog, PinnedInset,
    _axis_index, _layer_pixel_size_um, extract_2d_plane, render_channels_rgb,
)
from ._export import (
    BUILTIN_MONTAGE_PRESETS,
    CalibrationMissingError,
    ChannelMappingConfirmDialog,
    DEFAULT_1TO1_PRESET_NAME,
    FigureExportDialog,
    MergeCompatibilityError,
    MontagePreset,
    ScaleBarRangeError,
    VideoExportDialog,
    build_panels_from_preset,
    compose_publication_figure,
    export_ome_tiff,
    load_montage_presets,
    preset_needs_channel_confirmation,
    render_publication_montage_rgb,
    save_montage_outputs,
    save_publication_figure,
    unique_output_paths,
)
from ._fluorescence import make_time_sampler
from ._icons import tool_icon
from ._lut_controls import (
    _BASE_COLORMAPS, _DISPLAY_FLAGS, LutPanel, channel_presentation,
    channel_presentations, readable_channel_color,
)
from ._measurement_results import MeasurementRecord, MeasurementResults, time_range_dialog
from ._measurements import MeasurementOverlay, SuspendedMeasurements
from ._montage import ChannelMontage, ImageTile, displayed_bounds
from ._overlay_studio import OverlayStudioPanel
from ._overlay_style import (
    OverlayConfig,
    design_tokens,
    load_default_overlay_config,
    system_ui_font_family,
)
from ._plane_cache import _norm_axis_key, invalidate_layer_planes, resolve_layer_lead_indices
from ._processing import (
    PROCESS_SPECS, ProcessDialog, ProcessingHistoryDialog, build_history_entry,
    cropped_layer_geometry, derived_layer_geometry, execute_process_operation,
    slice_crop_lazy, transform_image_op,
)
from ._project import (
    ProjectNotesDialog, VersionHistoryDialog, autosave_dir, cleanup_temp_files,
    list_recovery_snapshots, load_recent_projects, pack_project, record_recent_project,
    resolve_assets_dir, resolve_project_files, save_project, snapshot_project_state,
    write_project_snapshot,
)
from ._reader import PLUGIN_NAME, apply_channel_override, get_reader, lutify_metadata, read_microscopy, sync_layer_calibration_metadata
from ._roi_manager import (
    ROIBooleanDialog, ROIManagerModel, ROIManagerWidget, ROIMeasurementTableDialog,
    ROIRecord, SetMeasurementsConfig, SetMeasurementsDialog, export_measurement_rows,
    labels_array_to_rois, measure_roi_on_planes, rois_to_labels_array, shapes_data_to_rois,
)
from ._segmentation import AnalyzeParticlesDialog, ModelSegmentationDialog, ThresholdDialog
from ._timeseries import (
    ExperimentalEvent, KymographDialog, TimeTracePanel, build_trace_extraction_plan,
    compute_kymograph, extract_multi_roi_traces, iter_multi_roi_traces_from_plan,
)
from ._workflow import (
    HistoryManager, HistoryPanel, WorkflowDefinition, WorkflowEditorDialog,
    run_workflow_on_planes,
)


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


_ROLE_ACCENT_COLOR = Qt.ItemDataRole.UserRole + 10
_ROLE_LOCKED = Qt.ItemDataRole.UserRole + 11
_ROLE_UNSAVED = Qt.ItemDataRole.UserRole + 12
_ROLE_IS_CURRENT = Qt.ItemDataRole.UserRole + 13


def _layer_accent_hex(layer) -> str:
    """Resolve a representative 2px left-bar accent color for a child layer."""
    try:
        if isinstance(layer, Shapes):
            rgba = layer.edge_color[0] if len(layer.edge_color) else layer.current_edge_color
            c = np.asarray(rgba, dtype=float).ravel()
            if len(c) >= 3:
                return f'#{int(round(np.clip(c[0], 0, 1) * 255)):02x}{int(round(np.clip(c[1], 0, 1) * 255)):02x}{int(round(np.clip(c[2], 0, 1) * 255)):02x}'
        elif isinstance(layer, Points):
            rgba = layer.face_color[0] if len(layer.face_color) else layer.current_face_color
            c = np.asarray(rgba, dtype=float).ravel()
            if len(c) >= 3:
                return f'#{int(round(np.clip(c[0], 0, 1) * 255)):02x}{int(round(np.clip(c[1], 0, 1) * 255)):02x}{int(round(np.clip(c[2], 0, 1) * 255)):02x}'
        elif isinstance(layer, Labels):
            return '#38BDF8'
        elif isinstance(layer, Image):
            return channel_presentation(layer)[1]
    except Exception:
        pass
    return '#93D4FF'


class _VisibilityDelegate(QStyledItemDelegate):
    """Enhanced file-tree delegate: dot visibility toggle, 2px child color bar, connector, lock & unsaved markers."""

    def paint(self, painter, option, index):
        item = QStyleOptionViewItem(option)
        self.initStyleOption(item, index)
        is_child = index.parent().isValid()
        is_current = bool(index.data(_ROLE_IS_CURRENT))
        is_locked = bool(index.data(_ROLE_LOCKED))
        is_unsaved = bool(index.data(_ROLE_UNSAVED))
        accent_hex = index.data(_ROLE_ACCENT_COLOR)

        if not is_child and is_current:
            item.font.setWeight(QFont.Weight.DemiBold)

        has_check = bool(item.features & QStyleOptionViewItem.ViewItemFeature.HasCheckIndicator)
        if not has_check:
            super().paint(painter, item, index)
        else:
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

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(option.rect)
        if is_child:
            # Subtle low-contrast vertical tree connector line on the far left
            conn_col = item.palette.color(QPalette.ColorRole.Text)
            conn_col.setAlpha(42)
            painter.setPen(QPen(conn_col, 1.0))
            cx = max(2.0, r.left() - 8.0)
            painter.drawLine(int(round(cx)), int(round(r.top())), int(round(cx)), int(round(r.bottom())))
            # 2px left color stripe matching child layer's display color
            if accent_hex:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(str(accent_hex)))
                painter.drawRoundedRect(QRectF(r.left() + 1.0, r.top() + 4.0, 2.2, max(6.0, r.height() - 8.0)), 1.0, 1.0)
            # Crisp native lock icon on right side of locked child layers
            if is_locked:
                ink_hex = item.palette.color(QPalette.ColorRole.Text).name()
                pm = tool_icon('lock', ink_hex, 12).pixmap(12, 12)
                lx = int(round(r.right() - 16.0))
                ly = int(round(r.center().y() - 6.0))
                painter.drawPixmap(lx, ly, pm)
        elif is_unsaved:
            # Unsaved dot indicator on the right edge of column 0
            is_dark = item.palette.color(QPalette.ColorRole.Base).lightness() < 128
            dot_col = QColor('#93D4FF' if is_dark else '#005C9F')
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(dot_col)
            painter.drawEllipse(QRectF(r.right() - 11.0, r.center().y() - 3.0, 6.0, 6.0))
        painter.restore()


class _ImmersiveEdgeWatcher(QObject):
    """Detects mouse proximity to the bottom edge of the canvas during Immersive Viewing Mode."""

    def __init__(self, browser: 'NapariLutify'):
        super().__init__(browser)
        self._browser = browser

    def eventFilter(self, obj, event):
        if self._browser._immersive_active:
            etype = event.type()
            if etype == QEvent.Type.MouseMove:
                self._browser._handle_immersive_pointer(obj, event)
            elif etype == QEvent.Type.Leave and obj in (self._browser.channel_bar, self._browser._qt_viewer.dims):
                self._browser._schedule_immersive_hide()
        return False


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


class _VerticalToolbarScrollArea(QScrollArea):
    """Single-column vertical toolbar scroll viewport reserving system scrollbar width when needed."""

    _CONTENT_WIDTH = 40
    _CONTENT_HEIGHT = 436
    _MIN_HEIGHT = 40

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName('lutifyVerticalToolbarScroll')
        self.setFrameShape(QScrollArea.Shape.NoFrame)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
        self.setFixedWidth(self._CONTENT_WIDTH)
        self.verticalScrollBar().rangeChanged.connect(self._on_scroll_range_changed)

    def _scrollbar_extent(self) -> int:
        vsb = self.verticalScrollBar()
        if vsb is None:
            return 0
        extent = vsb.sizeHint().width()
        if vsb.isVisible() and vsb.width() > extent:
            extent = vsb.width()
        if extent <= 0:
            extent = self.style().pixelMetric(QStyle.PixelMetric.PM_ScrollBarExtent, None, vsb)
        return max(0, int(extent))

    def _sync_width(self):
        widget = self.widget()
        if widget is not None:
            hint = widget.minimumSizeHint()
            content_w = hint.width() if hint.width() > 0 else self._CONTENT_WIDTH
            content_h = hint.height() if hint.height() > 0 else self._CONTENT_HEIGHT
        else:
            content_w = self._CONTENT_WIDTH
            content_h = self._CONTENT_HEIGHT
        avail_h = self.contentsRect().height()
        vsb = self.verticalScrollBar()
        if avail_h > 0:
            needs_vscroll = avail_h < content_h
        else:
            needs_vscroll = bool(vsb is not None and vsb.maximum() > 0)
        sb_w = self._scrollbar_extent() if needs_vscroll else 0
        target = content_w + sb_w + 2 * self.frameWidth()
        if self.minimumWidth() != target or self.maximumWidth() != target:
            self.setFixedWidth(target)
            self.updateGeometry()

    def _on_scroll_range_changed(self, _minimum: int, _maximum: int):
        self._sync_width()

    def setWidget(self, widget):
        super().setWidget(widget)
        self._sync_width()

    def minimumSizeHint(self):
        return QSize(self.minimumWidth(), self._MIN_HEIGHT)

    def sizeHint(self):
        return QSize(self.minimumWidth(), self._MIN_HEIGHT)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._sync_width()

    def showEvent(self, event):
        super().showEvent(event)
        self._sync_width()

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() in (QEvent.Type.StyleChange, QEvent.Type.FontChange):
            self._sync_width()


class NapariLutify(QWidget):
    """Professional multichannel microscopy workstation and file browser for napari."""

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
        self._preview_layer = None
        self._custom_menus: list[QMenu] = []
        self._added_view_actions: list = []
        self._status_readout: QLabel | None = None
        self._magnifier: MagnifierDialog | None = None
        self.pinned_insets: list[PinnedInset] = []
        self.overlay_config: OverlayConfig = load_default_overlay_config()
        self._overlay_studio: OverlayStudioPanel | None = None
        self._overlay_studio_dock: QtViewerDockWidget | None = None
        self._overlay_studio_docked: bool = False
        self._immersive_active: bool = False
        self._immersive_snapshot: dict = {}
        self._immersive_shortcuts: list = []
        self._immersive_watcher: _ImmersiveEdgeWatcher | None = None
        self._tools_bar: QToolBar | None = None
        self._tools_scroll: _VerticalToolbarScrollArea | None = None
        self.measurement_tools: QWidget | None = None
        self._measurements: MeasurementOverlay | None = None
        self._file_tooltip_cache: dict = {}
        self._project_path: Path | None = None
        self._project_notes: str = ''
        self._dirty: bool = False
        self._last_autosave_time: str | None = None
        self._last_autosave_error: str | None = None
        self._autosave_worker = None
        self._autosave_cancelled = False
        self._last_load_missing_assets: list[str] = []
        self._last_load_mismatches: dict[str, dict] = {}
        self._preserved_missing_files: list[dict] = []
        self._partial_recovery: bool = False
        self._partial_recovery_source_path: Path | None = None
        self._trace_worker = None
        self._trace_generation: int = 0
        self._session_autosave_path = autosave_dir() / f'autosave_{uuid.uuid4().hex[:10]}.lutify'
        self._active_montage_preset: str | None = None
        self._montage_preset_store_path: Path | None = None
        self._confirmed_preset_mappings: dict[tuple, dict[int, int]] = {}
        self._last_montage_output_dir: Path | None = None

        self.roi_model = ROIManagerModel()
        self.history_manager = HistoryManager()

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
        self._hist_timer = QTimer(self)
        self._hist_timer.setSingleShot(True)
        self._hist_timer.timeout.connect(self._refresh_histograms)
        self._playback_settle_timer = QTimer(self)
        self._playback_settle_timer.setSingleShot(True)
        self._playback_settle_timer.timeout.connect(self._on_playback_settled)
        self._autosave_timer = QTimer(self)
        self._autosave_timer.setInterval(60_000)
        self._autosave_timer.timeout.connect(self._run_autosave)
        self._immersive_hide_timer = QTimer(self)
        self._immersive_hide_timer.setSingleShot(True)
        self._immersive_hide_timer.timeout.connect(self._hide_immersive_bottom_bars)

        self.setObjectName('napariLutifyPanel')
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setMinimumWidth(210)
        panel = QVBoxLayout(self)
        panel.setContentsMargins(12, 10, 12, 10)
        panel.setSpacing(0)

        # Top Bar (32 px tall, 6 px spacing: Open Images [stretch=1], Appearance [134px / 32px icon < 309px], Gear [32x32])
        self._top_bar = QWidget(self)
        self._top_bar.setFixedHeight(32)
        self._top_bar.setMinimumWidth(0)
        toolbar = QHBoxLayout(self._top_bar)
        toolbar.setContentsMargins(0, 0, 0, 0)
        toolbar.setSpacing(6)

        self.open_button = QPushButton('Open Images…', self._top_bar)
        self.open_button.setObjectName('lutifyOpenImages')
        self.open_button.setFixedHeight(32)
        self.open_button.setMinimumWidth(0)
        self.open_button.setIconSize(QSize(16, 16))
        self.open_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.open_button.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.open_button.clicked.connect(self._choose_files)
        toolbar.addWidget(self.open_button, 1)

        self.appearance = QComboBox(self._top_bar)
        self.appearance.setObjectName('lutifyAppearanceCombo')
        self.appearance.setAccessibleName('Appearance')
        self.appearance.setToolTip('Appearance')
        self.appearance.setFixedHeight(32)
        self.appearance.setMinimumWidth(0)
        self.appearance.setMaximumWidth(134)
        self.appearance.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.appearance.setFixedWidth(134)
        self.appearance.addItems(_APPEARANCES)
        self.appearance.activated.connect(self._set_appearance)
        toolbar.addWidget(self.appearance)

        self.appearance_icon_button = QToolButton(self._top_bar)
        self.appearance_icon_button.setObjectName('lutifyAppearanceIcon')
        self.appearance_icon_button.setAccessibleName('Appearance')
        self.appearance_icon_button.setToolTip('Appearance')
        self.appearance_icon_button.setFixedSize(32, 32)
        self.appearance_icon_button.setIconSize(QSize(18, 18))
        self.appearance_icon_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.appearance_icon_button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.appearance_icon_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self._appearance_menu = QMenu(self.appearance_icon_button)
        self._appearance_actions = {}
        for idx, label in enumerate(_APPEARANCES):
            act = self._appearance_menu.addAction(label)
            act.setCheckable(True)
            act.triggered.connect(lambda _c=False, i=idx: self._set_appearance(i))
            self._appearance_actions[label] = act
        self.appearance_icon_button.setMenu(self._appearance_menu)
        self.appearance_icon_button.hide()
        toolbar.addWidget(self.appearance_icon_button)

        self._settings_host = QWidget(self._top_bar)
        self._settings_host.setFixedSize(32, 32)
        settings_layout = QHBoxLayout(self._settings_host)
        settings_layout.setContentsMargins(0, 0, 0, 0)
        settings_layout.setSpacing(0)
        toolbar.addWidget(self._settings_host)
        self._top_bar.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        panel.addWidget(self._top_bar)
        panel.addSpacing(8)

        self._load_progress = QProgressBar(self)
        self._load_progress.setObjectName('lutifyLoadProgress')
        self._load_progress.setFixedHeight(3)
        self._load_progress.setTextVisible(False)
        self._load_progress.hide()
        panel.addWidget(self._load_progress)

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
        panel.addSpacing(6)

        self.series_box = QComboBox()
        self.series_box.setToolTip('Select a series or field of view')
        self.series_box.currentIndexChanged.connect(self._select_series)
        self.series_box.hide()
        panel.addWidget(self.series_box)

        # Collapsible ROI Manager (collapsed by default)
        self.roi_manager = ROIManagerWidget(self.roi_model, self)
        self.roi_manager.rois_changed.connect(self._on_rois_changed)
        self.roi_manager.selection_changed.connect(self._on_roi_selection_changed)
        self.roi_manager.measure_requested.connect(self._measure_rois)
        self.roi_manager.plot_requested.connect(self._plot_roi_time_traces)
        self.roi_manager.export_requested.connect(self._export_roi_measurements)
        self.roi_manager.add_requested.connect(self._add_current_to_roi_manager)
        self.roi_manager.boolean_requested.connect(self._open_roi_boolean_dialog)
        self.roi_manager.convert_requested.connect(self._handle_roi_conversion)
        self.roi_manager.set_measurements_requested.connect(self._open_set_measurements)
        panel.addWidget(self.roi_manager)

        # Collapsible Results (collapsed by default)
        self.results = MeasurementResults(self)
        self.results.jump_requested.connect(self._jump_to_result)
        self.results.profile_requested.connect(self._open_result_profile)
        self.results.time_requested.connect(self._request_t_range)
        self.results.cancel_requested.connect(self._cancel_t_range)
        panel.addWidget(self.results)

        # Collapsible History (collapsed by default)
        self.history_panel = HistoryPanel(self.history_manager, self)
        self.history_panel.open_workflow_requested.connect(self._open_workflow_editor)
        panel.addWidget(self.history_panel)

        panel.addSpacing(6)
        actions = QHBoxLayout()
        actions.setSpacing(6)
        self.close_file_button = QPushButton('Close File')
        self.close_file_button.setMinimumWidth(0)
        self.close_file_button.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.close_file_button.clicked.connect(self._close_file)
        self.close_file_button.setEnabled(False)
        actions.addWidget(self.close_file_button, 1)
        restore_button = QPushButton('Restore napari')
        restore_button.setMinimumWidth(0)
        restore_button.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        restore_button.clicked.connect(self._close_browser)
        actions.addWidget(restore_button, 1)
        panel.addLayout(actions)

        # Channel bar + utility actions (Compare, Magnifier, Time Trace, Fit to View)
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

        self.compare_button = QToolButton()
        self.compare_button.setText('Compare')
        self.compare_button.setToolTip('Compare multiple open files side-by-side (Link Views)')
        self.compare_button.clicked.connect(self._open_link_views)
        bar_layout.addWidget(self.compare_button)

        self.magnifier_button = QToolButton()
        self.magnifier_button.setText('Magnifier')
        self.magnifier_button.setToolTip('Open live Magnifier & Pixel Inspector')
        self.magnifier_button.clicked.connect(self._open_magnifier)
        bar_layout.addWidget(self.magnifier_button)

        self.trace_toggle_button = QToolButton()
        self.trace_toggle_button.setText('Trace')
        self.trace_toggle_button.setToolTip('Toggle Time Series Analysis panel')
        self.trace_toggle_button.clicked.connect(self._toggle_time_trace_panel)
        bar_layout.addWidget(self.trace_toggle_button)

        self.export_montage_button = QToolButton()
        self.export_montage_button.setObjectName('lutifyExportMontageButton')
        self.export_montage_button.setText('Export Montage')
        self.export_montage_button.setToolTip(
            'One-click export of the current image/series/slice using the active Montage Preset '
            '(click arrow to switch presets or open Publication Figure Export)'
        )
        self.export_montage_button.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        self._montage_preset_menu = QMenu(self.export_montage_button)
        self._montage_preset_menu.aboutToShow.connect(self._populate_montage_preset_menu)
        self.export_montage_button.setMenu(self._montage_preset_menu)
        self.export_montage_button.clicked.connect(lambda _checked=False: self._quick_export_montage())
        bar_layout.addWidget(self.export_montage_button)

        fit_button = QToolButton()
        fit_button.setText('Fit to View')
        fit_button.clicked.connect(self._fit)
        bar_layout.addWidget(fit_button)
        self.channel_bar.hide()

        # Expandable Bottom Analysis Panel (hidden by default)
        self.time_trace_panel = TimeTracePanel()
        self.time_trace_panel.setMaximumHeight(280)
        self.time_trace_panel.frame_selected.connect(self._jump_to_time_frame)
        self.time_trace_panel.recompute_requested.connect(lambda: self._plot_roi_time_traces(self.roi_manager.selected_or_visible_ids()))
        self.time_trace_panel.cancel_requested.connect(self._cancel_trace_extraction)
        self.time_trace_panel.close_requested.connect(self.time_trace_panel.hide)
        self.time_trace_panel.hide()

    @property
    def _scene(self):
        group = self._groups.get(self._current)
        return group.scene if group else None

    @property
    def _channel(self):
        return self._scene.channel if self._scene else None

    @property
    def _scene_key(self):
        group = self._groups.get(self._current)
        return (self._current, group.active_scene) if group is not None else None

    @contextmanager
    def _internal_change(self):
        previous = self._sync
        self._sync = True
        try:
            yield
        finally:
            self._sync = previous

    def _mark_dirty(self):
        if not self._dirty:
            self._dirty = True
            self._update_dock_title()
            self._sync_file_tree()

    def _update_dock_title(self):
        dock = self._dock()
        if dock is not None and hasattr(dock, 'title') and hasattr(dock.title, 'title'):
            name = self._project_path.stem if self._project_path else PLUGIN_NAME
            star = ' *' if self._dirty and self._project_path else ''
            dock.title.title.setText(f'{name}{star}')

    def showEvent(self, event):
        super().showEvent(event)
        self._show_timer.start(0)
        self._update_responsive_toolbar()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_responsive_toolbar()

    def _update_responsive_toolbar(self):
        w = self.width()
        if w <= 0:
            return
        compact_appearance = w < 309
        self.appearance.setVisible(not compact_appearance)
        self.appearance_icon_button.setVisible(compact_appearance)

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
        self._main_window = main_window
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
        self.channel_controls = LutPanel(
            roi_mask_provider=self._active_roi_mask_for_layer,
            dims_provider=lambda: self.viewer.dims,
            is_playing_provider=lambda: bool(self._qt_viewer.dims.is_playing),
        )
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
        main_window.resizeDocks([dock], [360], Qt.Orientation.Horizontal)
        if canvas_layout.indexOf(self.channel_bar) < 0:
            canvas_layout.insertWidget(dimensions_index, self.channel_bar)
        if canvas_layout.indexOf(self.time_trace_panel) < 0:
            canvas_layout.insertWidget(canvas_layout.indexOf(qt_viewer.dims) + 1, self.time_trace_panel)
        self.viewer.canvas.grid.enabled = False
        self._montage = ChannelMontage(qt_viewer)
        self._montage.set_panel_style(self.overlay_config.panel_borders)
        try:
            self._orig_canvas_bgcolor = qt_viewer.canvas._scene_canvas.bgcolor
        except Exception:
            self._orig_canvas_bgcolor = None
        self._apply_canvas_background()
        self._native_scale_bar_visible = self.viewer.canvas.overlays.scale_bar.visible
        self.viewer.canvas.overlays.scale_bar.visible = False
        for layer in self.viewer.layers:
            key, series = self._register(layer)
            if isinstance(layer, Image):
                self._current = key
                self._groups[key].active_scene = series
        settings = get_plugin_settings(PLUGIN_NAME)
        self._tools_bar = QToolBar('Measurement Tools', main_window)
        self._tools_bar.setObjectName('napariLutifyToolbar')
        self._tools_bar.setOrientation(Qt.Orientation.Vertical)
        self._tools_bar.setAllowedAreas(Qt.ToolBarArea.LeftToolBarArea)
        self._tools_bar.setMovable(False)
        self._tools_bar.setFloatable(False)
        self._tools_bar.setContentsMargins(0, 0, 0, 0)
        if self._tools_bar.layout() is not None:
            self._tools_bar.layout().setContentsMargins(0, 0, 0, 0)
            self._tools_bar.layout().setSpacing(0)
        self._tools_scroll = _VerticalToolbarScrollArea(self._tools_bar)
        self.measurement_tools = QWidget(self._tools_scroll)
        self.measurement_tools.setObjectName('lutifyMeasurementTools')
        self.measurement_tools.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._measurements = MeasurementOverlay(
            qt_viewer.canvas, self.viewer, settings.measurements,
            self.measurement_tools, settings_host=self._settings_host,
            overlay_config=self.overlay_config,
        )
        self._tools_scroll.setWidget(self.measurement_tools)
        self._tools_bar.addWidget(self._tools_scroll)
        main_window.addToolBar(Qt.ToolBarArea.LeftToolBarArea, self._tools_bar)
        self._tools_bar.show()
        main_window.resizeDocks([dock], [360], Qt.Orientation.Horizontal)
        suspended = getattr(qt_viewer, '_lutify_measurements', None)
        if suspended is not None:
            suspended.restore(self.viewer.layers, self._measurements, {
                layer: self._groups[key].scenes[series] for layer, (key, series) in self._membership.items()
            })
            del qt_viewer._lutify_measurements
        self._measurements.tile_requested.connect(self._select_channel)
        self._measurements.results_changed.connect(self._refresh_results)
        self._measurements.cursor_hovered.connect(self._on_canvas_hover)
        self._measurements.roi_created.connect(self._on_overlay_roi_created)
        self._measurements.kymograph_requested.connect(self._open_kymograph)
        self._measurements.crop_requested.connect(self._handle_crop)
        self._measurements.brush_tool_requested.connect(self._activate_brush_mode)
        self._measurements.eyedropper_sampled.connect(self._handle_eyedropper)
        self._measurements.overlay_studio_requested.connect(self.open_overlay_studio)
        self._measurements.overlay_config_changed.connect(self._on_overlay_config_changed)
        self._measurements.immersive_mode_requested.connect(self.toggle_immersive_mode)
        self._install_immersive_support()

        self._install_menus()
        self._install_status_bar()
        self._appearance_settings = settings.appearance
        for emitter, callback in self._subscriptions():
            emitter.connect(callback)
        self._apply_appearance()
        self._sync_appearance()
        self._update_responsive_toolbar()
        self._autosave_timer.start()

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

    def _install_menus(self):
        main_menu = getattr(self.viewer.window, 'main_menu', None)
        plugins_menu = getattr(self.viewer.window, 'plugins_menu', None)
        if main_menu is None or plugins_menu is None:
            return
        before = plugins_menu.menuAction()

        # Project Menu
        proj_menu = QMenu('Project', main_menu)
        proj_menu.addAction('Open Project (.lutify)…', self.open_project_dialog)
        proj_menu.addAction('Save Project', self.save_project_quick)
        proj_menu.addAction('Save Project As…', self.save_project_as_dialog)
        self._recent_menu = proj_menu.addMenu('Recent Projects')
        self._recent_menu.aboutToShow.connect(self._populate_recent_menu)
        proj_menu.addSeparator()
        proj_menu.addAction('Version History…', self._open_version_history)
        proj_menu.addAction('Project Notes…', self._open_project_notes)
        proj_menu.addAction('Pack & Migrate Project…', self._pack_project_dialog)
        proj_menu.addAction('Recover Auto-Saved Session…', self._open_recovery_dialog)
        proj_menu.addSeparator()
        proj_menu.addAction('Image Properties…', self._open_current_properties)
        main_menu.insertMenu(before, proj_menu)
        self._custom_menus.append(proj_menu)

        # Process Menu (Section V)
        proc_menu = QMenu('Process', main_menu)
        adj = proc_menu.addMenu('Adjust')
        adj.addAction('CLAHE Local Contrast…', lambda: self._open_process_dialog('clahe'))
        flt = proc_menu.addMenu('Filters')
        flt.addAction('Gaussian Blur…', lambda: self._open_process_dialog('gaussian'))
        flt.addAction('Median Filter…', lambda: self._open_process_dialog('median'))
        flt.addAction('Unsharp Mask…', lambda: self._open_process_dialog('unsharp'))
        flt.addAction('Hot Pixel Removal…', lambda: self._open_process_dialog('hot_pixel'))
        bg = proc_menu.addMenu('Background')
        bg.addAction('Rolling Ball Subtraction…', lambda: self._open_process_dialog('rolling_ball'))
        bg.addAction('ROI Background Subtraction…', lambda: self._open_process_dialog('roi_background'))
        tr = proc_menu.addMenu('Transform')
        tr.addAction('Rotate / Flip / Scale…', lambda: self._open_process_dialog('transform'))
        tr.addAction('Crop Region (Activate Crop Tool)', lambda: self._measurements._choose_tool('crop', 'crop_single'))
        tr.addAction('Batch Crop Open Files (Activate Crop Tool)', lambda: self._measurements._choose_tool('crop', 'crop_batch'))
        math_m = proc_menu.addMenu('Math')
        math_m.addAction('Image Calculator / Channel Ratio…', lambda: self._open_process_dialog('math'))
        proj_m = proc_menu.addMenu('Projection')
        proj_m.addAction('Intensity Projection (Max / Mean / Min)…', lambda: self._open_process_dialog('projection'))
        reg = proc_menu.addMenu('Registration')
        reg.addAction('Time-Series Drift Correction…', lambda: self._open_process_dialog('drift_correction'))
        reg.addAction('Multi-Channel Spatial Registration…', lambda: self._open_process_dialog('channel_registration'))
        corr = proc_menu.addMenu('Correction')
        corr.addAction('Photobleaching Correction…', lambda: self._open_process_dialog('photobleaching'))
        corr.addAction('Flat-Field Illumination Correction…', lambda: self._open_process_dialog('flatfield'))
        deconv = proc_menu.addMenu('Deconvolution')
        deconv.addAction('Richardson–Lucy Deconvolution…', lambda: self._open_process_dialog('deconvolution'))
        seg = proc_menu.addMenu('Segmentation')
        seg.addAction('Threshold & Watershed…', self._open_threshold_dialog)
        seg.addAction('Analyze Particles…', self._open_analyze_particles)
        seg.addAction('Model Segmentation (Cellpose / StarDist / SAM / Custom)…', self._open_model_segmentation)
        proc_menu.addSeparator()
        proc_menu.addAction('Workflow Editor & Batch Process…', lambda: self._open_workflow_editor(None))
        main_menu.insertMenu(before, proc_menu)
        self._custom_menus.append(proc_menu)

        # Analyze Menu
        ana_menu = QMenu('Analyze', main_menu)
        ana_menu.addAction('Time Trace & Peak Analysis', self._toggle_time_trace_panel)
        ana_menu.addAction('Kymograph (Activate Line Tool)', lambda: self._measurements._choose_tool('line', 'kymograph'))
        ana_menu.addAction('Colocalization Analysis…', self._open_colocalization)
        ana_menu.addSeparator()
        ana_menu.addAction('Link Views (Multi-File Comparison)…', self._open_link_views)
        ana_menu.addAction('Magnifier & Pixel Inspector', self._open_magnifier)
        ana_menu.addSeparator()
        ana_menu.addAction('Overlay Studio…', lambda: self.open_overlay_studio('scale_bar'))
        ana_menu.addAction('Immersive Viewing Mode (Ctrl+Shift+F)', self.toggle_immersive_mode)
        ana_menu.addSeparator()
        ana_menu.addAction('Set Measurements…', self._open_set_measurements)
        ana_menu.addAction('Measure ROIs', lambda: self._measure_rois(self.roi_manager.selected_or_visible_ids()))
        main_menu.insertMenu(before, ana_menu)
        self._custom_menus.append(ana_menu)

        view_menu = getattr(self.viewer.window, 'view_menu', None)
        if view_menu is not None:
            sep = view_menu.addSeparator()
            act_studio = view_menu.addAction('Overlay Studio…', lambda: self.open_overlay_studio('scale_bar'))
            act_imm = view_menu.addAction('Immersive Viewing Mode (Ctrl+Shift+F)', self.toggle_immersive_mode)
            self._added_view_actions.extend([sep, act_studio, act_imm])

        # Export Menu
        exp_menu = QMenu('Export', main_menu)
        exp_menu.addAction('Publication Figure (PNG / TIFF / PDF / SVG)…', self._open_figure_export)
        exp_menu.addAction('Calibrated OME-TIFF…', self._export_current_ome_tiff)
        exp_menu.addAction('Time-Series Video (MP4 / MKV / GIF)…', self._open_video_export)
        exp_menu.addSeparator()
        exp_menu.addAction('ROI Measurements (CSV / XLSX)…', lambda: self._export_roi_measurements(self.roi_manager.selected_or_visible_ids()))
        main_menu.insertMenu(before, exp_menu)
        self._custom_menus.append(exp_menu)

    def _remove_menus(self):
        main_menu = getattr(self.viewer.window, 'main_menu', None)
        if main_menu is not None:
            for menu in self._custom_menus:
                main_menu.removeAction(menu.menuAction())
                menu.deleteLater()
        self._custom_menus.clear()
        view_menu = getattr(self.viewer.window, 'view_menu', None)
        if view_menu is not None:
            for act in self._added_view_actions:
                view_menu.removeAction(act)
                act.deleteLater()
        self._added_view_actions.clear()

    def _install_status_bar(self):
        sb = self._main_window.statusBar() if hasattr(self, '_main_window') and self._main_window else None
        if sb is None:
            return
        self._status_readout = QLabel('Ready')
        self._status_readout.setStyleSheet('padding: 0 8px; font-family: monospace;')
        sb.addPermanentWidget(self._status_readout)

    def _remove_status_bar(self):
        if self._status_readout is not None:
            sb = self._main_window.statusBar() if hasattr(self, '_main_window') and self._main_window else None
            if sb is not None:
                sb.removeWidget(self._status_readout)
            self._status_readout.deleteLater()
            self._status_readout = None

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
            (self.viewer.dims.events.current_step, self._on_dims_step_changed),
            (self.viewer.scene.camera.events.zoom, self._update_zoom_status),
            (self.viewer.canvas.grid.events.enabled, self._grid_changed),
        )

    def _layer_subscriptions(self, layer):
        geometry = ('data', 'scale', 'translate', 'rotate', 'shear', 'affine', 'units', 'axis_labels')
        return tuple((getattr(layer.events, name), self._geometry_changed) for name in geometry) + (
            (layer.events.visible, self._visibility_changed),
            (layer.events.blending, self._blending_changed),
            (layer.events.name, self._name_changed),
        )

    def _current_t_z(self) -> tuple[int | None, int | None]:
        scene = self._scene
        if scene is None or not scene.images:
            return None, None
        ref = scene.images[0]
        dims = self.viewer.dims
        offset = dims.ndim - ref.ndim
        t_ax = _axis_index(ref, ('t', 'time'))
        z_ax = _axis_index(ref, ('z', 'depth'))
        t_val = int(dims.current_step[t_ax + offset]) if (t_ax is not None and 0 <= t_ax + offset < dims.ndim) else None
        z_val = int(dims.current_step[z_ax + offset]) if (z_ax is not None and 0 <= z_ax + offset < dims.ndim) else None
        return t_val, z_val

    def _current_axis_snapshot(self) -> dict:
        """Lock active file, Series, and ALL non-displayed axis indices (P, T, Z, ...) for export (P0-1)."""
        group = self._groups.get(self._current)
        scene = group.scene if group is not None else None
        images = list(scene.images) if scene is not None else []
        t_val, z_val = self._current_t_z()
        dims = self.viewer.dims
        step = tuple(int(s) for s in getattr(dims, 'current_step', ()))
        axis_indices: dict[str, int] = {}
        layer_steps: dict[object, tuple[int, ...]] = {}
        non_singleton_tags: list[str] = []
        tagged_axes: set[str] = set()

        for layer in images:
            data = layer.data[0] if getattr(layer, 'multiscale', False) else layer.data
            spatial = 3 if getattr(layer, 'rgb', False) else 2
            lead = max(0, data.ndim - spatial)
            offset = dims.ndim - layer.ndim
            raw_labels = list(getattr(layer, 'axis_labels', ()))
            per_layer_step: list[int] = []
            resolved_all = True
            for ax in range(lead):
                d_ax = ax + offset
                size = int(data.shape[ax])
                raw_lbl = str(raw_labels[ax]).strip() if ax < len(raw_labels) and str(raw_labels[ax]).strip() else ''
                norm_lbl = _norm_axis_key(raw_lbl) if raw_lbl else f'axis_{ax}'
                if 0 <= d_ax < len(step):
                    val = max(0, min(int(step[d_ax]), max(0, size - 1)))
                    per_layer_step.append(val)
                    if norm_lbl and norm_lbl not in axis_indices:
                        axis_indices[norm_lbl] = val
                    if raw_lbl and raw_lbl.casefold() not in axis_indices:
                        axis_indices[raw_lbl.casefold()] = val
                    if size > 1 and norm_lbl not in tagged_axes:
                        tagged_axes.add(norm_lbl)
                        tag_name = (raw_lbl or f'A{ax}').upper()
                        non_singleton_tags.append(f'{tag_name}{val}')
                else:
                    resolved_all = False
            if resolved_all and len(per_layer_step) == lead:
                layer_steps[layer] = tuple(per_layer_step)

        if t_val is not None:
            axis_indices.setdefault('t', int(t_val))
        if z_val is not None:
            axis_indices.setdefault('z', int(z_val))

        file_name = group.name if group is not None else 'image'
        scene_name = scene.name if scene is not None else ''
        source_label = (
            f'{file_name} [{scene_name}]'
            if scene_name and scene_name != file_name and str(scene_name).lower() != 'default'
            else file_name
        )
        base_stem = Path(file_name).stem or 'montage'
        if scene_name and scene_name != file_name and str(scene_name).lower() not in ('default', 'series 0', '0'):
            base_stem = f'{base_stem}_{scene_name}'
        if non_singleton_tags:
            base_stem = f"{base_stem}_{'_'.join(non_singleton_tags)}"
        safe_stem = ''.join(ch if (ch.isalnum() or ch in ('-', '_', '.')) else '_' for ch in base_stem).strip('_') or 'montage'
        if self._last_montage_output_dir is not None:
            out_dir = self._last_montage_output_dir
        elif group is not None and group.path:
            out_dir = Path(group.path).parent
        else:
            out_dir = Path.cwd()

        return {
            'images': images,
            't_val': t_val,
            'z_val': z_val,
            'axis_indices': axis_indices,
            'layer_steps': layer_steps,
            'dims': dims,
            'source_label': source_label,
            'default_stem': safe_stem,
            'default_output_dir': out_dir,
            'scene_key': self._scene_key,
        }

    def _on_dims_step_changed(self, event=None):
        if not self._running or self._sync:
            return
        # ChannelControls coalesces slice updates via layer.events.set_data so stepping
        # never triggers duplicate histogram computations; only schedule a final-frame
        # exact settle check while playback is active.
        if hasattr(self, '_qt_viewer') and self._qt_viewer.dims.is_playing:
            self._playback_settle_timer.start(160)
        t_val, _ = self._current_t_z()
        if t_val is not None and self.time_trace_panel.isVisible():
            self.time_trace_panel.set_current_frame(t_val)
        if hasattr(self, '_measurements'):
            self._measurements.schedule()
        if self._overlay_studio is not None and self._overlay_studio.isVisible():
            self._update_overlay_studio_preview()

    def _on_playback_settled(self):
        if not self._running or not hasattr(self, '_qt_viewer'):
            return
        if self._qt_viewer.dims.is_playing:
            self._playback_settle_timer.start(160)
            return
        if hasattr(self, 'channel_controls'):
            self.channel_controls.refresh_histograms()

    def _refresh_histograms(self):
        if self._running and hasattr(self, 'channel_controls'):
            self.channel_controls.refresh_histograms()

    def _update_zoom_status(self, event=None):
        if self._status_readout is None or not self._running:
            return
        zoom_pct = int(round(self.viewer.scene.camera.zoom * 100.0))
        cur = self._status_readout.text()
        if 'Zoom:' in cur:
            prefix = cur.split('Zoom:')[0].rstrip()
            self._status_readout.setText(f'{prefix}   Zoom: {zoom_pct}%')
        else:
            self._status_readout.setText(f'Zoom: {zoom_pct}%')

    def _map_world_yx_to_layer_yx(self, layer, world_yx, fallback_yx: tuple[float, float]) -> tuple[int, int]:
        """Map 2D world coordinates back to a specific channel's spatial pixel indices."""
        try:
            dims = self.viewer.dims
            disp = dims.displayed[-2:]
            world_pt = list(dims.point)
            if len(world_pt) >= max(disp) + 1:
                world_pt[disp[0]] = float(world_yx[0])
                world_pt[disp[1]] = float(world_yx[1])
                offset = dims.ndim - layer.ndim
                if offset >= 0:
                    local_world = world_pt[offset:]
                    local_data = layer.world_to_data(local_world)
                    ax_y = disp[0] - offset
                    ax_x = disp[1] - offset
                    if 0 <= ax_y < len(local_data) and 0 <= ax_x < len(local_data):
                        return int(round(float(local_data[ax_y]))), int(round(float(local_data[ax_x])))
        except Exception:
            pass
        return int(round(fallback_yx[0])), int(round(fallback_yx[1]))

    def _on_canvas_hover(self, _tile_key, data_yx, world_yx):
        scene = self._scene
        if not self._running or scene is None or not scene.images:
            return
        y, x = float(data_yx[0]), float(data_yx[1])
        t_val, z_val = self._current_t_z()
        dims = self.viewer.dims
        if self._magnifier is not None and self._magnifier.isVisible():
            self._magnifier.update_from_layers(y, x, scene.images, t_index=t_val, z_index=z_val, dims=dims)
        if self._status_readout is not None:
            py_um, px_um = _layer_pixel_size_um(scene.images[0])
            if py_um and px_um:
                pos_str = f'X: {x * px_um:.1f} µm   Y: {y * py_um:.1f} µm'
            else:
                pos_str = f'X: {x:.1f} px   Y: {y:.1f} px'
            ch_parts = []
            for img in scene.images[:4]:
                plane = extract_2d_plane(img, t_index=t_val, z_index=z_val, dims=dims)
                if img.rgb and plane.ndim == 3:
                    plane = plane[..., :3].mean(axis=-1)
                iy, ix = self._map_world_yx_to_layer_yx(img, world_yx, (y, x))
                if 0 <= iy < plane.shape[0] and 0 <= ix < plane.shape[1]:
                    ch_parts.append(f'{channel_presentation(img)[0]}: {float(plane[iy, ix]):.4g}')
            zoom_pct = int(round(self.viewer.scene.camera.zoom * 100.0))
            self._status_readout.setText('   '.join([pos_str, *ch_parts, f'Zoom: {zoom_pct}%']))

    def _active_roi_mask_for_layer(self, layer):
        """Provide active ROI boolean mask + revision key for ContrastPlot 'ROI' histogram scope."""
        scene_key = self._scene_key
        if scene_key is None:
            return None, None
        sel_ids = self.roi_manager.selected_ids()
        roi = self.roi_model.get(sel_ids[0]) if sel_ids else None
        if roi is None:
            rois = self.roi_model.rois_for_scene(scene_key)
            roi = next((r for r in rois if r.visible), None)
        if roi is None:
            return None, None
        t_val, z_val = self._current_t_z()
        plane = extract_2d_plane(layer, t_index=t_val, z_index=z_val, dims=self.viewer.dims)
        return roi.to_mask(plane.shape[:2]), (roi.roi_id, id(roi.points), id(roi.mask))

    # -----------------------------------------------------------------------
    # Display Tools: Properties, Link Views, Magnifier
    # -----------------------------------------------------------------------

    def _open_properties_for_group(self, key):
        group = self._groups.get(key)
        if group is None or group.scene is None or not group.scene.images:
            return
        dlg = ImagePropertiesDialog(group.name, group.scene.images, parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._mark_dirty()
            self._refresh_ui()
            self._apply_view(fit=False, keep_camera=True)

    def _open_current_properties(self):
        if self._current is not None:
            self._open_properties_for_group(self._current)

    def _open_link_views(self):
        selected_keys = []
        for item in self.file_list.selectedItems():
            root = item.parent() or item
            k = root.data(0, Qt.ItemDataRole.UserRole)
            if k in self._groups and k not in selected_keys:
                selected_keys.append(k)
        if len(selected_keys) < 2:
            selected_keys = list(self._groups.keys())[:4]
        entries = [
            (self._groups[k].name, self._groups[k].scene.images)
            for k in selected_keys
            if self._groups[k].scene is not None and self._groups[k].scene.images
        ]
        if len(entries) < 2:
            QMessageBox.information(self, 'Link Views', 'Open at least two image files (or Ctrl-select files) to compare.')
            return
        dlg = LinkViewsDialog(entries, parent=self)
        dlg.exec()
        self._refresh_histograms()

    def _open_magnifier(self):
        if self._magnifier is None:
            self._magnifier = MagnifierDialog(parent=self)
            self._magnifier.pin_added.connect(self._on_inset_pinned)
            self._magnifier.pins_changed.connect(self._sync_pinned_insets)
        self._magnifier.show()
        self._magnifier.raise_()

    def _on_inset_pinned(self, inset: PinnedInset):
        self._sync_pinned_insets()
        self._mark_dirty()

    def _sync_pinned_insets(self):
        if self._magnifier is not None:
            self.pinned_insets = list(self._magnifier.pinned_insets)

    # -----------------------------------------------------------------------
    # ROI Manager, Conversions, Boolean Ops, Measurements
    # -----------------------------------------------------------------------

    def _sync_roi_overlays(self):
        if not self._running or not hasattr(self, '_measurements'):
            return
        scene_key = self._scene_key
        if scene_key is None:
            self._measurements.set_roi_overlays([])
            return
        sel = set(self.roi_manager.selected_ids())
        overlays = [
            (r.display_contours(), r.name, r.color, r.roi_id in sel)
            for r in self.roi_model.rois_for_scene(scene_key)
            if r.visible
        ]
        self._measurements.set_roi_overlays(overlays)

    def _on_rois_changed(self):
        self._invalidate_trace_worker()
        self._mark_dirty()
        self._sync_roi_overlays()
        self._refresh_histograms()

    def _on_roi_selection_changed(self, _ids):
        self._sync_roi_overlays()
        self._refresh_histograms()

    def _on_overlay_roi_created(self, payload: dict):
        scene_key = self._scene_key
        if scene_key is None:
            return
        count = len(self.roi_model.rois_for_scene(scene_key)) + 1
        mode = payload.get('mode', 'roi')
        prefix = 'Wand' if 'wand' in mode else ('Rect' if 'rect' in mode or mode == 'square' else ('Ellipse' if 'ellipse' in mode or 'circle' in mode else 'ROI'))
        self.roi_model.add_roi(
            name=f'{prefix} {count:02d}',
            group='Whole Cell',
            geometry_type=payload['geometry_type'],
            points=payload.get('points'),
            mask=payload.get('mask'),
            image_shape=payload.get('image_shape'),
            scene_key=scene_key,
        )
        self.roi_manager.refresh()
        self._on_rois_changed()

    def _add_current_to_roi_manager(self):
        scene = self._scene
        scene_key = self._scene_key
        if scene is None or scene_key is None or not scene.images:
            return
        active = self.viewer.layers.selection.active
        shape = extract_2d_plane(scene.images[0]).shape[:2]
        if isinstance(active, Shapes) and len(active.data):
            shapes_data_to_rois(active, self.roi_model, scene_key=scene_key, image_shape=shape)
        elif isinstance(active, Labels):
            snap = self._current_axis_snapshot()
            plane = extract_2d_plane(
                active, t_index=snap['t_val'], z_index=snap['z_val'],
                axis_indices=snap['axis_indices'], dims=snap['dims'],
            )
            labels_array_to_rois(plane, self.roi_model, scene_key=scene_key)
        elif self._measurements.selected_trace is not None:
            tr = self._measurements.selected_trace
            self.roi_model.add_roi(
                name=f'ROI {len(self.roi_model.rois_for_scene(scene_key)) + 1:02d}',
                geometry_type='polygon' if len(tr.points) >= 3 else 'line',
                points=tr.points,
                mask=tr.mask,
                image_shape=shape,
                scene_key=scene_key,
            )
        else:
            QMessageBox.information(self, 'Add ROI', 'Draw a region with Lasso / Rectangle / Ellipse / Magic Wand, or select a Shapes or Labels layer first.')
            return
        self.roi_manager.refresh()
        self._on_rois_changed()

    def _open_roi_boolean_dialog(self, op: str, selected_ids: list[str]):
        scene = self._scene
        scene_key = self._scene_key
        if scene is None or not scene.images:
            return
        rois = self.roi_model.rois_for_scene(scene_key)
        if not rois:
            QMessageBox.information(self, 'ROI Boolean Operation', 'Create at least one ROI first.')
            return
        dlg = ROIBooleanDialog(rois, selected_ids, op=op, parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            p = dlg.parameters()
            shape = extract_2d_plane(scene.images[0]).shape[:2]
            py_um, px_um = _layer_pixel_size_um(scene.images[0])
            self.roi_model.create_derived_roi(
                p['op'], p['source_ids'], shape,
                name=p['name'], group=p['group'],
                distance=p['distance'], unit=p['unit'],
                pixel_size_um=(py_um, px_um), scene_key=scene_key,
            )
            self.roi_manager.refresh()
            self._on_rois_changed()

    def _handle_roi_conversion(self, action: str, ids: list[str]):
        scene = self._scene
        scene_key = self._scene_key
        if scene is None or not scene.images:
            return
        ref = scene.images[0]
        snap = self._current_axis_snapshot()
        shape = extract_2d_plane(
            ref, t_index=snap['t_val'], z_index=snap['z_val'],
            axis_indices=snap['axis_indices'], dims=snap['dims'],
        ).shape[:2]
        if action == 'from_shapes':
            active = next((l for l in ([self.viewer.layers.selection.active, *scene.annotations]) if isinstance(l, Shapes)), None)
            if active is None:
                QMessageBox.information(self, 'Import Shapes', 'No Shapes layer found in this file.')
                return
            shapes_data_to_rois(active, self.roi_model, scene_key=scene_key, image_shape=shape)
            self.roi_manager.refresh()
            self._on_rois_changed()
        elif action == 'from_labels':
            active = next((l for l in ([self.viewer.layers.selection.active, *scene.annotations]) if isinstance(l, Labels)), None)
            if active is None:
                QMessageBox.information(self, 'Import Labels', 'No Labels layer found in this file.')
                return
            plane = extract_2d_plane(
                active, t_index=snap['t_val'], z_index=snap['z_val'],
                axis_indices=snap['axis_indices'], dims=snap['dims'],
            )
            labels_array_to_rois(plane, self.roi_model, scene_key=scene_key)
            self.roi_manager.refresh()
            self._on_rois_changed()
        elif action == 'to_shapes':
            rois = [self.roi_model.get(rid) for rid in ids if self.roi_model.get(rid) is not None]
            polys = [c for r in rois for c in r.display_contours() if len(c) >= 3]
            if not polys:
                return
            self.viewer.add_shapes(polys, shape_type='polygon', name='ROIs Shapes',
                                   scale=ref.scale[-2:], units=ref.units[-2:])
        elif action == 'to_labels':
            rois = [self.roi_model.get(rid) for rid in ids if self.roi_model.get(rid) is not None]
            if not rois:
                return
            lbl = rois_to_labels_array(rois, shape)
            self.viewer.add_labels(lbl, name='ROIs Labels', scale=ref.scale[-2:], units=ref.units[-2:])
        elif action == 'copy_cross_file':
            others = [(k, g) for k, g in self._groups.items() if k != self._current]
            if not others or not ids:
                QMessageBox.information(self, 'Copy ROIs', 'Open another file and select at least one ROI.')
                return
            names = [g.name for _, g in others]
            chosen, ok = QInputDialog.getItem(self, 'Copy ROIs to File', 'Target file:', names, 0, False)
            if ok:
                t_key, t_group = others[names.index(chosen)]
                self.roi_model.duplicate_rois(ids, target_scene_key=(t_key, t_group.active_scene))
                self._mark_dirty()

    def _open_set_measurements(self):
        dlg = SetMeasurementsDialog(self.roi_model.config, parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.roi_model.config = dlg.get_config()

    def _collect_roi_measurements(self, ids: list[str]) -> list[dict]:
        scene = self._scene
        if scene is None or not scene.images:
            return []
        snap = self._current_axis_snapshot()
        planes = [
            (
                channel_presentation(l)[0],
                extract_2d_plane(
                    l,
                    t_index=snap['t_val'],
                    z_index=snap['z_val'],
                    axis_indices=snap['axis_indices'],
                    step_override=snap['layer_steps'].get(l),
                    dims=snap['dims'],
                ),
            )
            for l in scene.images
        ]
        py_um, px_um = _layer_pixel_size_um(scene.images[0])
        rows = []
        axis_cols = {k.upper(): v for k, v in snap['axis_indices'].items() if len(k) <= 2}
        for rid in ids:
            roi = self.roi_model.get(rid)
            if roi is not None:
                for row in measure_roi_on_planes(roi, planes, pixel_size_um=(py_um, px_um), config=self.roi_model.config):
                    rows.append({**axis_cols, **row} if axis_cols else row)
        return rows

    def _measure_rois(self, ids: list[str]):
        rows = self._collect_roi_measurements(ids)
        if not rows:
            QMessageBox.information(self, 'Measure ROIs', 'No ROIs available to measure.')
            return
        self.history_manager.record('measure', f'Measure {len(ids)} ROI(s)', {})
        self.history_panel.refresh()
        dlg = ROIMeasurementTableDialog(rows, parent=self)
        dlg.exec()

    def _export_roi_measurements(self, ids: list[str]):
        rows = self._collect_roi_measurements(ids)
        if not rows:
            QMessageBox.information(self, 'Export ROIs', 'No ROIs available to export.')
            return
        path, _ = QFileDialog.getSaveFileName(self, 'Export ROI Measurements', 'roi_measurements.xlsx',
                                              'Excel Workbook (*.xlsx);;CSV File (*.csv)')
        if path:
            export_measurement_rows(path, rows)

    # -----------------------------------------------------------------------
    # Toolbar Extras: Brush, Crop, Eyedropper, Kymograph
    # -----------------------------------------------------------------------

    def _activate_brush_mode(self, napari_mode: str):
        scene = self._scene
        if scene is None or not scene.images:
            return
        labels = next((l for l in ([self.viewer.layers.selection.active, *scene.annotations]) if isinstance(l, Labels)), None)
        if labels is None:
            self._create_child(self._current, 'Labels')
            labels = self.viewer.layers.selection.active
        if isinstance(labels, Labels):
            self.viewer.layers.selection.active = labels
            labels.mode = napari_mode

    def _handle_crop(self, bounds_yx: tuple[int, int, int, int], is_batch: bool):
        targets = list(self._groups.values()) if is_batch else ([self._groups[self._current]] if self._current in self._groups else [])
        created = 0
        for group in targets:
            scene = group.scene
            if scene is None or not scene.images:
                continue
            for img in scene.images:
                raw_data = img.data[0] if img.multiscale else img.data
                # Slice Dask/lazy arrays BEFORE compute so untouched tiles are never read
                cropped = slice_crop_lazy(raw_data, bounds_yx)
                geom = cropped_layer_geometry(img, bounds_yx)
                cname = channel_presentation(img)[0]
                self._add_processed_child_layer(
                    img, cropped, f'{cname} - Cropped',
                    build_history_entry('transform', cname, {'mode': 'crop', 'crop_bounds': list(bounds_yx)}, 'px', 'stack'),
                    target_group=group,
                    geometry=geom,
                )
                created += 1
        if created:
            self.history_manager.record('transform', 'Batch Crop' if is_batch else 'Crop', {'mode': 'crop', 'bounds': list(bounds_yx)})
            self.history_panel.refresh()

    def _handle_eyedropper(self, measured, point_yx, mode: str):
        scene = self._scene
        if scene is None or not scene.images:
            return
        t_val, z_val = self._current_t_z()
        dims = self.viewer.dims
        iy, ix = int(round(point_yx[0])), int(round(point_yx[1]))
        parts = [f'({ix}, {iy})']
        for img in scene.images:
            plane = extract_2d_plane(img, t_index=t_val, z_index=z_val, dims=dims)
            if img.rgb and plane.ndim == 3:
                plane = plane[..., :3].mean(axis=-1)
            h, w = plane.shape[:2]
            if 0 <= iy < h and 0 <= ix < w:
                if mode == 'eye_local_mean':
                    sub = plane[max(0, iy - 2):min(h, iy + 3), max(0, ix - 2):min(w, ix + 3)].astype(np.float64)
                    val = float(np.nanmean(sub))
                    parts.append(f'{channel_presentation(img)[0]} mean(5×5): {val:.5g}')
                else:
                    parts.append(f'{channel_presentation(img)[0]}: {float(plane[iy, ix]):.5g}')
        msg = '  |  '.join(parts)
        self.viewer.status = msg
        if self._magnifier is not None and self._magnifier.isVisible():
            self._magnifier.update_from_layers(point_yx[0], point_yx[1], scene.images, t_index=t_val, z_index=z_val, force=True, dims=dims)

    # -----------------------------------------------------------------------
    # Time Series Analysis & Kymograph (Section IV)
    # -----------------------------------------------------------------------

    def _invalidate_trace_worker(self):
        """Increment generation and cancel any in-flight trace extraction so stale results are discarded."""
        self._trace_generation += 1
        worker = self._trace_worker
        if worker is not None:
            try:
                worker.quit()
            except Exception:
                pass
            self._trace_worker = None
        if hasattr(self, 'time_trace_panel'):
            self.time_trace_panel.set_loading(False, '')

    def _cancel_trace_extraction(self):
        self._invalidate_trace_worker()
        self.time_trace_panel.set_loading(False, 'Trace extraction cancelled.')

    def _toggle_time_trace_panel(self):
        if self.time_trace_panel.isVisible():
            self.time_trace_panel.hide()
        else:
            ids = self.roi_manager.selected_or_visible_ids()
            if ids:
                self._plot_roi_time_traces(ids)
            else:
                self.time_trace_panel.show()

    def _plot_roi_time_traces(self, ids: list[str], *, synchronous: bool = False):
        scene = self._scene
        if scene is None or not scene.images:
            return
        rois = [self.roi_model.get(rid) for rid in ids if self.roi_model.get(rid) is not None]
        if not rois:
            QMessageBox.information(self, 'Time Trace', 'Add or select at least one ROI in ROI Manager first.')
            return
        self._invalidate_trace_worker()
        gen = self._trace_generation
        _, z_val = self._current_t_z()
        plan = build_trace_extraction_plan(scene.images, rois, z_index=z_val, dims=self.viewer.dims)
        if synchronous or len(plan['frames']) <= 2:
            data = extract_multi_roi_traces(scene.images, rois, z_index=z_val, dims=self.viewer.dims)
            self._apply_trace_result(gen, data)
            return

        worker = create_worker(iter_multi_roi_traces_from_plan, plan, _start_thread=False, _ignore_errors=True)
        self._trace_worker = worker
        worker.yielded.connect(lambda prog, g=gen: self._on_trace_progress(g, prog))
        worker.returned.connect(lambda data, g=gen: self._apply_trace_result(g, data))
        worker.errored.connect(lambda err, g=gen: self._on_trace_error(g, err))
        worker.aborted.connect(lambda g=gen: self._on_trace_aborted(g))
        worker.finished.connect(lambda w=worker: self._on_trace_finished(w))
        self.time_trace_panel.set_loading(True, f'Extracting traces: 0/{len(plan["frames"])} frames…')
        self.time_trace_panel.show()
        worker.start()

    def _on_trace_progress(self, gen: int, prog):
        if self._running and gen == self._trace_generation:
            done, total = prog
            self.time_trace_panel.set_loading(True, f'Extracting traces: {done}/{total} frames…')

    def _apply_trace_result(self, gen: int, data: dict):
        if not self._running or gen != self._trace_generation:
            return
        self.time_trace_panel.set_loading(False, '')
        self.time_trace_panel.load_traces(data)
        t_val, _ = self._current_t_z()
        if t_val is not None:
            self.time_trace_panel.set_current_frame(t_val)
        self.time_trace_panel.show()

    def _on_trace_error(self, gen: int, error):
        if self._running and gen == self._trace_generation:
            self.time_trace_panel.set_loading(False, f'Trace extraction failed: {error}')

    def _on_trace_aborted(self, gen: int):
        if self._running and gen == self._trace_generation:
            self.time_trace_panel.set_loading(False, 'Trace extraction cancelled.')

    def _on_trace_finished(self, worker):
        if self._trace_worker is worker:
            self._trace_worker = None

    def _jump_to_time_frame(self, frame: int):
        scene = self._scene
        if scene is None or not scene.images:
            return
        ref = scene.images[0]
        t_ax = _axis_index(ref, ('t', 'time'))
        if t_ax is None:
            return
        offset = self.viewer.dims.ndim - ref.ndim
        ax = t_ax + offset
        if 0 <= ax < self.viewer.dims.ndim:
            step = max(0, min(int(frame), self.viewer.dims.nsteps[ax] - 1))
            self.viewer.dims.set_current_step(ax, step)

    def _open_kymograph(self, _measured, points_yx: np.ndarray):
        scene = self._scene
        if scene is None or not scene.images:
            return
        _, z_val = self._current_t_z()
        try:
            kymo = compute_kymograph(scene.images, points_yx, z_index=z_val)
        except Exception as exc:
            QMessageBox.warning(self, 'Kymograph Failed', str(exc))
            return
        dlg = KymographDialog(kymo, parent=self)
        dlg.exec()

    # -----------------------------------------------------------------------
    # Live Preview Overlay Helper (Process / Threshold / Colocalization)
    # -----------------------------------------------------------------------

    def _show_live_preview(self, ref_layer: Image, data_2d: np.ndarray, *, colormap='gray', opacity: float = 0.85):
        self._clear_live_preview()
        with self._internal_change():
            self._preview_layer = self.viewer.add_image(
                data_2d, name='[Lutify Preview]', colormap=colormap, opacity=opacity,
                scale=ref_layer.scale[-2:], units=ref_layer.units[-2:],
                blending='translucent',
            )

    def _clear_live_preview(self):
        if self._preview_layer is not None:
            with self._internal_change():
                if self._preview_layer in self.viewer.layers:
                    self.viewer.layers.remove(self._preview_layer)
            self._preview_layer = None

    # -----------------------------------------------------------------------
    # Process, Segmentation, and Colocalization (Sections V, VI, VII)
    # -----------------------------------------------------------------------

    def _add_processed_child_layer(self, source_layer: Image, data: np.ndarray, name: str,
                                   history_entry: dict, *, target_group=None,
                                   geometry: dict | None = None,
                                   source_frame_indices: dict | None = None):
        group = target_group or self._groups.get(self._current)
        if group is None or group.scene is None:
            return None
        prior_hist = list(lutify_metadata(source_layer.metadata, 'processing_history') or [])
        prior_hist.append(history_entry)
        geom = geometry or derived_layer_geometry(source_layer, data.ndim)
        scale = geom.get('scale', source_layer.scale[-data.ndim:])
        units = geom.get('units', source_layer.units[-data.ndim:])
        axes = geom.get('axis_labels', source_layer.axis_labels[-data.ndim:])
        translate = geom.get('translate')
        affine = geom.get('affine')
        meta = {
            'napari_lutify_child_image': True,
            'napari_lutify_document_path': group.path,
            'napari_lutify_document_scene': group.active_scene,
            'napari_lutify_processing_history': prior_hist,
            'napari_lutify_source_layer_name': source_layer.name,
        }
        if source_frame_indices:
            meta['napari_lutify_source_frame_indices'] = dict(source_frame_indices)
        kwargs = {
            'name': name,
            'colormap': source_layer.colormap,
            'scale': scale,
            'units': units,
            'axis_labels': axes,
            'metadata': meta,
        }
        if translate is not None and len(translate) == data.ndim:
            kwargs['translate'] = translate
        if affine is not None and getattr(affine, 'shape', None) == (data.ndim + 1, data.ndim + 1):
            kwargs['affine'] = affine
        if group is self._groups.get(self._current):
            layer = self.viewer.add_image(data, **kwargs)
            group.expanded = True
            self._mark_dirty()
            return layer
        layer = Layer.create(data, kwargs, 'image')
        self._register(layer)
        self._mark_dirty()
        return layer

    def _current_non_spatial_indices(self, layer) -> dict[str, int]:
        """Snapshot exact T/Z/P indices of the currently displayed slice for single-frame provenance."""
        dims = self.viewer.dims
        offset = dims.ndim - layer.ndim
        n_non_spatial = max(0, layer.ndim - (3 if getattr(layer, 'rgb', False) else 2))
        out = {}
        labels = tuple(getattr(layer, 'axis_labels', ()))
        for ax in range(n_non_spatial):
            lbl = str(labels[ax]) if ax < len(labels) else f'axis_{ax}'
            d_ax = ax + offset
            step = int(dims.current_step[d_ax]) if 0 <= d_ax < len(dims.current_step) else 0
            out[lbl] = step
        return out

    def _execute_process_config(
        self,
        op_key: str,
        cfg: dict,
        *,
        t_val: int | None = None,
        z_val: int | None = None,
        axis_indices: dict[str, int] | None = None,
        layer_steps: dict | None = None,
        roi_mask=None,
        interactive: bool = True,
    ):
        """Execute a ProcessDialog configuration atomically (geometry + layer creation + history) (Item 01)."""
        src = cfg.get('source_layer')
        sec = cfg.get('secondary_layer')
        if src is None:
            return None
        try:
            py_um, _ = _layer_pixel_size_um(src)
            src_raw = src.data[0] if src.multiscale else src.data
            src_shape = tuple(int(s) for s in src_raw.shape)
            source_frame_indices = None
            step_src = (layer_steps.get(src) if layer_steps and src in layer_steps else None)
            step_sec = (layer_steps.get(sec) if (sec is not None and layer_steps and sec in layer_steps) else None)
            if cfg['scope'] == 'frame':
                source_frame_indices = self._current_non_spatial_indices(src)
                arr_in = extract_2d_plane(
                    src, t_index=t_val, z_index=z_val,
                    axis_indices=axis_indices, step_override=step_src, dims=self.viewer.dims,
                )
                sec_in = (
                    extract_2d_plane(
                        sec, t_index=t_val, z_index=z_val,
                        axis_indices=axis_indices, step_override=step_sec, dims=self.viewer.dims,
                    )
                    if sec is not None else None
                )
            else:
                arr_in = np.asarray(src_raw)
                sec_in = np.asarray(sec.data[0] if sec.multiscale else sec.data) if sec is not None else None
            exec_params = dict(cfg['params'])
            if cfg.get('axis') is not None:
                exec_params['axis'] = int(cfg['axis'])
            res, extra = execute_process_operation(
                op_key, arr_in, exec_params,
                units=cfg['units'], pixel_size_um=py_um,
                secondary_data=sec_in, roi_mask=roi_mask,
            )
            if cfg['scope'] == 'roi' and roi_mask is not None:
                base = arr_in.copy()
                base[..., roi_mask] = res[..., roi_mask]
                res = base

            ch_name = channel_presentation(src)[0]
            if source_frame_indices:
                extra = dict(extra or {})
                extra['source_frame_indices'] = source_frame_indices
            hist = build_history_entry(op_key, ch_name, exec_params, cfg['units'], cfg['scope'], extra)

            # Protect raw source channels AND forbid in-place overwrites whenever ndim or shape changes.
            must_create_new = (
                bool(cfg.get('create_new', True))
                or _is_image_channel(src)
                or res.ndim != src.ndim
                or tuple(int(s) for s in res.shape) != src_shape
            )
            created_layer = src
            if must_create_new:
                suffix = PROCESS_SPECS[op_key]['suffix']
                collapsed_axis = None
                if op_key == 'projection' and res.ndim == src.ndim - 1:
                    raw_ax = cfg.get('axis')
                    collapsed_axis = int(raw_ax) if raw_ax is not None else 0
                geom = derived_layer_geometry(src, res.ndim, collapsed_axis=collapsed_axis)
                if len(geom.get('scale', ())) != res.ndim:
                    raise ValueError(
                        f'Derived layer geometry mismatch: expected {res.ndim} axes, got {len(geom.get("scale", ()))}.'
                    )
                created_layer = self._add_processed_child_layer(
                    src, res, f'{ch_name} - {suffix}', hist,
                    geometry=geom,
                    source_frame_indices=source_frame_indices,
                )
            else:
                src.data = res
                invalidate_layer_planes(src)
                self._mark_dirty()

            hist_params = dict(exec_params)
            hist_params['scope'] = cfg['scope']
            hist_params['source_layer'] = src.name
            if source_frame_indices:
                hist_params['source_frame_indices'] = dict(source_frame_indices)
            self.history_manager.record(
                op_key, PROCESS_SPECS[op_key]['title'], hist_params,
                channel=ch_name, units=cfg['units'],
            )
            self.history_panel.refresh()
            return created_layer
        except Exception as exc:
            if interactive:
                QMessageBox.warning(self, 'Processing Failed', str(exc))
                return None
            raise

    def _open_process_dialog(self, op_key: str, *, initial_params: dict | None = None):
        scene = self._scene
        if scene is None or not scene.images:
            QMessageBox.information(self, 'Process', 'Open an image first.')
            return
        snap = self._current_axis_snapshot()
        roi_mask, _ = self._active_roi_mask_for_layer(scene.images[0])
        dlg = ProcessDialog(
            op_key, scene.images, roi_mask=roi_mask, initial_params=initial_params,
            current_t=snap['t_val'], current_z=snap['z_val'], parent=self,
        )
        dlg.preview_requested.connect(lambda src, arr: self._show_live_preview(src, arr, colormap=src.colormap, opacity=0.9))
        dlg.preview_cleared.connect(self._clear_live_preview)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        self._execute_process_config(
            op_key,
            dlg.get_settings(),
            t_val=snap['t_val'],
            z_val=snap['z_val'],
            axis_indices=snap['axis_indices'],
            layer_steps=snap['layer_steps'],
            roi_mask=roi_mask,
            interactive=True,
        )

    def _open_threshold_dialog(self):
        scene = self._scene
        if scene is None or not scene.images:
            QMessageBox.information(self, 'Threshold', 'Open an image first.')
            return
        snap = self._current_axis_snapshot()
        dlg = ThresholdDialog(
            scene.images,
            current_t=snap['t_val'],
            current_z=snap['z_val'],
            axis_indices=snap['axis_indices'],
            layer_steps=snap['layer_steps'],
            dims=snap['dims'],
            parent=self,
        )
        red_mask_cmap = Colormap([[0, 0, 0, 0], [1, 0.15, 0.15, 0.55]], name='lutify_red_mask')
        dlg.preview_updated.connect(lambda src, mask: self._show_live_preview(src, mask, colormap=red_mask_cmap, opacity=0.75))
        dlg.preview_cleared.connect(self._clear_live_preview)
        dlg.labels_requested.connect(
            lambda src, arr, nm, add_r: self._create_segmented_labels(
                src, arr, nm, add_r,
                threshold_params=getattr(dlg, 'last_params', None),
                axis_snapshot=snap,
            )
        )
        dlg.exec()

    def _create_segmented_labels(
        self,
        source_layer,
        labels_arr: np.ndarray,
        name: str,
        add_to_rois: bool,
        *,
        threshold_params: dict | None = None,
        axis_snapshot: dict | None = None,
        roi_slice_mode: str = 'current_plane',
    ):
        snap = axis_snapshot or self._current_axis_snapshot()
        ndim_diff = source_layer.ndim - labels_arr.ndim
        scale = source_layer.scale[ndim_diff:] if ndim_diff >= 0 else source_layer.scale
        units = source_layer.units[ndim_diff:] if ndim_diff >= 0 else source_layer.units
        translate = source_layer.translate[ndim_diff:] if ndim_diff >= 0 else source_layer.translate
        axes = source_layer.axis_labels[ndim_diff:] if ndim_diff >= 0 else source_layer.axis_labels
        lbl_meta = {'napari_lutify_source_frame_indices': dict(snap.get('axis_indices') or {})}
        lbl_layer = self.viewer.add_labels(
            labels_arr, name=name, scale=scale, units=units,
            translate=translate, axis_labels=axes, metadata=lbl_meta,
        )
        if add_to_rois:
            if labels_arr.ndim == 2:
                labels_array_to_rois(labels_arr, self.roi_model, scene_key=self._scene_key)
            elif roi_slice_mode == 'per_slice':
                lead_shape = labels_arr.shape[:-2]
                for idx in np.ndindex(lead_shape):
                    tag = ','.join(str(v) for v in idx)
                    labels_array_to_rois(labels_arr[idx], self.roi_model, scene_key=self._scene_key, group=f'Slice({tag})')
            elif roi_slice_mode == 'current_plane':
                plane = extract_2d_plane(
                    lbl_layer,
                    t_index=snap.get('t_val'),
                    z_index=snap.get('z_val'),
                    axis_indices=snap.get('axis_indices'),
                    dims=snap.get('dims'),
                )
                labels_array_to_rois(plane, self.roi_model, scene_key=self._scene_key)
            # roi_slice_mode == 'keep_3d_labels' keeps the 3D labels without flattening into 2D ROIs
            self.roi_manager.refresh()
            self._on_rois_changed()
        # Record exact structured threshold algorithm ID & parameters (NEVER layer display title!) (Item 08)
        rec_params = dict(threshold_params) if threshold_params else {}
        if 'method' not in rec_params:
            # Parse canonical method safely if called from model segmentation / external caller
            known = ('Otsu', 'Manual', 'Triangle', 'Li', 'Yen', 'Local (Gaussian)', 'Local (Sauvola)')
            matched = next((m for m in known if m.lower() in name.lower()), None)
            rec_params['method'] = matched or 'Otsu'
        rec_params.pop('pixel_size_um', None)
        self.history_manager.record(
            'threshold', name, rec_params, channel=channel_presentation(source_layer)[0],
        )
        self.history_panel.refresh()
        self._mark_dirty()

    def _open_analyze_particles(self):
        scene = self._scene
        if scene is None or not scene.images:
            return
        snap = self._current_axis_snapshot()
        lbl_layer = next((l for l in ([self.viewer.layers.selection.active, *scene.annotations]) if isinstance(l, Labels)), None)
        if lbl_layer is None:
            QMessageBox.information(self, 'Analyze Particles', 'Create or select a Labels layer first (e.g. via Process → Segmentation → Threshold).')
            return
        lbl_2d = extract_2d_plane(
            lbl_layer, t_index=snap['t_val'], z_index=snap['z_val'],
            axis_indices=snap['axis_indices'], dims=snap['dims'],
        )
        planes = [
            (
                channel_presentation(l)[0],
                extract_2d_plane(
                    l, t_index=snap['t_val'], z_index=snap['z_val'],
                    axis_indices=snap['axis_indices'], step_override=snap['layer_steps'].get(l), dims=snap['dims'],
                ),
            )
            for l in scene.images
        ]
        py_um, px_um = _layer_pixel_size_um(scene.images[0])
        dlg = AnalyzeParticlesDialog(lbl_2d, planes, (py_um, px_um), parent=self)
        dlg.locate_requested.connect(self._locate_point_in_canvas)
        dlg.send_to_rois.connect(lambda ids: self._import_label_ids_to_rois(lbl_2d, ids))
        dlg.exec()

    def _locate_point_in_canvas(self, y: float, x: float, _label_id: int):
        scene = self._scene
        if scene is None or not scene.images:
            return
        ref = scene.images[0]
        world_y = y * float(ref.scale[-2])
        world_x = x * float(ref.scale[-1])
        cam = self.viewer.scene.camera
        cam.center = (*cam.center[:-2], world_y, world_x)

    def _import_label_ids_to_rois(self, lbl_2d: np.ndarray, keep_ids: list[int]):
        filtered = np.where(np.isin(lbl_2d, keep_ids), lbl_2d, 0)
        labels_array_to_rois(filtered, self.roi_model, scene_key=self._scene_key, group='Particle')
        self.roi_manager.refresh()
        self._on_rois_changed()

    def _open_model_segmentation(self):
        scene = self._scene
        if scene is None or not scene.images:
            return
        t_val, z_val = self._current_t_z()
        dlg = ModelSegmentationDialog(scene.images, current_t=t_val, current_z=z_val, parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.result_labels is not None:
            self._create_segmented_labels(
                dlg.result_layer, dlg.result_labels, dlg.result_name,
                dlg.import_rois_cb.isChecked(),
            )

    def _open_colocalization(self):
        scene = self._scene
        if scene is None or len(scene.images) < 2:
            QMessageBox.information(self, 'Colocalization', 'Open a multichannel image with at least 2 channels.')
            return
        t_val, z_val = self._current_t_z()
        rois = self.roi_model.rois_for_scene(self._scene_key)
        dlg = ColocalizationDialog(scene.images, rois, current_t=t_val, current_z=z_val, parent=self)
        cyan_mask_cmap = Colormap([[0, 0, 0, 0], [0.1, 0.9, 1.0, 0.65]], name='lutify_coloc_brush')
        dlg.highlight_mask_changed.connect(
            lambda ref, mask: self._show_live_preview(ref, mask.astype(np.uint8), colormap=cyan_mask_cmap, opacity=0.8)
        )
        dlg.highlight_cleared.connect(self._clear_live_preview)
        dlg.coloc_mask_layer_requested.connect(
            lambda ref, mask, name: self.viewer.add_labels(mask, name=name, scale=ref.scale[-2:], units=ref.units[-2:])
        )
        dlg.exec()

    # -----------------------------------------------------------------------
    # Figure & Video Export (Section VIII)
    # -----------------------------------------------------------------------

    def _open_figure_export(self):
        scene = self._scene
        if scene is None or not scene.images:
            QMessageBox.information(self, 'Figure Export', 'Open an image first.')
            return
        snap = self._current_axis_snapshot()
        rois = self.roi_model.rois_for_scene(self._scene_key)
        time_s, total_f = self._current_time_and_total(scene.images[0], snap['t_val'])
        dlg = FigureExportDialog(
            snap['images'], rois=rois, insets=self.pinned_insets,
            current_t=snap['t_val'], current_z=snap['z_val'],
            axis_indices=snap['axis_indices'],
            layer_steps=snap['layer_steps'],
            dims=snap['dims'],
            source_label=snap['source_label'],
            default_stem=snap['default_stem'],
            default_output_dir=snap['default_output_dir'],
            preset_store_path=self._montage_preset_store_path,
            initial_preset=self._active_montage_preset,
            overlay_config=self.overlay_config,
            current_time_s=time_s,
            total_frames=total_f,
            parent=self,
        )
        dlg.exec()
        sel_preset = dlg.selected_preset_name()
        if sel_preset:
            self._active_montage_preset = sel_preset
        out_txt = dlg.output_dir_edit.text().strip()
        if out_txt:
            self._last_montage_output_dir = Path(out_txt)

    def _available_montage_presets(self) -> dict[str, MontagePreset]:
        presets = dict(BUILTIN_MONTAGE_PRESETS)
        presets.update(load_montage_presets(self._montage_preset_store_path))
        return presets

    def _select_active_montage_preset(self, preset_name: str):
        self._active_montage_preset = str(preset_name)

    def _populate_montage_preset_menu(self):
        self._montage_preset_menu.clear()
        presets = self._available_montage_presets()
        active = self._active_montage_preset or DEFAULT_1TO1_PRESET_NAME
        if active not in presets:
            active = DEFAULT_1TO1_PRESET_NAME

        hdr = self._montage_preset_menu.addAction(f'Active Preset: {active}')
        hdr.setEnabled(False)
        self._montage_preset_menu.addSeparator()

        for name in presets:
            act = self._montage_preset_menu.addAction(name)
            act.setCheckable(True)
            act.setChecked(name == active)
            act.triggered.connect(lambda _checked=False, n=name: self._select_active_montage_preset(n))

        self._montage_preset_menu.addSeparator()
        export_now = self._montage_preset_menu.addAction('Export Now (One-Click)')
        export_now.triggered.connect(lambda _checked=False: self._quick_export_montage())
        cfg_act = self._montage_preset_menu.addAction('Publication Figure Export & Presets…')
        cfg_act.triggered.connect(self._open_figure_export)

    def _quick_export_montage(
        self,
        *,
        preset_name: str | None = None,
        output_dir: str | Path | None = None,
        stem: str | None = None,
        explicit_mapping: dict[int, int] | None = None,
        interactive: bool = True,
    ) -> list[Path]:
        """One-click direct montage export using the active preset on current file, Series, and full axes (P1-3)."""
        scene = self._scene
        if scene is None or not scene.images:
            if interactive:
                QMessageBox.information(self, 'Export Montage', 'Open an image first.')
            return []

        snap = self._current_axis_snapshot()
        images = snap['images']
        presets = self._available_montage_presets()
        chosen_name = preset_name or self._active_montage_preset or DEFAULT_1TO1_PRESET_NAME
        preset = presets.get(chosen_name) or BUILTIN_MONTAGE_PRESETS[DEFAULT_1TO1_PRESET_NAME]
        self._active_montage_preset = preset.name

        # Confirm generic Channel 1/2 mapping before blindly applying staining names/colors
        mapping = explicit_mapping
        cache_key = (snap['scene_key'], preset.name, tuple(id(l) for l in images))
        if mapping is None and preset_needs_channel_confirmation(preset, images):
            cached = self._confirmed_preset_mappings.get(cache_key)
            if cached is not None:
                mapping = cached
            elif interactive:
                confirm = ChannelMappingConfirmDialog(preset, images, parent=self)
                if confirm.exec() != QDialog.DialogCode.Accepted:
                    return []
                mapping = confirm.mapping()
                self._confirmed_preset_mappings[cache_key] = dict(mapping)
            else:
                raise ValueError(
                    'Target channels have generic names (e.g. Channel 1/2); '
                    'confirm channel mapping before applying this preset.'
                )

        panel_specs, merge_layers, ch_overrides = build_panels_from_preset(
            preset, images, explicit_mapping=mapping,
        )
        rois = self.roi_model.rois_for_scene(self._scene_key)
        time_s, total_f = self._current_time_and_total(images[0], snap['t_val'])
        out_base = (
            Path(output_dir)
            if output_dir is not None
            else (Path(preset.output_dir) if str(preset.output_dir).strip() else snap['default_output_dir'])
        )
        out_base.mkdir(parents=True, exist_ok=True)
        out_stem = str(stem or snap['default_stem']).strip() or 'montage'
        formats = list(preset.output_formats) if preset.output_formats else ['png', 'tif']
        cols = int(preset.cols) if int(preset.cols) > 0 else max(1, len(panel_specs))
        rows = max(1, int(preset.rows))
        border_col = '#ffffff' if str(preset.bg_color).lower() in ('#000000', 'black') else '#222222'
        show_rois = bool(getattr(preset, 'show_rois', False))
        show_insets = bool(getattr(preset, 'show_insets', False))

        try:
            if str(preset.layout_mode) == 'original_1to1':
                rgb, _layout, _meta = render_publication_montage_rgb(
                    images,
                    panel_specs=panel_specs,
                    merge_layers=merge_layers,
                    rows=rows,
                    cols=cols,
                    gap_px=int(preset.gap_px),
                    outer_margin_px=int(preset.outer_margin_px),
                    bg_color=preset.bg_color,
                    divider_color=preset.divider_color,
                    border_width=float(preset.border_width),
                    border_color=border_col,
                    t_index=snap['t_val'],
                    z_index=snap['z_val'],
                    axis_indices=snap['axis_indices'],
                    layer_steps=snap['layer_steps'],
                    dims=snap['dims'],
                    show_labels=bool(preset.show_labels),
                    label_font_size=float(preset.label_font_size),
                    label_placement=preset.label_placement,
                    label_position=preset.label_position,
                    panel_letters=preset.panel_letters,
                    show_scale_bar=bool(preset.show_scale_bar),
                    scale_bar_length=float(preset.scale_bar_length),
                    scale_bar_unit=preset.scale_bar_unit,
                    scale_bar_orientation=preset.scale_bar_orientation,
                    scale_bar_position=preset.scale_bar_position,
                    scale_bar_scope=preset.scale_bar_scope,
                    rois=rois,
                    show_rois=show_rois,
                    insets=self.pinned_insets,
                    show_insets=show_insets,
                    overlay_config=self.overlay_config,
                    match_viewer=bool(preset.match_viewer),
                    frame_time_s=time_s,
                    total_frames=total_f,
                    channel_overrides=ch_overrides,
                    grayscale_channels=bool(preset.grayscale_channels),
                    strict_scale_bar=True,
                )
                written = save_montage_outputs(rgb, out_base, out_stem, formats, auto_number=True)
            else:
                fig = compose_publication_figure(
                    images,
                    panel_specs=panel_specs,
                    merge_layers=merge_layers,
                    rows=rows,
                    cols=cols,
                    t_index=snap['t_val'],
                    z_index=snap['z_val'],
                    axis_indices=snap['axis_indices'],
                    layer_steps=snap['layer_steps'],
                    dims=snap['dims'],
                    bg_color=preset.bg_color,
                    border_color=border_col,
                    border_width=float(preset.border_width),
                    spacing=float(preset.spacing),
                    show_labels=bool(preset.show_labels),
                    label_font_size=float(preset.label_font_size),
                    label_placement=preset.label_placement,
                    label_position=preset.label_position,
                    panel_letters=preset.panel_letters,
                    show_scale_bar=bool(preset.show_scale_bar),
                    scale_bar_um=float(preset.scale_bar_length),
                    scale_bar_unit=preset.scale_bar_unit,
                    scale_bar_orientation=preset.scale_bar_orientation,
                    scale_bar_position=preset.scale_bar_position,
                    scale_bar_scope=preset.scale_bar_scope,
                    rois=rois,
                    show_rois=show_rois,
                    insets=self.pinned_insets,
                    show_insets=show_insets,
                    dpi=int(preset.dpi),
                    overlay_config=self.overlay_config,
                    match_viewer=bool(preset.match_viewer),
                    frame_time_s=time_s,
                    total_frames=total_f,
                    channel_overrides=ch_overrides,
                    grayscale_channels=bool(preset.grayscale_channels),
                    strict_scale_bar=True,
                )
                targets = unique_output_paths(out_base, out_stem, formats)
                written = []
                for p in targets:
                    save_publication_figure(fig, p, dpi=int(preset.dpi))
                    written.append(p)
        except (MergeCompatibilityError, ScaleBarRangeError, CalibrationMissingError, ValueError) as exc:
            if interactive:
                box = QMessageBox(self)
                box.setIcon(QMessageBox.Icon.Warning)
                box.setWindowTitle('Montage Export Blocked')
                box.setText(str(exc))
                open_btn = box.addButton('Open Export Dialog…', QMessageBox.ButtonRole.AcceptRole)
                box.addButton(QMessageBox.StandardButton.Close)
                box.exec()
                if box.clickedButton() == open_btn:
                    self._open_figure_export()
                return []
            raise

        self._last_montage_output_dir = out_base
        if written and interactive:
            names = ', '.join(p.name for p in written)
            show_info(f'Exported montage ({preset.name}): {names}')
        return written

    def _current_time_and_total(self, ref_layer, t_val: int | None) -> tuple[float | None, int | None]:
        t_ax = _axis_index(ref_layer, ('t', 'time'))
        if t_ax is None:
            return None, None
        raw = ref_layer.data[0] if ref_layer.multiscale else ref_layer.data
        total = int(raw.shape[t_ax])
        if t_val is None:
            return None, total
        try:
            from ._reader import get_frame_timestamps
            times, unit = get_frame_timestamps(ref_layer, total)
            if unit == 's' and 0 <= t_val < len(times):
                return float(times[t_val]), total
        except Exception:
            pass
        return float(t_val), total

    def _export_current_ome_tiff(self):
        scene = self._scene
        if scene is None or not scene.images:
            return
        path, _ = QFileDialog.getSaveFileName(self, 'Export OME-TIFF', 'export.ome.tif', 'OME-TIFF (*.ome.tif *.tif)')
        if not path:
            return
        try:
            export_ome_tiff(path, scene.images)
        except Exception as exc:
            QMessageBox.warning(self, 'Export Failed', str(exc))

    def _open_video_export(self):
        scene = self._scene
        if scene is None or not scene.images:
            QMessageBox.information(self, 'Video Export', 'Open a time-series image first.')
            return
        _, z_val = self._current_t_z()
        rois = self.roi_model.rois_for_scene(self._scene_key)
        sel_ids = self.roi_manager.selected_or_visible_ids() if hasattr(self, 'roi_manager') else []
        selected_roi = next((r for r in rois if r.roi_id in sel_ids), (rois[0] if rois else None))
        snap = self.time_trace_panel.get_snapshot_for_video()
        open_groups = []
        for g_key, grp in self._groups.items():
            g_scene = grp.scene
            if g_scene is None or not g_scene.images:
                continue
            ref = g_scene.images[0]
            t_ax = _axis_index(ref, ('t', 'time'))
            z_ax = _axis_index(ref, ('z', 'depth'))
            d0 = ref.data[0] if getattr(ref, 'multiscale', False) else ref.data
            n_f = int(d0.shape[t_ax]) if t_ax is not None else 1
            grp_z = None
            if z_ax is not None:
                if (g_key, grp.active_scene) == self._scene_key:
                    grp_z = z_val
                elif g_scene.view is not None and len(g_scene.view.step) >= ref.ndim:
                    offset = len(g_scene.view.step) - ref.ndim
                    if 0 <= z_ax + offset < len(g_scene.view.step):
                        grp_z = int(g_scene.view.step[z_ax + offset])
                else:
                    grp_z = 0
            open_groups.append({
                'name': grp.name,
                'path': grp.path,
                'scene_key': (g_key, grp.active_scene),
                'layers': list(g_scene.images),
                'rois': self.roi_model.rois_for_scene((g_key, grp.active_scene)),
                'z_index': grp_z,
                'trace_snapshot': (snap if (g_key, grp.active_scene) == self._scene_key else None),
                'n_frames': n_f,
            })
        dlg = VideoExportDialog(
            scene.images,
            rois=rois,
            selected_roi=selected_roi,
            trace_snapshot=snap,
            current_z=z_val,
            viewer=self.viewer,
            overlay_config=self.overlay_config,
            open_groups=open_groups,
            is_dark=self._is_dark_ui(),
            parent=self,
        )
        dlg.exec()

    # -----------------------------------------------------------------------
    # Overlay Studio & Immersive Viewing Mode (Sections I–XI)
    # -----------------------------------------------------------------------

    def _is_dark_ui(self) -> bool:
        try:
            theme = get_theme(self.viewer.theme)
            return QColor(theme.background.as_hex()).lightness() < 128
        except Exception:
            return True

    def _apply_canvas_background(self):
        if not self._running or not hasattr(self, '_qt_viewer'):
            return
        try:
            bg = self.overlay_config.panel_borders.canvas_bg or '#000000'
            self._qt_viewer.canvas._scene_canvas.bgcolor = bg
        except Exception:
            pass

    def _apply_overlay_config_to_workspace(self, cfg: OverlayConfig, *, sync_studio: bool = True, sync_measurements: bool = True):
        self.overlay_config = cfg
        if self._running:
            if hasattr(self, '_montage'):
                self._montage.set_panel_style(cfg.panel_borders)
            self._apply_canvas_background()
            if sync_measurements and self._measurements is not None:
                self._measurements.set_overlay_config(cfg, sync_setting=True)
            if self._scene is not None:
                self._build_channel_bar(self._scene.images)
        if sync_studio and self._overlay_studio is not None:
            self._overlay_studio.set_config(cfg, record_history=False, emit_signal=False)

    def _on_overlay_config_changed(self, cfg: OverlayConfig):
        self._apply_overlay_config_to_workspace(cfg, sync_studio=True, sync_measurements=False)
        self._mark_dirty()

    def _on_studio_config_changed(self, cfg: OverlayConfig):
        self._apply_overlay_config_to_workspace(cfg, sync_studio=False, sync_measurements=True)
        self._mark_dirty()

    def _update_overlay_studio_preview(self):
        if self._overlay_studio is None or not self._running:
            return
        scene = self._scene
        if scene is None or not scene.images:
            self._overlay_studio.update_preview_context(
                bg_image=None, um_per_px=0.109, channel_color='#FFFFFF', local_luminance=0.08,
            )
            return
        t_val, z_val = self._current_t_z()
        active_ch = scene.channel
        local_lum = 0.08
        try:
            sel_name = channel_presentation(active_ch)[0] if active_ch is not None else 'All'
            rgb = render_channels_rgb(scene.images, t_index=t_val, z_index=z_val, selected_channel_name=sel_name, dims=self.viewer.dims)
            h, w = rgb.shape[:2]
            # Extract real bottom-right corner patch from current image for live preview backdrop
            crop_h = max(32, min(h, int(round(h * 0.42))))
            crop_w = max(64, min(w, int(round(w * 0.62))))
            patch = np.ascontiguousarray(rgb[h - crop_h:h, w - crop_w:w])
            p_norm = patch.astype(float) / 255.0
            local_lum = float(np.mean(0.2126 * p_norm[..., 0] + 0.7152 * p_norm[..., 1] + 0.0722 * p_norm[..., 2]))
            qimg = QImage(patch.data, patch.shape[1], patch.shape[0], patch.shape[1] * 3, QImage.Format.Format_RGB888).copy()
        except Exception:
            qimg = None
        ref = active_ch or scene.images[0]
        _, px_um = _layer_pixel_size_um(ref)
        ch_color = channel_presentation(active_ch)[1] if active_ch is not None else '#FFFFFF'
        zoom_factor = max(0.1, float(getattr(self.viewer.scene.camera, 'zoom', 1.0) or 1.0))
        eff_um_per_screen_px = (px_um / zoom_factor) if (px_um and px_um > 0) else 0.109
        self._overlay_studio.update_preview_context(
            bg_image=qimg,
            um_per_px=eff_um_per_screen_px,
            channel_color=ch_color,
            local_luminance=local_lum,
        )

    def open_overlay_studio(self, section: str = 'scale_bar'):
        """Open the non-modal floating/dockable Overlay Studio inspector focused on `section`."""
        if not self._running:
            return
        if self._overlay_studio is None:
            self._overlay_studio = OverlayStudioPanel(self.overlay_config, parent=self._main_window)
            self._overlay_studio.setWindowFlags(
                Qt.WindowType.Tool | Qt.WindowType.WindowTitleHint | Qt.WindowType.WindowCloseButtonHint
            )
            self._overlay_studio.config_changed.connect(self._on_studio_config_changed)
            self._overlay_studio.dock_toggle_requested.connect(self._toggle_overlay_studio_dock)
            self._overlay_studio.close_requested.connect(self._on_overlay_studio_closed)
            self._overlay_studio.apply_theme(is_dark=self._is_dark_ui())
        else:
            self._overlay_studio.set_config(self.overlay_config, record_history=False, emit_signal=False)
            self._overlay_studio.apply_theme(is_dark=self._is_dark_ui())

        self._update_overlay_studio_preview()
        self._overlay_studio.focus_section(section or 'scale_bar')

        if self._overlay_studio_docked and self._overlay_studio_dock is not None:
            self._overlay_studio_dock.show()
            self._overlay_studio_dock.raise_()
        else:
            # Position neatly at the right edge of the canvas
            try:
                canvas_w = self._qt_viewer.canvas.native
                top_right = canvas_w.mapToGlobal(canvas_w.rect().topRight())
                studio_w = self._overlay_studio.width() or 342
                studio_h = min(max(520, canvas_w.height() - 32), 780)
                self._overlay_studio.resize(studio_w, studio_h)
                self._overlay_studio.move(max(12, top_right.x() - studio_w - 14), max(24, top_right.y() + 14))
            except Exception:
                pass
            self._overlay_studio.show()
            self._overlay_studio.raise_()

    def _toggle_overlay_studio_dock(self):
        if not self._running or self._overlay_studio is None:
            return
        if not self._overlay_studio_docked:
            self._overlay_studio.hide()
            self._overlay_studio.setWindowFlags(Qt.WindowType.Widget)
            self._overlay_studio_dock = QtViewerDockWidget(
                self._qt_viewer, self._overlay_studio, name='Overlay Studio',
                area='right', allowed_areas=['left', 'right'], close_btn=True,
                object_name='napari-lutify-overlay-studio', add_vertical_stretch=False,
            )
            self._main_window.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self._overlay_studio_dock)
            self._overlay_studio_dock.show()
            self._overlay_studio.show()
            self._overlay_studio_docked = True
            self._overlay_studio.set_docked_state(True)
        else:
            dock = self._overlay_studio_dock
            self._overlay_studio_dock = None
            self._overlay_studio_docked = False
            self._overlay_studio.set_docked_state(False)
            if dock is not None:
                self._overlay_studio.setParent(self._main_window)
                self._main_window.removeDockWidget(dock)
                dock.deleteLater()
            self._overlay_studio.setWindowFlags(
                Qt.WindowType.Tool | Qt.WindowType.WindowTitleHint | Qt.WindowType.WindowCloseButtonHint
            )
            self.open_overlay_studio('scale_bar')

    def _on_overlay_studio_closed(self):
        if self._overlay_studio_docked and self._overlay_studio_dock is not None:
            self._overlay_studio_dock.hide()

    def _install_immersive_support(self):
        if not hasattr(self, '_main_window') or self._main_window is None:
            return
        for seq in ('Ctrl+Shift+F', 'F11'):
            sc = QShortcut(QKeySequence(seq), self._main_window)
            sc.setContext(Qt.ShortcutContext.WindowShortcut)
            sc.activated.connect(self.toggle_immersive_mode)
            self._immersive_shortcuts.append(sc)
        self._immersive_watcher = _ImmersiveEdgeWatcher(self)
        self._qt_viewer.canvas.native.installEventFilter(self._immersive_watcher)
        self.channel_bar.installEventFilter(self._immersive_watcher)
        self._qt_viewer.dims.installEventFilter(self._immersive_watcher)

    def _remove_immersive_support(self):
        if self._immersive_active:
            self.set_immersive_mode(False)
        self._immersive_hide_timer.stop()
        if self._immersive_watcher is not None:
            try:
                self._qt_viewer.canvas.native.removeEventFilter(self._immersive_watcher)
                self.channel_bar.removeEventFilter(self._immersive_watcher)
                self._qt_viewer.dims.removeEventFilter(self._immersive_watcher)
            except Exception:
                pass
            self._immersive_watcher = None
        for sc in self._immersive_shortcuts:
            try:
                sc.setEnabled(False)
                sc.deleteLater()
            except Exception:
                pass
        self._immersive_shortcuts.clear()

    @property
    def immersive_mode(self) -> bool:
        return bool(self._immersive_active)

    def toggle_immersive_mode(self):
        self.set_immersive_mode(not self._immersive_active)

    def set_immersive_mode(self, enabled: bool):
        """Toggle Immersive Viewing Mode: hide chrome & docks, float bottom bar on hover."""
        if not self._running or not hasattr(self, '_main_window') or self._main_window is None:
            return
        enabled = bool(enabled)
        if enabled == self._immersive_active:
            return
        dock = self._dock()
        menu_bar = self._main_window.menuBar()
        status_bar = self._main_window.statusBar()
        if enabled:
            self._immersive_active = True
            self._immersive_snapshot = {
                'dock': dock.isVisible() if dock is not None else True,
                'controls': self._controls_dock.isVisible() if hasattr(self, '_controls_dock') and self._controls_dock is not None else True,
                'tools_bar': self._tools_bar.isVisible() if self._tools_bar is not None else False,
                'studio_dock': self._overlay_studio_dock.isVisible() if self._overlay_studio_dock is not None else False,
                'studio_float': self._overlay_studio.isVisible() if (self._overlay_studio is not None and not self._overlay_studio_docked) else False,
                'menu_bar': menu_bar.isVisible() if menu_bar is not None else True,
                'status_bar': status_bar.isVisible() if status_bar is not None else True,
                'channel_bar': self.channel_bar.isVisible(),
                'dims': self._qt_viewer.dims.isVisible(),
                'trace': self.time_trace_panel.isVisible(),
            }
            if dock is not None:
                dock.hide()
            if hasattr(self, '_controls_dock') and self._controls_dock is not None:
                self._controls_dock.hide()
            if self._tools_bar is not None:
                self._tools_bar.hide()
            if self._overlay_studio_dock is not None:
                self._overlay_studio_dock.hide()
            if self._overlay_studio is not None and not self._overlay_studio_docked:
                self._overlay_studio.hide()
            if menu_bar is not None:
                menu_bar.hide()
            if status_bar is not None:
                status_bar.hide()
            self.time_trace_panel.hide()
            self.channel_bar.hide()
            self._qt_viewer.dims.hide()
        else:
            self._immersive_hide_timer.stop()
            snap = dict(self._immersive_snapshot)
            self._immersive_snapshot.clear()
            self._immersive_active = False
            if dock is not None and snap.get('dock', True):
                dock.show()
            if hasattr(self, '_controls_dock') and self._controls_dock is not None and snap.get('controls', True):
                self._controls_dock.show()
            if self._tools_bar is not None:
                self._tools_bar.setVisible(bool(snap.get('tools_bar', True)))
            if self._overlay_studio_dock is not None and snap.get('studio_dock', False):
                self._overlay_studio_dock.show()
            if self._overlay_studio is not None and not self._overlay_studio_docked and snap.get('studio_float', False):
                self._overlay_studio.show()
            if menu_bar is not None and snap.get('menu_bar', True):
                menu_bar.show()
            if status_bar is not None and snap.get('status_bar', True):
                status_bar.show()
            self.channel_bar.setVisible(bool(snap.get('channel_bar', False) and self._scene is not None and self._scene.images))
            self._qt_viewer.dims.setVisible(bool(snap.get('dims', True)))
            self.time_trace_panel.setVisible(bool(snap.get('trace', False)))
        if self._measurements is not None:
            self._measurements.schedule()

    def _handle_immersive_pointer(self, obj, event):
        if not self._immersive_active:
            return
        if obj in (self.channel_bar, self._qt_viewer.dims):
            self._immersive_hide_timer.stop()
            return
        native = self._qt_viewer.canvas.native
        pt = event.position() if hasattr(event, 'position') else event.pos()
        h = max(1, native.height())
        if pt.y() >= h - 56:
            self._immersive_hide_timer.stop()
            if self._scene is not None and self._scene.images:
                self.channel_bar.show()
            if self._immersive_snapshot.get('dims', True):
                self._qt_viewer.dims.show()
        elif pt.y() < h - 96 and (self.channel_bar.isVisible() or self._qt_viewer.dims.isVisible()):
            if not self._immersive_hide_timer.isActive():
                self._immersive_hide_timer.start(800)

    def _schedule_immersive_hide(self):
        if self._immersive_active and not self._immersive_hide_timer.isActive():
            self._immersive_hide_timer.start(800)

    def _hide_immersive_bottom_bars(self):
        if not self._immersive_active:
            return
        self.channel_bar.hide()
        self._qt_viewer.dims.hide()

    # -----------------------------------------------------------------------
    # Project Save, Load, Auto-Save & Crash Recovery (Section IX)
    # -----------------------------------------------------------------------

    def _run_autosave(self):
        if (not self._running or not self._dirty
                or not any(g.path for g in self._groups.values())
                or self._autosave_worker is not None):
            return
        try:
            snap = snapshot_project_state(self, notes=self._project_notes)
        except Exception as exc:
            self._on_autosave_error(exc)
            return
        self._autosave_cancelled = False
        target = self._session_autosave_path
        worker = create_worker(
            write_project_snapshot,
            target,
            snap,
            create_version_snapshot=False,
            cancel_check=lambda: self._autosave_cancelled,
            _start_thread=False,
            _ignore_errors=True,
        )
        self._autosave_worker = worker
        worker.returned.connect(self._on_autosave_done)
        worker.errored.connect(self._on_autosave_error)
        worker.finished.connect(lambda w=worker: self._on_autosave_finished(w))
        worker.start()

    def _on_autosave_done(self, _path=None):
        if not self._running or self._autosave_cancelled:
            return
        self._last_autosave_time = datetime.now().strftime('%H:%M:%S')
        self._last_autosave_error = None
        dock = self._dock()
        if dock is not None:
            dock.setToolTip(f'Last auto-saved at {self._last_autosave_time}')

    def _on_autosave_error(self, exc):
        if isinstance(exc, InterruptedError) or self._autosave_cancelled:
            cleanup_temp_files(self._session_autosave_path.with_suffix('.lutify.assets'))
            return
        self._last_autosave_error = str(exc)
        last = self._last_autosave_time or 'never'
        show_warning(f'Auto-save failed ({exc}). Last successful auto-save: {last}')
        dock = self._dock()
        if dock is not None:
            dock.setToolTip(f'Auto-save failed ({exc}); last saved: {last}')

    def _on_autosave_finished(self, worker):
        if self._autosave_worker is worker:
            self._autosave_worker = None

    def _in_memory_group_names(self) -> list[str]:
        return [grp.name for grp in self._groups.values() if not grp.path]

    def _warn_in_memory_groups(self) -> bool:
        unsaved = self._in_memory_group_names()
        if not unsaved:
            return True
        ans = QMessageBox.question(
            self,
            'Unsaved In-Memory Layers',
            'The following image group(s) are not backed by files on disk and will NOT be included '
            'in the .lutify project unless exported/saved first:\n\n• '
            + '\n• '.join(unsaved[:10])
            + '\n\nContinue saving the remaining file-backed items?',
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Yes,
        )
        return ans == QMessageBox.StandardButton.Yes

    def save_project_quick(self):
        # Partial recovery protection: default to saving a recovery copy instead of overwriting original (Item 11)
        if self._partial_recovery:
            self.save_project_as_dialog()
            return
        if self._project_path is None:
            self.save_project_as_dialog()
            return
        if not self._warn_in_memory_groups():
            return
        try:
            save_project(self._project_path, self, notes=self._project_notes, create_version_snapshot=True)
            record_recent_project(self._project_path)
            self._dirty = False
            self._update_dock_title()
        except Exception as exc:
            QMessageBox.warning(self, 'Save Project Failed', str(exc))

    def save_project_as_dialog(self):
        if self._partial_recovery and self._partial_recovery_source_path is not None:
            src = self._partial_recovery_source_path
            default = str(src.with_name(f'{src.stem}_recovered.lutify'))
        else:
            default = str(self._project_path) if self._project_path else 'Experiment_01.lutify'
        path, _ = QFileDialog.getSaveFileName(self, 'Save Lutify Project', default, 'Lutify Project (*.lutify)')
        if not path:
            return
        if not self._warn_in_memory_groups():
            return
        try:
            saved = save_project(path, self, notes=self._project_notes, create_version_snapshot=True)
            self._project_path = saved
            self._partial_recovery = False
            self._partial_recovery_source_path = None
            record_recent_project(saved)
            self._dirty = False
            self._update_dock_title()
            self._sync_file_tree()
        except Exception as exc:
            QMessageBox.warning(self, 'Save Project Failed', str(exc))

    def open_project_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Open Lutify Project', '', 'Lutify Project (*.lutify)')
        if path:
            self.load_project(path)

    def load_project(self, path: str | Path, *, silent: bool = False):
        proj = Path(path)
        if not proj.is_file():
            if not silent:
                QMessageBox.warning(self, 'Open Project', f'Project file not found:\n{proj}')
            return False
        try:
            manifest = json.loads(proj.read_text(encoding='utf-8'))
        except Exception as exc:
            if not silent:
                QMessageBox.warning(self, 'Invalid Project File', str(exc))
            return False

        resolved, _missing_files, mismatches = resolve_project_files(
            manifest, proj.parent, parent_widget=None if silent else self, return_details=True,
        )
        assets_dir = resolve_assets_dir(manifest, proj)
        missing_assets: list[str] = []
        preserved_missing_entries: list[dict] = []

        if manifest.get('measurements_config'):
            self.roi_model.config = SetMeasurementsConfig.from_dict(manifest['measurements_config'])
        if isinstance(manifest.get('overlay_config'), dict):
            restored_overlay = OverlayConfig.from_dict(manifest['overlay_config'])
            self._apply_overlay_config_to_workspace(restored_overlay, sync_studio=True, sync_measurements=True)
        self._project_notes = str(manifest.get('notes', ''))
        if manifest.get('experimental_events') is not None:
            self.time_trace_panel.set_events([ExperimentalEvent.from_dict(e) for e in manifest.get('experimental_events', [])])
        if manifest.get('operation_history') is not None:
            self.history_manager.entries = list(manifest.get('operation_history', []))
            self.history_panel.refresh()
        self.pinned_insets = [
            PinnedInset(name=i['name'], center_yx=tuple(i['center_yx']), radius_px=int(i['radius_px']),
                        zoom_factor=int(i['zoom_factor']), border_color=i.get('border_color', '#facc15'))
            for i in manifest.get('pinned_insets', [])
        ]

        active_target = None
        for fentry in manifest.get('files', []):
            orig_path = fentry.get('path', '')
            raw_path = resolved.get(orig_path)
            if not raw_path or not Path(raw_path).is_file():
                mm = mismatches.get(orig_path)
                if mm is not None:
                    missing_assets.append(f'Source fingerprint mismatch: {orig_path} ({mm["reason"]})')
                else:
                    missing_assets.append(f'Source file missing: {orig_path}')
                preserved_missing_entries.append(dict(fentry))
                continue
            self.open_paths([raw_path])
            key = normcase(abspath(raw_path))
            group = self._groups.get(key)
            if group is None:
                continue
            group.expanded = bool(fentry.get('expanded', False))
            if fentry.get('is_current'):
                active_target = (key, fentry.get('active_scene', group.active_scene))
            for _sk_str, sc_data in fentry.get('scenes', {}).items():
                s_key = sc_data.get('scene_key', 0)
                scene = group.scenes.get(s_key)
                if scene is None:
                    continue
                # Replace prior annotations & ROIs for this scene so repeated project loads never duplicate state
                existing_anns = list(scene.annotations)
                if existing_anns:
                    with self._internal_change():
                        for old_ann in existing_anns:
                            if old_ann in self.viewer.layers:
                                self.viewer.layers.remove(old_ann)
                            self._unregister(old_ann)
                self.roi_model.rois = [r for r in self.roi_model.rois if r.scene_key != (key, s_key)]

                for img, ch_cfg in zip(scene.images, sc_data.get('channels', [])):
                    self._restore_channel_state(img, ch_cfg)
                for ann in sc_data.get('annotations', []):
                    atype = ann.get('type')
                    meta = {'napari_lutify_document_path': group.path, 'napari_lutify_document_scene': s_key}
                    opts = {'name': ann['name'], 'visible': ann.get('visible', True),
                            'opacity': ann.get('opacity', 1.0), 'metadata': meta}
                    if ann.get('scale'):
                        opts['scale'] = tuple(ann['scale'])
                    if ann.get('units'):
                        opts['units'] = tuple(ann['units'])
                    if ann.get('translate'):
                        opts['translate'] = tuple(ann['translate'])
                    if ann.get('axis_labels'):
                        opts['axis_labels'] = tuple(ann['axis_labels'])
                    if ann.get('affine'):
                        opts['affine'] = np.asarray(ann['affine'], dtype=float)
                    if atype == 'shapes':
                        data = [np.asarray(d, dtype=float) for d in ann.get('data', [])]
                        opts['shape_type'] = ann.get('shape_type', 'polygon')
                        if ann.get('edge_width'):
                            opts['edge_width'] = list(ann['edge_width'])
                        layer = Layer.create(data, opts, 'shapes')
                        self._register(layer)
                    elif atype == 'points':
                        data = np.asarray(ann.get('data', []), dtype=float)
                        if ann.get('size'):
                            opts['size'] = np.asarray(ann['size'], dtype=float)
                        layer = Layer.create(data, opts, 'points')
                        self._register(layer)
                    elif atype in ('labels', 'child_image') and ann.get('asset'):
                        asset_name = str(ann['asset'])
                        ap = assets_dir / asset_name
                        if not ap.is_file():
                            missing_assets.append(f'{ann.get("name", atype)}: {asset_name}')
                            continue
                        try:
                            with np.load(ap) as npz:
                                arr = np.array(npz['data'], copy=True)
                        except Exception as exc:
                            missing_assets.append(f'{ann.get("name", atype)}: {asset_name} ({exc})')
                            continue
                        if atype == 'labels':
                            layer = Layer.create(arr, opts, 'labels')
                        else:
                            meta['napari_lutify_child_image'] = True
                            meta['napari_lutify_processing_history'] = ann.get('processing_history', [])
                            if ann.get('source_frame_indices'):
                                meta['napari_lutify_source_frame_indices'] = dict(ann['source_frame_indices'])
                            opts['colormap'] = ann.get('colormap', 'gray')
                            if ann.get('contrast_limits'):
                                opts['contrast_limits'] = tuple(float(v) for v in ann['contrast_limits'])
                            if ann.get('gamma') is not None:
                                opts['gamma'] = float(ann['gamma'])
                            layer = Layer.create(arr, opts, 'image')
                            if ann.get('contrast_limits'):
                                layer.auto_contrast = False
                                layer._should_calc_clims = False
                        self._register(layer)
                for rdata in sc_data.get('rois', []):
                    rec = ROIRecord.from_dict(rdata, scene_key=(key, s_key))
                    self.roi_model.rois.append(rec)
                # Restore saved active channel & view state (T/Z step, margins, camera center & zoom)
                active_ch_name = sc_data.get('active_channel')
                if active_ch_name:
                    scene.channel = next(
                        (img for img in scene.images if (lutify_metadata(img.metadata, 'name') or img.name) == active_ch_name),
                        None,
                    )
                vdata = sc_data.get('view')
                if isinstance(vdata, dict) and vdata.get('step') is not None:
                    n_step = len(vdata['step'])
                    raw_margins = vdata.get('margins')
                    if isinstance(raw_margins, list) and len(raw_margins) == 2 and all(len(m) == n_step for m in raw_margins):
                        margins = (tuple(float(x) for x in raw_margins[0]), tuple(float(x) for x in raw_margins[1]))
                    else:
                        margins = ((0.0,) * n_step, (0.0,) * n_step)
                    scene.view = _ViewState(
                        tuple(vdata['step']),
                        tuple(vdata.get('order', range(n_step))),
                        int(vdata.get('ndisplay', 2)),
                        margins,
                        tuple(vdata.get('center', (0.0, 0.0))),
                        float(vdata.get('zoom', 1.0)),
                        tuple(vdata.get('angles', (0.0, 0.0, 90.0))),
                    )

        if active_target is not None:
            self._activate(*active_target, capture=False)
        self._last_load_missing_assets = list(missing_assets)
        self._last_load_mismatches = dict(mismatches)
        self._preserved_missing_files = preserved_missing_entries
        self._partial_recovery = bool(missing_assets)
        if self._partial_recovery:
            # Protect original .lutify from accidental quick-save overwrite after partial recovery (Item 11)
            self._partial_recovery_source_path = proj
            self._project_path = None
        else:
            self._partial_recovery_source_path = None
            self._project_path = proj
        record_recent_project(proj)
        self._dirty = False
        self._update_dock_title()
        self._sync_file_tree()
        self.roi_manager.refresh()
        self._sync_roi_overlays()
        if missing_assets and not silent:
            listing = '\n'.join(f'• {item}' for item in missing_assets[:12])
            extra_msg = f'\n… and {len(missing_assets) - 12} more.' if len(missing_assets) > 12 else ''
            QMessageBox.warning(
                self,
                'Partial Project Recovery',
                f'Project loaded with partial recovery ({len(missing_assets)} missing/unreadable asset(s)):\n\n'
                f'{listing}{extra_msg}',
            )
        return True

    def _populate_recent_menu(self):
        self._recent_menu.clear()
        recent = load_recent_projects()
        if not recent:
            act = self._recent_menu.addAction('(No recent projects)')
            act.setEnabled(False)
            return
        for p in recent:
            self._recent_menu.addAction(p, lambda path=p: self.load_project(path))

    def _open_version_history(self):
        if self._project_path is None:
            QMessageBox.information(self, 'Version History', 'Save the current project first to enable version history.')
            return
        dlg = VersionHistoryDialog(self._project_path, parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.selected_snapshot is not None:
            self.load_project(dlg.selected_snapshot)

    def _open_project_notes(self):
        dlg = ProjectNotesDialog(self._project_notes, parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._project_notes = dlg.notes_text()
            self._mark_dirty()

    def _restore_channel_state(self, img: Image, ch_cfg: dict):
        """Restore complete channel display, spatial geometry, calibration, and sensor_max state (Item 02)."""
        apply_channel_override(
            img,
            name=ch_cfg.get('name'),
            wavelength=ch_cfg.get('wavelength'),
            colormap=ch_cfg.get('colormap'),
        )
        img.auto_contrast = False
        img._should_calc_clims = False
        if ch_cfg.get('contrast_limits'):
            img.contrast_limits = tuple(float(v) for v in ch_cfg['contrast_limits'])
        img.gamma = float(ch_cfg.get('gamma', 1.0))
        img.opacity = float(ch_cfg.get('opacity', 1.0))
        self._visibility[img] = bool(ch_cfg.get('visible', True))
        _DISPLAY_FLAGS[img] = {
            'invert': bool(ch_cfg.get('invert', False)),
            'saturation': bool(ch_cfg.get('saturation', False)),
            'log': bool(ch_cfg.get('log', False)),
            'scope': str(ch_cfg.get('scope', 'frame')),
        }
        orig_px = lutify_metadata(img.metadata, 'pixel_size_um')
        if ch_cfg.get('original_pixel_size_um') is not None:
            img.metadata['napari_lutify_original_pixel_size_um'] = tuple(ch_cfg['original_pixel_size_um'])
        elif orig_px is not None and lutify_metadata(img.metadata, 'original_pixel_size_um') is None:
            img.metadata['napari_lutify_original_pixel_size_um'] = tuple(orig_px)
        if ch_cfg.get('properties'):
            img.metadata['napari_lutify_properties'] = dict(ch_cfg['properties'])
        if ch_cfg.get('sensor_max') is not None:
            img.metadata['napari_lutify_sensor_max'] = float(ch_cfg['sensor_max'])
        if ch_cfg.get('calibration_source'):
            img.metadata['napari_lutify_calibration_source'] = str(ch_cfg['calibration_source'])
        if ch_cfg.get('axis_labels') and len(ch_cfg['axis_labels']) == img.ndim:
            img.axis_labels = tuple(str(a) for a in ch_cfg['axis_labels'])
        if ch_cfg.get('scale') and len(ch_cfg['scale']) == img.ndim:
            img.scale = tuple(float(v) for v in ch_cfg['scale'])
        if ch_cfg.get('translate') and len(ch_cfg['translate']) == img.ndim:
            img.translate = tuple(float(v) for v in ch_cfg['translate'])
        if ch_cfg.get('units') and len(ch_cfg['units']) == img.ndim:
            img.units = tuple(ch_cfg['units'])
        if ch_cfg.get('pixel_size_um') and len(ch_cfg['pixel_size_um']) == img.ndim:
            img.metadata['napari_lutify_pixel_size_um'] = tuple(
                float(v) if v is not None else None for v in ch_cfg['pixel_size_um']
            )
        else:
            sync_layer_calibration_metadata(img)
        invalidate_layer_planes(img)

    def _pack_project_dialog(self):
        if self._project_path is None:
            self.save_project_as_dialog()
            if self._project_path is None:
                return
        elif self._dirty:
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Question)
            box.setWindowTitle('Unsaved Project Changes')
            box.setText('This project has unsaved changes. Which version do you want to pack?')
            save_pack_btn = box.addButton('Save && Pack Current State', QMessageBox.ButtonRole.AcceptRole)
            pack_saved_btn = box.addButton('Pack Last Saved Version', QMessageBox.ButtonRole.ActionRole)
            cancel_btn = box.addButton(QMessageBox.StandardButton.Cancel)
            box.exec()
            clicked = box.clickedButton()
            if clicked == cancel_btn:
                return
            if clicked == save_pack_btn:
                self.save_project_quick()
                if self._dirty:
                    return
            elif clicked != pack_saved_btn:
                return
        out, _ = QFileDialog.getSaveFileName(self, 'Pack Project Archive', f'{self._project_path.stem}_bundle.zip', 'ZIP Archive (*.zip)')
        if not out:
            return
        ans = QMessageBox.question(
            self, 'Include Raw Data?',
            'Also copy the referenced raw microscopy files (.nd2 / .tif) into the zip bundle?\n'
            'Choose No to pack only the project, annotations, ROIs, and assets.',
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        try:
            pack_project(self._project_path, out, include_raw_data=(ans == QMessageBox.StandardButton.Yes))
            QMessageBox.information(self, 'Project Packed', f'Saved portable bundle to:\n{out}')
        except Exception as exc:
            QMessageBox.warning(self, 'Pack Failed', str(exc))

    def _open_recovery_dialog(self):
        snaps = [p for p in list_recovery_snapshots() if p != self._session_autosave_path]
        if not snaps:
            QMessageBox.information(self, 'Crash Recovery', 'No unrecovered auto-save snapshots were found.')
            return
        names = [p.name for p in snaps]
        chosen, ok = QInputDialog.getItem(self, 'Recover Session', 'Auto-saved snapshot:', names, 0, False)
        if ok:
            self.load_project(snaps[names.index(chosen)])

    # -----------------------------------------------------------------------
    # Workflow Editor & Batch Processing (Section X)
    # -----------------------------------------------------------------------

    def _open_workflow_editor(self, workflow: WorkflowDefinition | None = None):
        dlg = WorkflowEditorDialog(workflow, parent=self)
        dlg.run_current_requested.connect(self._run_workflow_on_current_scene)
        dlg.exec()

    def _run_workflow_on_current_scene(self, workflow: WorkflowDefinition):
        scene = self._scene
        if scene is None or not scene.images:
            QMessageBox.information(self, 'Run Workflow', 'Open an image first.')
            return
        t_val, z_val = self._current_t_z()
        planes = [(channel_presentation(l)[0], extract_2d_plane(l, t_index=t_val, z_index=z_val)) for l in scene.images]
        py_um, px_um = _layer_pixel_size_um(scene.images[0])
        try:
            res = run_workflow_on_planes(planes, workflow, pixel_size_um=(py_um, px_um),
                                         file_label=self._groups[self._current].name)
        except Exception as exc:
            QMessageBox.warning(self, 'Workflow Failed', str(exc))
            return
        ref = scene.images[0]
        if res['labels'] is not None:
            self.viewer.add_labels(res['labels'], name=f'{workflow.name} Labels',
                                   scale=ref.scale[-2:], units=ref.units[-2:])
        if res['measurements']:
            dlg = ROIMeasurementTableDialog(res['measurements'], parent=self)
            dlg.setWindowTitle(f'Workflow Results — {workflow.name}')
            dlg.exec()

    # -----------------------------------------------------------------------
    # Core Layer Registration & Scene Switching (preserving 100% v0.2.17 contracts)
    # -----------------------------------------------------------------------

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
        self._mark_dirty()
        self._refresh_timer.start(0)

    def _layer_removed(self, event):
        if self._sync or not self._running:
            return
        self._montage.discard(event.value)
        self._unregister(event.value)
        self._mark_dirty()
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
        self._clear_live_preview()
        previous = self._scene
        if capture:
            self._capture_view()
        group = self._groups.get(key)
        scene = group.scenes.get(series) if group else None
        changed = previous is not scene
        if changed:
            self._invalidate_trace_worker()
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
        self.compare_button.setEnabled(len(self._groups) >= 2)
        self._build_channel_bar(images)
        self.roi_manager.set_scene(self._scene_key)
        self._sync_roi_overlays()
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
        for label, act in self._appearance_actions.items():
            act.setChecked(label == mode)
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
        theme = get_theme(self.viewer.theme)
        is_dark = QColor(theme.background.as_hex()).lightness() < 128
        tok = design_tokens(is_dark=is_dark)
        ui_font = system_ui_font_family()
        panel_bg = tok['bg_main']
        btn_bg = tok['bg_secondary'] if is_dark else tok['bg_input']
        btn_hover = tok['bg_hover']
        btn_border = tok['divider']
        text_hex = tok['text_primary']
        icon_hex = '#D8DCE2' if is_dark else '#24272D'
        sep_hex = tok['divider']
        focus_hex = tok['accent']
        sel_bg = tok['bg_selected']

        self.open_button.setIcon(tool_icon('folder_open', icon_hex, 16))
        self.appearance_icon_button.setIcon(tool_icon('theme_auto', icon_hex, 18))
        self.setStyleSheet(f'''
            QWidget#napariLutifyPanel {{
                background: {panel_bg};
                font-family: "{ui_font}";
                font-size: 13px;
            }}
            QPushButton#lutifyOpenImages {{
                background: {btn_bg};
                color: {text_hex};
                border: 1px solid {btn_border};
                border-radius: 5px;
                padding: 0 6px;
                font-weight: 500;
            }}
            QPushButton#lutifyOpenImages:hover {{ background: {btn_hover}; }}
            QPushButton#lutifyOpenImages:focus {{ border: 1px solid {focus_hex}; }}
            QComboBox#lutifyAppearanceCombo {{
                background: {btn_bg};
                color: {text_hex};
                border: 1px solid {btn_border};
                border-radius: 5px;
                padding: 0 8px;
            }}
            QComboBox#lutifyAppearanceCombo:hover {{ background: {btn_hover}; }}
            QComboBox#lutifyAppearanceCombo:focus {{ border: 1px solid {focus_hex}; }}
            QToolButton#lutifyAppearanceIcon {{
                background: {btn_bg};
                border: 1px solid {btn_border};
                border-radius: 5px;
                padding: 0px;
            }}
            QToolButton#lutifyAppearanceIcon:hover {{ background: {btn_hover}; }}
            QToolButton#lutifyAppearanceIcon:focus {{ border: 1px solid {focus_hex}; }}
            QToolButton#lutifyAppearanceIcon::menu-indicator {{ image: none; width: 0px; height: 0px; }}
            QProgressBar#lutifyLoadProgress {{
                background: transparent;
                border: none;
                border-radius: 1px;
            }}
            QProgressBar#lutifyLoadProgress::chunk {{
                background: {focus_hex};
                border-radius: 1px;
            }}
            QTreeWidget::item:selected {{
                background: {sel_bg};
                color: {text_hex};
            }}
            QTreeWidget::item:hover:!selected {{
                background: {btn_hover};
            }}
        ''')
        if self._tools_bar is not None:
            self._tools_bar.setStyleSheet(f'''
                QToolBar#napariLutifyToolbar {{
                    background: {panel_bg};
                    border: none;
                    border-right: 1px solid {sep_hex};
                    padding: 0px;
                    margin: 0px;
                    spacing: 0px;
                }}
                QScrollArea#lutifyVerticalToolbarScroll,
                QScrollArea#lutifyVerticalToolbarScroll > QWidget,
                QScrollArea#lutifyVerticalToolbarScroll > QWidget > QWidget,
                QWidget#lutifyMeasurementTools {{
                    background: {panel_bg};
                    border: none;
                    padding: 0px;
                    margin: 0px;
                }}
            ''')
        if self._tools_scroll is not None:
            self._tools_scroll._sync_width()
        if self._overlay_studio is not None:
            self._overlay_studio.apply_theme(is_dark=is_dark)
        self._refresh_file_tree()
        if self._scene is not None:
            self._build_channel_bar(self._scene.images)
            self.channel_controls.set_layers(self._scene.images, retained=self._membership)

    def _build_file_tooltip(self, key, group: _FileGroup) -> str:
        """Build a rich HTML tooltip with full path, dimensions, and cached thumbnail."""
        cache_key = (key, group.active_scene, len(group.scene.images) if group.scene else 0)
        cached = self._file_tooltip_cache.get(cache_key)
        if cached is not None:
            return cached
        path_txt = html.escape(str(group.path or group.name))
        scene = group.scene
        if scene is None or not scene.images:
            self._file_tooltip_cache[cache_key] = path_txt
            return path_txt
        try:
            ref = scene.images[0]
            raw = ref.data[0] if ref.multiscale else ref.data
            shape_txt = ' × '.join(str(int(s)) for s in raw.shape)
            rgb = render_channels_rgb(scene.images, t_index=0, z_index=0)
            h, w = rgb.shape[:2]
            step = max(1, max(h, w) // 112)
            thumb = np.ascontiguousarray(rgb[::step, ::step])
            qimg = QImage(thumb.data, thumb.shape[1], thumb.shape[0], thumb.shape[1] * 3, QImage.Format.Format_RGB888).copy()
            if qimg.width() > 112 or qimg.height() > 112:
                qimg = qimg.scaled(112, 112, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            buf = QBuffer()
            buf.open(QIODevice.OpenModeFlag.WriteOnly)
            qimg.save(buf, 'PNG')
            b64 = b64encode(bytes(buf.data())).decode('ascii')
            tip = (
                f'<div style="padding:2px;">'
                f'<img src="data:image/png;base64,{b64}"/><br/>'
                f'<b>{html.escape(group.name)}</b><br/>'
                f'<span style="font-size:11px;color:#A5AEBB;">{shape_txt} · {len(scene.images)} ch</span><br/>'
                f'<span style="font-size:11px;color:#A5AEBB;">{path_txt}</span>'
                f'</div>'
            )
        except Exception:
            tip = path_txt
        self._file_tooltip_cache[cache_key] = tip
        return tip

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
                    item.setToolTip(0, self._build_file_tooltip(key, self._groups[key]))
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
                    child.setData(0, _ROLE_ACCENT_COLOR, _layer_accent_hex(layer))
                    child.setData(0, _ROLE_LOCKED, bool(getattr(layer, 'locked', False)))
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
                    item.setData(0, _ROLE_IS_CURRENT, key == self._current)
                    has_unsaved = bool(self._dirty and key == self._current)
                    item.setData(0, _ROLE_UNSAVED, has_unsaved)
            for layer, item in self._child_items.items():
                visible = self._visibility.get(layer, layer.visible)
                item.setCheckState(0, Qt.CheckState.Checked if visible else Qt.CheckState.Unchecked)
                item.setData(0, _ROLE_ACCENT_COLOR, _layer_accent_hex(layer))
                item.setData(0, _ROLE_LOCKED, bool(getattr(layer, 'locked', False)))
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
        self.file_list.viewport().update()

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
        custom_aliases = self.overlay_config.channel_labels.custom_names
        for layer, (name, color) in channel_presentations(images).items():
            display_name = custom_aliases.get(name, name)
            self._add_channel_button(display_name, layer, readable_channel_color(color, self.palette()))
        self._strip_layout.addStretch(1)

    def _add_channel_button(self, name, layer, color):
        button = QToolButton()
        button.setObjectName('lutifyChannelTab')
        button.setText(name)
        button.setCheckable(True)
        button.setChecked(layer is self._channel)
        button.setToolTip('Merged and tiled channels' if layer is None else (layer.metadata.get('channel_original_name') or layer.name))
        tok = design_tokens(is_dark=self._is_dark_ui())
        button.setStyleSheet(f'''
            QToolButton#lutifyChannelTab {{ color: {color}; font-weight: 600; padding: 4px 13px;
                background: transparent; border: 1px solid transparent; border-radius: 6px; }}
            QToolButton#lutifyChannelTab:hover {{ background: {tok['bg_hover']}; }}
            QToolButton#lutifyChannelTab:checked {{ background: {tok['bg_selected']}; border-color: {tok['accent_border']}; }}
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
        extra_actions = []
        if is_file:
            key = item.data(0, Qt.ItemDataRole.UserRole)
            group = self._groups.get(key)
            if group is None:
                return
            scene = group.scene
            image = scene.channel or next(iter(scene.images), None)
            self._capture_view()
            scene.active = image
            self._activate(key, group.active_scene, capture=False, selected_layers=[image] if image else [])
            can_delete = not any(layer.locked for s in group.scenes.values() for layer in s.layers)
            extra_actions.append(('Properties', lambda k=key: self._open_properties_for_group(k)))
            if len(self._groups) >= 2:
                extra_actions.append(('Link Views / Compare…', self._open_link_views))
        else:
            self._select_children(item)
            key = self._current
            group = self._groups[key]
            can_delete = any(not layer.locked for layer in self.viewer.layers.selection)
            child_layer = item.data(0, Qt.ItemDataRole.UserRole)
            hist = lutify_metadata(getattr(child_layer, 'metadata', {}), 'processing_history')
            if hist:
                extra_actions.append(('Processing History…', lambda l=child_layer, h=hist: self._open_layer_history(l, h)))

        series = group.active_scene
        scene = group.scene
        targets = tuple(self.viewer.layers.selection)
        self._menu_scene = scene
        self._child_menu_scene = None if is_file else scene
        try:
            delete_requested = self._exec_layer_menu(screen, can_delete, extra_actions=extra_actions)
        finally:
            self._menu_scene = None
            self._child_menu_scene = None
            if self._groups.get(key) is group and group.scenes.get(series) is scene:
                self._prune_scene(key, series)

        if not delete_requested or not self._running or self._scene is not scene:
            return
        if is_file:
            if previous != key and previous in self._groups:
                self._activate(previous, self._groups[previous].active_scene)
            self._remove_file(key, confirm=True)
        elif (targets and set(targets) == set(self.viewer.layers.selection)
              and all(layer in scene.annotations for layer in targets)):
            with self.viewer.layers.batched_update():
                for layer in targets:
                    if not layer.locked:
                        self.viewer.layers.remove(layer)

    def _open_layer_history(self, layer, history: list[dict]):
        dlg = ProcessingHistoryDialog(layer.name, history, parent=self)
        dlg.rerun_requested.connect(
            lambda entry: self._open_process_dialog(entry['op_key'], initial_params={**entry.get('params', {}), '_units': entry.get('units', 'px')})
        )
        dlg.exec()

    def _exec_layer_menu(self, screen, can_delete, *, extra_actions=()):
        """Use napari's current actions, optional Lutify actions, and Delete at the very bottom."""
        if self._layer_menu is None:
            self._layer_menu = build_qmodel_menu(MenuId.LAYERLIST_CONTEXT, parent=self.file_list)
        menu = self._layer_menu
        menu.update_from_context(get_context(self.viewer.layers))
        added = [menu.addSeparator()]
        pending_cb = []
        for title, cb in extra_actions:
            act = menu.addAction(title)
            act.triggered.connect(lambda _c=False, f=cb: pending_cb.append(f))
            added.append(act)
        delete = menu.addAction('Delete')
        delete.setEnabled(can_delete)
        added.append(delete)
        delete_requested = False

        def request_delete():
            nonlocal delete_requested
            delete_requested = True

        delete.triggered.connect(request_delete)
        try:
            menu.exec(screen)
        finally:
            for action in added:
                menu.removeAction(action)
                action.deleteLater()
        if pending_cb:
            pending_cb[-1]()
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
                target._should_calc_clims = False
                target.contrast_limits = tuple(source.contrast_limits)
                target.gamma = source.gamma
                target.colormap = _BASE_COLORMAPS.get(source, source.colormap)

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
                invalidate_layer_planes(event.source)
                self._invalidate_trace_worker()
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
        if self._overlay_studio is not None and self._overlay_studio.isVisible():
            self._update_overlay_studio_preview()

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
            self, 'Open Images', '', 'Images (*.nd2 *.tif *.tiff *.png *.jpg *.jpeg *.npy);;Lutify Projects (*.lutify);;All Files (*)'
        )
        project_paths = [p for p in paths if Path(p).suffix.lower() == '.lutify']
        image_paths = [p for p in paths if Path(p).suffix.lower() != '.lutify']
        if image_paths:
            self.open_paths(image_paths)
        for p in project_paths:
            self.load_project(p)

    def open_paths(self, paths):
        self._file_selection_timer.stop()
        path_list = list(paths)
        failures = []
        last_key = None
        if self._running and not self._refresh_timer.isActive():
            self._capture_view()
        if path_list and hasattr(self, '_load_progress'):
            self._load_progress.setRange(0, len(path_list))
            self._load_progress.setValue(0)
            self._load_progress.show()
            self._load_progress.repaint()
        try:
            for idx, raw_path in enumerate(path_list):
                path = str(raw_path)
                if Path(path).suffix.lower() == '.lutify':
                    self.load_project(path)
                    continue
                key = normcase(abspath(path))
                try:
                    if key not in self._groups:
                        if get_reader(path) is not None:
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
                if hasattr(self, '_load_progress'):
                    self._load_progress.setValue(idx + 1)
                    self._load_progress.repaint()
        finally:
            if hasattr(self, '_load_progress'):
                self._load_progress.hide()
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
            self._invalidate_trace_worker()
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
        if self._immersive_active:
            return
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
        self._remove_immersive_support()
        if self._overlay_studio_dock is not None:
            try:
                self._overlay_studio_dock.hide()
                self._main_window.removeDockWidget(self._overlay_studio_dock)
                self._overlay_studio_dock.deleteLater()
            except Exception:
                pass
            self._overlay_studio_dock = None
            self._overlay_studio_docked = False
        if self._overlay_studio is not None:
            try:
                self._overlay_studio.close()
                self._overlay_studio.deleteLater()
            except Exception:
                pass
            self._overlay_studio = None
        self._file_tooltip_cache.clear()
        self._running = False
        self._autosave_timer.stop()
        self._autosave_cancelled = True
        if self._autosave_worker is not None:
            try:
                self._autosave_worker.quit()
            except Exception:
                pass
            self._autosave_worker = None
        cleanup_temp_files(self._session_autosave_path.with_suffix('.lutify.assets'))
        if self._session_autosave_path.exists():
            try:
                self._session_autosave_path.unlink()
            except OSError:
                pass
        self._clear_live_preview()
        if self._magnifier is not None:
            self._magnifier.close()
            self._magnifier = None
        self._remove_menus()
        self._remove_status_bar()
        self._cancel_t_range()
        self._invalidate_trace_worker()
        self._result_request = None
        self.results.set_records([])
        self.results.set_busy(False)
        self._file_selection_timer.stop()
        self._refresh_timer.stop()
        self._view_timer.stop()
        self._hist_timer.stop()
        self._playback_settle_timer.stop()
        self._appearance_timer.stop()
        for emitter, callback in self._subscriptions():
            emitter.disconnect(callback)
        active = self.viewer.layers.selection.active
        self.channel_controls.set_layers(())
        if self._measurements is not None:
            self._qt_viewer._lutify_measurements = SuspendedMeasurements(self.viewer.layers, self._measurements)
            self._measurements.close()
            self._measurements = None
        if self._tools_bar is not None:
            try:
                self._tools_bar.hide()
                if self._main_window is not None:
                    self._main_window.removeToolBar(self._tools_bar)
                self._tools_bar.setParent(None)
                self._tools_bar.deleteLater()
            except RuntimeError:
                pass
            self._tools_bar = None
        self._tools_scroll = None
        self.measurement_tools = None
        self._montage.close()
        if getattr(self, '_orig_canvas_bgcolor', None) is not None:
            try:
                self._qt_viewer.canvas._scene_canvas.bgcolor = self._orig_canvas_bgcolor
            except Exception:
                pass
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
        self.time_trace_panel.hide()
        self.viewer.fit_to_view()
