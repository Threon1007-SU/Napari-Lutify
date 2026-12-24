from __future__ import annotations

from dataclasses import dataclass, replace
from math import acos, atan2, degrees, floor, log10, pi
from weakref import WeakKeyDictionary

import numpy as np
import pint
from napari._vispy.visuals.text import Text
from napari.layers import Shapes
from napari.layers.shapes._shapes_utils import rdp
from napari.settings import get_settings
from napari.utils.notifications import show_warning
from napari.utils.theme import get_theme
from qtpy.QtCore import QEvent, QObject, QPoint, QPointF, QSize, Qt, QTimer, Signal
from qtpy.QtGui import QColor, QPainterPath, QPolygonF
from qtpy.QtWidgets import (
    QAbstractButton, QApplication, QColorDialog, QComboBox, QDialog, QDialogButtonBox,
    QDoubleSpinBox, QFormLayout, QInputDialog, QMenu, QScrollArea, QSizePolicy,
    QSpinBox, QToolButton, QToolTip, QVBoxLayout, QWidget,
)
from skimage.measure import find_contours
from skimage.segmentation import flood
from vispy.scene import Node
from vispy.scene.visuals import Line

from ._display_tools import _axis_index, _layer_pixel_size_um, extract_2d_plane
from ._fluorescence import ProfileDialog, _region, area_samples, channel_means, line_profile, mean_label
from ._icons import corner_badge_icon, stateful_tool_icon, tool_icon
from ._lut_controls import channel_presentation
from ._overlay_hud import (
    CanvasOverlayHUD, ChannelLabelHandle, HoverInfoData, MeasurementHUDItem, ScaleBarHandle,
)
from ._overlay_style import (
    BUILTIN_PRESETS,
    COLOR_MODES,
    POSITIONS_9,
    SCALE_BAR_STYLES,
    OverlayConfig,
    choose_scale_bar_length,
    format_timestamp_text,
    load_default_overlay_config,
    resolve_scale_bar_colors,
    resolve_scale_bar_metrics,
    save_default_overlay_config,
    tile_shows_scale_bar,
)
from ._reader import PLUGIN_NAME, get_frame_timestamps, lutify_metadata


_SELECT_MODES = {
    'select_single': 'Single Select',
    'select_multi': 'Multi-Select',
    'select_box': 'Box Select',
}

_TOOL_GROUPS = {
    'line': ('Line', 'line', {
        'ruler': 'Ruler',
        'line_mean': 'Line Mean Intensity',
        'profile': 'Intensity Profile',
        'polyline': 'Polyline Length',
        'kymograph': 'Kymograph',
    }),
    'lasso': ('Lasso', 'polygon_lasso', {
        'area': 'Area',
        'area_mean': 'Area Mean Intensity',
        'area_perimeter': 'Perimeter & Mean',
        'area_intden': 'Integrated Density',
    }),
    'rectangle': ('Rectangle', 'rectangle', {
        'rect': 'Rectangle',
        'square': 'Square',
        'rect_fixed': 'Fixed-Size Rectangle…',
    }),
    'ellipse': ('Ellipse', 'ellipse', {
        'ellipse': 'Ellipse',
        'circle': 'Circle',
        'circle_fixed': 'Fixed-Radius Circle…',
    }),
    'brush': ('Brush', 'brush', {
        'brush_paint': 'Brush (Paint Labels)',
        'brush_erase': 'Eraser',
        'brush_fill': 'Flood Fill',
    }),
    'wand': ('Magic Wand', 'magic_wand', {
        'wand_intensity': 'Magic Wand (Similar Intensity)',
        'wand_connected': 'Magic Wand (Connected Region)',
        'wand_settings': 'Magic Wand Tolerance…',
    }),
    'crop': ('Crop', 'crop', {
        'crop_single': 'Crop Region',
        'crop_batch': 'Batch Crop Open Files',
    }),
    'angle': ('Angle', 'angle', {
        'angle': 'Angle Measurement',
    }),
    'counter': ('Counter', 'counter', {
        'count_manual': 'Manual Counter',
        'count_category': 'Category Counter…',
    }),
    'text': ('Text', 'text', {
        'text_label': 'Text Annotation',
        'text_arrow': 'Arrow Annotation',
        'text_number': 'Numbered Callout',
    }),
    'eyedropper': ('Eyedropper', 'eyedropper', {
        'eye_pixel': 'Pixel Intensity',
        'eye_local_mean': 'Local Mean Intensity (5×5)',
    }),
}
_SPLIT_GROUPS = ('line', 'lasso')
_TOOLBAR_ORDER = (
    'select', 'line', 'lasso', 'rectangle', 'ellipse', 'wand',
    'crop', 'angle', 'counter', 'text', 'brush', 'eyedropper',
)
_LONG_PRESS_MS = 350
_CORNER_HIT_SIZE = 14
_TOOL_BUTTON_SIZE = 32
_TOOL_ICON_SIZE = 18
_TOOLBAR_SPACING = 4
_TOOLBAR_MARGIN = 4


class _CornerBadgeButton(QToolButton):
    """Independent 14x14 bottom-right corner trigger carrying a native 5x5 triangle QPixmap."""

    def __init__(self, parent_tool: '_SubtoolButton', label: str):
        super().__init__(parent_tool)
        self._parent_tool = parent_tool
        self.setObjectName('lutifySubtoolCorner')
        self.setAccessibleName(f'{label} options')
        self.setToolTip(f'Show {label} tools')
        self.setFixedSize(_CORNER_HIT_SIZE, _CORNER_HIT_SIZE)
        self.setIconSize(QSize(_CORNER_HIT_SIZE, _CORNER_HIT_SIZE))
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setStyleSheet(
            'QToolButton#lutifySubtoolCorner { background: transparent; border: none; padding: 0; margin: 0; }'
        )

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            self._parent_tool._open_subtool_menu(toggle_if_open=True)
            event.accept()
            return
        event.accept()

    def mouseReleaseEvent(self, event):
        event.accept()


class _SubtoolButton(QToolButton):
    """Uniform 32x32 square toolbar button with 350ms long-press, corner badge, and Down-key menu.

    Uses only native Qt painting and QPixmap icons (no Python paintEvent override).
    """

    def __init__(self, label: str, *, has_subtools: bool = True, parent=None):
        super().__init__(parent)
        self._has_subtools = bool(has_subtools)
        self._menu_opened_on_press = False
        self._corner_normal_icon = None
        self._corner_checked_icon = None

        self.setAccessibleName(label)
        self.setCheckable(True)
        self.setFixedSize(_TOOL_BUTTON_SIZE, _TOOL_BUTTON_SIZE)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setIconSize(QSize(_TOOL_ICON_SIZE, _TOOL_ICON_SIZE))
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)

        self._press_timer = QTimer(self)
        self._press_timer.setSingleShot(True)
        self._press_timer.timeout.connect(self._on_long_press)

        self.corner_button: _CornerBadgeButton | None = (
            _CornerBadgeButton(self, label) if self._has_subtools else None
        )
        self._position_corner_button()
        self.toggled.connect(self._sync_corner_icon)

    def _position_corner_button(self):
        if self.corner_button is not None:
            self.corner_button.move(
                max(0, self.width() - _CORNER_HIT_SIZE),
                max(0, self.height() - _CORNER_HIT_SIZE),
            )
            self.corner_button.raise_()

    def _ensure_visible_in_scroll_area(self):
        parent = self.parentWidget()
        while parent is not None:
            if isinstance(parent, QScrollArea):
                parent.ensureWidgetVisible(self, 0, _TOOLBAR_MARGIN)
                break
            parent = parent.parentWidget()

    def set_corner_icons(self, normal_icon, checked_icon):
        self._corner_normal_icon = normal_icon
        self._corner_checked_icon = checked_icon
        self._sync_corner_icon()

    def _sync_corner_icon(self, _checked=None):
        if self.corner_button is None:
            return
        icon = self._corner_checked_icon if self.isChecked() else self._corner_normal_icon
        if icon is not None:
            self.corner_button.setIcon(icon)

    def _subtool_menu_position(self, menu: QMenu) -> QPoint:
        """Position submenu to the right (top-aligned), clamping vertically and flipping left if needed."""
        menu.ensurePolished()
        size = menu.sizeHint()
        menu_w = max(0, size.width())
        menu_h = max(0, size.height())
        top_left = self.mapToGlobal(QPoint(0, 0))
        top_right = self.mapToGlobal(QPoint(self.width(), 0))
        center = self.mapToGlobal(self.rect().center())
        screen = QApplication.screenAt(center)
        if screen is None:
            win = self.window()
            screen = win.screen() if win is not None and hasattr(win, 'screen') else QApplication.primaryScreen()
        gap = 2
        x = top_right.x() + gap
        y = top_left.y()
        if screen is not None:
            avail = screen.availableGeometry()
            avail_right = avail.left() + avail.width()
            avail_bottom = avail.top() + avail.height()
            if x + menu_w > avail_right:
                left_x = top_left.x() - menu_w - gap
                x = max(avail.left(), min(left_x, avail_right - menu_w))
            else:
                x = max(avail.left(), x)
            if y + menu_h > avail_bottom:
                y = avail_bottom - menu_h
            y = max(avail.top(), y)
        return QPoint(int(x), int(y))

    def _open_subtool_menu(self, *, toggle_if_open: bool = False):
        menu = self.menu()
        if menu is None or not self.isEnabled():
            return
        if toggle_if_open and menu.isVisible():
            menu.close()
            return
        self._ensure_visible_in_scroll_area()
        menu.popup(self._subtool_menu_position(menu))

    def _on_long_press(self):
        if self.isEnabled() and self.isDown() and self._has_subtools and self.menu() is not None:
            self._menu_opened_on_press = True
            self.setDown(False)
            self._open_subtool_menu()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._position_corner_button()

    def focusInEvent(self, event):
        super().focusInEvent(event)
        self._ensure_visible_in_scroll_area()

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.Type.EnabledChange and self.corner_button is not None:
            self.corner_button.setEnabled(self.isEnabled())

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._menu_opened_on_press = False
            if self._has_subtools and self.menu() is not None and self.isEnabled():
                self._press_timer.start(_LONG_PRESS_MS)
            QAbstractButton.mousePressEvent(self, event)
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        pos = event.position().toPoint() if hasattr(event, 'position') else event.pos()
        if self._press_timer.isActive() and not self.rect().contains(pos):
            self._press_timer.stop()
        QAbstractButton.mouseMoveEvent(self, event)

    def mouseReleaseEvent(self, event):
        self._press_timer.stop()
        if event.button() == Qt.MouseButton.LeftButton and self._menu_opened_on_press:
            self._menu_opened_on_press = False
            self.setDown(False)
            event.accept()
            return
        QAbstractButton.mouseReleaseEvent(self, event)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Down and self._has_subtools and self.menu() is not None:
            self._open_subtool_menu()
            event.accept()
            return
        super().keyPressEvent(event)
_LASSO_TOOLS = set(_TOOL_GROUPS['lasso'][2])
_LINE_TWO_POINT_TOOLS = {'ruler', 'line_mean', 'profile', 'kymograph', 'text_arrow'}
_POLYLINE_TOOLS = {'polyline'}
_DRAG_BOX_TOOLS = {'rect', 'square', 'ellipse', 'circle', 'crop_single', 'crop_batch'}
_SINGLE_CLICK_TOOLS = {
    'rect_fixed', 'circle_fixed', 'wand_intensity', 'wand_connected',
    'count_manual', 'count_category', 'text_label', 'text_number',
    'eye_pixel', 'eye_local_mean',
}
_BRUSH_TOOLS = {'brush_paint', 'brush_erase', 'brush_fill'}
_CLOSED_POLYGON_MODES = _LASSO_TOOLS | {'rect', 'square', 'rect_fixed', 'ellipse', 'circle', 'circle_fixed',
                                        'wand_intensity', 'wand_connected'}
_INTENSITY_TOOLS = {'line_mean', 'profile', 'area_mean', 'area_perimeter', 'area_intden', 'eye_pixel', 'eye_local_mean'}
_SELECTION_COLOR = '#55baff'
_COUNTER_COLORS = ('#facc15', '#22c55e', '#38bdf8', '#f97316', '#e879f9', '#fb7185')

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


def magic_wand_segment(
    plane: np.ndarray,
    seed_yx: tuple[int, int],
    *,
    tolerance: float = 50.0,
    mode: str = 'intensity',
    connectivity: int = 1,
    simplify_epsilon: float = 1.0,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Segment a connected region from a seed pixel using intensity tolerance or connected component.

    Returns (boolean_mask, outer_contour_yx_or_None).
    """
    arr = np.asarray(plane, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr[..., :3].mean(axis=-1)
    h, w = arr.shape[:2]
    sy = int(np.clip(round(seed_yx[0]), 0, h - 1))
    sx = int(np.clip(round(seed_yx[1]), 0, w - 1))
    if mode == 'connected':
        # Connected foreground above half of seed value or exact matching label
        seed_val = float(arr[sy, sx])
        if np.issubdtype(plane.dtype, np.integer) and arr.max() <= 1024 and len(np.unique(arr)) <= 64:
            mask = flood(arr, (sy, sx), tolerance=0.0, connectivity=connectivity)
        else:
            thresh = max(float(np.median(arr)), seed_val - abs(float(tolerance)))
            binary = (arr >= thresh).astype(np.uint8)
            if binary[sy, sx] == 0:
                binary = (arr < thresh).astype(np.uint8)
            mask = flood(binary, (sy, sx), tolerance=0, connectivity=connectivity)
    else:
        mask = flood(arr, (sy, sx), tolerance=max(0.0, float(tolerance)), connectivity=connectivity)

    if not mask.any():
        return mask, None
    padded = np.pad(mask.astype(np.uint8), 1, mode='constant', constant_values=0)
    contours = find_contours(padded, 0.5)
    if not contours:
        return mask, None
    best = max(contours, key=len) - 1.0
    if simplify_epsilon > 0 and len(best) > 8:
        simplified = rdp(best, epsilon=simplify_epsilon)
        if len(simplified) >= 3:
            best = simplified
    return mask, best


def _rect_polygon(p0: np.ndarray, p1: np.ndarray, *, square: bool = False) -> np.ndarray:
    dy = p1[0] - p0[0]
    dx = p1[1] - p0[1]
    if square:
        side = max(abs(dy), abs(dx))
        dy = side if dy >= 0 else -side
        dx = side if dx >= 0 else -side
    y0, x0 = p0[0], p0[1]
    y1, x1 = y0 + dy, x0 + dx
    return np.array([[y0, x0], [y0, x1], [y1, x1], [y1, x0]], dtype=float)


def _ellipse_polygon(p0: np.ndarray, p1: np.ndarray, *, circle: bool = False, n_pts: int = 48) -> np.ndarray:
    dy = p1[0] - p0[0]
    dx = p1[1] - p0[1]
    if circle:
        side = max(abs(dy), abs(dx))
        dy = side if dy >= 0 else -side
        dx = side if dx >= 0 else -side
    cy = p0[0] + dy / 2.0
    cx = p0[1] + dx / 2.0
    ry = abs(dy) / 2.0
    rx = abs(dx) / 2.0
    theta = np.linspace(0.0, 2.0 * pi, n_pts, endpoint=False)
    return np.column_stack([cy + ry * np.sin(theta), cx + rx * np.cos(theta)])


def _angle_degrees(p0: np.ndarray, vertex: np.ndarray, p2: np.ndarray) -> float:
    v1 = np.asarray(p0, dtype=float) - np.asarray(vertex, dtype=float)
    v2 = np.asarray(p2, dtype=float) - np.asarray(vertex, dtype=float)
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 == 0 or n2 == 0:
        return 0.0
    cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return degrees(acos(cos_a))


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
    color: str | None = None
    mask: np.ndarray | None = None

    @property
    def stale(self):
        return any(_revision(layer) != version for layer, version in self.revisions)

    @property
    def time_series(self):
        return tuple((frame, self.channel_names[slot], value) for frame, slot, value in self.samples)

    def size(self, physical_units):
        area = self.mode in _CLOSED_POLYGON_MODES
        if self.mode == 'angle':
            return (_angle_degrees(self.points[0], self.points[1], self.points[2]) if len(self.points) >= 3 else 0.0), '°'
        if self.mode == 'polyline':
            if physical_units and self.physical_size is not None:
                return self.physical_size, 'µm'
            diffs = np.diff(self.points, axis=0)
            return float(np.linalg.norm(diffs, axis=1).sum()) if len(diffs) else 0.0, 'px'
        if physical_units and self.physical_size is not None:
            return self.physical_size, 'µm²' if area else 'µm'
        if area:
            return self.pixel_area, 'px²'
        return float(np.linalg.norm(self.points[1] - self.points[0])) if len(self.points) >= 2 else 0.0, 'px'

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
    draw_box: bool = False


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

    def set_data(self, segments, label, label_pos, angle=0, *, selected=False, custom_color=None,
                 line_width=2.0, hud_renders_text=True):
        color = _SELECTION_COLOR if selected else (custom_color or 'white')
        base_w = max(1.0, float(line_width))
        w = (base_w + 1.0) if selected else base_w
        self.outline.set_data(pos=segments, width=w + 2.0)
        self.line.set_data(pos=segments, color=color, width=w)
        self.text.text = self.shadow.text = label
        self.text.color = color
        self.text.rotation = self.shadow.rotation = angle
        self.text.pos = label_pos
        self.shadow.pos = label_pos + (1, 1)
        self.text.visible = not hud_renders_text
        self.shadow.visible = not hud_renders_text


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
    """Scale bars, Illustrator-style professional tools, and ROI overlays for the 2D viewer."""

    tile_requested = Signal(object, object)
    results_changed = Signal()
    cursor_hovered = Signal(object, object, object)    # (tile_key, data_yx, world_yx)
    roi_created = Signal(dict)                         # geometry payload for ROI Manager
    kymograph_requested = Signal(object, object)       # (measured_tile, points_yx)
    crop_requested = Signal(object, bool)              # ((y0, y1, x0, x1), is_batch)
    brush_tool_requested = Signal(str)                 # 'paint' | 'erase' | 'fill'
    eyedropper_sampled = Signal(object, object, str)   # (measured_tile, point_yx, mode)
    overlay_studio_requested = Signal(str)             # section key ('scale_bar', 'channel_labels', ...)
    overlay_config_changed = Signal(object)            # OverlayConfig
    immersive_mode_requested = Signal()

    def __init__(self, canvas, viewer, settings, toolbar, settings_host=None, overlay_config: OverlayConfig | None = None):
        super().__init__(toolbar)
        self.canvas = canvas
        self.viewer = viewer
        self.settings = settings
        self.overlay_config: OverlayConfig = (overlay_config or load_default_overlay_config()).clone()
        self.overlay_config.scale_bar.visible = bool(settings.show_scale_bars)
        self._auto_contrast_cache: dict[object, str] = {}
        self._bar_drag = None
        self._cursor_screen_pos: np.ndarray | None = None
        self._last_hover_payload = None
        self._hover_dwell_timer = QTimer(self)
        self._hover_dwell_timer.setSingleShot(True)
        self._hover_dwell_timer.timeout.connect(self._show_hover_hud_from_last)
        self._closed = False
        self.hud = CanvasOverlayHUD(canvas.native)
        self.hud.destroyed.connect(self._on_hud_destroyed)
        self.hud.show()
        self.hud.raise_()
        self.scene = None
        self._displayed = ()
        self.tiles = {}
        self.traces = WeakKeyDictionary()
        self._history = WeakKeyDictionary()
        self._roi_overlays: list[tuple[list[np.ndarray], str, str, bool]] = []
        self.pending = None
        self.preview = None
        self._lasso_vertex_screen = None
        self._lasso_dragging = False
        self._step = tuple(viewer.dims.current_step)
        self._projection_layers = set()
        self.selection_enabled = False
        self.select_mode = 'select_single'
        self.selected_trace = None
        self._selected_traces: set = set()
        self._select_box_screen: tuple[np.ndarray, np.ndarray] | None = None
        self._endpoint_edit = None
        self._gesture = None
        self._pan_key = False
        self._owns_delete_key = False
        self.cursor = None
        self._menu_alive = True
        self.bars = []
        self.dimensions = []
        self.roi_marks = []
        self.handles = []
        self.root = Node(parent=canvas._scene_canvas.scene)
        self.root.order = 20000
        self.font_info = canvas.font_info()
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self._draw)

        # Tool parameters
        self.wand_tolerance = 50.0
        self.wand_connectivity = 1
        self.fixed_rect_size = (20.0, 20.0, 'px')
        self.fixed_circle_radius = (15.0, 'px')
        self.counter_category = 'Default'
        self._counter_counts: dict[str, int] = {}
        self._callout_counter = 0

        self.tool_buttons = {}
        self.tool_actions = {}
        self.selected_tools = {}
        self.active_tool = None
        self.profile_window = None
        self._profile_trace = None
        self._split_buttons = []
        self._toolbar_widgets = []
        self._toolbar = toolbar
        self._settings_host = settings_host
        self._toolbar_columns = 1

        # Configure the vertical single-column layout once on the toolbar container,
        # keeping select_button strictly at layout().itemAt(0).
        existing_layout = toolbar.layout()
        if existing_layout is None:
            self._toolbar_layout = QVBoxLayout(toolbar)
        else:
            self._toolbar_layout = existing_layout
        self._toolbar_layout.setContentsMargins(
            _TOOLBAR_MARGIN, _TOOLBAR_MARGIN, _TOOLBAR_MARGIN, _TOOLBAR_MARGIN
        )
        self._toolbar_layout.setSpacing(_TOOLBAR_SPACING)
        self._toolbar_layout.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)

        # Item 0: Select button (with 350ms long-press, corner badge, and Down-key menu)
        self.select_button = _SubtoolButton('Select', has_subtools=True, parent=toolbar)
        self.select_button.setObjectName('lutifySelectTool')
        self.select_button.setToolTip(
            'Select measurement lines or outlines (hold, click corner, or press ↓ for Single/Multi/Box). Delete removes selection.'
        )
        select_menu = QMenu(self.select_button)
        self.select_actions = {}
        for smode, stitle in _SELECT_MODES.items():
            act = self.select_actions[smode] = select_menu.addAction(stitle)
            act.setCheckable(True)
            act.setChecked(smode == self.select_mode)
            act.triggered.connect(lambda _c=False, m=smode: self._choose_select_mode(m))
        self.select_button.setMenu(select_menu)
        self.select_button.toggled.connect(self._toggle_selection)
        self._toolbar_widgets.append(self.select_button)

        for group, (label, _icon, tools) in _TOOL_GROUPS.items():
            has_subtools = len(tools) > 1
            button = self.tool_buttons[group] = _SubtoolButton(label, has_subtools=has_subtools, parent=toolbar)
            button.setObjectName(f'lutify{label.replace(" ", "")}Tool')
            self.selected_tools[group] = next(iter(tools))
            button.clicked.connect(lambda checked, name=group:
                                   self._activate(self.selected_tools[name] if checked else None))
            if has_subtools:
                menu = QMenu(button)
                button.setMenu(menu)
                for mode, title in tools.items():
                    action = self.tool_actions[mode] = menu.addAction(title)
                    action.setCheckable(mode not in ('wand_settings', 'count_category', 'rect_fixed', 'circle_fixed'))
                    action.triggered.connect(lambda _checked=False, name=group, tool=mode: self._choose_tool(name, tool))
                self._split_buttons.append((button, button.corner_button))
            else:
                # Single-item tool (Angle): hide corner badge, still register action for programmatic triggers
                mode, title = next(iter(tools.items()))
                menu = QMenu(button)
                action = self.tool_actions[mode] = menu.addAction(title)
                action.setCheckable(True)
                action.triggered.connect(lambda _checked=False, name=group, tool=mode: self._choose_tool(name, tool))
            self._toolbar_widgets.append(button)

        # Also track Select's corner button at the end of _split_buttons so _split_buttons[0] stays Line
        self._split_buttons.append((self.select_button, self.select_button.corner_button))
        self._ordered_tool_buttons = [
            self.select_button if key == 'select' else self.tool_buttons[key]
            for key in _TOOLBAR_ORDER
        ]
        self.set_toolbar_columns(1)

        # Measurement Settings gear button (32x32 native SVG icon, moved to top bar)
        gear_parent = settings_host if settings_host is not None else toolbar
        self.options = QToolButton(gear_parent)
        self.options.setObjectName('lutifyMeasurementSettings')
        self.options.setFixedSize(_TOOL_BUTTON_SIZE, _TOOL_BUTTON_SIZE)
        self.options.setIconSize(QSize(_TOOL_ICON_SIZE, _TOOL_ICON_SIZE))
        self.options.setToolTip('View & Measurement Settings')
        self.options.setAccessibleName('Measurement Settings')
        self.options.setCursor(Qt.CursorShape.PointingHandCursor)
        self.options.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        if settings_host is not None and settings_host.layout() is not None:
            settings_host.layout().addWidget(self.options)
        self._toolbar_widgets.append(self.options)

        self.menu = QMenu(self.options)
        self.menu.destroyed.connect(self._stop_updates)
        self.options.setMenu(self.menu)
        self.options.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)

        # Expanded View & Measurement Settings (§2 Entry 3)
        self.studio_action = self.menu.addAction('Overlay Studio…', lambda: self.overlay_studio_requested.emit('scale_bar'))
        self.menu.addSeparator()
        self.menu.addAction('Scale Bar…', lambda: self.overlay_studio_requested.emit('scale_bar'))
        self.menu.addAction('Measurement Style…', lambda: self.overlay_studio_requested.emit('measurement_labels'))
        self.menu.addAction('ROI Appearance…', lambda: self.overlay_studio_requested.emit('roi_appearance'))
        self.menu.addAction('Channel Labels…', lambda: self.overlay_studio_requested.emit('channel_labels'))
        self.menu.addAction('Panel Borders…', lambda: self.overlay_studio_requested.emit('panel_borders'))
        self.menu.addAction('Grid && Guides…', lambda: self.overlay_studio_requested.emit('grid'))
        self.menu.addAction('Immersive View (Ctrl+Shift+F)', self.immersive_mode_requested.emit)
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
        self.menu.addSeparator()
        self.undo_action = self.menu.addAction('Undo Measurement Change', self.undo)
        self.clear_action = self.menu.addAction('Clear Measurements', self.clear)

        self._events = (
            canvas._scene_canvas.events.resize,
            viewer.scene.camera.events.zoom,
            viewer.scene.camera.events.center,
            viewer.scene.camera.events.orientation,
        )
        for event in self._events:
            event.connect(self.schedule)
        settings.events.show_scale_bars.connect(self._on_show_scale_bars_setting, until=self.destroyed)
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

    def set_toolbar_columns(self, cols: int = 1):
        """Lay out the 12 tool buttons in a single top-aligned vertical column."""
        layout = self._toolbar_layout
        current = [
            layout.itemAt(i).widget()
            for i in range(layout.count())
            if layout.itemAt(i) is not None
        ]
        if current != self._ordered_tool_buttons:
            while layout.count():
                layout.takeAt(0)
            for btn in self._ordered_tool_buttons:
                layout.addWidget(btn)
        self._toolbar_columns = 1

    def reflow_toolbar(self, panel_width: int = 0):
        """Keep the vertical toolbar strictly single-column regardless of panel width."""
        self._toolbar_columns = 1

    def set_roi_overlays(self, overlays: list[tuple[list[np.ndarray], str, str, bool]]):
        """Update ROI Manager contours rendered on the canvas.

        overlays: list of (contours_yx_list, label, hex_color, is_selected).
        """
        self._roi_overlays = list(overlays)
        self.schedule()

    def _sync_tool_icons(self, event=None):
        theme = get_theme(self.viewer.theme)
        is_dark = QColor(theme.background.as_hex()).lightness() < 128
        if is_dark:
            panel_bg = '#202124'
            icon_hex = '#D8DCE2'
            disabled_hex = '#72767E'
            hover_bg = '#393D44'
            checked_bg = '#293E50'
            checked_icon = '#93D4FF'
            checked_border = '#4E82AE'
            focus_border = '#93D4FF'
            corner_hex = '#8E95A0'
            corner_dis_hex = '#585C64'
        else:
            panel_bg = '#FBFBFC'
            icon_hex = '#24272D'
            disabled_hex = '#9BA0A8'
            hover_bg = '#E8EBEF'
            checked_bg = '#E1F0FF'
            checked_icon = '#005C9F'
            checked_border = '#7CB8EE'
            focus_border = '#005C9F'
            corner_hex = '#707782'
            corner_dis_hex = '#B2B7BF'

        corner_norm = corner_badge_icon(corner_hex, _CORNER_HIT_SIZE, disabled_color=corner_dis_hex, panel_bg=panel_bg)
        corner_chk = corner_badge_icon(checked_icon, _CORNER_HIT_SIZE, disabled_color=corner_dis_hex, panel_bg=panel_bg)

        self.select_button.setIcon(
            stateful_tool_icon('select', icon_hex, checked_icon, _TOOL_ICON_SIZE, disabled_color=disabled_hex, panel_bg=panel_bg)
        )
        self.select_button.set_corner_icons(corner_norm, corner_chk)
        for name, (_, icon, _) in _TOOL_GROUPS.items():
            btn = self.tool_buttons[name]
            btn.setIcon(
                stateful_tool_icon(icon, icon_hex, checked_icon, _TOOL_ICON_SIZE, disabled_color=disabled_hex, panel_bg=panel_bg)
            )
            btn.set_corner_icons(corner_norm, corner_chk)
        self.options.setIcon(tool_icon('settings_gear', icon_hex, _TOOL_ICON_SIZE))

        btn_style = f'''
            QToolButton {{
                background: transparent;
                border: 1px solid transparent;
                border-radius: 5px;
                padding: 0px;
                margin: 0px;
            }}
            QToolButton:enabled:hover {{
                background: {hover_bg};
                border: 1px solid transparent;
            }}
            QToolButton:checked, QToolButton:enabled:pressed {{
                background: {checked_bg};
                border: 1px solid {checked_border};
            }}
            QToolButton:checked:hover {{
                background: {checked_bg};
                border: 1px solid {checked_border};
            }}
            QToolButton:enabled:focus {{
                border: 1px solid {focus_border};
            }}
            QToolButton::menu-indicator {{ image: none; width: 0px; height: 0px; }}
        '''
        for button in (*self._ordered_tool_buttons, self.options):
            button.setStyleSheet(btn_style)

    def _choose_select_mode(self, mode):
        self.select_mode = mode
        for m, act in self.select_actions.items():
            act.setChecked(m == mode)
        self.select_button.setChecked(True)

    def _choose_tool(self, group, mode):
        if mode == 'wand_settings':
            self._configure_wand()
            return
        if mode == 'rect_fixed':
            if not self._configure_fixed_rect():
                return
        elif mode == 'circle_fixed':
            if not self._configure_fixed_circle():
                return
        elif mode == 'count_category':
            cat, ok = QInputDialog.getText(self.canvas.native.window(), 'Counter Category', 'Category name:', text=self.counter_category)
            if not ok or not cat.strip():
                return
            self.counter_category = cat.strip()
        self.selected_tools[group] = mode
        self._activate(mode)

    def _configure_wand(self):
        dlg = QDialog(self.canvas.native.window())
        dlg.setWindowTitle('Magic Wand Settings')
        form = QFormLayout(dlg)
        tol = QDoubleSpinBox(dlg)
        tol.setRange(0.0, 100000.0)
        tol.setDecimals(2)
        tol.setValue(self.wand_tolerance)
        conn = QComboBox(dlg)
        conn.addItem('4-connected (orthogonal)', 1)
        conn.addItem('8-connected (diagonal)', 2)
        conn.setCurrentIndex(0 if self.wand_connectivity == 1 else 1)
        form.addRow('Intensity Tolerance', tol)
        form.addRow('Connectivity', conn)
        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        form.addRow(btns)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.wand_tolerance = tol.value()
            self.wand_connectivity = int(conn.currentData())

    def _configure_fixed_rect(self) -> bool:
        dlg = QDialog(self.canvas.native.window())
        dlg.setWindowTitle('Fixed-Size Rectangle')
        form = QFormLayout(dlg)
        w = QDoubleSpinBox(dlg)
        h = QDoubleSpinBox(dlg)
        for s, v in ((w, self.fixed_rect_size[0]), (h, self.fixed_rect_size[1])):
            s.setRange(0.1, 10000.0)
            s.setDecimals(2)
            s.setValue(v)
        unit = QComboBox(dlg)
        unit.addItems(('px', 'µm'))
        unit.setCurrentText(self.fixed_rect_size[2])
        form.addRow('Width', w)
        form.addRow('Height', h)
        form.addRow('Units', unit)
        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        form.addRow(btns)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.fixed_rect_size = (w.value(), h.value(), unit.currentText())
            return True
        return False

    def _configure_fixed_circle(self) -> bool:
        dlg = QDialog(self.canvas.native.window())
        dlg.setWindowTitle('Fixed-Radius Circle')
        form = QFormLayout(dlg)
        r = QDoubleSpinBox(dlg)
        r.setRange(0.1, 10000.0)
        r.setDecimals(2)
        r.setValue(self.fixed_circle_radius[0])
        unit = QComboBox(dlg)
        unit.addItems(('px', 'µm'))
        unit.setCurrentText(self.fixed_circle_radius[1])
        form.addRow('Radius', r)
        form.addRow('Units', unit)
        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        form.addRow(btns)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.fixed_circle_radius = (r.value(), unit.currentText())
            return True
        return False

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
            current_sub = self.selected_tools[group]
            if len(tools) > 1:
                button.setToolTip(f'{label}: {tools[current_sub]}\nHold, click corner, or press ↓ to choose a tool. Esc cancels or exits.')
            else:
                button.setToolTip(f'{label}: {tools[current_sub]}\nEsc cancels or exits.')
            for mode in tools:
                if self.tool_actions[mode].isCheckable():
                    self.tool_actions[mode].setChecked(mode == current_sub)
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
            self._selected_traces.clear()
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
        elif self._menu_alive:
            self._sync_menu()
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
        if mode in _BRUSH_TOOLS:
            # Delegate brush / eraser / fill directly to napari's Labels layer mode
            self.active_tool = None
            self._sync_menu()
            mode_map = {'brush_paint': 'paint', 'brush_erase': 'erase', 'brush_fill': 'fill'}
            self.brush_tool_requested.emit(mode_map[mode])
            return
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
            self._selected_traces.clear()
            self._endpoint_edit = None
        self.schedule()

    def set_overlay_config(self, cfg: OverlayConfig, *, sync_setting: bool = True):
        """Apply updated OverlayConfig live to the canvas HUD, measurements, and ROIs."""
        self.overlay_config = cfg.clone()
        if not self.overlay_config.scale_bar.lock_color:
            self._auto_contrast_cache.clear()
        if sync_setting and bool(self.settings.show_scale_bars) != bool(self.overlay_config.scale_bar.visible):
            self.settings.show_scale_bars = bool(self.overlay_config.scale_bar.visible)
        self.schedule()

    def _on_show_scale_bars_setting(self, event=None):
        if not self._menu_alive:
            return
        vis = bool(self.settings.show_scale_bars)
        if self.overlay_config.scale_bar.visible != vis:
            self.overlay_config.scale_bar.visible = vis
            self.overlay_config_changed.emit(self.overlay_config.clone())
        self.schedule()

    def _on_hud_destroyed(self, *_args):
        self.hud = None

    def _hud_alive(self) -> bool:
        if self._closed or self.hud is None:
            return False
        try:
            _ = self.hud.size()
            return True
        except RuntimeError:
            self.hud = None
            return False

    def _hit_scale_bar(self, pos: np.ndarray) -> ScaleBarHandle | None:
        if not self._hud_alive():
            return None
        pt = QPointF(float(pos[0]), float(pos[1]))
        for handle in reversed(self.hud.bar_handles):
            if handle.rect.adjusted(-4, -4, 4, 4).contains(pt):
                return handle
        return None

    def _hit_channel_label(self, pos: np.ndarray) -> ChannelLabelHandle | None:
        if not self._hud_alive():
            return None
        pt = QPointF(float(pos[0]), float(pos[1]))
        for handle in reversed(self.hud.channel_handles):
            if handle.rect.adjusted(-2, -2, 2, 2).contains(pt):
                return handle
        return None

    def _show_scale_bar_context_menu(self, handle: ScaleBarHandle, global_pos: QPoint):
        """Dedicated right-click Scale Bar context menu matching §2 Entry 2."""
        sb = self.overlay_config.scale_bar
        menu = QMenu(self.canvas.native)
        menu.addAction('Edit Scale Bar…', lambda: self.overlay_studio_requested.emit('scale_bar'))
        menu.addSeparator()

        style_m = menu.addMenu('Style')
        for key, title in SCALE_BAR_STYLES:
            act = style_m.addAction(title)
            act.setCheckable(True)
            act.setChecked(sb.style == key)
            act.triggered.connect(lambda _c=False, k=key: self._quick_sb_style(k))

        pos_m = menu.addMenu('Position')
        for pkey in POSITIONS_9:
            act = pos_m.addAction(pkey.replace('_', ' ').title())
            act.setCheckable(True)
            act.setChecked(sb.position == pkey and sb.custom_offset_frac is None)
            act.triggered.connect(lambda _c=False, k=pkey: self._quick_sb_position(k))

        col_m = menu.addMenu('Color')
        for ckey, ctitle in COLOR_MODES:
            act = col_m.addAction(ctitle)
            act.setCheckable(True)
            act.setChecked(sb.color_mode == ckey)
            act.triggered.connect(lambda _c=False, k=ckey: self._quick_sb_color(k))

        len_m = menu.addMenu('Length')
        auto_act = len_m.addAction('Auto')
        auto_act.setCheckable(True)
        auto_act.setChecked(sb.length_mode != 'fixed')
        auto_act.triggered.connect(lambda: self._quick_sb_length('auto', sb.fixed_length))
        len_m.addSeparator()
        for val in (1, 2, 5, 10, 20, 50, 100):
            act = len_m.addAction(f'{val} µm')
            act.setCheckable(True)
            act.setChecked(sb.length_mode == 'fixed' and sb.fixed_unit == 'µm' and abs(sb.fixed_length - val) < 1e-6)
            act.triggered.connect(lambda _c=False, v=float(val): self._quick_sb_length('fixed', v, 'µm'))
        len_m.addSeparator()
        len_m.addAction('Custom Fixed Length…', self._quick_sb_custom_length)

        menu.addSeparator()
        for title, attr in (
            ('Show Label', 'show_label'),
            ('Show Unit', 'show_unit'),
            ('Show End Ticks', 'end_ticks'),
            ('Lock Position', 'lock_position'),
        ):
            act = menu.addAction(title)
            act.setCheckable(True)
            act.setChecked(bool(getattr(sb, attr)))
            act.triggered.connect(lambda checked, a=attr: self._quick_sb_toggle(a, checked))

        menu.addSeparator()
        menu.addAction('Apply to All Panels', self._quick_sb_apply_all)
        menu.addAction('Save as Default', self._quick_sb_save_default)
        menu.addAction('Reset to Default', self._quick_sb_reset)
        menu.addSeparator()
        menu.addAction('Hide Scale Bar', lambda: self._quick_sb_toggle('visible', False))
        self._exec_context_menu(menu, global_pos)

    def _exec_context_menu(self, menu: QMenu, global_pos: QPoint):
        return menu.exec(global_pos)

    def _commit_quick_overlay(self):
        self.settings.show_scale_bars = bool(self.overlay_config.scale_bar.visible)
        self.overlay_config_changed.emit(self.overlay_config.clone())
        self.schedule()

    def _quick_sb_style(self, key: str):
        self.overlay_config.scale_bar.apply_style_template(key)
        self._commit_quick_overlay()

    def _quick_sb_position(self, pos_key: str):
        self.overlay_config.scale_bar.position = pos_key
        self.overlay_config.scale_bar.custom_offset_frac = None
        self._commit_quick_overlay()

    def _quick_sb_color(self, color_mode: str):
        if color_mode == 'custom':
            c = QColorDialog.getColor(QColor(self.overlay_config.scale_bar.bar_color), self.canvas.native, 'Scale Bar Color')
            if not c.isValid():
                return
            self.overlay_config.scale_bar.bar_color = c.name().upper()
        self.overlay_config.scale_bar.color_mode = color_mode
        self._commit_quick_overlay()

    def _quick_sb_length(self, mode: str, val: float, unit: str = 'µm'):
        self.overlay_config.scale_bar.length_mode = mode
        if mode == 'fixed':
            self.overlay_config.scale_bar.fixed_length = float(val)
            self.overlay_config.scale_bar.fixed_unit = unit
        self._commit_quick_overlay()

    def _quick_sb_custom_length(self):
        val, ok = QInputDialog.getDouble(
            self.canvas.native.window(), 'Fixed Scale Bar Length', 'Physical length (µm):',
            self.overlay_config.scale_bar.fixed_length, 0.01, 100000.0, 2,
        )
        if ok:
            self._quick_sb_length('fixed', val, 'µm')

    def _quick_sb_toggle(self, attr: str, checked: bool):
        setattr(self.overlay_config.scale_bar, attr, bool(checked))
        self._commit_quick_overlay()

    def _quick_sb_apply_all(self):
        self.overlay_config.scale_bar.visibility_scope = 'all'
        self.overlay_config.scale_bar.link_style = True
        self.overlay_config.scale_bar.link_position = True
        self._commit_quick_overlay()

    def _quick_sb_save_default(self):
        save_default_overlay_config(self.overlay_config)

    def _quick_sb_reset(self):
        self.overlay_config = BUILTIN_PRESETS['Lutify Default'].clone()
        self._commit_quick_overlay()

    def _rename_channel_label(self, handle: ChannelLabelHandle):
        """Edit channel display alias (e.g. GFP, mCherry, DAPI) while keeping original metadata."""
        new_name, ok = QInputDialog.getText(
            self.canvas.native.window(),
            'Edit Channel Display Label',
            f'Display name for "{handle.original_key}" (leave empty to restore default):',
            text=handle.display_name,
        )
        if not ok:
            return
        clean = new_name.strip()
        if clean:
            self.overlay_config.channel_labels.custom_names[handle.original_key] = clean
        else:
            self.overlay_config.channel_labels.custom_names.pop(handle.original_key, None)
        self.overlay_config_changed.emit(self.overlay_config.clone())
        self.schedule()

    def _show_hover_hud_from_last(self):
        if not self._hud_alive():
            return
        if not self._menu_alive or self._last_hover_payload is None:
            self.hud.set_hover_info(None)
            return
        pos, key, measured, data_pt = self._last_hover_payload
        layers = list(measured.tile.layers)
        if not layers:
            self.hud.set_hover_info(None)
            return
        y, x = float(data_pt[0]), float(data_pt[1])
        py_um, px_um = _layer_pixel_size_um(layers[0])
        if py_um and px_um:
            coord_lines = [('X', f'{x * px_um:.1f} µm'), ('Y', f'{y * py_um:.1f} µm')]
        else:
            coord_lines = [('X', f'{x:.1f} px'), ('Y', f'{y:.1f} px')]
        iy, ix = int(round(y)), int(round(x))
        rows = []
        for layer in layers[:6]:
            cname, ccol = channel_presentation(layer)
            alias = self.overlay_config.channel_labels.custom_names.get(cname, cname)
            plane = extract_2d_plane(layer, dims=self.viewer.dims)
            if getattr(layer, 'rgb', False) and plane.ndim == 3:
                plane = plane[..., :3].mean(axis=-1)
            if 0 <= iy < plane.shape[0] and 0 <= ix < plane.shape[1]:
                val = float(plane[iy, ix])
                fmt = f'{int(round(val)):,}' if abs(val - round(val)) < 1e-4 and abs(val) < 1e9 else f'{val:,.4g}'
                rows.append((ccol, alias, fmt))
        self.hud.set_hover_info(HoverInfoData(QPointF(float(pos[0]), float(pos[1])), coord_lines, rows))

    def eventFilter(self, watched, event):
        if not self._menu_alive or not self._hud_alive():
            return False
        kind = event.type()
        if kind == QEvent.Type.Resize:
            try:
                self.hud.resize(self.canvas.native.size())
            except RuntimeError:
                self.hud = None
                return False
            self.schedule()
        if kind == QEvent.Type.Leave:
            self._hover_dwell_timer.stop()
            self._last_hover_payload = None
            self.hud.set_hover_info(None)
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
            self._bar_drag = None
            self._hover_dwell_timer.stop()
            self.hud.set_snap_guides([])
            self.hud.set_hover_info(None)
            self.schedule()

        # Scale bar free dragging (when unlocked or Alt+dragged)
        if self._bar_drag is not None:
            if kind == QEvent.Type.MouseMove:
                pos = self._mouse_position(event)
                bar, start_pos, start_tl = self._bar_drag
                l, t, r, b = bar.tile_rect
                bw, bh = bar.rect.width(), bar.rect.height()
                nx = start_tl.x() + (pos[0] - start_pos[0])
                ny = start_tl.y() + (pos[1] - start_pos[1])
                guides = []
                if self.overlay_config.scale_bar.snap_to_edge:
                    mx = float(bar.metrics.margin_x_px)
                    my = float(bar.metrics.margin_y_px)
                    snap_r = 9.0
                    for target_x, gx in ((l + mx, l + mx), ((l + r - bw) / 2.0, (l + r) / 2.0), (r - mx - bw, r - mx)):
                        if abs(nx - target_x) <= snap_r:
                            nx = target_x
                            guides.append((QPointF(gx, t), QPointF(gx, b)))
                            break
                    for target_y, gy in ((t + my, t + my), ((t + b - bh) / 2.0, (t + b) / 2.0), (b - my - bh, b - my)):
                        if abs(ny - target_y) <= snap_r:
                            ny = target_y
                            guides.append((QPointF(l, gy), QPointF(r, gy)))
                            break
                span_x = max(1.0, (r - l) - bw)
                span_y = max(1.0, (b - t) - bh)
                fx = float(np.clip((nx - l) / span_x, 0.0, 1.0))
                fy = float(np.clip((ny - t) / span_y, 0.0, 1.0))
                self.overlay_config.scale_bar.custom_offset_frac = (fx, fy)
                self.hud.set_snap_guides(guides)
                self.schedule()
                return True
            if kind == QEvent.Type.MouseButtonRelease:
                self._bar_drag = None
                self.hud.set_snap_guides([])
                self.overlay_config_changed.emit(self.overlay_config.clone())
                return True

        # Entry 2: Right-click Scale Bar -> dedicated context menu
        if kind == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.RightButton:
            pos = self._mouse_position(event)
            bar = self._hit_scale_bar(pos)
            if bar is not None:
                gp = self.canvas.native.mapToGlobal(QPoint(int(round(pos[0])), int(round(pos[1]))))
                self._show_scale_bar_context_menu(bar, gp)
                return True

        # Entry 1: Double-click Scale Bar -> open Overlay Studio focused on Scale Bar
        if kind == QEvent.Type.MouseButtonDblClick and event.button() == Qt.MouseButton.LeftButton:
            pos = self._mouse_position(event)
            bar = self._hit_scale_bar(pos)
            if bar is not None:
                self.overlay_studio_requested.emit('scale_bar')
                return True
            clbl = self._hit_channel_label(pos)
            if clbl is not None:
                self._rename_channel_label(clbl)
                return True

        # Left-click Scale Bar (drag when unlocked or Alt-held) or Channel Label (solo)
        if kind == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
            pos = self._mouse_position(event)
            bar = self._hit_scale_bar(pos)
            if bar is not None and (not self.overlay_config.scale_bar.lock_position
                                    or bool(event.modifiers() & Qt.KeyboardModifier.AltModifier)):
                self._bar_drag = (bar, pos.copy(), bar.rect.topLeft())
                return True
            if self.active_tool is None and len(self.tiles) > 1:
                clbl = self._hit_channel_label(pos)
                if clbl is not None and clbl.tile_key is not None:
                    self.tile_requested.emit(clbl.tile_key, None)
                    return True

        if kind == QEvent.Type.MouseMove and self.tiles:
            pos = self._mouse_position(event)
            self._cursor_screen_pos = pos
            if self.overlay_config.crosshair.visible and self.overlay_config.crosshair.mode == 'cursor':
                self.schedule()
            bar = self._hit_scale_bar(pos)
            if bar is not None and not bar.comp.display_text:
                gp = self.canvas.native.mapToGlobal(QPoint(int(round(pos[0])), int(round(pos[1]))))
                QToolTip.showText(gp, f'Scale Bar: {bar.comp.full_label}', self.canvas.native)
            hit = self._image_position(pos)
            if hit is not None:
                key, measured, data_pt = hit
                self._last_hover_payload = (pos.copy(), key, measured, data_pt)
                self.cursor_hovered.emit(key, data_pt, measured.reference.to_world(data_pt))
                hh = self.overlay_config.hover_hud
                alt_held = bool(QApplication.keyboardModifiers() & Qt.KeyboardModifier.AltModifier)
                if alt_held and hh.alt_hold_enabled:
                    self._hover_dwell_timer.stop()
                    self._show_hover_hud_from_last()
                elif hh.enabled_on_dwell:
                    self.hud.set_hover_info(None)
                    self._hover_dwell_timer.start(max(100, int(hh.dwell_ms)))
                else:
                    self._hover_dwell_timer.stop()
                    self.hud.set_hover_info(None)
            else:
                self._last_hover_payload = None
                self._hover_dwell_timer.stop()
                self.hud.set_hover_info(None)

        if (kind in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonDblClick)
                and len(self.tiles) > 1 and not self._pan_key and self.active_tool is None
                and event.button() == Qt.MouseButton.LeftButton):
            active = self.viewer.layers.selection.active
            if isinstance(active, Shapes) and active.mode.startswith('add_'):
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
        if kind == QEvent.Type.MouseButtonDblClick and self.active_tool in _POLYLINE_TOOLS and self.pending is not None:
            if len(self.pending.points) >= 2:
                self._finish_polyline(self.tiles[self.pending.tile_key])
                return True
        if self._pan_key or (self.active_tool is None and not self.selection_enabled):
            return False
        if kind == QEvent.Type.MouseMove:
            return self._pointer_move(event)
        if kind in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease, QEvent.Type.MouseButtonDblClick):
            if event.button() == Qt.MouseButton.RightButton and self.active_tool in _POLYLINE_TOOLS and self.pending is not None:
                if kind == QEvent.Type.MouseButtonPress and len(self.pending.points) >= 2:
                    self._finish_polyline(self.tiles[self.pending.tile_key])
                    return True
            if event.button() == Qt.MouseButton.LeftButton:
                position = self._mouse_position(event)
                if kind == QEvent.Type.MouseButtonRelease:
                    return self._pointer_release(position)
                return self._pointer_press(position, event.modifiers())
        return super().eventFilter(watched, event)

    def _key_event(self, event):
        pressed = event.type() == QEvent.Type.KeyPress
        key = event.key()
        if key == Qt.Key.Key_Alt and not event.isAutoRepeat():
            hh = self.overlay_config.hover_hud
            if pressed and hh.alt_hold_enabled and self._last_hover_payload is not None:
                self._show_hover_hud_from_last()
            elif not pressed and not hh.enabled_on_dwell:
                self.hud.set_hover_info(None)
            return False
        if key == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._pan_key = pressed and event.modifiers() == Qt.KeyboardModifier.NoModifier
        elif key in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and pressed and self.active_tool in _POLYLINE_TOOLS and self.pending is not None:
            if len(self.pending.points) >= 2:
                self._finish_polyline(self.tiles[self.pending.tile_key])
                return True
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
                self._selected_traces.clear()
                self.schedule()
        return False

    def _pointer_press(self, position, modifiers):
        if modifiers not in (Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.ShiftModifier):
            self._gesture = None
            return False
        endpoint = self._line_endpoint_at(position)
        if endpoint is not None:
            self._endpoint_edit = endpoint
            return True
        trace = self._hit_trace(position) if self.selection_enabled else None
        drawing = trace is None and self.active_tool is not None and self._image_position(position) is not None
        draw_lasso = drawing and self.active_tool in _LASSO_TOOLS
        draw_box = drawing and self.active_tool in _DRAG_BOX_TOOLS
        box_select = (trace is None and self.active_tool is None
                      and self.selection_enabled and self.select_mode == 'select_box')
        native_layer = self.viewer.layers.selection.active
        native_editing = getattr(native_layer, 'mode', 'pan_zoom') != 'pan_zoom'
        captured = draw_lasso or draw_box or box_select or native_editing and (drawing or trace is not None)
        self._gesture = _PointerGesture(position, trace, draw_lasso, captured, draw_box=draw_box)
        if box_select:
            self._select_box_screen = (position.copy(), position.copy())
        if draw_lasso or draw_box:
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
        if self._select_box_screen is not None:
            self._select_box_screen = (self._select_box_screen[0], position.copy())
            self.schedule()
            return True
        tracking = (gesture.draw_lasso or gesture.draw_box) if gesture is not None else event.buttons() == Qt.MouseButton.NoButton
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
            self._select_box_screen = None
            return False
        if self._select_box_screen is not None:
            p0, p1 = self._select_box_screen[0], position
            self._select_box_screen = None
            if np.linalg.norm(p1 - p0) >= QApplication.startDragDistance():
                x0, x1 = sorted((p0[0], p1[0]))
                y0, y1 = sorted((p0[1], p1[1]))
                transform = self._transform()
                picked_set = set()
                for tr in self.traces.get(self.scene, ()):
                    m = self._trace_tile(tr)
                    if m is None:
                        continue
                    pts_s = self._project(transform, m.reference.to_world(tr.points) + m.tile.offset)
                    if np.any((pts_s[:, 0] >= x0) & (pts_s[:, 0] <= x1) & (pts_s[:, 1] >= y0) & (pts_s[:, 1] <= y1)):
                        picked_set.add(tr)
                self._selected_traces = picked_set
                self.selected_trace = next(iter(picked_set), None)
                self.schedule()
                return True
        dragged = gesture.dragged or np.linalg.norm(position - gesture.start) >= QApplication.startDragDistance()
        if gesture.draw_box and self.pending is not None:
            self._finish_box_shape(position)
            return gesture.captured
        if gesture.draw_lasso and self._lasso_dragging and self.pending is not None:
            if len(self.pending.points) >= 3:
                self._finish_lasso(position)
            self._lasso_dragging = False
        if not dragged:
            if self.selection_enabled:
                picked = gesture.trace if self._trace_tile(gesture.trace) is not None else None
                if self.select_mode == 'select_multi' and picked is not None:
                    if picked in self._selected_traces:
                        self._selected_traces.discard(picked)
                    else:
                        self._selected_traces.add(picked)
                    self.selected_trace = picked
                else:
                    self.selected_trace = picked
                    self._selected_traces = {picked} if picked is not None else set()
                self.schedule()
            if gesture.trace is None and self.active_tool in (
                _LINE_TWO_POINT_TOOLS | _POLYLINE_TOOLS | _SINGLE_CLICK_TOOLS | {'angle'}
            ):
                self._place_point(position)
        return gesture.captured

    def _line_endpoint_at(self, position):
        trace = self.selected_trace
        measured = self._trace_tile(trace)
        if not self.selection_enabled or measured is None or trace.mode not in _LINE_TWO_POINT_TOOLS:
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

    def _make_trace(self, key, measured, points, mode):
        reference = measured.reference
        sample_context = self._sample_context(measured)
        dims = self.viewer.dims
        layers = tuple(c.layer for c in measured.calibrations)
        channels = tuple(label for layer in layers for label in (
            [f'{layer.name} · {c}' for c in 'RGB'] if layer.rgb else [layer.name]))
        source = max(layers, key=lambda layer: layer.ndim)
        offset = dims.ndim - source.ndim
        units = tuple(map(str, dims.units[offset:])) if dims.units is not None else (None,) * source.ndim
        return _Trace(
            key, reference.layer, reference.axes, np.asarray(points, dtype=float),
            mode, self._slice_step(measured), sample_context=sample_context,
            source_names=tuple(layer.name for layer in layers),
            channel_names=channels,
            revisions=tuple((layer, _revision(layer)) for layer in layers),
            frame=tuple(dims.current_step[offset:]), frame_axes=tuple(source.axis_labels),
            frame_units=units, order=tuple(a - offset for a in dims.order if a >= offset),
            margins=(tuple(dims.margin_left[offset:]), tuple(dims.margin_right[offset:])),
        )

    def _place_point(self, screen):
        hit = self._image_position(screen)
        if hit is None:
            return
        key, measured, point = hit
        mode = self.active_tool

        # Single-click tools (Magic Wand, Fixed Shapes, Counter, Text, Eyedropper)
        if mode in _SINGLE_CLICK_TOOLS:
            self._handle_single_click_tool(key, measured, point, mode)
            return

        if not self._same_trace(key, measured):
            self._cancel_pending()
            self.pending = self._make_trace(key, measured, point[None, :], mode)
            if mode in _LASSO_TOOLS:
                self._lasso_dragging = True
                self._lasso_vertex_screen = screen
            self.schedule()
        elif mode in _LASSO_TOOLS:
            self._finish_lasso(screen)
        elif mode in _POLYLINE_TOOLS:
            if np.linalg.norm(point - self.pending.points[-1]) > 1e-8:
                self.pending.points = np.vstack((self.pending.points, point))
                self.schedule()
        elif mode == 'angle':
            if np.linalg.norm(point - self.pending.points[-1]) > 1e-8:
                self.pending.points = np.vstack((self.pending.points, point))
                if len(self.pending.points) >= 3:
                    self._finish_trace(measured)
                else:
                    self.schedule()
        elif np.linalg.norm(point - self.pending.points[0]) > 1e-8:
            self.pending.points = np.vstack((self.pending.points, point))
            self._finish_trace(measured)

    def _handle_single_click_tool(self, key, measured, point, mode):
        ref = measured.reference
        if mode in ('eye_pixel', 'eye_local_mean'):
            self.eyedropper_sampled.emit(measured, point, mode)
            return
        if mode in ('wand_intensity', 'wand_connected'):
            region, _origin = _region(ref, self.viewer.dims, np.array([[0, 0], ref.shape - 1]))
            if region is None:
                return
            wand_mode = 'connected' if mode == 'wand_connected' else 'intensity'
            mask, contour = magic_wand_segment(
                region, (int(round(point[0])), int(round(point[1]))),
                tolerance=self.wand_tolerance, mode=wand_mode,
                connectivity=self.wand_connectivity,
                simplify_epsilon=max(0.5, get_settings().experimental.rdp_epsilon),
            )
            if contour is None or not mask.any():
                show_warning('Magic Wand did not find a valid contour at this point.')
                return
            trace = self._make_trace(key, measured, contour, mode)
            trace.mask = mask
            trace.pixel_area = float(mask.sum())
            self.pending = trace
            self._finish_trace(measured)
            return
        if mode == 'rect_fixed':
            w, h, unit = self.fixed_rect_size
            if unit == 'µm' and np.all(np.isfinite(ref.pixel_sizes) & (ref.pixel_sizes > 0)):
                dy, dx = h / ref.pixel_sizes[0], w / ref.pixel_sizes[1]
            else:
                dy, dx = h, w
            pts = _rect_polygon(point - np.array([dy / 2, dx / 2]), point + np.array([dy / 2, dx / 2]))
            trace = self._make_trace(key, measured, pts, mode)
            trace.pixel_area = _polygon_area(pts)
            self.pending = trace
            self._finish_trace(measured)
            return
        if mode == 'circle_fixed':
            r, unit = self.fixed_circle_radius
            if unit == 'µm' and np.all(np.isfinite(ref.pixel_sizes) & (ref.pixel_sizes > 0)):
                ry, rx = r / ref.pixel_sizes[0], r / ref.pixel_sizes[1]
            else:
                ry = rx = r
            pts = _ellipse_polygon(point - np.array([ry, rx]), point + np.array([ry, rx]))
            trace = self._make_trace(key, measured, pts, mode)
            trace.pixel_area = _polygon_area(pts)
            self.pending = trace
            self._finish_trace(measured)
            return
        if mode in ('count_manual', 'count_category'):
            cat = 'Count' if mode == 'count_manual' else self.counter_category
            n = self._counter_counts.get(cat, 0) + 1
            self._counter_counts[cat] = n
            cat_idx = list(self._counter_counts).index(cat)
            trace = self._make_trace(key, measured, point[None, :], mode)
            trace.label = f'{cat} #{n}' if mode == 'count_category' else str(n)
            trace.color = _COUNTER_COLORS[cat_idx % len(_COUNTER_COLORS)]
            trace.values = ((cat, float(n), 'count'),)
            self._commit([*self.traces.get(self.scene, ()), trace])
            self.schedule()
            return
        if mode in ('text_label', 'text_number'):
            if mode == 'text_number':
                self._callout_counter += 1
                txt = str(self._callout_counter)
            else:
                txt, ok = QInputDialog.getText(self.canvas.native.window(), 'Text Annotation', 'Label text:')
                if not ok or not txt.strip():
                    return
                txt = txt.strip()
            trace = self._make_trace(key, measured, point[None, :], mode)
            trace.label = txt
            trace.color = '#facc15'
            self._commit([*self.traces.get(self.scene, ()), trace])
            self.schedule()

    def _track_cursor(self, screen):
        hit = self._image_position(screen)
        self.preview = None
        if hit is not None and self._same_trace(*hit[:2]):
            self.preview = hit[2]
            if (self.active_tool in _LASSO_TOOLS and self._lasso_vertex_screen is not None
                    and np.linalg.norm(screen - self._lasso_vertex_screen)
                    > get_settings().experimental.lasso_vertex_distance):
                self.pending.points = np.vstack((self.pending.points, self.preview))
                self._lasso_vertex_screen = screen
        self.schedule()

    def _finish_box_shape(self, screen):
        trace = self.pending
        hit = self._image_position(screen)
        p0 = trace.points[0]
        p1 = hit[2] if (hit is not None and self._same_trace(*hit[:2])) else self.preview
        if p1 is None or np.linalg.norm(p1 - p0) < 1.0:
            self._cancel_pending()
            self.schedule()
            return
        mode = trace.mode
        if mode in ('crop_single', 'crop_batch'):
            y0, y1 = sorted((float(p0[0]), float(p1[0])))
            x0, x1 = sorted((float(p0[1]), float(p1[1])))
            self._cancel_pending()
            self.schedule()
            self.crop_requested.emit((int(round(y0)), int(round(y1)), int(round(x0)), int(round(x1))), mode == 'crop_batch')
            return
        if mode in ('rect', 'square'):
            pts = _rect_polygon(p0, p1, square=(mode == 'square'))
        else:
            pts = _ellipse_polygon(p0, p1, circle=(mode == 'circle'))
        trace.points = pts
        trace.pixel_area = _polygon_area(pts)
        if trace.pixel_area <= 1e-8:
            self._cancel_pending()
            self.schedule()
            return
        self._finish_trace(self.tiles[trace.tile_key])

    def _finish_polyline(self, measured):
        trace = self.pending
        self._cancel_pending()
        if self._measure(trace, measured):
            self._commit([*self.traces.get(self.scene, ()), trace])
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
        if trace.mode == 'kymograph':
            self.kymograph_requested.emit(measured, trace.points.copy())
            self.schedule()
            return
        if trace.mode == 'text_arrow':
            txt, ok = QInputDialog.getText(self.canvas.native.window(), 'Arrow Label', 'Text (optional):')
            trace.label = txt.strip() if ok else ''
            trace.color = '#facc15'
            self._commit([*self.traces.get(self.scene, ()), trace])
            self.schedule()
            return
        if self._measure(trace, measured):
            self._commit([*self.traces.get(self.scene, ()), trace])
            if trace.mode in _CLOSED_POLYGON_MODES:
                gtype = ('rectangle' if trace.mode in ('rect', 'square', 'rect_fixed')
                         else ('ellipse' if trace.mode in ('ellipse', 'circle', 'circle_fixed')
                               else ('mask' if trace.mask is not None else 'polygon')))
                self.roi_created.emit({
                    'geometry_type': gtype,
                    'points': trace.points.copy(),
                    'mask': trace.mask.copy() if trace.mask is not None else None,
                    'image_shape': tuple(int(v) for v in measured.reference.shape),
                    'mode': trace.mode,
                })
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
            elif trace.mode in ('area_perimeter', 'area_intden', 'wand_intensity', 'wand_connected'):
                results = area_samples(measured.calibrations, self.viewer.dims, world)
                trace.physical_size = measured.physical_area(trace.pixel_area)
                if trace.mode == 'area_intden':
                    vals = []
                    for cname, (_, arr, _) in zip(trace.channel_names, results, strict=True):
                        fin = arr[np.isfinite(arr)]
                        vals.append((cname, float(fin.sum(dtype=np.float64)) if fin.size else None, 'IntDen'))
                    trace.values = tuple(vals)
                    trace.label = '\n'.join(f'{n}: {v:.5g}' if v is not None else f'{n}: No valid pixels' for n, v, _ in vals)
                else:
                    trace.values = channel_means(results, trace.channel_names)
                    val, unit = trace.size(self.uses_physical_units)
                    trace.label = f'{val:.4g} {unit}\n' + mean_label(trace.values)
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
            elif trace.mode == 'polyline':
                seg_lengths = [measured.physical_length(b - a) for a, b in zip(world[:-1], world[1:])]
                trace.physical_size = sum(seg_lengths) if all(v is not None for v in seg_lengths) else None
            elif trace.mode == 'angle':
                ang = _angle_degrees(trace.points[0], trace.points[1], trace.points[2])
                trace.values = (('Angle', ang, '°'),)
                trace.label = f'{ang:.1f}°'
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
        self._selected_traces.clear()
        self._cancel_pending()
        self.schedule()

    def _delete_selected(self):
        targets = set(self._selected_traces)
        if self.selected_trace is not None:
            targets.add(self.selected_trace)
        targets = {t for t in targets if self._trace_tile(t) is not None}
        if not self.selection_enabled or not targets:
            return False
        traces = self.traces.get(self.scene, ())
        if not any(t in traces for t in targets):
            return False
        self._commit([entry for entry in traces if entry not in targets])
        self.selected_trace = None
        self._selected_traces.clear()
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
            self._selected_traces.clear()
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

    def _tile_screen_rect(self, transform, measured) -> tuple[float, float, float, float] | None:
        projected = self._project(transform, measured.tile.bounds)
        cw, ch = self.canvas._scene_canvas.size
        left, top = np.maximum(projected.min(axis=0), 0.0)
        right, bottom = np.minimum(projected.max(axis=0), (float(cw), float(ch)))
        if right - left < 36.0 or bottom - top < 24.0:
            return None
        return float(left), float(top), float(right), float(bottom)

    def _sample_tile_corner_luminance(self, measured, style) -> float:
        """Estimate normalized [0..1] display brightness near the scale bar anchor for Auto Contrast."""
        try:
            layers = list(measured.tile.layers)
            if not layers:
                return 0.0
            pos = str(style.position).lower()
            accum = 0.0
            for layer in layers:
                if not getattr(layer, 'visible', True):
                    continue
                plane = extract_2d_plane(layer, dims=self.viewer.dims)
                if getattr(layer, 'rgb', False) and plane.ndim == 3:
                    plane = plane[..., :3].mean(axis=-1)
                h, w = plane.shape[:2]
                y0, y1 = (0, max(1, h // 5)) if pos.startswith('top') else (
                    (max(0, h - max(1, h // 5)), h) if pos.startswith('bottom') else (h // 3, max(h // 3 + 1, 2 * h // 3))
                )
                x0, x1 = (0, max(1, w // 4)) if pos.endswith('left') else (
                    (max(0, w - max(1, w // 4)), w) if pos.endswith('right') else (w // 3, max(w // 3 + 1, 2 * w // 3))
                )
                patch = plane[y0:y1, x0:x1].astype(np.float64)
                lo, hi = getattr(layer, 'contrast_limits', (0.0, 1.0))
                denom = max(float(hi) - float(lo), 1e-9)
                norm = np.clip((patch - float(lo)) / denom, 0.0, 1.0)
                gamma = float(getattr(layer, 'gamma', 1.0))
                if gamma != 1.0:
                    norm = np.power(norm, gamma)
                accum = min(1.0, accum + float(np.nanmean(norm)) * float(getattr(layer, 'opacity', 1.0)))
            return float(np.clip(accum, 0.0, 1.0))
        except Exception:
            return 0.0

    def _scale_bar_spec_for_tile(self, transform, measured, *, has_multiple_tiles: bool) -> dict | None:
        style = self.overlay_config.scale_bar
        is_merge = measured.tile.key is None
        active_layer = self.viewer.layers.selection.active
        is_selected = (measured.tile.key is active_layer) or (is_merge and active_layer in measured.tile.layers)
        if not tile_shows_scale_bar(
            measured.tile.key,
            is_merge_tile=is_merge,
            is_selected_tile=is_selected,
            has_multiple_tiles=has_multiple_tiles,
            style=style,
        ):
            return None
        rect = self._tile_screen_rect(transform, measured)
        if rect is None:
            return None
        left, top, right, bottom = rect
        tw, th = right - left, bottom - top
        cx, cy = (left + right) / 2.0, (top + bottom) / 2.0
        if style.orientation == 'vertical':
            world = transform.imap(np.array([[cx, cy], [cx, cy + 1.0]]))[:, :2][:, ::-1]
        else:
            world = transform.imap(np.array([[cx, cy], [cx + 1.0, cy]]))[:, :2][:, ::-1]
        um_per_px = measured.physical_length(world[1] - world[0])
        if not um_per_px or not np.isfinite(um_per_px):
            return None

        metrics = resolve_scale_bar_metrics(tw, th, style)
        comp = choose_scale_bar_length(tw, th, um_per_px, style, hide_label_override=metrics.hide_label_auto)
        if comp is None:
            return None

        ch_color = None
        if not is_merge and measured.tile.layers:
            _, ch_color = channel_presentation(measured.tile.layers[0])
        local_lum = None
        prev_auto = self._auto_contrast_cache.get(measured.tile.key)
        if style.color_mode == 'auto_contrast':
            local_lum = self._sample_tile_corner_luminance(measured, style)
        bar_hex, lbl_hex = resolve_scale_bar_colors(
            style, channel_color=ch_color, local_luminance=local_lum, previous_auto_color=prev_auto,
        )
        if style.color_mode == 'auto_contrast':
            self._auto_contrast_cache[measured.tile.key] = bar_hex

        return {
            'tile_key': measured.tile.key,
            'tile_rect': rect,
            'comp': comp,
            'metrics': metrics,
            'bar_color': bar_hex,
            'label_color': lbl_hex,
        }

    def _channel_label_specs(self, transform) -> list[dict]:
        cstyle = self.overlay_config.channel_labels
        if not cstyle.visible or not self.tiles:
            return []
        specs = []
        for key, measured in self.tiles.items():
            rect = self._tile_screen_rect(transform, measured)
            if rect is None:
                continue
            if key is None:
                orig_key = 'Merge'
                disp = cstyle.custom_names.get(orig_key, cstyle.merge_text or 'Merge')
                col = cstyle.merge_color if cstyle.use_channel_color else cstyle.custom_color
                layer = None
            else:
                layer = measured.tile.layers[0]
                cname, ccol = channel_presentation(layer)
                orig_key = cname
                disp = cstyle.custom_names.get(orig_key, cname)
                col = ccol if cstyle.use_channel_color else cstyle.custom_color
            specs.append({
                'tile_key': key,
                'layer': layer,
                'original_key': orig_key,
                'display_name': disp,
                'color': col,
                'tile_rect': rect,
            })
        return specs

    def _grid_and_crosshair_specs(self, transform) -> tuple[list[dict], list[dict]]:
        gstyle = self.overlay_config.grid
        xstyle = self.overlay_config.crosshair
        grid_specs = []
        xh_specs = []
        for measured in self.tiles.values():
            rect = self._tile_screen_rect(transform, measured)
            if rect is None:
                continue
            left, top, right, bottom = rect
            if gstyle.visible and gstyle.spacing > 0:
                cx, cy = (left + right) / 2.0, (top + bottom) / 2.0
                if gstyle.mode == 'physical':
                    wx = transform.imap(np.array([[cx, cy], [cx + 1.0, cy]]))[:, :2][:, ::-1]
                    wy = transform.imap(np.array([[cx, cy], [cx, cy + 1.0]]))[:, :2][:, ::-1]
                    um_x = measured.physical_length(wx[1] - wx[0])
                    um_y = measured.physical_length(wy[1] - wy[0])
                    if um_x and um_y and um_x > 0 and um_y > 0:
                        step_x = float(gstyle.spacing) / float(um_x)
                        step_y = float(gstyle.spacing) / float(um_y)
                        grid_specs.append({'tile_rect': rect, 'step_x_px': step_x, 'step_y_px': step_y,
                                           'origin_x': left, 'origin_y': top})
                else:
                    # Pixel spacing in data coordinates
                    w0 = measured.reference.to_world(np.array([[0.0, 0.0], [0.0, float(gstyle.spacing)], [float(gstyle.spacing), 0.0]])) + measured.tile.offset
                    s0 = self._project(transform, w0)
                    step_x = float(np.linalg.norm(s0[1] - s0[0]))
                    step_y = float(np.linalg.norm(s0[2] - s0[0]))
                    grid_specs.append({'tile_rect': rect, 'step_x_px': step_x, 'step_y_px': step_y,
                                       'origin_x': float(s0[0, 0]), 'origin_y': float(s0[0, 1])})
            if xstyle.visible:
                if xstyle.mode == 'cursor' and self._cursor_screen_pos is not None:
                    center = (float(self._cursor_screen_pos[0]), float(self._cursor_screen_pos[1]))
                else:
                    center = ((left + right) / 2.0, (top + bottom) / 2.0)
                xh_specs.append({'tile_rect': rect, 'center': center})
        return grid_specs, xh_specs

    def _timestamp_and_frame_texts(self) -> tuple[str, str]:
        if not self.tiles:
            return '', ''
        ref = next(iter(self.tiles.values())).reference.layer
        dims = self.viewer.dims
        offset = dims.ndim - ref.ndim
        t_ax = _axis_index(ref, ('t', 'time'))
        z_ax = _axis_index(ref, ('z', 'depth'))
        data0 = ref.data[0] if getattr(ref, 'multiscale', False) else ref.data

        ts_text = ''
        if self.overlay_config.timestamp.visible and t_ax is not None and 0 <= t_ax + offset < dims.ndim:
            t_cur = int(dims.current_step[t_ax + offset])
            n_t = int(data0.shape[t_ax])
            times, unit = get_frame_timestamps(ref, n_t)
            t_val = float(times[t_cur]) if t_cur < len(times) else float(t_cur)
            ts_text = format_timestamp_text(t_val, unit, self.overlay_config.timestamp.format_mode)

        fc_parts = []
        if self.overlay_config.frame_counter.visible:
            if t_ax is not None and 0 <= t_ax + offset < dims.ndim:
                fc_parts.append(f'T {int(dims.current_step[t_ax + offset]) + 1} / {int(data0.shape[t_ax])}')
            if z_ax is not None and 0 <= z_ax + offset < dims.ndim:
                fc_parts.append(f'Z {int(dims.current_step[z_ax + offset]) + 1} / {int(data0.shape[z_ax])}')
        return ts_text, '  ·  '.join(fc_parts)

    def _scale_bar_data(self, transform, measured):
        # Legacy helper kept for any direct caller; live rendering uses _scale_bar_spec_for_tile + CanvasOverlayHUD
        spec = self._scale_bar_spec_for_tile(transform, measured, has_multiple_tiles=len(self.tiles) > 1)
        if spec is None:
            return None
        l, t, r, b = spec['tile_rect']
        start = np.array([r - spec['comp'].bar_px - 12.0, b - 12.0])
        end = np.array([r - 12.0, b - 12.0])
        return self._segments(start, end, (0, 1)), spec['comp'].full_label, (start + end) / 2 - (0, 16)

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
        if trace.mode not in ('ruler', 'polyline', 'angle', 'count_manual', 'count_category', 'text_label', 'text_arrow', 'text_number') and trace.slice_step != self._slice_step(measured):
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
            if len(path) == 1:
                distance = float(np.linalg.norm(path[0] - position))
            else:
                if trace.mode in _CLOSED_POLYGON_MODES:
                    path = np.vstack((path, path[0]))
                starts, steps = path[:-1], np.diff(path, axis=0)
                delta = position - starts
                lengths_squared = np.einsum('ij,ij->i', steps, steps)
                projection = np.divide(np.einsum('ij,ij->i', delta, steps), lengths_squared,
                                       out=np.zeros_like(lengths_squared), where=lengths_squared > 0)
                offsets = delta - np.clip(projection, 0, 1)[:, None] * steps
                distance = float(np.min(np.linalg.norm(offsets, axis=1)))
            if distance < best_distance:
                best, best_distance = trace, distance
        return best

    def _trace_data(self, transform, trace, *, pending=False):
        measured = self._trace_tile(trace)
        if measured is None:
            return None
        points = trace.points
        if pending and self.preview is not None:
            if trace.mode in _DRAG_BOX_TOOLS:
                p0, p1 = points[0], self.preview
                if trace.mode in ('rect', 'square', 'crop_single', 'crop_batch'):
                    points = _rect_polygon(p0, p1, square=(trace.mode == 'square'))
                else:
                    points = _ellipse_polygon(p0, p1, circle=(trace.mode == 'circle'))
            else:
                points = np.vstack((points, self.preview))
        world = measured.reference.to_world(points)
        screen = self._project(transform, world + measured.tile.offset)
        if len(screen) == 1:
            point = screen[0]
            cross = np.asarray([point - (5, 0), point + (5, 0), point - (0, 5), point + (0, 5)])
            lbl = '' if pending else trace.label
            return cross, lbl, point + (10, -10)
        if trace.mode in _CLOSED_POLYGON_MODES or (pending and trace.mode in _DRAG_BOX_TOOLS):
            path = screen if (pending and trace.mode in _LASSO_TOOLS) else np.vstack((screen, screen[0]))
            segments = np.stack((path[:-1], path[1:]), axis=1).reshape(-1, 2)
            label = '' if pending else trace.label
            if not pending and trace.mode in ('area', 'rect', 'square', 'rect_fixed', 'ellipse', 'circle', 'circle_fixed'):
                value, unit = trace.size(self.uses_physical_units)
                label = f'{value:.4g} {unit}'
            return segments, label, screen.mean(axis=0)
        if trace.mode in ('polyline', 'angle'):
            segments = np.stack((screen[:-1], screen[1:]), axis=1).reshape(-1, 2)
            label = '' if pending else trace.label
            if not pending and trace.mode == 'polyline':
                distance, unit = trace.size(self.uses_physical_units)
                label = _physical_label(distance) if unit == 'µm' else f'{distance:.4g} px'
            pos = screen[1] + (14, -14) if trace.mode == 'angle' and len(screen) >= 2 else screen.mean(axis=0) + (0, -14)
            return segments, label, pos
        start, end = screen[0], screen[-1]
        direction = end - start
        length = np.linalg.norm(direction)
        if length == 0:
            return None
        if trace.mode == 'text_arrow':
            u = direction / length
            perp = np.array([-u[1], u[0]])
            head1 = end - u * 10 + perp * 5
            head2 = end - u * 10 - perp * 5
            segs = np.asarray([start, end, end, head1, end, head2])
            return segs, ('' if pending else trace.label), start + (0, -12)
        direction /= length if direction[0] >= 0 else -length
        normal = np.array([direction[1], -direction[0]])
        label = '' if pending else trace.label
        if not pending and trace.mode == 'ruler':
            distance, unit = trace.size(self.uses_physical_units)
            label = _physical_label(distance) if unit == 'µm' else f'{distance:.4g} px'
        label_offset = 16 + 8 * label.count('\n')
        return (self._segments(start, end, normal), label, (start + end) / 2 + normal * label_offset,
                degrees(atan2(direction[1], direction[0])))

    def _set_marks(self, marks, data, *, selected_indices=(), colors=None, line_width=2.0, hud_renders_text=True):
        filtered = []
        sel_set = set(selected_indices)
        for i, mark in enumerate(data):
            if mark is not None:
                c = colors[i] if colors and i < len(colors) else None
                filtered.append((mark, i in sel_set, c))
        while len(marks) > len(filtered):
            marks.pop().node.parent = None
        for index, (mark, is_sel, custom_color) in enumerate(filtered):
            if index == len(marks):
                marks.append(_Mark(self.root, self.font_info))
            marks[index].set_data(
                *mark, selected=is_sel, custom_color=custom_color,
                line_width=line_width, hud_renders_text=hud_renders_text,
            )

    def _draw_roi_overlays(self, transform) -> list[MeasurementHUDItem]:
        hud_items: list[MeasurementHUDItem] = []
        rstyle = self.overlay_config.roi_appearance
        if not rstyle.visible or not self._roi_overlays or not self.tiles:
            self._set_marks(self.roi_marks, ())
            return hud_items
        measured = self.tiles.get(None) or next(iter(self.tiles.values()))
        mark_data = []
        mark_colors = []
        selected_indices = []
        for contours, label, color, is_sel in self._roi_overlays:
            all_segs = []
            centers = []
            for pts in contours:
                if len(pts) < 2:
                    continue
                world = measured.reference.to_world(pts)
                scr = self._project(transform, world + measured.tile.offset)
                if len(scr) >= 3:
                    closed = np.vstack((scr, scr[0]))
                else:
                    closed = scr
                segs = np.stack((closed[:-1], closed[1:]), axis=1).reshape(-1, 2)
                all_segs.append(segs)
                centers.append(scr.mean(axis=0))
            if all_segs:
                if is_sel:
                    selected_indices.append(len(mark_data))
                cpos = np.mean(centers, axis=0)
                mark_data.append((np.vstack(all_segs), label, cpos))
                mark_colors.append(color)
                if rstyle.show_labels and label:
                    hud_items.append(MeasurementHUDItem(
                        label=label, pos=QPointF(float(cpos[0]), float(cpos[1])),
                        color=color or '#FFFFFF', selected=is_sel, is_roi_badge=True,
                    ))
        self._set_marks(
            self.roi_marks, mark_data, selected_indices=selected_indices,
            colors=mark_colors, line_width=rstyle.line_width, hud_renders_text=True,
        )
        return hud_items

    def _draw(self):
        if not self._hud_alive():
            return
        self._sync_menu()
        transform = self._transform()
        try:
            native_sz = self.canvas.native.size()
            if self.hud.size() != native_sz:
                self.hud.resize(native_sz)
        except RuntimeError:
            self.hud = None
            return

        # 1. Scale bar specs + channel labels + grid + crosshair + timestamps -> crisp Qt QPainter HUD
        has_multi = len(self.tiles) > 1
        sb_specs = []
        if self.settings.show_scale_bars and self.overlay_config.scale_bar.visible:
            for tile in self.tiles.values():
                spec = self._scale_bar_spec_for_tile(transform, tile, has_multiple_tiles=has_multi)
                if spec is not None:
                    sb_specs.append(spec)
        ch_specs = self._channel_label_specs(transform)
        grid_specs, xh_specs = self._grid_and_crosshair_specs(transform)
        ts_text, fc_text = self._timestamp_and_frame_texts()
        primary_tile = self.tiles.get(None) or next(iter(self.tiles.values()), None)
        primary_rect = self._tile_screen_rect(transform, primary_tile) if primary_tile is not None else None

        # 2. ROI overlays + stylized measurement marks
        hud_items = self._draw_roi_overlays(transform)
        mstyle = self.overlay_config.measurement_labels
        traces = self.traces.get(self.scene, ()) if self.scene is not None else ()
        marks = []
        colors = []
        selected_indices = []
        for trace in traces:
            edit = self._endpoint_edit
            preview = replace(trace, points=edit.points) if edit is not None and edit.trace is trace else trace
            mark = self._trace_data(transform, preview)
            if mark is not None and preview is not trace:
                mark = (mark[0], '', *mark[2:])
            if mark is not None:
                is_sel = (trace is self.selected_trace or trace in self._selected_traces)
                if is_sel:
                    selected_indices.append(len(marks))
                tcol = trace.color or mstyle.color
                marks.append(mark)
                colors.append(tcol)
                lbl = mark[1]
                lpos = mark[2]
                ang = float(mark[3]) if len(mark) > 3 else 0.0
                start_pt = end_pt = None
                if trace.mode in ('ruler', 'line_mean', 'profile') and len(mark[0]) >= 2:
                    start_pt = QPointF(float(mark[0][0, 0]), float(mark[0][0, 1]))
                    end_pt = QPointF(float(mark[0][1, 0]), float(mark[0][1, 1]))
                if lbl or start_pt is not None:
                    hud_items.append(MeasurementHUDItem(
                        label=lbl,
                        pos=QPointF(float(lpos[0]), float(lpos[1])),
                        angle=ang,
                        color=tcol,
                        selected=is_sel,
                        is_roi_badge=False,
                        start=start_pt,
                        end=end_pt,
                        endpoint_style=mstyle.endpoint_style,
                    ))
        if self.pending is not None:
            marks.append(self._trace_data(transform, self.pending, pending=True))
            colors.append(mstyle.color)
        if self._select_box_screen is not None:
            p0, p1 = self._select_box_screen
            box = np.array([
                [p0[0], p0[1]], [p1[0], p0[1]],
                [p1[0], p0[1]], [p1[0], p1[1]],
                [p1[0], p1[1]], [p0[0], p1[1]],
                [p0[0], p1[1]], [p0[0], p0[1]],
            ], dtype=float)
            marks.append((box, '', (p0 + p1) / 2.0))
            colors.append(_SELECTION_COLOR)
        self._set_marks(
            self.dimensions, marks, selected_indices=selected_indices,
            colors=colors, line_width=mstyle.line_width, hud_renders_text=True,
        )
        self._draw_handles(transform)

        self.bars = self.hud.set_scene_state(
            self.overlay_config,
            scale_bar_specs=sb_specs,
            channel_label_specs=ch_specs,
            grid_specs=grid_specs,
            crosshair_specs=xh_specs,
            timestamp_text=ts_text,
            frame_counter_text=fc_text,
            primary_tile_rect=primary_rect,
            measurement_items=hud_items,
        )
        self.canvas._scene_canvas.update()

    def _draw_handles(self, transform):
        trace = self.selected_trace
        measured = self._trace_tile(trace)
        data = []
        if self.selection_enabled and measured is not None and trace.mode in _LINE_TWO_POINT_TOOLS:
            points = self._endpoint_edit.points if self._endpoint_edit is not None else trace.points
            world = measured.reference.to_world(points) + measured.tile.offset
            square = np.array([[-4, -4], [4, -4], [4, -4], [4, 4], [4, 4], [-4, 4], [-4, 4], [-4, -4]])
            data = [(square + pos, '', pos) for pos in self._project(transform, world)]
        self._set_marks(self.handles, data)

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._activate(None)
        self.blockSignals(True)
        self._stop_updates()
        self._hover_dwell_timer.stop()
        try:
            self.canvas.native.removeEventFilter(self)
            self.canvas.native.setMouseTracking(self._mouse_tracking)
        except RuntimeError:
            pass
        for event in self._events:
            event.disconnect(self.schedule)
        self.settings.events.show_scale_bars.disconnect(self._on_show_scale_bars_setting)
        self.settings.events.ruler_units.disconnect(self._units_changed)
        self.viewer.events.theme.disconnect(self._sync_tool_icons)
        self.viewer.dims.events.point.disconnect(self._slice_changed)
        self.viewer.dims.events.margin_left.disconnect(self._projection_changed)
        self.viewer.dims.events.margin_right.disconnect(self._projection_changed)
        self._watch_projection(set())
        if self.profile_window is not None:
            self.profile_window.close()
        if self.hud is not None:
            try:
                self.hud.hide()
                self.hud.deleteLater()
            except RuntimeError:
                pass
            self.hud = None
        self.root.parent = None
        widgets = list(self._toolbar_widgets)
        self._toolbar_widgets.clear()
        for widget in widgets:
            try:
                if hasattr(widget, '_press_timer'):
                    widget._press_timer.stop()
                if hasattr(widget, 'menu') and widget.menu() is not None:
                    widget.menu().close()
                widget.hide()
                widget.setParent(None)
                widget.deleteLater()
            except RuntimeError:
                pass
        try:
            self.setParent(None)
            self.deleteLater()
        except RuntimeError:
            pass
