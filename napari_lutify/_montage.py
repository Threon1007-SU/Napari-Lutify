from __future__ import annotations

from dataclasses import dataclass
from math import ceil, sqrt
from sys import platform

import numpy as np
from napari._vispy.utils.visual import create_vispy_layer
from napari.utils.events import disconnect_events
from qtpy.QtGui import QColor
from vispy.gloo import gl
from vispy.scene import Node
from vispy.scene.visuals import Line
from vispy.visuals.transforms import STTransform

from ._overlay_style import PanelBorderStyle


def _rgba_tuple(hex_color: str, opacity: float) -> tuple[float, float, float, float]:
    c = QColor(hex_color)
    if not c.isValid():
        c = QColor('#FFFFFF')
    return (c.redF(), c.greenF(), c.blueF(), float(np.clip(opacity, 0.0, 1.0)))


@dataclass
class ImageTile:
    key: object
    layers: tuple
    bounds: np.ndarray
    offset: tuple = (0.0, 0.0)


def displayed_bounds(viewer, layers):
    """Get augmented world-space bounds in the active viewer's units."""
    # A temporary LayerList registers event handlers on every channel.
    # The viewer can calculate the bounds for just the requested extents.
    extent = viewer.layers._get_extent_world(
        [layer._extent_augmented for layer in layers],
        augmented=True, units=viewer.layers.extent.units,
    )
    missing = viewer.dims.ndim - extent.shape[1]
    if missing > 0:
        extent = np.pad(extent, ((0, 0), (missing, 0)))
    return extent[:, viewer.dims.displayed]


def _frame_positions(bounds):
    (y0, x0), (y1, x1) = bounds
    return np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)], dtype=np.float32)


class _ChannelVisual:
    def __init__(self, canvas, root, layer):
        self.layer = layer
        self.parent = Node(parent=root)
        self.visual = create_vispy_layer(layer, font_info=canvas.font_info())
        self.visual.first_visible = True
        self.visual.node.parent = self.parent
        self.visual._on_matrix_change()
        self.visual._on_blending_change()
        self.frame = Line(parent=root, color='white', width=1, method='gl', antialias=True)
        self.frame.order = 1000
        self.frame.set_gl_state('translucent', depth_test=False)

    def position(self, offset, bounds, units, *, border_rgba=(1.0, 1.0, 1.0, 0.7), border_width=1.0, border_visible=True):
        self.visual.world_units = units
        self.parent.transform = STTransform(translate=(offset[1], offset[0], 0))
        self.frame.set_data(pos=_frame_positions(bounds + offset), color=border_rgba, width=max(0.5, float(border_width)))
        self.frame.visible = bool(border_visible and border_width > 0)

    def close(self):
        # Native visual.close disconnects layer events, but the scalar-field
        # implementation also subscribes to the child event emitters.
        disconnect_events(self.layer.plane.events, self.visual)
        disconnect_events(self.layer.experimental_clipping_planes.events, self.visual)
        self.visual.close()
        self.frame.parent = None
        self.parent.parent = None


class ChannelMontage:
    """Display additional visuals of original Image models without adding layers."""

    def __init__(self, qt_viewer):
        self.viewer = qt_viewer.viewer
        self.canvas = qt_viewer.canvas
        self.root = Node(parent=self.canvas.view.scene)
        self.root.order = 10000
        self.root.visible = False
        self.views = {}
        self.merge_frame = Line(parent=self.root, color='white', width=1, method='gl', antialias=True)
        self.merge_frame.order = 1000
        self.merge_frame.set_gl_state('translucent', depth_test=False)
        self.bounds = None
        self.tiles = []
        self._border_style = PanelBorderStyle()
        self._last_images = []
        self._attribute_count = None
        if platform == 'win32':
            self.canvas._scene_canvas.events.draw.connect(self._begin_frame, position='first')

    def set_panel_style(self, style: PanelBorderStyle):
        """Update All-mode panel borders, opacity, and inter-panel gap live."""
        self._border_style = style
        if self.root.visible and self._last_images:
            self.show(self._last_images)

    def _begin_frame(self, event):
        # VisPy enables the attributes each shader uses, but leaves extra
        # arrays enabled. Deleting an overlay's buffer can turn its offset
        # into a null-relative address on the next Windows glDrawArrays.
        # Reset only this canvas, with its GL context current in paintGL.
        if self._attribute_count is None:
            self._attribute_count = int(gl.glGetParameter(gl.GL_MAX_VERTEX_ATTRIBS))
        for index in range(self._attribute_count):
            gl.glDisableVertexAttribArray(index)

    def hide(self):
        self.root.visible = False
        self.bounds = None
        self.tiles.clear()
        self.canvas._scene_canvas.update()

    def show(self, images):
        images = list(images)
        self._last_images = images
        if self.viewer.dims.ndisplay != 2 or not images:
            self.hide()
            return
        self.root.parent = self.canvas.view.scene
        visible = [layer for layer in images if layer.visible]
        if not visible:
            self.hide()
            return
        # Retain the same visuals when toggling between All and a channel.
        for layer in tuple(self.views):
            if layer not in images or len(images) == 1:
                self.views.pop(layer).close()

        bstyle = self._border_style
        border_rgba = _rgba_tuple(bstyle.color, bstyle.opacity)
        border_w = max(0.5, float(bstyle.width))
        border_vis = bool(bstyle.visible and bstyle.width > 0 and bstyle.opacity > 0)

        combined = displayed_bounds(self.viewer, visible)
        self.merge_frame.set_data(pos=_frame_positions(combined), color=border_rgba, width=border_w)
        self.merge_frame.visible = border_vis
        self.bounds = combined.copy()
        self.tiles = [ImageTile(visible[0] if len(images) == 1 else None, tuple(visible), combined)]
        # Scale fractional panel gap smoothly around the 8px default (8px -> ~6-10% gap)
        gap_ratio = max(0.0, float(bstyle.gap_px)) / 100.0
        pitch = np.maximum(combined[1] - combined[0], 1e-12) * (1.0 + max(0.0, gap_ratio))
        columns = ceil(sqrt(len(visible) + 1))
        units = self.viewer.layers.extent.units
        for layer, view in self.views.items():
            view.parent.visible = False
            view.frame.visible = False
        if len(images) > 1:
            for index, layer in enumerate(visible, start=1):
                if layer not in self.views:
                    self.views[layer] = _ChannelVisual(self.canvas, self.root, layer)
                view = self.views[layer]
                offset = pitch * np.asarray(divmod(index, columns))
                bounds = displayed_bounds(self.viewer, [layer])
                view.position(offset, bounds, units,
                              border_rgba=border_rgba, border_width=border_w, border_visible=border_vis)
                self.tiles.append(ImageTile(layer, (layer,), bounds + offset, tuple(offset)))
                view.parent.visible = True
                view.frame.visible = border_vis
                self.bounds[0] = np.minimum(self.bounds[0], bounds[0] + offset)
                self.bounds[1] = np.maximum(self.bounds[1], bounds[1] + offset)
        self.root.visible = True
        self.canvas._scene_canvas.update()

    def clear(self):
        self.hide()
        for view in self.views.values():
            view.close()
        self.views.clear()

    def discard(self, layer):
        view = self.views.pop(layer, None)
        if view is not None:
            view.close()

    def close(self):
        if platform == 'win32':
            self.canvas._scene_canvas.events.draw.disconnect(self._begin_frame)
        self.clear()
        self.merge_frame.parent = None
        self.root.parent = None
