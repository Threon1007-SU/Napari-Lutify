"""Native Qt tool icons for file and measurement controls."""

from napari.resources import get_colorized_svg, get_icon_path
from qtpy.QtCore import QByteArray, Qt
from qtpy.QtGui import QIcon, QPainter, QPixmap
from qtpy.QtSvg import QSvgRenderer


def tool_icon(name, color, size):
    # A Python QIconEngine can be called back during a deferred PySide6
    # repaint after its wrapper was collected. Give Qt only native pixmaps.
    svg = get_colorized_svg(get_icon_path(name), color)
    renderer = QSvgRenderer(QByteArray(svg.encode('utf-8')))
    icon = QIcon()
    for scale in (1, 2, 3):
        pixmap = QPixmap(size * scale, size * scale)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        try:
            renderer.render(painter)
        finally:
            painter.end()
        icon.addPixmap(pixmap)
    return icon
