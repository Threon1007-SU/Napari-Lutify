"""Native Qt tool icons for file, measurement, and workstation controls."""

from __future__ import annotations

from napari.resources import get_colorized_svg, get_icon_path
from qtpy.QtCore import QByteArray, Qt
from qtpy.QtGui import QIcon, QPainter, QPixmap
from qtpy.QtSvg import QSvgRenderer


_CUSTOM_SVGS: dict[str, str] = {
    'magic_wand': (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        'stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M3 21L14 10"/><path d="M12 8l4 4"/>'
        '<path d="M15 4V2"/><path d="M15 16v-2"/><path d="M9 10H7"/><path d="M21 10h-2"/>'
        '<path d="M19.2 5.8l-1.4 1.4"/><path d="M10.8 5.8l1.4 1.4"/><path d="M19.2 14.2l-1.4-1.4"/>'
        '</svg>'
    ),
    'crop': (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        'stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M6 2v14a2 2 0 0 0 2 2h14"/><path d="M18 22V8a2 2 0 0 0-2-2H2"/>'
        '</svg>'
    ),
    'angle': (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        'stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M20 19H4L16 5"/><path d="M10.5 19a6.5 6.5 0 0 0-2.1-4.8"/>'
        '</svg>'
    ),
    'counter': (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        'stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="7" cy="8" r="2.5" fill="{color}"/><circle cx="17" cy="7" r="2.5"/>'
        '<circle cx="13" cy="17" r="2.5" fill="{color}"/>'
        '<path d="M15 16h6"/><path d="M18 13v6"/>'
        '</svg>'
    ),
    'text': (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        'stroke="{color}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M4 6h16"/><path d="M12 6v14"/><path d="M8 20h8"/>'
        '</svg>'
    ),
    'eyedropper': (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        'stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M19.5 4.5a2.1 2.1 0 0 0-3 0l-2.8 2.8-1.4-1.4-1.4 1.4 1.4 1.4L4 17v3h3l8.3-8.3 '
        '1.4 1.4 1.4-1.4-1.4-1.4 2.8-2.8a2.1 2.1 0 0 0 0-3z"/>'
        '</svg>'
    ),
    'magnifier': (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        'stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="10.5" cy="10.5" r="6.5"/><path d="M15.5 15.5L21 21"/>'
        '<path d="M10.5 7.5v6"/><path d="M7.5 10.5h6"/>'
        '</svg>'
    ),
    'link_views': (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        'stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="3" y="4" width="7.5" height="7.5" rx="1"/>'
        '<rect x="13.5" y="4" width="7.5" height="7.5" rx="1"/>'
        '<rect x="3" y="13.5" width="7.5" height="7.5" rx="1"/>'
        '<rect x="13.5" y="13.5" width="7.5" height="7.5" rx="1"/>'
        '</svg>'
    ),
    'brush': (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        'stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M18.4 3.6a2.1 2.1 0 0 1 3 3L11 17l-4 1 1-4 10.4-10.4z"/>'
        '<path d="M3 21c1.8 0 3.2-1 3.5-2.6.2-1-.6-1.9-1.6-1.9-1.2 0-1.9 1-1.9 2.2 0 .9-.3 1.7-1 2.3h1z"/>'
        '</svg>'
    ),
    'more': (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="{color}">'
        '<circle cx="5" cy="12" r="2.2"/><circle cx="12" cy="12" r="2.2"/><circle cx="19" cy="12" r="2.2"/>'
        '</svg>'
    ),
    'kymograph': (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        'stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="3" y="3" width="18" height="18" rx="2"/>'
        '<path d="M6 17L12 11L18 7"/><path d="M6 12L11 8"/>'
        '</svg>'
    ),
    'colocalization': (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        'stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="9.5" cy="12" r="5.5"/><circle cx="14.5" cy="12" r="5.5"/>'
        '</svg>'
    ),
}


def _render_svg_icon(svg: str, size: int) -> QIcon:
    # A Python QIconEngine can be called back during a deferred PySide6
    # repaint after its wrapper was collected. Give Qt only native pixmaps.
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


def tool_icon(name: str, color: str, size: int) -> QIcon:
    if name in _CUSTOM_SVGS:
        return _render_svg_icon(_CUSTOM_SVGS[name].format(color=color), size)
    svg = get_colorized_svg(get_icon_path(name), color)
    return _render_svg_icon(svg, size)
