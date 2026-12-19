"""Native Qt tool icons for file, measurement, and workstation controls."""

from __future__ import annotations

from napari.resources import get_colorized_svg, get_icon_path
from qtpy.QtCore import QByteArray, Qt
from qtpy.QtGui import QColor, QIcon, QPainter, QPixmap
from qtpy.QtSvg import QSvgRenderer


# All toolbar icons share a uniform 24x24 viewBox with stroke-width="1.95"
# (~1.46 logical px when rendered at 18x18) so every icon has identical visual weight.
_CUSTOM_SVGS: dict[str, str] = {
    'select': (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        'stroke="{color}" stroke-width="1.95" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M5.5 3.5L18.5 11.2L12.6 13.0L10.3 19.2Z"/>'
        '</svg>'
    ),
    'line': (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        'stroke="{color}" stroke-width="1.95" stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="3.8" y="16.2" width="4" height="4" rx="0.6"/>'
        '<rect x="16.2" y="3.8" width="4" height="4" rx="0.6"/>'
        '<path d="M7.8 16.2L16.2 7.8"/>'
        '</svg>'
    ),
    'polygon_lasso': (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        'stroke="{color}" stroke-width="1.95" stroke-linecap="round" stroke-linejoin="round">'
        '<ellipse cx="12" cy="10.2" rx="7.2" ry="5.5"/>'
        '<circle cx="9.2" cy="15.3" r="1.4"/>'
        '<path d="M9.6 16.7c0.7 1.7 0.2 3.1-1.3 3.7"/>'
        '</svg>'
    ),
    'rectangle': (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        'stroke="{color}" stroke-width="1.95" stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="4.5" y="5.5" width="15" height="13" rx="1.2"/>'
        '</svg>'
    ),
    'ellipse': (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        'stroke="{color}" stroke-width="1.95" stroke-linecap="round" stroke-linejoin="round">'
        '<ellipse cx="12" cy="12" rx="7.8" ry="5.6"/>'
        '</svg>'
    ),
    'magic_wand': (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        'stroke="{color}" stroke-width="1.95" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M4.2 19.8L15.4 8.6"/>'
        '<path d="M13.2 6.4L17.6 10.8"/>'
        '<path d="M17.5 3.5V6.3"/><path d="M16.1 4.9H18.9"/>'
        '<path d="M9.5 4.2V6.6"/><path d="M8.3 5.4H10.7"/>'
        '<path d="M18.6 13.8V16.6"/><path d="M17.2 15.2H20.0"/>'
        '</svg>'
    ),
    'crop': (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        'stroke="{color}" stroke-width="1.95" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M7 3v12.5a1.5 1.5 0 0 0 1.5 1.5H21"/>'
        '<path d="M17 21V8.5A1.5 1.5 0 0 0 15.5 7H3"/>'
        '</svg>'
    ),
    'angle': (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        'stroke="{color}" stroke-width="1.95" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M19.5 18.5H4.5L15.5 5.5"/>'
        '<path d="M11.0 18.5a6.5 6.5 0 0 0-2.0-4.6"/>'
        '</svg>'
    ),
    'counter': (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        'stroke="{color}" stroke-width="1.95" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="7.5" cy="8.0" r="2.5"/>'
        '<circle cx="15.8" cy="7.2" r="2.5"/>'
        '<circle cx="9.2" cy="16.5" r="2.5"/>'
        '<path d="M14.2 16.5h6.2"/><path d="M17.3 13.4v6.2"/>'
        '</svg>'
    ),
    'text': (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        'stroke="{color}" stroke-width="1.95" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M5.5 7.5V5.5h13v2"/>'
        '<path d="M12 5.5v13"/>'
        '<path d="M8.8 18.5h6.4"/>'
        '</svg>'
    ),
    'brush': (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        'stroke="{color}" stroke-width="1.95" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M18.2 3.8a2.1 2.1 0 0 1 3.0 3.0L11.5 16.5l-3.4 0.7 0.7-3.4 9.4-10.0z"/>'
        '<path d="M4.0 20.0c1.9 0 3.3-0.9 3.6-2.5 0.2-1.0-0.6-1.9-1.6-1.9-1.2 0-1.9 1.0-1.9 2.2 0 0.9-0.3 1.7-1.1 2.2h1.0z"/>'
        '</svg>'
    ),
    'eyedropper': (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        'stroke="{color}" stroke-width="1.95" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M19.2 4.8a2.1 2.1 0 0 0-3.0 0l-2.6 2.6-1.3-1.3-1.4 1.4 1.3 1.3L4.5 16.5V19.5h3.0l7.7-7.7 '
        '1.3 1.3 1.4-1.4-1.3-1.3 2.6-2.6a2.1 2.1 0 0 0 0-3.0z"/>'
        '</svg>'
    ),
    'folder_open': (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        'stroke="{color}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M3.5 6.5a2 2 0 0 1 2-2h4.2l2.1 2.2h6.7a2 2 0 0 1 2 2v8.8a2 2 0 0 1-2 2h-13a2 2 0 0 1-2-2z"/>'
        '<path d="M3.5 10.2h17"/>'
        '</svg>'
    ),
    'settings_gear': (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        'stroke="{color}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="3.1"/>'
        '<path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06'
        'a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09'
        'a1.65 1.65 0 0 0-1-1.51 1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06'
        'a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09'
        'a1.65 1.65 0 0 0 1.51-1 1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06'
        'a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09'
        'a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06'
        'a1.65 1.65 0 0 0-.33 1.82V9c.26.6.85 1 1.51 1H21a2 2 0 1 1 0 4h-.09'
        'a1.65 1.65 0 0 0-1.51 1z"/>'
        '</svg>'
    ),
    'theme_auto': (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        'stroke="{color}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="8.2"/>'
        '<path d="M12 3.8a8.2 8.2 0 0 1 0 16.4Z" fill="{color}" stroke="none"/>'
        '</svg>'
    ),
    'magnifier': (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        'stroke="{color}" stroke-width="1.95" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="10.5" cy="10.5" r="6.5"/><path d="M15.5 15.5L21 21"/>'
        '<path d="M10.5 7.5v6"/><path d="M7.5 10.5h6"/>'
        '</svg>'
    ),
    'link_views': (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        'stroke="{color}" stroke-width="1.95" stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="3" y="4" width="7.5" height="7.5" rx="1"/>'
        '<rect x="13.5" y="4" width="7.5" height="7.5" rx="1"/>'
        '<rect x="3" y="13.5" width="7.5" height="7.5" rx="1"/>'
        '<rect x="13.5" y="13.5" width="7.5" height="7.5" rx="1"/>'
        '</svg>'
    ),
    'more': (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="{color}">'
        '<circle cx="5" cy="12" r="2.2"/><circle cx="12" cy="12" r="2.2"/><circle cx="19" cy="12" r="2.2"/>'
        '</svg>'
    ),
    'kymograph': (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        'stroke="{color}" stroke-width="1.95" stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="3" y="3" width="18" height="18" rx="2"/>'
        '<path d="M6 17L12 11L18 7"/><path d="M6 12L11 8"/>'
        '</svg>'
    ),
    'colocalization': (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        'stroke="{color}" stroke-width="1.95" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="9.5" cy="12" r="5.5"/><circle cx="14.5" cy="12" r="5.5"/>'
        '</svg>'
    ),
    'lock': (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        'stroke="{color}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="5" y="11" width="14" height="9" rx="2"/>'
        '<path d="M8 11V7a4 4 0 0 1 8 0v4"/>'
        '</svg>'
    ),
    'link': (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        'stroke="{color}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M10 13a5 5 0 0 0 7.07 0l2.83-2.83a5 5 0 0 0-7.07-7.07L11 4.93"/>'
        '<path d="M14 11a5 5 0 0 0-7.07 0L4.1 13.83a5 5 0 1 0 7.07 7.07L13 19.07"/>'
        '</svg>'
    ),
    'pin': (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        'stroke="{color}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M9 4h6l-1 5 3 3v2H7v-2l3-3-1-5z"/>'
        '<path d="M12 14v7"/>'
        '</svg>'
    ),
    'sliders': (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        'stroke="{color}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M4 6h16"/><circle cx="9" cy="6" r="2" fill="{color}"/>'
        '<path d="M4 12h16"/><circle cx="15" cy="12" r="2" fill="{color}"/>'
        '<path d="M4 18h16"/><circle cx="11" cy="18" r="2" fill="{color}"/>'
        '</svg>'
    ),
    'fullscreen': (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        'stroke="{color}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M4 9V4h5"/><path d="M20 9V4h-5"/>'
        '<path d="M4 15v5h5"/><path d="M20 15v5h-5"/>'
        '</svg>'
    ),
    'close': (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        'stroke="{color}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M6 6l12 12"/><path d="M18 6l-12 12"/>'
        '</svg>'
    ),
}

# 5x5 right triangle positioned exactly 4 px from right and 4 px from bottom inside a 14x14 hit box.
_CORNER_TRIANGLE_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 14 14">'
    '<polygon points="10,5 10,10 5,10" fill="{color}"/>'
    '</svg>'
)


def _svg_for_name(name: str, color: str) -> str:
    if name in _CUSTOM_SVGS:
        return _CUSTOM_SVGS[name].format(color=color)
    return get_colorized_svg(get_icon_path(name), color)


def _render_pixmap(svg: str, size: int, scale: int) -> QPixmap:
    renderer = QSvgRenderer(QByteArray(svg.encode('utf-8')))
    pixmap = QPixmap(size * scale, size * scale)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    try:
        renderer.render(painter)
    finally:
        painter.end()
    return pixmap


def _render_svg_icon(svg: str, size: int) -> QIcon:
    # A Python QIconEngine can be called back during a deferred PySide6
    # repaint after its wrapper was collected. Give Qt only native pixmaps.
    icon = QIcon()
    for scale in (1, 2, 3):
        icon.addPixmap(_render_pixmap(svg, size, scale))
    return icon


def _blended_hex(color: str, bg: str, weight: float = 0.45) -> str:
    """Return a solid #RRGGBB hex color compatible with SVG Tiny 1.2 (Qt5 & Qt6 QSvgRenderer)."""
    fg_c = QColor(color)
    bg_c = QColor(bg)
    if not fg_c.isValid() or not bg_c.isValid():
        return color
    w = max(0.0, min(1.0, float(weight)))
    r = int(round(fg_c.red() * w + bg_c.red() * (1.0 - w)))
    g = int(round(fg_c.green() * w + bg_c.green() * (1.0 - w)))
    b = int(round(fg_c.blue() * w + bg_c.blue() * (1.0 - w)))
    return f'#{r:02x}{g:02x}{b:02x}'


def tool_icon(name: str, color: str, size: int) -> QIcon:
    return _render_svg_icon(_svg_for_name(name, color), size)


def stateful_tool_icon(
    name: str,
    color: str,
    checked_color: str,
    size: int,
    disabled_color: str | None = None,
    panel_bg: str = '#202124',
) -> QIcon:
    """Native multi-state QIcon (normal, checked, disabled) with zero Python paintEvent."""
    off_svg = _svg_for_name(name, color)
    on_svg = _svg_for_name(name, checked_color)
    dis_hex = disabled_color or _blended_hex(color, panel_bg, 0.45)
    dis_svg = _svg_for_name(name, dis_hex)
    icon = QIcon()
    for scale in (1, 2, 3):
        pm_off = _render_pixmap(off_svg, size, scale)
        pm_on = _render_pixmap(on_svg, size, scale)
        pm_dis = _render_pixmap(dis_svg, size, scale)
        icon.addPixmap(pm_off, QIcon.Mode.Normal, QIcon.State.Off)
        icon.addPixmap(pm_on, QIcon.Mode.Normal, QIcon.State.On)
        icon.addPixmap(pm_off, QIcon.Mode.Active, QIcon.State.Off)
        icon.addPixmap(pm_on, QIcon.Mode.Active, QIcon.State.On)
        icon.addPixmap(pm_dis, QIcon.Mode.Disabled, QIcon.State.Off)
        icon.addPixmap(pm_dis, QIcon.Mode.Disabled, QIcon.State.On)
    return icon


def corner_badge_icon(color: str, size: int = 14, *, disabled_color: str | None = None, panel_bg: str = '#202124') -> QIcon:
    """Native QIcon for the 5x5 bottom-right subtool triangle inside a 14x14 corner hit zone."""
    svg = _CORNER_TRIANGLE_SVG.format(color=color)
    dis_hex = disabled_color or _blended_hex(color, panel_bg, 0.42)
    dis_svg = _CORNER_TRIANGLE_SVG.format(color=dis_hex)
    icon = QIcon()
    for scale in (1, 2, 3):
        icon.addPixmap(_render_pixmap(svg, size, scale), QIcon.Mode.Normal, QIcon.State.Off)
        icon.addPixmap(_render_pixmap(dis_svg, size, scale), QIcon.Mode.Disabled, QIcon.State.Off)
    return icon
