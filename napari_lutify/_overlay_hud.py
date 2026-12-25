"""High-DPI Qt QPainter canvas overlay renderer for Overlay Studio (PyQt5, PyQt6, PySide6)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
from qtpy.QtCore import QPointF, QRectF, Qt
from qtpy.QtGui import (
    QColor, QFont, QFontMetricsF, QPainter, QPainterPath, QPen,
)
from qtpy.QtWidgets import QWidget

from ._overlay_style import (
    OverlayConfig,
    ResolvedBarMetrics,
    ScaleBarComputation,
    ScaleBarStyle,
    anchor_box_in_tile,
    format_length_value_and_unit,
    system_ui_font_family,
)


def _qcolor(hex_str: str, opacity: float = 1.0) -> QColor:
    c = QColor(hex_str)
    if not c.isValid():
        c = QColor('#FFFFFF')
    c.setAlphaF(float(np.clip(opacity, 0.0, 1.0)))
    return c


def _qfont(family: str, pixel_size: float, weight_name: str = 'Regular', letter_spacing: float = 0.0) -> QFont:
    font = QFont(family or system_ui_font_family())
    font.setPixelSize(max(6, int(round(pixel_size))))
    w_map = {
        'Light': QFont.Weight.Light,
        'Regular': QFont.Weight.Normal,
        'Medium': QFont.Weight.Medium,
        'Bold': QFont.Weight.Bold,
    }
    font.setWeight(w_map.get(weight_name, QFont.Weight.Normal))
    if abs(float(letter_spacing)) > 0.01:
        font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, float(letter_spacing))
    return font


def _draw_outlined_text(
    painter: QPainter,
    x: float,
    baseline_y: float,
    text: str,
    font: QFont,
    color: QColor,
    *,
    outline: bool = True,
    outline_color: QColor | None = None,
    shadow: bool = False,
):
    if not text:
        return
    painter.setFont(font)
    if shadow:
        sc = QColor(0, 0, 0, int(round(135 * color.alphaF())))
        painter.setPen(sc)
        painter.drawText(QPointF(x + 1.0, baseline_y + 1.2), text)
    if outline:
        oc = outline_color or QColor(0, 0, 0, int(round(150 * color.alphaF())))
        painter.setPen(oc)
        for dx, dy in ((-0.9, 0.0), (0.9, 0.0), (0.0, -0.9), (0.0, 0.9)):
            painter.drawText(QPointF(x + dx, baseline_y + dy), text)
    painter.setPen(color)
    painter.drawText(QPointF(x, baseline_y), text)


def _measure_value_unit(
    val_text: str,
    unit_text: str,
    val_font: QFont,
    unit_font: QFont,
) -> tuple[float, float, float, float, float, float]:
    """Return (total_w, total_h, ascent, descent, val_w, space_w) with exact glyph metrics including µ."""
    fm_v = QFontMetricsF(val_font)
    fm_u = QFontMetricsF(unit_font)
    ascent = max(fm_v.ascent(), fm_u.ascent())
    # Explicitly account for 'µ' descender so label never collides with bar!
    descent = max(fm_v.descent(), fm_u.descent(), fm_u.tightBoundingRect('µ').bottom() if 'µ' in unit_text else 0.0)
    val_w = fm_v.horizontalAdvance(val_text) if val_text else 0.0
    space_w = fm_v.horizontalAdvance(' ') * 0.85 if (val_text and unit_text) else 0.0
    unit_w = fm_u.horizontalAdvance(unit_text) if unit_text else 0.0
    total_w = val_w + space_w + unit_w
    total_h = ascent + max(descent, 1.0)
    return total_w, total_h, ascent, max(descent, 1.0), val_w, space_w


# ---------------------------------------------------------------------------
# Public Handle Objects (100% compatible with legacy `overlay.bars[i].text.text`)
# ---------------------------------------------------------------------------

@dataclass
class _TextProxy:
    text: str


@dataclass
class ScaleBarHandle:
    tile_key: object
    tile_rect: tuple[float, float, float, float]
    rect: QRectF
    bar_rect: QRectF
    comp: ScaleBarComputation
    metrics: ResolvedBarMetrics
    bar_color: str
    label_color: str
    text: _TextProxy = field(init=False)

    def __post_init__(self):
        # Preserve `.text.text` contract for regression tests & callers
        self.text = _TextProxy(self.comp.display_text or self.comp.full_label)


@dataclass
class ChannelLabelHandle:
    tile_key: object
    layer: object | None
    original_key: str
    display_name: str
    color: str
    rect: QRectF
    tile_rect: tuple[float, float, float, float]


@dataclass
class HoverInfoData:
    cursor_pos: QPointF
    coord_lines: list[tuple[str, str]]      # [('X', '125.4 µm'), ('Y', '86.2 µm')]
    channel_rows: list[tuple[str, str, str]]  # [(hex_color, ch_name, formatted_value)]


@dataclass
class MeasurementHUDItem:
    label: str
    pos: QPointF
    angle: float = 0.0
    color: str = '#FFFFFF'
    selected: bool = False
    is_roi_badge: bool = False
    start: QPointF | None = None
    end: QPointF | None = None
    endpoint_style: str = 'ticks'


# ---------------------------------------------------------------------------
# Shared QPainter Scale Bar Renderer (Live Canvas + Overlay Studio Preview)
# ---------------------------------------------------------------------------

def draw_scale_bar_qpainter(
    painter: QPainter,
    tile_rect: tuple[float, float, float, float],
    comp: ScaleBarComputation,
    metrics: ResolvedBarMetrics,
    style: ScaleBarStyle,
    bar_hex: str,
    label_hex: str,
    *,
    tile_key=None,
    override_offset_frac: tuple[float, float] | None = None,
) -> ScaleBarHandle:
    """Paint one publication-grade Scale Bar into `painter` and return its hit-test handle."""
    vertical = style.orientation == 'vertical'
    bar_t = max(0.5, float(metrics.bar_thickness_px))
    bar_len = max(1.0, float(comp.bar_px))
    has_ticks = bool(style.end_ticks or style.style in ('classic', 'scientific'))
    tick_h = max(bar_t + 2.0, float(metrics.tick_height_px)) if has_ticks else bar_t
    tick_t = max(1.0, float(metrics.tick_thickness_px))

    bar_w = bar_t if vertical else bar_len
    bar_h = bar_len if vertical else tick_h

    val_font = _qfont(style.font_family, metrics.font_size_px, style.font_weight, style.letter_spacing)
    unit_font = _qfont(style.font_family, metrics.unit_font_size_px, style.font_weight, style.letter_spacing)

    has_text = bool(comp.display_text)
    is_scientific = (style.style == 'scientific') and has_text and not vertical

    if has_text:
        if is_scientific:
            half_val, _ = format_length_value_and_unit(
                comp.length_um * 0.5, unit_mode=style.unit_mode,
                decimal_places=style.decimal_places, pixel_length=comp.bar_px * 0.5,
            )
            fm_v = QFontMetricsF(val_font)
            fm_u = QFontMetricsF(unit_font)
            ascent = max(fm_v.ascent(), fm_u.ascent())
            descent = max(fm_v.descent(), fm_u.descent(), 1.5)
            end_lbl_w = fm_v.horizontalAdvance(comp.display_value) + (
                fm_v.horizontalAdvance(' ') * 0.8 + fm_u.horizontalAdvance(comp.display_unit) if comp.display_unit else 0.0
            )
            lbl_w = max(bar_w, bar_w + end_lbl_w * 0.5 + fm_v.horizontalAdvance('0') * 0.5)
            lbl_h = ascent + descent
            val_w = space_w = 0.0
        else:
            lbl_w, lbl_h, ascent, descent, val_w, space_w = _measure_value_unit(
                comp.display_value, comp.display_unit, val_font, unit_font,
            )
    else:
        lbl_w = lbl_h = ascent = descent = val_w = space_w = 0.0

    gap = float(metrics.label_gap_px) if has_text else 0.0
    lpos = metrics.effective_label_position

    # Compute tight content bounding box for (Bar + Label)
    if not has_text:
        content_w, content_h = bar_w, bar_h
    elif lpos in ('above', 'below'):
        content_w = max(bar_w, lbl_w)
        content_h = bar_h + gap + lbl_h
    else:  # 'left' | 'right'
        content_w = bar_w + gap + lbl_w
        content_h = max(bar_h, lbl_h)

    pad_x = float(style.bg_padding_x) if style.bg_enabled else 2.0
    pad_y = float(style.bg_padding_y) if style.bg_enabled else 2.0
    box_w = content_w + 2.0 * pad_x
    box_h = content_h + 2.0 * pad_y

    off = override_offset_frac if override_offset_frac is not None else style.custom_offset_frac
    bx, by = anchor_box_in_tile(
        tile_rect, box_w, box_h, style.position,
        metrics.margin_x_px, metrics.margin_y_px, off,
    )
    outer_rect = QRectF(bx, by, box_w, box_h)

    # 1. Background pill (Contrast / user-enabled background)
    if style.bg_enabled:
        painter.save()
        bg_c = _qcolor(style.bg_color, style.bg_opacity)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(bg_c)
        painter.drawRoundedRect(outer_rect, float(style.bg_radius), float(style.bg_radius))
        painter.restore()

    cx0 = bx + pad_x
    cy0 = by + pad_y

    # 2. Compute exact Bar & Label coordinates (guaranteeing zero overlap!)
    align = str(style.label_alignment).lower()
    if not has_text:
        bar_x = cx0
        bar_y = cy0
        lbl_x = lbl_baseline_y = 0.0
    elif lpos == 'above':
        bar_x = cx0 + (content_w - bar_w) / 2.0
        bar_y = cy0 + lbl_h + gap
        if align == 'left':
            lbl_x = bar_x
        elif align == 'right':
            lbl_x = bar_x + bar_w - lbl_w
        else:
            lbl_x = cx0 + (content_w - lbl_w) / 2.0
        lbl_baseline_y = cy0 + ascent
    elif lpos == 'below':
        bar_x = cx0 + (content_w - bar_w) / 2.0
        bar_y = cy0
        if align == 'left':
            lbl_x = bar_x
        elif align == 'right':
            lbl_x = bar_x + bar_w - lbl_w
        else:
            lbl_x = cx0 + (content_w - lbl_w) / 2.0
        lbl_baseline_y = cy0 + bar_h + gap + ascent
    elif lpos == 'left':
        lbl_x = cx0
        bar_x = cx0 + lbl_w + gap
        bar_y = cy0 + (content_h - bar_h) / 2.0
        lbl_baseline_y = cy0 + (content_h - lbl_h) / 2.0 + ascent
    else:  # 'right' (Compact)
        bar_x = cx0
        bar_y = cy0 + (content_h - bar_h) / 2.0
        lbl_x = cx0 + bar_w + gap
        lbl_baseline_y = cy0 + (content_h - lbl_h) / 2.0 + ascent

    bar_center_y = bar_y + bar_h / 2.0
    bar_center_x = bar_x + bar_w / 2.0
    bar_rect = (
        QRectF(bar_center_x - bar_t / 2.0, bar_y, bar_t, bar_len)
        if vertical
        else QRectF(bar_x, bar_center_y - bar_t / 2.0, bar_len, bar_t)
    )

    bar_color = _qcolor(bar_hex, style.bar_opacity)
    lbl_color = _qcolor(label_hex, style.label_opacity)
    draw_bar_outline = (
        style.outline_mode == 'on'
        or (style.outline_mode == 'auto' and not style.bg_enabled and style.outline_width > 0)
    )
    outline_c = _qcolor(style.outline_color, style.outline_opacity * style.bar_opacity)

    # 3. Draw Bar (solid crisp rectangle or rounded cap + optional shadow/outline + end/mid ticks)
    painter.save()
    radius = (bar_t / 2.0) if style.line_cap == 'round' else 0.0

    if style.shadow_enabled:
        sh_c = QColor(0, 0, 0, int(round(115 * style.bar_opacity)))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(sh_c)
        sh_rect = bar_rect.translated(1.0, 1.5)
        if radius > 0:
            painter.drawRoundedRect(sh_rect, radius, radius)
        else:
            painter.drawRect(sh_rect)

    if draw_bar_outline:
        ow = max(0.5, float(style.outline_width))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(outline_c)
        out_r = bar_rect.adjusted(-ow, -ow, ow, ow)
        if radius > 0:
            painter.drawRoundedRect(out_r, radius + ow, radius + ow)
        else:
            painter.drawRect(out_r)

    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(bar_color)
    if radius > 0:
        painter.drawRoundedRect(bar_rect, radius, radius)
    else:
        painter.drawRect(bar_rect)

    # End ticks (Classic & Scientific) + Mid tick (Scientific)
    if has_ticks:
        tick_rects: list[QRectF] = []
        if vertical:
            tick_rects.append(QRectF(bar_center_x - tick_h / 2.0, bar_y, tick_h, tick_t))
            tick_rects.append(QRectF(bar_center_x - tick_h / 2.0, bar_y + bar_len - tick_t, tick_h, tick_t))
            if is_scientific:
                tick_rects.append(QRectF(bar_center_x - tick_h * 0.42, bar_y + bar_len / 2.0 - tick_t / 2.0, tick_h * 0.84, tick_t))
        else:
            tick_rects.append(QRectF(bar_x, bar_center_y - tick_h / 2.0, tick_t, tick_h))
            tick_rects.append(QRectF(bar_x + bar_len - tick_t, bar_center_y - tick_h / 2.0, tick_t, tick_h))
            if is_scientific:
                tick_rects.append(QRectF(bar_x + bar_len / 2.0 - tick_t / 2.0, bar_center_y - tick_h * 0.42, tick_t, tick_h * 0.84))
        if draw_bar_outline:
            ow = max(0.5, float(style.outline_width))
            painter.setBrush(outline_c)
            for tr in tick_rects:
                painter.drawRect(tr.adjusted(-ow, -ow, ow, ow))
        painter.setBrush(bar_color)
        for tr in tick_rects:
            painter.drawRect(tr)
    painter.restore()

    # 4. Draw Label (Value + Unit on exact shared baseline, or Scientific 0 — half — full)
    if has_text:
        painter.save()
        txt_outline = bool(style.text_outline) and not style.bg_enabled
        txt_out_c = _qcolor(style.outline_color, style.outline_opacity * style.label_opacity)
        if is_scientific:
            fm_v = QFontMetricsF(val_font)
            fm_u = QFontMetricsF(unit_font)
            half_val, _ = format_length_value_and_unit(
                comp.length_um * 0.5, unit_mode=style.unit_mode,
                decimal_places=style.decimal_places, pixel_length=comp.bar_px * 0.5,
            )
            # '0' centered on left tick
            w0 = fm_v.horizontalAdvance('0')
            _draw_outlined_text(
                painter, bar_x - w0 / 2.0, lbl_baseline_y, '0', val_font, lbl_color,
                outline=txt_outline, outline_color=txt_out_c, shadow=style.shadow_enabled,
            )
            # Midpoint value centered on middle tick
            wm = fm_v.horizontalAdvance(half_val)
            _draw_outlined_text(
                painter, bar_x + bar_len / 2.0 - wm / 2.0, lbl_baseline_y, half_val, val_font, lbl_color,
                outline=txt_outline, outline_color=txt_out_c, shadow=style.shadow_enabled,
            )
            # Right value + unit centered on right tick
            wv = fm_v.horizontalAdvance(comp.display_value)
            sp = fm_v.horizontalAdvance(' ') * 0.8 if (comp.display_value and comp.display_unit) else 0.0
            wu = fm_u.horizontalAdvance(comp.display_unit) if comp.display_unit else 0.0
            rx = min(outer_rect.right() - pad_x - (wv + sp + wu), bar_x + bar_len - wv / 2.0)
            if comp.display_value:
                _draw_outlined_text(
                    painter, rx, lbl_baseline_y, comp.display_value, val_font, lbl_color,
                    outline=txt_outline, outline_color=txt_out_c, shadow=style.shadow_enabled,
                )
            if comp.display_unit:
                _draw_outlined_text(
                    painter, rx + wv + sp, lbl_baseline_y, comp.display_unit, unit_font, lbl_color,
                    outline=txt_outline, outline_color=txt_out_c, shadow=style.shadow_enabled,
                )
        else:
            if comp.display_value:
                _draw_outlined_text(
                    painter, lbl_x, lbl_baseline_y, comp.display_value, val_font, lbl_color,
                    outline=txt_outline, outline_color=txt_out_c, shadow=style.shadow_enabled,
                )
            if comp.display_unit:
                _draw_outlined_text(
                    painter, lbl_x + val_w + space_w, lbl_baseline_y, comp.display_unit, unit_font, lbl_color,
                    outline=txt_outline, outline_color=txt_out_c, shadow=style.shadow_enabled,
                )
        painter.restore()

    return ScaleBarHandle(
        tile_key=tile_key,
        tile_rect=tile_rect,
        rect=outer_rect,
        bar_rect=bar_rect,
        comp=comp,
        metrics=metrics,
        bar_color=bar_hex,
        label_color=label_hex,
    )


# ---------------------------------------------------------------------------
# Transparent Canvas HUD Widget (PyQt5 / PyQt6 / PySide6)
# ---------------------------------------------------------------------------

class CanvasOverlayHUD(QWidget):
    """Mouse-passthrough high-DPI Qt overlay rendering Overlay Studio visuals over VisPy."""

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setObjectName('lutifyCanvasOverlayHUD')
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.resize(parent.size())

        self._config: OverlayConfig = OverlayConfig()
        self._scale_bar_specs: list[dict] = []
        self._channel_label_specs: list[dict] = []
        self._grid_specs: list[dict] = []
        self._crosshair_specs: list[dict] = []
        self._timestamp_text: str = ''
        self._frame_counter_text: str = ''
        self._primary_tile_rect: tuple[float, float, float, float] | None = None
        self._measurement_items: list[MeasurementHUDItem] = []
        self._snap_guides: list[tuple[QPointF, QPointF]] = []
        self._hover_hud: HoverInfoData | None = None

        # Populated after layout/paint for exact hit-testing & tests
        self.bar_handles: list[ScaleBarHandle] = []
        self.channel_handles: list[ChannelLabelHandle] = []

    @property
    def hover_info(self) -> HoverInfoData | None:
        return self._hover_hud

    def set_hover_info(self, info: HoverInfoData | None):
        self._hover_hud = info
        self.update()

    def set_snap_guides(self, guides: list[tuple[QPointF, QPointF]]):
        self._snap_guides = list(guides)
        self.update()

    def set_scene_state(
        self,
        config: OverlayConfig,
        *,
        scale_bar_specs: list[dict],
        channel_label_specs: list[dict],
        grid_specs: list[dict],
        crosshair_specs: list[dict],
        timestamp_text: str = '',
        frame_counter_text: str = '',
        primary_tile_rect: tuple[float, float, float, float] | None = None,
        measurement_items: list[MeasurementHUDItem] | None = None,
    ) -> list[ScaleBarHandle]:
        """Update render queue and synchronously compute hit handles for tests & mouse events."""
        self._config = config
        self._scale_bar_specs = list(scale_bar_specs)
        self._channel_label_specs = list(channel_label_specs)
        self._grid_specs = list(grid_specs)
        self._crosshair_specs = list(crosshair_specs)
        self._timestamp_text = timestamp_text
        self._frame_counter_text = frame_counter_text
        self._primary_tile_rect = primary_tile_rect
        self._measurement_items = list(measurement_items or ())

        # Pre-compute bar & channel handles synchronously so `overlay.bars` & hit tests are immediately accurate
        self.bar_handles = self._compute_bar_handles()
        self.channel_handles = self._compute_channel_handles()
        self.update()
        return self.bar_handles

    def _compute_bar_handles(self) -> list[ScaleBarHandle]:
        handles = []
        style = self._config.scale_bar
        for spec in self._scale_bar_specs:
            comp: ScaleBarComputation = spec['comp']
            metrics: ResolvedBarMetrics = spec['metrics']
            tile_rect = spec['tile_rect']
            vertical = style.orientation == 'vertical'
            bar_t = max(0.5, float(metrics.bar_thickness_px))
            bar_len = max(4.0, float(comp.bar_px))
            has_ticks = bool(style.end_ticks or style.style in ('classic', 'scientific'))
            tick_h = max(bar_t + 2.0, float(metrics.tick_height_px)) if has_ticks else bar_t
            bar_w = bar_t if vertical else bar_len
            bar_h = bar_len if vertical else tick_h
            val_font = _qfont(style.font_family, metrics.font_size_px, style.font_weight, style.letter_spacing)
            unit_font = _qfont(style.font_family, metrics.unit_font_size_px, style.font_weight, style.letter_spacing)
            has_text = bool(comp.display_text)
            if has_text:
                lbl_w, lbl_h, _, _, _, _ = _measure_value_unit(comp.display_value, comp.display_unit, val_font, unit_font)
            else:
                lbl_w = lbl_h = 0.0
            gap = float(metrics.label_gap_px) if has_text else 0.0
            lpos = metrics.effective_label_position
            if not has_text:
                cw, ch = bar_w, bar_h
            elif lpos in ('above', 'below'):
                cw, ch = max(bar_w, lbl_w), bar_h + gap + lbl_h
            else:
                cw, ch = bar_w + gap + lbl_w, max(bar_h, lbl_h)
            px = float(style.bg_padding_x) if style.bg_enabled else 2.0
            py = float(style.bg_padding_y) if style.bg_enabled else 2.0
            bw, bh = cw + 2 * px, ch + 2 * py
            off = spec.get('override_offset_frac')
            if off is None:
                off = style.custom_offset_frac
            bx, by = anchor_box_in_tile(tile_rect, bw, bh, style.position, metrics.margin_x_px, metrics.margin_y_px, off)
            handles.append(ScaleBarHandle(
                tile_key=spec['tile_key'],
                tile_rect=tile_rect,
                rect=QRectF(bx, by, bw, bh),
                bar_rect=QRectF(bx + px, by + py, bar_w, bar_h),
                comp=comp,
                metrics=metrics,
                bar_color=spec['bar_color'],
                label_color=spec['label_color'],
            ))
        return handles

    def _compute_channel_handles(self) -> list[ChannelLabelHandle]:
        handles = []
        cstyle = self._config.channel_labels
        if not cstyle.visible:
            return handles
        font = _qfont(cstyle.font_family, cstyle.font_size, cstyle.font_weight)
        fm = QFontMetricsF(font)
        for spec in self._channel_label_specs:
            text = spec['display_name']
            if not text:
                continue
            tw = fm.horizontalAdvance(text)
            th = fm.ascent() + fm.descent()
            pad_x = 6.0 if cstyle.bg_enabled else 2.0
            pad_y = 3.0 if cstyle.bg_enabled else 1.0
            bw, bh = tw + 2 * pad_x, th + 2 * pad_y
            left, top, right, bottom = spec['tile_rect']
            if cstyle.placement == 'outside':
                x = left + 2.0
                y = max(2.0, top - bh - 4.0)
            else:
                x, y = anchor_box_in_tile(
                    spec['tile_rect'], bw, bh, cstyle.position, cstyle.margin_x, cstyle.margin_y,
                )
            handles.append(ChannelLabelHandle(
                tile_key=spec['tile_key'],
                layer=spec.get('layer'),
                original_key=spec['original_key'],
                display_name=text,
                color=spec['color'],
                rect=QRectF(x, y, bw, bh),
                tile_rect=spec['tile_rect'],
            ))
        return handles

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        try:
            self._paint_grids(painter)
            self._paint_crosshairs(painter)
            self._paint_measurement_items(painter)
            self._paint_channel_labels(painter)
            self._paint_scale_bars(painter)
            self._paint_corner_badges(painter)
            self._paint_snap_guides(painter)
            self._paint_hover_hud(painter)
        finally:
            painter.end()

    def _paint_grids(self, painter: QPainter):
        gstyle = self._config.grid
        if not gstyle.visible or not self._grid_specs:
            return
        pen = QPen(_qcolor(gstyle.color, gstyle.opacity), max(0.5, float(gstyle.line_width)))
        for spec in self._grid_specs:
            left, top, right, bottom = spec['tile_rect']
            step_x = float(spec.get('step_x_px', 0.0))
            step_y = float(spec.get('step_y_px', 0.0))
            if step_x < 6.0 or step_y < 6.0:
                continue
            painter.save()
            painter.setClipRect(QRectF(left, top, right - left, bottom - top))
            painter.setPen(pen)
            ox = float(spec.get('origin_x', left))
            oy = float(spec.get('origin_y', top))
            x0 = ox + math.ceil((left - ox) / step_x) * step_x
            x = x0
            n = 0
            while x <= right and n < 200:
                painter.drawLine(QPointF(x, top), QPointF(x, bottom))
                x += step_x
                n += 1
            y0 = oy + math.ceil((top - oy) / step_y) * step_y
            y = y0
            n = 0
            while y <= bottom and n < 200:
                painter.drawLine(QPointF(left, y), QPointF(right, y))
                y += step_y
                n += 1
            painter.restore()

    def _paint_crosshairs(self, painter: QPainter):
        xstyle = self._config.crosshair
        if not xstyle.visible or not self._crosshair_specs:
            return
        pen = QPen(_qcolor(xstyle.color, xstyle.opacity), max(0.5, float(xstyle.line_width)))
        if xstyle.line_style == 'dashed':
            pen.setStyle(Qt.PenStyle.DashLine)
        for spec in self._crosshair_specs:
            left, top, right, bottom = spec['tile_rect']
            cx, cy = spec['center']
            painter.save()
            painter.setClipRect(QRectF(left, top, right - left, bottom - top))
            painter.setPen(pen)
            painter.drawLine(QPointF(left, cy), QPointF(right, cy))
            painter.drawLine(QPointF(cx, top), QPointF(cx, bottom))
            painter.restore()

    def _paint_scale_bars(self, painter: QPainter):
        style = self._config.scale_bar
        if not style.visible or not self._scale_bar_specs:
            self.bar_handles = []
            return
        new_handles = []
        for spec in self._scale_bar_specs:
            handle = draw_scale_bar_qpainter(
                painter,
                spec['tile_rect'],
                spec['comp'],
                spec['metrics'],
                style,
                spec['bar_color'],
                spec['label_color'],
                tile_key=spec['tile_key'],
                override_offset_frac=spec.get('override_offset_frac'),
            )
            new_handles.append(handle)
        self.bar_handles = new_handles

    def _paint_channel_labels(self, painter: QPainter):
        cstyle = self._config.channel_labels
        if not cstyle.visible or not self.channel_handles:
            return
        font = _qfont(cstyle.font_family, cstyle.font_size, cstyle.font_weight)
        fm = QFontMetricsF(font)
        pad_x = 6.0 if cstyle.bg_enabled else 2.0
        pad_y = 3.0 if cstyle.bg_enabled else 1.0
        for h in self.channel_handles:
            painter.save()
            if cstyle.bg_enabled:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(_qcolor(cstyle.bg_color, cstyle.bg_opacity))
                painter.drawRoundedRect(h.rect, 4.0, 4.0)
            col = _qcolor(h.color, cstyle.opacity)
            _draw_outlined_text(
                painter,
                h.rect.left() + pad_x,
                h.rect.top() + pad_y + fm.ascent(),
                h.display_name,
                font,
                col,
                outline=bool(cstyle.text_outline) and not cstyle.bg_enabled,
            )
            painter.restore()

    def _paint_corner_badges(self, painter: QPainter):
        tile_rect = self._primary_tile_rect
        if tile_rect is None:
            return
        # Timestamp
        tstyle = self._config.timestamp
        if tstyle.visible and self._timestamp_text:
            self._paint_text_badge(
                painter, tile_rect, self._timestamp_text,
                font=_qfont(tstyle.font_family, tstyle.font_size, tstyle.font_weight),
                color=_qcolor(tstyle.color, tstyle.opacity),
                position=tstyle.position, margin_x=tstyle.margin_x, margin_y=tstyle.margin_y,
                bg_enabled=tstyle.bg_enabled, bg_opacity=tstyle.bg_opacity,
            )
        # Frame Counter
        fstyle = self._config.frame_counter
        if fstyle.visible and self._frame_counter_text:
            self._paint_text_badge(
                painter, tile_rect, self._frame_counter_text,
                font=_qfont(fstyle.font_family, fstyle.font_size, fstyle.font_weight),
                color=_qcolor(fstyle.color, fstyle.opacity),
                position=fstyle.position, margin_x=fstyle.margin_x, margin_y=fstyle.margin_y,
                bg_enabled=fstyle.bg_enabled, bg_opacity=fstyle.bg_opacity,
            )
        # Watermark
        wstyle = self._config.watermark
        if wstyle.visible and wstyle.text.strip():
            self._paint_text_badge(
                painter, tile_rect, wstyle.text.strip(),
                font=_qfont(wstyle.font_family, wstyle.font_size, 'Regular'),
                color=_qcolor(wstyle.color, wstyle.opacity),
                position=wstyle.position, margin_x=wstyle.margin_x, margin_y=wstyle.margin_y,
                bg_enabled=False, bg_opacity=0.0,
            )

    def _paint_text_badge(
        self,
        painter: QPainter,
        tile_rect: tuple[float, float, float, float],
        text: str,
        *,
        font: QFont,
        color: QColor,
        position: str,
        margin_x: float,
        margin_y: float,
        bg_enabled: bool,
        bg_opacity: float,
    ):
        fm = QFontMetricsF(font)
        tw = fm.horizontalAdvance(text)
        th = fm.ascent() + fm.descent()
        px = 7.0 if bg_enabled else 2.0
        py = 3.0 if bg_enabled else 1.0
        bw, bh = tw + 2 * px, th + 2 * py
        x, y = anchor_box_in_tile(tile_rect, bw, bh, position, margin_x, margin_y)
        painter.save()
        if bg_enabled:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(_qcolor('#000000', bg_opacity))
            painter.drawRoundedRect(QRectF(x, y, bw, bh), 4.0, 4.0)
        _draw_outlined_text(painter, x + px, y + py + fm.ascent(), text, font, color, outline=not bg_enabled)
        painter.restore()

    def _paint_measurement_items(self, painter: QPainter):
        mstyle = self._config.measurement_labels
        rstyle = self._config.roi_appearance
        if not self._measurement_items:
            return
        for item in self._measurement_items:
            if item.is_roi_badge and not rstyle.show_labels:
                continue
            if not item.is_roi_badge and not mstyle.visible:
                continue

            # Optional crisp endpoints for rulers (dots / arrows / engineering)
            if not item.is_roi_badge and item.start is not None and item.end is not None:
                ep = item.endpoint_style
                col = _qcolor('#55BAFF' if item.selected else item.color, 1.0)
                if ep == 'dots':
                    painter.save()
                    painter.setPen(QPen(QColor('#000000'), 1.0))
                    painter.setBrush(col)
                    for pt in (item.start, item.end):
                        painter.drawEllipse(pt, 3.5, 3.5)
                    painter.restore()
                elif ep in ('arrows', 'engineering'):
                    dx = item.end.x() - item.start.x()
                    dy = item.end.y() - item.start.y()
                    dist = math.hypot(dx, dy)
                    if dist > 6.0:
                        ux, uy = dx / dist, dy / dist
                        px, py = -uy, ux
                        painter.save()
                        painter.setPen(QPen(col, max(1.2, float(mstyle.line_width) * 0.85)))
                        for pt, sgn in ((item.start, 1.0), (item.end, -1.0)):
                            # Arrowhead pointing outward toward endpoints
                            tip = pt
                            a1 = QPointF(tip.x() + sgn * ux * 7.5 + px * 3.5, tip.y() + sgn * uy * 7.5 + py * 3.5)
                            a2 = QPointF(tip.x() + sgn * ux * 7.5 - px * 3.5, tip.y() + sgn * uy * 7.5 - py * 3.5)
                            painter.drawLine(tip, a1)
                            painter.drawLine(tip, a2)
                            if ep == 'engineering':
                                e1 = QPointF(tip.x() - px * 6.0, tip.y() - py * 6.0)
                                e2 = QPointF(tip.x() + px * 6.0, tip.y() + py * 6.0)
                                painter.drawLine(e1, e2)
                        painter.restore()

            if not item.label:
                continue
            font = (
                _qfont(mstyle.font_family, rstyle.label_font_size, 'Medium')
                if item.is_roi_badge
                else _qfont(mstyle.font_family, mstyle.font_size, mstyle.font_weight)
            )
            fm = QFontMetricsF(font)
            lines = item.label.splitlines()
            max_w = max((fm.horizontalAdvance(ln) for ln in lines), default=0.0)
            line_h = fm.height()
            total_h = line_h * len(lines)
            use_bg = rstyle.badge_bg if item.is_roi_badge else mstyle.label_bg
            bg_op = rstyle.badge_bg_opacity if item.is_roi_badge else mstyle.label_bg_opacity
            pad_x = 6.0 if use_bg else 2.0
            pad_y = 3.0 if use_bg else 1.0
            bw, bh = max_w + 2 * pad_x, total_h + 2 * pad_y

            painter.save()
            painter.translate(item.pos)
            if not item.is_roi_badge and mstyle.rotate_label_with_line and abs(item.angle) > 0.1:
                ang = item.angle
                if ang > 90.0:
                    ang -= 180.0
                elif ang < -90.0:
                    ang += 180.0
                painter.rotate(ang)
            rect = QRectF(-bw / 2.0, -bh / 2.0, bw, bh)
            if use_bg:
                painter.setPen(QPen(_qcolor('#55BAFF' if item.selected else item.color, 0.45), 0.9))
                painter.setBrush(_qcolor('#14161A', bg_op))
                painter.drawRoundedRect(rect, 4.5, 4.5)
            col = _qcolor('#93D4FF' if item.selected else item.color, 1.0)
            y_cur = rect.top() + pad_y + fm.ascent()
            for ln in lines:
                lx = rect.left() + pad_x + (max_w - fm.horizontalAdvance(ln)) / 2.0
                _draw_outlined_text(painter, lx, y_cur, ln, font, col, outline=not use_bg)
                y_cur += line_h
            painter.restore()

    def _paint_snap_guides(self, painter: QPainter):
        if not self._snap_guides:
            return
        painter.save()
        pen = QPen(QColor('#93D4FF'), 1.0, Qt.PenStyle.DashLine)
        painter.setPen(pen)
        for p0, p1 in self._snap_guides:
            painter.drawLine(p0, p1)
        painter.restore()

    def _paint_hover_hud(self, painter: QPainter):
        info = self._hover_hud
        if info is None or (not info.coord_lines and not info.channel_rows):
            return
        font = _qfont(system_ui_font_family(), 12.0, 'Regular')
        bold_font = _qfont(system_ui_font_family(), 12.0, 'Medium')
        fm = QFontMetricsF(font)
        fm_b = QFontMetricsF(bold_font)
        line_h = max(18.0, fm.height() + 3.0)
        pad_x, pad_y = 11.0, 8.0

        max_left = 0.0
        max_right = 0.0
        for k, v in info.coord_lines:
            max_left = max(max_left, fm.horizontalAdvance(k))
            max_right = max(max_right, fm_b.horizontalAdvance(v))
        for _c, ch, val in info.channel_rows:
            max_left = max(max_left, 14.0 + fm.horizontalAdvance(ch))
            max_right = max(max_right, fm_b.horizontalAdvance(val))

        box_w = max(164.0, pad_x * 2 + max_left + 18.0 + max_right)
        has_div = bool(info.coord_lines and info.channel_rows)
        box_h = pad_y * 2 + (len(info.coord_lines) + len(info.channel_rows)) * line_h + (9.0 if has_div else 0.0)

        # Keep tooltip cleanly inside canvas without sitting underneath cursor
        cx = info.cursor_pos.x() + 18.0
        cy = info.cursor_pos.y() + 18.0
        if cx + box_w > self.width() - 8:
            cx = max(8.0, info.cursor_pos.x() - box_w - 14.0)
        if cy + box_h > self.height() - 8:
            cy = max(8.0, info.cursor_pos.y() - box_h - 14.0)

        rect = QRectF(cx, cy, box_w, box_h)
        painter.save()
        painter.setPen(QPen(QColor('#3F434A'), 1.0))
        painter.setBrush(QColor(32, 33, 36, 232))
        painter.drawRoundedRect(rect, 7.0, 7.0)

        y = rect.top() + pad_y
        for k, v in info.coord_lines:
            by = y + fm.ascent() + 1.0
            painter.setFont(font)
            painter.setPen(QColor('#A5AEBB'))
            painter.drawText(QPointF(rect.left() + pad_x, by), k)
            painter.setFont(bold_font)
            painter.setPen(QColor('#E6E9ED'))
            vw = fm_b.horizontalAdvance(v)
            painter.drawText(QPointF(rect.right() - pad_x - vw, by), v)
            y += line_h

        if has_div:
            y += 4.0
            painter.setPen(QPen(QColor('#3F434A'), 1.0))
            painter.drawLine(QPointF(rect.left() + pad_x, y), QPointF(rect.right() - pad_x, y))
            y += 5.0

        for hex_c, ch, val in info.channel_rows:
            by = y + fm.ascent() + 1.0
            dot_c = QColor(hex_c)
            if not dot_c.isValid():
                dot_c = QColor('#FFFFFF')
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(dot_c)
            painter.drawEllipse(QPointF(rect.left() + pad_x + 4.0, y + line_h / 2.0 - 1.0), 3.5, 3.5)
            painter.setFont(font)
            painter.setPen(QColor('#E6E9ED'))
            painter.drawText(QPointF(rect.left() + pad_x + 14.0, by), ch)
            painter.setFont(bold_font)
            vw = fm_b.horizontalAdvance(val)
            painter.drawText(QPointF(rect.right() - pad_x - vw, by), val)
            y += line_h
        painter.restore()
