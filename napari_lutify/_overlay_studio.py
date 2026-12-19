"""Adobe Illustrator-inspired floating/dockable Overlay Studio & Scale Bar Properties panel."""

from __future__ import annotations

import numpy as np
from qtpy.QtCore import QPointF, QRectF, QSignalBlocker, QSize, Qt, Signal
from qtpy.QtGui import QColor, QFontDatabase, QImage, QKeySequence, QLinearGradient, QPainter, QPen, QPixmap
from qtpy.QtWidgets import (
    QButtonGroup, QCheckBox, QColorDialog, QComboBox, QDoubleSpinBox, QFileDialog,
    QFrame, QGridLayout, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QMenu,
    QMessageBox, QPushButton, QScrollArea, QShortcut, QSizePolicy, QSlider,
    QSpinBox, QToolButton, QVBoxLayout, QWidget,
)

from ._icons import tool_icon
from ._overlay_hud import draw_scale_bar_qpainter
from ._overlay_style import (
    BUILTIN_PRESETS,
    COLOR_MODES,
    DECIMAL_MODES,
    FONT_WEIGHTS,
    LABEL_POSITIONS,
    POSITIONS_9,
    SCALE_BAR_STYLES,
    SIZE_MODES,
    UNIT_MODES,
    VISIBILITY_SCOPES,
    OverlayConfig,
    OverlayConfigHistory,
    choose_scale_bar_length,
    delete_user_preset,
    design_tokens,
    export_preset_file,
    import_preset_file,
    load_user_presets,
    resolve_scale_bar_colors,
    resolve_scale_bar_metrics,
    save_default_overlay_config,
    save_user_preset,
    system_ui_font_family,
)


# ---------------------------------------------------------------------------
# Reusable LUT-Consistent Controls (Double-Click Slider Reset, Color Swatch, 9-Grid)
# ---------------------------------------------------------------------------

class _ResetSlider(QSlider):
    """Horizontal slider where double-clicking resets to its recommended default value."""

    reset_requested = Signal()

    def mouseDoubleClickEvent(self, event):
        self.reset_requested.emit()
        event.accept()


class _SliderFieldRow(QWidget):
    """Label + resettable slider + direct numeric spinbox matching LUT control ergonomics."""

    value_changed = Signal(float)

    def __init__(
        self,
        label: str,
        minimum: float,
        maximum: float,
        default: float,
        *,
        step: float = 1.0,
        decimals: int = 0,
        suffix: str = '',
        tooltip: str = '',
        parent=None,
    ):
        super().__init__(parent)
        self._default = float(default)
        self._scale = 10 ** decimals
        self._min = float(minimum)
        self._max = float(maximum)

        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)

        lbl = QLabel(label)
        lbl.setFixedWidth(90)
        if tooltip:
            lbl.setToolTip(tooltip)
            self.setToolTip(tooltip)
        row.addWidget(lbl)

        self.slider = _ResetSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(int(round(minimum * self._scale)), int(round(maximum * self._scale)))
        self.slider.setSingleStep(max(1, int(round(step * self._scale))))
        self.slider.setToolTip((tooltip + '\n' if tooltip else '') + 'Double-click slider to reset to default.')
        row.addWidget(self.slider, 1)

        self.spin = QDoubleSpinBox()
        self.spin.setRange(minimum, maximum)
        self.spin.setDecimals(decimals)
        self.spin.setSingleStep(step)
        if suffix:
            self.spin.setSuffix(suffix)
        self.spin.setFixedWidth(68)
        self.spin.setFixedHeight(26)
        self.spin.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
        self.spin.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        row.addWidget(self.spin)

        self.slider.valueChanged.connect(self._from_slider)
        self.spin.valueChanged.connect(self._from_spin)
        self.slider.reset_requested.connect(self.reset_default)
        self.set_value(default)

    def _from_slider(self, iv: int):
        val = iv / self._scale
        with QSignalBlocker(self.spin):
            self.spin.setValue(val)
        self.value_changed.emit(val)

    def _from_spin(self, val: float):
        with QSignalBlocker(self.slider):
            self.slider.setValue(int(round(val * self._scale)))
        self.value_changed.emit(val)

    def value(self) -> float:
        return float(self.spin.value())

    def set_value(self, val: float):
        clamped = max(self._min, min(self._max, float(val)))
        with QSignalBlocker(self.slider), QSignalBlocker(self.spin):
            self.spin.setValue(clamped)
            self.slider.setValue(int(round(clamped * self._scale)))

    def reset_default(self):
        self.set_value(self._default)
        self.value_changed.emit(self._default)


class _ColorSwatchButton(QPushButton):
    """Clean color swatch button showing a color square and hex code."""

    color_changed = Signal(str)

    def __init__(self, initial: str = '#FFFFFF', parent=None):
        super().__init__(parent)
        self._color = initial.upper()
        self.setFixedHeight(26)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.clicked.connect(self._pick)
        self._refresh()

    def color(self) -> str:
        return self._color

    def set_color(self, hex_str: str):
        c = QColor(hex_str)
        if c.isValid():
            self._color = c.name().upper()
            self._refresh()

    def _refresh(self):
        pix = QPixmap(14, 14)
        pix.fill(Qt.GlobalColor.transparent)
        p = QPainter(pix)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setBrush(QColor(self._color))
        p.setPen(QColor('#666666'))
        p.drawRoundedRect(1, 1, 12, 12, 2.5, 2.5)
        p.end()
        from qtpy.QtGui import QIcon
        self.setIcon(QIcon(pix))
        self.setIconSize(QSize(14, 14))
        self.setText(f' {self._color}')

    def _pick(self):
        c = QColorDialog.getColor(QColor(self._color), self, 'Choose Color')
        if c.isValid():
            self._color = c.name().upper()
            self._refresh()
            self.color_changed.emit(self._color)


class _NineGridPositionSelector(QWidget):
    """Graphical 3x3 anchor selector for Scale Bar & Overlay placement (§4.3)."""

    position_changed = Signal(str)

    _ARROWS = (
        ('top_left', '↖'), ('top_center', '↑'), ('top_right', '↗'),
        ('middle_left', '←'), ('center', '·'), ('middle_right', '→'),
        ('bottom_left', '↙'), ('bottom_center', '↓'), ('bottom_right', '↘'),
    )

    def __init__(self, parent=None):
        super().__init__(parent)
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(3)
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self._buttons: dict[str, QToolButton] = {}
        for idx, (pos_key, glyph) in enumerate(self._ARROWS):
            btn = QToolButton(self)
            btn.setObjectName('lutifyNineGridCell')
            btn.setText(glyph)
            btn.setCheckable(True)
            btn.setFixedSize(34, 26)
            btn.setToolTip(pos_key.replace('_', ' ').title())
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _c=False, k=pos_key: self.position_changed.emit(k))
            self._group.addButton(btn)
            self._buttons[pos_key] = btn
            grid.addWidget(btn, idx // 3, idx % 3)
        self.set_position('bottom_right')

    def set_position(self, pos_key: str):
        btn = self._buttons.get(pos_key)
        if btn is not None:
            with QSignalBlocker(self._group):
                btn.setChecked(True)


class _CollapsibleSection(QWidget):
    """Accordion section with optional master visibility toggle matching Overlay Studio §11."""

    toggled_enabled = Signal(bool)

    def __init__(self, title: str, *, checkable: bool = True, expanded: bool = False, parent=None):
        super().__init__(parent)
        self.setObjectName('lutifyStudioSection')
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 2, 0, 2)
        root.setSpacing(4)

        hdr = QWidget(self)
        hdr.setObjectName('lutifyStudioSectionHeader')
        h_lay = QHBoxLayout(hdr)
        h_lay.setContentsMargins(4, 3, 4, 3)
        h_lay.setSpacing(4)

        self.expand_btn = QToolButton(hdr)
        self.expand_btn.setObjectName('lutifySectionExpand')
        self.expand_btn.setCheckable(True)
        self.expand_btn.setChecked(expanded)
        self.expand_btn.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)
        self.expand_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.expand_btn.setText(f' {title}')
        self.expand_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.expand_btn.toggled.connect(self._on_expand)
        h_lay.addWidget(self.expand_btn, 1)

        self.enable_cb: QCheckBox | None = None
        if checkable:
            self.enable_cb = QCheckBox(hdr)
            self.enable_cb.setToolTip(f'Show / hide {title}')
            self.enable_cb.toggled.connect(self.toggled_enabled.emit)
            h_lay.addWidget(self.enable_cb)
        root.addWidget(hdr)

        self.body = QWidget(self)
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(10, 4, 4, 6)
        self.body_layout.setSpacing(6)
        self.body.setVisible(expanded)
        root.addWidget(self.body)

    def _on_expand(self, checked: bool):
        self.expand_btn.setArrowType(Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow)
        self.body.setVisible(checked)

    def set_expanded(self, expanded: bool):
        self.expand_btn.setChecked(bool(expanded))

    def set_enabled_state(self, enabled: bool):
        if self.enable_cb is not None:
            with QSignalBlocker(self.enable_cb):
                self.enable_cb.setChecked(bool(enabled))


class _SubGroup(QWidget):
    """Compact collapsible sub-group inside Scale Bar (Length, Bar, Label, Position, etc.)."""

    def __init__(self, title: str, *, expanded: bool = True, parent=None):
        super().__init__(parent)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 2, 0, 2)
        root.setSpacing(4)

        self.header = QToolButton(self)
        self.header.setObjectName('lutifySubGroupHeader')
        self.header.setCheckable(True)
        self.header.setChecked(expanded)
        self.header.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)
        self.header.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.header.setText(f' {title}')
        self.header.setCursor(Qt.CursorShape.PointingHandCursor)
        self.header.toggled.connect(self._toggle)
        root.addWidget(self.header)

        self.body = QWidget(self)
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(6, 2, 0, 4)
        self.body_layout.setSpacing(5)
        self.body.setVisible(expanded)
        root.addWidget(self.body)

    def _toggle(self, checked: bool):
        self.header.setArrowType(Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow)
        self.body.setVisible(checked)


# ---------------------------------------------------------------------------
# Live Real-Background Scale Bar Preview Box (§3)
# ---------------------------------------------------------------------------

class ScaleBarPreviewWidget(QWidget):
    """Live WYSIWYG Scale Bar preview painted over the active image's real bottom-right crop."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(104)
        self._config = OverlayConfig()
        self._bg_image: QImage | None = None
        self._um_per_px: float = 0.125
        self._channel_color: str = '#69E696'
        self._local_lum: float = 0.08

    def set_state(
        self,
        config: OverlayConfig,
        *,
        bg_image: QImage | None = None,
        um_per_px: float | None = None,
        channel_color: str | None = None,
        local_luminance: float | None = None,
    ):
        self._config = config
        if bg_image is not None:
            self._bg_image = bg_image
        if um_per_px is not None and np.isfinite(um_per_px) and um_per_px > 0:
            self._um_per_px = float(um_per_px)
        if channel_color:
            self._channel_color = channel_color
        if local_luminance is not None:
            self._local_lum = float(local_luminance)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        from qtpy.QtGui import QPainterPath
        clip = QPainterPath()
        clip.addRoundedRect(rect, 6.0, 6.0)
        painter.setClipPath(clip)

        if self._bg_image is not None and not self._bg_image.isNull():
            painter.drawImage(rect, self._bg_image)
        else:
            grad = QLinearGradient(0, 0, self.width(), self.height())
            grad.setColorAt(0.0, QColor('#0C1814'))
            grad.setColorAt(0.55, QColor('#12261E'))
            grad.setColorAt(1.0, QColor('#070A0D'))
            painter.fillRect(rect, grad)

        style = self._config.scale_bar
        # Center the preview scale bar cleanly inside the preview box so every detail is visible
        preview_style = OverlayConfig.from_dict(self._config.to_dict()).scale_bar
        preview_style.position = 'center'
        preview_style.custom_offset_frac = None
        preview_style.margin_x = 10.0
        preview_style.margin_y = 10.0

        # Evaluate metrics at realistic 640px viewer scale so Adaptive preview reflects actual appearance
        metrics = resolve_scale_bar_metrics(640.0, 480.0, preview_style)
        # Keep preview bar nicely proportional to preview box width
        sim_w = max(240.0, self.width() * 1.6)
        comp = choose_scale_bar_length(sim_w, self.height() * 2.0, self._um_per_px, preview_style)
        if comp is not None:
            # Fit bar inside preview box width gracefully
            max_bar = max(40.0, self.width() - 70.0)
            if comp.bar_px > max_bar:
                comp = type(comp)(
                    length_um=comp.length_um, bar_px=max_bar,
                    value_str=comp.value_str, unit_str=comp.unit_str,
                    full_label=comp.full_label, display_value=comp.display_value,
                    display_unit=comp.display_unit, display_text=comp.display_text,
                )
            bar_hex, lbl_hex = resolve_scale_bar_colors(
                preview_style, channel_color=self._channel_color, local_luminance=self._local_lum,
            )
            draw_scale_bar_qpainter(
                painter,
                (6.0, 6.0, self.width() - 6.0, self.height() - 6.0),
                comp, metrics, preview_style, bar_hex, lbl_hex,
            )

        painter.setClipping(False)
        painter.setPen(QPen(QColor('#3F434A'), 1.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(rect, 6.0, 6.0)
        painter.end()


# ---------------------------------------------------------------------------
# Main Overlay Studio Floating / Dockable Inspector Panel (340 px)
# ---------------------------------------------------------------------------

class OverlayStudioPanel(QWidget):
    """Non-modal 340 px Overlay Studio & Scale Bar Properties inspector (Sections III–XI)."""

    config_changed = Signal(object)         # OverlayConfig (live update)
    dock_toggle_requested = Signal()        # Toggle floating vs right-side Dock
    close_requested = Signal()

    def __init__(self, initial_config: OverlayConfig | None = None, parent=None):
        super().__init__(parent)
        self.setObjectName('lutifyOverlayStudio')
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setWindowTitle('Overlay Studio')
        self.setFixedWidth(362)
        self.setMinimumHeight(480)
        self.resize(362, 680)

        self._config: OverlayConfig = (initial_config or BUILTIN_PRESETS['Lutify Default']).clone()
        self._history = OverlayConfigHistory(self._config)
        self._syncing = False
        self._is_dark = True
        self._is_docked = False
        self._sections: dict[str, _CollapsibleSection] = {}

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        # Top header bar: Title + Dock/Pin + More menu + Close
        hdr = QHBoxLayout()
        hdr.setContentsMargins(0, 0, 0, 0)
        hdr.setSpacing(4)
        self.title_label = QLabel('Overlay Studio')
        self.title_label.setObjectName('lutifyStudioTitle')
        hdr.addWidget(self.title_label, 1)

        self.dock_btn = QToolButton()
        self.dock_btn.setObjectName('lutifyStudioIconBtn')
        self.dock_btn.setFixedSize(26, 26)
        self.dock_btn.setIconSize(QSize(15, 15))
        self.dock_btn.setToolTip('Dock / Undock panel on the right side')
        self.dock_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.dock_btn.clicked.connect(self.dock_toggle_requested.emit)
        hdr.addWidget(self.dock_btn)

        self.more_btn = QToolButton()
        self.more_btn.setObjectName('lutifyStudioIconBtn')
        self.more_btn.setFixedSize(26, 26)
        self.more_btn.setIconSize(QSize(15, 15))
        self.more_btn.setToolTip('Preset actions, Undo / Redo')
        self.more_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.more_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        more_menu = QMenu(self.more_btn)
        more_menu.addAction('Undo (Ctrl+Z)', self.undo)
        more_menu.addAction('Redo (Ctrl+Y)', self.redo)
        more_menu.addSeparator()
        more_menu.addAction('Save Current Style as Preset…', self._save_custom_preset)
        more_menu.addAction('Import Preset (.json)…', self._import_preset)
        more_menu.addAction('Export Current Preset (.json)…', self._export_preset)
        more_menu.addAction('Delete Selected Custom Preset', self._delete_custom_preset)
        more_menu.addSeparator()
        more_menu.addAction('Save as Default', self._save_as_default)
        more_menu.addAction('Reset to Factory Default', self._reset_to_default)
        self.more_btn.setMenu(more_menu)
        hdr.addWidget(self.more_btn)

        self.close_btn = QToolButton()
        self.close_btn.setObjectName('lutifyStudioIconBtn')
        self.close_btn.setFixedSize(26, 26)
        self.close_btn.setIconSize(QSize(14, 14))
        self.close_btn.setToolTip('Close Overlay Studio')
        self.close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.close_btn.clicked.connect(self._on_close)
        hdr.addWidget(self.close_btn)
        root.addLayout(hdr)

        # Live Real-Background Scale Bar Preview
        self.preview = ScaleBarPreviewWidget(self)
        root.addWidget(self.preview)

        # Global Preset selector row
        preset_row = QHBoxLayout()
        preset_row.setSpacing(6)
        p_lbl = QLabel('Style')
        p_lbl.setFixedWidth(52)
        preset_row.addWidget(p_lbl)
        self.preset_combo = QComboBox()
        self.preset_combo.setFixedHeight(28)
        self.preset_combo.currentIndexChanged.connect(self._on_preset_selected)
        preset_row.addWidget(self.preset_combo, 1)
        root.addLayout(preset_row)

        # Scrollable accordion sections
        self.scroll = QScrollArea(self)
        self.scroll.setObjectName('lutifyStudioScroll')
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll_content = QWidget()
        self._scroll_content.setObjectName('lutifyStudioScrollContent')
        self._scroll_content.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._scroll_content.setMinimumWidth(0)
        self._sections_layout = QVBoxLayout(self._scroll_content)
        self._sections_layout.setContentsMargins(0, 0, 6, 0)
        self._sections_layout.setSpacing(4)

        self._build_scale_bar_section()
        self._build_channel_labels_section()
        self._build_panel_borders_section()
        self._build_timestamp_section()
        self._build_frame_counter_section()
        self._build_measurement_labels_section()
        self._build_roi_appearance_section()
        self._build_crosshair_section()
        self._build_grid_section()
        self._build_watermark_section()
        self._build_hover_hud_section()
        self._sections_layout.addStretch(1)
        self.scroll.setWidget(self._scroll_content)
        root.addWidget(self.scroll, 1)

        # Footer divider + Apply to + Reset / Save as Default / Save Preset
        sep = QFrame()
        sep.setObjectName('lutifyStudioDivider')
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setFixedHeight(1)
        root.addWidget(sep)

        apply_row = QHBoxLayout()
        apply_row.setSpacing(8)
        a_lbl = QLabel('Apply to')
        a_lbl.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
        apply_row.addWidget(a_lbl)
        self.apply_scope_combo = QComboBox()
        self.apply_scope_combo.setFixedHeight(28)
        for key, title in VISIBILITY_SCOPES:
            self.apply_scope_combo.addItem(title, key)
        self.apply_scope_combo.currentIndexChanged.connect(self._on_ui_edited)
        apply_row.addWidget(self.apply_scope_combo, 1)
        root.addLayout(apply_row)

        foot = QHBoxLayout()
        foot.setSpacing(6)
        self.reset_btn = QPushButton('Reset')
        self.reset_btn.setFixedHeight(30)
        self.reset_btn.clicked.connect(self._reset_to_default)
        self.save_default_btn = QPushButton('Save Default')
        self.save_default_btn.setFixedHeight(30)
        self.save_default_btn.clicked.connect(self._save_as_default)
        self.save_preset_btn = QPushButton('Save Preset…')
        self.save_preset_btn.setObjectName('lutifyPrimaryBtn')
        self.save_preset_btn.setFixedHeight(30)
        self.save_preset_btn.clicked.connect(self._save_custom_preset)
        foot.addWidget(self.reset_btn)
        foot.addWidget(self.save_default_btn)
        foot.addWidget(self.save_preset_btn)
        root.addLayout(foot)

        # Ensure no QComboBox (e.g., long system font names) widens the scroll container beyond 356px
        for cb in self.findChildren(QComboBox):
            cb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            cb.setMinimumContentsLength(6)
            cb.setMinimumWidth(0)
            cb.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)

        # Keyboard shortcuts for Undo / Redo (Ctrl+Z / Ctrl+Y)
        self._undo_sc = QShortcut(QKeySequence.StandardKey.Undo, self)
        self._undo_sc.activated.connect(self.undo)
        self._redo_sc = QShortcut(QKeySequence.StandardKey.Redo, self)
        self._redo_sc.activated.connect(self.redo)

        self._rebuild_preset_combo()
        self.set_config(self._config, record_history=False, emit_signal=False)
        self.apply_theme(is_dark=True)

    # -----------------------------------------------------------------------
    # Section Builders
    # -----------------------------------------------------------------------

    def _row_widget(self, label: str, widget: QWidget, *, label_w: int = 90, extra: QWidget | None = None) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        lbl = QLabel(label)
        lbl.setFixedWidth(label_w)
        lay.addWidget(lbl)
        lay.addWidget(widget, 1)
        if extra is not None:
            lay.addWidget(extra)
        return w

    def _build_scale_bar_section(self):
        sec = _CollapsibleSection('Scale Bar', checkable=True, expanded=True)
        sec.toggled_enabled.connect(self._on_ui_edited)
        self._sections['scale_bar'] = sec
        b = sec.body_layout

        # Structural style dropdown (Minimal / Classic / Publication / Compact / Scientific / Contrast)
        self.sb_style_combo = QComboBox()
        self.sb_style_combo.setFixedHeight(26)
        for key, title in SCALE_BAR_STYLES:
            self.sb_style_combo.addItem(title, key)
        self.sb_style_combo.currentIndexChanged.connect(self._on_scale_bar_style_template_changed)
        b.addWidget(self._row_widget('Bar Style', self.sb_style_combo))

        # --- SubGroup: Length ---
        grp_len = _SubGroup('Length', expanded=True)
        mode_w = QWidget()
        m_lay = QHBoxLayout(mode_w)
        m_lay.setContentsMargins(0, 0, 0, 0)
        m_lay.setSpacing(3)
        self.sb_mode_auto = QPushButton('Auto')
        self.sb_mode_fixed = QPushButton('Fixed')
        self.sb_mode_auto.setObjectName('lutifySegmentBtn')
        self.sb_mode_fixed.setObjectName('lutifySegmentBtn')
        for btn in (self.sb_mode_auto, self.sb_mode_fixed):
            btn.setCheckable(True)
            btn.setFixedHeight(26)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._len_mode_grp = QButtonGroup(self)
        self._len_mode_grp.setExclusive(True)
        self._len_mode_grp.addButton(self.sb_mode_auto)
        self._len_mode_grp.addButton(self.sb_mode_fixed)
        self.sb_mode_auto.clicked.connect(self._on_ui_edited)
        self.sb_mode_fixed.clicked.connect(self._on_ui_edited)
        m_lay.addWidget(self.sb_mode_auto, 1)
        m_lay.addWidget(self.sb_mode_fixed, 1)
        grp_len.body_layout.addWidget(self._row_widget('Mode', mode_w))

        fix_w = QWidget()
        f_lay = QHBoxLayout(fix_w)
        f_lay.setContentsMargins(0, 0, 0, 0)
        f_lay.setSpacing(4)
        self.sb_fixed_len = QDoubleSpinBox()
        self.sb_fixed_len.setRange(0.001, 100000.0)
        self.sb_fixed_len.setDecimals(2)
        self.sb_fixed_len.setFixedHeight(26)
        self.sb_fixed_len.valueChanged.connect(self._on_ui_edited)
        self.sb_fixed_unit = QComboBox()
        self.sb_fixed_unit.addItems(('nm', 'µm', 'mm', 'cm', 'px'))
        self.sb_fixed_unit.setFixedHeight(26)
        self.sb_fixed_unit.setFixedWidth(64)
        self.sb_fixed_unit.currentIndexChanged.connect(self._on_ui_edited)
        f_lay.addWidget(self.sb_fixed_len, 1)
        f_lay.addWidget(self.sb_fixed_unit)
        self._fixed_len_row = self._row_widget('Length', fix_w)
        grp_len.body_layout.addWidget(self._fixed_len_row)
        b.addWidget(grp_len)

        # --- SubGroup: Bar ---
        grp_bar = _SubGroup('Bar', expanded=True)
        self.sb_thickness = _SliderFieldRow('Thickness', 0.5, 20.0, 3.0, step=0.5, decimals=1, suffix=' px',
                                            tooltip='Scale bar thickness in logical pixels')
        self.sb_thickness.value_changed.connect(self._on_ui_edited)
        grp_bar.body_layout.addWidget(self.sb_thickness)

        self.sb_color_mode = QComboBox()
        self.sb_color_mode.setFixedHeight(26)
        for key, title in COLOR_MODES:
            self.sb_color_mode.addItem(title, key)
        self.sb_color_mode.currentIndexChanged.connect(self._on_ui_edited)
        grp_bar.body_layout.addWidget(self._row_widget('Color', self.sb_color_mode))

        self.sb_bar_color = _ColorSwatchButton('#FFFFFF')
        self.sb_bar_color.color_changed.connect(self._on_custom_bar_color)
        self._bar_color_row = self._row_widget('Bar Color', self.sb_bar_color)
        grp_bar.body_layout.addWidget(self._bar_color_row)

        self.sb_bar_opacity = _SliderFieldRow('Opacity', 0.0, 100.0, 100.0, step=1.0, decimals=0, suffix=' %')
        self.sb_bar_opacity.value_changed.connect(self._on_ui_edited)
        grp_bar.body_layout.addWidget(self.sb_bar_opacity)

        self.sb_end_ticks = QCheckBox('Show End Ticks')
        self.sb_end_ticks.toggled.connect(self._on_ui_edited)
        grp_bar.body_layout.addWidget(self.sb_end_ticks)

        self.sb_tick_height = _SliderFieldRow('Tick Height', 2.0, 30.0, 8.0, step=1.0, decimals=0, suffix=' px')
        self.sb_tick_height.value_changed.connect(self._on_ui_edited)
        grp_bar.body_layout.addWidget(self.sb_tick_height)

        self.sb_tick_thick = _SliderFieldRow('Tick Width', 0.0, 10.0, 0.0, step=0.5, decimals=1, suffix=' px',
                                             tooltip='0 = automatically follow bar thickness')
        self.sb_tick_thick.value_changed.connect(self._on_ui_edited)
        grp_bar.body_layout.addWidget(self.sb_tick_thick)

        self.sb_cap_combo = QComboBox()
        self.sb_cap_combo.setFixedHeight(26)
        self.sb_cap_combo.addItem('Square (Flat)', 'square')
        self.sb_cap_combo.addItem('Round', 'round')
        self.sb_cap_combo.currentIndexChanged.connect(self._on_ui_edited)
        grp_bar.body_layout.addWidget(self._row_widget('Line Cap', self.sb_cap_combo))

        self.sb_orient_combo = QComboBox()
        self.sb_orient_combo.setFixedHeight(26)
        self.sb_orient_combo.addItem('Horizontal', 'horizontal')
        self.sb_orient_combo.addItem('Vertical', 'vertical')
        self.sb_orient_combo.currentIndexChanged.connect(self._on_ui_edited)
        grp_bar.body_layout.addWidget(self._row_widget('Direction', self.sb_orient_combo))
        b.addWidget(grp_bar)

        # --- SubGroup: Label (Value + Unit) ---
        grp_lbl = _SubGroup('Label', expanded=True)
        vis_row = QHBoxLayout()
        self.sb_show_label = QCheckBox('Label')
        self.sb_show_value = QCheckBox('Value')
        self.sb_show_unit = QCheckBox('Unit')
        for cb in (self.sb_show_label, self.sb_show_value, self.sb_show_unit):
            cb.toggled.connect(self._on_ui_edited)
            vis_row.addWidget(cb)
        vis_w = QWidget()
        vis_w.setLayout(vis_row)
        vis_row.setContentsMargins(0, 0, 0, 0)
        grp_lbl.body_layout.addWidget(vis_w)

        self.sb_font_combo = QComboBox()
        self.sb_font_combo.setFixedHeight(26)
        try:
            sys_fonts = list(QFontDatabase.families())
        except TypeError:
            sys_fonts = list(QFontDatabase().families())
        families = sorted(set(sys_fonts) | {'Arial', 'Segoe UI', 'Helvetica', 'DejaVu Sans', 'Calibri'})
        self.sb_font_combo.addItems(families)
        self.sb_font_combo.currentIndexChanged.connect(self._on_ui_edited)
        grp_lbl.body_layout.addWidget(self._row_widget('Font', self.sb_font_combo))

        self.sb_font_size = _SliderFieldRow('Size', 6.0, 72.0, 14.0, step=1.0, decimals=0, suffix=' px')
        self.sb_font_size.value_changed.connect(self._on_ui_edited)
        grp_lbl.body_layout.addWidget(self.sb_font_size)

        self.sb_unit_size_pct = _SliderFieldRow('Unit Scale', 50.0, 120.0, 100.0, step=5.0, decimals=0, suffix=' %',
                                                tooltip='Unit font size relative to value size (same baseline)')
        self.sb_unit_size_pct.value_changed.connect(self._on_ui_edited)
        grp_lbl.body_layout.addWidget(self.sb_unit_size_pct)

        self.sb_font_weight = QComboBox()
        self.sb_font_weight.setFixedHeight(26)
        self.sb_font_weight.addItems(FONT_WEIGHTS)
        self.sb_font_weight.currentIndexChanged.connect(self._on_ui_edited)
        grp_lbl.body_layout.addWidget(self._row_widget('Weight', self.sb_font_weight))

        self.sb_label_color = _ColorSwatchButton('#FFFFFF')
        self.sb_label_color.color_changed.connect(self._on_custom_label_color)
        self.sb_link_color = QToolButton()
        self.sb_link_color.setObjectName('lutifyStudioIconBtn')
        self.sb_link_color.setCheckable(True)
        self.sb_link_color.setFixedSize(26, 26)
        self.sb_link_color.setIconSize(QSize(14, 14))
        self.sb_link_color.setToolTip('Link label color to bar color')
        self.sb_link_color.toggled.connect(self._on_ui_edited)
        grp_lbl.body_layout.addWidget(self._row_widget('Label Color', self.sb_label_color, extra=self.sb_link_color))

        self.sb_label_opacity = _SliderFieldRow('Text Opacity', 0.0, 100.0, 100.0, step=1.0, decimals=0, suffix=' %')
        self.sb_label_opacity.value_changed.connect(self._on_ui_edited)
        grp_lbl.body_layout.addWidget(self.sb_label_opacity)

        self.sb_label_pos = QComboBox()
        self.sb_label_pos.setFixedHeight(26)
        for p in LABEL_POSITIONS:
            self.sb_label_pos.addItem(p.title(), p)
        self.sb_label_pos.currentIndexChanged.connect(self._on_ui_edited)
        grp_lbl.body_layout.addWidget(self._row_widget('Position', self.sb_label_pos))

        self.sb_label_gap = _SliderFieldRow('Gap', 0.0, 30.0, 6.0, step=1.0, decimals=0, suffix=' px',
                                            tooltip='Clearance beyond glyph descenders (including µ)')
        self.sb_label_gap.value_changed.connect(self._on_ui_edited)
        grp_lbl.body_layout.addWidget(self.sb_label_gap)

        self.sb_label_align = QComboBox()
        self.sb_label_align.setFixedHeight(26)
        for al in ('left', 'center', 'right'):
            self.sb_label_align.addItem(al.title(), al)
        self.sb_label_align.currentIndexChanged.connect(self._on_ui_edited)
        grp_lbl.body_layout.addWidget(self._row_widget('Alignment', self.sb_label_align))

        self.sb_unit_mode = QComboBox()
        self.sb_unit_mode.setFixedHeight(26)
        for u in UNIT_MODES:
            self.sb_unit_mode.addItem('Auto' if u == 'auto' else u, u)
        self.sb_unit_mode.currentIndexChanged.connect(self._on_ui_edited)
        grp_lbl.body_layout.addWidget(self._row_widget('Units', self.sb_unit_mode))

        self.sb_decimals = QComboBox()
        self.sb_decimals.setFixedHeight(26)
        for d in DECIMAL_MODES:
            self.sb_decimals.addItem('Auto' if d == 'auto' else f'{d} decimals', d)
        self.sb_decimals.currentIndexChanged.connect(self._on_ui_edited)
        grp_lbl.body_layout.addWidget(self._row_widget('Decimals', self.sb_decimals))

        self.sb_letter_spacing = _SliderFieldRow('Tracking', -2.0, 8.0, 0.0, step=0.5, decimals=1, suffix=' px')
        self.sb_letter_spacing.value_changed.connect(self._on_ui_edited)
        grp_lbl.body_layout.addWidget(self.sb_letter_spacing)
        b.addWidget(grp_lbl)

        # --- SubGroup: Position & Alignment (collapsed by default) ---
        grp_pos = _SubGroup('Position & Alignment', expanded=False)
        self.sb_nine_grid = _NineGridPositionSelector()
        self.sb_nine_grid.position_changed.connect(self._on_position_grid_clicked)
        pos_wrap = QHBoxLayout()
        pos_wrap.addStretch(1)
        pos_wrap.addWidget(self.sb_nine_grid)
        pos_wrap.addStretch(1)
        pos_w = QWidget()
        pos_w.setLayout(pos_wrap)
        grp_pos.body_layout.addWidget(pos_w)

        self.sb_margin_x = _SliderFieldRow('Margin X', 0.0, 80.0, 16.0, step=1.0, decimals=0, suffix=' px')
        self.sb_margin_y = _SliderFieldRow('Margin Y', 0.0, 80.0, 16.0, step=1.0, decimals=0, suffix=' px')
        self.sb_margin_x.value_changed.connect(self._on_ui_edited)
        self.sb_margin_y.value_changed.connect(self._on_ui_edited)
        grp_pos.body_layout.addWidget(self.sb_margin_x)
        grp_pos.body_layout.addWidget(self.sb_margin_y)

        self.sb_snap_edge = QCheckBox('Snap to Edge when Dragging')
        self.sb_lock_pos = QCheckBox('Lock Position (uncheck to drag on canvas)')
        self.sb_snap_edge.toggled.connect(self._on_ui_edited)
        self.sb_lock_pos.toggled.connect(self._on_ui_edited)
        grp_pos.body_layout.addWidget(self.sb_snap_edge)
        grp_pos.body_layout.addWidget(self.sb_lock_pos)
        b.addWidget(grp_pos)

        # --- SubGroup: Background & Outline ---
        grp_bg = _SubGroup('Background & Outline', expanded=False)
        self.sb_outline_mode = QComboBox()
        self.sb_outline_mode.setFixedHeight(26)
        self.sb_outline_mode.addItem('Auto (subtle 1px outline)', 'auto')
        self.sb_outline_mode.addItem('Always On', 'on')
        self.sb_outline_mode.addItem('Off', 'off')
        self.sb_outline_mode.currentIndexChanged.connect(self._on_ui_edited)
        grp_bg.body_layout.addWidget(self._row_widget('Bar Outline', self.sb_outline_mode))

        self.sb_text_outline = QCheckBox('Text Outline')
        self.sb_shadow = QCheckBox('Soft Drop Shadow')
        self.sb_bg_enabled = QCheckBox('Translucent Backdrop Pill')
        for cb in (self.sb_text_outline, self.sb_shadow, self.sb_bg_enabled):
            cb.toggled.connect(self._on_ui_edited)
            grp_bg.body_layout.addWidget(cb)

        self.sb_bg_color = _ColorSwatchButton('#000000')
        self.sb_bg_color.color_changed.connect(self._on_ui_edited)
        grp_bg.body_layout.addWidget(self._row_widget('Backdrop', self.sb_bg_color))
        self.sb_bg_opacity = _SliderFieldRow('Pill Opacity', 0.0, 100.0, 52.0, step=2.0, decimals=0, suffix=' %')
        self.sb_bg_radius = _SliderFieldRow('Pill Radius', 0.0, 16.0, 6.0, step=1.0, decimals=0, suffix=' px')
        self.sb_bg_opacity.value_changed.connect(self._on_ui_edited)
        self.sb_bg_radius.value_changed.connect(self._on_ui_edited)
        grp_bg.body_layout.addWidget(self.sb_bg_opacity)
        grp_bg.body_layout.addWidget(self.sb_bg_radius)
        b.addWidget(grp_bg)

        # --- SubGroup: Advanced (Size Mode, Auto Contrast Lock, Multi-Panel Links) ---
        grp_adv = _SubGroup('Advanced', expanded=False)
        self.sb_size_mode = QComboBox()
        self.sb_size_mode.setFixedHeight(26)
        for key, title in SIZE_MODES:
            self.sb_size_mode.addItem(title, key)
        self.sb_size_mode.currentIndexChanged.connect(self._on_ui_edited)
        grp_adv.body_layout.addWidget(self._row_widget('Size Mode', self.sb_size_mode))

        self.sb_rel_width = _SliderFieldRow('Auto Width', 8.0, 35.0, 15.0, step=1.0, decimals=0, suffix=' %',
                                            tooltip='Preferred bar length as % of visible panel width')
        self.sb_rel_width.value_changed.connect(self._on_ui_edited)
        grp_adv.body_layout.addWidget(self.sb_rel_width)

        self.sb_lock_color = QCheckBox('Lock Auto-Contrast Color (prevent playback flicker)')
        self.sb_link_style = QCheckBox('Link Style Across Panels')
        self.sb_link_pos = QCheckBox('Link Position Across Panels')
        self.sb_link_len = QCheckBox('Link Physical Length Across Panels')
        for cb in (self.sb_lock_color, self.sb_link_style, self.sb_link_pos, self.sb_link_len):
            cb.toggled.connect(self._on_ui_edited)
            grp_adv.body_layout.addWidget(cb)
        b.addWidget(grp_adv)

        self._sections_layout.addWidget(sec)

    def _build_channel_labels_section(self):
        sec = _CollapsibleSection('Channel Labels', checkable=True, expanded=False)
        sec.toggled_enabled.connect(self._on_ui_edited)
        self._sections['channel_labels'] = sec
        b = sec.body_layout

        self.cl_placement = QComboBox()
        self.cl_placement.setFixedHeight(26)
        self.cl_placement.addItem('Inside Image', 'inside')
        self.cl_placement.addItem('Outside (Above Tile)', 'outside')
        self.cl_placement.currentIndexChanged.connect(self._on_ui_edited)
        b.addWidget(self._row_widget('Placement', self.cl_placement))

        self.cl_position = QComboBox()
        self.cl_position.setFixedHeight(26)
        for k, t in (('top_left', 'Top Left'), ('top_right', 'Top Right'),
                     ('bottom_left', 'Bottom Left'), ('bottom_right', 'Bottom Right')):
            self.cl_position.addItem(t, k)
        self.cl_position.currentIndexChanged.connect(self._on_ui_edited)
        b.addWidget(self._row_widget('Corner', self.cl_position))

        self.cl_font_size = _SliderFieldRow('Font Size', 8.0, 32.0, 13.0, step=1.0, decimals=0, suffix=' px')
        self.cl_font_size.value_changed.connect(self._on_ui_edited)
        b.addWidget(self.cl_font_size)

        self.cl_use_ch_color = QCheckBox('Use Channel Wavelength Color')
        self.cl_bg = QCheckBox('Translucent Background')
        self.cl_outline = QCheckBox('Text Outline')
        for cb in (self.cl_use_ch_color, self.cl_bg, self.cl_outline):
            cb.toggled.connect(self._on_ui_edited)
            b.addWidget(cb)

        self.cl_bg_opacity = _SliderFieldRow('Bg Opacity', 0.0, 100.0, 42.0, step=2.0, decimals=0, suffix=' %')
        self.cl_bg_opacity.value_changed.connect(self._on_ui_edited)
        b.addWidget(self.cl_bg_opacity)

        hint = QLabel('Tip: Click a channel label on canvas to solo; double-click to rename (e.g. GFP, DAPI).')
        hint.setWordWrap(True)
        hint.setObjectName('lutifyMutedHint')
        b.addWidget(hint)
        self._sections_layout.addWidget(sec)

    def _build_panel_borders_section(self):
        sec = _CollapsibleSection('Panel Borders', checkable=True, expanded=False)
        sec.toggled_enabled.connect(self._on_ui_edited)
        self._sections['panel_borders'] = sec
        b = sec.body_layout

        self.pb_width = _SliderFieldRow('Border', 0.0, 6.0, 1.0, step=0.5, decimals=1, suffix=' px')
        self.pb_opacity = _SliderFieldRow('Opacity', 0.0, 100.0, 70.0, step=2.0, decimals=0, suffix=' %')
        self.pb_gap = _SliderFieldRow('Panel Gap', 0.0, 40.0, 8.0, step=1.0, decimals=0, suffix=' px')
        for w in (self.pb_width, self.pb_opacity, self.pb_gap):
            w.value_changed.connect(self._on_ui_edited)
            b.addWidget(w)

        self.pb_color = _ColorSwatchButton('#FFFFFF')
        self.pb_color.color_changed.connect(self._on_ui_edited)
        b.addWidget(self._row_widget('Border Color', self.pb_color))
        self._sections_layout.addWidget(sec)

    def _build_timestamp_section(self):
        sec = _CollapsibleSection('Time Stamp', checkable=True, expanded=False)
        sec.toggled_enabled.connect(self._on_ui_edited)
        self._sections['timestamp'] = sec
        b = sec.body_layout

        self.ts_pos = QComboBox()
        self.ts_pos.setFixedHeight(26)
        for k in ('top_right', 'top_left', 'bottom_right', 'bottom_left'):
            self.ts_pos.addItem(k.replace('_', ' ').title(), k)
        self.ts_pos.currentIndexChanged.connect(self._on_ui_edited)
        b.addWidget(self._row_widget('Position', self.ts_pos))

        self.ts_format = QComboBox()
        self.ts_format.setFixedHeight(26)
        for k, t in (('auto', 'Auto (ms / s / mm:ss)'), ('sec', 'Seconds (s)'),
                     ('mmss', 'Clock (mm:ss.ff)'), ('frame', 'Frame Index')):
            self.ts_format.addItem(t, k)
        self.ts_format.currentIndexChanged.connect(self._on_ui_edited)
        b.addWidget(self._row_widget('Format', self.ts_format))

        self.ts_size = _SliderFieldRow('Font Size', 8.0, 32.0, 13.0, step=1.0, decimals=0, suffix=' px')
        self.ts_size.value_changed.connect(self._on_ui_edited)
        b.addWidget(self.ts_size)
        self.ts_color = _ColorSwatchButton('#FFFFFF')
        self.ts_color.color_changed.connect(self._on_ui_edited)
        b.addWidget(self._row_widget('Color', self.ts_color))
        self.ts_bg = QCheckBox('Translucent Background')
        self.ts_bg.toggled.connect(self._on_ui_edited)
        b.addWidget(self.ts_bg)
        self._sections_layout.addWidget(sec)

    def _build_frame_counter_section(self):
        sec = _CollapsibleSection('Frame Counter', checkable=True, expanded=False)
        sec.toggled_enabled.connect(self._on_ui_edited)
        self._sections['frame_counter'] = sec
        b = sec.body_layout

        self.fc_pos = QComboBox()
        self.fc_pos.setFixedHeight(26)
        for k in ('bottom_left', 'top_left', 'top_right', 'bottom_right'):
            self.fc_pos.addItem(k.replace('_', ' ').title(), k)
        self.fc_pos.currentIndexChanged.connect(self._on_ui_edited)
        b.addWidget(self._row_widget('Position', self.fc_pos))
        self.fc_size = _SliderFieldRow('Font Size', 8.0, 28.0, 12.0, step=1.0, decimals=0, suffix=' px')
        self.fc_size.value_changed.connect(self._on_ui_edited)
        b.addWidget(self.fc_size)
        self.fc_bg = QCheckBox('Translucent Background')
        self.fc_bg.toggled.connect(self._on_ui_edited)
        b.addWidget(self.fc_bg)
        self._sections_layout.addWidget(sec)

    def _build_measurement_labels_section(self):
        sec = _CollapsibleSection('Measurement Labels', checkable=True, expanded=False)
        sec.toggled_enabled.connect(self._on_ui_edited)
        self._sections['measurement_labels'] = sec
        b = sec.body_layout

        self.ml_line_w = _SliderFieldRow('Line Width', 1.0, 8.0, 2.0, step=0.5, decimals=1, suffix=' px')
        self.ml_font_size = _SliderFieldRow('Font Size', 8.0, 28.0, 12.0, step=1.0, decimals=0, suffix=' px')
        self.ml_line_w.value_changed.connect(self._on_ui_edited)
        self.ml_font_size.value_changed.connect(self._on_ui_edited)
        b.addWidget(self.ml_line_w)
        b.addWidget(self.ml_font_size)

        self.ml_endpoint = QComboBox()
        self.ml_endpoint.setFixedHeight(26)
        for k, t in (('ticks', 'End Ticks'), ('dots', 'Circular Dots'),
                     ('arrows', 'Arrows'), ('engineering', 'Engineering Dimension'), ('none', 'None')):
            self.ml_endpoint.addItem(t, k)
        self.ml_endpoint.currentIndexChanged.connect(self._on_ui_edited)
        b.addWidget(self._row_widget('Endpoints', self.ml_endpoint))

        self.ml_decimals = QComboBox()
        self.ml_decimals.setFixedHeight(26)
        for d in DECIMAL_MODES:
            self.ml_decimals.addItem('Auto' if d == 'auto' else f'{d} decimals', d)
        self.ml_decimals.currentIndexChanged.connect(self._on_ui_edited)
        b.addWidget(self._row_widget('Decimals', self.ml_decimals))

        self.ml_color = _ColorSwatchButton('#FFFFFF')
        self.ml_color.color_changed.connect(self._on_ui_edited)
        b.addWidget(self._row_widget('Color', self.ml_color))

        self.ml_rotate = QCheckBox('Rotate Text Along Ruler Line')
        self.ml_bg = QCheckBox('Translucent Label Badge')
        self.ml_rotate.toggled.connect(self._on_ui_edited)
        self.ml_bg.toggled.connect(self._on_ui_edited)
        b.addWidget(self.ml_rotate)
        b.addWidget(self.ml_bg)
        self._sections_layout.addWidget(sec)

    def _build_roi_appearance_section(self):
        sec = _CollapsibleSection('ROI Appearance', checkable=True, expanded=False)
        sec.toggled_enabled.connect(self._on_ui_edited)
        self._sections['roi_appearance'] = sec
        b = sec.body_layout

        self.roi_line_w = _SliderFieldRow('Outline', 0.5, 6.0, 1.8, step=0.2, decimals=1, suffix=' px')
        self.roi_lbl_size = _SliderFieldRow('Label Size', 8.0, 24.0, 11.5, step=0.5, decimals=1, suffix=' px')
        self.roi_line_w.value_changed.connect(self._on_ui_edited)
        self.roi_lbl_size.value_changed.connect(self._on_ui_edited)
        b.addWidget(self.roi_line_w)
        b.addWidget(self.roi_lbl_size)

        self.roi_show_labels = QCheckBox('Show ROI Name Badges')
        self.roi_badge_bg = QCheckBox('Translucent Badge Background')
        self.roi_show_labels.toggled.connect(self._on_ui_edited)
        self.roi_badge_bg.toggled.connect(self._on_ui_edited)
        b.addWidget(self.roi_show_labels)
        b.addWidget(self.roi_badge_bg)
        self._sections_layout.addWidget(sec)

    def _build_crosshair_section(self):
        sec = _CollapsibleSection('Crosshair', checkable=True, expanded=False)
        sec.toggled_enabled.connect(self._on_ui_edited)
        self._sections['crosshair'] = sec
        b = sec.body_layout

        self.xh_mode = QComboBox()
        self.xh_mode.setFixedHeight(26)
        self.xh_mode.addItem('Tile Center', 'center')
        self.xh_mode.addItem('Follow Cursor', 'cursor')
        self.xh_mode.currentIndexChanged.connect(self._on_ui_edited)
        b.addWidget(self._row_widget('Mode', self.xh_mode))
        self.xh_color = _ColorSwatchButton('#93D4FF')
        self.xh_color.color_changed.connect(self._on_ui_edited)
        b.addWidget(self._row_widget('Color', self.xh_color))
        self.xh_opacity = _SliderFieldRow('Opacity', 10.0, 100.0, 65.0, step=5.0, decimals=0, suffix=' %')
        self.xh_opacity.value_changed.connect(self._on_ui_edited)
        b.addWidget(self.xh_opacity)
        self._sections_layout.addWidget(sec)

    def _build_grid_section(self):
        sec = _CollapsibleSection('Grid', checkable=True, expanded=False)
        sec.toggled_enabled.connect(self._on_ui_edited)
        self._sections['grid'] = sec
        b = sec.body_layout

        self.gr_mode = QComboBox()
        self.gr_mode.setFixedHeight(26)
        self.gr_mode.addItem('Physical (µm)', 'physical')
        self.gr_mode.addItem('Pixels (px)', 'pixels')
        self.gr_mode.currentIndexChanged.connect(self._on_ui_edited)
        b.addWidget(self._row_widget('Units', self.gr_mode))
        self.gr_spacing = _SliderFieldRow('Spacing', 1.0, 500.0, 20.0, step=5.0, decimals=0)
        self.gr_opacity = _SliderFieldRow('Opacity', 5.0, 100.0, 22.0, step=2.0, decimals=0, suffix=' %')
        self.gr_spacing.value_changed.connect(self._on_ui_edited)
        self.gr_opacity.value_changed.connect(self._on_ui_edited)
        b.addWidget(self.gr_spacing)
        b.addWidget(self.gr_opacity)
        self.gr_color = _ColorSwatchButton('#FFFFFF')
        self.gr_color.color_changed.connect(self._on_ui_edited)
        b.addWidget(self._row_widget('Color', self.gr_color))
        self._sections_layout.addWidget(sec)

    def _build_watermark_section(self):
        sec = _CollapsibleSection('Watermark', checkable=True, expanded=False)
        sec.toggled_enabled.connect(self._on_ui_edited)
        self._sections['watermark'] = sec
        b = sec.body_layout

        self.wm_text = QLineEdit()
        self.wm_text.setPlaceholderText('Lab / Experiment watermark…')
        self.wm_text.setFixedHeight(26)
        self.wm_text.textChanged.connect(self._on_ui_edited)
        b.addWidget(self._row_widget('Text', self.wm_text))
        self.wm_opacity = _SliderFieldRow('Opacity', 5.0, 100.0, 35.0, step=5.0, decimals=0, suffix=' %')
        self.wm_opacity.value_changed.connect(self._on_ui_edited)
        b.addWidget(self.wm_opacity)
        self._sections_layout.addWidget(sec)

    def _build_hover_hud_section(self):
        sec = _CollapsibleSection('Hover Pixel Inspector', checkable=True, expanded=False)
        sec.toggled_enabled.connect(self._on_ui_edited)
        self._sections['hover_hud'] = sec
        b = sec.body_layout

        self.hh_alt = QCheckBox('Hold Alt to Show Pixel Info Card Temporarily')
        self.hh_alt.toggled.connect(self._on_ui_edited)
        b.addWidget(self.hh_alt)
        self.hh_dwell = _SliderFieldRow('Dwell Delay', 150.0, 1500.0, 400.0, step=50.0, decimals=0, suffix=' ms')
        self.hh_dwell.value_changed.connect(self._on_ui_edited)
        b.addWidget(self.hh_dwell)
        self._sections_layout.addWidget(sec)

    # -----------------------------------------------------------------------
    # Public API & Synchronization
    # -----------------------------------------------------------------------

    def config(self) -> OverlayConfig:
        return self._config.clone()

    def set_docked_state(self, docked: bool):
        self._is_docked = bool(docked)
        self.dock_btn.setToolTip('Float as overlay window' if docked else 'Pin to right dock')

    def update_preview_context(self, **kwargs):
        self.preview.set_state(self._config, **kwargs)

    def focus_section(self, key: str):
        for k, sec in self._sections.items():
            sec.set_expanded(k == key)
        self._scroll_content.adjustSize()
        self.scroll.horizontalScrollBar().setValue(0)
        target = self._sections.get(key)
        if target is not None:
            self.scroll.verticalScrollBar().setValue(max(0, target.y() - 4))

    def apply_theme(self, *, is_dark: bool):
        self._is_dark = bool(is_dark)
        tk = design_tokens(self._is_dark)
        ui_font = system_ui_font_family()
        icon_hex = tk['text_primary']
        self.dock_btn.setIcon(tool_icon('pin', icon_hex, 15))
        self.more_btn.setIcon(tool_icon('more', icon_hex, 15))
        self.close_btn.setIcon(tool_icon('close', icon_hex, 14))
        self.sb_link_color.setIcon(tool_icon('link', tk['accent'] if self.sb_link_color.isChecked() else tk['text_secondary'], 14))

        qss = f'''
            QWidget#lutifyOverlayStudio, QWidget#lutifyStudioScrollContent {{
                background: {tk['bg_main']};
                color: {tk['text_primary']};
                font-family: "{ui_font}";
                font-size: 12px;
            }}
            QScrollArea#lutifyStudioScroll {{
                background: {tk['bg_main']};
                border: none;
            }}
            QWidget#lutifyOverlayStudio QLabel {{
                background: transparent;
                color: {tk['text_primary']};
            }}
            QWidget#lutifyOverlayStudio QCheckBox {{
                background: transparent;
                color: {tk['text_primary']};
                spacing: 6px;
            }}
            QLabel#lutifyStudioTitle {{
                font-size: 13px;
                font-weight: 600;
                color: {tk['text_primary']};
            }}
            QLabel#lutifyMutedHint {{
                font-size: 11px;
                color: {tk['text_secondary']};
            }}
            QWidget#lutifyStudioSectionHeader {{
                background: {tk['bg_secondary']};
                border: 1px solid {tk['divider']};
                border-radius: 5px;
            }}
            QToolButton#lutifySectionExpand {{
                background: transparent;
                border: none;
                color: {tk['text_primary']};
                font-weight: 600;
                font-size: 12px;
                text-align: left;
                padding: 2px 4px;
            }}
            QToolButton#lutifySubGroupHeader {{
                background: transparent;
                border: none;
                color: {tk['text_secondary']};
                font-weight: 600;
                font-size: 11px;
                text-align: left;
                padding: 2px 0px;
            }}
            QToolButton#lutifyStudioIconBtn {{
                background: transparent;
                border: 1px solid transparent;
                border-radius: 5px;
            }}
            QToolButton#lutifyStudioIconBtn:hover {{ background: {tk['bg_hover']}; }}
            QToolButton#lutifyStudioIconBtn:checked {{
                background: {tk['bg_selected']};
                border: 1px solid {tk['accent_border']};
            }}
            QToolButton#lutifyStudioIconBtn::menu-indicator {{ image: none; width: 0; }}
            QWidget#lutifyOverlayStudio QComboBox,
            QWidget#lutifyOverlayStudio QDoubleSpinBox,
            QWidget#lutifyOverlayStudio QSpinBox,
            QWidget#lutifyOverlayStudio QLineEdit {{
                background: {tk['bg_input']};
                color: {tk['text_primary']};
                border: 1px solid {tk['divider']};
                border-radius: 5px;
                padding: 2px 6px;
            }}
            QWidget#lutifyOverlayStudio QComboBox:hover,
            QWidget#lutifyOverlayStudio QDoubleSpinBox:hover,
            QWidget#lutifyOverlayStudio QLineEdit:hover {{
                border-color: {tk['accent_border']};
            }}
            QWidget#lutifyOverlayStudio QPushButton {{
                background: {tk['bg_secondary']};
                color: {tk['text_primary']};
                border: 1px solid {tk['divider']};
                border-radius: 5px;
                padding: 3px 8px;
            }}
            QWidget#lutifyOverlayStudio QPushButton:hover {{ background: {tk['bg_hover']}; }}
            QWidget#lutifyOverlayStudio QPushButton#lutifyPrimaryBtn {{
                background: {tk['bg_selected']};
                color: {tk['accent']};
                border: 1px solid {tk['accent_border']};
                font-weight: 600;
            }}
            QWidget#lutifyOverlayStudio QPushButton#lutifySegmentBtn:checked {{
                background: {tk['bg_selected']};
                color: {tk['accent']};
                border: 1px solid {tk['accent_border']};
                font-weight: 600;
            }}
            QWidget#lutifyOverlayStudio QToolButton#lutifyNineGridCell {{
                background: {tk['bg_input']};
                color: {tk['text_secondary']};
                border: 1px solid {tk['divider']};
                border-radius: 4px;
            }}
            QWidget#lutifyOverlayStudio QToolButton#lutifyNineGridCell:hover {{ background: {tk['bg_hover']}; }}
            QWidget#lutifyOverlayStudio QToolButton#lutifyNineGridCell:checked {{
                background: {tk['bg_selected']};
                color: {tk['accent']};
                border: 1px solid {tk['accent_border']};
                font-weight: 700;
            }}
            QFrame#lutifyStudioDivider {{
                background: {tk['divider']};
                border: none;
            }}
        '''
        self.setStyleSheet(qss)
        self._scroll_content.setStyleSheet(qss)

    def _rebuild_preset_combo(self):
        with QSignalBlocker(self.preset_combo):
            self.preset_combo.clear()
            for name in BUILTIN_PRESETS:
                self.preset_combo.addItem(name, ('builtin', name))
            user_presets = load_user_presets()
            if user_presets:
                self.preset_combo.insertSeparator(self.preset_combo.count())
                for name in sorted(user_presets):
                    self.preset_combo.addItem(f'★ {name}', ('user', name))
            self.preset_combo.insertSeparator(self.preset_combo.count())
            self.preset_combo.addItem('+ Save Current Style…', ('action_save', ''))
            # Select current preset if matched
            for i in range(self.preset_combo.count()):
                data = self.preset_combo.itemData(i)
                if data and data[1] == self._config.preset_name:
                    self.preset_combo.setCurrentIndex(i)
                    break

    def set_config(self, cfg: OverlayConfig, *, record_history: bool = True, emit_signal: bool = True):
        self._config = cfg.clone()
        if record_history:
            self._history.push(self._config)
        self._syncing = True
        try:
            sb = self._config.scale_bar
            self._sections['scale_bar'].set_enabled_state(sb.visible)
            self._set_combo_data(self.sb_style_combo, sb.style)
            self.sb_mode_auto.setChecked(sb.length_mode != 'fixed')
            self.sb_mode_fixed.setChecked(sb.length_mode == 'fixed')
            self._fixed_len_row.setVisible(sb.length_mode == 'fixed')
            self.sb_fixed_len.setValue(sb.fixed_length)
            self.sb_fixed_unit.setCurrentText(sb.fixed_unit)
            self.sb_thickness.set_value(sb.bar_thickness)
            self._set_combo_data(self.sb_color_mode, sb.color_mode)
            self.sb_bar_color.set_color(sb.bar_color)
            self._bar_color_row.setVisible(sb.color_mode == 'custom')
            self.sb_bar_opacity.set_value(sb.bar_opacity * 100.0)
            self.sb_end_ticks.setChecked(sb.end_ticks)
            self.sb_tick_height.set_value(sb.tick_height)
            self.sb_tick_height.setVisible(sb.end_ticks or sb.style in ('classic', 'scientific'))
            self.sb_tick_thick.set_value(sb.tick_thickness)
            self.sb_tick_thick.setVisible(sb.end_ticks or sb.style in ('classic', 'scientific'))
            self._set_combo_data(self.sb_cap_combo, sb.line_cap)
            self._set_combo_data(self.sb_orient_combo, sb.orientation)

            self.sb_show_label.setChecked(sb.show_label)
            self.sb_show_value.setChecked(sb.show_value)
            self.sb_show_unit.setChecked(sb.show_unit)
            idx_f = self.sb_font_combo.findText(sb.font_family)
            if idx_f >= 0:
                self.sb_font_combo.setCurrentIndex(idx_f)
            self.sb_font_size.set_value(sb.font_size)
            self.sb_unit_size_pct.set_value(sb.unit_size_pct)
            self.sb_font_weight.setCurrentText(sb.font_weight)
            self.sb_label_color.set_color(sb.label_color)
            self.sb_link_color.setChecked(sb.link_label_color)
            self.sb_label_color.setEnabled(not sb.link_label_color)
            self.sb_label_opacity.set_value(sb.label_opacity * 100.0)
            self._set_combo_data(self.sb_label_pos, sb.label_position)
            self.sb_label_gap.set_value(sb.label_gap)
            self._set_combo_data(self.sb_label_align, sb.label_alignment)
            self._set_combo_data(self.sb_unit_mode, sb.unit_mode)
            self._set_combo_data(self.sb_decimals, sb.decimal_places)
            self.sb_letter_spacing.set_value(sb.letter_spacing)

            self.sb_nine_grid.set_position(sb.position)
            self.sb_margin_x.set_value(sb.margin_x)
            self.sb_margin_y.set_value(sb.margin_y)
            self.sb_snap_edge.setChecked(sb.snap_to_edge)
            self.sb_lock_pos.setChecked(sb.lock_position)

            self._set_combo_data(self.sb_outline_mode, sb.outline_mode)
            self.sb_text_outline.setChecked(sb.text_outline)
            self.sb_shadow.setChecked(sb.shadow_enabled)
            self.sb_bg_enabled.setChecked(sb.bg_enabled)
            self.sb_bg_color.set_color(sb.bg_color)
            self.sb_bg_opacity.set_value(sb.bg_opacity * 100.0)
            self.sb_bg_radius.set_value(sb.bg_radius)

            self._set_combo_data(self.sb_size_mode, sb.size_mode)
            self.sb_rel_width.set_value(sb.relative_width_pct)
            self.sb_lock_color.setChecked(sb.lock_color)
            self.sb_link_style.setChecked(sb.link_style)
            self.sb_link_pos.setChecked(sb.link_position)
            self.sb_link_len.setChecked(sb.link_physical_length)
            self._set_combo_data(self.apply_scope_combo, sb.visibility_scope)

            cl = self._config.channel_labels
            self._sections['channel_labels'].set_enabled_state(cl.visible)
            self._set_combo_data(self.cl_placement, cl.placement)
            self._set_combo_data(self.cl_position, cl.position)
            self.cl_font_size.set_value(cl.font_size)
            self.cl_use_ch_color.setChecked(cl.use_channel_color)
            self.cl_bg.setChecked(cl.bg_enabled)
            self.cl_outline.setChecked(cl.text_outline)
            self.cl_bg_opacity.set_value(cl.bg_opacity * 100.0)

            pb = self._config.panel_borders
            self._sections['panel_borders'].set_enabled_state(pb.visible)
            self.pb_width.set_value(pb.width)
            self.pb_opacity.set_value(pb.opacity * 100.0)
            self.pb_gap.set_value(pb.gap_px)
            self.pb_color.set_color(pb.color)

            ts = self._config.timestamp
            self._sections['timestamp'].set_enabled_state(ts.visible)
            self._set_combo_data(self.ts_pos, ts.position)
            self._set_combo_data(self.ts_format, ts.format_mode)
            self.ts_size.set_value(ts.font_size)
            self.ts_color.set_color(ts.color)
            self.ts_bg.setChecked(ts.bg_enabled)

            fc = self._config.frame_counter
            self._sections['frame_counter'].set_enabled_state(fc.visible)
            self._set_combo_data(self.fc_pos, fc.position)
            self.fc_size.set_value(fc.font_size)
            self.fc_bg.setChecked(fc.bg_enabled)

            ml = self._config.measurement_labels
            self._sections['measurement_labels'].set_enabled_state(ml.visible)
            self.ml_line_w.set_value(ml.line_width)
            self.ml_font_size.set_value(ml.font_size)
            self._set_combo_data(self.ml_endpoint, ml.endpoint_style)
            self._set_combo_data(self.ml_decimals, ml.decimals)
            self.ml_color.set_color(ml.color)
            self.ml_rotate.setChecked(ml.rotate_label_with_line)
            self.ml_bg.setChecked(ml.label_bg)

            ra = self._config.roi_appearance
            self._sections['roi_appearance'].set_enabled_state(ra.visible)
            self.roi_line_w.set_value(ra.line_width)
            self.roi_lbl_size.set_value(ra.label_font_size)
            self.roi_show_labels.setChecked(ra.show_labels)
            self.roi_badge_bg.setChecked(ra.badge_bg)

            xh = self._config.crosshair
            self._sections['crosshair'].set_enabled_state(xh.visible)
            self._set_combo_data(self.xh_mode, xh.mode)
            self.xh_color.set_color(xh.color)
            self.xh_opacity.set_value(xh.opacity * 100.0)

            gr = self._config.grid
            self._sections['grid'].set_enabled_state(gr.visible)
            self._set_combo_data(self.gr_mode, gr.mode)
            self.gr_spacing.set_value(gr.spacing)
            self.gr_opacity.set_value(gr.opacity * 100.0)
            self.gr_color.set_color(gr.color)

            wm = self._config.watermark
            self._sections['watermark'].set_enabled_state(wm.visible)
            self.wm_text.setText(wm.text)
            self.wm_opacity.set_value(wm.opacity * 100.0)

            hh = self._config.hover_hud
            self._sections['hover_hud'].set_enabled_state(hh.enabled_on_dwell)
            self.hh_alt.setChecked(hh.alt_hold_enabled)
            self.hh_dwell.set_value(hh.dwell_ms)
        finally:
            self._syncing = False

        tk = design_tokens(self._is_dark)
        self.sb_link_color.setIcon(tool_icon('link', tk['accent'] if self.sb_link_color.isChecked() else tk['text_secondary'], 14))
        self.preview.set_state(self._config)
        if emit_signal:
            self.config_changed.emit(self._config.clone())

    @staticmethod
    def _set_combo_data(combo: QComboBox, value):
        with QSignalBlocker(combo):
            idx = combo.findData(value)
            if idx >= 0:
                combo.setCurrentIndex(idx)

    # -----------------------------------------------------------------------
    # Handlers & Presets
    # -----------------------------------------------------------------------

    def _on_scale_bar_style_template_changed(self):
        if self._syncing:
            return
        key = self.sb_style_combo.currentData()
        if key:
            self._config.scale_bar.apply_style_template(key)
            self.set_config(self._config, record_history=True, emit_signal=True)

    def _on_custom_bar_color(self, hex_str: str):
        if self._syncing:
            return
        self._config.scale_bar.color_mode = 'custom'
        self._config.scale_bar.bar_color = hex_str
        self._on_ui_edited()

    def _on_custom_label_color(self, hex_str: str):
        if self._syncing:
            return
        self._config.scale_bar.link_label_color = False
        self._config.scale_bar.label_color = hex_str
        self._on_ui_edited()

    def _on_position_grid_clicked(self, pos_key: str):
        if self._syncing:
            return
        self._config.scale_bar.position = pos_key
        self._config.scale_bar.custom_offset_frac = None
        self._on_ui_edited()

    def _on_ui_edited(self, *_args):
        if self._syncing:
            return
        sb = self._config.scale_bar
        sb.visible = bool(self._sections['scale_bar'].enable_cb.isChecked())
        sb.length_mode = 'fixed' if self.sb_mode_fixed.isChecked() else 'auto'
        self._fixed_len_row.setVisible(sb.length_mode == 'fixed')
        sb.fixed_length = float(self.sb_fixed_len.value())
        sb.fixed_unit = str(self.sb_fixed_unit.currentText())
        sb.bar_thickness = float(self.sb_thickness.value())
        sb.color_mode = str(self.sb_color_mode.currentData() or 'white')
        sb.bar_color = self.sb_bar_color.color()
        self._bar_color_row.setVisible(sb.color_mode == 'custom')
        sb.bar_opacity = float(self.sb_bar_opacity.value()) / 100.0
        sb.end_ticks = bool(self.sb_end_ticks.isChecked())
        sb.tick_height = float(self.sb_tick_height.value())
        sb.tick_thickness = float(self.sb_tick_thick.value())
        self.sb_tick_height.setVisible(sb.end_ticks or sb.style in ('classic', 'scientific'))
        self.sb_tick_thick.setVisible(sb.end_ticks or sb.style in ('classic', 'scientific'))
        sb.line_cap = str(self.sb_cap_combo.currentData() or 'square')
        sb.orientation = str(self.sb_orient_combo.currentData() or 'horizontal')

        sb.show_label = bool(self.sb_show_label.isChecked())
        sb.show_value = bool(self.sb_show_value.isChecked())
        sb.show_unit = bool(self.sb_show_unit.isChecked())
        sb.font_family = str(self.sb_font_combo.currentText())
        sb.font_size = float(self.sb_font_size.value())
        sb.unit_size_pct = float(self.sb_unit_size_pct.value())
        sb.font_weight = str(self.sb_font_weight.currentText())
        sb.link_label_color = bool(self.sb_link_color.isChecked())
        self.sb_label_color.setEnabled(not sb.link_label_color)
        sb.label_color = self.sb_label_color.color()
        sb.label_opacity = float(self.sb_label_opacity.value()) / 100.0
        sb.label_position = str(self.sb_label_pos.currentData() or 'above')
        sb.label_gap = float(self.sb_label_gap.value())
        sb.label_alignment = str(self.sb_label_align.currentData() or 'center')
        sb.unit_mode = str(self.sb_unit_mode.currentData() or 'auto')
        sb.decimal_places = str(self.sb_decimals.currentData() or 'auto')
        sb.letter_spacing = float(self.sb_letter_spacing.value())

        sb.margin_x = float(self.sb_margin_x.value())
        sb.margin_y = float(self.sb_margin_y.value())
        sb.snap_to_edge = bool(self.sb_snap_edge.isChecked())
        sb.lock_position = bool(self.sb_lock_pos.isChecked())

        sb.outline_mode = str(self.sb_outline_mode.currentData() or 'auto')
        sb.text_outline = bool(self.sb_text_outline.isChecked())
        sb.shadow_enabled = bool(self.sb_shadow.isChecked())
        sb.bg_enabled = bool(self.sb_bg_enabled.isChecked())
        sb.bg_color = self.sb_bg_color.color()
        sb.bg_opacity = float(self.sb_bg_opacity.value()) / 100.0
        sb.bg_radius = float(self.sb_bg_radius.value())

        sb.size_mode = str(self.sb_size_mode.currentData() or 'adaptive')
        sb.relative_width_pct = float(self.sb_rel_width.value())
        sb.lock_color = bool(self.sb_lock_color.isChecked())
        sb.link_style = bool(self.sb_link_style.isChecked())
        sb.link_position = bool(self.sb_link_pos.isChecked())
        sb.link_physical_length = bool(self.sb_link_len.isChecked())
        sb.visibility_scope = str(self.apply_scope_combo.currentData() or 'all')

        cl = self._config.channel_labels
        cl.visible = bool(self._sections['channel_labels'].enable_cb.isChecked())
        cl.placement = str(self.cl_placement.currentData() or 'inside')
        cl.position = str(self.cl_position.currentData() or 'top_left')
        cl.font_size = float(self.cl_font_size.value())
        cl.use_channel_color = bool(self.cl_use_ch_color.isChecked())
        cl.bg_enabled = bool(self.cl_bg.isChecked())
        cl.text_outline = bool(self.cl_outline.isChecked())
        cl.bg_opacity = float(self.cl_bg_opacity.value()) / 100.0

        pb = self._config.panel_borders
        pb.visible = bool(self._sections['panel_borders'].enable_cb.isChecked())
        pb.width = float(self.pb_width.value())
        pb.opacity = float(self.pb_opacity.value()) / 100.0
        pb.gap_px = float(self.pb_gap.value())
        pb.color = self.pb_color.color()

        ts = self._config.timestamp
        ts.visible = bool(self._sections['timestamp'].enable_cb.isChecked())
        ts.position = str(self.ts_pos.currentData() or 'top_right')
        ts.format_mode = str(self.ts_format.currentData() or 'auto')
        ts.font_size = float(self.ts_size.value())
        ts.color = self.ts_color.color()
        ts.bg_enabled = bool(self.ts_bg.isChecked())

        fc = self._config.frame_counter
        fc.visible = bool(self._sections['frame_counter'].enable_cb.isChecked())
        fc.position = str(self.fc_pos.currentData() or 'bottom_left')
        fc.font_size = float(self.fc_size.value())
        fc.bg_enabled = bool(self.fc_bg.isChecked())

        ml = self._config.measurement_labels
        ml.visible = bool(self._sections['measurement_labels'].enable_cb.isChecked())
        ml.line_width = float(self.ml_line_w.value())
        ml.font_size = float(self.ml_font_size.value())
        ml.endpoint_style = str(self.ml_endpoint.currentData() or 'ticks')
        ml.decimals = str(self.ml_decimals.currentData() or 'auto')
        ml.color = self.ml_color.color()
        ml.rotate_label_with_line = bool(self.ml_rotate.isChecked())
        ml.label_bg = bool(self.ml_bg.isChecked())

        ra = self._config.roi_appearance
        ra.visible = bool(self._sections['roi_appearance'].enable_cb.isChecked())
        ra.line_width = float(self.roi_line_w.value())
        ra.label_font_size = float(self.roi_lbl_size.value())
        ra.show_labels = bool(self.roi_show_labels.isChecked())
        ra.badge_bg = bool(self.roi_badge_bg.isChecked())

        xh = self._config.crosshair
        xh.visible = bool(self._sections['crosshair'].enable_cb.isChecked())
        xh.mode = str(self.xh_mode.currentData() or 'center')
        xh.color = self.xh_color.color()
        xh.opacity = float(self.xh_opacity.value()) / 100.0

        gr = self._config.grid
        gr.visible = bool(self._sections['grid'].enable_cb.isChecked())
        gr.mode = str(self.gr_mode.currentData() or 'physical')
        gr.spacing = float(self.gr_spacing.value())
        gr.opacity = float(self.gr_opacity.value()) / 100.0
        gr.color = self.gr_color.color()

        wm = self._config.watermark
        wm.visible = bool(self._sections['watermark'].enable_cb.isChecked())
        wm.text = self.wm_text.text()
        wm.opacity = float(self.wm_opacity.value()) / 100.0

        hh = self._config.hover_hud
        hh.enabled_on_dwell = bool(self._sections['hover_hud'].enable_cb.isChecked())
        hh.alt_hold_enabled = bool(self.hh_alt.isChecked())
        hh.dwell_ms = int(round(self.hh_dwell.value()))

        tk = design_tokens(self._is_dark)
        self.sb_link_color.setIcon(tool_icon('link', tk['accent'] if sb.link_label_color else tk['text_secondary'], 14))
        self._history.push(self._config)
        self.preview.set_state(self._config)
        self.config_changed.emit(self._config.clone())

    def _on_preset_selected(self, index: int):
        if self._syncing or index < 0:
            return
        data = self.preset_combo.itemData(index)
        if not data:
            return
        kind, name = data
        if kind == 'action_save':
            self._save_custom_preset()
            return
        if kind == 'builtin' and name in BUILTIN_PRESETS:
            # Preserve custom channel aliases when switching style preset
            aliases = dict(self._config.channel_labels.custom_names)
            cfg = BUILTIN_PRESETS[name].clone()
            cfg.channel_labels.custom_names = aliases
            self.set_config(cfg, record_history=True, emit_signal=True)
        elif kind == 'user':
            user_presets = load_user_presets()
            if name in user_presets:
                aliases = dict(self._config.channel_labels.custom_names)
                cfg = user_presets[name].clone()
                cfg.channel_labels.custom_names = aliases
                self.set_config(cfg, record_history=True, emit_signal=True)

    def _save_custom_preset(self):
        name, ok = QInputDialog.getText(self, 'Save Overlay Preset', 'Preset name (e.g. IP3R Imaging, Lab Meeting):')
        if not ok or not name.strip():
            self._rebuild_preset_combo()
            return
        clean = name.strip()
        save_user_preset(clean, self._config)
        self._config.preset_name = clean
        self._rebuild_preset_combo()

    def _delete_custom_preset(self):
        data = self.preset_combo.currentData()
        if not data or data[0] != 'user':
            QMessageBox.information(self, 'Delete Preset', 'Select one of your custom presets (★) first.')
            return
        delete_user_preset(data[1])
        self._rebuild_preset_combo()

    def _export_preset(self):
        path, _ = QFileDialog.getSaveFileName(self, 'Export Overlay Preset', f'{self._config.preset_name}.json', 'JSON Preset (*.json)')
        if path:
            export_preset_file(path, self._config.preset_name, self._config)

    def _import_preset(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Import Overlay Preset', '', 'JSON Preset (*.json)')
        if not path:
            return
        try:
            name, cfg = import_preset_file(path)
            save_user_preset(name, cfg)
            self.set_config(cfg, record_history=True, emit_signal=True)
            self._rebuild_preset_combo()
        except Exception as exc:
            QMessageBox.warning(self, 'Import Failed', str(exc))

    def _save_as_default(self):
        save_default_overlay_config(self._config)
        QMessageBox.information(self, 'Saved as Default', 'Current Overlay Studio style has been saved as your default.')

    def _reset_to_default(self):
        self.set_config(BUILTIN_PRESETS['Lutify Default'].clone(), record_history=True, emit_signal=True)
        self._rebuild_preset_combo()

    def undo(self):
        prev = self._history.undo()
        if prev is not None:
            self.set_config(prev, record_history=False, emit_signal=True)

    def redo(self):
        nxt = self._history.redo()
        if nxt is not None:
            self.set_config(nxt, record_history=False, emit_signal=True)

    def _on_close(self):
        self.close_requested.emit()
        self.hide()
