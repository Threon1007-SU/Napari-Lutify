"""Unified Overlay Studio configuration, presets, design tokens, and shared layout math.

This module is the single source of truth for scale bars, channel labels, panel borders,
timestamps, frame counters, measurement labels, ROI appearance, crosshairs, grids,
watermarks, and hover HUDs across both the live napari canvas and publication/video exports.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
import json
from math import floor, log10
import os
from pathlib import Path
import sys
import uuid

import numpy as np


# ---------------------------------------------------------------------------
# Section X: Unified Lutify Design System Tokens
# ---------------------------------------------------------------------------

DARK_TOKENS: dict[str, str] = {
    'bg_main': '#202124',
    'bg_secondary': '#282A2E',
    'bg_input': '#303236',
    'bg_hover': '#393D44',
    'bg_selected': '#293E50',
    'accent': '#93D4FF',
    'accent_border': '#4E82AE',
    'text_primary': '#E6E9ED',
    'text_secondary': '#A5AEBB',
    'divider': '#3F434A',
    'canvas': '#000000',
}

LIGHT_TOKENS: dict[str, str] = {
    'bg_main': '#FBFBFC',
    'bg_secondary': '#F3F4F6',
    'bg_input': '#FFFFFF',
    'bg_hover': '#E8EBEF',
    'bg_selected': '#E1F0FF',
    'accent': '#005C9F',
    'accent_border': '#7CB8EE',
    'text_primary': '#202226',
    'text_secondary': '#5E6570',
    'divider': '#D8DCE2',
    'canvas': '#000000',
}


def system_ui_font_family() -> str:
    if sys.platform == 'win32':
        return 'Segoe UI'
    if sys.platform == 'darwin':
        return 'SF Pro Text'
    return 'DejaVu Sans'


def default_overlay_font_family() -> str:
    if sys.platform == 'win32':
        return 'Arial'
    if sys.platform == 'darwin':
        return 'Helvetica Neue'
    return 'DejaVu Sans'


def design_tokens(is_dark: bool) -> dict[str, str]:
    return DARK_TOKENS if is_dark else LIGHT_TOKENS


# ---------------------------------------------------------------------------
# Overlay Style Dataclasses (Scale Bar + Full Overlay Studio)
# ---------------------------------------------------------------------------

SCALE_BAR_STYLES = (
    ('minimal', 'Minimal'),
    ('classic', 'Classic'),
    ('publication', 'Publication (Bar Only)'),
    ('compact', 'Compact'),
    ('scientific', 'Scientific (Graduated)'),
    ('contrast', 'High Contrast'),
)

SIZE_MODES = (
    ('adaptive', 'Adaptive'),
    ('screen', 'Screen (Fixed px)'),
    ('relative', 'Relative (% Width)'),
    ('publication', 'Publication (pt)'),
)

COLOR_MODES = (
    ('white', 'White'),
    ('black', 'Black'),
    ('auto_contrast', 'Auto Contrast'),
    ('channel', 'Channel Color'),
    ('custom', 'Custom'),
)

POSITIONS_9 = (
    'top_left', 'top_center', 'top_right',
    'middle_left', 'center', 'middle_right',
    'bottom_left', 'bottom_center', 'bottom_right',
)

LABEL_POSITIONS = ('above', 'below', 'left', 'right')
FONT_WEIGHTS = ('Light', 'Regular', 'Medium', 'Bold')
UNIT_MODES = ('auto', 'nm', 'µm', 'mm', 'cm', 'px')
DECIMAL_MODES = ('auto', '0', '1', '2', '3')
VISIBILITY_SCOPES = (
    ('all', 'All Panels'),
    ('merge_only', 'Merge Only'),
    ('channels_only', 'Channel Panels Only'),
    ('selected_only', 'Selected Panels'),
    ('none', 'None'),
)

# Conversion factors relative to 1 micrometer
_UNIT_TO_UM = {
    'nm': 1e-3,
    'µm': 1.0,
    'um': 1.0,
    'μm': 1.0,
    'mm': 1e3,
    'cm': 1e4,
}


def normalize_unit_symbol(unit: str) -> str:
    u = str(unit or 'auto').strip()
    if u in ('um', 'μm', 'µm'):
        return 'µm'
    if u in ('auto', 'nm', 'mm', 'cm', 'px'):
        return u
    return 'µm'


@dataclass
class ScaleBarStyle:
    visible: bool = True
    style: str = 'minimal'                  # minimal | classic | publication | compact | scientific | contrast
    # Length
    length_mode: str = 'auto'               # auto | fixed
    fixed_length: float = 10.0
    fixed_unit: str = 'µm'                  # nm | µm | mm | cm | px
    # Bar element
    bar_thickness: float = 3.0              # 0.5–20 px (or pt in publication mode)
    color_mode: str = 'white'               # white | black | auto_contrast | channel | custom
    bar_color: str = '#FFFFFF'
    bar_opacity: float = 1.0                # 0–1
    lock_color: bool = False                # freeze Auto Contrast color during playback
    end_ticks: bool = False
    tick_height: float = 8.0                # 2–30 px
    tick_thickness: float = 0.0             # 0 = follow bar_thickness
    line_cap: str = 'square'                # square | round
    orientation: str = 'horizontal'         # horizontal | vertical
    outline_mode: str = 'auto'              # auto | on | off
    outline_color: str = '#000000'
    outline_width: float = 1.0
    outline_opacity: float = 0.55
    shadow_enabled: bool = False
    # Label element (Value + Unit independently controllable)
    show_label: bool = True
    show_value: bool = True
    show_unit: bool = True
    font_family: str = field(default_factory=default_overlay_font_family)
    font_size: float = 14.0                 # 6–72 px
    font_weight: str = 'Regular'            # Light | Regular | Medium | Bold
    label_color: str = '#FFFFFF'
    link_label_color: bool = True
    label_opacity: float = 1.0
    decimal_places: str = 'auto'            # auto | 0 | 1 | 2 | 3
    unit_mode: str = 'auto'                 # auto | nm | µm | mm | cm | px
    unit_size_pct: float = 100.0            # 50–120% relative to value font size, shared baseline
    letter_spacing: float = 0.0             # px
    label_position: str = 'above'           # above | below | left | right
    label_gap: float = 6.0                  # px beyond glyph descent
    label_alignment: str = 'center'         # left | center | right
    text_outline: bool = True
    # Background pill
    bg_enabled: bool = False
    bg_color: str = '#000000'
    bg_opacity: float = 0.52
    bg_radius: float = 6.0
    bg_padding_x: float = 10.0
    bg_padding_y: float = 6.0
    # Position & Alignment
    position: str = 'bottom_right'          # 9-grid position
    margin_x: float = 16.0
    margin_y: float = 16.0
    snap_to_edge: bool = True
    lock_position: bool = True
    custom_offset_frac: tuple[float, float] | None = None  # normalized (fx, fy) inside tile when dragged
    # Cross-device Size Mode
    size_mode: str = 'adaptive'             # adaptive | screen | relative | publication
    relative_width_pct: float = 15.0        # target auto length % of visible tile width
    # Multi-panel management
    visibility_scope: str = 'all'           # all | merge_only | channels_only | selected_only | none
    link_style: bool = True
    link_position: bool = True
    link_physical_length: bool = True

    def apply_style_template(self, style_key: str):
        """Switch structural scale bar layout preset (Minimal, Classic, Publication, Compact, Scientific, Contrast)."""
        key = str(style_key).strip().lower()
        self.style = key
        if key == 'minimal':
            self.end_ticks = False
            self.show_label = True
            self.show_value = True
            self.show_unit = True
            self.label_position = 'above'
            self.bg_enabled = False
        elif key == 'classic':
            self.end_ticks = True
            self.tick_height = 8.0
            self.tick_thickness = 0.0
            self.bar_thickness = min(self.bar_thickness, 2.5)
            self.show_label = True
            self.show_value = True
            self.show_unit = True
            self.label_position = 'above'
            self.bg_enabled = False
        elif key == 'publication':
            self.end_ticks = False
            self.show_label = False
            self.bg_enabled = False
        elif key == 'compact':
            self.end_ticks = False
            self.show_label = True
            self.show_value = True
            self.show_unit = True
            self.label_position = 'right'
            self.label_gap = 8.0
            self.bg_enabled = False
        elif key == 'scientific':
            self.end_ticks = True
            self.tick_height = 8.0
            self.bar_thickness = min(self.bar_thickness, 2.0)
            self.show_label = True
            self.show_value = True
            self.show_unit = True
            self.label_position = 'above'
            self.bg_enabled = False
        elif key == 'contrast':
            self.end_ticks = False
            self.show_label = True
            self.show_value = True
            self.show_unit = True
            self.label_position = 'above'
            self.bg_enabled = True
            self.bg_color = '#000000'
            self.bg_opacity = 0.58
            self.bg_radius = 6.0


@dataclass
class ChannelLabelStyle:
    visible: bool = True
    placement: str = 'inside'               # inside | outside
    position: str = 'top_left'              # top_left | top_right | bottom_left | bottom_right
    font_family: str = field(default_factory=default_overlay_font_family)
    font_size: float = 13.0
    font_weight: str = 'Medium'
    use_channel_color: bool = True
    custom_color: str = '#FFFFFF'
    merge_color: str = '#FFFFFF'
    merge_text: str = 'Merge'
    opacity: float = 1.0
    text_outline: bool = True
    bg_enabled: bool = True
    bg_color: str = '#000000'
    bg_opacity: float = 0.42
    margin_x: float = 10.0
    margin_y: float = 8.0
    custom_names: dict[str, str] = field(default_factory=dict)  # original_key -> display alias


@dataclass
class PanelBorderStyle:
    visible: bool = True
    width: float = 1.0
    color: str = '#FFFFFF'
    opacity: float = 0.70
    gap_px: float = 8.0
    canvas_bg: str = '#000000'


@dataclass
class TimestampStyle:
    visible: bool = False
    position: str = 'top_right'
    font_family: str = field(default_factory=default_overlay_font_family)
    font_size: float = 13.0
    font_weight: str = 'Regular'
    color: str = '#FFFFFF'
    opacity: float = 0.95
    format_mode: str = 'auto'               # auto | sec | mmss | frame
    bg_enabled: bool = True
    bg_opacity: float = 0.45
    margin_x: float = 12.0
    margin_y: float = 10.0


@dataclass
class FrameCounterStyle:
    visible: bool = False
    position: str = 'bottom_left'
    font_family: str = field(default_factory=default_overlay_font_family)
    font_size: float = 12.0
    font_weight: str = 'Regular'
    color: str = '#E6E9ED'
    opacity: float = 0.90
    bg_enabled: bool = True
    bg_opacity: float = 0.45
    margin_x: float = 12.0
    margin_y: float = 10.0


@dataclass
class MeasurementOverlayStyle:
    visible: bool = True
    line_width: float = 2.0
    line_style: str = 'solid'               # solid | dashed
    endpoint_style: str = 'ticks'           # ticks | dots | arrows | engineering | none
    font_family: str = field(default_factory=default_overlay_font_family)
    font_size: float = 12.0
    font_weight: str = 'Regular'
    color: str = '#FFFFFF'
    decimals: str = 'auto'                  # auto | 0 | 1 | 2 | 3
    rotate_label_with_line: bool = False
    label_bg: bool = True
    label_bg_opacity: float = 0.55
    roi_badge_position: str = 'center'      # center | outside | hidden


@dataclass
class ROIAppearanceStyle:
    visible: bool = True
    line_width: float = 1.8
    fill_opacity: float = 0.10
    show_labels: bool = True
    label_font_size: float = 11.5
    badge_bg: bool = True
    badge_bg_opacity: float = 0.55


@dataclass
class CrosshairStyle:
    visible: bool = False
    mode: str = 'center'                    # center | cursor
    color: str = '#93D4FF'
    opacity: float = 0.65
    line_width: float = 1.0
    line_style: str = 'dashed'              # solid | dashed


@dataclass
class GridStyle:
    visible: bool = False
    mode: str = 'physical'                  # physical | pixels
    spacing: float = 20.0                   # µm or px
    color: str = '#FFFFFF'
    opacity: float = 0.22
    line_width: float = 1.0


@dataclass
class WatermarkStyle:
    visible: bool = False
    text: str = ''
    position: str = 'bottom_left'
    font_family: str = field(default_factory=default_overlay_font_family)
    font_size: float = 11.0
    color: str = '#FFFFFF'
    opacity: float = 0.35
    margin_x: float = 12.0
    margin_y: float = 10.0


@dataclass
class HoverHUDStyle:
    enabled_on_dwell: bool = False          # Default OFF; Alt-hold shows temporarily
    dwell_ms: int = 400
    alt_hold_enabled: bool = True


@dataclass
class OverlayConfig:
    preset_name: str = 'Lutify Default'
    scale_bar: ScaleBarStyle = field(default_factory=ScaleBarStyle)
    channel_labels: ChannelLabelStyle = field(default_factory=ChannelLabelStyle)
    panel_borders: PanelBorderStyle = field(default_factory=PanelBorderStyle)
    timestamp: TimestampStyle = field(default_factory=TimestampStyle)
    frame_counter: FrameCounterStyle = field(default_factory=FrameCounterStyle)
    measurement_labels: MeasurementOverlayStyle = field(default_factory=MeasurementOverlayStyle)
    roi_appearance: ROIAppearanceStyle = field(default_factory=ROIAppearanceStyle)
    crosshair: CrosshairStyle = field(default_factory=CrosshairStyle)
    grid: GridStyle = field(default_factory=GridStyle)
    watermark: WatermarkStyle = field(default_factory=WatermarkStyle)
    hover_hud: HoverHUDStyle = field(default_factory=HoverHUDStyle)

    def clone(self) -> 'OverlayConfig':
        return OverlayConfig.from_dict(self.to_dict())

    def to_dict(self) -> dict:
        data = asdict(self)
        # Convert tuple cleanly for JSON
        off = self.scale_bar.custom_offset_frac
        data['scale_bar']['custom_offset_frac'] = list(off) if off is not None else None
        return data

    @classmethod
    def from_dict(cls, data: dict | None) -> 'OverlayConfig':
        if not isinstance(data, dict):
            return cls()
        def _load(dc_cls, sub):
            if not isinstance(sub, dict):
                return dc_cls()
            valid = set(dc_cls.__dataclass_fields__.keys())
            kwargs = {k: v for k, v in sub.items() if k in valid}
            if dc_cls is ScaleBarStyle and kwargs.get('custom_offset_frac') is not None:
                raw = kwargs['custom_offset_frac']
                kwargs['custom_offset_frac'] = (float(raw[0]), float(raw[1])) if len(raw) == 2 else None
            if dc_cls is ChannelLabelStyle and 'custom_names' in kwargs:
                kwargs['custom_names'] = dict(kwargs['custom_names'] or {})
            return dc_cls(**kwargs)
        return cls(
            preset_name=str(data.get('preset_name', 'Lutify Default')),
            scale_bar=_load(ScaleBarStyle, data.get('scale_bar')),
            channel_labels=_load(ChannelLabelStyle, data.get('channel_labels')),
            panel_borders=_load(PanelBorderStyle, data.get('panel_borders')),
            timestamp=_load(TimestampStyle, data.get('timestamp')),
            frame_counter=_load(FrameCounterStyle, data.get('frame_counter')),
            measurement_labels=_load(MeasurementOverlayStyle, data.get('measurement_labels')),
            roi_appearance=_load(ROIAppearanceStyle, data.get('roi_appearance')),
            crosshair=_load(CrosshairStyle, data.get('crosshair')),
            grid=_load(GridStyle, data.get('grid')),
            watermark=_load(WatermarkStyle, data.get('watermark')),
            hover_hud=_load(HoverHUDStyle, data.get('hover_hud')),
        )


# ---------------------------------------------------------------------------
# Built-in Presets & Persistent User Preset Store (Section VIII)
# ---------------------------------------------------------------------------

def _make_builtin_presets() -> dict[str, OverlayConfig]:
    presets: dict[str, OverlayConfig] = {}

    # 1. Lutify Default: 14px Regular, 3px bar, Minimal clean
    c = OverlayConfig(preset_name='Lutify Default')
    c.scale_bar = ScaleBarStyle(
        style='minimal', font_size=14.0, font_weight='Regular', bar_thickness=3.0,
        end_ticks=False, label_gap=6.0, outline_mode='auto', size_mode='adaptive',
    )
    presets['Lutify Default'] = c

    # 2. Minimal: 12px Regular, 2px bar, ultra-clean
    c = OverlayConfig(preset_name='Minimal')
    c.scale_bar = ScaleBarStyle(
        style='minimal', font_size=12.0, font_weight='Regular', bar_thickness=2.0,
        end_ticks=False, label_gap=5.0, outline_mode='auto', size_mode='adaptive',
    )
    presets['Minimal'] = c

    # 3. Publication: 8pt Arial, 1.5pt bar, Publication size mode
    c = OverlayConfig(preset_name='Publication')
    c.scale_bar = ScaleBarStyle(
        style='minimal', font_family='Arial', font_size=8.0, font_weight='Regular',
        bar_thickness=1.5, end_ticks=False, label_gap=4.0, outline_mode='off',
        text_outline=False, size_mode='publication', margin_x=14.0, margin_y=14.0,
    )
    c.channel_labels.font_family = 'Arial'
    c.channel_labels.font_size = 11.0
    c.channel_labels.bg_enabled = False
    presets['Publication'] = c

    # 4. Presentation: 20px Medium, 5px bar, high visibility for talks
    c = OverlayConfig(preset_name='Presentation')
    c.scale_bar = ScaleBarStyle(
        style='minimal', font_size=20.0, font_weight='Medium', bar_thickness=5.0,
        end_ticks=False, label_gap=8.0, outline_mode='on', shadow_enabled=True,
        size_mode='screen', margin_x=20.0, margin_y=20.0,
    )
    c.channel_labels.font_size = 16.0
    c.channel_labels.font_weight = 'Bold'
    presets['Presentation'] = c

    # 5. Classic: 14px Regular, 2px bar with slender end ticks
    c = OverlayConfig(preset_name='Classic')
    c.scale_bar = ScaleBarStyle(
        style='classic', font_size=14.0, font_weight='Regular', bar_thickness=2.0,
        end_ticks=True, tick_height=8.0, label_gap=6.0, size_mode='adaptive',
    )
    presets['Classic'] = c

    # 6. Bar Only: Hidden label, 4px crisp bar (for Figure Legend descriptions)
    c = OverlayConfig(preset_name='Bar Only')
    c.scale_bar = ScaleBarStyle(
        style='publication', show_label=False, bar_thickness=4.0,
        end_ticks=False, bg_enabled=False, size_mode='adaptive',
    )
    presets['Bar Only'] = c

    # 7. Compact: Label placed to the right of the bar
    c = OverlayConfig(preset_name='Compact')
    c.scale_bar = ScaleBarStyle(
        style='compact', font_size=12.0, font_weight='Regular', bar_thickness=2.5,
        label_position='right', label_gap=8.0, end_ticks=False, size_mode='adaptive',
    )
    presets['Compact'] = c

    # 8. Scientific: Graduated 0 — 5 — 10 µm scale with center tick
    c = OverlayConfig(preset_name='Scientific')
    c.scale_bar = ScaleBarStyle(
        style='scientific', font_size=12.0, font_weight='Regular', bar_thickness=2.0,
        end_ticks=True, tick_height=8.0, label_gap=6.0, size_mode='adaptive',
    )
    presets['Scientific'] = c

    # 9. High Contrast: 15px Medium, 4px bar with soft rounded dark pill backdrop
    c = OverlayConfig(preset_name='High Contrast')
    c.scale_bar = ScaleBarStyle(
        style='contrast', font_size=15.0, font_weight='Medium', bar_thickness=4.0,
        end_ticks=False, bg_enabled=True, bg_color='#000000', bg_opacity=0.60,
        bg_radius=6.0, label_gap=6.0, size_mode='adaptive',
    )
    presets['High Contrast'] = c

    return presets


BUILTIN_PRESETS: dict[str, OverlayConfig] = _make_builtin_presets()


def overlay_config_dir() -> Path:
    root = Path.home() / '.napari_lutify'
    root.mkdir(parents=True, exist_ok=True)
    return root


def _atomic_write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.{uuid.uuid4().hex[:8]}.tmp')
    try:
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def load_user_presets(store_path: Path | None = None) -> dict[str, OverlayConfig]:
    p = store_path or (overlay_config_dir() / 'overlay_presets.json')
    if not p.is_file():
        return {}
    try:
        raw = json.loads(p.read_text(encoding='utf-8'))
        out: dict[str, OverlayConfig] = {}
        for name, cfg_dict in (raw.get('presets') or {}).items():
            cfg = OverlayConfig.from_dict(cfg_dict)
            cfg.preset_name = str(name)
            out[str(name)] = cfg
        return out
    except Exception:
        return {}


def save_user_preset(name: str, config: OverlayConfig, store_path: Path | None = None) -> None:
    p = store_path or (overlay_config_dir() / 'overlay_presets.json')
    existing = load_user_presets(p)
    cloned = config.clone()
    cloned.preset_name = name
    existing[name] = cloned
    _atomic_write_json(p, {'schema_version': 1, 'presets': {k: v.to_dict() for k, v in existing.items()}})


def delete_user_preset(name: str, store_path: Path | None = None) -> bool:
    p = store_path or (overlay_config_dir() / 'overlay_presets.json')
    existing = load_user_presets(p)
    if name not in existing:
        return False
    del existing[name]
    _atomic_write_json(p, {'schema_version': 1, 'presets': {k: v.to_dict() for k, v in existing.items()}})
    return True


def export_preset_file(path: str | Path, name: str, config: OverlayConfig) -> None:
    cloned = config.clone()
    cloned.preset_name = name
    _atomic_write_json(Path(path), {'schema_version': 1, 'name': name, 'config': cloned.to_dict()})


def import_preset_file(path: str | Path) -> tuple[str, OverlayConfig]:
    raw = json.loads(Path(path).read_text(encoding='utf-8'))
    if 'config' in raw and isinstance(raw['config'], dict):
        cfg = OverlayConfig.from_dict(raw['config'])
        name = str(raw.get('name') or cfg.preset_name or Path(path).stem)
    else:
        cfg = OverlayConfig.from_dict(raw)
        name = str(cfg.preset_name or Path(path).stem)
    cfg.preset_name = name
    return name, cfg


def load_default_overlay_config(store_path: Path | None = None) -> OverlayConfig:
    p = store_path or (overlay_config_dir() / 'overlay_default.json')
    if not p.is_file():
        return BUILTIN_PRESETS['Lutify Default'].clone()
    try:
        return OverlayConfig.from_dict(json.loads(p.read_text(encoding='utf-8')))
    except Exception:
        return BUILTIN_PRESETS['Lutify Default'].clone()


def save_default_overlay_config(config: OverlayConfig, store_path: Path | None = None) -> None:
    p = store_path or (overlay_config_dir() / 'overlay_default.json')
    _atomic_write_json(p, config.to_dict())


# ---------------------------------------------------------------------------
# Undo / Redo History for Overlay Studio (Ctrl+Z / Ctrl+Y)
# ---------------------------------------------------------------------------

class OverlayConfigHistory:
    def __init__(self, initial: OverlayConfig, max_depth: int = 50):
        self._stack: list[dict] = [initial.to_dict()]
        self._index: int = 0
        self._max_depth = max(5, int(max_depth))

    def push(self, cfg: OverlayConfig):
        snap = cfg.to_dict()
        if snap == self._stack[self._index]:
            return
        del self._stack[self._index + 1:]
        self._stack.append(snap)
        if len(self._stack) > self._max_depth:
            self._stack.pop(0)
        self._index = len(self._stack) - 1

    @property
    def can_undo(self) -> bool:
        return self._index > 0

    @property
    def can_redo(self) -> bool:
        return self._index + 1 < len(self._stack)

    def undo(self) -> OverlayConfig | None:
        if not self.can_undo:
            return None
        self._index -= 1
        return OverlayConfig.from_dict(self._stack[self._index])

    def redo(self) -> OverlayConfig | None:
        if not self.can_redo:
            return None
        self._index += 1
        return OverlayConfig.from_dict(self._stack[self._index])


# ---------------------------------------------------------------------------
# Shared Scale Bar Math Engine (Live Canvas + Figure Export + Video Export)
# ---------------------------------------------------------------------------

# Adaptive size lookup breakpoints (visible tile width in logical px -> font, thickness, gap, margin)
_ADAPTIVE_ANCHORS_W = np.array([200.0, 275.0, 475.0, 800.0, 1300.0, 1700.0], dtype=float)
_ADAPTIVE_FONT = np.array([10.0, 10.0, 12.0, 14.0, 16.0, 18.0], dtype=float)
_ADAPTIVE_THICK = np.array([2.0, 2.0, 2.0, 3.0, 4.0, 5.0], dtype=float)
_ADAPTIVE_GAP = np.array([4.0, 4.0, 5.0, 6.0, 7.0, 8.0], dtype=float)
_ADAPTIVE_MARGIN = np.array([8.0, 8.0, 12.0, 16.0, 20.0, 24.0], dtype=float)


@dataclass(frozen=True)
class ResolvedBarMetrics:
    font_size_px: float
    unit_font_size_px: float
    bar_thickness_px: float
    tick_height_px: float
    tick_thickness_px: float
    label_gap_px: float
    margin_x_px: float
    margin_y_px: float
    effective_label_position: str
    hide_label_auto: bool


def resolve_scale_bar_metrics(
    tile_width_px: float,
    tile_height_px: float,
    style: ScaleBarStyle,
    *,
    dpi: float = 96.0,
) -> ResolvedBarMetrics:
    """Resolve logical pixel sizes for Adaptive / Screen / Relative / Publication Size Modes."""
    w = max(1.0, float(tile_width_px))
    h = max(1.0, float(tile_height_px))
    mode = str(style.size_mode).lower()

    if mode == 'adaptive':
        base_font = float(np.interp(w, _ADAPTIVE_ANCHORS_W, _ADAPTIVE_FONT))
        base_thick = float(np.interp(w, _ADAPTIVE_ANCHORS_W, _ADAPTIVE_THICK))
        base_gap = float(np.interp(w, _ADAPTIVE_ANCHORS_W, _ADAPTIVE_GAP))
        base_margin = float(np.interp(w, _ADAPTIVE_ANCHORS_W, _ADAPTIVE_MARGIN))
        # Preserve user's relative slider adjustments around the 14px / 3px / 6px / 16px defaults
        font_px = max(6.0, min(72.0, base_font * (float(style.font_size) / 14.0)))
        thick_px = max(0.5, min(20.0, base_thick * (float(style.bar_thickness) / 3.0)))
        gap_px = max(2.0, base_gap * (float(style.label_gap) / 6.0))
        mx_px = max(4.0, base_margin * (float(style.margin_x) / 16.0))
        my_px = max(4.0, base_margin * (float(style.margin_y) / 16.0))
    elif mode == 'relative':
        scale = w / 800.0
        font_px = max(6.0, min(72.0, float(style.font_size) * scale))
        thick_px = max(0.5, min(20.0, float(style.bar_thickness) * scale))
        gap_px = max(2.0, float(style.label_gap) * scale)
        mx_px = max(4.0, float(style.margin_x) * scale)
        my_px = max(4.0, float(style.margin_y) * scale)
    elif mode == 'publication':
        pt_to_px = float(dpi) / 72.0
        font_px = max(6.0, float(style.font_size) * pt_to_px)
        thick_px = max(0.5, float(style.bar_thickness) * pt_to_px)
        gap_px = max(2.0, float(style.label_gap) * (pt_to_px / (96.0 / 72.0)))
        mx_px = max(4.0, float(style.margin_x))
        my_px = max(4.0, float(style.margin_y))
    else:  # 'screen'
        font_px = max(6.0, min(72.0, float(style.font_size)))
        thick_px = max(0.5, min(20.0, float(style.bar_thickness)))
        gap_px = max(2.0, float(style.label_gap))
        mx_px = max(4.0, float(style.margin_x))
        my_px = max(4.0, float(style.margin_y))

    unit_font_px = max(5.0, font_px * float(np.clip(style.unit_size_pct, 50.0, 140.0)) / 100.0)
    tick_h = max(2.0, float(style.tick_height) * (thick_px / max(float(style.bar_thickness), 0.5)))
    tick_t = float(style.tick_thickness) if float(style.tick_thickness) > 0 else max(1.0, thick_px * 0.75)

    eff_pos = str(style.label_position).lower()
    if style.style == 'compact':
        eff_pos = 'right'
    hide_label_auto = False
    if mode == 'adaptive':
        # Very small tile: switch to compact horizontal layout or hide label while keeping hover tooltip
        if w < 120.0 or h < 48.0:
            hide_label_auto = True
        elif w < 185.0 and eff_pos in ('above', 'below') and style.style not in ('scientific',):
            eff_pos = 'right'

    return ResolvedBarMetrics(
        font_size_px=font_px,
        unit_font_size_px=unit_font_px,
        bar_thickness_px=thick_px,
        tick_height_px=tick_h,
        tick_thickness_px=tick_t,
        label_gap_px=gap_px,
        margin_x_px=mx_px,
        margin_y_px=my_px,
        effective_label_position=eff_pos,
        hide_label_auto=hide_label_auto,
    )


def format_length_value_and_unit(
    length_um: float,
    *,
    unit_mode: str = 'auto',
    decimal_places: str = 'auto',
    pixel_length: float | None = None,
) -> tuple[str, str]:
    """Format physical (or pixel) length into separate `(value_str, unit_str)` parts."""
    u_mode = normalize_unit_symbol(unit_mode)
    if u_mode == 'px' and pixel_length is not None:
        val = float(pixel_length)
        unit = 'px'
    elif u_mode != 'auto' and u_mode in _UNIT_TO_UM:
        val = float(length_um) / _UNIT_TO_UM[u_mode]
        unit = u_mode
    else:
        if length_um < 1.0:
            val, unit = float(length_um) * 1e3, 'nm'
        elif length_um < 1e3:
            val, unit = float(length_um), 'µm'
        elif length_um < 1e4:
            val, unit = float(length_um) / 1e3, 'mm'
        else:
            val, unit = float(length_um) / 1e4, 'cm'

    dec = str(decimal_places).lower()
    if dec in ('0', '1', '2', '3'):
        val_str = f'{val:.{int(dec)}f}'
    else:
        if abs(val - round(val)) < 1e-6:
            val_str = f'{int(round(val))}'
        else:
            val_str = f'{val:.4g}'
    return val_str, unit


@dataclass(frozen=True)
class ScaleBarComputation:
    length_um: float
    bar_px: float
    value_str: str
    unit_str: str
    full_label: str         # Full physical length string (always populated for hover/tests)
    display_value: str      # Shown value ('' if hidden)
    display_unit: str       # Shown unit ('' if hidden)
    display_text: str       # Combined displayed text


class ScaleBarRangeError(ValueError):
    """Raised when a fixed scale bar length cannot accurately fit inside the target panel."""

    def __init__(
        self,
        message: str,
        *,
        requested_value: float = 0.0,
        min_value: float = 0.0,
        max_value: float = 0.0,
        unit: str = 'µm',
    ):
        super().__init__(message)
        self.requested_value = float(requested_value)
        self.min_value = float(min_value)
        self.max_value = float(max_value)
        self.unit = str(unit)


def valid_scale_bar_range(
    avail_span_px: float,
    um_per_px: float,
    *,
    unit: str = 'µm',
    max_fraction: float = 0.92,
) -> tuple[float, float]:
    """Return `(min_val, max_val)` representable fixed scale bar length in `unit`."""
    min_px = 1.0
    max_px = max(1.0, float(avail_span_px) * float(max_fraction))
    u = normalize_unit_symbol(unit)
    if u == 'px':
        return (min_px, max_px)
    scale = _UNIT_TO_UM.get(u, 1.0)
    return (min_px * float(um_per_px) / scale, max_px * float(um_per_px) / scale)


def choose_scale_bar_length(
    tile_width_px: float,
    tile_height_px: float,
    um_per_px: float,
    style: ScaleBarStyle,
    *,
    hide_label_override: bool = False,
    strict_fixed: bool = False,
    image_px_per_tile_px: float = 1.0,
) -> ScaleBarComputation | None:
    """Compute exact `(length_um, bar_px, value_str, unit_str)` for Auto or Fixed length mode.

    Fixed mode never silently shrinks the bar while keeping an inconsistent physical label:
    when out of bounds, it raises `ScaleBarRangeError` if `strict_fixed=True`, or returns `None`.
    """
    if um_per_px is None or not np.isfinite(um_per_px) or um_per_px <= 0:
        return None
    avail_span = tile_height_px if style.orientation == 'vertical' else tile_width_px
    if avail_span < 32.0:
        return None
    max_bar_px = avail_span * 0.92
    img_px_scale = max(1e-9, float(image_px_per_tile_px))

    if str(style.length_mode).lower() == 'fixed':
        f_unit = normalize_unit_symbol(style.fixed_unit)
        f_val = max(1e-6, float(style.fixed_length))
        if f_unit == 'px':
            bar_px = f_val / img_px_scale
            length_um = bar_px * float(um_per_px)
            if bar_px < (1.0 / img_px_scale) or bar_px > max_bar_px:
                if strict_fixed:
                    min_v, max_v = valid_scale_bar_range(avail_span * img_px_scale, um_per_px, unit='px')
                    raise ScaleBarRangeError(
                        f'Fixed scale bar ({f_val:.4g} px) exceeds panel span '
                        f'(valid range: {min_v:.4g}–{max_v:.4g} px). Shorten it or switch to Auto.',
                        requested_value=f_val, min_value=min_v, max_value=max_v, unit='px',
                    )
                return None
            val_str, unit_str = format_length_value_and_unit(
                length_um, unit_mode='px', decimal_places=style.decimal_places, pixel_length=f_val,
            )
        else:
            length_um = f_val * _UNIT_TO_UM.get(f_unit, 1.0)
            bar_px = length_um / float(um_per_px)
            if bar_px < 1.0 or bar_px > max_bar_px:
                if strict_fixed:
                    min_v, max_v = valid_scale_bar_range(avail_span, um_per_px, unit=f_unit)
                    raise ScaleBarRangeError(
                        f'Fixed scale bar ({f_val:.4g} {f_unit}) does not fit in panel '
                        f'(valid range: {min_v:.4g}–{max_v:.4g} {f_unit}). Shorten it or switch to Auto.',
                        requested_value=f_val, min_value=min_v, max_value=max_v, unit=f_unit,
                    )
                return None
            eff_unit = f_unit if style.unit_mode == 'auto' else style.unit_mode
            val_str, unit_str = format_length_value_and_unit(
                length_um, unit_mode=eff_unit, decimal_places=style.decimal_places, pixel_length=bar_px * img_px_scale,
            )
    else:
        # Auto mode: target 12%–18% of visible tile width (15% ideal), readable 1-2-5 sequence.
        # Bar pixel length and displayed physical label are strictly derived from the SAME value.
        target_frac = float(np.clip(style.relative_width_pct / 100.0, 0.08, 0.35))
        ideal_px = float(np.clip(avail_span * target_frac, min(42.0, avail_span * 0.28), 160.0))
        min_px = max(28.0, min(ideal_px * 0.78, avail_span * max(0.08, target_frac - 0.03)))
        max_px = min(avail_span * 0.42, max(min_px + 12.0, ideal_px * 1.25))

        ideal_um = ideal_px * float(um_per_px)
        power = 10.0 ** floor(log10(max(ideal_um, 1e-12)))
        candidates = []
        for exp_mul in (0.1, 1.0, 10.0):
            for step in (1.0, 2.0, 5.0):
                cand_um = step * power * exp_mul
                cand_px = cand_um / float(um_per_px)
                if 20.0 <= cand_px <= avail_span * 0.45:
                    in_band = min_px <= cand_px <= max_px
                    score = (0 if in_band else 1, abs(cand_px - ideal_px))
                    candidates.append((score, cand_um, cand_px))
        if not candidates:
            # Graceful fallback for extreme zooms: keep bar_px and length_um strictly consistent
            bar_px = float(np.clip(ideal_px, 12.0, avail_span * 0.45))
            length_um = bar_px * float(um_per_px)
        else:
            candidates.sort(key=lambda x: x[0])
            _, length_um, bar_px = candidates[0]
        val_str, unit_str = format_length_value_and_unit(
            length_um, unit_mode=style.unit_mode, decimal_places=style.decimal_places, pixel_length=bar_px * img_px_scale,
        )

    full_label = f'{val_str} {unit_str}'.strip()
    show_lbl = bool(style.show_label) and (style.style != 'publication') and not hide_label_override
    disp_val = val_str if (show_lbl and style.show_value) else ''
    disp_unit = unit_str if (show_lbl and style.show_unit) else ''
    if disp_val and disp_unit:
        disp_text = f'{disp_val} {disp_unit}'
    else:
        disp_text = disp_val or disp_unit

    return ScaleBarComputation(
        length_um=float(length_um),
        bar_px=float(bar_px),
        value_str=val_str,
        unit_str=unit_str,
        full_label=full_label,
        display_value=disp_val,
        display_unit=disp_unit,
        display_text=disp_text,
    )


def compute_auto_contrast_color(
    luminance_01: float,
    *,
    previous_color: str | None = None,
    locked: bool = False,
) -> str:
    """Choose crisp black or white with hysteresis so time-lapse playback does not flicker."""
    if locked and previous_color in ('#000000', '#FFFFFF'):
        return previous_color
    lum = float(np.clip(luminance_01, 0.0, 1.0))
    if previous_color == '#000000':
        return '#FFFFFF' if lum < 0.42 else '#000000'
    if previous_color == '#FFFFFF':
        return '#000000' if lum > 0.58 else '#FFFFFF'
    return '#000000' if lum > 0.52 else '#FFFFFF'


def resolve_scale_bar_colors(
    style: ScaleBarStyle,
    *,
    channel_color: str | None = None,
    local_luminance: float | None = None,
    previous_auto_color: str | None = None,
) -> tuple[str, str]:
    """Resolve `(bar_hex, label_hex)` independently of Windows Light/Dark UI theme."""
    mode = str(style.color_mode).lower()
    if mode == 'black':
        bar_hex = '#000000'
    elif mode == 'auto_contrast':
        bar_hex = compute_auto_contrast_color(
            0.0 if local_luminance is None else local_luminance,
            previous_color=previous_auto_color,
            locked=style.lock_color,
        )
    elif mode == 'channel' and channel_color:
        bar_hex = str(channel_color)
    elif mode == 'custom':
        bar_hex = str(style.bar_color or '#FFFFFF')
    else:
        bar_hex = '#FFFFFF'
    label_hex = bar_hex if style.link_label_color else str(style.label_color or '#FFFFFF')
    return bar_hex, label_hex


def tile_shows_scale_bar(
    tile_key,
    *,
    is_merge_tile: bool,
    is_selected_tile: bool,
    has_multiple_tiles: bool,
    style: ScaleBarStyle,
) -> bool:
    """Decide whether a given tile displays a scale bar under the multi-panel visibility rule."""
    if not style.visible:
        return False
    scope = str(style.visibility_scope).lower()
    if scope == 'none':
        return False
    if scope == 'all' or not has_multiple_tiles:
        return True
    if scope == 'merge_only':
        return is_merge_tile
    if scope == 'channels_only':
        return not is_merge_tile
    if scope == 'selected_only':
        return is_selected_tile or is_merge_tile
    return True


def anchor_box_in_tile(
    tile_rect: tuple[float, float, float, float],   # (left, top, right, bottom)
    box_w: float,
    box_h: float,
    position: str,
    margin_x: float,
    margin_y: float,
    custom_offset_frac: tuple[float, float] | None = None,
) -> tuple[float, float]:
    """Compute top-left `(x, y)` of a `(box_w, box_h)` overlay box inside `tile_rect`."""
    left, top, right, bottom = tile_rect
    tw = max(1.0, right - left)
    th = max(1.0, bottom - top)

    if custom_offset_frac is not None:
        fx, fy = custom_offset_frac
        x = left + fx * max(0.0, tw - box_w)
        y = top + fy * max(0.0, th - box_h)
        return (
            float(np.clip(x, left + 2.0, max(left + 2.0, right - box_w - 2.0))),
            float(np.clip(y, top + 2.0, max(top + 2.0, bottom - box_h - 2.0))),
        )

    pos = str(position).lower()
    if pos.endswith('left'):
        x = left + margin_x
    elif pos.endswith('right'):
        x = right - margin_x - box_w
    else:
        x = left + (tw - box_w) / 2.0

    if pos.startswith('top'):
        y = top + margin_y
    elif pos.startswith('bottom'):
        y = bottom - margin_y - box_h
    else:
        y = top + (th - box_h) / 2.0

    return (
        float(np.clip(x, left + 2.0, max(left + 2.0, right - box_w - 2.0))),
        float(np.clip(y, top + 2.0, max(top + 2.0, bottom - box_h - 2.0))),
    )


def format_timestamp_text(time_val: float, time_unit: str, format_mode: str = 'auto') -> str:
    mode = str(format_mode).lower()
    if mode == 'frame' or time_unit != 's':
        return f'Frame {int(round(time_val))}'
    sec = float(time_val)
    if mode == 'mmss' or (mode == 'auto' and sec >= 60.0):
        mins = int(sec // 60)
        rem = sec - mins * 60
        return f'{mins:02d}:{rem:05.2f}'
    if sec < 1.0 and mode == 'auto':
        return f'{sec * 1000.0:.0f} ms'
    return f'{sec:.2f} s'
