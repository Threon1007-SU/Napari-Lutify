"""High-resolution, pixel-exact, LUT-accelerated background video export engine (MP4 / MKV / GIF).

Implements:
- Pixel-exact layout with Original (1:1) default, panel scale presets, fixed canvas presets,
  minimal right/bottom codec alignment padding, and zero implicit encoder scaling.
- Region cropping (Full Image / Current View / Selected Region) with shared crop/scale/offset
  coordinate transforms across image pixels, ROIs, and calibrated scale bars.
- UI-thread frozen export snapshots keyed by unique layer IDs and channel indices.
- Single-pass per-frame channel reading (with fast persistent ND2 sequential joint reading
  for unmodified raw ND2 layers), precomputed uint8/uint16 float32 LUTs, float additive
  merging, and preallocated ring buffers.
- Offscreen QImage/QPainter rendering reusing Overlay Studio styles, caching static overlays
  and pre-rendered fluorescence trace backgrounds (Full / Progressive cursor modes).
- Bounded multi-stage background pipeline (Reader/Prefetch -> Render/Composite -> Encoder),
  Auto NVENC trial probing with transparent CPU fallback, strict fidelity enforcement for
  4:4:4 and Lossless RGB (FFV1 bgr0), streaming GIF, atomic temp-file commit, and complete
  cancellation/error cleanup.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import math
import os
from pathlib import Path
import queue
import subprocess
import threading
import time
import uuid

import imageio_ffmpeg
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
from PIL import Image as PILImage
from qtpy.QtCore import QPointF, QRectF, Qt
from qtpy.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter, QPainterPath, QPen, QPolygonF

from ._display_tools import (
    ChannelLUTSpec,
    _axis_index,
    _layer_pixel_size_um,
    build_channel_lut,
    composite_channel_contributions,
    map_single_channel_float,
    snapshot_channel_lut_spec,
)
from ._overlay_hud import _qfont, draw_scale_bar_qpainter
from ._overlay_style import (
    OverlayConfig,
    ScaleBarStyle,
    anchor_box_in_tile,
    choose_scale_bar_length,
    format_timestamp_text,
    resolve_scale_bar_colors,
    resolve_scale_bar_metrics,
    tile_shows_scale_bar,
)
from ._reader import PLUGIN_NAME, get_frame_timestamps, lutify_metadata


# ---------------------------------------------------------------------------
# Resolution, Crop, Layout & Encoding Specifications (§2, §4, §6)
# ---------------------------------------------------------------------------

RESOLUTION_PRESETS: dict[str, dict] = {
    'original': {'label': 'Original (1:1)', 'kind': 'scale', 'scale': 1.0},
    '50%': {'label': '50% Scale', 'kind': 'scale', 'scale': 0.5},
    '150%': {'label': '150% Scale', 'kind': 'scale', 'scale': 1.5},
    '200%': {'label': '200% Scale', 'kind': 'scale', 'scale': 2.0},
    'hd': {'label': 'HD (1280 × 720)', 'kind': 'canvas', 'w': 1280, 'h': 720},
    'fhd': {'label': 'Full HD (1920 × 1080)', 'kind': 'canvas', 'w': 1920, 'h': 1080},
    'qhd': {'label': 'QHD (2560 × 1440)', 'kind': 'canvas', 'w': 2560, 'h': 1440},
    'uhd': {'label': '4K UHD (3840 × 2160)', 'kind': 'canvas', 'w': 3840, 'h': 2160},
    'custom_scale': {'label': 'Custom Scale (%)', 'kind': 'scale', 'scale': 1.0},
    'custom_canvas': {'label': 'Custom Canvas (W × H)', 'kind': 'canvas', 'w': 1920, 'h': 1080},
}

QUALITY_PRESETS: dict[str, dict] = {
    'fast_preview': {
        'label': 'Fast Preview',
        'resolution_preset': '50%',
        'container': 'mp4',
        'encoder': 'auto',
        'hw_accel': 'auto',
        'pix_fmt': 'yuv420p',
        'nvenc_preset': 'p4',
        'nvenc_cq': 23,
        'x264_preset': 'veryfast',
        'x264_crf': 22,
    },
    'high_quality': {
        'label': 'High Quality (Default)',
        'resolution_preset': 'original',
        'container': 'mp4',
        'encoder': 'auto',
        'hw_accel': 'auto',
        'pix_fmt': 'yuv420p',
        'nvenc_preset': 'p4',
        'nvenc_cq': 18,
        'x264_preset': 'veryfast',
        'x264_crf': 17,
    },
    'publication': {
        'label': 'Publication',
        'resolution_preset': 'original',
        'container': 'mp4',
        'encoder': 'libx264',
        'hw_accel': 'cpu',
        'pix_fmt': 'yuv420p',
        'nvenc_preset': 'p5',
        'nvenc_cq': 15,
        'x264_preset': 'medium',
        'x264_crf': 15,
    },
    'publication_444': {
        'label': 'Publication 4:4:4 (Sharp R/G)',
        'resolution_preset': 'original',
        'container': 'mp4',
        'encoder': 'libx264',
        'hw_accel': 'cpu',
        'pix_fmt': 'yuv444p',
        'nvenc_preset': 'p5',
        'nvenc_cq': 15,
        'x264_preset': 'medium',
        'x264_crf': 15,
    },
    'lossless_rgb': {
        'label': 'Lossless RGB (FFV1 / MKV)',
        'resolution_preset': 'original',
        'container': 'mkv',
        'encoder': 'ffv1',
        'hw_accel': 'cpu',
        'pix_fmt': 'bgr0',
        'nvenc_preset': 'p5',
        'nvenc_cq': 12,
        'x264_preset': 'slow',
        'x264_crf': 0,
    },
    'gif': {
        'label': 'Animated GIF (256-color)',
        'resolution_preset': 'original',
        'container': 'gif',
        'encoder': 'gif',
        'hw_accel': 'cpu',
        'pix_fmt': 'palette8',
        'nvenc_preset': 'p4',
        'nvenc_cq': 18,
        'x264_preset': 'veryfast',
        'x264_crf': 17,
    },
}


@dataclass(frozen=True)
class CropRegion:
    """Source-pixel crop bounds [y0:y1, x0:x1] mapped to original data coordinates."""

    mode: str = 'full'          # 'full' | 'current_view' | 'selected_region'
    y0: int = 0
    y1: int = 0
    x0: int = 0
    x1: int = 0

    @property
    def height(self) -> int:
        return max(0, int(self.y1) - int(self.y0))

    @property
    def width(self) -> int:
        return max(0, int(self.x1) - int(self.x0))

    def clamped(self, src_h: int, src_w: int) -> 'CropRegion':
        if self.mode == 'full' or self.width <= 0 or self.height <= 0:
            return CropRegion('full', 0, int(src_h), 0, int(src_w))
        y0 = max(0, min(int(src_h) - 1, int(self.y0)))
        x0 = max(0, min(int(src_w) - 1, int(self.x0)))
        y1 = max(y0 + 1, min(int(src_h), int(self.y1)))
        x1 = max(x0 + 1, min(int(src_w), int(self.x1)))
        return CropRegion(self.mode, y0, y1, x0, x1)


@dataclass(frozen=True)
class ResolutionSpec:
    preset: str = 'original'
    scale_factor: float = 1.0
    canvas_width: int = 1920
    canvas_height: int = 1080
    fit_mode: str = 'fit'               # 'fit' (aspect-preserving centered) | 'crop' (explicit crop-to-fill)
    preserve_aspect: bool = True
    upscale_filter: str = 'bicubic'     # 'bicubic' | 'lanczos' | 'nearest'


@dataclass(frozen=True)
class EncodingConfig:
    preset: str = 'high_quality'
    container: str = 'mp4'              # 'mp4' | 'mkv' | 'gif'
    encoder: str = 'auto'               # 'auto' | 'h264_nvenc' | 'libx264' | 'ffv1' | 'gif'
    hw_accel: str = 'auto'              # 'auto' | 'nvenc' | 'cpu'
    pix_fmt: str = 'yuv420p'            # 'yuv420p' | 'yuv444p' | 'bgr0' | 'palette8'
    nvenc_preset: str = 'p4'
    nvenc_cq: int = 18
    x264_preset: str = 'veryfast'
    x264_crf: int = 17
    gif_loop: int = 0

    @classmethod
    def from_preset(cls, preset_key: str, *, container: str | None = None) -> 'EncodingConfig':
        p = QUALITY_PRESETS.get(preset_key, QUALITY_PRESETS['high_quality'])
        cont = (container or p['container']).lower()
        if cont == 'gif':
            return cls(
                preset=preset_key, container='gif', encoder='gif',
                hw_accel='cpu', pix_fmt='palette8',
                nvenc_preset=p['nvenc_preset'], nvenc_cq=p['nvenc_cq'],
                x264_preset=p['x264_preset'], x264_crf=p['x264_crf'],
            )
        return cls(
            preset=preset_key,
            container=cont,
            encoder=p['encoder'],
            hw_accel=p['hw_accel'],
            pix_fmt=p['pix_fmt'],
            nvenc_preset=p['nvenc_preset'],
            nvenc_cq=p['nvenc_cq'],
            x264_preset=p['x264_preset'],
            x264_crf=p['x264_crf'],
        )


@dataclass(frozen=True)
class PanelSpec:
    kind: str                           # 'merge' | 'channel'
    display_name: str
    raw_name: str
    color_hex: str
    channel_ids: tuple[int, ...]        # unique layer IDs feeding this panel


@dataclass(frozen=True)
class PanelRect:
    spec: PanelSpec
    x: int
    y: int
    w: int
    h: int
    crop_y0: int
    crop_x0: int
    crop_h: int
    crop_w: int
    scale_x: float
    scale_y: float
    px_um_x: float | None
    px_um_y: float | None
    eff_um_per_out_px_x: float | None
    eff_um_per_out_px_y: float | None
    src_crop_offset_x: float = 0.0      # extra source offset when fit_mode='crop'
    src_crop_offset_y: float = 0.0


@dataclass(frozen=True)
class VideoLayout:
    source_w: int
    source_h: int
    crop: CropRegion
    panels: tuple[PanelRect, ...]
    trace_rect: tuple[int, int, int, int] | None   # (x, y, w, h)
    content_w: int
    content_h: int
    pad_right: int
    pad_bottom: int
    final_w: int
    final_h: int
    panel_spacing: int
    outer_margin: int
    bg_color: str
    scale_x: float
    scale_y: float
    is_original_1to1: bool


@dataclass(frozen=True)
class FrozenChannel:
    """Thread-safe snapshot of one source channel."""

    layer_id: int
    channel_index: int                  # index within source file / scene
    lut_spec: ChannelLUTSpec
    data_ref: object                    # frozen dask or numpy array reference (top resolution level)
    shape: tuple[int, ...]
    dtype_str: str
    t_axis: int | None
    z_axis: int | None
    lead_fixed_steps: tuple[tuple[int, int], ...]  # non-(T,Y,X) fixed axis -> step
    px_um_y: float | None
    px_um_x: float | None
    is_raw_nd2: bool
    nd2_path: str | None
    nd2_channel_idx: int | None
    nd2_axes: tuple[str, ...]
    nd2_sizes: dict[str, int]
    is_discrete_label: bool = False


@dataclass(frozen=True)
class FrozenROI:
    roi_id: str
    name: str
    color: str
    visible: bool
    contours_yx: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class FrozenTrace:
    times: np.ndarray
    frames: np.ndarray
    series: tuple[dict, ...]            # [{'label', 'color', 'values'}]
    events: tuple[dict, ...]            # [{'name', 'color', 'start_time', 'end_time'}]
    ylabel: str
    time_unit: str
    mode: str = 'full'                  # 'full' | 'progressive'


@dataclass(frozen=True)
class VideoExportSnapshot:
    """Complete immutable snapshot captured on UI thread before background export begins."""

    channels: tuple[FrozenChannel, ...]
    panel_specs: tuple[PanelSpec, ...]
    frame_indices: tuple[int, ...]      # inclusive source frame numbers in exact output order
    total_source_frames: int
    frame_step: int
    fps: float
    timestamps: np.ndarray              # real time per source frame (indexed by source frame)
    time_unit: str                      # 's' | 'frame'
    time_source: str                    # 'ND2 timestamps' | 'OME timestamps' | 'Metadata interval' | 'Frame index'
    is_uneven_time: bool
    speed_label: str
    layout: VideoLayout
    encoding: EncodingConfig
    resolution: ResolutionSpec
    overlay_config: OverlayConfig | None
    match_viewer: bool
    show_scale_bar: bool
    show_timestamp: bool
    show_speed: bool
    show_frame_counter: bool
    show_channel_labels: bool
    show_panel_borders: bool
    show_rois: bool
    rois: tuple[FrozenROI, ...]
    trace: FrozenTrace | None
    calibration_warning: str = ''
    compatibility_warning: str = ''


@dataclass
class ResolvedEncoder:
    encoder: str                        # 'h264_nvenc' | 'libx264' | 'ffv1' | 'gif'
    container: str                      # 'mp4' | 'mkv' | 'gif'
    pix_fmt: str                        # 'yuv420p' | 'yuv444p' | 'bgr0' | 'palette8'
    quality_label: str
    ffmpeg_video_args: list[str]
    fallback_reason: str = ''
    compatibility_note: str = ''


@dataclass
class ExportStats:
    frames_written: int = 0
    total_frames: int = 0
    read_s: float = 0.0
    lut_merge_s: float = 0.0
    scale_s: float = 0.0
    overlay_s: float = 0.0
    trace_s: float = 0.0
    queue_wait_s: float = 0.0
    encode_s: float = 0.0
    finalize_s: float = 0.0
    total_s: float = 0.0
    output_bytes: int = 0
    encoder_used: str = ''
    pix_fmt_used: str = ''
    fallback_reason: str = ''
    final_shape: tuple[int, int] = (0, 0)
    cancelled: bool = False

    @property
    def throughput_fps(self) -> float:
        return self.frames_written / max(self.total_s, 1e-6)


# ---------------------------------------------------------------------------
# Timestamp Resolution & Frame Sequence Validation (§4)
# ---------------------------------------------------------------------------

def compute_frame_list(start_frame: int, end_frame: int, step: int, total_frames: int) -> list[int]:
    """Validate inclusive [start_frame, end_frame] and step; return exact source frame indices."""
    n_t = max(1, int(total_frames))
    s = int(start_frame)
    e = int(end_frame)
    st = int(step)
    if st < 1:
        raise ValueError(f'Frame step must be >= 1, got {st}.')
    if s < 0 or e < 0 or s >= n_t or e >= n_t:
        raise ValueError(f'Frame range [{s}, {e}] is out of bounds for {n_t} frame(s).')
    if e < s:
        raise ValueError(f'End frame ({e}) must be >= start frame ({s}).')
    frames = list(range(s, e + 1, st))
    expected = ((e - s) // st) + 1
    assert len(frames) == expected
    return frames


def resolve_video_timestamps(ref_layer, n_t: int) -> tuple[np.ndarray, str, str, bool]:
    """Return (times_array, time_unit, time_source, is_uneven) with explicit monotonicity & provenance (Item 09)."""
    meta = getattr(ref_layer, 'metadata', {}) or {}
    raw_ts = lutify_metadata(meta, 'timestamps_s')
    if raw_ts is not None and len(raw_ts) >= n_t:
        arr = np.asarray(raw_ts[:n_t], dtype=np.float64)
        if np.all(np.isfinite(arr)):
            src_fmt = str(lutify_metadata(meta, 'source_format') or '')
            source_lbl = 'ND2 timestamps' if 'nd2' in src_fmt.lower() else 'OME timestamps'
            uneven = False
            if len(arr) >= 2:
                diffs = np.diff(arr)
                if np.any(diffs <= 0):
                    uneven = True
                    source_lbl = f'{source_lbl} (non-monotonic)'
                elif len(diffs) > 1:
                    med = float(np.median(diffs))
                    if med > 0 and (float(np.max(diffs) - np.min(diffs)) / med) > 0.05:
                        uneven = True
            return arr, 's', source_lbl, uneven

    # Fallback 2: positive physical T scale & units
    t_ax = _axis_index(ref_layer, ('t', 'time'))
    if t_ax is not None and t_ax < len(ref_layer.scale) and t_ax < len(ref_layer.units):
        try:
            dt = float((ref_layer.scale[t_ax] * ref_layer.units[t_ax]).to('second').magnitude)
            if np.isfinite(dt) and dt > 0:
                return np.arange(n_t, dtype=np.float64) * dt, 's', 'Metadata interval', False
        except Exception:
            pass

    # Fallback 3: frame indices only (no reliable physical time basis)
    return np.arange(n_t, dtype=np.float64), 'frame', 'Frame index', False


def compute_speed_label(
    times: np.ndarray,
    frame_indices: tuple[int, ...] | list[int],
    time_unit: str,
    fps: float,
    is_uneven: bool,
) -> str:
    """Compute accurate playback speed multiplier (blank on non-monotonic/duplicate timestamps, avg when uneven)."""
    if time_unit != 's' or len(frame_indices) < 2:
        return ''
    sel_t = np.asarray([times[i] for i in frame_indices if 0 <= i < len(times)], dtype=np.float64)
    if len(sel_t) < 2:
        return ''
    diffs = np.diff(sel_t)
    if np.any(diffs <= 0):
        return ''
    pos = diffs[diffs > 0]
    if len(pos) == 0:
        return ''
    if is_uneven:
        total_real = float(sel_t[-1] - sel_t[0])
        total_video = (len(sel_t) - 1) / max(0.1, float(fps))
        if total_video > 0 and total_real > 0:
            return f'~{total_real / total_video:.2g}× avg'
    dt = float(np.median(pos))
    if dt > 0:
        return f'{float(fps) * dt:.2g}×'
    return ''


# ---------------------------------------------------------------------------
# Region Crop Helpers (§2.3)
# ---------------------------------------------------------------------------

def crop_from_viewer_camera(viewer, ref_layer) -> CropRegion:
    """Map the active 2D napari camera viewport corners back into source pixel coordinates."""
    raw = ref_layer.data[0] if getattr(ref_layer, 'multiscale', False) else ref_layer.data
    src_h, src_w = int(raw.shape[-2]), int(raw.shape[-1])
    try:
        canvas_w = canvas_h = 0.0
        win = getattr(viewer, 'window', None)
        qtv = getattr(win, '_qt_viewer', None) or getattr(win, 'qt_viewer', None)
        if qtv is not None and getattr(qtv, 'canvas', None) is not None:
            sz = qtv.canvas.size
            canvas_w, canvas_h = float(sz[0]), float(sz[1])
        elif getattr(viewer, 'canvas', None) is not None:
            sz = viewer.canvas.size
            canvas_w, canvas_h = float(sz[0]), float(sz[1])
        if canvas_w <= 1 or canvas_h <= 1:
            return CropRegion('full', 0, src_h, 0, src_w)
        cam = None
        if getattr(viewer, 'scene', None) is not None and getattr(viewer.scene, 'camera', None) is not None:
            cam = viewer.scene.camera
        elif getattr(viewer, 'camera', None) is not None:
            cam = viewer.camera
        zoom = max(1e-6, float(cam.zoom))
        cy, cx = float(cam.center[-2]), float(cam.center[-1])
        half_h_world = (canvas_h / 2.0) / zoom
        half_w_world = (canvas_w / 2.0) / zoom
        # Map world rectangle corners to data pixel coords via layer.world_to_data
        ndim = ref_layer.ndim
        p_min = [0.0] * ndim
        p_max = [0.0] * ndim
        p_min[-2], p_min[-1] = cy - half_h_world, cx - half_w_world
        p_max[-2], p_max[-1] = cy + half_h_world, cx + half_w_world
        d_min = ref_layer.world_to_data(p_min)
        d_max = ref_layer.world_to_data(p_max)
        y0 = int(math.floor(min(float(d_min[-2]), float(d_max[-2]))))
        y1 = int(math.ceil(max(float(d_min[-2]), float(d_max[-2]))))
        x0 = int(math.floor(min(float(d_min[-1]), float(d_max[-1]))))
        x1 = int(math.ceil(max(float(d_min[-1]), float(d_max[-1]))))
        return CropRegion('current_view', y0, y1, x0, x1).clamped(src_h, src_w)
    except Exception:
        return CropRegion('full', 0, src_h, 0, src_w)


def crop_from_roi_bounds(roi, src_h: int, src_w: int) -> CropRegion:
    """Compute source-pixel bounding box of an ROI record (or contour points)."""
    try:
        pts_list = roi.display_contours() if hasattr(roi, 'display_contours') else [np.asarray(roi)]
        all_pts = [np.asarray(p, dtype=float) for p in pts_list if len(p) >= 2]
        if not all_pts:
            return CropRegion('full', 0, src_h, 0, src_w)
        stacked = np.vstack(all_pts)
        y0 = int(math.floor(float(np.min(stacked[:, 0]))))
        y1 = int(math.ceil(float(np.max(stacked[:, 0])))) + 1
        x0 = int(math.floor(float(np.min(stacked[:, 1]))))
        x1 = int(math.ceil(float(np.max(stacked[:, 1])))) + 1
        return CropRegion('selected_region', y0, y1, x0, x1).clamped(src_h, src_w)
    except Exception:
        return CropRegion('full', 0, src_h, 0, src_w)


# ---------------------------------------------------------------------------
# Pixel-Exact Layout Engine (§2.1–2.2)
# ---------------------------------------------------------------------------

def codec_alignment_mod(pix_fmt: str, container: str) -> tuple[int, int]:
    """Return minimal (mod_x, mod_y) alignment required by pixel format & container."""
    pf = str(pix_fmt).lower()
    if str(container).lower() == 'gif' or pf in ('bgr0', 'rgb24', 'yuv444p', 'palette8'):
        return 1, 1
    # yuv420p chroma subsampling requires even width & height (mod 2), NOT 16!
    return 2, 2


def compute_video_layout(
    source_h: int,
    source_w: int,
    panel_specs: tuple[PanelSpec, ...] | list[PanelSpec],
    *,
    crop: CropRegion | None = None,
    resolution: ResolutionSpec | None = None,
    encoding: EncodingConfig | None = None,
    panel_spacing: int = 0,
    outer_margin: int = 0,
    has_trace: bool = False,
    trace_height: int = 0,
    trace_gap: int = 0,
    bg_color: str = '#000000',
    px_um_x: float | None = None,
    px_um_y: float | None = None,
) -> VideoLayout:
    """Compute exact integer pixel layout for all panels, trace area, and minimal codec padding."""
    res = resolution or ResolutionSpec()
    enc = encoding or EncodingConfig()
    specs = tuple(panel_specs)
    n_panels = max(1, len(specs))
    eff_crop = (crop or CropRegion('full', 0, source_h, 0, source_w)).clamped(source_h, source_w)
    cw, ch = eff_crop.width, eff_crop.height
    spacing = max(0, int(panel_spacing)) if n_panels > 1 else 0
    margin = max(0, int(outer_margin))
    t_h = max(0, int(trace_height)) if has_trace else 0
    if has_trace and t_h <= 0:
        t_h = max(240, min(480, int(round(ch * 0.34))))
    t_gap = max(0, int(trace_gap)) if has_trace else 0

    preset_info = RESOLUTION_PRESETS.get(res.preset, RESOLUTION_PRESETS['original'])
    mode_kind = preset_info['kind']

    panels_out: list[PanelRect] = []
    trace_rect: tuple[int, int, int, int] | None = None

    if mode_kind == 'scale':
        scale = float(res.scale_factor) if res.preset == 'custom_scale' else float(preset_info['scale'])
        scale = max(0.05, min(8.0, scale))
        is_1to1 = abs(scale - 1.0) < 1e-6
        panel_w = cw if is_1to1 else max(1, int(round(cw * scale)))
        panel_h = ch if is_1to1 else max(1, int(round(ch * scale)))
        scale_x = panel_w / max(1, cw)
        scale_y = panel_h / max(1, ch)

        row_w = n_panels * panel_w + max(0, n_panels - 1) * spacing
        content_w = row_w + 2 * margin
        content_h = panel_h + 2 * margin + (t_gap + t_h if has_trace else 0)

        for idx, sp in enumerate(specs):
            px = margin + idx * (panel_w + spacing)
            py = margin
            eff_x = (px_um_x / scale_x) if (px_um_x and px_um_x > 0) else None
            eff_y = (px_um_y / scale_y) if (px_um_y and px_um_y > 0) else None
            panels_out.append(PanelRect(
                spec=sp, x=px, y=py, w=panel_w, h=panel_h,
                crop_y0=eff_crop.y0, crop_x0=eff_crop.x0, crop_h=ch, crop_w=cw,
                scale_x=scale_x, scale_y=scale_y,
                px_um_x=px_um_x, px_um_y=px_um_y,
                eff_um_per_out_px_x=eff_x, eff_um_per_out_px_y=eff_y,
            ))
        if has_trace:
            trace_rect = (margin, margin + panel_h + t_gap, row_w, t_h)
    else:
        # Fixed canvas preset (HD / Full HD / QHD / 4K UHD / Custom W×H)
        target_w = max(16, int(res.canvas_width if res.preset == 'custom_canvas' else preset_info['w']))
        target_h = max(16, int(res.canvas_height if res.preset == 'custom_canvas' else preset_info['h']))
        content_w, content_h = target_w, target_h

        avail_w = max(16, target_w - 2 * margin - max(0, n_panels - 1) * spacing)
        if has_trace:
            t_h = max(80, min(int(round(target_h * 0.35)), t_h or int(round(target_h * 0.28))))
            avail_h = max(16, target_h - 2 * margin - t_gap - t_h)
        else:
            avail_h = max(16, target_h - 2 * margin)

        slot_w = max(1, avail_w // n_panels)
        slot_h = avail_h
        is_1to1 = False

        if res.fit_mode == 'crop' and res.preserve_aspect:
            # Explicit crop-to-fill: scale uniformly so crop fills slot, center-crop overflow
            scale = max(slot_w / max(1, cw), slot_h / max(1, ch))
            scale_x = scale_y = scale
            panel_w, panel_h = slot_w, slot_h
            # Compute effective sub-crop within eff_crop
            vis_src_w = panel_w / scale
            vis_src_h = panel_h / scale
            off_x = max(0.0, (cw - vis_src_w) / 2.0)
            off_y = max(0.0, (ch - vis_src_h) / 2.0)
            row_w = n_panels * panel_w + max(0, n_panels - 1) * spacing
            origin_x = (target_w - row_w) // 2
            origin_y = margin + (avail_h - panel_h) // 2
        elif not res.preserve_aspect:
            panel_w, panel_h = slot_w, slot_h
            scale_x = panel_w / max(1, cw)
            scale_y = panel_h / max(1, ch)
            off_x = off_y = 0.0
            row_w = n_panels * panel_w + max(0, n_panels - 1) * spacing
            origin_x = (target_w - row_w) // 2
            origin_y = margin
        else:
            # Default: aspect-preserving fit + centered letterbox/pillarbox
            scale = min(slot_w / max(1, cw), slot_h / max(1, ch))
            panel_w = max(1, int(round(cw * scale)))
            panel_h = max(1, int(round(ch * scale)))
            scale_x = panel_w / max(1, cw)
            scale_y = panel_h / max(1, ch)
            off_x = off_y = 0.0
            row_w = n_panels * panel_w + max(0, n_panels - 1) * spacing
            origin_x = (target_w - row_w) // 2
            origin_y = margin + (avail_h - panel_h) // 2

        for idx, sp in enumerate(specs):
            px = origin_x + idx * (panel_w + spacing)
            py = origin_y
            eff_x = (px_um_x / scale_x) if (px_um_x and px_um_x > 0) else None
            eff_y = (px_um_y / scale_y) if (px_um_y and px_um_y > 0) else None
            panels_out.append(PanelRect(
                spec=sp, x=px, y=py, w=panel_w, h=panel_h,
                crop_y0=eff_crop.y0, crop_x0=eff_crop.x0, crop_h=ch, crop_w=cw,
                scale_x=scale_x, scale_y=scale_y,
                px_um_x=px_um_x, px_um_y=px_um_y,
                eff_um_per_out_px_x=eff_x, eff_um_per_out_px_y=eff_y,
                src_crop_offset_x=off_x, src_crop_offset_y=off_y,
            ))
        if has_trace:
            trace_y = min(target_h - t_h, origin_y + panel_h + t_gap)
            trace_rect = (margin, max(0, trace_y), max(16, target_w - 2 * margin), t_h)

    mod_x, mod_y = codec_alignment_mod(enc.pix_fmt, enc.container)
    pad_r = (-content_w) % mod_x
    pad_b = (-content_h) % mod_y
    return VideoLayout(
        source_w=int(source_w),
        source_h=int(source_h),
        crop=eff_crop,
        panels=tuple(panels_out),
        trace_rect=trace_rect,
        content_w=content_w,
        content_h=content_h,
        pad_right=pad_r,
        pad_bottom=pad_b,
        final_w=content_w + pad_r,
        final_h=content_h + pad_b,
        panel_spacing=spacing,
        outer_margin=margin,
        bg_color=bg_color,
        scale_x=scale_x,
        scale_y=scale_y,
        is_original_1to1=is_1to1 and (eff_crop.width == source_w and eff_crop.height == source_h),
    )


# ---------------------------------------------------------------------------
# High-Quality Resampling (§2.1)
# ---------------------------------------------------------------------------

def resize_panel_rgb(
    rgb: np.ndarray,
    target_w: int,
    target_h: int,
    *,
    upscale_filter: str = 'bicubic',
    is_discrete_label: bool = False,
    fit_mode: str = 'fit',
    src_crop_offset_x: float = 0.0,
    src_crop_offset_y: float = 0.0,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
) -> np.ndarray:
    """Resize an RGB panel cleanly (zero resampling when 1:1; area downscale; bicubic/Lanczos upscale)."""
    h, w = rgb.shape[:2]
    if fit_mode == 'crop' and (src_crop_offset_x > 0.5 or src_crop_offset_y > 0.5):
        vis_w = max(1, int(round(target_w / max(scale_x, 1e-6))))
        vis_h = max(1, int(round(target_h / max(scale_y, 1e-6))))
        x0 = max(0, min(w - 1, int(round(src_crop_offset_x))))
        y0 = max(0, min(h - 1, int(round(src_crop_offset_y))))
        x1 = min(w, x0 + vis_w)
        y1 = min(h, y0 + vis_h)
        rgb = np.ascontiguousarray(rgb[y0:y1, x0:x1])
        h, w = rgb.shape[:2]

    if w == target_w and h == target_h:
        return rgb

    if is_discrete_label or upscale_filter == 'nearest':
        resample = PILImage.Resampling.NEAREST
    elif target_w < w or target_h < h:
        # Downscaling fluorescence: area averaging (BOX) preserves energy without aliasing!
        resample = PILImage.Resampling.BOX
    elif upscale_filter == 'lanczos':
        resample = PILImage.Resampling.LANCZOS
    else:
        resample = PILImage.Resampling.BICUBIC

    pil_img = PILImage.fromarray(rgb, mode='RGB')
    resized = pil_img.resize((int(target_w), int(target_h)), resample=resample)
    return np.asarray(resized, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Snapshot Builder & Source Validation (§2.3, §3.1)
# ---------------------------------------------------------------------------

def _detect_raw_nd2_channel(layer) -> tuple[bool, str | None, int | None, tuple[str, ...], dict[str, int]]:
    """Return (is_raw_nd2, path, ch_idx, axes, sizes) ONLY if layer is an unmodified raw ND2 channel."""
    try:
        src = getattr(layer, 'source', None)
        meta = getattr(layer, 'metadata', {}) or {}
        path = getattr(src, 'path', None) or lutify_metadata(meta, 'document_path')
        if not path or Path(path).suffix.lower() != '.nd2':
            return False, None, None, (), {}
        if getattr(src, 'reader_plugin', None) not in (PLUGIN_NAME, None):
            return False, None, None, (), {}
        if lutify_metadata(meta, 'child_image', False) or lutify_metadata(meta, 'processing_history'):
            return False, None, None, (), {}
        if getattr(layer, 'multiscale', False):
            return False, None, None, (), {}
        # Ensure data is still dask (unmodified lazy ND2) and affine is identity
        if not hasattr(layer.data, 'dask'):
            return False, None, None, (), {}
        aff = np.asarray(layer.affine.affine_matrix, dtype=float)
        if not np.allclose(aff, np.eye(layer.ndim + 1)):
            return False, None, None, (), {}
        if not Path(path).is_file():
            return False, None, None, (), {}
        ch_idx = meta.get('channel_index')
        if ch_idx is None:
            return False, None, None, (), {}
        import nd2
        with nd2.ND2File(str(path)) as f:
            axes = tuple(f.sizes.keys())
            sizes = {k: int(v) for k, v in f.sizes.items()}
        # Verify spatial & T dimensions match the raw file
        t_ax = _axis_index(layer, ('t', 'time'))
        if t_ax is not None and sizes.get('T') != int(layer.data.shape[t_ax]):
            return False, None, None, (), {}
        if sizes.get('Y') != int(layer.data.shape[-2]) or sizes.get('X') != int(layer.data.shape[-1]):
            return False, None, None, (), {}
        return True, str(Path(path).resolve()), int(ch_idx), axes, sizes
    except Exception:
        return False, None, None, (), {}


def build_video_export_snapshot(
    layers: list,
    *,
    start_frame: int,
    end_frame: int,
    step: int = 1,
    fps: float = 10.0,
    z_index: int | None = None,
    dims=None,
    layout_mode: str = 'merge',              # 'merge' | 'tiled' | 'channel_id:<id>' | channel_name
    explicit_channel_id: int | None = None,
    panel_order_ids: list[int] | None = None,
    crop: CropRegion | None = None,
    resolution: ResolutionSpec | None = None,
    encoding: EncodingConfig | None = None,
    panel_spacing: int | None = None,
    outer_margin: int = 0,
    show_timestamp: bool = True,
    show_speed: bool = True,
    show_frame_counter: bool = False,
    show_scale_bar: bool = True,
    show_channel_labels: bool | None = None,
    show_panel_borders: bool | None = None,
    rois: list | None = None,
    show_rois: bool = False,
    trace_snapshot: dict | None = None,
    trace_mode: str = 'full',                # 'full' | 'progressive'
    trace_height: int = 0,
    overlay_config: OverlayConfig | None = None,
    match_viewer: bool = True,
) -> VideoExportSnapshot:
    """Capture an immutable, thread-safe video export snapshot on the UI thread."""
    if not layers:
        raise ValueError('No image layers available for video export.')
    if float(fps) <= 0:
        raise ValueError(f'Playback FPS must be > 0, got {fps}.')

    # Freeze each channel with unique layer_id and channel_index
    frozen_channels: list[FrozenChannel] = []
    for idx, layer in enumerate(layers):
        raw = layer.data[0] if getattr(layer, 'multiscale', False) else layer.data
        shape = tuple(int(s) for s in raw.shape)
        spatial = 3 if getattr(layer, 'rgb', False) else 2
        lead = max(0, len(shape) - spatial)
        t_ax = _axis_index(layer, ('t', 'time'))
        z_ax = _axis_index(layer, ('z', 'depth'))
        fixed_steps = []
        for ax in range(lead):
            if ax == t_ax:
                continue
            size = shape[ax]
            if ax == z_ax and z_index is not None:
                step_val = max(0, min(int(z_index), size - 1))
            elif dims is not None:
                offset = dims.ndim - layer.ndim
                d_ax = ax + offset
                step_val = max(0, min(int(dims.current_step[d_ax]), size - 1)) if 0 <= d_ax < dims.ndim else 0
            else:
                step_val = 0
            fixed_steps.append((ax, step_val))
        py_um, px_um = _layer_pixel_size_um(layer)
        is_nd2, nd2_p, nd2_ci, nd2_ax, nd2_sz = _detect_raw_nd2_channel(layer)
        lut_spec = snapshot_channel_lut_spec(layer, channel_index=idx)
        frozen_channels.append(FrozenChannel(
            layer_id=id(layer),
            channel_index=idx,
            lut_spec=lut_spec,
            data_ref=raw,
            shape=shape,
            dtype_str=str(np.dtype(raw.dtype)),
            t_axis=t_ax,
            z_axis=z_ax,
            lead_fixed_steps=tuple(fixed_steps),
            px_um_y=py_um,
            px_um_x=px_um,
            is_raw_nd2=is_nd2,
            nd2_path=nd2_p,
            nd2_channel_idx=nd2_ci,
            nd2_axes=nd2_ax,
            nd2_sizes=nd2_sz,
        ))

    by_id = {ch.layer_id: ch for ch in frozen_channels}
    ordered_channels = (
        [by_id[cid] for cid in panel_order_ids if cid in by_id]
        if panel_order_ids else list(frozen_channels)
    )
    if not ordered_channels:
        raise ValueError('No valid channels selected for export.')

    visible_channels = [ch for ch in ordered_channels if ch.lut_spec.visible]

    # Resolve panel specs strictly by layer_id (never silently substitute channel 0 for invalid single-channel!)
    panel_specs: list[PanelSpec] = []
    if explicit_channel_id is not None:
        if explicit_channel_id not in by_id:
            raise ValueError(f'Selected channel ID {explicit_channel_id} is no longer available.')
        ch = by_id[explicit_channel_id]
        panel_specs.append(PanelSpec(
            kind='channel', display_name=ch.lut_spec.name, raw_name=ch.lut_spec.name,
            color_hex=ch.lut_spec.color_hex, channel_ids=(ch.layer_id,),
        ))
    elif layout_mode == 'merge':
        merge_chs = visible_channels if visible_channels else ordered_channels
        panel_specs.append(PanelSpec(
            kind='merge', display_name='Merge', raw_name='Merge',
            color_hex='#FFFFFF', channel_ids=tuple(c.layer_id for c in merge_chs),
        ))
    elif layout_mode == 'tiled':
        # Multi-channel tiled + Merge (only visible channels; if 1 channel, show that channel)
        tiled_chs = visible_channels if visible_channels else ordered_channels
        if len(tiled_chs) == 1:
            c = tiled_chs[0]
            panel_specs.append(PanelSpec(
                kind='channel', display_name=c.lut_spec.name, raw_name=c.lut_spec.name,
                color_hex=c.lut_spec.color_hex, channel_ids=(c.layer_id,),
            ))
        else:
            for c in tiled_chs:
                panel_specs.append(PanelSpec(
                    kind='channel', display_name=c.lut_spec.name, raw_name=c.lut_spec.name,
                    color_hex=c.lut_spec.color_hex, channel_ids=(c.layer_id,),
                ))
            panel_specs.append(PanelSpec(
                kind='merge', display_name='Merge', raw_name='Merge',
                color_hex='#FFFFFF', channel_ids=tuple(c.layer_id for c in tiled_chs),
            ))
    elif layout_mode == 'channels_side_by_side':
        side_chs = visible_channels if visible_channels else ordered_channels
        for c in side_chs:
            panel_specs.append(PanelSpec(
                kind='channel', display_name=c.lut_spec.name, raw_name=c.lut_spec.name,
                color_hex=c.lut_spec.color_hex, channel_ids=(c.layer_id,),
            ))
    elif isinstance(layout_mode, str) and layout_mode.startswith('channel_id:'):
        cid = int(layout_mode.split(':', 1)[1])
        if cid not in by_id:
            raise ValueError(f'Selected channel ID {cid} is invalid.')
        ch = by_id[cid]
        panel_specs.append(PanelSpec(
            kind='channel', display_name=ch.lut_spec.name, raw_name=ch.lut_spec.name,
            color_hex=ch.lut_spec.color_hex, channel_ids=(ch.layer_id,),
        ))
    else:
        # Backward-compatible match by channel name (errors explicitly if not found!)
        matches = [ch for ch in ordered_channels if ch.lut_spec.name == layout_mode]
        if not matches:
            raise ValueError(f'Selected channel "{layout_mode}" was not found among open channels.')
        ch = matches[0]
        panel_specs.append(PanelSpec(
            kind='channel', display_name=ch.lut_spec.name, raw_name=ch.lut_spec.name,
            color_hex=ch.lut_spec.color_hex, channel_ids=(ch.layer_id,),
        ))

    # Validate spatial shape & calibration consistency across all referenced channels (§2.3)
    used_ids = []
    for sp in panel_specs:
        for cid in sp.channel_ids:
            if cid not in used_ids:
                used_ids.append(cid)
    used_channels = [by_id[cid] for cid in used_ids]
    ref_ch = used_channels[0]
    src_h, src_w = int(ref_ch.shape[-2]), int(ref_ch.shape[-1])
    compat_warn = ''
    for ch in used_channels[1:]:
        if (int(ch.shape[-2]), int(ch.shape[-1])) != (src_h, src_w):
            raise ValueError(
                f'Channel "{ch.lut_spec.name}" shape ({ch.shape[-2]}×{ch.shape[-1]}) does not match '
                f'"{ref_ch.lut_spec.name}" ({src_h}×{src_w}). Align or register channels before exporting.'
            )
        if (ref_ch.px_um_x and ch.px_um_x and abs(ref_ch.px_um_x - ch.px_um_x) / ref_ch.px_um_x > 0.02):
            compat_warn = (
                f'Channel calibration mismatch ({ref_ch.px_um_x:.4g} vs {ch.px_um_x:.4g} µm/px). '
                'Verify spatial registration.'
            )

    # Frame count & timestamps (§4)
    ref_layer = layers[ref_ch.channel_index]
    n_t = int(ref_ch.shape[ref_ch.t_axis]) if ref_ch.t_axis is not None else 1
    frame_list = compute_frame_list(start_frame, end_frame, step, n_t)
    times, time_unit, time_source, is_uneven = resolve_video_timestamps(ref_layer, n_t)
    speed_lbl = compute_speed_label(times, frame_list, time_unit, float(fps), is_uneven) if show_speed else ''

    # Overlay config & calibration check
    cfg = overlay_config.clone() if (overlay_config is not None and match_viewer) else None
    cal_warn = ''
    if show_scale_bar:
        sb_unit_mode = cfg.scale_bar.unit_mode if cfg is not None else 'auto'
        if (ref_ch.px_um_x is None or ref_ch.px_um_x <= 0) and sb_unit_mode != 'px':
            cal_warn = 'Missing physical pixel calibration: physical scale bar disabled (switch unit to px to show pixel bar).'

    # Freeze ROIs
    frozen_rois: list[FrozenROI] = []
    if show_rois and rois:
        for r in rois:
            if not getattr(r, 'visible', True):
                continue
            contours = tuple(np.asarray(c, dtype=np.float64).copy() for c in r.display_contours() if len(c) >= 3)
            if contours:
                frozen_rois.append(FrozenROI(
                    roi_id=str(getattr(r, 'roi_id', '')),
                    name=str(getattr(r, 'name', '')),
                    color=str(getattr(r, 'color', '#FFFFFF')),
                    visible=True,
                    contours_yx=contours,
                ))

    # Freeze trace data (§3.3)
    frozen_trace: FrozenTrace | None = None
    if trace_snapshot and trace_snapshot.get('series'):
        tr_series = []
        for s in trace_snapshot['series']:
            vals = s['smoothed'] if s.get('smoothed') is not None else s['raw']
            tr_series.append({
                'label': str(s.get('label', '')),
                'color': str(s.get('color', '#69E696')),
                'values': np.asarray(vals, dtype=np.float64).copy(),
            })
        tr_events = []
        for ev in trace_snapshot.get('events', ()):
            if isinstance(ev, dict):
                tr_events.append(dict(ev))
            else:
                tr_events.append({
                    'name': str(getattr(ev, 'name', '')),
                    'color': str(getattr(ev, 'color', '#FACC15')),
                    'start_time': float(getattr(ev, 'start_time', 0.0)),
                    'end_time': getattr(ev, 'end_time', None),
                })
        frozen_trace = FrozenTrace(
            times=np.asarray(trace_snapshot['times'], dtype=np.float64).copy(),
            frames=np.asarray(trace_snapshot['frames'], dtype=np.int64).copy(),
            series=tuple(tr_series),
            events=tuple(tr_events),
            ylabel=str(trace_snapshot.get('ylabel', 'F')),
            time_unit=str(trace_snapshot.get('time_unit', 'Frame')),
            mode='progressive' if str(trace_mode).lower() == 'progressive' else 'full',
        )

    # Layout defaults: Original (1:1), single panel has 0 margin/0 spacing/0 decorative border by default (§2.1)
    n_panels = len(panel_specs)
    eff_spacing = (
        int(panel_spacing) if panel_spacing is not None
        else (int(round(cfg.panel_borders.gap_px)) if (cfg is not None and n_panels > 1) else (8 if n_panels > 1 else 0))
    )
    eff_margin = max(0, int(outer_margin))
    eff_bg = cfg.panel_borders.canvas_bg if cfg is not None else '#000000'
    eff_borders = (
        bool(show_panel_borders) if show_panel_borders is not None
        else (bool(cfg.panel_borders.visible) if (cfg is not None and n_panels > 1) else False)
    )
    eff_ch_labels = (
        bool(show_channel_labels) if show_channel_labels is not None
        else (bool(cfg.channel_labels.visible) if (cfg is not None and n_panels > 1) else (n_panels > 1))
    )
    eff_enc = encoding or EncodingConfig.from_preset('high_quality')
    eff_res = resolution or ResolutionSpec(preset='original', scale_factor=1.0)

    trace_gap = eff_spacing if (frozen_trace is not None and eff_spacing > 0) else 0
    layout = compute_video_layout(
        src_h, src_w, panel_specs,
        crop=crop,
        resolution=eff_res,
        encoding=eff_enc,
        panel_spacing=eff_spacing,
        outer_margin=eff_margin,
        has_trace=(frozen_trace is not None),
        trace_height=trace_height,
        trace_gap=trace_gap,
        bg_color=eff_bg,
        px_um_x=ref_ch.px_um_x,
        px_um_y=ref_ch.px_um_y,
    )

    return VideoExportSnapshot(
        channels=tuple(used_channels),
        panel_specs=tuple(panel_specs),
        frame_indices=tuple(frame_list),
        total_source_frames=n_t,
        frame_step=int(step),
        fps=float(fps),
        timestamps=times,
        time_unit=time_unit,
        time_source=time_source,
        is_uneven_time=is_uneven,
        speed_label=speed_lbl,
        layout=layout,
        encoding=eff_enc,
        resolution=eff_res,
        overlay_config=cfg,
        match_viewer=bool(match_viewer),
        show_scale_bar=bool(show_scale_bar),
        show_timestamp=bool(show_timestamp),
        show_speed=bool(show_speed),
        show_frame_counter=bool(show_frame_counter or (cfg is not None and cfg.frame_counter.visible)),
        show_channel_labels=eff_ch_labels,
        show_panel_borders=eff_borders,
        show_rois=bool(show_rois and frozen_rois),
        rois=tuple(frozen_rois),
        trace=frozen_trace,
        calibration_warning=cal_warn,
        compatibility_warning=compat_warn,
    )


# ---------------------------------------------------------------------------
# Fast Sequential Frame Source (Direct Persistent ND2 + Generic Frozen Array)
# ---------------------------------------------------------------------------

class _SequentialFrameReader:
    """Reads all required channels at source time `t` once per frame without touching UI caches."""

    def __init__(self, channels: tuple[FrozenChannel, ...], crop: CropRegion):
        self._channels = channels
        self._crop = crop
        self._nd2_handles: dict[str, object] = {}
        self._nd2_groups: dict[str, list[FrozenChannel]] = {}
        self._generic: list[FrozenChannel] = []

        for ch in channels:
            if ch.is_raw_nd2 and ch.nd2_path and ch.nd2_channel_idx is not None:
                self._nd2_groups.setdefault(ch.nd2_path, []).append(ch)
            else:
                self._generic.append(ch)

    def __enter__(self):
        if self._nd2_groups:
            import nd2
            for path in self._nd2_groups:
                self._nd2_handles[path] = nd2.ND2File(path)
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def close(self):
        for h in list(self._nd2_handles.values()):
            try:
                h.close()
            except Exception:
                pass
        self._nd2_handles.clear()

    def _nd2_seq_index(self, ch: FrozenChannel, t_idx: int) -> tuple[int, int | None]:
        """Compute flat ND2 read_frame index for non-(C, Y, X) axes and locate C axis in frame."""
        # ND2File.read_frame(seq_index) iterates over all axes before ('C', 'Y', 'X') in file.sizes order
        frame_axes = [a for a in ch.nd2_axes if a not in ('C', 'Y', 'X')]
        # Build step map from ch's non-spatial axes
        step_by_axis: dict[str, int] = {'T': int(t_idx)}
        # Map fixed non-T axes by matching axis order excluding C
        non_c_axes = [a for a in ch.nd2_axes if a != 'C']
        for ax_idx, step_val in ch.lead_fixed_steps:
            if 0 <= ax_idx < len(non_c_axes):
                step_by_axis[non_c_axes[ax_idx]] = int(step_val)
        seq_idx = 0
        for ax_name in frame_axes:
            sz = max(1, int(ch.nd2_sizes.get(ax_name, 1)))
            coord = max(0, min(sz - 1, int(step_by_axis.get(ax_name, 0))))
            seq_idx = seq_idx * sz + coord
        has_c = 'C' in ch.nd2_axes
        return seq_idx, (ch.nd2_channel_idx if has_c else None)

    def read_frame_planes(self, t_idx: int) -> dict[int, np.ndarray]:
        """Return `{layer_id: cropped_2d_array}` reading each channel exactly once."""
        y0, y1, x0, x1 = self._crop.y0, self._crop.y1, self._crop.x0, self._crop.x1
        planes: dict[int, np.ndarray] = {}

        # 1. Fast persistent joint multi-channel ND2 read
        for path, ch_list in self._nd2_groups.items():
            fh = self._nd2_handles.get(path)
            if fh is None:
                continue
            by_seq: dict[int, list[tuple[FrozenChannel, int | None]]] = {}
            for ch in ch_list:
                seq_i, c_idx = self._nd2_seq_index(ch, t_idx)
                by_seq.setdefault(seq_i, []).append((ch, c_idx))
            for seq_i, entries in by_seq.items():
                raw_frame = fh.read_frame(seq_i)
                for ch, c_idx in entries:
                    if c_idx is not None and raw_frame.ndim == 3:
                        # ND2 read_frame returns (C, Y, X) or (Y, X, C) depending on components
                        if raw_frame.shape[0] == ch.nd2_sizes.get('C') and raw_frame.shape[1:] == (ch.shape[-2], ch.shape[-1]):
                            sl = raw_frame[c_idx, y0:y1, x0:x1]
                        else:
                            sl = raw_frame[y0:y1, x0:x1, c_idx]
                    else:
                        sl = raw_frame[y0:y1, x0:x1]
                    planes[ch.layer_id] = np.ascontiguousarray(sl)

        # 2. Generic frozen array read (OME-TIFF, processed child layers, NumPy, Dask)
        for ch in self._generic:
            spatial = 3 if ch.lut_spec.is_rgb else 2
            lead = max(0, len(ch.shape) - spatial)
            fixed_map = dict(ch.lead_fixed_steps)
            idx_list: list = []
            for ax in range(lead):
                sz = ch.shape[ax]
                if ax == ch.t_axis:
                    idx_list.append(max(0, min(sz - 1, int(t_idx))))
                else:
                    idx_list.append(max(0, min(sz - 1, int(fixed_map.get(ax, 0)))))
            idx_list.append(slice(y0, y1))
            idx_list.append(slice(x0, x1))
            planes[ch.layer_id] = np.ascontiguousarray(np.asarray(ch.data_ref[tuple(idx_list)]))

        return planes


# ---------------------------------------------------------------------------
# Offscreen QImage / QPainter Static & Dynamic Overlay Renderer (§3.3)
# ---------------------------------------------------------------------------

def _qimage_rgba_array(qimg: QImage) -> np.ndarray:
    """Safely extract (H, W, 4) uint8 RGBA array from a QImage across both PyQt5 and PySide6."""
    if qimg.format() != QImage.Format.Format_RGBA8888:
        qimg = qimg.convertToFormat(QImage.Format.Format_RGBA8888)
    h, w = qimg.height(), qimg.width()
    if h <= 0 or w <= 0:
        return np.zeros((0, 0, 4), dtype=np.uint8)
    ptr = qimg.constBits()
    bpl = qimg.bytesPerLine()
    nbytes = bpl * h
    if hasattr(ptr, 'setsize'):
        ptr.setsize(nbytes)
    raw = np.frombuffer(ptr, dtype=np.uint8, count=nbytes).reshape(h, bpl)
    return np.array(raw[:, :w * 4].reshape(h, w, 4), dtype=np.uint8, copy=True)


@dataclass(frozen=True)
class _AlphaPatch:
    """Pre-extracted tight non-transparent RGBA patch for ultra-fast local compositing."""

    y0: int
    x0: int
    rgb_f: np.ndarray        # (h, w, 3) float32 premultiplied: src_rgb * alpha
    inv_alpha: np.ndarray    # (h, w, 1) float32: (1.0 - alpha)


def _extract_alpha_patches(rgba: np.ndarray, tile_size: int = 128) -> tuple[_AlphaPatch, ...]:
    """Split a full RGBA overlay into tight non-empty sub-patches so transparent pixels cost zero CPU."""
    h, w = rgba.shape[:2]
    alpha = rgba[..., 3]
    if not np.any(alpha):
        return ()
    patches: list[_AlphaPatch] = []
    # Partition into coarse grid tiles so corners/edges (scale bar + label + border) skip interior empty space
    for ty in range(0, h, tile_size):
        ty1 = min(h, ty + tile_size)
        for tx in range(0, w, tile_size):
            tx1 = min(w, tx + tile_size)
            sub_a = alpha[ty:ty1, tx:tx1]
            if not np.any(sub_a):
                continue
            ys, xs = np.nonzero(sub_a)
            y0 = ty + int(ys.min())
            y1 = ty + int(ys.max()) + 1
            x0 = tx + int(xs.min())
            x1 = tx + int(xs.max()) + 1
            sub = rgba[y0:y1, x0:x1]
            af = (sub[..., 3:4].astype(np.float32)) / np.float32(255.0)
            rgb_pre = sub[..., :3].astype(np.float32) * af
            inv_a = np.float32(1.0) - af
            patches.append(_AlphaPatch(y0=y0, x0=x0, rgb_f=rgb_pre, inv_alpha=inv_a))
    return tuple(patches)


def _blend_alpha_patch_inplace(dst_rgb: np.ndarray, patch: _AlphaPatch):
    """Alpha-composite a small pre-multiplied patch directly onto dst_rgb in-place."""
    ph, pw = patch.rgb_f.shape[:2]
    y0, x0 = patch.y0, patch.x0
    y1, x1 = min(dst_rgb.shape[0], y0 + ph), min(dst_rgb.shape[1], x0 + pw)
    if y1 <= y0 or x1 <= x0:
        return
    rh, rw = y1 - y0, x1 - x0
    roi = dst_rgb[y0:y1, x0:x1]
    blended = roi.astype(np.float32) * patch.inv_alpha[:rh, :rw] + patch.rgb_f[:rh, :rw]
    np.add(blended, np.float32(0.5), out=blended)
    np.clip(blended, 0.0, 255.0, out=blended)
    np.copyto(roi, blended, casting='unsafe')


def _render_badge_patch(
    tile_rect: tuple[float, float, float, float],
    text: str,
    *,
    position: str,
    font_family: str,
    font_size_px: float,
    font_weight: str,
    color_hex: str,
    opacity: float,
    margin_x: float,
    margin_y: float,
    bg_enabled: bool,
    bg_color: str = '#000000',
    bg_opacity: float = 0.45,
    outline: bool = True,
) -> _AlphaPatch | None:
    """Render one dynamic text badge into a tiny local RGBA QImage (no full-frame copy!)."""
    if not text:
        return None
    font = _qfont(font_family, font_size_px, font_weight)
    fm = QFontMetricsF(font)
    tw = fm.horizontalAdvance(text)
    th = fm.ascent() + max(fm.descent(), 1.0)
    pad_x = 7.0 if bg_enabled else 3.0
    pad_y = 4.0 if bg_enabled else 2.0
    bw = tw + 2.0 * pad_x
    bh = th + 2.0 * pad_y
    bx, by = anchor_box_in_tile(tile_rect, bw, bh, position, margin_x, margin_y)
    ix = max(0, int(math.floor(bx)) - 1)
    iy = max(0, int(math.floor(by)) - 1)
    iw = max(4, int(math.ceil(bw)) + 4)
    ih = max(4, int(math.ceil(bh)) + 4)

    qimg = QImage(iw, ih, QImage.Format.Format_RGBA8888)
    qimg.fill(Qt.GlobalColor.transparent)
    painter = QPainter(qimg)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
    ox = bx - ix
    oy = by - iy
    if bg_enabled:
        bg = QColor(bg_color)
        bg.setAlphaF(max(0.0, min(1.0, float(bg_opacity))))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(bg)
        painter.drawRoundedRect(QRectF(ox, oy, bw, bh), 4.0, 4.0)
    baseline = oy + pad_y + fm.ascent()
    tx = ox + pad_x
    painter.setFont(font)
    if outline:
        out_c = QColor('#000000')
        out_c.setAlphaF(0.78 * max(0.0, min(1.0, float(opacity))))
        painter.setPen(out_c)
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            painter.drawText(QPointF(tx + dx, baseline + dy), text)
    fg = QColor(color_hex)
    fg.setAlphaF(max(0.0, min(1.0, float(opacity))))
    painter.setPen(fg)
    painter.drawText(QPointF(tx, baseline), text)
    painter.end()

    rgba = _qimage_rgba_array(qimg)
    af = (rgba[..., 3:4].astype(np.float32)) / np.float32(255.0)
    return _AlphaPatch(y0=iy, x0=ix, rgb_f=rgba[..., :3].astype(np.float32) * af, inv_alpha=np.float32(1.0) - af)


def _sample_corner_luminance(rgb: np.ndarray, pos_key: str) -> float:
    if rgb.size == 0:
        return 0.0
    h, w = rgb.shape[:2]
    y0, y1 = (0, max(1, h // 4)) if 'top' in pos_key else (
        (max(0, h - max(1, h // 4)), h) if 'bottom' in pos_key else (h // 3, max(h // 3 + 1, 2 * h // 3))
    )
    x0, x1 = (0, max(1, w // 3)) if 'left' in pos_key else (
        (max(0, w - max(1, w // 3)), w) if 'right' in pos_key else (w // 3, max(w // 3 + 1, 2 * w // 3))
    )
    patch = rgb[y0:y1, x0:x1]
    if patch.size == 0:
        return 0.0
    lum = (0.2126 * patch[..., 0].astype(np.float32)
           + 0.7152 * patch[..., 1].astype(np.float32)
           + 0.0722 * patch[..., 2].astype(np.float32)) / 255.0
    return float(np.mean(lum))


def _draw_badge_qpainter(
    painter: QPainter,
    tile_rect: tuple[float, float, float, float],
    text: str,
    *,
    position: str,
    font_family: str,
    font_size_px: float,
    font_weight: str,
    color_hex: str,
    opacity: float,
    margin_x: float,
    margin_y: float,
    bg_enabled: bool,
    bg_color: str = '#000000',
    bg_opacity: float = 0.45,
    outline: bool = True,
):
    if not text:
        return
    font = _qfont(font_family, font_size_px, font_weight)
    fm = QFontMetricsF(font)
    tw = fm.horizontalAdvance(text)
    th = fm.ascent() + max(fm.descent(), 1.0)
    pad_x = 7.0 if bg_enabled else 2.0
    pad_y = 4.0 if bg_enabled else 1.0
    bw = tw + 2.0 * pad_x
    bh = th + 2.0 * pad_y
    bx, by = anchor_box_in_tile(tile_rect, bw, bh, position, margin_x, margin_y)
    box = QRectF(bx, by, bw, bh)

    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
    if bg_enabled:
        bg = QColor(bg_color)
        bg.setAlphaF(max(0.0, min(1.0, float(bg_opacity))))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(bg)
        painter.drawRoundedRect(box, 4.0, 4.0)

    baseline = by + pad_y + fm.ascent()
    tx = bx + pad_x
    painter.setFont(font)
    if outline:
        out_c = QColor('#000000')
        out_c.setAlphaF(0.75 * max(0.0, min(1.0, float(opacity))))
        painter.setPen(out_c)
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            painter.drawText(QPointF(tx + dx, baseline + dy), text)
    fg = QColor(color_hex)
    fg.setAlphaF(max(0.0, min(1.0, float(opacity))))
    painter.setPen(fg)
    painter.drawText(QPointF(tx, baseline), text)
    painter.restore()


class _TraceCanvasCache:
    """Pre-renders static fluorescence trace axes/curves/events ONCE for millisecond per-frame updates."""

    def __init__(self, trace: FrozenTrace, rect: tuple[int, int, int, int]):
        self.trace = trace
        self.rect = rect
        _, _, w, h = rect
        self.w = int(w)
        self.h = int(h)
        self.base_rgb, self.full_rgb, self.plot_bounds = self._render_static()
        self.t_min = float(trace.times[0]) if len(trace.times) else 0.0
        self.t_max = float(trace.times[-1]) if len(trace.times) else 1.0
        self.frame_min = int(np.min(trace.frames)) if len(trace.frames) else 0
        self.frame_max = int(np.max(trace.frames)) if len(trace.frames) else -1
        tx, ty, tw, th = rect
        self._no_data_patch = _render_badge_patch(
            (float(tx), float(ty), float(tx + tw), float(ty + th)),
            'No trace data for this frame',
            position='top_left', font_family='Arial', font_size_px=11.0,
            font_weight='Regular', color_hex='#A5AEBB', opacity=0.9,
            margin_x=12.0, margin_y=8.0, bg_enabled=True, bg_opacity=0.6, outline=False,
        )

    def _render_static(self) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float, float]]:
        dpi = 100.0
        fig_w = max(1.0, self.w / dpi)
        fig_h = max(1.0, self.h / dpi)
        times = self.trace.times
        x0 = float(times[0]) if len(times) else 0.0
        x1 = float(times[-1]) if len(times) > 1 and times[-1] > x0 else (x0 + 1.0)
        # Compute stable Y bounds across all series
        all_vals = [s['values'][np.isfinite(s['values'])] for s in self.trace.series if len(s['values'])]
        if all_vals and any(len(v) for v in all_vals):
            cat = np.concatenate([v for v in all_vals if len(v)])
            ymin, ymax = float(np.min(cat)), float(np.max(cat))
            span = max(ymax - ymin, 1e-6)
            ymin -= 0.08 * span
            ymax += 0.12 * span
        else:
            ymin, ymax = 0.0, 1.0

        def _make_fig(with_curves: bool):
            fig = Figure(figsize=(fig_w, fig_h), dpi=dpi, facecolor='#101319')
            ax = fig.add_subplot(111, facecolor='#101319')
            fig.subplots_adjust(left=0.08, right=0.98, top=0.90, bottom=0.20)
            ax.set_xlim(x0, x1)
            ax.set_ylim(ymin, ymax)
            for ev in self.trace.events:
                st = float(ev['start_time'])
                col = ev.get('color', '#FACC15')
                ax.axvline(st, color=col, linestyle='--', linewidth=1.3, zorder=2)
                if ev.get('end_time') is not None:
                    ax.axvspan(st, float(ev['end_time']), color=col, alpha=0.18, zorder=1)
                ax.text(st, 0.96, ev.get('name', ''), color=col, fontsize=max(8.0, self.h * 0.032),
                        transform=ax.get_xaxis_transform(), ha='center', va='top', fontweight='bold', zorder=4)
            if with_curves:
                for s in self.trace.series:
                    ax.plot(times[:len(s['values'])], s['values'], color=s['color'], linewidth=1.8,
                            label=s['label'], zorder=3)
            else:
                for s in self.trace.series:
                    ax.plot([], [], color=s['color'], linewidth=1.8, label=s['label'])
            fs = max(8.5, min(13.0, self.h * 0.034))
            ax.set_ylabel(self.trace.ylabel, color='#E6E9ED', fontsize=fs)
            ax.set_xlabel(self.trace.time_unit, color='#E6E9ED', fontsize=fs)
            ax.tick_params(colors='#CBD5E1', labelsize=max(7.5, fs - 1.0))
            for sp in ax.spines.values():
                sp.set_color('#475569')
            if 0 < len(self.trace.series) <= 6:
                ax.legend(loc='upper right', fontsize=max(7.5, fs - 1.5),
                          facecolor='#111827', edgecolor='#374151', labelcolor='#F3F4F6')
            canvas = FigureCanvasAgg(fig)
            canvas.draw()
            # Map data-space corners to exact top-left-origin pixel coordinates
            p_bl = ax.transData.transform((x0, ymin))
            p_tr = ax.transData.transform((x1, ymax))
            buf = np.asarray(canvas.buffer_rgba())[:, :, :3].copy()
            if buf.shape[0] != self.h or buf.shape[1] != self.w:
                buf = np.asarray(
                    PILImage.fromarray(buf).resize((self.w, self.h), PILImage.Resampling.BILINEAR),
                    dtype=np.uint8,
                )
            y_top = float(self.h) - float(p_tr[1])
            y_bot = float(self.h) - float(p_bl[1])
            return buf, (float(p_bl[0]), float(p_tr[0]), y_top, y_bot)

        full_rgb, bounds = _make_fig(with_curves=True)
        base_rgb = _make_fig(with_curves=False)[0] if self.trace.mode == 'progressive' else full_rgb
        return base_rgb, full_rgb, bounds

    def composite_into(self, frame_rgb: np.ndarray, source_frame: int, source_time: float):
        tx, ty, tw, th = self.rect
        dest = frame_rgb[ty:ty + th, tx:tx + tw]
        in_range = (self.frame_min <= source_frame <= self.frame_max) and (len(self.trace.times) > 0)
        x_left, x_right, y_top, y_bot = self.plot_bounds

        if self.trace.mode == 'progressive':
            np.copyto(dest, self.base_rgb)
            if in_range and self.t_max > self.t_min:
                frac = float(np.clip((source_time - self.t_min) / (self.t_max - self.t_min), 0.0, 1.0))
                cx = int(round(x_left + frac * (x_right - x_left)))
                cut = max(0, min(tw, cx + 1))
                dest[:, :cut] = self.full_rgb[:, :cut]
        else:
            np.copyto(dest, self.full_rgb)

        if in_range and self.t_max > self.t_min:
            frac = float(np.clip((source_time - self.t_min) / (self.t_max - self.t_min), 0.0, 1.0))
            cx = int(round(tx + x_left + frac * (x_right - x_left)))
            y0 = max(ty, int(round(ty + y_top)))
            y1 = min(ty + th, int(round(ty + y_bot)))
            x0 = max(tx, cx - 1)
            x1 = min(tx + tw, cx + 1)
            if y1 > y0 and x1 > x0:
                frame_rgb[y0:y1, x0:x1] = (239, 68, 68)
        elif not in_range:
            # Partial trace coverage: hide cursor cleanly and mark out-of-range
            if self._no_data_patch is not None:
                _blend_alpha_patch_inplace(frame_rgb, self._no_data_patch)


class _VideoFrameCompositor:
    """Reusable per-export compositor holding precomputed LUTs, static overlay QImage, and trace cache."""

    def __init__(self, snapshot: VideoExportSnapshot):
        self.snap = snapshot
        self.layout = snapshot.layout
        self.channels_by_id = {ch.layer_id: ch for ch in snapshot.channels}
        self.luts: dict[int, np.ndarray | None] = {
            ch.layer_id: build_channel_lut(ch.lut_spec, np.dtype(ch.dtype_str))
            for ch in snapshot.channels
        }
        self._bg_rgb = self._parse_hex_rgb(self.layout.bg_color)
        self._auto_contrast_state: dict[int, str] = {}
        self._trace_cache: _TraceCanvasCache | None = (
            _TraceCanvasCache(snapshot.trace, self.layout.trace_rect)
            if (snapshot.trace is not None and self.layout.trace_rect is not None)
            else None
        )
        self._sb_style = self._effective_scale_bar_style()
        self._dynamic_scale_bar = bool(
            self.snap.show_scale_bar
            and self._sb_style is not None
            and self._sb_style.color_mode == 'auto_contrast'
        )
        # Prebuild uint8 LUTs for single-channel panels (4x less DRAM traffic!) & float32 LUTs for multi-channel merge
        self.luts_u8: dict[int, np.ndarray | None] = {}
        for cid, lut_f in self.luts.items():
            if lut_f is not None:
                self.luts_u8[cid] = np.clip(lut_f * np.float32(255.0) + np.float32(0.5), 0.0, 255.0).astype(np.uint8)
            else:
                self.luts_u8[cid] = None
        # Prebuild compact uint16 fixed-point LUTs (scale 64*255=16320) for 2..4 channel additive merge (fits L2 cache!)
        self.luts_u16: dict[int, np.ndarray | None] = {}
        for cid, lut_f in self.luts.items():
            if lut_f is not None:
                self.luts_u16[cid] = np.clip(np.rint(lut_f * np.float32(16320.0)), 0, 16320).astype(np.uint16)
            else:
                self.luts_u16[cid] = None
        self._static_patches: tuple[_AlphaPatch, ...] = self._build_static_patches()
        self._qpainter_lock = threading.Lock()
        self._badge_cache: dict[tuple, _AlphaPatch | None] = {}

    @staticmethod
    def _parse_hex_rgb(hex_str: str) -> tuple[int, int, int]:
        c = QColor(hex_str or '#000000')
        if not c.isValid():
            return (0, 0, 0)
        return (c.red(), c.green(), c.blue())

    def _effective_scale_bar_style(self) -> ScaleBarStyle | None:
        if not self.snap.show_scale_bar:
            return None
        if self.snap.overlay_config is not None:
            sb = self.snap.overlay_config.clone().scale_bar
            sb.visible = True
            return sb
        return ScaleBarStyle(style='minimal', font_size=14.0, bar_thickness=3.0, size_mode='adaptive')

    def _draw_scale_bar_for_panel(
        self,
        painter: QPainter,
        panel_idx: int,
        panel: PanelRect,
        *,
        local_lum: float | None = None,
    ):
        sb = self._sb_style
        if sb is None:
            return
        n_panels = len(self.layout.panels)
        is_merge = panel.spec.kind == 'merge'
        if not tile_shows_scale_bar(
            panel.spec.raw_name,
            is_merge_tile=is_merge,
            is_selected_tile=(panel_idx == 0),
            has_multiple_tiles=(n_panels > 1),
            style=sb,
        ):
            return
        # Physical vs Pixel calibration check (§2.3)
        if sb.unit_mode == 'px' or (sb.length_mode == 'fixed' and sb.fixed_unit == 'px'):
            # Pixel-scale mode: 1 pixel = 1 unit scaled by panel.scale_x
            eff_um = 1.0 / max(panel.scale_x, 1e-6)
        else:
            eff_um = panel.eff_um_per_out_px_y if sb.orientation == 'vertical' else panel.eff_um_per_out_px_x
            if eff_um is None or eff_um <= 0:
                return
        tile_rect = (float(panel.x), float(panel.y), float(panel.x + panel.w), float(panel.y + panel.h))
        metrics = resolve_scale_bar_metrics(float(panel.w), float(panel.h), sb)
        comp = choose_scale_bar_length(
            float(panel.w), float(panel.h), eff_um, sb, hide_label_override=metrics.hide_label_auto,
        )
        if comp is None:
            return
        prev_auto = self._auto_contrast_state.get(panel_idx)
        bar_hex, lbl_hex = resolve_scale_bar_colors(
            sb,
            channel_color=panel.spec.color_hex if not is_merge else None,
            local_luminance=local_lum,
            previous_auto_color=prev_auto,
        )
        if sb.color_mode == 'auto_contrast':
            self._auto_contrast_state[panel_idx] = bar_hex
        draw_scale_bar_qpainter(
            painter, tile_rect, comp, metrics, sb, bar_hex, lbl_hex, tile_key=panel.spec.raw_name,
        )

    def _build_static_patches(self) -> tuple[_AlphaPatch, ...]:
        """Render all frame-invariant overlays ONCE into a RGBA QImage and extract tight non-empty dirty patches."""
        cfg = self.snap.overlay_config
        has_any = (
            self.snap.show_panel_borders
            or self.snap.show_channel_labels
            or self.snap.show_rois
            or (self.snap.show_scale_bar and not self._dynamic_scale_bar)
            or (cfg is not None and cfg.watermark.visible and bool(cfg.watermark.text))
        )
        if not has_any:
            return ()

        img = QImage(self.layout.final_w, self.layout.final_h, QImage.Format.Format_RGBA8888)
        img.fill(Qt.GlobalColor.transparent)
        painter = QPainter(img)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        for idx, panel in enumerate(self.layout.panels):
            tile_rect = (float(panel.x), float(panel.y), float(panel.x + panel.w), float(panel.y + panel.h))
            # 1. Static ROI contours transformed strictly with (crop, scale, panel_offset) (§2.3)
            if self.snap.show_rois and self.snap.rois:
                roi_lw = cfg.roi_appearance.line_width if cfg is not None else 1.8
                roi_fill = cfg.roi_appearance.fill_opacity if cfg is not None else 0.0
                painter.save()
                painter.setClipRect(QRectF(panel.x, panel.y, panel.w, panel.h))
                for roi in self.snap.rois:
                    col = QColor(roi.color)
                    pen = QPen(col, max(1.0, float(roi_lw)))
                    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                    painter.setPen(pen)
                    if roi_fill > 0.005:
                        fill_c = QColor(col)
                        fill_c.setAlphaF(max(0.0, min(1.0, float(roi_fill))))
                        painter.setBrush(fill_c)
                    else:
                        painter.setBrush(Qt.BrushStyle.NoBrush)
                    for pts_yx in roi.contours_yx:
                        xs = panel.x + (pts_yx[:, 1] - panel.crop_x0 - panel.src_crop_offset_x) * panel.scale_x
                        ys = panel.y + (pts_yx[:, 0] - panel.crop_y0 - panel.src_crop_offset_y) * panel.scale_y
                        poly = QPolygonF([QPointF(float(x), float(y)) for x, y in zip(xs, ys)])
                        painter.drawPolygon(poly)
                painter.restore()

            # 2. Panel border (respects PanelBorderStyle; off by default for single 1:1 panel)
            if self.snap.show_panel_borders:
                b_col = QColor(cfg.panel_borders.color if cfg is not None else '#FFFFFF')
                b_col.setAlphaF(max(0.0, min(1.0, float(cfg.panel_borders.opacity if cfg is not None else 0.70))))
                b_w = max(0.5, float(cfg.panel_borders.width if cfg is not None else 1.0))
                painter.setPen(QPen(b_col, b_w))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                half = b_w / 2.0
                painter.drawRect(QRectF(panel.x + half, panel.y + half, panel.w - b_w, panel.h - b_w))

            # 3. Channel label (with custom alias preserving raw metadata)
            if self.snap.show_channel_labels:
                if cfg is not None:
                    cs = cfg.channel_labels
                    base_name = cs.merge_text if panel.spec.kind == 'merge' else panel.spec.display_name
                    disp = cs.custom_names.get(panel.spec.raw_name, base_name)
                    col_hex = (
                        (cs.merge_color if panel.spec.kind == 'merge' else panel.spec.color_hex)
                        if cs.use_channel_color else cs.custom_color
                    )
                    _draw_badge_qpainter(
                        painter, tile_rect, disp,
                        position=cs.position, font_family=cs.font_family,
                        font_size_px=cs.font_size, font_weight=cs.font_weight,
                        color_hex=col_hex, opacity=cs.opacity,
                        margin_x=cs.margin_x, margin_y=cs.margin_y,
                        bg_enabled=cs.bg_enabled, bg_color=cs.bg_color,
                        bg_opacity=cs.bg_opacity, outline=cs.text_outline,
                    )
                else:
                    _draw_badge_qpainter(
                        painter, tile_rect, panel.spec.display_name,
                        position='top_left', font_family='Arial',
                        font_size_px=13.0, font_weight='Medium',
                        color_hex=panel.spec.color_hex, opacity=1.0,
                        margin_x=10.0, margin_y=8.0, bg_enabled=True, bg_opacity=0.45, outline=True,
                    )

            # 4. Static scale bar (skipped here if color_mode == 'auto_contrast', which updates per frame)
            if self.snap.show_scale_bar and not self._dynamic_scale_bar:
                self._draw_scale_bar_for_panel(painter, idx, panel)

        # 5. Static watermark on primary panel
        if cfg is not None and cfg.watermark.visible and cfg.watermark.text and self.layout.panels:
            p0 = self.layout.panels[0]
            wm = cfg.watermark
            _draw_badge_qpainter(
                painter, (float(p0.x), float(p0.y), float(p0.x + p0.w), float(p0.y + p0.h)),
                wm.text,
                position=wm.position, font_family=wm.font_family,
                font_size_px=wm.font_size, font_weight='Regular',
                color_hex=wm.color, opacity=wm.opacity,
                margin_x=wm.margin_x, margin_y=wm.margin_y,
                bg_enabled=False, outline=False,
            )
        painter.end()
        return _extract_alpha_patches(_qimage_rgba_array(img))

    def _render_dynamic_scale_bar_patches(self, panel_rgbs: list[np.ndarray]) -> tuple[_AlphaPatch, ...]:
        img = QImage(self.layout.final_w, self.layout.final_h, QImage.Format.Format_RGBA8888)
        img.fill(Qt.GlobalColor.transparent)
        painter = QPainter(img)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        for p_idx, (panel, prgb) in enumerate(zip(self.layout.panels, panel_rgbs)):
            lum = _sample_corner_luminance(prgb, self._sb_style.position)
            self._draw_scale_bar_for_panel(painter, p_idx, panel, local_lum=lum)
        painter.end()
        return _extract_alpha_patches(_qimage_rgba_array(img))

    def render_frame(
        self,
        source_frame: int,
        planes_by_id: dict[int, np.ndarray],
        out_rgb: np.ndarray | None = None,
        stats: ExportStats | None = None,
        scratch: dict | None = None,
    ) -> np.ndarray:
        """Composite one output frame using L2-cache-friendly LUTs, cached dirty patches, and dynamic badges."""
        lay = self.layout
        if out_rgb is None or out_rgb.shape != (lay.final_h, lay.final_w, 3) or out_rgb.dtype != np.uint8:
            out_rgb = np.empty((lay.final_h, lay.final_w, 3), dtype=np.uint8)
        if (lay.pad_right or lay.pad_bottom or lay.outer_margin or lay.panel_spacing
                or not lay.is_original_1to1 or lay.trace_rect is not None):
            out_rgb[:] = self._bg_rgb

        # Step 1: Fast LUT mapping per unique channel (reuse across tiled & merge panels!)
        t0 = time.perf_counter()
        use_u16_merge = (
            self.snap.encoding.preset != 'lossless_rgb'
            and self.snap.encoding.pix_fmt != 'bgr0'
            and 1 < len(planes_by_id) <= 4
            and all(self.luts_u16.get(cid) is not None for cid in planes_by_id)
        )
        contribs_u16: dict[int, np.ndarray] = {}
        contribs_f32: dict[int, np.ndarray] = {}
        if use_u16_merge:
            for ch_id, plane in planes_by_id.items():
                lut16 = self.luts_u16[ch_id]
                # Preallocate per-worker u16 channel buffer when scratch provided
                key = ('u16_ch', ch_id, plane.shape)
                buf = scratch.get(key) if scratch is not None else None
                if buf is None or buf.shape != (*plane.shape, 3):
                    buf = np.empty((*plane.shape, 3), dtype=np.uint16)
                    if scratch is not None:
                        scratch[key] = buf
                np.take(lut16, plane, axis=0, out=buf)
                contribs_u16[ch_id] = buf
        elif len(planes_by_id) == 1:
            # Single channel fast path: check if uint8 LUT available
            cid, plane = next(iter(planes_by_id.items()))
            if self.luts_u8.get(cid) is None:
                contribs_f32[cid] = map_single_channel_float(plane, self.channels_by_id[cid].lut_spec, lut=None)
        else:
            for ch_id, plane in planes_by_id.items():
                ch = self.channels_by_id[ch_id]
                contribs_f32[ch_id] = map_single_channel_float(plane, ch.lut_spec, lut=self.luts.get(ch_id))

        # Step 2: Populate each panel (zero resampling when 1:1!)
        panel_rgbs: list[np.ndarray] = []
        t_scale_acc = 0.0
        for panel in lay.panels:
            is_1to1_panel = (
                panel.w == panel.crop_w and panel.h == panel.crop_h
                and panel.src_crop_offset_x == 0.0 and panel.src_crop_offset_y == 0.0
            )
            target_view = out_rgb[panel.y:panel.y + panel.h, panel.x:panel.x + panel.w] if is_1to1_panel else None
            cids = [cid for cid in panel.spec.channel_ids if cid in planes_by_id]

            if len(cids) == 1 and self.luts_u8.get(cids[0]) is not None:
                # Ultra-fast L2-cache uint8 LUT direct lookup!
                cid = cids[0]
                if target_view is not None:
                    np.take(self.luts_u8[cid], planes_by_id[cid], axis=0, out=target_view)
                    rgb_src = target_view
                else:
                    rgb_src = self.luts_u8[cid][planes_by_id[cid]]
            elif use_u16_merge and len(cids) >= 2:
                # Exact fixed-point uint16 additive sum (scale 16320 = 255*64, zero overflow for <=4 ch)
                acc_key = ('u16_acc', panel.crop_h, panel.crop_w)
                acc = scratch.get(acc_key) if scratch is not None else None
                if acc is None or acc.shape != (panel.crop_h, panel.crop_w, 3):
                    acc = np.empty((panel.crop_h, panel.crop_w, 3), dtype=np.uint16)
                    if scratch is not None:
                        scratch[acc_key] = acc
                np.add(contribs_u16[cids[0]], contribs_u16[cids[1]], out=acc)
                for cid in cids[2:]:
                    np.add(acc, contribs_u16[cid], out=acc)
                np.minimum(acc, np.uint16(16320), out=acc)
                np.add(acc, np.uint16(32), out=acc)
                np.right_shift(acc, np.uint16(6), out=acc)
                if target_view is not None:
                    np.copyto(target_view, acc, casting='unsafe')
                    rgb_src = target_view
                else:
                    rgb_src = acc.astype(np.uint8)
            else:
                # Exact float32 fallback (float/int32/RGB or >4 channels)
                c_list = [
                    contribs_f32[cid] if cid in contribs_f32
                    else map_single_channel_float(planes_by_id[cid], self.channels_by_id[cid].lut_spec, lut=self.luts.get(cid))
                    for cid in cids
                ]
                rgb_src = composite_channel_contributions(c_list, out_u8=target_view)

            if is_1to1_panel:
                panel_rgbs.append(target_view)
            else:
                ts0 = time.perf_counter()
                is_lbl = any(self.channels_by_id[cid].is_discrete_label for cid in cids)
                rgb_scaled = resize_panel_rgb(
                    rgb_src, panel.w, panel.h,
                    upscale_filter=self.snap.resolution.upscale_filter,
                    is_discrete_label=is_lbl,
                    fit_mode=self.snap.resolution.fit_mode,
                    src_crop_offset_x=panel.src_crop_offset_x,
                    src_crop_offset_y=panel.src_crop_offset_y,
                    scale_x=panel.scale_x,
                    scale_y=panel.scale_y,
                )
                t_scale_acc += time.perf_counter() - ts0
                out_rgb[panel.y:panel.y + panel.h, panel.x:panel.x + panel.w] = rgb_scaled
                panel_rgbs.append(out_rgb[panel.y:panel.y + panel.h, panel.x:panel.x + panel.w])
        t1 = time.perf_counter()
        if stats is not None:
            stats.lut_merge_s += (t1 - t0) - t_scale_acc
            stats.scale_s += t_scale_acc

        # Step 3: Blit pre-rendered trace + crisp 2px vertical cursor line (§3.3)
        source_time = float(self.snap.timestamps[source_frame]) if source_frame < len(self.snap.timestamps) else float(source_frame)
        if self._trace_cache is not None:
            tt0 = time.perf_counter()
            self._trace_cache.composite_into(out_rgb, source_frame, source_time)
            if stats is not None:
                stats.trace_s += time.perf_counter() - tt0

        # Step 4: Composite ONLY tight dirty RGBA patches directly onto out_rgb (zero QImage detach!)
        has_dyn = (
            bool(self._static_patches)
            or self.snap.show_timestamp
            or self.snap.show_frame_counter
            or self._dynamic_scale_bar
        )
        if has_dyn:
            to0 = time.perf_counter()
            for patch in self._static_patches:
                _blend_alpha_patch_inplace(out_rgb, patch)

            cfg = self.snap.overlay_config
            if self._dynamic_scale_bar:
                with self._qpainter_lock:
                    dyn_patches = self._render_dynamic_scale_bar_patches(panel_rgbs)
                for patch in dyn_patches:
                    _blend_alpha_patch_inplace(out_rgb, patch)

            if lay.panels:
                p0 = lay.panels[0]
                p0_rect = (float(p0.x), float(p0.y), float(p0.x + p0.w), float(p0.y + p0.h))
                if self.snap.show_timestamp and self.snap.time_unit == 's':
                    fmt_mode = cfg.timestamp.format_mode if cfg is not None else 'auto'
                    ts_base = format_timestamp_text(source_time, 's', fmt_mode)
                    ts_str = f'{ts_base}  ({self.snap.speed_label})' if self.snap.speed_label else ts_base
                    if cfg is not None:
                        ts_pos = cfg.timestamp.position
                        if self.snap.show_channel_labels and ts_pos == cfg.channel_labels.position:
                            ts_pos = 'top_right'
                        ts_kwargs = dict(
                            position=ts_pos, font_family=cfg.timestamp.font_family,
                            font_size_px=cfg.timestamp.font_size, font_weight=cfg.timestamp.font_weight,
                            color_hex=cfg.timestamp.color, opacity=cfg.timestamp.opacity,
                            margin_x=cfg.timestamp.margin_x, margin_y=cfg.timestamp.margin_y,
                            bg_enabled=cfg.timestamp.bg_enabled, bg_opacity=cfg.timestamp.bg_opacity,
                            outline=True,
                        )
                    else:
                        ts_pos = 'top_right' if self.snap.show_channel_labels else 'top_left'
                        ts_kwargs = dict(
                            position=ts_pos, font_family='Arial',
                            font_size_px=14.0, font_weight='Medium',
                            color_hex='#FFFFFF', opacity=0.95,
                            margin_x=12.0, margin_y=10.0, bg_enabled=True, bg_opacity=0.45, outline=True,
                        )
                    with self._qpainter_lock:
                        ts_patch = _render_badge_patch(p0_rect, ts_str, **ts_kwargs)
                    if ts_patch is not None:
                        _blend_alpha_patch_inplace(out_rgb, ts_patch)

                if self.snap.show_frame_counter:
                    fc_str = f'Frame {source_frame + 1} / {self.snap.total_source_frames}'
                    if cfg is not None:
                        fc = cfg.frame_counter
                        fc_kwargs = dict(
                            position=fc.position, font_family=fc.font_family,
                            font_size_px=fc.font_size, font_weight=fc.font_weight,
                            color_hex=fc.color, opacity=fc.opacity,
                            margin_x=fc.margin_x, margin_y=fc.margin_y,
                            bg_enabled=fc.bg_enabled, bg_opacity=fc.bg_opacity, outline=True,
                        )
                    else:
                        fc_kwargs = dict(
                            position='bottom_left', font_family='Arial',
                            font_size_px=12.0, font_weight='Regular',
                            color_hex='#E6E9ED', opacity=0.90,
                            margin_x=12.0, margin_y=10.0, bg_enabled=True, bg_opacity=0.45, outline=True,
                        )
                    with self._qpainter_lock:
                        fc_patch = _render_badge_patch(p0_rect, fc_str, **fc_kwargs)
                    if fc_patch is not None:
                        _blend_alpha_patch_inplace(out_rgb, fc_patch)

            if stats is not None:
                stats.overlay_s += time.perf_counter() - to0
        return out_rgb


# ---------------------------------------------------------------------------
# Hardware Probe, Fallback, Strict Fidelity & Direct FFmpeg Pipe Writer (§6)
# ---------------------------------------------------------------------------

_PROBE_CACHE: dict[tuple, tuple[bool, str]] = {}


def _probe_ffmpeg_encoder(
    encoder: str,
    width: int,
    height: int,
    pix_fmt: str,
    fps: float,
    video_args: list[str],
) -> tuple[bool, str]:
    """Trial-encode 2 black frames with exact dimensions/pix_fmt/args to confirm hardware support."""
    key = (encoder, int(width), int(height), pix_fmt, tuple(video_args))
    if key in _PROBE_CACHE:
        return _PROBE_CACHE[key]
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        exe, '-hide_banner', '-loglevel', 'error',
        '-f', 'lavfi', '-i', f'color=c=black:s={int(width)}x{int(height)}:r={max(1, int(round(fps)))}:d=0.2',
        '-frames:v', '2',
        *video_args,
        '-f', 'null', '-',
    ]
    kwargs = {'creationflags': getattr(subprocess, 'CREATE_NO_WINDOW', 0)} if os.name == 'nt' else {}
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=12, **kwargs)
        ok = proc.returncode == 0
        reason = proc.stderr.strip().splitlines()[-1] if (not ok and proc.stderr.strip()) else ''
    except Exception as exc:
        ok, reason = False, str(exc)
    _PROBE_CACHE[key] = (ok, reason)
    return ok, reason


def resolve_and_probe_encoder(
    enc: EncodingConfig,
    width: int,
    height: int,
    fps: float,
    *,
    path_suffix: str | None = None,
) -> ResolvedEncoder:
    """Resolve final encoder, enforce strict fidelity (4:4:4 / Lossless), and probe NVENC fallback."""
    cont = (path_suffix.lstrip('.').lower() if path_suffix else enc.container.lower())
    if cont not in ('mp4', 'mkv', 'gif'):
        cont = enc.container.lower()

    if cont == 'gif' or enc.encoder == 'gif':
        return ResolvedEncoder(
            encoder='gif', container='gif', pix_fmt='palette8',
            quality_label='GIF 256-color streaming (per-frame palette)',
            ffmpeg_video_args=[
                '-vf', 'split[s0][s1];[s0]palettegen=stats_mode=single[p];[s1][p]paletteuse=new=1:dither=bayer:bayer_scale=3',
                '-loop', str(int(enc.gif_loop)),
            ],
            compatibility_note='GIF uses a 256-color palette; use MP4/MKV for high dynamic range fluorescence.',
        )

    pix_fmt = enc.pix_fmt.lower()
    is_lossless = (enc.preset == 'lossless_rgb' or enc.encoder == 'ffv1' or pix_fmt in ('bgr0', 'rgb24'))
    if is_lossless:
        if cont != 'mkv':
            raise ValueError(
                'Lossless RGB (FFV1) requires the MKV (.mkv) container. '
                'Select MKV format instead of silently downgrading to lossy MP4.'
            )
        args = [
            '-c:v', 'ffv1', '-level', '3', '-coder', '1', '-context', '1',
            '-g', '1', '-slicecrc', '1', '-pix_fmt', 'bgr0',
            '-colorspace', 'rgb', '-color_range', 'pc',
        ]
        ok, err = _probe_ffmpeg_encoder('ffv1', width, height, 'bgr0', fps, args)
        if not ok:
            raise RuntimeError(f'Lossless RGB FFV1 encoder failed probe ({err}). Refusing to downgrade to lossy.')
        return ResolvedEncoder(
            encoder='ffv1', container='mkv', pix_fmt='bgr0',
            quality_label='FFV1 Lossless RGB (bgr0)',
            ffmpeg_video_args=args,
            compatibility_note='Bit-exact lossless RGB (rendered frames). Best played in VLC / mpv; keep raw ND2/OME-TIFF for quantitative analysis.',
        )

    # Validate explicit H.264 pixel format
    if pix_fmt not in ('yuv420p', 'yuv444p'):
        pix_fmt = 'yuv420p'

    compat_note = (
        '4:4:4 chroma preserves sharp red/green fine lines but has limited support in Windows Media Player / PowerPoint (recommended: VLC / mpv).'
        if pix_fmt == 'yuv444p' else ''
    )

    color_args = [
        '-vf', 'scale=in_range=full:out_color_matrix=bt709:out_range=tv',
        '-colorspace', 'bt709', '-color_primaries', 'bt709',
        '-color_trc', 'bt709', '-color_range', 'tv',
    ]

    def _x264_args() -> list[str]:
        a = [
            '-c:v', 'libx264',
            '-preset', enc.x264_preset,
            '-crf', str(int(enc.x264_crf)),
            '-pix_fmt', pix_fmt,
            *color_args,
        ]
        if cont == 'mp4':
            a.extend(['-movflags', '+faststart'])
        return a

    def _nvenc_args() -> list[str]:
        a = [
            '-c:v', 'h264_nvenc',
            '-preset', enc.nvenc_preset,
            '-rc', 'vbr',
            '-cq', str(int(enc.nvenc_cq)),
            '-b:v', '0',
            '-pix_fmt', pix_fmt,
            *color_args,
        ]
        if cont == 'mp4':
            a.extend(['-movflags', '+faststart'])
        return a

    wants_nvenc = (
        enc.encoder == 'h264_nvenc'
        or (enc.encoder == 'auto' and enc.hw_accel in ('auto', 'nvenc'))
    )
    if wants_nvenc:
        # Check NVENC H.264 4096×4096 hardware limit & 4:4:4 support explicitly
        nv_args = _nvenc_args()
        ok, err = _probe_ffmpeg_encoder('h264_nvenc', width, height, pix_fmt, fps, nv_args)
        if ok:
            return ResolvedEncoder(
                encoder='h264_nvenc', container=cont, pix_fmt=pix_fmt,
                quality_label=f'H.264 NVENC ({enc.nvenc_preset}, CQ {enc.nvenc_cq})',
                ffmpeg_video_args=nv_args,
                compatibility_note=compat_note,
            )
        if enc.hw_accel == 'nvenc' or enc.encoder == 'h264_nvenc':
            # Explicit NVENC requested without Auto fallback: do NOT silently downgrade!
            raise RuntimeError(
                f'H.264 NVENC could not initialize at {width}×{height} ({pix_fmt}): {err or "encoder unavailable"}. '
                'Switch Hardware Acceleration to Auto or CPU (libx264), or adjust resolution/layout.'
            )
        # Auto mode: cleanly fall back to libx264 preserving exact resolution, quality tier & pix_fmt
        fallback_msg = f'NVENC unavailable for {width}×{height} {pix_fmt} ({err or "unsupported"}); fell back to libx264.'
        cpu_args = _x264_args()
        ok_cpu, err_cpu = _probe_ffmpeg_encoder('libx264', width, height, pix_fmt, fps, cpu_args)
        if not ok_cpu:
            raise RuntimeError(f'CPU libx264 fallback failed ({err_cpu}).')
        return ResolvedEncoder(
            encoder='libx264', container=cont, pix_fmt=pix_fmt,
            quality_label=f'libx264 ({enc.x264_preset}, CRF {enc.x264_crf})',
            ffmpeg_video_args=cpu_args,
            fallback_reason=fallback_msg,
            compatibility_note=compat_note,
        )

    cpu_args = _x264_args()
    ok_cpu, err_cpu = _probe_ffmpeg_encoder('libx264', width, height, pix_fmt, fps, cpu_args)
    if not ok_cpu:
        raise RuntimeError(f'libx264 encoder failed probe at {width}×{height} ({pix_fmt}): {err_cpu}')
    return ResolvedEncoder(
        encoder='libx264', container=cont, pix_fmt=pix_fmt,
        quality_label=f'libx264 ({enc.x264_preset}, CRF {enc.x264_crf})',
        ffmpeg_video_args=cpu_args,
        compatibility_note=compat_note,
    )


class _FFmpegPipeWriter:
    """Zero-rescaling rawvideo stdin pipe to FFmpeg supporting MP4, MKV (FFV1/x264), and streaming GIF."""

    def __init__(self, out_path: Path, width: int, height: int, fps: float, resolved: ResolvedEncoder):
        self.out_path = Path(out_path)
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self.resolved = resolved
        self._proc: subprocess.Popen | None = None
        self._stderr_chunks: list[bytes] = []
        self._stderr_thread: threading.Thread | None = None

    def open(self):
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            exe, '-y', '-hide_banner', '-loglevel', 'error',
            '-f', 'rawvideo',
            '-vcodec', 'rawvideo',
            '-pix_fmt', 'rgb24',
            '-s', f'{self.width}x{self.height}',
            '-r', f'{self.fps:.6g}',
            '-i', 'pipe:0',
            *self.resolved.ffmpeg_video_args,
            str(self.out_path),
        ]
        # Suppress console window flash on Windows
        kwargs = {}
        if os.name == 'nt':
            kwargs['creationflags'] = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            bufsize=self.width * self.height * 3 * 2,
            **kwargs,
        )
        # Drain stderr continuously so FFmpeg can never block on pipe buffer
        def _drain():
            try:
                assert self._proc is not None and self._proc.stderr is not None
                while True:
                    chunk = self._proc.stderr.read(4096)
                    if not chunk:
                        break
                    self._stderr_chunks.append(chunk)
            except Exception:
                pass
        self._stderr_thread = threading.Thread(target=_drain, daemon=True)
        self._stderr_thread.start()

    def write_frame(self, rgb: np.ndarray):
        assert self._proc is not None and self._proc.stdin is not None
        if rgb.shape != (self.height, self.width, 3) or rgb.dtype != np.uint8:
            raise ValueError(f'Frame shape/dtype mismatch: expected ({self.height}, {self.width}, 3) uint8, got {rgb.shape} {rgb.dtype}')
        if not rgb.flags['C_CONTIGUOUS']:
            rgb = np.ascontiguousarray(rgb)
        try:
            self._proc.stdin.write(memoryview(rgb))
        except BrokenPipeError as exc:
            err = self._collect_stderr()
            raise RuntimeError(f'FFmpeg encoder exited prematurely: {err or exc}') from exc

    def _collect_stderr(self) -> str:
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=2.0)
        return b''.join(self._stderr_chunks).decode('utf-8', errors='replace').strip()

    def close(self, *, abort: bool = False):
        if self._proc is None:
            return
        try:
            if self._proc.stdin is not None and not self._proc.stdin.closed:
                self._proc.stdin.close()
        except Exception:
            pass
        if abort:
            try:
                self._proc.kill()
            except Exception:
                pass
        rc = self._proc.wait(timeout=30)
        err = self._collect_stderr()
        try:
            if self._proc.stderr is not None and not self._proc.stderr.closed:
                self._proc.stderr.close()
        except Exception:
            pass
        self._proc = None
        if not abort and rc != 0:
            raise RuntimeError(f'FFmpeg encoding failed (exit {rc}): {err or "unknown error"}')


# ---------------------------------------------------------------------------
# Bounded Multi-Stage Export Pipeline (§5)
# ---------------------------------------------------------------------------

def run_video_export_snapshot(
    path: str | Path,
    snapshot: VideoExportSnapshot,
    *,
    progress_cb=None,                   # callable(frames_done, total_frames, stats) -> bool (False = cancel)
    cancel_event: threading.Event | None = None,
    memory_budget_mb: int = 256,
) -> ExportStats:
    """Execute a frozen VideoExportSnapshot through a bounded 3-stage pipeline with atomic commit."""
    t_total0 = time.perf_counter()
    target_path = Path(path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    lay = snapshot.layout
    total = len(snapshot.frame_indices)
    stats = ExportStats(total_frames=total, final_shape=(lay.final_h, lay.final_w))

    resolved = resolve_and_probe_encoder(
        snapshot.encoding, lay.final_w, lay.final_h, snapshot.fps, path_suffix=target_path.suffix,
    )
    stats.encoder_used = resolved.encoder
    stats.pix_fmt_used = resolved.pix_fmt
    stats.fallback_reason = resolved.fallback_reason

    tmp_path = target_path.with_name(f'.{target_path.stem}.{uuid.uuid4().hex[:8]}.tmp{target_path.suffix}')
    stop = cancel_event or threading.Event()
    errors: list[BaseException] = []

    # Dynamic bounded prefetch depth (2–4 frames) governed by resolution & memory budget (§5)
    frame_rgb_bytes = max(1, lay.final_w * lay.final_h * 3)
    budget_bytes = max(64, int(memory_budget_mb)) * 1024 * 1024
    raw_q_depth = max(2, min(4, budget_bytes // max(1, frame_rgb_bytes * 2)))
    enc_q_depth = max(2, min(4, budget_bytes // max(1, frame_rgb_bytes * 2)))
    n_workers = 1 if total <= 4 else min(3, max(1, (os.cpu_count() or 4) // 4), max(1, budget_bytes // max(1, frame_rgb_bytes * 4)))
    max_in_flight = max(2, min(n_workers + 1, enc_q_depth + 1))

    raw_q: queue.Queue = queue.Queue(maxsize=raw_q_depth)
    enc_q: queue.Queue = queue.Queue(maxsize=enc_q_depth)
    free_q: queue.Queue = queue.Queue(maxsize=max_in_flight + enc_q_depth + 2)
    sentinel = object()

    # Preallocate bounded ring of output RGB buffers (never overwritten before encoder returns them!)
    for _ in range(max_in_flight + enc_q_depth + 2):
        free_q.put(np.empty((lay.final_h, lay.final_w, 3), dtype=np.uint8))

    compositor = _VideoFrameCompositor(snapshot)
    writer = _FFmpegPipeWriter(tmp_path, lay.final_w, lay.final_h, snapshot.fps, resolved)
    worker_local = threading.local()
    stats_lock = threading.Lock()

    def _put_with_cancel(q: queue.Queue, item) -> bool:
        while not stop.is_set():
            try:
                q.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def _drain(q: queue.Queue):
        while True:
            try:
                q.get_nowait()
            except queue.Empty:
                break

    def _reader_worker():
        try:
            with _SequentialFrameReader(snapshot.channels, lay.crop) as rdr:
                for out_idx, src_f in enumerate(snapshot.frame_indices):
                    if stop.is_set():
                        break
                    tr0 = time.perf_counter()
                    planes = rdr.read_frame_planes(src_f)
                    dt_r = time.perf_counter() - tr0
                    tw0 = time.perf_counter()
                    ok = _put_with_cancel(raw_q, (out_idx, src_f, planes))
                    dt_w = time.perf_counter() - tw0
                    with stats_lock:
                        stats.read_s += dt_r
                        stats.queue_wait_s += dt_w
                    if not ok:
                        break
        except BaseException as exc:
            errors.append(exc)
            stop.set()
        finally:
            try:
                raw_q.put(sentinel, timeout=1.0)
            except queue.Full:
                _drain(raw_q)
                raw_q.put(sentinel)

    def _encoder_worker():
        opened = False
        try:
            writer.open()
            opened = True
            while True:
                item = enc_q.get()
                if item is sentinel:
                    break
                out_idx, buf = item
                if not stop.is_set():
                    te0 = time.perf_counter()
                    writer.write_frame(buf)
                    dt_e = time.perf_counter() - te0
                    with stats_lock:
                        stats.encode_s += dt_e
                        stats.frames_written = out_idx + 1
                try:
                    free_q.put_nowait(buf)
                except queue.Full:
                    pass
        except BaseException as exc:
            errors.append(exc)
            stop.set()
        finally:
            tf0 = time.perf_counter()
            if opened:
                try:
                    writer.close(abort=stop.is_set() or bool(errors))
                except BaseException as exc:
                    if not errors:
                        errors.append(exc)
                    stop.set()
            with stats_lock:
                stats.finalize_s += time.perf_counter() - tf0
            _drain(enc_q)

    def _render_task(out_idx: int, src_f: int, planes: dict[int, np.ndarray], buf: np.ndarray):
        local_stats = ExportStats()
        scratch = getattr(worker_local, 'scratch', None)
        if scratch is None:
            scratch = {}
            worker_local.scratch = scratch
        compositor.render_frame(src_f, planes, out_rgb=buf, stats=local_stats, scratch=scratch)
        del planes
        with stats_lock:
            stats.lut_merge_s += local_stats.lut_merge_s
            stats.scale_s += local_stats.scale_s
            stats.overlay_s += local_stats.overlay_s
            stats.trace_s += local_stats.trace_s
        return out_idx, buf

    reader_t = threading.Thread(target=_reader_worker, name='lutify-video-reader', daemon=True)
    encoder_t = threading.Thread(target=_encoder_worker, name='lutify-video-encoder', daemon=True)
    reader_t.start()
    encoder_t.start()

    from collections import deque
    in_flight: deque = deque()
    try:
        with ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix='lutify-video-render') as pool:
            while True:
                item = raw_q.get()
                if item is sentinel:
                    break
                if stop.is_set():
                    continue
                out_idx, src_f, planes = item
                if progress_cb is not None:
                    stats.total_s = time.perf_counter() - t_total0
                    if not progress_cb(out_idx, total, stats):
                        stop.set()
                        continue
                # Flush oldest completed/head future when at max_in_flight to strictly bound RAM & order!
                while len(in_flight) >= max_in_flight:
                    fut = in_flight.popleft()
                    done_idx, done_buf = fut.result()
                    tw1 = time.perf_counter()
                    if not _put_with_cancel(enc_q, (done_idx, done_buf)):
                        try:
                            free_q.put_nowait(done_buf)
                        except queue.Full:
                            pass
                    with stats_lock:
                        stats.queue_wait_s += time.perf_counter() - tw1
                tw0 = time.perf_counter()
                buf = None
                while not stop.is_set():
                    try:
                        buf = free_q.get(timeout=0.05)
                        break
                    except queue.Empty:
                        continue
                with stats_lock:
                    stats.queue_wait_s += time.perf_counter() - tw0
                if buf is None or stop.is_set():
                    continue
                in_flight.append(pool.submit(_render_task, out_idx, src_f, planes, buf))

            # Drain remaining in-flight futures in exact sequential order
            while in_flight:
                fut = in_flight.popleft()
                done_idx, done_buf = fut.result()
                if stop.is_set():
                    try:
                        free_q.put_nowait(done_buf)
                    except queue.Full:
                        pass
                    continue
                tw1 = time.perf_counter()
                if not _put_with_cancel(enc_q, (done_idx, done_buf)):
                    try:
                        free_q.put_nowait(done_buf)
                    except queue.Full:
                        pass
                with stats_lock:
                    stats.queue_wait_s += time.perf_counter() - tw1
    except BaseException as exc:
        errors.append(exc)
        stop.set()
    finally:
        try:
            enc_q.put(sentinel, timeout=1.0)
        except queue.Full:
            _drain(enc_q)
            enc_q.put(sentinel)
        reader_t.join(timeout=15.0)
        encoder_t.join(timeout=30.0)
        stats.total_s = time.perf_counter() - t_total0

    if errors:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise errors[0]

    if stop.is_set():
        stats.cancelled = True
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        return stats

    # Verify non-empty output before atomically replacing destination (§5)
    if not tmp_path.is_file() or tmp_path.stat().st_size == 0:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise RuntimeError('Video export produced an empty output file.')

    tf1 = time.perf_counter()
    os.replace(tmp_path, target_path)
    stats.finalize_s += time.perf_counter() - tf1
    stats.output_bytes = int(target_path.stat().st_size)
    stats.total_s = time.perf_counter() - t_total0
    if progress_cb is not None:
        progress_cb(total, total, stats)
    return stats


def render_single_preview_frame(snapshot: VideoExportSnapshot, source_frame: int) -> np.ndarray:
    """Render one exact preview frame using the identical compositor & layout used by final export."""
    compositor = _VideoFrameCompositor(snapshot)
    with _SequentialFrameReader(snapshot.channels, snapshot.layout.crop) as rdr:
        planes = rdr.read_frame_planes(int(source_frame))
    return compositor.render_frame(int(source_frame), planes)


# ---------------------------------------------------------------------------
# Quality Metrics & Test Export (10-30 Frame Encode/Decode Comparison) (§7, §8)
# ---------------------------------------------------------------------------

def decode_video_frames_ffmpeg(path: str | Path, width: int, height: int) -> np.ndarray:
    """Decode all frames of an exported MP4/MKV/GIF back to exact (N, H, W, 3) uint8 RGB."""
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        exe, '-hide_banner', '-loglevel', 'error',
        '-i', str(path),
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1',
    ]
    kwargs = {'creationflags': getattr(subprocess, 'CREATE_NO_WINDOW', 0)} if os.name == 'nt' else {}
    raw = subprocess.check_output(cmd, **kwargs)
    frame_bytes = int(width) * int(height) * 3
    if frame_bytes <= 0 or len(raw) % frame_bytes != 0:
        raise ValueError(f'Decoded byte length {len(raw)} is not a multiple of {width}×{height}×3.')
    n = len(raw) // frame_bytes
    return np.frombuffer(raw, dtype=np.uint8).reshape(n, int(height), int(width), 3).copy()


def compute_frame_quality_metrics(ref_rgb: np.ndarray, enc_rgb: np.ndarray) -> dict[str, float]:
    """Compute PSNR (dB), per-channel PSNR, max abs error, and mean SSIM between two RGB frames."""
    a = np.asarray(ref_rgb, dtype=np.float64)
    b = np.asarray(enc_rgb, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f'Metric shape mismatch: {a.shape} vs {b.shape}')
    diff = a - b
    mse = float(np.mean(diff * diff))
    psnr = float('inf') if mse == 0.0 else float(10.0 * math.log10((255.0 ** 2) / mse))
    max_err = float(np.max(np.abs(diff))) if diff.size else 0.0

    ch_psnr = {}
    for ci, cname in enumerate(('R', 'G', 'B')):
        cmse = float(np.mean(diff[..., ci] ** 2))
        ch_psnr[f'psnr_{cname}'] = float('inf') if cmse == 0.0 else float(10.0 * math.log10((255.0 ** 2) / cmse))

    # Structural Similarity (SSIM) via skimage when available, else luminance global SSIM
    try:
        from skimage.metrics import structural_similarity
        ssim_val = float(structural_similarity(
            ref_rgb, enc_rgb, channel_axis=-1, data_range=255,
            win_size=min(7, ref_rgb.shape[0] | 1, ref_rgb.shape[1] | 1),
        ))
    except Exception:
        c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
        mu_x, mu_y = float(np.mean(a)), float(np.mean(b))
        vx, vy = float(np.var(a)), float(np.var(b))
        cov = float(np.mean((a - mu_x) * (b - mu_y)))
        ssim_val = float(((2 * mu_x * mu_y + c1) * (2 * cov + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (vx + vy + c2)))

    return {
        'psnr_db': psnr,
        'ssim': ssim_val,
        'max_abs_err': max_err,
        **ch_psnr,
    }


def estimate_output_size_mb(snapshot: VideoExportSnapshot) -> tuple[float, str]:
    """Estimate output file size in MB and explicitly state the estimation basis (§7)."""
    n = len(snapshot.frame_indices)
    pixels = snapshot.layout.final_w * snapshot.layout.final_h
    enc = snapshot.encoding
    if enc.container == 'gif':
        bpp = 0.45
        basis = 'Estimated ~0.45 bytes/px (256-color GIF; actual depends on scene motion)'
    elif enc.preset == 'lossless_rgb' or enc.encoder == 'ffv1':
        bpp = 1.10
        basis = 'Estimated ~1.10 bytes/px (FFV1 lossless RGB; actual depends on noise entropy)'
    elif enc.pix_fmt == 'yuv444p':
        bpp = 0.22
        basis = 'Estimated ~0.22 bytes/px (H.264 4:4:4 high fidelity)'
    elif enc.preset == 'fast_preview':
        bpp = 0.04
        basis = 'Estimated ~0.04 bytes/px (Fast Preview CQ 23 / CRF 22)'
    elif enc.preset == 'publication':
        bpp = 0.14
        basis = 'Estimated ~0.14 bytes/px (Publication CRF 15)'
    else:
        bpp = 0.09
        basis = 'Estimated ~0.09 bytes/px (High Quality CQ 18 / CRF 17)'
    mb = (n * pixels * bpp) / (1024.0 * 1024.0)
    return max(0.05, mb), basis
