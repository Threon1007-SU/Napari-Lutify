"""Time-series fluorescence analysis, normalization, peak detection, event markers, and kymographs."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from qtpy.QtCore import QPointF, QRectF, QSignalBlocker, Qt, Signal
from qtpy.QtGui import QColor, QImage, QPainter, QPainterPath, QPalette, QPen, QPolygonF
from qtpy.QtWidgets import (
    QCheckBox, QColorDialog, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QFileDialog, QFormLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMenu,
    QMessageBox, QPushButton, QScrollArea, QSpinBox, QTableWidget, QTableWidgetItem,
    QTabWidget, QToolButton, QVBoxLayout, QWidget,
)
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.signal import correlate, find_peaks, hilbert, savgol_filter

from ._display_tools import _axis_index, _layer_pixel_size_um, extract_2d_plane
from ._fluorescence import _contains_missing_plane
from ._lut_controls import channel_presentation, channel_presentations
from ._reader import get_frame_timestamps, lutify_metadata


NORMALIZATION_MODES = (
    'Raw',
    'Background Corrected',
    'F/F0',
    'ΔF/F0',
    'ΔF',
    'Z-score',
    'Channel Ratio',
)


@dataclass
class ExperimentalEvent:
    event_id: str
    name: str
    start_time: float
    end_time: float | None = None
    color: str = '#f59e0b'
    notes: str = ''

    def to_dict(self) -> dict:
        return {
            'event_id': self.event_id,
            'name': self.name,
            'start_time': float(self.start_time),
            'end_time': float(self.end_time) if self.end_time is not None else None,
            'color': self.color,
            'notes': self.notes,
        }

    @classmethod
    def from_dict(cls, data: dict) -> 'ExperimentalEvent':
        return cls(
            event_id=str(data.get('event_id', '')),
            name=str(data['name']),
            start_time=float(data['start_time']),
            end_time=float(data['end_time']) if data.get('end_time') is not None else None,
            color=str(data.get('color', '#f59e0b')),
            notes=str(data.get('notes', '')),
        )


@dataclass
class PeakResult:
    index: int
    time: float
    value: float
    baseline: float
    amplitude: float
    rise_time: float
    decay_time: float
    fwhm: float
    auc: float
    manual: bool = False


@dataclass
class TraceSummary:
    roi_id: str
    roi_name: str
    channel: str
    peak_count: int
    mean_amplitude: float
    frequency: float
    mean_period: float
    mean_rise_time: float
    mean_decay_time: float
    mean_fwhm: float
    auc: float
    mean_ipi: float
    sd_ipi: float
    phase_diff_deg: float
    time_lag: float
    peaks: list[PeakResult] = field(default_factory=list)
    params: dict = field(default_factory=dict)
    event_rate: float = float('nan')
    first_response_time: float = float('nan')
    status_notes: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Pure Signal Processing & Extraction Engine
# ---------------------------------------------------------------------------

def _slice_index_for_frame(spec: dict, frame: int) -> tuple:
    """Build a multidimensional index tuple yielding a single 2D spatial plane."""
    ndim = len(spec['shape'])
    spatial_ndim = 3 if spec['rgb'] else 2
    n_non_spatial = max(0, ndim - spatial_ndim)
    idx = []
    for ax in range(n_non_spatial):
        if ax == spec['t_ax']:
            idx.append(int(np.clip(frame, 0, spec['shape'][ax] - 1)))
        elif ax == spec['z_ax'] and spec['z_index'] is not None:
            idx.append(int(np.clip(spec['z_index'], 0, spec['shape'][ax] - 1)))
        else:
            idx.append(int(np.clip(spec['fixed_steps'].get(ax, 0), 0, spec['shape'][ax] - 1)))
    return tuple(idx)


def build_trace_extraction_plan(
    layers: list,
    rois: list,
    *,
    z_index: int | None = None,
    frame_range: tuple[int, int] | None = None,
    dims=None,
) -> dict:
    """Snapshot immutable layer/ROI parameters on the UI thread for background extraction."""
    if not layers or not rois:
        return {
            'empty': True,
            'frames': np.array([], dtype=int),
            'times': np.array([], dtype=float),
            'time_unit': 'Frame',
            'channels': [],
            'roi_meta': {},
            'roi_coords': {},
            'channel_specs': [],
        }
    ref = layers[0]
    t_ax = _axis_index(ref, ('t', 'time'))
    data0 = ref.data[0] if ref.multiscale else ref.data
    n_t = int(data0.shape[t_ax]) if t_ax is not None else 1
    start_f = max(0, frame_range[0]) if frame_range else 0
    end_f = min(n_t - 1, frame_range[1]) if frame_range else (n_t - 1)
    frames = np.arange(start_f, end_f + 1, dtype=int)
    full_times, time_unit = get_frame_timestamps(ref, n_t)
    times = full_times[frames] if len(full_times) >= n_t else frames.astype(float)

    plane0 = extract_2d_plane(ref, t_index=start_f, z_index=z_index, dims=dims)
    shape_2d = plane0.shape[:2]
    roi_coords = {}
    roi_meta = {}
    for roi in rois:
        mask = roi.to_mask(shape_2d)
        roi_coords[roi.roi_id] = np.nonzero(mask)
        roi_meta[roi.roi_id] = {'name': roi.name, 'color': roi.color, 'group': roi.group}

    pres = channel_presentations(layers)
    channel_specs = []
    channels = []
    channel_ids = []
    for ch_idx, layer in enumerate(layers):
        uniq_name, _ = pres[layer]
        ch_id = f'ch{ch_idx}:{uniq_name}'
        channels.append(uniq_name)
        channel_ids.append(ch_id)
        raw_arr = layer.data[0] if layer.multiscale else layer.data
        spatial_ndim = 3 if layer.rgb else 2
        n_non_spatial = max(0, raw_arr.ndim - spatial_ndim)
        fixed_steps = {}
        if dims is not None:
            offset = dims.ndim - layer.ndim
            for ax in range(n_non_spatial):
                d_ax = ax + offset
                if 0 <= d_ax < len(dims.current_step):
                    fixed_steps[ax] = int(dims.current_step[d_ax])
        for ax in range(n_non_spatial):
            fixed_steps.setdefault(ax, 0)
        src_path = getattr(getattr(layer, 'source', None), 'path', None)
        scene_id = lutify_metadata(getattr(layer, 'metadata', {}), 'scene', 0)
        source_group = (str(src_path) if src_path else f'mem:{id(raw_arr)}', scene_id)
        missing_planes = lutify_metadata(getattr(layer, 'metadata', {}), 'missing_tiff_planes', ()) or ()
        channel_specs.append({
            'channel': uniq_name,
            'channel_id': ch_id,
            'display_name': channel_presentation(layer)[0],
            'data': raw_arr,
            'shape': tuple(int(s) for s in raw_arr.shape),
            'rgb': bool(layer.rgb),
            't_ax': _axis_index(layer, ('t', 'time')),
            'z_ax': _axis_index(layer, ('z', 'depth')),
            'z_index': z_index,
            'fixed_steps': fixed_steps,
            'source_group': source_group,
            'missing_planes': tuple(missing_planes),
        })

    return {
        'empty': False,
        'frames': frames,
        'times': times,
        'time_unit': time_unit,
        'channels': channels,
        'channel_ids': channel_ids,
        'roi_meta': roi_meta,
        'roi_coords': roi_coords,
        'channel_specs': channel_specs,
    }


def iter_multi_roi_traces_from_plan(plan: dict, *, chunk_size: int = 1):
    """Generator extracting multi-ROI traces frame-by-frame with joint Dask scheduling.

    Yields ``(done_frames, total_frames)`` for UI progress & cooperative cancellation,
    and returns the complete trace dictionary.
    """
    if plan.get('empty'):
        return {
            'frames': plan['frames'],
            'times': plan['times'],
            'time_unit': plan['time_unit'],
            'channels': [],
            'roi_meta': {},
            'raw': {},
        }
    frames = plan['frames']
    channels = plan['channels']
    roi_meta = plan['roi_meta']
    roi_coords = plan['roi_coords']
    specs = plan['channel_specs']
    total = len(frames)
    raw = {(rid, ch): np.full(total, np.nan, dtype=np.float64) for rid in roi_meta for ch in channels}
    missing_frames: dict[tuple[str, int], str] = {}

    # Group channels sharing the same underlying source so Dask schedules their frame reads jointly.
    source_groups: list[list[dict]] = []
    group_map: dict[tuple, list[dict]] = {}
    for spec in specs:
        grp = group_map.get(spec['source_group'])
        if grp is None:
            grp = []
            group_map[spec['source_group']] = grp
            source_groups.append(grp)
        grp.append(spec)

    step = max(1, int(chunk_size))
    dask_mod = None
    for start in range(0, total, step):
        end = min(total, start + step)
        batch_indices = range(start, end)
        for grp in source_groups:
            dask_items = []
            eager_items = []
            for i in batch_indices:
                frame = int(frames[i])
                for spec in grp:
                    idx = _slice_index_for_frame(spec, frame)
                    # Honor TIFF missing-page metadata: NEVER read zero-padded missing pages as signal 0 (Item 06)!
                    mp = spec.get('missing_planes')
                    if mp and _contains_missing_plane(mp, idx, spec['shape']):
                        missing_frames[(spec['channel'], frame)] = 'missing_page'
                        continue
                    sliced = spec['data'][idx] if idx else spec['data']
                    if hasattr(sliced, 'compute') and hasattr(sliced, '__dask_graph__'):
                        dask_items.append((i, spec, sliced))
                    else:
                        eager_items.append((i, spec, np.asarray(sliced)))
            if dask_items:
                if dask_mod is None:
                    import dask as dask_mod
                computed = dask_mod.compute(*(item[2] for item in dask_items))
                for (i, spec, _), arr in zip(dask_items, computed):
                    eager_items.append((i, spec, np.asarray(arr)))
            for i, spec, plane in eager_items:
                if spec['rgb'] and plane.ndim == 3:
                    plane = plane[..., :3].mean(axis=-1)
                ch = spec['channel']
                for rid, (rr, cc) in roi_coords.items():
                    if len(rr):
                        vals = plane[rr, cc].astype(np.float64)
                        fin = vals[np.isfinite(vals)]
                        if fin.size:
                            raw[(rid, ch)][i] = float(fin.mean())
        yield (end, total)

    return {
        'frames': frames,
        'times': plan['times'],
        'time_unit': plan['time_unit'],
        'channels': channels,
        'channel_ids': plan.get('channel_ids', channels),
        'roi_meta': roi_meta,
        'raw': raw,
        'missing_frames': missing_frames,
    }


def extract_multi_roi_traces(
    layers: list,
    rois: list,
    *,
    z_index: int | None = None,
    frame_range: tuple[int, int] | None = None,
    dims=None,
) -> dict:
    """Extract per-frame raw mean fluorescence for all ROIs across all channels.

    Returns dict with keys:
      'frames': np.ndarray[int]
      'times': np.ndarray[float]
      'time_unit': str ('s' or 'Frame')
      'channels': list[str]
      'roi_meta': dict[roi_id -> {'name', 'color', 'group'}]
      'raw': dict[(roi_id, channel) -> np.ndarray[float64]]
    """
    plan = build_trace_extraction_plan(
        layers, rois, z_index=z_index, frame_range=frame_range, dims=dims,
    )
    gen = iter_multi_roi_traces_from_plan(plan)
    try:
        while True:
            next(gen)
    except StopIteration as stop:
        return stop.value


def compute_baseline_f0(
    values: np.ndarray,
    baseline_slice: tuple[int, int] | None = None,
    method: str = 'mean',
    percentile: float = 10.0,
) -> float:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return float('nan')
    if baseline_slice is not None:
        a = max(0, min(int(baseline_slice[0]), len(arr) - 1))
        b = max(a + 1, min(int(baseline_slice[1]) + 1, len(arr)))
        sub = arr[a:b]
    else:
        sub = arr
    fin = sub[np.isfinite(sub)]
    if fin.size == 0:
        fin = arr[np.isfinite(arr)]
    if fin.size == 0:
        return float('nan')
    m = method.lower()
    if m == 'median':
        return float(np.median(fin))
    if m == 'percentile':
        return float(np.percentile(fin, np.clip(percentile, 0.0, 100.0)))
    return float(np.mean(fin))


def normalize_trace(
    raw: np.ndarray,
    *,
    mode: str = 'F/F0',
    background: np.ndarray | None = None,
    baseline_slice: tuple[int, int] | None = None,
    baseline_method: str = 'mean',
    baseline_percentile: float = 10.0,
    ratio_denominator: np.ndarray | None = None,
) -> np.ndarray:
    """Normalize a 1D fluorescence trace according to the chosen scientific convention."""
    arr = np.asarray(raw, dtype=np.float64)
    if arr.size == 0 or mode == 'Raw':
        return arr.copy()
    corr = arr - np.asarray(background, dtype=np.float64) if background is not None else arr.copy()
    if mode == 'Background Corrected':
        return corr
    if mode == 'Channel Ratio':
        if ratio_denominator is None:
            return corr
        denom = np.asarray(ratio_denominator, dtype=np.float64)
        if background is not None and denom.shape == background.shape:
            # Caller may already pass background-corrected denominator; avoid double subtraction
            pass
        with np.errstate(divide='ignore', invalid='ignore'):
            out = np.where(np.abs(denom) > 1e-12, corr / denom, np.nan)
        return out
    if mode == 'Z-score':
        fin = corr[np.isfinite(corr)]
        if fin.size < 2 or np.std(fin) == 0:
            return np.zeros_like(corr)
        return (corr - np.mean(fin)) / np.std(fin)

    f0 = compute_baseline_f0(corr, baseline_slice=baseline_slice, method=baseline_method, percentile=baseline_percentile)
    if not np.isfinite(f0):
        return corr
    if mode == 'ΔF':
        return corr - f0
    if abs(f0) < 1e-12:
        return np.full_like(corr, np.nan)
    if mode == 'F/F0':
        return corr / f0
    if mode == 'ΔF/F0':
        return (corr - f0) / f0
    return corr


def smooth_trace(values: np.ndarray, *, method: str = 'savgol', window: int = 5, sigma: float = 1.2) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).copy()
    if arr.size < 4 or method in ('none', 'None', ''):
        return arr
    finite = np.isfinite(arr)
    if not finite.all():
        if finite.sum() < 4:
            return arr
        idx = np.arange(arr.size)
        arr = np.interp(idx, idx[finite], arr[finite])
    m = method.lower()
    if m == 'gaussian':
        return gaussian_filter1d(arr, sigma=max(0.2, float(sigma)))
    if m == 'moving_average':
        w = max(3, int(window))
        kernel = np.ones(w, dtype=np.float64) / w
        return np.convolve(np.pad(arr, w // 2, mode='edge'), kernel, mode='valid')[:arr.size]
    # Default: Savitzky-Golay
    w = max(3, int(window))
    if w % 2 == 0:
        w += 1
    w = min(w, arr.size if arr.size % 2 == 1 else arr.size - 1)
    if w < 3:
        return arr
    poly = min(2, w - 1)
    return savgol_filter(arr, window_length=w, polyorder=poly)


def _interp_crossing_left(times: np.ndarray, y: np.ndarray, peak_idx: int, level: float, left_bound: int) -> float:
    for i in range(peak_idx, left_bound, -1):
        if y[i - 1] <= level <= y[i] or y[i] <= level <= y[i - 1]:
            dy = y[i] - y[i - 1]
            frac = (level - y[i - 1]) / dy if abs(dy) > 1e-12 else 0.5
            return float(times[i - 1] + np.clip(frac, 0.0, 1.0) * (times[i] - times[i - 1]))
    return float(times[left_bound])


def _interp_crossing_right(times: np.ndarray, y: np.ndarray, peak_idx: int, level: float, right_bound: int) -> float:
    for i in range(peak_idx, right_bound):
        if y[i + 1] <= level <= y[i] or y[i] <= level <= y[i + 1]:
            dy = y[i + 1] - y[i]
            frac = (level - y[i]) / dy if abs(dy) > 1e-12 else 0.5
            return float(times[i] + np.clip(frac, 0.0, 1.0) * (times[i + 1] - times[i]))
    return float(times[right_bound])


def compute_cross_roi_lag_and_phase(
    times: np.ndarray,
    signal_a: np.ndarray,
    signal_ref: np.ndarray,
) -> tuple[float, float]:
    """Compute `(time_lag, phase_diff_deg)` of `signal_a` relative to `signal_ref` (Item 09).

    Positive `time_lag` means `signal_a` lags behind `signal_ref`.
    Returns `(nan, nan)` for constant signals or non-monotonic times, and uses physical event
    peak-time lag (with `phase_deg = nan`) across large acquisition gaps instead of multiplying
    frame index lag by median dt.
    """
    a = np.asarray(signal_a, dtype=np.float64)
    b = np.asarray(signal_ref, dtype=np.float64)
    n = min(len(a), len(b), len(times))
    if n < 4:
        return float('nan'), float('nan')
    a, b, t = a[:n], b[:n], np.asarray(times[:n], dtype=np.float64)
    valid = np.isfinite(a) & np.isfinite(b) & np.isfinite(t)
    if valid.sum() < 4:
        return float('nan'), float('nan')
    t_v = t[valid]
    a_v = a[valid]
    b_v = b[valid]
    a0, b0 = a_v - a_v.mean(), b_v - b_v.mean()
    # Constant signal cannot have a meaningful lag or phase (Item 09: never return fake 0 s / 0 deg!)
    if np.std(a0) < 1e-12 or np.std(b0) < 1e-12:
        return float('nan'), float('nan')

    dts = np.diff(t_v)
    if np.any(dts <= 0):
        return float('nan'), float('nan')
    med_dt = float(np.median(dts))
    max_dt = float(np.max(dts))
    min_dt = float(np.min(dts))
    is_gapped = med_dt > 0 and max_dt > 2.5 * med_dt
    is_uneven = med_dt > 0 and ((max_dt - min_dt) / med_dt) > 0.05

    if is_gapped:
        # Large acquisition gap: never multiply index offset by median_dt!
        # Compute physical event peak-time difference; continuous phase is unestimable across a gap.
        peak_lag = float(t_v[int(np.argmax(a0))] - t_v[int(np.argmax(b0))])
        return peak_lag, float('nan')

    if is_uneven:
        # Moderately uneven without large gaps: resample onto a uniform physical time grid first
        n_grid = max(n, min(2048, int(round((t_v[-1] - t_v[0]) / max(med_dt, 1e-9))) + 1))
        t_u = np.linspace(t_v[0], t_v[-1], n_grid)
        au = np.interp(t_u, t_v, a_v)
        bu = np.interp(t_u, t_v, b_v)
        au0, bu0 = au - au.mean(), bu - bu.mean()
        corr = correlate(au0, bu0, mode='full')
        lags = np.arange(-(n_grid - 1), n_grid)
        dt_u = float(t_u[1] - t_u[0]) if n_grid > 1 else med_dt
        time_lag = int(lags[int(np.argmax(corr))]) * dt_u
        pa = np.angle(hilbert(au0))
        pb = np.angle(hilbert(bu0))
        diff = np.angle(np.mean(np.exp(1j * (pa - pb))))
        return float(time_lag), float(math.degrees(diff))

    idx = np.arange(n)
    a_i = np.interp(idx, idx[valid], a[valid])
    b_i = np.interp(idx, idx[valid], b[valid])
    a0_i, b0_i = a_i - a_i.mean(), b_i - b_i.mean()
    corr = correlate(a0_i, b0_i, mode='full')
    lags = np.arange(-(n - 1), n)
    best_lag_frames = int(lags[int(np.argmax(corr))])
    time_lag = best_lag_frames * med_dt

    # Hilbert instantaneous phase difference (wrapped to [-180, 180])
    pa = np.angle(hilbert(a0_i))
    pb = np.angle(hilbert(b0_i))
    diff = np.angle(np.mean(np.exp(1j * (pa - pb))))
    phase_deg = float(math.degrees(diff))
    return float(time_lag), phase_deg


def analyze_peaks(
    times: np.ndarray,
    values: np.ndarray,
    *,
    roi_id: str = '',
    roi_name: str = '',
    channel: str = '',
    prominence: float | None = None,
    height: float | None = None,
    min_distance: int = 3,
    smooth_method: str = 'savgol',
    smooth_window: int = 5,
    manual_peaks: set[int] | None = None,
    excluded_peaks: set[int] | None = None,
    reference_values: np.ndarray | None = None,
) -> tuple[np.ndarray, TraceSummary]:
    """Detect and characterize fluorescence oscillation peaks with full kinetics."""
    t = np.asarray(times, dtype=np.float64)
    raw = np.asarray(values, dtype=np.float64)
    smoothed = smooth_trace(raw, method=smooth_method, window=smooth_window)
    n = len(smoothed)
    fin = smoothed[np.isfinite(smoothed)]
    if n < 3 or fin.size < 3:
        empty = TraceSummary(roi_id, roi_name, channel, 0, float('nan'), 0.0, float('nan'),
                             float('nan'), float('nan'), float('nan'), 0.0, float('nan'), float('nan'),
                             float('nan'), float('nan'), [], {})
        return smoothed, empty

    # Adaptive prominence default if not supplied
    if prominence is None:
        med = float(np.median(fin))
        mad = float(np.median(np.abs(fin - med)))
        dyn = float(np.percentile(fin, 98) - np.percentile(fin, 5))
        prom = max(3.0 * 1.4826 * mad, 0.12 * dyn, 1e-6)
    else:
        prom = float(prominence)

    kwargs = {'prominence': prom, 'distance': max(1, int(min_distance))}
    if height is not None:
        kwargs['height'] = float(height)
    auto_idx, _props = find_peaks(smoothed, **kwargs)
    excluded = set(excluded_peaks or ())
    manual = set(manual_peaks or ())
    combined = sorted((set(int(i) for i in auto_idx) - excluded) | {int(i) for i in manual if 0 <= i < n})

    # Compute per-peak kinetics
    peaks: list[PeakResult] = []
    global_base = float(np.percentile(fin, 10))
    for k, pidx in enumerate(combined):
        left_search = combined[k - 1] if k > 0 else 0
        right_search = combined[k + 1] if k + 1 < len(combined) else (n - 1)
        left_trough = left_search + int(np.argmin(smoothed[left_search:pidx + 1])) if pidx > left_search else pidx
        right_trough = pidx + int(np.argmin(smoothed[pidx:right_search + 1])) if right_search > pidx else pidx
        base = min(float(smoothed[left_trough]), float(smoothed[right_trough]))
        peak_val = float(smoothed[pidx])
        amp = max(0.0, peak_val - base)

        t10_l = _interp_crossing_left(t, smoothed, pidx, base + 0.1 * amp, left_trough)
        t90_l = _interp_crossing_left(t, smoothed, pidx, base + 0.9 * amp, left_trough)
        t90_r = _interp_crossing_right(t, smoothed, pidx, base + 0.9 * amp, right_trough)
        t10_r = _interp_crossing_right(t, smoothed, pidx, base + 0.1 * amp, right_trough)
        t50_l = _interp_crossing_left(t, smoothed, pidx, base + 0.5 * amp, left_trough)
        t50_r = _interp_crossing_right(t, smoothed, pidx, base + 0.5 * amp, right_trough)

        rise = max(0.0, t90_l - t10_l)
        decay = max(0.0, t10_r - t90_r)
        fwhm = max(0.0, t50_r - t50_l)
        seg_y = np.maximum(0.0, smoothed[left_trough:right_trough + 1] - base)
        seg_t = t[left_trough:right_trough + 1]
        auc = float(np.trapezoid(seg_y, seg_t)) if hasattr(np, 'trapezoid') else float(np.trapz(seg_y, seg_t))

        peaks.append(PeakResult(
            index=pidx, time=float(t[pidx]), value=peak_val, baseline=base,
            amplitude=amp, rise_time=rise, decay_time=decay, fwhm=fwhm,
            auc=auc, manual=(pidx in manual),
        ))

    duration = float(t[-1] - t[0]) if n > 1 else 0.0
    ipis = np.diff([p.time for p in peaks]) if len(peaks) >= 2 else np.array([], dtype=float)
    mean_ipi = float(ipis.mean()) if ipis.size else float('nan')
    sd_ipi = float(ipis.std()) if ipis.size else float('nan')
    event_rate = (len(peaks) / duration) if duration > 0 else float('nan')
    # Separate inter-peak oscillation frequency (>=2 peaks) from overall event rate (Item 09)
    freq = (1.0 / mean_ipi) if (ipis.size and mean_ipi > 0) else float('nan')
    first_resp = float(peaks[0].time) if peaks else float('nan')
    status_notes: dict[str, str] = {}
    if len(peaks) == 0:
        status_notes['period'] = 'no_peaks'
        status_notes['frequency'] = 'no_peaks'
    elif len(peaks) == 1:
        status_notes['period'] = 'single_peak_only'
        status_notes['frequency'] = 'single_peak_only'

    fin_mask = np.isfinite(smoothed) & np.isfinite(t)
    if fin_mask.sum() >= 2:
        total_y = np.maximum(0.0, smoothed[fin_mask] - global_base)
        total_auc = float(np.trapezoid(total_y, t[fin_mask])) if hasattr(np, 'trapezoid') else float(np.trapz(total_y, t[fin_mask]))
    else:
        total_auc = 0.0

    if reference_values is not None:
        time_lag, phase_deg = compute_cross_roi_lag_and_phase(t, smoothed, reference_values)
        if not np.isfinite(time_lag):
            status_notes['time_lag'] = 'unestimable_constant_or_invalid'
        if not np.isfinite(phase_deg):
            status_notes['phase'] = 'unestimable_gap_or_constant'
    else:
        time_lag, phase_deg = float('nan'), float('nan')

    summary = TraceSummary(
        roi_id=roi_id,
        roi_name=roi_name,
        channel=channel,
        peak_count=len(peaks),
        mean_amplitude=float(np.mean([p.amplitude for p in peaks])) if peaks else float('nan'),
        frequency=freq,
        mean_period=mean_ipi,
        mean_rise_time=float(np.mean([p.rise_time for p in peaks])) if peaks else float('nan'),
        mean_decay_time=float(np.mean([p.decay_time for p in peaks])) if peaks else float('nan'),
        mean_fwhm=float(np.mean([p.fwhm for p in peaks])) if peaks else float('nan'),
        auc=total_auc,
        mean_ipi=mean_ipi,
        sd_ipi=sd_ipi,
        phase_diff_deg=phase_deg,
        time_lag=time_lag,
        peaks=peaks,
        params={
            'prominence': prom, 'height': height, 'min_distance': min_distance,
            'smooth_method': smooth_method, 'smooth_window': smooth_window,
        },
        event_rate=event_rate,
        first_response_time=first_resp,
        status_notes=status_notes,
    )
    return smoothed, summary


def export_timeseries_workbook(
    path: str | Path,
    *,
    frames: np.ndarray,
    times: np.ndarray,
    time_unit: str,
    traces_raw: dict[tuple[str, str], np.ndarray],
    traces_norm: dict[tuple[str, str], np.ndarray],
    roi_names: dict[str, str],
    summaries: list[TraceSummary],
    events: list[ExperimentalEvent],
    mode: str,
):
    """Export time traces, peak analysis summary, per-peak metrics, and events to XLSX or CSV."""
    path = Path(path)
    keys = list(traces_norm.keys())
    col_names = [f'{roi_names.get(rid, rid)} [{ch}]' for rid, ch in keys]

    if path.suffix.lower() == '.xlsx':
        import openpyxl
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = 'Normalized Traces'
        ws.append(['Frame', f'Time ({time_unit})', *col_names])
        for i in range(len(frames)):
            ws.append([int(frames[i]), float(times[i]),
                       *[float(traces_norm[k][i]) if np.isfinite(traces_norm[k][i]) else '' for k in keys]])

        ws_raw = wb.create_sheet('Raw Traces')
        ws_raw.append(['Frame', f'Time ({time_unit})', *col_names])
        for i in range(len(frames)):
            ws_raw.append([int(frames[i]), float(times[i]),
                           *[float(traces_raw[k][i]) if np.isfinite(traces_raw[k][i]) else '' for k in keys]])

        ws_sum = wb.create_sheet('Peak Summary')
        ws_sum.append(['ROI', 'Channel', 'Normalization', 'Peak Count', 'Mean Amplitude',
                       f'Frequency (1/{time_unit})', f'Period ({time_unit})',
                       f'Rise Time ({time_unit})', f'Decay Time ({time_unit})',
                       f'FWHM ({time_unit})', 'AUC', f'Mean IPI ({time_unit})',
                       f'SD IPI ({time_unit})', 'Phase Diff (deg)', f'Time Lag ({time_unit})'])
        for s in summaries:
            def _f(v):
                return '' if (isinstance(v, float) and not math.isfinite(v)) else v
            ws_sum.append([s.roi_name, s.channel, mode, s.peak_count, _f(s.mean_amplitude),
                           _f(s.frequency), _f(s.mean_period), _f(s.mean_rise_time),
                           _f(s.mean_decay_time), _f(s.mean_fwhm), _f(s.auc),
                           _f(s.mean_ipi), _f(s.sd_ipi), _f(s.phase_diff_deg), _f(s.time_lag)])

        ws_pk = wb.create_sheet('Individual Peaks')
        ws_pk.append(['ROI', 'Channel', 'Peak #', 'Frame Index', f'Time ({time_unit})', 'Value',
                      'Amplitude', f'Rise Time ({time_unit})', f'Decay Time ({time_unit})',
                      f'FWHM ({time_unit})', 'AUC', 'Manual'])
        for s in summaries:
            for idx, p in enumerate(s.peaks, start=1):
                ws_pk.append([s.roi_name, s.channel, idx, p.index, p.time, p.value,
                              p.amplitude, p.rise_time, p.decay_time, p.fwhm, p.auc, p.manual])

        ws_ev = wb.create_sheet('Events')
        ws_ev.append(['Name', f'Start ({time_unit})', f'End ({time_unit})', 'Color', 'Notes'])
        for ev in events:
            ws_ev.append([ev.name, ev.start_time, ev.end_time if ev.end_time is not None else '', ev.color, ev.notes])
        wb.save(path)
    else:
        with open(path, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow(['Frame', f'Time ({time_unit})', *col_names])
            for i in range(len(frames)):
                writer.writerow([int(frames[i]), float(times[i]),
                                 *[traces_norm[k][i] if np.isfinite(traces_norm[k][i]) else '' for k in keys]])


# ---------------------------------------------------------------------------
# Interactive Time Trace Canvas & Expandable Bottom Analysis Panel
# ---------------------------------------------------------------------------

class _EventDialog(QDialog):
    def __init__(self, start_time: float, unit: str, event: ExperimentalEvent | None = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Experimental Event Marker')
        form = QFormLayout(self)
        self.name_edit = QLineEdit(event.name if event else 'Buffer Exchange')
        self.start_spin = QDoubleSpinBox()
        self.start_spin.setRange(-1e6, 1e9)
        self.start_spin.setDecimals(3)
        self.start_spin.setSuffix(f' {unit}')
        self.start_spin.setValue(event.start_time if event else start_time)
        self.use_end = QCheckBox('Specify end time (duration span)')
        self.use_end.setChecked(event is not None and event.end_time is not None)
        self.end_spin = QDoubleSpinBox()
        self.end_spin.setRange(-1e6, 1e9)
        self.end_spin.setDecimals(3)
        self.end_spin.setSuffix(f' {unit}')
        self.end_spin.setValue(event.end_time if (event and event.end_time is not None) else start_time + 10.0)
        self.end_spin.setEnabled(self.use_end.isChecked())
        self.use_end.toggled.connect(self.end_spin.setEnabled)

        self._color = event.color if event else '#f59e0b'
        self.color_btn = QPushButton(self._color)
        self.color_btn.setStyleSheet(f'background: {self._color}; color: #111; font-weight: 600;')
        self.color_btn.clicked.connect(self._pick_color)
        self.notes_edit = QLineEdit(event.notes if event else '')

        form.addRow('Event Name', self.name_edit)
        form.addRow('Start Time', self.start_spin)
        form.addRow(self.use_end, self.end_spin)
        form.addRow('Color', self.color_btn)
        form.addRow('Notes', self.notes_edit)
        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        form.addRow(btns)

    def _pick_color(self):
        c = QColorDialog.getColor(QColor(self._color), self)
        if c.isValid():
            self._color = c.name()
            self.color_btn.setText(self._color)
            self.color_btn.setStyleSheet(f'background: {self._color}; color: #111; font-weight: 600;')

    def build_event(self, event_id: str) -> ExperimentalEvent:
        return ExperimentalEvent(
            event_id=event_id,
            name=self.name_edit.text().strip() or 'Event',
            start_time=self.start_spin.value(),
            end_time=self.end_spin.value() if self.use_end.isChecked() else None,
            color=self._color,
            notes=self.notes_edit.text().strip(),
        )


class TimeTraceCanvas(QWidget):
    """Interactive HiDPI fluorescence time-trace canvas with cursor sync, range brush, peaks & events."""

    frame_clicked = Signal(int)
    range_selected = Signal(int, int)             # (start_idx, end_idx)
    event_add_requested = Signal(float)           # time_value
    event_delete_requested = Signal(str)          # event_id
    peak_toggled = Signal(str, int)               # (trace_key_str, frame_idx)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(140)
        self.setMouseTracking(True)
        self._times = np.array([], dtype=float)
        self._frames = np.array([], dtype=int)
        self._time_unit = 'Frame'
        self._ylabel = 'F/F₀'
        self._series: list[dict] = []   # [{'key', 'label', 'color', 'raw', 'smoothed', 'peaks'}]
        self._events: list[ExperimentalEvent] = []
        self._current_frame = 0
        self._stacked = False
        self._show_raw = True
        self._show_smoothed = True
        self._show_peaks = True
        self._edit_peaks_mode = False
        self._baseline_range: tuple[int, int] | None = None
        self._analysis_range: tuple[int, int] | None = None
        self._drag_start_x: float | None = None
        self._drag_cur_x: float | None = None

    def set_data(self, *, frames, times, time_unit, ylabel, series, events,
                 baseline_range=None, analysis_range=None):
        self._frames = np.asarray(frames, dtype=int)
        self._times = np.asarray(times, dtype=float)
        self._time_unit = time_unit
        self._ylabel = ylabel
        self._series = list(series)
        self._events = list(events)
        self._baseline_range = baseline_range
        self._analysis_range = analysis_range
        self.update()

    def set_current_frame(self, frame: int):
        if frame != self._current_frame:
            self._current_frame = int(frame)
            self.update()

    def set_options(self, *, stacked=None, show_raw=None, show_smoothed=None,
                    show_peaks=None, edit_peaks=None):
        if stacked is not None:
            self._stacked = bool(stacked)
        if show_raw is not None:
            self._show_raw = bool(show_raw)
        if show_smoothed is not None:
            self._show_smoothed = bool(show_smoothed)
        if show_peaks is not None:
            self._show_peaks = bool(show_peaks)
        if edit_peaks is not None:
            self._edit_peaks_mode = bool(edit_peaks)
        self.update()

    def _plot_rect(self) -> QRectF:
        return QRectF(56, 22, max(40, self.width() - 72), max(40, self.height() - 48))

    def _time_to_x(self, t: float, rect: QRectF) -> float:
        if len(self._times) < 2:
            return rect.left()
        t0, t1 = float(self._times[0]), float(self._times[-1])
        span = max(t1 - t0, 1e-12)
        return rect.left() + (t - t0) / span * rect.width()

    def _x_to_index(self, x: float, rect: QRectF) -> int:
        if len(self._times) == 0:
            return 0
        if len(self._times) == 1:
            return 0
        frac = float(np.clip((x - rect.left()) / max(rect.width(), 1.0), 0.0, 1.0))
        t_val = float(self._times[0]) + frac * float(self._times[-1] - self._times[0])
        return int(np.argmin(np.abs(self._times - t_val)))

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        pal = self.palette()
        bg = pal.color(QPalette.ColorRole.Base)
        ink = pal.color(QPalette.ColorRole.Text)
        painter.fillRect(self.rect(), bg)
        rect = self._plot_rect()

        if len(self._times) == 0 or not self._series:
            painter.setPen(ink)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, 'Select ROIs and click Plot to display fluorescence time traces')
            return

        # Shaded baseline range
        if self._baseline_range is not None and len(self._times) >= 2:
            a, b = self._baseline_range
            a = max(0, min(a, len(self._times) - 1))
            b = max(0, min(b, len(self._times) - 1))
            xa = self._time_to_x(float(self._times[a]), rect)
            xb = self._time_to_x(float(self._times[b]), rect)
            shade = QColor('#3b82f6')
            shade.setAlpha(35)
            painter.fillRect(QRectF(min(xa, xb), rect.top(), max(2.0, abs(xb - xa)), rect.height()), shade)

        # Active drag brush preview
        if self._drag_start_x is not None and self._drag_cur_x is not None:
            xa = max(rect.left(), min(rect.right(), self._drag_start_x))
            xb = max(rect.left(), min(rect.right(), self._drag_cur_x))
            brush_c = QColor('#38bdf8')
            brush_c.setAlpha(50)
            painter.fillRect(QRectF(min(xa, xb), rect.top(), abs(xb - xa), rect.height()), brush_c)

        # Experimental events
        for ev in self._events:
            c = QColor(ev.color)
            x0 = self._time_to_x(ev.start_time, rect)
            if ev.end_time is not None:
                x1 = self._time_to_x(ev.end_time, rect)
                fill = QColor(c)
                fill.setAlpha(34)
                painter.fillRect(QRectF(min(x0, x1), rect.top(), max(2.0, abs(x1 - x0)), rect.height()), fill)
            if rect.left() - 2 <= x0 <= rect.right() + 2:
                painter.setPen(QPen(c, 1.4, Qt.PenStyle.DashLine))
                painter.drawLine(QPointF(x0, rect.top()), QPointF(x0, rect.bottom()))
                painter.setPen(c)
                painter.drawText(QRectF(x0 - 45, 2, 90, 16), Qt.AlignmentFlag.AlignCenter, f'{ev.name} ↓')

        # Grid & frame
        grid = QColor(ink)
        grid.setAlpha(35)
        painter.setPen(grid)
        for frac in np.linspace(0.0, 1.0, 5):
            gx = rect.left() + frac * rect.width()
            painter.drawLine(QPointF(gx, rect.top()), QPointF(gx, rect.bottom()))
        painter.setPen(ink)
        painter.drawRect(rect)

        # Curves (either overlay or stacked lanes)
        n_lanes = len(self._series) if self._stacked else 1
        lane_h = rect.height() / max(1, n_lanes)

        # Global Y range for overlay mode
        if not self._stacked:
            all_vals = []
            for s in self._series:
                for key in ('raw', 'smoothed'):
                    arr = s.get(key)
                    if arr is not None:
                        fin = arr[np.isfinite(arr)]
                        if fin.size:
                            all_vals.append(fin)
            if all_vals:
                cat = np.concatenate(all_vals)
                g_lo, g_hi = float(cat.min()), float(cat.max())
            else:
                g_lo, g_hi = 0.0, 1.0
            pad = (g_hi - g_lo) * 0.08 if g_hi > g_lo else 0.5
            g_lo -= pad
            g_hi += pad
            # Y ticks
            for frac in (0.0, 0.5, 1.0):
                yy = rect.bottom() - frac * rect.height()
                val = g_lo + frac * (g_hi - g_lo)
                painter.setPen(grid)
                painter.drawLine(QPointF(rect.left(), yy), QPointF(rect.right(), yy))
                painter.setPen(ink)
                painter.drawText(QRectF(2, yy - 8, 50, 16), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f'{val:.4g}')

        painter.save()
        painter.setClipRect(rect)
        for lane_idx, s in enumerate(self._series):
            lane_top = rect.top() + (lane_idx * lane_h if self._stacked else 0.0)
            lane_bottom = lane_top + (lane_h if self._stacked else rect.height())
            if self._stacked:
                arr_ref = s['smoothed'] if s.get('smoothed') is not None else s['raw']
                fin = arr_ref[np.isfinite(arr_ref)]
                lo, hi = (float(fin.min()), float(fin.max())) if fin.size else (0.0, 1.0)
                pad = (hi - lo) * 0.12 if hi > lo else 0.5
                lo -= pad
                hi += pad
                if lane_idx > 0:
                    painter.setPen(grid)
                    painter.drawLine(QPointF(rect.left(), lane_top), QPointF(rect.right(), lane_top))
            else:
                lo, hi = g_lo, g_hi

            span_y = max(hi - lo, 1e-12)
            base_color = QColor(s['color'])
            if bg.lightness() > 128 and base_color.lightness() > 180:
                base_color = base_color.darker(150)

            def _draw_line(vals, pen):
                path = QPainterPath()
                started = False
                for ti, v in zip(self._times, vals):
                    if not np.isfinite(v):
                        started = False
                        continue
                    px = self._time_to_x(float(ti), rect)
                    py = lane_bottom - (float(v) - lo) / span_y * (lane_bottom - lane_top)
                    if not started:
                        path.moveTo(px, py)
                        started = True
                    else:
                        path.lineTo(px, py)
                painter.setPen(pen)
                painter.drawPath(path)

            if self._show_raw and s.get('raw') is not None:
                c_raw = QColor(base_color)
                c_raw.setAlpha(120 if self._show_smoothed else 255)
                _draw_line(s['raw'], QPen(c_raw, 1.2 if self._show_smoothed else 1.8))

            if self._show_smoothed and s.get('smoothed') is not None:
                _draw_line(s['smoothed'], QPen(base_color, 2.0))

            if self._show_peaks and s.get('peaks'):
                for pk in s['peaks']:
                    px = self._time_to_x(pk.time, rect)
                    py = lane_bottom - (pk.value - lo) / span_y * (lane_bottom - lane_top)
                    tri = QPolygonF([QPointF(px, py - 3), QPointF(px - 4, py - 9), QPointF(px + 4, py - 9)])
                    painter.setPen(QPen(QColor('#ef4444' if not pk.manual else '#eab308'), 1.2))
                    painter.setBrush(QColor('#ef4444' if not pk.manual else '#eab308'))
                    painter.drawPolygon(tri)

            if self._stacked:
                painter.setPen(base_color)
                painter.drawText(QRectF(rect.left() + 4, lane_top + 2, 160, 14), Qt.AlignmentFlag.AlignLeft, s['label'])
        painter.restore()

        # Synchronized vertical frame cursor
        if len(self._frames) > 0:
            idx = int(np.argmin(np.abs(self._frames - self._current_frame)))
            cx = self._time_to_x(float(self._times[idx]), rect)
            painter.setPen(QPen(QColor('#ef4444'), 1.5))
            painter.drawLine(QPointF(cx, rect.top()), QPointF(cx, rect.bottom()))

        # X axis labels
        painter.setPen(ink)
        t0, t1 = float(self._times[0]), float(self._times[-1])
        for frac in np.linspace(0.0, 1.0, 5):
            gx = rect.left() + frac * rect.width()
            tv = t0 + frac * (t1 - t0)
            painter.drawText(QRectF(gx - 28, rect.bottom() + 4, 56, 16), Qt.AlignmentFlag.AlignCenter, f'{tv:.4g}')
        painter.drawText(QRectF(rect.right() - 50, rect.bottom() + 4, 50, 16), Qt.AlignmentFlag.AlignRight, self._time_unit)
        painter.drawText(QRectF(4, 2, 90, 16), Qt.AlignmentFlag.AlignLeft, self._ylabel)

    def mousePressEvent(self, event):
        rect = self._plot_rect()
        pos = event.position() if hasattr(event, 'position') else event.localPos()
        if not rect.contains(pos) or len(self._times) == 0:
            return super().mousePressEvent(event)
        idx = self._x_to_index(pos.x(), rect)
        if event.button() == Qt.MouseButton.RightButton:
            t_val = float(self._times[idx])
            menu = QMenu(self)
            menu.addAction(f'Add Event at {t_val:.3g} {self._time_unit}…',
                           lambda: self.event_add_requested.emit(t_val))
            if self._events:
                del_menu = menu.addMenu('Delete Event')
                for ev in self._events:
                    del_menu.addAction(f'{ev.name} ({ev.start_time:.3g})',
                                       lambda eid=ev.event_id: self.event_delete_requested.emit(eid))
            menu.exec(self.mapToGlobal(pos.toPoint()))
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                self._drag_start_x = pos.x()
                self._drag_cur_x = pos.x()
                self.update()
            elif self._edit_peaks_mode and self._series:
                # Toggle peak near clicked index on the first visible series (or closest lane)
                lane = 0
                if self._stacked and len(self._series) > 1:
                    frac_y = (pos.y() - rect.top()) / max(rect.height(), 1.0)
                    lane = int(np.clip(frac_y * len(self._series), 0, len(self._series) - 1))
                self.peak_toggled.emit(self._series[lane]['key'], idx)
            else:
                self.frame_clicked.emit(int(self._frames[idx]))
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag_start_x is not None:
            pos = event.position() if hasattr(event, 'position') else event.localPos()
            self._drag_cur_x = pos.x()
            self.update()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._drag_start_x is not None and event.button() == Qt.MouseButton.LeftButton:
            rect = self._plot_rect()
            pos = event.position() if hasattr(event, 'position') else event.localPos()
            i0 = self._x_to_index(self._drag_start_x, rect)
            i1 = self._x_to_index(pos.x(), rect)
            self._drag_start_x = None
            self._drag_cur_x = None
            a, b = sorted((i0, i1))
            if b > a:
                self.range_selected.emit(a, b)
            self.update()
            event.accept()
            return
        super().mouseReleaseEvent(event)


class PeakMetricsDialog(QDialog):
    """Detailed Peak Analysis metrics table with summary and per-peak tabs."""

    def __init__(self, summaries: list[TraceSummary], time_unit: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Peak Analysis Results')
        self.resize(900, 440)
        layout = QVBoxLayout(self)
        tabs = QTabWidget(self)
        layout.addWidget(tabs, 1)

        # Summary tab
        sum_tbl = QTableWidget(len(summaries), 13, self)
        sum_tbl.setHorizontalHeaderLabels((
            'ROI', 'Channel', 'Peaks', 'Amplitude', f'Freq (1/{time_unit})',
            f'Period ({time_unit})', f'Rise ({time_unit})', f'Decay ({time_unit})',
            f'FWHM ({time_unit})', 'AUC', f'IPI ({time_unit})', 'Phase (°)', f'Lag ({time_unit})',
        ))
        sum_tbl.verticalHeader().hide()
        sum_tbl.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        for r, s in enumerate(summaries):
            vals = (
                s.roi_name, s.channel, str(s.peak_count),
                self._fmt(s.mean_amplitude), self._fmt(s.frequency), self._fmt(s.mean_period),
                self._fmt(s.mean_rise_time), self._fmt(s.mean_decay_time), self._fmt(s.mean_fwhm),
                self._fmt(s.auc), self._fmt(s.mean_ipi), self._fmt(s.phase_diff_deg), self._fmt(s.time_lag),
            )
            for c, text in enumerate(vals):
                sum_tbl.setItem(r, c, QTableWidgetItem(text))
        tabs.addTab(sum_tbl, 'ROI Summary')

        # Individual peaks tab
        all_peaks = [(s.roi_name, s.channel, idx, p) for s in summaries for idx, p in enumerate(s.peaks, start=1)]
        pk_tbl = QTableWidget(len(all_peaks), 10, self)
        pk_tbl.setHorizontalHeaderLabels((
            'ROI', 'Channel', '#', 'Frame', f'Time ({time_unit})', 'Value',
            'Amplitude', f'Rise ({time_unit})', f'Decay ({time_unit})', f'FWHM ({time_unit})',
        ))
        pk_tbl.verticalHeader().hide()
        pk_tbl.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        for r, (rname, ch, idx, p) in enumerate(all_peaks):
            vals = (rname, ch, str(idx), str(p.index), self._fmt(p.time), self._fmt(p.value),
                    self._fmt(p.amplitude), self._fmt(p.rise_time), self._fmt(p.decay_time), self._fmt(p.fwhm))
            for c, text in enumerate(vals):
                pk_tbl.setItem(r, c, QTableWidgetItem(text))
        tabs.addTab(pk_tbl, f'Individual Peaks ({len(all_peaks)})')

        close = QPushButton('Close')
        close.clicked.connect(self.accept)
        layout.addWidget(close, alignment=Qt.AlignmentFlag.AlignRight)

    @staticmethod
    def _fmt(val: float) -> str:
        return '—' if not math.isfinite(val) else f'{val:.4g}'


class TimeTracePanel(QWidget):
    """Expandable bottom Time Series Analysis panel (Section IV)."""

    frame_selected = Signal(int)
    recompute_requested = Signal()
    close_requested = Signal()
    cancel_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._data: dict = {}
        self._active_channel = 'All'
        self._roi_visible: dict[str, bool] = {}
        self._events: list[ExperimentalEvent] = []
        self._event_counter = 0
        self._manual_peaks: dict[str, set[int]] = {}
        self._excluded_peaks: dict[str, set[int]] = {}
        self._last_summaries: list[TraceSummary] = []
        self._last_norm: dict[tuple[str, str], np.ndarray] = {}
        self._baseline_slice = (0, 10)
        self._prominence_override: float | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 4, 6, 4)
        root.setSpacing(4)

        # Row 1: Channel tabs + Normalization + Baseline + Actions + Close
        top = QHBoxLayout()
        top.setSpacing(5)
        self.channel_bar = QHBoxLayout()
        self.channel_bar.setSpacing(3)
        self._ch_buttons: dict[str, QToolButton] = {}
        top.addLayout(self.channel_bar)

        top.addWidget(QLabel('Mode:'))
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(NORMALIZATION_MODES)
        self.mode_combo.setCurrentText('F/F0')
        self.mode_combo.currentTextChanged.connect(self._replot)
        top.addWidget(self.mode_combo)

        top.addWidget(QLabel('Bg:'))
        self.bg_combo = QComboBox()
        self.bg_combo.addItem('None', None)
        self.bg_combo.currentIndexChanged.connect(self._replot)
        top.addWidget(self.bg_combo)

        top.addWidget(QLabel('F₀:'))
        self.f0_method = QComboBox()
        self.f0_method.addItems(('Mean', 'Median', 'Percentile 10%'))
        self.f0_method.currentIndexChanged.connect(self._replot)
        top.addWidget(self.f0_method)

        self.f0_start = QSpinBox()
        self.f0_start.setRange(0, 100000)
        self.f0_start.setValue(0)
        self.f0_start.setPrefix('T0:')
        self.f0_start.valueChanged.connect(self._baseline_spin_changed)
        self.f0_end = QSpinBox()
        self.f0_end.setRange(0, 100000)
        self.f0_end.setValue(10)
        self.f0_end.setPrefix('T1:')
        self.f0_end.valueChanged.connect(self._baseline_spin_changed)
        top.addWidget(self.f0_start)
        top.addWidget(self.f0_end)

        top.addStretch(1)

        recalc = QToolButton()
        recalc.setText('Recalc')
        recalc.setToolTip('Recompute traces from current ROI geometry')
        recalc.clicked.connect(self.recompute_requested.emit)
        top.addWidget(recalc)

        close_btn = QToolButton()
        close_btn.setText('✕')
        close_btn.setToolTip('Hide analysis panel')
        close_btn.clicked.connect(self.close_requested.emit)
        top.addWidget(close_btn)
        root.addLayout(top)

        # Row 2: Display / Peak Controls
        row2 = QHBoxLayout()
        row2.setSpacing(5)
        self.stacked_cb = QCheckBox('Stacked')
        self.stacked_cb.toggled.connect(self._sync_canvas_opts)
        self.raw_cb = QCheckBox('Raw')
        self.raw_cb.setChecked(True)
        self.raw_cb.toggled.connect(self._sync_canvas_opts)
        self.smooth_cb = QCheckBox('Smooth')
        self.smooth_cb.setChecked(True)
        self.smooth_cb.toggled.connect(self._sync_canvas_opts)
        self.peaks_cb = QCheckBox('Peaks')
        self.peaks_cb.setChecked(True)
        self.peaks_cb.toggled.connect(self._sync_canvas_opts)
        self.edit_peaks_cb = QCheckBox('Edit Peaks')
        self.edit_peaks_cb.setToolTip('Click on the curve to add or remove individual peaks; Shift+Drag selects F₀ baseline')
        self.edit_peaks_cb.toggled.connect(self._sync_canvas_opts)
        for w in (self.stacked_cb, self.raw_cb, self.smooth_cb, self.peaks_cb, self.edit_peaks_cb):
            row2.addWidget(w)

        row2.addWidget(QLabel('Smooth:'))
        self.smooth_win = QSpinBox()
        self.smooth_win.setRange(3, 51)
        self.smooth_win.setSingleStep(2)
        self.smooth_win.setValue(5)
        self.smooth_win.valueChanged.connect(self._replot)
        row2.addWidget(self.smooth_win)

        row2.addWidget(QLabel('Prom:'))
        self.prom_spin = QDoubleSpinBox()
        self.prom_spin.setRange(0.0, 1e6)
        self.prom_spin.setDecimals(3)
        self.prom_spin.setSingleStep(0.05)
        self.prom_spin.setSpecialValueText('Auto')
        self.prom_spin.setToolTip('Minimum peak prominence (0 = Auto adaptive threshold)')
        self.prom_spin.valueChanged.connect(self._on_prom_changed)
        row2.addWidget(self.prom_spin)

        row2.addWidget(QLabel('Ref ROI:'))
        self.ref_roi_combo = QComboBox()
        self.ref_roi_combo.addItem('First ROI', None)
        self.ref_roi_combo.currentIndexChanged.connect(self._replot)
        row2.addWidget(self.ref_roi_combo)

        self.peak_table_btn = QPushButton('Peak Metrics…')
        self.peak_table_btn.clicked.connect(self._show_peak_metrics)
        row2.addWidget(self.peak_table_btn)

        self.export_btn = QPushButton('Export…')
        self.export_btn.clicked.connect(self._export_traces)
        row2.addWidget(self.export_btn)
        row2.addStretch(1)
        root.addLayout(row2)

        # Background extraction progress bar (hidden when idle)
        self._loading_bar = QWidget(self)
        lb_row = QHBoxLayout(self._loading_bar)
        lb_row.setContentsMargins(0, 0, 0, 0)
        lb_row.setSpacing(6)
        self._loading_label = QLabel('')
        self._cancel_loading_btn = QToolButton()
        self._cancel_loading_btn.setText('Cancel')
        self._cancel_loading_btn.clicked.connect(self.cancel_requested.emit)
        lb_row.addWidget(self._loading_label, 1)
        lb_row.addWidget(self._cancel_loading_btn)
        self._loading_bar.hide()
        root.addWidget(self._loading_bar)

        # Plot canvas
        self.canvas = TimeTraceCanvas(self)
        self.canvas.frame_clicked.connect(self.frame_selected.emit)
        self.canvas.range_selected.connect(self._on_range_brushed)
        self.canvas.event_add_requested.connect(self._add_event_dialog)
        self.canvas.event_delete_requested.connect(self._delete_event)
        self.canvas.peak_toggled.connect(self._toggle_manual_peak)
        root.addWidget(self.canvas, 1)

        # Bottom ROI checkboxes bar
        self.roi_bar_widget = QWidget()
        self.roi_bar = QHBoxLayout(self.roi_bar_widget)
        self.roi_bar.setContentsMargins(0, 0, 0, 0)
        self.roi_bar.setSpacing(8)
        self.roi_bar.addStretch(1)
        root.addWidget(self.roi_bar_widget)

    @property
    def events(self) -> list[ExperimentalEvent]:
        return list(self._events)

    def set_loading(self, busy: bool, message: str = ''):
        self._loading_label.setText(message)
        self._cancel_loading_btn.setVisible(bool(busy))
        self._loading_bar.setVisible(bool(busy or message))

    def set_events(self, events: list[ExperimentalEvent]):
        self._events = list(events)
        self._replot()

    def load_traces(self, data: dict):
        self._data = data
        channels = data.get('channels', [])
        roi_meta = data.get('roi_meta', {})
        frames = data.get('frames', np.array([]))

        # Rebuild channel tabs
        while self.channel_bar.count():
            item = self.channel_bar.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._ch_buttons.clear()
        for ch in ['All', *channels]:
            btn = QToolButton()
            btn.setText(ch)
            btn.setCheckable(True)
            btn.setChecked(ch == 'All')
            btn.clicked.connect(lambda _c=False, c=ch: self._select_channel(c))
            self.channel_bar.addWidget(btn)
            self._ch_buttons[ch] = btn
        self._active_channel = 'All'

        # Update Background & Ref ROI combos
        with QSignalBlocker(self.bg_combo), QSignalBlocker(self.ref_roi_combo):
            self.bg_combo.clear()
            self.bg_combo.addItem('None', None)
            self.ref_roi_combo.clear()
            self.ref_roi_combo.addItem('First ROI', None)
            bg_idx = 0
            for rid, meta in roi_meta.items():
                self.bg_combo.addItem(f"{meta['name']} ({meta['group']})", rid)
                self.ref_roi_combo.addItem(meta['name'], rid)
                if meta['group'].casefold() == 'background' and bg_idx == 0:
                    bg_idx = self.bg_combo.count() - 1
            if bg_idx > 0:
                self.bg_combo.setCurrentIndex(bg_idx)

        # Update baseline range limits
        max_idx = max(0, len(frames) - 1)
        with QSignalBlocker(self.f0_start), QSignalBlocker(self.f0_end):
            self.f0_start.setMaximum(max_idx)
            self.f0_end.setMaximum(max_idx)
            self.f0_start.setValue(0)
            self.f0_end.setValue(min(max_idx, max(1, min(10, max_idx // 5))))
        self._baseline_slice = (self.f0_start.value(), self.f0_end.value())

        # Rebuild ROI checkboxes
        while self.roi_bar.count():
            item = self.roi_bar.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._roi_visible.clear()
        for rid, meta in roi_meta.items():
            cb = QCheckBox(meta['name'])
            cb.setChecked(meta['group'].casefold() != 'background')
            cb.setStyleSheet(f"QCheckBox {{ color: {meta['color']}; font-weight: 600; }}")
            cb.toggled.connect(lambda checked, r=rid: self._toggle_roi(r, checked))
            self._roi_visible[rid] = cb.isChecked()
            self.roi_bar.addWidget(cb)
        self.roi_bar.addStretch(1)
        self._replot()

    def set_current_frame(self, frame: int):
        self.canvas.set_current_frame(frame)

    def _select_channel(self, ch: str):
        self._active_channel = ch
        for name, btn in self._ch_buttons.items():
            btn.setChecked(name == ch)
        self._replot()

    def _toggle_roi(self, rid: str, checked: bool):
        self._roi_visible[rid] = checked
        self._replot()

    def _baseline_spin_changed(self):
        a, b = self.f0_start.value(), self.f0_end.value()
        self._baseline_slice = (min(a, b), max(a, b))
        self._replot()

    def _on_range_brushed(self, a: int, b: int):
        with QSignalBlocker(self.f0_start), QSignalBlocker(self.f0_end):
            self.f0_start.setValue(a)
            self.f0_end.setValue(b)
        self._baseline_slice = (a, b)
        self._replot()

    def _sync_canvas_opts(self):
        self.canvas.set_options(
            stacked=self.stacked_cb.isChecked(),
            show_raw=self.raw_cb.isChecked(),
            show_smoothed=self.smooth_cb.isChecked(),
            show_peaks=self.peaks_cb.isChecked(),
            edit_peaks=self.edit_peaks_cb.isChecked(),
        )

    def _add_event_dialog(self, start_time: float):
        unit = self._data.get('time_unit', 'Frame')
        dlg = _EventDialog(start_time, unit, parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._event_counter += 1
            self._events.append(dlg.build_event(f'ev_{self._event_counter:03d}'))
            self._replot()

    def _delete_event(self, event_id: str):
        self._events = [e for e in self._events if e.event_id != event_id]
        self._replot()

    def _on_prom_changed(self, value: float):
        self._prominence_override = value if value > 0 else None
        self._replot()

    def _toggle_manual_peak(self, key: str, idx: int):
        # If near an existing peak (within 3 frames), remove it; otherwise snap to local maximum within ±3 frames
        existing = next((s for s in self._last_summaries if f'{s.roi_id}|{s.channel}' == key), None)
        if existing is not None:
            near = next((p for p in existing.peaks if abs(p.index - idx) <= 3), None)
            if near is not None:
                self._manual_peaks.setdefault(key, set()).discard(near.index)
                self._excluded_peaks.setdefault(key, set()).add(near.index)
                self._replot()
                return
        # Snap clicked index to local apex on the corresponding smoothed curve
        series_item = next((s for s in self.canvas._series if s['key'] == key), None)
        if series_item is not None and series_item.get('smoothed') is not None:
            arr = series_item['smoothed']
            lo = max(0, idx - 3)
            hi = min(len(arr), idx + 4)
            window = arr[lo:hi]
            if np.isfinite(window).any():
                idx = lo + int(np.nanargmax(window))
        self._excluded_peaks.setdefault(key, set()).discard(idx)
        self._manual_peaks.setdefault(key, set()).add(idx)
        self._replot()

    def _replot(self):
        if not self._data or not self._data.get('raw'):
            self.canvas.set_data(frames=[], times=[], time_unit='Frame', ylabel='', series=[], events=self._events)
            return
        frames = self._data['frames']
        times = self._data['times']
        unit = self._data['time_unit']
        channels = self._data['channels']
        roi_meta = self._data['roi_meta']
        raw_map = self._data['raw']

        mode = self.mode_combo.currentText()
        bg_rid = self.bg_combo.currentData()
        f0_text = self.f0_method.currentText()
        f0_method = 'median' if 'Median' in f0_text else ('percentile' if 'Percentile' in f0_text else 'mean')
        active_channels = channels if self._active_channel == 'All' else [self._active_channel]
        ref_rid = self.ref_roi_combo.currentData()

        norm_map = {}
        series = []
        summaries = []

        def _norm_one(rid_k: str, ch_k: str) -> np.ndarray | None:
            r_raw = raw_map.get((rid_k, ch_k))
            if r_raw is None:
                return None
            r_bg = raw_map.get((bg_rid, ch_k)) if (bg_rid and bg_rid != rid_k) else None
            denom_arr = None
            if mode == 'Channel Ratio' and len(channels) >= 2:
                pref_denom = getattr(self, '_ratio_denom_channel', None)
                if pref_denom and pref_denom in channels and pref_denom != ch_k:
                    other_ch = pref_denom
                else:
                    other_ch = next((c for c in channels if c != ch_k), channels[0])
                denom_arr = raw_map.get((rid_k, other_ch))
                if denom_arr is not None and bg_rid and bg_rid != rid_k:
                    other_bg = raw_map.get((bg_rid, other_ch))
                    if other_bg is not None:
                        denom_arr = denom_arr - other_bg
            return normalize_trace(
                r_raw, mode=mode, background=r_bg,
                baseline_slice=self._baseline_slice, baseline_method=f0_method,
                ratio_denominator=denom_arr,
            )

        # Compute reference curve with the EXACT same normalization, denominator & smoothing rules (Item 09)
        ref_curve = None
        if ref_rid is not None and active_channels:
            r_norm = _norm_one(ref_rid, active_channels[0])
            if r_norm is not None:
                ref_curve = smooth_trace(r_norm, method='savgol', window=self.smooth_win.value())

        for rid, meta in roi_meta.items():
            if not self._roi_visible.get(rid, True):
                continue
            for ch in active_channels:
                norm = _norm_one(rid, ch)
                if norm is None:
                    continue
                norm_map[(rid, ch)] = norm
                key = f'{rid}|{ch}'
                if ref_curve is None:
                    ref_curve = smooth_trace(norm, method='savgol', window=self.smooth_win.value())
                smoothed, summary = analyze_peaks(
                    times, norm, roi_id=rid, roi_name=meta['name'], channel=ch,
                    prominence=self._prominence_override,
                    smooth_window=self.smooth_win.value(),
                    manual_peaks=self._manual_peaks.get(key),
                    excluded_peaks=self._excluded_peaks.get(key),
                    reference_values=ref_curve,
                )
                summaries.append(summary)
                lbl = f"{meta['name']} ({ch})" if len(active_channels) > 1 else meta['name']
                series.append({
                    'key': key,
                    'label': lbl,
                    'color': meta['color'],
                    'raw': norm,
                    'smoothed': smoothed,
                    'peaks': summary.peaks,
                })

        self._last_norm = norm_map
        self._last_summaries = summaries
        self.canvas.set_data(
            frames=frames, times=times, time_unit=unit, ylabel=mode,
            series=series, events=self._events, baseline_range=self._baseline_slice,
        )

    def _show_peak_metrics(self):
        if not self._last_summaries:
            QMessageBox.information(self, 'Peak Analysis', 'No active time traces to analyze.')
            return
        dlg = PeakMetricsDialog(self._last_summaries, self._data.get('time_unit', 'Frame'), parent=self)
        dlg.exec()

    def _export_traces(self):
        if not self._last_norm:
            QMessageBox.information(self, 'Export Traces', 'No traces to export.')
            return
        path, _ = QFileDialog.getSaveFileName(
            self, 'Export Time Traces & Peak Analysis', 'time_traces.xlsx',
            'Excel Workbook (*.xlsx);;CSV File (*.csv)',
        )
        if not path:
            return
        try:
            roi_names = {rid: m['name'] for rid, m in self._data.get('roi_meta', {}).items()}
            export_timeseries_workbook(
                path,
                frames=self._data['frames'],
                times=self._data['times'],
                time_unit=self._data['time_unit'],
                traces_raw=self._data['raw'],
                traces_norm=self._last_norm,
                roi_names=roi_names,
                summaries=self._last_summaries,
                events=self._events,
                mode=self.mode_combo.currentText(),
            )
        except Exception as exc:
            QMessageBox.warning(self, 'Export Failed', str(exc))

    def get_snapshot_for_video(self) -> dict:
        """Return a frozen, thread-safe copy of current traces and events for video export (§3.3)."""
        frames = self._data.get('frames')
        times = self._data.get('times')
        frozen_series = []
        for s in self.canvas._series:
            frozen_series.append({
                'label': str(s.get('label', '')),
                'color': str(s.get('color', '#69E696')),
                'raw': np.asarray(s['raw'], dtype=np.float64).copy() if s.get('raw') is not None else None,
                'smoothed': np.asarray(s['smoothed'], dtype=np.float64).copy() if s.get('smoothed') is not None else None,
            })
        frozen_events = [
            ExperimentalEvent(
                event_id=str(getattr(ev, 'event_id', '')),
                name=str(getattr(ev, 'name', '')),
                start_time=float(getattr(ev, 'start_time', 0.0)),
                end_time=(float(ev.end_time) if getattr(ev, 'end_time', None) is not None else None),
                color=str(getattr(ev, 'color', '#FACC15')),
                notes=str(getattr(ev, 'notes', '')),
            )
            for ev in self._events
        ]
        return {
            'frames': np.asarray(frames, dtype=np.int64).copy() if frames is not None else None,
            'times': np.asarray(times, dtype=np.float64).copy() if times is not None else None,
            'time_unit': str(self._data.get('time_unit', 'Frame')),
            'ylabel': str(self.mode_combo.currentText()),
            'series': frozen_series,
            'events': frozen_events,
        }


# ---------------------------------------------------------------------------
# Section IV.5: Kymograph Engine & Velocity Measurement Dialog
# ---------------------------------------------------------------------------

def compute_kymograph(
    layers: list,
    points_yx: np.ndarray,
    *,
    z_index: int | None = None,
    linewidth: int = 1,
) -> dict:
    """Build (T, Distance) kymographs along a line or polyline for every channel."""
    pts = np.asarray(points_yx, dtype=float)
    if len(pts) < 2 or not layers:
        raise ValueError('At least 2 points and 1 image layer are required for a kymograph.')
    ref = layers[0]
    t_ax = _axis_index(ref, ('t', 'time'))
    data0 = ref.data[0] if ref.multiscale else ref.data
    n_t = int(data0.shape[t_ax]) if t_ax is not None else 1
    times, time_unit = get_frame_timestamps(ref, n_t)
    py_um, px_um = _layer_pixel_size_um(ref)
    calibrated = bool(py_um and px_um and py_um > 0 and px_um > 0)

    # Sample coordinates along all polyline segments
    sample_pts = []
    normals = []
    cum_dist = [0.0]
    for a, b in zip(pts[:-1], pts[1:]):
        seg_px = float(np.linalg.norm(b - a))
        steps = max(2, int(math.ceil(seg_px)) + 1)
        fracs = np.linspace(0.0, 1.0, steps)
        coords = a + fracs[:, None] * (b - a)
        direction = (b - a) / max(seg_px, 1e-12)
        normal = np.array([-direction[1], direction[0]])
        if sample_pts:
            coords = coords[1:]
        for idx_pt, c in enumerate(coords):
            if sample_pts:
                prev = sample_pts[-1]
                d = c - prev
                step_d = float(np.hypot(d[0] * py_um, d[1] * px_um)) if calibrated else float(np.linalg.norm(d))
                cum_dist.append(cum_dist[-1] + step_d)
            sample_pts.append(c)
            normals.append(normal)
    sample_arr = np.asarray(sample_pts, dtype=float)
    normal_arr = np.asarray(normals, dtype=float)
    distances = np.asarray(cum_dist[:len(sample_arr)], dtype=float)
    dist_unit = 'µm' if calibrated else 'px'

    offsets = np.linspace(-(linewidth - 1) / 2.0, (linewidth - 1) / 2.0, max(1, int(linewidth)))
    kymos = {}
    for layer in layers:
        cname = channel_presentation(layer)[0]
        img = np.zeros((n_t, len(sample_arr)), dtype=np.float64)
        for frame in range(n_t):
            plane = extract_2d_plane(layer, t_index=frame, z_index=z_index)
            if layer.rgb and plane.ndim == 3:
                plane = plane[..., :3].mean(axis=-1)
            plane = plane.astype(np.float64)
            acc = np.zeros(len(sample_arr), dtype=np.float64)
            for off in offsets:
                c_off = sample_arr + off * normal_arr
                acc += map_coordinates(plane, c_off.T, order=1, mode='nearest')
            img[frame] = acc / len(offsets)
        kymos[cname] = img

    return {
        'distances': distances,
        'dist_unit': dist_unit,
        'times': times,
        'time_unit': time_unit,
        'channels': kymos,
    }


class _KymographCanvas(QWidget):
    """Interactive kymograph view supporting tilted-line propagation velocity measurement."""

    velocity_measured = Signal(float, float, float)  # (delta_dist, delta_time, velocity)

    def __init__(self, kymo: dict, channel: str, parent=None):
        super().__init__(parent)
        self.setMinimumSize(520, 320)
        self._kymo = kymo
        self._channel = channel
        self._qimage = QImage()
        self._lines: list[tuple[QPointF, QPointF, str]] = []  # normalized (0..1, 0..1)
        self._drag_start: QPointF | None = None
        self._drag_end: QPointF | None = None
        self._render_image()

    def set_channel(self, channel: str):
        self._channel = channel
        self._render_image()
        self.update()

    def _render_image(self):
        arr = self._kymo['channels'][self._channel]
        lo, hi = np.percentile(arr[np.isfinite(arr)], [1, 99.5]) if np.isfinite(arr).any() else (0.0, 1.0)
        norm = np.clip((arr - lo) / max(hi - lo, 1e-12), 0.0, 1.0)
        # Inferno-like crisp pseudocolor LUT
        r = np.clip(norm * 1.8, 0, 1)
        g = np.clip(norm * 1.6 - 0.35, 0, 1)
        b = np.clip(np.sin(norm * math.pi) * 0.8 + norm * 0.25, 0, 1)
        rgb = np.ascontiguousarray(np.stack([r, g, b], axis=-1) * 255.0, dtype=np.uint8)
        h, w, _ = rgb.shape
        self._qimage = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()

    def _plot_rect(self) -> QRectF:
        return QRectF(56, 18, max(50, self.width() - 78), max(50, self.height() - 56))

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        pal = self.palette()
        painter.fillRect(self.rect(), pal.color(QPalette.ColorRole.Base))
        ink = pal.color(QPalette.ColorRole.Text)
        rect = self._plot_rect()
        painter.drawImage(rect, self._qimage)
        painter.setPen(ink)
        painter.drawRect(rect)

        dists = self._kymo['distances']
        times = self._kymo['times']
        d_max = float(dists[-1]) if len(dists) else 1.0
        t_min = float(times[0]) if len(times) else 0.0
        t_max = float(times[-1]) if len(times) else 1.0
        for f in (0.0, 0.5, 1.0):
            x = rect.left() + f * rect.width()
            y = rect.top() + f * rect.height()
            painter.drawText(QRectF(x - 28, rect.bottom() + 4, 56, 16), Qt.AlignmentFlag.AlignCenter, f'{f * d_max:.4g}')
            painter.drawText(QRectF(2, y - 8, 50, 16), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                             f'{t_min + f * (t_max - t_min):.4g}')
        painter.drawText(QRectF(rect.left(), rect.bottom() + 20, rect.width(), 16), Qt.AlignmentFlag.AlignCenter,
                         f"Distance ({self._kymo['dist_unit']}) — Drag a tilted line to measure velocity")
        painter.save()
        painter.translate(14, rect.center().y())
        painter.rotate(-90)
        painter.drawText(QRectF(-60, -8, 120, 16), Qt.AlignmentFlag.AlignCenter, f"Time ({self._kymo['time_unit']})")
        painter.restore()

        for p0, p1, lbl in self._lines:
            s0 = QPointF(rect.left() + p0.x() * rect.width(), rect.top() + p0.y() * rect.height())
            s1 = QPointF(rect.left() + p1.x() * rect.width(), rect.top() + p1.y() * rect.height())
            painter.setPen(QPen(QColor('#facc15'), 2.0))
            painter.drawLine(s0, s1)
            mid = (s0 + s1) / 2.0
            painter.drawText(QRectF(mid.x() - 55, mid.y() - 18, 110, 16), Qt.AlignmentFlag.AlignCenter, lbl)
        if self._drag_start is not None and self._drag_end is not None:
            painter.setPen(QPen(QColor('#38bdf8'), 1.8, Qt.PenStyle.DashLine))
            painter.drawLine(self._drag_start, self._drag_end)

    def mousePressEvent(self, event):
        pos = event.position() if hasattr(event, 'position') else event.localPos()
        if event.button() == Qt.MouseButton.LeftButton and self._plot_rect().contains(pos):
            self._drag_start = pos
            self._drag_end = pos
            self.update()

    def mouseMoveEvent(self, event):
        if self._drag_start is not None:
            self._drag_end = event.position() if hasattr(event, 'position') else event.localPos()
            self.update()

    def mouseReleaseEvent(self, event):
        if self._drag_start is not None and event.button() == Qt.MouseButton.LeftButton:
            rect = self._plot_rect()
            pos = event.position() if hasattr(event, 'position') else event.localPos()
            p0 = QPointF(np.clip((self._drag_start.x() - rect.left()) / rect.width(), 0, 1),
                         np.clip((self._drag_start.y() - rect.top()) / rect.height(), 0, 1))
            p1 = QPointF(np.clip((pos.x() - rect.left()) / rect.width(), 0, 1),
                         np.clip((pos.y() - rect.top()) / rect.height(), 0, 1))
            self._drag_start = self._drag_end = None
            dists = self._kymo['distances']
            times = self._kymo['times']
            dd = abs(p1.x() - p0.x()) * (float(dists[-1]) if len(dists) else 1.0)
            dt = abs(p1.y() - p0.y()) * (float(times[-1] - times[0]) if len(times) > 1 else 1.0)
            if dt > 1e-12:
                vel = dd / dt
                lbl = f"{vel:.3g} {self._kymo['dist_unit']}/{self._kymo['time_unit']}"
                self._lines.append((p0, p1, lbl))
                self.velocity_measured.emit(dd, dt, vel)
            self.update()


class KymographDialog(QDialog):
    """Interactive Kymograph viewer with tilted-line velocity measurements and export."""

    def __init__(self, kymo: dict, parent=None):
        super().__init__(parent)
        self.kymo = kymo
        self.setWindowTitle('Kymograph — Space-Time Analysis')
        self.resize(740, 520)
        layout = QVBoxLayout(self)

        top = QHBoxLayout()
        top.addWidget(QLabel('Channel:'))
        self.ch_combo = QComboBox()
        self.ch_combo.addItems(list(kymo['channels'].keys()))
        top.addWidget(self.ch_combo)
        export_img = QPushButton('Export PNG…')
        export_img.clicked.connect(self._export_png)
        top.addWidget(export_img)
        clear_btn = QPushButton('Clear Lines')
        top.addWidget(clear_btn)
        top.addStretch(1)
        layout.addLayout(top)

        first_ch = next(iter(kymo['channels']))
        self.canvas = _KymographCanvas(kymo, first_ch, self)
        self.ch_combo.currentTextChanged.connect(self.canvas.set_channel)
        clear_btn.clicked.connect(self._clear_lines)
        layout.addWidget(self.canvas, 1)

        self.vel_table = QTableWidget(0, 3, self)
        self.vel_table.setHorizontalHeaderLabels((
            f"ΔDistance ({kymo['dist_unit']})",
            f"ΔTime ({kymo['time_unit']})",
            f"Velocity ({kymo['dist_unit']}/{kymo['time_unit']})",
        ))
        self.vel_table.verticalHeader().hide()
        self.vel_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.vel_table.setMaximumHeight(110)
        self.canvas.velocity_measured.connect(self._record_velocity)
        layout.addWidget(self.vel_table)

    def _clear_lines(self):
        self.canvas._lines.clear()
        self.canvas.update()
        self.vel_table.setRowCount(0)

    def _record_velocity(self, dd: float, dt: float, vel: float):
        r = self.vel_table.rowCount()
        self.vel_table.insertRow(r)
        for c, v in enumerate((dd, dt, vel)):
            self.vel_table.setItem(r, c, QTableWidgetItem(f'{v:.4g}'))

    def _export_png(self):
        path, _ = QFileDialog.getSaveFileName(self, 'Export Kymograph', 'kymograph.png', 'PNG Image (*.png)')
        if path:
            self.canvas.grab().save(path)
