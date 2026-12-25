"""Non-destructive microscopy image processing engine and unified Process dialogs (Section V)."""

from __future__ import annotations

from datetime import datetime
import math

import dask.array as da
import numpy as np
from qtpy.QtCore import Qt, QTimer, Signal
from qtpy.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout,
    QHBoxLayout, QHeaderView, QLabel, QPushButton, QRadioButton, QSpinBox,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)
from scipy.ndimage import gaussian_filter, median_filter, rotate as nd_rotate, shift as nd_shift, zoom as nd_zoom
from scipy.optimize import curve_fit
from skimage.exposure import equalize_adapthist, match_histograms
from skimage.filters import unsharp_mask
from skimage.registration import phase_cross_correlation
from skimage.restoration import richardson_lucy, rolling_ball

from ._display_tools import _layer_pixel_size_um, extract_2d_plane
from ._lut_controls import channel_presentation


# ---------------------------------------------------------------------------
# Coordinate & Axis Helpers (Review 1.4)
# ---------------------------------------------------------------------------

def resolve_time_axis(axis_labels, ndim: int) -> int | None:
    """Return index of explicit T/time axis among leading non-spatial axes, or None."""
    lead = max(0, int(ndim) - 2)
    for idx in range(min(lead, len(axis_labels))):
        if str(axis_labels[idx]).strip().casefold() in ('t', 'time'):
            return idx
    return None


def cropped_layer_geometry(source_layer, crop_bounds_yx: tuple[int, int, int, int]) -> dict:
    """Compute exact napari transform metadata so cropped child pixels align identically in world space."""
    y0, _y1, x0, _x1 = crop_bounds_yx
    ndim = source_layer.ndim
    offset_data = np.zeros(ndim, dtype=float)
    offset_data[-2] = float(y0)
    offset_data[-1] = float(x0)

    # Map the crop origin through the source layer's full data->world transform so
    # anisotropic scales, existing non-zero translates, and custom affines stay exact.
    new_world_origin = np.asarray(source_layer.data_to_world(offset_data), dtype=float)
    base_world_origin = np.asarray(source_layer.data_to_world(np.zeros(ndim, dtype=float)), dtype=float)
    delta_world = new_world_origin - base_world_origin
    new_translate = np.asarray(source_layer.translate, dtype=float) + delta_world

    return {
        'scale': tuple(float(v) for v in source_layer.scale),
        'translate': tuple(float(v) for v in new_translate),
        'units': tuple(source_layer.units),
        'axis_labels': tuple(source_layer.axis_labels),
        'rotate': np.asarray(source_layer.rotate, dtype=float).copy(),
        'shear': tuple(float(v) for v in source_layer.shear),
        'affine': source_layer.affine.affine_matrix.copy(),
    }


def slice_crop_lazy(data, crop_bounds_yx: tuple[int, int, int, int]):
    """Slice-first cropping: slices lazy Dask arrays before computation to avoid full-stack materialization."""
    y0, y1, x0, x1 = crop_bounds_yx
    h, w = int(data.shape[-2]), int(data.shape[-1])
    y0, y1 = max(0, min(int(y0), h)), max(0, min(int(y1), h))
    x0, x1 = max(0, min(int(x0), w)), max(0, min(int(x1), w))
    if y1 <= y0 or x1 <= x0:
        raise ValueError('Invalid crop region.')
    sliced = data[..., y0:y1, x0:x1]
    if isinstance(sliced, da.Array):
        return sliced
    return np.asarray(sliced).copy()


def derived_layer_geometry(
    source_layer,
    result_ndim: int,
    *,
    crop_bounds_yx=None,
    collapsed_axis: int | None = None,
) -> dict:
    """Propagate axis names, scale, translate, units, and affine safely to any derived child layer."""
    if crop_bounds_yx is not None and result_ndim == source_layer.ndim:
        return cropped_layer_geometry(source_layer, crop_bounds_yx)

    ndim = int(source_layer.ndim)
    eff_collapsed = collapsed_axis
    if eff_collapsed is not None:
        eff_collapsed = int(eff_collapsed)
        if eff_collapsed < 0:
            eff_collapsed += ndim
    if eff_collapsed is not None and 0 <= eff_collapsed < ndim and result_ndim == ndim - 1:
        keep = [i for i in range(ndim) if i != eff_collapsed]
    elif result_ndim <= ndim:
        keep = list(range(ndim - result_ndim, ndim))
    else:
        keep = list(range(ndim))

    return {
        'scale': tuple(float(source_layer.scale[i]) for i in keep),
        'translate': tuple(float(source_layer.translate[i]) for i in keep),
        'units': tuple(source_layer.units[i] for i in keep),
        'axis_labels': tuple(source_layer.axis_labels[i] for i in keep),
    }


# ---------------------------------------------------------------------------
# Pure Image Processing Algorithms (2D & N-D Stack Safe)
# ---------------------------------------------------------------------------

def _apply_per_plane(arr: np.ndarray, fn) -> np.ndarray:
    """Apply a 2D plane transform across all leading dimensions cleanly."""
    data = np.asarray(arr)
    if data.ndim == 2:
        return fn(data)
    lead_shape = data.shape[:-2]
    first = fn(data[tuple(0 for _ in lead_shape)])
    out = np.empty((*lead_shape, *first.shape), dtype=first.dtype)
    for idx in np.ndindex(lead_shape):
        out[idx] = fn(data[idx])
    return out


def _preserve_dtype(result: np.ndarray, target_dtype: np.dtype) -> np.ndarray:
    dtype = np.dtype(target_dtype)
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return np.clip(np.rint(result), info.min, info.max).astype(dtype)
    return result.astype(dtype, copy=False)


def rolling_ball_background(arr: np.ndarray, radius_px: float = 25.0, light_background: bool = False) -> np.ndarray:
    radius = max(1.0, float(radius_px))
    dtype = np.asarray(arr).dtype

    def _plane(p):
        f = p.astype(np.float64)
        if light_background:
            f = f.max() - f
        if radius > 30.0 and min(f.shape) > 64:
            factor = max(2, int(round(radius / 15.0)))
            small = nd_zoom(f, 1.0 / factor, order=1)
            bg_small = rolling_ball(small, radius=radius / factor)
            bg = nd_zoom(bg_small, (f.shape[0] / bg_small.shape[0], f.shape[1] / bg_small.shape[1]), order=1)
        else:
            bg = rolling_ball(f, radius=radius)
        sub = np.maximum(0.0, f - bg) if np.issubdtype(dtype, np.unsignedinteger) else (f - bg)
        return _preserve_dtype(sub, dtype)

    return _apply_per_plane(arr, _plane)


def roi_background_subtraction(arr: np.ndarray, roi_mask: np.ndarray, stat: str = 'mean', clip_zero: bool = True) -> np.ndarray:
    dtype = np.asarray(arr).dtype
    mask = np.asarray(roi_mask, dtype=bool)

    def _plane(p):
        f = p.astype(np.float64)
        if mask.shape != f.shape or not mask.any():
            return p.copy()
        vals = f[mask]
        fin = vals[np.isfinite(vals)]
        if fin.size == 0:
            return p.copy()
        bg = float(np.median(fin)) if stat == 'median' else float(np.mean(fin))
        res = f - bg
        if clip_zero or np.issubdtype(dtype, np.unsignedinteger):
            res = np.maximum(0.0, res)
        return _preserve_dtype(res, dtype)

    return _apply_per_plane(arr, _plane)


def gaussian_blur_op(arr: np.ndarray, sigma_px: float = 1.2) -> np.ndarray:
    dtype = np.asarray(arr).dtype
    sigma = max(0.0, float(sigma_px))
    return _apply_per_plane(arr, lambda p: _preserve_dtype(gaussian_filter(p.astype(np.float64), sigma=sigma), dtype))


def median_filter_op(arr: np.ndarray, radius_px: int = 2) -> np.ndarray:
    size = max(1, int(round(radius_px)) * 2 + 1)
    return _apply_per_plane(arr, lambda p: median_filter(p, size=size))


def unsharp_mask_op(arr: np.ndarray, radius_px: float = 2.0, amount: float = 1.0) -> np.ndarray:
    dtype = np.asarray(arr).dtype

    def _plane(p):
        f = p.astype(np.float64)
        res = unsharp_mask(f, radius=max(0.1, float(radius_px)), amount=float(amount), preserve_range=True)
        return _preserve_dtype(res, dtype)

    return _apply_per_plane(arr, _plane)


def hot_pixel_removal_op(arr: np.ndarray, threshold_sigma: float = 5.0, size: int = 3) -> np.ndarray:
    k = max(3, int(size))
    if k % 2 == 0:
        k += 1

    def _plane(p):
        f = p.astype(np.float64)
        med = median_filter(f, size=k)
        diff = np.abs(f - med)
        mad = float(np.median(diff))
        sigma = max(1.4826 * mad, float(np.std(diff)) * 0.1, 1e-6)
        outliers = diff > float(threshold_sigma) * sigma
        out = p.copy()
        out[outliers] = _preserve_dtype(med[outliers], p.dtype)
        return out

    return _apply_per_plane(arr, _plane)


def clahe_op(arr: np.ndarray, clip_limit: float = 0.02, kernel_size: int | None = None) -> np.ndarray:
    dtype = np.asarray(arr).dtype

    def _plane(p):
        f = p.astype(np.float64)
        lo, hi = float(np.nanmin(f)), float(np.nanmax(f))
        if hi <= lo:
            return p.copy()
        norm = np.clip((f - lo) / (hi - lo), 0.0, 1.0)
        eq = equalize_adapthist(norm, kernel_size=kernel_size, clip_limit=float(clip_limit))
        return _preserve_dtype(eq * (hi - lo) + lo, dtype)

    return _apply_per_plane(arr, _plane)


def intensity_projection_op(arr: np.ndarray, axis: int = 0, mode: str = 'max') -> np.ndarray:
    data = np.asarray(arr)
    if data.ndim <= 2:
        return data.copy()
    if not 0 <= axis < data.ndim - 2:
        raise ValueError(f'Projection axis {axis} must be a non-spatial axis (< {data.ndim - 2}).')
    m = mode.lower()
    if m == 'max':
        return np.nanmax(data, axis=axis)
    if m == 'min':
        return np.nanmin(data, axis=axis)
    if m == 'mean':
        return _preserve_dtype(np.nanmean(data.astype(np.float64), axis=axis), data.dtype)
    if m == 'median':
        return _preserve_dtype(np.nanmedian(data.astype(np.float64), axis=axis), data.dtype)
    if m == 'std':
        return np.nanstd(data.astype(np.float32), axis=axis)
    if m == 'sum':
        return np.nansum(data.astype(np.float32), axis=axis)
    raise ValueError(f'Unknown projection mode: {mode}')


def transform_image_op(
    arr,
    *,
    mode: str = 'rotate',
    angle_deg: float = 0.0,
    scale_factor: float = 1.0,
    crop_bounds: tuple[int, int, int, int] | None = None,
):
    if mode == 'crop' and crop_bounds is not None:
        return slice_crop_lazy(arr, crop_bounds)
    data = np.asarray(arr)
    dtype = data.dtype
    if mode == 'flip_h':
        return np.flip(data, axis=-1).copy()
    if mode == 'flip_v':
        return np.flip(data, axis=-2).copy()
    if mode == 'scale':
        sf = max(0.05, float(scale_factor))
        return _apply_per_plane(data, lambda p: _preserve_dtype(nd_zoom(p.astype(np.float64), sf, order=1), dtype))
    return _apply_per_plane(
        data, lambda p: _preserve_dtype(nd_rotate(p.astype(np.float64), float(angle_deg), reshape=False, order=1), dtype)
    )


def image_math_op(arr_a: np.ndarray, op: str, arr_b: np.ndarray | None = None, constant: float = 1.0) -> np.ndarray:
    a = np.asarray(arr_a, dtype=np.float32)
    b = np.asarray(arr_b, dtype=np.float32) if arr_b is not None else np.float32(constant)
    op = op.lower()
    if op == 'add':
        return a + b
    if op == 'subtract':
        return a - b
    if op == 'multiply':
        return a * b
    if op in ('divide', 'ratio'):
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.where(np.abs(b) > 1e-12, a / b, np.float32(0.0))
    if op == 'norm_diff':
        with np.errstate(divide='ignore', invalid='ignore'):
            denom = a + b
            return np.where(np.abs(denom) > 1e-12, (a - b) / denom, np.float32(0.0))
    raise ValueError(f'Unsupported math op: {op}')


def drift_correction_op(
    arr: np.ndarray,
    ref_frame: int = 0,
    upsample_factor: int = 10,
    *,
    axis: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Subpixel 2D drift correction along an explicit non-spatial axis (e.g. T in PTZYX)."""
    data = np.asarray(arr)
    if data.ndim < 3:
        return data.copy(), np.zeros((1, 2), dtype=float)
    lead = data.ndim - 2
    if not 0 <= axis < lead:
        raise ValueError(f'Drift correction axis {axis} must be one of the leading stack axes (0..{lead - 1}).')

    # Move target time axis to position 0, operate per remaining outer index (e.g. per P position), then restore
    moved = np.moveaxis(data, axis, 0)
    n_t = moved.shape[0]
    ref_idx = max(0, min(int(ref_frame), n_t - 1))
    out_moved = np.empty_like(moved)
    shifts = np.zeros((n_t, 2), dtype=float)

    ref_vol = moved[ref_idx].astype(np.float64)
    ref_2d = ref_vol.mean(axis=tuple(range(ref_vol.ndim - 2))) if ref_vol.ndim > 2 else ref_vol
    for t in range(n_t):
        frame = moved[t]
        mov_2d = frame.mean(axis=tuple(range(frame.ndim - 2))) if frame.ndim > 2 else frame
        shift_yx, _, _ = phase_cross_correlation(
            ref_2d, mov_2d.astype(np.float64), upsample_factor=upsample_factor, normalization=None,
        )
        shifts[t] = shift_yx
        if frame.ndim == 2:
            shifted = nd_shift(frame.astype(np.float64), shift=shift_yx, order=1, mode='nearest')
            out_moved[t] = _preserve_dtype(shifted, data.dtype)
        else:
            out_moved[t] = _apply_per_plane(frame, lambda p, s=shift_yx: _preserve_dtype(
                nd_shift(p.astype(np.float64), shift=s, order=1, mode='nearest'), data.dtype
            ))
    return np.moveaxis(out_moved, 0, axis), shifts


def multichannel_registration_op(moving: np.ndarray, reference: np.ndarray, upsample_factor: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Spatially align moving channel to reference channel via cross-correlation."""
    mov = np.asarray(moving)
    ref = np.asarray(reference)
    mov_2d = mov[tuple(0 for _ in range(mov.ndim - 2))] if mov.ndim > 2 else mov
    ref_2d = ref[tuple(0 for _ in range(ref.ndim - 2))] if ref.ndim > 2 else ref
    shift_yx, _, _ = phase_cross_correlation(
        ref_2d.astype(np.float64), mov_2d.astype(np.float64),
        upsample_factor=upsample_factor, normalization=None,
    )
    corrected = _apply_per_plane(
        mov, lambda p: _preserve_dtype(nd_shift(p.astype(np.float64), shift=shift_yx, order=1, mode='nearest'), mov.dtype)
    )
    return corrected, np.asarray(shift_yx, dtype=float)


def photobleaching_correction_op(arr: np.ndarray, method: str = 'exponential', *, axis: int = 0) -> np.ndarray:
    """Correct fluorescence photobleaching along an explicit non-spatial axis (e.g. T)."""
    data = np.asarray(arr)
    if data.ndim < 3:
        return data.copy()
    lead = data.ndim - 2
    if not 0 <= axis < lead:
        raise ValueError(f'Photobleaching axis {axis} must be a leading non-spatial axis (0..{lead - 1}).')
    moved = np.moveaxis(data, axis, 0)
    n = moved.shape[0]
    if n < 2:
        return data.copy()
    dtype = data.dtype
    m = method.lower()
    if m == 'histogram':
        ref = moved[0]
        out_m = np.empty_like(moved)
        out_m[0] = ref
        for t in range(1, n):
            out_m[t] = _preserve_dtype(match_histograms(moved[t], ref), dtype)
        return np.moveaxis(out_m, 0, axis)

    means = np.array([float(np.nanmean(moved[t].astype(np.float64))) for t in range(n)], dtype=np.float64)
    if m == 'ratio':
        factors = np.where(means > 1e-12, means[0] / means, 1.0)
    else:
        t_idx = np.arange(n, dtype=np.float64)
        try:
            p0 = [max(1e-3, means[0] - means[-1]), 1.0 / max(n, 2), min(means)]
            popt, _ = curve_fit(lambda x, a, b, c: a * np.exp(-b * x) + c, t_idx, means, p0=p0, maxfev=5000)
            fitted = popt[0] * np.exp(-popt[1] * t_idx) + popt[2]
            factors = np.where(fitted > 1e-12, fitted[0] / fitted, 1.0)
        except Exception:
            factors = np.where(means > 1e-12, means[0] / means, 1.0)

    out_m = np.empty_like(moved)
    for t in range(n):
        out_m[t] = _preserve_dtype(moved[t].astype(np.float64) * factors[t], dtype)
    return np.moveaxis(out_m, 0, axis)


def flatfield_correction_op(arr: np.ndarray, flat_field: np.ndarray | None = None,
                            dark_offset: float = 0.0, smooth_sigma: float = 40.0) -> np.ndarray:
    """Flat-field illumination correction using a reference field or estimated low-frequency field."""
    dtype = np.asarray(arr).dtype

    def _plane(p):
        f = np.maximum(0.0, p.astype(np.float64) - float(dark_offset))
        if flat_field is not None and flat_field.shape == f.shape:
            ff = np.maximum(1e-6, flat_field.astype(np.float64) - float(dark_offset))
        else:
            ff = np.maximum(1e-6, gaussian_filter(f, sigma=max(2.0, float(smooth_sigma))))
        norm_ff = ff / max(float(np.mean(ff)), 1e-6)
        return _preserve_dtype(f / norm_ff, dtype)

    return _apply_per_plane(arr, _plane)


def deconvolve_rl_op(arr: np.ndarray, psf_sigma_px: float = 1.5, iterations: int = 10) -> np.ndarray:
    """2D Richardson-Lucy iterative deconvolution with Gaussian PSF."""
    dtype = np.asarray(arr).dtype
    sigma = max(0.3, float(psf_sigma_px))
    half = max(2, int(math.ceil(3 * sigma)))
    grid = np.arange(-half, half + 1, dtype=np.float64)
    yy, xx = np.meshgrid(grid, grid, indexing='ij')
    psf = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    psf /= psf.sum()

    def _plane(p):
        f = p.astype(np.float64)
        scale = float(np.nanmax(f))
        if scale <= 0:
            return p.copy()
        deconv = richardson_lucy(np.clip(f / scale, 0.0, 1.0), psf, num_iter=max(1, int(iterations)), clip=False)
        return _preserve_dtype(np.maximum(0.0, deconv) * scale, dtype)

    return _apply_per_plane(arr, _plane)


# ---------------------------------------------------------------------------
# Unified Processing Registry & Parameter Runner
# ---------------------------------------------------------------------------

PROCESS_SPECS = {
    'rolling_ball': {
        'title': 'Rolling Ball Background Subtraction',
        'suffix': 'Background Corrected',
        'params': [
            ('radius', 'Ball Radius', 'float', 25.0, 1.0, 500.0, True),
            ('light_bg', 'Light Background', 'bool', False, None, None, False),
        ],
    },
    'roi_background': {
        'title': 'ROI Background Subtraction',
        'suffix': 'ROI Bg Corrected',
        'params': [
            ('stat', 'Statistic', 'choice', 'mean', ('mean', 'median'), None, False),
            ('clip_zero', 'Clip Negative to Zero', 'bool', True, None, None, False),
        ],
    },
    'gaussian': {
        'title': 'Gaussian Blur',
        'suffix': 'Gaussian Blur',
        'params': [
            ('sigma', 'Sigma', 'float', 1.2, 0.1, 100.0, True),
        ],
    },
    'median': {
        'title': 'Median Filter',
        'suffix': 'Median Filter',
        'params': [
            ('radius', 'Radius', 'float', 2.0, 1.0, 50.0, True),
        ],
    },
    'unsharp': {
        'title': 'Unsharp Mask',
        'suffix': 'Unsharp Mask',
        'params': [
            ('radius', 'Radius', 'float', 2.0, 0.2, 50.0, True),
            ('amount', 'Amount', 'float', 1.0, 0.1, 10.0, False),
        ],
    },
    'hot_pixel': {
        'title': 'Hot Pixel Removal',
        'suffix': 'Hot Pixels Removed',
        'params': [
            ('threshold_sigma', 'Outlier Threshold (σ)', 'float', 5.0, 1.0, 30.0, False),
            ('size', 'Neighborhood (px)', 'int', 3, 3, 11, False),
        ],
    },
    'clahe': {
        'title': 'CLAHE Local Contrast Enhancement',
        'suffix': 'CLAHE',
        'params': [
            ('clip_limit', 'Clip Limit', 'float', 0.02, 0.001, 0.5, False),
        ],
    },
    'projection': {
        'title': 'Intensity Projection',
        'suffix': 'Projection',
        'needs_axis': True,
        'params': [
            ('mode', 'Projection Mode', 'choice', 'max', ('max', 'mean', 'min', 'median', 'std', 'sum'), None, False),
        ],
    },
    'transform': {
        'title': 'Transform (Rotate / Flip / Scale)',
        'suffix': 'Transformed',
        'params': [
            ('mode', 'Operation', 'choice', 'rotate', ('rotate', 'flip_h', 'flip_v', 'scale'), None, False),
            ('angle_deg', 'Angle (°)', 'float', 90.0, -360.0, 360.0, False),
            ('scale_factor', 'Scale Factor', 'float', 1.0, 0.1, 8.0, False),
        ],
    },
    'math': {
        'title': 'Image Math & Channel Ratio',
        'suffix': 'Math Result',
        'needs_secondary': True,
        'params': [
            ('op', 'Operation', 'choice', 'ratio', ('ratio', 'add', 'subtract', 'multiply', 'divide', 'norm_diff'), None, False),
            ('constant', 'Constant (if no 2nd channel)', 'float', 1.0, -1e6, 1e6, False),
        ],
    },
    'drift_correction': {
        'title': 'Time-Series Drift Correction',
        'suffix': 'Drift Corrected',
        'needs_axis': True,
        'params': [
            ('ref_frame', 'Reference Frame', 'int', 0, 0, 10000, False),
            ('upsample_factor', 'Subpixel Precision', 'int', 10, 1, 50, False),
        ],
    },
    'channel_registration': {
        'title': 'Multi-Channel Spatial Registration',
        'suffix': 'Registered',
        'needs_secondary': True,
        'params': [
            ('upsample_factor', 'Subpixel Precision', 'int', 10, 1, 50, False),
        ],
    },
    'photobleaching': {
        'title': 'Photobleaching Correction',
        'suffix': 'Bleach Corrected',
        'needs_axis': True,
        'params': [
            ('method', 'Method', 'choice', 'exponential', ('exponential', 'ratio', 'histogram'), None, False),
        ],
    },
    'flatfield': {
        'title': 'Flat-Field Illumination Correction',
        'suffix': 'Flat-Field Corrected',
        'params': [
            ('dark_offset', 'Dark Offset', 'float', 0.0, 0.0, 65535.0, False),
            ('smooth_sigma', 'Illumination Smoothness', 'float', 40.0, 2.0, 300.0, True),
        ],
    },
    'deconvolution': {
        'title': 'Richardson–Lucy Deconvolution',
        'suffix': 'Deconvolved',
        'params': [
            ('psf_sigma', 'PSF Sigma', 'float', 1.5, 0.3, 15.0, True),
            ('iterations', 'Iterations', 'int', 10, 1, 100, False),
        ],
    },
}


def execute_process_operation(
    op_key: str,
    data: np.ndarray,
    params: dict,
    *,
    units: str = 'px',
    pixel_size_um: float | None = None,
    secondary_data: np.ndarray | None = None,
    roi_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Run a registered processing operation on a 2D plane or full stack."""
    def _to_px(val: float) -> float:
        if units == 'µm' and pixel_size_um and pixel_size_um > 0:
            return float(val) / float(pixel_size_um)
        return float(val)

    extra = {}
    if op_key == 'rolling_ball':
        res = rolling_ball_background(data, radius_px=_to_px(params.get('radius', 25.0)),
                                      light_background=bool(params.get('light_bg', False)))
    elif op_key == 'roi_background':
        if roi_mask is None:
            raise ValueError('Select an ROI in ROI Manager for ROI Background Subtraction.')
        res = roi_background_subtraction(data, roi_mask, stat=params.get('stat', 'mean'),
                                         clip_zero=bool(params.get('clip_zero', True)))
    elif op_key == 'gaussian':
        res = gaussian_blur_op(data, sigma_px=_to_px(params.get('sigma', 1.2)))
    elif op_key == 'median':
        res = median_filter_op(data, radius_px=max(1, int(round(_to_px(params.get('radius', 2.0))))))
    elif op_key == 'unsharp':
        res = unsharp_mask_op(data, radius_px=_to_px(params.get('radius', 2.0)), amount=float(params.get('amount', 1.0)))
    elif op_key == 'hot_pixel':
        res = hot_pixel_removal_op(data, threshold_sigma=float(params.get('threshold_sigma', 5.0)),
                                   size=int(params.get('size', 3)))
    elif op_key == 'clahe':
        res = clahe_op(data, clip_limit=float(params.get('clip_limit', 0.02)))
    elif op_key == 'projection':
        ax = int(params.get('axis', 0))
        res = intensity_projection_op(data, axis=ax, mode=params.get('mode', 'max'))
        extra['collapsed_axis'] = ax
    elif op_key == 'transform':
        res = transform_image_op(
            data, mode=params.get('mode', 'rotate'),
            angle_deg=float(params.get('angle_deg', 90.0)),
            scale_factor=float(params.get('scale_factor', 1.0)),
            crop_bounds=params.get('crop_bounds'),
        )
    elif op_key == 'math':
        res = image_math_op(data, op=params.get('op', 'ratio'), arr_b=secondary_data,
                            constant=float(params.get('constant', 1.0)))
    elif op_key == 'drift_correction':
        ax = int(params.get('axis', 0))
        res, shifts = drift_correction_op(
            data, ref_frame=int(params.get('ref_frame', 0)),
            upsample_factor=int(params.get('upsample_factor', 10)),
            axis=ax,
        )
        extra['axis'] = ax
        extra['shifts_yx'] = shifts.tolist()
    elif op_key == 'channel_registration':
        if secondary_data is None:
            raise ValueError('Select a reference channel for Multi-Channel Registration.')
        res, shift_yx = multichannel_registration_op(
            data, secondary_data, upsample_factor=int(params.get('upsample_factor', 10)),
        )
        extra['shift_yx'] = shift_yx.tolist()
    elif op_key == 'photobleaching':
        ax = int(params.get('axis', 0))
        res = photobleaching_correction_op(data, method=params.get('method', 'exponential'), axis=ax)
        extra['axis'] = ax
    elif op_key == 'flatfield':
        res = flatfield_correction_op(data, dark_offset=float(params.get('dark_offset', 0.0)),
                                      smooth_sigma=_to_px(params.get('smooth_sigma', 40.0)))
    elif op_key == 'deconvolution':
        res = deconvolve_rl_op(data, psf_sigma_px=_to_px(params.get('psf_sigma', 1.5)),
                               iterations=int(params.get('iterations', 10)))
    else:
        raise ValueError(f'Unknown processing operation: {op_key}')
    return res, extra


# ---------------------------------------------------------------------------
# Unified Non-Destructive Process Dialog & History Viewer
# ---------------------------------------------------------------------------

class ProcessDialog(QDialog):
    """Unified Process dialog with explicit axis selection and raw-channel protection."""

    preview_requested = Signal(object, np.ndarray)
    preview_cleared = Signal()

    def __init__(self, op_key: str, layers: list, *, roi_mask: np.ndarray | None = None,
                 initial_params: dict | None = None, current_t: int | None = None,
                 current_z: int | None = None, parent=None):
        super().__init__(parent)
        self.op_key = op_key
        self.spec = PROCESS_SPECS[op_key]
        self.layers = list(layers)
        self._roi_mask = roi_mask
        self._current_t = current_t
        self._current_z = current_z
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.timeout.connect(self._emit_preview)

        self.setWindowTitle(self.spec['title'])
        self.resize(420, 390)
        layout = QVBoxLayout(self)
        form = QFormLayout()

        self.source_combo = QComboBox(self)
        for layer in self.layers:
            self.source_combo.addItem(channel_presentation(layer)[0], layer)
        self.source_combo.currentIndexChanged.connect(self._on_source_changed)
        form.addRow('Source', self.source_combo)

        self.secondary_combo = None
        if self.spec.get('needs_secondary'):
            self.secondary_combo = QComboBox(self)
            if op_key == 'math':
                self.secondary_combo.addItem('(Use Constant)', None)
            for layer in self.layers:
                self.secondary_combo.addItem(channel_presentation(layer)[0], layer)
            if len(self.layers) >= 2:
                self.secondary_combo.setCurrentIndex(1 if op_key == 'channel_registration' else 2)
            self.secondary_combo.currentIndexChanged.connect(self._schedule_preview)
            form.addRow('Reference / Ch B', self.secondary_combo)

        # Explicit stack-axis selector (prevents treating P or Z as T during drift/bleach correction!)
        self.axis_combo = None
        if self.spec.get('needs_axis'):
            self.axis_combo = QComboBox(self)
            form.addRow('Process Axis', self.axis_combo)

        self._param_widgets = {}
        has_spatial = False
        init = initial_params or {}
        for pkey, label, ptype, default, lo, hi, spatial in self.spec['params']:
            has_spatial = has_spatial or spatial
            val = init.get(pkey, default)
            if ptype == 'float':
                w = QDoubleSpinBox(self)
                w.setRange(float(lo), float(hi))
                w.setDecimals(3 if hi <= 1.0 else 2)
                w.setSingleStep(0.01 if hi <= 1.0 else 0.5)
                w.setValue(float(val))
                w.valueChanged.connect(self._schedule_preview)
            elif ptype == 'int':
                w = QSpinBox(self)
                w.setRange(int(lo), int(hi))
                w.setValue(int(val))
                w.valueChanged.connect(self._schedule_preview)
            elif ptype == 'bool':
                w = QCheckBox(self)
                w.setChecked(bool(val))
                w.toggled.connect(self._schedule_preview)
            else:
                w = QComboBox(self)
                w.addItems(list(lo))
                w.setCurrentText(str(val))
                w.currentIndexChanged.connect(self._schedule_preview)
            self._param_widgets[pkey] = (ptype, w)
            form.addRow(label, w)

        self.units_combo = QComboBox(self)
        self.units_combo.addItems(('px', 'µm'))
        if has_spatial and self.layers:
            py_um, _ = _layer_pixel_size_um(self.layers[0])
            if py_um:
                self.units_combo.setCurrentText(init.get('_units', 'µm'))
        self.units_combo.setEnabled(has_spatial)
        self.units_combo.currentIndexChanged.connect(self._schedule_preview)
        form.addRow('Units', self.units_combo)
        layout.addLayout(form)

        # Scope radio group
        scope_box = QWidget(self)
        s_layout = QVBoxLayout(scope_box)
        s_layout.setContentsMargins(0, 4, 0, 4)
        s_layout.addWidget(QLabel('Apply to:'))
        self.scope_frame = QRadioButton('Current Frame')
        self.scope_stack = QRadioButton('Entire Stack')
        self.scope_roi = QRadioButton('Selected ROI')
        self.scope_stack.setChecked(True)
        self.scope_roi.setEnabled(self._roi_mask is not None)
        if self.spec.get('needs_axis'):
            self.scope_frame.setEnabled(False)
            self.scope_roi.setEnabled(False)
        for rb in (self.scope_frame, self.scope_stack, self.scope_roi):
            rb.toggled.connect(self._sync_create_new_guard)
            s_layout.addWidget(rb)
        layout.addWidget(scope_box)

        self.live_preview_cb = QCheckBox('Live Preview')
        self.live_preview_cb.setChecked(not self.spec.get('needs_axis'))
        self.live_preview_cb.toggled.connect(self._on_preview_toggled)
        self.create_new_cb = QCheckBox('Create New Layer (preserve raw data)')
        self.create_new_cb.setChecked(True)
        layout.addWidget(self.live_preview_cb)
        layout.addWidget(self.create_new_cb)

        self._axis_warning = QLabel()
        self._axis_warning.setStyleSheet('color: #f59e0b; font-size: 11px;')
        self._axis_warning.setWordWrap(True)
        self._axis_warning.hide()
        layout.addWidget(self._axis_warning)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel | QDialogButtonBox.StandardButton.Apply)
        self.apply_btn = buttons.button(QDialogButtonBox.StandardButton.Apply)
        self.apply_btn.setDefault(True)
        self.apply_btn.clicked.connect(self._accept_checked)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self._on_source_changed()
        if self.axis_combo is not None:
            self.axis_combo.currentIndexChanged.connect(self._sync_create_new_guard)

    def _on_source_changed(self):
        src = self.source_combo.currentData()
        if self.axis_combo is not None and src is not None:
            self.axis_combo.clear()
            lead = max(0, src.ndim - 2)
            t_ax = resolve_time_axis(src.axis_labels, src.ndim)
            if lead == 0:
                self.axis_combo.addItem('(2D image — no stack axis)', None)
            else:
                if self.op_key in ('drift_correction', 'photobleaching') and t_ax is None:
                    self.axis_combo.addItem('-- Select axis explicitly --', None)
                    self._axis_warning.setText('No explicit T axis found. Choose the target stack axis explicitly to avoid processing Z or P by mistake.')
                    self._axis_warning.show()
                else:
                    self._axis_warning.hide()
                for idx in range(lead):
                    lbl = src.axis_labels[idx] if idx < len(src.axis_labels) else f'Axis {idx}'
                    size = src.data.shape[idx] if not src.multiscale else src.data[0].shape[idx]
                    self.axis_combo.addItem(f'{idx}: {lbl} ({size} planes)', idx)
                if t_ax is not None:
                    pos = self.axis_combo.findData(t_ax)
                    if pos >= 0:
                        self.axis_combo.setCurrentIndex(pos)
        self._sync_create_new_guard()
        self._schedule_preview()

    def _sync_create_new_guard(self):
        """Force Create New Layer whenever overwriting would alter shape/ndim or mutate a raw file channel."""
        src = self.source_combo.currentData()
        must_new = False
        if src is not None:
            if getattr(getattr(src, 'source', None), 'path', None):
                must_new = True
            if self.scope_frame.isChecked() and src.ndim > 2:
                must_new = True
            if self.op_key in ('projection', 'transform'):
                must_new = True
        if must_new:
            self.create_new_cb.setChecked(True)
            self.create_new_cb.setEnabled(False)
            self.create_new_cb.setToolTip('Original file channels and shape-changing operations always create a new child layer.')
        else:
            self.create_new_cb.setEnabled(True)
            self.create_new_cb.setToolTip('Uncheck only to overwrite an in-memory derived layer of identical shape.')
        if hasattr(self, 'apply_btn'):
            axis_valid = (self.axis_combo is None) or (self.axis_combo.currentData() is not None)
            self.apply_btn.setEnabled(axis_valid)
            if axis_valid:
                self._axis_warning.hide()

    def _accept_checked(self):
        if self.axis_combo is not None and self.axis_combo.currentData() is None:
            self._axis_warning.setText('Please choose a valid stack axis before applying.')
            self._axis_warning.show()
            return
        self.accept()

    def get_settings(self) -> dict:
        params = {}
        for pkey, (ptype, w) in self._param_widgets.items():
            if ptype in ('float', 'int'):
                params[pkey] = w.value()
            elif ptype == 'bool':
                params[pkey] = w.isChecked()
            else:
                params[pkey] = w.currentText()
        axis_val = int(self.axis_combo.currentData()) if (self.axis_combo is not None and self.axis_combo.currentData() is not None) else None
        if axis_val is not None:
            params['axis'] = axis_val
        scope = 'frame' if self.scope_frame.isChecked() else ('roi' if self.scope_roi.isChecked() else 'stack')
        return {
            'op_key': self.op_key,
            'source_layer': self.source_combo.currentData(),
            'secondary_layer': self.secondary_combo.currentData() if self.secondary_combo is not None else None,
            'params': params,
            'axis': axis_val,
            'units': self.units_combo.currentText(),
            'scope': scope,
            'create_new': self.create_new_cb.isChecked(),
        }

    def _schedule_preview(self):
        if self.live_preview_cb.isChecked():
            self._preview_timer.start(80)

    def _on_preview_toggled(self, checked: bool):
        if checked:
            self._schedule_preview()
        else:
            self._preview_timer.stop()
            self.preview_cleared.emit()

    def _emit_preview(self):
        if not self.live_preview_cb.isChecked() or not self.layers:
            return
        cfg = self.get_settings()
        src = cfg['source_layer']
        if src is None:
            return
        try:
            plane = extract_2d_plane(src, t_index=self._current_t, z_index=self._current_z)
            sec = None
            if cfg['secondary_layer'] is not None:
                sec = extract_2d_plane(cfg['secondary_layer'], t_index=self._current_t, z_index=self._current_z)
            py_um, _ = _layer_pixel_size_um(src)
            preview, _ = execute_process_operation(
                self.op_key, plane, cfg['params'],
                units=cfg['units'], pixel_size_um=py_um,
                secondary_data=sec, roi_mask=self._roi_mask,
            )
            if preview.ndim == 2:
                self.preview_requested.emit(src, preview)
        except Exception:
            pass

    def done(self, result):
        self._preview_timer.stop()
        self.preview_cleared.emit()
        super().done(result)


class ProcessingHistoryDialog(QDialog):
    """Inspect processing provenance of a derived child layer and optionally re-run."""

    rerun_requested = Signal(dict)

    def __init__(self, layer_name: str, history: list[dict], parent=None):
        super().__init__(parent)
        self.setWindowTitle(f'Processing History — {layer_name}')
        self.resize(620, 320)
        self._history = list(history)
        layout = QVBoxLayout(self)

        tbl = QTableWidget(len(history), 4, self)
        tbl.setHorizontalHeaderLabels(('Timestamp', 'Operation', 'Source', 'Parameters'))
        tbl.verticalHeader().hide()
        tbl.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        for r, entry in enumerate(history):
            tbl.setItem(r, 0, QTableWidgetItem(str(entry.get('timestamp', ''))))
            tbl.setItem(r, 1, QTableWidgetItem(str(entry.get('title', entry.get('op_key', '')))))
            tbl.setItem(r, 2, QTableWidgetItem(str(entry.get('source_name', ''))))
            tbl.setItem(r, 3, QTableWidgetItem(str(entry.get('params', {}))))
        layout.addWidget(tbl, 1)

        btns = QHBoxLayout()
        if history:
            rerun = QPushButton('Modify Parameters & Re-run…')
            rerun.clicked.connect(self._rerun_last)
            btns.addWidget(rerun)
        btns.addStretch(1)
        close = QPushButton('Close')
        close.clicked.connect(self.accept)
        btns.addWidget(close)
        layout.addLayout(btns)

    def _rerun_last(self):
        if self._history:
            self.rerun_requested.emit(self._history[-1])
            self.accept()


def build_history_entry(op_key: str, source_name: str, params: dict, units: str, scope: str, extra: dict | None = None) -> dict:
    return {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'op_key': op_key,
        'title': PROCESS_SPECS.get(op_key, {}).get('title', op_key),
        'source_name': source_name,
        'params': dict(params),
        'units': units,
        'scope': scope,
        'extra': dict(extra or {}),
    }
