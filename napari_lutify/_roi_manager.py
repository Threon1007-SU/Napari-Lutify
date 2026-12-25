"""ROI Manager, reactive boolean/morphological operations, and quantitative measurement engine."""

from __future__ import annotations

import base64
import csv
import io
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from qtpy.QtCore import QSignalBlocker, Qt, Signal
from qtpy.QtGui import QColor, QIcon, QPixmap
from qtpy.QtWidgets import (
    QAbstractItemView, QCheckBox, QColorDialog, QComboBox, QDialog, QDialogButtonBox,
    QDoubleSpinBox, QFileDialog, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout,
    QHeaderView, QInputDialog, QLabel, QMenu, QMessageBox, QPushButton, QTableWidget,
    QTableWidgetItem, QToolButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)
from scipy.ndimage import distance_transform_edt
from scipy.stats import pearsonr
from skimage.draw import polygon as draw_polygon
from skimage.measure import find_contours, label as cc_label, regionprops


DEFAULT_ROI_GROUPS = ('Whole Cell', 'Crystal', 'Cytoplasm', 'Nucleus', 'Background', 'Custom')
ROI_PALETTE = (
    '#22c55e', '#f97316', '#38bdf8', '#e879f9', '#facc15',
    '#fb7185', '#2dd4bf', '#a78bfa', '#84cc16', '#f43f5e',
)
BOOLEAN_OPS = ('union', 'intersection', 'subtract', 'xor', 'expand', 'shrink', 'ring', 'invert')


@dataclass
class SetMeasurementsConfig:
    """ImageJ-style configurable quantitative measurement metrics."""
    # Geometry
    area: bool = True
    perimeter: bool = True
    length: bool = True
    # Intensity
    mean: bool = True
    min_val: bool = True
    max_val: bool = True
    median: bool = False
    # Statistics
    sd: bool = True
    variance: bool = False
    cv: bool = False
    # Total
    integrated_density: bool = True
    # Morphology
    circularity: bool = False
    solidity: bool = False
    aspect_ratio: bool = False
    # Dimensions
    feret_diameter: bool = False
    major_axis: bool = False
    minor_axis: bool = False
    # Position
    centroid: bool = False
    center_of_mass: bool = False
    # Multichannel
    channel_ratio: bool = False
    channel_correlation: bool = False

    def to_dict(self) -> dict[str, bool]:
        return {k: bool(getattr(self, k)) for k in self.__dataclass_fields__}

    @classmethod
    def from_dict(cls, data: dict) -> 'SetMeasurementsConfig':
        valid = {k: bool(data[k]) for k in cls.__dataclass_fields__ if k in data}
        return cls(**valid)


@dataclass
class ROIRecord:
    roi_id: str
    name: str
    group: str = 'Whole Cell'
    color: str = '#22c55e'
    visible: bool = True
    locked: bool = False
    geometry_type: str = 'polygon'   # 'polygon' | 'rectangle' | 'ellipse' | 'line' | 'polyline' | 'mask'
    points: np.ndarray | None = None  # (N, 2) YX pixel coordinates
    mask: np.ndarray | None = None    # (H, W) bool array for exact boolean/morphological ROIs
    contours: list[np.ndarray] = field(default_factory=list)
    image_shape: tuple[int, int] | None = None
    scene_key: object = None
    # Reactive derived ROI definition
    derived_op: str | None = None
    source_ids: tuple[str, ...] = ()
    param_value: float = 0.0
    param_unit: str = 'um'

    def to_mask(self, shape: tuple[int, int] | None = None) -> np.ndarray:
        """Rasterize ROI into a 2D boolean mask of the requested (H, W) shape."""
        target = shape or self.image_shape
        if self.mask is not None:
            if target is None or self.mask.shape == tuple(target):
                return self.mask.astype(bool, copy=False)
            out = np.zeros(target, dtype=bool)
            h = min(target[0], self.mask.shape[0])
            w = min(target[1], self.mask.shape[1])
            out[:h, :w] = self.mask[:h, :w]
            return out
        if target is None:
            if self.points is not None and len(self.points):
                h = int(np.ceil(self.points[:, 0].max())) + 2
                w = int(np.ceil(self.points[:, 1].max())) + 2
                target = (max(2, h), max(2, w))
            else:
                return np.zeros((1, 1), dtype=bool)
        mask = np.zeros(target, dtype=bool)
        if self.points is None or len(self.points) < 3:
            return mask
        pts = np.asarray(self.points, dtype=float)
        rr, cc = draw_polygon(pts[:, 0], pts[:, 1], shape=target)
        mask[rr, cc] = True
        return mask

    def display_contours(self) -> list[np.ndarray]:
        """Return one or more (N, 2) YX polylines for rendering this ROI."""
        if self.contours:
            return self.contours
        if self.points is not None and len(self.points) >= 2:
            return [np.asarray(self.points, dtype=float)]
        if self.mask is not None and self.mask.any():
            return mask_to_contours(self.mask)
        return []

    def to_dict(self) -> dict:
        encoded_mask = None
        if self.mask is not None:
            buf = io.BytesIO()
            np.savez_compressed(buf, mask=self.mask.astype(np.uint8))
            encoded_mask = base64.b64encode(buf.getvalue()).decode('ascii')
        return {
            'roi_id': self.roi_id,
            'name': self.name,
            'group': self.group,
            'color': self.color,
            'visible': self.visible,
            'locked': self.locked,
            'geometry_type': self.geometry_type,
            'points': self.points.tolist() if self.points is not None else None,
            'mask_npz_b64': encoded_mask,
            'image_shape': list(self.image_shape) if self.image_shape is not None else None,
            'derived_op': self.derived_op,
            'source_ids': list(self.source_ids),
            'param_value': self.param_value,
            'param_unit': self.param_unit,
        }

    @classmethod
    def from_dict(cls, data: dict, scene_key=None) -> 'ROIRecord':
        pts = np.asarray(data['points'], dtype=float) if data.get('points') is not None else None
        mask = None
        if data.get('mask_npz_b64'):
            raw = base64.b64decode(data['mask_npz_b64'])
            with np.load(io.BytesIO(raw)) as npz:
                mask = npz['mask'].astype(bool)
        shape = tuple(int(v) for v in data['image_shape']) if data.get('image_shape') else (mask.shape if mask is not None else None)
        contours = mask_to_contours(mask) if mask is not None else []
        return cls(
            roi_id=str(data['roi_id']),
            name=str(data['name']),
            group=str(data.get('group', 'Whole Cell')),
            color=str(data.get('color', ROI_PALETTE[0])),
            visible=bool(data.get('visible', True)),
            locked=bool(data.get('locked', False)),
            geometry_type=str(data.get('geometry_type', 'polygon')),
            points=pts,
            mask=mask,
            contours=contours,
            image_shape=shape,
            scene_key=scene_key,
            derived_op=data.get('derived_op'),
            source_ids=tuple(data.get('source_ids') or ()),
            param_value=float(data.get('param_value', 0.0)),
            param_unit=str(data.get('param_unit', 'um')),
        )


def mask_to_contours(mask: np.ndarray) -> list[np.ndarray]:
    """Extract clean YX contour polylines from a 2D boolean mask (supporting holes/lobes)."""
    if mask is None or not np.any(mask):
        return []
    padded = np.pad(mask.astype(np.uint8), 1, mode='constant', constant_values=0)
    raw = find_contours(padded, 0.5)
    result = []
    for c in raw:
        pts = c - 1.0
        if len(pts) >= 3:
            result.append(pts)
    return result


def compute_boolean_mask(
    op: str,
    masks: list[np.ndarray],
    shape: tuple[int, int],
    *,
    distance: float = 0.0,
    unit: str = 'um',
    pixel_size_um: tuple[float | None, float | None] = (None, None),
) -> np.ndarray:
    """Compute exact boolean or physical-distance morphological mask."""
    if not masks:
        return np.zeros(shape, dtype=bool)
    op = op.lower()
    if op == 'union':
        return np.logical_or.reduce(masks)
    if op == 'intersection':
        return np.logical_and.reduce(masks)
    if op == 'subtract':
        if len(masks) == 1:
            return masks[0].copy()
        return masks[0] & ~np.logical_or.reduce(masks[1:])
    if op == 'xor':
        return np.logical_xor.reduce(masks)
    if op == 'invert':
        return ~masks[0]

    # Distance-based morphological ops: expand, shrink, ring
    py, px = pixel_size_um
    if unit == 'um' and py and px and py > 0 and px > 0:
        sampling = (float(py), float(px))
    else:
        sampling = (1.0, 1.0)
    dist = max(0.0, float(distance))
    base = masks[0].astype(bool)
    if op == 'expand':
        if dist <= 0 or not base.any():
            return base.copy()
        edt = distance_transform_edt(~base, sampling=sampling)
        return edt <= dist
    if op == 'shrink':
        if dist <= 0 or not base.any():
            return base.copy()
        # Pad with False so mask touching image border shrinks properly
        padded = np.pad(base, 1, mode='constant', constant_values=False)
        edt = distance_transform_edt(padded, sampling=sampling)[1:-1, 1:-1]
        return base & (edt > dist)
    if op == 'ring':
        if dist <= 0 or not base.any():
            return np.zeros(shape, dtype=bool)
        edt = distance_transform_edt(~base, sampling=sampling)
        return (edt > 0) & (edt <= dist)
    raise ValueError(f'Unsupported ROI boolean operation: {op}')


def _polyline_length(points: np.ndarray, pixel_size_um: tuple[float | None, float | None]) -> tuple[float, str]:
    diffs = np.diff(np.asarray(points, dtype=float), axis=0)
    if len(diffs) == 0:
        return 0.0, 'px'
    py, px = pixel_size_um
    if py and px and py > 0 and px > 0:
        scaled = diffs * np.array([py, px])
        return float(np.linalg.norm(scaled, axis=1).sum()), 'µm'
    return float(np.linalg.norm(diffs, axis=1).sum()), 'px'


def compute_physical_region_morphology(
    mask: np.ndarray,
    pixel_size_um: tuple[float | None, float | None] = (None, None),
) -> dict:
    """Compute physical-space morphology for a binary 2D region, handling anisotropic (py, px) pixels (Item 10)."""
    m = np.asarray(mask, dtype=bool)
    n_px = int(m.sum())
    py, px = pixel_size_um
    calibrated = bool(py and px and py > 0 and px > 0)
    sy = float(py) if calibrated else 1.0
    sx = float(px) if calibrated else 1.0
    px_area = sy * sx
    area = n_px * px_area
    if n_px == 0:
        return {
            'n_pixels': 0, 'area': 0.0, 'perimeter': 0.0, 'circularity': 0.0,
            'solidity': 0.0, 'major_axis': 0.0, 'minor_axis': 0.0,
            'aspect_ratio': float('nan'), 'feret': 0.0,
            'centroid_y_px': float('nan'), 'centroid_x_px': float('nan'),
            'centroid_y': float('nan'), 'centroid_x': float('nan'),
            'calibrated': calibrated, 'px_area': px_area,
        }

    # Crop tightly around mask for fast contour & hull geometry
    yy, xx = np.nonzero(m)
    cy_px = float(yy.mean())
    cx_px = float(xx.mean())
    y0, y1 = int(yy.min()), int(yy.max()) + 1
    x0, x1 = int(xx.min()), int(xx.max()) + 1
    sub = m[y0:y1, x0:x1]
    props = regionprops(sub.astype(np.uint8))
    rp = props[0] if props else None
    solidity = float(rp.solidity) if rp is not None else 1.0

    # Physical inertia tensor (exact for isotropic AND anisotropic pixels!)
    dy = (yy - cy_px) * sy
    dx = (xx - cx_px) * sx
    cov_yy = float(np.mean(dy * dy)) + (sy * sy) / 12.0
    cov_xx = float(np.mean(dx * dx)) + (sx * sx) / 12.0
    cov_yx = float(np.mean(dy * dx))
    tr = cov_yy + cov_xx
    disc = math.sqrt(max(0.0, (cov_yy - cov_xx) ** 2 + 4.0 * cov_yx * cov_yx))
    lam1 = max(0.0, 0.5 * (tr + disc))
    lam2 = max(0.0, 0.5 * (tr - disc))
    major = 4.0 * math.sqrt(lam1)
    minor = 4.0 * math.sqrt(lam2)
    aspect_ratio = (major / minor) if minor > 1e-12 else float('nan')

    # Physical perimeter & Feret diameter from scaled marching-squares contours
    anisotropic = calibrated and not math.isclose(sy, sx, rel_tol=1e-4)
    if not anisotropic and rp is not None:
        perim = float(rp.perimeter) * sx
        feret = float(rp.feret_diameter_max) * sx
    else:
        padded = np.pad(sub.astype(np.uint8), 1, mode='constant', constant_values=0)
        contours = find_contours(padded, 0.5)
        perim = 0.0
        all_pts = []
        for c in contours:
            if len(c) >= 2:
                scaled = c * np.array([sy, sx], dtype=float)
                diffs = np.diff(scaled, axis=0)
                perim += float(np.linalg.norm(diffs, axis=1).sum())
                all_pts.append(scaled)
        if all_pts:
            pts = np.vstack(all_pts)
            # Subsample hull vertices if very large
            try:
                from scipy.spatial import ConvexHull
                if len(pts) >= 3:
                    hull = ConvexHull(pts)
                    v = pts[hull.vertices]
                else:
                    v = pts
            except Exception:
                v = pts[::max(1, len(pts) // 256)]
            dmat = v[:, None, :] - v[None, :, :]
            feret = float(np.sqrt(np.max(np.sum(dmat * dmat, axis=-1)))) if len(v) >= 2 else max(sy, sx)
        else:
            perim = 2.0 * (sy + sx)
            feret = math.hypot(sy, sx)

    circularity = min(1.0, (4.0 * math.pi * area / (perim ** 2))) if perim > 0 else 0.0
    return {
        'n_pixels': n_px,
        'area': area,
        'perimeter': perim,
        'circularity': circularity,
        'solidity': solidity,
        'major_axis': major,
        'minor_axis': minor,
        'aspect_ratio': aspect_ratio,
        'feret': feret,
        'centroid_y_px': cy_px,
        'centroid_x_px': cx_px,
        'centroid_y': cy_px * sy,
        'centroid_x': cx_px * sx,
        'calibrated': calibrated,
        'px_area': px_area,
    }


def measure_roi_on_planes(
    roi: ROIRecord,
    channel_planes: list[tuple[str, np.ndarray]],
    *,
    pixel_size_um: tuple[float | None, float | None] = (None, None),
    config: SetMeasurementsConfig | None = None,
) -> list[dict]:
    """Measure all selected parameters for one ROI across all supplied channel 2D planes."""
    cfg = config or SetMeasurementsConfig()
    if not channel_planes:
        return []
    ref_shape = channel_planes[0][1].shape[:2]
    py, px = pixel_size_um
    calibrated = bool(py and px and py > 0 and px > 0)
    px_area = (py * px) if calibrated else 1.0
    area_unit = 'µm²' if calibrated else 'px²'
    len_unit = 'µm' if calibrated else 'px'

    is_line = roi.geometry_type in ('line', 'polyline')
    mask = None if is_line else roi.to_mask(ref_shape)

    # Precompute physical-space geometric/morphological properties once (Item 10)
    geom = {}
    if is_line and roi.points is not None:
        length_val, l_unit = _polyline_length(roi.points, pixel_size_um)
        if cfg.length:
            geom[f'Length ({l_unit})'] = length_val
    elif mask is not None and mask.any():
        morph = compute_physical_region_morphology(mask, pixel_size_um)
        geom['N Pixels'] = morph['n_pixels']
        if cfg.area:
            geom[f'Area ({area_unit})'] = morph['area']
        if cfg.perimeter:
            geom[f'Perimeter ({len_unit})'] = morph['perimeter']
        if cfg.circularity:
            geom['Circularity'] = morph['circularity']
        if cfg.solidity:
            geom['Solidity'] = morph['solidity']
        if cfg.aspect_ratio:
            geom['Aspect Ratio'] = morph['aspect_ratio']
        if cfg.feret_diameter:
            geom[f'Feret ({len_unit})'] = morph['feret']
        if cfg.major_axis:
            geom[f'Major Axis ({len_unit})'] = morph['major_axis']
        if cfg.minor_axis:
            geom[f'Minor Axis ({len_unit})'] = morph['minor_axis']
        if cfg.centroid:
            geom[f'Centroid X ({len_unit})'] = morph['centroid_x']
            geom[f'Centroid Y ({len_unit})'] = morph['centroid_y']

    # Collect per-channel intensity vectors
    channel_vectors = {}
    rows = []
    for ch_name, plane in channel_planes:
        arr = np.asarray(plane, dtype=np.float64)
        if arr.ndim == 3:
            arr = arr[..., :3].mean(axis=-1)
        if is_line and roi.points is not None and len(roi.points) >= 2:
            from scipy.ndimage import map_coordinates
            pts = np.asarray(roi.points, dtype=float)
            segs = []
            for a, b in zip(pts[:-1], pts[1:]):
                steps = max(2, int(math.ceil(np.linalg.norm(b - a))) + 1)
                t = np.linspace(0, 1, steps)
                coords = a + t[:, None] * (b - a)
                vals = map_coordinates(arr, coords.T, order=1, mode='nearest')
                segs.append(vals)
            values = np.concatenate(segs) if segs else np.empty(0, dtype=np.float64)
            yy = xx = None
        elif mask is not None and mask.any():
            yy, xx = np.nonzero(mask)
            values = arr[yy, xx]
        else:
            yy = xx = None
            values = np.empty(0, dtype=np.float64)

        finite = values[np.isfinite(values)]
        channel_vectors[ch_name] = values
        row = {'ROI': roi.name, 'Group': roi.group, 'Channel': ch_name, **geom}
        if finite.size > 0:
            mean_v = float(finite.mean())
            sd_v = float(finite.std())
            if cfg.mean:
                row['Mean'] = mean_v
            if cfg.min_val:
                row['Min'] = float(finite.min())
            if cfg.max_val:
                row['Max'] = float(finite.max())
            if cfg.median:
                row['Median'] = float(np.median(finite))
            if cfg.sd:
                row['SD'] = sd_v
            if cfg.variance:
                row['Variance'] = float(finite.var())
            if cfg.cv:
                row['CV'] = (sd_v / mean_v) if mean_v != 0 else float('nan')
            if cfg.integrated_density:
                row['RawIntDen'] = float(finite.sum())
                row['IntDen'] = mean_v * (finite.size * px_area)
            if cfg.center_of_mass and yy is not None and finite.sum() != 0:
                w = np.clip(values, 0, None)
                wsum = float(w.sum())
                if wsum > 0:
                    xm = float((xx * w).sum() / wsum) * (px if calibrated else 1.0)
                    ym = float((yy * w).sum() / wsum) * (py if calibrated else 1.0)
                    row[f'XM ({len_unit})'] = xm
                    row[f'YM ({len_unit})'] = ym
        rows.append(row)

    # Multichannel ratio & Pearson correlation (between pairs of channels)
    if len(channel_planes) >= 2 and (cfg.channel_ratio or cfg.channel_correlation):
        names = [name for name, _ in channel_planes]
        first_name = names[0]
        v0 = channel_vectors[first_name]
        m0 = float(np.nanmean(v0)) if v0.size else float('nan')
        for idx, ch_name in enumerate(names[1:], start=1):
            vi = channel_vectors[ch_name]
            mi = float(np.nanmean(vi)) if vi.size else float('nan')
            if cfg.channel_ratio:
                ratio = (m0 / mi) if (np.isfinite(m0) and np.isfinite(mi) and mi != 0) else float('nan')
                rows[0][f'Ratio ({first_name}/{ch_name})'] = ratio
                rows[idx][f'Ratio ({ch_name}/{first_name})'] = (mi / m0) if (np.isfinite(m0) and np.isfinite(mi) and m0 != 0) else float('nan')
            if cfg.channel_correlation:
                valid = np.isfinite(v0) & np.isfinite(vi)
                if valid.sum() >= 3 and np.std(v0[valid]) > 0 and np.std(vi[valid]) > 0:
                    r, _ = pearsonr(v0[valid], vi[valid])
                    rows[0][f'Pearson ({first_name},{ch_name})'] = float(r)
                    rows[idx][f'Pearson ({first_name},{ch_name})'] = float(r)
    return rows


def export_measurement_rows(path: str | Path, rows: list[dict]):
    """Export quantitative ROI measurement rows to CSV or Excel (.xlsx)."""
    path = Path(path)
    if not rows:
        return
    headers = []
    for row in rows:
        for k in row:
            if k not in headers:
                headers.append(k)
    if path.suffix.lower() == '.xlsx':
        import openpyxl
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = 'ROI Measurements'
        ws.append(headers)
        for row in rows:
            ws.append([row.get(h, '') for h in headers])
        wb.save(path)
    else:
        with open(path, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=headers, extrasaction='ignore')
            writer.writeheader()
            for row in rows:
                writer.writerow({k: ('' if (isinstance(v, float) and not math.isfinite(v)) else v) for k, v in row.items()})


class ROIManagerModel:
    """In-memory reactive ROI repository supporting derived boolean ROIs & auto-updates."""

    def __init__(self):
        self.rois: list[ROIRecord] = []
        self._counter = 0
        self.config = SetMeasurementsConfig()

    def _next_id(self) -> str:
        self._counter += 1
        return f'roi_{self._counter:04d}'

    def _next_color(self) -> str:
        return ROI_PALETTE[len(self.rois) % len(ROI_PALETTE)]

    def get(self, roi_id: str) -> ROIRecord | None:
        return next((r for r in self.rois if r.roi_id == roi_id), None)

    def rois_for_scene(self, scene_key) -> list[ROIRecord]:
        return [r for r in self.rois if r.scene_key == scene_key]

    def add_roi(
        self,
        *,
        name: str | None = None,
        group: str = 'Whole Cell',
        color: str | None = None,
        geometry_type: str = 'polygon',
        points: np.ndarray | None = None,
        mask: np.ndarray | None = None,
        image_shape: tuple[int, int] | None = None,
        scene_key=None,
        derived_op: str | None = None,
        source_ids: tuple[str, ...] = (),
        param_value: float = 0.0,
        param_unit: str = 'um',
    ) -> ROIRecord:
        roi_id = self._next_id()
        if not name:
            name = f'ROI {len(self.rois) + 1:02d}'
        pts = np.asarray(points, dtype=float).copy() if points is not None else None
        msk = mask.astype(bool, copy=True) if mask is not None else None
        contours = mask_to_contours(msk) if msk is not None else []
        rec = ROIRecord(
            roi_id=roi_id,
            name=name,
            group=group,
            color=color or self._next_color(),
            geometry_type=geometry_type,
            points=pts,
            mask=msk,
            contours=contours,
            image_shape=image_shape or (msk.shape if msk is not None else None),
            scene_key=scene_key,
            derived_op=derived_op,
            source_ids=tuple(source_ids),
            param_value=float(param_value),
            param_unit=param_unit,
        )
        self.rois.append(rec)
        return rec

    def create_derived_roi(
        self,
        op: str,
        source_ids: list[str],
        shape: tuple[int, int],
        *,
        name: str | None = None,
        group: str = 'Derived',
        distance: float = 0.0,
        unit: str = 'um',
        pixel_size_um: tuple[float | None, float | None] = (None, None),
        scene_key=None,
    ) -> ROIRecord:
        sources = [self.get(sid) for sid in source_ids]
        sources = [s for s in sources if s is not None]
        if not sources:
            raise ValueError('No valid source ROIs specified.')
        masks = [s.to_mask(shape) for s in sources]
        result_mask = compute_boolean_mask(op, masks, shape, distance=distance, unit=unit, pixel_size_um=pixel_size_um)
        if not name:
            src_names = ' & '.join(s.name for s in sources[:2])
            if op in ('expand', 'shrink', 'ring'):
                u_lbl = 'µm' if unit == 'um' else 'px'
                name = f'{sources[0].name} {op.title()} ({distance:g} {u_lbl})'
            elif op == 'subtract' and len(sources) >= 2:
                name = f'{sources[0].name} \\ {sources[1].name}'
            else:
                name = f'{op.title()}({src_names})'
        return self.add_roi(
            name=name,
            group=group,
            geometry_type='mask',
            mask=result_mask,
            image_shape=shape,
            scene_key=scene_key if scene_key is not None else sources[0].scene_key,
            derived_op=op,
            source_ids=tuple(s.roi_id for s in sources),
            param_value=distance,
            param_unit=unit,
        )

    def update_roi_geometry(
        self,
        roi_id: str,
        *,
        points: np.ndarray | None = None,
        mask: np.ndarray | None = None,
        pixel_size_um: tuple[float | None, float | None] = (None, None),
    ) -> list[str]:
        """Update a source ROI's geometry and cascade-recompute all dependent derived ROIs."""
        target = self.get(roi_id)
        if target is None or target.locked:
            return []
        if points is not None:
            target.points = np.asarray(points, dtype=float).copy()
            target.mask = None
            target.contours = []
        if mask is not None:
            target.mask = mask.astype(bool, copy=True)
            target.contours = mask_to_contours(target.mask)
            target.image_shape = target.mask.shape
        updated = [roi_id]
        # Iterative propagation (supports chained derived ROIs without infinite cycles)
        changed = {roi_id}
        for _ in range(len(self.rois) + 1):
            next_changed = set()
            for roi in self.rois:
                if roi.derived_op and any(sid in changed for sid in roi.source_ids):
                    srcs = [self.get(sid) for sid in roi.source_ids]
                    if all(s is not None for s in srcs):
                        shape = roi.image_shape or srcs[0].image_shape
                        if shape is not None:
                            masks = [s.to_mask(shape) for s in srcs]
                            roi.mask = compute_boolean_mask(
                                roi.derived_op, masks, shape,
                                distance=roi.param_value, unit=roi.param_unit,
                                pixel_size_um=pixel_size_um,
                            )
                            roi.contours = mask_to_contours(roi.mask)
                            next_changed.add(roi.roi_id)
                            if roi.roi_id not in updated:
                                updated.append(roi.roi_id)
            if not next_changed:
                break
            changed = next_changed
        return updated

    def remove_rois(self, roi_ids: list[str]):
        remove_set = set(roi_ids)
        self.rois = [r for r in self.rois if r.roi_id not in remove_set or r.locked]

    def duplicate_rois(self, roi_ids: list[str], *, target_scene_key=None) -> list[ROIRecord]:
        created = []
        for sid in roi_ids:
            src = self.get(sid)
            if src is None:
                continue
            dup = self.add_roi(
                name=f'{src.name} copy' if target_scene_key is None else src.name,
                group=src.group,
                color=src.color,
                geometry_type=src.geometry_type,
                points=src.points,
                mask=src.mask,
                image_shape=src.image_shape,
                scene_key=target_scene_key if target_scene_key is not None else src.scene_key,
            )
            created.append(dup)
        return created

    def save_json(self, path: str | Path, scene_key=None):
        items = self.rois_for_scene(scene_key) if scene_key is not None else self.rois
        payload = {
            'version': 1,
            'measurements_config': self.config.to_dict(),
            'rois': [r.to_dict() for r in items],
        }
        Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')

    def load_json(self, path: str | Path, scene_key=None) -> list[ROIRecord]:
        payload = json.loads(Path(path).read_text(encoding='utf-8'))
        if 'measurements_config' in payload:
            self.config = SetMeasurementsConfig.from_dict(payload['measurements_config'])
        loaded = []
        id_map = {}
        for entry in payload.get('rois', []):
            rec = ROIRecord.from_dict(entry, scene_key=scene_key)
            old_id = rec.roi_id
            if self.get(old_id) is not None:
                rec.roi_id = self._next_id()
            id_map[old_id] = rec.roi_id
            self.rois.append(rec)
            loaded.append(rec)
        for rec in loaded:
            if rec.source_ids:
                rec.source_ids = tuple(id_map.get(s, s) for s in rec.source_ids)
        return loaded


def rois_to_labels_array(rois: list[ROIRecord], shape: tuple[int, int]) -> np.ndarray:
    """Convert a list of ROIs into an integer label image (1..N)."""
    out = np.zeros(shape, dtype=np.int32)
    for idx, roi in enumerate(rois, start=1):
        mask = roi.to_mask(shape)
        out[mask] = idx
    return out


def labels_array_to_rois(labels_2d: np.ndarray, model: ROIManagerModel, *, scene_key=None, group: str = 'Segmented') -> list[ROIRecord]:
    """Import every unique non-zero integer object from a 2D Labels array into ROI Manager."""
    arr = np.asarray(labels_2d)
    created = []
    for label_id in np.unique(arr):
        if label_id == 0:
            continue
        mask = arr == label_id
        if not mask.any():
            continue
        rec = model.add_roi(
            name=f'Object {int(label_id)}',
            group=group,
            geometry_type='mask',
            mask=mask,
            image_shape=arr.shape[:2],
            scene_key=scene_key,
        )
        created.append(rec)
    return created


def shapes_data_to_rois(shapes_layer, model: ROIManagerModel, *, scene_key=None, image_shape=None, group: str = 'Shapes') -> list[ROIRecord]:
    """Import shapes from a napari Shapes layer into ROI Manager."""
    created = []
    for idx, (coords, stype) in enumerate(zip(shapes_layer.data, shapes_layer.shape_type), start=1):
        pts = np.asarray(coords, dtype=float)
        if pts.ndim != 2 or pts.shape[1] < 2:
            continue
        pts_2d = pts[:, -2:]
        gtype = 'line' if stype == 'line' else ('polyline' if stype == 'path' else ('ellipse' if stype == 'ellipse' else ('rectangle' if stype == 'rectangle' else 'polygon')))
        if stype == 'ellipse' and len(pts_2d) == 4:
            center = pts_2d.mean(axis=0)
            ry = abs(pts_2d[:, 0].max() - pts_2d[:, 0].min()) / 2.0
            rx = abs(pts_2d[:, 1].max() - pts_2d[:, 1].min()) / 2.0
            theta = np.linspace(0, 2 * np.pi, 48, endpoint=False)
            pts_2d = np.column_stack([center[0] + ry * np.sin(theta), center[1] + rx * np.cos(theta)])
        rec = model.add_roi(
            name=f'{shapes_layer.name} {idx}',
            group=group,
            geometry_type=gtype,
            points=pts_2d,
            image_shape=image_shape,
            scene_key=scene_key,
        )
        created.append(rec)
    return created


# ---------------------------------------------------------------------------
# Dialogs: Set Measurements, Boolean Operation, Measurement Table
# ---------------------------------------------------------------------------

class SetMeasurementsDialog(QDialog):
    """ImageJ-style Set Measurements dialog (Section III.3)."""

    _SECTIONS = (
        ('Geometry', (('area', 'Area'), ('perimeter', 'Perimeter'), ('length', 'Length'))),
        ('Intensity', (('mean', 'Mean'), ('min_val', 'Min'), ('max_val', 'Max'), ('median', 'Median'))),
        ('Statistics', (('sd', 'SD'), ('variance', 'Variance'), ('cv', 'CV (Coefficient of Variation)'))),
        ('Total', (('integrated_density', 'Integrated Density (IntDen / RawIntDen)'),)),
        ('Morphology', (('circularity', 'Circularity'), ('solidity', 'Solidity'), ('aspect_ratio', 'Aspect Ratio'))),
        ('Dimensions', (('feret_diameter', 'Feret Diameter'), ('major_axis', 'Major Axis'), ('minor_axis', 'Minor Axis'))),
        ('Position', (('centroid', 'Centroid (X, Y)'), ('center_of_mass', 'Center of Mass (XM, YM)'))),
        ('Multichannel', (('channel_ratio', 'Channel Ratio'), ('channel_correlation', 'Pearson Correlation'))),
    )

    def __init__(self, config: SetMeasurementsConfig, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Set Measurements')
        self.resize(520, 400)
        layout = QVBoxLayout(self)
        grid = QGridLayout()
        self._boxes: dict[str, QCheckBox] = {}
        for idx, (title, fields) in enumerate(self._SECTIONS):
            box = QGroupBox(title, self)
            vbox = QVBoxLayout(box)
            for key, label in fields:
                cb = QCheckBox(label, box)
                cb.setChecked(bool(getattr(config, key)))
                self._boxes[key] = cb
                vbox.addWidget(cb)
            vbox.addStretch(1)
            r, c = divmod(idx, 2)
            grid.addWidget(box, r, c)
        layout.addLayout(grid, 1)

        quick = QHBoxLayout()
        sel_all = QPushButton('Select All')
        sel_all.clicked.connect(lambda: [cb.setChecked(True) for cb in self._boxes.values()])
        sel_none = QPushButton('Select Basic')
        sel_none.clicked.connect(self._select_basic)
        quick.addWidget(sel_all)
        quick.addWidget(sel_none)
        quick.addStretch(1)
        layout.addLayout(quick)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _select_basic(self):
        basic = {'area', 'perimeter', 'length', 'mean', 'min_val', 'max_val', 'sd', 'integrated_density'}
        for key, cb in self._boxes.items():
            cb.setChecked(key in basic)

    def get_config(self) -> SetMeasurementsConfig:
        return SetMeasurementsConfig(**{key: cb.isChecked() for key, cb in self._boxes.items()})


class ROIBooleanDialog(QDialog):
    """Dialog for ROI boolean and morphological operations (Union, Subtract, Ring, etc.)."""

    def __init__(self, rois: list[ROIRecord], selected_ids: list[str], *, op: str = 'subtract', parent=None):
        super().__init__(parent)
        self.setWindowTitle('ROI Boolean & Morphological Operation')
        self.resize(400, 260)
        self._rois = rois
        layout = QFormLayout(self)

        self.op_combo = QComboBox(self)
        for name, label in (
            ('subtract', 'Subtract (ROI A \\ ROI B)'),
            ('union', 'Union (ROI A ∪ ROI B)'),
            ('intersection', 'Intersection (ROI A ∩ ROI B)'),
            ('xor', 'XOR (Exclude Overlap)'),
            ('expand', 'Expand (Dilate Outward)'),
            ('shrink', 'Shrink (Erode Inward)'),
            ('ring', 'Ring (Annulus Around ROI)'),
            ('invert', 'Invert (Complement)'),
        ):
            self.op_combo.addItem(label, name)
        idx = self.op_combo.findData(op)
        if idx >= 0:
            self.op_combo.setCurrentIndex(idx)
        layout.addRow('Operation', self.op_combo)

        self.roi_a = QComboBox(self)
        self.roi_b = QComboBox(self)
        for r in rois:
            self.roi_a.addItem(f'{r.name} ({r.group})', r.roi_id)
            self.roi_b.addItem(f'{r.name} ({r.group})', r.roi_id)
        if len(selected_ids) >= 1:
            i = self.roi_a.findData(selected_ids[0])
            if i >= 0:
                self.roi_a.setCurrentIndex(i)
        if len(selected_ids) >= 2:
            i = self.roi_b.findData(selected_ids[1])
            if i >= 0:
                self.roi_b.setCurrentIndex(i)
        elif len(rois) >= 2:
            self.roi_b.setCurrentIndex(1)
        layout.addRow('ROI A (Primary)', self.roi_a)
        layout.addRow('ROI B (Secondary)', self.roi_b)

        dist_row = QHBoxLayout()
        self.dist_spin = QDoubleSpinBox(self)
        self.dist_spin.setRange(0.01, 10000.0)
        self.dist_spin.setDecimals(2)
        self.dist_spin.setValue(1.0)
        self.unit_combo = QComboBox(self)
        self.unit_combo.addItem('µm', 'um')
        self.unit_combo.addItem('px', 'px')
        dist_row.addWidget(self.dist_spin, 1)
        dist_row.addWidget(self.unit_combo)
        self._dist_widget = QWidget(self)
        self._dist_widget.setLayout(dist_row)
        layout.addRow('Distance / Width', self._dist_widget)

        self.name_edit = QComboBox(self)
        self.name_edit.setEditable(True)
        self.name_edit.addItem('')
        layout.addRow('Output Name (optional)', self.name_edit)

        self.group_combo = QComboBox(self)
        self.group_combo.setEditable(True)
        self.group_combo.addItems(('Cytoplasm', 'NonCrystal', 'Ring', 'Whole Cell', 'Background', 'Derived'))
        layout.addRow('Output Group', self.group_combo)

        self.op_combo.currentIndexChanged.connect(self._sync_fields)
        self._sync_fields()

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

    def _sync_fields(self):
        op = self.op_combo.currentData()
        binary = op in ('union', 'intersection', 'subtract', 'xor')
        morph = op in ('expand', 'shrink', 'ring')
        self.roi_b.setEnabled(binary)
        self._dist_widget.setEnabled(morph)

    def parameters(self) -> dict:
        op = self.op_combo.currentData()
        sources = [self.roi_a.currentData()]
        if op in ('union', 'intersection', 'subtract', 'xor') and self.roi_b.currentData():
            sources.append(self.roi_b.currentData())
        return {
            'op': op,
            'source_ids': sources,
            'distance': self.dist_spin.value(),
            'unit': self.unit_combo.currentData(),
            'name': self.name_edit.currentText().strip() or None,
            'group': self.group_combo.currentText().strip() or 'Derived',
        }


class ROIMeasurementTableDialog(QDialog):
    """Display comprehensive multi-ROI quantitative measurement table with CSV/XLSX export."""

    def __init__(self, rows: list[dict], parent=None):
        super().__init__(parent)
        self.rows = rows
        self.setWindowTitle('ROI Quantitative Measurements')
        self.resize(860, 440)
        layout = QVBoxLayout(self)
        headers = []
        for r in rows:
            for k in r:
                if k not in headers:
                    headers.append(k)
        self.table = QTableWidget(len(rows), len(headers), self)
        self.table.setHorizontalHeaderLabels(headers)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        for r_idx, row in enumerate(rows):
            for c_idx, key in enumerate(headers):
                val = row.get(key, '')
                text = f'{val:.5g}' if isinstance(val, float) and math.isfinite(val) else ('' if isinstance(val, float) else str(val))
                self.table.setItem(r_idx, c_idx, QTableWidgetItem(text))
        layout.addWidget(self.table, 1)

        btns = QHBoxLayout()
        export_btn = QPushButton('Export CSV / Excel…')
        export_btn.clicked.connect(self._export)
        btns.addWidget(export_btn)
        btns.addStretch(1)
        close_btn = QPushButton('Close')
        close_btn.clicked.connect(self.accept)
        btns.addWidget(close_btn)
        layout.addLayout(btns)

    def _export(self):
        path, _ = QFileDialog.getSaveFileName(
            self, 'Export ROI Measurements', 'roi_measurements.xlsx',
            'Excel Workbook (*.xlsx);;CSV File (*.csv)',
        )
        if not path:
            return
        try:
            export_measurement_rows(path, self.rows)
        except Exception as exc:
            QMessageBox.warning(self, 'Export Failed', str(exc))


# ---------------------------------------------------------------------------
# Collapsible ROI Manager Dock Section (Section III)
# ---------------------------------------------------------------------------

def _color_swatch_icon(hex_color: str, size: int = 12) -> QIcon:
    pix = QPixmap(size, size)
    pix.fill(Qt.GlobalColor.transparent)
    from qtpy.QtGui import QPainter
    p = QPainter(pix)
    p.setBrush(QColor(hex_color))
    p.setPen(QColor('#333333'))
    p.drawRoundedRect(1, 1, size - 2, size - 2, 2, 2)
    p.end()
    return QIcon(pix)


class ROIManagerWidget(QWidget):
    """Collapsible ROI Manager panel positioned beneath the file list."""

    rois_changed = Signal()
    selection_changed = Signal(list)    # list[str] selected roi_ids
    measure_requested = Signal(list)    # list[str] roi_ids
    plot_requested = Signal(list)       # list[str] roi_ids
    export_requested = Signal(list)     # list[str] roi_ids
    add_requested = Signal()
    boolean_requested = Signal(str, list)   # (op, selected_ids)
    convert_requested = Signal(str, list)   # ('to_shapes'|'to_labels'|'from_shapes'|'from_labels'|'copy_cross_file', ids)
    set_measurements_requested = Signal()

    def __init__(self, model: ROIManagerModel, parent=None):
        super().__init__(parent)
        self.model = model
        self._scene_key = None
        self._clipboard: list[dict] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)

        hdr = QHBoxLayout()
        hdr.setContentsMargins(0, 0, 0, 0)
        hdr.setSpacing(2)
        self.header = QToolButton()
        self.header.setCheckable(True)
        self.header.setArrowType(Qt.ArrowType.RightArrow)
        self.header.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.header.setText('ROI Manager (0)')
        self.header.toggled.connect(self._toggle)
        hdr.addWidget(self.header)
        hdr.addStretch(1)

        self.add_btn = QToolButton()
        self.add_btn.setText('+')
        self.add_btn.setToolTip('Add ROI from current measurement or selection')
        self.add_btn.clicked.connect(self.add_requested.emit)
        hdr.addWidget(self.add_btn)

        self.more_btn = QToolButton()
        self.more_btn.setText('⋯')
        self.more_btn.setToolTip('ROI Operations, Boolean Ops, Conversions, Save/Load')
        self.more_menu = QMenu(self.more_btn)
        self._build_more_menu()
        self.more_btn.setMenu(self.more_menu)
        self.more_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        hdr.addWidget(self.more_btn)
        layout.addLayout(hdr)

        self.body = QWidget()
        body = QVBoxLayout(self.body)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(3)

        self.tree = QTreeWidget(self.body)
        self.tree.setAccessibleName('ROI Manager list')
        self.tree.setColumnCount(3)
        self.tree.setHeaderLabels(('#', 'Name', 'Group'))
        self.tree.setRootIsDecorated(False)
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.tree.setMaximumHeight(165)
        self.tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.tree.header().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.tree.header().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._show_context_menu)
        self.tree.itemChanged.connect(self._on_item_changed)
        self.tree.itemSelectionChanged.connect(self._on_selection_changed)
        body.addWidget(self.tree)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(4)
        self.measure_btn = QPushButton('Measure')
        self.measure_btn.clicked.connect(lambda: self.measure_requested.emit(self.selected_or_visible_ids()))
        self.plot_btn = QPushButton('Plot')
        self.plot_btn.clicked.connect(lambda: self.plot_requested.emit(self.selected_or_visible_ids()))
        self.export_btn = QPushButton('Export')
        self.export_btn.clicked.connect(lambda: self.export_requested.emit(self.selected_or_visible_ids()))
        btn_row.addWidget(self.measure_btn)
        btn_row.addWidget(self.plot_btn)
        btn_row.addWidget(self.export_btn)
        body.addLayout(btn_row)

        layout.addWidget(self.body)
        self.body.hide()

    def _build_more_menu(self):
        m = self.more_menu
        bool_menu = m.addMenu('Boolean & Morphology')
        for op, label in (
            ('union', 'Union (A ∪ B)'),
            ('intersection', 'Intersection (A ∩ B)'),
            ('subtract', 'Subtract (A \\ B)'),
            ('xor', 'XOR'),
            ('expand', 'Expand…'),
            ('shrink', 'Shrink…'),
            ('ring', 'Ring (Annulus)…'),
            ('invert', 'Invert'),
        ):
            bool_menu.addAction(label, lambda o=op: self.boolean_requested.emit(o, self.selected_ids()))
        conv_menu = m.addMenu('Convert')
        conv_menu.addAction('Import from Active Shapes Layer', lambda: self.convert_requested.emit('from_shapes', []))
        conv_menu.addAction('Import from Active Labels Layer', lambda: self.convert_requested.emit('from_labels', []))
        conv_menu.addSeparator()
        conv_menu.addAction('Convert Selected ROIs → Shapes Layer', lambda: self.convert_requested.emit('to_shapes', self.selected_or_visible_ids()))
        conv_menu.addAction('Convert Selected ROIs → Labels Layer', lambda: self.convert_requested.emit('to_labels', self.selected_or_visible_ids()))
        m.addSeparator()
        m.addAction('Copy Selected ROIs', self._copy_selected)
        m.addAction('Paste ROIs', self._paste_rois)
        m.addAction('Copy Selected ROIs to Another File…', lambda: self.convert_requested.emit('copy_cross_file', self.selected_ids()))
        m.addAction('Delete Selected ROIs', self._delete_selected)
        m.addSeparator()
        m.addAction('Save ROIs…', self._save_rois)
        m.addAction('Load ROIs…', self._load_rois)
        m.addSeparator()
        m.addAction('Set Measurements…', self.set_measurements_requested.emit)

    def _toggle(self, expanded: bool):
        self.body.setVisible(expanded)
        self.header.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)

    def set_scene(self, scene_key):
        self._scene_key = scene_key
        self.refresh()

    def selected_ids(self) -> list[str]:
        return [item.data(0, Qt.ItemDataRole.UserRole) for item in self.tree.selectedItems()]

    def selected_or_visible_ids(self) -> list[str]:
        sel = self.selected_ids()
        if sel:
            return sel
        return [r.roi_id for r in self.model.rois_for_scene(self._scene_key) if r.visible]

    def refresh(self):
        rois = self.model.rois_for_scene(self._scene_key)
        self.header.setText(f'ROI Manager ({len(rois)})')
        prev_sel = set(self.selected_ids())
        with QSignalBlocker(self.tree):
            self.tree.clear()
            for idx, roi in enumerate(rois, start=1):
                lock_tag = ' 🔒' if roi.locked else ''
                link_tag = ' ⛓' if roi.derived_op else ''
                item = QTreeWidgetItem(self.tree, [f'{idx:02d}', f'{roi.name}{link_tag}{lock_tag}', roi.group])
                item.setData(0, Qt.ItemDataRole.UserRole, roi.roi_id)
                item.setCheckState(0, Qt.CheckState.Checked if roi.visible else Qt.CheckState.Unchecked)
                item.setIcon(1, _color_swatch_icon(roi.color))
                if roi.roi_id in prev_sel:
                    item.setSelected(True)
        has_any = bool(rois)
        self.measure_btn.setEnabled(has_any)
        self.plot_btn.setEnabled(has_any)
        self.export_btn.setEnabled(has_any)

    def _on_item_changed(self, item, column):
        if column != 0:
            return
        roi_id = item.data(0, Qt.ItemDataRole.UserRole)
        roi = self.model.get(roi_id)
        if roi is not None:
            roi.visible = item.checkState(0) == Qt.CheckState.Checked
            self.rois_changed.emit()

    def _on_selection_changed(self):
        self.selection_changed.emit(self.selected_ids())

    def _show_context_menu(self, pos):
        ids = self.selected_ids()
        if not ids:
            item = self.tree.itemAt(pos)
            if item is not None:
                item.setSelected(True)
                ids = [item.data(0, Qt.ItemDataRole.UserRole)]
        if not ids:
            return
        menu = QMenu(self.tree)
        if len(ids) == 1:
            menu.addAction('Rename…', lambda: self._rename_roi(ids[0]))
        menu.addAction('Set Group / Category…', lambda: self._set_group(ids))
        menu.addAction('Set Color…', lambda: self._set_color(ids))
        first = self.model.get(ids[0])
        lock_label = 'Unlock' if (first and first.locked) else 'Lock'
        menu.addAction(lock_label, lambda: self._toggle_lock(ids))
        menu.addSeparator()
        menu.addAction('Duplicate', lambda: self._duplicate(ids))
        menu.addAction('Copy', self._copy_selected)
        menu.addAction('Copy to Another File…', lambda: self.convert_requested.emit('copy_cross_file', ids))
        menu.addSeparator()
        menu.addAction('Subtract / Boolean Operation…', lambda: self.boolean_requested.emit('subtract', ids))
        menu.addAction('Ring Around ROI…', lambda: self.boolean_requested.emit('ring', ids))
        menu.addSeparator()
        menu.addAction('Delete', self._delete_selected)
        menu.exec(self.tree.viewport().mapToGlobal(pos))

    def _rename_roi(self, roi_id: str):
        roi = self.model.get(roi_id)
        if roi is None or roi.locked:
            return
        name, ok = QInputDialog.getText(self, 'Rename ROI', 'ROI Name:', text=roi.name)
        if ok and name.strip():
            roi.name = name.strip()
            self.refresh()
            self.rois_changed.emit()

    def _set_group(self, ids: list[str]):
        group, ok = QInputDialog.getItem(self, 'ROI Category', 'Group:', list(DEFAULT_ROI_GROUPS), 0, True)
        if ok and group.strip():
            for rid in ids:
                roi = self.model.get(rid)
                if roi is not None and not roi.locked:
                    roi.group = group.strip()
            self.refresh()
            self.rois_changed.emit()

    def _set_color(self, ids: list[str]):
        first = self.model.get(ids[0])
        color = QColorDialog.getColor(QColor(first.color if first else '#22c55e'), self, 'Choose ROI Color')
        if color.isValid():
            for rid in ids:
                roi = self.model.get(rid)
                if roi is not None:
                    roi.color = color.name()
            self.refresh()
            self.rois_changed.emit()

    def _toggle_lock(self, ids: list[str]):
        first = self.model.get(ids[0])
        target_state = not (first.locked if first else False)
        for rid in ids:
            roi = self.model.get(rid)
            if roi is not None:
                roi.locked = target_state
        self.refresh()

    def _duplicate(self, ids: list[str]):
        self.model.duplicate_rois(ids)
        self.refresh()
        self.rois_changed.emit()

    def _copy_selected(self):
        ids = self.selected_ids()
        self._clipboard = [self.model.get(rid).to_dict() for rid in ids if self.model.get(rid) is not None]

    def _paste_rois(self):
        if not self._clipboard:
            return
        for entry in self._clipboard:
            rec = ROIRecord.from_dict(entry, scene_key=self._scene_key)
            rec.roi_id = self.model._next_id()
            rec.name = f'{rec.name} (pasted)'
            self.model.rois.append(rec)
        self.refresh()
        self.rois_changed.emit()

    def _delete_selected(self):
        ids = self.selected_ids()
        if not ids:
            return
        self.model.remove_rois(ids)
        self.refresh()
        self.rois_changed.emit()

    def _save_rois(self):
        path, _ = QFileDialog.getSaveFileName(self, 'Save ROIs', 'rois.lutify-rois.json', 'ROI JSON (*.json)')
        if not path:
            return
        try:
            self.model.save_json(path, scene_key=self._scene_key)
        except Exception as exc:
            QMessageBox.warning(self, 'Save Failed', str(exc))

    def _load_rois(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Load ROIs', '', 'ROI JSON (*.json)')
        if not path:
            return
        try:
            self.model.load_json(path, scene_key=self._scene_key)
            self.refresh()
            self.rois_changed.emit()
        except Exception as exc:
            QMessageBox.warning(self, 'Load Failed', str(exc))
