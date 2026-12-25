"""Operation history, strict reproducible workflows, and transactional SQLite batch runner (Section X)."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
import hashlib
import json
from pathlib import Path
import os
import sqlite3
import threading
import uuid

import numpy as np
from qtpy.QtCore import QSignalBlocker, QThread, Qt, Signal
from qtpy.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout,
    QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget, QMessageBox,
    QProgressBar, QPushButton, QSpinBox, QTableWidget, QTableWidgetItem,
    QToolButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from ._processing import PROCESS_SPECS, execute_process_operation, intensity_projection_op
from ._project import file_fingerprint
from ._reader import lutify_metadata, read_microscopy
from ._roi_manager import export_measurement_rows
from ._segmentation import analyze_particles, segment_plane_threshold


WORKFLOW_ALGO_VERSION = '0.3.2'

WORKFLOW_STEP_TYPES = {
    'select_channel': 'Select Channel',
    'rolling_ball': 'Subtract Background (Rolling Ball)',
    'roi_background': 'ROI Background Subtraction',
    'gaussian': 'Gaussian Blur',
    'median': 'Median Filter',
    'unsharp': 'Unsharp Mask',
    'hot_pixel': 'Hot Pixel Removal',
    'clahe': 'CLAHE Contrast',
    'projection': 'Intensity Projection',
    'transform': 'Geometric Transform',
    'math': 'Image Calculator / Ratio',
    'drift_correction': 'Time-Series Drift Correction',
    'channel_registration': 'Multi-Channel Registration',
    'photobleaching': 'Photobleaching Correction',
    'flatfield': 'Flat-Field Correction',
    'deconvolution': 'Richardson–Lucy Deconvolution',
    'threshold': 'Threshold Segmentation',
    'filter_objects': 'Filter Segmented Objects',
    'measure': 'Measure Objects / Channels',
}

_STACK_WIDE_STEPS = frozenset({'projection', 'photobleaching', 'drift_correction'})


class ChannelSelectionError(ValueError):
    """Raised when a workflow's requested channel is missing or ambiguous."""


@dataclass
class ChannelSpec:
    channel_id: str
    name: str
    index: int
    data: object
    axis_labels: tuple[str, ...]
    pixel_size_um: tuple[float | None, float | None]
    scene_index: int = 0
    scene_name: str = 'Series 1'
    original_name: str | None = None
    wavelength: str | None = None
    duplicate: bool = False


@dataclass
class WorkflowStep:
    step_type: str
    params: dict = field(default_factory=dict)
    units: str = 'px'
    enabled: bool = True

    def summary(self) -> str:
        if self.step_type == 'select_channel':
            mode = self.params.get('selector_mode', 'name')
            if mode == 'index':
                return f"Index #{self.params.get('channel_index', 0)}"
            if mode == 'first':
                return 'First Channel (explicit)'
            return f"Name: {self.params.get('channel', '488')}"
        if self.step_type == 'threshold':
            return str(self.params.get('method', 'Otsu'))
        if self.step_type == 'filter_objects':
            parts = []
            if self.params.get('min_area', 0) > 0:
                parts.append(f"> {self.params['min_area']} {self.params.get('area_unit', 'um')}²")
            if self.params.get('max_area', 0) > 0:
                parts.append(f"< {self.params['max_area']} {self.params.get('area_unit', 'um')}²")
            if self.params.get('min_circularity', 0) > 0:
                parts.append(f"circ ≥ {self.params['min_circularity']}")
            return ', '.join(parts) or 'All objects'
        if self.step_type == 'measure':
            return 'All channels + morphology'
        if not self.params:
            return ''
        first_k, first_v = next(iter(self.params.items()))
        unit = f' {self.units}' if first_k in ('radius', 'sigma', 'psf_sigma', 'smooth_sigma') else ''
        return f'{first_v}{unit}'

    def to_dict(self) -> dict:
        return {
            'step_type': self.step_type,
            'params': dict(self.params),
            'units': self.units,
            'enabled': bool(self.enabled),
        }

    @classmethod
    def from_dict(cls, data: dict) -> 'WorkflowStep':
        return cls(
            step_type=str(data['step_type']),
            params=dict(data.get('params') or {}),
            units=str(data.get('units', 'px')),
            enabled=bool(data.get('enabled', True)),
        )


@dataclass
class WorkflowDefinition:
    name: str = 'Untitled Workflow'
    steps: list[WorkflowStep] = field(default_factory=list)
    frame_mode: str = 'all'              # 'first' | 'range' | 'all' | 'projection'
    t_range: tuple[int, int] | None = None
    z_range: tuple[int, int] | None = None
    projection_axis: str = 'Z'           # 'Z' | 'T'
    projection_mode: str = 'none'        # 'none' | 'max' | 'mean' | 'min' | 'median'
    channel_map: dict[str, str] = field(default_factory=dict)
    unsupported_steps: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            'name': self.name,
            'version': 2,
            'algo_version': WORKFLOW_ALGO_VERSION,
            'frame_mode': self.frame_mode,
            't_range': list(self.t_range) if self.t_range is not None else None,
            'z_range': list(self.z_range) if self.z_range is not None else None,
            'projection_axis': self.projection_axis,
            'projection_mode': self.projection_mode,
            'channel_map': dict(self.channel_map),
            'steps': [s.to_dict() for s in self.steps],
            'unsupported_steps': list(self.unsupported_steps),
        }

    @classmethod
    def from_dict(cls, data: dict) -> 'WorkflowDefinition':
        tr = data.get('t_range')
        zr = data.get('z_range')
        return cls(
            name=str(data.get('name', 'Workflow')),
            steps=[WorkflowStep.from_dict(s) for s in data.get('steps', [])],
            frame_mode=str(data.get('frame_mode', 'all')),
            t_range=(int(tr[0]), int(tr[1])) if tr and len(tr) == 2 else None,
            z_range=(int(zr[0]), int(zr[1])) if zr and len(zr) == 2 else None,
            projection_axis=str(data.get('projection_axis', 'Z')),
            projection_mode=str(data.get('projection_mode', 'none')),
            channel_map=dict(data.get('channel_map') or {}),
            unsupported_steps=list(data.get('unsupported_steps') or []),
        )

    def save(self, path: str | Path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding='utf-8')

    @classmethod
    def load(cls, path: str | Path) -> 'WorkflowDefinition':
        return cls.from_dict(json.loads(Path(path).read_text(encoding='utf-8')))


# ---------------------------------------------------------------------------
# Strict Channel Resolution & Multi-Series / Multi-Frame Workflow Execution
# ---------------------------------------------------------------------------

def resolve_channel_spec(
    channels: list[ChannelSpec],
    params: dict,
    *,
    channel_map: dict[str, str] | None = None,
    context_label: str = '',
) -> tuple[ChannelSpec, str]:
    """Explicitly resolve a channel by name, index, or first-default — never silent fallback!"""
    if not channels:
        raise ChannelSelectionError(f'No image channels available in {context_label or "input"}.')

    mode = str(params.get('selector_mode') or '').strip().lower()
    if not mode:
        if 'channel_index' in params and params.get('channel') is None:
            mode = 'index'
        else:
            mode = 'name'

    if mode == 'first':
        return channels[0], 'explicit_first'

    if mode == 'index':
        raw_idx = params.get('channel_index', params.get('channel', 0))
        try:
            idx = int(raw_idx)
        except (TypeError, ValueError) as exc:
            raise ChannelSelectionError(f"Invalid channel index '{raw_idx}' in {context_label}.") from exc
        if not 0 <= idx < len(channels):
            raise ChannelSelectionError(
                f"Channel index {idx} out of range (0..{len(channels) - 1}) in {context_label}."
            )
        return channels[idx], f'index:{idx}'

    # Name-based resolution (checks manual channel_map first)
    wanted = str(params.get('channel', '')).strip()
    if not wanted:
        raise ChannelSelectionError(f'Empty channel name specified for {context_label}.')
    if channel_map:
        mapped = channel_map.get(wanted) or channel_map.get(f'{context_label}:{wanted}')
        if mapped:
            wanted = str(mapped).strip()

    wanted_cf = wanted.casefold()
    # 1. Exact channel_id match (unambiguous manual mapping)
    id_matches = [c for c in channels if c.channel_id.casefold() == wanted_cf]
    if len(id_matches) == 1:
        return id_matches[0], f'id:{id_matches[0].channel_id}'

    # 2. Exact display name match
    exact = [c for c in channels if c.name.strip().casefold() == wanted_cf]
    if len(exact) == 1:
        return exact[0], f'name:{wanted}'
    if len(exact) > 1:
        raise ChannelSelectionError(
            f"Ambiguous channel '{wanted}' ({len(exact)} matches: {[c.name for c in exact]}) in {context_label}. "
            'Use selector_mode="index" or channel_map to disambiguate.'
        )

    # 3. Match by wavelength or original name (catches duplicate 488 -> '488 · C1', '488 · C2' as ambiguous!)
    wl_or_orig = [
        c for c in channels
        if (c.wavelength and c.wavelength.strip().casefold() == wanted_cf)
        or (c.original_name and c.original_name.strip().casefold() == wanted_cf)
        or c.name.split('·')[0].strip().casefold() == wanted_cf
    ]
    if len(wl_or_orig) == 1:
        return wl_or_orig[0], f'name:{wanted}'
    if len(wl_or_orig) > 1:
        raise ChannelSelectionError(
            f"Ambiguous channel '{wanted}' ({len(wl_or_orig)} duplicate channels: {[c.name for c in wl_or_orig]}) "
            f'in {context_label}. Specify channel_id or selector_mode="index".'
        )

    available = ', '.join(f'{c.name} (idx={c.index})' for c in channels)
    raise ChannelSelectionError(
        f"Requested channel '{wanted}' not found in {context_label}. Available channels: [{available}]."
    )


def _find_axis(axis_labels: tuple[str, ...], names: tuple[str, ...]) -> int | None:
    for i, a in enumerate(axis_labels):
        if str(a).strip().casefold() in names:
            return i
    return None


def _extract_series_slices(
    channels: list[ChannelSpec],
    workflow: WorkflowDefinition,
) -> list[tuple[dict[str, int | str], str, list[tuple[ChannelSpec, np.ndarray]]]]:
    """Yield (slice_info, projection_desc, [(ChannelSpec, 2D_array), ...]) honoring frame_mode & axis order."""
    ref = channels[0]
    axes = tuple(str(a).strip().upper() for a in ref.axis_labels)
    ndim = ref.data.ndim
    spatial = 2
    lead_n = max(0, ndim - spatial)
    lead_axes = axes[:lead_n]
    lead_shape = ref.data.shape[:lead_n]

    t_ax = _find_axis(lead_axes, ('t', 'time'))
    z_ax = _find_axis(lead_axes, ('z', 'depth'))

    # Optional projection before slicing remaining axes
    proj_axis_idx = None
    proj_desc = 'none'
    if workflow.frame_mode == 'projection' and workflow.projection_mode != 'none':
        target_names = ('t', 'time') if workflow.projection_axis.upper() == 'T' else ('z', 'depth')
        proj_axis_idx = _find_axis(lead_axes, target_names)
        if proj_axis_idx is not None:
            proj_desc = f'{workflow.projection_axis.upper()}:{workflow.projection_mode}'

    axis_ranges: list[list[int] | None] = []
    for ax in range(lead_n):
        size = int(lead_shape[ax])
        if ax == proj_axis_idx:
            axis_ranges.append(None)  # collapsed by projection
            continue
        if workflow.frame_mode == 'first':
            axis_ranges.append([0])
        elif workflow.frame_mode == 'range':
            if ax == t_ax and workflow.t_range is not None:
                a = max(0, min(int(workflow.t_range[0]), size - 1))
                b = max(a, min(int(workflow.t_range[1]), size - 1))
                axis_ranges.append(list(range(a, b + 1)))
            elif ax == z_ax and workflow.z_range is not None:
                a = max(0, min(int(workflow.z_range[0]), size - 1))
                b = max(a, min(int(workflow.z_range[1]), size - 1))
                axis_ranges.append(list(range(a, b + 1)))
            else:
                axis_ranges.append([0])
        else:  # 'all' or 'projection' (iterate non-projected leading axes)
            axis_ranges.append(list(range(size)))

    iter_axes = [ax for ax, vals in enumerate(axis_ranges) if vals is not None]
    iter_shapes = [len(axis_ranges[ax]) for ax in iter_axes]

    # Bounded streaming generator over slice combinations (Item 11: avoids loading entire stack into RAM)
    combos = np.ndindex(*iter_shapes) if iter_shapes else iter(((),))
    for combo in combos:
        sel = [slice(None)] * ndim
        slice_info: dict[str, int | str] = {'T': '', 'Z': ''}
        for ax_pos, idx_pos in zip(iter_axes, combo):
            val = axis_ranges[ax_pos][idx_pos]
            sel[ax_pos] = val
            lbl = lead_axes[ax_pos]
            if lbl in ('T', 'TIME'):
                slice_info['T'] = int(val)
            elif lbl in ('Z', 'DEPTH'):
                slice_info['Z'] = int(val)
            else:
                slice_info[lbl] = int(val)
        if proj_axis_idx is not None:
            p_lbl = lead_axes[proj_axis_idx]
            slice_info['T' if p_lbl in ('T', 'TIME') else ('Z' if p_lbl in ('Z', 'DEPTH') else p_lbl)] = f'proj({workflow.projection_mode})'

        planes = []
        for ch in channels:
            ch_ndim = ch.data.ndim
            ch_sel = tuple(sel) if ch_ndim == ndim else tuple(sel[-ch_ndim:])
            sub = np.asarray(ch.data[ch_sel])
            if proj_axis_idx is not None and sub.ndim > 2:
                sub = intensity_projection_op(sub, axis=0, mode=workflow.projection_mode)
            while sub.ndim > 2:
                sub = sub[0]
            planes.append((ch, sub))
        yield (slice_info, proj_desc, planes)


def _apply_stack_wide_workflow_steps(
    channels: list[ChannelSpec],
    workflow: WorkflowDefinition,
    *,
    context_label: str = '',
) -> tuple[list[ChannelSpec], set[int], list[dict]]:
    """Run stack-wide workflow steps (projection, photobleaching, drift_correction) BEFORE 2D slicing (Item 08)."""
    if not channels:
        return channels, set(), []
    cur_channels = list(channels)
    pre_applied: set[int] = set()
    pre_logs: list[dict] = []
    sel_idx = 0

    for step_idx, step in enumerate(workflow.steps):
        if not step.enabled:
            continue
        if step.step_type == 'select_channel':
            spec, _src = resolve_channel_spec(
                cur_channels, dict(step.params), channel_map=workflow.channel_map, context_label=context_label,
            )
            sel_idx = next((i for i, c in enumerate(cur_channels) if c.channel_id == spec.channel_id), 0)
            continue
        if step.step_type not in _STACK_WIDE_STEPS:
            continue
        target = cur_channels[sel_idx]
        raw_arr = np.asarray(target.data)
        if raw_arr.ndim <= 2:
            continue
        params = dict(step.params)
        py_um = target.pixel_size_um[0] if target.pixel_size_um else None
        res_stack, extra = execute_process_operation(
            step.step_type, raw_arr, params, units=step.units, pixel_size_um=py_um,
        )
        new_axes = target.axis_labels
        if step.step_type == 'projection' and res_stack.ndim == raw_arr.ndim - 1:
            ax = int(params.get('axis', 0))
            if ax < 0:
                ax += raw_arr.ndim
            new_axes = tuple(a for i, a in enumerate(target.axis_labels) if i != ax)
            # Keep sibling channels aligned in dimensionality when projecting
            updated = []
            for i, ch in enumerate(cur_channels):
                if i == sel_idx:
                    updated.append(ChannelSpec(
                        channel_id=ch.channel_id, name=ch.name, index=ch.index,
                        data=res_stack, axis_labels=new_axes, pixel_size_um=ch.pixel_size_um,
                        scene_index=ch.scene_index, scene_name=ch.scene_name,
                        original_name=ch.original_name, wavelength=ch.wavelength, duplicate=ch.duplicate,
                    ))
                else:
                    sib = np.asarray(ch.data)
                    if sib.ndim == raw_arr.ndim:
                        sib_res, _ = execute_process_operation(
                            step.step_type, sib, params, units=step.units, pixel_size_um=py_um,
                        )
                        updated.append(ChannelSpec(
                            channel_id=ch.channel_id, name=ch.name, index=ch.index,
                            data=sib_res, axis_labels=new_axes, pixel_size_um=ch.pixel_size_um,
                            scene_index=ch.scene_index, scene_name=ch.scene_name,
                            original_name=ch.original_name, wavelength=ch.wavelength, duplicate=ch.duplicate,
                        ))
                    else:
                        updated.append(ch)
            cur_channels = updated
        else:
            cur_channels[sel_idx] = ChannelSpec(
                channel_id=target.channel_id, name=target.name, index=target.index,
                data=res_stack, axis_labels=new_axes, pixel_size_um=target.pixel_size_um,
                scene_index=target.scene_index, scene_name=target.scene_name,
                original_name=target.original_name, wavelength=target.wavelength, duplicate=target.duplicate,
            )
        pre_applied.add(step_idx)
        pre_logs.append({
            'step': step.step_type,
            'scope': 'stack_pre_slice',
            'channel': target.name,
            'params': params,
            'extra': extra,
        })
    return cur_channels, pre_applied, pre_logs


def run_workflow_on_planes(
    channel_planes: list[tuple[str, np.ndarray]] | list[tuple[ChannelSpec, np.ndarray]],
    workflow: WorkflowDefinition,
    *,
    pixel_size_um: tuple[float | None, float | None] = (None, None),
    file_label: str = '',
    source_id: str = '',
    series_name: str = 'Series 1',
    series_index: int = 0,
    slice_info: dict | None = None,
    projection: str = 'none',
    pre_applied_step_indices: set[int] | None = None,
    pre_applied_logs: list[dict] | None = None,
) -> dict:
    """Execute an ordered workflow on a set of named 2D channel planes with strict channel rules."""
    if not channel_planes:
        raise ValueError('No channels available to process.')

    # Normalize input into ChannelSpec + plane pairs
    specs: list[ChannelSpec] = []
    planes_by_id: dict[str, np.ndarray] = {}
    name_planes: list[tuple[str, np.ndarray]] = []
    for idx, item in enumerate(channel_planes):
        first, arr = item
        if isinstance(first, ChannelSpec):
            spec = first
        else:
            spec = ChannelSpec(
                channel_id=f'S{series_index}:C{idx}:{first}',
                name=str(first),
                index=idx,
                data=arr,
                axis_labels=('Y', 'X'),
                pixel_size_um=pixel_size_um,
                scene_index=series_index,
                scene_name=series_name,
            )
        specs.append(spec)
        planes_by_id[spec.channel_id] = np.asarray(arr)
        name_planes.append((spec.name, np.asarray(arr)))

    has_explicit_select = any(s.enabled and s.step_type == 'select_channel' for s in workflow.steps)
    selected_spec = specs[0]
    channel_source = 'default_first' if not has_explicit_select else 'pending'
    current = planes_by_id[selected_spec.channel_id].copy()
    labels: np.ndarray | None = None
    measurements: list[dict] = []
    effective_params: list[dict] = list(pre_applied_logs or [])
    processed_applied = bool(pre_applied_step_indices)
    py_um, px_um = pixel_size_um
    calibrated = bool(py_um and px_um and py_um > 0 and px_um > 0)
    unit_area = 'µm²' if calibrated else 'px²'
    unit_len = 'µm' if calibrated else 'px'
    sinfo = slice_info or {'T': '', 'Z': ''}
    ctx_label = f'{file_label} [{series_name}]' if file_label else series_name
    skip_steps = pre_applied_step_indices or set()

    if not has_explicit_select:
        effective_params.append({
            'step': 'implicit_channel',
            'channel': selected_spec.name,
            'channel_id': selected_spec.channel_id,
            'channel_source': 'default_first',
        })

    for step_idx, step in enumerate(workflow.steps):
        if not step.enabled or step_idx in skip_steps:
            continue
        stype = step.step_type
        params = dict(step.params)
        if stype == 'select_channel':
            selected_spec, channel_source = resolve_channel_spec(
                specs, params, channel_map=workflow.channel_map, context_label=ctx_label,
            )
            current = planes_by_id[selected_spec.channel_id].copy()
            effective_params.append({
                'step': stype,
                'resolved_channel': selected_spec.name,
                'channel_id': selected_spec.channel_id,
                'channel_source': channel_source,
            })
        elif stype in PROCESS_SPECS:
            sec_data = None
            if stype in ('math', 'channel_registration') and len(specs) > 1:
                sec_name = params.get('secondary_channel')
                if sec_name:
                    sec_match = next((s for s in specs if s.name == sec_name), None)
                    sec_data = planes_by_id[sec_match.channel_id] if sec_match is not None else None
                if sec_data is None:
                    other = next((s for s in specs if s.channel_id != selected_spec.channel_id), None)
                    sec_data = planes_by_id[other.channel_id] if other is not None else None
            current, extra = execute_process_operation(
                stype, current, params, units=step.units, pixel_size_um=py_um, secondary_data=sec_data,
            )
            processed_applied = True
            effective_params.append({'step': stype, 'params': params, 'units': step.units, 'extra': extra})
        elif stype == 'threshold':
            labels = segment_plane_threshold(
                current,
                method=str(params.get('method', 'Otsu')),
                lower=params.get('lower'),
                upper=params.get('upper'),
                min_area=float(params.get('min_area', 0.0)),
                max_area=float(params.get('max_area', 0.0)),
                area_unit=str(params.get('area_unit', 'um')),
                pixel_size_um=pixel_size_um,
                fill_holes=bool(params.get('fill_holes', True)),
                remove_small=bool(params.get('remove_small', True)),
                separate_touching=bool(params.get('separate_touching', False)),
            )
            effective_params.append({'step': stype, 'params': params, 'objects_found': int(labels.max())})
        elif stype == 'filter_objects':
            filter_opts = {
                'min_area': float(params.get('min_area', 0.0)),
                'max_area': float(params.get('max_area', 0.0)),
                'min_circularity': float(params.get('min_circularity', 0.0)),
                'max_aspect_ratio': float(params.get('max_aspect_ratio', 0.0)),
            }
            if labels is not None:
                kept = analyze_particles(labels, name_planes, pixel_size_um=pixel_size_um, **filter_opts)
                keep_ids = {r['ID'] for r in kept}
                filtered = np.zeros_like(labels)
                for new_id, old_id in enumerate(sorted(keep_ids), start=1):
                    filtered[labels == old_id] = new_id
                labels = filtered
            effective_params.append({'step': stype, 'params': filter_opts,
                                     'objects_kept': int(labels.max()) if labels is not None else 0})
        elif stype == 'measure':
            if labels is not None:
                meas_planes = list(name_planes)
                if processed_applied:
                    meas_planes.append((f'{selected_spec.name} [Processed]', current))
                rows = analyze_particles(labels, meas_planes, pixel_size_um=pixel_size_um) if labels.max() > 0 else []
            else:
                # Never overwrite processed selected-channel metrics with raw channel columns (Item 08)!
                row_vals: dict = {'ID': 0}
                for cname, plane in name_planes:
                    raw_mean = float(np.nanmean(plane.astype(np.float64)))
                    raw_max = float(np.nanmax(plane.astype(np.float64)))
                    row_vals[f'{cname} Mean'] = raw_mean
                    row_vals[f'{cname} Max'] = raw_max
                    row_vals[f'{cname} Raw Mean'] = raw_mean
                    row_vals[f'{cname} Raw Max'] = raw_max
                proc_mean = float(np.nanmean(current.astype(np.float64)))
                proc_max = float(np.nanmax(current.astype(np.float64)))
                row_vals[f'{selected_spec.name} Mean'] = proc_mean
                row_vals[f'{selected_spec.name} Max'] = proc_max
                if processed_applied:
                    row_vals[f'{selected_spec.name} Processed Mean'] = proc_mean
                    row_vals[f'{selected_spec.name} Processed Max'] = proc_max
                rows = [row_vals]
            # Preserve ALL leading axis coordinates (P, T, Z, S, etc.) in every output row (Item 03)
            extra_axes = {k: v for k, v in sinfo.items() if k not in ('T', 'Z')}
            for r in rows:
                provenance = {
                    'source_id': source_id or file_label,
                    'File': file_label,
                    'series': series_name,
                    'series_index': series_index,
                    'channel': selected_spec.name,
                    'channel_id': selected_spec.channel_id,
                    'channel_source': channel_source,
                    **extra_axes,
                    'T': sinfo.get('T', ''),
                    'Z': sinfo.get('Z', ''),
                    'projection': projection,
                    'unit_area': unit_area,
                    'unit_length': unit_len,
                }
                measurements.append({**provenance, **r})
            effective_params.append({
                'step': stype,
                'rows_measured': len(rows),
                'unit_area': unit_area,
                'unit_length': unit_len,
            })

    return {
        'processed_image': current,
        'labels': labels,
        'measurements': measurements,
        'effective_params': effective_params,
        'selected_channel': selected_spec.name,
        'selected_channel_id': selected_spec.channel_id,
        'channel_source': channel_source,
    }


def load_file_series(path: Path) -> list[tuple[int, str, list[ChannelSpec]]]:
    """Read a microscopy file and group its channels strictly per series/FOV."""
    layer_tuples = read_microscopy(str(path))
    if not layer_tuples:
        raise ValueError(f'No readable image data in {path.name}')
    grouped: OrderedDict[int, tuple[str, list[ChannelSpec]]] = OrderedDict()
    for data, opts, kind in layer_tuples:
        if kind != 'image':
            continue
        meta = opts.get('metadata') or {}
        s_idx = int(lutify_metadata(meta, 'scene', 0) or 0)
        s_name = str(lutify_metadata(meta, 'scene_name', f'Series {s_idx + 1}') or f'Series {s_idx + 1}')
        entry = grouped.setdefault(s_idx, (s_name, []))
        ch_list = entry[1]
        ch_idx = int(meta.get('channel_index', len(ch_list)))
        ch_name = str(opts.get('name', f'Channel {ch_idx + 1}'))
        axes = tuple(str(a) for a in opts.get('axis_labels', ('Y', 'X')))
        meta_px = lutify_metadata(meta, 'pixel_size_um')
        px_um = (None, None)
        if meta_px and len(meta_px) >= 2 and meta_px[-2] and meta_px[-1]:
            px_um = (float(meta_px[-2]), float(meta_px[-1]))
        ch_list.append(ChannelSpec(
            channel_id=f'S{s_idx}:C{ch_idx}:{ch_name}',
            name=ch_name,
            index=ch_idx,
            data=data,
            axis_labels=axes,
            pixel_size_um=px_um,
            scene_index=s_idx,
            scene_name=s_name,
            original_name=meta.get('channel_original_name'),
            wavelength=meta.get('channel_wavelength'),
            duplicate=bool(meta.get('channel_duplicate', False)),
        ))
    return [(s_idx, s_name, chs) for s_idx, (s_name, chs) in grouped.items()]


def run_workflow_on_series(
    path: Path,
    series_index: int,
    series_name: str,
    channels: list[ChannelSpec],
    workflow: WorkflowDefinition,
    *,
    source_id: str | None = None,
    cancel_check=None,
) -> dict:
    """Execute workflow across all selected frames/projections of one (file, series)."""
    fp = file_fingerprint(path)
    src_id = source_id or f"{path.resolve()}::{fp['quick_sha256'] if fp else 'unknown'}"
    ctx_label = f'{path.name} [{series_name}]'
    eff_channels, pre_applied, pre_logs = _apply_stack_wide_workflow_steps(
        channels, workflow, context_label=ctx_label,
    )
    px_um = eff_channels[0].pixel_size_um if eff_channels else (None, None)
    all_rows: list[dict] = []
    all_params: list[dict] = []
    last_res = None

    for slice_info, proj_desc, planes in _extract_series_slices(eff_channels, workflow):
        if cancel_check is not None and cancel_check():
            raise InterruptedError('Batch series cancelled')
        res = run_workflow_on_planes(
            planes, workflow, pixel_size_um=px_um,
            file_label=path.name, source_id=src_id,
            series_name=series_name, series_index=series_index,
            slice_info=slice_info, projection=proj_desc,
            pre_applied_step_indices=pre_applied,
            pre_applied_logs=pre_logs,
        )
        all_rows.extend(res['measurements'])
        all_params.append({
            'slice': slice_info,
            'projection': proj_desc,
            'selected_channel': res['selected_channel'],
            'channel_id': res['selected_channel_id'],
            'channel_source': res['channel_source'],
            'steps': res['effective_params'],
        })
        last_res = res

    return {
        'processed_image': last_res['processed_image'] if last_res else None,
        'labels': last_res['labels'] if last_res else None,
        'measurements': all_rows,
        'effective_params': all_params,
        'selected_channel': last_res['selected_channel'] if last_res else '',
    }


def run_workflow_on_file(path: Path, workflow: WorkflowDefinition) -> dict:
    """Load all series in `path` independently and execute `workflow` across each series."""
    all_series = load_file_series(path)
    all_rows = []
    all_params = []
    last_res = None
    for s_idx, s_name, chs in all_series:
        res = run_workflow_on_series(path, s_idx, s_name, chs, workflow)
        all_rows.extend(res['measurements'])
        all_params.append({'series_index': s_idx, 'series_name': s_name, 'slices': res['effective_params']})
        last_res = res
    return {
        'processed_image': last_res['processed_image'] if last_res else None,
        'labels': last_res['labels'] if last_res else None,
        'measurements': all_rows,
        'effective_params': all_params,
        'selected_channel': last_res['selected_channel'] if last_res else '',
    }


# ---------------------------------------------------------------------------
# ACID Transactional SQLite Batch Store (Review 1.2)
# ---------------------------------------------------------------------------

def make_batch_task_key(
    source_path: Path,
    fingerprint: dict | None,
    series_index: int,
    workflow: WorkflowDefinition,
) -> str:
    payload = {
        'path': str(source_path.resolve()),
        'fingerprint': fingerprint,
        'series_index': int(series_index),
        'workflow': workflow.to_dict(),
        'algo_version': WORKFLOW_ALGO_VERSION,
    }
    blob = json.dumps(payload, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(blob).hexdigest()


class BatchStateStore:
    """Transactional SQLite store guaranteeing crash-safe, idempotent batch resume."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.execute('PRAGMA journal_mode=WAL;')
        self._conn.execute('''
            CREATE TABLE IF NOT EXISTS batch_tasks (
                task_key TEXT PRIMARY KEY,
                source_path TEXT NOT NULL,
                source_id TEXT NOT NULL,
                series_index INTEGER NOT NULL,
                series_name TEXT NOT NULL,
                status TEXT NOT NULL,
                rows_json TEXT NOT NULL,
                params_json TEXT NOT NULL,
                error_text TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        ''')
        self._conn.commit()

    def close(self):
        self._conn.close()

    def get_done_keys(self) -> set[str]:
        cur = self._conn.execute("SELECT task_key FROM batch_tasks WHERE status = 'done'")
        return {row[0] for row in cur.fetchall()}

    def commit_task(
        self,
        *,
        task_key: str,
        source_path: str,
        source_id: str,
        series_index: int,
        series_name: str,
        status: str,
        rows: list[dict],
        params: object,
        error_text: str = '',
    ):
        now = datetime.now().isoformat(timespec='seconds')
        with self._conn:
            self._conn.execute('''
                INSERT OR REPLACE INTO batch_tasks
                (task_key, source_path, source_id, series_index, series_name,
                 status, rows_json, params_json, error_text, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                task_key,
                source_path,
                source_id,
                int(series_index),
                series_name,
                status,
                json.dumps(rows, ensure_ascii=False),
                json.dumps(params, ensure_ascii=False),
                error_text,
                now,
            ))

    def load_records_for_keys(self, ordered_keys: list[str]) -> tuple[list[dict], dict[str, object], list[dict]]:
        """Rebuild all measurement rows, per-task params, and error records from committed SQLite rows."""
        if not ordered_keys:
            return [], {}, []
        placeholders = ','.join('?' for _ in ordered_keys)
        cur = self._conn.execute(
            f'SELECT task_key, source_path, series_index, series_name, status, rows_json, params_json, error_text '
            f'FROM batch_tasks WHERE task_key IN ({placeholders})',
            ordered_keys,
        )
        by_key = {row[0]: row for row in cur.fetchall()}
        all_rows: list[dict] = []
        param_logs: dict[str, object] = {}
        failures: list[dict] = []
        for tk in ordered_keys:
            rec = by_key.get(tk)
            if rec is None:
                continue
            _, src_path, s_idx, s_name, status, rows_j, params_j, err_txt = rec
            unique_key = f'{src_path}::S{s_idx}'
            if status == 'done':
                all_rows.extend(json.loads(rows_j))
                param_logs[unique_key] = {
                    'source_path': src_path,
                    'series_index': s_idx,
                    'series_name': s_name,
                    'task_key': tk,
                    'effective_params': json.loads(params_j),
                }
            else:
                failures.append({
                    'file': src_path,
                    'series_index': s_idx,
                    'series_name': s_name,
                    'task_key': tk,
                    'error': err_txt,
                })
        return all_rows, param_logs, failures


def run_batch_sync(
    files: list[Path],
    workflow: WorkflowDefinition,
    output_dir: Path,
    *,
    resume: bool = True,
    pause_event: threading.Event | None = None,
    cancel_check=None,
    progress_cb=None,
    stop_after: int | None = None,
) -> dict:
    """Execute a resumable, SQLite-transactional batch workflow over `files`.

    Always rebuilds `batch_results.csv`, `batch_results.xlsx`, `batch_params_log.json`,
    and `batch_errors.json` from ALL committed SQLite records for the current batch.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    db_path = output_dir / 'batch_state.sqlite'
    if not resume and db_path.exists():
        db_path.unlink()
    store = BatchStateStore(db_path)
    done_keys = store.get_done_keys() if resume else set()

    ordered_keys: list[str] = []
    executed_now = 0
    skipped_count = 0
    done_count = 0
    cancelled = False

    try:
        for idx, fpath in enumerate(files):
            if pause_event is not None:
                pause_event.wait()
            if cancel_check is not None and cancel_check():
                cancelled = True
                break
            resolved = fpath.resolve()
            fp = file_fingerprint(resolved)
            src_id = f"{resolved}::{fp['quick_sha256'] if fp else 'unknown'}"
            try:
                series_list = load_file_series(resolved)
            except Exception as exc:
                tk = make_batch_task_key(resolved, fp, 0, workflow)
                ordered_keys.append(tk)
                store.commit_task(
                    task_key=tk, source_path=str(resolved), source_id=src_id,
                    series_index=0, series_name='Series 1', status='failed',
                    rows=[], params={}, error_text=str(exc),
                )
                if progress_cb:
                    progress_cb(idx, len(files), fpath.name, f'Failed: {exc}')
                continue

            file_statuses = []
            for s_idx, s_name, chs in series_list:
                if pause_event is not None:
                    pause_event.wait()
                if cancel_check is not None and cancel_check():
                    cancelled = True
                    break
                if stop_after is not None and executed_now >= stop_after:
                    cancelled = True
                    break
                tk = make_batch_task_key(resolved, fp, s_idx, workflow)
                ordered_keys.append(tk)
                if tk in done_keys:
                    skipped_count += 1
                    done_count += 1
                    file_statuses.append('Skipped (resumed)')
                    continue
                if progress_cb:
                    progress_cb(idx, len(files), fpath.name, f'Running {s_name}…')
                try:
                    res = run_workflow_on_series(
                        resolved, s_idx, s_name, chs, workflow,
                        source_id=src_id, cancel_check=cancel_check,
                    )
                    store.commit_task(
                        task_key=tk, source_path=str(resolved), source_id=src_id,
                        series_index=s_idx, series_name=s_name, status='done',
                        rows=res['measurements'], params=res['effective_params'],
                    )
                    done_keys.add(tk)
                    done_count += 1
                    executed_now += 1
                    file_statuses.append(f"Done ({len(res['measurements'])} rows)")
                except InterruptedError:
                    cancelled = True
                    file_statuses.append('Cancelled')
                    break
                except Exception as exc:
                    store.commit_task(
                        task_key=tk, source_path=str(resolved), source_id=src_id,
                        series_index=s_idx, series_name=s_name, status='failed',
                        rows=[], params={}, error_text=str(exc),
                    )
                    executed_now += 1
                    file_statuses.append(f'Failed: {exc}')
            if progress_cb and file_statuses:
                progress_cb(idx, len(files), fpath.name, '; '.join(file_statuses))
            if cancelled:
                break

        # Rebuild final outputs deterministically from ALL committed SQLite records.
        # Protect prior complete summary tables on cancel (Item 11): write atomically via temp file
        # and NEVER delete/overwrite complete batch_results.* when cancelled!
        all_rows, param_logs, failures = store.load_records_for_keys(ordered_keys)

        def _atomic_export_table(target: Path, rows_data: list[dict]):
            tmp_t = target.with_name(f'{target.stem}.{uuid.uuid4().hex[:8]}.tmp{target.suffix}')
            try:
                export_measurement_rows(tmp_t, rows_data)
                os.replace(tmp_t, target)
            except Exception:
                if tmp_t.exists():
                    try:
                        tmp_t.unlink()
                    except OSError:
                        pass
                raise

        if cancelled:
            if all_rows:
                _atomic_export_table(output_dir / 'batch_results_partial.xlsx', all_rows)
                _atomic_export_table(output_dir / 'batch_results_partial.csv', all_rows)
        else:
            if all_rows:
                _atomic_export_table(output_dir / 'batch_results.xlsx', all_rows)
                _atomic_export_table(output_dir / 'batch_results.csv', all_rows)
                for partial_f in (output_dir / 'batch_results_partial.csv', output_dir / 'batch_results_partial.xlsx'):
                    if partial_f.exists():
                        partial_f.unlink()
            else:
                for stale in (output_dir / 'batch_results.csv', output_dir / 'batch_results.xlsx'):
                    if stale.exists():
                        stale.unlink()
        log_payload = {
            'cancelled': bool(cancelled),
            'completed': done_count,
            'skipped': skipped_count,
            'failed': len(failures),
            'records': param_logs,
        } if cancelled else param_logs
        (output_dir / 'batch_params_log.json').write_text(
            json.dumps(log_payload, indent=2, ensure_ascii=False), encoding='utf-8'
        )
        if failures:
            (output_dir / 'batch_errors.json').write_text(
                json.dumps(failures, indent=2, ensure_ascii=False), encoding='utf-8'
            )
        elif (output_dir / 'batch_errors.json').exists():
            (output_dir / 'batch_errors.json').unlink()
    finally:
        store.close()

    return {
        'rows': len(all_rows),
        'measurements': all_rows,
        'completed': done_count,
        'skipped': skipped_count,
        'failed': len(failures),
        'failures': failures,
        'cancelled': cancelled,
        'output_dir': str(output_dir),
        'task_keys': ordered_keys,
    }


# ---------------------------------------------------------------------------
# Operation History Manager & Collapsible History Panel
# ---------------------------------------------------------------------------

class HistoryManager:
    """Session-wide operation recorder that converts user actions into reusable Workflows."""

    def __init__(self):
        self.entries: list[dict] = []

    def record(self, step_type: str, label: str, params: dict, *, channel: str = '', units: str = 'px'):
        self.entries.append({
            'timestamp': datetime.now().strftime('%H:%M:%S'),
            'step_type': step_type,
            'label': label,
            'channel': channel,
            'params': dict(params),
            'units': units,
        })

    def to_workflow(self, name: str = 'Recorded Workflow') -> WorkflowDefinition:
        steps: list[WorkflowStep] = []
        unsupported: list[dict] = []
        last_ch = None
        for entry in self.entries:
            ch = entry.get('channel')
            if ch and ch != last_ch:
                steps.append(WorkflowStep('select_channel', {'selector_mode': 'name', 'channel': ch}))
                last_ch = ch
            st = entry['step_type']
            if st in WORKFLOW_STEP_TYPES:
                steps.append(WorkflowStep(st, dict(entry.get('params') or {}), units=entry.get('units', 'px')))
            else:
                unsupported.append({
                    'step_type': st,
                    'label': entry.get('label', st),
                    'channel': ch or '',
                    'reason': f'Step type {st!r} is not supported for automated workflow replay.',
                })
        return WorkflowDefinition(name=name, steps=steps, unsupported_steps=unsupported)

    def clear(self):
        self.entries.clear()


class HistoryPanel(QWidget):
    """Collapsible History panel beneath Results with one-click Save as Workflow."""

    open_workflow_requested = Signal(object)

    def __init__(self, manager: HistoryManager, parent=None):
        super().__init__(parent)
        self.manager = manager
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)

        self.header = QToolButton()
        self.header.setCheckable(True)
        self.header.setArrowType(Qt.ArrowType.RightArrow)
        self.header.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.header.setText('History (0)')
        self.header.toggled.connect(self._toggle)
        layout.addWidget(self.header)

        self.body = QWidget()
        body = QVBoxLayout(self.body)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(3)

        self.list_widget = QListWidget(self.body)
        self.list_widget.setMaximumHeight(130)
        body.addWidget(self.list_widget)

        row = QHBoxLayout()
        save_wf = QPushButton('Save as Workflow…')
        save_wf.clicked.connect(self._save_as_workflow)
        clear_btn = QPushButton('Clear')
        clear_btn.clicked.connect(self._clear)
        row.addWidget(save_wf)
        row.addWidget(clear_btn)
        body.addLayout(row)

        layout.addWidget(self.body)
        self.body.hide()

    def _toggle(self, expanded: bool):
        self.body.setVisible(expanded)
        self.header.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)

    def refresh(self):
        entries = self.manager.entries
        self.header.setText(f'History ({len(entries)})')
        self.list_widget.clear()
        for idx, e in enumerate(entries, start=1):
            ch_tag = f"[{e['channel']}] " if e.get('channel') else ''
            self.list_widget.addItem(f"{idx:02d}  {e['timestamp']}  {ch_tag}{e['label']}")

    def _save_as_workflow(self):
        wf = self.manager.to_workflow('Recorded Analysis Workflow')
        self.open_workflow_requested.emit(wf)

    def _clear(self):
        self.manager.clear()
        self.refresh()


# ---------------------------------------------------------------------------
# Workflow Editor & Resumable Batch Runner Dialogs
# ---------------------------------------------------------------------------

class _StepEditDialog(QDialog):
    def __init__(self, step: WorkflowStep | None = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Workflow Step')
        form = QFormLayout(self)
        self.type_combo = QComboBox()
        for k, v in WORKFLOW_STEP_TYPES.items():
            self.type_combo.addItem(v, k)
        if step is not None:
            idx = self.type_combo.findData(step.step_type)
            if idx >= 0:
                self.type_combo.setCurrentIndex(idx)
        self.params_edit = QLineEdit(json.dumps(step.params if step else {}, ensure_ascii=False))
        self.params_edit.setToolTip(
            'JSON parameters, e.g. {"selector_mode": "name", "channel": "488"} or {"selector_mode": "index", "channel_index": 0}'
        )
        self.units_combo = QComboBox()
        self.units_combo.addItems(('px', 'µm'))
        if step is not None:
            self.units_combo.setCurrentText(step.units)
        self.type_combo.currentIndexChanged.connect(self._fill_defaults)
        if step is None:
            self._fill_defaults()
        form.addRow('Step Type', self.type_combo)
        form.addRow('Parameters (JSON)', self.params_edit)
        form.addRow('Spatial Units', self.units_combo)
        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        form.addRow(btns)

    def _fill_defaults(self):
        st = self.type_combo.currentData()
        defaults = {
            'select_channel': {'selector_mode': 'name', 'channel': '488'},
            'rolling_ball': {'radius': 25.0},
            'gaussian': {'sigma': 1.2},
            'median': {'radius': 2.0},
            'unsharp': {'radius': 2.0, 'amount': 1.0},
            'hot_pixel': {'threshold_sigma': 5.0, 'size': 3},
            'clahe': {'clip_limit': 0.02},
            'threshold': {'method': 'Otsu', 'fill_holes': True, 'remove_small': True},
            'filter_objects': {'min_area': 0.5, 'area_unit': 'um'},
            'measure': {},
        }
        self.params_edit.setText(json.dumps(defaults.get(st, {}), ensure_ascii=False))

    def get_step(self) -> WorkflowStep:
        try:
            params = json.loads(self.params_edit.text() or '{}')
            if not isinstance(params, dict):
                params = {}
        except json.JSONDecodeError:
            params = {}
        return WorkflowStep(
            step_type=self.type_combo.currentData(),
            params=params,
            units=self.units_combo.currentText(),
            enabled=True,
        )


class _BatchWorker(QThread):
    progress = Signal(int, int, str, str)
    finished_batch = Signal(dict)

    def __init__(self, files: list[Path], workflow: WorkflowDefinition, output_dir: Path, resume: bool):
        super().__init__()
        self.files = files
        self.workflow = workflow
        self.output_dir = output_dir
        self.resume = resume
        self._pause_event = threading.Event()
        self._pause_event.set()
        self._cancel = False

    def pause(self):
        self._pause_event.clear()

    def resume_work(self):
        self._pause_event.set()

    def cancel(self):
        self._cancel = True
        self._pause_event.set()

    def run(self):
        summary = run_batch_sync(
            self.files,
            self.workflow,
            self.output_dir,
            resume=self.resume,
            pause_event=self._pause_event,
            cancel_check=lambda: self._cancel,
            progress_cb=lambda idx, total, name, status: self.progress.emit(idx, total, name, status),
        )
        self.finished_batch.emit(summary)


class BatchRunnerDialog(QDialog):
    """Folder batch processor backed by ACID SQLite checkpointing."""

    def __init__(self, workflow: WorkflowDefinition, parent=None):
        super().__init__(parent)
        self.workflow = workflow
        self._worker: _BatchWorker | None = None
        self._paused = False
        self.setWindowTitle(f'Run Batch — {workflow.name}')
        self.resize(700, 480)
        layout = QVBoxLayout(self)

        form = QFormLayout()
        in_row = QHBoxLayout()
        self.in_edit = QLineEdit()
        in_btn = QPushButton('Browse…')
        in_btn.clicked.connect(self._pick_in)
        in_row.addWidget(self.in_edit, 1)
        in_row.addWidget(in_btn)
        form.addRow('Input Folder', in_row)

        out_row = QHBoxLayout()
        self.out_edit = QLineEdit()
        out_btn = QPushButton('Browse…')
        out_btn.clicked.connect(self._pick_out)
        out_row.addWidget(self.out_edit, 1)
        out_row.addWidget(out_btn)
        form.addRow('Output Folder', out_row)

        self.pattern_edit = QLineEdit('*.nd2;*.tif;*.tiff')
        form.addRow('File Patterns', self.pattern_edit)
        self.resume_cb = QCheckBox('Resume from SQLite checkpoint (rebuilds full CSV/XLSX from committed tasks)')
        self.resume_cb.setChecked(True)
        form.addRow(self.resume_cb)
        layout.addLayout(form)

        self.table = QTableWidget(0, 2, self)
        self.table.setHorizontalHeaderLabels(('File', 'Status'))
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        layout.addWidget(self.table, 1)

        self.progress = QProgressBar(self)
        layout.addWidget(self.progress)

        btns = QHBoxLayout()
        self.start_btn = QPushButton('Start Batch')
        self.start_btn.clicked.connect(self._start)
        self.pause_btn = QPushButton('Pause')
        self.pause_btn.setEnabled(False)
        self.pause_btn.clicked.connect(self._toggle_pause)
        self.cancel_btn = QPushButton('Cancel')
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._cancel)
        close_btn = QPushButton('Close')
        close_btn.clicked.connect(self.accept)
        for b in (self.start_btn, self.pause_btn, self.cancel_btn):
            btns.addWidget(b)
        btns.addStretch(1)
        btns.addWidget(close_btn)
        layout.addLayout(btns)

    def _pick_in(self):
        d = QFileDialog.getExistingDirectory(self, 'Select Input Folder')
        if d:
            self.in_edit.setText(d)
            if not self.out_edit.text():
                self.out_edit.setText(str(Path(d) / 'lutify_batch_output'))

    def _pick_out(self):
        d = QFileDialog.getExistingDirectory(self, 'Select Output Folder')
        if d:
            self.out_edit.setText(d)

    def _start(self):
        in_dir = Path(self.in_edit.text().strip())
        out_dir = Path(self.out_edit.text().strip())
        if not in_dir.is_dir():
            QMessageBox.warning(self, 'Batch Process', 'Select a valid input folder.')
            return
        out_dir.mkdir(parents=True, exist_ok=True)
        patterns = [p.strip() for p in self.pattern_edit.text().split(';') if p.strip()]
        files = sorted({p for pat in patterns for p in in_dir.glob(pat) if p.is_file()})
        if not files:
            QMessageBox.information(self, 'Batch Process', 'No matching microscopy files found.')
            return

        self.table.setRowCount(len(files))
        for r, f in enumerate(files):
            self.table.setItem(r, 0, QTableWidgetItem(f.name))
            self.table.setItem(r, 1, QTableWidgetItem('Pending'))
        self.progress.setRange(0, len(files))
        self.progress.setValue(0)
        self.start_btn.setEnabled(False)
        self.pause_btn.setEnabled(True)
        self.cancel_btn.setEnabled(True)

        self._worker = _BatchWorker(files, self.workflow, out_dir, self.resume_cb.isChecked())
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_batch.connect(self._on_finished)
        self._worker.start()

    def _on_progress(self, idx: int, total: int, _name: str, status: str):
        if 0 <= idx < self.table.rowCount():
            self.table.setItem(idx, 1, QTableWidgetItem(status))
        if not status.startswith('Running'):
            self.progress.setValue(min(total, idx + 1))

    def _toggle_pause(self):
        if self._worker is None:
            return
        self._paused = not self._paused
        if self._paused:
            self._worker.pause()
            self.pause_btn.setText('Resume')
        else:
            self._worker.resume_work()
            self.pause_btn.setText('Pause')

    def _cancel(self):
        if self._worker is not None:
            self._worker.cancel()

    def _on_finished(self, summary: dict):
        self.start_btn.setEnabled(True)
        self.pause_btn.setEnabled(False)
        self.cancel_btn.setEnabled(False)
        self.pause_btn.setText('Pause')
        self._paused = False
        msg = f"Batch finished: {summary['rows']} measurement rows exported to:\n{summary['output_dir']}"
        if summary['failures']:
            msg += f"\n\n{len(summary['failures'])} task(s) failed (logged to batch_errors.json)."
        if summary['cancelled']:
            msg += '\n\nBatch was cancelled safely at task boundary; SQLite state saved for resume.'
        QMessageBox.information(self, 'Batch Process Complete', msg)


class WorkflowEditorDialog(QDialog):
    """Visual workflow editor with explicit frame/projection scope, step editing, and batch launch."""

    run_current_requested = Signal(object)

    def __init__(self, workflow: WorkflowDefinition | None = None, parent=None):
        super().__init__(parent)
        self.workflow = workflow or WorkflowDefinition('Crystal Analysis', [
            WorkflowStep('select_channel', {'selector_mode': 'name', 'channel': '488'}),
            WorkflowStep('rolling_ball', {'radius': 25.0}, units='px'),
            WorkflowStep('gaussian', {'sigma': 1.2}, units='px'),
            WorkflowStep('threshold', {'method': 'Otsu', 'fill_holes': True}),
            WorkflowStep('filter_objects', {'min_area': 0.5, 'area_unit': 'um'}),
            WorkflowStep('measure', {}),
        ])
        self.setWindowTitle('Workflow Editor & Batch Process')
        self.resize(650, 480)
        layout = QVBoxLayout(self)

        top = QHBoxLayout()
        top.addWidget(QLabel('Workflow:'))
        self.name_edit = QLineEdit(self.workflow.name)
        top.addWidget(self.name_edit, 1)
        load_btn = QPushButton('Load…')
        load_btn.clicked.connect(self._load)
        top.addWidget(load_btn)
        layout.addLayout(top)

        # Explicit Frame / Projection scope bar
        scope_row = QHBoxLayout()
        scope_row.addWidget(QLabel('Frames:'))
        self.frame_mode_combo = QComboBox()
        for code, label in (('all', 'All Frames / Slices'), ('first', 'First Plane Only'),
                            ('range', 'Frame Range'), ('projection', 'Projection')):
            self.frame_mode_combo.addItem(label, code)
        idx = self.frame_mode_combo.findData(self.workflow.frame_mode)
        if idx >= 0:
            self.frame_mode_combo.setCurrentIndex(idx)
        scope_row.addWidget(self.frame_mode_combo)

        self.proj_axis_combo = QComboBox()
        self.proj_axis_combo.addItems(('Z', 'T'))
        self.proj_axis_combo.setCurrentText(self.workflow.projection_axis)
        self.proj_mode_combo = QComboBox()
        self.proj_mode_combo.addItems(('none', 'max', 'mean', 'min', 'median'))
        self.proj_mode_combo.setCurrentText(self.workflow.projection_mode)
        scope_row.addWidget(QLabel('Proj:'))
        scope_row.addWidget(self.proj_axis_combo)
        scope_row.addWidget(self.proj_mode_combo)
        scope_row.addStretch(1)
        layout.addLayout(scope_row)

        self.tree = QTreeWidget(self)
        self.tree.setColumnCount(3)
        self.tree.setHeaderLabels(('#', 'Step', 'Parameters'))
        self.tree.setRootIsDecorated(False)
        self.tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.tree.header().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.tree.header().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.tree.itemChanged.connect(self._on_check_changed)
        self.tree.itemDoubleClicked.connect(self._edit_step)
        layout.addWidget(self.tree, 1)

        step_btns = QHBoxLayout()
        add_btn = QPushButton('Add Step')
        add_btn.clicked.connect(self._add_step)
        edit_btn = QPushButton('Edit Step')
        edit_btn.clicked.connect(self._edit_step)
        del_btn = QPushButton('Remove Step')
        del_btn.clicked.connect(self._delete_step)
        up_btn = QPushButton('↑')
        up_btn.clicked.connect(lambda: self._move_step(-1))
        dn_btn = QPushButton('↓')
        dn_btn.clicked.connect(lambda: self._move_step(1))
        for b in (add_btn, edit_btn, del_btn, up_btn, dn_btn):
            step_btns.addWidget(b)
        step_btns.addStretch(1)
        layout.addLayout(step_btns)

        act_btns = QHBoxLayout()
        save_btn = QPushButton('Save Workflow…')
        save_btn.clicked.connect(self._save)
        run_cur = QPushButton('Run on Current Image')
        run_cur.clicked.connect(self._run_current)
        run_batch = QPushButton('Run Batch…')
        run_batch.setDefault(True)
        run_batch.clicked.connect(self._run_batch)
        close_btn = QPushButton('Close')
        close_btn.clicked.connect(self.accept)
        for b in (save_btn, run_cur, run_batch):
            act_btns.addWidget(b)
        act_btns.addStretch(1)
        act_btns.addWidget(close_btn)
        layout.addLayout(act_btns)
        self._refresh()

    def _refresh(self):
        with QSignalBlocker(self.tree):
            self.tree.clear()
            for idx, step in enumerate(self.workflow.steps, start=1):
                item = QTreeWidgetItem(self.tree, [
                    f'{idx:02d}',
                    WORKFLOW_STEP_TYPES.get(step.step_type, step.step_type),
                    step.summary(),
                ])
                item.setCheckState(0, Qt.CheckState.Checked if step.enabled else Qt.CheckState.Unchecked)
                item.setData(0, Qt.ItemDataRole.UserRole, idx - 1)

    def _on_check_changed(self, item, column):
        if column == 0:
            idx = item.data(0, Qt.ItemDataRole.UserRole)
            if 0 <= idx < len(self.workflow.steps):
                self.workflow.steps[idx].enabled = item.checkState(0) == Qt.CheckState.Checked

    def _add_step(self):
        dlg = _StepEditDialog(parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.workflow.steps.append(dlg.get_step())
            self._refresh()

    def _edit_step(self, *_args):
        item = self.tree.currentItem()
        if item is None:
            return
        idx = item.data(0, Qt.ItemDataRole.UserRole)
        dlg = _StepEditDialog(self.workflow.steps[idx], parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            step = dlg.get_step()
            step.enabled = self.workflow.steps[idx].enabled
            self.workflow.steps[idx] = step
            self._refresh()

    def _delete_step(self):
        item = self.tree.currentItem()
        if item is None:
            return
        idx = item.data(0, Qt.ItemDataRole.UserRole)
        if 0 <= idx < len(self.workflow.steps):
            self.workflow.steps.pop(idx)
            self._refresh()

    def _move_step(self, delta: int):
        item = self.tree.currentItem()
        if item is None:
            return
        idx = item.data(0, Qt.ItemDataRole.UserRole)
        new_idx = idx + delta
        if 0 <= new_idx < len(self.workflow.steps):
            steps = self.workflow.steps
            steps[idx], steps[new_idx] = steps[new_idx], steps[idx]
            self._refresh()
            self.tree.setCurrentItem(self.tree.topLevelItem(new_idx))

    def _sync_fields(self):
        self.workflow.name = self.name_edit.text().strip() or 'Workflow'
        self.workflow.frame_mode = self.frame_mode_combo.currentData() or 'all'
        self.workflow.projection_axis = self.proj_axis_combo.currentText()
        self.workflow.projection_mode = self.proj_mode_combo.currentText()

    def _save(self):
        self._sync_fields()
        path, _ = QFileDialog.getSaveFileName(self, 'Save Workflow', f'{self.workflow.name}.lutify-workflow.json', 'Workflow JSON (*.json)')
        if path:
            self.workflow.save(path)

    def _load(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Load Workflow', '', 'Workflow JSON (*.json)')
        if path:
            try:
                self.workflow = WorkflowDefinition.load(path)
                self.name_edit.setText(self.workflow.name)
                idx = self.frame_mode_combo.findData(self.workflow.frame_mode)
                if idx >= 0:
                    self.frame_mode_combo.setCurrentIndex(idx)
                self.proj_axis_combo.setCurrentText(self.workflow.projection_axis)
                self.proj_mode_combo.setCurrentText(self.workflow.projection_mode)
                self._refresh()
            except Exception as exc:
                QMessageBox.warning(self, 'Could Not Load Workflow', str(exc))

    def _run_current(self):
        self._sync_fields()
        self.run_current_requested.emit(self.workflow)

    def _run_batch(self):
        self._sync_fields()
        dlg = BatchRunnerDialog(self.workflow, parent=self)
        dlg.exec()
