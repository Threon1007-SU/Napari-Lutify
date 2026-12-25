"""Byte-budgeted raw 2D plane cache shared by status bar, magnifier, ROI tools, and histograms."""

from __future__ import annotations

from collections import OrderedDict
import numpy as np


class SharedPlaneCache:
    """LRU cache for raw 2D microscopy planes keyed by source/revision/slice/projection.

    Guarantees zero duplicate Dask/ND2/TIFF reads across mouse hover, magnifier,
    histogram, ROI measurement, and colocalization on the same displayed frame.
    """

    def __init__(self, max_bytes: int = 128 * 1024 * 1024):
        self.max_bytes = max(1 * 1024 * 1024, int(max_bytes))
        self._entries: OrderedDict[tuple, np.ndarray] = OrderedDict()
        self._current_bytes = 0
        self.hits = 0
        self.misses = 0

    @property
    def bytes_used(self) -> int:
        return self._current_bytes

    def clear(self):
        self._entries.clear()
        self._current_bytes = 0

    def invalidate_layer(self, layer_id: int):
        for k in [key for key in self._entries if key[0] == layer_id]:
            arr = self._entries.pop(k)
            self._current_bytes -= arr.nbytes

    def make_key(
        self,
        layer,
        *,
        data_revision: int = 0,
        non_spatial_step: tuple = (),
        resolution_level: int = 0,
        projection_mode: str = 'none',
        margins: tuple = (),
        dims_order: tuple = (),
    ) -> tuple:
        meta = getattr(layer, 'metadata', {}) or {}
        src_path = getattr(getattr(layer, 'source', None), 'path', None) or ''
        scene = meta.get('napari_lutify_scene', meta.get('napari_lutify_document_scene', 0))
        ch_idx = meta.get('channel_index', layer.name)
        return (
            id(layer),
            str(src_path),
            id(layer.data),
            int(data_revision),
            scene,
            ch_idx,
            tuple(non_spatial_step),
            int(resolution_level),
            str(projection_mode),
            tuple(margins),
            tuple(dims_order),
        )

    def get_or_load(self, key: tuple, loader) -> np.ndarray:
        cached = self._entries.get(key)
        if cached is not None:
            self.hits += 1
            self._entries.move_to_end(key)
            return cached
        self.misses += 1
        arr = np.asarray(loader())
        nbytes = int(arr.nbytes)
        if nbytes <= self.max_bytes:
            while self._entries and self._current_bytes + nbytes > self.max_bytes:
                _, evicted = self._entries.popitem(last=False)
                self._current_bytes -= evicted.nbytes
            self._entries[key] = arr
            self._current_bytes += nbytes
        return arr


# Shared singleton used by display/hover/histogram/magnifier helpers
PLANE_CACHE = SharedPlaneCache()


def invalidate_layer_planes(layer) -> None:
    """Evict all cached raw planes belonging to `layer`."""
    PLANE_CACHE.invalidate_layer(id(layer))


_AXIS_ALIASES = {
    't': 't', 'time': 't',
    'z': 'z', 'depth': 'z',
    'p': 'p', 'pos': 'p', 'position': 'p', 'fov': 'p',
    's': 's', 'series': 's', 'scene': 's',
    'c': 'c', 'channel': 'c',
}


def _norm_axis_key(label) -> str:
    raw = str(label).strip().casefold()
    return _AXIS_ALIASES.get(raw, raw)


def resolve_layer_lead_indices(
    layer,
    *,
    t_index: int | None = None,
    z_index: int | None = None,
    axis_indices: dict[str, int] | None = None,
    step_override: tuple | None = None,
    dims=None,
) -> tuple[tuple[int, ...], list[tuple[int, str, int]]]:
    """Resolve leading non-spatial slice indices for `layer` and list any unresolved non-singleton axes.

    Returns `(lead_indices, unresolved)` where each unresolved entry is `(axis_pos, axis_label, axis_size)`.
    """
    data = layer.data[0] if getattr(layer, 'multiscale', False) else layer.data
    spatial = 3 if getattr(layer, 'rgb', False) else 2
    lead = max(0, data.ndim - spatial)
    raw_labels = list(getattr(layer, 'axis_labels', ()))
    axes = [_norm_axis_key(raw_labels[i]) if i < len(raw_labels) else f'axis_{i}' for i in range(lead)]
    t_ax = next((i for i, a in enumerate(axes) if a == 't'), None)
    z_ax = next((i for i, a in enumerate(axes) if a == 'z'), None)

    norm_map: dict[str, int] = {}
    if axis_indices:
        for k, v in axis_indices.items():
            if v is not None:
                norm_map[_norm_axis_key(k)] = int(v)
                norm_map[str(k).strip().casefold()] = int(v)

    if step_override is not None and len(step_override) == lead:
        lead_indices = tuple(
            max(0, min(int(step_override[ax]), max(0, int(data.shape[ax]) - 1)))
            for ax in range(lead)
        )
        return lead_indices, []

    lead_indices_list: list[int] = []
    unresolved: list[tuple[int, str, int]] = []
    for ax in range(lead):
        size = int(data.shape[ax])
        ax_norm = axes[ax]
        ax_raw = str(raw_labels[ax]).strip() if ax < len(raw_labels) and str(raw_labels[ax]).strip() else f'Axis {ax}'
        pos_key = f'axis_{ax}'
        resolved = False
        idx = 0
        if ax_norm in norm_map:
            idx = norm_map[ax_norm]
            resolved = True
        elif ax == t_ax and t_index is not None:
            idx = int(t_index)
            resolved = True
        elif ax == z_ax and z_index is not None:
            idx = int(z_index)
            resolved = True
        elif pos_key in norm_map:
            idx = norm_map[pos_key]
            resolved = True
        elif dims is not None:
            offset = dims.ndim - layer.ndim
            d_ax = ax + offset
            if 0 <= d_ax < dims.ndim:
                idx = int(dims.current_step[d_ax])
                resolved = True
        if not resolved and size > 1:
            unresolved.append((ax, ax_raw, size))
        lead_indices_list.append(max(0, min(int(idx), max(0, size - 1))))
    return tuple(lead_indices_list), unresolved


def get_cached_2d_plane(
    layer,
    *,
    t_index: int | None = None,
    z_index: int | None = None,
    axis_indices: dict[str, int] | None = None,
    step_override: tuple | None = None,
    data_revision: int = 0,
    dims=None,
) -> np.ndarray:
    """Return a cached raw 2D (or 2D RGB) plane for `layer` without re-evaluating Dask tasks.

    If `layer._slice.image.raw` already matches the requested slice on a non-projected
    view, reuse it directly without triggering a second Dask/file read.
    """
    data = layer.data[0] if getattr(layer, 'multiscale', False) else layer.data
    spatial = 3 if getattr(layer, 'rgb', False) else 2
    lead = max(0, data.ndim - spatial)
    lead_indices, _ = resolve_layer_lead_indices(
        layer,
        t_index=t_index,
        z_index=z_index,
        axis_indices=axis_indices,
        step_override=step_override,
        dims=dims,
    )

    proj_mode = str(getattr(layer, 'projection_mode', 'none'))
    margins = ()
    if dims is not None and proj_mode != 'none':
        offset = dims.ndim - layer.ndim
        margins = tuple(
            (float(dims.margin_left[ax + offset]), float(dims.margin_right[ax + offset]))
            for ax in range(lead)
            if 0 <= ax + offset < dims.ndim
        )

    res_level = int(getattr(layer, 'data_level', 0)) if getattr(layer, 'multiscale', False) else 0
    dims_order = tuple(int(a) for a in dims.order) if dims is not None else ()
    key = PLANE_CACHE.make_key(
        layer,
        data_revision=data_revision,
        non_spatial_step=lead_indices,
        resolution_level=res_level,
        projection_mode=proj_mode,
        margins=margins,
        dims_order=dims_order,
    )

    def _load():
        # Reuse napari's already-materialized slice when the step matches current viewer slice!
        try:
            sliced = getattr(layer._slice, 'image', None)
            if sliced is not None and sliced.raw is not None and sliced.raw.size > 0:
                slice_req_step = None
                if dims is not None:
                    offset = dims.ndim - layer.ndim
                    cur_lead = tuple(
                        max(0, min(int(dims.current_step[ax + offset]), int(data.shape[ax]) - 1))
                        for ax in range(lead)
                        if 0 <= ax + offset < dims.ndim
                    )
                    if len(cur_lead) == lead:
                        slice_req_step = cur_lead
                if lead == 0 or slice_req_step == lead_indices:
                    raw = np.asarray(sliced.raw)
                    if raw.shape[:2] == tuple(data.shape[-spatial:-spatial + 2]) or raw.ndim == spatial:
                        return raw
        except Exception:
            pass
        if lead == 0:
            return np.asarray(data)
        sel = (*lead_indices, *(slice(None),) * spatial)
        return np.asarray(data[sel])

    return PLANE_CACHE.get_or_load(key, _load)
