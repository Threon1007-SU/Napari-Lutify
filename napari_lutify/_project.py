"""Project persistence (.lutify), content-addressed immutable assets, atomic auto-save, and crash recovery (Section IX)."""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import uuid
import zipfile

import numpy as np
from napari.layers import Image, Labels, Points, Shapes
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QDialog, QDialogButtonBox, QFileDialog, QHBoxLayout, QHeaderView, QLabel,
    QListWidget, QListWidgetItem, QPushButton, QTableWidget, QTableWidgetItem,
    QTextEdit, QVBoxLayout,
)

from ._lut_controls import _BASE_COLORMAPS, _DISPLAY_FLAGS
from ._reader import lutify_metadata


PROJECT_SCHEMA_VERSION = 2
MAX_RECENT_PROJECTS = 12
MAX_VERSION_SNAPSHOTS = 15


def lutify_app_dir() -> Path:
    base = os.environ.get('LOCALAPPDATA') or os.environ.get('XDG_CONFIG_HOME') or str(Path.home() / '.config')
    root = Path(base) / 'napari-lutify'
    root.mkdir(parents=True, exist_ok=True)
    return root


def autosave_dir() -> Path:
    d = lutify_app_dir() / 'autosave'
    d.mkdir(parents=True, exist_ok=True)
    return d


def _recent_file() -> Path:
    return lutify_app_dir() / 'recent_projects.json'


def load_recent_projects() -> list[str]:
    p = _recent_file()
    if not p.exists():
        return []
    try:
        items = json.loads(p.read_text(encoding='utf-8'))
        return [str(x) for x in items if isinstance(x, str)]
    except Exception:
        return []


def record_recent_project(path: str | Path):
    resolved = str(Path(path).resolve())
    recent = [p for p in load_recent_projects() if p != resolved]
    recent.insert(0, resolved)
    del recent[MAX_RECENT_PROJECTS:]
    try:
        _recent_file().write_text(json.dumps(recent, indent=2, ensure_ascii=False), encoding='utf-8')
    except OSError:
        pass


def file_fingerprint(path: str | Path | None) -> dict | None:
    """Fast file identifier (size + first/last 64 KB hash) without reading multi-GB ND2s."""
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    try:
        size = p.stat().st_size
        h = hashlib.sha256()
        with open(p, 'rb') as f:
            h.update(f.read(65536))
            if size > 65536:
                f.seek(max(0, size - 65536))
                h.update(f.read(65536))
        return {'size': size, 'quick_sha256': h.hexdigest()[:24]}
    except OSError:
        return None


def _atomic_write_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.{uuid.uuid4().hex[:8]}.tmp')
    try:
        tmp.write_text(text, encoding='utf-8')
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def _array_content_hash(arr: np.ndarray) -> str:
    """Deterministic content hash for immutable asset deduplication."""
    contiguous = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(contiguous.dtype.str.encode('ascii'))
    h.update(repr(contiguous.shape).encode('ascii'))
    h.update(memoryview(contiguous))
    return h.hexdigest()[:32]


def cleanup_temp_files(directory: Path) -> None:
    """Remove any leftover temporary project/asset files after a cancelled write."""
    if not directory.is_dir():
        return
    for pattern in ('*.tmp', '*.tmp.npz'):
        for p in directory.glob(pattern):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass


def write_immutable_asset(
    arr: np.ndarray,
    assets_dir: Path,
    prefix: str = 'asset',
    *,
    cancel_check=None,
) -> tuple[str, str]:
    """Write an immutable content-addressed `.npz` asset, reusing untouched if unchanged.

    Writes to a temp file, verifies readability + shape/dtype integrity, then atomically
    promotes into `assets_dir`. Cleans temp files on any error or cancellation.
    Returns (filename, content_sha256).
    """
    assets_dir.mkdir(parents=True, exist_ok=True)
    if cancel_check is not None and cancel_check():
        raise InterruptedError('Project save cancelled')
    digest = _array_content_hash(arr)
    fname = f'{prefix}_{digest}.npz'
    target = assets_dir / fname
    if target.is_file():
        # Reuse existing immutable asset without re-compressing or overwriting
        return fname, digest

    tmp = assets_dir / f'.{fname}.{uuid.uuid4().hex[:8]}.tmp.npz'
    try:
        with open(tmp, 'wb') as fh:
            np.savez_compressed(fh, data=arr)
        if cancel_check is not None and cancel_check():
            raise InterruptedError('Project save cancelled')
        # Verify integrity before promoting
        with np.load(tmp) as check:
            loaded = check['data']
            if loaded.shape != arr.shape or loaded.dtype != arr.dtype:
                raise OSError(f'Asset integrity check failed for {fname}')
        if cancel_check is not None and cancel_check():
            raise InterruptedError('Project save cancelled')
        os.replace(tmp, target)
    except BaseException:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise
    return fname, digest


def resolve_assets_dir(manifest: dict, project_file: Path) -> Path:
    """Resolve the shared immutable asset root for a project or any of its history snapshots."""
    rel = manifest.get('assets_root_relative')
    if rel:
        cand = (project_file.parent / rel).resolve()
        if cand.is_dir():
            return cand
    abs_root = manifest.get('assets_root')
    if abs_root:
        cand = Path(abs_root)
        if cand.is_dir():
            return cand
    direct = project_file.with_suffix('.lutify.assets')
    if direct.is_dir():
        return direct
    # If loading a snapshot inside `<stem>.lutify.history/`, look at sibling `<stem>.lutify.assets`
    if project_file.parent.name.endswith('.lutify.history'):
        sibling = project_file.parent.with_suffix('.assets')
        if sibling.is_dir():
            return sibling
    return direct


def _referenced_assets_in_manifest(manifest: dict) -> set[str]:
    refs: set[str] = set()
    for fentry in manifest.get('files', []):
        for sc in (fentry.get('scenes') or {}).values():
            for ann in sc.get('annotations', []):
                asset = ann.get('asset')
                if asset:
                    refs.add(str(asset))
    return refs


def prune_unreferenced_assets(project_path: Path, assets_dir: Path):
    """Garbage-collect only assets referenced by ZERO retained manifests (current + all history snapshots)."""
    if not assets_dir.is_dir():
        return
    keep: set[str] = set()
    manifests = [project_path]
    hist_dir = project_path.with_suffix('.lutify.history')
    if hist_dir.is_dir():
        manifests.extend(hist_dir.glob('*.lutify'))
    for mp in manifests:
        if mp.is_file():
            try:
                data = json.loads(mp.read_text(encoding='utf-8'))
                keep.update(_referenced_assets_in_manifest(data))
            except Exception:
                # If any manifest is unreadable, abort GC conservatively so we never delete live assets
                return
    for candidate in assets_dir.glob('*.npz'):
        if candidate.name not in keep:
            try:
                candidate.unlink()
            except OSError:
                pass


def _serialize_channel(layer: Image) -> dict:
    flags = _DISPLAY_FLAGS.get(layer, {})
    base_cm = _BASE_COLORMAPS.get(layer, layer.colormap)
    px_meta = lutify_metadata(layer.metadata, 'pixel_size_um')
    orig_px_meta = lutify_metadata(layer.metadata, 'original_pixel_size_um')
    return {
        'name': lutify_metadata(layer.metadata, 'name') or layer.name,
        'original_name': layer.metadata.get('channel_original_name'),
        'wavelength': layer.metadata.get('channel_wavelength'),
        'channel_index': layer.metadata.get('channel_index'),
        'colormap': getattr(base_cm, 'name', 'gray'),
        'contrast_limits': [float(v) for v in layer.contrast_limits],
        'gamma': float(layer.gamma),
        'opacity': float(layer.opacity),
        'visible': bool(layer.visible),
        'invert': bool(flags.get('invert', False)),
        'saturation': bool(flags.get('saturation', False)),
        'log': bool(flags.get('log', False)),
        'scope': str(flags.get('scope', 'frame')),
        'scale': [float(v) for v in layer.scale],
        'translate': [float(v) for v in layer.translate],
        'units': [str(u) for u in layer.units],
        'axis_labels': [str(a) for a in layer.axis_labels],
        'pixel_size_um': [float(v) if v is not None else None for v in px_meta] if px_meta is not None else None,
        'original_pixel_size_um': [float(v) if v is not None else None for v in orig_px_meta] if orig_px_meta is not None else None,
        'calibration_source': lutify_metadata(layer.metadata, 'calibration_source'),
        'properties': lutify_metadata(layer.metadata, 'properties') or {},
        'sensor_max': lutify_metadata(layer.metadata, 'sensor_max'),
    }


def _snapshot_annotation(layer) -> dict | None:
    """Capture an annotation's metadata and array snapshot on the UI thread (zero disk I/O)."""
    base = {
        'name': layer.name,
        'visible': bool(layer.visible),
        'opacity': float(layer.opacity),
        'scale': [float(v) for v in layer.scale],
        'translate': [float(v) for v in layer.translate],
        'units': [str(u) for u in layer.units],
        'axis_labels': [str(a) for a in layer.axis_labels],
    }
    try:
        aff = np.asarray(layer.affine.affine_matrix, dtype=float)
        if aff.shape == (layer.ndim + 1, layer.ndim + 1) and not np.allclose(aff, np.eye(layer.ndim + 1)):
            base['affine'] = aff.tolist()
    except Exception:
        pass
    if isinstance(layer, Shapes):
        return {
            **base,
            'type': 'shapes',
            'shape_type': list(layer.shape_type),
            'data': [np.asarray(d, dtype=float).tolist() for d in layer.data],
            'edge_width': [float(w) for w in layer.edge_width] if len(layer.data) else [],
        }
    if isinstance(layer, Points):
        return {
            **base,
            'type': 'points',
            'data': np.asarray(layer.data, dtype=float).tolist(),
            'size': np.asarray(layer.size, dtype=float).tolist() if len(layer.data) else [],
        }
    if isinstance(layer, Labels):
        return {
            **base,
            'type': 'labels',
            '_pending_array': np.array(layer.data, copy=True),
            '_asset_prefix': 'labels',
        }
    if isinstance(layer, Image):
        arr = np.array(layer.data[0] if layer.multiscale else layer.data, copy=True)
        return {
            **base,
            'type': 'child_image',
            '_pending_array': arr,
            '_asset_prefix': 'child_image',
            'colormap': layer.colormap.name,
            'contrast_limits': [float(v) for v in layer.contrast_limits],
            'gamma': float(layer.gamma),
            'processing_history': lutify_metadata(layer.metadata, 'processing_history') or [],
            'source_frame_indices': lutify_metadata(layer.metadata, 'source_frame_indices'),
        }
    return None


def snapshot_project_state(browser, *, notes: str = '') -> dict:
    """Capture a pure-Python/NumPy snapshot of workstation state on the UI thread for safe background saving."""
    if browser._running:
        browser._capture_view()

    files_snapshot = []
    skipped_in_memory_groups = []
    for key, group in browser._groups.items():
        if not group.path:
            skipped_in_memory_groups.append(group.name)
            continue
        scenes_snapshot = {}
        for s_key, scene in group.scenes.items():
            view = scene.view
            view_dict = None
            if view is not None:
                view_dict = {
                    'step': list(view.step),
                    'order': list(view.order),
                    'ndisplay': int(view.ndisplay),
                    'margins': [[float(x) for x in m] for m in view.margins] if getattr(view, 'margins', None) else None,
                    'center': [float(c) for c in view.center],
                    'zoom': float(view.zoom),
                    'angles': [float(a) for a in view.angles],
                }
            annotations = []
            for layer in scene.annotations:
                item = _snapshot_annotation(layer)
                if item is not None:
                    annotations.append(item)
            scene_rois = [r.to_dict() for r in browser.roi_model.rois_for_scene((key, s_key))]
            scenes_snapshot[str(s_key)] = {
                'scene_key': s_key,
                'name': scene.name,
                'active_channel': (lutify_metadata(scene.channel.metadata, 'name') or scene.channel.name) if scene.channel is not None else None,
                'view': view_dict,
                'channels': [_serialize_channel(img) for img in scene.images],
                'annotations': annotations,
                'rois': scene_rois,
            }
        files_snapshot.append({
            'name': group.name,
            'path': str(Path(group.path)),
            'active_scene': group.active_scene,
            'expanded': bool(group.expanded),
            'is_current': (key == browser._current),
            'scenes': scenes_snapshot,
        })

    # Preserve references to missing source files from a partial recovery so they are never silently dropped
    loaded_paths = {os.path.normcase(os.path.abspath(f['path'])) for f in files_snapshot if f.get('path')}
    preserved_missing = [
        dict(entry)
        for entry in (getattr(browser, '_preserved_missing_files', None) or [])
        if entry.get('path') and os.path.normcase(os.path.abspath(entry['path'])) not in loaded_paths
    ]

    return {
        'notes': notes,
        'files': files_snapshot,
        'preserved_missing_files': preserved_missing,
        'skipped_in_memory_groups': skipped_in_memory_groups,
        'measurements_config': browser.roi_model.config.to_dict(),
        'experimental_events': [ev.to_dict() for ev in browser.time_trace_panel.events],
        'operation_history': list(browser.history_manager.entries),
        'pinned_insets': [
            {'name': ins.name, 'center_yx': list(ins.center_yx), 'radius_px': ins.radius_px,
             'zoom_factor': ins.zoom_factor, 'border_color': ins.border_color}
            for ins in browser.pinned_insets
        ],
        'overlay_config': (
            browser.overlay_config.to_dict()
            if getattr(browser, 'overlay_config', None) is not None
            else None
        ),
    }


def write_project_snapshot(
    path: str | Path,
    snapshot: dict,
    *,
    create_version_snapshot: bool = True,
    shared_assets_dir: Path | None = None,
    cancel_check=None,
) -> Path:
    """Persist a UI-thread snapshot to disk (thread-safe: no Qt access).

    Only compresses changed assets (content-addressed deduplication), verifies every
    asset before committing the manifest atomically, and cleans up temp files if cancelled.
    """
    proj_path = Path(path).resolve()
    if proj_path.suffix.lower() != '.lutify':
        proj_path = proj_path.with_suffix('.lutify')
    proj_path.parent.mkdir(parents=True, exist_ok=True)
    assets_dir = (shared_assets_dir or proj_path.with_suffix('.lutify.assets')).resolve()

    files_payload = []
    for fentry in snapshot.get('files', []):
        if cancel_check is not None and cancel_check():
            cleanup_temp_files(assets_dir)
            raise InterruptedError('Project save cancelled')
        raw_p = Path(fentry['path'])
        try:
            rel_p = os.path.relpath(str(raw_p), str(proj_path.parent))
        except ValueError:
            rel_p = None
        scenes_payload = {}
        for sk_str, sc in fentry.get('scenes', {}).items():
            anns_out = []
            for ann in sc.get('annotations', []):
                if '_pending_array' in ann:
                    arr = ann['_pending_array']
                    prefix = ann.get('_asset_prefix', 'asset')
                    fname, digest = write_immutable_asset(arr, assets_dir, prefix=prefix, cancel_check=cancel_check)
                    item = {k: v for k, v in ann.items() if not k.startswith('_')}
                    item['asset'] = fname
                    item['asset_sha256'] = digest
                    anns_out.append(item)
                else:
                    anns_out.append(dict(ann))
            scenes_payload[sk_str] = {
                **sc,
                'annotations': anns_out,
            }
        files_payload.append({
            'name': fentry['name'],
            'path': str(raw_p),
            'relative_path': rel_p,
            'fingerprint': file_fingerprint(raw_p),
            'active_scene': fentry['active_scene'],
            'expanded': bool(fentry['expanded']),
            'is_current': bool(fentry['is_current']),
            'scenes': scenes_payload,
        })
    for missing_entry in snapshot.get('preserved_missing_files', []):
        files_payload.append(dict(missing_entry))

    if cancel_check is not None and cancel_check():
        cleanup_temp_files(assets_dir)
        raise InterruptedError('Project save cancelled')

    try:
        rel_assets = os.path.relpath(str(assets_dir), str(proj_path.parent))
    except ValueError:
        rel_assets = None

    manifest = {
        'schema_version': PROJECT_SCHEMA_VERSION,
        'saved_at': datetime.now().isoformat(timespec='seconds'),
        'assets_root': str(assets_dir),
        'assets_root_relative': rel_assets,
        'notes': snapshot.get('notes', ''),
        'files': files_payload,
        'measurements_config': snapshot.get('measurements_config'),
        'experimental_events': snapshot.get('experimental_events', []),
        'operation_history': snapshot.get('operation_history', []),
        'pinned_insets': snapshot.get('pinned_insets', []),
        'overlay_config': snapshot.get('overlay_config'),
    }

    text = json.dumps(manifest, indent=2, ensure_ascii=False)
    _atomic_write_text(proj_path, text)

    if create_version_snapshot:
        hist_dir = proj_path.with_suffix('.lutify.history')
        hist_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        snap = hist_dir / f'{proj_path.stem}_{stamp}.lutify'
        snap_manifest = json.loads(text)
        try:
            snap_manifest['assets_root_relative'] = os.path.relpath(str(assets_dir), str(hist_dir))
        except ValueError:
            snap_manifest['assets_root_relative'] = None
        for fentry in snap_manifest.get('files', []):
            if fentry.get('path'):
                try:
                    fentry['relative_path'] = os.path.relpath(str(fentry['path']), str(hist_dir))
                except ValueError:
                    pass
        _atomic_write_text(snap, json.dumps(snap_manifest, indent=2, ensure_ascii=False))
        snaps = sorted(hist_dir.glob('*.lutify'))
        for old in snaps[:-MAX_VERSION_SNAPSHOTS]:
            try:
                old.unlink()
            except OSError:
                pass
        prune_unreferenced_assets(proj_path, assets_dir)
    return proj_path


def save_project(
    path: str | Path,
    browser,
    *,
    notes: str = '',
    create_version_snapshot: bool = True,
    shared_assets_dir: Path | None = None,
) -> Path:
    """Save the complete workstation state using immutable content-addressed assets and atomic writes."""
    snap = snapshot_project_state(browser, notes=notes)
    return write_project_snapshot(
        path, snap,
        create_version_snapshot=create_version_snapshot,
        shared_assets_dir=shared_assets_dir,
    )


def file_fingerprint_matches(saved_fp: dict | None, candidate: str | Path) -> tuple[bool, str]:
    """Compare a candidate file against a saved project fingerprint (size + quick_sha256)."""
    if not saved_fp:
        return True, ''
    actual = file_fingerprint(candidate)
    if actual is None:
        return False, 'file unreadable'
    saved_size = saved_fp.get('size')
    saved_hash = saved_fp.get('quick_sha256')
    if saved_size is not None and actual.get('size') != saved_size:
        return False, f'size mismatch (saved {saved_size} B vs found {actual.get("size")} B)'
    if saved_hash and actual.get('quick_sha256') != saved_hash:
        return False, f'content hash mismatch (saved {saved_hash[:12]}… vs found {actual.get("quick_sha256", "")[:12]}…)'
    return True, ''


def resolve_project_files(
    manifest: dict,
    project_dir: Path,
    parent_widget=None,
    *,
    verify_fingerprint: bool = True,
    return_details: bool = False,
):
    """Resolve raw image paths from manifest, verifying fingerprints and prioritizing packed copies (Item 04)."""
    resolved: dict[str, str] = {}
    missing: list[str] = []
    mismatches: dict[str, dict] = {}

    for entry in manifest.get('files', []):
        orig = entry.get('path', '')
        packed_rel = entry.get('packed_relative_path')
        rel = entry.get('relative_path')
        saved_fp = entry.get('fingerprint')
        candidates: list[Path] = []
        # For packed/migrated bundles, ALWAYS prefer the bundled copy first!
        if packed_rel:
            candidates.append((project_dir / packed_rel).resolve())
        if rel:
            candidates.append((project_dir / rel).resolve())
        if orig:
            candidates.append(Path(orig))
        if rel:
            candidates.append((project_dir.parent / rel).resolve())
        if orig:
            candidates.append(project_dir / Path(orig).name)

        # Deduplicate preserving order
        seen_cands: set[str] = set()
        uniq_cands: list[Path] = []
        for c in candidates:
            key = os.path.normcase(str(c))
            if key not in seen_cands:
                seen_cands.add(key)
                uniq_cands.append(c)

        matched_path = None
        first_mismatch = None
        for c in uniq_cands:
            if not c.is_file():
                continue
            if verify_fingerprint and saved_fp:
                ok, reason = file_fingerprint_matches(saved_fp, c)
                if ok:
                    matched_path = str(c)
                    break
                if first_mismatch is None:
                    first_mismatch = {
                        'original_path': orig,
                        'candidate_path': str(c),
                        'saved_fingerprint': saved_fp,
                        'actual_fingerprint': file_fingerprint(c),
                        'reason': reason,
                    }
            else:
                matched_path = str(c)
                break

        if matched_path:
            resolved[orig] = matched_path
        else:
            missing.append(orig)
            if first_mismatch is not None:
                mismatches[orig] = first_mismatch

    if missing and parent_widget is not None:
        dlg = RelinkFilesDialog(missing, mismatches=mismatches, parent=parent_widget)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            relinked = dlg.relinked_paths()
            resolved.update(relinked)
            missing = [m for m in missing if m not in relinked]
            for k in relinked:
                mismatches.pop(k, None)

    manifest['_resolve_mismatches'] = mismatches
    if return_details:
        return resolved, missing, mismatches
    return resolved


def pack_project(project_path: str | Path, output_zip: str | Path, *, include_raw_data: bool = False) -> Path:
    """Bundle a .lutify project, its referenced assets, and optionally raw data into a verified zip archive (Item 04)."""
    proj = Path(project_path)
    out = Path(output_zip)
    manifest = json.loads(proj.read_text(encoding='utf-8'))
    assets_dir = resolve_assets_dir(manifest, proj)
    referenced = _referenced_assets_in_manifest(manifest)

    updated = json.loads(json.dumps(manifest))
    updated['assets_root'] = ''
    updated['assets_root_relative'] = proj.with_suffix('.lutify.assets').name

    # Pre-check missing files & assign guaranteed unique archive paths for duplicate basenames
    missing_items: list[str] = []
    files_list = updated.get('files', [])
    name_counts: dict[str, int] = {}
    for entry in files_list:
        raw_p = Path(entry.get('path', ''))
        key = raw_p.name.casefold()
        name_counts[key] = name_counts.get(key, 0) + 1

    raw_plan: list[tuple[dict, Path, str]] = []
    used_arc_names: set[str] = set()
    if include_raw_data:
        for idx, entry in enumerate(files_list):
            raw_p = Path(entry.get('path', ''))
            if not raw_p.is_file():
                missing_items.append(f'Raw source missing: {raw_p}')
                continue
            if name_counts.get(raw_p.name.casefold(), 0) > 1:
                arc_raw = f'raw_data/{idx:02d}_{raw_p.name}'
            else:
                arc_raw = f'raw_data/{raw_p.name}'
            suffix_n = 1
            while arc_raw.casefold() in used_arc_names:
                arc_raw = f'raw_data/{idx:02d}_{suffix_n}_{raw_p.name}'
                suffix_n += 1
            used_arc_names.add(arc_raw.casefold())
            raw_plan.append((entry, raw_p, arc_raw))

    asset_plan: list[tuple[Path, str]] = []
    if referenced:
        for fname in sorted(referenced):
            asset = assets_dir / fname
            if not asset.is_file():
                missing_items.append(f'Asset missing: {fname}')
            else:
                asset_plan.append((asset, f'{proj.with_suffix(".lutify.assets").name}/{fname}'))

    if missing_items:
        raise FileNotFoundError(
            'Cannot pack incomplete project:\n• ' + '\n• '.join(missing_items)
        )

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = out.with_name(f'{out.name}.{uuid.uuid4().hex[:8]}.tmp')
    try:
        with zipfile.ZipFile(tmp_zip, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
            for entry, raw_p, arc_raw in raw_plan:
                zf.write(raw_p, arc_raw)
                entry['relative_path'] = arc_raw
                entry['packed_relative_path'] = arc_raw
                fp = file_fingerprint(raw_p)
                if fp is not None:
                    entry['fingerprint'] = fp
            zf.writestr(proj.name, json.dumps(updated, indent=2, ensure_ascii=False))
            for asset, arc_asset in asset_plan:
                zf.write(asset, arc_asset)
        # Integrity check: zero duplicate entries and readable ZIP central directory
        with zipfile.ZipFile(tmp_zip, 'r') as zf_chk:
            names = zf_chk.namelist()
            if len(names) != len(set(names)):
                raise RuntimeError('Archive integrity error: duplicate entry paths detected.')
        os.replace(tmp_zip, out)
    except Exception:
        if tmp_zip.exists():
            try:
                tmp_zip.unlink()
            except OSError:
                pass
        raise
    return out


# ---------------------------------------------------------------------------
# Dialogs: Relink Missing Files, Version History, Notes
# ---------------------------------------------------------------------------

class RelinkFilesDialog(QDialog):
    """Prompt user to relocate raw ND2/TIFF files that moved or failed fingerprint identity verification."""

    def __init__(self, missing_paths: list[str], *, mismatches: dict[str, dict] | None = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Relink Missing or Modified Microscopy Files')
        self.resize(740, 340)
        self._mapping: dict[str, str] = {}
        mismatches = mismatches or {}
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            'Some original microscopy files could not be found or changed content fingerprint.\n'
            'Review differences and explicitly select the intended files:'
        ))

        self.table = QTableWidget(len(missing_paths), 4, self)
        self.table.setHorizontalHeaderLabels(('Original Path', 'Issue / Candidate', 'Selected Path', ''))
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        for row, orig in enumerate(missing_paths):
            self.table.setItem(row, 0, QTableWidgetItem(orig))
            mm = mismatches.get(orig)
            issue_txt = (
                f"Fingerprint mismatch: {mm['reason']} ({mm['candidate_path']})"
                if mm is not None else 'File not found'
            )
            self.table.setItem(row, 1, QTableWidgetItem(issue_txt))
            self.table.setItem(row, 2, QTableWidgetItem(''))
            btn = QPushButton('Browse…')
            btn.clicked.connect(lambda _c=False, r=row, o=orig: self._browse_one(r, o))
            self.table.setCellWidget(row, 3, btn)
        layout.addWidget(self.table, 1)

        row_btns = QHBoxLayout()
        folder_btn = QPushButton('Auto-Match Folder…')
        folder_btn.clicked.connect(self._match_folder)
        row_btns.addWidget(folder_btn)
        row_btns.addStretch(1)
        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        row_btns.addWidget(btns)
        layout.addLayout(row_btns)

    def _browse_one(self, row: int, orig: str):
        path, _ = QFileDialog.getOpenFileName(self, f'Locate {Path(orig).name}', '', 'Microscopy Files (*.nd2 *.tif *.tiff);;All Files (*)')
        if path:
            self._mapping[orig] = path
            self.table.item(row, 2).setText(path)

    def _match_folder(self):
        folder = QFileDialog.getExistingDirectory(self, 'Select Folder Containing Raw Files')
        if not folder:
            return
        root = Path(folder)
        for row in range(self.table.rowCount()):
            orig = self.table.item(row, 0).text()
            candidate = root / Path(orig).name
            if candidate.is_file():
                self._mapping[orig] = str(candidate)
                self.table.item(row, 2).setText(str(candidate))

    def relinked_paths(self) -> dict[str, str]:
        return dict(self._mapping)


class VersionHistoryDialog(QDialog):
    """Browse and restore previous timestamped snapshots of the current .lutify project."""

    def __init__(self, project_path: Path, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f'Version History — {project_path.name}')
        self.resize(480, 320)
        self.selected_snapshot: Path | None = None
        layout = QVBoxLayout(self)
        hist_dir = project_path.with_suffix('.lutify.history')
        snaps = sorted(hist_dir.glob('*.lutify'), reverse=True) if hist_dir.is_dir() else []

        self.list_widget = QListWidget(self)
        for s in snaps:
            mtime = datetime.fromtimestamp(s.stat().st_mtime).strftime('%Y-%m-%d %H:%M:%S')
            item = QListWidgetItem(f'{mtime}  —  {s.name}', self.list_widget)
            item.setData(Qt.ItemDataRole.UserRole, s)
        if not snaps:
            layout.addWidget(QLabel('No previous versions recorded yet for this project.'))
        layout.addWidget(self.list_widget, 1)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel | QDialogButtonBox.StandardButton.Ok)
        restore_btn = btns.button(QDialogButtonBox.StandardButton.Ok)
        restore_btn.setText('Restore Selected Version')
        restore_btn.setEnabled(bool(snaps))
        btns.accepted.connect(self._accept)
        btns.rejected.connect(self.reject)
        layout.addWidget(btns)

    def _accept(self):
        item = self.list_widget.currentItem()
        if item is not None:
            self.selected_snapshot = item.data(Qt.ItemDataRole.UserRole)
            self.accept()


class ProjectNotesDialog(QDialog):
    """Simple notes editor persisted inside the .lutify project."""

    def __init__(self, notes: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Project Notes')
        self.resize(460, 300)
        layout = QVBoxLayout(self)
        self.editor = QTextEdit(self)
        self.editor.setPlainText(notes)
        layout.addWidget(self.editor, 1)
        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        layout.addWidget(btns)

    def notes_text(self) -> str:
        return self.editor.toPlainText()


def list_recovery_snapshots() -> list[Path]:
    """Return any uncleaned autosave recovery files from prior unexpected exits."""
    return sorted(autosave_dir().glob('autosave_*.lutify'), key=lambda p: p.stat().st_mtime, reverse=True)
