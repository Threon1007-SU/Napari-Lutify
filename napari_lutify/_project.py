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
    for key, group in browser._groups.items():
        if not group.path:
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

    return {
        'notes': notes,
        'files': files_snapshot,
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


def resolve_project_files(manifest: dict, project_dir: Path, parent_widget=None) -> dict[str, str]:
    """Resolve raw image paths from manifest, offering interactive relinking if files moved."""
    resolved = {}
    missing = []
    for entry in manifest.get('files', []):
        orig = entry.get('path', '')
        rel = entry.get('relative_path')
        candidates = []
        if orig:
            candidates.append(Path(orig))
        if rel:
            candidates.append((project_dir / rel).resolve())
            candidates.append((project_dir.parent / rel).resolve())
        if orig:
            candidates.append(project_dir / Path(orig).name)
        found = next((str(c) for c in candidates if c.is_file()), None)
        if found:
            resolved[orig] = found
        else:
            missing.append(orig)

    if missing and parent_widget is not None:
        dlg = RelinkFilesDialog(missing, parent=parent_widget)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            resolved.update(dlg.relinked_paths())
    return resolved


def pack_project(project_path: str | Path, output_zip: str | Path, *, include_raw_data: bool = False) -> Path:
    """Bundle a .lutify project, its referenced assets, and optionally raw data into a zip archive."""
    proj = Path(project_path)
    out = Path(output_zip)
    manifest = json.loads(proj.read_text(encoding='utf-8'))
    assets_dir = resolve_assets_dir(manifest, proj)
    referenced = _referenced_assets_in_manifest(manifest)

    updated = json.loads(json.dumps(manifest))
    updated['assets_root'] = ''
    updated['assets_root_relative'] = proj.with_suffix('.lutify.assets').name

    with zipfile.ZipFile(out, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        if include_raw_data:
            for entry in updated.get('files', []):
                raw_p = Path(entry.get('path', ''))
                if raw_p.is_file():
                    arc_raw = f'raw_data/{raw_p.name}'
                    zf.write(raw_p, arc_raw)
                    entry['relative_path'] = arc_raw
        zf.writestr(proj.name, json.dumps(updated, indent=2, ensure_ascii=False))
        if assets_dir.is_dir():
            for fname in sorted(referenced):
                asset = assets_dir / fname
                if asset.is_file():
                    zf.write(asset, f'{proj.with_suffix(".lutify.assets").name}/{fname}')
    return out


# ---------------------------------------------------------------------------
# Dialogs: Relink Missing Files, Version History, Notes
# ---------------------------------------------------------------------------

class RelinkFilesDialog(QDialog):
    """Prompt user to relocate raw ND2/TIFF files that moved on disk."""

    def __init__(self, missing_paths: list[str], parent=None):
        super().__init__(parent)
        self.setWindowTitle('Relink Missing Microscopy Files')
        self.resize(680, 320)
        self._mapping: dict[str, str] = {}
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel('Some original microscopy files could not be found at their saved paths. Select replacement files or a search folder:'))

        self.table = QTableWidget(len(missing_paths), 3, self)
        self.table.setHorizontalHeaderLabels(('Original Path', 'New Path', ''))
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        for row, orig in enumerate(missing_paths):
            self.table.setItem(row, 0, QTableWidgetItem(orig))
            self.table.setItem(row, 1, QTableWidgetItem(''))
            btn = QPushButton('Browse…')
            btn.clicked.connect(lambda _c=False, r=row, o=orig: self._browse_one(r, o))
            self.table.setCellWidget(row, 2, btn)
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
            self.table.item(row, 1).setText(path)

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
                self.table.item(row, 1).setText(str(candidate))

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
