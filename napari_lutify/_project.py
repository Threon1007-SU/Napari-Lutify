"""Project persistence (.lutify), atomic auto-save, crash recovery, version history, and relinking (Section IX)."""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import zipfile

import numpy as np
from napari.layers import Image, Labels, Points, Shapes
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QCheckBox, QDialog, QDialogButtonBox, QFileDialog, QHBoxLayout, QHeaderView,
    QLabel, QListWidget, QListWidgetItem, QMessageBox, QPushButton, QTableWidget,
    QTableWidgetItem, QTextEdit, QVBoxLayout,
)

from ._lut_controls import _BASE_COLORMAPS, _DISPLAY_FLAGS
from ._reader import lutify_metadata


PROJECT_SCHEMA_VERSION = 1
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
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(text, encoding='utf-8')
    os.replace(tmp, path)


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
        'units': [str(u) for u in layer.units],
        'properties': lutify_metadata(layer.metadata, 'properties') or {},
        'sensor_max': lutify_metadata(layer.metadata, 'sensor_max'),
    }


def _serialize_annotation(layer, assets_dir: Path, asset_counter: list[int]) -> dict | None:
    base = {
        'name': layer.name,
        'visible': bool(layer.visible),
        'opacity': float(layer.opacity),
        'scale': [float(v) for v in layer.scale],
        'units': [str(u) for u in layer.units],
        'axis_labels': [str(a) for a in layer.axis_labels],
    }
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
        asset_counter[0] += 1
        fname = f'labels_{asset_counter[0]:03d}.npz'
        assets_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(assets_dir / fname, data=np.asarray(layer.data))
        return {
            **base,
            'type': 'labels',
            'asset': fname,
        }
    if isinstance(layer, Image):
        asset_counter[0] += 1
        fname = f'child_image_{asset_counter[0]:03d}.npz'
        assets_dir.mkdir(parents=True, exist_ok=True)
        arr = np.asarray(layer.data[0] if layer.multiscale else layer.data)
        np.savez_compressed(assets_dir / fname, data=arr)
        return {
            **base,
            'type': 'child_image',
            'asset': fname,
            'colormap': layer.colormap.name,
            'contrast_limits': [float(v) for v in layer.contrast_limits],
            'gamma': float(layer.gamma),
            'processing_history': lutify_metadata(layer.metadata, 'processing_history') or [],
        }
    return None


def save_project(
    path: str | Path,
    browser,
    *,
    notes: str = '',
    create_version_snapshot: bool = True,
) -> Path:
    """Save the complete workstation state to a `.lutify` manifest + optional `.lutify.assets/`."""
    proj_path = Path(path)
    if proj_path.suffix.lower() != '.lutify':
        proj_path = proj_path.with_suffix('.lutify')
    proj_path.parent.mkdir(parents=True, exist_ok=True)
    assets_dir = proj_path.with_suffix('.lutify.assets')
    asset_counter = [0]

    # Capture active scene camera/dims first
    if browser._running:
        browser._capture_view()

    files_payload = []
    for key, group in browser._groups.items():
        if not group.path:
            continue
        raw_p = Path(group.path)
        try:
            rel_p = os.path.relpath(str(raw_p), str(proj_path.parent))
        except ValueError:
            rel_p = None
        scenes_payload = {}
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
                item = _serialize_annotation(layer, assets_dir, asset_counter)
                if item is not None:
                    annotations.append(item)
            scene_rois = [r.to_dict() for r in browser.roi_model.rois_for_scene((key, s_key))]
            scenes_payload[str(s_key)] = {
                'scene_key': s_key,
                'name': scene.name,
                'active_channel': (lutify_metadata(scene.channel.metadata, 'name') or scene.channel.name) if scene.channel is not None else None,
                'view': view_dict,
                'channels': [_serialize_channel(img) for img in scene.images],
                'annotations': annotations,
                'rois': scene_rois,
            }
        files_payload.append({
            'name': group.name,
            'path': str(raw_p),
            'relative_path': rel_p,
            'fingerprint': file_fingerprint(raw_p),
            'active_scene': group.active_scene,
            'expanded': bool(group.expanded),
            'is_current': (key == browser._current),
            'scenes': scenes_payload,
        })

    manifest = {
        'schema_version': PROJECT_SCHEMA_VERSION,
        'saved_at': datetime.now().isoformat(timespec='seconds'),
        'notes': notes,
        'files': files_payload,
        'measurements_config': browser.roi_model.config.to_dict(),
        'experimental_events': [ev.to_dict() for ev in browser.time_trace_panel.events],
        'operation_history': list(browser.history_manager.entries),
        'pinned_insets': [
            {'name': ins.name, 'center_yx': list(ins.center_yx), 'radius_px': ins.radius_px,
             'zoom_factor': ins.zoom_factor, 'border_color': ins.border_color}
            for ins in browser.pinned_insets
        ],
    }
    text = json.dumps(manifest, indent=2, ensure_ascii=False)
    _atomic_write_text(proj_path, text)

    # Save version history snapshot
    if create_version_snapshot:
        hist_dir = proj_path.with_suffix('.lutify.history')
        hist_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        snap = hist_dir / f'{proj_path.stem}_{stamp}.lutify'
        _atomic_write_text(snap, text)
        snaps = sorted(hist_dir.glob('*.lutify'))
        for old in snaps[:-MAX_VERSION_SNAPSHOTS]:
            try:
                old.unlink()
            except OSError:
                pass
    return proj_path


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
    """Bundle a .lutify project, its assets, and optionally raw data into a portable zip archive."""
    proj = Path(project_path)
    out = Path(output_zip)
    manifest = json.loads(proj.read_text(encoding='utf-8'))
    assets_dir = proj.with_suffix('.lutify.assets')

    with zipfile.ZipFile(out, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        if include_raw_data:
            updated = json.loads(json.dumps(manifest))
            for entry in updated.get('files', []):
                raw_p = Path(entry.get('path', ''))
                if raw_p.is_file():
                    arc_raw = f'raw_data/{raw_p.name}'
                    zf.write(raw_p, arc_raw)
                    entry['relative_path'] = arc_raw
            zf.writestr(proj.name, json.dumps(updated, indent=2, ensure_ascii=False))
        else:
            zf.write(proj, proj.name)
        if assets_dir.is_dir():
            for asset in assets_dir.rglob('*'):
                if asset.is_file():
                    zf.write(asset, f'{assets_dir.name}/{asset.relative_to(assets_dir).as_posix()}')
    return out


# ---------------------------------------------------------------------------
# Dialogs: Relink Missing Files, Crash Recovery, Version History, Notes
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
