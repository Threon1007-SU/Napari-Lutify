"""Operation history, reusable workflow builder, and resumable batch processing (Section X)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import json
from pathlib import Path
import threading

import numpy as np
from qtpy.QtCore import QSignalBlocker, QThread, Qt, Signal
from qtpy.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QHBoxLayout, QHeaderView, QInputDialog, QLabel, QLineEdit,
    QListWidget, QListWidgetItem, QMessageBox, QProgressBar, QPushButton,
    QSpinBox, QTableWidget, QTableWidgetItem, QToolButton, QTreeWidget,
    QTreeWidgetItem, QVBoxLayout, QWidget,
)

from ._display_tools import _layer_pixel_size_um, extract_2d_plane
from ._lut_controls import channel_presentation
from ._processing import PROCESS_SPECS, execute_process_operation
from ._reader import read_microscopy
from ._roi_manager import export_measurement_rows
from ._segmentation import THRESHOLD_METHODS, analyze_particles, segment_plane_threshold


WORKFLOW_STEP_TYPES = {
    'select_channel': 'Select Channel',
    'rolling_ball': 'Subtract Background (Rolling Ball)',
    'gaussian': 'Gaussian Blur',
    'median': 'Median Filter',
    'unsharp': 'Unsharp Mask',
    'hot_pixel': 'Hot Pixel Removal',
    'clahe': 'CLAHE Contrast',
    'projection': 'Intensity Projection',
    'photobleaching': 'Photobleaching Correction',
    'flatfield': 'Flat-Field Correction',
    'deconvolution': 'Richardson–Lucy Deconvolution',
    'threshold': 'Threshold Segmentation',
    'filter_objects': 'Filter Segmented Objects',
    'measure': 'Measure Objects / Channels',
}


@dataclass
class WorkflowStep:
    step_type: str
    params: dict = field(default_factory=dict)
    units: str = 'px'
    enabled: bool = True

    def summary(self) -> str:
        if self.step_type == 'select_channel':
            return str(self.params.get('channel', '488'))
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

    def to_dict(self) -> dict:
        return {'name': self.name, 'version': 1, 'steps': [s.to_dict() for s in self.steps]}

    @classmethod
    def from_dict(cls, data: dict) -> 'WorkflowDefinition':
        return cls(
            name=str(data.get('name', 'Workflow')),
            steps=[WorkflowStep.from_dict(s) for s in data.get('steps', [])],
        )

    def save(self, path: str | Path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding='utf-8')

    @classmethod
    def load(cls, path: str | Path) -> 'WorkflowDefinition':
        return cls.from_dict(json.loads(Path(path).read_text(encoding='utf-8')))


# ---------------------------------------------------------------------------
# Pure Workflow Execution Engine (works both interactively and in batch mode)
# ---------------------------------------------------------------------------

def run_workflow_on_planes(
    channel_planes: list[tuple[str, np.ndarray]],
    workflow: WorkflowDefinition,
    *,
    pixel_size_um: tuple[float | None, float | None] = (None, None),
    file_label: str = '',
) -> dict:
    """Execute an ordered workflow on a set of named 2D channel planes.

    Returns dict with:
      'processed_image': np.ndarray
      'labels': np.ndarray | None
      'measurements': list[dict]
      'effective_params': list[dict]
      'selected_channel': str
    """
    if not channel_planes:
        raise ValueError('No channels available to process.')
    selected_name, current = channel_planes[0][0], np.asarray(channel_planes[0][1]).copy()
    labels: np.ndarray | None = None
    measurements: list[dict] = []
    effective_params: list[dict] = []
    filter_opts = {'min_area': 0.0, 'max_area': 0.0, 'min_circularity': 0.0, 'max_aspect_ratio': 0.0}
    py_um, px_um = pixel_size_um

    for step in workflow.steps:
        if not step.enabled:
            continue
        stype = step.step_type
        params = dict(step.params)
        if stype == 'select_channel':
            wanted = str(params.get('channel', '')).strip().casefold()
            match = next(((n, p) for n, p in channel_planes if n.strip().casefold() == wanted), None)
            if match is None and wanted.isdigit():
                idx = int(wanted)
                if 0 <= idx < len(channel_planes):
                    match = channel_planes[idx]
            if match is not None:
                selected_name, current = match[0], np.asarray(match[1]).copy()
            effective_params.append({'step': stype, 'resolved_channel': selected_name})
        elif stype in PROCESS_SPECS:
            current, extra = execute_process_operation(
                stype, current, params, units=step.units, pixel_size_um=py_um,
            )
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
                kept = analyze_particles(labels, channel_planes, pixel_size_um=pixel_size_um, **filter_opts)
                keep_ids = {r['ID'] for r in kept}
                filtered = np.zeros_like(labels)
                for new_id, old_id in enumerate(sorted(keep_ids), start=1):
                    filtered[labels == old_id] = new_id
                labels = filtered
            effective_params.append({'step': stype, 'params': filter_opts,
                                     'objects_kept': int(labels.max()) if labels is not None else 0})
        elif stype == 'measure':
            if labels is not None and labels.max() > 0:
                rows = analyze_particles(labels, channel_planes, pixel_size_um=pixel_size_um)
            else:
                # Whole-frame summary per channel
                rows = [{
                    'ID': 0,
                    **{f'{cname} Mean': float(np.nanmean(plane.astype(np.float64))) for cname, plane in channel_planes},
                    **{f'{cname} Max': float(np.nanmax(plane.astype(np.float64))) for cname, plane in channel_planes},
                }]
            for r in rows:
                if file_label:
                    r['File'] = file_label
            measurements.extend(rows)
            effective_params.append({'step': stype, 'rows_measured': len(rows)})

    return {
        'processed_image': current,
        'labels': labels,
        'measurements': measurements,
        'effective_params': effective_params,
        'selected_channel': selected_name,
    }


def run_workflow_on_file(path: Path, workflow: WorkflowDefinition) -> dict:
    """Load a microscopy file lazily, extract 2D channel planes, and execute workflow."""
    layer_tuples = read_microscopy(str(path))
    if not layer_tuples:
        raise ValueError(f'No readable image data in {path.name}')
    planes = []
    px_um = (None, None)
    for idx, (data, opts, kind) in enumerate(layer_tuples):
        if kind != 'image':
            continue
        arr = np.asarray(data[tuple(0 for _ in range(data.ndim - 2))]) if data.ndim > 2 else np.asarray(data)
        name = opts.get('name', f'Channel {idx + 1}')
        planes.append((name, arr))
        if idx == 0:
            meta_px = (opts.get('metadata') or {}).get('napari_lutify_pixel_size_um')
            if meta_px and len(meta_px) >= 2 and meta_px[-2] and meta_px[-1]:
                px_um = (float(meta_px[-2]), float(meta_px[-1]))
    return run_workflow_on_planes(planes, workflow, pixel_size_um=px_um, file_label=path.name)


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
        last_ch = None
        for entry in self.entries:
            ch = entry.get('channel')
            if ch and ch != last_ch:
                steps.append(WorkflowStep('select_channel', {'channel': ch}))
                last_ch = ch
            st = entry['step_type']
            if st in WORKFLOW_STEP_TYPES:
                steps.append(WorkflowStep(st, dict(entry.get('params') or {}), units=entry.get('units', 'px')))
        return WorkflowDefinition(name=name, steps=steps)

    def clear(self):
        self.entries.clear()


class HistoryPanel(QWidget):
    """Collapsible History panel beneath Results with one-click Save as Workflow."""

    open_workflow_requested = Signal(object)   # WorkflowDefinition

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
        self.params_edit.setToolTip('JSON parameter dictionary, e.g. {"sigma": 1.2} or {"method": "Otsu"}')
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
            'select_channel': {'channel': '488'},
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
    progress = Signal(int, int, str, str)   # (idx, total, filename, status)
    finished_batch = Signal(dict)

    def __init__(self, files: list[Path], workflow: WorkflowDefinition, output_dir: Path,
                 completed_paths: set[str]):
        super().__init__()
        self.files = files
        self.workflow = workflow
        self.output_dir = output_dir
        self.completed_paths = set(completed_paths)
        self._pause_event = threading.Event()
        self._pause_event.set()
        self._cancel = False

    def pause(self):
        self._pause_event.clear()

    def resume(self):
        self._pause_event.set()

    def cancel(self):
        self._cancel = True
        self._pause_event.set()

    def run(self):
        all_rows = []
        failures = []
        param_logs = {}
        checkpoint_path = self.output_dir / 'batch_checkpoint.json'
        done_files = list(self.completed_paths)

        for idx, fpath in enumerate(self.files):
            self._pause_event.wait()
            if self._cancel:
                break
            key = str(fpath.resolve())
            if key in self.completed_paths:
                self.progress.emit(idx, len(self.files), fpath.name, 'Skipped (resumed)')
                continue
            self.progress.emit(idx, len(self.files), fpath.name, 'Running…')
            try:
                res = run_workflow_on_file(fpath, self.workflow)
                all_rows.extend(res['measurements'])
                param_logs[fpath.name] = res['effective_params']
                done_files.append(key)
                checkpoint_path.write_text(json.dumps({'completed': done_files}, indent=2), encoding='utf-8')
                self.progress.emit(idx, len(self.files), fpath.name, f"Done ({len(res['measurements'])} rows)")
            except Exception as exc:
                failures.append({'file': str(fpath), 'error': str(exc)})
                self.progress.emit(idx, len(self.files), fpath.name, f'Failed: {exc}')

        # Write outputs
        if all_rows:
            export_measurement_rows(self.output_dir / 'batch_results.xlsx', all_rows)
            export_measurement_rows(self.output_dir / 'batch_results.csv', all_rows)
        if param_logs:
            (self.output_dir / 'batch_params_log.json').write_text(
                json.dumps(param_logs, indent=2, ensure_ascii=False), encoding='utf-8'
            )
        if failures:
            (self.output_dir / 'batch_errors.json').write_text(
                json.dumps(failures, indent=2, ensure_ascii=False), encoding='utf-8'
            )
        self.finished_batch.emit({
            'rows': len(all_rows),
            'failures': failures,
            'cancelled': self._cancel,
            'output_dir': str(self.output_dir),
        })


class BatchRunnerDialog(QDialog):
    """Folder batch processor with progress, pause/resume, cancel, error log, and checkpoint resume."""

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
        self.resume_cb = QCheckBox('Resume from previous checkpoint if present in Output Folder')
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

        completed = set()
        cp = out_dir / 'batch_checkpoint.json'
        if self.resume_cb.isChecked() and cp.is_file():
            try:
                completed = set(json.loads(cp.read_text(encoding='utf-8')).get('completed', []))
            except Exception:
                pass

        self.table.setRowCount(len(files))
        for r, f in enumerate(files):
            self.table.setItem(r, 0, QTableWidgetItem(f.name))
            self.table.setItem(r, 1, QTableWidgetItem('Pending'))
        self.progress.setRange(0, len(files))
        self.progress.setValue(0)
        self.start_btn.setEnabled(False)
        self.pause_btn.setEnabled(True)
        self.cancel_btn.setEnabled(True)

        self._worker = _BatchWorker(files, self.workflow, out_dir, completed)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_batch.connect(self._on_finished)
        self._worker.start()

    def _on_progress(self, idx: int, total: int, _name: str, status: str):
        if 0 <= idx < self.table.rowCount():
            self.table.setItem(idx, 1, QTableWidgetItem(status))
        if status.startswith(('Done', 'Failed', 'Skipped')):
            self.progress.setValue(min(total, idx + 1))

    def _toggle_pause(self):
        if self._worker is None:
            return
        self._paused = not self._paused
        if self._paused:
            self._worker.pause()
            self.pause_btn.setText('Resume')
        else:
            self._worker.resume()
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
            msg += f"\n\n{len(summary['failures'])} file(s) failed (logged to batch_errors.json)."
        if summary['cancelled']:
            msg += '\n\nBatch was cancelled; checkpoint saved for resume.'
        QMessageBox.information(self, 'Batch Process Complete', msg)


class WorkflowEditorDialog(QDialog):
    """Visual workflow editor matching Section X with step toggles, editing, save/load, and batch launch."""

    run_current_requested = Signal(object)   # WorkflowDefinition

    def __init__(self, workflow: WorkflowDefinition | None = None, parent=None):
        super().__init__(parent)
        self.workflow = workflow or WorkflowDefinition('Crystal Analysis', [
            WorkflowStep('select_channel', {'channel': '488'}),
            WorkflowStep('rolling_ball', {'radius': 25.0}, units='px'),
            WorkflowStep('gaussian', {'sigma': 1.2}, units='px'),
            WorkflowStep('threshold', {'method': 'Otsu', 'fill_holes': True}),
            WorkflowStep('filter_objects', {'min_area': 0.5, 'area_unit': 'um'}),
            WorkflowStep('measure', {}),
        ])
        self.setWindowTitle('Workflow Editor & Batch Process')
        self.resize(620, 440)
        layout = QVBoxLayout(self)

        top = QHBoxLayout()
        top.addWidget(QLabel('Workflow:'))
        self.name_edit = QLineEdit(self.workflow.name)
        top.addWidget(self.name_edit, 1)
        load_btn = QPushButton('Load…')
        load_btn.clicked.connect(self._load)
        top.addWidget(load_btn)
        layout.addLayout(top)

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

    def _sync_name(self):
        self.workflow.name = self.name_edit.text().strip() or 'Workflow'

    def _save(self):
        self._sync_name()
        path, _ = QFileDialog.getSaveFileName(self, 'Save Workflow', f'{self.workflow.name}.lutify-workflow.json', 'Workflow JSON (*.json)')
        if path:
            self.workflow.save(path)

    def _load(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Load Workflow', '', 'Workflow JSON (*.json)')
        if path:
            try:
                self.workflow = WorkflowDefinition.load(path)
                self.name_edit.setText(self.workflow.name)
                self._refresh()
            except Exception as exc:
                QMessageBox.warning(self, 'Could Not Load Workflow', str(exc))

    def _run_current(self):
        self._sync_name()
        self.run_current_requested.emit(self.workflow)

    def _run_batch(self):
        self._sync_name()
        dlg = BatchRunnerDialog(self.workflow, parent=self)
        dlg.exec()
