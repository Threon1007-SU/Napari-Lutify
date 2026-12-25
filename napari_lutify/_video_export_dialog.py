"""Professional Video Export Dialog, Test Export Side-by-Side Comparator, and Batch Video Exporter (§7, P2)."""

from __future__ import annotations

import math
from pathlib import Path
import threading
import time
import tempfile

import numpy as np
from qtpy.QtCore import QObject, QSignalBlocker, Qt, QThread, QTimer, Signal
from qtpy.QtGui import QColor, QImage, QPixmap
from qtpy.QtWidgets import (
    QButtonGroup, QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog,
    QFormLayout, QFrame, QGridLayout, QHBoxLayout, QLabel, QListWidget,
    QListWidgetItem, QMessageBox, QProgressBar, QPushButton, QScrollArea,
    QSizePolicy, QSlider, QSpinBox, QSplitter, QTextEdit, QVBoxLayout, QWidget,
)

from ._display_tools import _axis_index, _layer_pixel_size_um, channel_presentation
from ._overlay_style import OverlayConfig, design_tokens, system_ui_font_family
from ._video_export import (
    CropRegion,
    EncodingConfig,
    ExportStats,
    ResolutionSpec,
    VideoExportSnapshot,
    build_video_export_snapshot,
    compute_frame_quality_metrics,
    crop_from_roi_bounds,
    crop_from_viewer_camera,
    decode_video_frames_ffmpeg,
    estimate_output_size_mb,
    render_single_preview_frame,
    resolve_and_probe_encoder,
    run_video_export_snapshot,
)


def _rgb_to_pixmap(rgb: np.ndarray) -> QPixmap:
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w, _ = arr.shape
    qimg = QImage(arr.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


def _dialog_stylesheet(is_dark: bool) -> str:
    tk = design_tokens(is_dark)
    font = system_ui_font_family()
    return f"""
        QDialog, QWidget#lutifyVideoLeftPane, QWidget#lutifyVideoRightPane {{
            background: {tk['bg_main']};
            color: {tk['text_primary']};
            font-family: {font};
            font-size: 12px;
        }}
        QLabel, QCheckBox {{
            color: {tk['text_primary']};
            background: transparent;
            font-family: {font};
        }}
        QCheckBox:disabled {{
            color: {tk['text_secondary']};
        }}
        QWidget#lutifyVideoSection {{
            background: {tk['bg_secondary']};
            border: 1px solid {tk['divider']};
            border-radius: 6px;
        }}
        QLabel#lutifySectionTitle {{
            color: {tk['accent']};
            font-weight: 600;
            font-size: 12px;
            background: transparent;
        }}
        QLabel#lutifyMuted {{
            color: {tk['text_secondary']};
            font-size: 11px;
            background: transparent;
        }}
        QLabel#lutifyWarnBanner {{
            background: {'#3b2e12' if is_dark else '#fef3c7'};
            color: {'#fde68a' if is_dark else '#92400e'};
            border: 1px solid {'#785c1b' if is_dark else '#f59e0b'};
            border-radius: 5px;
            padding: 6px 8px;
            font-size: 11px;
        }}
        QComboBox, QSpinBox, QDoubleSpinBox, QTextEdit, QListWidget {{
            background: {tk['bg_input']};
            color: {tk['text_primary']};
            border: 1px solid {tk['divider']};
            border-radius: 4px;
            padding: 3px 6px;
            min-height: 22px;
        }}
        QComboBox QAbstractItemView {{
            background: {tk['bg_secondary']};
            color: {tk['text_primary']};
            selection-background-color: {tk['bg_selected']};
            selection-color: {tk['accent']};
        }}
        QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
            border-color: {tk['accent_border']};
        }}
        QPushButton {{
            background: {tk['bg_secondary']};
            color: {tk['text_primary']};
            border: 1px solid {tk['divider']};
            border-radius: 5px;
            padding: 5px 12px;
            min-height: 24px;
        }}
        QPushButton:hover {{ background: {tk['bg_hover']}; }}
        QPushButton:disabled {{ color: {tk['text_secondary']}; }}
        QPushButton#lutifyPrimaryBtn {{
            background: {tk['bg_selected']};
            color: {tk['accent']};
            border: 1px solid {tk['accent_border']};
            font-weight: 600;
        }}
        QPushButton#lutifyZoomBtn {{
            padding: 3px 10px;
            min-height: 20px;
        }}
        QPushButton#lutifyZoomBtn:checked {{
            background: {tk['bg_selected']};
            color: {tk['accent']};
            border: 1px solid {tk['accent_border']};
            font-weight: 600;
        }}
        QScrollArea#lutifyPreviewScroll {{
            border: 1px solid {tk['divider']};
            border-radius: 5px;
            background: #000000;
        }}
        QScrollArea#lutifyLeftScroll {{
            border: none;
            background: {tk['bg_main']};
        }}
        QProgressBar {{
            background: {tk['bg_input']};
            color: {tk['text_primary']};
            border: 1px solid {tk['divider']};
            border-radius: 4px;
            text-align: center;
            min-height: 16px;
        }}
        QProgressBar::chunk {{
            background: {tk['accent']};
            border-radius: 3px;
        }}
        QScrollBar:vertical {{
            background: {tk['bg_main']};
            width: 8px;
            margin: 0px;
        }}
        QScrollBar::handle:vertical {{
            background: {tk['divider']};
            min-height: 24px;
            border-radius: 4px;
        }}
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0px; }}
        QScrollBar:horizontal {{
            background: {tk['bg_main']};
            height: 8px;
            margin: 0px;
        }}
        QScrollBar::handle:horizontal {{
            background: {tk['divider']};
            min-width: 24px;
            border-radius: 4px;
        }}
        QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0px; }}
    """


class _ExportWorker(QObject):
    """Non-blocking background worker executing a frozen VideoExportSnapshot (§5, §7)."""

    progress = Signal(int, int, float, float)      # done, total, elapsed_s, fps
    finished = Signal(object)                      # ExportStats
    failed = Signal(str)

    def __init__(self, out_path: Path, snapshot: VideoExportSnapshot, cancel_event: threading.Event):
        super().__init__()
        self._out_path = Path(out_path)
        self._snapshot = snapshot
        self._cancel = cancel_event

    def run(self):
        t0 = time.perf_counter()
        last_emit = 0.0

        def _cb(done: int, total: int, _stats: ExportStats) -> bool:
            nonlocal last_emit
            if self._cancel.is_set():
                return False
            now = time.perf_counter()
            if done == total or done == 0 or (now - last_emit) >= 0.06:
                elapsed = max(1e-6, now - t0)
                self.progress.emit(int(done), int(total), elapsed, done / elapsed)
                last_emit = now
            return not self._cancel.is_set()

        try:
            stats = run_video_export_snapshot(
                self._out_path,
                self._snapshot,
                progress_cb=_cb,
                cancel_event=self._cancel,
            )
            self.finished.emit(stats)
        except Exception as exc:
            self.failed.emit(str(exc))


class _TestExportWorker(QObject):
    """Background worker for 10–30 frame real encode + decode quality comparison (§7)."""

    finished = Signal(object)   # dict with refs, decoded, stats, metrics, frames, out_path
    failed = Signal(str)

    def __init__(self, snapshot: VideoExportSnapshot, cancel_event: threading.Event):
        super().__init__()
        self._snapshot = snapshot
        self._cancel = cancel_event

    def run(self):
        try:
            ext = '.' + self._snapshot.encoding.container.lstrip('.')
            with tempfile.TemporaryDirectory(prefix='lutify_test_export_') as tmp_dir:
                out_path = Path(tmp_dir) / f'test_clip{ext}'
                stats = run_video_export_snapshot(out_path, self._snapshot, cancel_event=self._cancel)
                if stats.cancelled:
                    self.failed.emit('Test export cancelled.')
                    return
                lay = self._snapshot.layout
                decoded = decode_video_frames_ffmpeg(out_path, lay.final_w, lay.final_h)
                refs = [render_single_preview_frame(self._snapshot, f) for f in self._snapshot.frame_indices]
                n = min(len(refs), int(decoded.shape[0]))
                metrics = [compute_frame_quality_metrics(refs[i], decoded[i]) for i in range(n)]
                self.finished.emit({
                    'refs': refs[:n],
                    'decoded': [decoded[i].copy() for i in range(n)],
                    'frame_indices': list(self._snapshot.frame_indices[:n]),
                    'stats': stats,
                    'metrics': metrics,
                })
        except Exception as exc:
            self.failed.emit(str(exc))


class TestExportCompareDialog(QDialog):
    """Side-by-side Original vs Real Encoded+Decoded inspector at identical position & zoom (§7)."""

    def __init__(self, result: dict, *, is_dark: bool = True, parent=None):
        super().__init__(parent)
        self._refs: list[np.ndarray] = result['refs']
        self._decoded: list[np.ndarray] = result['decoded']
        self._frames: list[int] = result['frame_indices']
        self._stats: ExportStats = result['stats']
        self._metrics: list[dict[str, float]] = result['metrics']
        self._zoom_mode = '100%'
        self._syncing_scroll = False

        self.setWindowTitle('Test Export — Original vs Encoded Comparison')
        self.resize(1120, 720)
        self.setStyleSheet(_dialog_stylesheet(is_dark))

        root = QVBoxLayout(self)
        root.setSpacing(8)

        # Header metrics & zoom toolbar
        top = QHBoxLayout()
        st = self._stats
        size_mb = st.output_bytes / (1024 * 1024)
        enc_txt = f'{st.encoder_used} ({st.pix_fmt_used})'
        if st.fallback_reason:
            enc_txt += f'  [Fallback: {st.fallback_reason}]'
        self.summary_lbl = QLabel(
            f'<b>Test Clip:</b> {len(self._refs)} frames  •  {st.final_shape[1]}×{st.final_shape[0]} px  •  '
            f'{enc_txt}  •  {size_mb:.2f} MB  ({st.total_s:.2f} s)'
        )
        top.addWidget(self.summary_lbl, 1)

        self._zoom_group = QButtonGroup(self)
        for label in ('Fit', '100%', '200%', '400%'):
            btn = QPushButton(label)
            btn.setObjectName('lutifyZoomBtn')
            btn.setCheckable(True)
            btn.setChecked(label == '100%')
            btn.clicked.connect(lambda _c=False, m=label: self._set_zoom(m))
            self._zoom_group.addButton(btn)
            top.addWidget(btn)
        root.addLayout(top)

        self.metrics_lbl = QLabel('')
        self.metrics_lbl.setObjectName('lutifyMuted')
        root.addWidget(self.metrics_lbl)

        # Synchronized side-by-side scroll areas
        split = QHBoxLayout()
        split.setSpacing(8)

        left_box = QVBoxLayout()
        left_box.addWidget(QLabel('<b>Original Rendered (Pre-Encode)</b>'))
        self.left_scroll = QScrollArea()
        self.left_scroll.setWidgetResizable(False)
        self.left_scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.left_img = QLabel()
        self.left_img.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.left_scroll.setWidget(self.left_img)
        left_box.addWidget(self.left_scroll, 1)

        right_box = QVBoxLayout()
        right_box.addWidget(QLabel('<b>Encoded & Decoded (Actual Output)</b>'))
        self.right_scroll = QScrollArea()
        self.right_scroll.setWidgetResizable(False)
        self.right_scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.right_img = QLabel()
        self.right_img.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.right_scroll.setWidget(self.right_img)
        right_box.addWidget(self.right_scroll, 1)

        split.addLayout(left_box, 1)
        split.addLayout(right_box, 1)
        root.addLayout(split, 1)

        # Synchronize scrollbars both ways so identical region is inspected simultaneously
        self._bind_scroll_sync(self.left_scroll.horizontalScrollBar(), self.right_scroll.horizontalScrollBar())
        self._bind_scroll_sync(self.left_scroll.verticalScrollBar(), self.right_scroll.verticalScrollBar())

        # Scrubber bar
        scrub = QHBoxLayout()
        scrub.addWidget(QLabel('Frame:'))
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, max(0, len(self._refs) - 1))
        self.slider.valueChanged.connect(self._render_current)
        scrub.addWidget(self.slider, 1)
        self.frame_lbl = QLabel('')
        scrub.addWidget(self.frame_lbl)
        close_btn = QPushButton('Close')
        close_btn.clicked.connect(self.accept)
        scrub.addWidget(close_btn)
        root.addLayout(scrub)

        self._render_current(0)

    def _bind_scroll_sync(self, bar_a, bar_b):
        def _sync_ab(val):
            if self._syncing_scroll:
                return
            self._syncing_scroll = True
            try:
                bar_b.setValue(val)
            finally:
                self._syncing_scroll = False

        def _sync_ba(val):
            if self._syncing_scroll:
                return
            self._syncing_scroll = True
            try:
                bar_a.setValue(val)
            finally:
                self._syncing_scroll = False

        bar_a.valueChanged.connect(_sync_ab)
        bar_b.valueChanged.connect(_sync_ba)

    def _set_zoom(self, mode: str):
        self._zoom_mode = mode
        self._render_current(self.slider.value())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._zoom_mode == 'Fit':
            self._render_current(self.slider.value())

    def _render_current(self, idx: int):
        if not self._refs:
            return
        idx = max(0, min(len(self._refs) - 1, int(idx)))
        src_f = self._frames[idx]
        m = self._metrics[idx]

        def _fmt_db(v: float) -> str:
            return '∞ (Bit-Exact)' if math.isinf(v) else f'{v:.2f} dB'

        self.metrics_lbl.setText(
            f'Source Frame {src_f} (Clip {idx + 1}/{len(self._refs)})  •  '
            f'PSNR: {_fmt_db(m["psnr_db"])}  |  R: {_fmt_db(m["psnr_R"])}  G: {_fmt_db(m["psnr_G"])}  B: {_fmt_db(m["psnr_B"])}  •  '
            f'SSIM: {m["ssim"]:.5f}  •  Max |Δ|: {int(round(m["max_abs_err"]))}'
        )
        self.frame_lbl.setText(f'Source #{src_f} ({idx + 1}/{len(self._refs)})')

        for lbl, scroll, arr in (
            (self.left_img, self.left_scroll, self._refs[idx]),
            (self.right_img, self.right_scroll, self._decoded[idx]),
        ):
            pix = _rgb_to_pixmap(arr)
            if self._zoom_mode == 'Fit':
                vw = max(180, scroll.viewport().width() - 6)
                vh = max(180, scroll.viewport().height() - 6)
                pix = pix.scaled(vw, vh, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            else:
                mult = {'100%': 1, '200%': 2, '400%': 4}.get(self._zoom_mode, 1)
                if mult > 1:
                    pix = pix.scaled(
                        pix.width() * mult, pix.height() * mult,
                        Qt.AspectRatioMode.IgnoreAspectRatio,
                        Qt.TransformationMode.FastTransformation,
                    )
            lbl.setPixmap(pix)
            lbl.resize(pix.size())


class _BatchVideoWorker(QObject):
    """Sequential background batch video exporter over multiple open file snapshots (P2)."""

    file_started = Signal(int, int, str)
    file_progress = Signal(int, int)
    file_finished = Signal(int, str, bool, str)
    all_done = Signal(list)

    def __init__(self, jobs: list[tuple[str, Path, VideoExportSnapshot]], cancel_event: threading.Event):
        super().__init__()
        self._jobs = jobs
        self._cancel = cancel_event

    def run(self):
        report: list[dict] = []
        total_jobs = len(self._jobs)
        for idx, (label, out_path, snap) in enumerate(self._jobs):
            if self._cancel.is_set():
                report.append({'name': label, 'path': str(out_path), 'ok': False, 'detail': 'Cancelled'})
                continue
            self.file_started.emit(idx, total_jobs, label)
            try:
                stats = run_video_export_snapshot(
                    out_path, snap,
                    progress_cb=lambda d, t, _s: (self.file_progress.emit(int(d), int(t)), not self._cancel.is_set())[1],
                    cancel_event=self._cancel,
                )
                if stats.cancelled:
                    report.append({'name': label, 'path': str(out_path), 'ok': False, 'detail': 'Cancelled'})
                    self.file_finished.emit(idx, label, False, 'Cancelled')
                else:
                    msg = f'{stats.frames_written}f, {stats.output_bytes / (1024 * 1024):.2f} MB, {stats.total_s:.2f} s ({stats.encoder_used})'
                    report.append({'name': label, 'path': str(out_path), 'ok': True, 'detail': msg})
                    self.file_finished.emit(idx, label, True, msg)
            except Exception as exc:
                report.append({'name': label, 'path': str(out_path), 'ok': False, 'detail': str(exc)})
                self.file_finished.emit(idx, label, False, str(exc))
        self.all_done.emit(report)


_BATCH_INHERIT = object()


def deduplicate_batch_video_paths(
    groups: list[dict],
    out_dir: Path,
    container: str,
) -> list[tuple[dict, Path, bool]]:
    """Assign collision-free output paths for a video batch (e.g. sample.nd2 vs sample.ome.tif) (Item 05)."""
    def _stem_and_ext_tag(raw_name: str) -> tuple[str, str]:
        low = raw_name.lower()
        if low.endswith('.ome.tiff'):
            return raw_name[:-9], 'ome_tiff'
        if low.endswith('.ome.tif'):
            return raw_name[:-8], 'ome_tif'
        p = Path(raw_name)
        ext_tag = p.suffix.lstrip('.').replace('.', '_')
        return p.stem, ext_tag

    stems = [_stem_and_ext_tag(str(g['name'])) for g in groups]
    counts: dict[str, int] = {}
    for stem, _tag in stems:
        k = stem.casefold()
        counts[k] = counts.get(k, 0) + 1

    used: set[str] = set()
    plan: list[tuple[dict, Path, bool]] = []
    for grp, (stem, ext_tag) in zip(groups, stems):
        was_renamed = False
        if counts.get(stem.casefold(), 0) > 1 and ext_tag:
            cand_stem = f'{stem}_{ext_tag}'
            was_renamed = True
        else:
            cand_stem = stem
        out_path = out_dir / f'{cand_stem}.{container}'
        idx = 1
        while str(out_path).casefold() in used:
            out_path = out_dir / f'{cand_stem}_{idx:03d}.{container}'
            idx += 1
            was_renamed = True
        used.add(str(out_path).casefold())
        plan.append((grp, out_path, was_renamed))
    return plan


class BatchVideoExportDialog(QDialog):
    """Batch export multiple open microscopy files using the current video export configuration (P2)."""

    def __init__(
        self,
        open_groups: list[dict],
        snapshot_builder,
        *,
        container: str = 'mp4',
        is_dark: bool = True,
        parent=None,
    ):
        super().__init__(parent)
        self._groups = list(open_groups)
        self._snapshot_builder = snapshot_builder
        self._container = container.lstrip('.').lower()
        self._cancel_event = threading.Event()
        self._thread: QThread | None = None
        self._worker: _BatchVideoWorker | None = None
        self.last_report: list[dict] = []

        self.setWindowTitle('Batch Video Export (Open Files)')
        self.resize(620, 440)
        self.setStyleSheet(_dialog_stylesheet(is_dark))

        root = QVBoxLayout(self)
        root.addWidget(QLabel('Select open files to export with the current Resolution, Encoding, and Overlay settings:'))

        self.file_list = QListWidget()
        for grp in self._groups:
            layers = grp.get('layers') or []
            n_t = int(grp.get('n_frames', 1))
            item = QListWidgetItem(f'{grp["name"]}   ({len(layers)} ch, {n_t} frames)')
            item.setData(Qt.ItemDataRole.UserRole, grp)
            item.setCheckState(Qt.CheckState.Checked)
            self.file_list.addItem(item)
        root.addWidget(self.file_list, 1)

        dir_row = QHBoxLayout()
        self.dir_label = QLabel('Output Folder: (Choose destination…)')
        self.dir_label.setObjectName('lutifyMuted')
        self._out_dir: Path | None = None
        browse_btn = QPushButton('Choose Folder…')
        browse_btn.clicked.connect(self._choose_dir)
        dir_row.addWidget(self.dir_label, 1)
        dir_row.addWidget(browse_btn)
        root.addLayout(dir_row)

        self.status_lbl = QLabel('Ready.')
        self.status_lbl.setObjectName('lutifyMuted')
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        root.addWidget(self.status_lbl)
        root.addWidget(self.progress_bar)

        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumHeight(110)
        root.addWidget(self.log_box)

        btns = QHBoxLayout()
        self.cancel_btn = QPushButton('Cancel')
        self.cancel_btn.clicked.connect(self._on_cancel)
        self.run_btn = QPushButton('Run Batch Export')
        self.run_btn.setObjectName('lutifyPrimaryBtn')
        self.run_btn.clicked.connect(self._start_batch)
        btns.addStretch(1)
        btns.addWidget(self.cancel_btn)
        btns.addWidget(self.run_btn)
        root.addLayout(btns)

    def set_output_dir(self, path: str | Path):
        self._out_dir = Path(path)
        self.dir_label.setText(f'Output Folder: {self._out_dir}')

    def _choose_dir(self):
        folder = QFileDialog.getExistingDirectory(self, 'Choose Batch Video Output Folder')
        if folder:
            self.set_output_dir(folder)

    def plan_batch_jobs(
        self,
        output_dir: Path | None = None,
    ) -> tuple[list[tuple[str, Path, VideoExportSnapshot]], list[tuple[str, str]], list[tuple[str, Path]]]:
        """Build preflight batch jobs with unique output paths and explicit skipped-task reasons (Item 05)."""
        target_dir = Path(output_dir) if output_dir is not None else self._out_dir
        if target_dir is None:
            return [], [], []
        selected: list[dict] = []
        for i in range(self.file_list.count()):
            item = self.file_list.item(i)
            if item.checkState() == Qt.CheckState.Checked:
                selected.append(item.data(Qt.ItemDataRole.UserRole))
        path_plan = deduplicate_batch_video_paths(selected, target_dir, self._container)
        jobs: list[tuple[str, Path, VideoExportSnapshot]] = []
        skipped: list[tuple[str, str]] = []
        renamed: list[tuple[str, Path]] = []
        for grp, out_path, was_renamed in path_plan:
            if was_renamed:
                renamed.append((grp['name'], out_path))
            try:
                snap = self._snapshot_builder(grp)
                jobs.append((grp['name'], out_path, snap))
            except Exception as exc:
                skipped.append((grp['name'], str(exc)))
        return jobs, skipped, renamed

    def _start_batch(self):
        if self._out_dir is None:
            self._choose_dir()
            if self._out_dir is None:
                return
        self._out_dir.mkdir(parents=True, exist_ok=True)
        jobs, skipped, renamed = self.plan_batch_jobs(self._out_dir)
        self.log_box.clear()
        for name, out_p in renamed:
            self.log_box.append(f'[RENAMED] {name} → {out_p.name} (stem collision avoided)')
        for name, reason in skipped:
            self.log_box.append(f'[SKIP] {name}: {reason}')
        if not jobs:
            QMessageBox.warning(self, 'Batch Export', 'No valid files selected for batch video export.')
            return

        self._cancel_event.clear()
        self.run_btn.setEnabled(False)
        self._thread = QThread(self)
        self._worker = _BatchVideoWorker(jobs, self._cancel_event)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.file_started.connect(self._on_file_started)
        self._worker.file_progress.connect(self._on_file_progress)
        self._worker.file_finished.connect(self._on_file_finished)
        self._worker.all_done.connect(self._on_all_done)
        self._thread.start()

    def _on_file_started(self, idx: int, total: int, label: str):
        self.status_lbl.setText(f'Exporting file {idx + 1} / {total}: {label}')
        self.progress_bar.setValue(0)

    def _on_file_progress(self, done: int, total: int):
        self.progress_bar.setMaximum(max(1, total))
        self.progress_bar.setValue(done)

    def _on_file_finished(self, _idx: int, label: str, ok: bool, detail: str):
        tag = 'OK' if ok else 'FAILED'
        self.log_box.append(f'[{tag}] {label} — {detail}')

    def _on_all_done(self, report: list):
        self.last_report = list(report)
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait(5000)
            self._thread = None
        self._worker = None
        self.run_btn.setEnabled(True)
        n_ok = sum(1 for r in report if r['ok'])
        self.status_lbl.setText(f'Batch finished: {n_ok} / {len(report)} succeeded.')

    def _on_cancel(self):
        if self._thread is not None and self._thread.isRunning():
            self._cancel_event.set()
            self.status_lbl.setText('Cancelling batch export…')
        else:
            self.reject()

    def closeEvent(self, event):
        if self._thread is not None and self._thread.isRunning():
            self._cancel_event.set()
            self._thread.quit()
            self._thread.wait(5000)
        super().closeEvent(event)


class VideoExportDialog(QDialog):
    """High-speed pixel-exact scientific video exporter with 1:1 preview, Test Export & Batch Export (§7)."""

    def __init__(
        self,
        layers: list,
        *,
        rois: list | None = None,
        selected_roi=None,
        trace_snapshot: dict | None = None,
        current_z: int | None = None,
        viewer=None,
        overlay_config: OverlayConfig | None = None,
        open_groups: list[dict] | None = None,
        is_dark: bool | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self.layers = list(layers)
        self.rois = list(rois or [])
        self._selected_roi = selected_roi
        self.trace_snapshot = trace_snapshot
        self._current_z = current_z
        self._viewer = viewer
        self._overlay_config = overlay_config.clone() if overlay_config is not None else None
        self._open_groups = list(open_groups or [])
        if is_dark is None:
            is_dark = bool(getattr(parent, '_is_dark_ui', lambda: True)())
        self._is_dark = bool(is_dark)

        self._zoom_mode = 'Fit'
        self._syncing = False
        self._last_preview_rgb: np.ndarray | None = None
        self._last_snapshot: VideoExportSnapshot | None = None
        self._cancel_event = threading.Event()
        self._worker_thread: QThread | None = None
        self._worker: QObject | None = None
        self._last_export_stats: ExportStats | None = None
        self._last_export_path: Path | None = None
        self._test_dialog: TestExportCompareDialog | None = None

        t_ax = _axis_index(self.layers[0], ('t', 'time')) if self.layers else None
        data0 = (
            self.layers[0].data[0]
            if (self.layers and getattr(self.layers[0], 'multiscale', False))
            else (self.layers[0].data if self.layers else np.zeros((1, 16, 16)))
        )
        self._n_t = int(data0.shape[t_ax]) if t_ax is not None else 1
        self._src_h = int(data0.shape[-2])
        self._src_w = int(data0.shape[-1])
        self._has_trace = bool(trace_snapshot and trace_snapshot.get('series'))
        self._has_events = bool(trace_snapshot and trace_snapshot.get('events'))

        self.setWindowTitle('Export Time-Series Video')
        self.resize(1160, 760)
        self.setStyleSheet(_dialog_stylesheet(self._is_dark))

        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(45)
        self._preview_timer.timeout.connect(self._update_preview_and_summary)

        self._build_ui()
        self._apply_preset_to_controls('high_quality', initial=True)
        self._update_preview_and_summary()

    # ------------------------------------------------------------------
    # UI Construction (§7)
    # ------------------------------------------------------------------

    def _make_section(self, title: str) -> tuple[QFrame, QFormLayout]:
        box = QFrame()
        box.setObjectName('lutifyVideoSection')
        outer = QVBoxLayout(box)
        outer.setContentsMargins(10, 8, 10, 8)
        outer.setSpacing(6)
        hdr = QLabel(title)
        hdr.setObjectName('lutifySectionTitle')
        outer.addWidget(hdr)
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(6)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        outer.addLayout(form)
        return box, form

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # ---- LEFT: Structured Scrollable Controls ----
        left_scroll = QScrollArea()
        left_scroll.setObjectName('lutifyLeftScroll')
        left_scroll.setWidgetResizable(True)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        left_container = QWidget()
        left_container.setObjectName('lutifyVideoLeftPane')
        left_col = QVBoxLayout(left_container)
        left_col.setContentsMargins(0, 0, 8, 0)
        left_col.setSpacing(8)

        # 1. Image section
        sec_img, f_img = self._make_section('Image & Layout')
        self.layout_combo = QComboBox()
        self.layout_combo.addItem('Merged Image', 'merge')
        if len(self.layers) > 1:
            self.layout_combo.addItem('Multi-Channel Tiled + Merge', 'tiled')
            self.layout_combo.addItem('Channels Side-by-Side', 'channels_side_by_side')
        for idx, layer in enumerate(self.layers):
            cname = channel_presentation(layer)[0]
            self.layout_combo.addItem(f'Channel {idx + 1}: {cname}', f'channel_id:{id(layer)}')
        f_img.addRow('Layout', self.layout_combo)

        self.region_combo = QComboBox()
        self.region_combo.addItem('Full Image', 'full')
        if self._viewer is not None:
            self.region_combo.addItem('Current View', 'current_view')
        if self.rois:
            self.region_combo.addItem('Selected Region (ROI)', 'selected_region')
        f_img.addRow('Region', self.region_combo)

        self.roi_region_combo = QComboBox()
        for roi in self.rois:
            self.roi_region_combo.addItem(getattr(roi, 'name', 'ROI'), roi)
            if self._selected_roi is not None and roi is self._selected_roi:
                self.roi_region_combo.setCurrentIndex(self.roi_region_combo.count() - 1)
        self.roi_region_combo.setVisible(False)
        f_img.addRow('Region ROI', self.roi_region_combo)
        self._roi_region_label = f_img.labelForField(self.roi_region_combo)
        if self._roi_region_label is not None:
            self._roi_region_label.setVisible(False)

        self.res_combo = QComboBox()
        for label, key in (
            ('Original (1:1)', 'original'),
            ('50%', '50%'),
            ('150%', '150%'),
            ('200%', '200%'),
            ('HD (1280×720)', 'hd'),
            ('Full HD (1920×1080)', 'fhd'),
            ('QHD (2560×1440)', 'qhd'),
            ('4K UHD (3840×2160)', '4k'),
            ('Custom Scale (%)', 'custom_scale'),
            ('Custom Canvas (px)', 'custom_canvas'),
        ):
            self.res_combo.addItem(label, key)
        f_img.addRow('Resolution', self.res_combo)

        self.scale_spin = QDoubleSpinBox()
        self.scale_spin.setRange(10.0, 400.0)
        self.scale_spin.setSingleStep(10.0)
        self.scale_spin.setValue(100.0)
        self.scale_spin.setSuffix(' %')
        f_img.addRow('Scale', self.scale_spin)
        self._scale_label = f_img.labelForField(self.scale_spin)

        custom_wh_row = QWidget()
        wh_l = QHBoxLayout(custom_wh_row)
        wh_l.setContentsMargins(0, 0, 0, 0)
        wh_l.setSpacing(4)
        self.custom_w_spin = QSpinBox()
        self.custom_w_spin.setRange(16, 8192)
        self.custom_w_spin.setValue(self._src_w)
        self.custom_h_spin = QSpinBox()
        self.custom_h_spin.setRange(16, 8192)
        self.custom_h_spin.setValue(self._src_h)
        wh_l.addWidget(self.custom_w_spin)
        wh_l.addWidget(QLabel('×'))
        wh_l.addWidget(self.custom_h_spin)
        self._custom_wh_row = custom_wh_row
        f_img.addRow('Canvas W × H', custom_wh_row)
        self._custom_wh_label = f_img.labelForField(custom_wh_row)

        self.fit_mode_combo = QComboBox()
        self.fit_mode_combo.addItem('Fit (Letterbox)', 'fit')
        self.fit_mode_combo.addItem('Crop to Fill', 'crop')
        f_img.addRow('Canvas Fit', self.fit_mode_combo)
        self._fit_mode_label = f_img.labelForField(self.fit_mode_combo)

        self.preserve_aspect_cb = QCheckBox('Preserve Aspect Ratio')
        self.preserve_aspect_cb.setChecked(True)
        f_img.addRow('', self.preserve_aspect_cb)

        self.upscale_combo = QComboBox()
        self.upscale_combo.addItem('Bicubic', 'bicubic')
        self.upscale_combo.addItem('Lanczos', 'lanczos')
        self.upscale_combo.addItem('Nearest (Labels)', 'nearest')
        f_img.addRow('Upscale Filter', self.upscale_combo)

        sp_row = QWidget()
        sp_l = QHBoxLayout(sp_row)
        sp_l.setContentsMargins(0, 0, 0, 0)
        sp_l.setSpacing(6)
        self.spacing_spin = QSpinBox()
        self.spacing_spin.setRange(0, 64)
        self.spacing_spin.setValue(0)
        self.spacing_spin.setSuffix(' px')
        self.margin_spin = QSpinBox()
        self.margin_spin.setRange(0, 128)
        self.margin_spin.setValue(0)
        self.margin_spin.setSuffix(' px')
        sp_l.addWidget(QLabel('Spacing'))
        sp_l.addWidget(self.spacing_spin)
        sp_l.addWidget(QLabel('Margin'))
        sp_l.addWidget(self.margin_spin)
        f_img.addRow('Padding', sp_row)

        left_col.addWidget(sec_img)

        # 2. Time Range section
        sec_time, f_time = self._make_section('Time Range (0-based inclusive)')
        self.start_spin = QSpinBox()
        self.start_spin.setRange(0, max(0, self._n_t - 1))
        self.start_spin.setValue(0)
        self.end_spin = QSpinBox()
        self.end_spin.setRange(0, max(0, self._n_t - 1))
        self.end_spin.setValue(max(0, self._n_t - 1))
        self.step_spin = QSpinBox()
        self.step_spin.setRange(1, max(1, self._n_t))
        self.step_spin.setValue(1)
        self.fps_spin = QDoubleSpinBox()
        self.fps_spin.setRange(0.5, 120.0)
        self.fps_spin.setDecimals(1)
        self.fps_spin.setValue(10.0)
        self.fps_spin.setSuffix(' fps')

        f_time.addRow('Start Frame', self.start_spin)
        f_time.addRow('End Frame', self.end_spin)
        f_time.addRow('Frame Step', self.step_spin)
        f_time.addRow('Playback FPS', self.fps_spin)

        self.time_summary_lbl = QLabel('')
        self.time_summary_lbl.setObjectName('lutifyMuted')
        self.time_summary_lbl.setWordWrap(True)
        f_time.addRow('', self.time_summary_lbl)
        left_col.addWidget(sec_time)

        # 3. Encoding section
        sec_enc, f_enc = self._make_section('Encoding & Quality')
        self.preset_combo = QComboBox()
        for label, key in (
            ('High Quality (Default — 100%)', 'high_quality'),
            ('Fast Preview (50%)', 'fast_preview'),
            ('Publication (CRF 15, 4:2:0)', 'publication'),
            ('Publication 4:4:4 (Sharp R/G)', 'publication_444'),
            ('Lossless RGB (FFV1 MKV)', 'lossless_rgb'),
            ('Animated GIF (256-color)', 'gif'),
        ):
            self.preset_combo.addItem(label, key)
        f_enc.addRow('Preset', self.preset_combo)

        self.format_combo = QComboBox()
        self.format_combo.addItem('MP4 (.mp4)', 'mp4')
        self.format_combo.addItem('MKV (.mkv)', 'mkv')
        self.format_combo.addItem('GIF (.gif)', 'gif')
        f_enc.addRow('Format', self.format_combo)

        self.hw_combo = QComboBox()
        self.hw_combo.addItem('Auto (NVENC → CPU fallback)', 'auto')
        self.hw_combo.addItem('NVIDIA NVENC (Hardware)', 'nvenc')
        self.hw_combo.addItem('CPU Only (libx264 / FFV1)', 'cpu')
        f_enc.addRow('Hardware Accel', self.hw_combo)

        self.encoder_combo = QComboBox()
        self.encoder_combo.addItem('Auto (H.264)', 'auto')
        self.encoder_combo.addItem('H.264 NVENC', 'h264_nvenc')
        self.encoder_combo.addItem('libx264 (CPU)', 'libx264')
        self.encoder_combo.addItem('FFV1 (Lossless RGB)', 'ffv1')
        self.encoder_combo.addItem('GIF (Streaming)', 'gif')
        f_enc.addRow('Encoder', self.encoder_combo)

        # Independent CQ (NVENC) and CRF (x264) quality spinboxes (§6)
        q_row = QWidget()
        q_l = QHBoxLayout(q_row)
        q_l.setContentsMargins(0, 0, 0, 0)
        q_l.setSpacing(6)
        self.nvenc_cq_spin = QSpinBox()
        self.nvenc_cq_spin.setRange(0, 51)
        self.nvenc_cq_spin.setValue(18)
        self.nvenc_cq_spin.setPrefix('CQ ')
        self.nvenc_cq_spin.setToolTip('H.264 NVENC Constant Quality (lower = higher quality; independent of x264 CRF).')
        self.x264_crf_spin = QSpinBox()
        self.x264_crf_spin.setRange(0, 51)
        self.x264_crf_spin.setValue(17)
        self.x264_crf_spin.setPrefix('CRF ')
        self.x264_crf_spin.setToolTip('CPU libx264 Constant Rate Factor (lower = higher quality; independent of NVENC CQ).')
        q_l.addWidget(self.nvenc_cq_spin)
        q_l.addWidget(self.x264_crf_spin)
        f_enc.addRow('Quality', q_row)

        self.pix_fmt_combo = QComboBox()
        self.pix_fmt_combo.addItem('yuv420p (4:2:0 — Standard)', 'yuv420p')
        self.pix_fmt_combo.addItem('yuv444p (4:4:4 — Sharp R/G)', 'yuv444p')
        self.pix_fmt_combo.addItem('bgr0 (Lossless RGB)', 'bgr0')
        f_enc.addRow('Pixel Format', self.pix_fmt_combo)

        self.warn_banner = QLabel('')
        self.warn_banner.setObjectName('lutifyWarnBanner')
        self.warn_banner.setWordWrap(True)
        self.warn_banner.setVisible(False)
        f_enc.addRow(self.warn_banner)

        left_col.addWidget(sec_enc)

        # 4. Overlays section
        sec_ov, f_ov = self._make_section('Overlays & Synced Trace')
        self.match_viewer_cb = QCheckBox('Match Viewer Style (Overlay Studio)')
        self.match_viewer_cb.setChecked(self._overlay_config is not None)
        self.match_viewer_cb.setEnabled(self._overlay_config is not None)

        self.scale_cb = QCheckBox('Show Scale Bar')
        self.scale_cb.setChecked(
            self._overlay_config.scale_bar.visible if self._overlay_config is not None else True
        )
        self.pixel_scale_cb = QCheckBox('Use Pixel Scale Bar (px)')
        self.pixel_scale_cb.setToolTip('Allow pixel-unit scale bar when physical pixel calibration is unavailable.')
        py_um, px_um = _layer_pixel_size_um(self.layers[0]) if self.layers else (None, None)
        self.pixel_scale_cb.setVisible(px_um is None or px_um <= 0)

        self.ts_cb = QCheckBox('Show Timestamp')
        self.ts_cb.setChecked(True)
        self.speed_cb = QCheckBox('Show Playback Speed (e.g. 5×)')
        self.speed_cb.setChecked(True)
        self.fc_cb = QCheckBox('Show Frame Counter')
        self.fc_cb.setChecked(bool(self._overlay_config and self._overlay_config.frame_counter.visible))
        self.ch_lbl_cb = QCheckBox('Show Channel Labels')
        self.ch_lbl_cb.setChecked(False)
        self.border_cb = QCheckBox('Show Panel Borders')
        self.border_cb.setChecked(False)
        self.roi_cb = QCheckBox('Overlay ROIs & Contours')
        self.roi_cb.setChecked(bool(self.rois))
        self.roi_cb.setEnabled(bool(self.rois))
        self.trace_cb = QCheckBox('Sync Fluorescence Curve')
        self.trace_cb.setChecked(self._has_trace)
        self.trace_cb.setEnabled(self._has_trace)
        self.events_cb = QCheckBox('Show Experimental Events on Trace')
        self.events_cb.setChecked(self._has_events)
        self.events_cb.setEnabled(self._has_trace and self._has_events)

        self.trace_mode_combo = QComboBox()
        self.trace_mode_combo.addItem('Full Trace (Moving Cursor)', 'full')
        self.trace_mode_combo.addItem('Progressive Trace (Growing)', 'progressive')
        self.trace_mode_combo.setEnabled(self._has_trace)
        self.trace_h_spin = QSpinBox()
        self.trace_h_spin.setRange(160, 800)
        self.trace_h_spin.setSingleStep(40)
        self.trace_h_spin.setValue(360)
        self.trace_h_spin.setSuffix(' px')
        self.trace_h_spin.setEnabled(self._has_trace)

        for cb in (
            self.match_viewer_cb, self.scale_cb, self.pixel_scale_cb,
            self.ts_cb, self.speed_cb, self.fc_cb,
            self.ch_lbl_cb, self.border_cb, self.roi_cb, self.trace_cb, self.events_cb,
        ):
            f_ov.addRow(cb)
        f_ov.addRow('Trace Mode', self.trace_mode_combo)
        f_ov.addRow('Trace Height', self.trace_h_spin)

        left_col.addWidget(sec_ov)
        left_col.addStretch(1)
        left_scroll.setWidget(left_container)
        left_scroll.setMinimumWidth(405)
        left_scroll.setMaximumWidth(470)
        splitter.addWidget(left_scroll)

        # ---- RIGHT: Live Pixel-Exact Preview + Output Summary + Progress ----
        right_widget = QWidget()
        right_widget.setObjectName('lutifyVideoRightPane')
        right_col = QVBoxLayout(right_widget)
        right_col.setContentsMargins(6, 0, 0, 0)
        right_col.setSpacing(8)

        # Preview toolbar
        pbar = QHBoxLayout()
        pbar.addWidget(QLabel('<b>Preview</b>'))
        self.preview_info_lbl = QLabel('')
        self.preview_info_lbl.setObjectName('lutifyMuted')
        pbar.addWidget(self.preview_info_lbl, 1)

        self._zoom_group = QButtonGroup(self)
        self.zoom_buttons: dict[str, QPushButton] = {}
        for mode in ('Fit', '100%', '200%'):
            zb = QPushButton(mode)
            zb.setObjectName('lutifyZoomBtn')
            zb.setCheckable(True)
            zb.setChecked(mode == 'Fit')
            zb.clicked.connect(lambda _c=False, m=mode: self._set_preview_zoom(m))
            self._zoom_group.addButton(zb)
            self.zoom_buttons[mode] = zb
            pbar.addWidget(zb)

        self.test_export_btn = QPushButton('Test Export (20f)…')
        self.test_export_btn.setToolTip('Real encode + decode of 10–30 frames for side-by-side quality inspection.')
        self.test_export_btn.clicked.connect(self._run_test_export)
        pbar.addWidget(self.test_export_btn)
        right_col.addLayout(pbar)

        # Scrollable preview canvas (supports 1:1 and 200% pixel inspection!)
        self.preview_scroll = QScrollArea()
        self.preview_scroll.setObjectName('lutifyPreviewScroll')
        self.preview_scroll.setWidgetResizable(False)
        self.preview_scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_scroll.setMinimumSize(480, 360)
        self.preview_label = QLabel('Preview')
        self.preview_label.setStyleSheet('background: #000000;')
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_scroll.setWidget(self.preview_label)
        right_col.addWidget(self.preview_scroll, 1)

        # Frame scrubber
        scrub = QHBoxLayout()
        scrub.addWidget(QLabel('Frame:'))
        self.preview_slider = QSlider(Qt.Orientation.Horizontal)
        self.preview_slider.setRange(0, max(0, self._n_t - 1))
        self.preview_slider.valueChanged.connect(self._on_preview_slider_changed)
        scrub.addWidget(self.preview_slider, 1)
        self.preview_frame_lbl = QLabel('0 / 0')
        self.preview_frame_lbl.setObjectName('lutifyMuted')
        scrub.addWidget(self.preview_frame_lbl)
        right_col.addLayout(scrub)

        # Output Summary card (§7)
        summary_frame = QFrame()
        summary_frame.setObjectName('lutifyVideoSection')
        sum_l = QVBoxLayout(summary_frame)
        sum_l.setContentsMargins(10, 8, 10, 8)
        sum_l.setSpacing(4)
        shdr = QLabel('Output Summary')
        shdr.setObjectName('lutifySectionTitle')
        sum_l.addWidget(shdr)
        self.summary_text = QLabel('')
        self.summary_text.setWordWrap(True)
        self.summary_text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        sum_l.addWidget(self.summary_text)
        right_col.addWidget(summary_frame)

        # Non-blocking Progress card (§7)
        prog_frame = QFrame()
        prog_frame.setObjectName('lutifyVideoSection')
        prog_l = QVBoxLayout(prog_frame)
        prog_l.setContentsMargins(10, 6, 10, 6)
        prog_l.setSpacing(4)
        self.progress_status = QLabel('Ready to export.')
        self.progress_status.setObjectName('lutifyMuted')
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        prog_l.addWidget(self.progress_status)
        prog_l.addWidget(self.progress_bar)
        right_col.addWidget(prog_frame)

        splitter.addWidget(right_widget)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        root.addWidget(splitter, 1)

        # Footer action buttons
        footer = QHBoxLayout()
        self.batch_btn = QPushButton('Batch Export Open Files…')
        self.batch_btn.setEnabled(len(self._open_groups) >= 1)
        self.batch_btn.clicked.connect(self._open_batch_export)
        footer.addWidget(self.batch_btn)
        footer.addStretch(1)
        self.cancel_btn = QPushButton('Close')
        self.cancel_btn.clicked.connect(self._on_cancel_or_close)
        self.export_btn = QPushButton('Export Video…')
        self.export_btn.setObjectName('lutifyPrimaryBtn')
        self.export_btn.setDefault(True)
        self.export_btn.clicked.connect(self._start_export_dialog)
        footer.addWidget(self.cancel_btn)
        footer.addWidget(self.export_btn)
        root.addLayout(footer)

        # Signal wiring
        self.preset_combo.currentIndexChanged.connect(self._on_preset_changed)
        self.layout_combo.currentIndexChanged.connect(self._on_layout_changed)
        self.region_combo.currentIndexChanged.connect(self._on_region_changed)
        self.res_combo.currentIndexChanged.connect(self._on_res_changed)
        self.format_combo.currentIndexChanged.connect(self._schedule_refresh)
        self.hw_combo.currentIndexChanged.connect(self._schedule_refresh)
        self.encoder_combo.currentIndexChanged.connect(self._schedule_refresh)
        self.pix_fmt_combo.currentIndexChanged.connect(self._schedule_refresh)
        self.roi_region_combo.currentIndexChanged.connect(self._schedule_refresh)
        self.fit_mode_combo.currentIndexChanged.connect(self._schedule_refresh)
        self.upscale_combo.currentIndexChanged.connect(self._schedule_refresh)
        self.trace_mode_combo.currentIndexChanged.connect(self._schedule_refresh)

        for sp in (
            self.scale_spin, self.custom_w_spin, self.custom_h_spin,
            self.spacing_spin, self.margin_spin,
            self.start_spin, self.end_spin, self.step_spin, self.fps_spin,
            self.nvenc_cq_spin, self.x264_crf_spin, self.trace_h_spin,
        ):
            sp.valueChanged.connect(self._schedule_refresh)

        for cb in (
            self.preserve_aspect_cb, self.match_viewer_cb, self.scale_cb, self.pixel_scale_cb,
            self.ts_cb, self.speed_cb, self.fc_cb, self.ch_lbl_cb, self.border_cb,
            self.roi_cb, self.trace_cb, self.events_cb,
        ):
            cb.toggled.connect(self._schedule_refresh)

    # ------------------------------------------------------------------
    # Control Synchronization
    # ------------------------------------------------------------------

    @staticmethod
    def _set_combo_by_data(combo: QComboBox, value):
        idx = combo.findData(value)
        if idx >= 0:
            combo.setCurrentIndex(idx)

    def _apply_preset_to_controls(self, preset_key: str, *, initial: bool = False):
        self._syncing = True
        try:
            enc = EncodingConfig.from_preset(preset_key)
            self._set_combo_by_data(self.format_combo, enc.container)
            self._set_combo_by_data(self.hw_combo, enc.hw_accel)
            self._set_combo_by_data(self.encoder_combo, enc.encoder)
            self._set_combo_by_data(self.pix_fmt_combo, enc.pix_fmt)
            self.nvenc_cq_spin.setValue(enc.nvenc_cq)
            self.x264_crf_spin.setValue(enc.x264_crf)
            if preset_key == 'fast_preview':
                self._set_combo_by_data(self.res_combo, '50%')
            elif initial or self.res_combo.currentData() == '50%':
                self._set_combo_by_data(self.res_combo, 'original')
            self._sync_visibility_controls()
        finally:
            self._syncing = False

    def _on_preset_changed(self):
        if self._syncing:
            return
        self._apply_preset_to_controls(str(self.preset_combo.currentData() or 'high_quality'))
        self._schedule_refresh()

    def _on_layout_changed(self):
        if self._syncing:
            return
        mode = str(self.layout_combo.currentData() or 'merge')
        is_multi = mode in ('tiled', 'channels_side_by_side') and len(self.layers) > 1
        with QSignalBlocker(self.ch_lbl_cb), QSignalBlocker(self.border_cb), QSignalBlocker(self.spacing_spin):
            self.ch_lbl_cb.setChecked(is_multi)
            self.border_cb.setChecked(
                bool(self._overlay_config.panel_borders.visible) if (is_multi and self._overlay_config) else False
            )
            self.spacing_spin.setValue(
                int(round(self._overlay_config.panel_borders.gap_px)) if (is_multi and self._overlay_config) else (8 if is_multi else 0)
            )
        self._schedule_refresh()

    def _on_region_changed(self):
        self._sync_visibility_controls()
        self._schedule_refresh()

    def _on_res_changed(self):
        self._sync_visibility_controls()
        self._schedule_refresh()

    def _sync_visibility_controls(self):
        res_key = str(self.res_combo.currentData() or 'original')
        is_custom_scale = res_key == 'custom_scale'
        is_custom_canvas = res_key == 'custom_canvas'
        is_fixed_canvas = res_key in ('hd', 'fhd', 'qhd', '4k', 'custom_canvas')

        self.scale_spin.setVisible(is_custom_scale)
        if self._scale_label is not None:
            self._scale_label.setVisible(is_custom_scale)
        self._custom_wh_row.setVisible(is_custom_canvas)
        if self._custom_wh_label is not None:
            self._custom_wh_label.setVisible(is_custom_canvas)
        self.fit_mode_combo.setVisible(is_fixed_canvas)
        if self._fit_mode_label is not None:
            self._fit_mode_label.setVisible(is_fixed_canvas)
        self.preserve_aspect_cb.setEnabled(is_custom_canvas)
        if not is_custom_canvas:
            with QSignalBlocker(self.preserve_aspect_cb):
                self.preserve_aspect_cb.setChecked(True)

        show_roi_pick = (self.region_combo.currentData() == 'selected_region') and bool(self.rois)
        self.roi_region_combo.setVisible(show_roi_pick)
        if self._roi_region_label is not None:
            self._roi_region_label.setVisible(show_roi_pick)

    def _schedule_refresh(self):
        if self._syncing:
            return
        self._preview_timer.start()

    # ------------------------------------------------------------------
    # Snapshot Assembly (Shared by Preview, Test Export, Final & Batch!)
    # ------------------------------------------------------------------

    def _current_crop(self, ref_layer) -> CropRegion:
        region_mode = str(self.region_combo.currentData() or 'full')
        raw = ref_layer.data[0] if getattr(ref_layer, 'multiscale', False) else ref_layer.data
        src_h, src_w = int(raw.shape[-2]), int(raw.shape[-1])
        if region_mode == 'current_view' and self._viewer is not None:
            return crop_from_viewer_camera(self._viewer, ref_layer)
        if region_mode == 'selected_region' and self.rois:
            roi = self.roi_region_combo.currentData() or self.rois[0]
            return crop_from_roi_bounds(roi, src_h, src_w)
        return CropRegion('full', 0, src_h, 0, src_w)

    def _current_resolution_spec(self) -> ResolutionSpec:
        preset = str(self.res_combo.currentData() or 'original')
        scale_map = {'original': 1.0, '50%': 0.5, '150%': 1.5, '200%': 2.0}
        scale_f = (self.scale_spin.value() / 100.0) if preset == 'custom_scale' else scale_map.get(preset, 1.0)
        return ResolutionSpec(
            preset=preset,
            scale_factor=scale_f,
            canvas_width=int(self.custom_w_spin.value()) if preset == 'custom_canvas' else 0,
            canvas_height=int(self.custom_h_spin.value()) if preset == 'custom_canvas' else 0,
            fit_mode=str(self.fit_mode_combo.currentData() or 'fit'),
            preserve_aspect=self.preserve_aspect_cb.isChecked(),
            upscale_filter=str(self.upscale_combo.currentData() or 'bicubic'),
        )

    def _current_encoding_config(self) -> EncodingConfig:
        preset = str(self.preset_combo.currentData() or 'high_quality')
        base = EncodingConfig.from_preset(preset)
        return EncodingConfig(
            preset=preset,
            container=str(self.format_combo.currentData() or base.container),
            encoder=str(self.encoder_combo.currentData() or base.encoder),
            hw_accel=str(self.hw_combo.currentData() or base.hw_accel),
            pix_fmt=str(self.pix_fmt_combo.currentData() or base.pix_fmt),
            nvenc_preset=base.nvenc_preset,
            nvenc_cq=int(self.nvenc_cq_spin.value()),
            x264_preset=base.x264_preset,
            x264_crf=int(self.x264_crf_spin.value()),
            gif_loop=0,
        )

    def _effective_overlay_config(self) -> OverlayConfig | None:
        if self._overlay_config is not None and self.match_viewer_cb.isChecked():
            cfg = self._overlay_config.clone()
        elif self.pixel_scale_cb.isVisible() and self.pixel_scale_cb.isChecked():
            cfg = OverlayConfig()
        else:
            return None
        if self.pixel_scale_cb.isVisible() and self.pixel_scale_cb.isChecked():
            cfg.scale_bar.unit_mode = 'px'
        return cfg

    def build_snapshot(
        self,
        *,
        layers: list | None = None,
        rois: list | None = None,
        trace_snapshot=_BATCH_INHERIT,
        z_index=_BATCH_INHERIT,
        start_frame: int | None = None,
        end_frame: int | None = None,
        layout_mode_override: str | None = None,
        crop_override: CropRegion | None = None,
    ) -> VideoExportSnapshot:
        use_layers = list(layers) if layers is not None else self.layers
        use_rois = list(rois) if rois is not None else self.rois
        t_ax = _axis_index(use_layers[0], ('t', 'time'))
        z_ax = _axis_index(use_layers[0], ('z', 'depth'))
        d0 = use_layers[0].data[0] if getattr(use_layers[0], 'multiscale', False) else use_layers[0].data
        n_t = int(d0.shape[t_ax]) if t_ax is not None else 1

        sf = int(self.start_spin.value()) if start_frame is None else int(start_frame)
        ef = int(self.end_spin.value()) if end_frame is None else int(end_frame)
        sf = max(0, min(sf, n_t - 1))
        ef = max(sf, min(ef, n_t - 1))

        # Strictly distinguish inherit vs explicit None vs per-file trace (Item 05)
        if trace_snapshot is _BATCH_INHERIT:
            tr = self.trace_snapshot if self.trace_cb.isChecked() else None
        else:
            tr = trace_snapshot if (trace_snapshot is not None and self.trace_cb.isChecked()) else None
        if tr is not None and not self.events_cb.isChecked():
            tr = dict(tr)
            tr['events'] = []

        # Strictly resolve Z per target file (never leak File A's Z=3 onto a 2D or shorter File B!)
        if z_index is _BATCH_INHERIT:
            eff_z = self._current_z
        else:
            eff_z = z_index
        if z_ax is None:
            eff_z = None
        elif eff_z is not None:
            z_size = int(d0.shape[z_ax])
            eff_z = max(0, min(int(eff_z), max(0, z_size - 1)))

        layout_mode = layout_mode_override or str(self.layout_combo.currentData() or 'merge')
        crop = crop_override if crop_override is not None else self._current_crop(use_layers[0])
        cfg = self._effective_overlay_config()
        match_viewer = cfg is not None

        return build_video_export_snapshot(
            use_layers,
            start_frame=sf,
            end_frame=ef,
            step=int(self.step_spin.value()),
            fps=float(self.fps_spin.value()),
            z_index=eff_z,
            dims=(self._viewer.dims if (self._viewer is not None and layers is None) else None),
            layout_mode=layout_mode,
            crop=crop,
            resolution=self._current_resolution_spec(),
            encoding=self._current_encoding_config(),
            panel_spacing=int(self.spacing_spin.value()),
            outer_margin=int(self.margin_spin.value()),
            show_timestamp=self.ts_cb.isChecked(),
            show_speed=self.speed_cb.isChecked(),
            show_frame_counter=self.fc_cb.isChecked(),
            show_scale_bar=self.scale_cb.isChecked(),
            show_channel_labels=self.ch_lbl_cb.isChecked(),
            show_panel_borders=self.border_cb.isChecked(),
            rois=use_rois,
            show_rois=self.roi_cb.isChecked() and bool(use_rois),
            trace_snapshot=tr,
            trace_mode=str(self.trace_mode_combo.currentData() or 'full'),
            trace_height=int(self.trace_h_spin.value()) if tr is not None else 0,
            overlay_config=cfg,
            match_viewer=match_viewer,
        )

    # ------------------------------------------------------------------
    # Live Preview & Output Summary (§7)
    # ------------------------------------------------------------------

    def _set_preview_zoom(self, mode: str):
        self._zoom_mode = mode
        if self._last_preview_rgb is not None:
            self._display_preview_pixmap(self._last_preview_rgb)

    def _display_preview_pixmap(self, rgb: np.ndarray):
        pix = _rgb_to_pixmap(rgb)
        if self._zoom_mode == 'Fit':
            self.preview_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            self.preview_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            vw = max(200, self.preview_scroll.viewport().width() - 8)
            vh = max(200, self.preview_scroll.viewport().height() - 8)
            pix = pix.scaled(vw, vh, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        else:
            self.preview_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
            self.preview_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
            if self._zoom_mode == '200%':
                pix = pix.scaled(
                    pix.width() * 2, pix.height() * 2,
                    Qt.AspectRatioMode.IgnoreAspectRatio,
                    Qt.TransformationMode.FastTransformation,
                )
        # '100%' renders exact 1:1 output pixels inside scroll area!
        self.preview_label.setPixmap(pix)
        self.preview_label.resize(pix.size())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._zoom_mode == 'Fit' and self._last_preview_rgb is not None:
            self._display_preview_pixmap(self._last_preview_rgb)

    def _on_preview_slider_changed(self, idx: int):
        if self._last_snapshot is None or not self._last_snapshot.frame_indices:
            return
        idx = max(0, min(len(self._last_snapshot.frame_indices) - 1, int(idx)))
        src_f = self._last_snapshot.frame_indices[idx]
        self._render_preview_for_index(self._last_snapshot, idx, src_f)

    def _render_preview_for_index(self, snap: VideoExportSnapshot, out_idx: int, src_f: int):
        try:
            rgb = render_single_preview_frame(snap, src_f)
        except Exception as exc:
            self.preview_label.setText(f'Preview error: {exc}')
            return
        self._last_preview_rgb = rgb
        self._display_preview_pixmap(rgb)
        t_txt = ''
        if snap.time_unit == 's' and src_f < len(snap.timestamps):
            t_txt = f'  •  t = {snap.timestamps[src_f]:.2f} s'
        self.preview_frame_lbl.setText(f'Src #{src_f}  (Out {out_idx + 1}/{len(snap.frame_indices)}){t_txt}')
        self.preview_info_lbl.setText(f'{snap.layout.final_w} × {snap.layout.final_h} px  ({self._zoom_mode})')

    def _update_preview_and_summary(self):
        if not self.layers:
            return
        if self.end_spin.value() < self.start_spin.value():
            with QSignalBlocker(self.end_spin):
                self.end_spin.setValue(self.start_spin.value())

        warnings: list[str] = []
        try:
            snap = self.build_snapshot()
        except Exception as exc:
            self._last_snapshot = None
            self.warn_banner.setText(str(exc))
            self.warn_banner.setVisible(True)
            self.summary_text.setText(f'Configuration error: {exc}')
            self.export_btn.setEnabled(False)
            self.test_export_btn.setEnabled(False)
            return

        self._last_snapshot = snap
        lay = snap.layout
        n_out = len(snap.frame_indices)
        dur_s = n_out / max(0.1, snap.fps)

        # Time basis summary (§4)
        spd_part = f'  •  Speed: {snap.speed_label}' if snap.speed_label else ''
        tb_note = (
            'No time calibration (physical time & speed hidden)'
            if snap.time_unit != 's' else snap.time_source
        )
        self.time_summary_lbl.setText(
            f'Output: {n_out} frames ({snap.frame_indices[0]} → {snap.frame_indices[-1]}, step {snap.frame_step})  •  '
            f'Duration: {dur_s:.2f} s{spd_part}\nTime basis: {tb_note}'
        )

        # Probe resolved encoder (cached after first probe -> instant!)
        enc_summary = ''
        enc_ok = True
        try:
            resolved = resolve_and_probe_encoder(snap.encoding, lay.final_w, lay.final_h, snap.fps)
            enc_summary = f'{resolved.quality_label}  [{resolved.pix_fmt}]'
            if resolved.fallback_reason:
                enc_summary += f'  (Fallback: {resolved.fallback_reason})'
            if resolved.compatibility_note:
                warnings.append(resolved.compatibility_note)
        except Exception as exc:
            enc_ok = False
            enc_summary = f'Unavailable: {exc}'
            warnings.append(str(exc))

        if snap.calibration_warning:
            warnings.append(snap.calibration_warning)
        if snap.compatibility_warning:
            warnings.append(snap.compatibility_warning)

        self.warn_banner.setText('\n'.join(warnings))
        self.warn_banner.setVisible(bool(warnings))
        self.export_btn.setEnabled(enc_ok and self._worker_thread is None)
        self.test_export_btn.setEnabled(enc_ok and self._worker_thread is None)

        est_mb, est_basis = estimate_output_size_mb(snap)
        p0 = lay.panels[0]
        pad_str = 'None' if (lay.pad_right == 0 and lay.pad_bottom == 0) else f'+{lay.pad_right} R, +{lay.pad_bottom} B'
        crop_str = (
            f'Full ({lay.crop.width}×{lay.crop.height})'
            if lay.crop.mode == 'full'
            else f'{lay.crop.mode} [x:{lay.crop.x0}..{lay.crop.x1}, y:{lay.crop.y0}..{lay.crop.y1}] ({lay.crop.width}×{lay.crop.height})'
        )
        self.summary_text.setText(
            f'<b>Source:</b> {lay.source_w}×{lay.source_h} px  |  <b>Region:</b> {crop_str}<br>'
            f'<b>Panel:</b> {p0.w}×{p0.h} px × {len(lay.panels)}  (Scale {p0.scale_x:.2f}×)  |  '
            f'<b>Final Video:</b> {lay.final_w}×{lay.final_h} px  (Pad: {pad_str})<br>'
            f'<b>Encoder:</b> {enc_summary}<br>'
            f'<b>Est. Size:</b> ~{est_mb:.1f} MB  <span style="opacity:0.75">({est_basis})</span>'
        )

        # Update preview scrubber range while preserving position
        cur_pos = min(self.preview_slider.value(), max(0, n_out - 1))
        with QSignalBlocker(self.preview_slider):
            self.preview_slider.setRange(0, max(0, n_out - 1))
            self.preview_slider.setValue(cur_pos)
        self._render_preview_for_index(snap, cur_pos, snap.frame_indices[cur_pos])

    # ------------------------------------------------------------------
    # Test Export (10–30 Frame Real Encode + Decode Comparison) (§7)
    # ------------------------------------------------------------------

    def _run_test_export(self):
        if self._last_snapshot is None or self._worker_thread is not None:
            return
        frames = self._last_snapshot.frame_indices
        cur_pos = max(0, min(self.preview_slider.value(), len(frames) - 1))
        clip_len = min(len(frames), 20)
        start_i = max(0, min(cur_pos, len(frames) - clip_len))
        sub_frames = frames[start_i:start_i + clip_len]

        test_snap = self.build_snapshot(start_frame=sub_frames[0], end_frame=sub_frames[-1])
        self._set_busy(True, f'Running {len(test_snap.frame_indices)}-frame real Test Export (encode + decode)…')
        self._cancel_event.clear()

        self._worker_thread = QThread(self)
        self._worker = _TestExportWorker(test_snap, self._cancel_event)
        self._worker.moveToThread(self._worker_thread)
        self._worker_thread.started.connect(self._worker.run)
        self._worker.finished.connect(self._on_test_export_done)
        self._worker.failed.connect(self._on_test_export_failed)
        self._worker_thread.start()

    def _on_test_export_done(self, result: dict):
        self._cleanup_worker()
        self._set_busy(False, 'Test export ready.')
        dlg = TestExportCompareDialog(result, is_dark=self._is_dark, parent=self)
        self._test_dialog = dlg
        dlg.show()

    def _on_test_export_failed(self, err: str):
        self._cleanup_worker()
        self._set_busy(False, f'Test export failed: {err}')
        QMessageBox.warning(self, 'Test Export Failed', err)

    # ------------------------------------------------------------------
    # Non-Blocking Background Final Export (§5, §7)
    # ------------------------------------------------------------------

    def _start_export_dialog(self):
        if self._last_snapshot is None or self._worker_thread is not None:
            return
        cont = self._last_snapshot.encoding.container
        filters = {
            'mp4': 'MP4 Video (*.mp4);;MKV Video (*.mkv);;Animated GIF (*.gif)',
            'mkv': 'MKV Video (*.mkv);;MP4 Video (*.mp4);;Animated GIF (*.gif)',
            'gif': 'Animated GIF (*.gif);;MP4 Video (*.mp4);;MKV Video (*.mkv)',
        }.get(cont, 'MP4 Video (*.mp4);;MKV Video (*.mkv);;Animated GIF (*.gif)')
        path, _ = QFileDialog.getSaveFileName(self, 'Export Time-Series Video', f'timelapse.{cont}', filters)
        if not path:
            return
        self.start_export_to_path(path)

    def start_export_to_path(self, path: str | Path):
        """Programmatic entry point to launch non-blocking background export to a given path."""
        out_path = Path(path)
        snap = self.build_snapshot()
        # Re-validate container compatibility against chosen file suffix before starting worker
        try:
            resolve_and_probe_encoder(snap.encoding, snap.layout.final_w, snap.layout.final_h, snap.fps, path_suffix=out_path.suffix)
        except Exception as exc:
            QMessageBox.warning(self, 'Export Configuration Error', str(exc))
            return

        self._last_export_path = out_path
        self._last_export_stats = None
        self._cancel_event.clear()
        self.progress_bar.setRange(0, max(1, len(snap.frame_indices)))
        self.progress_bar.setValue(0)
        self._set_busy(True, f'Exporting {len(snap.frame_indices)} frames to {out_path.name}…')

        self._worker_thread = QThread(self)
        self._worker = _ExportWorker(out_path, snap, self._cancel_event)
        self._worker.moveToThread(self._worker_thread)
        self._worker_thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._on_export_progress)
        self._worker.finished.connect(self._on_export_finished)
        self._worker.failed.connect(self._on_export_failed)
        self._worker_thread.start()

    def _on_export_progress(self, done: int, total: int, elapsed: float, speed_fps: float):
        self.progress_bar.setMaximum(max(1, total))
        self.progress_bar.setValue(done)
        eta = ((total - done) / speed_fps) if speed_fps > 0.05 else 0.0
        self.progress_status.setText(
            f'Frames: {done} / {total}  •  Speed: {speed_fps:.1f} fps  •  '
            f'Elapsed: {elapsed:.1f} s  •  ETA: {eta:.1f} s'
        )

    def _on_export_finished(self, stats: ExportStats):
        self._last_export_stats = stats
        self._cleanup_worker()
        if stats.cancelled:
            self._set_busy(False, 'Export cancelled. Temporary files removed.')
            return
        size_mb = stats.output_bytes / (1024 * 1024)
        fps = stats.frames_written / max(stats.total_s, 1e-6)
        msg = (
            f'Done: {stats.frames_written} frames ({stats.final_shape[1]}×{stats.final_shape[0]})  •  '
            f'{size_mb:.2f} MB  •  {stats.total_s:.2f} s ({fps:.1f} fps)  •  {stats.encoder_used}'
        )
        self.progress_bar.setValue(self.progress_bar.maximum())
        self._set_busy(False, msg)

    def _on_export_failed(self, err: str):
        self._cleanup_worker()
        self._set_busy(False, f'Export failed: {err}')
        QMessageBox.critical(self, 'Video Export Failed', err)

    def _set_busy(self, busy: bool, status_text: str):
        self.progress_status.setText(status_text)
        self.export_btn.setEnabled(not busy)
        self.test_export_btn.setEnabled(not busy)
        self.batch_btn.setEnabled((not busy) and len(self._open_groups) >= 1)
        self.cancel_btn.setText('Cancel Export' if busy else 'Close')

    def _cleanup_worker(self):
        if self._worker_thread is not None:
            self._worker_thread.quit()
            self._worker_thread.wait(5000)
            self._worker_thread = None
        self._worker = None

    def _on_cancel_or_close(self):
        if self._worker_thread is not None and self._worker_thread.isRunning():
            self._cancel_event.set()
            self.progress_status.setText('Cancelling export…')
        else:
            self.accept()

    def closeEvent(self, event):
        if self._worker_thread is not None and self._worker_thread.isRunning():
            self._cancel_event.set()
            self._worker_thread.quit()
            self._worker_thread.wait(5000)
        super().closeEvent(event)

    # ------------------------------------------------------------------
    # Batch Export Open Files (P2)
    # ------------------------------------------------------------------

    def build_batch_snapshot_for_group(self, grp: dict) -> VideoExportSnapshot:
        """Build an isolated per-file VideoExportSnapshot without cross-file curve, Z, or channel leakage (Item 05)."""
        g_layers = list(grp['layers'])
        if not g_layers:
            raise ValueError(f'{grp.get("name", "File")} has no image layers.')
        t_ax = _axis_index(g_layers[0], ('t', 'time'))
        z_ax = _axis_index(g_layers[0], ('z', 'depth'))
        d0 = g_layers[0].data[0] if getattr(g_layers[0], 'multiscale', False) else g_layers[0].data
        n_t = int(d0.shape[t_ax]) if t_ax is not None else 1
        raw_h, raw_w = int(d0.shape[-2]), int(d0.shape[-1])
        cur_mode = str(self.layout_combo.currentData() or 'merge')

        # Strict channel matching for single-channel batch export (never clamp missing index to last channel!)
        if cur_mode.startswith('channel_id:'):
            src_layer_id = int(cur_mode.split(':', 1)[1])
            src_idx = next((i for i, l in enumerate(self.layers) if id(l) == src_layer_id), None)
            src_layer = self.layers[src_idx] if src_idx is not None else None
            src_name = channel_presentation(src_layer)[0] if src_layer is not None else ''
            matched_layer = None
            if src_name:
                by_name = [l for l in g_layers if channel_presentation(l)[0] == src_name]
                if len(by_name) == 1:
                    matched_layer = by_name[0]
            if matched_layer is None and src_idx is not None and 0 <= src_idx < len(g_layers):
                # Only allow index match if target doesn't carry a conflicting explicit channel identity
                cand = g_layers[src_idx]
                cand_name = channel_presentation(cand)[0]
                if not src_name or cand_name == src_name or cand_name.lower().startswith(('channel', 'ch')):
                    matched_layer = cand
            if matched_layer is None:
                raise ValueError(
                    f"Channel '{src_name or src_idx}' not found in '{grp.get('name', 'file')}' "
                    f"(available: {[channel_presentation(l)[0] for l in g_layers]})."
                )
            cur_mode = f'channel_id:{id(matched_layer)}'

        # Per-file Z index: use group's own saved z_index (never blindly inherit File A's Z=3!)
        grp_z = grp.get('z_index', None)
        if z_ax is None:
            grp_z = None
        elif grp_z is None:
            grp_z = 0
        else:
            z_size = int(d0.shape[z_ax])
            if int(grp_z) < 0 or int(grp_z) >= z_size:
                raise ValueError(
                    f"Requested Z={grp_z} is out of range for '{grp.get('name', 'file')}' (Z size={z_size})."
                )

        # Per-file trace snapshot: explicitly None unless THIS group carries its own curve (never leak File A's curve!)
        grp_trace = grp.get('trace_snapshot', None)
        return self.build_snapshot(
            layers=g_layers,
            rois=grp.get('rois') or [],
            trace_snapshot=grp_trace,
            z_index=grp_z,
            start_frame=0,
            end_frame=max(0, n_t - 1),
            layout_mode_override=cur_mode,
            crop_override=CropRegion('full', 0, raw_h, 0, raw_w),
        )

    def _open_batch_export(self):
        if not self._open_groups:
            return
        cont = str(self.format_combo.currentData() or 'mp4')
        dlg = BatchVideoExportDialog(
            self._open_groups, self.build_batch_snapshot_for_group,
            container=cont, is_dark=self._is_dark, parent=self,
        )
        dlg.exec()
