from __future__ import annotations

import csv
import json
from dataclasses import dataclass

import numpy as np
from qtpy.QtCore import QSignalBlocker, Qt, Signal
from qtpy.QtWidgets import (
    QAbstractItemView, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout,
    QHeaderView, QLabel, QMessageBox, QPushButton, QSpinBox, QTableWidget, QTableWidgetItem,
    QToolButton, QVBoxLayout, QWidget,
)


MEASUREMENT_NAMES = {
    'ruler': 'Length',
    'line_mean': 'Line mean',
    'profile': 'Intensity profile',
    'polyline': 'Polyline length',
    'area': 'Area',
    'area_mean': 'Area mean',
    'area_perimeter': 'Area & mean',
    'area_intden': 'Integrated density',
    'rect': 'Rectangle area',
    'square': 'Square area',
    'rect_fixed': 'Fixed rectangle',
    'ellipse': 'Ellipse area',
    'circle': 'Circle area',
    'circle_fixed': 'Fixed circle',
    'wand_intensity': 'Magic wand',
    'wand_connected': 'Magic wand (connected)',
    'angle': 'Angle',
    'count_manual': 'Counter',
    'count_category': 'Category counter',
    'text_label': 'Text note',
    'text_arrow': 'Arrow note',
    'text_number': 'Number callout',
}


def _axis_number(trace, names):
    for axis, label in enumerate(trace.frame_axes):
        if label.strip().casefold() in names:
            return axis
    return None


@dataclass(frozen=True)
class MeasurementRecord:
    key: object
    series: object
    scene: object
    file: str
    series_name: str
    trace: object
    physical_units: bool
    stale: bool

    @property
    def time_axis(self):
        return _axis_number(self.trace, {'t', 'time'})

    @property
    def z_axis(self):
        return _axis_number(self.trace, {'z', 'depth'})

    @property
    def positions(self):
        frame = self.trace.frame
        return tuple(frame[axis] if axis in self.trace.order[:-2] else ''
                     for axis in (self.time_axis, self.z_axis))

    @property
    def channels(self):
        if self.trace.profile is not None:
            return ', '.join(name for name, _, _ in self.trace.profile[1])
        return ', '.join(name for name, _, _ in self.values)

    @property
    def values(self):
        trace = self.trace
        if trace.mode in ('ruler', 'area', 'polyline', 'rect', 'square', 'rect_fixed', 'ellipse', 'circle', 'circle_fixed', 'angle'):
            value, unit = trace.size(self.physical_units)
            channel = 'All' if trace.tile_key is None else trace.source_names[0]
            return ((channel, value, unit),)
        return trace.values

    def summary(self):
        if self.trace.profile is not None:
            return f'{len(self.trace.profile[0])} samples'
        values = ', '.join(f'{value:.5g} {unit}' if value is not None else 'No valid pixels'
                           for _, value, unit in self.values)
        if self.trace.samples:
            frames = len({frame for frame, _, _ in self.trace.samples})
            values = f'{values} · {frames} T frames'
        return values


def write_results_csv(path, records):
    with open(path, 'w', newline='', encoding='utf-8-sig') as file:
        writer = csv.writer(file)
        writer.writerow(('measurement_id', 'file', 'series', 'measurement', 'channel', 'T', 'Z', 'value', 'unit',
                         'distance', 'distance_unit', 'roi_data_axes', 'roi_pixels', 'projection',
                         'projection_margins', 'axis_labels', 'slice_indices', 'source_status'))
        for number, record in enumerate(records, start=1):
            trace = record.trace
            time, depth = record.positions
            roi = json.dumps(trace.points.tolist(), separators=(',', ':'))
            axes = json.dumps(trace.axes)
            projection = ', '.join(f'{name}: {mode}' for name, (_, mode)
                                   in zip(trace.source_names, trace.sample_context[0], strict=True))
            left, right = trace.margins
            margins = json.dumps([
                {'axis': axis, 'label': trace.frame_axes[axis], 'unit': trace.frame_units[axis],
                 'left': left[axis], 'right': right[axis]}
                for axis in sorted(trace.order[:-2])
            ], ensure_ascii=False, separators=(',', ':'))
            base = (number, record.file, record.series_name)
            labels = json.dumps(trace.frame_axes, ensure_ascii=False)
            indices = {axis: int(trace.frame[axis]) for axis in sorted(trace.order[:-2])}
            status = 'source changed' if trace.stale else 'current'

            def context():
                return axes, roi, projection, margins, labels, json.dumps(indices), status

            fixed_context = context()
            if trace.profile is not None:
                distances, channels, unit = trace.profile_data(record.physical_units)
                for name, values, _ in channels:
                    for distance, value in zip(distances, values):
                        writer.writerow((*base, 'Intensity profile', name, time, depth,
                                         value if np.isfinite(value) else '', 'a.u.', distance, unit, *fixed_context))
            for name, value, unit in record.values:
                writer.writerow((*base, MEASUREMENT_NAMES.get(trace.mode, trace.mode), name, time, depth,
                                 '' if value is None else value, unit, '', '', *fixed_context))
            for frame, name, value in trace.time_series:
                indices[record.time_axis] = int(frame)
                writer.writerow((*base, 'Area mean over time', name, frame, depth,
                                 '' if value is None else value, 'a.u.', '', '', *context()))


def time_range_dialog(parent, steps):
    dialog = QDialog(parent)
    dialog.setWindowTitle('Measure T Range')
    layout = QFormLayout(dialog)
    first, last = QSpinBox(dialog), QSpinBox(dialog)
    for field in (first, last):
        field.setRange(0, steps - 1)
    last.setValue(steps - 1)
    first.valueChanged.connect(last.setMinimum)
    layout.addRow('First T frame', first)
    layout.addRow('Last T frame', last)
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    layout.addRow(buttons)
    if dialog.exec() == QDialog.DialogCode.Accepted:
        return first.value(), last.value()
    return None


class MeasurementResults(QWidget):
    jump_requested = Signal(object)
    profile_requested = Signal(object)
    time_requested = Signal(object)
    cancel_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.records = []
        self.busy = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)
        self.header = QToolButton()
        self.header.setCheckable(True)
        self.header.setArrowType(Qt.ArrowType.RightArrow)
        self.header.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        layout.addWidget(self.header)

        self.body = QWidget()
        body = QVBoxLayout(self.body)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(3)
        self.table = QTableWidget(0, 5)
        self.table.setAccessibleName('Recorded measurements')
        self.table.setHorizontalHeaderLabels(('File', 'Channel', 'T / Z', 'Type', 'Result'))
        columns = self.table.horizontalHeader()
        columns.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        columns.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.setMaximumHeight(165)
        self.table.currentCellChanged.connect(self._sync_buttons)
        self.table.cellClicked.connect(self._jump)
        self.table.cellDoubleClicked.connect(self._open_profile)
        body.addWidget(self.table)
        controls = QHBoxLayout()
        self.time_button = QPushButton('Measure T Range…')
        self.time_button.setToolTip('Measure the same area across a range of time frames')
        self.time_button.clicked.connect(self._measure_time)
        controls.addWidget(self.time_button)
        self.profile_button = QPushButton('Open Profile')
        self.profile_button.clicked.connect(self._open_current_profile)
        controls.addWidget(self.profile_button)
        self.export_button = QPushButton('Export CSV…')
        self.export_button.clicked.connect(self._export)
        controls.addWidget(self.export_button)
        self.cancel_button = QPushButton('Cancel')
        self.cancel_button.clicked.connect(self.cancel_requested.emit)
        self.cancel_button.hide()
        controls.addWidget(self.cancel_button)
        body.addLayout(controls)
        self.status = QLabel()
        self.status.hide()
        body.addWidget(self.status)
        layout.addWidget(self.body)
        self.body.hide()
        self.header.toggled.connect(self._toggle)
        self.set_records([])

    def _toggle(self, expanded):
        self.body.setVisible(expanded)
        self.header.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)

    def _current(self):
        row = self.table.currentRow()
        return self.records[row] if 0 <= row < len(self.records) else None

    def set_records(self, records):
        if records == self.records:
            self.header.setText(f'Results ({len(records)})')
            self._sync_buttons()
            return
        selected = self._current()
        self.records = records
        self.header.setText(f'Results ({len(records)})')
        with QSignalBlocker(self.table):
            self.table.setRowCount(len(records))
            selected_row = -1
            for row, record in enumerate(records):
                time, depth = record.positions
                summary = record.summary()
                if record.stale:
                    summary = f'Source changed · {summary}'
                text = (record.file.split('/')[-1].split('\\')[-1], record.channels,
                        f'{time} / {depth}', MEASUREMENT_NAMES.get(record.trace.mode, record.trace.mode), summary)
                for column, value in enumerate(text):
                    item = QTableWidgetItem(value)
                    item.setToolTip(record.file if column == 0 else value)
                    self.table.setItem(row, column, item)
                if selected is not None and (
                    selected.trace is record.trace or
                    selected.scene is record.scene and selected.trace.points is record.trace.points
                ):
                    selected_row = row
            self.table.setCurrentCell(selected_row, 0)
        self._sync_buttons()

    def _sync_buttons(self, *args):
        record = self._current()
        area = record is not None and not record.stale and record.trace.mode in (
            'area', 'area_mean', 'area_perimeter', 'area_intden',
            'rect', 'square', 'rect_fixed', 'ellipse', 'circle', 'circle_fixed',
            'wand_intensity', 'wand_connected',
        )
        profile = record is not None and record.trace.profile is not None
        self.time_button.setVisible(not self.busy and not profile)
        self.time_button.setEnabled(not self.busy and area and record.time_axis in record.trace.order[:-2])
        self.profile_button.setVisible(profile and not self.busy)
        self.profile_button.setEnabled(profile and not record.stale)
        self.export_button.setEnabled(bool(self.records))

    def _jump(self, row, _column):
        self.jump_requested.emit(self.records[row])

    def _measure_time(self):
        record = self._current()
        if record is not None:
            self.time_requested.emit(record)

    def _open_profile(self, row, _column):
        record = self.records[row]
        if record.trace.profile is not None:
            self.profile_requested.emit(record)

    def _open_current_profile(self):
        record = self._current()
        if record is not None and record.trace.profile is not None:
            self.profile_requested.emit(record)

    def set_busy(self, busy, message=''):
        self.busy = busy
        self.cancel_button.setVisible(busy)
        self.status.setText(message)
        self.status.setVisible(bool(message))
        self._sync_buttons()

    def _export(self):
        path, _ = QFileDialog.getSaveFileName(self, 'Export Measurements', 'measurements.csv', 'CSV Files (*.csv)')
        if not path:
            return
        try:
            write_results_csv(path, tuple(self.records))
        except OSError as error:
            QMessageBox.warning(self, 'Could Not Export Measurements', str(error))
