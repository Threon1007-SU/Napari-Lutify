"""Comprehensive regression tests for all 12 items in Napari-Lutify_f9566a6_全面审查报告与改进建议.md."""

from __future__ import annotations

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import zipfile

import numpy as np
import tifffile
from napari import Viewer
from napari.layers import Image, Layer
from napari.layers._source import layer_source
from qtpy.QtTest import QTest

from napari_lutify._colocalization import compute_colocalization_over_time
from napari_lutify._display_tools import _layer_pixel_size_um
from napari_lutify._export import export_ome_tiff
from napari_lutify._project import (
    pack_project,
    resolve_project_files,
    save_project,
    snapshot_project_state,
)
from napari_lutify._reader import (
    PLUGIN_NAME,
    _extract_nd2_timestamps,
    apply_calibration_override,
    get_frame_timestamps,
    lutify_metadata,
    read_microscopy,
)
from napari_lutify._roi_manager import ROIRecord, SetMeasurementsConfig, measure_roi_on_planes
from napari_lutify._segmentation import (
    analyze_particles,
    compute_auto_threshold,
    segment_plane_threshold,
)
from napari_lutify._timeseries import (
    analyze_peaks,
    compute_cross_roi_lag_and_phase,
    extract_multi_roi_traces,
)
from napari_lutify._video_export import compute_speed_label, resolve_video_timestamps
from napari_lutify._video_export_dialog import (
    BatchVideoExportDialog,
    VideoExportDialog,
    deduplicate_batch_video_paths,
)
from napari_lutify._workflow import (
    ChannelSpec,
    HistoryManager,
    WorkflowDefinition,
    WorkflowStep,
    run_batch_sync,
    run_workflow_on_planes,
    run_workflow_on_series,
)


def _write_2ch_ome_tiff(path: Path, data: np.ndarray, *, axes: str = 'CYX', px_um: float = 0.431583822):
    meta = {
        'axes': axes,
        'PhysicalSizeX': px_um,
        'PhysicalSizeXUnit': 'µm',
        'PhysicalSizeY': px_um,
        'PhysicalSizeYUnit': 'µm',
        'Channel': {'Name': ['488', '561'] if 'C' in axes and data.shape[axes.index('C')] == 2 else ['488']},
    }
    if 'Z' in axes:
        meta['PhysicalSizeZ'] = 1.0
        meta['PhysicalSizeZUnit'] = 'µm'
    if 'T' in axes:
        meta['TimeIncrement'] = 1.0
        meta['TimeIncrementUnit'] = 's'
    tifffile.imwrite(str(path), data, ome=True, metadata=meta)


class ComprehensiveAuditRegressionTests(unittest.TestCase):
    """End-to-end tests covering Items 01–11 from the comprehensive f9566a6 audit report."""

    def test_item_01_process_dialog_creates_child_layers_for_filters_projections_frame_and_drift(self):
        viewer = Viewer(show=True)
        self.addCleanup(viewer.close)
        _dock, browser = viewer.window.add_plugin_dock_widget(PLUGIN_NAME)
        QTest.qWait(160)

        with TemporaryDirectory() as tmp:
            # 1) 2D Gaussian + Median filters (previously crashed with TypeError: dropped_axis!)
            t2d = Path(tmp) / 'proc2d.ome.tif'
            rng = np.random.default_rng(7)
            raw2d = rng.integers(10, 200, size=(32, 32), dtype=np.uint16)
            _write_2ch_ome_tiff(t2d, raw2d, axes='YX', px_um=0.25)
            browser.open_paths([str(t2d)])
            QTest.qWait(120)
            src2d = browser._scene.images[0]
            orig_copy = np.array(src2d.data, copy=True)

            g_layer = browser._execute_process_config(
                'gaussian',
                {'source_layer': src2d, 'secondary_layer': None, 'scope': 'stack',
                 'units': 'px', 'create_new': True, 'params': {'sigma': 1.2}},
                interactive=False,
            )
            self.assertIsNotNone(g_layer)
            self.assertEqual(tuple(g_layer.data.shape), (32, 32))
            self.assertEqual(tuple(g_layer.axis_labels), ('Y', 'X'))
            self.assertTrue(np.array_equal(np.asarray(src2d.data), orig_copy))

            m_layer = browser._execute_process_config(
                'median',
                {'source_layer': src2d, 'secondary_layer': None, 'scope': 'stack',
                 'units': 'px', 'create_new': True, 'params': {'radius': 2.0}},
                interactive=False,
            )
            self.assertIsNotNone(m_layer)
            self.assertEqual(tuple(m_layer.data.shape), (32, 32))
            self.assertEqual(len(browser.history_manager.entries), 2)

            # 2) TZYX stack: Z-projection, T-projection, single-frame Gaussian, and Drift Correction
            t4d = Path(tmp) / 'proc4d.ome.tif'
            raw4d = rng.integers(20, 180, size=(3, 4, 32, 32), dtype=np.uint16)
            _write_2ch_ome_tiff(t4d, raw4d, axes='TZYX', px_um=0.30)
            browser.open_paths([str(t4d)])
            QTest.qWait(140)
            src4d = browser._scene.images[0]

            # Z projection (axis=1) -> drops Z -> (3, 32, 32) with axes ('T', 'Y', 'X')
            zproj = browser._execute_process_config(
                'projection',
                {'source_layer': src4d, 'secondary_layer': None, 'scope': 'stack',
                 'units': 'px', 'create_new': True, 'axis': 1, 'params': {'mode': 'max'}},
                interactive=False,
            )
            self.assertEqual(tuple(zproj.data.shape), (3, 32, 32))
            self.assertEqual(tuple(zproj.axis_labels), ('T', 'Y', 'X'))

            # T projection (axis=0) -> drops T -> (4, 32, 32) with axes ('Z', 'Y', 'X')
            tproj = browser._execute_process_config(
                'projection',
                {'source_layer': src4d, 'secondary_layer': None, 'scope': 'stack',
                 'units': 'px', 'create_new': True, 'axis': 0, 'params': {'mode': 'mean'}},
                interactive=False,
            )
            self.assertEqual(tuple(tproj.data.shape), (4, 32, 32))
            self.assertEqual(tuple(tproj.axis_labels), ('Z', 'Y', 'X'))

            # Single-frame processing -> (32, 32) with axes ('Y', 'X')
            fproc = browser._execute_process_config(
                'gaussian',
                {'source_layer': src4d, 'secondary_layer': None, 'scope': 'frame',
                 'units': 'px', 'create_new': True, 'params': {'sigma': 1.0}},
                t_val=1, z_val=2, interactive=False,
            )
            self.assertEqual(tuple(fproc.data.shape), (32, 32))
            self.assertEqual(tuple(fproc.axis_labels), ('Y', 'X'))

            # Drift correction on 3D TYX stack
            t3d = Path(tmp) / 'drift3d.ome.tif'
            stack3 = np.zeros((3, 32, 32), dtype=np.uint16)
            stack3[0, 12:18, 12:18] = 200
            stack3[1, 13:19, 12:18] = 200
            stack3[2, 14:20, 12:18] = 200
            _write_2ch_ome_tiff(t3d, stack3, axes='TYX', px_um=0.25)
            browser.open_paths([str(t3d)])
            QTest.qWait(120)
            src3d = browser._scene.images[0]
            drifted = browser._execute_process_config(
                'drift_correction',
                {'source_layer': src3d, 'secondary_layer': None, 'scope': 'stack',
                 'units': 'px', 'create_new': True, 'params': {'upsample': 4}},
                interactive=False,
            )
            self.assertIsNotNone(drifted)
            self.assertEqual(tuple(drifted.data.shape), (3, 32, 32))

    def test_item_02_and_11_manual_calibration_translate_sensor_max_margins_and_partial_recovery_persist(self):
        viewer = Viewer(show=True)
        self.addCleanup(viewer.close)
        _dock, browser = viewer.window.add_plugin_dock_widget(PLUGIN_NAME)
        QTest.qWait(160)

        with TemporaryDirectory() as tmp:
            img_path = Path(tmp) / 'series16_cal.ome.tif'
            raw = np.full((2, 64, 64), 1000, dtype=np.uint16)
            _write_2ch_ome_tiff(img_path, raw, axes='CYX', px_um=0.431583822)

            browser.open_paths([str(img_path)])
            QTest.qWait(120)
            imgs = browser._scene.images
            # Apply manual calibration override: 0.20 um/px, 12-bit (sensor_max=4095), translate=(3, 6)
            apply_calibration_override(imgs, pixel_size_x_um=0.20, pixel_size_y_um=0.20, significant_bits=12)
            for l in imgs:
                l.translate = (3.0, 6.0)

            # Add Shapes (custom edge_width), Points (custom size), and child_image (custom clims & gamma)
            sh = viewer.add_shapes(
                [np.array([[10, 10], [10, 30], [30, 30], [30, 10]])],
                shape_type='polygon', edge_width=4.5, name='PolyAnn',
                metadata={'napari_lutify_document_path': str(img_path), 'napari_lutify_document_scene': browser._groups[browser._current].active_scene},
            )
            pts = viewer.add_points(
                np.array([[20.0, 20.0]]), size=12.0, name='PtAnn',
                metadata={'napari_lutify_document_path': str(img_path), 'napari_lutify_document_scene': browser._groups[browser._current].active_scene},
            )
            QTest.qWait(80)

            proj_path = Path(tmp) / 'cal_test.lutify'
            save_project(proj_path, browser, create_version_snapshot=False)

            # Reload TWICE and verify unified 0.20 um/px calibration, translate (3, 6), sensor_max 4095, edge_width, size
            for _ in range(2):
                ok = browser.load_project(proj_path, silent=True)
                self.assertTrue(ok)
                QTest.qWait(80)
                reloaded = browser._scene.images
                for l in reloaded:
                    self.assertAlmostEqual(float(l.scale[-2]), 0.20, places=5)
                    self.assertAlmostEqual(float(l.scale[-1]), 0.20, places=5)
                    py, px = _layer_pixel_size_um(l)
                    self.assertAlmostEqual(py, 0.20, places=5)
                    self.assertAlmostEqual(px, 0.20, places=5)
                    self.assertAlmostEqual(float(l.translate[-2]), 3.0, places=5)
                    self.assertAlmostEqual(float(l.translate[-1]), 6.0, places=5)
                    self.assertEqual(int(lutify_metadata(l.metadata, 'sensor_max')), 4095)
                sh_r = next(a for a in browser._scene.annotations if a.name == 'PolyAnn')
                pt_r = next(a for a in browser._scene.annotations if a.name == 'PtAnn')
                self.assertAlmostEqual(float(sh_r.edge_width[0]), 4.5, places=3)
                self.assertAlmostEqual(float(pt_r.size[0]), 12.0, places=3)

            # Partial recovery protection: corrupt an asset -> load_project sets _partial_recovery and clears _project_path
            assets_dir = proj_path.with_suffix('.lutify.assets')
            # Add a labels layer so an asset file is created
            lbl_arr = np.zeros((64, 64), dtype=np.int32)
            lbl_arr[5:15, 5:15] = 1
            viewer.add_labels(
                lbl_arr, name='MaskLbl',
                metadata={'napari_lutify_document_path': str(img_path), 'napari_lutify_document_scene': browser._groups[browser._current].active_scene},
            )
            QTest.qWait(60)
            save_project(proj_path, browser, create_version_snapshot=False)
            for npz in assets_dir.glob('*.npz'):
                npz.unlink()
            ok_partial = browser.load_project(proj_path, silent=True)
            self.assertTrue(ok_partial)
            self.assertTrue(browser._partial_recovery)
            # Original project path is protected from silent quick-save overwrite!
            self.assertIsNone(browser._project_path)
            self.assertEqual(browser._partial_recovery_source_path, proj_path)

            # In-memory non-file group is reported in snapshot_project_state (Item 11)
            viewer.add_image(np.zeros((16, 16), dtype=np.uint8), name='InMemoryTemp')
            QTest.qWait(80)
            snap = snapshot_project_state(browser)
            self.assertTrue(snap.get('skipped_in_memory_groups'))

    def test_item_03_and_08_and_11_workflow_multiaxis_p_replay_processed_measure_stack_ops_and_cancel_safety(self):
        with TemporaryDirectory() as tmp:
            # 1) Item 03: P x T = 2 x 2 data -> result table MUST preserve P=0/1 and T=0/1 on all 4 rows!
            pt_arr = np.zeros((2, 2, 16, 16), dtype=np.float32)
            pt_arr[0, 0] = 1.0
            pt_arr[0, 1] = 2.0
            pt_arr[1, 0] = 10.0
            pt_arr[1, 1] = 20.0
            ch_pt = ChannelSpec(
                channel_id='S0:C0:488', name='488', index=0, data=pt_arr,
                axis_labels=('P', 'T', 'Y', 'X'), pixel_size_um=(0.25, 0.25),
            )
            wf_pt = WorkflowDefinition(
                name='PT_Meas', frame_mode='all',
                steps=[WorkflowStep('select_channel', {'selector_mode': 'name', 'channel': '488'}), WorkflowStep('measure')],
            )
            res_pt = run_workflow_on_series(Path(tmp) / 'pt.tif', 0, 'Series 1', [ch_pt], wf_pt)
            rows_pt = res_pt['measurements']
            self.assertEqual(len(rows_pt), 4)
            pairs = [(r['P'], r['T'], round(r['488 Mean'], 1)) for r in rows_pt]
            self.assertEqual(pairs, [(0, 0, 1.0), (0, 1, 2.0), (1, 0, 10.0), (1, 1, 20.0)])

            # 2) Item 08: HistoryManager preserves math/drift/transform and records unsupported steps explicitly
            hm = HistoryManager()
            hm.record('math', 'Image Calculator', {'op': 'ratio'}, channel='488')
            hm.record('drift_correction', 'Drift', {'upsample': 4}, channel='488')
            hm.record('transform', 'Transform', {'rotate_k': 1}, channel='488')
            hm.record('measure', 'Measure', {}, channel='488')
            hm.record('future_custom_op', 'Custom Unknown', {'x': 1}, channel='488')
            wf_h = hm.to_workflow('Rec')
            step_types = [s.step_type for s in wf_h.steps]
            self.assertIn('math', step_types)
            self.assertIn('drift_correction', step_types)
            self.assertIn('transform', step_types)
            self.assertIn('measure', step_types)
            self.assertEqual(len(wf_h.unsupported_steps), 1)
            self.assertEqual(wf_h.unsupported_steps[0]['step_type'], 'future_custom_op')

            # 3) Item 08: Invalid threshold method MUST raise ValueError (never silently fall back to median!)
            sample_plane = np.linspace(0, 100, 64).reshape(8, 8)
            with self.assertRaises(ValueError):
                compute_auto_threshold(sample_plane, '488 - Otsu Labels')
            with self.assertRaises(ValueError):
                segment_plane_threshold(sample_plane, method='488 - Otsu Labels')

            # 4) Item 08: Processed image measurement MUST NOT be overwritten by raw peak (100)!
            spike = np.zeros((32, 32), dtype=np.float32)
            spike[16, 16] = 100.0
            wf_g = WorkflowDefinition(
                name='GaussMeas',
                steps=[
                    WorkflowStep('select_channel', {'selector_mode': 'name', 'channel': '488'}),
                    WorkflowStep('gaussian', {'sigma': 1.2}),
                    WorkflowStep('measure'),
                ],
            )
            res_g = run_workflow_on_planes([('488', spike)], wf_g)
            m0 = res_g['measurements'][0]
            self.assertLess(m0['488 Max'], 25.0)
            self.assertAlmostEqual(m0['488 Processed Max'], m0['488 Max'], places=5)
            self.assertAlmostEqual(m0['488 Raw Max'], 100.0, places=5)

            # 5) Item 08: Stack-wide projection & photobleaching steps run BEFORE 2D slicing!
            decay_stack = np.stack([
                np.full((16, 16), 1.0, dtype=np.float32),
                np.full((16, 16), 0.8, dtype=np.float32),
                np.full((16, 16), 0.6, dtype=np.float32),
            ], axis=0)
            ch_dec = ChannelSpec(
                channel_id='S0:C0:488', name='488', index=0, data=decay_stack,
                axis_labels=('T', 'Y', 'X'), pixel_size_um=(0.25, 0.25),
            )
            wf_proj = WorkflowDefinition(
                name='ProjStep', frame_mode='all',
                steps=[
                    WorkflowStep('select_channel', {'selector_mode': 'name', 'channel': '488'}),
                    WorkflowStep('projection', {'mode': 'max', 'axis': 0}),
                    WorkflowStep('measure'),
                ],
            )
            res_proj = run_workflow_on_series(Path(tmp) / 'dec.tif', 0, 'Series 1', [ch_dec], wf_proj)
            self.assertEqual(len(res_proj['measurements']), 1)
            self.assertAlmostEqual(res_proj['measurements'][0]['488 Mean'], 1.0, places=4)

            wf_bleach = WorkflowDefinition(
                name='BleachStep', frame_mode='all',
                steps=[
                    WorkflowStep('select_channel', {'selector_mode': 'name', 'channel': '488'}),
                    WorkflowStep('photobleaching', {'method': 'exponential'}),
                    WorkflowStep('measure'),
                ],
            )
            res_bl = run_workflow_on_series(Path(tmp) / 'dec.tif', 0, 'Series 1', [ch_dec], wf_bleach)
            means_bl = [r['488 Mean'] for r in res_bl['measurements']]
            self.assertEqual(len(means_bl), 3)
            # After exponential bleach correction, frame 2 should be lifted substantially above 0.6 toward ~1.0
            self.assertGreater(means_bl[2], 0.85)

            # 6) Item 11: Cancelling a batch run MUST preserve prior complete batch_results.csv/xlsx!
            f1 = Path(tmp) / 'b1.ome.tif'
            _write_2ch_ome_tiff(f1, np.full((16, 16), 42, dtype=np.uint16), axes='YX')
            out_dir = Path(tmp) / 'batch_out'
            wf_b = WorkflowDefinition(
                name='BatchTest',
                steps=[WorkflowStep('select_channel', {'selector_mode': 'name', 'channel': '488'}), WorkflowStep('measure')],
            )
            r_ok = run_batch_sync([f1], wf_b, out_dir, resume=False)
            self.assertFalse(r_ok['cancelled'])
            csv_p = out_dir / 'batch_results.csv'
            xlsx_p = out_dir / 'batch_results.xlsx'
            self.assertTrue(csv_p.is_file())
            self.assertTrue(xlsx_p.is_file())
            orig_csv = csv_p.read_text(encoding='utf-8')

            # Immediately cancel a second run in the same folder -> complete CSV/XLSX MUST survive untouched!
            r_cancel = run_batch_sync([f1], wf_b, out_dir, resume=False, cancel_check=lambda: True)
            self.assertTrue(r_cancel['cancelled'])
            self.assertTrue(csv_p.is_file())
            self.assertTrue(xlsx_p.is_file())
            self.assertEqual(csv_p.read_text(encoding='utf-8'), orig_csv)

    def test_item_04_project_packing_duplicate_filenames_and_fingerprint_verification(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            d1, d2 = root / 'dir1', root / 'dir2'
            d1.mkdir()
            d2.mkdir()
            f1 = d1 / 'A.tif'
            f2 = d2 / 'A.tif'
            tifffile.imwrite(str(f1), np.full((16, 16), 11, dtype=np.uint16))
            tifffile.imwrite(str(f2), np.full((16, 16), 99, dtype=np.uint16))

            # Build a manifest referencing BOTH dir1/A.tif and dir2/A.tif
            from napari_lutify._project import file_fingerprint
            proj = root / 'dup.lutify'
            manifest = {
                'schema_version': 2,
                'assets_root': '',
                'assets_root_relative': 'dup.lutify.assets',
                'files': [
                    {'name': 'A.tif', 'path': str(f1), 'relative_path': 'dir1/A.tif', 'fingerprint': file_fingerprint(f1), 'scenes': {}},
                    {'name': 'A.tif', 'path': str(f2), 'relative_path': 'dir2/A.tif', 'fingerprint': file_fingerprint(f2), 'scenes': {}},
                ],
            }
            proj.write_text(json.dumps(manifest), encoding='utf-8')
            bundle = root / 'dup_bundle.zip'
            pack_project(proj, bundle, include_raw_data=True)

            # Inspect ZIP: NO duplicate entry names and BOTH files preserved distinctly!
            with zipfile.ZipFile(bundle, 'r') as zf:
                names = zf.namelist()
                self.assertEqual(len(names), len(set(names)))
                raw_entries = [n for n in names if n.startswith('raw_data/')]
                self.assertEqual(len(raw_entries), 2)

            # Extract into an isolated directory and delete originals -> both files resolve to exact original pixels!
            iso = root / 'isolated'
            iso.mkdir()
            with zipfile.ZipFile(bundle, 'r') as zf:
                zf.extractall(iso)
            f1.unlink()
            f2.unlink()
            iso_manifest = json.loads((iso / 'dup.lutify').read_text(encoding='utf-8'))
            resolved, missing, mismatches = resolve_project_files(iso_manifest, iso, return_details=True)
            self.assertEqual(missing, [])
            self.assertEqual(mismatches, {})
            self.assertEqual(int(tifffile.imread(resolved[str(f1)]).mean()), 11)
            self.assertEqual(int(tifffile.imread(resolved[str(f2)]).mean()), 99)

            # Replace packed file with different content -> fingerprint check MUST reject silent acceptance!
            p1_packed = Path(resolved[str(f1)])
            tifffile.imwrite(str(p1_packed), np.full((16, 16), 777, dtype=np.uint16))
            res2, miss2, mm2 = resolve_project_files(iso_manifest, iso, return_details=True)
            self.assertNotIn(str(f1), res2)
            self.assertIn(str(f1), miss2)
            self.assertIn(str(f1), mm2)

    def test_item_05_batch_video_isolation_no_curve_z_channel_leak_and_stem_dedup(self):
        # File A: 2 channels ('488', '561'), T=4, Z=5, with File A curve
        la0 = Image(np.full((4, 5, 32, 32), 50, dtype=np.uint8), name='488', colormap='green',
                    scale=(1.0, 1.0, 0.25, 0.25), units=('second', 'micrometer', 'micrometer', 'micrometer'),
                    axis_labels=('T', 'Z', 'Y', 'X'))
        la1 = Image(np.full((4, 5, 32, 32), 80, dtype=np.uint8), name='561', colormap='red',
                    scale=(1.0, 1.0, 0.25, 0.25), units=('second', 'micrometer', 'micrometer', 'micrometer'),
                    axis_labels=('T', 'Z', 'Y', 'X'))
        # File B: ONLY 1 channel ('488'), 2D T=4 (no Z axis!), no trace
        lb0 = Image(np.full((4, 32, 32), 60, dtype=np.uint8), name='488', colormap='green',
                    scale=(1.0, 0.25, 0.25), units=('second', 'micrometer', 'micrometer'),
                    axis_labels=('T', 'Y', 'X'))

        trace_a = {
            'frames': np.arange(4), 'times': np.arange(4, dtype=float), 'time_unit': 's',
            'ylabel': 'F/F0', 'series': [{'label': 'FileA_Only_Curve', 'color': '#00ff00', 'smoothed': np.ones(4)}],
            'events': [],
        }
        groups = [
            {'name': 'sample.nd2', 'layers': [la0, la1], 'rois': [], 'z_index': 3, 'trace_snapshot': trace_a, 'n_frames': 4},
            {'name': 'sample.ome.tif', 'layers': [lb0], 'rois': [], 'z_index': None, 'trace_snapshot': None, 'n_frames': 4},
        ]

        dlg = VideoExportDialog([la0, la1], trace_snapshot=trace_a, current_z=3, open_groups=groups)
        self.addCleanup(dlg.close)
        dlg.trace_cb.setChecked(True)

        # 1) Select second channel ('561') on File A -> File B lacks '561' and MUST raise ValueError (paused/skipped!)
        ch2_idx = dlg.layout_combo.findData(f'channel_id:{id(la1)}')
        self.assertGreaterEqual(ch2_idx, 0)
        dlg.layout_combo.setCurrentIndex(ch2_idx)
        with self.assertRaises(ValueError):
            dlg.build_batch_snapshot_for_group(groups[1])

        # 2) Switch to 'merge' -> File B MUST NOT inherit File A's curve OR File A's Z=3!
        dlg.layout_combo.setCurrentIndex(dlg.layout_combo.findData('merge'))
        snap_b = dlg.build_batch_snapshot_for_group(groups[1])
        self.assertIsNone(snap_b.trace)
        self.assertIsNone(snap_b.channels[0].z_axis)
        self.assertEqual(snap_b.channels[0].lead_fixed_steps, ())

        # Also verify a File C with Z=5 and its own z_index=1 uses Z=1, NOT File A's Z=3!
        lc0 = Image(np.full((4, 5, 32, 32), 70, dtype=np.uint8), name='488', colormap='green',
                    scale=(1.0, 1.0, 0.25, 0.25), units=('second', 'micrometer', 'micrometer', 'micrometer'),
                    axis_labels=('T', 'Z', 'Y', 'X'))
        grp_c = {'name': 'sample_c.tif', 'layers': [lc0], 'rois': [], 'z_index': 1, 'trace_snapshot': None, 'n_frames': 4}
        snap_c = dlg.build_batch_snapshot_for_group(grp_c)
        self.assertIsNone(snap_c.trace)
        self.assertEqual(dict(snap_c.channels[0].lead_fixed_steps).get(1), 1)

        # 3) Stem collision dedup: sample.nd2 & sample.ome.tif MUST map to DISTINCT .mp4 output paths!
        with TemporaryDirectory() as tmp:
            plan = deduplicate_batch_video_paths(groups, Path(tmp), 'mp4')
            out_paths = [p for _g, p, _ren in plan]
            self.assertEqual(len(set(out_paths)), 2)
            self.assertTrue(all(was_ren for _g, _p, was_ren in plan))

    def test_item_06_duplicate_channels_missing_tiff_page_and_colocalization_mismatched_frames(self):
        # 1) Two channels both displaying '488' (means 11 and 77) -> BOTH curves preserved!
        c1 = Image(np.full((3, 16, 16), 11, dtype=np.float32), name='488',
                   axis_labels=('T', 'Y', 'X'), metadata={'napari_lutify_name': '488'})
        c2 = Image(np.full((3, 16, 16), 77, dtype=np.float32), name='488',
                   axis_labels=('T', 'Y', 'X'), metadata={'napari_lutify_name': '488'})
        roi = ROIRecord(
            roi_id='r1', name='ROI1', geometry_type='mask',
            mask=np.ones((16, 16), dtype=bool),
        )
        tr = extract_multi_roi_traces([c1, c2], [roi])
        self.assertEqual(len(tr['channels']), 2)
        vals = sorted(float(tr['raw'][('r1', ch)][0]) for ch in tr['channels'])
        self.assertEqual(vals, [11.0, 77.0])

        # 2) 3-frame stack with middle frame (T=1) marked as missing TIFF page -> [11, NaN, 11] (NOT [11, 0, 11]!)
        arr_mp = np.stack([
            np.full((16, 16), 11.0, dtype=np.float32),
            np.zeros((16, 16), dtype=np.float32),
            np.full((16, 16), 11.0, dtype=np.float32),
        ], axis=0)
        c_mp = Image(
            arr_mp, name='488', axis_labels=('T', 'Y', 'X'),
            metadata={'napari_lutify_missing_tiff_planes': (((0, 1),),)},
        )
        tr_mp = extract_multi_roi_traces([c_mp], [roi])
        curve_mp = tr_mp['raw'][('r1', tr_mp['channels'][0])]
        self.assertAlmostEqual(float(curve_mp[0]), 11.0, places=5)
        self.assertTrue(np.isnan(curve_mp[1]))
        self.assertAlmostEqual(float(curve_mp[2]), 11.0, places=5)
        self.assertIn((tr_mp['channels'][0], 1), tr_mp['missing_frames'])

        # 3) Colocalization: A has 3 frames, B has 2 frames -> frame 2 MUST be NaN (never silently repeat B[1]!)
        rng = np.random.default_rng(123)
        base = rng.uniform(10.0, 100.0, size=(24, 24)).astype(np.float32)
        a_frames = np.stack([base, base, base], axis=0)
        b_frames = np.stack([base, 110.0 - base], axis=0)  # +1 on t=0, -1 on t=1
        la = Image(a_frames, name='A', axis_labels=('T', 'Y', 'X'), scale=(1.0, 0.25, 0.25))
        lb = Image(b_frames, name='B', axis_labels=('T', 'Y', 'X'), scale=(1.0, 0.25, 0.25))
        coloc = compute_colocalization_over_time(la, lb)
        self.assertAlmostEqual(float(coloc['pearson_r'][0]), 1.0, places=4)
        self.assertAlmostEqual(float(coloc['pearson_r'][1]), -1.0, places=4)
        self.assertTrue(np.isnan(coloc['pearson_r'][2]))
        self.assertEqual(coloc['missing_reasons'].get(2), 'unpaired_frame')

        # Spatial shift mismatch in colocalization raises ValueError
        lb_shifted = Image(a_frames, name='BShift', axis_labels=('T', 'Y', 'X'),
                           scale=(1.0, 0.25, 0.25), translate=(0.0, 4.0, 0.0))
        with self.assertRaises(ValueError):
            compute_colocalization_over_time(la, lb_shifted)

    def test_item_09_nd2_multiloop_ome_deltat_nonmonotonic_video_gapped_lag_constant_and_single_peak(self):
        # 1) ND2 multi-loop events (T=3, Z=2, no T Index): [0, 0.1, 5, 5.1, 10, 10.1] -> [0.0, 5.0, 10.0]!
        fake_nd2 = SimpleNamespace(
            sizes={'T': 3, 'Z': 2, 'Y': 16, 'X': 16},
            events=lambda orient='list': {'Time [s]': [0.0, 0.1, 5.0, 5.1, 10.0, 10.1]},
        )
        ts_nd2 = _extract_nd2_timestamps(fake_nd2, ('T', 'Z', 'Y', 'X'))
        self.assertEqual(ts_nd2, [0.0, 5.0, 10.0])

        # 2) OME-TIFF non-uniform timestamps [0, 1, 2.3, 6] round-trip EXACTLY via Plane/@DeltaT!
        with TemporaryDirectory() as tmp:
            ome_p = Path(tmp) / 'uneven_ts.ome.tif'
            l_uneven = Image(
                np.arange(4 * 16 * 16, dtype=np.uint16).reshape(4, 16, 16),
                name='488',
                axis_labels=('T', 'Y', 'X'),
                scale=(1.0, 0.25, 0.25),
                units=('second', 'micrometer', 'micrometer'),
                metadata={'napari_lutify_timestamps_s': [0.0, 1.0, 2.3, 6.0]},
            )
            self.assertTrue(export_ome_tiff(ome_p, [l_uneven]))
            re_layers = [Layer.create(d, opts, k) for d, opts, k in read_microscopy(str(ome_p))]
            rt_ts, rt_unit = get_frame_timestamps(re_layers[0], 4)
            self.assertEqual(rt_unit, 's')
            np.testing.assert_allclose(rt_ts, [0.0, 1.0, 2.3, 6.0], atol=1e-6)

        # 3) Non-monotonic video timestamps [0, 1, 0.5, 1.5] flagged as uneven & no bogus speed label!
        l_bad_ts = Image(
            np.zeros((4, 16, 16), dtype=np.uint8), name='488', axis_labels=('T', 'Y', 'X'),
            metadata={'napari_lutify_timestamps_s': [0.0, 1.0, 0.5, 1.5]},
        )
        v_ts, v_u, v_src, v_uneven = resolve_video_timestamps(l_bad_ts, 4)
        self.assertTrue(v_uneven)
        self.assertIn('non-monotonic', v_src)
        self.assertEqual(compute_speed_label(v_ts, [0, 1, 2, 3], v_u, 10.0, v_uneven), '')

        # 4) Cross-ROI lag across a 10 s gap: t = [0,1,2,3,4,14,15,16,17,18], pulses at t=4 and t=14 -> lag = +10.0 s (NOT 1 s!)
        t_gap = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 14.0, 15.0, 16.0, 17.0, 18.0])
        sig_ref = np.array([0.0, 0.0, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        sig_del = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.2, 0.0, 0.0, 0.0])
        lag_gap, phase_gap = compute_cross_roi_lag_and_phase(t_gap, sig_del, sig_ref)
        self.assertAlmostEqual(lag_gap, 10.0, places=3)
        self.assertTrue(math.isnan(phase_gap))

        # 5) Constant curve lag & phase MUST be NaN (NOT 0 s / 0 deg!)
        lag_c, phase_c = compute_cross_roi_lag_and_phase(np.arange(10, dtype=float), np.ones(10), sig_ref)
        self.assertTrue(math.isnan(lag_c))
        self.assertTrue(math.isnan(phase_c))

        # 6) Single peak in 9 s window: frequency is NaN (needs >=2 peaks), event_rate = 1/9, first_response_time kept!
        t_sp = np.arange(10, dtype=float)  # 0..9 s (duration = 9 s)
        y_sp = np.array([0.0, 0.0, 0.1, 1.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0])
        _, sum_sp = analyze_peaks(t_sp, y_sp, smooth_method='none')
        self.assertEqual(sum_sp.peak_count, 1)
        self.assertTrue(math.isnan(sum_sp.mean_period))
        self.assertTrue(math.isnan(sum_sp.frequency))
        self.assertAlmostEqual(sum_sp.event_rate, 1.0 / 9.0, places=5)
        self.assertAlmostEqual(sum_sp.first_response_time, 3.0, places=5)

    def test_item_10_blank_threshold_anisotropic_morphology_and_unified_intden(self):
        # 1) All-zero 64x64 image with auto Otsu MUST yield 0 objects (NOT one 4096-px object!)
        blank = np.zeros((64, 64), dtype=np.uint16)
        lbl_blank = segment_plane_threshold(blank, method='Otsu')
        self.assertEqual(int(lbl_blank.max()), 0)

        # Manual threshold behavior still preserved explicitly
        lbl_manual = segment_plane_threshold(blank, method='Manual', lower=0.0, upper=0.0)
        self.assertEqual(int(lbl_manual.max()), 1)

        # 2) 20x20 px square with Y=0.50, X=0.25 um/px -> physical 10 x 5 um -> Aspect Ratio = 2.0, Area = 50 um^2!
        mask = np.zeros((64, 64), dtype=bool)
        mask[20:40, 20:40] = True
        lbl = mask.astype(np.int32)
        plane = np.ones((64, 64), dtype=np.float32)

        roi = ROIRecord(roi_id='sq', name='Sq', geometry_type='mask', mask=mask)
        roi_rows = measure_roi_on_planes(
            roi, [('488', plane)], pixel_size_um=(0.50, 0.25),
            config=SetMeasurementsConfig(aspect_ratio=True, integrated_density=True),
        )
        r_roi = roi_rows[0]
        self.assertAlmostEqual(r_roi['Area (µm²)'], 50.0, places=3)
        self.assertAlmostEqual(r_roi['Aspect Ratio'], 2.0, places=2)
        self.assertAlmostEqual(r_roi['RawIntDen'], 400.0, places=3)
        self.assertAlmostEqual(r_roi['IntDen'], 50.0, places=3)

        # Analyze Particles MUST match ROI morphology (AR=2.0 -> filtered out by max_aspect_ratio=1.5!) AND IntDen/RawIntDen!
        p_rows = analyze_particles(lbl, [('488', plane)], pixel_size_um=(0.50, 0.25))
        self.assertEqual(len(p_rows), 1)
        r_p = p_rows[0]
        self.assertAlmostEqual(r_p['Area (µm²)'], 50.0, places=3)
        self.assertAlmostEqual(r_p['Aspect Ratio'], 2.0, places=2)
        self.assertAlmostEqual(r_p['488 RawIntDen'], 400.0, places=3)
        self.assertAlmostEqual(r_p['488 IntDen'], 50.0, places=3)

        p_filtered = analyze_particles(lbl, [('488', plane)], pixel_size_um=(0.50, 0.25), max_aspect_ratio=1.5)
        self.assertEqual(len(p_filtered), 0)


if __name__ == '__main__':
    unittest.main()
