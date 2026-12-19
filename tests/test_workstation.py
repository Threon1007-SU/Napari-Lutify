"""Comprehensive test suite for napari-lutify 0.3.0 workstation features (Sections I–XI)."""

from __future__ import annotations

import json
import math
import os
os.environ['NAPARI_CONFIG'] = ''

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import zipfile

import numpy as np
import tifffile
from napari import Viewer
from napari.layers._source import layer_source
from qtpy.QtCore import Qt
from qtpy.QtTest import QTest

from napari_lutify._colocalization import (
    compute_colocalization, compute_colocalization_over_time, compute_costes_threshold,
)
from napari_lutify._display_tools import (
    ImagePropertiesDialog, LinkViewsDialog, MagnifierDialog, PinnedInset, render_channels_rgb,
)
from napari_lutify._export import (
    compose_publication_figure, export_ome_tiff, export_video_file, save_publication_figure,
)
from napari_lutify._lut_controls import compute_saturation_stats, sample_layer_pixels
from napari_lutify._measurements import magic_wand_segment
from napari_lutify._processing import (
    drift_correction_op, execute_process_operation, multichannel_registration_op,
    photobleaching_correction_op,
)
from napari_lutify._project import pack_project, save_project
from napari_lutify._reader import (
    PLUGIN_NAME, apply_calibration_override, apply_channel_override,
    extract_image_properties, get_frame_timestamps, read_microscopy,
)
from napari_lutify._roi_manager import (
    ROIManagerModel, SetMeasurementsConfig, export_measurement_rows,
    labels_array_to_rois, measure_roi_on_planes, rois_to_labels_array,
)
from napari_lutify._segmentation import (
    SEGMENTATION_REGISTRY, SegmentationBackend, analyze_particles,
    register_segmentation_backend, segment_plane_threshold,
)
from napari_lutify._timeseries import (
    ExperimentalEvent, analyze_peaks, compute_kymograph, export_timeseries_workbook,
    extract_multi_roi_traces, normalize_trace,
)
from napari_lutify._workflow import (
    HistoryManager, WorkflowDefinition, WorkflowStep,
    run_workflow_on_file, run_workflow_on_planes,
)


class WorkstationCoreTests(unittest.TestCase):
    """Fast pure-engine unit tests covering mathematical & algorithmic accuracy."""

    def test_saturation_stats_distinguishes_display_clipping_and_sensor_saturation(self):
        # 12-bit camera stored in uint16 (sensor_max = 4095)
        values = np.array([10, 50, 200, 1200, 2000, 4095], dtype=np.float64)
        stats = compute_saturation_stats(values, black=50.0, white=1500.0, sensor_max=4095.0)
        self.assertAlmostEqual(stats['below_black_pct'], 2 / 6 * 100.0, places=3)
        self.assertAlmostEqual(stats['display_clipped_pct'], 2 / 6 * 100.0, places=3)
        self.assertAlmostEqual(stats['sensor_saturated_pct'], 1 / 6 * 100.0, places=3)

    def test_magic_wand_segments_bright_structure_and_contour(self):
        img = np.full((64, 64), 100, dtype=np.uint16)
        yy, xx = np.ogrid[:64, :64]
        circle = (yy - 32) ** 2 + (xx - 32) ** 2 <= 10 ** 2
        img[circle] = 850
        mask, contour = magic_wand_segment(img, (32, 32), tolerance=80.0, mode='intensity')
        self.assertIsNotNone(contour)
        self.assertGreater(len(contour), 4)
        np.testing.assert_array_equal(mask, circle)

    def test_roi_boolean_ops_and_reactive_auto_update(self):
        model = ROIManagerModel()
        shape = (100, 100)
        cell_pts = np.array([[10, 10], [10, 80], [80, 80], [80, 10]], dtype=float)
        crys_pts = np.array([[30, 30], [30, 50], [50, 50], [50, 30]], dtype=float)
        cell = model.add_roi(name='Cell 1', group='Whole Cell', points=cell_pts, image_shape=shape)
        crys = model.add_roi(name='Crystal 1', group='Crystal', points=crys_pts, image_shape=shape)

        non_crys = model.create_derived_roi('subtract', [cell.roi_id, crys.roi_id], shape, name='NonCrystal')
        ring = model.create_derived_roi('ring', [crys.roi_id], shape, name='Ring 1um',
                                        distance=1.0, unit='um', pixel_size_um=(0.2, 0.2))
        union = model.create_derived_roi('union', [cell.roi_id, crys.roi_id], shape)
        inter = model.create_derived_roi('intersection', [cell.roi_id, crys.roi_id], shape)
        xor_r = model.create_derived_roi('xor', [cell.roi_id, crys.roi_id], shape)
        exp_r = model.create_derived_roi('expand', [crys.roi_id], shape, distance=3.0, unit='px')
        shr_r = model.create_derived_roi('shrink', [crys.roi_id], shape, distance=3.0, unit='px')
        inv_r = model.create_derived_roi('invert', [cell.roi_id], shape)

        c_area = int(cell.to_mask(shape).sum())
        k_area = int(crys.to_mask(shape).sum())
        self.assertEqual(int(non_crys.mask.sum()), c_area - k_area)
        self.assertEqual(int(union.mask.sum()), c_area)
        self.assertEqual(int(inter.mask.sum()), k_area)
        self.assertEqual(int(xor_r.mask.sum()), c_area - k_area)
        self.assertGreater(int(ring.mask.sum()), 0)
        self.assertFalse(np.any(ring.mask & crys.to_mask(shape)))
        self.assertGreater(int(exp_r.mask.sum()), k_area)
        self.assertLess(int(shr_r.mask.sum()), k_area)
        self.assertEqual(int(inv_r.mask.sum()), 100 * 100 - c_area)

        # Reactive update: shrink crystal -> NonCrystal must grow automatically!
        old_nc_area = int(non_crys.mask.sum())
        smaller_crys = np.array([[35, 35], [35, 45], [45, 45], [45, 35]], dtype=float)
        updated = model.update_roi_geometry(crys.roi_id, points=smaller_crys, pixel_size_um=(0.2, 0.2))
        self.assertIn(non_crys.roi_id, updated)
        self.assertIn(ring.roi_id, updated)
        self.assertGreater(int(non_crys.mask.sum()), old_nc_area)

        # Save/load JSON round-trip & labels round-trip
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / 'rois.json'
            model.save_json(p)
            m2 = ROIManagerModel()
            loaded = m2.load_json(p)
            self.assertEqual(len(loaded), len(model.rois))
        lbl = rois_to_labels_array([crys, non_crys], shape)
        self.assertEqual(set(np.unique(lbl)), {0, 1, 2})
        m3 = ROIManagerModel()
        imp = labels_array_to_rois(lbl, m3)
        self.assertEqual(len(imp), 2)

    def test_set_measurements_full_metrics_and_xlsx_export(self):
        model = ROIManagerModel()
        shape = (64, 64)
        yy, xx = np.ogrid[:64, :64]
        mask = (yy - 32) ** 2 + (xx - 32) ** 2 <= 12 ** 2
        roi = model.add_roi(name='Cell', geometry_type='mask', mask=mask, image_shape=shape)
        ch1 = (100 + 2 * yy + 3 * xx).astype(np.float64)
        ch2 = (50 + 4 * yy + 6 * xx).astype(np.float64)
        cfg = SetMeasurementsConfig(**{k: True for k in SetMeasurementsConfig.__dataclass_fields__})
        rows = measure_roi_on_planes(roi, [('488', ch1), ('561', ch2)], pixel_size_um=(0.25, 0.25), config=cfg)
        self.assertEqual(len(rows), 2)
        r0 = rows[0]
        for key in ('Area (µm²)', 'Perimeter (µm)', 'Mean', 'Min', 'Max', 'Median', 'SD',
                    'Variance', 'CV', 'RawIntDen', 'IntDen', 'Circularity', 'Solidity',
                    'Aspect Ratio', 'Feret (µm)', 'Major Axis (µm)', 'Minor Axis (µm)',
                    'Centroid X (µm)', 'Centroid Y (µm)', 'XM (µm)', 'YM (µm)',
                    'Ratio (488/561)', 'Pearson (488,561)'):
            self.assertIn(key, r0)
            self.assertTrue(math.isfinite(r0[key]), key)
        self.assertAlmostEqual(r0['Pearson (488,561)'], 1.0, places=5)
        with TemporaryDirectory() as tmp:
            xp = Path(tmp) / 'm.xlsx'
            cp = Path(tmp) / 'm.csv'
            export_measurement_rows(xp, rows)
            export_measurement_rows(cp, rows)
            self.assertTrue(xp.is_file() and xp.stat().st_size > 100)
            self.assertTrue(cp.is_file() and cp.stat().st_size > 50)

    def test_timeseries_normalization_peaks_phase_lag_and_workbook(self):
        t = np.linspace(0, 60.0, 301)  # dt = 0.2 s
        bg = np.full_like(t, 100.0)
        # 5 clear Gaussian calcium oscillations spaced by 10 s (period=10s, freq=0.1Hz)
        sig1 = np.full_like(t, 200.0)
        sig2 = np.full_like(t, 200.0)
        for center in (10.0, 20.0, 30.0, 40.0, 50.0):
            sig1 += 300.0 * np.exp(-0.5 * ((t - center) / 1.0) ** 2)
            sig2 += 300.0 * np.exp(-0.5 * ((t - (center + 1.0)) / 1.0) ** 2)  # lags by +1.0 s!

        for mode in ('Raw', 'Background Corrected', 'F/F0', 'ΔF/F0', 'ΔF', 'Z-score', 'Channel Ratio'):
            out = normalize_trace(sig1, mode=mode, background=bg, baseline_slice=(0, 20),
                                  ratio_denominator=sig2 - bg)
            self.assertEqual(len(out), len(t))
            self.assertTrue(np.all(np.isfinite(out)))

        ff0_1 = normalize_trace(sig1, mode='F/F0', background=bg, baseline_slice=(0, 20))
        ff0_2 = normalize_trace(sig2, mode='F/F0', background=bg, baseline_slice=(0, 20))
        self.assertAlmostEqual(float(ff0_1[0]), 1.0, places=2)

        sm1, sum1 = analyze_peaks(t, ff0_1, roi_id='r1', roi_name='Crystal', channel='488', smooth_window=5)
        sm2, sum2 = analyze_peaks(t, ff0_2, roi_id='r2', roi_name='Cytoplasm', channel='488',
                                  smooth_window=5, reference_values=sm1)
        self.assertEqual(sum1.peak_count, 5)
        self.assertAlmostEqual(sum1.mean_period, 10.0, delta=0.3)
        self.assertAlmostEqual(sum1.frequency, 0.1, delta=0.01)
        self.assertGreater(sum1.mean_amplitude, 2.0)
        self.assertGreater(sum1.mean_fwhm, 1.5)
        self.assertGreater(sum1.mean_rise_time, 0.3)
        self.assertGreater(sum1.mean_decay_time, 0.3)
        self.assertAlmostEqual(sum2.time_lag, 1.0, delta=0.3)

        ev = ExperimentalEvent('ev_1', 'Buffer Exchange', 15.0, 25.0, '#f59e0b', 'Switch to ATP')
        with TemporaryDirectory() as tmp:
            wb_path = Path(tmp) / 'traces.xlsx'
            export_timeseries_workbook(
                wb_path,
                frames=np.arange(len(t)), times=t, time_unit='s',
                traces_raw={('r1', '488'): sig1}, traces_norm={('r1', '488'): ff0_1},
                roi_names={'r1': 'Crystal'}, summaries=[sum1], events=[ev], mode='F/F0',
            )
            self.assertTrue(wb_path.is_file() and wb_path.stat().st_size > 1000)

    def test_processing_algorithms_accuracy(self):
        rng = np.random.default_rng(7)
        yy, xx = np.mgrid[:64, :64]
        blob = (800 * np.exp(-((yy - 32) ** 2 + (xx - 32) ** 2) / 30.0)).astype(np.float64)
        bg_ramp = 100.0 + 1.5 * xx
        plane = np.clip(blob + bg_ramp, 0, 65535).astype(np.uint16)

        # Test all core ops execute cleanly
        for op_key, params in (
            ('rolling_ball', {'radius': 15.0}),
            ('gaussian', {'sigma': 1.2}),
            ('median', {'radius': 1.0}),
            ('unsharp', {'radius': 1.5, 'amount': 1.0}),
            ('hot_pixel', {'threshold_sigma': 4.0, 'size': 3}),
            ('clahe', {'clip_limit': 0.02}),
            ('transform', {'mode': 'flip_h'}),
            ('transform', {'mode': 'rotate', 'angle_deg': 90.0}),
            ('flatfield', {'dark_offset': 0.0, 'smooth_sigma': 20.0}),
            ('deconvolution', {'psf_sigma': 1.2, 'iterations': 5}),
        ):
            res, _ = execute_process_operation(op_key, plane, params)
            self.assertEqual(res.shape, plane.shape, op_key)

        # ROI background subtraction
        roi_mask = np.zeros((64, 64), dtype=bool)
        roi_mask[:10, :10] = True
        sub_roi, _ = execute_process_operation('roi_background', plane, {'stat': 'mean'}, roi_mask=roi_mask)
        self.assertLess(float(sub_roi[:10, :10].mean()), 15.0)

        # Math ratio
        ratio, _ = execute_process_operation('math', plane, {'op': 'ratio'}, secondary_data=np.full_like(plane, 2))
        self.assertAlmostEqual(float(ratio[32, 32]), float(plane[32, 32]) / 2.0, places=2)

        # Drift correction recovers known subpixel translation
        from scipy.ndimage import shift as nd_shift
        stack = np.stack([
            blob,
            nd_shift(blob, (2.5, -3.0), order=1),
            nd_shift(blob, (-1.5, 4.0), order=1),
        ]).astype(np.float32)
        corr_stack, shifts = drift_correction_op(stack, ref_frame=0, upsample_factor=10)
        np.testing.assert_allclose(shifts[1], (-2.5, 3.0), atol=0.25)
        np.testing.assert_allclose(shifts[2], (1.5, -4.0), atol=0.25)
        self.assertGreater(np.corrcoef(corr_stack[0].ravel(), corr_stack[1].ravel())[0, 1], 0.99)

        # Multi-channel registration
        shifted_ch = nd_shift(blob, (3.0, -2.0), order=1).astype(np.float32)
        reg_ch, reg_shift = multichannel_registration_op(shifted_ch, blob.astype(np.float32))
        np.testing.assert_allclose(reg_shift, (-3.0, 2.0), atol=0.25)

        # Photobleaching correction restores decaying mean intensity
        bleach = np.stack([blob * math.exp(-0.15 * t) + 50.0 for t in range(10)]).astype(np.float32)
        unbleached = photobleaching_correction_op(bleach, method='exponential')
        self.assertAlmostEqual(float(unbleached[-1].mean()), float(unbleached[0].mean()), delta=2.0)

    def test_segmentation_watershed_particles_and_custom_backend(self):
        yy, xx = np.mgrid[:80, :100]
        # Two touching bright circles
        d1 = (yy - 40) ** 2 + (xx - 34) ** 2 <= 12 ** 2
        d2 = (yy - 40) ** 2 + (xx - 54) ** 2 <= 12 ** 2
        img = np.full((80, 100), 20, dtype=np.uint16)
        img[d1 | d2] = 900

        lbl_merged = segment_plane_threshold(img, method='Otsu', separate_touching=False)
        lbl_split = segment_plane_threshold(img, method='Otsu', separate_touching=True, min_peak_dist=8)
        self.assertEqual(int(lbl_merged.max()), 1)
        self.assertEqual(int(lbl_split.max()), 2)

        rows = analyze_particles(lbl_split, [('488', img)], pixel_size_um=(0.5, 0.5))
        self.assertEqual(len(rows), 2)
        self.assertGreater(rows[0]['488 Mean'], 800)

        # Test extensible model backend registration
        class DummyBackend(SegmentationBackend):
            name = 'TestCustomModel'
            def is_available(self):
                return True
            def run(self, image_2d, params):
                return (image_2d > 500).astype(np.int32)

        register_segmentation_backend(DummyBackend())
        b = SEGMENTATION_REGISTRY.get('TestCustomModel')
        self.assertIsNotNone(b)
        self.assertTrue(b.is_available())
        self.assertEqual(int(b.run(img, {}).max()), 1)

    def test_colocalization_pearson_manders_costes(self):
        rng = np.random.default_rng(42)
        a = rng.uniform(0, 100, (64, 64))
        b = rng.uniform(0, 100, (64, 64))
        # Strong colocalized signal in center quadrant
        a[16:48, 16:48] += 600 + rng.normal(0, 15, (32, 32))
        b[16:48, 16:48] += 550 + rng.normal(0, 15, (32, 32))
        res = compute_colocalization(a, b, use_costes=True)
        self.assertGreater(res['pearson_r'], 0.92)
        self.assertGreater(res['spearman_r'], 0.45)
        self.assertGreater(res['manders_m1'], 0.7)
        self.assertGreater(res['manders_m2'], 0.7)
        self.assertGreater(res['costes_ta'], 50)
        self.assertGreater(res['overlap_pct'], 20.0)
        # ROI-restricted colocalization inside the signal quadrant has high Spearman too
        roi_mask = np.zeros((64, 64), dtype=bool)
        roi_mask[16:48, 16:48] = True
        a[16:48, 16:48] = np.linspace(100, 1000, 32 * 32).reshape(32, 32)
        b[16:48, 16:48] = a[16:48, 16:48] * 0.8 + 50
        res_roi = compute_colocalization(a, b, mask=roi_mask, use_costes=True)
        self.assertGreater(res_roi['spearman_r'], 0.95)

    def test_workflow_history_and_batch_pipeline(self):
        hm = HistoryManager()
        hm.record('rolling_ball', 'Rolling Ball', {'radius': 15.0}, channel='488')
        hm.record('gaussian', 'Gaussian Blur', {'sigma': 1.0}, channel='488')
        hm.record('threshold', 'Otsu Threshold', {'method': 'Otsu'}, channel='488')
        hm.record('measure', 'Measure Objects', {}, channel='488')
        wf = hm.to_workflow('Crystal Analysis')
        self.assertGreaterEqual(len(wf.steps), 4)

        yy, xx = np.mgrid[:64, :64]
        ch488 = (50 + 900 * np.exp(-((yy - 32) ** 2 + (xx - 32) ** 2) / 40.0)).astype(np.uint16)
        ch561 = (30 + 500 * np.exp(-((yy - 32) ** 2 + (xx - 32) ** 2) / 40.0)).astype(np.uint16)
        with TemporaryDirectory() as tmp:
            wf_path = Path(tmp) / 'crystal.json'
            wf.save(wf_path)
            loaded = WorkflowDefinition.load(wf_path)
            self.assertEqual(len(loaded.steps), len(wf.steps))

            img_path = Path(tmp) / 'sample.ome.tif'
            tifffile.imwrite(img_path, np.stack([ch488, ch561]), ome=True, photometric='minisblack',
                             metadata={'axes': 'CYX', 'PhysicalSizeX': 0.2, 'PhysicalSizeY': 0.2,
                                       'Channel': {'Name': ['488', '561']}})
            res = run_workflow_on_file(img_path, loaded)
            self.assertIsNotNone(res['labels'])
            self.assertGreaterEqual(int(res['labels'].max()), 1)
            self.assertTrue(len(res['measurements']) >= 1)


class WorkstationIntegrationTests(unittest.TestCase):
    """GUI integration tests exercising napari + PySide6 workstation dialogs, exports, and projects."""

    def setUp(self):
        self._temp = TemporaryDirectory()
        self.tmp_dir = Path(self._temp.name)
        self.viewer = Viewer(show_welcome_screen=False)
        self.viewer.window._qt_window.resize(1220, 840)
        self.dock, self.browser = self.viewer.window.add_plugin_dock_widget(PLUGIN_NAME)
        QTest.qWait(160)
        self.assertTrue(self.browser._running)

    def tearDown(self):
        self.viewer.close()
        QTest.qWait(80)
        self._temp.cleanup()

    def _write_tc_tiff(self, path: Path, *, px_um: float = 0.2, n_t: int = 8):
        yy, xx = np.mgrid[:48, :64]
        stack = np.zeros((n_t, 2, 48, 64), dtype=np.uint16)
        for t in range(n_t):
            pulse = 1.0 + 0.8 * math.sin(2 * math.pi * t / max(1, n_t - 1))
            stack[t, 0] = (100 + 600 * pulse * np.exp(-((yy - 24) ** 2 + (xx - (20 + t * 2)) ** 2) / 36.0)).astype(np.uint16)
            stack[t, 1] = (80 + 450 * np.exp(-((yy - 24) ** 2 + (xx - 32) ** 2) / 50.0)).astype(np.uint16)
        tifffile.imwrite(
            path, stack, ome=True, photometric='minisblack',
            metadata={
                'axes': 'TCYX', 'PhysicalSizeX': px_um, 'PhysicalSizeY': px_um,
                'TimeIncrement': 0.5, 'TimeIncrementUnit': 's',
                'Channel': {'Name': ['405', '561'], 'ExcitationWavelength': [405, 561]},
            },
        )
        return stack

    def test_menus_status_bar_histogram_properties_and_channel_correction(self):
        b = self.browser
        menu_titles = [m.title() for m in b._custom_menus]
        self.assertEqual(menu_titles, ['Project', 'Process', 'Analyze', 'Export'])
        self.assertIsNotNone(b._status_readout)

        path = self.tmp_dir / 'exp.ome.tif'
        self._write_tc_tiff(path, px_um=0.2, n_t=6)
        b.open_paths([str(path)])
        QTest.qWait(150)
        ch0, ch1 = b._scene.images

        # Histogram controls: Log, Stack scope, Percentile, Saturation Warning, Invert, Reset
        card = b.channel_controls.cards[ch0]
        card.log_button.setChecked(True)
        self.assertTrue(card.plot.log_scale)
        card.scope_combo.setCurrentIndex(1)  # Stack
        self.assertEqual(card.plot.scope, 'stack')
        card.apply_percentile(1.0, 99.0)
        self.assertLess(ch0.contrast_limits[0], ch0.contrast_limits[1])
        card.sat_button.setChecked(True)
        QTest.qWait(60)
        self.assertTrue(card.sat_label.isVisible())
        card.invert_button.setChecked(True)
        self.assertIn('_inv', ch0.colormap.name)
        card.reset_display()
        self.assertFalse(card.sat_button.isChecked())
        self.assertFalse(card.invert_button.isChecked())

        # Image Properties & manual channel correction (fix 405 -> 488!)
        props = extract_image_properties(b._scene.images)
        self.assertAlmostEqual(props['pixel_size_x_um']['value'], 0.2, places=4)
        apply_calibration_override(b._scene.images, pixel_size_x_um=0.109, pixel_size_y_um=0.109,
                                   extra_properties={'objective': '60× Oil'})
        updated_props = extract_image_properties(b._scene.images)
        self.assertAlmostEqual(updated_props['pixel_size_x_um']['value'], 0.109, places=5)
        self.assertEqual(updated_props['pixel_size_x_um']['source'], 'Manual')
        self.assertEqual(updated_props['objective']['value'], '60× Oil')

        apply_channel_override(ch0, wavelength='488')
        self.assertEqual(ch0.name, '488')
        self.assertEqual(ch0.colormap.name, 'green')

        # Clean teardown removes custom menus & status bar
        b._close_browser()
        QTest.qWait(80)
        self.assertEqual(b._custom_menus, [])
        self.assertIsNone(b._status_readout)

    def test_link_views_magnifier_kymograph_and_time_trace_panel(self):
        b = self.browser
        p1 = self.tmp_dir / 'ctrl.ome.tif'
        p2 = self.tmp_dir / 'treat.ome.tif'
        self._write_tc_tiff(p1, px_um=0.1, n_t=8)
        self._write_tc_tiff(p2, px_um=0.2, n_t=8)
        b.open_paths([str(p1), str(p2)])
        QTest.qWait(150)

        # Link Views physical scale sync
        entries = [(g.name, g.scene.images) for g in b._groups.values()]
        lv = LinkViewsDialog(entries, parent=b)
        lv.show()
        QTest.qWait(60)
        lv._apply_physical_zoom(lv._panes[0], 2.0)
        # Pane 1 has 2x larger pixel size -> needs 2x zoom to match physical magnification
        self.assertAlmostEqual(lv._panes[1]._zoom, 4.0, places=3)
        lv.close()

        # Magnifier live readout & pinning
        mag = MagnifierDialog(parent=b)
        mag.update_from_layers(24.0, 32.0, b._scene.images, t_index=0)
        self.assertEqual(mag.table.rowCount(), 2)
        inset = mag.pin_current_region()
        self.assertIsNotNone(inset)
        self.assertEqual(len(mag.pinned_insets), 1)
        mag.close()

        # ROI Manager + Time Trace Panel + Kymograph
        r1 = b.roi_model.add_roi(name='Cell 1', group='Whole Cell',
                                 points=np.array([[14, 14], [14, 34], [34, 34], [34, 14]], float),
                                 image_shape=(48, 64), scene_key=b._scene_key)
        b.roi_manager.refresh()
        b._plot_roi_time_traces([r1.roi_id])
        QTest.qWait(60)
        self.assertTrue(b.time_trace_panel.isVisible())
        self.assertEqual(len(b.time_trace_panel.canvas._frames), 8)
        self.assertEqual(b.time_trace_panel.canvas._time_unit, 's')

        kymo = compute_kymograph(b._scene.images, np.array([[24, 10], [24, 54]], float))
        self.assertEqual(kymo['dist_unit'], 'µm')
        self.assertEqual(kymo['time_unit'], 's')
        self.assertEqual(next(iter(kymo['channels'].values())).shape[0], 8)

    def test_publication_figure_video_ome_and_project_round_trip(self):
        b = self.browser
        tmp = self.tmp_dir
        img_path = tmp / 'exp01.ome.tif'
        self._write_tc_tiff(img_path, px_um=0.25, n_t=6)
        b.open_paths([str(img_path)])
        QTest.qWait(150)

        r1 = b.roi_model.add_roi(name='Crystal 1', group='Crystal',
                                 points=np.array([[16, 16], [16, 32], [32, 32], [32, 16]], float),
                                 image_shape=(48, 64), scene_key=b._scene_key)
        b.roi_manager.refresh()
        b.pinned_insets.append(PinnedInset('Zoom 1', (24.0, 24.0), 10, 4))
        b._plot_roi_time_traces([r1.roi_id])
        b.time_trace_panel.set_events([ExperimentalEvent('ev1', 'ATP', 1.0, 2.0, '#f59e0b')])

        # 1. Publication Figure -> PNG, TIFF, PDF, SVG (vector text check!)
        fig = compose_publication_figure(
            b._scene.images,
            panel_specs=[('405', '#9eacff'), ('561', '#ff8388'), ('Merge', '#ffffff')],
            rows=1, cols=3, show_rois=True, rois=[r1],
            show_insets=True, insets=b.pinned_insets, dpi=100,
        )
        for ext in ('.png', '.tif', '.pdf', '.svg'):
            out = tmp / f'fig{ext}'
            save_publication_figure(fig, out, dpi=100)
            self.assertTrue(out.is_file() and out.stat().st_size > 200, ext)
        svg_text = (tmp / 'fig.svg').read_text(encoding='utf-8')
        self.assertIn('<svg', svg_text)

        # 2. OME-TIFF export & round-trip calibration check
        ome_out = tmp / 'exported.ome.tif'
        export_ome_tiff(ome_out, b._scene.images)
        reloaded = read_microscopy(str(ome_out))
        self.assertEqual(len(reloaded), 2)

        # 3. Video export -> GIF & MP4 with synced trace & event markers
        snap = b.time_trace_panel.get_snapshot_for_video()
        gif_out = tmp / 'movie.gif'
        ok_gif = export_video_file(gif_out, b._scene.images, start_frame=0, end_frame=3, fps=4.0,
                                   show_rois=True, rois=[r1], trace_snapshot=snap)
        self.assertTrue(ok_gif and gif_out.is_file() and gif_out.stat().st_size > 500)
        mp4_out = tmp / 'movie.mp4'
        ok_mp4 = export_video_file(mp4_out, b._scene.images, start_frame=0, end_frame=3, fps=4.0,
                                   show_rois=True, rois=[r1], trace_snapshot=snap)
        self.assertTrue(ok_mp4 and mp4_out.is_file() and mp4_out.stat().st_size > 500)

        # 4. Project save (.lutify), version snapshot, pack zip, and reload round-trip
        self.viewer.dims.set_current_step(0, 3)
        self.viewer.add_labels(np.ones((6, 48, 64), dtype=np.uint8), name='SavedMask')
        QTest.qWait(100)
        b._scene.images[0].gamma = 1.45
        proj_path = tmp / 'Experiment_01.lutify'
        save_project(proj_path, b, notes='ATP buffer exchange run')
        self.assertTrue(proj_path.is_file())
        self.assertTrue(proj_path.with_suffix('.lutify.assets').is_dir())
        self.assertTrue(proj_path.with_suffix('.lutify.history').is_dir())

        bundle = tmp / 'bundle.zip'
        pack_project(proj_path, bundle, include_raw_data=True)
        with zipfile.ZipFile(bundle) as zf:
            names = zf.namelist()
            self.assertIn('Experiment_01.lutify', names)
            self.assertTrue(any(n.startswith('raw_data/') for n in names))

        # Reload into clean state
        b.roi_model.rois.clear()
        b._project_notes = ''
        self.viewer.dims.set_current_step(0, 0)
        b.load_project(proj_path)
        QTest.qWait(150)
        self.assertEqual(b._project_notes, 'ATP buffer exchange run')
        self.assertGreaterEqual(len(b.roi_model.rois), 1)
        self.assertAlmostEqual(b._scene.images[0].gamma, 1.45, places=2)
        self.assertEqual(len(b.time_trace_panel.events), 1)
        self.assertEqual(b.time_trace_panel.events[0].name, 'ATP')
        self.assertEqual(self.viewer.dims.current_step[0], 3)


if __name__ == '__main__':
    unittest.main(verbosity=2)
