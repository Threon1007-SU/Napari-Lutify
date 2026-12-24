"""Comprehensive test suite for napari-lutify 0.3.0 workstation features (Sections I–XI)."""

from __future__ import annotations

import csv
import json
import math
import os
os.environ['NAPARI_CONFIG'] = ''

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

import dask.array as da
import numpy as np
import tifffile
from napari import Viewer
from napari.layers._source import layer_source
from qtpy.QtCore import QPoint, QRect, Qt, QTimer
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication, QToolBar

from napari_lutify._colocalization import (
    compute_colocalization, compute_colocalization_over_time, compute_costes_threshold,
)
from napari_lutify._display_tools import (
    ImagePropertiesDialog, LinkViewsDialog, MagnifierDialog, PinnedInset, render_channels_rgb,
)
from napari_lutify._export import (
    BatchVideoExportDialog, CropRegion, EncodingConfig, ResolutionSpec,
    TestExportCompareDialog, VideoExportDialog, build_video_export_snapshot,
    compose_publication_figure, compute_frame_quality_metrics, compute_video_layout,
    crop_from_roi_bounds, crop_from_viewer_camera, decode_video_frames_ffmpeg,
    export_ome_tiff, export_video_file, render_single_preview_frame,
    render_video_frame, resolve_and_probe_encoder, run_video_export_snapshot,
    save_publication_figure,
)
from napari_lutify._overlay_style import BUILTIN_PRESETS, OverlayConfig, ScaleBarStyle
from napari_lutify._video_export import PanelSpec
from napari_lutify._lut_controls import compute_saturation_stats, sample_layer_pixels
from napari_lutify._measurements import magic_wand_segment
from napari_lutify._plane_cache import PLANE_CACHE
from napari_lutify._processing import (
    ProcessDialog, cropped_layer_geometry, drift_correction_op, execute_process_operation,
    multichannel_registration_op, photobleaching_correction_op, slice_crop_lazy,
)
from napari_lutify._project import pack_project, resolve_assets_dir, save_project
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
    BatchStateStore, ChannelSelectionError, HistoryManager, WorkflowDefinition, WorkflowStep,
    load_file_series, run_batch_sync, run_workflow_on_file, run_workflow_on_planes,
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
        for _ in range(80):
            QTest.qWait(25)
            if b._trace_worker is None and len(b.time_trace_panel.canvas._frames) == 8:
                break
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
        for _ in range(80):
            QTest.qWait(25)
            if b._trace_worker is None and len(b.time_trace_panel.canvas._frames) == 6:
                break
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


class ReviewAcceptanceTests(unittest.TestCase):
    """Acceptance tests covering every finding in workstation-v03-review.md (§1.1–§1.4, §2.1–§2.4, §3)."""

    def setUp(self):
        self._temp = TemporaryDirectory()
        self.tmp_dir = Path(self._temp.name)

    def tearDown(self):
        self._temp.cleanup()

    def _make_blob_plane(self, peak: float, bg: float = 5.0, shape=(48, 48)) -> np.ndarray:
        yy, xx = np.mgrid[:shape[0], :shape[1]]
        mask = (yy - shape[0] // 2) ** 2 + (xx - shape[1] // 2) ** 2 <= 7 ** 2
        arr = np.full(shape, bg, dtype=np.uint16)
        arr[mask] = int(peak)
        return arr

    # -- §1.1: Strict channel selection, series separation, T/Z axes, all-frame & projection --
    def test_1_1_batch_strict_channel_series_axes_and_frames(self):
        # 1) Missing 488 channel (only 405 & 561 with values 7 & 13) -> MUST fail explicitly!
        missing_path = self.tmp_dir / 'no_488.ome.tif'
        arr_miss = np.stack([np.full((32, 32), 7, dtype=np.uint16), np.full((32, 32), 13, dtype=np.uint16)])
        tifffile.imwrite(missing_path, arr_miss, ome=True, photometric='minisblack',
                         metadata={'axes': 'CYX', 'Channel': {'Name': ['405', '561']}})
        wf_488 = WorkflowDefinition(
            name='Need488',
            steps=[
                WorkflowStep('select_channel', {'channel': '488', 'selector_mode': 'name'}),
                WorkflowStep('threshold', {'method': 'Manual', 'lower': 1.0, 'upper': 65535.0}),
                WorkflowStep('measure', {}),
            ],
        )
        with self.assertRaises(ChannelSelectionError):
            run_workflow_on_file(missing_path, wf_488)

        # 2) Duplicate 488 channels -> ambiguous -> MUST fail unless index/map given
        dup_path = self.tmp_dir / 'dup_488.ome.tif'
        arr_dup = np.stack([self._make_blob_plane(100), self._make_blob_plane(200)])
        tifffile.imwrite(dup_path, arr_dup, ome=True, photometric='minisblack',
                         metadata={'axes': 'CYX', 'Channel': {'Name': ['488', '488']}})
        with self.assertRaises(ChannelSelectionError):
            run_workflow_on_file(dup_path, wf_488)
        wf_idx1 = WorkflowDefinition(
            name='ByIndex',
            steps=[
                WorkflowStep('select_channel', {'channel_index': 1, 'selector_mode': 'index'}),
                WorkflowStep('threshold', {'method': 'Otsu'}),
                WorkflowStep('measure', {}),
            ],
        )
        res_idx = run_workflow_on_file(dup_path, wf_idx1)
        self.assertTrue(len(res_idx['measurements']) >= 1)
        ch_sel = res_idx['measurements'][0]['channel']
        self.assertGreater(res_idx['measurements'][0][f'{ch_sel} Mean'], 180.0)

        # 3) Swapped channel order [561, 488] -> selects actual 488
        swap_path = self.tmp_dir / 'swapped.ome.tif'
        arr_swap = np.stack([self._make_blob_plane(300), self._make_blob_plane(900)])
        tifffile.imwrite(swap_path, arr_swap, ome=True, photometric='minisblack',
                         metadata={'axes': 'CYX', 'PhysicalSizeX': 0.2, 'PhysicalSizeY': 0.2,
                                   'Channel': {'Name': ['561', '488']}})
        wf_otsu_488 = WorkflowDefinition(
            name='Otsu488',
            steps=[
                WorkflowStep('select_channel', {'channel': '488', 'selector_mode': 'name'}),
                WorkflowStep('threshold', {'method': 'Otsu'}),
                WorkflowStep('measure', {}),
            ],
        )
        res_swap = run_workflow_on_file(swap_path, wf_otsu_488)
        self.assertEqual(res_swap['measurements'][0]['channel'], '488')
        self.assertGreater(res_swap['measurements'][0]['488 Mean'], 850.0)

        # 4) Dual-series OME-TIFF with same channel name '488' in both series -> never concatenated!
        dual_path = self.tmp_dir / 'dual_series.ome.tif'
        with tifffile.TiffWriter(dual_path, ome=True) as tw:
            tw.write(self._make_blob_plane(250)[None, :, :], photometric='minisblack',
                     metadata={'axes': 'CYX', 'Channel': {'Name': ['488']}})
            tw.write(self._make_blob_plane(750)[None, :, :], photometric='minisblack',
                     metadata={'axes': 'CYX', 'Channel': {'Name': ['488']}})
        series_list = load_file_series(dual_path)
        self.assertEqual(len(series_list), 2)
        self.assertEqual(len(series_list[0][2]), 1)
        self.assertEqual(len(series_list[1][2]), 1)
        out_dual = self.tmp_dir / 'out_dual'
        summary_dual = run_batch_sync([dual_path], wf_otsu_488, out_dual)
        self.assertEqual(summary_dual['completed'], 2)
        self.assertEqual(summary_dual['failed'], 0)
        by_series = {r['series_index']: r['488 Mean'] for r in summary_dual['measurements']}
        self.assertAlmostEqual(by_series[0], 250.0, delta=5.0)
        self.assertAlmostEqual(by_series[1], 750.0, delta=5.0)

        # 5) 3-frame TYX (50, 90, 130) -> all frames AND projection AND swapped ZTYX axes
        tyx_path = self.tmp_dir / 'tyx3.ome.tif'
        tyx_data = np.stack([self._make_blob_plane(50), self._make_blob_plane(90), self._make_blob_plane(130)])
        tifffile.imwrite(tyx_path, tyx_data, ome=True, photometric='minisblack',
                         metadata={'axes': 'TYX', 'PhysicalSizeX': 0.25, 'PhysicalSizeY': 0.25})
        wf_all = WorkflowDefinition(
            name='AllFrames',
            frame_mode='all',
            steps=[
                WorkflowStep('threshold', {'method': 'Otsu'}),
                WorkflowStep('measure', {}),
            ],
        )
        res_all = run_workflow_on_file(tyx_path, wf_all)
        max_col = next(k for k in res_all['measurements'][0] if k.endswith(' Max'))
        t_to_max = {r['T']: r[max_col] for r in res_all['measurements']}
        self.assertEqual(t_to_max, {0: 50.0, 1: 90.0, 2: 130.0})
        # Implicit channel fallback must be explicitly documented
        self.assertEqual(res_all['measurements'][0]['channel_source'], 'default_first')
        # Provenance columns check
        for col in ('source_id', 'File', 'series', 'series_index', 'channel', 'channel_id',
                    'channel_source', 'T', 'Z', 'projection', 'unit_area', 'unit_length'):
            self.assertIn(col, res_all['measurements'][0])
        self.assertEqual(res_all['measurements'][0]['unit_area'], 'µm²')

        wf_proj = WorkflowDefinition(
            name='MaxProj',
            frame_mode='projection',
            projection_axis='T',
            projection_mode='max',
            steps=[
                WorkflowStep('threshold', {'method': 'Otsu'}),
                WorkflowStep('measure', {}),
            ],
        )
        res_proj = run_workflow_on_file(tyx_path, wf_proj)
        self.assertEqual(len(res_proj['measurements']), 1)
        self.assertAlmostEqual(res_proj['measurements'][0][max_col], 130.0, delta=1.0)
        self.assertEqual(res_proj['measurements'][0]['projection'], 'T:max')

        # 6) Swapped ZTYX axes (2 Z slices x 3 T frames)
        ztyx_path = self.tmp_dir / 'ztyx.ome.tif'
        ztyx_data = np.zeros((2, 3, 48, 48), dtype=np.uint16)
        for z in range(2):
            for t in range(3):
                ztyx_data[z, t] = self._make_blob_plane(100 * (z + 1) + 20 * t)
        tifffile.imwrite(ztyx_path, ztyx_data, ome=True, photometric='minisblack', metadata={'axes': 'ZTYX'})
        res_ztyx = run_workflow_on_file(ztyx_path, wf_all)
        z_max_col = next(k for k in res_ztyx['measurements'][0] if k.endswith(' Max'))
        tz_map = {(r['Z'], r['T']): r[z_max_col] for r in res_ztyx['measurements']}
        self.assertEqual(len(tz_map), 6)
        self.assertAlmostEqual(tz_map[(1, 2)], 240.0, delta=1.0)

    # -- §1.2: SQLite ACID checkpoint resume equivalence, zero-object, dup filenames, param invalidation --
    def test_1_2_batch_sqlite_resume_equivalence_and_edge_cases(self):
        dir_a = self.tmp_dir / 'cond_a'
        dir_b = self.tmp_dir / 'cond_b'
        dir_a.mkdir()
        dir_b.mkdir()
        # Same filename in two subdirectories + a zero-object blank file!
        file_a = dir_a / 'sample.ome.tif'
        file_b = dir_b / 'sample.ome.tif'
        file_zero = self.tmp_dir / 'blank.ome.tif'
        tifffile.imwrite(file_a, self._make_blob_plane(400), ome=True, photometric='minisblack', metadata={'axes': 'YX'})
        tifffile.imwrite(file_b, self._make_blob_plane(700), ome=True, photometric='minisblack', metadata={'axes': 'YX'})
        tifffile.imwrite(file_zero, np.full((48, 48), 5, dtype=np.uint16), ome=True, photometric='minisblack', metadata={'axes': 'YX'})

        wf = WorkflowDefinition(
            name='ResumeWF',
            frame_mode='all',
            steps=[
                WorkflowStep('threshold', {'method': 'Manual', 'lower': 100.0, 'upper': 65535.0}),
                WorkflowStep('measure', {}),
            ],
        )

        # Single full run A + B + blank
        out_single = self.tmp_dir / 'out_single'
        single = run_batch_sync([file_a, file_b, file_zero], wf, out_single)
        self.assertEqual(single['completed'], 3)
        self.assertEqual(single['rows'], 2)  # blank has 0 objects

        # Two-step resumed run: first only A, then resume A + B + blank
        out_resume = self.tmp_dir / 'out_resume'
        run1 = run_batch_sync([file_a], wf, out_resume)
        self.assertEqual(run1['completed'], 1)
        run2 = run_batch_sync([file_a, file_b, file_zero], wf, out_resume)
        self.assertEqual(run2['completed'], 3)
        self.assertEqual(run2['skipped'], 1)  # A reused from SQLite commit!

        # Verify CSV rows, unique keys, numeric values, and params log match single run 100%!
        with (out_single / 'batch_results.csv').open(encoding='utf-8-sig', newline='') as f1, \
                (out_resume / 'batch_results.csv').open(encoding='utf-8-sig', newline='') as f2:
            rows_single = list(csv.DictReader(f1))
            rows_resume = list(csv.DictReader(f2))
        self.assertEqual(len(rows_single), len(rows_resume))
        mean_col = next(k for k in rows_single[0] if k.endswith(' Mean'))
        key_fn = lambda r: (r['source_id'], r['series_index'], r['T'], r['Z'], r['ID'])
        map_s = {key_fn(r): r for r in rows_single}
        map_r = {key_fn(r): r for r in rows_resume}
        self.assertEqual(set(map_s.keys()), set(map_r.keys()))
        self.assertEqual(len(map_s), 2)  # Both same-named files from dir_a & dir_b preserved!
        for k in map_s:
            self.assertAlmostEqual(float(map_s[k][mean_col]), float(map_r[k][mean_col]), places=4)
        params_s = json.loads((out_single / 'batch_params_log.json').read_text(encoding='utf-8'))
        params_r = json.loads((out_resume / 'batch_params_log.json').read_text(encoding='utf-8'))
        self.assertEqual(set(params_s.keys()), set(params_r.keys()))
        self.assertEqual(len(params_r), 3)

        # Safe cancellation mid-batch -> resume finishes cleanly
        out_cancel = self.tmp_dir / 'out_cancel'
        partial = run_batch_sync([file_a, file_b], wf, out_cancel, stop_after=1)
        self.assertTrue(partial['cancelled'])
        self.assertEqual(partial['completed'], 1)
        resumed = run_batch_sync([file_a, file_b], wf, out_cancel)
        self.assertFalse(resumed['cancelled'])
        self.assertEqual(resumed['completed'], 2)
        self.assertEqual(resumed['rows'], 2)

        # Parameter change invalidates cached task key and re-runs!
        wf_higher = WorkflowDefinition(
            name='ResumeWF',
            frame_mode='all',
            steps=[
                WorkflowStep('threshold', {'method': 'Manual', 'lower': 500.0, 'upper': 65535.0}),
                WorkflowStep('measure', {}),
            ],
        )
        rerun = run_batch_sync([file_a, file_b], wf_higher, out_resume)
        self.assertEqual(rerun['skipped'], 0)
        self.assertEqual(rerun['rows'], 1)  # Only file_b (peak 700) survives threshold > 500!

    # -- §2.3 & §2.4: Lazy Dask crop + Streaming OME-TIFF & video cancel cleanup --
    def test_2_3_and_2_4_lazy_crop_and_streaming_exports(self):
        # 1) Lazy Dask crop must NOT compute untouched spatial chunks
        touched = set()

        def _track(block, block_info=None):
            if block_info is not None:
                touched.add(block_info[0]['chunk-location'])
            return block

        base = da.ones((2, 64, 64), chunks=(1, 32, 32), dtype=np.uint16).map_blocks(_track, dtype=np.uint16)
        cropped = slice_crop_lazy(base, (0, 20, 0, 20))
        self.assertEqual(cropped.shape, (2, 20, 20))
        # Only chunk col=0, row=0 across T=0..1 should ever have been evaluated!
        self.assertTrue(touched.issubset({(0, 0, 0), (1, 0, 0)}))
        self.assertNotIn((0, 1, 1), touched)

        # 2) Streaming OME-TIFF from lazy Dask layers preserves TZCYX axes & values
        class _DummyLayer:
            def __init__(self, data, name):
                self.data = data
                self.multiscale = False
                self.name = name
                self.metadata = {'napari_lutify_name': name}
                self.axis_labels = ('T', 'Z', 'Y', 'X')
                self.scale = (0.5, 1.0, 0.2, 0.25)
                self.units = ('second', 'micrometer', 'micrometer', 'micrometer')
                self.colormap = type('CM', (), {'name': 'green'})()
                self.rgb = False

        c0 = np.arange(2 * 3 * 16 * 20, dtype=np.uint16).reshape(2, 3, 16, 20)
        c1 = c0 + 1000
        l0 = _DummyLayer(da.from_array(c0, chunks=(1, 1, 16, 20)), '488')
        l1 = _DummyLayer(da.from_array(c1, chunks=(1, 1, 16, 20)), '561')
        ome_path = self.tmp_dir / 'streamed.ome.tif'
        ok = export_ome_tiff(ome_path, [l0, l1])
        self.assertTrue(ok)
        with tifffile.TiffFile(ome_path) as tf:
            self.assertEqual(tf.series[0].axes, 'TZCYX')
            read_back = tf.asarray()
            self.assertEqual(read_back.shape, (2, 3, 2, 16, 20))
            np.testing.assert_array_equal(read_back[:, :, 0], c0)
            np.testing.assert_array_equal(read_back[:, :, 1], c1)

        # Cancelled OME-TIFF leaves zero temp files behind
        ome_cancel = self.tmp_dir / 'cancelled.ome.tif'
        ok_c = export_ome_tiff(ome_cancel, [l0, l1], progress_cb=lambda i, _n: i < 1)
        self.assertFalse(ok_c)
        self.assertFalse(ome_cancel.exists())
        self.assertEqual(list(self.tmp_dir.glob('*.tmp')), [])

    # -- §1.3, §1.4, §2.1, §2.2, §3 GUI Integration Acceptance Tests --
    def test_1_3_project_immutable_snapshots_reload_dedup_and_partial_recovery(self):
        img_path = self.tmp_dir / 'cells.ome.tif'
        tifffile.imwrite(img_path, self._make_blob_plane(500)[None, :, :], ome=True,
                         photometric='minisblack', metadata={'axes': 'CYX', 'Channel': {'Name': ['488']}})
        proj_path = self.tmp_dir / 'study.lutify'

        # Session 1: Create V1 (Labels=1, child_image=10, 1 ROI) -> save -> update to V2 (Labels=4, child_image=40) -> save
        v1 = Viewer(show_welcome_screen=False)
        try:
            _, b1 = v1.window.add_plugin_dock_widget(PLUGIN_NAME)
            QTest.qWait(150)
            b1.open_paths([str(img_path)])
            QTest.qWait(120)
            lbl = v1.add_labels(np.ones((48, 48), dtype=np.uint8), name='CellMask')
            src = b1._scene.images[0]
            child = b1._add_processed_child_layer(src, np.full((48, 48), 10, dtype=np.uint16), '488 - Proc', {'op_key': 'gaussian'})
            b1.roi_model.add_roi(name='R1', points=np.array([[10, 10], [10, 25], [25, 25], [25, 10]], float),
                                 image_shape=(48, 48), scene_key=b1._scene_key)
            QTest.qWait(80)
            save_project(proj_path, b1, notes='V1')
            assets_dir = proj_path.with_suffix('.lutify.assets')
            v1_assets = set(p.name for p in assets_dir.glob('*.npz'))

            # Save V1b with unchanged data -> must reuse identical content-addressed assets (0 new files)
            save_project(proj_path, b1, notes='V1b', create_version_snapshot=False)
            self.assertEqual(set(p.name for p in assets_dir.glob('*.npz')), v1_assets)

            # Mutate Labels -> 4 and child -> 40, save V2
            lbl.data = np.full((48, 48), 4, dtype=np.uint8)
            child.data = np.full((48, 48), 40, dtype=np.uint16)
            QTest.qWait(50)
            save_project(proj_path, b1, notes='V2')
            snaps = sorted(proj_path.with_suffix('.lutify.history').glob('*.lutify'))
            self.assertGreaterEqual(len(snaps), 2)
            snap_v1 = snaps[0]

            # Simulate mid-save failure during V3 -> V2 manifest must remain intact!
            lbl.data = np.full((48, 48), 9, dtype=np.uint8)
            with patch('napari_lutify._project._atomic_write_text', side_effect=OSError('disk full')):
                with self.assertRaises(OSError):
                    save_project(proj_path, b1, notes='V3_fail')
            self.assertEqual(json.loads(proj_path.read_text(encoding='utf-8'))['notes'], 'V2')
        finally:
            v1.close()
            QTest.qWait(60)

        # Fresh Viewer 2: Load V1 snapshot -> verify Labels==1 & child==10; then load V2 -> Labels==4 & child==40
        v2 = Viewer(show_welcome_screen=False)
        try:
            _, b2 = v2.window.add_plugin_dock_widget(PLUGIN_NAME)
            QTest.qWait(150)
            b2.load_project(snap_v1, silent=True)
            QTest.qWait(150)
            self.assertFalse(b2._partial_recovery)
            lbl_v1 = next(l for l in b2._scene.annotations if l.name == 'CellMask')
            ch_v1 = next(l for l in b2._scene.annotations if l.name == '488 - Proc')
            self.assertTrue(np.all(np.asarray(lbl_v1.data) == 1))
            self.assertTrue(np.all(np.asarray(ch_v1.data) == 10))
            self.assertEqual(len(b2.roi_model.rois), 1)

            # Load V2 main manifest -> verify Labels==4 & child==40 AND ROI count still == 1 (no duplicates!)
            b2.load_project(proj_path, silent=True)
            QTest.qWait(150)
            lbl_v2 = next(l for l in b2._scene.annotations if l.name == 'CellMask')
            ch_v2 = next(l for l in b2._scene.annotations if l.name == '488 - Proc')
            self.assertTrue(np.all(np.asarray(lbl_v2.data) == 4))
            self.assertTrue(np.all(np.asarray(ch_v2.data) == 40))
            self.assertEqual(len(b2.roi_model.rois), 1)

            # Reload V2 a second time -> still exactly 1 ROI and 2 annotations!
            b2.load_project(proj_path, silent=True)
            QTest.qWait(120)
            self.assertEqual(len(b2.roi_model.rois), 1)
            self.assertEqual(len(b2._scene.annotations), 2)

            # Delete one asset referenced by V2 -> partial recovery explicitly reported!
            manifest_v2 = json.loads(proj_path.read_text(encoding='utf-8'))
            missing_asset = manifest_v2['files'][0]['scenes']['0']['annotations'][0]['asset']
            (resolve_assets_dir(manifest_v2, proj_path) / missing_asset).unlink()
            b2.load_project(proj_path, silent=True)
            QTest.qWait(120)
            self.assertTrue(b2._partial_recovery)
            self.assertTrue(any(missing_asset in m for m in b2._last_load_missing_assets))
        finally:
            v2.close()
            QTest.qWait(60)

    def test_1_4_raw_channel_protection_crop_world_coords_and_ptzyx_axis(self):
        v = Viewer(show_welcome_screen=False)
        try:
            _, b = v.window.add_plugin_dock_widget(PLUGIN_NAME)
            QTest.qWait(150)

            # Anisotropic ZYX stack (scale = (1.5, 0.5, 0.25) µm) with bright landmark at (z=1, y=30, x=40)
            zyx = np.zeros((3, 64, 80), dtype=np.uint16)
            zyx[1, 30, 40] = 5000
            with layer_source(path=str(self.tmp_dir / 'aniso.tif')):
                src = v.add_image(
                    zyx, name='488',
                    scale=(1.5, 0.5, 0.25),
                    translate=(2.0, 10.0, 5.0),
                    units=('micrometer', 'micrometer', 'micrometer'),
                    axis_labels=('Z', 'Y', 'X'),
                )
            QTest.qWait(140)
            orig_world = np.asarray(src.data_to_world((1, 30, 40)), dtype=float)

            # Crop to non-zero origin (y: 12..46, x: 18..62)
            b._handle_crop((12, 46, 18, 62), is_batch=False)
            QTest.qWait(100)
            cropped = next(l for l in b._scene.annotations if 'Cropped' in l.name)
            # Find the landmark pixel in cropped layer and compare world coordinates
            cz, cy, cx = np.unravel_index(int(np.argmax(cropped.data)), cropped.data.shape)
            crop_world = np.asarray(cropped.data_to_world((cz, cy, cx)), dtype=float)
            np.testing.assert_allclose(crop_world, orig_world, atol=1e-6)

            # ProcessDialog on ZYX drift_correction (no T axis) -> requires explicit axis choice!
            dlg_drift = ProcessDialog('drift_correction', [src], parent=b)
            self.assertFalse(dlg_drift.apply_btn.isEnabled())
            dlg_drift.axis_combo.setCurrentIndex(1)  # user explicitly chooses axis 0 (Z)
            self.assertTrue(dlg_drift.apply_btn.isEnabled())
            dlg_drift.close()

            # ProcessDialog Current Frame on raw channel -> Create New Layer is forced ON & locked
            dlg_gauss = ProcessDialog('gaussian', [src], current_z=1, parent=b)
            dlg_gauss.scope_frame.setChecked(True)
            self.assertTrue(dlg_gauss.create_new_cb.isChecked())
            self.assertFalse(dlg_gauss.create_new_cb.isEnabled())
            dlg_gauss.close()

            # Drift correction along explicit T axis (axis=1) in PTZYX stack!
            from scipy.ndimage import shift as nd_shift
            yy, xx = np.mgrid[:48, :48]
            blob = (800 * np.exp(-((yy - 24) ** 2 + (xx - 24) ** 2) / 25.0)).astype(np.float32)
            ptzyx = np.zeros((2, 3, 2, 48, 48), dtype=np.float32)
            for p in range(2):
                for z in range(2):
                    ptzyx[p, 0, z] = blob * (p + 1)
                    ptzyx[p, 1, z] = nd_shift(blob * (p + 1), (2.0, -3.0), order=1)
                    ptzyx[p, 2, z] = nd_shift(blob * (p + 1), (-1.5, 2.5), order=1)
            corr, shifts = drift_correction_op(ptzyx, ref_frame=0, upsample_factor=10, axis=1)
            self.assertEqual(corr.shape, ptzyx.shape)
            np.testing.assert_allclose(shifts[1], (-2.0, 3.0), atol=0.35)
            np.testing.assert_allclose(shifts[2], (1.5, -2.5), atol=0.35)
            # Raw array unchanged!
            self.assertGreater(np.max(np.abs(ptzyx[0, 1, 0] - ptzyx[0, 0, 0])), 50.0)
        finally:
            v.close()
            QTest.qWait(60)

    def test_2_1_and_2_2_histogram_coalescing_cdf_cache_and_zero_dask_hover(self):
        v = Viewer(show_welcome_screen=False)
        try:
            _, b = v.window.add_plugin_dock_widget(PLUGIN_NAME)
            QTest.qWait(150)

            # 1) Histogram coalescing + uint16 65536-bin CDF reuse
            # Use 20 x 350 x 350 (>2M elements) so Stack samples ~16/20 while Stack (Exact) computes 20/20
            stack = np.random.default_rng(3).integers(50, 4000, size=(20, 350, 350), dtype=np.uint16)
            with layer_source(path=str(self.tmp_dir / 'hist.tif')):
                layer = v.add_image(stack, name='488', axis_labels=('T', 'Y', 'X'))
            QTest.qWait(160)
            card = b.channel_controls.cards[layer]
            base_calls = card.plot.compute_calls

            # Drag contrast limits 10 times + percentile -> MUST trigger 0 histogram pixel rescans!
            for lo, hi in [(100, 3000), (200, 2800), (400, 2500), (500, 2200), (600, 2000)]:
                layer.contrast_limits = (lo, hi)
                QTest.qWait(15)
            card.apply_percentile(2.0, 98.0)
            QTest.qWait(60)
            self.assertEqual(card.plot.compute_calls, base_calls)

            # Step 6 frames -> compute_calls increases by at most 1 per frame (not 2x!)
            before_step = card.plot.compute_calls
            for t in range(1, 7):
                v.dims.set_current_step(0, t)
                QTest.qWait(65)
            self.assertLessEqual(card.plot.compute_calls - before_step, 6)

            # Stack vs Stack (Exact) scope sampling flag
            card.scope_combo.setCurrentIndex(1)  # Stack (~16/20)
            QTest.qWait(80)
            self.assertIsNotNone(card.plot._distribution)
            self.assertEqual(card.plot._distribution.total_planes, 20)
            self.assertEqual(card.plot._distribution.sampled_planes, 16)
            card.scope_combo.setCurrentIndex(2)  # Stack (Exact)
            QTest.qWait(80)
            self.assertEqual(card.plot._distribution.sampled_planes, 20)
            self.assertEqual(card.plot._distribution.total_planes, 20)

            # 2) Zero new Dask tasks across 100 mouse hovers on two 512x512 Dask channels!
            PLANE_CACHE.clear()
            reads = {'count': 0}

            def _count_block(block):
                reads['count'] += 1
                return block

            d1 = da.from_array(np.full((2, 512, 512), 321, dtype=np.uint16), chunks=(1, 512, 512)).map_blocks(_count_block, dtype=np.uint16)
            d2 = da.from_array(np.full((2, 512, 512), 654, dtype=np.uint16), chunks=(1, 512, 512)).map_blocks(_count_block, dtype=np.uint16)
            with layer_source(path=str(self.tmp_dir / 'dask_hover.tif')):
                l1 = v.add_image(d1, name='488', axis_labels=('T', 'Y', 'X'))
                l2 = v.add_image(d2, name='561', axis_labels=('T', 'Y', 'X'))
            QTest.qWait(180)
            # Warm up current frame once
            b._on_canvas_hover(None, np.array([100.0, 120.0]), np.array([100.0, 120.0]))
            reads['count'] = 0

            # Hover 100 times on the same frame -> MUST trigger ZERO new Dask tasks!
            for i in range(100):
                pt = np.array([float(50 + i), float(80 + i)])
                b._on_canvas_hover(None, pt, pt)
            self.assertEqual(reads['count'], 0)
            self.assertIn('488: 321', b._status_readout.text())
            self.assertIn('561: 654', b._status_readout.text())
        finally:
            v.close()
            QTest.qWait(60)

    def test_3_responsive_toolbar_spec_widths_reflow_and_interactions(self):
        v = Viewer(show_welcome_screen=False)
        qt_win = v.window._qt_window
        qt_win.resize(1280, 860)
        try:
            dock, b = v.window.add_plugin_dock_widget(PLUGIN_NAME)
            QTest.qWait(160)
            with layer_source(path=str(self.tmp_dir / 'tb.tif')):
                v.add_image(np.zeros((32, 32), dtype=np.uint16), name='488')
            QTest.qWait(140)
            ov = b._measurements

            # Exact 12-tool single-column order inside independent left QToolBar
            expected_order = [
                ov.select_button,
                ov.tool_buttons['line'], ov.tool_buttons['lasso'], ov.tool_buttons['rectangle'],
                ov.tool_buttons['ellipse'], ov.tool_buttons['wand'], ov.tool_buttons['crop'],
                ov.tool_buttons['angle'], ov.tool_buttons['counter'], ov.tool_buttons['text'],
                ov.tool_buttons['brush'], ov.tool_buttons['eyedropper'],
            ]
            self.assertEqual(ov._ordered_tool_buttons, expected_order)
            self.assertEqual(ov._toolbar_columns, 1)
            self.assertIsNotNone(b._tools_bar)
            self.assertIsNotNone(b._tools_scroll)
            self.assertEqual(qt_win.toolBarArea(b._tools_bar), Qt.ToolBarArea.LeftToolBarArea)
            self.assertEqual(b._tools_bar.orientation(), Qt.Orientation.Vertical)
            self.assertFalse(b._tools_bar.isMovable())
            self.assertFalse(b._tools_bar.isFloatable())
            self.assertIs(b.measurement_tools.layout().itemAt(0).widget(), ov.select_button)
            self.assertEqual(
                [b.measurement_tools.layout().itemAt(i).widget() for i in range(b.measurement_tools.layout().count())],
                expected_order,
            )
            # No blank tool strip above file tree inside the left dock panel
            self.assertFalse(b.isAncestorOf(b.measurement_tools))
            top_bar_bottom = b._top_bar.mapTo(b, QPoint(0, b._top_bar.height())).y()
            file_list_top = b.file_list.mapTo(b, QPoint(0, 0)).y()
            self.assertLessEqual(file_list_top - top_bar_bottom, 16)
            self.assertLess(b._tools_bar.mapToGlobal(QPoint(b._tools_bar.width(), 0)).x(),
                            b.mapToGlobal(QPoint(0, 0)).x() + 8)

            # Dimensions: 32x32 square buttons, 18x18 icons, 4px margins & 4px spacing -> 40x436 content
            self.assertEqual(b.measurement_tools.minimumSizeHint().width(), 40)
            self.assertEqual(b.measurement_tools.minimumSizeHint().height(), 436)
            self.assertEqual(b._tools_scroll.width(), 40)
            for btn in expected_order:
                self.assertEqual((btn.width(), btn.height()), (32, 32))
                self.assertEqual((btn.iconSize().width(), btn.iconSize().height()), (18, 18))

            # Gear button in top bar with native QIcon (no text glyph) and expanded menu
            self.assertEqual(ov.options.text(), '')
            self.assertEqual(ov.options.size().width(), 32)
            self.assertEqual(ov.options.size().height(), 32)
            self.assertFalse(ov.options.icon().isNull())
            gear_texts = [a.text() for a in ov.menu.actions() if not a.isSeparator()]
            self.assertIn('Overlay Studio…', gear_texts)
            self.assertIn('Show Scale Bars', gear_texts)

            # Angle hides corner badge; all other 11 tools have 14x14 corner badge clear of icon center
            self.assertIsNone(ov.tool_buttons['angle'].corner_button)
            for btn in expected_order:
                if btn is not ov.tool_buttons['angle']:
                    self.assertIsNotNone(btn.corner_button)
                    self.assertEqual((btn.corner_button.width(), btn.corner_button.height()), (14, 14))
                    self.assertFalse(btn.corner_button.icon().isNull())
                    self.assertFalse(btn.corner_button.geometry().contains(btn.rect().center()))

            # Activate a tool + non-default subtool and verify dock resizes preserve single column & state
            ov._choose_tool('line', 'profile')
            self.assertEqual(ov.active_tool, 'profile')
            self.assertEqual(ov.selected_tools['line'], 'profile')

            viewport = b._tools_scroll.viewport()
            for width, exp_compact in (
                (382, False),
                (310, False),
                (280, True),
                (236, True),
                (210, True),
            ):
                qt_win.resizeDocks([dock], [width], Qt.Orientation.Horizontal)
                QTest.qWait(60)
                self.assertAlmostEqual(b.width(), width, delta=8, msg=f'dock width={width}')
                self.assertEqual(ov._toolbar_columns, 1, f'width={width}')
                self.assertEqual(b.appearance_icon_button.isVisible(), exp_compact, f'width={width}')
                self.assertEqual(b.appearance.isVisible(), not exp_compact, f'width={width}')
                self.assertEqual(b.appearance_icon_button.accessibleName(), 'Appearance')
                self.assertEqual(ov._ordered_tool_buttons, expected_order)
                self.assertIs(b.measurement_tools.layout().itemAt(0).widget(), ov.select_button)
                self.assertEqual(ov.active_tool, 'profile')
                self.assertEqual(ov.selected_tools['line'], 'profile')
                # Single-column alignment and zero horizontal clipping relative to scroll viewport
                xs = {btn.mapTo(viewport, QPoint(0, 0)).x() for btn in expected_order}
                self.assertEqual(len(xs), 1, f'non-single-column x positions at width={width}: {xs}')
                ys = [btn.mapTo(viewport, QPoint(0, 0)).y() for btn in expected_order]
                self.assertEqual(ys, sorted(ys))
                self.assertEqual(len(set(ys)), 12)
                for btn in expected_order:
                    left_edge = btn.mapTo(viewport, QPoint(0, 0)).x()
                    right_edge = btn.mapTo(viewport, QPoint(btn.width(), 0)).x()
                    self.assertGreaterEqual(left_edge, 0, f'left clip at width={width}')
                    self.assertLessEqual(right_edge, viewport.width(), f'right clip at width={width}')

            # Constrained height: internal vertical scroll reserves scrollbar width, keeps single column & reachability
            b._tools_scroll.setMaximumHeight(240)
            QTest.qWait(80)
            vsb = b._tools_scroll.verticalScrollBar()
            self.assertTrue(vsb.isVisible())
            self.assertGreater(vsb.maximum(), 0)
            self.assertGreaterEqual(b._tools_scroll.width(), 40 + vsb.width())
            self.assertGreaterEqual(viewport.width(), 40)
            # Scroll to top -> Select visible; scroll to bottom -> Eyedropper reachable
            vsb.setValue(0)
            QTest.qWait(30)
            self.assertTrue(viewport.rect().contains(ov.select_button.mapTo(viewport, ov.select_button.rect().center())))
            vsb.setValue(vsb.maximum())
            QTest.qWait(30)
            eye = ov.tool_buttons['eyedropper']
            eye_top = eye.mapTo(viewport, QPoint(0, 0)).y()
            eye_bottom = eye.mapTo(viewport, QPoint(0, eye.height())).y()
            self.assertGreaterEqual(eye_top, 0)
            self.assertLessEqual(eye_bottom, viewport.height())
            # Keyboard focus moving to off-screen button auto-scrolls it into view
            vsb.setValue(0)
            QTest.qWait(30)
            eye.setFocus()
            QTest.qWait(40)
            self.assertGreater(vsb.value(), 0)
            self.assertTrue(viewport.rect().contains(eye.mapTo(viewport, eye.rect().center())))
            b._tools_scroll.setMaximumHeight(16777215)
            QTest.qWait(80)
            self.assertFalse(vsb.isVisible())
            self.assertEqual(b._tools_scroll.width(), 40)

            # Select independent + drawing tools mutually exclusive; clicking center activates tool directly
            qt_win.resizeDocks([dock], [382], Qt.Orientation.Horizontal)
            QTest.qWait(60)
            ov._activate(None)
            QTest.mouseClick(ov.select_button, Qt.MouseButton.LeftButton, pos=ov.select_button.rect().center())
            QTest.mouseClick(ov.tool_buttons['line'], Qt.MouseButton.LeftButton, pos=ov.tool_buttons['line'].rect().center())
            self.assertTrue(ov.select_button.isChecked())
            self.assertTrue(ov.tool_buttons['line'].isChecked())
            self.assertFalse(ov.tool_buttons['line'].menu().isVisible())
            QTest.mouseClick(ov.tool_buttons['lasso'], Qt.MouseButton.LeftButton, pos=ov.tool_buttons['lasso'].rect().center())
            self.assertTrue(ov.select_button.isChecked())
            self.assertFalse(ov.tool_buttons['line'].isChecked())
            self.assertTrue(ov.tool_buttons['lasso'].isChecked())

            # Subtool menus (Line & bottom Eyedropper): long-press (350ms), corner badge, Down key & placement
            line = ov.tool_buttons['line']
            for btn in (line, eye):
                self.assertFalse(btn.isChecked())
                seen = []
                QTimer.singleShot(420, lambda m=btn.menu(), s=seen: (s.append((m.isVisible(), m.pos())), m.close()))
                QTest.mousePress(btn, Qt.MouseButton.LeftButton, pos=btn.rect().center())
                QTest.qWait(480)
                QTest.mouseRelease(btn, Qt.MouseButton.LeftButton, pos=btn.rect().center())
                QTest.qWait(30)
                self.assertEqual(len(seen), 1)
                self.assertTrue(seen[0][0])
                self.assertFalse(btn.isChecked())

                # Corner badge click opens menu
                QTest.mouseClick(btn.corner_button, Qt.MouseButton.LeftButton, pos=btn.corner_button.rect().center())
                QTest.qWait(40)
                self.assertTrue(btn.menu().isVisible())
                btn.menu().close()

                # Down arrow key opens subtool menu on right side (top-aligned unless clamped)
                btn.setFocus()
                QTest.keyClick(btn, Qt.Key.Key_Down)
                QTest.qWait(40)
                self.assertTrue(btn.menu().isVisible())
                btn.menu().close()

            # Screen-edge positioning logic: default right, bottom clamp, right overflow flips left, multi-monitor
            class _FakeScreen:
                def __init__(self, rect):
                    self._rect = rect
                def availableGeometry(self):
                    return self._rect

            menu_sz = eye.menu().sizeHint()
            g_tl = eye.mapToGlobal(QPoint(0, 0))
            g_tr = eye.mapToGlobal(QPoint(eye.width(), 0))
            with patch.object(QApplication, 'screenAt', return_value=_FakeScreen(QRect(g_tl.x() - 100, g_tl.y() - 100, 1200, 900))):
                p_def = eye._subtool_menu_position(eye.menu())
                self.assertEqual(p_def.x(), g_tr.x() + 2)
                self.assertEqual(p_def.y(), g_tl.y())
            with patch.object(QApplication, 'screenAt', return_value=_FakeScreen(QRect(g_tl.x() - 100, g_tl.y() - 400, 1200, 420))):
                p_bot = eye._subtool_menu_position(eye.menu())
                self.assertLessEqual(p_bot.y() + menu_sz.height(), g_tl.y() - 400 + 420)
                self.assertLess(p_bot.y(), g_tl.y())
            with patch.object(QApplication, 'screenAt', return_value=_FakeScreen(QRect(g_tl.x() - 400, g_tl.y() - 100, 440, 900))):
                p_left = eye._subtool_menu_position(eye.menu())
                self.assertLessEqual(p_left.x() + menu_sz.width(), g_tl.x())

            # Theme switching preserves tool selection & icons across Light / Dark
            for theme_name in ('lutify-windows-light', 'lutify-windows-dark'):
                v.theme = theme_name
                QTest.qWait(60)
                self.assertTrue(ov.select_button.isChecked())
                self.assertTrue(ov.tool_buttons['lasso'].isChecked())
                self.assertEqual(ov.selected_tools['line'], 'profile')
                for btn in expected_order:
                    self.assertFalse(btn.icon().isNull())
                    self.assertIn(':enabled:hover', btn.styleSheet())
                    self.assertIn(':checked', btn.styleSheet())

            # Lifecycle: immersive mode hides/restores original visibility, Restore napari + 2 restarts stay single & clean
            b.set_immersive_mode(True)
            QTest.qWait(50)
            self.assertFalse(b._tools_bar.isVisible())
            b.set_immersive_mode(False)
            QTest.qWait(50)
            self.assertTrue(b._tools_bar.isVisible())
            b._tools_bar.hide()
            b.set_immersive_mode(True)
            b.set_immersive_mode(False)
            QTest.qWait(40)
            self.assertFalse(b._tools_bar.isVisible())
            b._tools_bar.show()

            for _ in range(2):
                b._close_browser()
                QTest.qWait(100)
                self.assertIsNone(b._tools_bar)
                self.assertEqual(len(qt_win.findChildren(QToolBar, 'napariLutifyToolbar')), 0)
                dock.show()
                QTest.qWait(180)
                self.assertTrue(b._running)
                bars = qt_win.findChildren(QToolBar, 'napariLutifyToolbar')
                self.assertEqual(len(bars), 1)
                self.assertIs(bars[0], b._tools_bar)
                self.assertTrue(b._tools_bar.isVisible())
                self.assertEqual(b._settings_host.layout().count(), 1)
                # Single click triggers exactly once after restart
                clicks = []
                line_btn = b._measurements.tool_buttons['line']
                line_btn.clicked.connect(lambda checked: clicks.append(checked))
                QTest.mouseClick(line_btn, Qt.MouseButton.LeftButton, pos=line_btn.rect().center())
                QTest.qWait(40)
                self.assertEqual(clicks, [True])
                self.assertEqual(b._measurements.active_tool, 'ruler')
        finally:
            v.close()
            QTest.qWait(60)

    def test_4_zstack_3d_view_and_timeseries_file_switching(self):
        v = Viewer(show_welcome_screen=False)
        v.window._qt_window.resize(1100, 760)
        try:
            _, b = v.window.add_plugin_dock_widget(PLUGIN_NAME)
            QTest.qWait(160)

            # 1) Calibrated ZYX stack (5 Z slices, XY=0.10 um, Z=0.50 um)
            zyx_path = self.tmp_dir / 'stack_zyx.ome.tif'
            zyx = np.zeros((5, 32, 32), dtype=np.uint16)
            zyx[1, 10:14, 10:14] = 900
            zyx[4, 20:24, 20:24] = 1200
            tifffile.imwrite(
                zyx_path, zyx, ome=True, photometric='minisblack',
                metadata={
                    'axes': 'ZYX', 'PhysicalSizeX': 0.10, 'PhysicalSizeY': 0.10, 'PhysicalSizeZ': 0.50,
                    'PhysicalSizeXUnit': 'µm', 'PhysicalSizeYUnit': 'µm', 'PhysicalSizeZUnit': 'µm',
                },
            )
            # 2) Calibrated TCZYX stack (3 T, 2 C, 4 Z)
            tczyx_path = self.tmp_dir / 'stack_tczyx.ome.tif'
            tczyx = np.zeros((3, 2, 4, 32, 32), dtype=np.uint16)
            for t in range(3):
                for z in range(4):
                    tczyx[t, 0, z, 8 + t * 2:14 + t * 2, 8 + z * 2:14 + z * 2] = 600 + 100 * t + 50 * z
                    tczyx[t, 1, z, 16:22, 16:22] = 400 + 80 * z
            tifffile.imwrite(
                tczyx_path, tczyx, ome=True, photometric='minisblack',
                metadata={
                    'axes': 'TCZYX', 'PhysicalSizeX': 0.10, 'PhysicalSizeY': 0.10, 'PhysicalSizeZ': 0.50,
                    'TimeIncrement': 1.0, 'TimeIncrementUnit': 's',
                    'Channel': {'Name': ['488', '561']},
                },
            )
            # 3) Counter-example TCYX (no Z depth)
            tcyx_path = self.tmp_dir / 'stack_tcyx.ome.tif'
            tcyx = np.full((3, 2, 32, 32), 200, dtype=np.uint16)
            tifffile.imwrite(
                tcyx_path, tcyx, ome=True, photometric='minisblack',
                metadata={'axes': 'TCYX', 'PhysicalSizeX': 0.10, 'PhysicalSizeY': 0.10,
                          'Channel': {'Name': ['488', '561']}},
            )

            b.open_paths([str(zyx_path), str(tczyx_path), str(tcyx_path)])
            QTest.qWait(180)
            groups = {g.name: k for k, g in b._groups.items()}

            # Verify ZYX calibration & 2D <-> 3D camera toggle
            b._activate(groups['stack_zyx.ome.tif'], 0)
            QTest.qWait(100)
            props_z = extract_image_properties(b._scene.images)
            self.assertEqual(props_z['z_slices']['value'], 5)
            self.assertAlmostEqual(props_z['pixel_size_x_um']['value'], 0.10, places=4)
            self.assertAlmostEqual(props_z['z_step_um']['value'], 0.50, places=4)
            v.dims.ndisplay = 3
            QTest.qWait(80)
            self.assertEqual(v.dims.ndisplay, 3)
            self.assertFalse(b._montage.root.visible)
            v.dims.ndisplay = 2
            QTest.qWait(80)
            self.assertEqual(v.dims.ndisplay, 2)
            self.assertTrue(b._measurements.tool_buttons['line'].isEnabled())

            # Verify TCZYX: T independent of Z in 3D, file switch preserves ndisplay & T step
            b._activate(groups['stack_tczyx.ome.tif'], 0)
            QTest.qWait(100)
            props_tz = extract_image_properties(b._scene.images)
            self.assertEqual(props_tz['z_slices']['value'], 4)
            self.assertEqual(props_tz['frames']['value'], 3)
            v.dims.ndisplay = 3
            v.dims.set_current_step(0, 2)
            QTest.qWait(80)
            self.assertEqual(v.dims.ndisplay, 3)
            self.assertEqual(v.dims.current_step[0], 2)
            self.assertFalse(b._montage.root.visible)

            # Switch to TCYX counter-example (z_slices == 1) then back to TCZYX
            b._activate(groups['stack_tcyx.ome.tif'], 0)
            QTest.qWait(100)
            props_no_z = extract_image_properties(b._scene.images)
            self.assertEqual(props_no_z['z_slices']['value'], 1)
            self.assertEqual(v.dims.ndisplay, 2)

            b._activate(groups['stack_tczyx.ome.tif'], 0)
            QTest.qWait(120)
            self.assertEqual(v.dims.ndisplay, 3)
            self.assertEqual(v.dims.current_step[0], 2)
            v.dims.ndisplay = 2
            QTest.qWait(140)
            self.assertEqual(v.dims.ndisplay, 2)
            self.assertTrue(b._montage.root.visible)
            self.assertTrue(b._measurements.tool_buttons['line'].isEnabled())
        finally:
            v.close()
            QTest.qWait(60)


class VideoExportAcceptanceTests(unittest.TestCase):
    """Comprehensive §8.2 acceptance tests for pixel-exact, high-fidelity, high-speed video export."""

    @classmethod
    def setUpClass(cls):
        from qtpy.QtWidgets import QApplication
        cls._qapp = QApplication.instance() or QApplication([])

    def setUp(self):
        self._temp = TemporaryDirectory()
        self.tmp_dir = Path(self._temp.name)

    def tearDown(self):
        self._temp.cleanup()

    @staticmethod
    def _make_layer(data: np.ndarray, *, name: str = '488', colormap='green',
                    scale=(1.0, 0.25, 0.25), units=('pixel', 'micrometer', 'micrometer'),
                    axis_labels=('T', 'Y', 'X'), clims=(0.0, 1000.0), gamma=1.0,
                    opacity=1.0, visible=True, metadata: dict | None = None):
        from napari.layers import Image
        meta = dict(metadata or {})
        meta.setdefault('napari_lutify_name', name)
        return Image(
            data,
            name=name,
            colormap=colormap,
            contrast_limits=clims,
            gamma=gamma,
            opacity=opacity,
            visible=visible,
            scale=scale,
            units=units,
            axis_labels=axis_labels,
            metadata=meta,
        )

    def test_spatial_pixels_exact_grid_edges_odd_dims_nonsquare_and_layout_table(self):
        # 1) Exact §2.2 layout table verification on 1200x1200 dual-channel image
        sp_ch0 = PanelSpec('channel', '561', '561', '#FF8388', (1,))
        sp_ch1 = PanelSpec('channel', '488', '488', '#69E696', (2,))
        sp_m = PanelSpec('merge', 'Merge', 'Merge', '#FFFFFF', (1, 2))
        enc_hq = EncodingConfig.from_preset('high_quality')
        for panels, has_trace, exp_panel, exp_final in (
            ([sp_m], False, (1200, 1200), (1200, 1200)),
            ([sp_ch0, sp_ch1], False, (1200, 1200), (2400, 1200)),
            ([sp_ch0, sp_ch1, sp_m], False, (1200, 1200), (3600, 1200)),
            ([sp_m], True, (1200, 1200), (1200, 1600)),
            ([sp_ch0, sp_ch1, sp_m], True, (1200, 1200), (3600, 1600)),
        ):
            lay = compute_video_layout(
                1200, 1200, panels,
                resolution=ResolutionSpec(preset='original'),
                encoding=enc_hq,
                panel_spacing=0, outer_margin=0,
                has_trace=has_trace, trace_height=400 if has_trace else 0, trace_gap=0,
            )
            self.assertEqual((lay.panels[0].w, lay.panels[0].h), exp_panel)
            self.assertEqual((lay.final_w, lay.final_h), exp_final)

        # 2) Odd non-square dimensions (H=137, W=121) with 1px grid + 4 corner markers
        H, W, T = 137, 121, 3
        arr = np.zeros((T, H, W), dtype=np.uint16)
        arr[:, ::2, ::2] = 600
        # Bright 4 corner pixels + center cross
        for y, x in ((0, 0), (0, W - 1), (H - 1, 0), (H - 1, W - 1)):
            arr[:, y, x] = 1000
        arr[:, H // 2, :] = 900
        layer = self._make_layer(arr, name='488', colormap='green', clims=(0.0, 1000.0))
        ref0 = render_channels_rgb([layer], t_index=0)

        # Lossless RGB (FFV1 MKV): mod 1 -> EXACT 137x121, bit-exact max_diff == 0!
        mkv_path = self.tmp_dir / 'odd_lossless.mkv'
        st_ll = export_video_file(
            mkv_path, [layer], start_frame=0, end_frame=2, fps=10.0,
            encoding=EncodingConfig.from_preset('lossless_rgb'),
            show_timestamp=False, show_speed=False, show_scale_bar=False,
            return_stats=True,
        )
        self.assertEqual(st_ll.final_shape, (H, W))
        dec_ll = decode_video_frames_ffmpeg(mkv_path, W, H)
        self.assertEqual(dec_ll.shape, (T, H, W, 3))
        self.assertTrue(np.array_equal(dec_ll[0], ref0))
        # Verify all 4 corner markers survived at exact coordinates
        for y, x in ((0, 0), (0, W - 1), (H - 1, 0), (H - 1, W - 1)):
            self.assertGreater(int(dec_ll[0, y, x, 1]), 245)

        # Publication 4:4:4 (yuv444p): mod 1 -> EXACT 137x121 (zero padding!)
        p444 = self.tmp_dir / 'odd_444.mp4'
        st_444 = export_video_file(
            p444, [layer], start_frame=0, end_frame=2, fps=10.0,
            encoding=EncodingConfig.from_preset('publication_444'),
            show_timestamp=False, show_speed=False, show_scale_bar=False,
            return_stats=True,
        )
        self.assertEqual(st_444.final_shape, (H, W))
        self.assertEqual(st_444.pix_fmt_used, 'yuv444p')
        dec_444 = decode_video_frames_ffmpeg(p444, W, H)
        self.assertEqual(dec_444.shape, (T, H, W, 3))

        # High Quality (yuv420p): minimal mod-2 padding -> 138x122 (+1 R, +1 B, NOT mod 16!)
        p420 = self.tmp_dir / 'odd_420.mp4'
        st_420 = export_video_file(
            p420, [layer], start_frame=0, end_frame=2, fps=10.0,
            encoding=EncodingConfig.from_preset('high_quality'),
            show_timestamp=False, show_speed=False, show_scale_bar=False,
            return_stats=True,
        )
        self.assertEqual(st_420.final_shape, (H + 1, W + 1))
        dec_420 = decode_video_frames_ffmpeg(p420, W + 1, H + 1)
        self.assertEqual(dec_420.shape, (T, H + 1, W + 1, 3))
        # Valid active region [:H, :W] keeps bright center horizontal line at exact row H//2
        self.assertGreater(float(dec_420[0, H // 2, :W, 1].mean()), 190.0)

        # Fixed canvas Fit (letterbox) vs explicit Crop to Fill on 160x80 non-square source
        lay_fit = compute_video_layout(
            80, 160, [sp_m],
            resolution=ResolutionSpec(preset='custom_canvas', canvas_width=200, canvas_height=200, fit_mode='fit'),
            encoding=enc_hq,
        )
        self.assertEqual((lay_fit.panels[0].w, lay_fit.panels[0].h), (200, 100))
        self.assertEqual(lay_fit.panels[0].y, 50)
        lay_crop = compute_video_layout(
            80, 160, [sp_m],
            resolution=ResolutionSpec(preset='custom_canvas', canvas_width=200, canvas_height=200, fit_mode='crop'),
            encoding=enc_hq,
        )
        self.assertEqual((lay_crop.panels[0].w, lay_crop.panels[0].h), (200, 200))
        self.assertGreater(lay_crop.panels[0].src_crop_offset_x, 30.0)

    def test_color_fidelity_red_green_lines_weak_signal_444_vs_420_and_strict_refusal(self):
        H, W, T = 128, 128, 4
        red = np.zeros((T, H, W), dtype=np.uint16)
        grn = np.zeros((T, H, W), dtype=np.uint16)
        # Alternating 1px red/green horizontal & vertical fine lines
        red[:, 8:56:2, 8:56] = 950
        grn[:, 9:56:2, 8:56] = 950
        red[:, 8:56, 68:116:2] = 900
        grn[:, 8:56, 69:116:2] = 900
        # Grayscale step wedge (both channels) + weak fluorescence spots
        for k in range(8):
            val = int((k + 1) * 110)
            red[:, 64:92, k * 16:(k + 1) * 16] = val
            grn[:, 64:92, k * 16:(k + 1) * 16] = val
        # Weak signal zone (low intensity fluorescence)
        grn[:, 100:120, 16:48] = 45
        red[:, 100:120, 64:96] = 45

        l_r = self._make_layer(red, name='561', colormap='red', clims=(0.0, 1000.0))
        l_g = self._make_layer(grn, name='488', colormap='green', clims=(0.0, 1000.0))
        indep_ref = render_channels_rgb([l_r, l_g], t_index=0)

        # 1) Lossless RGB FFV1 MKV: strictly bit-exact vs independent float reference
        ll_path = self.tmp_dir / 'rg_lossless.mkv'
        export_video_file(
            ll_path, [l_r, l_g], start_frame=0, end_frame=T - 1, fps=10.0,
            encoding=EncodingConfig.from_preset('lossless_rgb'),
            show_timestamp=False, show_speed=False, show_scale_bar=False,
        )
        dec_ll = decode_video_frames_ffmpeg(ll_path, W, H)
        m_ll = compute_frame_quality_metrics(indep_ref, dec_ll[0])
        self.assertEqual(m_ll['max_abs_err'], 0.0)
        self.assertTrue(math.isinf(m_ll['psnr_db']))

        # 2) Publication 4:4:4 (yuv444p) vs High Quality (yuv420p) on sharp 1px R/G lines
        p420 = self.tmp_dir / 'rg_420.mp4'
        p444 = self.tmp_dir / 'rg_444.mp4'
        export_video_file(
            p420, [l_r, l_g], start_frame=0, end_frame=T - 1, fps=10.0,
            encoding=EncodingConfig(preset='high_quality', container='mp4', encoder='libx264', hw_accel='cpu',
                                    pix_fmt='yuv420p', x264_preset='veryfast', x264_crf=17),
            show_timestamp=False, show_speed=False, show_scale_bar=False,
        )
        export_video_file(
            p444, [l_r, l_g], start_frame=0, end_frame=T - 1, fps=10.0,
            encoding=EncodingConfig.from_preset('publication_444'),
            show_timestamp=False, show_speed=False, show_scale_bar=False,
        )
        m420 = compute_frame_quality_metrics(indep_ref, decode_video_frames_ffmpeg(p420, W, H)[0])
        m444 = compute_frame_quality_metrics(indep_ref, decode_video_frames_ffmpeg(p444, W, H)[0])
        self.assertGreater(m444['psnr_R'], m420['psnr_R'] + 5.0)
        self.assertGreater(m444['psnr_G'], m420['psnr_G'] + 5.0)
        self.assertGreater(m444['psnr_db'], 36.0)
        self.assertGreater(m444['ssim'], 0.96)

        # 3) Strict fidelity refusal (§6): lossless RGB to .mp4 MUST fail explicitly
        with self.assertRaises(ValueError):
            resolve_and_probe_encoder(EncodingConfig.from_preset('lossless_rgb'), 128, 128, 10.0, path_suffix='.mp4')

        # Explicit NVENC failure MUST raise RuntimeError, while Auto cleanly falls back to libx264
        def _fake_probe(enc_name, w, h, pf, fps, args):
            if enc_name == 'h264_nvenc':
                return False, 'Mock NVENC unavailable'
            return True, ''

        with patch('napari_lutify._video_export._probe_ffmpeg_encoder', side_effect=_fake_probe):
            with self.assertRaises(RuntimeError):
                resolve_and_probe_encoder(
                    EncodingConfig(encoder='h264_nvenc', hw_accel='nvenc', pix_fmt='yuv420p'),
                    128, 128, 10.0,
                )
            res_auto = resolve_and_probe_encoder(
                EncodingConfig(encoder='auto', hw_accel='auto', pix_fmt='yuv444p'),
                128, 128, 10.0,
            )
            self.assertEqual(res_auto.encoder, 'libx264')
            self.assertEqual(res_auto.pix_fmt, 'yuv444p')
            self.assertIn('NVENC', res_auto.fallback_reason)

    def test_channels_hidden_duplicate_names_invalid_id_gamma_opacity_invert_and_processed_child(self):
        from napari.utils.colormaps import Colormap
        H, W = 64, 64
        d1 = np.zeros((2, H, W), dtype=np.uint16)
        d2 = np.zeros((2, H, W), dtype=np.uint16)
        d3 = np.zeros((2, H, W), dtype=np.uint16)
        d1[:, 8:28, 8:28] = 800       # top-left
        d2[:, 36:56, 36:56] = 800     # bottom-right
        d3[:, 8:28, 36:56] = 800      # top-right (hidden)

        # Two channels BOTH named '488' + hidden third channel
        ch_a = self._make_layer(d1, name='488', colormap='green', clims=(0.0, 1000.0))
        ch_b = self._make_layer(d2, name='488', colormap='red', clims=(0.0, 1000.0))
        ch_hid = self._make_layer(d3, name='405', colormap='blue', clims=(0.0, 1000.0), visible=False)

        # Select duplicate channels strictly by unique layer_id
        f_a = render_video_frame([ch_a, ch_b, ch_hid], 0, layout_mode=f'channel_id:{id(ch_a)}',
                                 show_timestamp=False, show_scale_bar=False)
        f_b = render_video_frame([ch_a, ch_b, ch_hid], 0, layout_mode=f'channel_id:{id(ch_b)}',
                                 show_timestamp=False, show_scale_bar=False)
        self.assertGreater(int(f_a[16, 16, 1]), 180)
        self.assertEqual(int(f_a[44, 44, 0]), 0)
        self.assertGreater(int(f_b[44, 44, 0]), 180)
        self.assertEqual(int(f_b[16, 16, 1]), 0)

        # Merge skips hidden ch_hid, whereas explicit channel_id selects hidden ch_hid
        f_merge = render_video_frame([ch_a, ch_b, ch_hid], 0, layout_mode='merge',
                                     show_timestamp=False, show_scale_bar=False)
        self.assertEqual(int(f_merge[16, 44, 2]), 0)
        f_hid = render_video_frame([ch_a, ch_b, ch_hid], 0, explicit_channel_id=id(ch_hid),
                                   show_timestamp=False, show_scale_bar=False)
        self.assertGreater(int(f_hid[16, 44, 2]), 180)

        # Invalid channel ID & unknown name MUST raise ValueError (never silently fallback to ch0)
        with self.assertRaises(ValueError):
            build_video_export_snapshot([ch_a, ch_b], start_frame=0, end_frame=1, explicit_channel_id=999999999)
        with self.assertRaises(ValueError):
            build_video_export_snapshot([ch_a, ch_b], start_frame=0, end_frame=1, layout_mode='nonexistent_channel')

        # Gamma, opacity, inverted colormap, and custom Colormap match render_channels_rgb bit-for-bit
        custom_cm = Colormap([[0.0, 0.0, 0.0, 1.0], [0.2, 0.8, 1.0, 1.0]], name='custom_cyan')
        inv_cm = Colormap([[0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], name='green_inv')
        l_g = self._make_layer(d1, name='488', colormap=inv_cm, gamma=0.6, opacity=0.7, clims=(0.0, 1000.0))
        l_c = self._make_layer(d2, name='Custom', colormap=custom_cm, gamma=1.6, opacity=0.85, clims=(0.0, 1000.0))
        snap_cm = build_video_export_snapshot(
            [l_g, l_c], start_frame=0, end_frame=0,
            encoding=EncodingConfig.from_preset('lossless_rgb'),
            show_timestamp=False, show_speed=False, show_scale_bar=False,
        )
        out_cm = render_single_preview_frame(snap_cm, 0)
        ref_cm = render_channels_rgb([l_g, l_c], t_index=0)
        self.assertTrue(np.array_equal(out_cm, ref_cm))

        # Processed child layer MUST NOT bypass processing to raw ND2
        proc_layer = self._make_layer(
            da.from_array(d1, chunks=(1, H, W)), name='488 - Gaussian Blur',
            metadata={'napari_lutify_child_image': True, 'napari_lutify_document_path': 'fake.nd2', 'channel_index': 0},
        )
        snap_proc = build_video_export_snapshot([proc_layer], start_frame=0, end_frame=0)
        self.assertFalse(snap_proc.channels[0].is_raw_nd2)

    def test_roi_and_scale_bar_accuracy_crop_scale_tiled_anisotropic_and_missing_calibration(self):
        H, W = 200, 240
        # Anisotropic pixel sizes: py_um=0.5, px_um=0.25 -> horizontal 10 µm bar = 40.0 px at 1:1!
        arr = np.zeros((2, H, W), dtype=np.uint16)
        arr[:, 60:120, 80:160] = 900
        layer = self._make_layer(arr, name='488', colormap='green', scale=(1.0, 0.5, 0.25), clims=(0.0, 1000.0))

        # Fixed 10 µm pure-bar Publication scale bar (no text, solid white bar -> exact pixel width measurable!)
        cfg = OverlayConfig()
        cfg.scale_bar.style = 'publication'
        cfg.scale_bar.show_label = False
        cfg.scale_bar.length_mode = 'fixed'
        cfg.scale_bar.fixed_length = 10.0
        cfg.scale_bar.fixed_unit = 'µm'
        cfg.scale_bar.bar_thickness = 4.0
        cfg.scale_bar.color_mode = 'white'
        cfg.scale_bar.outline_enabled = False
        cfg.scale_bar.shadow_enabled = False
        cfg.scale_bar.bg_enabled = False
        cfg.scale_bar.position = 'bottom_right'

        # Verify theoretical bar length within <= 1 output pixel across 1:1, 50%, 200%, and cropped!
        for name, crop, res, exp_bar_px in (
            ('full_1x', None, ResolutionSpec(preset='original'), 40.0),
            ('scale_50', None, ResolutionSpec(preset='50%', scale_factor=0.5), 20.0),
            ('scale_200', None, ResolutionSpec(preset='200%', scale_factor=2.0), 80.0),
            ('cropped_1x', CropRegion('selected_region', 40, 160, 60, 200), ResolutionSpec(preset='original'), 40.0),
        ):
            snap = build_video_export_snapshot(
                [layer], start_frame=0, end_frame=0, crop=crop, resolution=res,
                show_timestamp=False, show_speed=False, show_scale_bar=True,
                overlay_config=cfg, match_viewer=True,
            )
            frame = render_single_preview_frame(snap, 0)
            # Measure white bar pixels (R>220, G>220, B>220) in bottom half of frame
            white_mask = (frame[:, :, 0] > 220) & (frame[:, :, 1] > 220) & (frame[:, :, 2] > 220)
            ys, xs = np.where(white_mask)
            self.assertGreater(len(xs), 10, f'No scale bar drawn in {name}')
            measured_w = float(xs.max() - xs.min() + 1)
            self.assertLessEqual(abs(measured_w - exp_bar_px), 1.0,
                                 f'{name}: measured {measured_w} px vs theoretical {exp_bar_px} px')

        # ROI contour alignment under Selected Region crop
        roi_model = ROIManagerModel()
        roi = roi_model.add_roi(
            name='Box', color='#FF0000',
            points=np.array([[60, 80], [60, 159], [119, 159], [119, 80]], float),
            image_shape=(H, W),
        )
        crop_roi = crop_from_roi_bounds(roi, H, W)
        self.assertEqual((crop_roi.y0, crop_roi.x0), (60, 80))
        frame_roi = render_video_frame(
            [layer], 0, crop=crop_roi, rois=[roi], show_rois=True,
            show_timestamp=False, show_scale_bar=False,
        )
        # Red ROI border appears right along top edge of cropped panel (y=0..2)
        self.assertGreater(int(frame_roi[:3, :, 0].max()), 150)

        # Missing pixel calibration disables physical scale bar & warns; pixel unit ('px') allows pixel bar
        uncal = self._make_layer(arr, name='488', scale=(1.0, 1.0, 1.0), units=('pixel', 'pixel', 'pixel'))
        snap_uncal = build_video_export_snapshot(
            [uncal], start_frame=0, end_frame=0, show_timestamp=False, show_scale_bar=True,
            overlay_config=cfg, match_viewer=True,
        )
        self.assertTrue(bool(snap_uncal.calibration_warning))
        frame_uncal = render_single_preview_frame(snap_uncal, 0)
        white_uncal = (frame_uncal[:, :, 0] > 220) & (frame_uncal[:, :, 1] > 220) & (frame_uncal[:, :, 2] > 220)
        self.assertEqual(int(white_uncal.sum()), 0)

        cfg_px = cfg.clone()
        cfg_px.scale_bar.unit_mode = 'px'
        cfg_px.scale_bar.fixed_unit = 'px'
        cfg_px.scale_bar.fixed_length = 30.0
        snap_px = build_video_export_snapshot(
            [uncal], start_frame=0, end_frame=0, show_timestamp=False, show_scale_bar=True,
            overlay_config=cfg_px, match_viewer=True,
        )
        frame_px = render_single_preview_frame(snap_px, 0)
        white_px = (frame_px[:, :, 0] > 220) & (frame_px[:, :, 1] > 220) & (frame_px[:, :, 2] > 220)
        self.assertGreater(int(white_px.sum()), 40)

    def test_frame_order_step_nonzero_start_uneven_timestamps_partial_trace_missing_time_and_gif_duration(self):
        from PIL import Image as PILImage
        T, H, W = 12, 80, 96
        arr = np.zeros((T, H, W), dtype=np.uint16)
        for t in range(T):
            # Unique spatial bar at row t*5 encodes exact source frame number!
            arr[t, t * 5:t * 5 + 3, 10:86] = 1000

        # 1) Non-zero start_frame=2, end_frame=10, step=2 -> 5 exact frames [2, 4, 6, 8, 10]
        uneven_ts = [0.0, 0.05, 0.25, 0.30, 0.35, 0.80, 0.85, 0.90, 1.50, 1.55, 1.60, 2.10]
        layer_ts = self._make_layer(
            arr, name='488', colormap='green', clims=(0.0, 1000.0),
            scale=(0.1, 0.25, 0.25), units=('second', 'micrometer', 'micrometer'),
            metadata={'napari_lutify_timestamps_s': uneven_ts},
        )
        snap = build_video_export_snapshot(
            [layer_ts], start_frame=2, end_frame=10, step=2, fps=10.0,
            show_timestamp=True, show_speed=True, show_scale_bar=False,
        )
        self.assertEqual(snap.frame_indices, (2, 4, 6, 8, 10))
        self.assertTrue(snap.is_uneven_time)
        self.assertIn('avg', snap.speed_label)

        mp4_path = self.tmp_dir / 'stepped.mp4'
        run_video_export_snapshot(mp4_path, snap)
        dec = decode_video_frames_ffmpeg(mp4_path, W, H)
        self.assertEqual(dec.shape[0], 5)
        for out_i, src_f in enumerate((2, 4, 6, 8, 10)):
            # Brightest row in green channel must correspond to src_f * 5!
            row_means = dec[out_i, :, 10:86, 1].mean(axis=1)
            peak_row = int(np.argmax(row_means))
            self.assertIn(peak_row, range(src_f * 5, src_f * 5 + 3))

        # 2) Partial trace coverage (frames 3..8 only) + Full & Progressive modes
        partial_trace = {
            'frames': np.arange(3, 9),
            'times': np.array(uneven_ts[3:9], dtype=float),
            'time_unit': 's',
            'ylabel': 'F/F₀',
            'series': [{'label': 'Cell 1', 'color': '#69E696', 'raw': np.linspace(1.0, 2.0, 6), 'smoothed': None}],
            'events': [ExperimentalEvent('e1', 'ATP', 0.35, 0.85, '#FACC15')],
        }
        for mode in ('full', 'progressive'):
            snap_tr = build_video_export_snapshot(
                [layer_ts], start_frame=0, end_frame=11, step=1, fps=10.0,
                trace_snapshot=partial_trace, trace_mode=mode, trace_height=200,
                show_timestamp=False, show_scale_bar=False,
            )
            f_out = render_single_preview_frame(snap_tr, 0)    # out of trace range!
            f_in1 = render_single_preview_frame(snap_tr, 4)    # inside trace range
            f_in2 = render_single_preview_frame(snap_tr, 7)    # later inside trace range
            tx, ty, tw, th = snap_tr.layout.trace_rect
            # Detect pure red cursor pixels (239, 68, 68) inside trace area
            def _cursor_xs(frame):
                sub = frame[ty:ty + th, tx:tx + tw]
                mask = (sub[:, :, 0] > 220) & (sub[:, :, 1] < 90) & (sub[:, :, 2] < 90)
                return np.where(mask)[1]
            self.assertEqual(len(_cursor_xs(f_out)), 0, f'{mode}: out-of-range frame must hide cursor')
            xs1, xs2 = _cursor_xs(f_in1), _cursor_xs(f_in2)
            self.assertGreater(len(xs1), 20)
            self.assertGreater(len(xs2), 20)
            self.assertGreater(float(xs2.mean()), float(xs1.mean()))

        # 3) Missing time basis hides physical time & playback speed
        layer_notime = self._make_layer(
            arr, name='488', scale=(1.0, 0.25, 0.25), units=('pixel', 'micrometer', 'micrometer'),
        )
        snap_nt = build_video_export_snapshot(
            [layer_notime], start_frame=0, end_frame=3, fps=10.0,
            show_timestamp=True, show_speed=True, show_frame_counter=False, show_scale_bar=False,
        )
        self.assertNotEqual(snap_nt.time_unit, 's')
        self.assertEqual(snap_nt.speed_label, '')
        f_nt_ts = render_single_preview_frame(snap_nt, 0)
        snap_nt_off = build_video_export_snapshot(
            [layer_notime], start_frame=0, end_frame=3, fps=10.0,
            show_timestamp=False, show_speed=False, show_frame_counter=False, show_scale_bar=False,
        )
        f_nt_off = render_single_preview_frame(snap_nt_off, 0)
        self.assertTrue(np.array_equal(f_nt_ts, f_nt_off))

        # 4) Streaming GIF exact frame count & total duration round-trip (6 frames @ 10 fps = 600 ms)
        gif_path = self.tmp_dir / 'exact_dur.gif'
        ok = export_video_file(
            gif_path, [layer_ts], start_frame=0, end_frame=5, step=1, fps=10.0,
            show_timestamp=False, show_scale_bar=False,
        )
        self.assertTrue(ok)
        with PILImage.open(gif_path) as gim:
            n_g = getattr(gim, 'n_frames', 1)
            self.assertEqual(n_g, 6)
            durs = []
            for gi in range(n_g):
                gim.seek(gi)
                durs.append(int(gim.info.get('duration', 0)))
            self.assertEqual(sum(durs), 600)

    def test_stability_cancellation_disk_error_nonblocking_gui_test_export_and_batch(self):
        import threading
        T, H, W = 16, 80, 96
        arr = np.zeros((T, H, W), dtype=np.uint16)
        for t in range(T):
            arr[t, 20:60, 20 + t * 2:40 + t * 2] = 900
        l1 = self._make_layer(arr, name='488', colormap='green', scale=(0.2, 0.25, 0.25),
                              units=('second', 'micrometer', 'micrometer'), clims=(0.0, 1000.0))
        l2 = self._make_layer(arr // 2, name='561', colormap='red', scale=(0.2, 0.25, 0.25),
                              units=('second', 'micrometer', 'micrometer'), clims=(0.0, 1000.0))

        # 1) Pre-existing file stays intact & zero temp files / orphan threads on cancel
        existing = self.tmp_dir / 'keep_me.mp4'
        existing.write_bytes(b'ORIGINAL_INTACT_BYTES')
        snap = build_video_export_snapshot([l1, l2], start_frame=0, end_frame=T - 1, fps=10.0)
        st_c = run_video_export_snapshot(existing, snap, progress_cb=lambda d, _t, _s: d < 2)
        self.assertTrue(st_c.cancelled)
        self.assertEqual(existing.read_bytes(), b'ORIGINAL_INTACT_BYTES')
        self.assertEqual(list(self.tmp_dir.glob('*.tmp*')), [])
        alive = [th.name for th in threading.enumerate() if th.name.startswith('lutify-video-')]
        self.assertEqual(alive, [])

        # 2) Simulated write failure cleans up temp file & preserves existing target
        with patch('napari_lutify._video_export._FFmpegPipeWriter.write_frame', side_effect=OSError('No space left on device')):
            with self.assertRaises(OSError):
                run_video_export_snapshot(existing, snap)
        self.assertEqual(existing.read_bytes(), b'ORIGINAL_INTACT_BYTES')
        self.assertEqual(list(self.tmp_dir.glob('*.tmp*')), [])

        # 3) Live GUI test: VideoExportDialog preview 100%/200%, non-blocking export, Test Export, Batch Export
        v = Viewer(show_welcome_screen=False)
        try:
            _, b = v.window.add_plugin_dock_widget(PLUGIN_NAME)
            QTest.qWait(140)
            p1 = self.tmp_dir / 'file_a.ome.tif'
            p2 = self.tmp_dir / 'file_b.ome.tif'
            stack = np.stack([arr[:8], arr[:8] // 2], axis=1)
            for p in (p1, p2):
                tifffile.imwrite(
                    p, stack, ome=True, photometric='minisblack',
                    metadata={
                        'axes': 'TCYX', 'PhysicalSizeX': 0.25, 'PhysicalSizeY': 0.25,
                        'TimeIncrement': 0.2, 'TimeIncrementUnit': 's',
                        'Channel': {'Name': ['488', '561']},
                    },
                )
            b.open_paths([str(p1), str(p2)])
            QTest.qWait(160)

            open_groups = [
                {'name': g.name, 'layers': list(g.scene.images), 'rois': [], 'n_frames': 8}
                for g in b._groups.values()
            ]
            dlg = VideoExportDialog(
                b._scene.images, viewer=v, overlay_config=b.overlay_config,
                open_groups=open_groups, is_dark=True, parent=b,
            )
            dlg.show()
            QTest.qWait(120)
            # Default is Original (1:1)
            self.assertEqual(dlg.res_combo.currentData(), 'original')
            self.assertEqual((dlg._last_snapshot.layout.final_w, dlg._last_snapshot.layout.final_h), (W, H))

            # Preview zoom 100% -> exact 1:1 output pixels; 200% -> exact 2x pixels!
            dlg.zoom_buttons['100%'].click()
            QTest.qWait(40)
            self.assertEqual((dlg.preview_label.pixmap().width(), dlg.preview_label.pixmap().height()), (W, H))
            dlg.zoom_buttons['200%'].click()
            QTest.qWait(40)
            self.assertEqual((dlg.preview_label.pixmap().width(), dlg.preview_label.pixmap().height()), (W * 2, H * 2))

            # Current View camera crop maps zoomed viewer viewport back to data pixel bounds
            (v.scene.camera if getattr(v, 'scene', None) is not None else v.camera).zoom = 12.0
            QTest.qWait(40)
            cv_crop = crop_from_viewer_camera(v, b._scene.images[0])
            self.assertEqual(cv_crop.mode, 'current_view')
            self.assertLessEqual(cv_crop.width, W)
            self.assertLessEqual(cv_crop.height, H)
            self.assertGreater(cv_crop.width, 0)
            self.assertGreater(cv_crop.height, 0)

            # Source read failure (e.g. closed/unmounted source) cleans up temp file & preserves existing target
            broken_snap = build_video_export_snapshot([l1], start_frame=0, end_frame=4, fps=10.0)
            with patch('napari_lutify._video_export._SequentialFrameReader.read_frame_planes',
                       side_effect=OSError('Source file closed or unreadable')):
                with self.assertRaises(OSError):
                    run_video_export_snapshot(existing, broken_snap)
            self.assertEqual(existing.read_bytes(), b'ORIGINAL_INTACT_BYTES')
            self.assertEqual(list(self.tmp_dir.glob('*.tmp*')), [])

            # Non-blocking background export via GUI
            gui_out = self.tmp_dir / 'gui_bg.mp4'
            dlg.start_export_to_path(gui_out)
            for _ in range(160):
                QTest.qWait(30)
                if dlg._worker_thread is None and dlg._last_export_stats is not None:
                    break
            self.assertIsNotNone(dlg._last_export_stats)
            self.assertFalse(dlg._last_export_stats.cancelled)
            self.assertTrue(gui_out.is_file())
            self.assertEqual(decode_video_frames_ffmpeg(gui_out, W, H).shape[0], 8)

            # Test Export real encode+decode side-by-side comparison dialog
            dlg._run_test_export()
            for _ in range(160):
                QTest.qWait(30)
                if dlg._test_dialog is not None:
                    break
            self.assertIsNotNone(dlg._test_dialog)
            self.assertIn('PSNR', dlg._test_dialog.metrics_lbl.text())
            dlg._test_dialog.close()

            # Batch Video Export across both open files
            batch_dir = self.tmp_dir / 'batch_videos'
            bdlg = BatchVideoExportDialog(
                open_groups,
                lambda grp: dlg.build_snapshot(
                    layers=grp['layers'], start_frame=0, end_frame=grp['n_frames'] - 1,
                    crop_override=CropRegion('full', 0, H, 0, W),
                ),
                container='mp4', is_dark=True, parent=dlg,
            )
            bdlg.set_output_dir(batch_dir)
            bdlg._start_batch()
            for _ in range(200):
                QTest.qWait(30)
                if bdlg._thread is None and len(bdlg.last_report) == 2:
                    break
            self.assertEqual(len(bdlg.last_report), 2)
            self.assertTrue(all(r['ok'] for r in bdlg.last_report))
            self.assertTrue((batch_dir / 'file_a.mp4').is_file())
            self.assertTrue((batch_dir / 'file_b.mp4').is_file())
            bdlg.close()
            dlg.close()
        finally:
            v.close()
            QTest.qWait(60)


if __name__ == '__main__':
    unittest.main(verbosity=2)
