"""Comprehensive regression tests for static figure & 1:1 montage export (P0-1..P0-4, P1-1..P1-3, P2)."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image as PILImage
import tifffile
from napari import Viewer
from napari.layers import Image
from napari.layers._source import layer_source
from qtpy.QtTest import QTest
from napari_lutify._reader import PLUGIN_NAME

from napari_lutify._display_tools import PinnedInset, map_single_channel_float as _real_map_single_channel_float
from napari_lutify._export import (
    BUILTIN_MONTAGE_PRESETS,
    CalibrationMissingError,
    ChannelRenderCache,
    FigureExportDialog,
    FigurePanelSpec,
    MergeCompatibilityError,
    MontagePreset,
    ScaleBarRangeError,
    compose_publication_figure,
    load_montage_presets,
    preset_needs_channel_confirmation,
    render_publication_montage_rgb,
    save_montage_outputs,
    save_publication_figure,
    save_montage_preset,
    validate_merge_compatibility,
)
from napari_lutify._overlay_style import BUILTIN_PRESETS, OverlayConfig
from napari_lutify._widget import NapariLutify


def _make_layer(
    data: np.ndarray,
    *,
    name: str,
    colormap: str = 'gray',
    contrast_limits: tuple[float, float] | None = None,
    gamma: float = 1.0,
    opacity: float = 1.0,
    scale: tuple[float, ...] | None = None,
    translate: tuple[float, ...] | None = None,
    units: tuple[str, ...] | None = None,
    axis_labels: tuple[str, ...] | None = None,
    metadata: dict | None = None,
) -> Image:
    kwargs: dict = {
        'name': name,
        'colormap': colormap,
        'gamma': gamma,
        'opacity': opacity,
        'blending': 'additive',
    }
    if contrast_limits is not None:
        kwargs['contrast_limits'] = contrast_limits
    if scale is not None:
        kwargs['scale'] = scale
    if translate is not None:
        kwargs['translate'] = translate
    if units is not None:
        kwargs['units'] = units
    if axis_labels is not None:
        kwargs['axis_labels'] = axis_labels
    if metadata is not None:
        kwargs['metadata'] = dict(metadata)
    return Image(data, **kwargs)


class FigureExportAuditRegressionTests(unittest.TestCase):
    """Automated acceptance tests reproducing every finding in the f9566a6 review report."""

    def test_p0_1_multiaxis_ptzyx_exports_exact_selected_position_t_z_and_inset(self):
        # P, T, Z, Y, X = (2, 2, 2, 48, 48)
        arr_ch0 = np.zeros((2, 2, 2, 48, 48), dtype=np.uint8)
        arr_ch1 = np.zeros((2, 2, 2, 48, 48), dtype=np.uint8)
        for p in range(2):
            for t in range(2):
                for z in range(2):
                    arr_ch0[p, t, z] = (10 if p == 0 else 200) + t * 5 + z * 3
                    arr_ch1[p, t, z] = (20 if p == 0 else 180) + t * 4 + z * 2

        viewer = Viewer(show=True)
        self.addCleanup(viewer.close)
        _dock, browser = viewer.window.add_plugin_dock_widget(PLUGIN_NAME)
        QTest.qWait(160)

        with TemporaryDirectory() as tmp:
            fake_path = str(Path(tmp) / 'ptzyx_sample.ome.tif')
            with layer_source(path=fake_path):
                l0 = viewer.add_image(
                    arr_ch0,
                    name='Ch0',
                    colormap='gray',
                    contrast_limits=(0, 255),
                    scale=(1.0, 1.0, 1.0, 0.25, 0.25),
                    units=('pixel', 'second', 'micrometer', 'micrometer', 'micrometer'),
                    axis_labels=('P', 'T', 'Z', 'Y', 'X'),
                    blending='additive',
                )
                l1 = viewer.add_image(
                    arr_ch1,
                    name='Ch1',
                    colormap='green',
                    contrast_limits=(0, 255),
                    scale=(1.0, 1.0, 1.0, 0.25, 0.25),
                    units=('pixel', 'second', 'micrometer', 'micrometer', 'micrometer'),
                    axis_labels=('P', 'T', 'Z', 'Y', 'X'),
                    blending='additive',
                )
            QTest.qWait(120)
            inset = PinnedInset(name='Zoom1', center_yx=(24.0, 24.0), radius_px=10.0, zoom_factor=2.0)

            # Select P=1, T=1, Z=1 -> ch0=208, ch1=186
            viewer.dims.current_step = (1, 1, 1, 0, 0)
            QTest.qWait(40)
            snap1 = browser._current_axis_snapshot()
            self.assertEqual(snap1['axis_indices'].get('p'), 1)
            self.assertEqual(snap1['axis_indices'].get('t'), 1)
            self.assertEqual(snap1['axis_indices'].get('z'), 1)

            dlg1 = FigureExportDialog(
                [l0, l1],
                insets=[inset],
                current_t=snap1['t_val'],
                current_z=snap1['z_val'],
                axis_indices=snap1['axis_indices'],
                layer_steps=snap1['layer_steps'],
                dims=snap1['dims'],
                overlay_config=BUILTIN_PRESETS['Lutify Default'].clone(),
            )
            self.addCleanup(dlg1.close)
            dlg1.show_insets_cb.setChecked(True)
            dlg1.show_scale_cb.setChecked(False)
            dlg1.show_labels_cb.setChecked(False)
            dlg1.letters_combo.setCurrentIndex(0)

            fig1 = dlg1._build_figure(dpi=96)
            p0_rgb = np.asarray(fig1.axes[0].images[0].get_array())
            p1_rgb = np.asarray(fig1.axes[1].images[0].get_array())
            pm_rgb = np.asarray(fig1.axes[2].images[0].get_array())
            pin_rgb = np.asarray(fig1.axes[3].images[0].get_array())
            self.assertEqual(tuple(int(v) for v in p0_rgb[24, 24]), (208, 208, 208))
            self.assertEqual(tuple(int(v) for v in p1_rgb[24, 24]), (0, 186, 0))
            self.assertEqual(tuple(int(v) for v in pm_rgb[24, 24]), (208, 255, 208))
            self.assertEqual(tuple(int(v) for v in pin_rgb[10, 10]), (208, 255, 208))

            # 1:1 montage must also return exact P=1, T=1, Z=1
            rgb1, _lay1, _m1 = dlg1._build_montage_rgb()
            self.assertEqual(tuple(int(v) for v in rgb1[24, 24]), (208, 208, 208))

            # Switch to P=0, T=0, Z=0 -> ch0=10, ch1=20
            viewer.dims.current_step = (0, 0, 0, 0, 0)
            QTest.qWait(40)
            snap0 = browser._current_axis_snapshot()
            self.assertEqual(snap0['axis_indices'].get('p'), 0)
            specs = [
                FigurePanelSpec(kind='channel', panel_id='c0', source_name='Ch0', label='Ch0', layer=l0),
                FigurePanelSpec(kind='merge', panel_id='merge', source_name='Merge', label='Merge'),
            ]
            rgb0, _lay0, _m0 = render_publication_montage_rgb(
                [l0, l1],
                panel_specs=specs,
                merge_layers=[l0, l1],
                t_index=snap0['t_val'],
                z_index=snap0['z_val'],
                axis_indices=snap0['axis_indices'],
                layer_steps=snap0['layer_steps'],
                dims=snap0['dims'],
                show_labels=False,
                show_scale_bar=False,
                panel_letters='none',
            )
            self.assertEqual(tuple(int(v) for v in rgb0[24, 24]), (10, 10, 10))

            # Unresolved non-singleton P axis prompts an inline selector in FigureExportDialog
            dlg_unres = FigureExportDialog([l0], current_t=0, current_z=0)
            self.addCleanup(dlg_unres.close)
            p_key = next((k for k in dlg_unres._unresolved_axis_spins if k.lower() == 'p'), None)
            self.assertIsNotNone(p_key)
            dlg_unres.show_scale_cb.setChecked(False)
            dlg_unres.show_labels_cb.setChecked(False)
            dlg_unres.letters_combo.setCurrentIndex(0)
            dlg_unres._unresolved_axis_spins[p_key].setValue(1)
            rgb_sel, _lay_s, _m_s = dlg_unres._build_montage_rgb()
            self.assertEqual(tuple(int(v) for v in rgb_sel[24, 24]), (200, 200, 200))

    def test_p0_2_anisotropic_vertical_scale_bar_fixed_overflow_and_missing_calibration(self):
        # 256 x 256, X = 0.25 um/px, Y = 0.50 um/px
        img_aniso = np.zeros((256, 256), dtype=np.uint8)
        layer = _make_layer(
            img_aniso,
            name='Aniso',
            colormap='gray',
            contrast_limits=(0, 255),
            scale=(0.50, 0.25),
            units=('micrometer', 'micrometer'),
            axis_labels=('Y', 'X'),
        )
        spec = [FigurePanelSpec(kind='channel', panel_id='c0', source_name='Aniso', label='Aniso', layer=layer)]

        # 1) Vertical 20 um MUST span 40.0 original image pixels (20 / 0.50), NOT 80!
        fig_v = compose_publication_figure(
            [layer],
            panel_specs=spec,
            rows=1,
            cols=1,
            show_labels=False,
            panel_letters='none',
            show_scale_bar=True,
            scale_bar_um=20.0,
            scale_bar_unit='µm',
            scale_bar_orientation='vertical',
            match_viewer=False,
        )
        ax_v = fig_v.axes[0]
        self.assertTrue(ax_v.lines)
        line_v = ax_v.lines[0]
        xs_v = line_v.get_xdata()
        ys_v = line_v.get_ydata()
        self.assertAlmostEqual(abs(float(xs_v[1]) - float(xs_v[0])), 0.0, places=4)
        self.assertAlmostEqual(abs(float(ys_v[1]) - float(ys_v[0])), 40.0, places=3)
        texts_v = [t.get_text() for t in ax_v.texts]
        self.assertIn('20 µm', texts_v)

        # Horizontal 20 um MUST span 80.0 original image pixels (20 / 0.25)
        fig_h = compose_publication_figure(
            [layer],
            panel_specs=spec,
            rows=1,
            cols=1,
            show_labels=False,
            panel_letters='none',
            show_scale_bar=True,
            scale_bar_um=20.0,
            scale_bar_unit='µm',
            scale_bar_orientation='horizontal',
            match_viewer=False,
        )
        line_h = fig_h.axes[0].lines[0]
        self.assertAlmostEqual(abs(float(line_h.get_xdata()[1]) - float(line_h.get_xdata()[0])), 80.0, places=3)
        self.assertIn('20 µm', [t.get_text() for t in fig_h.axes[0].texts])

        # 1:1 QPainter vertical 20 um bar MUST also be exact 40.0 px (verify metadata AND rendered pixels!)
        rgb_v, _lay_v, meta_v = render_publication_montage_rgb(
            [layer],
            panel_specs=spec,
            rows=1,
            cols=1,
            show_labels=False,
            panel_letters='none',
            show_scale_bar=True,
            scale_bar_length=20.0,
            scale_bar_unit='µm',
            scale_bar_orientation='vertical',
            match_viewer=False,
        )
        self.assertEqual(len(meta_v['scale_bars']), 1)
        self.assertAlmostEqual(meta_v['scale_bars'][0]['bar_px'], 40.0, places=3)
        self.assertEqual(meta_v['scale_bars'][0]['full_label'], '20 µm')
        # Verify painted vertical bar column height on black canvas is ~40 px (within +/- 2 px anti-aliasing)
        col_bright_rows = np.sum(rgb_v[:, :, 0] > 180, axis=0)
        self.assertAlmostEqual(int(col_bright_rows.max()), 40, delta=2)

        # 2) Fixed 1000 um on 64 um FOV width MUST raise ScaleBarRangeError (never silently compress!)
        with self.assertRaises(ScaleBarRangeError) as ctx:
            compose_publication_figure(
                [layer],
                panel_specs=spec,
                rows=1,
                cols=1,
                show_scale_bar=True,
                scale_bar_um=1000.0,
                scale_bar_unit='µm',
                scale_bar_orientation='horizontal',
                match_viewer=False,
                strict_scale_bar=True,
            )
        self.assertGreater(ctx.exception.max_value, 50.0)
        self.assertLess(ctx.exception.max_value, 64.0)

        with self.assertRaises(ScaleBarRangeError):
            render_publication_montage_rgb(
                [layer],
                panel_specs=spec,
                rows=1,
                cols=1,
                show_scale_bar=True,
                scale_bar_length=1000.0,
                scale_bar_unit='µm',
                scale_bar_orientation='horizontal',
                match_viewer=False,
                strict_scale_bar=True,
            )

        # Dialog validation blocks export when fixed scale bar overflows and unblocks when shortened/auto
        dlg = FigureExportDialog([layer])
        self.addCleanup(dlg.close)
        dlg.show_scale_cb.setChecked(True)
        dlg.scale_spin.setValue(1000.0)
        self.assertFalse(dlg.export_btn.isEnabled())
        self.assertFalse(dlg.quick_export_btn.isEnabled())
        self.assertIn('valid range', dlg.validation_label.text().lower())
        dlg.scale_spin.setValue(20.0)
        self.assertTrue(dlg.export_btn.isEnabled())

        # 3) Auto mode consistency: line data length * um_per_px matches displayed value & unit
        fig_auto = compose_publication_figure(
            [layer],
            panel_specs=spec,
            rows=1,
            cols=1,
            show_labels=False,
            panel_letters='none',
            show_scale_bar=True,
            scale_bar_um=0.0,
            scale_bar_unit='µm',
            scale_bar_orientation='horizontal',
            match_viewer=False,
        )
        auto_line = fig_auto.axes[0].lines[0]
        auto_px = abs(float(auto_line.get_xdata()[1]) - float(auto_line.get_xdata()[0]))
        auto_lbl = fig_auto.axes[0].texts[0].get_text()
        val_txt, unit_txt = auto_lbl.split()
        unit_scale = {'nm': 1e-3, 'µm': 1.0, 'mm': 1e3}[unit_txt]
        self.assertAlmostEqual(auto_px * 0.25, float(val_txt) * unit_scale, places=3)

        # 4) Uncalibrated image blocks um scale bar, allows manual calibration, px mode, or disabling bar
        uncal = _make_layer(
            img_aniso,
            name='Uncal',
            colormap='gray',
            contrast_limits=(0, 255),
            scale=(1.0, 1.0),
            units=('pixel', 'pixel'),
            axis_labels=('Y', 'X'),
        )
        uncal_spec = [FigurePanelSpec(kind='channel', panel_id='u0', source_name='Uncal', label='Uncal', layer=uncal)]
        with self.assertRaises(CalibrationMissingError):
            compose_publication_figure(
                [uncal], panel_specs=uncal_spec, rows=1, cols=1,
                show_scale_bar=True, scale_bar_um=20.0, scale_bar_unit='µm', match_viewer=False,
            )

        # Switching unit to 'px' works with exact original pixel span (50.0 px)
        fig_px = compose_publication_figure(
            [uncal], panel_specs=uncal_spec, rows=1, cols=1,
            show_labels=False, panel_letters='none',
            show_scale_bar=True, scale_bar_um=50.0, scale_bar_unit='px', match_viewer=False,
        )
        px_line = fig_px.axes[0].lines[0]
        self.assertAlmostEqual(abs(float(px_line.get_xdata()[1]) - float(px_line.get_xdata()[0])), 50.0, places=3)
        self.assertIn('50 px', [t.get_text() for t in fig_px.axes[0].texts])

        dlg_u = FigureExportDialog([uncal])
        self.addCleanup(dlg_u.close)
        dlg_u.show_scale_cb.setChecked(True)
        dlg_u.scale_unit_combo.setCurrentText('µm')
        self.assertFalse(dlg_u.export_btn.isEnabled())
        # Enter manual calibration -> unblocks
        dlg_u.manual_px_x_spin.setValue(0.25)
        dlg_u.manual_px_y_spin.setValue(0.50)
        dlg_u.scale_spin.setValue(10.0)
        self.assertTrue(dlg_u.export_btn.isEnabled())

    def test_p0_3_merge_compatibility_shape_mismatch_and_spatial_translate_conflict(self):
        green_64 = _make_layer(
            np.full((64, 64), 255, dtype=np.uint8),
            name='Green64',
            colormap='green',
            contrast_limits=(0, 255),
            scale=(0.25, 0.25),
            units=('micrometer', 'micrometer'),
        )
        blue_32 = _make_layer(
            np.full((32, 32), 255, dtype=np.uint8),
            name='Blue32',
            colormap='blue',
            contrast_limits=(0, 255),
            scale=(0.25, 0.25),
            units=('micrometer', 'micrometer'),
        )

        # Both channel orders MUST refuse Merge instead of silently dropping either channel
        for ordered in ([green_64, blue_32], [blue_32, green_64]):
            self.assertTrue(validate_merge_compatibility(ordered))
            specs = [
                FigurePanelSpec(kind='channel', panel_id=f'c{i}', source_name=l.name, label=l.name, layer=l)
                for i, l in enumerate(ordered)
            ] + [FigurePanelSpec(kind='merge', panel_id='merge', source_name='Merge', label='Merge')]
            with self.assertRaises(MergeCompatibilityError):
                compose_publication_figure(
                    ordered, panel_specs=specs, merge_layers=ordered, rows=1, cols=3,
                    show_scale_bar=False, match_viewer=False,
                )
            with self.assertRaises(MergeCompatibilityError):
                render_publication_montage_rgb(
                    ordered, panel_specs=specs, merge_layers=ordered, rows=1, cols=3,
                    show_scale_bar=False, match_viewer=False,
                )

        # Dialog pauses Merge export on mismatch, but allows exporting individual channels once Merge is unchecked
        dlg = FigureExportDialog([green_64, blue_32])
        self.addCleanup(dlg.close)
        dlg.show_scale_cb.setChecked(False)
        self.assertFalse(dlg.export_btn.isEnabled())
        self.assertIn('incompatible', dlg.validation_label.text().lower())
        dlg.set_panel_visible(2, False)  # uncheck Merge panel
        self.assertTrue(dlg.export_btn.isEnabled())
        fig_singles = dlg._build_figure(dpi=96)
        self.assertEqual(len(fig_singles.axes), 2)
        self.assertEqual(np.asarray(fig_singles.axes[0].images[0].get_array()).shape[:2], (64, 64))
        self.assertEqual(np.asarray(fig_singles.axes[1].images[0].get_array()).shape[:2], (32, 32))

        # Same shape (64x64) but shifted translate MUST also be flagged as incompatible
        shifted_64 = _make_layer(
            np.full((64, 64), 255, dtype=np.uint8),
            name='Shifted64',
            colormap='red',
            contrast_limits=(0, 255),
            scale=(0.25, 0.25),
            translate=(5.0, 0.0),
            units=('micrometer', 'micrometer'),
        )
        conflicts_t = validate_merge_compatibility([green_64, shifted_64])
        self.assertTrue(any('origin' in c.lower() or 'translate' in c.lower() or 'transform' in c.lower() for c in conflicts_t))
        with self.assertRaises(MergeCompatibilityError):
            render_publication_montage_rgb(
                [green_64, shifted_64],
                panel_specs=[FigurePanelSpec(kind='merge', panel_id='merge', source_name='Merge', label='Merge')],
                merge_layers=[green_64, shifted_64],
                show_scale_bar=False,
            )

        # Same shape (64x64) but differing calibration MUST also be flagged
        diff_cal = _make_layer(
            np.full((64, 64), 255, dtype=np.uint8),
            name='DiffCal64',
            colormap='red',
            contrast_limits=(0, 255),
            scale=(0.50, 0.50),
            units=('micrometer', 'micrometer'),
        )
        self.assertTrue(validate_merge_compatibility([green_64, diff_cal]))

    def test_p0_4_channel_named_merge_duplicate_names_aliases_and_reordering(self):
        # Channel 0 literally named 'Merge' (pure red), Channel 1 named '488' (pure green)
        ch_merge_name = _make_layer(
            np.full((32, 32), 255, dtype=np.uint8),
            name='Merge',
            colormap='red',
            contrast_limits=(0, 255),
            scale=(0.25, 0.25),
            units=('micrometer', 'micrometer'),
        )
        ch_green = _make_layer(
            np.full((32, 32), 255, dtype=np.uint8),
            name='488',
            colormap='green',
            contrast_limits=(0, 255),
            scale=(0.25, 0.25),
            units=('micrometer', 'micrometer'),
        )

        dlg = FigureExportDialog([ch_merge_name, ch_green])
        self.addCleanup(dlg.close)
        dlg.show_scale_cb.setChecked(False)
        dlg.show_labels_cb.setChecked(False)
        dlg.letters_combo.setCurrentIndex(0)

        fig = dlg._build_figure(dpi=96)
        im0 = np.asarray(fig.axes[0].images[0].get_array())
        im1 = np.asarray(fig.axes[1].images[0].get_array())
        im2 = np.asarray(fig.axes[2].images[0].get_array())
        # Panel 0 MUST be pure RED (not yellow Merge!)
        self.assertEqual(tuple(int(v) for v in im0[0, 0]), (255, 0, 0))
        self.assertEqual(tuple(int(v) for v in im1[0, 0]), (0, 255, 0))
        self.assertEqual(tuple(int(v) for v in im2[0, 0]), (255, 255, 0))

        # 1:1 montage must also produce red, green, yellow
        dlg.gap_px_spin.setValue(0)
        rgb, _lay, _m = dlg._build_montage_rgb()
        self.assertEqual(tuple(int(v) for v in rgb[0, 0]), (255, 0, 0))
        self.assertEqual(tuple(int(v) for v in rgb[0, 32]), (0, 255, 0))
        self.assertEqual(tuple(int(v) for v in rgb[0, 64]), (255, 255, 0))

        # Duplicate channel names + duplicate editable aliases + row reordering
        dup_r = _make_layer(
            np.full((24, 24), 255, dtype=np.uint8),
            name='GFP', colormap='red', contrast_limits=(0, 255),
            scale=(0.25, 0.25), units=('micrometer', 'micrometer'),
        )
        dup_b = _make_layer(
            np.full((24, 24), 255, dtype=np.uint8),
            name='GFP', colormap='blue', contrast_limits=(0, 255),
            scale=(0.25, 0.25), units=('micrometer', 'micrometer'),
        )
        dlg_dup = FigureExportDialog([dup_r, dup_b])
        self.addCleanup(dlg_dup.close)
        dlg_dup.show_scale_cb.setChecked(False)
        dlg_dup.letters_combo.setCurrentIndex(0)
        dlg_dup.set_panel_label(0, 'Signal')
        dlg_dup.set_panel_label(1, 'Signal')
        # Reorder row 1 (blue) to row 0 via drag-reorder API
        dlg_dup._on_row_drag_moved(1, 0)
        fig_dup = dlg_dup._build_figure(dpi=96)
        self.assertEqual(tuple(int(v) for v in np.asarray(fig_dup.axes[0].images[0].get_array())[12, 12]), (0, 0, 255))
        self.assertEqual(tuple(int(v) for v in np.asarray(fig_dup.axes[1].images[0].get_array())[12, 12]), (255, 0, 0))
        self.assertEqual(tuple(int(v) for v in np.asarray(fig_dup.axes[2].images[0].get_array())[12, 12]), (255, 0, 255))
        self.assertIn('Signal', [t.get_text() for t in fig_dup.axes[0].texts])
        self.assertIn('Signal', [t.get_text() for t in fig_dup.axes[1].texts])

    def test_p1_1_independent_show_panel_and_include_in_merge_and_empty_validation(self):
        dapi = _make_layer(
            np.full((32, 32), 255, dtype=np.uint8),
            name='DAPI', colormap='blue', contrast_limits=(0, 255),
            scale=(0.25, 0.25), units=('micrometer', 'micrometer'),
        )
        lamin = _make_layer(
            np.full((32, 32), 255, dtype=np.uint8),
            name='LaminB1', colormap='green', contrast_limits=(0, 255),
            scale=(0.25, 0.25), units=('micrometer', 'micrometer'),
        )
        dlg = FigureExportDialog([dapi, lamin])
        self.addCleanup(dlg.close)
        dlg.show_scale_cb.setChecked(False)
        dlg.show_labels_cb.setChecked(False)
        dlg.letters_combo.setCurrentIndex(0)

        # Uncheck ONLY LaminB1's 'Show Panel' while keeping 'In Merge' checked -> Merge MUST still have green!
        dlg.set_panel_visible(1, False)
        self.assertTrue(dlg.export_btn.isEnabled())
        fig_no_lamin_panel = dlg._build_figure(dpi=96)
        self.assertEqual(len(fig_no_lamin_panel.axes), 2)  # DAPI + Merge
        merge_rgb_1 = np.asarray(fig_no_lamin_panel.axes[1].images[0].get_array())
        self.assertEqual(tuple(int(v) for v in merge_rgb_1[16, 16]), (0, 255, 255))

        # Now uncheck LaminB1's 'In Merge' -> green disappears from Merge!
        dlg.set_channel_in_merge(1, False)
        fig_no_lamin_merge = dlg._build_figure(dpi=96)
        merge_rgb_2 = np.asarray(fig_no_lamin_merge.axes[1].images[0].get_array())
        self.assertEqual(tuple(int(v) for v in merge_rgb_2[16, 16]), (0, 0, 255))

        # Uncheck ALL Show Panel boxes -> Export disabled, raises ValueError (no silent fallback to Merge!)
        dlg.set_panel_visible(0, False)
        dlg.set_panel_visible(2, False)
        self.assertFalse(dlg.export_btn.isEnabled())
        self.assertFalse(dlg.quick_export_btn.isEnabled())
        with self.assertRaises(ValueError):
            dlg._build_figure(dpi=96)
        with self.assertRaises(ValueError):
            dlg._build_montage_rgb()

        # Re-enable Merge panel ONLY, with ALL 'In Merge' unchecked -> Export disabled, raises ValueError
        dlg.set_panel_visible(2, True)
        dlg.set_channel_in_merge(0, False)
        self.assertFalse(dlg.export_btn.isEnabled())
        with self.assertRaises(ValueError):
            dlg._build_figure(dpi=96)

    def test_p1_2_original_1to1_series16_6156x2048_png_tiff_parity_and_matplotlib_parity(self):
        # Series 16 exact dimensions & calibration: 2048 x 2048, 0.431583822 um/px, 16-bit
        h, w = 2048, 2048
        c1_arr = np.full((h, w), 50, dtype=np.uint16)
        c1_arr[200:800, 200:800] = 3100  # pure saturated blue square
        c2_arr = np.full((h, w), 55, dtype=np.uint16)
        c2_arr[500:1100, 500:1100] = 4095  # pure saturated green square

        px_um = 0.431583822
        l_dapi = _make_layer(
            c1_arr, name='Channel 1', colormap='blue', contrast_limits=(50, 3100), gamma=1.0,
            scale=(px_um, px_um), units=('micrometer', 'micrometer'), axis_labels=('Y', 'X'),
        )
        l_lamin = _make_layer(
            c2_arr, name='Channel 2', colormap='green', contrast_limits=(55, 4095), gamma=1.0,
            scale=(px_um, px_um), units=('micrometer', 'micrometer'), axis_labels=('Y', 'X'),
        )
        specs = [
            FigurePanelSpec(kind='channel', panel_id='c1', source_name='Channel 1', label='', layer=l_dapi, colormap='blue'),
            FigurePanelSpec(kind='channel', panel_id='c2', source_name='Channel 2', label='', layer=l_lamin, colormap='green'),
            FigurePanelSpec(kind='merge', panel_id='merge', source_name='Merge', label=''),
        ]

        rgb, _layout, meta = render_publication_montage_rgb(
            [l_dapi, l_lamin],
            panel_specs=specs,
            merge_layers=[l_dapi, l_lamin],
            rows=1,
            cols=3,
            gap_px=6,
            outer_margin_px=0,
            bg_color='#000000',
            divider_color='#aaaaaa',
            show_labels=False,
            panel_letters='none',
            show_scale_bar=True,
            scale_bar_length=20.0,
            scale_bar_unit='µm',
            scale_bar_orientation='horizontal',
            scale_bar_position='bottom_right',
            scale_bar_scope='merge_only',
            overlay_config=BUILTIN_PRESETS['Lutify Default'].clone(),
            match_viewer=True,
        )
        # Exact canvas size: 3 * 2048 + 2 * 6 = 6156 x 2048
        self.assertEqual(rgb.shape, (2048, 6156, 3))
        # Dividers at x=2048..2053 and x=4102..4107 equal #aaaaaa = [170, 170, 170]
        self.assertTrue(np.all(rgb[:, 2048:2054] == np.array([170, 170, 170], dtype=np.uint8)))
        self.assertTrue(np.all(rgb[:, 4102:4108] == np.array([170, 170, 170], dtype=np.uint8)))
        # Panel pixels: C1 pure blue, C2 pure green, Merge overlap cyan
        self.assertEqual(tuple(int(v) for v in rgb[300, 300]), (0, 0, 255))
        self.assertEqual(tuple(int(v) for v in rgb[600, 2054 + 600]), (0, 255, 0))
        self.assertEqual(tuple(int(v) for v in rgb[600, 4108 + 600]), (0, 255, 255))
        # Scale bar ONLY on Merge, exact bar_px = 20.0 / 0.431583822 = 46.34094...
        self.assertEqual(len(meta['scale_bars']), 1)
        self.assertEqual(meta['scale_bars'][0]['panel_id'], 'merge')
        self.assertAlmostEqual(meta['scale_bars'][0]['bar_px'], 20.0 / px_um, places=3)
        self.assertEqual(meta['scale_bars'][0]['full_label'], '20 µm')
        # Bottom-right of C1 and C2 must be completely dark (no scale bar drawn there), Merge has bright white bar ~46 px wide
        self.assertEqual(int(rgb[1850:, 1800:2048].max()), 0)
        self.assertEqual(int(rgb[1850:, 2054 + 1800:4102].max()), 0)
        merge_br = rgb[1850:, 4108 + 1800:6156, 0]
        self.assertGreater(int(merge_br.max()), 200)
        # Measure the solid contiguous white bar itself (excluding text glyphs above it!)
        max_run = 0
        for row_vals in (merge_br > 200):
            run = 0
            for px_on in row_vals:
                if px_on:
                    run += 1
                    if run > max_run:
                        max_run = run
                else:
                    run = 0
        self.assertAlmostEqual(max_run, 46, delta=2)

        # Simultaneous PNG + TIFF save -> read both back -> bit-for-bit identical 6156 x 2048 x 3
        with TemporaryDirectory() as tmp:
            written = save_montage_outputs(rgb, tmp, 'Series16_DAPI_LaminB1_Merge', ['png', 'tif'], auto_number=True)
            self.assertEqual(len(written), 2)
            png_arr = np.asarray(PILImage.open(written[0]))
            tif_arr = tifffile.imread(written[1])
            self.assertEqual(png_arr.shape, (2048, 6156, 3))
            self.assertEqual(tif_arr.shape, (2048, 6156, 3))
            self.assertTrue(np.array_equal(png_arr, tif_arr))

            # Publication Layout PNG & TIFF saved via save_publication_figure also share identical canvas shape
            small_c1 = _make_layer(
                np.full((64, 64), 200, dtype=np.uint8), name='C1', colormap='blue', contrast_limits=(0, 255),
                scale=(px_um, px_um), units=('micrometer', 'micrometer'),
            )
            small_c2 = _make_layer(
                np.full((64, 64), 200, dtype=np.uint8), name='C2', colormap='green', contrast_limits=(0, 255),
                scale=(px_um, px_um), units=('micrometer', 'micrometer'),
            )
            fig_pub = compose_publication_figure(
                [small_c1, small_c2],
                panel_specs=[
                    FigurePanelSpec(kind='channel', panel_id='c1', source_name='C1', label='', layer=small_c1),
                    FigurePanelSpec(kind='channel', panel_id='c2', source_name='C2', label='', layer=small_c2),
                    FigurePanelSpec(kind='merge', panel_id='merge', source_name='Merge', label=''),
                ],
                merge_layers=[small_c1, small_c2],
                rows=1, cols=3, show_labels=False, panel_letters='none',
                show_scale_bar=True, scale_bar_um=10.0, scale_bar_scope='merge_only', dpi=100,
            )
            pub_png = Path(tmp) / 'pub.png'
            pub_tif = Path(tmp) / 'pub.tif'
            save_publication_figure(fig_pub, pub_png, dpi=100)
            save_publication_figure(fig_pub, pub_tif, dpi=100)
            p_arr = np.asarray(PILImage.open(pub_png))
            t_arr = tifffile.imread(pub_tif)
            self.assertEqual(p_arr.shape, t_arr.shape)
            self.assertTrue(np.array_equal(p_arr, t_arr))

    def test_p1_3_brightness_editor_presets_cross_file_recalibration_generic_mapping_and_quick_export(self):
        # 1) Independent export brightness editor (histogram, black/white/gamma/opacity, clipping %, Reset LUT, non-destructive)
        grad = np.linspace(0, 1000, 64 * 64, dtype=np.float32).reshape(64, 64)
        l_a = _make_layer(
            grad, name='DAPI', colormap='blue', contrast_limits=(0.0, 1000.0), gamma=1.0,
            scale=(0.431583822, 0.431583822), units=('micrometer', 'micrometer'),
        )
        l_b = _make_layer(
            np.full((64, 64), 500.0, dtype=np.float32), name='LaminB1', colormap='green', contrast_limits=(0.0, 1000.0), gamma=1.0,
            scale=(0.431583822, 0.431583822), units=('micrometer', 'micrometer'),
        )
        dlg = FigureExportDialog([l_a, l_b])
        self.addCleanup(dlg.close)
        dlg.show_scale_cb.setChecked(False)
        dlg.show_labels_cb.setChecked(False)
        dlg.letters_combo.setCurrentIndex(0)
        dlg.gap_px_spin.setValue(0)
        dlg.panel_table.selectRow(0)

        # Tighten export-only contrast limits to (200, 500) -> ~20% low clip, ~50% high clip
        dlg.brightness_widget.black_spin.setValue(200.0)
        dlg.brightness_widget.white_spin.setValue(500.0)
        dlg.brightness_widget.gamma_spin.setValue(0.8)
        dlg.brightness_widget.opacity_spin.setValue(1.0)
        clip_txt = dlg.brightness_widget.clip_lbl.text()
        self.assertIn('Low clip', clip_txt)
        self.assertIn('High clip', clip_txt)

        # Both single panel AND Merge reflect the brightened blue channel, while live layer is untouched!
        rgb_adj, _lay_a, _m_a = dlg._build_montage_rgb()
        # Pixel at row 48 (~750 value > 500 white point) MUST saturate to 255 blue in BOTH panel 0 and Merge
        self.assertEqual(int(rgb_adj[48, 32, 2]), 255)
        self.assertEqual(int(rgb_adj[48, 128 + 32, 2]), 255)
        # Live viewer layer MUST remain untouched
        self.assertEqual(tuple(float(v) for v in l_a.contrast_limits), (0.0, 1000.0))
        self.assertAlmostEqual(float(l_a.gamma), 1.0, places=5)

        # Reset LUT restores defaults
        dlg.brightness_widget.reset_btn.click()
        self.assertAlmostEqual(dlg.brightness_widget.black_spin.value(), 0.0, places=3)
        self.assertAlmostEqual(dlg.brightness_widget.white_spin.value(), 1000.0, places=3)

        # 2) Save preset -> reload on a SECOND file (0.20 um/px, generic Channel 1/2) ->
        #    generic channel confirmation + auto 20 um -> 100.0 px + one-click Export Montage + auto-numbering
        with TemporaryDirectory() as tmp:
            store_path = Path(tmp) / 'montage_presets.json'
            out_dir = Path(tmp) / 'exports'

            dlg.layout_mode_combo.setCurrentIndex(0)  # Original 1:1
            dlg.show_scale_cb.setChecked(True)
            dlg.scale_spin.setValue(20.0)
            dlg.scale_unit_combo.setCurrentText('µm')
            dlg.scale_scope_combo.setCurrentIndex(dlg.scale_scope_combo.findData('merge_only'))
            dlg.gap_px_spin.setValue(6)
            dlg.outer_margin_spin.setValue(0)
            dlg.output_dir_edit.setText(str(out_dir))
            dlg.fmt_png_cb.setChecked(True)
            dlg.fmt_tif_cb.setChecked(True)

            preset = dlg.current_preset('DAPI_Lamin_1to1')
            save_montage_preset(preset, store_path)
            loaded = load_montage_presets(store_path)
            self.assertIn('DAPI_Lamin_1to1', loaded)

            # Open second file (256x256, 0.20 um/px, generic Channel 1 / Channel 2) in NapariLutify
            viewer = Viewer(show=True)
            self.addCleanup(viewer.close)
            _dock, browser = viewer.window.add_plugin_dock_widget(PLUGIN_NAME)
            QTest.qWait(160)
            browser._montage_preset_store_path = store_path
            browser._active_montage_preset = 'DAPI_Lamin_1to1'

            # Note: C1 has signal on LEFT half, C2 has signal on RIGHT half
            c1_img = np.zeros((256, 256), dtype=np.uint16)
            c1_img[:, :128] = 800
            c2_img = np.zeros((256, 256), dtype=np.uint16)
            c2_img[:, 128:] = 800
            sample_b_path = str(Path(tmp) / 'sample_b.tif')
            with layer_source(path=sample_b_path):
                viewer.add_image(
                    c1_img, name='Channel 1', colormap='gray', contrast_limits=(0, 1000),
                    scale=(0.20, 0.20), units=('micrometer', 'micrometer'), axis_labels=('Y', 'X'), blending='additive',
                )
                viewer.add_image(
                    c2_img, name='Channel 2', colormap='gray', contrast_limits=(0, 1000),
                    scale=(0.20, 0.20), units=('micrometer', 'micrometer'), axis_labels=('Y', 'X'), blending='additive',
                )
            QTest.qWait(120)
            self.assertIsNotNone(browser.export_montage_button)
            self.assertEqual(browser.export_montage_button.text(), 'Export Montage')

            # Generic Channel 1/2 target MUST require channel confirmation for DAPI/LaminB1 preset
            self.assertTrue(preset_needs_channel_confirmation(loaded['DAPI_Lamin_1to1'], browser._scene.images))
            with self.assertRaises(ValueError):
                browser._quick_export_montage(interactive=False)

            # Explicit swapped mapping: preset entry 0 (blue DAPI) -> layer 1 (Channel 2), entry 1 (green) -> layer 0 (Channel 1)
            written1 = browser._quick_export_montage(
                explicit_mapping={0: 1, 1: 0},
                output_dir=out_dir,
                stem='SampleB',
                interactive=False,
            )
            self.assertEqual([p.name for p in written1], ['SampleB.png', 'SampleB.tif'])
            arr_png = np.asarray(PILImage.open(written1[0]))
            arr_tif = tifffile.imread(written1[1])
            # 3 * 256 + 2 * 6 = 780 x 256
            self.assertEqual(arr_png.shape, (256, 780, 3))
            self.assertTrue(np.array_equal(arr_png, arr_tif))
            # Panel 0 (blue DAPI) received Channel 2 (signal on right half x=200) -> pure blue!
            self.assertGreater(int(arr_png[64, 200, 2]), 180)
            self.assertEqual(int(arr_png[64, 200, 1]), 0)
            # Panel 1 (green LaminB1) received Channel 1 (signal on left half x=64) -> pure green!
            self.assertGreater(int(arr_png[64, 262 + 64, 1]), 180)
            self.assertEqual(int(arr_png[64, 262 + 64, 2]), 0)

            # Verify 20 um bar auto-recalculated to 100.0 px for 0.20 um/px (NOT 46.34 px!)
            from napari_lutify._figure_export import build_panels_from_preset
            p_specs, m_layers, ch_ov = build_panels_from_preset(
                loaded['DAPI_Lamin_1to1'], browser._scene.images, explicit_mapping={0: 1, 1: 0},
            )
            _, _lay_b, meta_b = render_publication_montage_rgb(
                browser._scene.images,
                panel_specs=p_specs,
                merge_layers=m_layers,
                channel_overrides=ch_ov,
                show_labels=False,
                panel_letters='none',
                show_scale_bar=True,
                scale_bar_length=20.0,
                scale_bar_unit='µm',
                scale_bar_scope='merge_only',
            )
            self.assertEqual(len(meta_b['scale_bars']), 1)
            self.assertAlmostEqual(meta_b['scale_bars'][0]['bar_px'], 100.0, places=3)

            # Verify intensity_mode='fixed' vs 'follow_layer' on second file
            from dataclasses import replace as _dc_replace
            fixed_preset = _dc_replace(loaded['DAPI_Lamin_1to1'], intensity_mode='fixed')
            follow_preset = _dc_replace(loaded['DAPI_Lamin_1to1'], intensity_mode='follow_layer')
            _, _, ov_fixed = build_panels_from_preset(fixed_preset, browser._scene.images, explicit_mapping={0: 1, 1: 0})
            _, _, ov_follow = build_panels_from_preset(follow_preset, browser._scene.images, explicit_mapping={0: 1, 1: 0})
            self.assertIn('contrast_limits', ov_fixed[browser._scene.images[1]])
            self.assertNotIn('contrast_limits', ov_follow[browser._scene.images[1]])

            # Second one-click export with same stem MUST auto-number to SampleB_001.png & .tif
            written2 = browser._quick_export_montage(
                explicit_mapping={0: 1, 1: 0},
                output_dir=out_dir,
                stem='SampleB',
                interactive=False,
            )
            self.assertEqual([p.name for p in written2], ['SampleB_001.png', 'SampleB_001.tif'])
            self.assertTrue(all(p.is_file() for p in written1 + written2))

    def test_p2_render_cache_eliminates_duplicate_lut_mapping_and_bounds_memory(self):
        l0 = _make_layer(
            np.full((128, 128), 200, dtype=np.uint8), name='DAPI', colormap='blue', contrast_limits=(0, 255),
            scale=(0.25, 0.25), units=('micrometer', 'micrometer'),
        )
        l1 = _make_layer(
            np.full((128, 128), 180, dtype=np.uint8), name='LaminB1', colormap='green', contrast_limits=(0, 255),
            scale=(0.25, 0.25), units=('micrometer', 'micrometer'),
        )

        call_count = 0

        def _counting_map(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            return _real_map_single_channel_float(*args, **kwargs)

        with patch('napari_lutify._figure_export.map_single_channel_float', side_effect=_counting_map):
            dlg = FigureExportDialog([l0, l1])
            self.addCleanup(dlg.close)
            # Clear any warmup calls from __init__ preview and start clean measurement
            dlg._render_cache.clear(reset_stats=True)
            call_count = 0

            # Cold composition of 2 channels + Merge (3 panels) -> EXACTLY 2 LUT mappings (down from 6!)
            dlg._build_figure(dpi=96)
            self.assertEqual(call_count, 2)
            self.assertEqual(dlg._render_cache.map_calls, 2)

            # Changing label, reordering panels, changing scale bar, or building 1:1 montage -> 0 new LUT mappings!
            dlg.set_panel_label(0, 'Nuclei')
            dlg._on_row_drag_moved(1, 0)
            dlg.scale_spin.setValue(10.0)
            dlg._build_figure(dpi=96)
            dlg._build_montage_rgb()
            self.assertEqual(call_count, 2)
            self.assertGreater(dlg._render_cache.hits, 0)

            # Bounded cache memory check & cleanup on dialog close
            self.assertLessEqual(dlg._render_cache.bytes_used, dlg._render_cache.max_bytes)
            dlg.close()
            self.assertEqual(dlg._render_cache.bytes_used, 0)

        # Standalone LRU eviction bound check (1 MiB budget)
        tiny_cache = ChannelRenderCache(max_bytes=1 * 1024 * 1024)
        for idx in range(6):
            big = _make_layer(
                np.full((256, 256), idx * 20, dtype=np.uint8), name=f'L{idx}', colormap='gray', contrast_limits=(0, 255),
            )
            tiny_cache.get_channel_float(big, channel_index=idx)
            self.assertLessEqual(tiny_cache.bytes_used, tiny_cache.max_bytes)


if __name__ == '__main__':
    unittest.main()
