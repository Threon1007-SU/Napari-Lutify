"""Comprehensive tests for Scale Bar redesign, Overlay Studio, visual polish, and export parity."""

from __future__ import annotations

import os
os.environ['NAPARI_CONFIG'] = ''

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import tifffile
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from napari import Viewer
from qtpy.QtCore import QEvent, QPoint, QPointF, Qt
from qtpy.QtGui import QMouseEvent
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication, QMenu

from napari_lutify._export import (
    FigureExportDialog,
    compose_publication_figure,
    draw_scale_bar_matplotlib,
    export_ome_tiff,
    export_video_file,
    render_video_frame,
    save_publication_figure,
)
from napari_lutify._lut_controls import channel_presentation
from napari_lutify._overlay_style import (
    BUILTIN_PRESETS,
    DARK_TOKENS,
    OverlayConfig,
    OverlayConfigHistory,
    ScaleBarStyle,
    choose_scale_bar_length,
    compute_auto_contrast_color,
    delete_user_preset,
    export_preset_file,
    format_length_value_and_unit,
    import_preset_file,
    load_default_overlay_config,
    load_user_presets,
    resolve_scale_bar_colors,
    resolve_scale_bar_metrics,
    save_default_overlay_config,
    save_user_preset,
    tile_shows_scale_bar,
)
from napari_lutify._project import save_project
from napari_lutify._widget import (
    NapariLutify,
    _ROLE_ACCENT_COLOR,
    _ROLE_IS_CURRENT,
    _ROLE_LOCKED,
    _ROLE_UNSAVED,
)


def _flush_qt(ms: int = 80):
    QTest.qWait(ms)
    QApplication.processEvents()


def _make_multichannel_tiff(path: Path, *, frames: int = 1, h: int = 160, w: int = 192,
                            px_um: float = 0.25, py_um: float = 0.25):
    yy, xx = np.mgrid[0:h, 0:w]
    ch0 = (1200 * np.exp(-((yy - h * 0.45) ** 2 + (xx - w * 0.45) ** 2) / (2 * 26 ** 2)) + 80).astype(np.uint16)
    ch1 = (900 * np.exp(-((yy - h * 0.6) ** 2 + (xx - w * 0.6) ** 2) / (2 * 22 ** 2)) + 60).astype(np.uint16)
    if frames > 1:
        data = np.stack([np.stack([ch0 + f * 30, ch1 + f * 20], axis=0) for f in range(frames)], axis=0)
        axes = 'TCYX'
    else:
        data = np.stack([ch0, ch1], axis=0)
        axes = 'CYX'
    tifffile.imwrite(
        path,
        data,
        ome=True,
        photometric='minisblack',
        metadata={
            'axes': axes,
            'PhysicalSizeX': px_um,
            'PhysicalSizeY': py_um,
            'PhysicalSizeXUnit': 'µm',
            'PhysicalSizeYUnit': 'µm',
            'Channel': {'Name': ['488', '561']},
            'TimeIncrement': 0.5,
            'TimeIncrementUnit': 's',
        },
    )


class OverlayStyleMathAndPresetsTests(unittest.TestCase):
    """Pure unit tests for shared scale bar math, size modes, colors, presets, and tokens."""

    def test_design_system_dark_tokens_match_spec(self):
        self.assertEqual(DARK_TOKENS['bg_main'], '#202124')
        self.assertEqual(DARK_TOKENS['bg_secondary'], '#282A2E')
        self.assertEqual(DARK_TOKENS['bg_input'], '#303236')
        self.assertEqual(DARK_TOKENS['bg_hover'], '#393D44')
        self.assertEqual(DARK_TOKENS['bg_selected'], '#293E50')
        self.assertEqual(DARK_TOKENS['accent'], '#93D4FF')
        self.assertEqual(DARK_TOKENS['text_primary'], '#E6E9ED')
        self.assertEqual(DARK_TOKENS['text_secondary'], '#A5AEBB')
        self.assertEqual(DARK_TOKENS['divider'], '#3F434A')
        self.assertEqual(DARK_TOKENS['canvas'], '#000000')

    def test_all_six_scale_bar_templates_and_nine_builtin_presets(self):
        self.assertGreaterEqual(len(BUILTIN_PRESETS), 9)
        for name in ('Lutify Default', 'Minimal', 'Publication', 'Presentation',
                     'Classic', 'Bar Only', 'Compact', 'Scientific', 'High Contrast'):
            self.assertIn(name, BUILTIN_PRESETS)

        sb = ScaleBarStyle()
        sb.apply_style_template('classic')
        self.assertTrue(sb.end_ticks)
        sb.apply_style_template('publication')
        self.assertFalse(sb.show_label)
        sb.apply_style_template('compact')
        self.assertEqual(sb.label_position, 'right')
        sb.apply_style_template('scientific')
        self.assertTrue(sb.end_ticks)
        self.assertEqual(sb.style, 'scientific')
        sb.apply_style_template('contrast')
        self.assertTrue(sb.bg_enabled)
        sb.apply_style_template('minimal')
        self.assertFalse(sb.end_ticks)
        self.assertFalse(sb.bg_enabled)
        self.assertTrue(sb.show_label)

    def test_adaptive_screen_relative_publication_size_modes(self):
        sb = ScaleBarStyle(size_mode='adaptive', font_size=14.0, bar_thickness=3.0, label_gap=6.0, margin_x=16.0, margin_y=16.0)
        m_small = resolve_scale_bar_metrics(260.0, 260.0, sb)
        m_mid = resolve_scale_bar_metrics(800.0, 600.0, sb)
        m_large = resolve_scale_bar_metrics(1700.0, 1100.0, sb)
        self.assertAlmostEqual(m_small.font_size_px, 10.0, delta=0.5)
        self.assertAlmostEqual(m_mid.font_size_px, 14.0, delta=0.2)
        self.assertAlmostEqual(m_mid.bar_thickness_px, 3.0, delta=0.1)
        self.assertAlmostEqual(m_large.font_size_px, 18.0, delta=0.2)
        self.assertAlmostEqual(m_large.bar_thickness_px, 5.0, delta=0.1)

        # Tiny tiles switch to compact then hide label automatically
        m_compact = resolve_scale_bar_metrics(150.0, 150.0, sb)
        self.assertEqual(m_compact.effective_label_position, 'right')
        self.assertFalse(m_compact.hide_label_auto)
        m_tiny = resolve_scale_bar_metrics(100.0, 100.0, sb)
        self.assertTrue(m_tiny.hide_label_auto)

        # Screen mode keeps fixed px regardless of tile width
        sb_screen = ScaleBarStyle(size_mode='screen', font_size=16.0, bar_thickness=4.0)
        self.assertEqual(resolve_scale_bar_metrics(300.0, 300.0, sb_screen).font_size_px, 16.0)
        self.assertEqual(resolve_scale_bar_metrics(1600.0, 1200.0, sb_screen).font_size_px, 16.0)

        # Relative mode scales proportionally with tile width
        sb_rel = ScaleBarStyle(size_mode='relative', font_size=14.0, bar_thickness=3.0)
        self.assertAlmostEqual(
            resolve_scale_bar_metrics(1600.0, 1000.0, sb_rel).font_size_px,
            2.0 * resolve_scale_bar_metrics(800.0, 500.0, sb_rel).font_size_px,
            delta=0.2,
        )

        # Publication mode converts pt to px via DPI
        sb_pub = ScaleBarStyle(size_mode='publication', font_size=8.0, bar_thickness=1.5)
        m_pub = resolve_scale_bar_metrics(800.0, 600.0, sb_pub, dpi=96.0)
        self.assertAlmostEqual(m_pub.font_size_px, 8.0 * 96.0 / 72.0, delta=0.05)
        self.assertAlmostEqual(m_pub.bar_thickness_px, 1.5 * 96.0 / 72.0, delta=0.05)

    def test_auto_and_fixed_length_units_and_value_linkage(self):
        # Fixed length always links displayed value strictly to physical bar length
        sb10 = ScaleBarStyle(length_mode='fixed', fixed_length=10.0, fixed_unit='µm')
        sb20 = ScaleBarStyle(length_mode='fixed', fixed_length=20.0, fixed_unit='µm')
        c10 = choose_scale_bar_length(800.0, 600.0, 0.25, sb10)
        c20 = choose_scale_bar_length(800.0, 600.0, 0.25, sb20)
        self.assertIsNotNone(c10)
        self.assertIsNotNone(c20)
        self.assertAlmostEqual(c10.bar_px, 40.0, delta=0.01)
        self.assertAlmostEqual(c20.bar_px, 80.0, delta=0.01)
        self.assertEqual(c10.full_label, '10 µm')
        self.assertEqual(c20.full_label, '20 µm')

        # Independent Value & Unit toggles + unit conversion (nm, mm, cm, px) + decimals
        self.assertEqual(format_length_value_and_unit(0.5, unit_mode='auto'), ('500', 'nm'))
        self.assertEqual(format_length_value_and_unit(2500.0, unit_mode='auto'), ('2.5', 'mm'))
        self.assertEqual(format_length_value_and_unit(10.0, unit_mode='µm', decimal_places='2'), ('10.00', 'µm'))
        self.assertEqual(format_length_value_and_unit(10.0, unit_mode='px', pixel_length=40.0), ('40', 'px'))

        sb_no_unit = ScaleBarStyle(length_mode='fixed', fixed_length=10.0, fixed_unit='µm', show_value=True, show_unit=False)
        c_nu = choose_scale_bar_length(800.0, 600.0, 0.25, sb_no_unit)
        self.assertEqual(c_nu.display_text, '10')
        self.assertEqual(c_nu.full_label, '10 µm')

        # Auto length smoothly steps down as zoom increases (um_per_px shrinks)
        sb_auto = ScaleBarStyle(length_mode='auto')
        c_out = choose_scale_bar_length(800.0, 600.0, 1.0, sb_auto)
        c_in = choose_scale_bar_length(800.0, 600.0, 0.2, sb_auto)
        self.assertGreater(c_out.length_um, c_in.length_um)

    def test_smart_color_hysteresis_lock_and_visibility_scopes(self):
        # Hysteresis prevents flicker in deadband [0.42..0.58]
        self.assertEqual(compute_auto_contrast_color(0.1), '#FFFFFF')
        self.assertEqual(compute_auto_contrast_color(0.8), '#000000')
        self.assertEqual(compute_auto_contrast_color(0.50, previous_color='#FFFFFF'), '#FFFFFF')
        self.assertEqual(compute_auto_contrast_color(0.50, previous_color='#000000'), '#000000')
        self.assertEqual(compute_auto_contrast_color(0.95, previous_color='#FFFFFF', locked=True), '#FFFFFF')

        # Channel color + unlinked label color
        sb = ScaleBarStyle(color_mode='channel', link_label_color=False, label_color='#FACC15')
        b_hex, l_hex = resolve_scale_bar_colors(sb, channel_color='#69E696')
        self.assertEqual(b_hex, '#69E696')
        self.assertEqual(l_hex, '#FACC15')

        # Multi-panel scopes
        sb_m = ScaleBarStyle(visibility_scope='merge_only')
        self.assertTrue(tile_shows_scale_bar(None, is_merge_tile=True, is_selected_tile=False, has_multiple_tiles=True, style=sb_m))
        self.assertFalse(tile_shows_scale_bar('488', is_merge_tile=False, is_selected_tile=False, has_multiple_tiles=True, style=sb_m))
        sb_c = ScaleBarStyle(visibility_scope='channels_only')
        self.assertFalse(tile_shows_scale_bar(None, is_merge_tile=True, is_selected_tile=False, has_multiple_tiles=True, style=sb_c))
        self.assertTrue(tile_shows_scale_bar('488', is_merge_tile=False, is_selected_tile=False, has_multiple_tiles=True, style=sb_c))
        sb_n = ScaleBarStyle(visibility_scope='none')
        self.assertFalse(tile_shows_scale_bar(None, is_merge_tile=True, is_selected_tile=True, has_multiple_tiles=True, style=sb_n))

    def test_preset_persistence_export_import_and_undo_redo_history(self):
        with TemporaryDirectory() as tmp:
            store = Path(tmp) / 'presets.json'
            def_store = Path(tmp) / 'default.json'
            export_file = Path(tmp) / 'lab_style.json'

            cfg = BUILTIN_PRESETS['Scientific'].clone()
            cfg.scale_bar.fixed_length = 25.0
            cfg.scale_bar.length_mode = 'fixed'
            cfg.scale_bar.custom_offset_frac = (0.82, 0.88)
            cfg.channel_labels.custom_names = {'488': 'GFP', '561': 'mCherry'}

            save_user_preset('IP3R Imaging', cfg, store_path=store)
            loaded = load_user_presets(store_path=store)
            self.assertIn('IP3R Imaging', loaded)
            self.assertEqual(loaded['IP3R Imaging'].scale_bar.fixed_length, 25.0)
            self.assertEqual(loaded['IP3R Imaging'].scale_bar.custom_offset_frac, (0.82, 0.88))
            self.assertEqual(loaded['IP3R Imaging'].channel_labels.custom_names['488'], 'GFP')

            export_preset_file(export_file, 'IP3R Imaging', cfg)
            imp_name, imp_cfg = import_preset_file(export_file)
            self.assertEqual(imp_name, 'IP3R Imaging')
            self.assertEqual(imp_cfg.scale_bar.style, 'scientific')

            save_default_overlay_config(cfg, store_path=def_store)
            reloaded_def = load_default_overlay_config(store_path=def_store)
            self.assertEqual(reloaded_def.channel_labels.custom_names['561'], 'mCherry')

            self.assertTrue(delete_user_preset('IP3R Imaging', store_path=store))
            self.assertNotIn('IP3R Imaging', load_user_presets(store_path=store))

            # Undo / Redo history
            hist = OverlayConfigHistory(OverlayConfig())
            self.assertFalse(hist.can_undo)
            hist.push(cfg)
            self.assertTrue(hist.can_undo)
            prev = hist.undo()
            self.assertEqual(prev.scale_bar.style, 'minimal')
            self.assertTrue(hist.can_redo)
            nxt = hist.redo()
            self.assertEqual(nxt.scale_bar.style, 'scientific')


class OverlayStudioExportParityTests(unittest.TestCase):
    """Verify Matplotlib Figure (PNG/PDF/SVG) & Video (GIF) share OverlayConfig while OME-TIFF stays raw."""

    def test_matplotlib_renders_all_six_scale_bar_styles_and_options(self):
        rgb = np.zeros((160, 192, 3), dtype=np.uint8)
        rgb[40:120, 50:150, 1] = 180
        for style_key in ('minimal', 'classic', 'publication', 'compact', 'scientific', 'contrast'):
            sb = ScaleBarStyle(
                unit_size_pct=82.0,
                shadow_enabled=(style_key == 'minimal'),
                orientation='vertical' if style_key == 'classic' else 'horizontal',
                line_cap='round' if style_key == 'compact' else 'square',
                color_mode='auto_contrast' if style_key == 'contrast' else 'white',
            )
            sb.apply_style_template(style_key)
            fig = Figure(figsize=(3.5, 3.0), dpi=96)
            ax = fig.add_subplot(111)
            ax.imshow(rgb)
            ax.set_xlim(-0.5, 191.5)
            ax.set_ylim(159.5, -0.5)
            lbl = draw_scale_bar_matplotlib(ax, 192, 160, 0.25, sb, panel_logical_w=320.0, rgb=rgb)
            self.assertTrue(lbl)
            canvas = FigureCanvasAgg(fig)
            canvas.draw()
            out = np.asarray(canvas.buffer_rgba())
            self.assertEqual(out.ndim, 3)

    def test_figure_svg_pdf_png_video_match_viewer_and_raw_ome_tiff_clean(self):
        viewer = Viewer(show=False)
        self.addCleanup(viewer.close)
        with TemporaryDirectory() as tmp:
            tpath = Path(tmp) / 'multi.ome.tif'
            _make_multichannel_tiff(tpath, frames=3, h=128, w=160, px_um=0.25, py_um=0.25)
            from napari_lutify._reader import read_microscopy
            from napari.layers import Layer
            layers = [Layer.create(d, opts, kind) for d, opts, kind in read_microscopy(str(tpath))]

            cfg = BUILTIN_PRESETS['Scientific'].clone()
            cfg.channel_labels.custom_names = {'488': 'GFP-IP3R', '561': 'MitoRed'}
            cfg.channel_labels.text_outline = False
            cfg.timestamp.visible = True
            cfg.frame_counter.visible = True
            cfg.watermark.visible = True
            cfg.watermark.text = 'Lab Preview'

            specs = [(channel_presentation(l)[0], channel_presentation(l)[1]) for l in layers] + [('Merge', '#ffffff')]
            fig = compose_publication_figure(
                layers,
                panel_specs=specs,
                rows=1,
                cols=3,
                t_index=1,
                overlay_config=cfg,
                match_viewer=True,
                frame_time_s=0.5,
                total_frames=3,
                dpi=120,
            )
            all_fig_texts = [t.get_text() for ax in fig.axes for t in ax.texts]
            self.assertIn('GFP-IP3R', all_fig_texts)
            self.assertIn('MitoRed', all_fig_texts)
            self.assertIn('Lab Preview', all_fig_texts)
            svg_path = Path(tmp) / 'fig.svg'
            pdf_path = Path(tmp) / 'fig.pdf'
            png_path = Path(tmp) / 'fig.png'
            save_publication_figure(fig, svg_path, dpi=120)
            save_publication_figure(fig, pdf_path, dpi=120)
            save_publication_figure(fig, png_path, dpi=120)

            self.assertGreater(svg_path.stat().st_size, 1000)
            self.assertGreater(pdf_path.stat().st_size, 1000)
            self.assertGreater(png_path.stat().st_size, 1000)
            # Vector SVG contains real editable <text> strings for Adobe Illustrator
            svg_txt = svg_path.read_text(encoding='utf-8', errors='ignore')
            self.assertIn('GFP-IP3R', svg_txt)
            self.assertIn('Lab Preview', svg_txt)

            # Video frame & GIF export with Match Viewer OverlayConfig
            frame_rgb = render_video_frame(
                layers, 1, layout_mode='tiled', time_value=0.5, time_unit='s',
                overlay_config=cfg, match_viewer=True, total_frames=3, dpi=96,
            )
            self.assertEqual(frame_rgb.ndim, 3)
            self.assertEqual(frame_rgb.shape[2], 3)
            gif_path = Path(tmp) / 'movie.gif'
            ok = export_video_file(
                gif_path, layers, start_frame=0, end_frame=2, fps=5.0,
                layout_mode='tiled', overlay_config=cfg, match_viewer=True,
            )
            self.assertTrue(ok)
            self.assertGreater(gif_path.stat().st_size, 500)

            # Raw OME-TIFF export must remain exact untouched raw pixel values (no overlays)
            ome_out = Path(tmp) / 'raw_out.ome.tif'
            self.assertTrue(export_ome_tiff(ome_out, layers))
            raw_back = tifffile.imread(ome_out)
            orig_ch0 = np.asarray(layers[0].data)
            self.assertTrue(np.array_equal(raw_back[:, 0] if raw_back.ndim == 4 else raw_back[0], orig_ch0))

    def test_video_overlay_studio_styles_dark_light_bg_and_auto_contrast(self):
        with TemporaryDirectory() as tmp:
            tpath = Path(tmp) / 'styled.ome.tif'
            _make_multichannel_tiff(tpath, frames=2, h=128, w=160, px_um=0.25, py_um=0.25)
            from napari_lutify._reader import read_microscopy
            from napari.layers import Layer
            layers = [Layer.create(d, opts, kind) for d, opts, kind in read_microscopy(str(tpath))]

            for preset_name, canvas_bg in (
                ('Classic', '#000000'),
                ('High Contrast', '#000000'),
                ('Scientific', '#FFFFFF'),
            ):
                cfg = BUILTIN_PRESETS[preset_name].clone()
                cfg.panel_borders.canvas_bg = canvas_bg
                cfg.panel_borders.visible = True
                cfg.scale_bar.color_mode = 'auto_contrast' if preset_name == 'High Contrast' else 'white'
                cfg.channel_labels.custom_names = {'488': 'GFP', '561': 'RFP'}
                cfg.watermark.visible = True
                cfg.watermark.text = 'Lutify'

                frame = render_video_frame(
                    layers, 0, layout_mode='tiled', panel_spacing=8, outer_margin=6,
                    overlay_config=cfg, match_viewer=True,
                )
                # 3 panels x 160 + 2*8 spacing + 2*6 margin = 508 px; H = 128 + 12 = 140 px
                self.assertEqual(frame.shape, (140, 508, 3))
                # Corner margin pixel reflects configured dark/light canvas_bg
                expected_bg = 255 if canvas_bg == '#FFFFFF' else 0
                self.assertEqual(int(frame[0, 0, 0]), expected_bg)

    def test_figure_export_dialog_custom_labels_colors_and_pseudocolors(self):
        from matplotlib.colors import to_hex
        from napari.layers import Layer
        from napari_lutify._reader import read_microscopy

        viewer = Viewer(show=False)
        self.addCleanup(viewer.close)
        with TemporaryDirectory() as tmp:
            tpath = Path(tmp) / 'export_edit.ome.tif'
            _make_multichannel_tiff(tpath, frames=1, h=96, w=120, px_um=0.25, py_um=0.25)
            layers = [Layer.create(d, opts, kind) for d, opts, kind in read_microscopy(str(tpath))]
            # Simulate solo channel view (ch1 hidden in viewer) to verify Export still renders ch1 accurately
            layers[0].colormap = 'green'
            layers[1].colormap = 'red'
            layers[1].visible = False
            orig_cmaps = [l.colormap.name for l in layers]

            cfg = BUILTIN_PRESETS['Lutify Default'].clone()
            dlg = FigureExportDialog(layers, overlay_config=cfg)
            self.addCleanup(dlg.close)
            self.assertEqual(dlg.panel_table.rowCount(), 3)

            # Edit top-left labels for ch0, ch1, and Merge
            dlg.set_panel_label(0, 'GFP-Actin')
            dlg.set_panel_label(1, 'Mito-RFP')
            dlg.set_panel_label(2, 'Composite')
            # Override pseudocolors: ch0 -> cyan, ch1 -> magenta
            dlg.set_panel_colormap(0, 'cyan')
            dlg.set_panel_colormap(1, 'magenta')
            # Custom label color on Merge + adjust font size & label position
            dlg.set_panel_label_color(2, '#facc15')
            dlg.font_spin.setValue(18.0)
            dlg.letters_combo.setCurrentIndex(0)  # None

            fig = dlg._build_figure(dpi=96)
            self.assertEqual(len(fig.axes), 3)
            texts_by_ax = [[t.get_text() for t in ax.texts] for ax in fig.axes]
            self.assertIn('GFP-Actin', texts_by_ax[0])
            self.assertIn('Mito-RFP', texts_by_ax[1])
            self.assertIn('Composite', texts_by_ax[2])
            self.assertNotIn('488', texts_by_ax[0])
            self.assertNotIn('561', texts_by_ax[1])
            self.assertNotIn('Merge', texts_by_ax[2])

            # Verify custom label color & updated font size on Composite panel
            comp_artist = next(t for t in fig.axes[2].texts if t.get_text() == 'Composite')
            self.assertEqual(to_hex(comp_artist.get_color()).lower(), '#facc15')
            self.assertAlmostEqual(comp_artist.get_fontsize(), 18.0 * 0.75, places=2)

            # Verify pseudocolor pixels: cyan panel has strong G & B (low R); magenta panel has strong R & B (low G)
            im0 = np.asarray(fig.axes[0].images[0].get_array())
            im1 = np.asarray(fig.axes[1].images[0].get_array())
            im_merge = np.asarray(fig.axes[2].images[0].get_array())
            self.assertGreater(int(im0[..., 2].max()), 150)
            self.assertGreater(int(im0[..., 1].max()), 150)
            self.assertLess(int(im0[..., 0].max()), 20)
            self.assertGreater(int(im1[..., 0].max()), 150)
            self.assertGreater(int(im1[..., 2].max()), 150)
            self.assertLess(int(im1[..., 1].max()), 20)
            # Merge reflects both cyan & magenta channels
            self.assertGreater(int(im_merge[..., 0].max()), 150)
            self.assertGreater(int(im_merge[..., 1].max()), 150)
            self.assertGreater(int(im_merge[..., 2].max()), 150)

            # Live viewer layers must remain completely untouched (non-destructive)
            self.assertEqual([l.colormap.name for l in layers], orig_cmaps)

            # Grayscale single panels mode keeps single channels gray while Merge stays colored
            dlg.grayscale_channels_cb.setChecked(True)
            fig_gs = dlg._build_figure(dpi=96)
            gs0 = np.asarray(fig_gs.axes[0].images[0].get_array())
            m_gs = np.asarray(fig_gs.axes[2].images[0].get_array())
            np.testing.assert_array_equal(gs0[..., 0], gs0[..., 1])
            np.testing.assert_array_equal(gs0[..., 1], gs0[..., 2])
            self.assertFalse(np.array_equal(m_gs[..., 0], m_gs[..., 1]))
            dlg.grayscale_channels_cb.setChecked(False)

            # Clearing label text hides that panel's label cleanly
            dlg.set_panel_label(0, '')
            fig_hid = dlg._build_figure(dpi=96)
            self.assertNotIn('GFP-Actin', [t.get_text() for t in fig_hid.axes[0].texts])
            self.assertNotIn('488', [t.get_text() for t in fig_hid.axes[0].texts])

            # Moving rows preserves edited labels & pseudocolors
            dlg.panel_table.selectRow(1)
            dlg._move_item(-1)
            self.assertEqual(dlg._entries[0].label, 'Mito-RFP')
            self.assertEqual(dlg._entries[0].colormap, 'magenta')

            # Reset restores defaults
            dlg._reset_panels()
            self.assertEqual(dlg._entries[0].label, '561')
            self.assertEqual(dlg._entries[0].colormap.name, 'red')

            # Vector SVG export preserves custom top-left labels (disable text_outline for raw <text> XML)
            dlg._overlay_config.channel_labels.text_outline = False
            dlg.set_panel_label(0, 'Custom-SVG-Ch')
            svg_out = Path(tmp) / 'custom_export.svg'
            save_publication_figure(dlg._build_figure(dpi=120), svg_out, dpi=120)
            self.assertIn('Custom-SVG-Ch', svg_out.read_text(encoding='utf-8', errors='ignore'))


class OverlayStudioIntegrationTests(unittest.TestCase):
    """End-to-end GUI integration tests with live napari Viewer, Overlay Studio, and Immersive Mode."""

    def setUp(self):
        self.viewer = Viewer(show=True)
        self.browser = NapariLutify(self.viewer)
        self.viewer.window.add_dock_widget(self.browser, area='left')
        _flush_qt(160)

    def tearDown(self):
        try:
            self.browser._stop()
        except Exception:
            pass
        self.viewer.close()
        _flush_qt(40)

    def test_entry_points_studio_undo_dock_channel_alias_theme_immersive_and_project(self):
        b = self.browser
        overlay = b._measurements
        canvas = overlay.canvas.native
        self.addCleanup(setattr, overlay.settings, 'show_scale_bars', overlay.settings.show_scale_bars)

        with TemporaryDirectory() as tmp:
            img_path = Path(tmp) / 'cells_2ch.ome.tif'
            _make_multichannel_tiff(img_path, frames=3, h=160, w=192, px_um=0.25, py_um=0.25)
            b.open_paths([img_path])
            _flush_qt(140)

            # 1. Verify single-column vertical toolbar (12 buttons) & gear menu expanded (§2 Entry 3)
            self.assertEqual(len(overlay._ordered_tool_buttons), 12)
            self.assertEqual(overlay._toolbar_columns, 1)
            gear_texts = [a.text() for a in overlay.menu.actions() if not a.isSeparator()]
            self.assertIn('Overlay Studio…', gear_texts)
            self.assertIn('Scale Bar…', gear_texts)
            self.assertIn('Channel Labels…', gear_texts)
            self.assertIn('Show Scale Bars', gear_texts)

            # 2. Entry Point 1: Double-clicking scale bar opens floating Overlay Studio focused on Scale Bar
            self.assertEqual(len(overlay.bars), 3)
            bar_center = overlay.bars[0].rect.center().toPoint()
            QTest.mouseDClick(canvas, Qt.MouseButton.LeftButton, pos=bar_center)
            _flush_qt(100)
            self.assertIsNotNone(b._overlay_studio)
            self.assertTrue(b._overlay_studio.isVisible())
            self.assertFalse(b._overlay_studio_docked)

            # Live parameter update + Undo / Redo inside Overlay Studio
            studio = b._overlay_studio
            studio.sb_style_combo.setCurrentIndex(studio.sb_style_combo.findData('classic'))
            _flush_qt(60)
            self.assertEqual(b.overlay_config.scale_bar.style, 'classic')
            self.assertTrue(b.overlay_config.scale_bar.end_ticks)
            studio.sb_mode_fixed.click()
            studio.sb_fixed_len.setValue(12.0)
            _flush_qt(60)
            self.assertEqual(overlay.bars[0].text.text, '12 µm')

            studio.undo()
            _flush_qt(50)
            self.assertNotEqual(b.overlay_config.scale_bar.fixed_length, 12.0)
            studio.redo()
            _flush_qt(50)
            self.assertAlmostEqual(b.overlay_config.scale_bar.fixed_length, 12.0, delta=0.05)

            # Floating <-> Right Dock toggle
            b._toggle_overlay_studio_dock()
            _flush_qt(60)
            self.assertTrue(b._overlay_studio_docked)
            self.assertIsNotNone(b._overlay_studio_dock)
            b._toggle_overlay_studio_dock()
            _flush_qt(60)
            self.assertFalse(b._overlay_studio_docked)

            # 3. Entry Point 2: Right-clicking scale bar builds dedicated Scale Bar context menu
            seen_menus = []

            def _fake_exec(menu_obj, _gp):
                seen_menus.append([a.text() for a in menu_obj.actions() if not a.isSeparator()])
                return None

            with patch.object(overlay, '_exec_context_menu', side_effect=_fake_exec):
                bar_pt = overlay.bars[0].rect.center().toPoint()
                QTest.mouseClick(canvas, Qt.MouseButton.RightButton, pos=bar_pt)
                _flush_qt(60)
            self.assertTrue(seen_menus)
            self.assertIn('Edit Scale Bar…', seen_menus[-1])
            self.assertIn('Hide Scale Bar', seen_menus[-1])

            # 4. Channel Label click-to-solo & alias preserving raw channel metadata
            ch_handles = [h for h in overlay.hud.channel_handles if h.layer is not None]
            self.assertGreaterEqual(len(ch_handles), 2)
            target_layer = ch_handles[0].layer
            orig_meta_name = channel_presentation(target_layer)[0]
            # Rename alias while preserving raw metadata
            cfg_alias = b.overlay_config.clone()
            cfg_alias.channel_labels.custom_names[orig_meta_name] = 'GFP-Custom'
            b._on_studio_config_changed(cfg_alias)
            _flush_qt(60)
            self.assertEqual(channel_presentation(target_layer)[0], orig_meta_name)
            self.assertTrue(any(h.display_name == 'GFP-Custom' for h in overlay.hud.channel_handles))

            # Single-click channel label enters solo channel view
            lbl_pt = next(h for h in overlay.hud.channel_handles if h.layer is target_layer).rect.center().toPoint()
            QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=lbl_pt)
            _flush_qt(80)
            self.assertIs(b._scene.channel, target_layer)
            self.assertEqual(len(overlay.bars), 1)
            # Return to All mode
            b._select_channel(None)
            _flush_qt(80)

            # 5. UI Theme independence: switching Light <-> Dark must NOT alter scientific scale bar color
            cfg_col = b.overlay_config.clone()
            cfg_col.scale_bar.color_mode = 'custom'
            cfg_col.scale_bar.bar_color = '#FFAA00'
            b._on_studio_config_changed(cfg_col)
            b.viewer.theme = 'lutify-windows-light'
            _flush_qt(60)
            self.assertEqual(b.overlay_config.scale_bar.bar_color, '#FFAA00')
            b.viewer.theme = 'lutify-windows-dark'
            _flush_qt(60)
            self.assertEqual(b.overlay_config.scale_bar.bar_color, '#FFAA00')

            # 6. File List Visual Hierarchy (§9.5): child accent stripe, lock role, unsaved dot, rich thumbnail tooltip
            self.viewer.add_shapes(np.array([[20, 20], [20, 50], [50, 50], [50, 20]]), name='Cell Outline')
            _flush_qt(80)
            file_item = next(iter(b._file_items.values()))
            self.assertIn('data:image/png;base64,', file_item.toolTip(0))
            self.assertTrue(bool(file_item.data(0, _ROLE_IS_CURRENT)))
            self.assertTrue(bool(file_item.data(0, _ROLE_UNSAVED)))
            child_layer = next(iter(b._child_items.keys()))
            child_item = b._child_items[child_layer]
            self.assertTrue(str(child_item.data(0, _ROLE_ACCENT_COLOR)).startswith('#'))
            child_layer.locked = True
            b._sync_file_tree()
            self.assertTrue(bool(child_item.data(0, _ROLE_LOCKED)))
            child_layer.locked = False

            # 7. Hover Pixel Info HUD (§9.3): off by default, shown cleanly when triggered via Alt-hold
            self.assertIsNone(overlay.hud.hover_info)
            overlay._last_hover_payload = (
                np.array([canvas.width() / 2.0, canvas.height() / 2.0]),
                None,
                next(iter(overlay.tiles.values())),
                np.array([80.0, 96.0]),
            )
            overlay._show_hover_hud_from_last()
            self.assertIsNotNone(overlay.hud.hover_info)
            self.assertGreaterEqual(len(overlay.hud.hover_info.channel_rows), 2)
            overlay.hud.set_hover_info(None)

            # 8. Immersive Viewing Mode (§9.6): hides docks & menu bar WITHOUT stopping plugin, restores cleanly
            dock = b._dock()
            b.set_immersive_mode(True)
            _flush_qt(80)
            self.assertTrue(b.immersive_mode)
            self.assertTrue(b._running)
            self.assertFalse(dock.isVisible())
            self.assertFalse(b._controls_dock.isVisible())
            self.assertFalse(b._tools_bar.isVisible())
            self.assertFalse(b.channel_bar.isVisible())

            # Moving pointer to bottom edge reveals floating channel bar
            ev = QMouseEvent(
                QEvent.Type.MouseMove,
                QPointF(canvas.width() / 2.0, canvas.height() - 10.0),
                Qt.MouseButton.NoButton,
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.NoModifier,
            )
            b._handle_immersive_pointer(canvas, ev)
            self.assertTrue(b.channel_bar.isVisible())

            b.set_immersive_mode(False)
            _flush_qt(80)
            self.assertFalse(b.immersive_mode)
            self.assertTrue(dock.isVisible())
            self.assertTrue(b._controls_dock.isVisible())
            self.assertTrue(b._tools_bar.isVisible())
            self.assertTrue(b.channel_bar.isVisible())

            # 9. Project `.lutify` persistence round-trip of overlay_config
            proj_path = Path(tmp) / 'overlay_saved.lutify'
            save_project(proj_path, b, create_version_snapshot=False)
            # Reset overlay config to factory default, then reload project
            b._on_studio_config_changed(OverlayConfig())
            self.assertEqual(b.overlay_config.scale_bar.style, 'minimal')
            self.assertTrue(b.load_project(proj_path, silent=True))
            _flush_qt(80)
            self.assertEqual(b.overlay_config.scale_bar.style, 'classic')
            self.assertEqual(b.overlay_config.scale_bar.bar_color, '#FFAA00')
            self.assertEqual(b.overlay_config.channel_labels.custom_names.get(orig_meta_name), 'GFP-Custom')


if __name__ == '__main__':
    unittest.main()
