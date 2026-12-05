"""Regression coverage for the original v0.1.2 audit findings."""
import os
os.environ['NAPARI_CONFIG'] = ''

from pathlib import Path
from collections import namedtuple
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import dask.array as da
import numpy as np
import tifffile
from napari import Viewer
from napari.layers._source import layer_source
from napari.settings import get_plugin_settings
from qtpy.QtCore import QEvent, QPoint, QPointF, Qt
from qtpy.QtGui import QMouseEvent, QWheelEvent
from qtpy.QtTest import QTest
from qtpy.QtWidgets import (
    QApplication, QLineEdit, QMessageBox, QStyle, QStyleOptionSlider, QStyleOptionViewItem, QToolButton,
)

from napari_lutify._reader import PLUGIN_NAME, _read_tiff, _source_color, get_reader


def write_multiseries(path):
    data = np.arange(2 * 3 * 4 * 20 * 24, dtype='uint16').reshape(2, 3, 4, 20, 24)
    with tifffile.TiffWriter(path, ome=True) as writer:
        writer.write(data, photometric='minisblack', compression='deflate', metadata={
            'axes': 'TCZYX', 'PhysicalSizeX': 100, 'PhysicalSizeXUnit': 'nm',
            'PhysicalSizeY': 0.1, 'PhysicalSizeZ': 0.5,
            'TimeIncrement': 250, 'TimeIncrementUnit': 'ms',
            'Channel': {'Name': ['GFP', 'FITC', 'red marker'],
                        'ExcitationWavelength': [488, 0.488, 561],
                        'ExcitationWavelengthUnit': ['nm', 'µm', 'nm']},
        })
        writer.write(np.ones((2, 8, 9), dtype='uint16'), photometric='minisblack',
                     metadata={'axes': 'ZYX'})
    return data


def enter(field, text):
    QTest.mouseClick(field, Qt.MouseButton.LeftButton)
    field.selectAll()
    QTest.keyClicks(field, text)
    QTest.keyClick(field, Qt.Key.Key_Return)
    QTest.qWait(30)


class ReaderTests(unittest.TestCase):
    def test_nd2_namedtuple_color(self):
        color = namedtuple('Color', 'r g b a')(0, 0, 255, 1.0)
        self.assertEqual(_source_color({'channel': {'color': color}}), '#0000ff')

    def test_compressed_multiseries_and_calibration(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'multi.ome.tif'
            expected = write_multiseries(path)
            self.assertIsNotNone(get_reader(str(path)))
            layers = _read_tiff(str(path))
            self.assertEqual(len(layers), 4)
            data, options, _ = layers[0]
            self.assertIsInstance(data, da.Array)
            self.assertEqual(data.chunks[:2], ((1, 1), (1, 1, 1, 1)))
            np.testing.assert_array_equal(data[1, 2].compute(), expected[1, 0, 2])
            self.assertEqual(options['units'], ('second', 'micrometer', 'micrometer', 'micrometer'))
            np.testing.assert_allclose(options['scale'], (0.25, 0.5, 0.1, 0.1))
            self.assertAlmostEqual(layers[1][1]['metadata']['channel_excitation_nm'], 488.0)
            self.assertEqual(options['metadata']['channel_original_name'], 'GFP')
            self.assertNotEqual(layers[0][1]['name'], layers[1][1]['name'])
            self.assertNotEqual(layers[0][1]['colormap'], layers[1][1]['colormap'])
            self.assertEqual(layers[-1][1]['metadata']['napari_lutify_scene'], 1)


class BrowserTests(unittest.TestCase):
    def setUp(self):
        self.viewer = Viewer(show_welcome_screen=False)
        self.viewer.window._qt_window.resize(1200, 825)
        self.dock, self.browser = self.viewer.window.add_plugin_dock_widget(PLUGIN_NAME)
        QTest.qWait(150)
        self.assertTrue(self.browser._running)

    def tearDown(self):
        self.viewer.close()
        QTest.qWait(50)

    def open_file(self, path):
        with patch.object(QMessageBox, 'warning', side_effect=AssertionError('Image reader failed')):
            self.browser.open_paths([path])
        QTest.qWait(150)

    def add_file(self, path, shape, labels):
        with layer_source(path=str(path)):
            layers = [self.viewer.add_image(np.arange(np.prod(shape), dtype=np.uint16).reshape(shape),
                                           name=name, colormap=color, axis_labels=labels)
                      for name, color in (('488', 'green'), ('561', 'red'))]
        QTest.qWait(150)
        return layers

    def test_lut_wheel_zoom_pan_and_drag_close_limits(self):
        first, second = self.add_file('zoom.tif', (20, 24), ('Y', 'X'))
        first.contrast_limits = (100, 162)
        card = self.browser.channel_controls.cards[first]
        card._full_plot()
        plot = card.plot
        pan_bar = card.pan_bar
        self.assertEqual(plot._domain(), (0, 65535))
        self.assertFalse(pan_bar.isEnabled())
        rect = plot._plot_rect()

        def wheel(x, delta):
            local = QPointF(x, rect.center().y())
            event = QWheelEvent(local, QPointF(plot.mapToGlobal(local.toPoint())), QPoint(), QPoint(0, delta),
                                Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
                                Qt.ScrollPhase.NoScrollPhase, False)
            QApplication.sendEvent(plot, event)
            self.assertTrue(event.isAccepted())

        def drag(widget, start, end):
            left = Qt.MouseButton.LeftButton
            none = Qt.MouseButton.NoButton
            for kind, pos, button, buttons in (
                (QEvent.Type.MouseButtonPress, start, left, left),
                (QEvent.Type.MouseMove, end, none, left),
                (QEvent.Type.MouseButtonRelease, end, left, none),
            ):
                event = QMouseEvent(kind, QPointF(pos), QPointF(widget.mapToGlobal(pos)),
                                    button, buttons, Qt.KeyboardModifier.NoModifier)
                QApplication.sendEvent(widget, event)

        for _ in range(15):
            wheel(rect.left(), 120)
        lo, hi = plot._domain()
        self.assertLess(hi - lo, 500)
        self.assertGreater(plot._x_for_value(162) - plot._x_for_value(100), 20)
        anchor_x = plot._x_for_value(140)
        wheel(anchor_x, 120)
        self.assertAlmostEqual(plot._x_for_value(140), anchor_x)
        wheel(anchor_x, -120)
        np.testing.assert_allclose(plot._domain(), (lo, hi), atol=1e-10)
        self.assertTrue(pan_bar.isEnabled())
        option = QStyleOptionSlider()
        pan_bar.initStyleOption(option)
        thumb = pan_bar.style().subControlRect(QStyle.ComplexControl.CC_ScrollBar, option,
                                               QStyle.SubControl.SC_ScrollBarSlider, pan_bar)
        start = thumb.center()
        end = QPoint(pan_bar.width() // 2, start.y())
        drag(pan_bar, start, end)
        panned_lo, panned_hi = plot._domain()
        self.assertGreater(panned_lo, 1000)
        self.assertAlmostEqual(panned_hi - panned_lo, hi - lo)
        QTest.keyClick(pan_bar, Qt.Key.Key_End)
        self.assertAlmostEqual(plot._domain()[1], 65535)
        QTest.keyClick(pan_bar, Qt.Key.Key_Home)
        np.testing.assert_allclose(plot._domain(), (lo, hi), atol=1e-10)
        self.assertEqual(first.contrast_limits, [100, 162])
        self.assertEqual(first.contrast_limits_range, [0, 65535])
        self.assertEqual(self.browser.channel_controls.cards[second].plot._domain(), tuple(second.contrast_limits_range))

        start = QPoint(round(plot._x_for_value(100)), round(rect.top()))
        end = QPoint(round(plot._x_for_value(125)), round(rect.top()))
        drag(plot, start, end)
        self.assertLessEqual(abs(first.contrast_limits[0] - 125), 1)
        self.assertEqual(first.contrast_limits[1], 162)
        card._fit_plot()
        self.assertEqual(plot._domain(), tuple(first.contrast_limits))
        card._full_plot()
        self.assertFalse(pan_bar.isEnabled())

    def test_real_layers_save_lut_transform_and_view_cache(self):
        v, w = self.viewer, self.browser
        images = self.add_file('two-channel.tif', (3, 20, 24), ('Z', 'Y', 'X'))
        self.assertEqual(tuple(v.layers), tuple(images))
        self.assertEqual(len(w._montage.views), 2)
        views = dict(w._montage.views)
        with TemporaryDirectory() as temp:
            saved = v.layers.save(temp)
            self.assertEqual(len(saved), 2)
            self.assertTrue(all('平铺' not in item for item in saved))
        card = w.channel_controls.cards[images[0]]
        enter(card.gamma.findChild(QLineEdit), '1.40')
        enter(card.opacity.findChild(QLineEdit), '0.50')
        self.assertAlmostEqual(images[0].gamma, 1.4)
        self.assertAlmostEqual(views[images[0]].visual.node.gamma, 1.4)
        self.assertAlmostEqual(views[images[0]].visual.node.opacity, 0.5)
        field = card.limit_fields[1]
        enter(field, '65535')
        self.assertEqual(card.plot._domain()[1], 65535)
        card._auto_contrast()
        self.assertEqual(card.plot._domain(), tuple(images[0].contrast_limits))
        black, white = images[0].contrast_limits
        target = (black + white) / 2
        rect = card.plot._plot_rect()
        start = QPoint(round(card.plot._x_for_value(black)), round(rect.top()))
        end = QPoint(round(card.plot._x_for_value(target)), round(rect.top()))
        QTest.mousePress(card.plot, Qt.MouseButton.LeftButton, pos=start)
        QTest.mouseMove(card.plot, end)
        QTest.mouseRelease(card.plot, Qt.MouseButton.LeftButton, pos=end)
        self.assertLess(abs(images[0].contrast_limits[0] - target), (white - black) / 20)
        combo = card.colormap.colormap_combobox
        combo.setCurrentIndex(combo.findData('cyan'))
        self.assertEqual(images[0].colormap.name, 'cyan')
        self.assertEqual(images[1].colormap.name, 'red')
        offset = views[images[0]].parent.transform.translate.copy()
        images[0].scale = (1, 2, 2)
        QTest.qWait(80)
        original = v.window._qt_viewer.canvas.layer_to_visual[images[0]]
        np.testing.assert_allclose(original.node.transform.matrix, views[images[0]].visual.node.transform.matrix)
        self.assertFalse(np.allclose(offset, views[images[0]].parent.transform.translate))
        offset = views[images[0]].parent.transform.translate.copy()
        images[0].data = np.ones((3, 40, 48), dtype='uint16')
        QTest.qWait(80)
        self.assertFalse(np.allclose(offset, views[images[0]].parent.transform.translate))
        w._buttons.buttons()[1].click()
        QTest.qWait(30)
        self.assertFalse(w._montage.root.visible)
        images[1].visible = True
        QTest.qWait(50)
        self.assertFalse(images[1].visible)
        w._buttons.buttons()[0].click()
        QTest.qWait(30)
        self.assertEqual(w._montage.views, views)
        self.assertTrue(w._montage.root.visible)
        self.assertEqual(tuple(v.layers), tuple(images))
        v.layers.remove(images[1])
        QTest.qWait(80)
        self.assertEqual(len(v.layers), 1)
        self.assertEqual(len(w._montage.views), 0)

    def test_document_dimensions_annotation_restore(self):
        v, w = self.viewer, self.browser
        tree = w.file_list

        def click_arrow(item):
            rect = tree.visualItemRect(item)
            pos = QPoint(rect.left() - tree.indentation() // 2, rect.center().y())
            QTest.mouseClick(tree.viewport(), Qt.MouseButton.LeftButton, pos=pos)

        def create(item, kind):
            button = tree.itemWidget(item, 1).findChild(QToolButton, f'new{kind}')
            self.assertFalse(button.icon().isNull())
            QTest.mouseClick(button, Qt.MouseButton.LeftButton)
            QTest.qWait(150)
            return v.layers.selection.active

        long = self.add_file('long.tif', (3, 5, 20, 24), ('T', 'Z', 'Y', 'X'))
        v.dims.set_current_step((0, 1), (2, 4))
        QTest.qWait(50)
        short = self.add_file('short.tif', (2, 20, 24), ('Z', 'Y', 'X'))
        self.assertEqual(v.dims.ndim, 3)
        self.assertEqual(v.dims.nsteps[0], 2)
        self.assertFalse(any(x._slice.empty for x in short))
        long[0].visible = True
        self.assertEqual(tuple(v.layers), tuple(short))
        main = tree.topLevelItem(0)
        self.assertFalse(main.isExpanded())
        click_arrow(main)
        self.assertTrue(main.isExpanded())
        self.assertEqual(tuple(v.layers), tuple(short))
        click_arrow(main)
        self.assertFalse(main.isExpanded())
        labels = create(main, 'Labels')
        self.assertEqual(tuple(v.layers), (*long, labels))
        self.assertEqual(tuple(v.dims.current_step[:2]), (2, 4))
        self.assertEqual(type(labels).__name__, 'Labels')
        self.assertTrue(labels.visible)
        self.assertTrue(w._native_controls.isVisible())
        self.assertFalse(w._montage.root.visible)
        main = tree.topLevelItem(0)
        self.assertTrue(main.isExpanded())
        self.assertEqual(main.childCount(), 1)
        child = main.child(0)
        self.assertEqual(child.checkState(0), Qt.CheckState.Checked)
        click_arrow(main)
        self.assertFalse(main.isExpanded())
        self.assertIs(v.layers.selection.active, labels)
        click_arrow(main)
        self.assertTrue(main.isExpanded())
        self.assertIs(tree.currentItem(), child)
        self.assertGreater(tree.visualItemRect(child).left(), tree.visualItemRect(main).left())
        option = QStyleOptionViewItem()
        option.initFrom(tree)
        option.rect = tree.visualItemRect(child)
        option.widget = tree
        tree.itemDelegateForColumn(0).initStyleOption(option, tree.indexFromItem(child))
        box = tree.style().subElementRect(QStyle.SubElement.SE_ItemViewItemCheckIndicator, option, tree)
        QTest.mouseClick(tree.viewport(), Qt.MouseButton.LeftButton, pos=box.center())
        self.assertFalse(labels.visible)
        self.assertEqual(child.checkState(0), Qt.CheckState.Unchecked)
        self.assertIs(tree.currentItem(), main)
        QTest.mouseClick(tree.viewport(), Qt.MouseButton.LeftButton, pos=box.center())
        self.assertTrue(labels.visible)
        self.assertIs(tree.currentItem(), main)
        labels.data.flat[0] = 3
        points = create(tree.topLevelItem(0), 'Points')
        self.assertEqual(type(points).__name__, 'Points')
        shapes = create(tree.topLevelItem(0), 'Shapes')
        self.assertEqual(type(shapes).__name__, 'Shapes')
        tree.setCurrentItem(tree.topLevelItem(1))
        QTest.qWait(120)
        self.assertNotIn(labels, v.layers)
        tree.setCurrentItem(tree.topLevelItem(0).child(0))
        QTest.qWait(120)
        self.assertIs(v.layers.selection.active, labels)
        self.assertIn(labels, v.layers)
        self.assertEqual(labels.data.flat[0], 3)
        w._buttons.buttons()[0].click()
        w._close_browser()
        QTest.qWait(120)
        self.assertEqual(set(v.layers), set(long + short + [labels, points, shapes]))
        self.assertIsNotNone(v.layers.selection.active)
        self.assertFalse(v.window._qt_viewer.dockLayerControls.isHidden())
        self.dock.show()
        QTest.qWait(150)
        self.assertIn(labels, w._scene.annotations)

    def test_windows_appearance_switches_native_theme(self):
        settings = get_plugin_settings(PLUGIN_NAME).appearance
        self.addCleanup(setattr, settings, 'mode', settings.mode)
        box = self.browser.appearance
        self.assertEqual(box.currentText(), 'Follow System')
        with patch('napari_lutify._widget._system_color_mode', return_value='light') as system_mode:
            QTest.qWait(1150)
            self.assertEqual(self.viewer.theme, 'lutify-windows-light')
            system_mode.return_value = 'dark'
            QTest.qWait(1150)
            self.assertEqual(self.viewer.theme, 'lutify-windows-dark')
            self.assertEqual(box.currentText(), 'Follow System')
            for label in ('Light', 'Dark', 'Follow System'):
                index = box.findText(label)
                box.setCurrentIndex(index)
                box.activated.emit(index)
                expected = 'dark' if label == 'Follow System' else label.lower()
                self.assertEqual(self.viewer.theme, f'lutify-windows-{expected}')
                self.assertEqual(settings.mode, label)
                self.assertEqual(self.browser._appearance_timer.isActive(), label == 'Follow System')

    def test_single_and_multiseries_import(self):
        v, w = self.viewer, self.browser
        with TemporaryDirectory() as temp:
            single = Path(temp) / 'single.ome.tif'
            tifffile.imwrite(single, np.ones((3, 10, 12), dtype='uint16'), ome=True,
                             photometric='minisblack', metadata={'axes': 'ZYX', 'PhysicalSizeX': 0.1,
                                                                  'PhysicalSizeY': 0.1, 'PhysicalSizeZ': 0.5})
            self.open_file(single)
            self.assertEqual(w.file_list.topLevelItemCount(), 1)
            self.assertEqual(len(v.layers), 1)
            np.testing.assert_allclose(v.layers[0].scale, (0.5, 0.1, 0.1))
            self.assertTrue(all(str(unit) == 'micrometer' for unit in v.layers[0].units))
            source = v.layers[0]
            label = v.add_labels(np.zeros((3, 10, 12), dtype='uint8'), name='derived mask')
            QTest.qWait(100)
            np.testing.assert_allclose(label.scale, source.scale)
            self.assertEqual(label.units, source.units)
            multi = Path(temp) / 'multi.ome.tif'
            write_multiseries(multi)
            self.open_file(multi)
            self.assertEqual(w.file_list.topLevelItemCount(), 2)
            self.assertEqual(w.series_box.count(), 2)
            self.assertEqual(len(v.layers), 3)
            names = [button.text() for button in w._buttons.buttons()]
            self.assertEqual(len(names), len(set(names)))
            self.assertTrue(all(card.plot._domain() == tuple(layer.contrast_limits)
                                for layer, card in w.channel_controls.cards.items()))
            tree = w.file_list
            main = tree.topLevelItem(1)
            tree.itemWidget(main, 1).findChild(QToolButton, 'newLabels').click()
            QTest.qWait(100)
            first_series_labels = v.layers.selection.active
            w.series_box.setCurrentIndex(1)
            QTest.qWait(100)
            self.assertEqual(len(v.layers), 1)
            self.assertEqual(v.layers[0].data.shape, (2, 8, 9))
            main = tree.topLevelItem(1)
            tree.itemWidget(main, 1).findChild(QToolButton, 'newPoints').click()
            QTest.qWait(100)
            main = tree.topLevelItem(1)
            self.assertEqual(main.childCount(), 2)
            tree.setCurrentItem(main.child(0))
            QTest.qWait(100)
            self.assertEqual(w.series_box.currentIndex(), 0)
            self.assertIs(v.layers.selection.active, first_series_labels)
            with patch.object(QMessageBox, 'question', return_value=QMessageBox.StandardButton.Yes):
                w._close_file()
            QTest.qWait(80)
            self.assertEqual(w.file_list.topLevelItemCount(), 1)
            self.assertEqual(v.layers[0].data.shape, (3, 10, 12))
            self.assertIn(label, v.layers)


if __name__ == '__main__':
    unittest.main(verbosity=2)
