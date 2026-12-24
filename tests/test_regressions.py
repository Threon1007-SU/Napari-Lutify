"""Regression coverage for the original v0.1.2 audit findings."""
import csv
import gc
import json
import os
os.environ['NAPARI_CONFIG'] = ''

from pathlib import Path
from collections import namedtuple
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

import dask.array as da
import numpy as np
import tifffile
from napari import Viewer
from napari.layers._source import layer_source
from napari.layers.utils._link_layers import get_linked_layers
from napari.settings import get_plugin_settings
from qtpy.QtCore import QEvent, QPoint, QPointF, Qt, QTimer
from qtpy.QtGui import QContextMenuEvent, QMouseEvent, QWheelEvent
from qtpy.QtTest import QTest
from qtpy.QtWidgets import (
    QApplication, QDialogButtonBox, QFileDialog, QLineEdit, QListWidget, QMessageBox,
    QStyle, QStyleOptionSlider, QStyleOptionViewItem, QToolButton,
)

from napari_lutify._reader import PLUGIN_NAME, _read_tiff, _source_color, get_reader, known_wavelength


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


def write_tiff_with_missing_channel_plane(path):
    entries = ((0, 0, 10), (0, 1, 30), (1, 1, 80))
    tiff_data = ''.join(f'<TiffData IFD="{i}" FirstT="{t}" FirstC="{c}" PlaneCount="1"/>'
                        for i, (t, c, _) in enumerate(entries))
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">'
        '<Image ID="Image:0"><Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint16" '
        'SizeX="80" SizeY="60" SizeZ="1" SizeC="2" SizeT="2">'
        '<Channel ID="Channel:0:0" SamplesPerPixel="1"/><Channel ID="Channel:0:1" SamplesPerPixel="1"/>'
        f'{tiff_data}</Pixels></Image></OME>'
    )
    with tifffile.TiffWriter(path, ome=False) as file:
        for i, (_, _, value) in enumerate(entries):
            file.write(np.full((60, 80), value, dtype=np.uint16), description=xml if i == 0 else None,
                       photometric='minisblack', metadata=None)


def enter(field, text):
    QTest.mouseClick(field, Qt.MouseButton.LeftButton)
    field.selectAll()
    QTest.keyClicks(field, text)
    QTest.keyClick(field, Qt.Key.Key_Return)
    QTest.qWait(30)


def send_mouse(widget, kind, point, button, buttons):
    pos = QPointF(*point)
    event = QMouseEvent(kind, pos, QPointF(widget.mapToGlobal(pos.toPoint())),
                        button, buttons, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(widget, event)


class ReaderTests(unittest.TestCase):
    def test_nd2_namedtuple_color(self):
        color = namedtuple('Color', 'r g b a')(0, 0, 255, 1.0)
        self.assertEqual(_source_color({'channel': {'color': color}}), '#0000ff')

    def test_numeric_channel_name_takes_precedence_over_filter_excitation(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'conflicting-excitation.ome.tif'
            data = np.stack([np.full((8, 9), value, dtype=np.uint16) for value in (11, 22, 33)])
            tifffile.imwrite(path, data, ome=True, photometric='minisblack', metadata={
                'axes': 'CYX',
                'Channel': {'Name': ['561', 'GFP 488 nm', 'DAPI'], 'ExcitationWavelength': [561, 405, 405]},
            })
            layers = _read_tiff(str(path))
            self.assertEqual([options['name'] for _, options, _ in layers], ['561', '488', '405'])
            self.assertEqual([options['colormap'] for _, options, _ in layers], ['red', 'green', 'blue'])
            self.assertEqual(layers[1][1]['metadata']['channel_excitation_nm'], 405.0)
            np.testing.assert_array_equal(layers[1][0].compute(), data[1])
            self.assertEqual(known_wavelength(' 488 nm ', 405), '488')
            self.assertEqual(known_wavelength('488-GFP', 405), '488')
            self.assertEqual(known_wavelength('405 nm / 488 nm', 405), '405')
            self.assertIsNone(known_wavelength('405 nm / 488 nm'))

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

    def child_menu_action(self, item, *titles, enabled=True):
        tree = self.browser.file_list
        tree.scrollToItem(item)
        QTest.qWait(30)
        viewport = tree.viewport()
        position = tree.visualItemRect(item).center()
        result = []

        def choose():
            popup = QApplication.activePopupWidget()
            try:
                self.assertIsNotNone(popup, 'The native layer menu did not open')
                names = [a.text().replace('&', '') for a in popup.actions() if a.isVisible() and not a.isSeparator()]
                self.assertIn('Duplicate Layer', names)
                self.assertIn('Visualization', names)
                self.assertEqual(names.count('Delete'), 1)
                self.assertEqual(names[-1], 'Delete')
                menu = popup
                for title in titles:
                    action = next(a for a in menu.actions() if a.text().replace('&', '') == title)
                    self.assertTrue(action.isVisible(), title)
                    self.assertEqual(action.isEnabled(), enabled, title)
                    menu = action.menu()
                if enabled and titles == ('Delete',):
                    QTest.mouseClick(popup, Qt.MouseButton.LeftButton, pos=popup.actionGeometry(action).center())
                elif enabled:
                    action.trigger()
                result.append(None)
            except Exception as error:
                result.append(error)
            finally:
                if popup is not None:
                    popup.close()

        QTimer.singleShot(100, choose)
        event = QContextMenuEvent(QContextMenuEvent.Reason.Mouse, position, viewport.mapToGlobal(position))
        QApplication.sendEvent(viewport, event)
        QTest.qWait(120)
        self.assertTrue(result)
        if result[0] is not None:
            raise result[0]

    def test_file_context_menu_preserves_native_channel_actions(self):
        v, b = self.viewer, self.browser
        first, second = self.add_file('first.tif', (48, 64), ('Y', 'X'))
        key = b._current
        b._select_channel(second)
        points = v.add_points([[5, 6]])
        QTest.qWait(120)
        self.child_menu_action(b._file_items[key], 'Visualization', 'Bounding Box')
        self.assertTrue(second.bounding_box.visible)
        self.assertFalse(first.bounding_box.visible)
        self.assertFalse(points.bounding_box.visible)
        self.child_menu_action(b._child_items[points], 'Visualization', 'Bounding Box')
        self.assertTrue(points.bounding_box.visible)
        other = self.add_file('other.tif', (48, 64), ('Y', 'X'))
        self.child_menu_action(b._file_items[key], 'Duplicate Layer')
        self.assertEqual(b._current, key)
        self.assertEqual(b._scene.annotations, [points])
        self.assertEqual(len(b._scene.images), 3)
        self.assertEqual(b._scene.images[2].name, '561 copy')
        self.assertNotIn(other[0], v.layers)
        self.child_menu_action(b._child_items[points], 'Delete')
        self.assertNotIn(points, v.layers)
        self.assertIn(second, v.layers)

    def test_file_context_menu_convert_only_image_round_trip(self):
        v, b = self.viewer, self.browser
        with layer_source(path='single.tif'):
            layer = v.add_image(np.ones((48, 64), dtype=np.uint16), name='488')
        QTest.qWait(140)
        key, scene = b._current, b._scene
        self.child_menu_action(b._file_items[key], 'Convert to Labels')
        self.assertIs(b._scene, scene)
        self.assertEqual(b._current, key)
        self.assertEqual(v.layers[0]._type_string, 'labels')
        self.child_menu_action(b._child_items[v.layers[0]], 'Convert to Image')
        self.assertEqual(b._current, key)
        self.assertEqual(scene.images, [v.layers[0]])
        np.testing.assert_array_equal(v.layers[0].data, layer.data)

    def test_delete_child_layers_preserves_channel_and_locks(self):
        v, b = self.viewer, self.browser
        images = self.add_file('annotations.tif', (48, 64), ('Y', 'X'))
        b._select_channel(images[0])
        shape = v.add_shapes(ndim=2)
        points = v.add_points([[5, 6]])
        labels = v.add_labels(np.ones((48, 64), dtype=np.uint8))
        QTest.qWait(150)
        points.locked = True
        self.child_menu_action(b._child_items[points], 'Delete', enabled=False)
        self.child_menu_action(b._child_items[shape], 'Delete')
        self.assertNotIn(shape, v.layers)
        self.assertNotIn(shape, b._child_items)
        self.assertIn(points, v.layers)
        self.assertIn(labels, v.layers)
        self.assertIs(b._channel, images[0])
        points.locked = False
        b.file_list.setCurrentItem(b._child_items[points])
        b._child_items[labels].setSelected(True)
        QTest.qWait(100)
        self.assertEqual(set(v.layers.selection), {points, labels})
        self.child_menu_action(b._child_items[points], 'Delete')
        self.assertEqual(list(v.layers), images)
        self.assertFalse(b._child_items)
        self.assertIs(b._channel, images[0])
        self.assertEqual([image.visible for image in images], [True, False])

    def test_delete_file_targets_clicked_group_and_leaves_disk_untouched(self):
        v, b = self.viewer, self.browser
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'series.ome.tif'
            write_multiseries(path)
            original = path.read_bytes()
            self.open_file(path)
            b._create_child(b._current, 'Shapes')
            QTest.qWait(130)
            key = b._current
            group = b._groups[key]
            layers = [layer for scene in group.scenes.values() for layer in scene.layers]
            other = self.add_file('other.tif', (48, 64), ('Y', 'X'))
            current = b._current
            with patch.object(QMessageBox, 'question', return_value=QMessageBox.StandardButton.No) as question:
                self.child_menu_action(b._file_items[key], 'Delete')
                self.assertIn(path.name, question.call_args.args[2])
                self.assertIn('unsaved child layers', question.call_args.args[2])
                self.assertEqual(question.call_args.args[-1], QMessageBox.StandardButton.No)
            self.assertIn(key, b._groups)
            self.assertEqual(b._current, current)
            with patch.object(QMessageBox, 'question', return_value=QMessageBox.StandardButton.Yes):
                self.child_menu_action(b._file_items[key], 'Delete')
                self.assertNotIn(key, b._groups)
                self.assertTrue(all(layer not in b._membership for layer in layers))
                self.assertEqual(list(v.layers), other)
                self.assertEqual(path.read_bytes(), original)
                self.child_menu_action(b._file_items[current], 'Delete')
            self.assertFalse(b._groups)
            self.assertFalse(v.layers)
            self.assertEqual(b.file_list.topLevelItemCount(), 0)

    def test_switch_immediately_after_batch_import_and_reuse_lut(self):
        v, b = self.viewer, self.browser
        tree, panel = b.file_list, b.channel_controls
        with TemporaryDirectory() as temp:
            paths = [Path(temp) / f'{i}.ome.tif' for i in range(3)]
            for path in paths:
                write_multiseries(path)
            b.open_paths(paths)
            first, second, last = b._groups
            layer = b._scene.images[0]
            card = panel.cards[layer]
            layer.gamma = 1.5
            batches = []
            v.layers.events.end_batch.connect(lambda event: batches.append(tuple(v.layers)))
            for key in (first, second, first):
                tree.setCurrentItem(b._file_items[key])
            QTest.qWait(150)
            self.assertEqual(b._current, first)
            self.assertEqual(batches, [()])
            self.assertFalse(card.isVisible())
            for key in (second, last, first, last):
                tree.setCurrentItem(b._file_items[key])
                QTest.qWait(120)
                self.assertEqual(b._current, key)
                self.assertEqual(tuple(v.layers), tuple(b._groups[key].layers))
                self.assertEqual(tuple(panel.cards), tuple(b._scene.images))
            QTest.qWait(100)
            self.assertIs(panel.cards[layer], card)
            self.assertAlmostEqual(card.gamma.value(), 1.5)
            self.assertFalse(card.plot.pixmap().isNull())
            rendered = card.plot.pixmap().cacheKey()
            layer.gamma = 1.2
            QTest.qWait(100)
            self.assertNotEqual(card.plot.pixmap().cacheKey(), rendered)
            closed = set(b._groups[first].layers)
            b._remove_file(first)
            self.assertFalse(closed.intersection(panel._inactive))
            self.assertIs(panel.cards[layer], card)

    def test_switch_during_native_import_keeps_latest_click_and_shapes(self):
        v, b = self.viewer, self.browser
        images = self.add_file('first.nd2', (8, 30, 40), ('T', 'Y', 'X'))
        shape = v.add_shapes([np.array([[1, 2], [6, 9], [5, 4]])], shape_type='polygon')
        QTest.qWait(100)
        first = b._current
        v.dims.set_current_step(0, 5)
        self.add_file('second.nd2', (6, 25, 35), ('T', 'Y', 'X'))
        second = b._current
        v.dims.set_current_step(0, 3)
        with layer_source(path='third.nd2'):
            third = v.add_image(np.ones((12, 10), dtype=np.float32))
        self.assertTrue(b._refresh_timer.isActive())
        b.file_list.setCurrentItem(b._child_items[shape])
        QTest.qWait(180)
        self.assertEqual(b._current, first)
        self.assertEqual(list(v.layers), [*images, shape])
        self.assertIs(v.layers.selection.active, shape)
        self.assertEqual(v.dims.current_step[0], 5)
        self.assertEqual(shape.nshapes, 1)
        self.assertIn(third, b._membership)
        b.file_list.setCurrentItem(b._file_items[second])
        QTest.qWait(150)
        self.assertEqual(b._current, second)
        self.assertEqual(v.dims.current_step[0], 3)
        self.assertIsNone(b._pending)

    def test_nd2_starts_at_first_frame_and_restores_last_step(self):
        v, b = self.viewer, self.browser
        dims = v.dims
        data = np.zeros((3, 9, 5, 32, 48), dtype=np.uint16)
        layers = [(data, {'name': '488', 'axis_labels': ('P', 'T', 'Z', 'Y', 'X')}, 'image')]
        with patch('napari_lutify._widget.read_microscopy', return_value=layers):
            self.open_file(Path('stack.ND2'))
        key = b._current
        self.assertEqual(dims.current_step[:3], (1, 0, 2))
        dims.set_current_step(1, 6)
        self.add_file('other.tif', (9, 32, 48), ('T', 'Y', 'X'))
        self.assertEqual(dims.current_step[0], 4)
        b.file_list.setCurrentItem(b._file_items[key])
        QTest.qWait(150)
        self.assertEqual(dims.current_step[:3], (1, 6, 2))
        self.add_file('native.nd2', (9, 32, 48), ('T', 'Y', 'X'))
        self.assertEqual(dims.current_step[0], 0)
        self.add_file('zstack.nd2', (9, 32, 48), ('Z', 'Y', 'X'))
        self.assertEqual(dims.current_step[0], 0)

    def test_child_context_menu_uses_native_actions_on_the_clicked_file(self):
        viewer, browser = self.viewer, self.browser
        channels = self.add_file('annotations.tif', (40, 50), ('Y', 'X'))
        labels = viewer.add_labels(np.full((40, 50), 7, dtype=np.uint8), name='Mask')
        top = viewer.add_labels(np.full((40, 50), 3, dtype=np.uint8), name='Top mask')
        QTest.qWait(125)
        other = self.add_file('second.tif', (40, 50), ('Y', 'X'))
        self.assertEqual(list(viewer.layers), other)

        self.child_menu_action(browser._child_items[labels], 'Duplicate Layer')
        self.assertEqual(list(viewer.layers)[:2], channels)
        copy = next(layer for layer in browser._scene.annotations if layer not in (labels, top))
        np.testing.assert_array_equal(copy.data, labels.data)
        self.assertEqual(browser._membership[copy], browser._membership[labels])
        self.assertIs(browser._child_items[copy].parent(), browser._child_items[labels].parent())
        expected_order = [*channels, labels, copy, top]
        self.assertEqual(list(viewer.layers), expected_order)
        tree = browser.file_list
        tree.setCurrentItem(browser._file_items[browser._membership[other[0]][0]])
        QTest.qWait(90)
        tree.setCurrentItem(browser._child_items[labels])
        QTest.qWait(90)
        self.assertEqual(list(viewer.layers), expected_order)

        self.child_menu_action(browser._child_items[labels], 'Hide All Selected Layers')
        self.assertFalse(labels.visible)
        self.assertTrue(copy.visible)
        self.assertEqual(browser._child_items[labels].checkState(0), Qt.CheckState.Unchecked)
        self.child_menu_action(browser._child_items[labels], 'Show All Selected Layers')
        self.assertEqual(browser._child_items[labels].checkState(0), Qt.CheckState.Checked)
        self.child_menu_action(browser._child_items[labels], 'Visualization', 'Bounding Box')
        self.assertTrue(labels.bounding_box.visible)
        self.assertFalse(copy.bounding_box.visible)
        self.child_menu_action(browser._child_items[labels], 'Convert data type', 'Convert to uint16')
        self.assertEqual(labels.data.dtype, np.dtype('uint16'))
        self.assertEqual(copy.data.dtype, np.dtype('uint8'))

        self.child_menu_action(browser._child_items[labels], 'Convert to Image')
        image = next(layer for layer in browser._scene.annotations if layer not in (copy, top))
        self.assertEqual(image._type_string, 'image')
        self.assertNotIn(labels, viewer.layers)
        self.assertEqual(browser._scene.images, channels)
        self.assertIs(browser._child_items[image].parent(), browser._child_items[copy].parent())
        self.assertEqual(browser.file_list.topLevelItemCount(), 2)
        self.child_menu_action(browser._child_items[image], 'Convert to Labels')
        label = next(layer for layer in browser._scene.annotations if layer not in (copy, top))
        self.assertEqual(label._type_string, 'labels')
        np.testing.assert_array_equal(label.data, copy.data)

    def test_child_context_menu_links_multi_selection_within_one_series(self):
        viewer, browser = self.viewer, self.browser
        self.add_file('links.tif', (40, 50), ('Y', 'X'))
        first = viewer.add_points([[4, 6]], name='First points')
        second = viewer.add_points([[10, 12]], name='Second points')
        QTest.qWait(130)
        tree = browser.file_list
        first_row, second_row = browser._child_items[first], browser._child_items[second]

        def click(row, modifiers=Qt.KeyboardModifier.NoModifier):
            QTest.mouseClick(tree.viewport(), Qt.MouseButton.LeftButton, modifiers,
                             tree.visualItemRect(row).center())
            QTest.qWait(90)

        click(first_row)
        click(second_row, Qt.KeyboardModifier.ControlModifier)
        self.assertEqual(set(viewer.layers.selection), {first, second})
        self.child_menu_action(first_row, 'Link Layers')
        self.assertIn(second, get_linked_layers(first))
        self.child_menu_action(second_row, 'Unlink Layers')
        self.assertNotIn(second, get_linked_layers(first))
        click(first_row)
        click(second_row, Qt.KeyboardModifier.ShiftModifier)
        self.assertEqual(set(viewer.layers.selection), {first, second})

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
            self.assertEqual(button.cursor().shape(), Qt.CursorShape.PointingHandCursor)
            self.assertIn(f'New {kind}', button.toolTip())
            QTest.mouseClick(button, Qt.MouseButton.LeftButton)
            QTest.qWait(150)
            return v.layers.selection.active

        long = self.add_file('long.tif', (3, 5, 20, 24), ('T', 'Z', 'Y', 'X'))
        v.dims.set_current_step((0, 1), (2, 4))
        QTest.qWait(50)
        short = self.add_file('short.tif', (2, 20, 24), ('Z', 'Y', 'X'))
        panel_geometry = (self.dock.geometry(), tree.mapToGlobal(QPoint()), tree.size())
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
        self.assertTrue(v.window._qt_viewer.controls.isVisible())
        self.assertTrue(w._controls_dock.isVisible())
        self.assertEqual((self.dock.geometry(), tree.mapToGlobal(QPoint()), tree.size()), panel_geometry)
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
        QTest.qWait(75)
        self.assertFalse(labels.visible)
        self.assertEqual(child.checkState(0), Qt.CheckState.Unchecked)
        self.assertIs(tree.currentItem(), main)
        self.assertEqual((self.dock.geometry(), tree.mapToGlobal(QPoint()), tree.size()), panel_geometry)
        QTest.mouseClick(tree.viewport(), Qt.MouseButton.LeftButton, pos=box.center())
        self.assertTrue(labels.visible)
        self.assertIs(tree.currentItem(), main)
        tree.setCurrentItem(child)
        QTest.qWait(75)
        self.assertIs(w._control_pages.currentWidget(), w._editing_page)
        self.assertEqual((self.dock.geometry(), tree.mapToGlobal(QPoint()), tree.size()), panel_geometry)
        tree.setCurrentItem(main)
        QTest.qWait(75)
        self.assertIs(w._control_pages.currentWidget(), w.channel_controls)
        self.assertEqual((self.dock.geometry(), tree.mapToGlobal(QPoint()), tree.size()), panel_geometry)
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
        self.assertIs(v.window._qt_viewer.dockLayerControls.widget(), v.window._qt_viewer.controls)
        self.dock.show()
        QTest.qWait(150)
        self.assertIn(labels, w._scene.annotations)

    def test_shape_creation_and_selection_preserve_view(self):
        v, b = self.viewer, self.browser
        images = self.add_file('shapes.tif', (4, 256, 320), ('T', 'Y', 'X'))
        tree, camera = b.file_list, v.scene.camera
        canvas = b._qt_viewer.canvas.native
        main = tree.topLevelItem(0)
        button = tree.itemWidget(main, 1).findChild(QToolButton, 'newShapes')

        def state():
            return (tuple(camera.center), camera.zoom, tuple(v.dims.current_step), canvas.size(),
                    canvas.mapToGlobal(QPoint()), b._montage.root.visible)

        def select(item, expected):
            tree.scrollToItem(item)
            QTest.qWait(30)
            QTest.mouseClick(tree.viewport(), Qt.MouseButton.LeftButton, pos=tree.visualItemRect(item).center())
            QTest.qWait(100)
            self.assertEqual(state(), expected)

        for channel in (None, images[0]):
            b._select_channel(channel)
            v.dims.set_current_step(0, 2)
            camera.zoom *= 1.4
            camera.center = (0, 85, 126)
            QTest.qWait(100)
            before = state()
            with patch.object(b, '_fit', wraps=b._fit) as fit:
                QTest.mouseClick(button, Qt.MouseButton.LeftButton)
                QTest.qWait(160)
                shape = v.layers.selection.active
                self.assertEqual(shape._type_string, 'shapes')
                self.assertIs(tree.itemWidget(main, 1).findChild(QToolButton, 'newShapes'), button)
                self.assertEqual(state(), before)
                shape.mode = 'add_rectangle'
                overlay = b._measurements
                tile = overlay.tiles[channel]
                world = tile.reference.to_world(np.array(((55, 80), (110, 150))))
                start, end = overlay._project(overlay._transform(), world)
                left, none = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton
                send_mouse(canvas, QEvent.Type.MouseButtonPress, start, left, left)
                send_mouse(canvas, QEvent.Type.MouseMove, end, none, left)
                send_mouse(canvas, QEvent.Type.MouseButtonRelease, end, left, none)
                QTest.qWait(90)
                self.assertEqual(len(shape.data), 1)
                self.assertEqual(state(), before)
                select(main, before)
                self.assertIs(b._control_pages.currentWidget(), b.channel_controls)
                select(b._child_items[shape], before)
                self.assertIs(v.layers.selection.active, shape)
                camera.zoom *= 1.15
                camera.center = (0, 44, 133)
                QTest.qWait(80)
                adjusted = state()
                select(main, adjusted)
                fit.assert_not_called()

    def test_shape_buttons_have_native_pixmaps_after_repaint(self):
        b = self.browser
        images = self.add_file('icons.tif', (160, 200), ('Y', 'X'))
        tree = b.file_list
        parent = tree.topLevelItem(0)
        row = tree.itemWidget(parent, 1)
        add = row.findChild(QToolButton, 'newShapes')
        for _ in range(3):
            QTest.mouseClick(add, Qt.MouseButton.LeftButton)
            QTest.qWait(120)
            shape = self.viewer.layers.selection.active
            self.assertEqual(shape._type_string, 'shapes')
            gc.collect()
            buttons = [*row.findChildren(QToolButton), b._measurements.select_button,
                       *b._measurements.tool_buttons.values()]
            for button in buttons:
                icon = button.icon()
                self.assertIn(button.iconSize(), icon.availableSizes())
                self.assertFalse(icon.pixmap(button.iconSize()).isNull())
                button.repaint()
            shape.mode = 'add_rectangle'
            overlay = b._measurements
            tile = overlay.tiles[images[0]]
            world = tile.reference.to_world(np.array(((30, 50), (80, 100)))) + tile.tile.offset
            start, end = overlay._project(overlay._transform(), world)
            left, none = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton
            send_mouse(overlay.canvas.native, QEvent.Type.MouseButtonPress, start, left, left)
            send_mouse(overlay.canvas.native, QEvent.Type.MouseMove, end, none, left)
            send_mouse(overlay.canvas.native, QEvent.Type.MouseButtonRelease, end, left, none)
            self.assertEqual(len(shape.data), 0)
            self.viewer.layers.remove(shape)
            QTest.qWait(110)
            self.assertIs(tree.itemWidget(tree.topLevelItem(0), 1), row)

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

    def test_scale_bars_and_rulers_follow_metadata_and_zoom(self):
        viewer, browser = self.viewer, self.browser
        overlay = browser._measurements
        canvas = overlay.canvas.native
        settings = overlay.settings
        self.addCleanup(setattr, settings, 'show_scale_bars', settings.show_scale_bars)
        self.addCleanup(setattr, settings, 'ruler_units', settings.ruler_units)
        with TemporaryDirectory() as temp:
            image = Path(temp) / 'calibrated.ome.tif'
            tifffile.imwrite(image, np.zeros((2, 160, 192), dtype='uint16'), ome=True,
                             photometric='minisblack',
                             metadata={'axes': 'CYX', 'PhysicalSizeX': 0.25, 'PhysicalSizeY': 0.5})
            self.open_file(image)
            self.assertEqual(len(overlay.bars), 3)
            initial = overlay.bars[0].text.text
            viewer.scene.camera.zoom *= 2.5
            QTest.qWait(100)
            self.assertTrue(overlay.bars)
            self.assertNotEqual(overlay.bars[0].text.text, initial)
            browser._buttons.buttons()[1].click()
            QTest.qWait(100)
            self.assertEqual(len(overlay.bars), 1)

            def measure(tile):
                world = tile.reference.to_world(np.array([[36, 40], [60, 72]])) + tile.tile.offset
                overlay.tool_actions['ruler'].trigger()
                for x, y in overlay._project(overlay._transform(), world):
                    QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=QPoint(round(x), round(y)))
                QTest.qWait(60)
                return overlay.dimensions[-1].text.text

            label = measure(next(iter(overlay.tiles.values())))
            value, unit = label.split()
            self.assertEqual(unit, 'µm')
            self.assertAlmostEqual(float(value), np.hypot(24 * 0.5, 32 * 0.25), delta=0.3)
            overlay.unit_actions['Pixels'].trigger()
            QTest.qWait(50)
            value, unit = overlay.dimensions[0].text.text.split()
            self.assertEqual(unit, 'px')
            self.assertAlmostEqual(float(value), 40, delta=0.5)
            result = browser.results.table.item(0, 4).text().split()
            self.assertEqual(result[1], unit)
            self.assertAlmostEqual(float(result[0]), float(value), delta=0.05)
            target = Path(temp) / 'ruler.csv'
            with patch.object(QFileDialog, 'getSaveFileName', return_value=(str(target), 'CSV')):
                browser.results.export_button.click()
            with target.open(encoding='utf-8-sig', newline='') as file:
                row = next(csv.DictReader(file))
            self.assertEqual(row['unit'], 'px')
            self.assertAlmostEqual(float(row['value']), float(value), delta=0.05)
            overlay.bar_action.trigger()
            QTest.qWait(50)
            self.assertEqual(len(overlay.bars), 0)
            self.assertEqual(len(overlay.dimensions), 1)
            overlay.bar_action.trigger()
            overlay.unit_actions['Physical Length'].trigger()
            QTest.qWait(50)
            self.assertEqual(len(overlay.bars), 1)
            QTest.keyClick(canvas, Qt.Key.Key_Escape)
            self.assertIsNone(overlay.active_tool)

            no_scale = Path(temp) / 'uncalibrated.ome.tif'
            tifffile.imwrite(no_scale, np.zeros((160, 192), dtype='uint16'), ome=True,
                             photometric='minisblack', metadata={'axes': 'YX'})
            self.open_file(no_scale)
            self.assertEqual(len(overlay.bars), 0)
            self.assertEqual(len(overlay.dimensions), 0)
            value, unit = measure(next(iter(overlay.tiles.values()))).split()
            self.assertEqual(unit, 'px')
            self.assertAlmostEqual(float(value), 40, delta=0.5)
            overlay.clear_action.trigger()
            QTest.qWait(50)
            self.assertEqual(len(overlay.dimensions), 0)

    def test_line_and_lasso_measure_current_raw_channels(self):
        viewer, browser = self.viewer, self.browser
        overlay = browser._measurements
        select = overlay.select_button
        line = overlay.tool_buttons['line']
        lasso = overlay.tool_buttons['lasso']
        self.assertLess(select.mapToGlobal(QPoint()).y(), line.mapToGlobal(QPoint()).y())
        self.assertLess(line.mapToGlobal(QPoint()).y(), lasso.mapToGlobal(QPoint()).y())
        self.assertLess(line.mapToGlobal(QPoint(line.width(), 0)).x(), browser.file_list.mapToGlobal(QPoint()).x())
        self.assertFalse(line.icon().isNull())
        self.assertFalse(lasso.icon().isNull())
        rows, columns = np.indices((80, 100))
        values = (2 * rows + 3 * columns)[None, None, :, :]
        data = (values + np.arange(2)[:, None, None, None] * 1000
                + np.arange(2)[None, :, None, None] * 100).astype('uint16')
        with TemporaryDirectory() as temp:
            image = Path(temp) / 'gradient.ome.tif'
            tifffile.imwrite(image, data, ome=True, photometric='minisblack',
                             metadata={'axes': 'TCYX', 'PhysicalSizeX': 0.25, 'PhysicalSizeY': 0.5})
            self.open_file(image)
            viewer.dims.set_current_step(0, 1)
            viewer.layers[0].contrast_limits = (1290, 1330)
            viewer.layers[0].gamma = 1.8
            QTest.qWait(120)

            def position(points):
                tile = overlay.tiles[None]
                return overlay._project(overlay._transform(), tile.reference.to_world(np.asarray(points)))

            QTest.mouseClick(line, Qt.MouseButton.LeftButton)
            self.assertEqual(overlay.active_tool, 'ruler')
            popup_seen = []

            def check_long_press():
                popup_seen.append(line.menu().isVisible())
                line.menu().close()

            delay = line.style().styleHint(QStyle.StyleHint.SH_ToolButton_PopupDelay, None, line)
            QTimer.singleShot(delay + 150, check_long_press)
            QTest.mousePress(line, Qt.MouseButton.LeftButton)
            QTest.qWait(delay + 225)
            QTest.mouseRelease(line, Qt.MouseButton.LeftButton)
            self.assertEqual(popup_seen, [True])
            self.assertEqual([action.text() for action in line.menu().actions()],
                             ['Ruler', 'Line Mean Intensity', 'Intensity Profile', 'Polyline Length', 'Kymograph'])

            def trace_line(mode, reverse=False):
                overlay.tool_actions[mode].trigger()
                endpoints = [(12, 20), (32, 60)]
                for point in position(endpoints[::-1] if reverse else endpoints):
                    overlay._place_point(point)
                QTest.qWait(80)

            trace_line('line_mean')
            self.assertEqual(overlay.dimensions[-1].text.text, 'Channel 1 mean: 1164\nChannel 2 mean: 1264')
            trace_line('profile', reverse=True)
            plot = overlay.profile_window.plot
            self.assertTrue(overlay.profile_window.isVisible())
            self.assertEqual(plot.unit, 'µm')
            self.assertAlmostEqual(plot.distances[0], 0)
            self.assertAlmostEqual(plot.distances[-1], np.hypot(20 * 0.5, 40 * 0.25))
            np.testing.assert_allclose(plot.traces[0][1][[0, -1]], (1244, 1084))
            np.testing.assert_allclose(plot.traces[1][1][[0, -1]], (1344, 1184))
            overlay.profile_window.close()

            points = position([(14.25, 22.25), (14.25, 46.25), (34.25, 46.25), (34.25, 22.25)])

            def mouse(kind, point, button, buttons):
                send_mouse(overlay.canvas.native, kind, point, button, buttons)

            left, none = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton
            overlay.tool_actions['area'].trigger()
            mouse(QEvent.Type.MouseButtonPress, points[0], left, left)
            for point in points[1:]:
                mouse(QEvent.Type.MouseMove, point, none, left)
            mouse(QEvent.Type.MouseButtonRelease, points[-1], left, none)
            QTest.qWait(80)
            self.assertEqual(overlay.dimensions[-1].text.text, '60 µm²')
            overlay.tool_actions['area_mean'].trigger()
            mouse(QEvent.Type.MouseButtonPress, points[0], left, left)
            mouse(QEvent.Type.MouseButtonRelease, points[0], left, none)
            for point in points[1:]:
                mouse(QEvent.Type.MouseMove, point, none, none)
            mouse(QEvent.Type.MouseButtonPress, points[-1], left, left)
            mouse(QEvent.Type.MouseButtonRelease, points[-1], left, none)
            QTest.qWait(80)
            self.assertEqual(overlay.dimensions[-1].text.text, 'Channel 1 mean: 1152.5\nChannel 2 mean: 1252.5')
            viewer.dims.set_current_step(0, 0)
            QTest.qWait(80)
            self.assertEqual(len(overlay.dimensions), 0)

    def test_select_measurements_and_keep_native_pan(self):
        viewer, browser = self.viewer, self.browser
        image, _ = self.add_file('select.tif', (80, 100), ('Y', 'X'))
        browser._buttons.buttons()[1].click()
        QTest.qWait(130)
        overlay = browser._measurements
        native = overlay.canvas.native
        select = overlay.select_button
        self.assertIs(browser.measurement_tools.layout().itemAt(0).widget(), select)
        self.assertFalse(select.icon().isNull())
        left, none = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton

        def screen(*points):
            tile = overlay.tiles[image]
            world = tile.reference.to_world(np.asarray(points))
            return overlay._project(overlay._transform(), world)

        def click(pos):
            QTest.mouseClick(native, left, pos=QPoint(round(pos[0]), round(pos[1])))
            QTest.qWait(50)

        def drag(points):
            send_mouse(native, QEvent.Type.MouseButtonPress, points[0], left, left)
            for point in points[1:]:
                send_mouse(native, QEvent.Type.MouseMove, point, none, left)
            send_mouse(native, QEvent.Type.MouseButtonRelease, points[-1], left, none)
            QTest.qWait(85)

        def pan(start):
            center = viewer.scene.camera.center
            drag((start, start + (20, 5), start + (42, 14)))
            self.assertFalse(np.allclose(viewer.scene.camera.center, center))

        QTest.mouseClick(overlay.tool_buttons['line'], left)
        for point in screen((20, 20), (20, 65)):
            click(point)
        line, = overlay.traces[overlay.scene]
        QTest.mouseClick(overlay.tool_buttons['line'], left)
        click(screen((20, 40))[0])
        self.assertIsNone(overlay.selected_trace)
        QTest.keyClick(native, Qt.Key.Key_Delete)
        self.assertEqual(overlay.traces[overlay.scene], [line])
        pan(screen((20, 40))[0])
        self.assertIsNone(overlay.selected_trace)
        browser._fit()
        QTest.qWait(85)

        QTest.mouseClick(select, left)
        pan(screen((20, 40))[0])
        self.assertIsNone(overlay.selected_trace)
        browser._fit()
        QTest.qWait(85)
        click(screen((20, 40))[0])
        self.assertIs(overlay.selected_trace, line)
        self.assertEqual(overlay.dimensions[0].line.width, 3)
        QTest.mouseClick(select, left)
        QTest.qWait(50)
        self.assertIsNone(overlay.selected_trace)
        self.assertEqual(overlay.dimensions[0].line.width, 2)
        QTest.keyClick(native, Qt.Key.Key_Delete)
        self.assertEqual(overlay.traces[overlay.scene], [line])

        QTest.mouseClick(select, left)
        QTest.mouseClick(overlay.tool_buttons['line'], left)
        self.assertTrue(select.isChecked())
        self.assertTrue(overlay.tool_buttons['line'].isChecked())
        pan(screen((20, 40))[0])
        self.assertIsNone(overlay.pending)
        browser._fit()
        QTest.qWait(85)
        click(screen((20, 40))[0])
        self.assertIs(overlay.selected_trace, line)
        self.assertIsNone(overlay.pending)
        self.assertEqual(overlay.active_tool, 'ruler')

        overlay.tool_actions['area'].trigger()
        self.assertTrue(select.isChecked())
        self.assertTrue(overlay.tool_buttons['lasso'].isChecked())
        drag(screen((36, 25), (36, 65), (63, 65), (63, 25)))
        outline = overlay.traces[overlay.scene][-1]
        self.assertEqual(outline.mode, 'area')
        click(screen((36, 45))[0])
        self.assertIs(overlay.selected_trace, outline)
        QTest.keyClick(native, Qt.Key.Key_Delete)
        QTest.qWait(50)
        self.assertEqual(overlay.traces[overlay.scene], [line])
        self.assertEqual(overlay.active_tool, 'area')
        QTest.keyPress(native, Qt.Key.Key_Space)
        pan(screen((48, 43))[0])
        QTest.keyRelease(native, Qt.Key.Key_Space)
        self.assertIsNone(overlay.pending)
        browser._fit()
        QTest.qWait(85)
        QTest.keyClick(native, Qt.Key.Key_Escape)
        shapes = viewer.add_shapes([[(68, 74), (68, 86), (76, 86), (76, 74)]], shape_type='rectangle')
        QTest.qWait(130)
        shapes.mode = 'select'
        click(screen((20, 40))[0])
        self.assertIs(overlay.selected_trace, line)
        shapes.selected_data = {0}
        QTest.keyClick(native, Qt.Key.Key_Delete)
        self.assertEqual(overlay.traces[overlay.scene], [])
        self.assertEqual(len(shapes.data), 1)
        QTest.keyClick(native, Qt.Key.Key_Delete)
        self.assertEqual(len(shapes.data), 0)

    def test_channel_switch_preserves_view_and_double_click_targets_tile(self):
        browser, viewer = self.browser, self.viewer
        channels = self.add_file('registered.tif', (4, 3, 80, 100), ('T', 'Z', 'Y', 'X'))
        montage, overlay = browser._montage, browser._measurements
        camera = viewer.scene.camera
        viewer.dims.set_current_step((0, 1), (2, 1))
        first_tile = next(tile for tile in montage.tiles if tile.key is channels[0])
        region = np.array([31.0, 49.0])
        montage_center = (0, *(region + first_tile.offset))
        camera.center = montage_center
        zoom = camera.zoom * 1.28
        camera.zoom = zoom

        browser._buttons.buttons()[1].click()
        QTest.qWait(85)
        np.testing.assert_allclose(camera.center[-2:], region)
        self.assertAlmostEqual(camera.zoom, zoom)
        browser._buttons.buttons()[2].click()
        QTest.qWait(85)
        np.testing.assert_allclose(camera.center[-2:], region)
        self.assertEqual(viewer.dims.current_step[:2], (2, 1))
        browser._buttons.buttons()[0].click()
        QTest.qWait(85)
        np.testing.assert_allclose(camera.center, montage_center)
        self.assertAlmostEqual(camera.zoom, zoom)

        target = np.array([35.0, 45.0])
        camera.center = (0, *(target + first_tile.offset))
        QTest.qWait(75)
        position = overlay._project(overlay._transform(), target + first_tile.offset)
        QTest.mouseDClick(overlay.canvas.native, Qt.MouseButton.LeftButton,
                          pos=QPoint(*np.rint(position).astype(int).tolist()))
        QTest.qWait(85)
        self.assertIs(browser._channel, channels[0])
        self.assertTrue(browser._buttons.buttons()[1].isChecked())
        np.testing.assert_allclose(camera.center[-2:], target, atol=1)
        self.assertAlmostEqual(camera.zoom, zoom)

    def test_copy_lut_to_selected_files_including_lazy_series(self):
        browser = self.browser
        with TemporaryDirectory() as temp:
            files = [Path(temp) / name for name in ('source.ome.tif', 'target.ome.tif', 'other.ome.tif')]
            data = np.arange(2 * 2 * 40 * 48, dtype='uint16').reshape((2, 2, 40, 48))
            for path in files:
                with tifffile.TiffWriter(path, ome=True) as writer:
                    for _ in range(2):
                        writer.write(data, photometric='minisblack',
                                     metadata={'axes': 'TCYX', 'Channel': {'Name': ['488', '561']}})
                self.open_file(path)
            groups = {group.name: (key, group) for key, group in browser._groups.items()}
            key, source_group = groups[files[0].name]
            browser._activate(key, 0)
            source = source_group.scenes[0].images[0]
            source.contrast_limits, source.gamma, source.colormap = (20, 92), 1.7, 'magenta'
            target_key, target_group = groups[files[1].name]
            other = groups[files[2].name][1].scenes[0].images[0]
            other_limits = other.contrast_limits.copy()
            selected = []

            def confirm_copy():
                dialog = QApplication.activeModalWidget()
                table = dialog.findChild(QListWidget) if dialog is not None else None
                if table is None:
                    if dialog is not None:
                        dialog.reject()
                    return
                for index in range(table.count()):
                    item = table.item(index)
                    if item.data(Qt.ItemDataRole.UserRole) == target_key:
                        selected.append(item.text())
                        item.setCheckState(Qt.CheckState.Checked)
                dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok).click()
                if not selected:
                    dialog.reject()

            card = browser.channel_controls.cards[source]
            copy = next(button for button in card.findChildren(QToolButton) if button.text() == 'Copy…')
            QTimer.singleShot(120, confirm_copy)
            copy.click()
            self.assertEqual(len(selected), 1)
            browser._activate(target_key, 1)
            QTest.qWait(250)
            for scene in target_group.scenes.values():
                matched, unmatched = scene.images
                self.assertEqual(matched.contrast_limits, [20, 92])
                self.assertAlmostEqual(matched.gamma, 1.7)
                self.assertEqual(matched.colormap.name, 'magenta')
                self.assertEqual(unmatched.gamma, 1)
                self.assertNotEqual(unmatched.colormap.name, 'magenta')
                self.assertEqual(int(matched.data[0, 3, 4].compute()), int(data[0, 0, 3, 4]))
            self.assertEqual(other.contrast_limits, other_limits)

    def test_measurement_menu_endpoint_edit_escape_and_undo(self):
        browser = self.browser
        first, _ = self.add_file('editable.tif', (80, 100), ('Y', 'X'))
        browser._buttons.buttons()[1].click()
        browser._fit()
        QTest.qWait(100)
        overlay = browser._measurements
        native = overlay.canvas.native
        arrow = overlay._split_buttons[0][1]
        left, none = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton
        menu = overlay.tool_buttons['line'].menu()
        self.assertTrue(arrow.isEnabled())
        shown = []

        def choose_line_mean():
            shown.append(menu.isVisible())
            if shown[-1]:
                menu.close()
                overlay.tool_actions['line_mean'].trigger()

        QTimer.singleShot(150, choose_line_mean)
        QTest.mousePress(arrow, left, pos=arrow.rect().center())
        QTest.qWait(235)
        QTest.mouseRelease(arrow, left, pos=arrow.rect().center())
        QTest.qWait(130)
        self.assertEqual(shown, [True])
        self.assertEqual(overlay.active_tool, 'line_mean')
        tile = overlay.tiles[first]
        points = tile.reference.to_world(np.array([[20, 20], [20, 65], [20, 40], [20, 85]]))
        a, b, middle, end = overlay._project(overlay._transform(), points)

        def click(position):
            send_mouse(native, QEvent.Type.MouseButtonPress, position, left, left)
            send_mouse(native, QEvent.Type.MouseButtonRelease, position, left, none)

        click(a)
        self.assertIsNotNone(overlay.pending)
        QTest.keyClick(native, Qt.Key.Key_Escape)
        self.assertIsNone(overlay.pending)
        self.assertEqual(overlay.active_tool, 'line_mean')
        click(a)
        click(b)
        trace, = overlay.traces[overlay.scene]
        overlay.select_button.setChecked(True)
        click(middle)
        QTest.qWait(70)
        self.assertIs(overlay.selected_trace, trace)
        self.assertEqual(len(overlay.handles), 2)
        send_mouse(native, QEvent.Type.MouseButtonPress, b, left, left)
        send_mouse(native, QEvent.Type.MouseMove, end, none, left)
        send_mouse(native, QEvent.Type.MouseButtonRelease, end, left, none)
        edited, = overlay.traces[overlay.scene]
        self.assertIs(overlay.selected_trace, edited)
        np.testing.assert_allclose(edited.points, ((20, 20), (20, 85)), atol=0.1)
        self.assertAlmostEqual(edited.values[0][1] - trace.values[0][1], 10, places=2)
        QTest.keyClick(native, Qt.Key.Key_Delete)
        self.assertFalse(overlay.traces[overlay.scene])
        QTest.qWait(70)
        overlay.undo_action.trigger()
        self.assertEqual(overlay.traces[overlay.scene], [edited])
        QTest.keyClick(native, Qt.Key.Key_Escape)
        self.assertIsNone(overlay.active_tool)
        self.assertTrue(overlay.selection_enabled)

    def _time_image(self):
        data = np.broadcast_to(np.arange(1, 4)[:, None, None] * 10, (3, 48, 64)).astype('uint16')
        with layer_source(path='time.tif'):
            image = self.viewer.add_image(data, name='488', axis_labels=('T', 'Y', 'X'))
        QTest.qWait(150)
        self.viewer.dims.set_current_step(0, 1)
        return image

    def _draw_region(self, image, mode='area_mean'):
        overlay = self.browser._measurements
        overlay._activate(mode)
        tile = overlay.tiles[image]
        world = tile.reference.to_world(np.array(((8, 12), (8, 30), (21, 30), (21, 12)))) + tile.tile.offset
        points = overlay._project(overlay._transform(), world)
        overlay._place_point(points[0])
        if mode.startswith('area'):
            for point in points[1:]:
                overlay._track_cursor(point)
            overlay._finish_lasso(points[-1])
        else:
            overlay._place_point(points[-1])
        return self.browser.results.records[-1]

    def _measure_range(self, record, first=0, last=2):
        with patch('napari_lutify._widget.time_range_dialog', return_value=(first, last)), \
                patch.object(QMessageBox, 'information', side_effect=AssertionError('No time axis')):
            self.browser._request_t_range(record)
        for _ in range(100):
            if self.browser._result_worker is None:
                break
            QTest.qWait(25)
        self.assertIsNone(self.browser._result_worker)

    def _export_rows(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'results.csv'
            with patch.object(QFileDialog, 'getSaveFileName', return_value=(str(path), 'CSV')):
                self.browser.results.export_button.click()
            with path.open(encoding='utf-8-sig', newline='') as file:
                return list(csv.DictReader(file))

    def test_changed_data_keeps_history_but_rejects_late_samples(self):
        browser = self.browser
        layer = self._time_image()
        self._measure_range(self._draw_region(layer))
        record = browser.results.records[0]
        self.assertEqual([row[2] for row in record.trace.time_series], [10, 20, 30])
        self._draw_region(layer, 'profile')
        layer.data = np.full(layer.data.shape, 700, dtype=np.uint16)
        QTest.qWait(150)
        self.assertTrue(browser.results.records[0].stale)
        self.assertIn('Source changed', browser.results.table.item(0, 4).text())
        self.assertIsNone(browser._measurements.profile_window)
        self.assertIsNone(browser._measurements._trace_tile(record.trace))
        self.assertIsNone(browser._jump_to_result(record))
        browser.results.table.setCurrentCell(0, 0)
        self.assertFalse(browser.results.time_button.isEnabled())
        # A worker can return just after cancellation.
        browser._result_request = (record, 1, 1)
        browser._t_range_ready(((1, 0, 700.0),))
        browser._t_range_finished()
        self.assertEqual([row[2] for row in browser.results.records[0].trace.time_series], [10, 20, 30])
        self._measure_range(self._draw_region(layer))
        rows = self._export_rows()
        self.assertEqual({row['source_status'] for row in rows if row['measurement_id'] != '3'}, {'source changed'})
        fresh = [row for row in rows if row['measurement_id'] == '3']
        self.assertEqual(len(fresh), 4)
        self.assertTrue(all(row['source_status'] == 'current' and float(row['value']) == 700 for row in fresh))

    def test_renaming_does_not_duplicate_time_series(self):
        layer = self._time_image()
        self._measure_range(self._draw_region(layer))
        layer.name = 'GFP'
        QTest.qWait(100)
        self._measure_range(self.browser.results.records[0], 1, 2)
        rows = self._export_rows()
        self.assertEqual([r['T'] for r in rows[1:]], ['0', '1', '2'])
        self.assertEqual({r['channel'] for r in rows}, {'488'})
        self.assertTrue(all(r['projection'].startswith('488:') for r in rows))
        self.assertEqual([json.loads(r['slice_indices'])['0'] for r in rows[1:]], [0, 1, 2])

    def test_background_sampling_stops_when_any_source_changes(self):
        from napari_lutify._fluorescence import make_time_sampler

        b = self.browser
        first, second = self.add_file('merged.tif', (3, 48, 64), ('T', 'Y', 'X'))
        record = self._draw_region(None)
        started, resume = Event(), Event()
        sampler = make_time_sampler(b._measurements.tiles[None].calibrations,
                                    self.viewer.dims, record.trace.points, 0)

        def paused(first_frame, last_frame):
            started.set()
            resume.wait(5)
            return (yield from sampler(first_frame, last_frame))

        with patch('napari_lutify._widget.time_range_dialog', return_value=(0, 2)), \
                patch('napari_lutify._widget.make_time_sampler', return_value=paused):
            b._request_t_range(record)
            try:
                self.assertTrue(started.wait(3))
                second.data = np.zeros_like(first.data)
            finally:
                resume.set()
        for _ in range(100):
            if b._result_worker is None:
                break
            QTest.qWait(25)
        self.assertIsNone(b._result_worker)
        self.assertTrue(b.results.records[0].stale)
        self.assertFalse(b.results.records[0].trace.time_series)
        self.assertFalse(b.results.busy)

    def test_csv_identifies_xz_slices(self):
        data = np.broadcast_to(np.arange(40)[None, None, :, None], (3, 32, 40, 60)).astype('uint16')
        layer = self.viewer.add_image(data, name='488', axis_labels=('T', 'Z', 'Y', 'X'))
        QTest.qWait(150)
        dims = self.viewer.dims
        dims.order = (0, 2, 1, 3)
        for y in (5, 22):
            dims.set_current_step((0, 2), (1, y))
            QTest.qWait(110)
            self._draw_region(layer, 'line_mean')
        rows = self._export_rows()
        self.assertEqual(len(rows), 2)
        for row, y in zip(rows, (5, 22)):
            self.assertEqual(json.loads(row['roi_data_axes']), [1, 3])
            self.assertEqual(json.loads(row['axis_labels']), ['T', 'Z', 'Y', 'X'])
            self.assertEqual(json.loads(row['slice_indices']), {'0': 1, '2': y})
            self.assertEqual((row['T'], row['Z'], float(row['value'])), ('1', '', y))

    def test_higher_dimensional_child_does_not_change_measurement_axes(self):
        image = self._time_image()
        record = self._draw_region(image)
        points = self.viewer.add_points([[0, 0, 2, 3], [1, 2, 8, 9]], ndim=4)
        QTest.qWait(150)
        dims = self.viewer.dims
        dims.set_current_step((0, 1), (1, 0))
        self.assertIsNotNone(self.browser._jump_to_result(record))
        self.assertEqual(dims.current_step[:2], (1, 1))
        self._measure_range(record)
        self.assertEqual([row[2] for row in self.browser.results.records[0].trace.time_series], [10, 20, 30])
        second = self._draw_region(image)
        self.assertEqual(second.trace.frame_axes, ('T', 'Y', 'X'))
        self.viewer.layers.remove(points)
        QTest.qWait(140)
        self.assertIsNotNone(self.browser._jump_to_result(second))

    def test_restore_and_hide_preserve_measurements_and_history(self):
        image = self._time_image()
        self._measure_range(self._draw_region(image))
        self._draw_region(image, 'profile')
        b = self.browser
        b._close_browser()
        QTest.qWait(100)
        self.dock.show()
        QTest.qWait(220)
        self.assertEqual(len(b.results.records), 2)
        self.assertIsNotNone(b._jump_to_result(b.results.records[1]))
        b._measurements.undo()
        self.assertEqual(len(b.results.records), 1)
        self.assertEqual(len(b.results.records[0].trace.time_series), 3)
        self.dock.hide()
        QTest.qWait(120)
        image.data = np.full(image.data.shape, 90, dtype=np.uint16)
        self.dock.show()
        QTest.qWait(200)
        self.assertTrue(b.results.records[0].stale)
        self.assertEqual(float(self._export_rows()[0]['value']), 20)
        b._close_browser()
        self.viewer.layers.remove(image)
        self.dock.show()
        QTest.qWait(200)
        self.assertFalse(b.results.records)

    def test_partial_layer_links_survive_file_switch_and_restore(self):
        layers = self.add_file('first.tif', (40, 50), ('Y', 'X'))
        p = self.viewer.add_points([[4, 6]])
        q = self.viewer.add_points([[9, 6]])
        QTest.qWait(120)
        self.viewer.layers.link_layers([p, q], ['opacity'])
        b = self.browser
        other = self.add_file('other.tif', (40, 50), ('Y', 'X'))
        b._activate(*b._membership[layers[0]])
        self.assertIn(q, get_linked_layers(p))
        p.opacity = 0.3
        p.visible = False
        self.assertAlmostEqual(q.opacity, 0.3)
        self.assertTrue(q.visible)
        b._activate(*b._membership[other[0]])
        b._close_browser()
        self.assertIn(q, get_linked_layers(p))
        q.opacity = 0.7
        self.assertAlmostEqual(p.opacity, 0.7)

    def test_results_jump_reopen_profile_and_export_time_range(self):
        browser, viewer = self.browser, self.viewer
        overlay = browser._measurements
        self.addCleanup(setattr, overlay.settings, 'ruler_units', overlay.settings.ruler_units)
        overlay._set_units('Physical Length')
        data = np.broadcast_to(
            np.array([5, 10, 15])[:, None, None, None, None] + np.array([0, 50])[None, :, None, None, None]
            + np.array([0, 100])[None, None, :, None, None], (3, 2, 2, 60, 80),
        ).astype('uint16')

        with TemporaryDirectory() as temp:
            path = Path(temp) / 'time.ome.tif'
            tifffile.imwrite(path, data, ome=True, photometric='minisblack', metadata={
                'axes': 'TCZYX', 'TimeIncrement': 0.5, 'PhysicalSizeZ': 0.75,
                'PhysicalSizeX': 0.2, 'PhysicalSizeY': 0.2, 'Channel': {'Name': ['488', '561']},
            })
            self.open_file(path)
            viewer.dims.set_current_step((0, 1), (1, 1))
            viewer.dims.margin_left = (0, 0.75, 0, 0)
            for layer in viewer.layers:
                layer.projection_mode = 'max'
            QTest.qWait(100)
            tile = overlay.tiles[None]

            def position(points):
                return overlay._project(overlay._transform(), tile.reference.to_world(np.asarray(points)))

            overlay.tool_actions['area'].trigger()
            positions = position(((12, 22), (12, 54), (35, 54), (35, 22)))
            overlay._place_point(positions[0])
            for point in positions[1:]:
                overlay._track_cursor(point)
            overlay._finish_lasso(positions[-1])
            overlay.tool_actions['profile'].trigger()
            for point in position(((15, 28), (32, 61))):
                overlay._place_point(point)
            original_distances = overlay.profile_window.plot.distances.copy()
            overlay.profile_window.close()
            viewer.layers[0].projection_mode = 'min'
            self.add_file('another.tif', (80, 100), ('Y', 'X'))
            self.assertNotIn('time.ome.tif', browser.file_list.currentItem().text(0))
            results = browser.results
            results.header.click()
            QTest.qWait(120)
            self.assertEqual(results.table.rowCount(), 2)
            self.assertEqual(results.table.item(0, 2).text(), '1 / 1')

            def click_result(row):
                cell = results.table.visualItemRect(results.table.item(row, 0)).center()
                QTest.mouseClick(results.table.viewport(), Qt.MouseButton.LeftButton, pos=cell)
                QTest.qWait(110)

            click_result(0)
            self.assertEqual(viewer.dims.current_step[:2], (1, 1))
            self.assertTrue(all(layer.projection_mode == 'max' for layer in viewer.layers))
            self.assertEqual(browser._groups[browser._current].name, path.name)
            self.assertIs(overlay.selected_trace, results.records[0].trace)
            self.assertTrue(results.time_button.isEnabled())
            with patch('napari_lutify._widget.time_range_dialog', return_value=(0, 2)):
                results.time_button.click()
            for _ in range(100):
                if browser._result_worker is None:
                    break
                QTest.qWait(40)
            self.assertIsNone(browser._result_worker)
            record = results.records[0]
            self.assertEqual(record.trace.time_series,
                             ((0, '488', 105.0), (0, '561', 155.0), (1, '488', 110.0),
                              (1, '561', 160.0), (2, '488', 115.0), (2, '561', 165.0)))
            self.assertEqual(viewer.dims.current_step[:2], (1, 1))
            click_result(1)
            results.profile_button.click()
            np.testing.assert_array_equal(overlay.profile_window.plot.distances, original_distances)
            overlay.unit_actions['Pixels'].trigger()
            self.assertEqual(overlay.profile_window.plot.unit, 'px')
            self.assertAlmostEqual(overlay.profile_window.plot.distances[-1], np.hypot(17, 33), places=5)
            self.assertTrue(results.records[0].summary().startswith('736 px²'))
            overlay.profile_window.close()
            target = Path(temp) / 'measurements.csv'
            with patch.object(QFileDialog, 'getSaveFileName', return_value=(str(target), 'CSV')):
                results.export_button.click()
            with target.open(encoding='utf-8-sig', newline='') as file:
                rows = list(csv.DictReader(file))
            time_rows = [row for row in rows if row['measurement'] == 'Area mean over time']
            self.assertEqual(len(time_rows), 6)
            self.assertEqual((time_rows[-1]['T'], time_rows[-1]['Z'], time_rows[-1]['value']), ('2', '1', '165.0'))
            profile_rows = [row for row in rows if row['measurement'] == 'Intensity profile']
            self.assertEqual(len(profile_rows), 2 * len(original_distances))
            self.assertEqual(profile_rows[-1]['measurement_id'], '2')
            self.assertEqual(profile_rows[-1]['distance_unit'], 'px')
            self.assertAlmostEqual(float(profile_rows[-1]['distance']), np.hypot(17, 33), places=5)

    def test_projection_range_round_trip_and_measurement_close_confirmation(self):
        viewer, browser = self.viewer, self.browser
        overlay = browser._measurements
        data = np.broadcast_to(np.arange(4, dtype=np.uint16)[:, None, None] * 100, (4, 60, 80))
        with TemporaryDirectory() as temp:
            first, second = (Path(temp) / name for name in ('first.ome.tif', 'second.ome.tif'))
            for path in (first, second):
                tifffile.imwrite(path, data, ome=True, photometric='minisblack', metadata={
                    'axes': 'ZYX', 'PhysicalSizeZ': 1, 'PhysicalSizeY': 0.25, 'PhysicalSizeX': 0.25,
                })
            self.open_file(first)
            source = viewer.layers[0]
            source.projection_mode = 'max'
            viewer.dims.set_current_step(0, 1)
            viewer.dims.margin_left = viewer.dims.margin_right = (1, 0, 0)
            self.open_file(second)
            self.assertEqual(viewer.dims.margin_left, (0, 0, 0))
            self.assertEqual(viewer.dims.margin_right, (0, 0, 0))
            tree = browser.file_list
            tree.setCurrentItem(tree.topLevelItem(0))
            QTest.qWait(140)
            self.assertEqual(viewer.dims.current_step[0], 1)
            self.assertEqual(viewer.dims.margin_left, (1, 0, 0))
            self.assertEqual(viewer.dims.margin_right, (1, 0, 0))

            def measure():
                overlay.tool_actions['line_mean'].trigger()
                tile = overlay.tiles[source]
                world = tile.reference.to_world(np.array([[15, 14], [15, 54]]))
                for point in overlay._project(overlay._transform(), world):
                    overlay._place_point(point)

            measure()
            viewer.dims.margin_left = viewer.dims.margin_right = (0, 0, 0)
            QTest.qWait(80)
            measure()
            target = Path(temp) / 'projection.csv'
            with patch.object(QFileDialog, 'getSaveFileName', return_value=(str(target), 'CSV')):
                browser.results.export_button.click()
            with target.open(encoding='utf-8-sig', newline='') as file:
                rows = list(csv.DictReader(file))
            self.assertEqual([float(row['value']) for row in rows], [200, 100])
            self.assertEqual([row['Z'] for row in rows], ['1', '1'])
            self.assertEqual(rows[0]['projection'], rows[1]['projection'])
            for row, margin in zip(rows, (1, 0)):
                self.assertEqual(json.loads(row['projection_margins']), [
                    {'axis': 0, 'label': 'Z', 'unit': 'micrometer', 'left': margin, 'right': margin},
                ])

            with patch.object(QMessageBox, 'question', return_value=QMessageBox.StandardButton.No) as confirm:
                browser.close_file_button.click()
                self.assertIn('measurement results', confirm.call_args.args[2])
                self.assertEqual(confirm.call_args.args[-1], QMessageBox.StandardButton.No)
            self.assertEqual(len(browser.results.records), 2)
            self.assertIs(viewer.layers[0], source)
            with patch.object(QMessageBox, 'question', return_value=QMessageBox.StandardButton.Yes):
                browser.close_file_button.click()
            self.assertEqual(browser.results.records, [])
            self.assertNotIn(source, viewer.layers)

    def test_intensity_respects_projections_missing_planes_and_float16(self):
        viewer, browser = self.viewer, self.browser
        overlay = browser._measurements

        def screen(points):
            tile = next(iter(overlay.tiles.values()))
            world = tile.reference.to_world(np.asarray(points)) + tile.tile.offset
            return overlay._project(overlay._transform(), world)

        def line(mode='line_mean'):
            overlay.tool_actions[mode].trigger()
            for point in screen(((16, 22), (36, 62))):
                overlay._place_point(point)
            QTest.qWait(65)

        data = np.stack([np.full((60, 80), value, dtype=np.uint16) for value in (10, 20, 90)])
        source = viewer.add_image(data, name='Projected', axis_labels=('Z', 'Y', 'X'), projection_mode='max')
        QTest.qWait(120)
        viewer.dims.set_current_step(0, 1)
        viewer.dims.margin_left = viewer.dims.margin_right = (1, 0, 0)
        QTest.qWait(120)
        line()
        self.assertEqual(overlay.dimensions[-1].text.text, 'Mean: 90')
        source.projection_mode = 'min'
        QTest.qWait(120)
        self.assertEqual(len(overlay.dimensions), 0)
        overlay.tool_actions['area_mean'].trigger()
        positions = screen(((16, 22), (16, 62), (36, 62), (36, 22)))
        overlay._place_point(positions[0])
        for point in positions[1:]:
            overlay._track_cursor(point)
        overlay._finish_lasso(positions[-1])
        QTest.qWait(75)
        self.assertEqual(overlay.dimensions[-1].text.text, 'Mean: 10')
        viewer.dims.margin_left = viewer.dims.margin_right = (0, 0, 0)
        QTest.qWait(90)
        self.assertEqual(len(overlay.dimensions), 0)

        with TemporaryDirectory() as temp:
            missing = Path(temp) / 'missing.ome.tif'
            write_tiff_with_missing_channel_plane(missing)
            self.open_file(missing)
            self.assertEqual(len(viewer.layers), 2)
            viewer.dims.set_current_step(0, 1)
            QTest.qWait(120)
            line()
            self.assertEqual(overlay.dimensions[-1].text.text,
                             'Channel 1: No valid pixels\nChannel 2 mean: 80')
            viewer.dims.set_current_step(0, 0)
            QTest.qWait(90)
            line()
            self.assertEqual(overlay.dimensions[-1].text.text,
                             'Channel 1 mean: 10\nChannel 2 mean: 30')
            viewer.dims.margin_right = (1, 0, 0)
            QTest.qWait(100)
            line()
            self.assertEqual(overlay.dimensions[-1].text.text,
                             'Channel 1: No valid pixels\nChannel 2 mean: 55')
            viewer.dims.margin_right = (0, 0, 0)

            half_float = Path(temp) / 'half-float.tif'
            tifffile.imwrite(half_float, np.full((60, 80), 7.5, dtype=np.float16), photometric='minisblack')
            self.open_file(half_float)
            self.assertEqual(viewer.layers[0].dtype, np.float16)
            line('profile')
            np.testing.assert_allclose(overlay.profile_window.plot.traces[0][1], 7.5)
            overlay.profile_window.close()
            line()
            self.assertEqual(overlay.dimensions[-1].text.text, 'Mean: 7.5')

    def test_crossing_lasso_and_ruler_do_not_change_native_annotations(self):
        viewer, browser = self.viewer, self.browser
        viewer.add_image(np.ones((80, 100), dtype=np.uint16), name='Review target')
        QTest.qWait(130)
        native_points = viewer.add_points(ndim=2)
        QTest.qWait(130)
        native_points.mode = 'add'
        overlay = browser._measurements
        tile = next(iter(overlay.tiles.values()))

        def screen(points):
            return overlay._project(overlay._transform(), tile.reference.to_world(np.asarray(points)))

        overlay.tool_actions['ruler'].trigger()
        for x, y in screen(((22, 24), (42, 63))):
            QTest.mouseClick(overlay.canvas.native, Qt.MouseButton.LeftButton, pos=QPoint(round(x), round(y)))
        QTest.qWait(75)
        self.assertEqual(len(overlay.dimensions), 1)
        self.assertEqual(len(native_points.data), 0)

        positions = screen(((18, 18), (58, 58), (18, 58), (58, 18)))
        for mode, label in (('area', '800 px²'), ('area_mean', 'Mean: 1')):
            overlay.tool_actions[mode].trigger()
            overlay._place_point(positions[0])
            for point in positions[1:]:
                overlay._track_cursor(point)
            overlay._finish_lasso(positions[-1])
            QTest.qWait(65)
            self.assertEqual(overlay.dimensions[-1].text.text, label)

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
