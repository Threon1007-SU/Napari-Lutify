# Napari-Lutify

Napari-Lutify is a napari plugin for browsing multichannel microscopy images, comparing fluorescence channels, and editing annotations. It groups images and annotations by file and puts the display controls for each channel in one place.

## Features

- Browse ND2 and TIFF files, including multichannel and multi-series OME-TIFF. Use the series selector to switch between fields of view in the same file.
- View channels individually or select **All** for an additive merge alongside the individual channels. The tiled view is available in 2D.
- Adjust black and white limits, gamma, opacity, and colormap independently for each channel.
- Create **Labels**, **Shapes**, and **Points** layers from the file row. Expand the row to select, edit, or show and hide its child layers.
- Use **Follow System**, the default appearance, or select **Light** or **Dark**. On Windows, **Follow System** uses the Windows app color mode.

## Installation

Napari-Lutify supports Python 3.11 or later and napari 0.9.2. Install it into the same Python environment that runs napari.

If you are setting up a new environment, install napari with a Qt backend first.

```sh
python -m pip install "napari[pyside6]==0.9.2"
```

Install the plugin from GitHub.

```sh
python -m pip install "git+https://github.com/Threon1007-SU/Napari-Lutify.git"
```

Start or restart napari and choose **Plugins → napari-lutify**.

## Quick start

1. Click **Open Images…** and select an image file. Open multiple files to switch between them in the file list.
2. Use the buttons below the canvas to switch between **All** and individual channels.
3. In a channel's LUT controls, drag the black and white markers or enter intensity limits in the numeric fields. Scroll over the plot to zoom and drag the horizontal scrollbar to pan. **Fit** zooms to the current limits, **Full** shows the full range, and **Auto** calculates new limits.
4. Use the three icons on an image file row to create child layers. Click the arrow to expand the row and click a child layer's name to edit it. A dot in the box beside the child means it is visible.

Use napari's **Save All Layers** to save the actual layers in the current series. **Restore napari** brings back the standard panels and all open layers.

## Open automatically at startup

Find the installed startup script from the same Python environment.

```sh
python -c "from pathlib import Path; import napari_lutify; print(Path(napari_lutify.__file__).with_name('_startup.py'))"
```

Select that file in napari under **Settings → Application → Startup script**. The plugin opens automatically the next time you start napari. If you already use a startup script, add the call below to it.

```python
import napari

viewer = napari.current_viewer()
if viewer is not None:
    viewer.window.add_plugin_dock_widget("napari-lutify")
```

## Development

From a clone, install the plugin in an isolated environment with napari and Qt, then run the demo or the test suite.

```sh
python -m pip install -e .
python -m napari_lutify --demo
python -m unittest discover -s tests -v
```

The demo generates a synthetic two-channel image. The regression tests exercise the Qt interface and require a graphical session.

## License

Napari-Lutify is licensed under the [MIT License](LICENSE).
