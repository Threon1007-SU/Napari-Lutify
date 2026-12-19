# Napari-Lutify

Napari-Lutify is a napari plugin for browsing multichannel microscopy images, comparing fluorescence channels, and editing annotations. It groups images and annotations by file and puts the display controls for each channel in one place.

## Features

- Browse ND2 and TIFF files, including multichannel and multi-series OME-TIFF. Use the series selector to switch between fields of view in the same file.
- View channels individually or select **All** for an additive merge alongside the individual channels. The tiled view is available in 2D.
- Adjust black and white limits, gamma, opacity, and colormap independently for each channel.
- Show calibrated scale bars and use line or lasso tools for distance, area, and fluorescence measurements.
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

ND2 time series open at the first frame (T = 0). Switching files stops playback and returning to an open file restores its last position. When you move quickly through the list, the viewer skips intermediate selections and opens the last selected file. ND2 stacks without a time axis start at the first plane of the leading stack axis.

Right-click a file or child layer to open napari's layer menu with **Delete** at the bottom. On a file row, native commands target the selected image channel, or the first channel in **All**. **Delete** removes the whole file group from the viewer after confirmation and leaves the file on disk untouched.

Select multiple child layers in the same series with **Ctrl** or **Shift** for commands such as **Link Layers**. On child rows, **Delete** immediately removes the selected unlocked child layers.
Switching files or series preserves links between child layers, including links limited to specific properties.

Creating or selecting a **Shapes** layer keeps your zoom, image position, and channel layout. In **All**, draw on the upper-left merge. The individual tiles are previews. To annotate a single channel, open that channel and select the Shapes layer.

Channel switches keep the zoom, the same image region, and the current T/Z position. Double-click a channel tile in **All** with Line and Lasso inactive to center the single-channel view on that point. Return to **All** to recover its last viewport.

Use **Copy…** in a channel's LUT controls to apply its black and white limits, gamma, and colormap to the matching channel in selected open files. A series is eligible when it has one unambiguous channel of that name.

Use napari's **Save All Layers** to save the actual layers in the current series. **Restore napari** brings back the standard panels and all open layers.

## Scale bars and measurement tools

In 2D, calibrated images show a scale bar in their lower-right corner. In **All**, the merge and each channel tile can show their own bar. The bar updates as you zoom and is omitted when the file lacks calibration. Use **Measurement Settings → Show Scale Bars** in the toolbar above the file list.

Click **Line** or **Lasso** to activate its current tool. Click the adjacent arrow or hold the icon to choose a tool from its menu.

- **Line** offers **Ruler**, **Line Mean Intensity**, and **Intensity Profile**. Click two endpoints to measure. The intensity profile opens in a plot window with distance from the first point on the horizontal axis and raw fluorescence intensity on the vertical axis.
- **Lasso** offers **Area** and **Area Mean Intensity**. Press and drag around a region, then release. You can also click once, trace the contour with the pointer, and click again to finish. The lasso uses napari's vertex spacing and simplification settings.
- **Select** is the first toolbar button and can stay on while Line or Lasso is active. Click a measurement line or polygon outline to highlight it. Drag either handle of a selected line to recalculate its result. Press **Delete** to remove the selection or choose **Undo Measurement Change** from **Measurement Settings** to undo the most recent measurement change in the current series. Drag to pan as usual in Select or Line mode. Hold **Space** to use napari's panning gesture while a Lasso tool is active.

Intensity measurements use the current source plane or napari's current thick-slice projection, before LUT or display adjustments. Measurements report **No valid pixels** when a missing TIFF plane overlaps the sampled region or contributes to the projection. Line samples are bilinearly interpolated at no more than one source pixel apart, including for Float16 TIFFs. Lasso area and intensity use the even-odd fill of the contour. On the merged image, results are reported per channel.

Line and lasso measurement clicks take precedence over native annotation editing on the same image. Use **Space** to pan while an annotation editing mode is active.

Choose physical units or pixels in **Measurement Settings**. Physical measurements fall back to pixels when the required calibration is missing. **Esc** cancels an in-progress measurement or endpoint drag. Press it again to leave the active tool. Use **Clear Measurements** to remove the temporary measurements for the current series.

### Measurement results

Expand **Results** below the file list to see measurements from all open files and series. Click a row to return to its source file, channel, T/Z position, and region. Double-click a profile row or use **Open Profile** to reopen its plot.

Select an area measurement on a time series and click **Measure T Range…**. Choose the first and last T indices, inclusive. Lutify samples the same region on each frame and reports the mean per channel with the recorded Z slice and projection settings.

Use **Export CSV…** to save scalar measurements, profile samples, and per-frame intensity values. The export includes the source file and series, channel, T/Z indices, units, ROI coordinates, projection modes, and both slice margins for each hidden axis. **Measurement Units** applies to the canvas, Results, profiles, and CSV. Closing a file with measurements asks for confirmation before discarding its results.

Hiding the panel or choosing **Restore napari** keeps completed measurements and undo history in the same viewer while their source layers remain open. Export before closing the viewer. Renaming a channel keeps the original name on existing measurements, including subsequent samples of the same region.

When napari reports a change to image data, earlier results remain available for export with **Source changed** status. Lutify hides their overlays and prevents further sampling into those records. Draw a new measurement to sample the updated image. Code that edits an array in place must notify napari with `layer.events.data(value=layer.data)` or assign the updated array to `layer.data`.

The CSV uses zero-based axis indices. `axis_labels` lists image axes, `roi_data_axes` gives the two axes of the ROI coordinates, and `slice_indices` maps each hidden axis number to its fixed index for that row. For example, on an XZ view of a TZYX image, `{"0": 1, "2": 5}` identifies T=1 and Y=5. The Z column is blank because the ROI spans Z. `source_status` distinguishes current and historical data.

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
