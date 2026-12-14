from __future__ import annotations

import re
from collections import Counter
from dataclasses import asdict, is_dataclass
from importlib.util import find_spec
from math import isfinite, prod
from pathlib import Path
from xml.etree import ElementTree
import warnings

import dask.array as da
from dask import delayed
import numpy as np
import pint
import tifffile


PLUGIN_NAME = 'napari-lutify'
WAVELENGTHS = {
    '405': ('blue', '#9eacff'),
    '445': ('cyan', '#70dafa'),
    '488': ('green', '#69e696'),
    '514': ('yellow', '#e1e877'),
    '532': ('yellow', '#e1e877'),
    '555': ('red', '#ff8388'),
    '561': ('red', '#ff8388'),
    '594': ('red', '#ff976c'),
    '633': ('magenta', '#f695dc'),
    '640': ('magenta', '#f695dc'),
    '647': ('magenta', '#f695dc'),
}
_WAVELENGTH_NUMBERS = '|'.join(WAVELENGTHS)
_WAVELENGTH_PATTERN = re.compile(r'(?<!\d)(' + _WAVELENGTH_NUMBERS + r')(?!\d)')
_NAMED_WAVELENGTH = re.compile(r'(?<![a-z0-9.])(' + _WAVELENGTH_NUMBERS + r')(?=\s*nm\b|[^a-z0-9.]|$)',
                               re.IGNORECASE)


def lutify_metadata(metadata, key, default=None):
    return metadata.get(f'napari_lutify_{key}', metadata.get(f'file_channels_{key}', default))


def known_wavelength(name, excitation=None):
    label = str(name or '').strip()
    # A channel can be named for a laser line while its filter metadata lists a different line.
    named = set(_NAMED_WAVELENGTH.findall(label))
    if len(named) == 1:
        return named.pop()
    if excitation is not None:
        try:
            wavelength = str(round(float(excitation)))
        except (ValueError, TypeError, OverflowError):
            wavelength = None
        if wavelength in WAVELENGTHS:
            return wavelength
    possible = set(_WAVELENGTH_PATTERN.findall(label))
    return possible.pop() if len(possible) == 1 else None


def get_reader(path):
    if isinstance(path, list):
        if len(path) != 1:
            return None
        path = path[0]
    suffix = Path(path).suffix.lower()
    if suffix == '.nd2':
        return read_microscopy if find_spec('nd2') else None
    if suffix in {'.tif', '.tiff'}:
        try:
            with tifffile.TiffFile(path) as tif:
                if tif.series:
                    return read_microscopy
        except (OSError, ValueError):
            return None
    return None


def read_microscopy(path):
    if isinstance(path, list):
        path = path[0]
    if Path(path).suffix.lower() == '.nd2':
        return _read_nd2(path)
    return _read_tiff(path)


def _read_nd2(path):
    import nd2

    with nd2.ND2File(path) as file:
        axes = tuple(file.sizes)
        data = file.to_dask()
        channels = []
        raw_channels = file.metadata.channels or []
        for channel in raw_channels:
            info = channel.channel
            calibration = {}
            for axis, calibrated, size in zip('XYZ', channel.volume.axesCalibrated, channel.volume.axesCalibration):
                if calibrated and _positive(size):
                    calibration[axis] = (float(size), 'micrometer')
            channels.append((info.name, info.excitationLambdaNm, calibration, _metadata(channel)))
        calibration = {}
        for loop in file.experiment:
            if type(loop).__name__ == 'TimeLoop' and _positive(loop.parameters.periodMs):
                calibration['T'] = (float(loop.parameters.periodMs) / 1000, 'second')
        source_metadata = {
            'nd2_metadata': _metadata(file.metadata),
            'nd2_experiment': [_metadata(loop) for loop in file.experiment],
            'nd2_attributes': _metadata(file.attributes),
        }
    return _split_channels(data, axes, channels, calibration, source_metadata=source_metadata)


def _read_tiff(path):
    result = []
    with tifffile.TiffFile(path) as tif:
        xml = tif.ome_metadata
        images = ElementTree.fromstring(xml).findall('{*}Image') if xml else []
        for index, series in enumerate(tif.series):
            image = images[index] if index < len(images) else None
            channels, calibration = _ome_image_metadata(image)
            first_page = next((page for page in series.pages if page is not None), None)
            for axis, value in _tiff_calibration(first_page, tif.imagej_metadata).items():
                calibration.setdefault(axis, value)
            axes = tuple(series.axes)
            data, prefix = _lazy_tiff(path, index, series, first_page)
            # Contiguous TIFFs can store a single page entry for the whole series.
            # Inspect the stored entries without loading all their IFDs from disk.
            missing = tuple(i for i, page in enumerate(getattr(series, '_pages', series)) if page is None)
            missing_planes = ()
            if missing:
                # With a known page layout, retain the indices of the absent planes.
                # If the layout is unknown, measurements cannot identify the missing region.
                missing_planes = ((),) if prefix is None else tuple(
                    tuple((axis, int(value)) for axis, value in enumerate(np.unravel_index(i, prefix)))
                    for i in missing
                )
            source_metadata = {
                'ome_xml': xml,
                'imagej_metadata': tif.imagej_metadata,
                'tiff_series_axes': series.axes,
                'tiff_series_shape': series.shape,
            }
            name = (image.get('Name') if image is not None else None) or series.name or f'Series {index + 1}'
            result.extend(_split_channels(data, axes, channels, calibration, index, name,
                                          source_metadata, missing_planes=missing_planes))
    return result


def _lazy_tiff(path, index, series, page):
    """Build a plane-chunked array without retaining an open TIFF handle."""
    shape = tuple(series.shape)
    if page is None:
        return da.zeros(shape, dtype=series.dtype, chunks='auto'), None
    for cut in range(len(shape) + 1):
        if prod(shape[:cut]) == len(series.pages) and prod(shape[cut:]) == prod(page.shape):
            prefix, plane = shape[:cut], shape[cut:]
            chunks = tuple((1,) * size for size in prefix) + tuple((size,) for size in plane)
            data = da.map_blocks(
                _read_tiff_block, dtype=series.dtype, chunks=chunks,
                meta=np.empty((0,) * len(shape), dtype=series.dtype),
                path=str(Path(path).resolve()), series_index=index, prefix=prefix, plane=plane,
                pixel_dtype=series.dtype.str,
            )
            return data, prefix
    warnings.warn('This TIFF series cannot be read plane by plane. It will be decoded in full when first displayed.', stacklevel=2)
    data = da.from_delayed(delayed(tifffile.imread)(str(Path(path).resolve()), series=index), shape=shape, dtype=series.dtype)
    return data, None


def _read_tiff_block(path, series_index, prefix, plane, pixel_dtype, block_info=None):
    location = tuple(block_info[None]['chunk-location'][:len(prefix)])
    page_index = int(np.ravel_multi_index(location, prefix)) if prefix else 0
    with tifffile.TiffFile(path) as tif:
        page = tif.series[series_index].pages[page_index]
        array = page.asarray() if page is not None else np.zeros(plane, dtype=pixel_dtype)
    return np.asarray(array).reshape((1,) * len(prefix) + plane)


def _ome_image_metadata(image):
    if image is None:
        return [], {}
    pixels = image.find('{*}Pixels')
    if pixels is None:
        return [], {}
    channels = []
    for node in pixels.findall('{*}Channel'):
        excitation = _convert(node.get('ExcitationWavelength'), node.get('ExcitationWavelengthUnit', 'nm'), 'nanometer')
        channels.append((node.get('Name'), excitation, {}, dict(node.attrib)))
    calibration = {}
    for axis in 'ZYX':
        size = _convert(pixels.get(f'PhysicalSize{axis}'), pixels.get(f'PhysicalSize{axis}Unit', 'µm'), 'micrometer')
        if _positive(size):
            calibration[axis] = (size, 'micrometer')
    interval = _convert(pixels.get('TimeIncrement'), pixels.get('TimeIncrementUnit', 's'), 'second')
    if _positive(interval):
        calibration['T'] = (interval, 'second')
    return channels, calibration


def _positive(value):
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError):
        return False
    return isfinite(number) and number > 0


def _convert(value, unit, target):
    if value is None:
        return None
    try:
        return float(pint.get_application_registry().Quantity(float(value), unit).to(target).magnitude)
    except (ValueError, TypeError, pint.errors.PintError):
        return None


def _metadata(value):
    return asdict(value) if is_dataclass(value) else value


def _source_color(raw):
    if not isinstance(raw, dict):
        return None
    color = (raw.get('channel') or {}).get('color') or {}
    if all(hasattr(color, component) for component in ('r', 'g', 'b')):
        rgb = tuple(int(getattr(color, component)) for component in ('r', 'g', 'b'))
    elif isinstance(color, dict) and all(component in color for component in ('r', 'g', 'b')):
        try:
            rgb = tuple(int(color[component]) for component in ('r', 'g', 'b'))
        except (ValueError, TypeError):
            return None
    elif raw.get('Color') is not None:
        try:
            value = int(raw['Color']) & 0xffffffff
        except (ValueError, TypeError):
            return None
        rgb = tuple((value >> shift) & 255 for shift in (24, 16, 8))
    else:
        return None
    if not any(rgb) or any(not 0 <= component <= 255 for component in rgb):
        return None
    return '#{:02x}{:02x}{:02x}'.format(*rgb)


def _tiff_calibration(page, imagej):
    imagej = imagej or {}
    result = {}
    unit = imagej.get('unit')
    if page is None:
        return result
    page = getattr(page, 'keyframe', page)
    resolution_unit = page.tags.get('ResolutionUnit')
    if not unit and resolution_unit is not None:
        unit = {2: 'inch', 3: 'centimeter'}.get(int(resolution_unit.value))
    if unit:
        for axis in 'XY':
            tag = page.tags.get(f'{axis}Resolution')
            if tag:
                num, den = tag.value
                if num and den:
                    size = _convert(den / num, unit, 'micrometer')
                    if _positive(size):
                        result[axis] = (size, 'micrometer')
        size = _convert(imagej.get('spacing'), unit, 'micrometer')
        if _positive(size):
            result['Z'] = (size, 'micrometer')
    if _positive(imagej.get('finterval')):
        result['T'] = (float(imagej['finterval']), 'second')
    elif _positive(imagej.get('fps')):
        result['T'] = (1.0 / float(imagej['fps']), 'second')
    return result


def _split_channels(data, axes, channels, calibration, scene_index=0, scene_name='Series 1', source_metadata=None,
                    *, missing_planes=()):
    axes = tuple(axes)
    if 'S' in axes and axes[-1] != 'S' and data.shape[axes.index('S')] in (3, 4):
        sample = axes.index('S')
        order = [i for i in range(len(axes)) if i != sample] + [sample]
        data = data.transpose(order)
        if missing_planes:
            missing_planes = tuple(tuple((order.index(axis), value) for axis, value in plane)
                                   for plane in missing_planes)
        axes = tuple(axis for axis in axes if axis != 'S') + ('S',)
    channel_axis = axes.index('C') if 'C' in axes else None
    count = data.shape[channel_axis] if channel_axis is not None else 1
    image_axes = tuple(axis for axis in axes if axis != 'C')
    rgb = image_axes[-1:] == ('S',) and data.shape[-1] in (3, 4)
    display_axes = image_axes[:-1] if rgb else image_axes
    palette = ('green', 'red', 'cyan', 'magenta', 'yellow', 'blue')
    distinctly_colored = ('#00ff00', '#ff0000', '#00ffff', '#ff00ff', '#ffff00', '#0000ff')
    info = []
    for index in range(count):
        name, excitation, channel_calibration, raw = channels[index] if index < len(channels) else (None, None, {}, {})
        wavelength = known_wavelength(name, excitation)
        base = wavelength or name or f'Channel {index + 1}'
        info.append((base, name, wavelength, excitation, channel_calibration, raw))
    counts = Counter(item[0] for item in info)
    used_colors = {}
    result = []
    for index, (base, raw_name, wavelength, excitation, channel_calibration, raw) in enumerate(info):
        selection = [slice(None)] * data.ndim
        if channel_axis is not None:
            selection[channel_axis] = index
        name = f'{base} · C{index + 1}' if counts[base] > 1 else base
        source_color = _source_color(raw)
        if counts[base] > 1:
            used = used_colors.setdefault(base, set())
            colormap = source_color if source_color and source_color not in used else next(
                (color for color in distinctly_colored if color not in used), distinctly_colored[index % len(distinctly_colored)]
            )
            used.add(colormap)
        else:
            colormap = WAVELENGTHS[wavelength][0] if wavelength else source_color or palette[index % len(palette)]
        calibrated = {**calibration, **channel_calibration}
        axis_calibration = [calibrated.get(axis, (1.0, 'pixel' if axis in 'ZYX' else 'dimensionless')) for axis in display_axes]
        metadata = {
            **(source_metadata or {}),
            'napari_lutify_pixel_size_um': tuple(
                value if unit == 'micrometer' else None for value, unit in axis_calibration
            ),
            'napari_lutify_name': name, 'channel_original_name': raw_name,
            'channel_excitation_nm': excitation, 'channel_wavelength': wavelength,
            'channel_index': index, 'channel_metadata': raw, 'channel_duplicate': counts[base] > 1,
            'napari_lutify_scene': scene_index, 'napari_lutify_scene_name': scene_name,
        }
        if missing_planes:
            absent = tuple(
                tuple((axis - int(channel_axis is not None and axis > channel_axis), value)
                      for axis, value in plane if axis != channel_axis)
                for plane in missing_planes
                if all(axis != channel_axis or value == index for axis, value in plane)
            )
            if absent:
                metadata['napari_lutify_missing_tiff_planes'] = absent
        result.append((data[tuple(selection)], {
            'name': name,
            'rgb': rgb,
            'axis_labels': display_axes,
            'scale': tuple(value for value, _ in axis_calibration),
            'units': tuple(unit for _, unit in axis_calibration),
            'colormap': colormap if not rgb and count > 1 else 'gray',
            'metadata': metadata,
        }, 'image'))
    return result
