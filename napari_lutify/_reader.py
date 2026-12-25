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
_EXPOSURE_PATTERN = re.compile(r'exposure[^:\r\n]*[:=]\s*([0-9.]+)\s*(ms|s|us|µs)?', re.IGNORECASE)
_LASER_PATTERN = re.compile(r'(?:laser|power|intensity)[^:\r\n]*[:=]\s*([0-9.]+)\s*(%|mW)?', re.IGNORECASE)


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


def _extract_nd2_timestamps(file, axes):
    """Read per-frame relative acquisition timestamps in seconds from ND2 (grouping Z/P loops cleanly, Item 09)."""
    if 'T' not in axes:
        return None
    n_t = int(file.sizes.get('T', 0))
    if n_t <= 1:
        return None
    try:
        events = file.events(orient='list')
        for key, scale in (('Time [s]', 1.0), ('Time [ms]', 1e-3), ('Time [m]', 60.0)):
            values = events.get(key)
            if values is None or len(values) < n_t:
                continue
            # 1) Explicit T Index column (most reliable)
            t_indices = events.get('T Index')
            if t_indices is not None and len(t_indices) == len(values):
                per_t = {}
                for ti, tv in zip(t_indices, values):
                    if ti is not None and np.isfinite(ti) and tv is not None and np.isfinite(tv):
                        idx = int(ti)
                        if idx not in per_t:
                            per_t[idx] = float(tv) * scale
                if len(per_t) == n_t and all(i in per_t for i in range(n_t)):
                    t0 = per_t[0]
                    return [per_t[i] - t0 for i in range(n_t)]

            # 2) Exact 1-to-1 match with n_t
            if len(values) == n_t:
                arr = [float(v) * scale for v in values if v is not None and np.isfinite(v)]
                if len(arr) == n_t:
                    t0 = arr[0]
                    return [v - t0 for v in arr]

            # 3) Multi-loop events (e.g. T=3, Z=2 -> 6 rows: [0, 0.1, 5, 5.1, 10, 10.1]) without T Index:
            #    filter by Z/P index == 0 if present, or group by exact non-spatial loop stride!
            z_indices = events.get('Z Index')
            p_indices = events.get('P Index')
            if (z_indices is not None and len(z_indices) == len(values)) or (p_indices is not None and len(p_indices) == len(values)):
                filtered = []
                for idx_row, tv in enumerate(values):
                    if z_indices is not None and z_indices[idx_row] not in (0, None):
                        continue
                    if p_indices is not None and p_indices[idx_row] not in (0, None):
                        continue
                    if tv is not None and np.isfinite(tv):
                        filtered.append(float(tv) * scale)
                if len(filtered) == n_t:
                    t0 = filtered[0]
                    return [v - t0 for v in filtered]

            non_spatial = [a for a in axes if a not in ('Y', 'X', 'C', 'S')]
            if 'T' in non_spatial and len(values) % n_t == 0:
                stride = len(values) // n_t
                t_pos = non_spatial.index('T')
                inner_prod = prod(int(file.sizes.get(a, 1)) for a in non_spatial[t_pos + 1:])
                all_other_prod = prod(int(file.sizes.get(a, 1)) for a in non_spatial if a != 'T')
                if stride == inner_prod and stride > 1:
                    sampled = [values[t * stride] for t in range(n_t)]
                    arr = [float(v) * scale for v in sampled if v is not None and np.isfinite(v)]
                    if len(arr) == n_t:
                        t0 = arr[0]
                        return [v - t0 for v in arr]
                elif stride == all_other_prod and t_pos == 0 and stride > 1:
                    sampled = [values[t * stride] for t in range(n_t)]
                    arr = [float(v) * scale for v in sampled if v is not None and np.isfinite(v)]
                    if len(arr) == n_t:
                        t0 = arr[0]
                        return [v - t0 for v in arr]
            # Ambiguous event count (neither 1:1 nor verifiable loop stride): leave uncertain
            # rather than slicing values[:n_t] across Z slices!
    except Exception:
        pass
    try:
        # Fallback: sample frame_metadata per T step for reasonably sized stacks.
        if n_t <= 2000:
            z_count = int(file.sizes.get('Z', 1))
            times = []
            for t in range(n_t):
                fm = file.frame_metadata(t * z_count)
                ch = fm.channels[0] if fm and fm.channels else None
                rel_ms = getattr(getattr(ch, 'time', None), 'relativeTimeMs', None)
                if rel_ms is None or not isfinite(rel_ms):
                    return None
                times.append(float(rel_ms) / 1000.0)
            if len(times) == n_t:
                t0 = times[0]
                return [v - t0 for v in times]
    except Exception:
        pass
    return None


def _parse_nd2_text_info(text_info):
    """Parse exposure, laser power, objective, and date from ND2 text_info dict."""
    info = {}
    if not isinstance(text_info, dict):
        return info
    if text_info.get('date'):
        info['acquisition_date'] = str(text_info['date']).strip()
    if text_info.get('optics'):
        info['objective'] = str(text_info['optics']).strip()
    blob = '\n'.join(str(v) for v in text_info.values() if v)
    m_exp = _EXPOSURE_PATTERN.search(blob)
    if m_exp:
        val, unit = m_exp.group(1), (m_exp.group(2) or 'ms')
        info['exposure'] = f'{val} {unit}'
    m_las = _LASER_PATTERN.search(blob)
    if m_las:
        val, unit = m_las.group(1), (m_las.group(2) or '%')
        info['laser_power'] = f'{val}{unit}'
    return info


def _read_nd2(path):
    import nd2

    with nd2.ND2File(path) as file:
        axes = tuple(file.sizes)
        data = file.to_dask()
        channels = []
        raw_channels = file.metadata.channels or []
        objective_str = None
        for channel in raw_channels:
            info = channel.channel
            calibration = {}
            for axis, calibrated, size in zip('XYZ', channel.volume.axesCalibrated, channel.volume.axesCalibration):
                if calibrated and _positive(size):
                    calibration[axis] = (float(size), 'micrometer')
            channels.append((info.name, info.excitationLambdaNm, calibration, _metadata(channel)))
            if objective_str is None:
                scope = getattr(channel, 'microscope', None)
                if scope is not None:
                    obj_name = getattr(scope, 'objectiveName', None)
                    obj_mag = getattr(scope, 'objectiveMagnification', None)
                    obj_na = getattr(scope, 'objectiveNumericalAperture', None)
                    if obj_name:
                        objective_str = str(obj_name).strip()
                    elif obj_mag:
                        objective_str = f'{obj_mag:g}×' + (f' NA {obj_na:g}' if obj_na else '')
        calibration = {}
        for loop in file.experiment:
            if type(loop).__name__ == 'TimeLoop' and _positive(loop.parameters.periodMs):
                calibration['T'] = (float(loop.parameters.periodMs) / 1000, 'second')
            elif type(loop).__name__ == 'ZStackLoop' and _positive(getattr(loop.parameters, 'stepUm', None)):
                calibration.setdefault('Z', (float(loop.parameters.stepUm), 'micrometer'))
        timestamps_s = _extract_nd2_timestamps(file, axes)
        if timestamps_s is not None and 'T' not in calibration and len(timestamps_s) > 1:
            diffs = np.diff(timestamps_s)
            pos = diffs[diffs > 0]
            if len(pos):
                calibration['T'] = (float(np.median(pos)), 'second')
        attrs = _metadata(file.attributes)
        sig_bits = None
        if isinstance(attrs, dict):
            sb = attrs.get('bitsPerComponentSignificant') or attrs.get('bitsPerComponentInMemory')
            if sb is not None and int(sb) > 0:
                sig_bits = int(sb)
        text_parsed = _parse_nd2_text_info(getattr(file, 'text_info', None) or {})
        props = {}
        if sig_bits is not None:
            props['significant_bits'] = {'value': sig_bits, 'source': 'ND2 metadata'}
        if objective_str or text_parsed.get('objective'):
            props['objective'] = {'value': objective_str or text_parsed['objective'], 'source': 'ND2 metadata'}
        if text_parsed.get('exposure'):
            props['exposure'] = {'value': text_parsed['exposure'], 'source': 'ND2 metadata'}
        if text_parsed.get('laser_power'):
            props['laser_power'] = {'value': text_parsed['laser_power'], 'source': 'ND2 metadata'}
        if text_parsed.get('acquisition_date'):
            props['acquisition_date'] = {'value': text_parsed['acquisition_date'], 'source': 'ND2 metadata'}
        source_metadata = {
            'nd2_metadata': _metadata(file.metadata),
            'nd2_experiment': [_metadata(loop) for loop in file.experiment],
            'nd2_attributes': attrs,
            'napari_lutify_source_format': 'ND2 metadata',
            'napari_lutify_properties': props,
        }
        if timestamps_s is not None:
            source_metadata['napari_lutify_timestamps_s'] = timestamps_s
    return _split_channels(data, axes, channels, calibration, source_metadata=source_metadata,
                           significant_bits=sig_bits)


def _read_tiff(path):
    result = []
    with tifffile.TiffFile(path) as tif:
        xml = tif.ome_metadata
        root = ElementTree.fromstring(xml) if xml else None
        images = root.findall('{*}Image') if root is not None else []
        ome_objectives = {}
        if root is not None:
            for obj in root.findall('.//{*}Objective'):
                oid = obj.get('ID')
                mag = obj.get('NominalMagnification')
                imm = obj.get('Immersion')
                na = obj.get('LensNA')
                parts = []
                if mag:
                    parts.append(f'{float(mag):g}×')
                if imm:
                    parts.append(imm)
                if na:
                    parts.append(f'NA {float(na):g}')
                if oid and parts:
                    ome_objectives[oid] = ' '.join(parts)
        for index, series in enumerate(tif.series):
            image = images[index] if index < len(images) else None
            channels, calibration, extra = _ome_image_metadata(image, ome_objectives)
            first_page = next((page for page in series.pages if page is not None), None)
            ij_cal = _tiff_calibration(first_page, tif.imagej_metadata)
            for axis, value in ij_cal.items():
                calibration.setdefault(axis, value)
            axes = tuple(series.axes)
            data, prefix = _lazy_tiff(path, index, series, first_page)
            missing = tuple(i for i, page in enumerate(getattr(series, '_pages', series)) if page is None)
            missing_planes = ()
            if missing:
                missing_planes = ((),) if prefix is None else tuple(
                    tuple((axis, int(value)) for axis, value in enumerate(np.unravel_index(i, prefix)))
                    for i in missing
                )
            src_fmt = 'OME-TIFF' if image is not None else ('ImageJ TIFF' if tif.imagej_metadata else 'TIFF')
            source_metadata = {
                'ome_xml': xml,
                'imagej_metadata': tif.imagej_metadata,
                'tiff_series_axes': series.axes,
                'tiff_series_shape': series.shape,
                'napari_lutify_source_format': src_fmt,
                'napari_lutify_properties': extra.get('properties', {}),
            }
            if extra.get('timestamps_s') is not None:
                source_metadata['napari_lutify_timestamps_s'] = extra['timestamps_s']
            name = (image.get('Name') if image is not None else None) or series.name or f'Series {index + 1}'
            result.extend(_split_channels(data, axes, channels, calibration, index, name,
                                          source_metadata, missing_planes=missing_planes,
                                          significant_bits=extra.get('significant_bits')))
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


def _ome_image_metadata(image, ome_objectives=None):
    extra = {'properties': {}, 'timestamps_s': None, 'significant_bits': None}
    if image is None:
        return [], {}, extra
    pixels = image.find('{*}Pixels')
    if pixels is None:
        return [], {}, extra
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

    props = extra['properties']
    sb = pixels.get('SignificantBits')
    if sb is not None:
        try:
            sb_int = int(sb)
            if sb_int > 0:
                extra['significant_bits'] = sb_int
                props['significant_bits'] = {'value': sb_int, 'source': 'OME-TIFF'}
        except ValueError:
            pass
    acq = image.find('{*}AcquisitionDate')
    if acq is not None and acq.text:
        props['acquisition_date'] = {'value': acq.text.strip(), 'source': 'OME-TIFF'}
    obj_settings = image.find('{*}ObjectiveSettings')
    if obj_settings is not None and ome_objectives:
        oid = obj_settings.get('ID')
        if oid in ome_objectives:
            props['objective'] = {'value': ome_objectives[oid], 'source': 'OME-TIFF'}
    planes = pixels.findall('{*}Plane')
    if planes:
        per_t = {}
        exposure = None
        for plane in planes:
            if exposure is None and plane.get('ExposureTime') is not None:
                exp_ms = _convert(plane.get('ExposureTime'), plane.get('ExposureTimeUnit', 's'), 'millisecond')
                if _positive(exp_ms):
                    exposure = f'{exp_ms:.4g} ms'
            t_idx = plane.get('TheT')
            dt = plane.get('DeltaT')
            if t_idx is not None and dt is not None:
                dt_s = _convert(dt, plane.get('DeltaTUnit', 's'), 'second')
                if dt_s is not None and isfinite(dt_s):
                    per_t.setdefault(int(t_idx), dt_s)
        if exposure:
            props['exposure'] = {'value': exposure, 'source': 'OME-TIFF'}
        if len(per_t) > 1:
            keys = sorted(per_t)
            if keys == list(range(len(keys))):
                t0 = per_t[0]
                extra['timestamps_s'] = [per_t[k] - t0 for k in keys]
    return channels, calibration, extra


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


def _sensor_max_for_dtype(dtype, significant_bits=None):
    dtype = np.dtype(dtype)
    if np.issubdtype(dtype, np.unsignedinteger):
        bits = int(significant_bits) if significant_bits and 1 <= int(significant_bits) <= dtype.itemsize * 8 else dtype.itemsize * 8
        return float((1 << bits) - 1)
    if np.issubdtype(dtype, np.signedinteger):
        return float(np.iinfo(dtype).max)
    return None


def _split_channels(data, axes, channels, calibration, scene_index=0, scene_name='Series 1', source_metadata=None,
                    *, missing_planes=(), significant_bits=None):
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
    sensor_max = _sensor_max_for_dtype(data.dtype, significant_bits)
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
        base_props = dict((source_metadata or {}).get('napari_lutify_properties') or {})
        metadata = {
            **(source_metadata or {}),
            'napari_lutify_properties': {k: dict(v) for k, v in base_props.items()},
            'napari_lutify_sensor_max': sensor_max,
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


def get_frame_timestamps(layer, n_frames: int | None = None) -> tuple[np.ndarray, str]:
    """Return (axis_values, unit_label) for the time axis of a layer.

    Prefers real per-frame ND2/OME timestamps (s), falls back to calibrated
    TimeIncrement (s), and finally falls back to integer Frame indices.
    """
    axes = [str(a).strip().casefold() for a in getattr(layer, 'axis_labels', ())]
    t_idx = next((i for i, a in enumerate(axes) if a in ('t', 'time')), None)
    data = layer.data[0] if getattr(layer, 'multiscale', False) else layer.data
    if n_frames is None:
        n_frames = int(data.shape[t_idx]) if t_idx is not None else 1

    raw_ts = lutify_metadata(layer.metadata, 'timestamps_s')
    if raw_ts is not None and len(raw_ts) >= n_frames:
        arr = np.asarray(raw_ts[:n_frames], dtype=float)
        if np.all(np.isfinite(arr)):
            return arr, 's'

    # Check user-overridden or calibrated time interval
    props = lutify_metadata(layer.metadata, 'properties') or {}
    interval_entry = props.get('time_interval_s')
    if interval_entry and _positive(interval_entry.get('value')):
        dt = float(interval_entry['value'])
        return np.arange(n_frames, dtype=float) * dt, 's'

    if t_idx is not None and t_idx < len(layer.scale) and t_idx < len(layer.units):
        try:
            dt = float((layer.scale[t_idx] * layer.units[t_idx]).to('second').magnitude)
            if _positive(dt):
                return np.arange(n_frames, dtype=float) * dt, 's'
        except Exception:
            pass
    return np.arange(n_frames, dtype=float), 'Frame'


def extract_image_properties(layers) -> dict[str, dict]:
    """Assemble standardized microscopy properties with value + provenance source."""
    if not layers:
        return {}
    ref = layers[0]
    data = ref.data[0] if ref.multiscale else ref.data
    shape = tuple(data.shape)
    axes = tuple(str(a).strip().upper() for a in ref.axis_labels)
    src_fmt = lutify_metadata(ref.metadata, 'source_format') or 'Image data'
    stored = dict(lutify_metadata(ref.metadata, 'properties') or {})

    def axis_pos(*names):
        for i, a in enumerate(axes):
            if a in names:
                return i
        return None

    y_idx = axis_pos('Y') if axis_pos('Y') is not None else (len(shape) - 2 if len(shape) >= 2 else None)
    x_idx = axis_pos('X') if axis_pos('X') is not None else (len(shape) - 1 if len(shape) >= 1 else None)
    z_idx = axis_pos('Z', 'DEPTH')
    t_idx = axis_pos('T', 'TIME')

    w = shape[x_idx] if x_idx is not None and x_idx < len(shape) else None
    h = shape[y_idx] if y_idx is not None and y_idx < len(shape) else None
    dtype = np.dtype(data.dtype)
    bit_depth = f'{dtype.itemsize * 8}-bit ({dtype.name})'

    px_sizes = lutify_metadata(ref.metadata, 'pixel_size_um')
    def _cal_um(idx):
        if idx is None:
            return None
        if px_sizes is not None and idx < len(px_sizes) and px_sizes[idx] is not None and _positive(px_sizes[idx]):
            return float(px_sizes[idx])
        if idx < len(ref.scale) and idx < len(ref.units):
            try:
                val = float((ref.scale[idx] * ref.units[idx]).to('micrometer').magnitude)
                if _positive(val):
                    return val
            except Exception:
                pass
        return None

    px_x = _cal_um(x_idx)
    px_y = _cal_um(y_idx)
    z_step = _cal_um(z_idx)
    t_int = None
    if t_idx is not None and t_idx < len(ref.scale) and t_idx < len(ref.units):
        try:
            val = float((ref.scale[t_idx] * ref.units[t_idx]).to('second').magnitude)
            if _positive(val):
                t_int = val
        except Exception:
            pass

    def _entry(key, default_val, default_src):
        if key in stored and stored[key].get('value') not in (None, ''):
            return dict(stored[key])
        if default_val not in (None, ''):
            return {'value': default_val, 'source': default_src}
        return {'value': None, 'source': 'Not recorded'}

    sig_default = dtype.itemsize * 8 if np.issubdtype(dtype, np.integer) else None
    props = {
        'image_size': {'value': f'{w} × {h}' if w is not None and h is not None else str(shape), 'source': 'Array shape'},
        'bit_depth': {'value': bit_depth, 'source': 'Array dtype'},
        'significant_bits': _entry('significant_bits', sig_default, 'Inferred from dtype'),
        'pixel_size_x_um': _entry('pixel_size_x_um', px_x, src_fmt),
        'pixel_size_y_um': _entry('pixel_size_y_um', px_y, src_fmt),
        'z_step_um': _entry('z_step_um', z_step, src_fmt),
        'time_interval_s': _entry('time_interval_s', t_int, src_fmt),
        'frames': {'value': int(shape[t_idx]) if t_idx is not None else 1, 'source': 'Array shape'},
        'z_slices': {'value': int(shape[z_idx]) if z_idx is not None else 1, 'source': 'Array shape'},
        'channels': {'value': ', '.join(lutify_metadata(l.metadata, 'name') or l.name for l in layers), 'source': src_fmt},
        'objective': _entry('objective', None, src_fmt),
        'exposure': _entry('exposure', None, src_fmt),
        'laser_power': _entry('laser_power', None, src_fmt),
        'acquisition_date': _entry('acquisition_date', None, src_fmt),
    }
    return props


def apply_calibration_override(layers, *, pixel_size_x_um=None, pixel_size_y_um=None,
                               z_step_um=None, time_interval_s=None,
                               significant_bits=None, extra_properties=None):
    """Apply manual calibration & metadata overrides across all layers of a scene."""
    for layer in layers:
        axes = tuple(str(a).strip().upper() for a in layer.axis_labels)
        scales = list(layer.scale)
        units = list(layer.units)
        orig_px_meta = lutify_metadata(layer.metadata, 'pixel_size_um')
        if orig_px_meta is not None and lutify_metadata(layer.metadata, 'original_pixel_size_um') is None:
            layer.metadata['napari_lutify_original_pixel_size_um'] = tuple(orig_px_meta)
        px_meta = list(orig_px_meta or [None] * layer.ndim)
        if len(px_meta) < layer.ndim:
            px_meta.extend([None] * (layer.ndim - len(px_meta)))
        props = dict(lutify_metadata(layer.metadata, 'properties') or {})
        updated_spatial = False

        def _update_axis(axis_names, value, unit_name, prop_key, update_px=True):
            nonlocal updated_spatial
            if value is None or not _positive(value):
                return
            props[prop_key] = {'value': float(value), 'source': 'Manual'}
            for idx, a in enumerate(axes):
                if a in axis_names:
                    scales[idx] = float(value)
                    units[idx] = unit_name
                    if update_px:
                        px_meta[idx] = float(value)
                        updated_spatial = True

        _update_axis(('X',), pixel_size_x_um, 'micrometer', 'pixel_size_x_um', True)
        _update_axis(('Y',), pixel_size_y_um, 'micrometer', 'pixel_size_y_um', True)
        _update_axis(('Z', 'DEPTH'), z_step_um, 'micrometer', 'z_step_um', True)
        _update_axis(('T', 'TIME'), time_interval_s, 'second', 'time_interval_s', False)

        if significant_bits is not None and int(significant_bits) > 0:
            sb = int(significant_bits)
            props['significant_bits'] = {'value': sb, 'source': 'Manual'}
            layer.metadata['napari_lutify_sensor_max'] = _sensor_max_for_dtype(layer.dtype, sb)

        if extra_properties:
            for key, value in extra_properties.items():
                if value not in (None, ''):
                    props[key] = {'value': value, 'source': 'Manual'}

        layer.metadata['napari_lutify_properties'] = props
        layer.metadata['napari_lutify_pixel_size_um'] = tuple(px_meta)
        if updated_spatial:
            layer.metadata['napari_lutify_calibration_source'] = 'Manual'
        layer.scale = tuple(scales)
        layer.units = tuple(units)


def sync_layer_calibration_metadata(layer) -> tuple[float | None, ...]:
    """Synchronize `napari_lutify_pixel_size_um` from live physical `layer.scale` / `layer.units`."""
    ndim = int(getattr(layer, 'ndim', len(layer.scale)))
    px_meta = list(lutify_metadata(layer.metadata, 'pixel_size_um') or [None] * ndim)
    if len(px_meta) < ndim:
        px_meta.extend([None] * (ndim - len(px_meta)))
    elif len(px_meta) > ndim:
        px_meta = px_meta[-ndim:]
    scales = list(getattr(layer, 'scale', ()))
    units = list(getattr(layer, 'units', ()))
    for i in range(min(ndim, len(scales), len(units))):
        try:
            u = units[i]
            val = float((float(scales[i]) * u).to('micrometer').magnitude)
            if val > 0 and np.isfinite(val):
                px_meta[i] = val
        except Exception:
            pass
    result = tuple(px_meta)
    layer.metadata['napari_lutify_pixel_size_um'] = result
    return result


def apply_channel_override(layer, *, name: str | None = None, wavelength: str | None = None,
                           colormap: str | None = None):
    """Manually correct channel identity (e.g. fix 488 misidentified as 405)."""
    if wavelength is not None:
        wl = str(wavelength).strip()
        if wl in WAVELENGTHS:
            layer.metadata['channel_wavelength'] = wl
            layer.metadata['channel_duplicate'] = False
            if colormap is None:
                colormap = WAVELENGTHS[wl][0]
            if name is None:
                name = wl
        elif wl == '':
            layer.metadata['channel_wavelength'] = None
    if name is not None and str(name).strip():
        clean = str(name).strip()
        layer.metadata['napari_lutify_name'] = clean
        layer.name = clean
    if colormap is not None and str(colormap).strip():
        layer.colormap = str(colormap).strip()
    layer.metadata['channel_override_source'] = 'Manual'
