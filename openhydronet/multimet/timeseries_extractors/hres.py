# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Extractors for ECMWF IFS High Resolution (HRES) operational forecasts."""

from __future__ import annotations

import concurrent.futures
import datetime
import importlib.util
import json
import logging
import struct
import sys
import threading
from typing import TYPE_CHECKING, Any

import dask
import gcsfs
import numpy as np
import pandas as pd
import tqdm
import xarray as xr

from openhydronet.multimet.timeseries_extractors._common import (
    align_or_build_weights,
    normalize_source_mode,
    normalize_utc_date,
)
from openhydronet.multimet.timeseries_extractors.base import BaseExtractor
from openhydronet.multimet.timeseries_extractors.config import (
    FORECAST_LEAD_DAYS,
    PRODUCT_BANDS,
    PRODUCT_METADATA_ATTRS,
    WEATHERBENCH2_HRES_ZARR_URI,
    Product,
)
from openhydronet.multimet.utils.spatial import (
    slice_coordinates_by_bounds,
    slice_dataset_by_bounds,
)
from openhydronet.multimet.utils.storage import is_remote_target

if TYPE_CHECKING:
    from collections.abc import Sequence

    import fsspec
    import geopandas as gpd

    from openhydronet.multimet.utils.zonal import ZonalWeightMatrix

ECMWF_OPEN_DATA_BUCKET = 'ecmwf-open-data'
OPEN_DATA_LEAD_STEPS: tuple[int, ...] = (
    24,
    48,
    72,
    96,
    120,
    144,
    168,
    192,
    216,
    240,
)
OPEN_DATA_GRID_SHAPE: tuple[int, int] = (721, 1440)
WB2_HRES_END_DATE = pd.Timestamp('2023-01-10')
OPEN_DATA_START_DATE = pd.Timestamp('2024-02-29')
OPEN_DATA_RADIATION_START_DATE = pd.Timestamp('2024-03-06')

logger = logging.getLogger(__name__)

_DECODE_LOCK = threading.Lock()
_MAX_GRIB2_MESSAGE_BYTES = 64 * 1024 * 1024
_GRIB2_MIN_BYTES = 20
_GRIB2_HEADER_LEN = 16
_GRIB2_SEC_HEADER_LEN = 5
_GRIB2_SEC3_GRID = 3
_GRIB2_SEC4_PROD = 4
_GRIB2_SEC5_DATA_REP = 5
_GRIB2_SEC6_BITMAP = 6
_GRIB2_SEC7_DATA = 7
_GRIB2_SEC5_MIN_LEN = 11
_GRIB2_SEC5_IEEE_TEMPLATE = 4
_GRIB2_SEC6_MIN_LEN = 6
_GRIB2_SEC6_NO_BITMAP = 255
_GRIB2_SURFACE_MEAN_SEA_LEVEL = 101
_PDS_MIN_CATEGORY_NUMBERS = 2
_PDS_FIRST_SURFACE_TYPE_INDEX = 13
_SECTION4_MIN_LEN_CATEGORY = 11
_SECTION4_MIN_LEN_SURFACE_TYPE = 23
_SUBDAILY_3H_CUTOFF_HOURS = 144
_HOURS_PER_DAY = 24
_SECONDS_PER_DAY = 86400.0
_KELVIN_OFFSET = 273.15
_HALF_CIRCLE_DEG = 180.0
_FULL_CIRCLE_DEG = 360.0
_COORD_MATCH_ATOL = 1e-3
_NS_HEURISTIC_THRESHOLD = 1e9
_PRECIP_MM_UNITS: frozenset[str] = frozenset(
    {'kg/(m^2)', 'kg m**-2', 'kg/m^2', 'kg m-2', 'mm'}
)
_OPTIONAL_RADIATION_PARAMS: frozenset[str] = frozenset({'ssr', 'str'})
_RADIATION_BANDS: frozenset[str] = frozenset(
    {
        'hres_surface_net_solar_radiation',
        'hres_surface_net_thermal_radiation',
    }
)


def _has_module(name: str) -> bool:
    """Return True when ``name`` is an importable module with a valid spec."""
    mod = sys.modules.get(name)
    if mod is not None:
        return getattr(mod, '__spec__', None) is not None
    return importlib.util.find_spec(name) is not None


def _match_coord_mask(
    coords: np.ndarray,
    target_coords: np.ndarray,
    *,
    circular: bool = False,
) -> np.ndarray:
    """Return boolean mask of ``coords`` present in ``target_coords``."""
    if circular:
        diff = (
            coords[:, None] - target_coords[None, :] + _HALF_CIRCLE_DEG
        ) % _FULL_CIRCLE_DEG - _HALF_CIRCLE_DEG
        return np.any(np.abs(diff) <= _COORD_MATCH_ATOL, axis=1)
    return np.any(
        np.abs(coords[:, None] - target_coords[None, :]) <= _COORD_MATCH_ATOL,
        axis=1,
    )


def _narrow_coords_to_weights(
    sub_lats: np.ndarray,
    sub_lons: np.ndarray,
    lat_idx: np.ndarray | None,
    lon_idx: np.ndarray | None,
    weights_matrix: ZonalWeightMatrix,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Narrow sliced coordinates to those covered by ``weights_matrix``."""
    wm_lats = np.asarray(weights_matrix.lats, dtype=np.float64)
    wm_lons = np.asarray(weights_matrix.lons, dtype=np.float64)
    lat_mask = _match_coord_mask(sub_lats, wm_lats, circular=False)
    lon_mask = _match_coord_mask(sub_lons, wm_lons, circular=True)
    if (
        np.any(lat_mask)
        and np.any(lon_mask)
        and (not np.all(lat_mask) or not np.all(lon_mask))
    ):
        rel_lat = np.where(lat_mask)[0]
        rel_lon = np.where(lon_mask)[0]
        sub_lats = sub_lats[rel_lat]
        sub_lons = sub_lons[rel_lon]
        lat_idx = lat_idx[rel_lat] if lat_idx is not None else rel_lat
        lon_idx = lon_idx[rel_lon] if lon_idx is not None else rel_lon
    return sub_lats, sub_lons, lat_idx, lon_idx


def _narrow_dataset_to_weights(
    sub: xr.Dataset,
    weights_matrix: ZonalWeightMatrix | None,
) -> xr.Dataset:
    """Narrow a sliced WB2 dataset to ``weights_matrix`` coordinates."""
    if weights_matrix is None:
        return sub
    sub_lats = sub.latitude.to_numpy().astype(np.float64)
    sub_lons = sub.longitude.to_numpy().astype(np.float64)
    wm_lats = np.asarray(weights_matrix.lats, dtype=np.float64)
    wm_lons = np.asarray(weights_matrix.lons, dtype=np.float64)
    lat_mask = _match_coord_mask(sub_lats, wm_lats, circular=False)
    lon_mask = _match_coord_mask(sub_lons, wm_lons, circular=True)
    if (
        np.any(lat_mask)
        and np.any(lon_mask)
        and (not np.all(lat_mask) or not np.all(lon_mask))
    ):
        return sub.isel(
            latitude=np.where(lat_mask)[0],
            longitude=np.where(lon_mask)[0],
        )
    return sub


def _has_grib2_grid_section(raw_bytes: bytes) -> bool:
    """Return True when a GRIB2 message includes Section 3 (Grid Definition)."""
    if (
        len(raw_bytes) < _GRIB2_MIN_BYTES
        or raw_bytes[:4] != b'GRIB'
        or raw_bytes[-4:] != b'7777'
    ):
        return False
    pos = _GRIB2_HEADER_LEN
    end = len(raw_bytes) - 4
    while pos + _GRIB2_SEC_HEADER_LEN <= end:
        sec_len, sec_num = struct.unpack(
            '>IB', raw_bytes[pos : pos + _GRIB2_SEC_HEADER_LEN]
        )
        if sec_len < _GRIB2_SEC_HEADER_LEN or pos + sec_len > end:
            return False
        if sec_num == _GRIB2_SEC3_GRID:
            return True
        pos += sec_len
    return False


def deaccumulate(
    accumulated: np.ndarray,
    *,
    clip_negative: bool = False,
    lead_days: Sequence[int] | None = None,
) -> np.ndarray:
    """Convert a run-cumulative forecast stack into per-lead-day increments."""
    if lead_days is not None:
        days_list = [int(d) for d in lead_days]
        expected = list(range(1, len(days_list) + 1))
        if days_list != expected:
            raise ValueError(
                'deaccumulate requires contiguous lead days '
                f'{expected}, got {days_list}.'
            )
    daily = np.empty_like(accumulated)
    daily[0] = accumulated[0]
    difference = accumulated[1:] - accumulated[:-1]
    daily[1:] = np.maximum(0.0, difference) if clip_negative else difference
    return daily


def parse_ecmwf_index(
    idx_text: str,
    wanted_params: set[str] | frozenset[str],
    *,
    max_message_bytes: int = _MAX_GRIB2_MESSAGE_BYTES,
) -> dict[str, tuple[int, int]]:
    """Parse validated ``(start, end)`` byte ranges from an ``.index`` file."""
    byte_ranges: dict[str, tuple[int, int]] = {}
    for line in idx_text.splitlines():
        line_s = line.strip()
        if not line_s:
            continue
        entry = json.loads(line_s)
        param = entry.get('param')
        if param in wanted_params and entry.get('levtype') == 'sfc':
            offset = int(entry['_offset'])
            length = int(entry['_length'])
            if offset < 0 or length <= 0 or length > max_message_bytes:
                raise ValueError(
                    f'Invalid GRIB2 byte range for param {param!r}: '
                    f'offset={offset}, length={length} '
                    f'(max={max_message_bytes}).'
                )
            byte_ranges[param] = (offset, offset + length)
    return byte_ranges


def _pds_to_param(
    cat_num: tuple[int, int], surface_type: int | None = None
) -> str | None:
    """Map WMO GRIB2 (category, number) and fixed surface type to shortName."""
    if cat_num == (3, 0):
        return 'msl' if surface_type == _GRIB2_SURFACE_MEAN_SEA_LEVEL else 'sp'
    return {
        (0, 0): '2t',
        (1, 193): 'tp',
        (1, 52): 'tp',
        (1, 8): 'tp',
        # Surface (10 m) wind components.
        (2, 2): '10u',
        (2, 3): '10v',
        (4, 9): 'ssr',
        (180, 176): 'ssr',
        (5, 5): 'str',
        (180, 177): 'str',
    }.get(cat_num)


def _normalize_grib_units(
    arr: np.ndarray, param: str, unit_str: str
) -> np.ndarray:
    """Normalize GRIB2 values to canonical WMO units (K for 2t, m for tp)."""
    unit_clean = unit_str.strip().strip('[]').strip().lower()
    if unit_clean == 'c':
        return arr + np.float32(_KELVIN_OFFSET)
    if param == 'tp' and unit_clean in _PRECIP_MM_UNITS:
        return arr * np.float32(1e-3)
    return arr


def _validate_decoded_grid(
    arr: np.ndarray,
    expected_shape: tuple[int, int],
    *,
    param: str = '',
    detected_param: str | None = None,
    context: str = '',
) -> np.ndarray:
    """Validate parameter identity and reshape decoded GRIB2 values."""
    if param and detected_param is not None and detected_param != param:
        label = f' at {context}' if context else ''
        raise ValueError(
            f'GRIB2 parameter mismatch{label}: '
            f'expected {param!r}, got {detected_param!r}'
        )
    if arr.size != expected_shape[0] * expected_shape[1]:
        label = f' for {param} at {context}' if (param or context) else ''
        raise ValueError(
            f'Grid size mismatch{label}: '
            f'got {arr.size} values, expected {expected_shape}'
        )
    return arr.reshape(expected_shape)


def _decode_grib2_eccodes(
    raw_bytes: bytes,
    expected_shape: tuple[int, int],
    *,
    param: str,
    context: str,
) -> np.ndarray | None:
    """Decode GRIB2 via eccodes, returning None if eccodes fails to load."""
    try:
        import eccodes  # type: ignore[import-untyped]  # noqa: PLC0415
    except (ImportError, OSError, RuntimeError):
        return None

    with _DECODE_LOCK:
        gid = eccodes.codes_new_from_message(raw_bytes)
        try:
            short_name = str(eccodes.codes_get(gid, 'shortName'))
            bitmap_present = int(eccodes.codes_get(gid, 'bitmapPresent'))
            missing_val = float(eccodes.codes_get(gid, 'missingValue'))
            try:
                unit_str = str(eccodes.codes_get(gid, 'units'))
            except Exception:  # noqa: BLE001 - eccodes raises CodesInternalError when key missing
                unit_str = ''
            vals = eccodes.codes_get_values(gid)
        finally:
            eccodes.codes_release(gid)

    arr = vals.astype(np.float32, copy=False)
    arr = _validate_decoded_grid(
        arr,
        expected_shape,
        param=param,
        detected_param=short_name,
        context=context,
    )
    if bitmap_present:
        arr = np.where(np.isclose(arr, np.float32(missing_val)), np.nan, arr)
    return _normalize_grib_units(arr, param or short_name, unit_str)


def _decode_grib2_rasterio(
    raw_bytes: bytes,
    expected_shape: tuple[int, int],
    *,
    param: str,
    context: str,
) -> np.ndarray:
    """Decode GRIB2 via GDAL/rasterio MemoryFile."""
    from rasterio.io import (  # type: ignore[import-untyped]  # noqa: PLC0415
        MemoryFile,
    )

    with (
        _DECODE_LOCK,
        MemoryFile(raw_bytes, ext='.grib2') as memfile,
        memfile.open() as dataset,
    ):
        arr = dataset.read(1).astype(np.float32)
        nodata = dataset.nodata
        grib_tags = dataset.tags(1)
        grib_unit = grib_tags.get('GRIB_UNIT', '')
        pds_nums = grib_tags.get('GRIB_PDS_TEMPLATE_NUMBERS', '').split()

    detected_param: str | None = None
    if len(pds_nums) >= _PDS_MIN_CATEGORY_NUMBERS:
        cat_num = (int(pds_nums[0]), int(pds_nums[1]))
        surface_type = (
            int(pds_nums[_PDS_FIRST_SURFACE_TYPE_INDEX])
            if len(pds_nums) > _PDS_FIRST_SURFACE_TYPE_INDEX
            else None
        )
        detected_param = _pds_to_param(cat_num, surface_type)

    arr = _validate_decoded_grid(
        arr,
        expected_shape,
        param=param,
        detected_param=detected_param,
        context=context,
    )
    if nodata is not None:
        arr = np.where(np.isclose(arr, np.float32(nodata)), np.nan, arr)
    return _normalize_grib_units(
        arr, param or (detected_param or ''), grib_unit
    )


def _parse_raw_grib2_sections(
    raw_bytes: bytes,
) -> tuple[tuple[int, int] | None, int | None, bytes | None]:
    """Scan GRIB2 sections 4-7 and validate IEEE float template/bitmap."""
    pos = _GRIB2_HEADER_LEN
    end = len(raw_bytes) - 4
    cat_num_hdr: tuple[int, int] | None = None
    surface_type_hdr: int | None = None
    data_bytes: bytes | None = None

    while pos + _GRIB2_SEC_HEADER_LEN <= end:
        sec_len, sec_num = struct.unpack(
            '>IB', raw_bytes[pos : pos + _GRIB2_SEC_HEADER_LEN]
        )
        if sec_len < _GRIB2_SEC_HEADER_LEN or pos + sec_len > end:
            break
        sec = raw_bytes[pos : pos + sec_len]
        if (
            sec_num == _GRIB2_SEC4_PROD
            and sec_len >= _SECTION4_MIN_LEN_CATEGORY
        ):
            cat_num_hdr = (sec[9], sec[10])
            if sec_len >= _SECTION4_MIN_LEN_SURFACE_TYPE:
                surface_type_hdr = sec[22]
        elif sec_num == _GRIB2_SEC5_DATA_REP and sec_len >= _GRIB2_SEC5_MIN_LEN:
            template_num = struct.unpack('>H', sec[9:11])[0]
            if template_num != _GRIB2_SEC5_IEEE_TEMPLATE:
                raise ValueError(
                    f'Unsupported GRIB2 Section 5 template: {template_num} '
                    '(expected 4 for IEEE float)'
                )
        elif sec_num == _GRIB2_SEC6_BITMAP and sec_len >= _GRIB2_SEC6_MIN_LEN:
            bitmap_indicator = sec[5]
            if bitmap_indicator != _GRIB2_SEC6_NO_BITMAP:
                raise ValueError(
                    'Unsupported GRIB2 Section 6 bitmap indicator: '
                    f'{bitmap_indicator} (expected 255)'
                )
        elif sec_num == _GRIB2_SEC7_DATA:
            data_bytes = sec[_GRIB2_SEC_HEADER_LEN:]
        pos += sec_len
    return cat_num_hdr, surface_type_hdr, data_bytes


def _decode_grib2_raw_ieee(
    raw_bytes: bytes,
    expected_shape: tuple[int, int],
    *,
    param: str,
    context: str,
) -> np.ndarray:
    """Pure-Python fallback decoder for uncompressed IEEE float GRIB2."""
    cat_num_hdr, surface_type_hdr, data_bytes = _parse_raw_grib2_sections(
        raw_bytes
    )
    detected_param = (
        _pds_to_param(cat_num_hdr, surface_type_hdr)
        if cat_num_hdr is not None
        else None
    )
    if data_bytes is None:
        raise ValueError(
            'GRIB2 message is missing Section 7 (Data Section) for '
            f'{param or "unknown"} at {context or "unknown"}.'
        )
    arr = np.frombuffer(data_bytes, dtype='>f4').astype(np.float32, copy=True)
    return _validate_decoded_grid(
        arr,
        expected_shape,
        param=param,
        detected_param=detected_param,
        context=context,
    )


def decode_grib2_message(
    raw_bytes: bytes,
    expected_shape: tuple[int, int],
    *,
    param: str = '',
    context: str = '',
) -> np.ndarray:
    """Decode a GRIB2 message into a 2D float32 array in raw WMO units."""
    if _has_module('eccodes'):
        decoded = _decode_grib2_eccodes(
            raw_bytes, expected_shape, param=param, context=context
        )
        if decoded is not None:
            return decoded

    if _has_module('rasterio') and _has_grib2_grid_section(raw_bytes):
        return _decode_grib2_rasterio(
            raw_bytes, expected_shape, param=param, context=context
        )

    if (
        len(raw_bytes) >= _GRIB2_MIN_BYTES
        and raw_bytes[:4] == b'GRIB'
        and raw_bytes[-4:] == b'7777'
    ):
        return _decode_grib2_raw_ieee(
            raw_bytes, expected_shape, param=param, context=context
        )

    raise ImportError(
        'eccodes or rasterio is required to decode ECMWF Open Data GRIB2 '
        'files. Install eccodes or rasterio.'
    )


def find_latest_hres_open_data_date(
    bucket: str = ECMWF_OPEN_DATA_BUCKET,
    reference_date: str | pd.Timestamp | None = None,
    max_lookback_days: int = 7,
    require_full_10d: bool = True,  # noqa: FBT001, FBT002
    fs: fsspec.AbstractFileSystem | None = None,
) -> pd.Timestamp:
    """Find latest published ECMWF Open Data 00z HRES initialization date."""
    if fs is None:
        fs = gcsfs.GCSFileSystem(token='anon')  # noqa: S106

    bucket_clean = bucket.removeprefix('gs://').strip('/')
    if (
        reference_date is None
        or str(reference_date).strip().lower() == 'latest'
    ):
        ref_dt = normalize_utc_date(datetime.datetime.now(datetime.UTC))
    else:
        ref_dt = normalize_utc_date(reference_date)

    check_step = 240 if require_full_10d else _HOURS_PER_DAY
    for offset in range(max_lookback_days + 1):
        cand_dt = ref_dt - pd.Timedelta(days=offset)
        date_str = cand_dt.strftime('%Y%m%d')
        idx_path = (
            f'{bucket_clean}/{date_str}/00z/ifs/0p25/oper/'
            f'{date_str}000000-{check_step}h-oper-fc.index'
        )
        if fs.exists(idx_path):
            return cand_dt

    raise FileNotFoundError(
        'No published ECMWF Open Data 00z HRES forecast found within '
        f'{max_lookback_days} days of {ref_dt.strftime("%Y-%m-%d")} '
        f'in bucket gs://{bucket_clean}.'
    )


def _read_index_files(
    fs: fsspec.AbstractFileSystem,
    idx_paths: list[str],
    date_str: str,
    first_boundary_idx: str,
) -> dict[str, bytes]:
    """Batch-read ECMWF ``.index`` files and raise if any step is missing."""
    idx_contents: dict[str, bytes] = {}
    if hasattr(fs, 'cat'):
        try:
            raw_cat = fs.cat(idx_paths, on_error='omit')
        except TypeError:
            try:
                raw_cat = fs.cat(idx_paths)
            except FileNotFoundError as exc:
                raise FileNotFoundError(
                    f'Incomplete ECMWF Open Data HRES run for {date_str}: '
                    f'{first_boundary_idx} exists but {exc} is missing.'
                ) from exc
        for path, val in raw_cat.items():
            if isinstance(val, BaseException):
                continue
            idx_contents[path] = (
                val.encode('utf-8') if isinstance(val, str) else bytes(val)
            )
    else:
        for path in idx_paths:
            try:
                with fs.open(path, 'rb') as handle:
                    idx_contents[path] = handle.read()
            except FileNotFoundError:
                continue

    missing_idx = [p for p in idx_paths if p not in idx_contents]
    if missing_idx:
        raise FileNotFoundError(
            f'Incomplete ECMWF Open Data HRES run for {date_str}: '
            f'{first_boundary_idx} exists but {missing_idx} are missing.'
        )
    return idx_contents


def _expand_open_data_steps(
    fs: fsspec.AbstractFileSystem,
    prefix: str,
    sorted_steps: tuple[int, ...],
) -> tuple[int, ...]:
    """Expand 24h boundary steps to 3h/6h sub-daily steps when published."""
    if not (
        all(s % _HOURS_PER_DAY == 0 for s in sorted_steps)
        and fs.exists(f'{prefix}-3h-oper-fc.index')
    ):
        return sorted_steps
    expanded: list[int] = []
    for boundary_step in sorted_steps:
        day_start = boundary_step - _HOURS_PER_DAY
        stride = 3 if boundary_step <= _SUBDAILY_3H_CUTOFF_HOURS else 6
        expanded.extend(range(day_start + stride, boundary_step + 1, stride))
    return tuple(sorted(set(expanded)))


def _collect_grib2_ranges(
    prefix: str,
    sorted_steps: tuple[int, ...],
    boundary_step_set: set[int],
    idx_contents: dict[str, bytes],
) -> tuple[list[str], list[int], list[int], list[tuple[int, str]]]:
    """Collect byte ranges from parsed ``.index`` files for all steps."""
    instant_params = ('2t', 'sp')
    target_params = (*instant_params, 'tp', 'ssr', 'str')
    grib_paths: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    order: list[tuple[int, str]] = []

    for step in sorted_steps:
        idx_p = f'{prefix}-{step}h-oper-fc.index'
        grib_p = f'{prefix}-{step}h-oper-fc.grib2'
        needed = target_params if step in boundary_step_set else instant_params
        ranges = parse_ecmwf_index(
            idx_contents[idx_p].decode('utf-8'), set(needed)
        )
        missing_req = [
            p
            for p in needed
            if p not in ranges and p not in _OPTIONAL_RADIATION_PARAMS
        ]
        if missing_req:
            raise RuntimeError(
                f'Missing surface parameters {missing_req} in {idx_p}'
            )
        for param in needed:
            if param not in ranges:
                continue
            start_off, end_off = ranges[param]
            grib_paths.append(grib_p)
            starts.append(start_off)
            ends.append(end_off)
            order.append((step, param))
    return grib_paths, starts, ends, order


def _assemble_open_data_bands(
    decoded: dict[tuple[int, str], np.ndarray],
    steps_by_day: dict[int, list[int]],
    lead_days: list[int],
    boundary_steps: dict[int, int],
    date_str: str,
) -> dict[str, np.ndarray]:
    """Convert decoded GRIB2 arrays into Caravan MultiMet daily bands."""
    t2m = np.stack(
        [
            np.mean([decoded[(s, '2t')] for s in steps_by_day[d]], axis=0)
            for d in lead_days
        ],
        axis=0,
    ) - np.float32(_KELVIN_OFFSET)
    sp = np.stack(
        [
            np.mean([decoded[(s, 'sp')] for s in steps_by_day[d]], axis=0)
            for d in lead_days
        ],
        axis=0,
    ) * np.float32(1e-3)
    tp = deaccumulate(
        np.stack([decoded[(boundary_steps[d], 'tp')] for d in lead_days]),
        clip_negative=True,
        lead_days=lead_days,
    ) * np.float32(1000.0)

    out: dict[str, np.ndarray] = {
        'hres_temperature_2m': t2m.astype(np.float32),
        'hres_surface_pressure': sp.astype(np.float32),
        'hres_total_precipitation': tp.astype(np.float32),
    }
    for param, band in (
        ('ssr', 'hres_surface_net_solar_radiation'),
        ('str', 'hres_surface_net_thermal_radiation'),
    ):
        if all((boundary_steps[d], param) in decoded for d in lead_days):
            rad = deaccumulate(
                np.stack(
                    [decoded[(boundary_steps[d], param)] for d in lead_days]
                ),
                clip_negative=False,
                lead_days=lead_days,
            ) / np.float32(_SECONDS_PER_DAY)
            out[band] = rad.astype(np.float32)
        else:
            logger.warning(
                'ECMWF Open Data HRES %s missing %r; leaving %s as NaN.',
                date_str,
                param,
                band,
            )
    return out


def _fetch_open_data_day_grids(  # noqa: PLR0913, PLR0917
    fs: fsspec.AbstractFileSystem,
    bucket: str,
    dt: pd.Timestamp,
    lead_steps: Sequence[int] = OPEN_DATA_LEAD_STEPS,
    lat_idx: np.ndarray | None = None,
    lon_idx: np.ndarray | None = None,
) -> dict[str, np.ndarray] | None:
    """Fetch and decode 1 initialization date of ECMWF Open Data GRIB2 slices.

    Returns ``None`` if the initialization date is not published upstream.
    Raises ``FileNotFoundError`` if the run is only partially published.
    Missing ``ssr``/``str`` (e.g. ``2024-02-29..2024-03-05``) are omitted with a
    warning so those bands stay ``NaN`` rather than failing the day.
    """
    sorted_steps = tuple(sorted(int(s) for s in lead_steps))
    if not sorted_steps:
        raise ValueError('lead_steps cannot be empty.')

    bucket_clean = bucket.removeprefix('gs://').strip('/')
    date_str = normalize_utc_date(dt).strftime('%Y%m%d')
    prefix = f'{bucket_clean}/{date_str}/00z/ifs/0p25/oper/{date_str}000000'

    first_boundary_idx = f'{prefix}-{sorted_steps[0]}h-oper-fc.index'
    if not fs.exists(first_boundary_idx):
        return None

    sorted_steps = _expand_open_data_steps(fs, prefix, sorted_steps)
    idx_paths = [f'{prefix}-{step}h-oper-fc.index' for step in sorted_steps]
    idx_contents = _read_index_files(
        fs, idx_paths, date_str, first_boundary_idx
    )

    steps_by_day: dict[int, list[int]] = {}
    for step in sorted_steps:
        lead_day = (step - 1) // _HOURS_PER_DAY + 1
        steps_by_day.setdefault(lead_day, []).append(step)

    lead_days = sorted(steps_by_day)
    boundary_steps = {d: max(steps_by_day[d]) for d in lead_days}
    grib_paths, starts, ends, order = _collect_grib2_ranges(
        prefix, sorted_steps, set(boundary_steps.values()), idx_contents
    )

    if hasattr(fs, 'cat_ranges'):
        raw_blobs = fs.cat_ranges(grib_paths, starts, ends)
    else:
        raw_blobs = []
        for g_p, s_off, e_off in zip(grib_paths, starts, ends, strict=True):
            with fs.open(g_p, 'rb') as handle:
                handle.seek(s_off)
                raw_blobs.append(handle.read(e_off - s_off))

    decoded: dict[tuple[int, str], np.ndarray] = {}
    for (step, param), blob in zip(order, raw_blobs, strict=True):
        arr = decode_grib2_message(
            blob,
            OPEN_DATA_GRID_SHAPE,
            param=param,
            context=f'{date_str} +{step}h',
        )[::-1, :]
        if lat_idx is not None and lon_idx is not None:
            arr = arr[lat_idx, :][:, lon_idx]
        decoded[(step, param)] = arr

    return _assemble_open_data_bands(
        decoded, steps_by_day, lead_days, boundary_steps, date_str
    )


def open_wb2_hres_dataset(zarr_url: str | xr.Dataset) -> xr.Dataset:
    """Open WeatherBench 2 HRES Zarr store, pruning unused 3D variables."""
    if isinstance(zarr_url, xr.Dataset):
        ds = zarr_url
    elif is_remote_target(zarr_url):
        fs = gcsfs.GCSFileSystem(token='anon')  # noqa: S106
        ds = xr.open_zarr(fs.get_mapper(zarr_url), decode_timedelta=False)
    else:
        ds = xr.open_zarr(zarr_url, decode_timedelta=False)

    target_surface_vars = [
        '2m_temperature',
        'surface_pressure',
        'total_precipitation_24hr',
        'total_precipitation',
        'total_precipitation_6hr',
    ]
    avail = [v for v in target_surface_vars if v in ds.data_vars]
    return ds[avail] if avail else ds


_TD_UNIT_SCALE: tuple[tuple[str, float], ...] = (
    ('nanosecond', 1.0 / 3.6e12),
    ('second', 1.0 / 3600.0),
    ('minute', 1.0 / 60.0),
    ('day', float(_HOURS_PER_DAY)),
    ('hour', 1.0),
)


def _wb2_lead_hours(ds: xr.Dataset) -> np.ndarray:
    """Resolve ``prediction_timedelta`` coordinate values into float hours."""
    td_coord = ds['prediction_timedelta']
    vals = td_coord.to_numpy()
    if np.issubdtype(vals.dtype, np.timedelta64):
        return (vals / np.timedelta64(1, 'h')).astype(np.float64)
    raw = np.asarray(vals, dtype=np.float64)
    units = str(td_coord.attrs.get('units', '')).lower()
    for token, factor in _TD_UNIT_SCALE:
        if token in units:
            return raw * factor
    if raw.size > 0 and float(np.nanmax(np.abs(raw))) > _NS_HEURISTIC_THRESHOLD:
        return raw / 3.6e12
    return raw


def _reduce_wb2_var_day(
    da: xr.DataArray,
    time_target: pd.Timestamp,
    matrix: ZonalWeightMatrix,
    *,
    scale: float = 1.0,
    offset: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Load, transpose, convert, and zonally reduce 1 WB2 init day."""
    with dask.config.set(scheduler='threads'):
        da_t = (
            da.sel(time=time_target)
            .transpose('prediction_timedelta', 'latitude', 'longitude')
            .compute()
        )
        arr = da_t.to_numpy() * scale + offset
    return matrix.reduce_3d_with_coverage(arr)


def _select_wb2_tp(
    tp_reduced: np.ndarray,
    tp_miss: np.ndarray,
    lead_hours: np.ndarray,
    tp_var: str,
    lt_day: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Compute daily precipitation and missing fraction for one WB2 lead day."""
    h_start = float((lt_day - 1) * _HOURS_PER_DAY)
    h_end = float(lt_day * _HOURS_PER_DAY)
    result: tuple[np.ndarray, np.ndarray] | None = None
    if tp_var == 'total_precipitation_6hr':
        step_idx = np.where((lead_hours > h_start) & (lead_hours <= h_end))[0]
        if step_idx.size > 0:
            result = (
                np.sum(tp_reduced[:, step_idx], axis=1),
                np.max(tp_miss[:, step_idx], axis=1),
            )
        return result

    end_matches = np.where(np.isclose(lead_hours, h_end, atol=1e-3))[0]
    if end_matches.size == 0:
        return None
    end_i = int(end_matches[0])
    if tp_var == 'total_precipitation_24hr' or lt_day == 1:
        return tp_reduced[:, end_i], tp_miss[:, end_i]

    start_matches = np.where(np.isclose(lead_hours, h_start, atol=1e-3))[0]
    if start_matches.size > 0:
        start_i = int(start_matches[0])
        result = (
            tp_reduced[:, end_i] - tp_reduced[:, start_i],
            np.maximum(tp_miss[:, end_i], tp_miss[:, start_i]),
        )
    return result


class HRESExtractor(BaseExtractor):
    """Extractor for ECMWF IFS High Resolution (HRES) 10-Day Forecasts."""

    def __init__(
        self,
        data_dir: str | xr.Dataset | None = None,
        source: str = 'auto',
        fs: fsspec.AbstractFileSystem | None = None,
    ):
        """Initialize the HRES extractor for open_data, wb2, or archive."""
        data_dir_str = (
            None
            if isinstance(data_dir, xr.Dataset)
            else (str(data_dir).strip() if data_dir is not None else None)
        )
        super().__init__(Product.HRES, data_dir_str)
        self._fs = fs
        self._wb2_dataset: xr.Dataset | None = (
            data_dir if isinstance(data_dir, xr.Dataset) else None
        )

        resolved = normalize_source_mode(
            Product.HRES, source, data_dir=data_dir_str
        )
        if resolved not in {'archive', 'wb2', 'open_data', 'public'}:
            raise ValueError(
                f'Unsupported HRES source {source!r}; expected one of '
                "'archive', 'open_data', 'wb2', 'public', or 'auto'."
            )

        if (
            resolved == 'public'
            and not data_dir_str
            and self._wb2_dataset is None
        ):
            self.source = 'public'
            self.data_dir = ECMWF_OPEN_DATA_BUCKET
        elif resolved == 'archive':
            self.source = 'archive'
            if not data_dir_str:
                raise ValueError(
                    "HRESExtractor with source='archive' requires an explicit "
                    'Zarr store URI or path via data_dir.'
                )
            self.data_dir = data_dir_str
        elif resolved == 'wb2' or (
            resolved == 'public' and self._wb2_dataset is not None
        ):
            self.source = 'wb2'
            self.data_dir = data_dir_str or WEATHERBENCH2_HRES_ZARR_URI
        else:
            self.source = 'open_data'
            self.data_dir = data_dir_str or ECMWF_OPEN_DATA_BUCKET

        if self.source in {'public', 'wb2', 'open_data'}:
            self.lats = np.linspace(-90.0, 90.0, 721, dtype=np.float64)
            self.lons = np.linspace(-180.0, 179.75, 1440, dtype=np.float64)
        else:
            inferred = self._try_infer_archive_coords()
            if inferred is not None:
                self.lats, self.lons = inferred
            else:
                self.lats = np.linspace(-90.0, 90.0, 1801, dtype=np.float64)
                self.lons = np.linspace(-180.0, 179.9, 3600, dtype=np.float64)

    def _try_infer_archive_coords(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Infer ``(lats, lons)`` from a locally accessible archive store."""
        if not self.data_dir or is_remote_target(self.data_dir):
            return None
        from openhydronet.multimet.timeseries_extractors import (  # noqa: PLC0415
            gridded_archive,
        )

        try:
            with gridded_archive.open_gridded_archive(self.data_dir) as ds:
                if 'latitude' not in ds.coords or 'longitude' not in ds.coords:
                    return None
                lats = np.asarray(ds['latitude'].values, dtype=np.float64)
                lons = np.asarray(ds['longitude'].values, dtype=np.float64)
        except (
            gridded_archive.GriddedArchiveError,
            OSError,
            KeyError,
            ValueError,
        ):
            return None
        if len(lats) == 0 or len(lons) == 0:
            return None
        if np.any(lons >= _HALF_CIRCLE_DEG):
            lons = np.sort(
                np.where(
                    lons >= _HALF_CIRCLE_DEG, lons - _FULL_CIRCLE_DEG, lons
                )
            )
        return lats, lons

    def _get_open_data_fs(self) -> fsspec.AbstractFileSystem:
        """Return the GCS filesystem client for ECMWF Open Data."""
        if self._fs is None:
            self._fs = gcsfs.GCSFileSystem(token='anon')  # noqa: S106
        return self._fs

    @staticmethod
    def _build_empty_hres_dataset(
        basin_ids: list[str],
        date_idx: pd.DatetimeIndex,
    ) -> xr.Dataset:
        """Build an all-NaN HRES dataset with ``hres_missing_fraction=1.0``."""
        lead_steps = FORECAST_LEAD_DAYS[Product.HRES]
        lead_time_idx = pd.to_timedelta(range(1, lead_steps + 1), unit='D')
        expected_bands = PRODUCT_BANDS[Product.HRES]
        shape = (len(basin_ids), len(date_idx), len(lead_time_idx))
        data_vars: dict[str, Any] = {
            band: (
                ['basin', 'date', 'lead_time'],
                np.full(shape, np.nan, dtype=np.float32),
            )
            for band in expected_bands
        }
        data_vars['hres_missing_fraction'] = (
            ['basin', 'date', 'lead_time'],
            np.ones(shape, dtype=np.float32),
        )
        return xr.Dataset(
            data_vars=data_vars,
            coords={
                'basin': basin_ids,
                'date': date_idx.to_numpy(),
                'lead_time': lead_time_idx.to_numpy(),
            },
            attrs=dict(PRODUCT_METADATA_ATTRS.get(Product.HRES, {})),
        )

    def _extract_public_split(  # noqa: PLR0913 - explicit split options
        self,
        basins_gdf: gpd.GeoDataFrame,
        start_dt: pd.Timestamp,
        end_dt: pd.Timestamp,
        *,
        weights_matrix: ZonalWeightMatrix | None,
        use_bounding_box: bool,
        spinup_only_before: str | pd.Timestamp | None,
    ) -> xr.Dataset:
        """Split ``source='public'`` across WB2, coverage gap, and Open Data."""
        segments: list[xr.Dataset] = []
        if start_dt <= WB2_HRES_END_DATE:
            wb2_end = min(end_dt, WB2_HRES_END_DATE)
            segments.append(
                self.extract_for_basins_wb2(
                    basins_gdf,
                    start_date=start_dt,
                    end_date=wb2_end,
                    weights_matrix=weights_matrix,
                    use_bounding_box=use_bounding_box,
                )
            )

        gap_start = max(start_dt, WB2_HRES_END_DATE + pd.Timedelta(days=1))
        gap_end = min(end_dt, OPEN_DATA_START_DATE - pd.Timedelta(days=1))
        if gap_start <= gap_end:
            logger.warning(
                'Public HRES coverage gap for [%s, %s]: WeatherBench 2 ends '
                'on %s and ECMWF Open Data 0.25-deg begins on %s; populating '
                'gap dates as NaN without probing GCS.',
                gap_start.strftime('%Y-%m-%d'),
                gap_end.strftime('%Y-%m-%d'),
                WB2_HRES_END_DATE.strftime('%Y-%m-%d'),
                OPEN_DATA_START_DATE.strftime('%Y-%m-%d'),
            )
            basin_ids = [str(b) for b in basins_gdf.index]
            gap_idx = pd.date_range(gap_start, gap_end, freq='D')
            segments.append(self._build_empty_hres_dataset(basin_ids, gap_idx))

        if end_dt >= OPEN_DATA_START_DATE:
            od_start = max(start_dt, OPEN_DATA_START_DATE)
            segments.append(
                self.extract_for_basins_open_data(
                    basins_gdf,
                    start_date=od_start,
                    end_date=end_dt,
                    weights_matrix=weights_matrix,
                    use_bounding_box=use_bounding_box,
                    spinup_only_before=spinup_only_before,
                )
            )

        if len(segments) == 1:
            return segments[0]
        combined = xr.concat(segments, dim='date', combine_attrs='override')
        if end_dt >= OPEN_DATA_RADIATION_START_DATE:
            for band in _RADIATION_BANDS:
                if band in combined.data_vars:
                    combined[band].attrs.pop('status', None)
                    combined[band].attrs.pop('comment', None)
        combined.attrs.update(PRODUCT_METADATA_ATTRS.get(Product.HRES, {}))
        return combined

    def extract_day(
        self,
        dt: str | pd.Timestamp,
        basins_gdf: gpd.GeoDataFrame,
        matrix: ZonalWeightMatrix | None = None,
        lead_steps: Sequence[int] = OPEN_DATA_LEAD_STEPS,
    ) -> dict[str, np.ndarray]:
        """Extract 1 forecast initialization date across 10 lead days."""
        dt_ts = normalize_utc_date(dt)
        spinup_cutoff = (
            dt_ts + pd.Timedelta(days=1)
            if tuple(lead_steps) == (_HOURS_PER_DAY,)
            else None
        )
        ds_day = self.extract_for_basins(
            basins_gdf,
            start_date=dt_ts,
            end_date=dt_ts,
            weights_matrix=matrix,
            use_bounding_box=True,
            spinup_only_before=spinup_cutoff,
        )
        return {
            var: ds_day[var].to_numpy()[:, 0, :].astype(np.float32)
            for var in ds_day.data_vars
        }

    def extract_for_basins(
        self,
        basins_gdf: gpd.GeoDataFrame,
        start_date: str | pd.Timestamp | None = None,
        end_date: str | pd.Timestamp | None = None,
        weights_matrix: ZonalWeightMatrix | None = None,
        use_bounding_box: bool = True,  # noqa: FBT001, FBT002
        **kwargs: Any,  # noqa: ANN401
    ) -> xr.Dataset:
        """Extract HRES forecast dataset for given basin geometries."""
        if start_date is None or end_date is None:
            raise ValueError(
                'HRESExtractor.extract_for_basins requires both start_date and '
                'end_date to be explicitly provided.'
            )
        start_dt = normalize_utc_date(start_date)
        end_dt = normalize_utc_date(end_date)
        if end_dt < start_dt:
            raise ValueError(
                f'end_date ({end_dt}) must be >= start_date ({start_dt}).'
            )
        if self.source == 'public':
            return self._extract_public_split(
                basins_gdf,
                start_dt,
                end_dt,
                weights_matrix=weights_matrix,
                use_bounding_box=use_bounding_box,
                spinup_only_before=kwargs.get('spinup_only_before'),
            )
        if self.source == 'open_data':
            return self.extract_for_basins_open_data(
                basins_gdf,
                start_date=start_dt,
                end_date=end_dt,
                weights_matrix=weights_matrix,
                use_bounding_box=use_bounding_box,
                spinup_only_before=kwargs.get('spinup_only_before'),
            )
        if self.source == 'archive':
            from openhydronet.multimet.timeseries_extractors import (  # noqa: PLC0415
                gridded_archive,
            )

            return gridded_archive.extract_forecast_from_archive(
                Product.HRES,
                self.data_dir,
                basins_gdf,
                start_date=start_dt,
                end_date=end_dt,
                weights_matrix=weights_matrix,
                use_bounding_box=use_bounding_box,
            )
        return self.extract_for_basins_wb2(
            basins_gdf,
            start_date=start_dt,
            end_date=end_dt,
            weights_matrix=weights_matrix,
            use_bounding_box=use_bounding_box,
        )

    @staticmethod
    def _reduce_open_data_day(  # noqa: PLR0913, PLR0917
        d_pos: int,
        dt: pd.Timestamp,
        fs: fsspec.AbstractFileSystem,
        bucket: str,
        matrix: ZonalWeightMatrix,
        expected_bands: tuple[str, ...],
        spinup_cutoff: pd.Timestamp | None,
        lat_idx: np.ndarray | None,
        lon_idx: np.ndarray | None,
    ) -> tuple[
        int,
        pd.Timestamp,
        int,
        dict[str, np.ndarray] | None,
        np.ndarray | None,
    ]:
        """Fetch and zonally reduce a single Open Data initialization day."""
        day_leads: Sequence[int] = (
            (_HOURS_PER_DAY,)
            if spinup_cutoff is not None and dt < spinup_cutoff
            else OPEN_DATA_LEAD_STEPS
        )
        day_grids = _fetch_open_data_day_grids(
            fs,
            bucket,
            dt,
            lead_steps=day_leads,
            lat_idx=lat_idx,
            lon_idx=lon_idx,
        )
        if day_grids is None:
            return (d_pos, dt, len(day_leads), None, None)

        reduced: dict[str, np.ndarray] = {}
        day_miss: np.ndarray | None = None
        for band in expected_bands:
            if band not in day_grids:
                continue
            vals, miss = matrix.reduce_3d_with_coverage(day_grids[band])
            reduced[band] = vals
            day_miss = miss if day_miss is None else np.maximum(day_miss, miss)
        return (d_pos, dt, len(day_leads), reduced, day_miss)

    @staticmethod
    def _record_open_data_day(  # noqa: PLR0913, PLR0917
        data_dict: dict[str, np.ndarray],
        missing_fraction: np.ndarray,
        d_pos: int,
        dt: pd.Timestamp,
        n_leads: int,
        reduced: dict[str, np.ndarray] | None,
        day_miss: np.ndarray | None,
    ) -> None:
        """Write one reduced Open Data day into output arrays."""
        if reduced is None:
            logger.warning(
                'ECMWF Open Data HRES not published for %s; '
                'leaving slice as NaN.',
                dt.strftime('%Y-%m-%d'),
            )
            return
        for band, vals in reduced.items():
            data_dict[band][:, d_pos, :n_leads] = vals
        if day_miss is not None:
            missing_fraction[:, d_pos, :n_leads] = day_miss

    def _run_open_data_days(  # noqa: PLR0913, PLR0917
        self,
        date_idx: pd.DatetimeIndex,
        data_dict: dict[str, np.ndarray],
        missing_fraction: np.ndarray,
        matrix: ZonalWeightMatrix,
        expected_bands: tuple[str, ...],
        fs: fsspec.AbstractFileSystem,
        bucket: str,
        spinup_cutoff: pd.Timestamp | None,
        lat_idx: np.ndarray | None,
        lon_idx: np.ndarray | None,
        max_workers: int,
    ) -> None:
        """Fetch, reduce, and record all Open Data days via thread pool."""
        n_workers = max(1, min(int(max_workers), len(date_idx)))
        desc = (
            f'HRES OpenData [{date_idx[0].strftime("%Y-%m-%d")} to '
            f'{date_idx[-1].strftime("%Y-%m-%d")}]'
        )
        with tqdm.tqdm(
            total=len(date_idx), desc=desc, unit='init_date', leave=True
        ) as pbar:
            if n_workers == 1:
                for d_pos, dt in enumerate(date_idx):
                    res = self._reduce_open_data_day(
                        d_pos,
                        dt,
                        fs,
                        bucket,
                        matrix,
                        expected_bands,
                        spinup_cutoff,
                        lat_idx,
                        lon_idx,
                    )
                    self._record_open_data_day(
                        data_dict, missing_fraction, *res
                    )
                    pbar.update(1)
                return
            pool = concurrent.futures.ThreadPoolExecutor(max_workers=n_workers)
            try:
                futures = [
                    pool.submit(
                        self._reduce_open_data_day,
                        d_pos,
                        dt,
                        fs,
                        bucket,
                        matrix,
                        expected_bands,
                        spinup_cutoff,
                        lat_idx,
                        lon_idx,
                    )
                    for d_pos, dt in enumerate(date_idx)
                ]
                for fut in concurrent.futures.as_completed(futures):
                    self._record_open_data_day(
                        data_dict, missing_fraction, *fut.result()
                    )
                    pbar.update(1)
            except BaseException:
                pool.shutdown(wait=False, cancel_futures=True)
                raise
            else:
                pool.shutdown(wait=True)

    def extract_for_basins_open_data(  # noqa: PLR0913, PLR0917
        self,
        basins_gdf: gpd.GeoDataFrame,
        start_date: str | pd.Timestamp | None = None,
        end_date: str | pd.Timestamp | None = None,
        weights_matrix: ZonalWeightMatrix | None = None,
        use_bounding_box: bool = True,  # noqa: FBT001, FBT002
        spinup_only_before: str | pd.Timestamp | None = None,
        max_workers: int = 16,
    ) -> xr.Dataset:
        """Extract HRES forecasts from ECMWF Open Data on GCS."""
        if start_date is None or end_date is None:
            raise ValueError(
                'HRESExtractor.extract_for_basins_open_data requires both '
                'start_date and end_date to be explicitly provided.'
            )
        start_dt = normalize_utc_date(start_date)
        end_dt = normalize_utc_date(end_date)
        if end_dt < start_dt:
            raise ValueError(
                f'end_date ({end_dt}) must be >= start_date ({start_dt}).'
            )

        spinup_cutoff = (
            normalize_utc_date(spinup_only_before)
            if spinup_only_before is not None
            else None
        )
        basin_ids = [str(b) for b in basins_gdf.index]
        date_idx = pd.date_range(start_dt, end_dt, freq='D')
        lead_steps_total = FORECAST_LEAD_DAYS[Product.HRES]
        lead_time_idx = pd.to_timedelta(
            range(1, lead_steps_total + 1), unit='D'
        )
        expected_bands = PRODUCT_BANDS[Product.HRES]

        lat_idx: np.ndarray | None = None
        lon_idx: np.ndarray | None = None
        if use_bounding_box:
            sub_lats, sub_lons, lat_idx, lon_idx = slice_coordinates_by_bounds(
                self.lats, self.lons, bounds=basins_gdf, buffer_degrees=0.5
            )
        else:
            sub_lats, sub_lons = self.lats, self.lons

        if weights_matrix is not None:
            sub_lats, sub_lons, lat_idx, lon_idx = _narrow_coords_to_weights(
                sub_lats, sub_lons, lat_idx, lon_idx, weights_matrix
            )

        matrix = align_or_build_weights(
            basins_gdf,
            sub_lats,
            sub_lons,
            weights_matrix=weights_matrix,
            strict_weights=weights_matrix is not None,
            default_res=0.25,
        )

        shape = (len(basin_ids), len(date_idx), len(lead_time_idx))
        data_dict = {
            band: np.full(shape, np.nan, dtype=np.float32)
            for band in expected_bands
        }
        missing_fraction = np.ones(shape, dtype=np.float32)
        bucket = (
            ECMWF_OPEN_DATA_BUCKET
            if self.source == 'public'
            else (self.data_dir or ECMWF_OPEN_DATA_BUCKET)
        )
        self._run_open_data_days(
            date_idx,
            data_dict,
            missing_fraction,
            matrix,
            expected_bands,
            self._get_open_data_fs(),
            bucket,
            spinup_cutoff,
            lat_idx,
            lon_idx,
            max_workers,
        )

        data_vars = {
            band: (['basin', 'date', 'lead_time'], data_dict[band])
            for band in expected_bands
        }
        data_vars['hres_missing_fraction'] = (
            ['basin', 'date', 'lead_time'],
            missing_fraction,
        )
        attrs = dict(PRODUCT_METADATA_ATTRS.get(Product.HRES, {}))
        attrs['upstream_source'] = (
            f'gs://{bucket.removeprefix("gs://").strip("/")}'
        )
        return xr.Dataset(
            data_vars=data_vars,
            coords={
                'basin': basin_ids,
                'date': date_idx.to_numpy(),
                'lead_time': lead_time_idx.to_numpy(),
            },
            attrs=attrs,
        )

    @staticmethod
    def _populate_wb2_day(  # noqa: PLR0913, PLR0917
        sub: xr.Dataset,
        time_target: pd.Timestamp,
        d_pos: int,
        matrix: ZonalWeightMatrix,
        lead_hours: np.ndarray,
        tp_var: str,
        lead_steps: int,
        data_dict: dict[str, np.ndarray],
        missing_fraction: np.ndarray,
    ) -> None:
        """Reduce and populate one WeatherBench 2 initialization date."""
        t2m_red, t2m_miss = _reduce_wb2_var_day(
            sub['2m_temperature'], time_target, matrix, offset=-_KELVIN_OFFSET
        )
        sp_red, sp_miss = _reduce_wb2_var_day(
            sub['surface_pressure'], time_target, matrix, scale=1e-3
        )
        tp_red, tp_miss = _reduce_wb2_var_day(
            sub[tp_var], time_target, matrix, scale=1000.0
        )

        for lt_day in range(1, lead_steps + 1):
            h_start = float((lt_day - 1) * _HOURS_PER_DAY)
            h_end = float(lt_day * _HOURS_PER_DAY)
            inst_idx = np.where((lead_hours > h_start) & (lead_hours <= h_end))[
                0
            ]
            if inst_idx.size == 0:
                continue
            tp_res = _select_wb2_tp(tp_red, tp_miss, lead_hours, tp_var, lt_day)
            if tp_res is None:
                continue
            p_tp, tp_miss_step = tp_res
            lt_pos = lt_day - 1
            data_dict['hres_temperature_2m'][:, d_pos, lt_pos] = np.mean(
                t2m_red[:, inst_idx], axis=1
            )
            data_dict['hres_surface_pressure'][:, d_pos, lt_pos] = np.mean(
                sp_red[:, inst_idx], axis=1
            )
            data_dict['hres_total_precipitation'][:, d_pos, lt_pos] = (
                np.maximum(0.0, p_tp)
            )
            missing_fraction[:, d_pos, lt_pos] = np.maximum(
                np.maximum(
                    np.max(t2m_miss[:, inst_idx], axis=1),
                    np.max(sp_miss[:, inst_idx], axis=1),
                ),
                tp_miss_step,
            )

        del t2m_red, sp_red, tp_red

    @staticmethod
    def _warn_wb2_missing_times(
        wb2_source: str | xr.Dataset,
        requested_times: list[pd.Timestamp],
        valid_times: list[pd.Timestamp],
    ) -> None:
        """Log a warning when WB2 is missing requested initialization dates."""
        if len(valid_times) >= len(requested_times):
            return
        valid_set = set(valid_times)
        missing_times = [t for t in requested_times if t not in valid_set]
        logger.warning(
            'WeatherBench 2 HRES store at %r is missing %d of %d requested '
            'date(s) (first=%s, last=%s; WB2 coverage ends %s); leaving '
            'uncovered dates as NaN.',
            wb2_source,
            len(missing_times),
            len(requested_times),
            missing_times[0].strftime('%Y-%m-%d'),
            missing_times[-1].strftime('%Y-%m-%d'),
            WB2_HRES_END_DATE.strftime('%Y-%m-%d'),
        )

    def extract_for_basins_wb2(
        self,
        basins_gdf: gpd.GeoDataFrame,
        start_date: str | pd.Timestamp | None = None,
        end_date: str | pd.Timestamp | None = None,
        weights_matrix: ZonalWeightMatrix | None = None,
        use_bounding_box: bool = True,  # noqa: FBT001, FBT002
    ) -> xr.Dataset:
        """Extract 10-day HRES forecasts from WeatherBench 2 Zarr."""
        if start_date is None or end_date is None:
            raise ValueError(
                'HRESExtractor.extract_for_basins_wb2 requires both start_date '
                'and end_date to be explicitly provided.'
            )
        start_dt = normalize_utc_date(start_date)
        end_dt = normalize_utc_date(end_date)
        if end_dt < start_dt:
            raise ValueError(
                f'end_date ({end_dt}) must be >= start_date ({start_dt}).'
            )

        basin_ids = [str(b) for b in basins_gdf.index]
        date_idx = pd.date_range(start_dt, end_dt, freq='D')
        lead_steps = FORECAST_LEAD_DAYS[Product.HRES]
        lead_time_idx = pd.to_timedelta(range(1, lead_steps + 1), unit='D')
        expected_bands = PRODUCT_BANDS[Product.HRES]

        shape = (len(basin_ids), len(date_idx), len(lead_time_idx))
        data_dict = {
            band: np.full(shape, np.nan, dtype=np.float32)
            for band in expected_bands
        }
        missing_fraction = np.ones(shape, dtype=np.float32)

        wb2_source: str | xr.Dataset = (
            self._wb2_dataset
            if self._wb2_dataset is not None
            else (
                WEATHERBENCH2_HRES_ZARR_URI
                if self.source == 'public'
                else (self.data_dir or WEATHERBENCH2_HRES_ZARR_URI)
            )
        )
        owns_ds = not isinstance(wb2_source, xr.Dataset)
        ds_raw = open_wb2_hres_dataset(wb2_source)
        try:
            logger.warning(
                'WeatherBench 2 HRES does not provide %s; leaving as NaN.',
                sorted(_RADIATION_BANDS),
            )
            requested_times = [
                pd.Timestamp(f'{dt.strftime("%Y-%m-%d")}T00:00:00')
                for dt in date_idx
            ]
            ds_raw_times = pd.to_datetime(ds_raw.time.to_numpy())
            valid_times = [t for t in requested_times if t in ds_raw_times]
            if not valid_times:
                min_avail = (
                    ds_raw_times.min().strftime('%Y-%m-%d')
                    if len(ds_raw_times) > 0
                    else 'empty'
                )
                max_avail = (
                    ds_raw_times.max().strftime('%Y-%m-%d')
                    if len(ds_raw_times) > 0
                    else 'empty'
                )
                raise ValueError(
                    f'Requested date range [{start_dt.strftime("%Y-%m-%d")}, '
                    f'{end_dt.strftime("%Y-%m-%d")}] has no overlap with HRES '
                    f'store at {wb2_source!r} '
                    f'(available range: [{min_avail}, {max_avail}]).'
                )

            self._warn_wb2_missing_times(
                wb2_source, requested_times, valid_times
            )

            bounds = (
                basins_gdf
                if use_bounding_box
                else (-_HALF_CIRCLE_DEG, -90.0, _HALF_CIRCLE_DEG, 90.0)
            )
            sub = _narrow_dataset_to_weights(
                slice_dataset_by_bounds(
                    ds_raw.sel(time=valid_times),
                    bounds,
                    buffer_degrees=0.5 if use_bounding_box else 0.0,
                    target_lon_range='minus180_180',
                ),
                weights_matrix,
            )
            matrix = align_or_build_weights(
                basins_gdf,
                sub.latitude.to_numpy(),
                sub.longitude.to_numpy(),
                weights_matrix=weights_matrix,
                strict_weights=weights_matrix is not None,
                default_res=0.25,
            )
            lead_hours = _wb2_lead_hours(sub)
            tp_var = next(
                (
                    v
                    for v in (
                        'total_precipitation_24hr',
                        'total_precipitation',
                        'total_precipitation_6hr',
                    )
                    if v in sub.data_vars
                ),
                None,
            )
            if tp_var is None:
                raise KeyError(
                    'No precipitation variable found in WeatherBench 2 HRES '
                    f'dataset; available: {list(sub.data_vars)}.'
                )

            valid_time_set = set(valid_times)
            desc = (
                f'HRES WB2 [{start_dt.strftime("%Y-%m-%d")} to '
                f'{end_dt.strftime("%Y-%m-%d")}]'
            )
            for d_pos, dt in enumerate(
                tqdm.tqdm(date_idx, desc=desc, unit='init_date', leave=True)
            ):
                time_target = pd.Timestamp(
                    f'{dt.strftime("%Y-%m-%d")}T00:00:00'
                )
                if time_target not in valid_time_set:
                    continue
                self._populate_wb2_day(
                    sub,
                    time_target,
                    d_pos,
                    matrix,
                    lead_hours,
                    tp_var,
                    lead_steps,
                    data_dict,
                    missing_fraction,
                )
        finally:
            if owns_ds:
                ds_raw.close()

        data_vars: dict[str, Any] = {}
        for band in expected_bands:
            var_attrs = (
                {
                    'status': 'unavailable',
                    'comment': (
                        'Surface radiation flux variables are unavailable in '
                        'WeatherBench 2 HRES archive.'
                    ),
                }
                if band in _RADIATION_BANDS
                else {}
            )
            data_vars[band] = (
                ['basin', 'date', 'lead_time'],
                data_dict[band],
                var_attrs,
            )
        data_vars['hres_missing_fraction'] = (
            ['basin', 'date', 'lead_time'],
            missing_fraction,
        )

        return xr.Dataset(
            data_vars=data_vars,
            coords={
                'basin': basin_ids,
                'date': date_idx.to_numpy(),
                'lead_time': lead_time_idx.to_numpy(),
            },
            attrs=dict(PRODUCT_METADATA_ATTRS.get(Product.HRES, {})),
        )
