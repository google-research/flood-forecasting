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

"""ECMWF Open Data GRIB2 index parsing and message decoding helpers."""

from __future__ import annotations

import importlib.util
import json
import logging
import struct
import sys
import threading
from typing import Any

import numpy as np

_DECODE_LOCK = threading.Lock()
_GRIB2_MIN_BYTES = 20
_GRIB2_HEADER_BYTES = 16
_GRIB2_TRAILER_BYTES = 4
_GRIB2_SEC_HEADER_BYTES = 5
_GRIB2_SEC_GRID = 3
_GRIB2_SEC_PRODUCT = 4
_GRIB2_SEC_DATA_REP = 5
_GRIB2_SEC_BITMAP = 6
_GRIB2_SEC_DATA = 7
_GRIB2_SEC5_MIN_LEN = 11
_GRIB2_SEC5_IEEE_TEMPLATE = 4
_GRIB2_SEC6_MIN_LEN = 6
_GRIB2_SEC6_NO_BITMAP = 255
_GRIB2_SURFACE_MEAN_SEA_LEVEL = 101
_PDS_MIN_CATEGORY_NUMBERS = 2
_PDS_FIRST_SURFACE_TYPE_INDEX = 13
_SECTION4_MIN_LEN_CATEGORY = 11
_SECTION4_MIN_LEN_SURFACE_TYPE = 23
_KELVIN_OFFSET_C = np.float32(273.15)


def _has_module(name: str) -> bool:
    """Return True when ``name`` is an importable module with a valid spec."""
    mod = sys.modules.get(name)
    if mod is not None:
        return getattr(mod, '__spec__', None) is not None
    return importlib.util.find_spec(name) is not None


def _has_grib2_grid_section(raw_bytes: bytes) -> bool:
    """Return True when a GRIB2 message includes Section 3 (Grid Definition)."""
    if (
        len(raw_bytes) < _GRIB2_MIN_BYTES
        or raw_bytes[:4] != b'GRIB'
        or raw_bytes[-4:] != b'7777'
    ):
        return False
    pos = _GRIB2_HEADER_BYTES
    end = len(raw_bytes) - _GRIB2_TRAILER_BYTES
    while pos + _GRIB2_SEC_HEADER_BYTES <= end:
        sec_len, sec_num = struct.unpack(
            '>IB', raw_bytes[pos : pos + _GRIB2_SEC_HEADER_BYTES]
        )
        if sec_len < _GRIB2_SEC_HEADER_BYTES or pos + sec_len > end:
            return False
        if sec_num == _GRIB2_SEC_GRID:
            return True
        pos += sec_len
    return False


def parse_ecmwf_index(
    idx_text: str, wanted_params: set[str]
) -> dict[str, tuple[int, int]]:
    """Parse byte ranges from an ECMWF Open Data ``.index`` file text."""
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
            byte_ranges[param] = (offset, offset + length)
    return byte_ranges


def fetch_byte_range(
    gcs: Any,  # noqa: ANN401
    path: str,
    start_b: int,
    end_b: int,
) -> bytes:
    """Fetch a byte range from a GCS object."""
    return bytes(gcs.cat_file(path, start=start_b, end=end_b))


def _pds_to_param(
    cat_num: tuple[int, int], surface_type: int | None = None
) -> str | None:
    """Map WMO GRIB2 (category, number) and fixed surface type to shortName."""
    if cat_num == (3, 0):
        return (
            'msl' if surface_type == _GRIB2_SURFACE_MEAN_SEA_LEVEL else 'sp'
        )
    return {
        (0, 0): '2t',
        (1, 193): 'tp',
        (1, 52): 'tp',
        (1, 8): 'tp',
        (2, 2): '10u',
        (2, 3): '10v',
        (4, 9): 'ssr',
        (180, 176): 'ssr',
        (5, 5): 'str',
        (180, 177): 'str',
    }.get(cat_num)


def _check_param_and_size(
    arr: np.ndarray,
    expected_shape: tuple[int, int],
    *,
    param: str,
    detected_param: str | None,
    context: str,
) -> np.ndarray:
    """Validate decoded GRIB2 parameter identity and grid element count."""
    if param and detected_param is not None and detected_param != param:
        label = f' at {context}' if context else ''
        raise ValueError(
            f'GRIB2 parameter mismatch{label}: expected {param!r}, got'
            f' {detected_param!r}'
        )
    if arr.size != expected_shape[0] * expected_shape[1]:
        label = f' for {param} at {context}' if (param or context) else ''
        raise ValueError(
            f'Grid size mismatch{label}: got {arr.size} values, expected'
            f' {expected_shape}'
        )
    return arr.reshape(expected_shape)


def _decode_with_eccodes(
    raw_bytes: bytes,
    expected_shape: tuple[int, int],
    *,
    param: str,
    context: str,
) -> np.ndarray:
    """Decode a GRIB2 message via ecCodes."""
    import eccodes  # type: ignore[import-untyped]  # noqa: PLC0415

    with _DECODE_LOCK:
        gid = eccodes.codes_new_from_message(raw_bytes)
        try:
            short_name = str(eccodes.codes_get(gid, 'shortName'))
            bitmap_present = int(eccodes.codes_get(gid, 'bitmapPresent'))
            missing_val = float(eccodes.codes_get(gid, 'missingValue'))
            vals = eccodes.codes_get_values(gid)
        finally:
            eccodes.codes_release(gid)

    arr = _check_param_and_size(
        np.asarray(vals, dtype=np.float32),
        expected_shape,
        param=param,
        detected_param=short_name,
        context=context,
    )
    if bitmap_present:
        arr = np.where(np.isclose(arr, np.float32(missing_val)), np.nan, arr)
    return arr


def _decode_with_rasterio(
    raw_bytes: bytes,
    expected_shape: tuple[int, int],
    *,
    param: str,
    context: str,
) -> np.ndarray:
    """Decode a GRIB2 message containing Section 3 via rasterio/GDAL."""
    from rasterio.io import (  # type: ignore[import-untyped]  # noqa: PLC0415
        MemoryFile,
    )

    logging.getLogger('rasterio').setLevel(logging.CRITICAL)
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
    if param and len(pds_nums) >= _PDS_MIN_CATEGORY_NUMBERS:
        cat_num = (int(pds_nums[0]), int(pds_nums[1]))
        surface_type = (
            int(pds_nums[_PDS_FIRST_SURFACE_TYPE_INDEX])
            if len(pds_nums) > _PDS_FIRST_SURFACE_TYPE_INDEX
            else None
        )
        detected_param = _pds_to_param(cat_num, surface_type)

    if nodata is not None:
        arr = np.where(np.isclose(arr, np.float32(nodata)), np.nan, arr)
    if grib_unit == '[C]':
        arr = arr + _KELVIN_OFFSET_C
    return _check_param_and_size(
        arr,
        expected_shape,
        param=param,
        detected_param=detected_param,
        context=context,
    )


def _validate_raw_ieee_section(sec_num: int, sec_len: int, sec: bytes) -> None:
    """Validate unsupported Section 5/6 templates in raw IEEE GRIB2 messages."""
    if sec_num == _GRIB2_SEC_DATA_REP and sec_len >= _GRIB2_SEC5_MIN_LEN:
        template_num = struct.unpack('>H', sec[9:11])[0]
        if template_num != _GRIB2_SEC5_IEEE_TEMPLATE:
            raise ValueError(
                f'Unsupported GRIB2 Section 5 template: {template_num}'
                ' (expected 4 for IEEE float)'
            )
    elif sec_num == _GRIB2_SEC_BITMAP and sec_len >= _GRIB2_SEC6_MIN_LEN:
        bitmap_indicator = sec[5]
        if bitmap_indicator != _GRIB2_SEC6_NO_BITMAP:
            raise ValueError(
                'Unsupported GRIB2 Section 6 bitmap indicator:'
                f' {bitmap_indicator} (expected 255)'
            )


def _decode_raw_ieee(
    raw_bytes: bytes,
    expected_shape: tuple[int, int],
    *,
    param: str,
    context: str,
) -> np.ndarray | None:
    """Decode a minimal uncompressed IEEE float32 GRIB2 message."""
    pos = _GRIB2_HEADER_BYTES
    end = len(raw_bytes) - _GRIB2_TRAILER_BYTES
    cat_num_hdr: tuple[int, int] | None = None
    surface_type_hdr: int | None = None
    data_bytes: bytes | None = None

    while pos + _GRIB2_SEC_HEADER_BYTES <= end:
        sec_len, sec_num = struct.unpack(
            '>IB', raw_bytes[pos : pos + _GRIB2_SEC_HEADER_BYTES]
        )
        if sec_len < _GRIB2_SEC_HEADER_BYTES or pos + sec_len > end:
            break
        sec = raw_bytes[pos : pos + sec_len]
        if (
            sec_num == _GRIB2_SEC_PRODUCT
            and sec_len >= _SECTION4_MIN_LEN_CATEGORY
        ):
            cat_num_hdr = (sec[9], sec[10])
            if sec_len >= _SECTION4_MIN_LEN_SURFACE_TYPE:
                surface_type_hdr = sec[22]
        elif sec_num == _GRIB2_SEC_DATA:
            data_bytes = sec[5:]
        else:
            _validate_raw_ieee_section(sec_num, sec_len, sec)
        pos += sec_len

    detected_param = (
        _pds_to_param(cat_num_hdr, surface_type_hdr)
        if cat_num_hdr is not None
        else None
    )
    if data_bytes is None:
        return None
    arr = np.frombuffer(data_bytes, dtype='>f4').astype(np.float32, copy=True)
    return _check_param_and_size(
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
    """Decode a single GRIB2 message into a 2D float32 array in raw units."""
    if _has_module('eccodes'):
        return _decode_with_eccodes(
            raw_bytes, expected_shape, param=param, context=context
        )
    if _has_module('rasterio') and _has_grib2_grid_section(raw_bytes):
        return _decode_with_rasterio(
            raw_bytes, expected_shape, param=param, context=context
        )
    if (
        len(raw_bytes) >= _GRIB2_MIN_BYTES
        and raw_bytes[:4] == b'GRIB'
        and raw_bytes[-4:] == b'7777'
    ):
        decoded = _decode_raw_ieee(
            raw_bytes, expected_shape, param=param, context=context
        )
        if decoded is not None:
            return decoded

    raise ImportError(
        'eccodes or rasterio is required to decode ECMWF Open Data GRIB2'
        ' files. Install python-eccodes or rasterio.'
    )
