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
"""Shared NASA Earthdata IMERG download and NetCDF parsing helpers."""

from __future__ import annotations

import concurrent.futures
import contextlib
import io
import logging
import re
import threading
from pathlib import Path
from typing import TYPE_CHECKING

import h5py  # type: ignore[import-untyped]
import numpy as np
import pandas as pd
import xarray as xr

from openhydronet.multimet.utils.http import (
    DEFAULT_MAX_DOWNLOAD_BYTES,
    EarthdataSession,
    download_http_file,
)

if TYPE_CHECKING:
    import datetime
    from collections.abc import Sequence

    import requests

logger = logging.getLogger(__name__)

DEFAULT_GESDISC_URL = (
    'https://gpm1.gesdisc.eosdis.nasa.gov/data/GPM_L3/GPM_3IMERGDE.07'
)
IMERG_HHR_SHORT_NAME = 'GPM_3IMERGHHE'
IMERG_DAILY_SHORT_NAME = 'GPM_3IMERGDE'

LAT_COUNT = 1800
LON_COUNT = 3600
IMERG_LATS = np.linspace(-89.95, 89.95, LAT_COUNT, dtype=np.float32)
IMERG_LATS.setflags(write=False)
IMERG_LONS = np.linspace(-179.95, 179.95, LON_COUNT, dtype=np.float32)
IMERG_LONS.setflags(write=False)
IMERG_VARIABLE = 'imerg_precipitation'

MIN_IMERG_BYTES = 1025
_IMERG_MAGIC_HEADERS = (b'\x89HDF', b'CDF')

# All 48 half-hour start tokens (HHMMSS) in a complete UTC day.
EXPECTED_HHR_START_TOKENS: frozenset[str] = frozenset(
    f'{hour:02d}{minute:02d}00' for hour in range(24) for minute in (0, 30)
)
_HHR_START_TOKEN_RE = re.compile(r'-S(?P<token>\d{6})')
_H5_EXPECTED_3D_NDIM = 3

NETCDF_LOCK = threading.Lock()


def has_valid_imerg_header(path: Path) -> bool:
    """Return True if ``path`` starts with an HDF5 or NetCDF magic header."""
    try:
        with path.open('rb') as handle:
            header = handle.read(4)
    except OSError:
        return False
    return header.startswith(_IMERG_MAGIC_HEADERS)


def download_daily_imerg(  # noqa: PLR0913 - flat explicit download kwargs
    url: str,
    dest_path: str | Path,
    session: requests.Session | None = None,
    max_retries: int = 3,
    *,
    force_download: bool = False,
    max_bytes: int | None = DEFAULT_MAX_DOWNLOAD_BYTES,
    allow_http: bool = False,
) -> str:
    """Download a daily IMERG NetCDF-4 granule from NASA GES DISC.

    Args:
        url: Source HTTPS granule URL.
        dest_path: Destination local file path.
        session: Optional authenticated ``requests.Session``; when omitted, a
            scoped ``EarthdataSession`` is created and closed automatically.
        max_retries: Total download attempts (>= 1) on transient failures.
        force_download: If True, remove any existing cached file at
            ``dest_path`` and re-download from ``url``.
        max_bytes: Optional maximum file size cap in bytes.
        allow_http: If True, permit plain ``http://`` URLs.

    Returns:
        String path to the downloaded or cached local file.
    """
    if max_retries < 1:
        raise ValueError(f'max_retries must be >= 1, got {max_retries}.')
    dest = Path(dest_path)
    if force_download:
        dest.unlink(missing_ok=True)
    elif dest.exists() and dest.stat().st_size >= MIN_IMERG_BYTES:
        if has_valid_imerg_header(dest):
            return str(dest)
        logger.warning(
            'Cached IMERG file %s has invalid header; re-downloading.', dest
        )

    with contextlib.ExitStack() as stack:
        active_session = (
            session
            if session is not None
            else stack.enter_context(EarthdataSession())
        )
        return download_http_file(
            url,
            dest,
            session=active_session,
            timeout=120,
            min_bytes=MIN_IMERG_BYTES,
            max_bytes=max_bytes,
            max_retries=max_retries,
            reject_html=True,
            expected_magic=_IMERG_MAGIC_HEADERS,
            allow_http=allow_http,
            resource_label='NASA IMERG granule',
        )


def _validate_imerg_coords(ds: xr.Dataset, nc_path: str | Path) -> None:
    """Validate required IMERG V07 variables and latitude/longitude grids."""
    if 'precipitation' not in ds:
        raise KeyError(
            f"IMERG V07 variable 'precipitation' not found in {nc_path} "
            f'(found variables: {list(ds.data_vars)}). Legacy V06 '
            "'precipitationCal' files are not supported."
        )
    if 'lat' not in ds or 'lon' not in ds:
        raise KeyError(
            f"Required coordinates 'lat' and 'lon' not found in {nc_path}."
        )
    for axis, expected, label in (
        ('lat', IMERG_LATS, 'Latitude'),
        ('lon', IMERG_LONS, 'Longitude'),
    ):
        raw = np.asarray(ds[axis].to_numpy(), dtype=np.float32)
        if raw.shape != expected.shape or not np.allclose(
            raw, expected, atol=1e-3
        ):
            raise ValueError(
                f'{label} coordinate in {nc_path} does not match expected '
                f'IMERG grid (shape={raw.shape}, expected={expected.shape}).'
            )


def _extract_imerg_file_date(
    raw_times: np.ndarray, nc_path: str | Path
) -> pd.Timestamp:
    """Extract the single daily UTC Timestamp from a NetCDF ``time`` array.

    Handles both ``numpy.datetime64`` and ``cftime`` calendar objects (such as
    ``cftime.DatetimeJulian`` used by real NASA IMERG V07 ``.nc4`` files).
    """
    arr = np.atleast_1d(np.asarray(raw_times))
    if arr.size != 1:
        raise ValueError(
            f'Expected single daily timestamp in {nc_path}, got {arr.size}.'
        )
    t0 = arr.item()
    if hasattr(t0, 'year') and hasattr(t0, 'month') and hasattr(t0, 'day'):
        if getattr(t0, 'tzinfo', None) is not None:
            return (
                pd.Timestamp(t0).tz_convert('UTC').tz_localize(None).normalize()
            )
        return pd.Timestamp(int(t0.year), int(t0.month), int(t0.day))
    ts = pd.Timestamp(t0)
    if ts.tzinfo is not None:
        ts = ts.tz_convert('UTC').tz_localize(None)
    return ts.normalize()


def _normalize_expected_date(
    expected_date: pd.Timestamp | datetime.date | str,
) -> pd.Timestamp:
    """Normalize an expected UTC date to a tz-naive midnight Timestamp."""
    ts = pd.Timestamp(expected_date)
    if ts.tzinfo is not None:
        ts = ts.tz_convert('UTC').tz_localize(None)
    return ts.normalize()


def _validate_imerg_time_coord(
    ds: xr.Dataset,
    nc_path: str | Path,
    expected_date: pd.Timestamp | datetime.date | str | None,
) -> None:
    """Validate optional ``time`` coordinate against ``expected_date``."""
    if 'time' in ds.coords or 'time' in ds:
        file_date = _extract_imerg_file_date(ds['time'].to_numpy(), nc_path)
        if expected_date is not None:
            exp_date = _normalize_expected_date(expected_date)
            if file_date != exp_date:
                raise ValueError(
                    f'IMERG NetCDF {nc_path} internal time '
                    f'{file_date.strftime("%Y-%m-%d")} does not match '
                    f'expected date {exp_date.strftime("%Y-%m-%d")}.'
                )
    elif expected_date is not None:
        raise KeyError(
            f"Required 'time' coordinate not found in IMERG NetCDF {nc_path}."
        )


def parse_imerg_netcdf_to_grid(
    nc_path: str | Path,
    expected_date: pd.Timestamp | datetime.date | str | None = None,
) -> np.ndarray:
    """Read a NASA IMERG V07 daily NetCDF-4 file into a ``(lat, lon)`` array."""
    with NETCDF_LOCK, xr.open_dataset(nc_path, decode_timedelta=False) as ds:
        _validate_imerg_coords(ds, nc_path)
        _validate_imerg_time_coord(ds, nc_path, expected_date)

        da = ds['precipitation']
        if 'time' in da.dims:
            if da.sizes['time'] != 1:
                raise ValueError(
                    f'Expected single daily time step in {nc_path}, got '
                    f'time={da.sizes["time"]}.'
                )
            da = da.squeeze('time')
        if da.dims == ('lon', 'lat'):
            da = da.transpose('lat', 'lon')
        elif da.dims != ('lat', 'lon'):
            raise ValueError(
                f'Unexpected spatial dimensions {da.dims} in {nc_path}; '
                "expected ('lat', 'lon') or ('lon', 'lat')."
            )
        arr = np.asarray(da.to_numpy(), dtype=np.float32)

    if arr.shape != (LAT_COUNT, LON_COUNT):
        raise ValueError(
            f'Unexpected IMERG grid shape {arr.shape} in {nc_path}; expected '
            f'({LAT_COUNT}, {LON_COUNT}).'
        )
    arr = np.where((arr < 0.0) | ~np.isfinite(arr), np.nan, arr)
    if not np.isfinite(arr).any():
        raise ValueError(
            f'IMERG daily NetCDF {nc_path} contains an all-NaN precipitation '
            'grid.'
        )
    return arr


def _parse_h5_granule_bytes(content: bytes) -> np.ndarray:
    """Parse a single half-hourly IMERG HDF5 granule into ``(lat, lon)``."""
    with NETCDF_LOCK, h5py.File(io.BytesIO(content), 'r') as h5_file:
        if 'Grid' not in h5_file:
            raise KeyError("HDF5 granule is missing required 'Grid' group.")
        grid_group = h5_file['Grid']
        if 'precipitation' not in grid_group:
            raise KeyError(
                "Required V07 'Grid/precipitation' dataset not found in HDF5 "
                'granule.'
            )
        precip_ds = grid_group['precipitation']

        if 'lat' in grid_group and 'lon' in grid_group:
            h5_lats = np.asarray(grid_group['lat'][:], dtype=np.float32)
            h5_lons = np.asarray(grid_group['lon'][:], dtype=np.float32)
            if h5_lats.shape != IMERG_LATS.shape or not np.allclose(
                h5_lats, IMERG_LATS, atol=1e-3
            ):
                raise ValueError(
                    f"Unexpected 'Grid/lat' in HDF5 granule: "
                    f'shape={h5_lats.shape}'
                )
            if h5_lons.shape != IMERG_LONS.shape or not np.allclose(
                h5_lons, IMERG_LONS, atol=1e-3
            ):
                raise ValueError(
                    f"Unexpected 'Grid/lon' in HDF5 granule: "
                    f'shape={h5_lons.shape}'
                )

        data = precip_ds[:]
        if data.ndim == _H5_EXPECTED_3D_NDIM:
            if data.shape[0] != 1:
                raise ValueError(
                    f'Expected single time slice in HDF5 granule, got shape '
                    f'{data.shape}.'
                )
            data = data[0]
        if data.shape != (LON_COUNT, LAT_COUNT):
            raise ValueError(
                f'Unexpected HDF5 precipitation array shape {data.shape}; '
                f'expected ({LON_COUNT}, {LAT_COUNT}).'
            )
        return np.asarray(data.T, dtype=np.float32)


def _read_and_parse_h5_granule(fpath: str | Path) -> np.ndarray:
    """Read a local HDF5 granule from disk and parse its precipitation grid."""
    content = Path(fpath).read_bytes()
    return _parse_h5_granule_bytes(content)


def accumulate_imerg_h5_day(
    h5_paths: Sequence[str | Path],
    expected_tokens: frozenset[str] = EXPECTED_HHR_START_TOKENS,
    *,
    granule_workers: int = 1,
) -> np.ndarray:
    """Accumulate 48 half-hourly IMERG HDF5 granules into a daily mm grid.

    Validates that all expected half-hour start tokens (``-S<HHMMSS>``) are
    uniquely present, parses each granule under ``NETCDF_LOCK``, accumulates
    rates (mm/hr * 0.5 hr) in ``float64``, and masks any cell missing one or
    more half-hourly observations to ``NaN``.
    """
    expected_count = len(expected_tokens)
    if len(h5_paths) != expected_count:
        raise ValueError(
            f'Expected {expected_count} half-hourly IMERG HDF5 granules, '
            f'got {len(h5_paths)}.'
        )

    observed_tokens: set[str] = set()
    for fpath in h5_paths:
        fname = Path(fpath).name
        match = _HHR_START_TOKEN_RE.search(fname)
        if match is None:
            raise ValueError(
                "Cannot parse half-hour start token '-S<HHMMSS>' from HDF5 "
                f'granule filename: {fname}'
            )
        observed_tokens.add(match.group('token'))

    if observed_tokens != expected_tokens:
        missing_tokens = sorted(expected_tokens - observed_tokens)
        extra_tokens = sorted(observed_tokens - expected_tokens)
        raise ValueError(
            f'Half-hourly HDF5 granules do not cover all {expected_count} '
            f'unique 30-minute intervals (missing={missing_tokens}, '
            f'unexpected={extra_tokens}).'
        )

    daily_sum = np.zeros((LAT_COUNT, LON_COUNT), dtype=np.float64)
    valid_counts = np.zeros((LAT_COUNT, LON_COUNT), dtype=np.int32)

    def _accumulate_grid(grid_rate: np.ndarray) -> None:
        valid_mask = (grid_rate >= 0.0) & np.isfinite(grid_rate)
        daily_sum[valid_mask] += grid_rate[valid_mask] * 0.5
        valid_counts[valid_mask] += 1

    if granule_workers > 1:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(expected_count, granule_workers)
        ) as pool:
            for grid_rate in pool.map(_read_and_parse_h5_granule, h5_paths):
                _accumulate_grid(grid_rate)
    else:
        for fp in h5_paths:
            _accumulate_grid(_read_and_parse_h5_granule(fp))

    complete_mask = valid_counts == expected_count
    result = np.full((LAT_COUNT, LON_COUNT), np.nan, dtype=np.float32)
    result[complete_mask] = daily_sum[complete_mask].astype(np.float32)
    if not np.isfinite(result).any():
        raise ValueError(
            'Accumulated daily IMERG grid contains no finite values (all-NaN).'
        )
    return result


__all__ = [
    'DEFAULT_GESDISC_URL',
    'EXPECTED_HHR_START_TOKENS',
    'IMERG_DAILY_SHORT_NAME',
    'IMERG_HHR_SHORT_NAME',
    'IMERG_LATS',
    'IMERG_LONS',
    'IMERG_VARIABLE',
    'LAT_COUNT',
    'LON_COUNT',
    'MIN_IMERG_BYTES',
    'NETCDF_LOCK',
    'EarthdataSession',
    'accumulate_imerg_h5_day',
    'download_daily_imerg',
    'has_valid_imerg_header',
    'parse_imerg_netcdf_to_grid',
]
