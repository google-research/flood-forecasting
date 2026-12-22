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
"""NOAA PSL CPC global daily precipitation download and standardization."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import xarray as xr

from openhydronet.multimet.utils.earthdata import NETCDF_LOCK
from openhydronet.multimet.utils.http import download_http_file

if TYPE_CHECKING:
    import datetime

logger = logging.getLogger(__name__)

CPC_LATS = np.linspace(-89.75, 89.75, 360, dtype=np.float32)
CPC_LATS.setflags(write=False)
CPC_LONS = np.linspace(-179.75, 179.75, 720, dtype=np.float32)
CPC_LONS.setflags(write=False)
EXPECTED_PSL_LATS = np.linspace(89.75, -89.75, 360, dtype=np.float32)
EXPECTED_PSL_LATS.setflags(write=False)
EXPECTED_PSL_LONS = np.linspace(0.25, 359.75, 720, dtype=np.float32)
EXPECTED_PSL_LONS.setflags(write=False)
CPC_VARIABLE = 'cpc_precipitation'
NOAA_PSL_URL_TEMPLATE = (
    'https://downloads.psl.noaa.gov/Datasets/cpc_global_precip/precip.{year}.nc'
)

_MIN_CPC_FILE_BYTES = 1024
_CPC_MAGIC_HEADERS = (b'\x89HDF', b'CDF')
_CPC_EXPECTED_NDIM = 3
_LON_SHIFT_STEPS = 360
_DEFAULT_MAX_LAG_DAYS = 7


def _normalize_utc_date(
    value: pd.Timestamp | datetime.date | str,
) -> pd.Timestamp:
    """Convert a date-like value to a tz-naive UTC midnight Timestamp."""
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_convert('UTC').tz_localize(None)
    return ts.normalize()


def _last_valid_date(
    dates: pd.DatetimeIndex,
    precip: xr.DataArray | np.ndarray,
) -> tuple[int, pd.Timestamp] | None:
    """Return ``(index, normalized_date)`` of the last valid day, or None.

    Scans backward one daily slice at a time so lazy ``xr.DataArray`` inputs
    avoid loading the full 3D year array into memory.
    """
    n_times = (
        int(precip.sizes['time'])
        if isinstance(precip, xr.DataArray)
        else int(precip.shape[0])
    )
    for idx in range(n_times - 1, -1, -1):
        day_slice = (
            np.asarray(precip.isel(time=idx).to_numpy(), dtype=np.float32)
            if isinstance(precip, xr.DataArray)
            else precip[idx]
        )
        if np.any(np.isfinite(day_slice) & (day_slice >= 0)):
            return idx, pd.Timestamp(dates[idx]).normalize()
    return None


def _has_valid_cpc_header(path: Path) -> bool:
    """Return True if ``path`` starts with an HDF5 or NetCDF magic header."""
    try:
        with path.open('rb') as handle:
            return handle.read(4).startswith(_CPC_MAGIC_HEADERS)
    except OSError:
        return False


def is_cached_cpc_netcdf_usable(
    nc_path: str | Path,
    *,
    required_end_date: pd.Timestamp | datetime.date | str | None = None,
) -> bool:
    """Return True if ``nc_path`` exists, is NetCDF/HDF5, and covers date."""
    path = Path(nc_path)
    try:
        if (
            not path.exists()
            or path.stat().st_size < _MIN_CPC_FILE_BYTES
            or not _has_valid_cpc_header(path)
        ):
            return False
        if required_end_date is None:
            return True
        with NETCDF_LOCK, xr.open_dataset(path, decode_timedelta=False) as ds:
            if (
                'precip' not in ds
                or 'time' not in ds
                or ds['precip'].ndim != _CPC_EXPECTED_NDIM
            ):
                return False
            time_raw = pd.to_datetime(ds['time'].to_numpy())
            dates = pd.DatetimeIndex(time_raw.strftime('%Y-%m-%d'))
            last_valid = (
                _last_valid_date(dates, ds['precip']) if len(dates) else None
            )
    except (OSError, ValueError, KeyError) as err:
        logger.warning(
            'Cached CPC NetCDF %s is unreadable (%s); will re-download.',
            path,
            err,
        )
        return False
    return last_valid is not None and bool(
        last_valid[1] >= _normalize_utc_date(required_end_date)
    )


def ensure_psl_cpc_netcdf(
    year: int,
    cache_dir: str | Path,
    url_template: str = NOAA_PSL_URL_TEMPLATE,
    *,
    force_download: bool = False,
    required_end_date: pd.Timestamp | datetime.date | str | None = None,
) -> str:
    """Download and cache a yearly NOAA PSL CPC NetCDF file if needed."""
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    local_path = cache_path / f'precip.{year}.nc'
    if not force_download and is_cached_cpc_netcdf_usable(
        local_path, required_end_date=required_end_date
    ):
        return str(local_path)

    url = url_template.format(year=year)
    logger.info('Downloading NOAA PSL CPC NetCDF for %d from %s...', year, url)
    downloaded = download_http_file(
        url,
        local_path,
        headers={'User-Agent': 'OpenHydroNet/2.0 (Google Research)'},
        timeout=180,
        min_bytes=_MIN_CPC_FILE_BYTES,
        max_retries=3,
        reject_html=True,
        expected_magic=_CPC_MAGIC_HEADERS,
        resource_label=f'NOAA PSL CPC NetCDF for year {year}',
    )
    logger.info(
        'Cached %s (%.1f MB)', downloaded, Path(downloaded).stat().st_size / 1e6
    )
    return downloaded


def _read_and_validate_psl_cpc(
    nc_path: str | Path,
) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Read raw precip and daily date index while validating NOAA PSL layout."""
    with NETCDF_LOCK, xr.open_dataset(nc_path, decode_timedelta=False) as ds:
        for required_key in ('precip', 'lat', 'lon', 'time'):
            if required_key not in ds:
                raise KeyError(
                    f'Required key {required_key!r} not found in CPC NetCDF '
                    f'{nc_path}.'
                )
        da = ds['precip']
        if da.dims != ('time', 'lat', 'lon'):
            raise ValueError(
                f"Expected 'precip' dimensions ('time', 'lat', 'lon') in "
                f'{nc_path}, got {da.dims}.'
            )
        for axis, expected, label, desc in (
            (
                'lat',
                EXPECTED_PSL_LATS,
                'latitude',
                '360 points descending from 89.75 to -89.75',
            ),
            (
                'lon',
                EXPECTED_PSL_LONS,
                'longitude',
                '720 points ascending from 0.25 to 359.75',
            ),
        ):
            raw = np.asarray(ds[axis].to_numpy(), dtype=np.float32)
            if raw.shape != expected.shape or not np.allclose(
                raw, expected, atol=1e-3
            ):
                raise ValueError(
                    f'Unexpected {label} coordinates in {nc_path}: '
                    f'expected {desc}.'
                )
        precip_raw = da.to_numpy()
        time_raw = pd.to_datetime(ds['time'].to_numpy())

    if precip_raw.ndim != _CPC_EXPECTED_NDIM or precip_raw.shape[1:] != (
        len(CPC_LATS),
        len(CPC_LONS),
    ):
        raise ValueError(
            f"Unexpected 'precip' array shape {precip_raw.shape} in {nc_path}."
        )
    dates = pd.DatetimeIndex(time_raw.strftime('%Y-%m-%d'))
    if len(dates) == 0:
        raise ValueError(f'CPC NetCDF {nc_path} has an empty time coordinate.')
    expected_full_dates = pd.date_range(dates[0], dates[-1], freq='1D')
    if (
        len(dates) != len(expected_full_dates)
        or not (dates == expected_full_dates).all()
    ):
        raise ValueError(
            f'Time coordinate in {nc_path} is not strictly contiguous daily.'
        )
    return precip_raw, dates


def _validate_cpc_year_bounds(  # noqa: PLR0913 - flat validation kwargs
    dates: pd.DatetimeIndex,
    nc_path: str | Path,
    *,
    expected_year: int | None,
    start_ts: pd.Timestamp | None,
    end_ts: pd.Timestamp | None,
    trim_trailing_unpublished: bool,
) -> None:
    """Validate calendar year coverage for a yearly CPC NetCDF file."""
    if expected_year is None:
        return
    req_start = pd.Timestamp(f'{expected_year}-01-01')
    if start_ts is not None:
        req_start = max(req_start, start_ts)
    if dates[0] > req_start:
        raise ValueError(
            f'CPC NetCDF {nc_path} starts at {dates[0].strftime("%Y-%m-%d")}, '
            f'after required start date {req_start.strftime("%Y-%m-%d")}.'
        )
    if end_ts is not None and end_ts.year == expected_year:
        if dates[-1] < end_ts:
            raise ValueError(
                f'CPC NetCDF {nc_path} ends at '
                f'{dates[-1].strftime("%Y-%m-%d")}, before required end date '
                f'{end_ts.strftime("%Y-%m-%d")}.'
            )
    elif not trim_trailing_unpublished:
        req_end = pd.Timestamp(f'{expected_year}-12-31')
        if dates[-1] < req_end:
            raise ValueError(
                f'CPC NetCDF {nc_path} ends at '
                f'{dates[-1].strftime("%Y-%m-%d")}, before end of year '
                f'{req_end.strftime("%Y-%m-%d")}.'
            )


def _validate_cpc_publication_lag(
    dates: pd.DatetimeIndex,
    nc_path: str | Path,
    *,
    expected_year: int | None,
    ref_ts: pd.Timestamp,
    max_lag_days: int,
) -> None:
    """Verify the latest valid date does not exceed ``max_lag_days``."""
    inferred_year = (
        expected_year if expected_year is not None else int(dates[-1].year)
    )
    year_end = pd.Timestamp(f'{inferred_year}-12-31')
    if inferred_year == ref_ts.year or dates[-1] < year_end:
        lag_days = int((ref_ts - dates[-1]).days)
        if lag_days > max_lag_days:
            raise ValueError(
                f'CPC NetCDF {nc_path} latest valid date is '
                f'{dates[-1].strftime("%Y-%m-%d")}, which lags reference date '
                f'{ref_ts.strftime("%Y-%m-%d")} by {lag_days} days '
                f'(max allowed lag: {max_lag_days} days).'
            )


def _validate_cpc_single_year(
    dates: pd.DatetimeIndex,
    nc_path: str | Path,
    *,
    expected_year: int | None,
) -> None:
    """Verify all timestamps in ``nc_path`` belong to a single expected year."""
    file_years = {int(y) for y in dates.year}
    if len(file_years) != 1:
        raise ValueError(
            f'CPC NetCDF {nc_path} spans multiple calendar years: '
            f'{sorted(file_years)}.'
        )
    actual_year = int(dates[0].year)
    if expected_year is not None and actual_year != expected_year:
        raise ValueError(
            f'CPC NetCDF {nc_path} contains timestamps for year '
            f'{actual_year}, expected {expected_year}.'
        )


def _filter_cpc_date_window(
    dates: pd.DatetimeIndex,
    precip: np.ndarray,
    *,
    start_ts: pd.Timestamp | None,
    end_ts: pd.Timestamp | None,
) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """Filter daily CPC arrays to the inclusive ``[start_ts, end_ts]`` range."""
    if start_ts is None and end_ts is None:
        return dates, precip
    mask = np.ones(len(dates), dtype=bool)
    if start_ts is not None:
        mask &= dates >= start_ts
    if end_ts is not None:
        mask &= dates <= end_ts
    return dates[mask], precip[mask]


def process_cpc_netcdf_to_dataset(  # noqa: PLR0913 - flat explicit public kwargs
    nc_path: str | Path,
    target_start_date: pd.Timestamp | datetime.date | str | None = None,
    target_end_date: pd.Timestamp | datetime.date | str | None = None,
    *,
    expected_year: int | None = None,
    trim_trailing_unpublished: bool = False,
    reference_date: str | datetime.date | pd.Timestamp | None = None,
    max_lag_days: int = _DEFAULT_MAX_LAG_DAYS,
) -> xr.Dataset | None:
    """Read a yearly NOAA PSL NetCDF file and standardize to MultiMet schema."""
    precip_raw, dates = _read_and_validate_psl_cpc(nc_path)
    _validate_cpc_single_year(dates, nc_path, expected_year=expected_year)

    start_ts = (
        _normalize_utc_date(target_start_date)
        if target_start_date is not None
        else None
    )
    end_ts = (
        _normalize_utc_date(target_end_date)
        if target_end_date is not None
        else None
    )
    ref_ts = (
        _normalize_utc_date(reference_date)
        if reference_date is not None
        else None
    )

    precip_shifted = np.roll(precip_raw[:, ::-1, :], _LON_SHIFT_STEPS, axis=2)
    precip_clean = np.where(precip_shifted < 0, np.nan, precip_shifted).astype(
        np.float32
    )

    last_valid = _last_valid_date(dates, precip_clean)
    if last_valid is None:
        if (
            trim_trailing_unpublished
            and end_ts is None
            and ref_ts is not None
            and expected_year is not None
        ):
            prev_year_end = pd.Timestamp(f'{expected_year - 1}-12-31')
            if 0 <= int((ref_ts - prev_year_end).days) <= max_lag_days:
                return None
        raise ValueError(
            f'CPC NetCDF {nc_path} contains no finite precipitation values on '
            'any day.'
        )

    if trim_trailing_unpublished:
        last_valid_idx, _ = last_valid
        dates = dates[: last_valid_idx + 1]
        precip_clean = precip_clean[: last_valid_idx + 1]

    finite_per_day = np.isfinite(precip_clean).any(axis=(1, 2))
    if not finite_per_day.all():
        bad_dates = [
            dates[i].strftime('%Y-%m-%d') for i in np.where(~finite_per_day)[0]
        ]
        raise ValueError(
            f'CPC NetCDF {nc_path} contains all-NaN daily slices on dates: '
            f'{bad_dates}'
        )

    _validate_cpc_year_bounds(
        dates,
        nc_path,
        expected_year=expected_year,
        start_ts=start_ts,
        end_ts=end_ts,
        trim_trailing_unpublished=trim_trailing_unpublished,
    )
    if trim_trailing_unpublished and end_ts is None and ref_ts is not None:
        _validate_cpc_publication_lag(
            dates,
            nc_path,
            expected_year=expected_year,
            ref_ts=ref_ts,
            max_lag_days=max_lag_days,
        )

    dates, precip_clean = _filter_cpc_date_window(
        dates, precip_clean, start_ts=start_ts, end_ts=end_ts
    )
    if len(dates) == 0:
        return None

    return xr.Dataset(
        data_vars={
            CPC_VARIABLE: (
                ['time', 'latitude', 'longitude'],
                precip_clean,
                {
                    'units': 'mm/day',
                    'long_name': (
                        'CPC Global Unified Gauge-Based Daily Precipitation'
                    ),
                    'standard_name': 'precipitation_amount',
                },
            ),
        },
        coords={
            'time': dates.to_numpy(),
            'latitude': CPC_LATS,
            'longitude': CPC_LONS,
        },
        attrs={
            'title': (
                'OpenHydroNet NOAA CPC Global Unified Daily Precipitation'
                ' Archive'
            ),
            'spatial_resolution': '0.50 degree',
            'description': (
                'Daily gauge-based global precipitation analysis from NOAA PSL'
                ' standardized to Caravan MultiMet v1.1'
            ),
            'license': (
                'Usage Restrictions: None (Public Domain / NOAA PSL: '
                'https://psl.noaa.gov/data/gridded/data.cpc.globalprecip.html)'
            ),
            'institution': 'NOAA PSL / CPC / OpenHydroNet',
            'citation': (
                'Chen et al. (2008) J. Geophys. Res. 113, D04110; Xie et al.'
                ' (2007) J. Hydrometeorol. 8, 607-626.'
            ),
            'product': 'CPC',
            'version': '1.1',
        },
    )


__all__ = [
    'CPC_LATS',
    'CPC_LONS',
    'CPC_VARIABLE',
    'EXPECTED_PSL_LATS',
    'EXPECTED_PSL_LONS',
    'NOAA_PSL_URL_TEMPLATE',
    'ensure_psl_cpc_netcdf',
    'is_cached_cpc_netcdf_usable',
    'process_cpc_netcdf_to_dataset',
]
