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

"""Unit and integration tests for weather_fetcher.sync and CLI."""

from __future__ import annotations

import base64
import datetime
import importlib.util
import json
import os
import shutil
import struct
import sys
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pyproj
import pytest
import requests
import xarray as xr

from frontend.weather_fetcher import cli, sync
from frontend.weather_fetcher.config import (
    MAX_LEAD_HOURS,
    MSLP_OFFSET_HPA,
    N_LAT,
    N_LON,
    RUN_METADATA_FILE,
    output_lead_hours,
    run_lead_hours,
    to_stored_units,
)
from frontend.weather_fetcher.fetcher import WeatherDataFetcher
from frontend.weather_fetcher.grib2 import decode_grib2_message
from frontend.weather_fetcher.sync import (
    DYNAMICAL_MODELS,
    IncompleteRunError,
    WeatherSynchronizer,
    _build_2d_to_global_reprojector,
    _extract_hres_streams,
    _extract_model_streams,
    _latest_hres_run_info,
    _pid_is_alive,
    _resample_1d_rectilinear_to_global,
    aggregate_rates,
    current_run_dir,
    download_model_run,
    is_plane_complete,
    latest_init_time_str,
    list_available_runs,
    open_dynamical_catalog,
    prune_old_runs,
    swap_current_symlink,
    sync_all_models,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from typing import ClassVar

_UTC = datetime.UTC
_PSL_FILL = np.float32(-9.96921e36)
_GRID_LATS = np.linspace(90.0, -90.0, N_LAT)
_GRID_LONS = np.linspace(-180.0, 180.0, N_LON, endpoint=False)


def _grid_index(lat: float, lon: float) -> tuple[int, int]:
    """Row/column of the viewer grid cell centred at (lat, lon)."""
    return round((90.0 - lat) / 0.25), round((lon + 180.0) / 0.25)


# ---------------------------------------------------------------------------
# Synthetic upstream datasets at native resolution
# ---------------------------------------------------------------------------


def _build_native_forecast_dataset(
    init_times: Sequence[np.datetime64],
    lead_hours: Sequence[int],
    *,
    members: bool = False,
    rate_kg_m2_s: float = 1.0 / 3600.0,
) -> xr.Dataset:
    """Construct a native 721 x 1440 dynamical.org-schema forecast Dataset.

    Like the upstream stores, precipitation is ``NaN`` at lead 0 (no preceding
    step) and temperature differs per init so the newest run is identifiable.
    """
    shape = (len(init_times), len(lead_hours), N_LAT, N_LON)
    precip = np.full(shape, rate_kg_m2_s, np.float32)
    if int(lead_hours[0]) == 0:
        precip[:, 0] = np.nan
    temp = np.empty(shape, np.float32)
    for i in range(len(init_times)):
        temp[i] = 12.5 + i
    data = {
        'precipitation_surface': (precip, 'kg m-2 s-1'),
        'temperature_2m': (temp, 'degree_Celsius'),
        'pressure_reduced_to_mean_sea_level': (
            np.full(shape, 101325.0, np.float32),
            'Pa',
        ),
        'wind_u_10m': (np.full(shape, 3.0, np.float32), 'm s-1'),
        'wind_v_10m': (np.full(shape, -4.0, np.float32), 'm s-1'),
    }
    coords: dict[str, Any] = {
        'init_time': np.array(init_times, dtype='datetime64[ns]'),
        'lead_time': np.array(lead_hours, dtype='timedelta64[h]').astype(
            'timedelta64[ns]'
        ),
        'latitude': np.linspace(90.0, -90.0, N_LAT, dtype=np.float32),
        'longitude': np.linspace(
            -180.0, 180.0, N_LON, endpoint=False, dtype=np.float32
        ),
    }
    dims: tuple[str, ...] = ('init_time', 'lead_time', 'latitude', 'longitude')
    if members:
        coords['ensemble_member'] = np.arange(3)
        dims = (
            'init_time',
            'lead_time',
            'ensemble_member',
            'latitude',
            'longitude',
        )
        data = {
            k: (np.repeat(v[:, :, None], 3, axis=2), u)
            for k, (v, u) in data.items()
        }
    return xr.Dataset(
        {k: (dims, v, {'units': u}) for k, (v, u) in data.items()},
        coords=coords,
    )


def _hrrr_native_latlon() -> tuple[np.ndarray, np.ndarray]:
    """Cell-centre latitude/longitude of the native 1059 x 1799 HRRR grid."""
    lcc = pyproj.CRS.from_proj4(
        '+proj=lcc +lat_0=38.5 +lon_0=-97.5 +lat_1=38.5 +lat_2=38.5'
        ' +R=6371229 +units=m +no_defs'
    )
    geo = pyproj.CRS.from_proj4('+proj=longlat +R=6371229 +no_defs')
    transformer = pyproj.Transformer.from_crs(lcc, geo, always_xy=True)
    x = -2699020.142521929 + 3000.0 * (np.arange(1799) + 0.5)
    y = 1588193.847443335 - 3000.0 * (np.arange(1059) + 0.5)
    xx, yy = np.meshgrid(x, y)
    lon, lat = transformer.transform(xx, yy)
    return lat.astype(np.float32), lon.astype(np.float32)


def _build_hrrr_dataset(
    init_time: np.datetime64, lead_hours: Sequence[int]
) -> xr.Dataset:
    """Construct a native-grid HRRR Dataset with longitude-dependent fields."""
    lat2d, lon2d = _hrrr_native_latlon()
    shape = (1, len(lead_hours), *lat2d.shape)
    temp = np.broadcast_to(
        (20.0 + 0.1 * lon2d).astype(np.float32), shape
    ).copy()
    precip = np.full(shape, 2.0 / 3600.0, np.float32)
    precip[:, 0] = np.nan
    dims = ('init_time', 'lead_time', 'y', 'x')
    return xr.Dataset(
        {
            'precipitation_surface': (dims, precip, {'units': 'kg m-2 s-1'}),
            'temperature_2m': (dims, temp, {'units': 'degree_Celsius'}),
            'pressure_reduced_to_mean_sea_level': (
                dims,
                np.full(shape, 101500.0, np.float32),
                {'units': 'Pa'},
            ),
            'wind_u_10m': (
                dims,
                np.full(shape, 4.0, np.float32),
                {'units': 'm s-1'},
            ),
            'wind_v_10m': (
                dims,
                np.full(shape, 3.0, np.float32),
                {'units': 'm s-1'},
            ),
        },
        coords={
            'init_time': np.array([init_time], dtype='datetime64[ns]'),
            'lead_time': np.array(lead_hours, dtype='timedelta64[h]').astype(
                'timedelta64[ns]'
            ),
            'latitude': (('y', 'x'), lat2d),
            'longitude': (('y', 'x'), lon2d),
        },
    )


def _build_imerg_dataset(
    start: np.datetime64,
    n_frames: int,
    frame_rate_mm_h: Callable[[int], float],
) -> xr.Dataset:
    """Construct a native 1800 x 3600 half-hourly IMERG-schema Dataset."""
    times = start + np.arange(n_frames) * np.timedelta64(30, 'm')
    data = np.empty((n_frames, 1800, 3600), np.float32)
    for k in range(n_frames):
        data[k] = np.float32(frame_rate_mm_h(k) / 3600.0)
    return xr.Dataset(
        {
            'precipitation_surface': (
                ('time', 'latitude', 'longitude'),
                data,
                {'units': 'kg m-2 s-1'},
            )
        },
        coords={
            'time': times.astype('datetime64[ns]'),
            'latitude': np.linspace(89.95, -89.95, 1800, dtype=np.float32),
            'longitude': np.linspace(-179.95, 179.95, 3600, dtype=np.float32),
        },
    )


def _write_psl_cpc_file(
    path: Path,
    dates: Sequence[datetime.date],
    valid_dates: Sequence[datetime.date],
) -> None:
    """Write a NOAA PSL style ``precip.<year>.nc`` (360 x 720)."""
    precip = np.full((len(dates), 360, 720), np.nan, np.float32)
    valid = set(valid_dates)
    for k, day in enumerate(dates):
        if day in valid:
            precip[k, :, :360] = float(day.day)
    ds = xr.Dataset(
        {
            'precip': (
                ('time', 'lat', 'lon'),
                precip,
                {'units': 'mm', 'long_name': 'Daily total of precipitation'},
            )
        },
        coords={
            'time': np.array(
                [np.datetime64(d.isoformat()) for d in dates],
                dtype='datetime64[ns]',
            ),
            'lat': np.linspace(89.75, -89.75, 360, dtype=np.float32),
            'lon': np.linspace(0.25, 359.75, 720, dtype=np.float32),
        },
    )
    ds.to_netcdf(path, encoding={'precip': {'_FillValue': _PSL_FILL}})


class _CpcUpstream:
    """Fake NOAA PSL server: ``download_http_file`` copies prepared files."""

    def __init__(self, staging: Path, published_years: Sequence[int]):
        self.staging = staging
        self.published_years = set(published_years)
        self.downloads: list[str] = []

    def exists(self, url: str, **_kwargs: object) -> bool:
        return int(url.rsplit('.', 2)[-2]) in self.published_years

    def download(self, url: str, dest_path: str, **_kwargs: object) -> str:
        year = int(url.rsplit('.', 2)[-2])
        if year not in self.published_years:
            raise FileNotFoundError(f'not published (HTTP 404): {url}')
        self.downloads.append(url)
        shutil.copyfile(self.staging / f'precip.{year}.nc', dest_path)
        return dest_path


def _grib2_message(
    values: np.ndarray,
    category: int,
    number: int,
    surface_type: int = 1,
) -> bytes:
    """Build minimal GRIB2 message (sections 0, 1, 4, 7) with Template 4.0."""
    data = np.asarray(values, dtype='>f4').tobytes()
    sec1 = struct.pack('>IB', 21, 1) + bytes(16)
    sec4 = (
        struct.pack('>IB', 34, 4)
        + bytes(4)
        + bytes([category, number])
        + bytes(11)
        + bytes([surface_type])
        + bytes(11)
    )
    sec7 = struct.pack('>IB', 5 + len(data), 7) + data
    body = sec1 + sec4 + sec7
    total_len = 16 + len(body) + 4
    sec0 = b'GRIB' + bytes(2) + bytes([0, 2]) + struct.pack('>Q', total_len)
    return sec0 + body + b'7777'


class _FakeOpenDataGcs:
    """gcsfs stand-in serving one synthetic HRES run from byte ranges."""

    _PARAM_CODES: ClassVar[dict[str, tuple[int, int, int]]] = {
        'tp': (1, 52, 1),
        '2t': (0, 0, 103),
        'msl': (3, 0, 101),
        '10u': (2, 2, 103),
        '10v': (2, 3, 103),
    }

    def __init__(self, date_str: str, cycle: str, max_lead: int):
        self.date_str, self.cycle, self.max_lead = date_str, cycle, max_lead
        self._files: dict[str, bytes] = {}
        self._index: dict[str, str] = {}

    def _prefix(self, lead_h: int) -> str:
        hh = self.cycle[:2]
        return (
            f'ecmwf-open-data/{self.date_str}/{self.cycle}/ifs/0p25/oper/'
            f'{self.date_str}{hh}0000-{lead_h}h-oper-fc'
        )

    @staticmethod
    def field(param: str, lead_h: int) -> np.ndarray:
        values = {
            'tp': 0.001 * lead_h,  # 1 mm accumulated per hour, in metres
            '2t': 293.15,
            'msl': 101325.0,
            '10u': 3.0,
            '10v': -4.0,
        }[param]
        return np.full((N_LAT, N_LON), values, np.float32)

    def _build(self, lead_h: int) -> None:
        prefix = self._prefix(lead_h)
        if prefix in self._index:
            return
        blob = b''
        lines = []
        for param, (cat, num, sfc_type) in self._PARAM_CODES.items():
            msg = _grib2_message(self.field(param, lead_h), cat, num, sfc_type)
            lines.append(
                json.dumps(
                    {
                        'param': param,
                        'levtype': 'sfc',
                        '_offset': len(blob),
                        '_length': len(msg),
                    }
                )
            )
            blob += msg
        self._files[f'{prefix}.grib2'] = blob
        self._index[prefix] = '\n'.join(lines) + '\n'

    def exists(self, path: str) -> bool:
        return path == f'{self._prefix(self.max_lead)}.index'

    def cat(self, path: str) -> bytes:
        prefix = path[: -len('.index')]
        lead_h = int(prefix.rsplit('-', 3)[1][:-1])
        self._build(lead_h)
        return self._index[prefix].encode('utf-8')

    def cat_file(self, path: str, start: int, end: int) -> bytes:
        return self._files[path][start:end]


# ---------------------------------------------------------------------------
# Temporal aggregation and unit conversions
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_output_lead_hours_and_run_lead_hours() -> None:
    """3-hourly lead filtering up to 240 h and per-model stored lead labels."""
    gfs = list(range(121)) + list(range(123, 385, 3))
    out = output_lead_hours(gfs)
    assert out[:4] == [0, 3, 6, 9]
    assert out[-1] == 240
    assert len(out) == 81
    assert output_lead_hours([0, 6, 12, 246]) == [0, 6, 12]

    assert run_lead_hours('noaa_gfs', 81)[-1] == 240
    assert run_lead_hours('ecmwf_hres', 65)[-1] == 240
    assert run_lead_hours('ecmwf_hres', 49)[-1] == 144
    assert run_lead_hours('ecmwf_hres', 50)[-1] == 150
    assert run_lead_hours('ecmwf_aifs', 41) == list(range(0, 241, 6))
    assert run_lead_hours('noaa_hrrr', 17) == list(range(0, 49, 3))
    assert run_lead_hours('noaa_cpc', 11) == list(range(0, 241, 24))
    with pytest.raises(KeyError):
        run_lead_hours('graphcast', 81)
    with pytest.raises(ValueError, match='cannot label'):
        run_lead_hours('noaa_hrrr', 18)


@pytest.mark.unit
def test_aggregate_rates_preserves_nan_and_requires_full_coverage() -> None:
    """Hourly means, NaN propagation, gaps -> NaN and the lead-0 domain mask."""
    rates = np.array([np.nan, 1, 1, 1, 4, 4, 4], np.float32)[:, None, None]
    agg = aggregate_rates(rates, [0, 1, 2, 3, 4, 5, 6], [0, 3, 6])
    np.testing.assert_allclose(agg[:, 0, 0], [0.0, 1.0, 4.0])

    mixed = aggregate_rates(
        np.array([0, 2, 2, 1], np.float32)[:, None, None],
        [0, 1, 2, 5],
        [0, 2, 5],
    )
    np.testing.assert_allclose(mixed[:, 0, 0], [0.0, 2.0, 1.0])

    # A NaN cell in one hourly step makes the 3 h mean NaN.
    nan_cell = np.array([np.nan, 1.0, np.nan, 1.0], np.float32)[:, None, None]
    assert np.isnan(aggregate_rates(nan_cell, [0, 1, 2, 3], [0, 3])[1, 0, 0])

    # Missing input steps inside an interval make the whole plane NaN.
    gap = aggregate_rates(
        np.array([np.nan, 3.0, 3.0], np.float32)[:, None, None],
        [0, 1, 2],
        [0, 3],
    )
    assert np.isnan(gap[1, 0, 0])
    six_hourly = aggregate_rates(
        np.array([np.nan, 2.0, 4.0], np.float32)[:, None, None],
        [0, 6, 12],
        [0, 6, 12],
    )
    np.testing.assert_allclose(six_hourly[:, 0, 0], [0.0, 2.0, 4.0])

    # Lead 0 is zero inside the domain of the first informative plane only.
    domain = np.full((2, 2, 2), np.nan, np.float32)
    domain[1, 0, 0] = 5.0
    lead0 = aggregate_rates(domain, [0, 3], [0, 3])
    assert lead0[0, 0, 0] == 0.0
    assert np.isnan(lead0[0, 1, 1])
    assert lead0[1, 0, 0] == 5.0

    with pytest.raises(ValueError, match='input leads'):
        aggregate_rates(rates, [0, 1, 2], [0, 3])
    with pytest.raises(ValueError, match='strictly increasing'):
        aggregate_rates(rates[:3], [0, 2, 1], [0, 3])
    with pytest.raises(ValueError, match='precedes first input lead'):
        aggregate_rates(rates[:3], [3, 4, 5], [0, 3])


@pytest.mark.unit
def test_to_stored_units_conversions_nan_and_errors() -> None:
    """Explicit upstream units, NaN preservation and loud failures."""
    np.testing.assert_allclose(
        to_stored_units('precip', [1.0 / 3600.0], 'kg m-2 s-1').astype(float),
        [1.0],
        rtol=1e-3,
    )
    np.testing.assert_allclose(
        to_stored_units('precip', [48.0], 'mm/day').astype(float),
        [2.0],
        rtol=1e-3,
    )
    np.testing.assert_allclose(
        to_stored_units('precip', [1.0 / 3600.0]).astype(float),
        [1.0],
        rtol=1e-3,
    )
    precip = to_stored_units('precip', [np.nan, -0.5, 2.0], 'mm/h').astype(
        float
    )
    assert np.isnan(precip[0])
    assert precip[1] == 0.0
    assert precip[2] == pytest.approx(2.0, abs=1e-3)

    assert float(to_stored_units('temp', [293.15], 'K')[0]) == pytest.approx(
        20.0, abs=0.02
    )
    assert float(
        to_stored_units('temp', [20.0], 'degree_Celsius')[0]
    ) == pytest.approx(20.0, abs=0.02)
    assert np.isnan(to_stored_units('temp', [np.nan], 'K')[0])

    stored_mslp = float(to_stored_units('mslp', [101325.0], 'Pa')[0])
    assert pytest.approx(stored_mslp + MSLP_OFFSET_HPA, abs=0.1) == 1013.25
    assert float(to_stored_units('mslp', [1013.25], 'hPa')[0]) == pytest.approx(
        13.25, abs=0.02
    )
    assert float(to_stored_units('u10', [3.0], 'm s-1')[0]) == 3.0

    with pytest.raises(ValueError, match='Unsupported precipitation units'):
        to_stored_units('precip', [1.0], 'inches')
    with pytest.raises(ValueError, match='Unsupported temperature units'):
        to_stored_units('temp', [1.0], 'F')
    with pytest.raises(ValueError, match='Unsupported pressure units'):
        to_stored_units('mslp', [1.0], 'atm')
    with pytest.raises(ValueError, match='Unknown stream'):
        to_stored_units('humidity', [1.0])


# ---------------------------------------------------------------------------
# Spatial regridding
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_resample_fine_grid_averages_cells_and_applies_coverage_rule() -> None:
    """Native IMERG 0.1 deg grid -> 0.25 deg cell means with NaN handling."""
    lats = np.linspace(89.95, -89.95, 1800)
    lons = np.linspace(-179.95, 179.95, 3600)
    lat2d, lon2d = np.meshgrid(lats, lons, indexing='ij')
    field = (
        10.0 * np.cos(np.radians(lat2d)) * np.sin(np.radians(lon2d))
        + 0.1 * lat2d
    ).astype(np.float32)
    # Target (40.0N, 20.0E) collects 2 x 2 source cells: one NaN -> 3/4 < 0.8.
    field[499, 1999] = np.nan
    # Target (40.25N, 20.25E) collects 3 x 3 source cells: one NaN -> 8/9 ok.
    field[498, 2001] = np.nan

    out = _resample_1d_rectilinear_to_global(field[None], lats, lons)
    assert out.shape == (1, N_LAT, N_LON)
    expected = (
        10.0
        * np.cos(np.radians(_GRID_LATS))[:, None]
        * np.sin(np.radians(_GRID_LONS))[None, :]
        + 0.1 * _GRID_LATS[:, None]
    )
    err = np.abs(out[0] - expected)
    i_nan, j_nan = _grid_index(40.0, 20.0)
    i_ok, j_ok = _grid_index(40.25, 20.25)
    assert np.isnan(out[0, i_nan, j_nan])
    assert np.isfinite(out[0, i_ok, j_ok])
    err[i_nan, j_nan] = 0.0
    assert float(np.nanmax(err)) < 0.05
    assert float(np.isnan(out).mean()) < 1e-5

    native = (
        np.random.default_rng(0).random((1, N_LAT, N_LON)).astype(np.float32)
    )
    same = _resample_1d_rectilinear_to_global(native, _GRID_LATS, _GRID_LONS)
    assert same is native
    with pytest.raises(ValueError, match='does not match'):
        _resample_1d_rectilinear_to_global(native, _GRID_LATS[:-1], _GRID_LONS)


@pytest.mark.unit
def test_resample_coarse_grid_picks_containing_cell_and_keeps_nan() -> None:
    """Native CPC 0.5 deg grid (0.25..359.75 lons, 89.75..-89.75 lats)."""
    lats = np.linspace(89.75, -89.75, 360)
    lons = np.linspace(0.25, 359.75, 720)
    src = np.full((1, 360, 720), np.nan, np.float32)
    src[:, :, :360] = 1.0  # eastern hemisphere "land"
    src[:, :180, :360] += 10.0  # northern hemisphere +10
    src[:, 100:110, :] = np.nan  # missing latitude band
    out = _resample_1d_rectilinear_to_global(src, lats, lons)

    def _at(lat: float, lon: float) -> float:
        i, j = _grid_index(lat, lon)
        return float(out[0, i, j])

    assert _at(-0.25, 90.25) == 1.0
    assert _at(0.25, 90.25) == 11.0
    assert _at(40.25, 90.25) == 11.0
    assert np.isnan(_at(0.25, -90.25))
    assert np.isnan(_at(37.75, 90.25))
    assert np.isfinite(_at(42.25, 90.25))
    assert np.isfinite(_at(34.75, 90.25))
    east = out[0, :, N_LON // 2 + 1 :]
    west = out[0, :, 1 : N_LON // 2]
    assert np.isnan(west).all()
    assert 0.94 < float(np.isfinite(east[:400]).mean()) < 0.96
    assert np.isfinite(east[:100]).all()
    regional = np.full((1, 100, 100), 7.0, np.float32)
    res = _resample_1d_rectilinear_to_global(
        regional,
        np.linspace(39.95, 30.05, 100),
        np.linspace(-99.95, -90.05, 100),
    )
    i_in, j_in = _grid_index(35.0, -95.0)
    assert res[0, i_in, j_in] == 7.0
    i_far, j_far = _grid_index(35.0, 10.0)
    assert np.isnan(res[0, i_far, j_far])
    assert float(np.isfinite(res).mean()) < 0.01


@pytest.mark.unit
def test_hrrr_reprojector_on_native_lambert_grid() -> None:
    """Bin native 1059 x 1799 HRRR grid to 0.25 deg; NaN outside CONUS."""
    lat2d, lon2d = _hrrr_native_latlon()
    assert lat2d.min() == pytest.approx(21.14, abs=0.05)
    assert lat2d.max() == pytest.approx(52.62, abs=0.05)
    assert lon2d.min() == pytest.approx(-134.10, abs=0.05)
    assert lon2d.max() == pytest.approx(-60.92, abs=0.05)

    reprojector = _build_2d_to_global_reprojector(lat2d, lon2d)
    plane = (2.0 * lat2d + lon2d).astype(np.float32)
    out = reprojector.apply(plane[None])
    assert out.shape == (1, N_LAT, N_LON)
    for lat, lon in [(38.0, -90.0), (45.0, -110.0), (30.0, -85.0)]:
        i, j = _grid_index(lat, lon)
        assert out[0, i, j] == pytest.approx(2.0 * lat + lon, abs=0.05)
    i_eu, j_eu = _grid_index(50.0, 10.0)
    assert np.isnan(out[0, i_eu, j_eu])
    assert not reprojector.valid_mask[i_eu, j_eu]
    covered = reprojector.valid_mask.sum()
    assert 20000 < covered < 40000

    rows, cols = np.nonzero(np.isfinite(out[0]))
    assert _GRID_LATS[rows].min() >= lat2d.min() - 0.25
    assert _GRID_LONS[cols].max() <= lon2d.max() + 0.25
    hole = plane.copy()
    hole[500:600, 900:1000] = np.nan
    out_hole = reprojector.apply(hole)
    assert np.isnan(out_hole).sum() > np.isnan(out[0]).sum()

    with pytest.raises(ValueError, match='No source cell'):
        _build_2d_to_global_reprojector(
            np.full((4, 4), np.nan), np.full((4, 4), np.nan)
        )
    with pytest.raises(ValueError, match='does not end with'):
        reprojector.apply(np.zeros((10, 10), np.float32))


@pytest.mark.unit
def test_is_plane_complete_checks_every_lead() -> None:
    """Interior all-NaN planes and under-populated last planes are detected."""
    planes = np.ones((5, 4, 4), np.float32)
    assert is_plane_complete(planes, 'temp')
    planes[2] = np.nan
    assert not is_plane_complete(planes, 'temp')
    precip = np.ones((5, 4, 4), np.float32)
    precip[0] = np.nan  # lead 0 of rate fields is NaN upstream
    assert is_plane_complete(precip, 'precip')
    precip[-1, :2] = np.nan
    assert not is_plane_complete(precip, 'precip')
    assert not is_plane_complete(np.full((3, 4, 4), np.nan, np.float32), 'temp')


# ---------------------------------------------------------------------------
# dynamical.org forecast synchronisation
# ---------------------------------------------------------------------------


def _assert_initial_gfs_aifs_run(run1: Path) -> None:
    meta = json.loads((run1 / RUN_METADATA_FILE).read_text(encoding='utf-8'))
    gfs = meta['datasets']['noaa_gfs_forecast']
    assert gfs['model'] == 'noaa_gfs'
    assert gfs['lead_hours'] == [0, 3, 6]
    assert gfs['lead_steps'] == 3
    assert gfs['source'] == 'dynamical.org'
    assert meta['datasets']['ecmwf_aifs_single_forecast']['lead_hours'] == [
        0,
        6,
    ]

    precip = np.fromfile(run1 / 'noaa_gfs_precip.bin', np.float16).reshape(
        3, N_LAT, N_LON
    )
    assert pytest.approx(float(precip[1, 0, 0]), abs=0.02) == 1.0
    assert float(precip[0, 0, 0]) == 0.0
    temp = np.fromfile(run1 / 'noaa_gfs_temp.bin', np.float16).reshape(
        3, N_LAT, N_LON
    )
    assert np.allclose(temp.astype(float), 12.5)
    mslp = np.fromfile(run1 / 'noaa_gfs_mslp.bin', np.float16)
    assert pytest.approx(float(mslp[0]) + MSLP_OFFSET_HPA, abs=0.1) == 1013.25


@pytest.mark.unit
def test_sync_atomic_swap_incremental_update_and_hot_reload(
    tmp_path: Path,
) -> None:
    """Native-grid sync, hard-linked carry-over, atomic swap and reload."""
    t0 = np.datetime64('2026-09-29T00:00')
    t1 = np.datetime64('2026-09-29T06:00')
    catalogs = {
        'noaa-gfs-forecast': _build_native_forecast_dataset(
            [t0], [0, 1, 2, 3, 6]
        ),
        'ecmwf-aifs-single-forecast': _build_native_forecast_dataset(
            [t0], [0, 6]
        ),
    }

    def open_ds(_cat: object, dataset_id: str) -> xr.Dataset:
        return catalogs[dataset_id]

    models = ['noaa_gfs', 'ecmwf_aifs']

    synchronizer = WeatherSynchronizer(data_dir=tmp_path, models=models)
    status = synchronizer.sync_all(open_dataset=open_ds, log=lambda _: None)
    assert status['last_result'] == 'updated'
    assert status['errors'] == {}
    assert status['sources'] == {
        'noaa_gfs': 'dynamical.org',
        'ecmwf_aifs': 'dynamical.org',
    }

    run1 = current_run_dir(tmp_path)
    assert run1 is not None
    _assert_initial_gfs_aifs_run(run1)

    fetcher = WeatherDataFetcher(tmp_path)
    assert (
        fetcher.get_model_info('ecmwf_aifs')['init_time']
        == '2026-09-29T00:00:00Z'
    )
    assert not fetcher.reload_if_changed()

    status2 = synchronizer.sync_all(open_dataset=open_ds, log=lambda _: None)
    assert status2['last_result'] == 'up_to_date'
    assert current_run_dir(tmp_path) == run1

    # New GFS run -> GFS refreshed, AIFS hard-linked over, symlink swapped.
    catalogs['noaa-gfs-forecast'] = _build_native_forecast_dataset(
        [t0, t1], [0, 1, 2, 3, 6]
    )
    status3 = synchronizer.sync_all(open_dataset=open_ds, log=lambda _: None)
    assert status3['last_result'] == 'updated'
    assert status3['updated_models'] == ['noaa_gfs']
    run2 = current_run_dir(tmp_path)
    assert run2 is not None
    assert run2 != run1
    assert (tmp_path / 'current').is_symlink()
    carried = run2 / 'ecmwf_aifs_precip.bin'
    prev_precip = run1 / 'ecmwf_aifs_precip.bin'
    assert carried.stat().st_ino == prev_precip.stat().st_ino
    temp2 = np.fromfile(run2 / 'noaa_gfs_temp.bin', np.float16)
    assert np.allclose(temp2.astype(float), 13.5)
    assert not any(
        p.name.endswith('.partial') for p in (tmp_path / 'runs').iterdir()
    )
    runs = list_available_runs(tmp_path)
    assert [r['is_current'] for r in runs] == [False, True]
    assert runs[1]['models']['noaa_gfs']['init_time'] == '2026-09-29T06:00:00Z'

    assert fetcher.reload_if_changed()
    assert (
        fetcher.get_model_info('noaa_gfs')['init_time']
        == '2026-09-29T06:00:00Z'
    )
    fetcher.close()


@pytest.mark.unit
def test_incomplete_run_rejected_and_previous_preserved(tmp_path: Path) -> None:
    """Unpublished leads or interior NaN planes never replace a good run."""
    t0 = np.datetime64('2026-09-29T00:00')
    t1 = np.datetime64('2026-09-29T12:00')
    good = _build_native_forecast_dataset([t0], [0, 6])
    sync_all_models(
        data_dir=tmp_path,
        models=['ecmwf_aifs'],
        open_dataset=lambda _c, _i: good,
        log=lambda _: None,
    )
    run1 = current_run_dir(tmp_path)
    assert run1 is not None

    partial = _build_native_forecast_dataset([t0, t1], [0, 6])
    for var in partial.data_vars:
        partial[var].to_numpy()[1, -1] = np.nan
    with pytest.raises(IncompleteRunError):
        download_model_run(
            partial,
            'ecmwf_aifs',
            DYNAMICAL_MODELS['ecmwf_aifs'],
            tmp_path / 'direct_out',
            log=lambda _: None,
        )
    status = sync_all_models(
        data_dir=tmp_path,
        models=['ecmwf_aifs'],
        open_dataset=lambda _c, _i: partial,
        log=lambda _: None,
    )
    assert status['last_result'] == 'error'
    assert 'ecmwf_aifs' in status['errors']
    assert current_run_dir(tmp_path) == run1
    assert not any(
        p.name.endswith('.partial') for p in (tmp_path / 'runs').iterdir()
    )

    interior = _build_native_forecast_dataset([t1], [0, 6, 12, 18])
    interior['temperature_2m'].to_numpy()[0, 2] = np.nan
    with pytest.raises(IncompleteRunError, match='lead 12 h'):
        download_model_run(
            interior,
            'ecmwf_aifs',
            DYNAMICAL_MODELS['ecmwf_aifs'],
            tmp_path / 'direct_out2',
            log=lambda _: None,
        )

    # Partial failure of one model still publishes the other ("partial").
    gfs = _build_native_forecast_dataset([t1], [0, 1, 2, 3])
    status_partial = sync_all_models(
        data_dir=tmp_path,
        models=['ecmwf_aifs', 'noaa_gfs'],
        open_dataset=lambda _c, ds_id: (
            partial if ds_id == 'ecmwf-aifs-single-forecast' else gfs
        ),
        log=lambda _: None,
    )
    assert status_partial['last_result'] == 'partial'
    assert status_partial['updated_models'] == ['noaa_gfs']
    run2 = current_run_dir(tmp_path)
    assert run2 is not None
    assert run2 != run1
    assert (run2 / 'ecmwf_aifs_temp.bin').exists()  # carried from run1
    assert (
        status_partial['models']['ecmwf_aifs']['init_time']
        == '2026-09-29T00:00:00'
    )


@pytest.mark.unit
def test_ensemble_selects_control_member_and_cli_status(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Ensemble control member (member 0) extraction and CLI --status."""
    t0 = np.datetime64('2026-09-29T00:00')
    ds = _build_native_forecast_dataset([t0], [0, 3, 6], members=True)
    ds['temperature_2m'].to_numpy()[:, :, 1:] = 99.0

    sync_all_models(
        data_dir=tmp_path,
        models=['ecmwf_ifs'],
        open_dataset=lambda _c, _i: ds,
        log=lambda _: None,
    )
    run_dir = current_run_dir(tmp_path)
    assert run_dir is not None
    temp = np.fromfile(run_dir / 'ecmwf_ifs_temp.bin', np.float16)
    assert np.allclose(temp.astype(float), 12.5)
    meta = json.loads((run_dir / RUN_METADATA_FILE).read_text(encoding='utf-8'))
    entry = meta['datasets']['ecmwf_ifs_ens_forecast_15_day_0_25_degree']
    assert entry['ensemble_member'] == 0

    rc = cli.main(['--data-dir', str(tmp_path), '--status'])
    assert rc == 0
    captured = json.loads(capsys.readouterr().out)
    assert captured['last_result'] == 'updated'
    assert 'ecmwf_ifs' in captured['models']

    missing_member = ds.copy()
    cfg = dict(DYNAMICAL_MODELS['ecmwf_ifs'], ensemble_member=7)
    with pytest.raises(ValueError, match='ensemble member 7'):
        download_model_run(
            missing_member,
            'ecmwf_ifs',
            cfg,
            tmp_path / 'bad',
            log=lambda _: None,
        )


@pytest.mark.unit
def test_hrrr_sync_on_native_grid(tmp_path: Path) -> None:
    """Bin HRRR 3 km CONUS planes onto viewer grid; outside stays NaN."""
    hrrr = _build_hrrr_dataset(np.datetime64('2026-09-29T00:00'), [0, 1, 2, 3])
    status = sync_all_models(
        data_dir=tmp_path,
        models=['noaa_hrrr'],
        open_dataset=lambda _c, _i: hrrr,
        log=lambda _: None,
    )
    assert status['last_result'] == 'updated'
    run_dir = current_run_dir(tmp_path)
    assert run_dir is not None
    meta = json.loads((run_dir / RUN_METADATA_FILE).read_text(encoding='utf-8'))
    assert meta['datasets']['noaa_hrrr_forecast_48_hour']['lead_hours'] == [
        0,
        3,
    ]

    temp = np.fromfile(run_dir / 'noaa_hrrr_temp.bin', np.float16).reshape(
        2, N_LAT, N_LON
    )
    precip = np.fromfile(run_dir / 'noaa_hrrr_precip.bin', np.float16).reshape(
        2, N_LAT, N_LON
    )
    i_us, j_us = _grid_index(38.0, -90.0)
    i_eu, j_eu = _grid_index(50.0, 10.0)
    assert float(temp[1, i_us, j_us]) == pytest.approx(20.0 - 9.0, abs=0.1)
    assert np.isnan(temp[1, i_eu, j_eu])
    assert float(precip[1, i_us, j_us]) == pytest.approx(2.0, abs=0.02)
    assert float(precip[0, i_us, j_us]) == 0.0
    assert np.isnan(precip[0, i_eu, j_eu])
    assert np.isnan(precip[1, i_eu, j_eu])


# ---------------------------------------------------------------------------
# NASA IMERG half-hourly analysis
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_latest_init_time_str_uses_utc_aligned_three_hour_bins() -> None:
    """The window ends at the last 3 h boundary fully covered by frames."""
    start = np.datetime64('2026-09-29T00:00')
    times = start + np.arange(42) * np.timedelta64(30, 'm')  # last 20:30
    ds = xr.Dataset(coords={'time': times.astype('datetime64[ns]')})
    assert latest_init_time_str(ds) == '2026-09-19T21:00:00'
    ds_short = xr.Dataset(coords={'time': times[:-1].astype('datetime64[ns]')})
    assert latest_init_time_str(ds_short) == '2026-09-19T18:00:00'


@pytest.mark.unit
def test_imerg_bins_average_all_half_hours_and_require_six_frames(
    tmp_path: Path,
) -> None:
    """Verify :30 rain gives 5 mm/h; incomplete bins/NaN cells give NaN."""
    start = np.datetime64('2026-09-29T00:00')
    imerg = _build_imerg_dataset(start, 13, lambda k: 10.0 if k % 2 else 0.0)
    imerg['precipitation_surface'].to_numpy()[2, 499, 1999] = np.nan
    status = sync_all_models(
        data_dir=tmp_path,
        models=['nasa_imerg'],
        open_dataset=lambda _c, _i: imerg,
        log=lambda _: None,
    )
    assert status['last_result'] == 'updated'
    run_dir = current_run_dir(tmp_path)
    assert run_dir is not None
    meta = json.loads((run_dir / RUN_METADATA_FILE).read_text(encoding='utf-8'))
    entry = meta['datasets']['nasa_imerg_analysis_early']
    assert entry['init_time'] == '2026-09-19T06:00:00'
    assert entry['lead_hours'] == list(range(0, MAX_LEAD_HOURS + 1, 3))
    planes = np.fromfile(run_dir / 'nasa_imerg_precip.bin', np.float16).reshape(
        81, N_LAT, N_LON
    )
    i, j = _grid_index(40.0, 20.0)
    assert float(planes[80, 100, 100]) == pytest.approx(5.0, abs=0.01)
    assert float(planes[79, 100, 100]) == pytest.approx(5.0, abs=0.01)
    assert np.isnan(planes[79, i, j])
    assert float(planes[80, i, j]) == pytest.approx(5.0, abs=0.01)
    assert np.isnan(planes[1:79]).all()
    assert float(planes[0, 100, 100]) == 0.0
    assert float(np.isnan(planes[80]).mean()) < 1e-5

    short = imerg.isel(time=[k for k in range(13) if k != 8])
    status2 = sync_all_models(
        data_dir=tmp_path / 'second',
        models=['nasa_imerg'],
        open_dataset=lambda _c, _i: short,
        log=lambda _: None,
    )
    assert status2['last_result'] == 'updated'
    run2 = current_run_dir(tmp_path / 'second')
    assert run2 is not None
    planes2 = np.fromfile(run2 / 'nasa_imerg_precip.bin', np.float16).reshape(
        81, N_LAT, N_LON
    )
    assert np.isnan(planes2[80]).all()
    assert float(planes2[79, 100, 100]) == pytest.approx(5.0, abs=0.01)


# ---------------------------------------------------------------------------
# NOAA CPC daily gauge analysis
# ---------------------------------------------------------------------------


def _install_cpc_upstream(
    monkeypatch: pytest.MonkeyPatch, staging: Path, years: Sequence[int]
) -> _CpcUpstream:
    upstream = _CpcUpstream(staging, years)
    monkeypatch.setattr(
        'openhydronet.multimet.utils.cpc.download_http_file', upstream.download
    )
    monkeypatch.setattr(
        'frontend.weather_fetcher.sync.check_http_url_exists',
        upstream.exists,
    )
    return upstream


@pytest.mark.unit
def test_cpc_window_stitches_years_refreshes_cache_and_keeps_oceans_nan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Year-boundary stitching, 12Z day ends, mm/day -> mm/h, cache refresh."""
    staging = tmp_path / 'psl'
    staging.mkdir()
    dec = [
        datetime.date(2025, 12, 20) + datetime.timedelta(days=k)
        for k in range(12)
    ]
    jan = [
        datetime.date(2026, 1, 1) + datetime.timedelta(days=k)
        for k in range(10)
    ]
    _write_psl_cpc_file(staging / 'precip.2025.nc', dec, dec)
    _write_psl_cpc_file(staging / 'precip.2026.nc', jan, jan[:5])
    upstream = _install_cpc_upstream(monkeypatch, staging, [2025, 2026])

    data_dir = tmp_path / 'data'
    cache_dir = tmp_path / 'cpc_cache'
    now = datetime.datetime(2026, 1, 8, 10, tzinfo=_UTC)
    status = sync_all_models(
        data_dir=data_dir,
        models=['noaa_cpc'],
        cpc_cache_dir=cache_dir,
        now=now,
        log=lambda _: None,
    )
    assert status['last_result'] == 'updated'
    assert status['sources'] == {
        'noaa_cpc': 'NOAA PSL (downloads.psl.noaa.gov)'
    }
    assert len(upstream.downloads) == 2
    assert (cache_dir / 'precip.2025.nc').exists()

    run_dir = current_run_dir(data_dir)
    assert run_dir is not None
    meta = json.loads((run_dir / RUN_METADATA_FILE).read_text(encoding='utf-8'))
    entry = meta['datasets']['noaa_cpc_unified_gauge_precip']
    assert entry['init_time'] == '2025-12-26T12:00:00'
    assert entry['lead_hours'] == list(range(0, 241, 24))
    assert entry['day_dates'][0] == '2025-12-27'
    assert entry['day_dates'][-1] == '2026-01-05'

    planes = np.fromfile(run_dir / 'noaa_cpc_precip.bin', np.float16).reshape(
        11, N_LAT, N_LON
    )
    i_land, j_land = _grid_index(40.0, 90.0)
    i_sea, j_sea = _grid_index(40.0, -90.0)
    assert float(planes[1, i_land, j_land]) == pytest.approx(
        27.0 / 24.0, abs=0.01
    )
    assert float(planes[5, i_land, j_land]) == pytest.approx(
        31.0 / 24.0, abs=0.01
    )
    assert float(planes[6, i_land, j_land]) == pytest.approx(
        1.0 / 24.0, abs=0.01
    )
    assert float(planes[10, i_land, j_land]) == pytest.approx(
        5.0 / 24.0, abs=0.01
    )
    assert float(planes[0, i_land, j_land]) == 0.0
    assert np.isnan(planes[:, i_sea, j_sea]).all()
    assert float(np.isnan(planes[1]).mean()) == pytest.approx(0.5, abs=0.01)

    # Fresh cache: nothing new upstream -> up to date, no download.
    status2 = sync_all_models(
        data_dir=data_dir,
        models=['noaa_cpc'],
        cpc_cache_dir=cache_dir,
        now=now,
        log=lambda _: None,
    )
    assert status2['last_result'] == 'up_to_date'
    assert len(upstream.downloads) == 2

    # Stale cache is downloaded again and moves window forward.
    _write_psl_cpc_file(staging / 'precip.2026.nc', jan, jan[:6])
    old = (now - datetime.timedelta(hours=10)).timestamp()
    for name in ('precip.2025.nc', 'precip.2026.nc'):
        os.utime(cache_dir / name, (old, old))
    status3 = sync_all_models(
        data_dir=data_dir,
        models=['noaa_cpc'],
        cpc_cache_dir=cache_dir,
        now=now,
        log=lambda _: None,
    )
    assert status3['last_result'] == 'updated'
    assert len(upstream.downloads) == 4
    assert status3['models']['noaa_cpc']['init_time'] == '2025-12-27T12:00:00'


@pytest.mark.unit
def test_cpc_falls_back_to_previous_year_until_new_file_is_published(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Early January: the new year's NetCDF does not exist upstream yet."""
    staging = tmp_path / 'psl'
    staging.mkdir()
    dec = [
        datetime.date(2025, 12, 20) + datetime.timedelta(days=k)
        for k in range(12)
    ]
    _write_psl_cpc_file(staging / 'precip.2025.nc', dec, dec)
    upstream = _install_cpc_upstream(monkeypatch, staging, [2025])

    logs: list[str] = []
    status = sync_all_models(
        data_dir=tmp_path / 'data',
        models=['noaa_cpc'],
        now=datetime.datetime(2026, 1, 2, 6, tzinfo=_UTC),
        log=logs.append,
    )
    assert status['last_result'] == 'updated'
    assert upstream.downloads == [
        'https://downloads.psl.noaa.gov/Datasets/cpc_global_precip/precip.2025.nc'
    ]
    assert any('not published yet' in line for line in logs)
    assert status['models']['noaa_cpc']['init_time'] == '2025-12-21T12:00:00'
    assert (tmp_path / 'data' / 'cpc_cache' / 'precip.2025.nc').exists()


# ---------------------------------------------------------------------------
# ECMWF Open Data HRES
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.skipif(
    importlib.util.find_spec('eccodes') is not None,
    reason='synthetic GRIB2 messages only decode through the raw parser',
)
def test_hres_open_data_extraction_with_synthetic_grib2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tp de-accumulation (m -> mm/h), K -> degC, Pa -> hPa on 721 x 1440."""
    for mod_name, mod in list(sys.modules.items()):
        if (
            mod_name == 'rasterio' or mod_name.startswith('rasterio.')
        ) and getattr(mod, '__spec__', None) is None:
            monkeypatch.delitem(sys.modules, mod_name, raising=False)
    now = datetime.datetime(2026, 9, 29, 15, tzinfo=_UTC)
    gcs = _FakeOpenDataGcs('20260929', '00z', MAX_LEAD_HOURS)
    assert _latest_hres_run_info(gcs, now=now) == (
        '20260929',
        '00z',
        '2026-09-29T00:00:00',
    )
    assert (
        _latest_hres_run_info(
            _FakeOpenDataGcs('20260920', '12z', MAX_LEAD_HOURS), now=now
        )
        is None
    )

    out_dir = tmp_path / 'stage'
    out_dir.mkdir()
    entry, err = _extract_hres_streams(
        'ecmwf_hres',
        DYNAMICAL_MODELS['ecmwf_hres'],
        out_dir,
        log=lambda _: None,
        fs=gcs,
        leads=[0, 3, 6, 144, 150],
        max_workers=2,
        now=now,
    )
    assert err is None
    assert entry is not None
    assert entry['init_time'] == '2026-09-29T00:00:00'
    assert entry['lead_hours'] == [0, 3, 6, 144, 150]
    assert entry['source'] == 'gs://ecmwf-open-data'
    precip = np.fromfile(out_dir / 'ecmwf_hres_precip.bin', np.float16).reshape(
        5, N_LAT, N_LON
    )
    np.testing.assert_allclose(
        precip[:, 100, 200].astype(float), [0.0, 1.0, 1.0, 1.0, 1.0], atol=0.01
    )
    temp = np.fromfile(out_dir / 'ecmwf_hres_temp.bin', np.float16)
    assert np.allclose(temp.astype(float), 20.0, atol=0.02)
    mslp = np.fromfile(out_dir / 'ecmwf_hres_mslp.bin', np.float16)
    assert np.allclose(mslp.astype(float) + MSLP_OFFSET_HPA, 1013.25, atol=0.1)
    v10 = np.fromfile(out_dir / 'ecmwf_hres_v10.bin', np.float16)
    assert np.allclose(v10.astype(float), -4.0)

    no_run = _FakeOpenDataGcs('20260920', '12z', MAX_LEAD_HOURS)
    entry_none, err_none = _extract_hres_streams(
        'ecmwf_hres',
        DYNAMICAL_MODELS['ecmwf_hres'],
        out_dir,
        log=lambda _: None,
        fs=no_run,
        leads=[0, 3],
        now=now,
    )
    assert entry_none is None
    assert isinstance(err_none, IncompleteRunError)


_GRIB2_SP_IEEE_HEADER = base64.b64decode(
    'R1JJQv//AAIAAAAAAD9fKgAAABUBAGIAAAQAAQfXAxcMAAAAAgAAAEgDAAAP16'
    'AAAAAABv///////////////////wAABaAAAALRAAAAAP////8Dk4cAAAAAADAA'
    'AAAAAcnDgAAehIAAHoSAAAAAACIEAAAAAAMAAP+AAAAAAQAAAAAB//////////'
    '////8AAAAMBQAP16AABAEAAAAGBv8AP16FBw=='
)
_SEC4_SURFACE_TYPE_BYTE_OFFSET = 109 + 22
_MSL_SURFACE_CODE = 101


@pytest.mark.unit
@pytest.mark.skipif(
    importlib.util.find_spec('eccodes') is not None,
    reason='tests rasterio and raw GRIB2 decode paths without eccodes',
)
def test_decode_grib2_message_distinguishes_msl_sp_and_wind() -> None:
    """Verify (3, 0) + surface 101 -> msl vs surface 1 -> sp on raw/GDAL."""
    shape = (N_LAT, N_LON)
    expected_msl = np.full(shape, 101325.0, dtype=np.float32)
    expected_sp = np.full(shape, 98500.0, dtype=np.float32)
    expected_u10 = np.full(shape, 4.5, dtype=np.float32)
    expected_v10 = np.full(shape, -2.5, dtype=np.float32)

    raw_msl = _grib2_message(expected_msl, 3, 0, surface_type=_MSL_SURFACE_CODE)
    np.testing.assert_array_equal(
        decode_grib2_message(raw_msl, shape, param='msl'), expected_msl
    )
    with pytest.raises(ValueError, match="expected 'sp', got 'msl'"):
        decode_grib2_message(raw_msl, shape, param='sp')

    raw_sp = _grib2_message(expected_sp, 3, 0, surface_type=1)
    np.testing.assert_array_equal(
        decode_grib2_message(raw_sp, shape, param='sp'), expected_sp
    )
    with pytest.raises(ValueError, match="expected 'msl', got 'sp'"):
        decode_grib2_message(raw_sp, shape, param='msl')

    raw_u10 = _grib2_message(expected_u10, 2, 2, 103)
    raw_v10 = _grib2_message(expected_v10, 2, 3, 103)
    np.testing.assert_array_equal(
        decode_grib2_message(raw_u10, shape, param='10u'), expected_u10
    )
    np.testing.assert_array_equal(
        decode_grib2_message(raw_v10, shape, param='10v'), expected_v10
    )
    with pytest.raises(ValueError, match="expected '10v', got '10u'"):
        decode_grib2_message(raw_u10, shape, param='10v')

    if importlib.util.find_spec('rasterio') is not None:
        payload = np.full(shape, 101325.0, dtype='>f4').tobytes() + b'7777'
        gdal_sp = _GRIB2_SP_IEEE_HEADER + payload
        np.testing.assert_array_equal(
            decode_grib2_message(gdal_sp, shape, param='sp'), expected_msl
        )
        with pytest.raises(ValueError, match="expected 'msl', got 'sp'"):
            decode_grib2_message(gdal_sp, shape, param='msl')

        hdr_msl = bytearray(_GRIB2_SP_IEEE_HEADER)
        hdr_msl[_SEC4_SURFACE_TYPE_BYTE_OFFSET] = _MSL_SURFACE_CODE
        gdal_msl = bytes(hdr_msl) + payload
        np.testing.assert_array_equal(
            decode_grib2_message(gdal_msl, shape, param='msl'), expected_msl
        )
        with pytest.raises(ValueError, match="expected 'sp', got 'msl'"):
            decode_grib2_message(gdal_msl, shape, param='sp')


# ---------------------------------------------------------------------------
# Run directory housekeeping, concurrency, security, and error isolation
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_prune_keeps_partial_dirs_and_swap_requires_existing_run(
    tmp_path: Path,
) -> None:
    """prune_old_runs never touches staging dirs; swap refuses missing runs."""
    runs = tmp_path / 'runs'
    for name in ('20260101T000000Z', '20260102T000000Z', '20260103T000000Z'):
        (runs / name).mkdir(parents=True)
    foreign = runs / f'20260104T000000Z.{os.getpid() + 1}.partial'
    foreign.mkdir()
    (foreign / 'noaa_gfs_precip.bin').write_bytes(b'x')

    with pytest.raises(FileNotFoundError):
        swap_current_symlink(tmp_path, 'does_not_exist')
    assert not os.path.lexists(tmp_path / 'current')

    swap_current_symlink(tmp_path, '20260103T000000Z')
    prune_old_runs(tmp_path, keep_previous=1)
    remaining = sorted(p.name for p in runs.iterdir())
    assert remaining == [
        '20260102T000000Z',
        '20260103T000000Z',
        foreign.name,
    ]
    assert current_run_dir(tmp_path) == (runs / '20260103T000000Z').resolve()


@pytest.mark.unit
def test_swap_current_symlink_rejects_path_traversal(tmp_path: Path) -> None:
    """Reject traversal names and escaping symlinks in swap_current_symlink."""
    runs = tmp_path / 'runs'
    runs.mkdir(parents=True)
    outside = tmp_path / 'outside'
    outside.mkdir()

    for bad_name in (
        '',
        '.',
        '..',
        '../outside',
        'sub/run',
        'sub\\run',
        '/etc',
        'foo..bar',
        'bad name',
    ):
        with pytest.raises(ValueError, match='Invalid run_name'):
            swap_current_symlink(tmp_path, bad_name)

    escaping = runs / 'escape_run'
    escaping.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match='resolves outside'):
        swap_current_symlink(tmp_path, 'escape_run')
    assert not os.path.lexists(tmp_path / 'current')


@pytest.mark.unit
def test_open_dynamical_catalog_enforces_https_and_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enforce https:// and bounded timeouts in open_dynamical_catalog."""
    for bad_url in (
        'http://stac.dynamical.org/catalog.json',
        'file:///etc/passwd',
        '/etc/passwd',
        'ftp://stac.dynamical.org/catalog.json',
        'https://',
        '',
    ):
        with pytest.raises(ValueError, match='https://'):
            open_dynamical_catalog(bad_url)

    for bad_timeout in (0.0, -5.0, float('nan'), float('inf'), True):
        with pytest.raises(ValueError, match='timeout'):
            open_dynamical_catalog(timeout=bad_timeout)

    seen_calls: list[tuple[str, float]] = []
    catalog_body = json.dumps(
        {
            'type': 'Catalog',
            'id': 'dynamical-org',
            'stac_version': '1.0.0',
            'description': 'test',
            'links': [
                {
                    'rel': 'self',
                    'href': 'https://stac.dynamical.org/catalog.json',
                },
                {
                    'rel': 'child',
                    'href': 'http://insecure.example.com/collection.json',
                    'id': 'insecure-child',
                },
            ],
        }
    )

    class _FakeResponse:
        def __init__(self, url: str, text: str):
            self.url = url
            self.text = text

        def raise_for_status(self) -> None:
            return None

    def fake_get(
        url: str, *, headers: dict[str, str], timeout: float
    ) -> _FakeResponse:
        del headers
        seen_calls.append((url, timeout))
        return _FakeResponse(url, catalog_body)

    pystac = pytest.importorskip('pystac')
    monkeypatch.setattr(requests, 'get', fake_get)
    cat = open_dynamical_catalog(
        'https://stac.dynamical.org/catalog.json', timeout=12.5
    )
    assert cat.id == 'dynamical-org'
    assert seen_calls == [('https://stac.dynamical.org/catalog.json', 12.5)]
    # Child links using non-HTTPS schemes are blocked by _TimeoutHttpsStacIO;
    # pystac wraps the ValueError inside STACError as __cause__.
    with pytest.raises(pystac.errors.STACError) as child_exc:
        cat.get_child('insecure-child')
    assert isinstance(child_exc.value.__cause__, ValueError)
    assert 'https://' in str(child_exc.value.__cause__)

    # HTTPS -> HTTP redirect downgrades are rejected.
    def downgrade_get(
        url: str, *, headers: dict[str, str], timeout: float
    ) -> _FakeResponse:
        del url, headers, timeout
        return _FakeResponse(
            'http://downgraded.example.com/cat.json', catalog_body
        )

    monkeypatch.setattr(requests, 'get', downgrade_get)
    with pytest.raises(ValueError, match='https://'):
        open_dynamical_catalog('https://stac.dynamical.org/catalog.json')


@pytest.mark.unit
def test_pid_is_alive_os_kill_fallback_without_proc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fall back to os.kill(pid, 0) when /proc is absent (non-Linux)."""
    real_is_dir = Path.is_dir

    def no_proc_is_dir(self: Path) -> bool:
        if self == Path('/proc'):
            return False
        return real_is_dir(self)

    monkeypatch.setattr(Path, 'is_dir', no_proc_is_dir)

    kill_calls: list[tuple[int, int]] = []

    def kill_alive(pid: int, sig: int) -> None:
        kill_calls.append((pid, sig))

    monkeypatch.setattr(os, 'kill', kill_alive)
    assert _pid_is_alive(0) is False
    assert _pid_is_alive(-5) is False
    assert kill_calls == []
    assert _pid_is_alive(os.getpid()) is True
    assert _pid_is_alive(os.getpid() + 12345) is True
    assert kill_calls == [(os.getpid() + 12345, 0)]

    def kill_dead(_pid: int, _sig: int) -> None:
        raise ProcessLookupError

    monkeypatch.setattr(os, 'kill', kill_dead)
    assert _pid_is_alive(os.getpid() + 12345) is False

    def kill_perm(_pid: int, _sig: int) -> None:
        raise PermissionError

    monkeypatch.setattr(os, 'kill', kill_perm)
    assert _pid_is_alive(os.getpid() + 12345) is True

    def kill_other(_pid: int, _sig: int) -> None:
        raise OSError('unsupported')

    monkeypatch.setattr(os, 'kill', kill_other)
    assert _pid_is_alive(os.getpid() + 12345) is None


def _dead_pid() -> int:
    proc = Path('/proc')
    pid = 4194303
    while proc.is_dir() and (proc / str(pid)).exists():
        pid -= 1
    return pid


@pytest.mark.unit
def test_busy_detection_and_stale_staging_cleanup(tmp_path: Path) -> None:
    """A live staging dir makes sync report busy; dead ones are removed."""
    runs = tmp_path / 'runs'
    live = runs / f'20260101T000000Z.{os.getpid()}.partial'
    live.mkdir(parents=True)
    ds = _build_native_forecast_dataset(
        [np.datetime64('2026-09-29T00:00')], [0, 6]
    )
    status = sync_all_models(
        data_dir=tmp_path,
        models=['ecmwf_aifs'],
        open_dataset=lambda _c, _i: ds,
        log=lambda _: None,
    )
    assert status['last_result'] == 'busy'
    assert live.is_dir()
    assert current_run_dir(tmp_path) is None
    assert cli.main(['--data-dir', str(tmp_path), '--status']) == 0
    live.rmdir()

    stale = runs / f'20260101T000000Z.{_dead_pid()}.partial'
    stale.mkdir()
    old = (
        datetime.datetime.now(_UTC) - datetime.timedelta(hours=30)
    ).timestamp()
    os.utime(stale, (old, old))
    status2 = sync_all_models(
        data_dir=tmp_path,
        models=['ecmwf_aifs'],
        open_dataset=lambda _c, _i: ds,
        log=lambda _: None,
    )
    assert status2['last_result'] == 'updated'
    assert not stale.exists()
    assert current_run_dir(tmp_path) is not None


@pytest.mark.unit
def test_sync_lock_blocks_concurrent_caller_before_planning(
    tmp_path: Path,
) -> None:
    """Lockfile is acquired BEFORE network planning, eliminating TOCTOU."""
    ds = _build_native_forecast_dataset(
        [np.datetime64('2026-09-29T00:00')], [0, 6]
    )
    in_planning = threading.Event()
    release_planning = threading.Event()
    caller1_result: dict[str, Any] = {}
    caller2_opened = False

    def slow_open_dataset(_cat: object, _ds_id: str) -> xr.Dataset:
        in_planning.set()
        assert release_planning.wait(timeout=10.0)
        return ds

    def run_caller1() -> None:
        caller1_result.update(
            sync_all_models(
                data_dir=tmp_path,
                models=['ecmwf_aifs'],
                open_dataset=slow_open_dataset,
                log=lambda _: None,
            )
        )

    worker = threading.Thread(target=run_caller1)
    worker.start()
    try:
        assert in_planning.wait(timeout=5.0)
        # No .partial directory exists yet, yet caller 2 must see busy!
        assert not any(
            p.name.endswith('.partial') for p in (tmp_path / 'runs').iterdir()
        )

        def caller2_opener(_cat: object, _ds_id: str) -> xr.Dataset:
            nonlocal caller2_opened
            caller2_opened = True
            return ds

        status2 = sync_all_models(
            data_dir=tmp_path,
            models=['ecmwf_aifs'],
            open_dataset=caller2_opener,
            log=lambda _: None,
        )
        assert status2['last_result'] == 'busy'
        assert caller2_opened is False
    finally:
        release_planning.set()
        worker.join(timeout=15.0)

    assert caller1_result['last_result'] == 'updated'
    assert not any(
        p.name.endswith('.partial') for p in (tmp_path / 'runs').iterdir()
    )


@pytest.mark.unit
def test_staging_dir_cleaned_up_on_unexpected_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unexpected exceptions during staging never leave .partial dirs behind."""
    ds = _build_native_forecast_dataset(
        [np.datetime64('2026-09-29T00:00')], [0, 6]
    )

    def boom(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError('simulated commit crash')

    monkeypatch.setattr(sync, '_commit_staged_run', boom)
    with pytest.raises(RuntimeError, match='simulated commit crash'):
        sync_all_models(
            data_dir=tmp_path,
            models=['ecmwf_aifs'],
            open_dataset=lambda _c, _i: ds,
            log=lambda _: None,
        )
    assert not any(
        p.name.endswith('.partial') for p in (tmp_path / 'runs').iterdir()
    )


def _assert_stac_catalog_failure_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cat_attempts = 0

    def failing_catalog(*_args: object, **_kwargs: object) -> None:
        nonlocal cat_attempts
        cat_attempts += 1
        raise TimeoutError('STAC catalog unreachable')

    monkeypatch.setattr(sync, 'open_dynamical_catalog', failing_catalog)
    staging = tmp_path / 'psl_case3'
    staging.mkdir()
    jan = [
        datetime.date(2026, 1, 1) + datetime.timedelta(days=k)
        for k in range(12)
    ]
    _write_psl_cpc_file(staging / 'precip.2026.nc', jan, jan)
    _install_cpc_upstream(monkeypatch, staging, [2026])
    status_cat = sync_all_models(
        data_dir=tmp_path,
        models=['ecmwf_aifs', 'noaa_gfs', 'noaa_cpc'],
        now=datetime.datetime(2026, 1, 15, 6, tzinfo=_UTC),
        log=lambda _: None,
    )
    assert cat_attempts == 1
    assert status_cat['last_result'] == 'partial'
    assert status_cat['updated_models'] == ['noaa_cpc']
    assert 'STAC catalog unreachable' in status_cat['errors']['ecmwf_aifs']
    assert 'STAC catalog unreachable' in status_cat['errors']['noaa_gfs']


@pytest.mark.unit
def test_per_model_error_isolation_and_dataset_closing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Planning and extraction errors are isolated; opened datasets close."""
    t0 = np.datetime64('2026-09-29T00:00')
    t1 = np.datetime64('2026-09-29T06:00')
    t2 = np.datetime64('2026-09-29T12:00')

    # Initial healthy run for both models.
    init_datasets = {
        'ecmwf-aifs-single-forecast': _build_native_forecast_dataset(
            [t0], [0, 6]
        ),
        'noaa-gfs-forecast': _build_native_forecast_dataset([t0], [0, 1, 2, 3]),
    }
    first = sync_all_models(
        data_dir=tmp_path,
        models=['ecmwf_aifs', 'noaa_gfs'],
        open_dataset=lambda _c, ds_id: init_datasets[ds_id],
        log=lambda _: None,
    )
    assert first['last_result'] == 'updated'

    # Case 1: planning failure in ecmwf_aifs must not abort noaa_gfs.
    closed_ids: list[str] = []

    def _track_close(ds: xr.Dataset, label: str) -> xr.Dataset:
        ds.set_close(lambda: closed_ids.append(label))
        return ds

    gfs_t1 = _track_close(
        _build_native_forecast_dataset([t0, t1], [0, 1, 2, 3]), 'gfs_t1'
    )

    def planning_fail_open(_cat: object, ds_id: str) -> xr.Dataset:
        if ds_id == 'ecmwf-aifs-single-forecast':
            raise TimeoutError('upstream timed out during planning')
        return gfs_t1

    status_plan = sync_all_models(
        data_dir=tmp_path,
        models=['ecmwf_aifs', 'noaa_gfs'],
        open_dataset=planning_fail_open,
        log=lambda _: None,
    )
    assert status_plan['last_result'] == 'partial'
    assert status_plan['updated_models'] == ['noaa_gfs']
    assert 'upstream timed out' in status_plan['errors']['ecmwf_aifs']
    assert (
        status_plan['models']['ecmwf_aifs']['init_time']
        == '2026-09-29T00:00:00'
    )
    assert (
        status_plan['models']['noaa_gfs']['init_time'] == '2026-09-29T06:00:00'
    )
    assert closed_ids == ['gfs_t1']

    # Case 2: extraction exception in ecmwf_aifs must not abort noaa_gfs.
    closed_ids.clear()
    aifs_t2 = _track_close(
        _build_native_forecast_dataset([t0, t2], [0, 6]), 'aifs_t2'
    )
    gfs_t2 = _track_close(
        _build_native_forecast_dataset([t0, t2], [0, 1, 2, 3]), 'gfs_t2'
    )

    def flaky_extract(
        *args: object,
        **kwargs: object,
    ) -> tuple[dict[str, Any] | None, IncompleteRunError | None]:
        model_key = args[1]
        out_dir = args[3]
        if model_key == 'ecmwf_aifs':
            assert isinstance(out_dir, Path)
            (out_dir / 'ecmwf_aifs_precip.bin').write_bytes(b'corrupt')
            raise OSError('connection reset mid-stream')
        return _extract_model_streams(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(sync, '_extract_model_streams', flaky_extract)
    status_ext = sync_all_models(
        data_dir=tmp_path,
        models=['ecmwf_aifs', 'noaa_gfs'],
        open_dataset=lambda _c, ds_id: (
            aifs_t2 if ds_id == 'ecmwf-aifs-single-forecast' else gfs_t2
        ),
        log=lambda _: None,
    )
    assert status_ext['last_result'] == 'partial'
    assert status_ext['updated_models'] == ['noaa_gfs']
    assert 'connection reset' in status_ext['errors']['ecmwf_aifs']
    assert (
        status_ext['models']['ecmwf_aifs']['init_time'] == '2026-09-29T00:00:00'
    )
    assert (
        status_ext['models']['noaa_gfs']['init_time'] == '2026-09-29T12:00:00'
    )
    assert set(closed_ids) == {'aifs_t2', 'gfs_t2'}
    run_dir = current_run_dir(tmp_path)
    assert run_dir is not None
    # Carried-forward ecmwf_aifs stream is intact (not the partial 7-byte file).
    assert (run_dir / 'ecmwf_aifs_precip.bin').stat().st_size > 100

    # Case 3: STAC catalog failure is cached once and isolated from noaa_cpc.
    _assert_stac_catalog_failure_isolation(tmp_path, monkeypatch)


@pytest.mark.unit
def test_swap_current_symlink_windows_compatibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Swap uses target_is_directory=True and unlinks the old link on nt."""
    (tmp_path / 'runs' / 'run1').mkdir(parents=True)
    (tmp_path / 'runs' / 'run2').mkdir(parents=True)

    calls: list[bool] = []
    real_symlink = os.symlink
    real_replace = os.replace

    def tracked_symlink(
        src: os.PathLike[str] | str,
        dst: os.PathLike[str] | str,
        *args: object,
        target_is_directory: bool = False,
        dir_fd: int | None = None,
    ) -> None:
        is_dir = bool(args[0]) if args else target_is_directory
        calls.append(is_dir)
        real_symlink(src, dst, target_is_directory=is_dir, dir_fd=dir_fd)

    def strict_windows_replace(
        src: os.PathLike[str] | str, dst: os.PathLike[str] | str
    ) -> None:
        if os.path.lexists(dst):
            raise PermissionError(
                '[WinError 5] Access is denied when replacing existing'
                ' directory symlink'
            )
        real_replace(src, dst)

    monkeypatch.setattr(os, 'symlink', tracked_symlink)
    monkeypatch.setattr(os, 'replace', strict_windows_replace)
    monkeypatch.setattr('frontend.weather_fetcher.sync.Path', type(tmp_path))
    monkeypatch.setattr(os, 'name', 'nt')

    link1 = swap_current_symlink(tmp_path, 'run1')
    assert link1.resolve() == (tmp_path / 'runs' / 'run1').resolve()
    assert calls == [True]
    link2 = swap_current_symlink(tmp_path, 'run2')
    assert link2.resolve() == (tmp_path / 'runs' / 'run2').resolve()
    assert calls == [True, True]


# ---------------------------------------------------------------------------
# Command-line interface
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_cli_requires_data_dir_and_maps_results_to_exit_codes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """No hidden default directory; partial/error results exit non-zero."""
    with pytest.raises(SystemExit) as exc:
        cli.main([])
    assert exc.value.code == 2

    assert cli.main(['--data-dir', str(tmp_path), '--status']) == 0
    assert json.loads(capsys.readouterr().out) == {}

    with pytest.raises(ValueError, match='Unsupported weather model'):
        cli.main(['--data-dir', str(tmp_path), '--models', 'graphcast'])

    seen: dict[str, Any] = {}

    def fake_sync(**kwargs: object) -> dict[str, Any]:
        seen.update(kwargs)
        return {'last_result': seen.pop('expected')}

    monkeypatch.setattr(cli, 'sync_all_models', fake_sync)
    for result, code in (
        ('updated', 0),
        ('up_to_date', 0),
        ('busy', 0),
        ('partial', 1),
        ('error', 1),
    ):
        seen['expected'] = result
        rc = cli.main(
            [
                '--data-dir',
                str(tmp_path),
                '--cpc-cache-dir',
                str(tmp_path / 'cpc'),
                '--models',
                'noaa_gfs,noaa_cpc',
                '--force',
            ]
        )
        assert rc == code, result
        assert seen['models'] == ['noaa_gfs', 'noaa_cpc']
        assert seen['force'] is True
        assert seen['cpc_cache_dir'] == str(tmp_path / 'cpc')
        assert seen['data_dir'] == tmp_path.resolve()
