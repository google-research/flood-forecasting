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

"""Unit, regression, and canary tests for frontend.weather_fetcher.

Fixtures write native `721 x 1440` float16 planes whose values are exact in
float16 (multiples of 0.125 below 256) and vary by row, column and plane, so
every assertion below compares against an independently computed value.
"""

from __future__ import annotations

import ast
import concurrent.futures
import gc
import importlib.util
import itertools
import json
import math
import mmap
import os
import threading
import types
import urllib.request
import weakref
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import frontend.weather_fetcher as wf
from frontend.tests.conftest import make_symlink
from frontend.weather_fetcher.config import (
    DYNAMICAL_MODELS,
    MSLP_OFFSET_HPA,
    N_LAT,
    N_LON,
    RUN_METADATA_FILE,
    STAC_CATALOG_URL,
    SUPPORTED_MODELS,
    SUPPORTED_VARIABLES,
    SYNC_STATUS_FILE,
    from_stored_units,
    to_stored_units,
)
from frontend.weather_fetcher.fetcher import (
    GRID_LATS,
    GRID_LONS,
    WeatherDataFetcher,
    bilinear_sample_grid,
    clear_accum_grid_cache,
    close_unreferenced_mmaps,
    compute_accumulated_precip_grid,
    compute_wind_speed_and_direction,
    extract_accumulation_series,
    extract_point_value,
    fetch_point_timeseries,
    fetch_wind_grid,
    file_step_for_lead,
    geojson_polygon_to_shapely,
    get_model_data_info_from_streams,
    grid_indices,
    mean_rate_grid,
    rate_file_steps,
    sample_stream_grid,
    scan_streams,
)
from frontend.weather_fetcher.sync import swap_current_symlink

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

ROWS = np.arange(N_LAT, dtype=np.int64)[:, None]
COLS = np.arange(N_LON, dtype=np.int64)[None, :]

# Probe location: lat 40.42 -> row 198 (40.5 N), lon -86.92 -> col 372 (87.0 W).
PROBE_LAT, PROBE_LON = 40.42, -86.92
PROBE_ROW, PROBE_COL = 198, 372

# noaa_gefs catchment fixture: 10 mm/h in a 2 x 2 block of cells, dry elsewhere.
RAIN_ROWS = (197, 198)  # 40.75 N, 40.5 N
RAIN_COLS = (373, 374)  # 86.75 W, 86.5 W
RAIN_MMH = 10.0

# noaa_hrrr fixture: finite only inside a CONUS-like box, NaN elsewhere.
HRRR_ROWS = (160, 260)  # 50 N .. 25 N
HRRR_COLS = (220, 460)  # 125 W .. 65 W
HRRR_RATE, HRRR_TEMP, HRRR_U, HRRR_V, HRRR_MSLP = 2.0, 15.0, 3.0, 4.0, 5.0

INIT_TIME = '2026-09-29T00:00:00'


def _lat_of_row(row: int) -> float:
    return 90.0 - 0.25 * row


def _lon_of_col(col: int) -> float:
    return -180.0 + 0.25 * col


def _precip_plane(i: int) -> np.ndarray:
    """Interval-mean rain rate of plane `i` (mm/h); plane 0 is zero."""
    if i == 0:
        return np.zeros((N_LAT, N_LON), dtype=np.float16)
    return (0.125 * ((ROWS + COLS + i) % 8)).astype(np.float16)


def _temp_plane(i: int) -> np.ndarray:
    return (10.0 + 0.25 * (ROWS % 16) + 0.125 * (COLS % 8) + 0.5 * i).astype(
        np.float16
    )


def _mslp_plane(i: int) -> np.ndarray:
    """Return stored MSLP (hPa minus the 1000 hPa offset)."""
    return (0.25 * ((ROWS + 2 * COLS) % 40) - 5.0 + 0.125 * i).astype(
        np.float16
    )


def _u10_plane() -> np.ndarray:
    return (0.5 * ((ROWS + COLS) % 16) - 4.0).astype(np.float16)


def _v10_plane() -> np.ndarray:
    return (0.25 * ((ROWS - COLS) % 16) - 2.0).astype(np.float16)


def _expected_precip(i: int, row: int, col: int) -> float:
    return 0.0 if i == 0 else 0.125 * ((row + col + i) % 8)


def _expected_temp(i: int, row: int, col: int) -> float:
    return 10.0 + 0.25 * (row % 16) + 0.125 * (col % 8) + 0.5 * i


def _expected_pressure(i: int, row: int, col: int) -> float:
    return 0.25 * ((row + 2 * col) % 40) - 5.0 + 0.125 * i + MSLP_OFFSET_HPA


def _expected_u10(row: int, col: int) -> float:
    return 0.5 * ((row + col) % 16) - 4.0


def _expected_v10(row: int, col: int) -> float:
    return 0.25 * ((row - col) % 16) - 2.0


def _gefs_precip_plane(i: int) -> np.ndarray:
    plane = np.zeros((N_LAT, N_LON), dtype=np.float16)
    if i > 0:
        r0, r1 = RAIN_ROWS
        c0, c1 = RAIN_COLS
        plane[r0 : r1 + 1, c0 : c1 + 1] = RAIN_MMH
    return plane


def _gefs_temp_plane() -> np.ndarray:
    return np.broadcast_to(20.0 + 0.125 * (ROWS % 4), (N_LAT, N_LON)).astype(
        np.float16
    )


def _hrrr_plane(value: float, i: int, *, is_precip: bool) -> np.ndarray:
    plane = np.full((N_LAT, N_LON), np.nan, dtype=np.float16)
    fill = 0.0 if (is_precip and i == 0) else value
    plane[HRRR_ROWS[0] : HRRR_ROWS[1], HRRR_COLS[0] : HRRR_COLS[1]] = fill
    return plane


def _write_stream(
    run_dir: Path, stream_id: str, planes: Sequence[np.ndarray]
) -> None:
    with (run_dir / f'{stream_id}.bin').open('wb') as f_out:
        for plane in planes:
            f_out.write(np.ascontiguousarray(plane, dtype=np.float16).tobytes())


def _write_meta(
    run_dir: Path, datasets: dict[str, dict[str, Any]], downloaded: str
) -> None:
    meta = {
        'status': 'HEALTHY',
        'source': 'test',
        'last_updated_utc': downloaded,
        'datasets': datasets,
    }
    (run_dir / RUN_METADATA_FILE).write_text(
        json.dumps(meta, indent=2), encoding='utf-8'
    )


def _dataset_entry(
    model: str,
    init_time: str,
    leads: Sequence[int],
    streams: Sequence[str],
    downloaded: str,
) -> dict[str, Any]:
    return {
        'model': model,
        'init_time': init_time,
        'lead_steps': len(leads),
        'lead_hours': list(leads),
        'streams': list(streams),
        'downloaded_utc': downloaded,
        'mslp_offset_hpa': MSLP_OFFSET_HPA,
    }


def _write_run(
    root: Path,
    run_name: str,
    model_specs: Mapping[
        str, tuple[str, Sequence[int], Mapping[str, Sequence[np.ndarray]]]
    ],
    *,
    init_time: str = INIT_TIME,
    downloaded: str = '2026-09-29T03:00:00Z',
) -> Path:
    """Write one synthetic run directory and point ``current`` to it."""
    run_dir = root / 'runs' / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    datasets: dict[str, dict[str, Any]] = {}
    for model, (dataset_key, leads, stream_planes) in model_specs.items():
        for suffix, planes in stream_planes.items():
            assert len(planes) == len(leads)
            _write_stream(run_dir, f'{model}_{suffix}', planes)
        datasets[dataset_key] = _dataset_entry(
            model, init_time, leads, tuple(stream_planes), downloaded
        )
    _write_meta(run_dir, datasets, downloaded)
    swap_current_symlink(root, run_name)
    return run_dir


def _standard_streams(n: int) -> dict[str, list[np.ndarray]]:
    return {
        'precip': [_precip_plane(i) for i in range(n)],
        'temp': [_temp_plane(i) for i in range(n)],
        'mslp': [_mslp_plane(i) for i in range(n)],
        'u10': [_u10_plane() for _ in range(n)],
        'v10': [_v10_plane() for _ in range(n)],
    }


def _write_main_run(root: Path, run_name: str = '20260929T000000Z') -> Path:
    """Write a run with 3-hourly, 6-hourly, and precip/temp-only models."""
    ifs_leads = list(range(0, 25, 3))
    aifs_leads = list(range(0, 25, 6))
    gefs_leads = list(range(0, 25, 3))
    return _write_run(
        root,
        run_name,
        {
            'ecmwf_ifs': (
                'ecmwf_ifs_ens_forecast_15_day_0_25_degree',
                ifs_leads,
                _standard_streams(len(ifs_leads)),
            ),
            'ecmwf_aifs': (
                'ecmwf_aifs_single_forecast',
                aifs_leads,
                _standard_streams(len(aifs_leads)),
            ),
            'noaa_gefs': (
                'noaa_gefs_forecast_35_day',
                gefs_leads,
                {
                    'precip': [
                        _gefs_precip_plane(i) for i in range(len(gefs_leads))
                    ],
                    'temp': [_gefs_temp_plane() for _ in gefs_leads],
                },
            ),
        },
    )


def _write_hrrr_run(root: Path) -> Path:
    leads = [0, 3, 6]
    return _write_run(
        root,
        '20260929T000000Z',
        {
            'noaa_hrrr': (
                'noaa_hrrr_forecast_48_hour',
                leads,
                {
                    'precip': [
                        _hrrr_plane(HRRR_RATE, i, is_precip=True)
                        for i in range(3)
                    ],
                    'temp': [
                        _hrrr_plane(HRRR_TEMP, i, is_precip=False)
                        for i in range(3)
                    ],
                    'mslp': [
                        _hrrr_plane(HRRR_MSLP, i, is_precip=False)
                        for i in range(3)
                    ],
                    'u10': [
                        _hrrr_plane(HRRR_U, i, is_precip=False)
                        for i in range(3)
                    ],
                    'v10': [
                        _hrrr_plane(HRRR_V, i, is_precip=False)
                        for i in range(3)
                    ],
                },
            )
        },
        downloaded='2026-09-29T02:00:00Z',
    )


def _write_small_run(
    root: Path,
    run_name: str,
    init_time: str,
    rain_mmh: float,
    temp_c: float = 18.5,
) -> Path:
    """Write a two-plane (0 h, 3 h) ecmwf_aifs run used by reload tests."""
    zero = np.zeros((N_LAT, N_LON), dtype=np.float16)
    return _write_run(
        root,
        run_name,
        {
            'ecmwf_aifs': (
                'ecmwf_aifs_single_forecast',
                [0, 3],
                {
                    'precip': [
                        zero,
                        np.full((N_LAT, N_LON), rain_mmh, np.float16),
                    ],
                    'temp': [np.full((N_LAT, N_LON), temp_c, np.float16)] * 2,
                    'u10': [np.full((N_LAT, N_LON), 6.0, np.float16)] * 2,
                    'v10': [np.full((N_LAT, N_LON), 8.0, np.float16)] * 2,
                },
            )
        },
        init_time=init_time,
        downloaded=f'{init_time}Z',
    )


def _box(
    min_lon: float, min_lat: float, max_lon: float, max_lat: float
) -> list[list[list[float]]]:
    return [
        [
            [min_lon, min_lat],
            [max_lon, min_lat],
            [max_lon, max_lat],
            [min_lon, max_lat],
            [min_lon, min_lat],
        ]
    ]


def _feature(
    geometry: dict[str, Any] | None,
    feature_id: object = 'basin',
    area_km2: object = None,
) -> dict[str, Any]:
    props: dict[str, Any] = {}
    if area_km2 is not None:
        props['area_km2'] = area_km2
    feature: dict[str, Any] = {'properties': props, 'geometry': geometry}
    if feature_id is not None:
        feature['id'] = feature_id
    return feature


def _cos(row: int) -> float:
    return math.cos(math.radians(_lat_of_row(row)))


@pytest.fixture(scope='module')
def main_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create a module-scoped root directory with the main synthetic run."""
    root = tmp_path_factory.mktemp('weather_main')
    _write_main_run(root)
    return root


@pytest.fixture(scope='module')
def main_fetcher(main_root: Path) -> Iterator[WeatherDataFetcher]:
    """Yield a WeatherDataFetcher opened on the main synthetic run."""
    with WeatherDataFetcher(main_root) as fetcher:
        yield fetcher


@pytest.fixture
def hrrr_fetcher(tmp_path: Path) -> Iterator[WeatherDataFetcher]:
    """Yield a WeatherDataFetcher opened on a synthetic HRRR run."""
    _write_hrrr_run(tmp_path)
    with WeatherDataFetcher(tmp_path) as fetcher:
        yield fetcher


@pytest.mark.unit
def test_no_silent_except_and_zero_ui_rendering_in_weather_fetcher() -> None:
    """Verifies zero bare/silent except blocks and zero UI rendering code."""
    pkg_dir = Path(wf.__file__).resolve().parent
    py_files = sorted(pkg_dir.glob('*.py'))
    assert {p.name for p in py_files} >= {
        '__init__.py',
        'cli.py',
        'config.py',
        'fetcher.py',
        'sync.py',
    }
    assert 'grib2.py' not in {p.name for p in py_files}
    forbidden_ui_tokens = (
        'make_png_bytes',
        'encode_rgba_png',
        'encode_indexed_png',
        'colorize_rgba',
        'colorize_indexed',
        'render_colorbar_lut_png',
        'tile_coordinates',
        'frame_coordinates',
    )
    for py_file in py_files:
        source = py_file.read_text(encoding='utf-8')
        tree = ast.parse(source, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                assert node.type is not None, (
                    f'Found bare except: in {py_file.name}:{node.lineno}'
                )
                is_pass = len(node.body) == 1 and isinstance(
                    node.body[0], ast.Pass
                )
                assert not is_pass, (
                    f'Found silent except/pass in {py_file.name}:{node.lineno}'
                )
        for token in forbidden_ui_tokens:
            assert token not in source, (
                f'Found forbidden UI rendering symbol {token!r} in'
                f' {py_file.name}'
            )


@pytest.mark.unit
def test_package_exports_resolve_and_grid_coords_read_only() -> None:
    """Verify every name in __all__ resolves, removed API gone, grids RO."""
    assert len(wf.__all__) == len(set(wf.__all__))
    for name in wf.__all__:
        assert hasattr(wf, name), name
    for removed in (
        'GLOBAL_VARS',
        'WeatherSource',
        'WEATHER_SOURCES',
        'geometry_points',
        'get_weather_source',
        'list_weather_sources',
        'parse_zarr_metadata_time_extent',
        'extract_point_probe',
        'extract_catchment_weather_summary',
    ):
        assert not hasattr(wf, removed), removed
    assert GRID_LATS.flags.writeable is False
    assert GRID_LONS.flags.writeable is False


@pytest.mark.unit
def test_config_catalog_and_unit_conversions() -> None:
    """Tests model catalog, variable catalog, and physical unit conversions."""
    expected_models = (
        'ecmwf_hres',
        'ecmwf_ifs',
        'ecmwf_aifs',
        'noaa_gfs',
        'noaa_gefs',
        'noaa_hrrr',
        'nasa_imerg',
        'noaa_cpc',
    )
    assert tuple(SUPPORTED_MODELS) == expected_models
    for model_key in expected_models:
        assert model_key in DYNAMICAL_MODELS
    assert 'graphcast' not in SUPPORTED_MODELS
    for var_key in (
        'precipitation',
        'accumulated_precip',
        'temperature',
        'wind',
        'pressure',
    ):
        assert var_key in SUPPORTED_VARIABLES

    precip_stored = to_stored_units('precip', np.array([2.0 / 3600.0, -0.5]))
    np.testing.assert_allclose(
        precip_stored.astype(float), [2.0, 0.0], rtol=1e-3
    )
    mslp_stored = to_stored_units('mslp', np.array([101325.0]))
    np.testing.assert_allclose(
        from_stored_units('mslp', mslp_stored), [1013.25], rtol=1e-3
    )
    temp_k = to_stored_units('temp', np.array([273.15, 293.15]))
    np.testing.assert_allclose(temp_k.astype(float), [0.0, 20.0], atol=0.05)


@pytest.mark.unit
def test_file_step_for_lead_exact_for_state_variables() -> None:
    """State variables map only to exactly stored leads; rates to intervals."""
    info = {'lead_hours': [0, 6, 12], 'archived_run': True}
    assert file_step_for_lead(info, 0, is_rate=False) == 0
    assert file_step_for_lead(info, 3, is_rate=False) is None
    assert file_step_for_lead(info, 6, is_rate=False) == 1
    assert file_step_for_lead(info, 12, is_rate=False) == 2
    assert file_step_for_lead(info, 13, is_rate=False) is None
    assert file_step_for_lead(info, -3, is_rate=False) is None
    assert file_step_for_lead(info, float('nan'), is_rate=False) is None
    assert file_step_for_lead(info, np.True_, is_rate=False) is None
    assert file_step_for_lead(info, np.False_, is_rate=False) is None
    assert file_step_for_lead(info, 0, is_rate=True) == 1
    assert file_step_for_lead(info, 3, is_rate=True) == 1
    assert file_step_for_lead(info, 6, is_rate=True) == 1
    assert file_step_for_lead(info, 7, is_rate=True) == 2
    assert file_step_for_lead(info, 12, is_rate=True) == 2
    assert file_step_for_lead(info, 13, is_rate=True) is None


@pytest.mark.unit
@pytest.mark.parametrize(
    ('leads', 'lead_h', 'expected'),
    [
        ([*range(121), 123, 126], 51, [49, 50, 51]),
        ([*range(121), 123, 126], 0, [1]),
        ([*range(121), 123, 126], 2, [2]),
        ([*range(121), 123, 126], 3, [1, 2, 3]),
        ([*range(121), 123, 126], 123, [121]),
        ([*range(121), 123, 126], 129, []),
        ([0, 6, 12, 18], 0, [1]),
        ([0, 6, 12, 18], 3, [1]),
        ([0, 6, 12, 18], 7.0, [2]),  # ecmwf_aifs: (6, 12], not (0, 6]
        ([0, 6, 12, 18], 9, [2]),
        ([0, 6, 12, 18], 21, []),
        ([0, 3, 6, 9], 4.5, [2]),  # non-3h-multiple stays in (3, 6]
        ([0, 24, 48], 25.0, [2]),  # noaa_cpc: (24, 48], not (0, 24]
        (
            [*range(0, 145, 3), 150, 156],
            145.0,
            [49],  # ecmwf_hres: (144, 150], not (141, 144]
        ),
        ([0, 2, 3, 6], 3.0, [1, 2]),  # non-uniform partition of (0, 3]
        ([0, 1, 4, 6], 6.0, [3]),  # no partition of (3, 6] -> single interval
    ],
)
def test_rate_file_steps_interval_coverage(
    leads: list[int], lead_h: float, expected: list[int]
) -> None:
    """Verify rate_file_steps across uniform, coarse, and sub-3h schedules."""
    info = {'lead_hours': leads, 'archived_run': True}
    assert rate_file_steps(info, lead_h) == expected


@pytest.mark.unit
def test_mean_rate_grid_and_point_are_duration_weighted() -> None:
    """Non-uniform sub-3h intervals use duration-weighted mean, not simple."""
    # Interval (0, 2] has 3 mm/h (6 mm) and (2, 3] has 6 mm/h (6 mm) -> 4 mm/h.
    planes = np.stack(
        [
            np.zeros((N_LAT, N_LON), dtype=np.float16),
            np.full((N_LAT, N_LON), 3.0, dtype=np.float16),
            np.full((N_LAT, N_LON), 6.0, dtype=np.float16),
        ],
        axis=0,
    )
    arrays = {'noaa_gfs_precip': planes}
    stream_info = {
        'noaa_gfs_precip': {
            'lead_hours': [0, 2, 3],
            'archived_run': True,
            'offset': 0.0,
        }
    }
    steps = rate_file_steps(stream_info['noaa_gfs_precip'], 3.0)
    assert steps == [1, 2]
    grid = mean_rate_grid(
        arrays,
        stream_info,
        'noaa_gfs_precip',
        steps,
        np.array([0.0]),
        np.array([0.0]),
    )
    assert pytest.approx(float(grid[0, 0]), abs=1e-5) == 4.0
    pt = extract_point_value(
        arrays, stream_info, 'noaa_gfs', 'precipitation', 3.0, 0.0, 0.0
    )
    assert pytest.approx(pt, abs=1e-5) == 4.0


@pytest.mark.unit
def test_grid_indices_rounding_wrap_and_validation() -> None:
    """Half-cell positions round up, longitudes wrap, bad coordinates raise."""
    rows, cols = grid_indices(
        np.array([90.0, 89.875, 40.42, -90.0]),
        np.array([-180.0, -179.875, 179.875, 360.0]),
    )
    assert rows.tolist() == [0, 1, PROBE_ROW, N_LAT - 1]
    assert cols.tolist() == [0, 1, 0, 720]
    for bad_lat, bad_lon in ((90.5, 0.0), (0.0, -181.0), (np.nan, 0.0)):
        with pytest.raises(ValueError, match='must be finite'):
            grid_indices(np.array([bad_lat]), np.array([bad_lon]))


@pytest.mark.unit
def test_bilinear_interpolation_reproduces_linear_fields() -> None:
    """A bilinear field is reproduced exactly at arbitrary points."""
    lats = np.linspace(90.0, -90.0, N_LAT, dtype=np.float64)
    lons = np.linspace(-180.0, 179.75, N_LON, dtype=np.float64)
    plane = (lats[:, None] * 0.5 + lons[None, :] * 0.1).astype(np.float32)
    target_lats = np.array([45.125, 0.0, -33.875, 90.0, -90.0])
    target_lons = np.array([-86.875, 0.125, 151.125, 10.3])
    sampled = bilinear_sample_grid(plane, target_lats, target_lons)
    expected = target_lats[:, None] * 0.5 + target_lons[None, :] * 0.1
    np.testing.assert_allclose(sampled, expected, atol=1e-3)


@pytest.mark.unit
def test_bilinear_interpolation_wraps_antimeridian_and_masks_nan() -> None:
    """Longitudes wrap at 180 and NaN neighbours never leak into samples."""
    plane = np.zeros((N_LAT, N_LON), dtype=np.float32)
    plane[:, N_LON - 1] = 5.0
    plane[:, 0] = 7.0
    wrapped = bilinear_sample_grid(plane, np.array([10.0]), np.array([179.875]))
    assert pytest.approx(float(wrapped[0, 0]), abs=1e-6) == 6.0

    plane[10, 10] = np.nan
    lat10 = _lat_of_row(10)
    at_nan_node = bilinear_sample_grid(
        plane, np.array([lat10]), np.array([_lon_of_col(10)])
    )
    assert np.isnan(at_nan_node[0, 0])
    half_nan = bilinear_sample_grid(
        plane, np.array([lat10]), np.array([_lon_of_col(10) + 0.125])
    )
    assert np.isnan(half_nan[0, 0])  # only 50% of the weight is finite
    mostly_valid = bilinear_sample_grid(
        plane, np.array([lat10]), np.array([_lon_of_col(10) + 0.225])
    )
    assert pytest.approx(float(mostly_valid[0, 0]), abs=1e-6) == 0.0
    with pytest.raises(ValueError, match='Latitudes'):
        bilinear_sample_grid(plane, np.array([91.0]), np.array([0.0]))


@pytest.mark.unit
def test_wind_speed_and_direction_convention_and_calm_nan() -> None:
    """Direction is 'blowing from' in [0, 360), and NaN for calm/nonfinite."""
    speed, direction = compute_wind_speed_and_direction(
        np.array([0.0, -1.0, 0.0, 1.0, 6.0, 0.0, -0.0, np.nan, np.inf]),
        np.array([-1.0, 0.0, 1.0, 0.0, 8.0, 0.0, -0.0, 1.0, np.nan]),
    )
    np.testing.assert_allclose(speed[:7], [1.0, 1.0, 1.0, 1.0, 10.0, 0.0, 0.0])
    np.testing.assert_allclose(
        direction[:5], [0.0, 90.0, 180.0, 270.0, 216.8699], atol=1e-3
    )
    assert np.all(np.isnan(direction[5:]))
    assert np.all(np.isnan(speed[7:]))


@pytest.mark.unit
def test_calm_wind_and_wrap_rounding_in_point_timeseries() -> None:
    """Calm wind emits None direction; near-360 direction wraps to 0."""
    # Step 0: calm (0, 0). Step 1: ~359.9 deg -> rounds to 0 deg.
    u_planes = np.stack(
        [
            np.zeros((N_LAT, N_LON), dtype=np.float16),
            np.full((N_LAT, N_LON), 0.01, dtype=np.float16),
        ],
        axis=0,
    )
    v_planes = np.stack(
        [
            np.zeros((N_LAT, N_LON), dtype=np.float16),
            np.full((N_LAT, N_LON), -10.0, dtype=np.float16),
        ],
        axis=0,
    )
    p_planes = np.zeros((2, N_LAT, N_LON), dtype=np.float16)
    base = {
        'model': 'ecmwf_ifs',
        'lead_hours': [0, 3],
        'archived_run': True,
        'init_time': f'{INIT_TIME}Z',
        'offset': 0.0,
    }
    arrays = {
        'ecmwf_ifs_precip': p_planes,
        'ecmwf_ifs_u10': u_planes,
        'ecmwf_ifs_v10': v_planes,
    }
    info = {sid: dict(base) for sid in arrays}
    probe = fetch_point_timeseries(
        arrays, info, 0.0, 0.0, models=['ecmwf_ifs', 'ecmwf_ifs']
    )
    assert list(probe['models']) == ['ecmwf_ifs']
    curves = probe['models']['ecmwf_ifs']
    assert curves['wind_speed_mps'][0] == 0.0
    assert curves['wind_direction_deg'][0] is None
    assert curves['wind_speed_mps'][1] == 10.0
    assert curves['wind_direction_deg'][1] == 0


@pytest.mark.unit
def test_fetcher_requires_explicit_data_dir_and_rejects_unsynced_models(
    tmp_path: Path,
) -> None:
    """Verifies the explicit data_dir requirement and no synthetic fallbacks."""
    with pytest.raises(ValueError, match='explicit data_dir'):
        WeatherDataFetcher(None)  # type: ignore[arg-type]
    with pytest.raises(
        ValueError, match=r'data_dir.*non-empty|explicit data_dir'
    ):
        WeatherDataFetcher('')

    with WeatherDataFetcher(tmp_path) as empty_fetcher:
        info = empty_fetcher.get_model_info('ecmwf_aifs')
        assert info['data_source'] == 'unavailable'
        assert info['real_variables'] == []
        assert info['stored_lead_hours'] is None
        with pytest.raises(FileNotFoundError):
            empty_fetcher.fetch_forecast_grid('ecmwf_aifs', 'precipitation', 0)
        with pytest.raises(FileNotFoundError):
            empty_fetcher.fetch_wind_grid('ecmwf_aifs', step_idx=1)
        with pytest.raises(FileNotFoundError):
            empty_fetcher.fetch_point_timeseries(40.0, -86.0)
        with pytest.raises(FileNotFoundError):
            empty_fetcher.fetch_point_timeseries(
                40.0, -86.0, models=['noaa_gfs']
            )
        with pytest.raises(FileNotFoundError):
            empty_fetcher.fetch_catchment_summary(
                _feature(
                    {
                        'type': 'Polygon',
                        'coordinates': _box(-87, 40, -86, 41),
                    }
                ),
                step_idx=0,
                model_key='ecmwf_aifs',
            )
        with pytest.raises(FileNotFoundError, match='no synced data'):
            empty_fetcher.to_xarray('ecmwf_aifs')
        status = empty_fetcher.get_sync_status()
        assert status['sync_status_found'] is False
        assert status['auto_update'] is False
        assert status['message'] == 'No synchronization has run yet.'
        assert status['check_interval_minutes'] is None
        with pytest.raises(ValueError, match='Unknown weather model'):
            empty_fetcher.get_model_info('graphcast')


@pytest.mark.unit
def test_scan_streams_rejects_corrupt_files_and_inconsistent_metadata(
    tmp_path: Path,
) -> None:
    """Truncated, empty, undescribed, and mislabelled streams raise."""
    plane_bytes = N_LAT * N_LON * 2
    assert scan_streams(tmp_path / 'missing') == ({}, {}, {})
    assert scan_streams(tmp_path) == ({}, {}, {})

    run_dir = tmp_path / 'run'
    run_dir.mkdir()
    zero = np.zeros((N_LAT, N_LON), dtype=np.float16)
    _write_stream(run_dir, 'noaa_gfs_precip', [zero, zero])
    with pytest.raises(FileNotFoundError, match=RUN_METADATA_FILE):
        scan_streams(run_dir)

    entry = _dataset_entry(
        'noaa_gfs', INIT_TIME, [0, 3], ('precip',), '2026-09-29T03:00:00Z'
    )
    _write_meta(run_dir, {'noaa_gfs_forecast': entry}, '2026-09-29T03:00:00Z')
    handles, infos, arrays = scan_streams(run_dir)
    assert isinstance(infos['noaa_gfs_precip']['lead_hours'], tuple)
    assert infos['noaa_gfs_precip']['lead_hours'] == (0, 3)
    assert infos['noaa_gfs_precip']['size_bytes'] == 2 * plane_bytes
    assert infos['noaa_gfs_precip']['ino'] > 0
    assert arrays['noaa_gfs_precip'].shape == (2, N_LAT, N_LON)
    del arrays
    assert close_unreferenced_mmaps(handles) == 1

    bad_entries = [
        ({**entry, 'lead_hours': [0, 3, 6], 'lead_steps': 3}, 'lists 3 lead'),
        ({**entry, 'lead_hours': [3, 0]}, 'strictly increasing'),
        ({**entry, 'lead_hours': [0, 2000]}, 'strictly increasing'),
        ({**entry, 'mslp_offset_hpa': float('nan')}, 'mslp_offset_hpa'),
        ({**entry, 'mslp_offset_hpa': float('inf')}, 'mslp_offset_hpa'),
        ({**entry, 'model': 'noaa_gefs'}, 'not described'),
    ]
    for bad_entry, pattern in bad_entries:
        _write_meta(
            run_dir, {'noaa_gfs_forecast': bad_entry}, '2026-09-29T03:00:00Z'
        )
        with pytest.raises(ValueError, match=pattern):
            scan_streams(run_dir)

    _write_meta(run_dir, {'noaa_gfs_forecast': entry}, '2026-09-29T03:00:00Z')
    bin_path = run_dir / 'noaa_gfs_precip.bin'
    for bad_size in (2 * plane_bytes - 10, 0):
        with bin_path.open('r+b') as f_bin:
            f_bin.truncate(bad_size)
        with pytest.raises(ValueError, match='truncated or corrupt'):
            scan_streams(run_dir)


@pytest.mark.unit
def test_scan_streams_rejects_oversized_and_cleans_mmaps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sparse oversized .bin files fail before mmap; mid-loop cleans mmaps."""
    plane_bytes = N_LAT * N_LON * 2
    run_dir = tmp_path / 'run'
    run_dir.mkdir()
    entry = _dataset_entry(
        'noaa_gfs', INIT_TIME, [0, 3], ('precip',), '2026-09-29T03:00:00Z'
    )
    _write_meta(run_dir, {'noaa_gfs_forecast': entry}, '2026-09-29T03:00:00Z')
    bin_path = run_dir / 'noaa_gfs_precip.bin'

    # Sparse oversized .bin file blocked before mmap.
    with bin_path.open('wb') as f_bin:
        f_bin.truncate(200 * plane_bytes)
    with pytest.raises(ValueError, match='exceeding maximum'):
        scan_streams(run_dir)

    # Tightened per-model step cap: noaa_cpc allows at most 11 planes.
    cpc_dir = tmp_path / 'cpc_oversized'
    cpc_dir.mkdir()
    cpc_entry = _dataset_entry(
        'noaa_cpc',
        INIT_TIME,
        list(range(0, 12 * 24, 24)),
        ('precip',),
        '2026-09-29T03:00:00Z',
    )
    _write_meta(
        cpc_dir,
        {'noaa_cpc_unified_gauge_precip': cpc_entry},
        '2026-09-29T03:00:00Z',
    )
    with (cpc_dir / 'noaa_cpc_precip.bin').open('wb') as f_bin:
        f_bin.truncate(12 * plane_bytes)
    with pytest.raises(ValueError, match='exceeding maximum'):
        scan_streams(cpc_dir)

    # Mid-loop failure closes already-opened mmaps.
    zero = np.zeros((N_LAT, N_LON), dtype=np.float16)
    bin_path.unlink()
    _write_stream(run_dir, 'noaa_gfs_precip', [zero, zero])
    (run_dir / 'noaa_gfs_temp.bin').write_bytes(b'short')
    opened: list[mmap.mmap] = []
    real_mmap = mmap.mmap

    def tracking_mmap(
        fileno: int, length: int, *, access: int = mmap.ACCESS_READ
    ) -> mmap.mmap:
        mm = real_mmap(fileno, length, access=access)
        opened.append(mm)
        return mm

    monkeypatch.setattr(mmap, 'mmap', tracking_mmap)
    with pytest.raises(ValueError, match='truncated or corrupt'):
        scan_streams(run_dir)
    assert len(opened) == 1
    assert opened[0].closed


@pytest.mark.unit
def test_scan_streams_rejects_symlinks(tmp_path: Path) -> None:
    """Symlinked .bin stream files are rejected without opening targets."""
    run_dir = tmp_path / 'run'
    run_dir.mkdir()
    entry = _dataset_entry(
        'noaa_gfs', INIT_TIME, [0, 3], ('precip',), '2026-09-29T03:00:00Z'
    )
    _write_meta(run_dir, {'noaa_gfs_forecast': entry}, '2026-09-29T03:00:00Z')
    zero = np.zeros((N_LAT, N_LON), dtype=np.float16)
    target = tmp_path / 'outside.bin'
    _write_stream(tmp_path, 'outside', [zero, zero])
    bin_path = run_dir / 'noaa_gfs_precip.bin'
    make_symlink(bin_path, target)
    with pytest.raises(ValueError, match='symlink'):
        scan_streams(run_dir)


@pytest.mark.unit
def test_model_info_reports_stored_leads_and_missing_variables(
    main_fetcher: WeatherDataFetcher,
) -> None:
    """Model info reflects exactly what was synced, per model."""
    ifs = main_fetcher.get_model_info('ecmwf_ifs')
    assert ifs['data_source'] == 'archived_run'
    assert ifs['init_time'] == f'{INIT_TIME}Z'
    assert ifs['max_lead_hours'] == 24
    assert ifs['stored_lead_hours'] == list(range(0, 25, 3))
    assert ifs['real_variables'] == [
        'precipitation',
        'accumulated_precip',
        'temperature',
        'pressure',
        'wind',
    ]
    assert ifs['missing_variables'] == []

    aifs = main_fetcher.get_model_info('ecmwf_aifs')
    assert aifs['stored_lead_hours'] == [0, 6, 12, 18, 24]

    gefs = main_fetcher.get_model_info('noaa_gefs')
    assert gefs['missing_variables'] == ['pressure', 'wind']

    gfs = main_fetcher.get_model_info('noaa_gfs')
    assert gfs['data_source'] == 'unavailable'
    assert gfs['max_lead_hours'] == 0

    by_key = {m['id']: m for m in main_fetcher.get_all_models_info()}
    assert set(by_key) == set(SUPPORTED_MODELS)
    assert by_key['ecmwf_ifs']['real_variables'] == ifs['real_variables']


@pytest.mark.unit
def test_wind_only_and_mslp_only_run_metadata_detection(
    tmp_path: Path,
) -> None:
    """Runs containing only wind or mslp streams expose init_time & data."""
    leads = [0, 6]
    _write_run(
        tmp_path,
        'wind_only',
        {
            'ecmwf_aifs': (
                'ecmwf_aifs_single_forecast',
                leads,
                {
                    'u10': [_u10_plane() for _ in leads],
                    'v10': [_v10_plane() for _ in leads],
                },
            ),
            'noaa_gfs': (
                'noaa_gfs_forecast',
                leads,
                {'mslp': [_mslp_plane(i) for i in range(len(leads))]},
            ),
        },
    )
    with WeatherDataFetcher(tmp_path) as fetcher:
        aifs_info = fetcher.get_model_info('ecmwf_aifs')
        assert aifs_info['data_source'] == 'archived_run'
        assert aifs_info['init_time'] == f'{INIT_TIME}Z'
        assert aifs_info['real_variables'] == ['wind']
        assert aifs_info['stored_lead_hours'] == [0, 6]
        wind = fetcher.fetch_wind_grid('ecmwf_aifs', lead_hours=6, subsample=4)
        assert wind['header']['valid_time'] == '2026-09-29T06:00:00Z'
        ds_wind = fetcher.to_xarray('ecmwf_aifs')
        assert set(ds_wind.data_vars) == {'wind_u', 'wind_v'}

        gfs_info = fetcher.get_model_info('noaa_gfs')
        assert gfs_info['data_source'] == 'archived_run'
        assert gfs_info['real_variables'] == ['pressure']
        assert gfs_info['init_time'] == f'{INIT_TIME}Z'

        # Single wind component without its partner stays unavailable.
        partial = get_model_data_info_from_streams(
            {'ecmwf_ifs_u10': dict(fetcher.stream_info['ecmwf_aifs_u10'])},
            'ecmwf_ifs',
        )
        assert partial['data_source'] == 'unavailable'
        assert partial['real_variables'] == []


@pytest.mark.unit
def test_native_grid_fetch_matches_stored_planes(
    main_fetcher: WeatherDataFetcher,
) -> None:
    """Rates, state variables, and accumulations match the written planes."""
    rate = main_fetcher.fetch_forecast_grid('ecmwf_ifs', 'precipitation', 2)
    assert rate is not None
    assert rate.shape == (N_LAT, N_LON)
    np.testing.assert_array_equal(rate, _precip_plane(2).astype(np.float32))

    rate0 = main_fetcher.fetch_forecast_grid('ecmwf_ifs', 'precipitation', 0)
    assert rate0 is not None
    np.testing.assert_array_equal(rate0, _precip_plane(1).astype(np.float32))

    temp = main_fetcher.fetch_forecast_grid('ecmwf_ifs', 'temperature', 3)
    assert temp is not None
    np.testing.assert_array_equal(temp, _temp_plane(3).astype(np.float32))

    pressure = main_fetcher.fetch_forecast_grid('ecmwf_ifs', 'pressure', 1)
    assert pressure is not None
    np.testing.assert_allclose(
        pressure, _mslp_plane(1).astype(np.float32) + MSLP_OFFSET_HPA, atol=1e-4
    )

    accum = main_fetcher.fetch_forecast_grid(
        'ecmwf_ifs', 'accumulated_precip', 3
    )
    assert accum is not None
    expected_accum = 3.0 * sum(
        _precip_plane(i).astype(np.float32) for i in (1, 2, 3)
    )
    np.testing.assert_allclose(accum, expected_accum, atol=1e-4)
    accum0 = main_fetcher.fetch_forecast_grid(
        'ecmwf_ifs', 'accumulated_precip', 0
    )
    assert accum0 is not None
    assert float(np.abs(accum0).max()) == 0.0

    assert (
        main_fetcher.fetch_forecast_grid('ecmwf_ifs', 'temperature', 9) is None
    )
    assert (
        main_fetcher.fetch_forecast_grid('ecmwf_ifs', 'accumulated_precip', 9)
        is None
    )
    with pytest.raises(ValueError, match='step_idx'):
        main_fetcher.fetch_forecast_grid('ecmwf_ifs', 'temperature', -1)
    with pytest.raises(ValueError, match='Unsupported'):
        main_fetcher.fetch_forecast_grid('ecmwf_ifs', 'wind', 1)
    with pytest.raises(FileNotFoundError):
        main_fetcher.fetch_forecast_grid('noaa_gefs', 'pressure', 1)


@pytest.mark.unit
@pytest.mark.parametrize(
    'bad_lead',
    [
        float('nan'),
        float('inf'),
        float('-inf'),
        True,
        False,
        np.True_,
        np.False_,
        -1.0,
        1e9,
    ],
)
def test_invalid_lead_hours_and_step_idx_rejected(
    main_fetcher: WeatherDataFetcher, bad_lead: float
) -> None:
    """NaN, inf, bool, np.bool_, negative, and huge lead_hours raise."""
    arrays, info = main_fetcher.snapshot()
    with pytest.raises(ValueError, match='lead_hours'):
        main_fetcher.fetch_forecast_grid(
            'ecmwf_ifs', 'temperature', lead_hours=bad_lead
        )
    with pytest.raises(ValueError, match='lead_hours'):
        main_fetcher.fetch_wind_grid('ecmwf_ifs', lead_hours=bad_lead)
    with pytest.raises(ValueError, match='lead_hours'):
        extract_point_value(
            arrays,
            info,
            'ecmwf_ifs',
            'temperature',
            bad_lead,
            PROBE_LAT,
            PROBE_LON,
        )
    with pytest.raises(ValueError, match='lead_hours'):
        extract_point_value(
            arrays,
            info,
            'ecmwf_ifs',
            'accumulated_precip',
            bad_lead,
            PROBE_LAT,
            PROBE_LON,
        )
    with pytest.raises(ValueError, match='lead_hours'):
        extract_accumulation_series(
            arrays, info, 'ecmwf_ifs', PROBE_LAT, PROBE_LON, [bad_lead]
        )
    with pytest.raises(ValueError, match='lead_hours'):
        compute_accumulated_precip_grid(arrays, info, 'ecmwf_ifs', bad_lead)


@pytest.mark.unit
def test_huge_step_idx_rejected_and_nonzero_first_lead_safe(
    main_fetcher: WeatherDataFetcher,
) -> None:
    """Overflowing or bool step_idx raises ValueError; leads[0] > 0 is NaN."""
    for bad_step in (10**12, True, np.True_, -1):
        with pytest.raises(ValueError, match='step_idx'):
            main_fetcher.fetch_wind_grid('ecmwf_ifs', step_idx=bad_step)

    planes = np.full((2, N_LAT, N_LON), 2.0, dtype=np.float16)
    arrays = {'ecmwf_aifs_precip': planes}
    stream_info = {
        'ecmwf_aifs_precip': {
            'lead_hours': [6, 12],
            'archived_run': True,
            'init_time': f'{INIT_TIME}Z',
        }
    }
    res = compute_accumulated_precip_grid(arrays, stream_info, 'ecmwf_aifs', 0)
    assert res is not None
    grid, _ = res
    assert grid.flags.writeable is False
    assert np.all(np.isnan(grid))
    assert extract_accumulation_series(
        arrays, stream_info, 'ecmwf_aifs', 0.0, 0.0, [0, 3, 6]
    ) == [None, None, None]


@pytest.mark.unit
def test_custom_grid_fetch_nearest_and_bilinear(
    main_fetcher: WeatherDataFetcher,
) -> None:
    """Custom lat/lon targets sample nearest cells or bilinear blends."""
    lats = np.array([_lat_of_row(40), _lat_of_row(40) - 0.125])
    lons = np.array([_lon_of_col(100), _lon_of_col(100) + 0.125])
    nearest = main_fetcher.fetch_forecast_grid(
        'ecmwf_ifs', 'temperature', 2, lats=lats, lons=lons
    )
    assert nearest is not None
    assert nearest.shape == (2, 2)
    assert nearest[0, 0] == _expected_temp(2, 40, 100)
    assert nearest[1, 1] == _expected_temp(2, 41, 101)

    blended = main_fetcher.fetch_forecast_grid(
        'ecmwf_ifs', 'temperature', 2, lats=lats, lons=lons, bilinear=True
    )
    assert blended is not None
    assert blended[0, 0] == _expected_temp(2, 40, 100)
    expected_mid = 0.25 * sum(
        _expected_temp(2, r, c)
        for r, c in itertools.product((40, 41), (100, 101))
    )
    assert pytest.approx(float(blended[1, 1]), abs=1e-5) == expected_mid


@pytest.mark.unit
def test_six_hourly_model_never_substitutes_neighbouring_leads(
    main_fetcher: WeatherDataFetcher,
) -> None:
    """A 6-hourly model yields None for state variables at +3 h steps."""
    assert (
        main_fetcher.fetch_forecast_grid('ecmwf_aifs', 'temperature', 1) is None
    )
    assert main_fetcher.fetch_forecast_grid('ecmwf_aifs', 'pressure', 3) is None
    temp6 = main_fetcher.fetch_forecast_grid('ecmwf_aifs', 'temperature', 2)
    assert temp6 is not None
    np.testing.assert_array_equal(temp6, _temp_plane(1).astype(np.float32))

    # Rates keep interval semantics: +3 h lies in the (0, 6] h interval.
    rate3 = main_fetcher.fetch_forecast_grid('ecmwf_aifs', 'precipitation', 1)
    assert rate3 is not None
    np.testing.assert_array_equal(rate3, _precip_plane(1).astype(np.float32))
    accum3 = main_fetcher.fetch_forecast_grid(
        'ecmwf_aifs', 'accumulated_precip', 1
    )
    assert accum3 is not None
    assert float(np.abs(accum3).max()) == 0.0  # no stored lead <= 3 h beyond 0
    accum6 = main_fetcher.fetch_forecast_grid(
        'ecmwf_aifs', 'accumulated_precip', 2
    )
    assert accum6 is not None
    np.testing.assert_allclose(
        accum6, 6.0 * _precip_plane(1).astype(np.float32), atol=1e-4
    )

    with pytest.raises(ValueError, match='not stored'):
        main_fetcher.fetch_wind_grid('ecmwf_aifs', step_idx=1)
    probe = main_fetcher.fetch_point_timeseries(
        PROBE_LAT, PROBE_LON, models=['ecmwf_aifs']
    )
    curves = probe['models']['ecmwf_aifs']
    assert curves['stored_lead_hours'] == [0, 6, 12, 18, 24]
    assert curves['temp_c'][1] is None
    assert curves['wind_speed_mps'][1] is None
    assert curves['pressure_hpa'][1] is None
    assert curves['temp_c'][2] == _expected_temp(1, PROBE_ROW, PROBE_COL)
    assert pytest.approx(
        curves['precip_rate_mmh'][1], abs=0.0051
    ) == _expected_precip(1, PROBE_ROW, PROBE_COL)


@pytest.mark.unit
def test_wind_grid_global_bbox_and_antimeridian(
    main_fetcher: WeatherDataFetcher,
) -> None:
    """Wind grids cover the globe, viewports, and antimeridian boxes."""
    wind = main_fetcher.fetch_wind_grid('ecmwf_ifs', step_idx=2, subsample=2)
    header = wind['header']
    assert (header['nx'], header['ny']) == (180, 91)
    assert (header['lo1'], header['la1'], header['dx']) == (-180.0, 90.0, 2.0)
    assert header['valid_time'] == '2026-09-29T06:00:00Z'
    assert header['missing_count'] == 0
    assert len(wind['u']) == len(wind['v']) == 180 * 91
    assert wind['u'][0] == _expected_u10(0, 0)
    assert wind['v'][0] == _expected_v10(0, 0)
    # Second row (lat 88), third column (lon -176): row 8, col 16.
    assert wind['u'][180 + 2] == _expected_u10(8, 16)

    bbox = main_fetcher.fetch_wind_grid(
        'ecmwf_ifs', step_idx=2, subsample=1, bbox=(-90.0, 35.0, -80.0, 45.0)
    )
    assert (bbox['header']['nx'], bbox['header']['ny']) == (11, 11)
    assert bbox['header']['la1'] == 45.0
    assert bbox['u'][0] == _expected_u10(180, 360)

    crossing = main_fetcher.fetch_wind_grid(
        'ecmwf_ifs', step_idx=0, subsample=1, bbox=(170.0, -10.0, -170.0, 10.0)
    )
    assert crossing['header']['nx'] == 21
    assert crossing['header']['lo1'] == 170.0
    assert crossing['u'][15] == _expected_u10(320, 20)

    with pytest.raises(ValueError, match='subsample'):
        main_fetcher.fetch_wind_grid('ecmwf_ifs', step_idx=0, subsample=5)
    with pytest.raises(ValueError, match='subsample'):
        main_fetcher.fetch_wind_grid('ecmwf_ifs', step_idx=0, subsample=0)
    with pytest.raises(FileNotFoundError):
        main_fetcher.fetch_wind_grid('noaa_gefs', step_idx=0)


@pytest.mark.unit
@pytest.mark.parametrize(
    'bad_res',
    [0.0, -1.5, 1e-4, 0.1, float('nan'), float('inf'), float('-inf'), True],
)
def test_wind_grid_resolution_deg_floor_and_validation(
    main_fetcher: WeatherDataFetcher, bad_res: float
) -> None:
    """Sub-native (< 0.25 deg), non-finite, or bool resolution_deg raises."""
    with pytest.raises(ValueError, match='resolution_deg'):
        main_fetcher.fetch_wind_grid(
            'ecmwf_ifs', step_idx=0, resolution_deg=bad_res
        )


@pytest.mark.unit
def test_wind_grid_custom_resolution_and_strict_bbox_validation(
    main_fetcher: WeatherDataFetcher,
) -> None:
    """Custom resolution works; out-of-range/bad bboxes raise ValueError."""
    custom = main_fetcher.fetch_wind_grid(
        'ecmwf_ifs', step_idx=0, resolution_deg=5.0
    )
    assert (custom['header']['dx'], custom['header']['dy']) == (5.0, 5.0)
    assert (custom['header']['nx'], custom['header']['ny']) == (72, 37)

    bad_bboxes: list[tuple[Any, str]] = [
        ((-90.0, 45.0, -80.0, 35.0), 'min_lat'),
        ((-90.0, 40.0, -80.0, 40.0), 'min_lat'),
        ((-10.0, 95.0, 10.0, 100.0), 'latitudes'),
        ((-10.0, -95.0, 10.0, 10.0), 'latitudes'),
        ((-200.0, 0.0, -100.0, 10.0), 'longitudes'),
        ((0.0, 0.0, 370.0, 10.0), 'longitudes'),
        ((300.0, 0.0, -100.0, 10.0), 'span'),
        ((10.0, 0.0, 10.0, 10.0), 'span'),
        ((-100.0, 0.0, 300.0, 10.0), 'span'),
        ((True, 0.0, 10.0, 10.0), 'bbox'),
        ((float('nan'), 0.0, 10.0, 10.0), 'finite'),
    ]
    for bbox, pattern in bad_bboxes:
        with pytest.raises(ValueError, match=pattern):
            main_fetcher.fetch_wind_grid('ecmwf_ifs', step_idx=0, bbox=bbox)

    # Full-globe inclusive bbox at 0.25 deg exceeds N_LAT * N_LON (1441 * 721).
    with pytest.raises(ValueError, match='exceeds native grid'):
        main_fetcher.fetch_wind_grid(
            'ecmwf_ifs',
            step_idx=0,
            resolution_deg=0.25,
            bbox=(-180.0, -90.0, 180.0, 90.0),
        )


@pytest.mark.unit
def test_wind_grid_masks_both_components_on_asymmetric_nan() -> None:
    """Non-finite u or v masks BOTH u and v to None and counts accurately."""
    u = np.full((1, N_LAT, N_LON), 3.0, dtype=np.float16)
    v = np.full((1, N_LAT, N_LON), 4.0, dtype=np.float16)
    # Row 0, col 0 -> lat 90, lon -180: only u is NaN.
    u[0, 0, 0] = np.nan
    # Row 0, col 16 -> lat 90, lon -176 (index 1 at subsample=4): only v is NaN.
    v[0, 0, 16] = np.nan
    info = {
        'model': 'ecmwf_ifs',
        'lead_hours': [0],
        'archived_run': True,
        'init_time': f'{INIT_TIME}Z',
        'offset': 0.0,
    }
    res = fetch_wind_grid(
        {'ecmwf_ifs_u10': u, 'ecmwf_ifs_v10': v},
        {'ecmwf_ifs_u10': info, 'ecmwf_ifs_v10': info},
        'ecmwf_ifs',
        step_idx=0,
        subsample=4,
    )
    assert res['u'][0] is None
    assert res['v'][0] is None
    assert res['u'][1] is None
    assert res['v'][1] is None
    assert res['u'][2] == 3.0
    assert res['v'][2] == 4.0
    assert res['header']['missing_count'] == 2
    assert sum(x is None for x in res['u']) == 2
    assert sum(x is None for x in res['v']) == 2


@pytest.mark.unit
def test_point_timeseries_values_and_strictness(
    main_fetcher: WeatherDataFetcher,
) -> None:
    """Meteogram curves match the stored planes at the nearest grid cell."""
    probe = main_fetcher.fetch_point_timeseries(PROBE_LAT, PROBE_LON)
    assert set(probe['models']) == {'ecmwf_ifs', 'ecmwf_aifs', 'noaa_gefs'}
    assert probe['lead_hours'] == [3 * i for i in range(81)]
    ifs = probe['models']['ecmwf_ifs']
    assert ifs['name'] == SUPPORTED_MODELS['ecmwf_ifs']['name']
    assert ifs['stored_lead_hours'] == list(range(0, 25, 3))
    for key in (
        'precip_rate_mmh',
        'accum_precip_mm',
        'temp_c',
        'wind_speed_mps',
        'wind_direction_deg',
        'pressure_hpa',
    ):
        assert len(ifs[key]) == 81
        assert all(v is None for v in ifs[key][9:]), key

    for k in range(9):
        plane = max(k, 1)
        assert pytest.approx(
            ifs['precip_rate_mmh'][k], abs=0.0051
        ) == _expected_precip(plane, PROBE_ROW, PROBE_COL)
        expected_accum = 3.0 * sum(
            _expected_precip(i, PROBE_ROW, PROBE_COL) for i in range(1, k + 1)
        )
        assert (
            pytest.approx(ifs['accum_precip_mm'][k], abs=0.051)
            == expected_accum
        )
        assert ifs['temp_c'][k] == _expected_temp(k, PROBE_ROW, PROBE_COL)
        assert pytest.approx(
            ifs['pressure_hpa'][k], abs=0.051
        ) == _expected_pressure(k, PROBE_ROW, PROBE_COL)

    u_exp = _expected_u10(PROBE_ROW, PROBE_COL)
    v_exp = _expected_v10(PROBE_ROW, PROBE_COL)
    speed, direction = compute_wind_speed_and_direction(
        np.array([u_exp]), np.array([v_exp])
    )
    assert ifs['wind_speed_mps'][4] == round(float(speed[0]), 1)
    assert ifs['wind_direction_deg'][4] == round(float(direction[0])) % 360

    gefs = probe['models']['noaa_gefs']
    assert gefs['precip_rate_mmh'][1] == 0.0
    assert pytest.approx(gefs['temp_c'][1], abs=0.051) == 20.0 + 0.125 * (
        PROBE_ROW % 4
    )
    assert gefs['wind_speed_mps'][1] is None
    assert gefs['pressure_hpa'][1] is None

    with pytest.raises(FileNotFoundError):
        main_fetcher.fetch_point_timeseries(
            PROBE_LAT, PROBE_LON, models=['ecmwf_ifs', 'noaa_gfs']
        )
    lenient = main_fetcher.fetch_point_timeseries(
        PROBE_LAT, PROBE_LON, models=['ecmwf_ifs', 'noaa_gfs'], strict=False
    )
    assert lenient['models']['noaa_gfs']['data_source'] == 'unavailable'
    assert all(v is None for v in lenient['models']['noaa_gfs']['temp_c'])
    with pytest.raises(FileNotFoundError):
        main_fetcher.fetch_point_timeseries(
            PROBE_LAT, PROBE_LON, models=['noaa_gfs'], strict=False
        )
    with pytest.raises(ValueError, match='Unknown weather model'):
        main_fetcher.fetch_point_timeseries(
            PROBE_LAT, PROBE_LON, models=['gfs']
        )
    with pytest.raises(ValueError, match='Latitudes'):
        main_fetcher.fetch_point_timeseries(95.0, PROBE_LON)


@pytest.mark.unit
def test_catchment_summary_is_exactly_area_weighted(
    main_fetcher: WeatherDataFetcher,
) -> None:
    """Basin means weight cells by intersection area times cos(latitude)."""
    rain_w = sum(_cos(r) for r in RAIN_ROWS)
    all_rows = (196, 197, 198, 199)

    aligned = _feature(
        {
            'type': 'Polygon',
            'coordinates': _box(-87.125, 40.125, -86.125, 41.125),
        },
        area_km2=4500.0,
    )
    summary = main_fetcher.fetch_catchment_summary(
        aligned, step_idx=2, model_key='noaa_gefs'
    )
    expected = RAIN_MMH * 2 * rain_w / (4 * sum(_cos(r) for r in all_rows))
    assert summary['catchment_id'] == 'basin'
    assert summary['grid_cells'] == 16
    assert summary['area_km2'] == 4500.0
    assert summary['area_km2_source'] == 'properties'
    assert summary['valid_time_utc'] == '2026-09-29T06:00:00Z'
    assert summary['accumulation_hours'] == 24
    assert (
        pytest.approx(summary['basin_mean_precip_mmh'], abs=0.006) == expected
    )
    assert summary['basin_max_precip_mmh'] == RAIN_MMH
    assert (
        pytest.approx(summary['basin_accumulated_10d_mm'], abs=0.06)
        == 24.0 * expected
    )
    assert summary['basin_mean_temp_c'] is not None
    assert summary['missing_area_fraction'] == {
        'precipitation': 0.0,
        'accumulated_precip': 0.0,
        'temperature': 0.0,
    }
    assert summary['centroid'] == {'latitude': 40.625, 'longitude': -86.625}

    offset = _feature(
        {'type': 'Polygon', 'coordinates': _box(-87.0, 40.25, -86.25, 41.0)},
        feature_id='offset',
    )
    summary = main_fetcher.fetch_catchment_summary(
        offset, step_idx=2, model_key='noaa_gefs'
    )
    row_w = 0.5 * _cos(196) + _cos(197) + _cos(198) + 0.5 * _cos(199)
    expected = RAIN_MMH * 2 * rain_w / (3.0 * row_w)
    assert (
        pytest.approx(summary['basin_mean_precip_mmh'], abs=0.006) == expected
    )
    assert summary['area_km2_source'] == 'geometry'
    assert 5000.0 < summary['area_km2'] < 5400.0


@pytest.mark.unit
def test_catchment_summary_holes_multipolygons_antimeridian_and_id_zero(
    main_fetcher: WeatherDataFetcher,
) -> None:
    """Holes, MultiPolygons, split antimeridian, and catchment_id=0 work."""
    rain_box = _box(-86.875, 40.375, -86.375, 40.875)
    with_hole = _feature(
        {
            'type': 'Polygon',
            'coordinates': _box(-87.0, 40.25, -86.25, 41.0) + rain_box,
        }
    )
    summary = main_fetcher.fetch_catchment_summary(
        with_hole, step_idx=2, model_key='noaa_gefs'
    )
    assert summary['basin_mean_precip_mmh'] == 0.0
    assert summary['basin_max_precip_mmh'] == 0.0
    assert summary['grid_cells'] == 12

    multi = _feature(
        {
            'type': 'MultiPolygon',
            'coordinates': [rain_box, _box(-85.125, 40.375, -84.625, 40.875)],
        }
    )
    summary = main_fetcher.fetch_catchment_summary(
        multi, step_idx=2, model_key='noaa_gefs'
    )
    assert summary['grid_cells'] == 8
    assert pytest.approx(summary['basin_mean_precip_mmh'], abs=1e-6) == 5.0

    tiny = _feature(
        {
            'type': 'Polygon',
            'coordinates': _box(-86.775, 40.725, -86.725, 40.775),
        }
    )
    summary = main_fetcher.fetch_catchment_summary(
        tiny, step_idx=2, model_key='noaa_gefs'
    )
    assert summary['grid_cells'] == 1
    assert summary['basin_mean_precip_mmh'] == RAIN_MMH
    assert 15.0 < summary['area_km2'] < 30.0

    # RFC 7946 antimeridian-split MultiPolygon is accepted and reports a
    # centroid near +/-180 deg (not 0.0 deg).
    split_antimeridian = {
        'type': 'MultiPolygon',
        'coordinates': [
            _box(178.0, 0.0, 180.0, 1.0),
            _box(-180.0, 0.0, -178.0, 1.0),
        ],
    }
    shape = geojson_polygon_to_shapely(split_antimeridian)
    assert not shape.is_empty
    split_summary = main_fetcher.fetch_catchment_summary(
        {
            'id': 0,
            'properties': None,
            'geometry': split_antimeridian,
        },
        step_idx=2,
        model_key='noaa_gefs',
    )
    assert split_summary['catchment_id'] == 0
    assert split_summary['grid_cells'] > 0
    assert split_summary['area_km2_source'] == 'geometry'
    assert split_summary['centroid'] == {'latitude': 0.5, 'longitude': 180.0}

    # Asymmetric Fiji-like splits on either side of +/-180 deg.
    fiji_west = {
        'type': 'MultiPolygon',
        'coordinates': [
            _box(177.0, -18.0, 180.0, -16.0),
            _box(-180.0, -18.0, -179.0, -16.0),
        ],
    }
    fiji_west_summary = main_fetcher.fetch_catchment_summary(
        _feature(fiji_west, feature_id='fiji_west'),
        step_idx=2,
        model_key='noaa_gefs',
    )
    assert fiji_west_summary['centroid'] == {
        'latitude': -17.0,
        'longitude': 179.0,
    }

    fiji_east = {
        'type': 'MultiPolygon',
        'coordinates': [
            _box(179.0, -18.0, 180.0, -16.0),
            _box(-180.0, -18.0, -177.0, -16.0),
        ],
    }
    fiji_east_summary = main_fetcher.fetch_catchment_summary(
        _feature(fiji_east, feature_id='fiji_east'),
        step_idx=2,
        model_key='noaa_gefs',
    )
    assert fiji_east_summary['centroid'] == {
        'latitude': -17.0,
        'longitude': -179.0,
    }

    # Prime-meridian MultiPolygon stays centred at 0.0 deg (not shifted).
    prime = {
        'type': 'MultiPolygon',
        'coordinates': [
            _box(-2.0, 0.0, -1.0, 1.0),
            _box(1.0, 0.0, 2.0, 1.0),
        ],
    }
    prime_summary = main_fetcher.fetch_catchment_summary(
        _feature(prime, feature_id='prime'),
        step_idx=2,
        model_key='noaa_gefs',
    )
    assert prime_summary['centroid'] == {'latitude': 0.5, 'longitude': 0.0}

    # Explicit properties.catchment_id=0 and area_km2=None handled cleanly.
    zero_id = {
        'properties': {'catchment_id': 0, 'area_km2': None},
        'geometry': {'type': 'Polygon', 'coordinates': rain_box},
    }
    z_summary = main_fetcher.fetch_catchment_summary(
        zero_id, step_idx=2, model_key='noaa_gefs'
    )
    assert z_summary['catchment_id'] == 0
    assert z_summary['area_km2_source'] == 'geometry'


@pytest.mark.unit
def test_catchment_summary_rejects_bad_features_and_dos_polygons(
    main_fetcher: WeatherDataFetcher,
) -> None:
    """Bad features, huge polygons, bool area_km2, and invalid geometries."""
    square = _box(-87.0, 40.0, -86.0, 41.0)
    bad_features: list[tuple[Any, type[Exception], str]] = [
        ('not-a-mapping', ValueError, 'GeoJSON Feature'),
        (
            _feature({'type': 'Point', 'coordinates': [-86.5, 40.5]}),
            ValueError,
            'Polygon or MultiPolygon',
        ),
        (_feature(None), ValueError, 'Polygon or MultiPolygon'),
        (
            _feature({'type': 'Polygon', 'coordinates': []}),
            ValueError,
            'no coordinates',
        ),
        (
            _feature(
                {'type': 'Polygon', 'coordinates': square}, feature_id=None
            ),
            KeyError,
            'catchment_id',
        ),
        (
            _feature(
                {
                    'type': 'Polygon',
                    'coordinates': _box(170.0, -5.0, -170.0, 5.0),
                }
            ),
            ValueError,
            'antimeridian',
        ),
        (
            _feature({'type': 'Polygon', 'coordinates': square}, area_km2=0.0),
            ValueError,
            'area_km2',
        ),
        (
            _feature({'type': 'Polygon', 'coordinates': square}, area_km2=True),
            ValueError,
            'area_km2',
        ),
        (
            _feature(
                {'type': 'Polygon', 'coordinates': square},
                area_km2=float('nan'),
            ),
            ValueError,
            'area_km2',
        ),
    ]
    for feat, exc_type, pattern in bad_features:
        with pytest.raises(exc_type, match=pattern):
            main_fetcher.fetch_catchment_summary(
                feat, step_idx=0, model_key='noaa_gefs'
            )

    with pytest.raises(ValueError, match='EPSG:4326'):
        geojson_polygon_to_shapely(
            {'type': 'Polygon', 'coordinates': _box(0.0, 0.0, 200.0, 10.0)}
        )
    bowtie = {
        'type': 'Polygon',
        'coordinates': [[[0, 0], [2, 2], [2, 0], [0, 2], [0, 0]]],
    }
    with pytest.raises(ValueError, match='not a valid polygon'):
        geojson_polygon_to_shapely(bowtie)

    # GeoJSON CPU DoS caps: huge vertex count and huge polygon count.
    huge_ring = [[0.0, 0.0]] * 50_001
    with pytest.raises(ValueError, match='vertices'):
        geojson_polygon_to_shapely(
            {'type': 'Polygon', 'coordinates': [huge_ring]}
        )
    with pytest.raises(ValueError, match='polygons'):
        geojson_polygon_to_shapely(
            {'type': 'MultiPolygon', 'coordinates': [square] * 1_001}
        )

    # Interior NaN vertex must be rejected even when outer bounds are finite.
    nan_ring = [
        [0.0, 0.0],
        [2.0, 0.0],
        [2.0, 2.0],
        [float('nan'), 1.0],
        [0.0, 2.0],
        [0.0, 0.0],
    ]
    with pytest.raises(ValueError, match='non-finite'):
        geojson_polygon_to_shapely(
            {'type': 'Polygon', 'coordinates': [nan_ring]}
        )

    with pytest.raises(FileNotFoundError):
        main_fetcher.fetch_catchment_summary(
            _feature({'type': 'Polygon', 'coordinates': square}),
            step_idx=0,
            model_key='noaa_gfs',
        )


def _assert_masked_wind_and_catchments(
    hrrr_fetcher: WeatherDataFetcher,
) -> None:
    wind = hrrr_fetcher.fetch_wind_grid('noaa_hrrr', step_idx=1, subsample=4)
    assert wind['header']['missing_count'] == sum(
        1 for v in wind['u'] if v is None
    )
    assert wind['header']['missing_count'] > 0
    inside_idx = 12 * wind['header']['nx'] + 19
    assert (wind['u'][inside_idx], wind['v'][inside_idx]) == (HRRR_U, HRRR_V)
    assert wind['u'][0] is None

    box_in = _feature(
        {
            'type': 'Polygon',
            'coordinates': _box(-105.0, 38.0, -103.0, 40.0),
        }
    )
    summary = hrrr_fetcher.fetch_catchment_summary(
        box_in, step_idx=2, model_key='noaa_hrrr'
    )
    assert summary['basin_mean_precip_mmh'] == HRRR_RATE
    assert summary['basin_accumulated_10d_mm'] == 2 * 3.0 * HRRR_RATE
    assert summary['basin_mean_temp_c'] == HRRR_TEMP

    box_edge = _feature(
        {'type': 'Polygon', 'coordinates': _box(-66.0, 38.0, -60.0, 40.0)},
        feature_id='edge',
    )
    summary = hrrr_fetcher.fetch_catchment_summary(
        box_edge, step_idx=2, model_key='noaa_hrrr'
    )
    assert summary['basin_mean_precip_mmh'] is None
    assert summary['basin_max_precip_mmh'] is None
    assert summary['basin_accumulated_10d_mm'] is None
    assert summary['basin_mean_temp_c'] is None
    assert 0.7 < summary['missing_area_fraction']['precipitation'] < 0.9


@pytest.mark.unit
def test_masked_cells_stay_missing_everywhere(
    hrrr_fetcher: WeatherDataFetcher,
) -> None:
    """NaN cells of a regional model are NaN/None in every product."""
    inside = (_lat_of_row(200), _lon_of_col(300))  # 40 N, 105 W
    outside = (_lat_of_row(200), _lon_of_col(760))  # 40 N, 10 E
    in_rc, out_rc = (200, 300), (200, 760)

    rate = hrrr_fetcher.fetch_forecast_grid('noaa_hrrr', 'precipitation', 1)
    assert rate is not None
    assert rate[in_rc] == HRRR_RATE
    assert np.isnan(rate[out_rc])
    assert int(np.isfinite(rate).sum()) == (HRRR_ROWS[1] - HRRR_ROWS[0]) * (
        HRRR_COLS[1] - HRRR_COLS[0]
    )

    accum0 = hrrr_fetcher.fetch_forecast_grid(
        'noaa_hrrr', 'accumulated_precip', 0
    )
    assert accum0 is not None
    assert accum0[in_rc] == 0.0
    assert np.isnan(accum0[out_rc])
    accum = hrrr_fetcher.fetch_forecast_grid(
        'noaa_hrrr', 'accumulated_precip', 2
    )
    assert accum is not None
    assert accum[in_rc] == 2 * 3.0 * HRRR_RATE
    assert np.isnan(accum[out_rc])

    temp = hrrr_fetcher.fetch_forecast_grid('noaa_hrrr', 'temperature', 1)
    assert temp is not None
    assert np.isnan(temp[out_rc])
    edge_lat = _lat_of_row(HRRR_ROWS[0])
    edge_lon = _lon_of_col(HRRR_COLS[0])
    blended = hrrr_fetcher.fetch_forecast_grid(
        'noaa_hrrr',
        'temperature',
        1,
        lats=np.array([edge_lat, edge_lat + 0.125]),
        lons=np.array([edge_lon, edge_lon - 0.125]),
        bilinear=True,
    )
    assert blended is not None
    assert blended[0, 0] == HRRR_TEMP
    assert np.isnan(blended[1, 1])

    arrays, stream_info = hrrr_fetcher.snapshot()
    assert (
        extract_point_value(
            arrays, stream_info, 'noaa_hrrr', 'temperature', 3, *outside
        )
        is None
    )
    assert extract_accumulation_series(
        arrays, stream_info, 'noaa_hrrr', *outside, [0, 3, 6, 9]
    ) == [None, None, None, None]
    assert extract_accumulation_series(
        arrays, stream_info, 'noaa_hrrr', *inside, [0, 3, 6, 9]
    ) == [0.0, 6.0, 12.0, None]

    probe = hrrr_fetcher.fetch_point_timeseries(*outside)['models']['noaa_hrrr']
    for key in (
        'precip_rate_mmh',
        'accum_precip_mm',
        'temp_c',
        'wind_speed_mps',
    ):
        assert all(v is None for v in probe[key]), key
    probe_in = hrrr_fetcher.fetch_point_timeseries(*inside)['models'][
        'noaa_hrrr'
    ]
    assert probe_in['accum_precip_mm'][:3] == [0.0, 6.0, 12.0]
    assert probe_in['wind_speed_mps'][1] == 5.0
    assert probe_in['pressure_hpa'][1] == HRRR_MSLP + MSLP_OFFSET_HPA

    _assert_masked_wind_and_catchments(hrrr_fetcher)


@pytest.mark.unit
def test_wind_grid_requires_recorded_init_time() -> None:
    """No valid time is invented when the run metadata lacks an init time."""
    plane = np.zeros((1, N_LAT, N_LON), dtype=np.float16)
    arrays = {'ecmwf_ifs_u10': plane, 'ecmwf_ifs_v10': plane}
    info = {
        'model': 'ecmwf_ifs',
        'lead_hours': [0],
        'archived_run': True,
        'init_time': None,
        'offset': 0.0,
    }
    stream_info = {'ecmwf_ifs_u10': dict(info), 'ecmwf_ifs_v10': dict(info)}
    with pytest.raises(ValueError, match='init time'):
        fetch_wind_grid(arrays, stream_info, 'ecmwf_ifs', step_idx=0)


@pytest.mark.unit
def test_accumulation_cache_is_read_only_keyed_per_file_and_bypasses_in_memory(
    tmp_path: Path,
) -> None:
    """Cached totals are read-only, file-keyed, and never collide in-memory."""
    clear_accum_grid_cache()
    _write_small_run(tmp_path, 'r1', INIT_TIME, rain_mmh=4.0)
    with WeatherDataFetcher(tmp_path) as fetcher:
        arrays, stream_info = fetcher.snapshot()
        res_pair = compute_accumulated_precip_grid(
            arrays, stream_info, 'ecmwf_aifs', 3
        )
        assert res_pair is not None
        first, res = res_pair
        assert res == 0.25
        assert first.flags.writeable is False
        assert float(first[0, 0]) == 12.0
        again_pair = compute_accumulated_precip_grid(
            arrays, stream_info, 'ecmwf_aifs', 3
        )
        assert again_pair is not None
        assert again_pair[0] is first
        assert (
            compute_accumulated_precip_grid(
                arrays, stream_info, 'ecmwf_aifs', 6
            )
            is None
        )

        # Same init time, new run directory with different data.
        _write_small_run(tmp_path, 'r2', INIT_TIME, rain_mmh=1.0)
        assert fetcher.reload_if_changed() is True
        arrays, stream_info = fetcher.snapshot()
        updated_pair = compute_accumulated_precip_grid(
            arrays, stream_info, 'ecmwf_aifs', 3
        )
        assert updated_pair is not None
        updated = updated_pair[0]
        assert float(updated[0, 0]) == 3.0
        assert float(first[0, 0]) == 12.0

        clear_accum_grid_cache()
        fresh_pair = compute_accumulated_precip_grid(
            arrays, stream_info, 'ecmwf_aifs', 3
        )
        assert fresh_pair is not None
        fresh = fresh_pair[0]
        assert fresh is not updated
        np.testing.assert_array_equal(fresh, updated)

    # In-memory streams (no file path) bypass cache and never cross-collide.
    zero = np.zeros((N_LAT, N_LON), dtype=np.float16)
    mem_arrays = {
        'ecmwf_ifs_precip': np.stack(
            [zero, np.full((N_LAT, N_LON), 2.0, dtype=np.float16)]
        ),
        'noaa_gfs_precip': np.stack(
            [zero, np.full((N_LAT, N_LON), 7.0, dtype=np.float16)]
        ),
    }
    mem_info = {
        'ecmwf_ifs_precip': {
            'file': '',
            'init_time': INIT_TIME,
            'lead_hours': [0, 3],
        },
        'noaa_gfs_precip': {
            'file': '',
            'init_time': INIT_TIME,
            'lead_hours': [0, 3],
        },
    }
    ifs_res = compute_accumulated_precip_grid(
        mem_arrays, mem_info, 'ecmwf_ifs', 3
    )
    gfs_res = compute_accumulated_precip_grid(
        mem_arrays, mem_info, 'noaa_gfs', 3
    )
    assert ifs_res is not None
    assert gfs_res is not None
    assert float(ifs_res[0][0, 0]) == 6.0
    assert float(gfs_res[0][0, 0]) == 21.0


@pytest.mark.unit
def test_hot_reload_keeps_in_flight_views_valid_and_prevents_resurrection(
    tmp_path: Path,
) -> None:
    """Reload keeps live views valid; close() blocks subsequent reloads."""
    _write_small_run(tmp_path, 'r1', '2026-09-29T00:00:00', rain_mmh=4.0)
    with WeatherDataFetcher(tmp_path) as fetcher:
        assert isinstance(fetcher.handles, types.MappingProxyType)
        assert isinstance(fetcher.arrays, types.MappingProxyType)
        assert isinstance(fetcher.stream_info, types.MappingProxyType)
        assert isinstance(
            fetcher.stream_info['ecmwf_aifs_precip']['lead_hours'], tuple
        )
        assert fetcher.stream_info['ecmwf_aifs_precip']['lead_hours'] == (0, 3)
        assert fetcher.reload_if_changed() is False
        old_arrays, old_info = fetcher.snapshot()
        assert isinstance(old_arrays, types.MappingProxyType)
        assert isinstance(old_info, types.MappingProxyType)
        live_view = old_arrays['ecmwf_aifs_precip'][1]
        del old_arrays
        old_handles = {
            sid: weakref.ref(handle[0])
            for sid, handle in fetcher.handles.items()
        }

        _write_small_run(tmp_path, 'r2', '2026-09-29T06:00:00', rain_mmh=2.0)
        assert fetcher.reload_if_changed() is True
        assert fetcher.reload_if_changed() is False
        assert (
            fetcher.get_model_info('ecmwf_aifs')['init_time']
            == '2026-09-29T06:00:00Z'
        )
        assert float(fetcher.arrays['ecmwf_aifs_precip'][1][0, 0]) == 2.0
        assert float(live_view[0, 0]) == 4.0
        assert (
            old_info['ecmwf_aifs_precip']['init_time'] == '2026-09-29T00:00:00Z'
        )

        precip_mm = old_handles['ecmwf_aifs_precip']()
        assert precip_mm is not None
        assert not precip_mm.closed
        for sid in ('ecmwf_aifs_temp', 'ecmwf_aifs_u10', 'ecmwf_aifs_v10'):
            retired = old_handles[sid]()
            assert retired is None or retired.closed, sid
        del precip_mm, live_view
        gc.collect()
        assert old_handles['ecmwf_aifs_precip']() is None

    # After context-manager exit / close(): empty state and no resurrection.
    assert fetcher.arrays == {}
    assert fetcher.handles == {}
    assert fetcher.get_model_info('ecmwf_aifs')['data_source'] == 'unavailable'
    with pytest.raises(RuntimeError, match='closed'):
        fetcher.reload_if_changed()
    assert fetcher.handles == {}


@pytest.mark.unit
def test_close_defers_only_maps_with_live_views(tmp_path: Path) -> None:
    """`close()` unmaps idle streams now and in-use streams once released."""
    _write_small_run(tmp_path, 'r1', INIT_TIME, rain_mmh=4.0)
    with WeatherDataFetcher(tmp_path) as fetcher:
        refs = {sid: weakref.ref(h[0]) for sid, h in fetcher.handles.items()}
        kept = fetcher.arrays['ecmwf_aifs_temp']
    temp_mm = refs['ecmwf_aifs_temp']()
    assert temp_mm is not None
    assert not temp_mm.closed
    for sid in ('ecmwf_aifs_precip', 'ecmwf_aifs_u10', 'ecmwf_aifs_v10'):
        idle = refs[sid]()
        assert idle is None or idle.closed, sid
    assert float(kept[0, 0, 0]) == 18.5
    del kept, temp_mm
    gc.collect()
    assert refs['ecmwf_aifs_temp']() is None


@pytest.mark.unit
def test_concurrent_reads_during_hot_reload_never_fail(tmp_path: Path) -> None:
    """Grid, probe, and wind requests keep succeeding while runs are swapped."""
    _write_small_run(tmp_path, 'r1', '2026-09-29T00:00:00', rain_mmh=4.0)
    n_workers = 6
    started = threading.Barrier(n_workers + 1, timeout=10.0)
    stop = threading.Event()
    round_events = [threading.Event() for _ in range(n_workers)]
    completed = [0] * n_workers

    def reader(fetcher: WeatherDataFetcher, idx: int) -> None:
        try:
            started.wait()
            while not stop.is_set():
                grid = fetcher.fetch_forecast_grid(
                    'ecmwf_aifs', 'accumulated_precip', 1
                )
                assert grid is not None
                assert math.isfinite(float(grid[idx, idx]))
                probe = fetcher.fetch_point_timeseries(
                    40.0 + idx, -86.0, models=['ecmwf_aifs']
                )
                assert probe['models']['ecmwf_aifs']['temp_c'][1] == 18.5
                wind = fetcher.fetch_wind_grid(
                    'ecmwf_aifs', step_idx=1, subsample=4
                )
                assert wind['header']['missing_count'] == 0
                completed[idx] += 1
                round_events[idx].set()
        except BaseException:
            started.abort()
            round_events[idx].set()
            raise

    with (
        WeatherDataFetcher(tmp_path) as fetcher,
        concurrent.futures.ThreadPoolExecutor(
            max_workers=n_workers
        ) as executor,
    ):
        futures = [
            executor.submit(reader, fetcher, i) for i in range(n_workers)
        ]
        reloads = 0
        try:
            started.wait()
            for k in range(2, 6):
                for ev in round_events:
                    ev.clear()
                _write_small_run(
                    tmp_path,
                    f'r{k}',
                    f'2026-09-29T{6 * (k % 4):02d}:00:00',
                    float(k),
                )
                reloads += int(fetcher.reload_if_changed())
                for ev in round_events:
                    assert ev.wait(timeout=10.0)
        finally:
            stop.set()
        for future in futures:
            future.result()

    assert reloads == 4
    assert all(count > 0 for count in completed), completed


@pytest.mark.canary
@pytest.mark.integration
@pytest.mark.skipif(
    os.environ.get('OPENHYDRONET_RUN_CANARY') != '1',
    reason='Live canary check requires OPENHYDRONET_RUN_CANARY=1.',
)
def test_canary_dynamical_stac_catalog_reachable() -> None:
    """Live canary check verifying dynamical.org STAC catalog is reachable."""
    with urllib.request.urlopen(STAC_CATALOG_URL, timeout=15) as resp:  # noqa: S310
        catalog_json = json.loads(resp.read().decode('utf-8'))
    assert catalog_json.get('id') == 'dynamical-org'
    if importlib.util.find_spec('pystac') is not None:
        cat = wf.open_dynamical_catalog()
        assert cat is not None
        child = cat.get_child('noaa-gfs-forecast')
        assert child is not None


@pytest.mark.unit
def test_to_xarray_physical_units_cf_attrs_no_lead0_dup_and_netcdf_roundtrip(
    main_fetcher: WeatherDataFetcher, tmp_path: Path
) -> None:
    """Verifies CF attrs, direct lead-0 read, tz-naive UTC, and to_netcdf."""
    ds = main_fetcher.to_xarray('ecmwf_ifs')

    for var_name in (
        'precipitation',
        'temperature',
        'pressure',
        'wind_u',
        'wind_v',
    ):
        assert var_name in ds
    assert ds['precipitation'].attrs['units'] == 'mm/h'
    assert ds['temperature'].attrs['units'] == 'degC'
    assert ds['pressure'].dtype == np.float32
    np.testing.assert_allclose(
        ds['pressure'].isel(lead_time=1).to_numpy(),
        _mslp_plane(1).astype(np.float32) + MSLP_OFFSET_HPA,
        atol=1e-4,
    )

    # Lead 0 precipitation must read plane 0 directly (zeros), not plane 1.
    p0 = ds['precipitation'].isel(lead_time=0).to_numpy()
    p1 = ds['precipitation'].isel(lead_time=1).to_numpy()
    assert float(np.abs(p0).max()) == 0.0
    assert float(np.abs(p1).max()) > 0.0
    np.testing.assert_array_equal(p1, _precip_plane(1).astype(np.float32))

    # Standard CF coordinate attributes and tz-naive UTC valid_time.
    assert ds['latitude'].attrs['units'] == 'degrees_north'
    assert ds['latitude'].attrs['standard_name'] == 'latitude'
    assert ds['latitude'].attrs['long_name'] == 'Latitude'
    assert ds['longitude'].attrs['units'] == 'degrees_east'
    assert ds['longitude'].attrs['standard_name'] == 'longitude'
    assert ds['longitude'].attrs['long_name'] == 'Longitude'
    assert ds['lead_time'].attrs['standard_name'] == 'forecast_period'
    assert ds['lead_time'].attrs['long_name'] == 'Forecast lead time'
    assert ds['valid_time'].attrs['standard_name'] == 'time'
    assert ds['valid_time'].attrs['long_name'] == 'Valid time (UTC)'
    assert ds['valid_time'].dtype == np.dtype('datetime64[ns]')

    assert ds.sizes['latitude'] == 721
    assert ds.sizes['longitude'] == 1440
    assert ds.lead_time.to_numpy()[0] == pd.Timedelta(hours=0)
    assert 'init_time' in ds.attrs

    # Round-trip through NetCDF on a compact slice (fast, full codec check).
    nc_path = tmp_path / 'ifs.nc'
    small_ds = ds.isel(latitude=slice(0, 4), longitude=slice(0, 4))
    small_ds.to_netcdf(nc_path)
    with xr.open_dataset(nc_path) as reopened:
        assert reopened['valid_time'].dtype == np.dtype('datetime64[ns]')
        assert reopened['latitude'].attrs['units'] == 'degrees_north'
        assert reopened['longitude'].attrs['units'] == 'degrees_east'
        assert reopened['lead_time'].attrs['standard_name'] == 'forecast_period'
        np.testing.assert_array_equal(
            reopened['precipitation'].to_numpy(),
            small_ds['precipitation'].to_numpy(),
        )


@pytest.mark.unit
def test_to_xarray_unsynced_model_raises_file_not_found(
    main_fetcher: WeatherDataFetcher,
) -> None:
    """Unsynced models raise FileNotFoundError instead of TypeError."""
    with pytest.raises(FileNotFoundError, match='no synced data'):
        main_fetcher.to_xarray('noaa_gfs')
    with pytest.raises(ValueError, match='Unknown weather model'):
        main_fetcher.to_xarray('graphcast')
    with pytest.raises(ValueError, match='Unsupported xarray variable'):
        main_fetcher.to_xarray('ecmwf_ifs', variables=['humidity'])


@pytest.mark.unit
def test_to_xarray_precip_only_and_partial_models(
    tmp_path: Path,
    main_fetcher: WeatherDataFetcher,
) -> None:
    """Precip-only (nasa_imerg, noaa_cpc) and partial models export cleanly."""
    gefs_ds = main_fetcher.to_xarray('noaa_gefs')
    assert set(gefs_ds.data_vars) == {'precipitation', 'temperature'}
    with pytest.raises(FileNotFoundError):
        main_fetcher.to_xarray('noaa_gefs', variables=['wind_u'])

    imerg_leads = [0, 3, 6]
    imerg_planes = [
        np.zeros((N_LAT, N_LON), dtype=np.float16),
        np.full((N_LAT, N_LON), 1.5, dtype=np.float16),
        np.full((N_LAT, N_LON), 2.5, dtype=np.float16),
    ]
    cpc_leads = [0, 24, 48]
    cpc_land = np.full((N_LAT, N_LON), np.nan, dtype=np.float16)
    cpc_land[:, N_LON // 2 :] = 3.0
    cpc_zero = np.where(
        np.isfinite(cpc_land), np.float16(0.0), np.float16(np.nan)
    )
    _write_run(
        tmp_path,
        '20260929T120000Z',
        {
            'nasa_imerg': (
                'nasa_imerg_analysis_early',
                imerg_leads,
                {'precip': imerg_planes},
            ),
            'noaa_cpc': (
                'noaa_cpc_unified_gauge_precip',
                cpc_leads,
                {'precip': [cpc_zero, cpc_land, cpc_land]},
            ),
        },
        downloaded='2026-09-29T12:05:00Z',
    )

    with WeatherDataFetcher(tmp_path) as fetcher:
        imerg_ds = fetcher.to_xarray('nasa_imerg')
        assert list(imerg_ds.data_vars) == ['precipitation']
        assert imerg_ds['precipitation'].shape == (3, N_LAT, N_LON)
        assert imerg_ds['precipitation'].attrs['units'] == 'mm/h'
        assert float(imerg_ds['precipitation'].to_numpy()[0, 10, 10]) == 0.0
        assert float(imerg_ds['precipitation'].to_numpy()[2, 10, 10]) == 2.5

        cpc_ds = fetcher.to_xarray('noaa_cpc')
        assert list(cpc_ds.data_vars) == ['precipitation']
        assert cpc_ds['precipitation'].shape == (3, N_LAT, N_LON)
        assert np.isnan(cpc_ds['precipitation'].to_numpy()[1, 10, 10])
        assert (
            float(cpc_ds['precipitation'].to_numpy()[1, 10, N_LON - 1]) == 3.0
        )

        with pytest.raises(FileNotFoundError):
            fetcher.to_xarray('nasa_imerg', variables=['temperature'])


@pytest.mark.unit
def test_extract_point_value_accumulated_precip_returns_cumulative_mm() -> None:
    """accumulated_precip point probe returns cumulative mm, not mm/h rate."""
    rate_mmh = 2.0
    planes = np.stack(
        [
            np.zeros((N_LAT, N_LON), dtype=np.float16),
            np.full((N_LAT, N_LON), rate_mmh, dtype=np.float16),
            np.full((N_LAT, N_LON), rate_mmh, dtype=np.float16),
            np.full((N_LAT, N_LON), rate_mmh, dtype=np.float16),
        ],
        axis=0,
    )
    planes[:, 0, 0] = np.nan
    arrays = {'ecmwf_ifs_precip': planes}
    stream_info = {
        'ecmwf_ifs_precip': {
            'lead_hours': (0, 3, 6, 9),
            'archived_run': True,
            'offset': 0.0,
        }
    }
    assert (
        extract_point_value(
            arrays, stream_info, 'ecmwf_ifs', 'precipitation', 9.0, 0.0, 0.0
        )
        == rate_mmh
    )
    assert (
        extract_point_value(
            arrays,
            stream_info,
            'ecmwf_ifs',
            'accumulated_precip',
            9.0,
            0.0,
            0.0,
        )
        == 18.0
    )
    assert (
        extract_point_value(
            arrays,
            stream_info,
            'ecmwf_ifs',
            'accumulated_precip',
            0.0,
            0.0,
            0.0,
        )
        == 0.0
    )
    assert (
        extract_point_value(
            arrays,
            stream_info,
            'ecmwf_ifs',
            'accumulated_precip',
            12.0,
            0.0,
            0.0,
        )
        is None
    )
    assert (
        extract_point_value(
            arrays,
            stream_info,
            'ecmwf_ifs',
            'accumulated_precip',
            9.0,
            90.0,
            -180.0,
        )
        is None
    )


@pytest.mark.unit
def test_get_sync_status_passthrough_auto_update_false_and_corrupt_file(
    tmp_path: Path,
) -> None:
    """get_sync_status passes through full fields, keeps auto_update False."""
    run_dir = _write_small_run(tmp_path, 'r1', INIT_TIME, rain_mmh=2.0)
    status_path = tmp_path / SYNC_STATUS_FILE

    with WeatherDataFetcher(tmp_path) as fetcher:
        missing = fetcher.get_sync_status()
        assert missing['sync_status_found'] is False
        assert missing['auto_update'] is False
        assert missing['last_result'] == 'never'
        assert missing['message'] == 'No synchronization has run yet.'
        assert missing['models'] == {}
        assert missing['errors'] == {}
        assert missing['sources'] == {}
        assert missing['data_dir'] == str(run_dir.resolve())

        payload = {
            'last_check_utc': '2026-09-29T04:00:00Z',
            'last_success_utc': '2026-09-29T04:00:00Z',
            'last_result': 'partial',
            'message': 'Downloaded ecmwf_aifs; failed noaa_gfs',
            'source': 'dynamical.org',
            'sources': {
                'ecmwf_aifs': 'dynamical.org',
                'noaa_gfs': 'dynamical.org',
            },
            'models': {'ecmwf_aifs': {'init_time': f'{INIT_TIME}Z'}},
            'errors': {'noaa_gfs': 'timeout'},
            'updated_models': ['ecmwf_aifs'],
            'auto_update': True,  # must never override standalone False
        }
        status_path.write_text(json.dumps(payload), encoding='utf-8')
        loaded = fetcher.get_sync_status()
        assert loaded['sync_status_found'] is True
        assert loaded['auto_update'] is False
        assert loaded['last_result'] == 'partial'
        assert loaded['message'] == payload['message']
        assert loaded['source'] == 'dynamical.org'
        assert loaded['sources'] == payload['sources']
        assert loaded['models'] == payload['models']
        assert loaded['errors'] == payload['errors']
        assert loaded['updated_models'] == ['ecmwf_aifs']
        assert loaded['data_dir'] == str(run_dir.resolve())

        # Corrupt/truncated JSON never crashes get_sync_status().
        status_path.write_text('{"last_result": "up', encoding='utf-8')
        corrupt = fetcher.get_sync_status()
        assert corrupt['sync_status_found'] is False
        assert corrupt['auto_update'] is False
        assert corrupt['last_result'] == 'never'
        assert corrupt['message'] == 'No synchronization has run yet.'


@pytest.mark.unit
def test_load_stream_state_captures_signature_before_scan_and_guards_stat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Signature is captured before scan_streams and stat OSError returns 0."""
    from frontend.weather_fetcher import fetcher as fetcher_mod  # noqa: PLC0415

    run_dir = tmp_path / 'run1'
    run_dir.mkdir()
    meta = run_dir / 'latest_dynamical_meta.json'
    meta.write_text('{}', encoding='utf-8')
    os.utime(meta, ns=(1_000_000, 1_000_000))

    real_scan = fetcher_mod.scan_streams
    bumped = False

    def racing_scan(target: str | Path) -> Any:  # noqa: ANN401
        nonlocal bumped
        res = real_scan(target)
        if not bumped:
            bumped = True
            os.utime(meta, ns=(2_000_000, 2_000_000))
        return res

    monkeypatch.setattr(fetcher_mod, 'scan_streams', racing_scan)
    with WeatherDataFetcher(run_dir) as fetcher:
        assert fetcher.reload_if_changed() is True

    real_stat = Path.stat

    def failing_stat(self: Path, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        if self.name == 'latest_dynamical_meta.json':
            raise OSError('transient stat error')
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, 'stat', failing_stat)
    assert fetcher_mod.dir_signature(run_dir) == (str(run_dir.resolve()), 0)


@pytest.mark.unit
def test_custom_grid_oom_guard_rejects_oversized_axes(
    main_fetcher: WeatherDataFetcher,
) -> None:
    """Custom lats/lons exceeding the grid cell cap raise ValueError."""
    huge_lats = np.linspace(90.0, -90.0, 2500)
    huge_lons = np.linspace(-180.0, 179.0, 2500)
    arrays, stream_info = main_fetcher.snapshot()

    with pytest.raises(ValueError, match='exceeds maximum'):
        main_fetcher.fetch_forecast_grid(
            'ecmwf_ifs', 'temperature', 0, lats=huge_lats, lons=huge_lons
        )
    with pytest.raises(ValueError, match='exceeds maximum'):
        sample_stream_grid(
            arrays, stream_info, 'ecmwf_ifs_temp', 0, huge_lats, huge_lons
        )
    with pytest.raises(ValueError, match='exceeds maximum'):
        bilinear_sample_grid(arrays['ecmwf_ifs_temp'][0], huge_lats, huge_lons)
