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
"""Hermetic unit tests for real-time weather forecast Zarr extraction."""

from __future__ import annotations

import dataclasses
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from shapely.geometry import Polygon, mapping

from frontend import _zarr_common as zc
from frontend import forecast_zarr as fz
from frontend.forecast_zarr import (
    DYNAMICAL_DATASET_IDS,
    DYNAMICAL_GRAPHCAST_DATASET_ID,
    DYNAMICAL_HRES_DATASET_ID,
    FORECAST_FEATURE_SPECS,
    ForecastZarrExtractor,
    _checkout_dynamical_datasets,
    _resolve_lead_hours,
    reset_dynamical_cache,
)
from frontend.profile_manager import ProfileManager

if TYPE_CHECKING:
    from collections.abc import Callable

_EXPECTED_HORIZON_5 = 5
_EXPECTED_HORIZON_10 = 10
_EXPECTED_HORIZON_15 = 15
_EXPECTED_BATCH_BASINS = 2
_EXPECTED_FEATURES_COUNT = 7
_SECONDS_PER_DAY = 86400.0

_LEGACY_UNPUBLISHED_IDS = (
    'ecmwf-ifs-hres-forecast',
    'google-graphcast-forecast',
)

# Published ``dynamical_catalog.list()`` snapshot used for hermetic tests.
_DYNAMICAL_CATALOG_SNAPSHOT: tuple[str, ...] = (
    'dwd-icon-eu-forecast-5-day',
    'eccc-hrdps-forecast',
    'ecmwf-aifs-ens-forecast',
    'ecmwf-aifs-single-forecast',
    'ecmwf-aifs-single-forecast-virtual',
    'ecmwf-ifs-ens-forecast-15-day-0-25-degree',
    'ecmwf-ifs-ens-forecast-46-day-6-hourly-1-5-degree',
    'ecmwf-ifs-ens-forecast-46-day-daily-1-5-degree',
    'nasa-imerg-analysis-early',
    'nasa-imerg-analysis-late',
    'noaa-gefs-analysis',
    'noaa-gefs-analysis-0-25-degree-virtual',
    'noaa-gefs-forecast-10-day-0-25-degree-virtual',
    'noaa-gefs-forecast-16-day-0-5-degree-virtual',
    'noaa-gefs-forecast-35-day',
    'noaa-gefs-forecast-35-day-0-5-degree-virtual',
    'noaa-gfs-analysis',
    'noaa-gfs-analysis-virtual',
    'noaa-gfs-forecast',
    'noaa-gfs-forecast-virtual',
    'noaa-hrrr-analysis',
    'noaa-hrrr-analysis-virtual',
    'noaa-hrrr-forecast-18-hour-virtual',
    'noaa-hrrr-forecast-48-hour',
    'noaa-hrrr-forecast-48-hour-virtual',
    'noaa-mrms-conus-analysis-hourly',
    'noaa-refs-forecast-3-hourly-virtual',
    'noaa-refs-forecast-hourly-virtual',
    'noaa-rrfs-ens-forecast-virtual',
    'noaa-rrfs-forecast-18-hour-virtual',
    'noaa-rrfs-forecast-84-hour-virtual',
    'noaa-rrfs-forecast-sub-hourly-virtual',
)


class _UnknownDatasetError(ValueError):
    """Stand-in for ``dynamical_catalog.exceptions.UnknownDatasetError``."""


@dataclasses.dataclass
class _MockDynamicalCatalog:
    """Hermetic stand-in for the ``dynamical_catalog`` module."""

    datasets: tuple[str, ...]
    opener: Callable[[str], xr.Dataset]
    opened: list[str] = dataclasses.field(default_factory=list)

    def list(self) -> list[str]:
        return list(self.datasets)

    def open(self, dataset_id: str, **_kwargs: object) -> xr.Dataset:
        if dataset_id not in self.datasets:
            raise _UnknownDatasetError(f'Unknown dataset {dataset_id!r}')
        self.opened.append(dataset_id)
        return self.opener(dataset_id)


def _build_dynamical_like_datasets(  # noqa: PLR0913
    *,
    include_net_radiation: bool,
    control_temperature_c: float = 12.0,
    perturbed_temperature_c: float = 30.0,
    member_coords: np.ndarray | None = None,
    hres_init_times: list[str] | None = None,
    gc_init_times: list[str] | None = None,
    lead_hours: np.ndarray | None = None,
    lead_units: str | None = 'timedelta',
) -> tuple[xr.Dataset, xr.Dataset]:
    """Build IFS-ENS-like (HRES stand-in) and AIFS-like forecast datasets."""
    h_inits = pd.DatetimeIndex(
        hres_init_times or ['2026-10-13T00:00:00', '2026-10-14T00:00:00']
    )
    g_inits = pd.DatetimeIndex(
        gc_init_times or ['2026-10-13T00:00:00', '2026-10-14T00:00:00']
    )
    hours_arr = (
        lead_hours
        if lead_hours is not None
        else np.arange(6, 49, 6, dtype=np.int64)
    )
    if lead_units == 'timedelta':
        lead_coord: Any = pd.to_timedelta(hours_arr, unit='h')
    elif lead_units is None:
        lead_coord = ('lead_time', hours_arr)
    else:
        lead_coord = ('lead_time', hours_arr, {'units': lead_units})

    lats = np.arange(41.5, 38.9, -0.25, dtype=np.float64)
    lons = np.arange(-88.0, -85.4, 0.25, dtype=np.float64)
    members = (
        member_coords
        if member_coords is not None
        else np.array([0, 1], dtype=np.int64)
    )
    n_members = len(members)
    ens_dims = [
        'init_time',
        'lead_time',
        'ensemble_member',
        'latitude',
        'longitude',
    ]
    ens_shape = (
        len(h_inits),
        len(hours_arr),
        n_members,
        len(lats),
        len(lons),
    )

    def _ens(value: float, units: str) -> tuple[list[str], np.ndarray, dict]:
        return (
            ens_dims,
            np.full(ens_shape, value, dtype=np.float32),
            {'units': units},
        )

    temperature = np.full(ens_shape, perturbed_temperature_c, dtype=np.float32)
    for m_idx, member_id in enumerate(members):
        if member_id == 0:
            temperature[:, :, m_idx, :, :] = control_temperature_c
    # Make distinct init times observable for staggered-init tests.
    for init_idx in range(len(h_inits)):
        temperature[init_idx, :, :, :, :] += float(init_idx)

    precip_rate = np.float32(1.0 / _SECONDS_PER_DAY)
    hres_vars: dict[str, Any] = {
        'temperature_2m': (ens_dims, temperature, {'units': 'degree_Celsius'}),
        'precipitation_surface': _ens(precip_rate, 'kg m-2 s-1'),
        'pressure_surface': _ens(101325.0, 'Pa'),
        'downward_short_wave_radiation_flux_surface': _ens(250.0, 'W m-2'),
        'downward_long_wave_radiation_flux_surface': _ens(320.0, 'W m-2'),
    }
    if include_net_radiation:
        hres_vars['hres_surface_net_solar_radiation'] = _ens(210.0, 'W/m^2')
        hres_vars['hres_surface_net_thermal_radiation'] = _ens(-65.0, 'W/m^2')

    ds_hres = xr.Dataset(
        data_vars=hres_vars,
        coords={
            'init_time': h_inits,
            'lead_time': lead_coord,
            'ensemble_member': members,
            'latitude': lats,
            'longitude': lons,
        },
    )

    det_dims = ['init_time', 'lead_time', 'latitude', 'longitude']
    det_shape = (len(g_inits), len(hours_arr), len(lats), len(lons))
    ds_aifs = xr.Dataset(
        data_vars={
            'temperature_2m': (
                det_dims,
                np.full(det_shape, 9.5, dtype=np.float32),
                {'units': 'degree_Celsius'},
            ),
            'precipitation_surface': (
                det_dims,
                np.full(det_shape, precip_rate, dtype=np.float32),
                {'units': 'kg m-2 s-1'},
            ),
        },
        coords={
            'init_time': g_inits,
            'lead_time': lead_coord,
            'latitude': lats,
            'longitude': lons,
        },
    )
    return ds_hres, ds_aifs


def _build_forecast_datasets(
    n_lead_days: int = 15,
    init_time: str = '2026-05-10T00:00:00',
    *,
    lons: np.ndarray | None = None,
    lats: np.ndarray | None = None,
) -> tuple[xr.Dataset, xr.Dataset]:
    """Build deterministic gridded HRES and GraphCast datasets for testing."""
    init_times = pd.DatetimeIndex([init_time])
    lead_days = np.arange(1, n_lead_days + 1, dtype=np.int64)
    lat_arr = (
        lats if lats is not None else np.linspace(41.5, 39.0, 11, dtype=float)
    )
    lon_arr = (
        lons if lons is not None else np.linspace(-88.0, -85.5, 11, dtype=float)
    )
    shape_4d = (1, n_lead_days, len(lat_arr), len(lon_arr))

    ds_hres = xr.Dataset(
        data_vars={
            'hres_surface_net_solar_radiation': (
                ['init_time', 'lead_time', 'latitude', 'longitude'],
                np.full(shape_4d, 210.0, dtype=np.float32),
                {'units': 'W/m^2'},
            ),
            'hres_surface_net_thermal_radiation': (
                ['init_time', 'lead_time', 'latitude', 'longitude'],
                np.full(shape_4d, -65.0, dtype=np.float32),
                {'units': 'W/m^2'},
            ),
            'pressure_surface': (
                ['init_time', 'lead_time', 'latitude', 'longitude'],
                np.full(shape_4d, 101325.0, dtype=np.float32),
                {'units': 'Pa'},
            ),
            'hres_temperature_2m': (
                ['init_time', 'lead_time', 'latitude', 'longitude'],
                np.full(shape_4d, 18.5, dtype=np.float32),
                {'units': 'degC'},
            ),
            'hres_total_precipitation': (
                ['init_time', 'lead_time', 'latitude', 'longitude'],
                np.full(shape_4d, 6.0, dtype=np.float32),
                {'units': 'mm/day'},
            ),
        },
        coords={
            'init_time': init_times,
            'lead_time': ('lead_time', lead_days, {'units': 'days'}),
            'latitude': lat_arr,
            'longitude': lon_arr,
        },
    )

    ds_graphcast = xr.Dataset(
        data_vars={
            'graphcast_temperature_2m': (
                ['init_time', 'lead_time', 'latitude', 'longitude'],
                np.full(shape_4d, 17.25, dtype=np.float32),
                {'units': 'degC'},
            ),
            'graphcast_total_precipitation': (
                ['init_time', 'lead_time', 'latitude', 'longitude'],
                np.full(shape_4d, 5.5, dtype=np.float32),
                {'units': 'mm/day'},
            ),
        },
        coords={
            'init_time': init_times,
            'lead_time': ('lead_time', lead_days, {'units': 'days'}),
            'latitude': lat_arr,
            'longitude': lon_arr,
        },
    )
    return ds_hres, ds_graphcast


@pytest.mark.unit
class ForecastZarrTest(unittest.TestCase):
    """Tests hermetic forecast Zarr extraction, units, and valid dates."""

    def setUp(self) -> None:
        """Set up temporary directory, Zarr v2 fixtures, and test polygons."""
        super().setUp()
        self.addCleanup(reset_dynamical_cache)
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root_path = Path(self.temp_dir.name)
        self.profile_mgr = ProfileManager(profiles_dir=self.root_path)

        ds_hres, ds_graphcast = _build_forecast_datasets(n_lead_days=15)
        self.hres_zarr = self.root_path / 'hres_fixture.zarr'
        self.gc_zarr = self.root_path / 'graphcast_fixture.zarr'
        ds_hres.to_zarr(
            str(self.hres_zarr), mode='w', zarr_format=2, consolidated=True
        )
        ds_graphcast.to_zarr(
            str(self.gc_zarr), mode='w', zarr_format=2, consolidated=True
        )

        self.poly1 = Polygon(
            [
                (-86.4, 40.7),
                (-86.1, 40.7),
                (-86.1, 40.9),
                (-86.4, 40.9),
                (-86.4, 40.7),
            ]
        )
        self.feat1 = {
            'type': 'Feature',
            'geometry': mapping(self.poly1),
            'properties': {
                'catchment_id': 'WABASH_LOGANSPORT',
                'name': 'Wabash River at Logansport, IN',
                'area_km2': 3120.0,
                'outlet': {'latitude': 40.75, 'longitude': -86.37},
            },
        }

        self.poly2 = Polygon(
            [
                (-87.5, 39.4),
                (-87.2, 39.4),
                (-87.2, 39.6),
                (-87.5, 39.6),
                (-87.5, 39.4),
            ]
        )
        self.feat2 = {
            'type': 'Feature',
            'geometry': mapping(self.poly2),
            'properties': {
                'catchment_id': 'WABASH_TERRE_HAUTE',
                'name': 'Wabash River at Terre Haute, IN',
                'area_km2': 7850.0,
                'outlet': {'latitude': 39.46, 'longitude': -87.41},
            },
        }

    def test_exact_variable_names_match_config(self) -> None:
        """Test that all 7 canonical variables and units are defined."""
        required_features = {
            'hres_surface_net_solar_radiation',
            'hres_surface_net_thermal_radiation',
            'hres_surface_pressure',
            'hres_temperature_2m',
            'hres_total_precipitation',
            'graphcast_temperature_2m',
            'graphcast_total_precipitation',
        }
        assert set(FORECAST_FEATURE_SPECS.keys()) == required_features
        assert FORECAST_FEATURE_SPECS['hres_surface_pressure']['units'] == 'kPa'
        assert (
            FORECAST_FEATURE_SPECS['hres_total_precipitation']['units']
            == 'mm/day'
        )
        assert (
            FORECAST_FEATURE_SPECS['hres_surface_net_thermal_radiation'][
                'standard_name'
            ]
            == 'surface_net_thermal_radiation_flux'
        )

    def test_single_basin_forecast_extraction(self) -> None:
        """Test single-catchment extraction, kPa units, and D+(k-1) dates."""
        forecast_dir = self.profile_mgr.get_forecast_dir('user_alice')
        extractor = ForecastZarrExtractor(
            output_dir=forecast_dir,
            hres_zarr_uri=self.hres_zarr,
            graphcast_zarr_uri=self.gc_zarr,
        )

        res = extractor.fetch_and_archive(
            catchment_feature=self.feat1,
            horizon_days=_EXPECTED_HORIZON_10,
        )

        assert res['status'] == 'success'
        assert res['catchment_id'] == 'WABASH_LOGANSPORT'
        zarr_path = Path(res['zarr_path'])
        assert zarr_path.exists()
        assert (zarr_path / '.zmetadata').is_file()
        assert zarr_path.name == 'forecast_latest.zarr'
        assert res['size_kb'] > 0
        assert not (forecast_dir / 'WABASH_LOGANSPORT').exists()
        json.dumps(res, allow_nan=False)

        with xr.open_zarr(
            str(zarr_path), consolidated=True, decode_timedelta=False
        ) as ds:
            assert 'basin' in ds.dims
            assert 'date' in ds.dims
            assert 'lead_time' in ds.dims
            assert list(ds.lead_time.to_numpy()) == list(range(1, 11))
            assert ds.lead_time.attrs.get('units') == 'days'
            assert ds['basin'].encoding.get('chunks') == (1,)
            assert ds['hres_total_precipitation'].encoding.get('chunks') == (
                1,
                1,
                _EXPECTED_HORIZON_10,
            )
            assert ds['latitude'].encoding.get('chunks') == (1,)
            assert ds.attrs.get('source_platform') == 'explicit forecast store'
            assert ds.attrs.get('hres_source_dataset') == str(self.hres_zarr)

            for feat in FORECAST_FEATURE_SPECS:
                assert feat in ds.data_vars
                assert ds[feat].shape == (1, 1, _EXPECTED_HORIZON_10)
                assert '_ARRAY_DIMENSIONS' not in ds[feat].attrs

            assert 'total_precipitation' not in ds.data_vars
            assert 'temperature_2m' not in ds.data_vars
            assert '2m_temperature' not in ds.data_vars

            assert ds['hres_surface_pressure'].attrs.get('units') == 'kPa'
            np.testing.assert_allclose(
                ds['hres_surface_pressure'].to_numpy(), 101.325, rtol=1e-4
            )
            np.testing.assert_allclose(
                ds['hres_surface_net_thermal_radiation'].to_numpy(),
                -65.0,
                rtol=1e-4,
            )

        meteogram = res['meteogram']
        assert meteogram['valid_times'][0] == '2026-05-10'
        assert meteogram['valid_times'][9] == '2026-05-19'
        assert (
            len(meteogram['hres']['precipitation_mm']) == _EXPECTED_HORIZON_10
        )
        assert (
            len(meteogram['graphcast']['precipitation_mm'])
            == _EXPECTED_HORIZON_10
        )

    def test_horizon_hours_120_yields_five_days(self) -> None:
        """Verify horizon_hours=120 maps to 5 forecast lead days."""
        extractor = ForecastZarrExtractor(
            output_dir=self.root_path / 'horizon_120',
            hres_zarr_uri=self.hres_zarr,
            graphcast_zarr_uri=self.gc_zarr,
        )
        res = extractor.fetch_and_archive(
            catchment_feature=self.feat1,
            horizon_hours=120,
        )
        assert res['status'] == 'success'
        assert res['horizon_days'] == _EXPECTED_HORIZON_5
        with xr.open_zarr(
            res['zarr_path'], consolidated=True, decode_timedelta=False
        ) as ds:
            assert len(ds['lead_time']) == _EXPECTED_HORIZON_5
            assert ds['hres_total_precipitation'].shape == (
                1,
                1,
                _EXPECTED_HORIZON_5,
            )

    def test_unsupported_model_or_step_interval_raises(self) -> None:
        """Verify unsupported model or step_interval_hours raise ValueError."""
        extractor = ForecastZarrExtractor(
            output_dir=self.root_path / 'bad_params',
            hres_zarr_uri=self.hres_zarr,
            graphcast_zarr_uri=self.gc_zarr,
        )
        with pytest.raises(ValueError, match='Unsupported model'):
            extractor.fetch_and_archive(
                catchment_feature=self.feat1, model='gfs'
            )
        with pytest.raises(ValueError, match='step_interval_hours'):
            extractor.fetch_and_archive(
                catchment_feature=self.feat1, step_interval_hours=6
            )

    def test_batch_multi_basin_and_duplicate_deduplication(self) -> None:
        """Verify multi-basin batch extraction and duplicate ID deduping."""
        forecast_dir = self.profile_mgr.get_forecast_dir('user_bob')
        extractor = ForecastZarrExtractor(
            output_dir=forecast_dir,
            hres_zarr_uri=self.hres_zarr,
            graphcast_zarr_uri=self.gc_zarr,
        )

        # Pass feat1 twice with updated area on second copy -> latest wins.
        feat1_updated = {
            **self.feat1,
            'properties': {**self.feat1['properties'], 'area_km2': 3333.0},
        }
        res = extractor.fetch_and_archive_batch(
            features=[self.feat1, self.feat2, feat1_updated],
            horizon_days=_EXPECTED_HORIZON_15,
        )

        assert res['status'] == 'success'
        assert res['count'] == _EXPECTED_BATCH_BASINS
        assert res['total_basins_in_master'] == _EXPECTED_BATCH_BASINS
        assert Path(res['master_zarr_path']).exists()

        with xr.open_zarr(
            res['master_zarr_path'], consolidated=True, decode_timedelta=False
        ) as master_ds:
            assert len(master_ds.basin) == _EXPECTED_BATCH_BASINS
            assert len(master_ds.lead_time) == _EXPECTED_HORIZON_15
            assert list(master_ds.basin.to_numpy()) == [
                'WABASH_LOGANSPORT',
                'WABASH_TERRE_HAUTE',
            ]
            np.testing.assert_allclose(
                master_ds['area_km2'].sel(basin='WABASH_LOGANSPORT').to_numpy(),
                3333.0,
            )
            for feat in FORECAST_FEATURE_SPECS:
                assert feat in master_ds.data_vars
                assert master_ds[feat].shape == (
                    _EXPECTED_BATCH_BASINS,
                    1,
                    _EXPECTED_HORIZON_15,
                )

    def test_0_360_longitude_grid_for_us_basin(self) -> None:
        """Verify [0, 360) forecast grids extract exact non-NaN US values."""
        lons_360 = np.linspace(272.0, 274.5, 11, dtype=np.float64)
        ds_hres, ds_gc = _build_forecast_datasets(n_lead_days=3, lons=lons_360)
        extractor = ForecastZarrExtractor(
            output_dir=self.root_path / 'grid_360',
            datasets={'hres': ds_hres, 'graphcast': ds_gc},
        )
        res = extractor.fetch_and_archive(
            catchment_feature=self.feat1, horizon_days=3
        )
        with xr.open_zarr(
            res['zarr_path'], consolidated=True, decode_timedelta=False
        ) as ds:
            np.testing.assert_allclose(
                ds['hres_total_precipitation'].to_numpy(), 6.0, rtol=1e-4
            )
            np.testing.assert_allclose(
                ds['graphcast_temperature_2m'].to_numpy(), 17.25, rtol=1e-4
            )

    def test_leading_zero_usgs_id_and_bytes_coord_merge(self) -> None:
        """Verify leading-zero IDs and Zarr v2 bytes coords merge cleanly."""
        out_dir = self.root_path / 'bytes_merge'
        out_dir.mkdir(parents=True, exist_ok=True)
        master_path = out_dir / 'forecast_latest.zarr'

        init_dt = pd.DatetimeIndex(['2026-05-10'])
        leads = np.arange(1, 4, dtype=np.int64)
        seed_vars = {
            feat: (
                ['basin', 'date', 'lead_time'],
                np.ones((1, 1, 3), dtype=np.float32),
            )
            for feat in FORECAST_FEATURE_SPECS
        }
        seed_vars.update(
            {
                'area_km2': (['basin'], np.array([100.0], dtype=np.float32)),
                'latitude': (['basin'], np.array([40.8], dtype=np.float32)),
                'longitude': (['basin'], np.array([-86.2], dtype=np.float32)),
            }
        )
        seed_ds = xr.Dataset(
            data_vars=seed_vars,
            coords={
                'basin': np.array([b'01013500'], dtype='|S8'),
                'basin_id': ('basin', np.array([b'01013500'], dtype='|S8')),
                'date': init_dt,
                'issue_time': ('date', init_dt),
                'lead_time': leads,
            },
        )
        seed_ds.to_zarr(
            str(master_path), mode='w', zarr_format=2, consolidated=True
        )

        extractor = ForecastZarrExtractor(
            output_dir=out_dir,
            hres_zarr_uri=self.hres_zarr,
            graphcast_zarr_uri=self.gc_zarr,
        )
        usgs_feat = {
            'type': 'Feature',
            'id': '01022500',
            'geometry': mapping(self.poly1),
            'properties': {'area_km2': 900.0},
        }
        res = extractor.fetch_and_archive(
            catchment_feature=usgs_feat, horizon_days=3
        )
        assert res['catchment_id'] == '01022500'
        assert res['total_basins_in_master'] == 2
        with xr.open_zarr(
            res['zarr_path'], consolidated=True, decode_timedelta=False
        ) as ds:
            assert list(ds.basin.to_numpy()) == ['01013500', '01022500']

    def test_staggered_init_times_align_to_common_cycle(self) -> None:
        """Verify staggered HRES/GraphCast cycles align without leakage."""
        # HRES has 13 00z, 14 00z, 14 06z; GraphCast has 13 00z, 14 00z.
        ds_hres, ds_aifs = _build_dynamical_like_datasets(
            include_net_radiation=True,
            control_temperature_c=10.0,
            hres_init_times=[
                '2026-10-13T00:00:00',
                '2026-10-14T00:00:00',
                '2026-10-14T06:00:00',
            ],
            gc_init_times=['2026-10-13T00:00:00', '2026-10-14T00:00:00'],
        )
        extractor = ForecastZarrExtractor(
            output_dir=self.root_path / 'staggered',
            datasets={'hres': ds_hres, 'graphcast': ds_aifs},
        )
        info = extractor.get_latest_issue_info()
        assert info['hres_latest_init_time'] == '2026-10-14T06:00:00'
        assert info['graphcast_latest_init_time'] == '2026-10-14T00:00:00'
        assert info['latest_issue_time'] == '2026-10-14T00:00:00'

        res = extractor.fetch_and_archive(
            catchment_feature=self.feat1, horizon_days=2
        )
        assert res['init_time'] == '2026-10-14T00:00:00'
        # Index 1 (Oct 14 00z) has temp = 10.0 + 1 = 11.0 (NOT Oct 14 06z = 12).
        with xr.open_zarr(
            res['zarr_path'], consolidated=True, decode_timedelta=False
        ) as ds:
            np.testing.assert_allclose(
                ds['hres_temperature_2m'].to_numpy()[0, 0, :], [11.0, 11.0]
            )

        # Disjoint init times must fail loudly.
        ds_hres_d, ds_aifs_d = _build_dynamical_like_datasets(
            include_net_radiation=True,
            hres_init_times=['2026-10-13T00:00:00'],
            gc_init_times=['2026-10-14T00:00:00'],
        )
        disjoint_extractor = ForecastZarrExtractor(
            output_dir=self.root_path / 'disjoint',
            datasets={'hres': ds_hres_d, 'graphcast': ds_aifs_d},
        )
        with pytest.raises(ValueError, match='no common initialization time'):
            disjoint_extractor.get_latest_issue_info()

    def test_ensemble_member_selected_by_label_not_position(self) -> None:
        """Verify control member 0 is chosen by label and fails if absent."""
        # Reordered members [2, 1, 0]: index 0 is perturbed, label 0 is control.
        ds_hres, ds_aifs = _build_dynamical_like_datasets(
            include_net_radiation=True,
            control_temperature_c=12.0,
            perturbed_temperature_c=35.0,
            member_coords=np.array([2, 1, 0], dtype=np.int64),
            hres_init_times=['2026-10-14T00:00:00'],
            gc_init_times=['2026-10-14T00:00:00'],
        )
        extractor = ForecastZarrExtractor(
            output_dir=self.root_path / 'reordered_members',
            datasets={'hres': ds_hres, 'graphcast': ds_aifs},
        )
        res = extractor.fetch_and_archive(
            catchment_feature=self.feat1, horizon_days=2
        )
        with xr.open_zarr(
            res['zarr_path'], consolidated=True, decode_timedelta=False
        ) as ds:
            np.testing.assert_allclose(
                ds['hres_temperature_2m'].to_numpy()[0, 0, :], [12.0, 12.0]
            )

        # Missing control member 0 must raise KeyError.
        ds_no_ctrl, ds_aifs2 = _build_dynamical_like_datasets(
            include_net_radiation=True,
            member_coords=np.array([1, 2], dtype=np.int64),
            hres_init_times=['2026-10-14T00:00:00'],
            gc_init_times=['2026-10-14T00:00:00'],
        )
        extractor_missing = ForecastZarrExtractor(
            output_dir=self.root_path / 'no_ctrl',
            datasets={'hres': ds_no_ctrl, 'graphcast': ds_aifs2},
        )
        with pytest.raises(KeyError, match='ensemble_member=0'):
            extractor_missing.fetch_and_archive(
                catchment_feature=self.feat1, horizon_days=2
            )

    def test_partial_day_precip_returns_nan_and_unitless_hours_preserved(
        self,
    ) -> None:
        """Verify partial 24h precip yields NaN and [0..24] hours stay hours."""
        # Unitless [0, 6, 12, 18, 24] hours must NOT be multiplied by 24!
        ds_hres_24, ds_aifs_24 = _build_dynamical_like_datasets(
            include_net_radiation=True,
            lead_hours=np.array([0, 6, 12, 18, 24], dtype=np.int64),
            lead_units=None,
            hres_init_times=['2026-10-14T00:00:00'],
            gc_init_times=['2026-10-14T00:00:00'],
        )
        extractor_24 = ForecastZarrExtractor(
            output_dir=self.root_path / 'unitless_hours',
            datasets={'hres': ds_hres_24, 'graphcast': ds_aifs_24},
        )
        res_24 = extractor_24.fetch_and_archive(
            catchment_feature=self.feat1, horizon_days=1
        )
        with xr.open_zarr(
            res_24['zarr_path'], consolidated=True, decode_timedelta=False
        ) as ds:
            np.testing.assert_allclose(
                ds['hres_total_precipitation'].to_numpy()[0, 0, 0],
                1.0,
                rtol=1e-5,
            )

        # Partial Day 2 ([6, 12, 18, 24, 30, 36]): Day 1 complete, Day 2 -> NaN.
        ds_hres_part, ds_aifs_part = _build_dynamical_like_datasets(
            include_net_radiation=True,
            lead_hours=np.array([6, 12, 18, 24, 30, 36], dtype=np.int64),
            lead_units='hours',
            hres_init_times=['2026-10-14T00:00:00'],
            gc_init_times=['2026-10-14T00:00:00'],
        )
        extractor_part = ForecastZarrExtractor(
            output_dir=self.root_path / 'partial_day',
            datasets={'hres': ds_hres_part, 'graphcast': ds_aifs_part},
        )
        res_part = extractor_part.fetch_and_archive(
            catchment_feature=self.feat1, horizon_days=2
        )
        json.dumps(res_part, allow_nan=False)
        with xr.open_zarr(
            res_part['zarr_path'], consolidated=True, decode_timedelta=False
        ) as ds:
            tp = ds['hres_total_precipitation'].to_numpy()[0, 0, :]
            np.testing.assert_allclose(tp[0], 1.0, rtol=1e-5)
            assert np.isnan(tp[1])

    def test_forecast_unit_conversions_and_nonuniform_steps(self) -> None:
        """Verify hPa->kPa, degK->degC, seconds leads, clamp, and 3h/6h mix."""
        init_times = pd.DatetimeIndex(['2026-10-14T00:00:00'])
        # Mixed 3h (0..12h) and 6h (12..24h) steps specified in seconds.
        lead_sec = np.array(
            [10800, 21600, 32400, 43200, 64800, 86400], dtype=np.int64
        )
        lats = np.linspace(41.5, 39.0, 11, dtype=np.float64)
        lons = np.linspace(-88.0, -85.5, 11, dtype=np.float64)
        shape_4d = (1, len(lead_sec), len(lats), len(lons))

        # 0-12h = 283.15 K (10 C), 12-24h = 293.15 K (20 C) -> weighted mean 15.
        temp_k = np.full(shape_4d, 283.15, dtype=np.float32)
        temp_k[:, 4:, :, :] = 293.15
        # Tiny negative precip packing noise -> clamped to 0.0.
        precip_m = np.full(shape_4d, -1e-7, dtype=np.float32)

        ds_hres = xr.Dataset(
            data_vars={
                'hres_surface_net_solar_radiation': (
                    ['init_time', 'lead_time', 'latitude', 'longitude'],
                    np.full(shape_4d, 200.0, dtype=np.float32),
                    {'units': 'W/m^2'},
                ),
                'hres_surface_net_thermal_radiation': (
                    ['init_time', 'lead_time', 'latitude', 'longitude'],
                    np.full(shape_4d, -50.0, dtype=np.float32),
                    {'units': 'W/m^2'},
                ),
                'surface_pressure': (
                    ['init_time', 'lead_time', 'latitude', 'longitude'],
                    np.full(shape_4d, 1013.25, dtype=np.float32),
                    {'units': 'hPa'},
                ),
                'temperature_2m': (
                    ['init_time', 'lead_time', 'latitude', 'longitude'],
                    temp_k,
                    {'units': 'degK'},
                ),
                'total_precipitation': (
                    ['init_time', 'lead_time', 'latitude', 'longitude'],
                    precip_m,
                    {'units': 'm'},
                ),
            },
            coords={
                'init_time': init_times,
                'lead_time': ('lead_time', lead_sec, {'units': 'seconds'}),
                'latitude': lats,
                'longitude': lons,
            },
        )
        ds_gc = xr.Dataset(
            data_vars={
                'temperature_2m': (
                    ['init_time', 'lead_time', 'latitude', 'longitude'],
                    np.full(shape_4d, 288.15, dtype=np.float32),
                    {'units': 'kelvin'},
                ),
                'total_precipitation': (
                    ['init_time', 'lead_time', 'latitude', 'longitude'],
                    np.full(shape_4d, 4.0 / _SECONDS_PER_DAY, dtype=np.float32),
                    {'units': 'kg m**-2 s**-1'},
                ),
            },
            coords={
                'init_time': init_times,
                'lead_time': ('lead_time', lead_sec, {'units': 'seconds'}),
                'latitude': lats,
                'longitude': lons,
            },
        )

        extractor = ForecastZarrExtractor(
            output_dir=self.root_path / 'units_nonuniform',
            datasets={'hres': ds_hres, 'graphcast': ds_gc},
        )
        res = extractor.fetch_and_archive(
            catchment_feature=self.feat1, horizon_days=1
        )
        with xr.open_zarr(
            res['zarr_path'], consolidated=True, decode_timedelta=False
        ) as ds:
            np.testing.assert_allclose(
                ds['hres_surface_pressure'].to_numpy()[0, 0, 0],
                101.325,
                rtol=1e-4,
            )
            np.testing.assert_allclose(
                ds['hres_temperature_2m'].to_numpy()[0, 0, 0],
                15.0,
                rtol=1e-4,
            )
            assert ds['hres_total_precipitation'].to_numpy()[0, 0, 0] == 0.0
            np.testing.assert_allclose(
                ds['graphcast_temperature_2m'].to_numpy()[0, 0, 0],
                15.0,
                rtol=1e-4,
            )
            np.testing.assert_allclose(
                ds['graphcast_total_precipitation'].to_numpy()[0, 0, 0],
                4.0,
                rtol=1e-4,
            )

    def test_latest_issue_info_query(self) -> None:
        """Test querying forecast metadata and latest issue time."""
        extractor = ForecastZarrExtractor(
            output_dir=self.root_path / 'info_query',
            hres_zarr_uri=self.hres_zarr,
            graphcast_zarr_uri=self.gc_zarr,
        )
        info = extractor.get_latest_issue_info()
        assert info['status'] == 'online'
        assert info['latest_issue_date'] == '2026-05-10'
        assert len(info['features']) == _EXPECTED_FEATURES_COUNT
        assert info['source'] == 'explicit'
        assert info['source_datasets'] == {
            'hres': str(self.hres_zarr),
            'graphcast': str(self.gc_zarr),
        }

    def test_missing_lead_steps_remain_nan_and_json_safe(self) -> None:
        """Verify missing lead steps remain NaN in Zarr and null in JSON."""
        ds_hres_short, ds_gc_short = _build_forecast_datasets(n_lead_days=3)
        extractor = ForecastZarrExtractor(
            output_dir=self.root_path / 'short_horizon',
            datasets={'hres': ds_hres_short, 'graphcast': ds_gc_short},
        )
        res = extractor.fetch_and_archive(
            catchment_feature=self.feat1,
            horizon_days=5,
        )
        encoded = json.dumps(res, allow_nan=False)
        assert 'null' in encoded
        with xr.open_zarr(
            res['zarr_path'], consolidated=True, decode_timedelta=False
        ) as ds:
            tp = ds['hres_total_precipitation'].to_numpy()[0, 0, :]
            t2m = ds['hres_temperature_2m'].to_numpy()[0, 0, :]
            np.testing.assert_allclose(tp[:3], [6.0, 6.0, 6.0])
            assert np.all(np.isnan(tp[3:]))
            assert np.all(np.isnan(t2m[3:]))

    def test_missing_catalog_or_store_raises(self) -> None:
        """Verify missing Zarr store or absent dynamical_catalog fails."""
        extractor = ForecastZarrExtractor(
            output_dir=self.root_path / 'missing_store',
            hres_zarr_uri=self.root_path / 'nonexistent_hres.zarr',
            graphcast_zarr_uri=self.gc_zarr,
        )
        with pytest.raises(FileNotFoundError):
            extractor.fetch_and_archive(
                catchment_feature=self.feat1, horizon_days=5
            )

        with mock.patch(
            'frontend.forecast_zarr.HAS_DYNAMICAL_CATALOG', new=False
        ):
            reset_dynamical_cache()
            no_cat = ForecastZarrExtractor(
                output_dir=self.root_path / 'no_catalog'
            )
            with pytest.raises(ImportError, match='dynamical'):
                no_cat.get_latest_issue_info()

    def test_missing_area_km2_raises_value_error(self) -> None:
        """Verify missing area_km2 in forecast feature raises ValueError."""
        extractor = ForecastZarrExtractor(
            output_dir=self.root_path / 'missing_area',
            hres_zarr_uri=self.hres_zarr,
            graphcast_zarr_uri=self.gc_zarr,
        )
        bad_feat = {
            'type': 'Feature',
            'geometry': mapping(self.poly1),
            'properties': {'catchment_id': 'NO_AREA'},
        }
        with pytest.raises(ValueError, match='area_km2'):
            extractor.fetch_and_archive(
                catchment_feature=bad_feat, horizon_days=5
            )

    def test_sub_80_percent_coverage_returns_nan(self) -> None:
        """Verify < 80% valid spatial coverage in forecast grid yields NaN."""
        ds_hres, ds_gc = _build_forecast_datasets(n_lead_days=5)
        hres_tp = ds_hres['hres_total_precipitation'].to_numpy().copy()
        hres_tp[:, :, :, :7] = np.nan
        ds_hres['hres_total_precipitation'] = (
            ds_hres['hres_total_precipitation'].dims,
            hres_tp,
            ds_hres['hres_total_precipitation'].attrs,
        )
        extractor = ForecastZarrExtractor(
            output_dir=self.root_path / 'sparse_forecast',
            datasets={'hres': ds_hres, 'graphcast': ds_gc},
        )
        wide_poly = Polygon(
            [
                (-87.9, 39.2),
                (-85.6, 39.2),
                (-85.6, 41.3),
                (-87.9, 41.3),
                (-87.9, 39.2),
            ]
        )
        wide_feat = {
            'type': 'Feature',
            'geometry': mapping(wide_poly),
            'properties': {
                'catchment_id': 'SPARSE_FORECAST_BASIN',
                'area_km2': 9500.0,
            },
        }
        res = extractor.fetch_and_archive(
            catchment_feature=wide_feat, horizon_days=5
        )
        json.dumps(res, allow_nan=False)
        with xr.open_zarr(
            res['zarr_path'], consolidated=True, decode_timedelta=False
        ) as ds:
            tp = ds['hres_total_precipitation'].to_numpy()
            assert np.all(np.isnan(tp))

    def _patch_dynamical_catalog(self, catalog: _MockDynamicalCatalog) -> None:
        """Install ``catalog`` as ``dynamical_catalog`` and reset cache."""
        reset_dynamical_cache()
        self.addCleanup(reset_dynamical_cache)
        for patcher in (
            mock.patch.dict(sys.modules, {'dynamical_catalog': catalog}),
            mock.patch(
                'frontend.forecast_zarr.HAS_DYNAMICAL_CATALOG', new=True
            ),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_configured_dataset_ids_are_published_catalog_entries(
        self,
    ) -> None:
        """Verify configured IDs are published and legacy IDs are not."""
        for dataset_id in DYNAMICAL_DATASET_IDS.values():
            assert dataset_id in _DYNAMICAL_CATALOG_SNAPSHOT
        for legacy_id in _LEGACY_UNPUBLISHED_IDS:
            assert legacy_id not in _DYNAMICAL_CATALOG_SNAPSHOT
            assert legacy_id not in DYNAMICAL_DATASET_IDS.values()

    def test_forecast_info_opens_published_dynamical_datasets(self) -> None:
        """Verify forecast info resolves through published catalog IDs."""
        ds_hres, ds_aifs = _build_dynamical_like_datasets(
            include_net_radiation=False
        )
        by_id = {
            DYNAMICAL_HRES_DATASET_ID: ds_hres,
            DYNAMICAL_GRAPHCAST_DATASET_ID: ds_aifs,
        }
        catalog = _MockDynamicalCatalog(
            datasets=_DYNAMICAL_CATALOG_SNAPSHOT,
            opener=lambda dataset_id: by_id[dataset_id],
        )
        self._patch_dynamical_catalog(catalog)

        extractor = ForecastZarrExtractor(output_dir=self.root_path / 'live')
        info = extractor.get_latest_issue_info()

        assert catalog.opened == [
            DYNAMICAL_HRES_DATASET_ID,
            DYNAMICAL_GRAPHCAST_DATASET_ID,
        ]
        assert info['status'] == 'online'
        assert info['source'] == 'dynamical.org'
        assert info['source_datasets'] == {
            'hres': 'ecmwf-ifs-ens-forecast-15-day-0-25-degree',
            'graphcast': 'ecmwf-aifs-single-forecast',
        }
        assert info['models'] == [
            DYNAMICAL_HRES_DATASET_ID,
            DYNAMICAL_GRAPHCAST_DATASET_ID,
        ]
        assert info['hres_latest_init_time'] == '2026-10-14T00:00:00'
        assert info['graphcast_latest_init_time'] == '2026-10-14T00:00:00'
        assert info['latest_issue_date'] == '2026-10-14'
        assert len(info['features']) == _EXPECTED_FEATURES_COUNT

        # A second call within the TTL is served from the session cache.
        extractor.get_latest_issue_info()
        assert len(catalog.opened) == len(DYNAMICAL_DATASET_IDS)

    def test_unpublished_dataset_id_fails_before_open(self) -> None:
        """Verify a retired catalog ID raises a descriptive error pre-open."""
        _, ds_aifs = _build_dynamical_like_datasets(include_net_radiation=False)
        catalog = _MockDynamicalCatalog(
            datasets=tuple(
                dataset_id
                for dataset_id in _DYNAMICAL_CATALOG_SNAPSHOT
                if dataset_id != DYNAMICAL_HRES_DATASET_ID
            ),
            opener=lambda _dataset_id: ds_aifs,
        )
        self._patch_dynamical_catalog(catalog)

        extractor = ForecastZarrExtractor(output_dir=self.root_path / 'gone')
        with pytest.raises(RuntimeError, match=DYNAMICAL_HRES_DATASET_ID):
            extractor.get_latest_issue_info()
        assert catalog.opened == []

    def test_partial_explicit_sources_raise_value_error(self) -> None:
        """Verify one explicit store is never paired with a catalog dataset."""
        extractor = ForecastZarrExtractor(
            output_dir=self.root_path / 'partial',
            hres_zarr_uri=self.hres_zarr,
        )
        with pytest.raises(ValueError, match='both the hres and graphcast'):
            extractor.get_latest_issue_info()

    def test_ensemble_control_member_drives_hres_extraction(self) -> None:
        """Verify IFS ENS member 0 and dynamical units drive extraction."""
        ds_hres, ds_aifs = _build_dynamical_like_datasets(
            include_net_radiation=True,
            hres_init_times=['2026-10-14T00:00:00'],
            gc_init_times=['2026-10-14T00:00:00'],
        )
        extractor = ForecastZarrExtractor(
            output_dir=self.root_path / 'ens_control',
            datasets={'hres': ds_hres, 'graphcast': ds_aifs},
        )
        res = extractor.fetch_and_archive(
            catchment_feature=self.feat1, horizon_days=2
        )
        assert res['status'] == 'success'

        with xr.open_zarr(
            res['zarr_path'], consolidated=True, decode_timedelta=False
        ) as ds:
            np.testing.assert_allclose(
                ds['hres_temperature_2m'].to_numpy()[0, 0, :], [12.0, 12.0]
            )
            np.testing.assert_allclose(
                ds['hres_total_precipitation'].to_numpy()[0, 0, :],
                [1.0, 1.0],
                rtol=1e-5,
            )
            np.testing.assert_allclose(
                ds['hres_surface_pressure'].to_numpy()[0, 0, :],
                [101.325, 101.325],
                rtol=1e-5,
            )
            np.testing.assert_allclose(
                ds['graphcast_temperature_2m'].to_numpy()[0, 0, :], [9.5, 9.5]
            )
        assert res['meteogram']['valid_times'][0] == '2026-10-14'

    def test_downward_only_radiation_fails_loudly(self) -> None:
        """Verify downward-only fluxes are never passed off as net radiation."""
        ds_hres, ds_aifs = _build_dynamical_like_datasets(
            include_net_radiation=False
        )
        extractor = ForecastZarrExtractor(
            output_dir=self.root_path / 'no_net_radiation',
            datasets={'hres': ds_hres, 'graphcast': ds_aifs},
        )
        with pytest.raises(KeyError, match='hres_surface_net_solar_radiation'):
            extractor.fetch_and_archive(
                catchment_feature=self.feat1, horizon_days=2
            )

    def test_distant_basins_extract_in_separate_spatial_clusters(self) -> None:
        """Verify distant basins are sliced per-cluster without global union."""
        lats = np.arange(45.0, 38.0, -0.5, dtype=np.float64)
        lons = np.arange(-125.0, 15.0, 0.5, dtype=np.float64)
        ds_hres, ds_gc = _build_forecast_datasets(
            n_lead_days=2, lats=lats, lons=lons
        )
        ca_poly = Polygon(
            [
                (-121.0, 39.0),
                (-120.0, 39.0),
                (-120.0, 40.0),
                (-121.0, 40.0),
                (-121.0, 39.0),
            ]
        )
        eu_poly = Polygon(
            [
                (9.0, 43.0),
                (10.0, 43.0),
                (10.0, 44.0),
                (9.0, 44.0),
                (9.0, 43.0),
            ]
        )
        ca_feat = {
            'type': 'Feature',
            'geometry': mapping(ca_poly),
            'properties': {'catchment_id': 'CA_BASIN', 'area_km2': 5000.0},
        }
        eu_feat = {
            'type': 'Feature',
            'geometry': mapping(eu_poly),
            'properties': {'catchment_id': 'EU_BASIN', 'area_km2': 4500.0},
        }
        extractor = ForecastZarrExtractor(
            output_dir=self.root_path / 'distant_clusters',
            datasets={'hres': ds_hres, 'graphcast': ds_gc},
        )
        res = extractor.fetch_and_archive_batch(
            features=[ca_feat, eu_feat], horizon_days=2
        )
        assert res['count'] == _EXPECTED_BATCH_BASINS
        with xr.open_zarr(
            res['master_zarr_path'], consolidated=True, decode_timedelta=False
        ) as ds:
            np.testing.assert_allclose(
                ds['hres_total_precipitation'].to_numpy(), 6.0, rtol=1e-4
            )

    def test_subdaily_joule_per_day_and_computed_net_radiation_units(
        self,
    ) -> None:
        """Verify 6h J/m^2/day is /86400 (not 4x) and net J m**-2 converts."""
        init_times = pd.DatetimeIndex(['2026-10-14T00:00:00'])
        lead_hours = np.array([6, 12, 18, 24], dtype=np.int64)
        lats = np.linspace(41.5, 39.0, 11, dtype=np.float64)
        lons = np.linspace(-88.0, -85.5, 11, dtype=np.float64)
        shape_4d = (1, len(lead_hours), len(lats), len(lons))

        # 8_640_000 J/m^2/day MUST convert to 100.0 W/m^2 on 6h steps (not 400).
        # Down/up thermal in J m**-2 over 6h (21600 s): (6_480_000 - 2_160_000)
        # / 21600 = 200.0 W/m^2.
        ds_hres = xr.Dataset(
            data_vars={
                'hres_surface_net_solar_radiation': (
                    ['init_time', 'lead_time', 'latitude', 'longitude'],
                    np.full(shape_4d, 8_640_000.0, dtype=np.float32),
                    {'units': 'J/m^2/day'},
                ),
                'downward_long_wave_radiation_flux_surface': (
                    ['init_time', 'lead_time', 'latitude', 'longitude'],
                    np.full(shape_4d, 6_480_000.0, dtype=np.float32),
                    {'units': 'J m**-2'},
                ),
                'upward_long_wave_radiation_flux_surface': (
                    ['init_time', 'lead_time', 'latitude', 'longitude'],
                    np.full(shape_4d, 2_160_000.0, dtype=np.float32),
                    {'units': 'J m**-2'},
                ),
                'pressure_surface': (
                    ['init_time', 'lead_time', 'latitude', 'longitude'],
                    np.full(shape_4d, 101325.0, dtype=np.float32),
                    {'units': 'Pa'},
                ),
                'temperature_2m': (
                    ['init_time', 'lead_time', 'latitude', 'longitude'],
                    np.full(shape_4d, 15.0, dtype=np.float32),
                    {'units': 'degC'},
                ),
                'total_precipitation': (
                    ['init_time', 'lead_time', 'latitude', 'longitude'],
                    np.full(shape_4d, 1.0, dtype=np.float32),
                    {'units': 'mm'},
                ),
            },
            coords={
                'init_time': init_times,
                'lead_time': ('lead_time', lead_hours, {'units': 'hours'}),
                'latitude': lats,
                'longitude': lons,
            },
        )
        ds_gc = xr.Dataset(
            data_vars={
                'temperature_2m': (
                    ['init_time', 'lead_time', 'latitude', 'longitude'],
                    np.full(shape_4d, 14.0, dtype=np.float32),
                    {'units': 'degC'},
                ),
                'total_precipitation': (
                    ['init_time', 'lead_time', 'latitude', 'longitude'],
                    np.full(shape_4d, 1.0, dtype=np.float32),
                    {'units': 'mm'},
                ),
            },
            coords={
                'init_time': init_times,
                'lead_time': ('lead_time', lead_hours, {'units': 'hours'}),
                'latitude': lats,
                'longitude': lons,
            },
        )
        extractor = ForecastZarrExtractor(
            output_dir=self.root_path / 'rad_units',
            datasets={'hres': ds_hres, 'graphcast': ds_gc},
        )
        res = extractor.fetch_and_archive(
            catchment_feature=self.feat1, horizon_days=1
        )
        with xr.open_zarr(
            res['zarr_path'], consolidated=True, decode_timedelta=False
        ) as ds:
            np.testing.assert_allclose(
                ds['hres_surface_net_solar_radiation'].to_numpy()[0, 0, 0],
                100.0,
                rtol=1e-4,
            )
            np.testing.assert_allclose(
                ds['hres_surface_net_thermal_radiation'].to_numpy()[0, 0, 0],
                200.0,
                rtol=1e-4,
            )

    def test_subsecond_cf_lead_units_resolve_to_hours(self) -> None:
        """Verify ms, us, and ns CF lead_time units convert to hours."""
        for units, scale in (
            ('milliseconds', 3_600_000),
            ('ms', 3_600_000),
            ('microseconds', 3_600_000_000),
            ('us', 3_600_000_000),
            ('nanoseconds', 3_600_000_000_000),
            ('ns', 3_600_000_000_000),
        ):
            ds = xr.Dataset(
                coords={
                    'lead_time': (
                        'lead_time',
                        np.array([6 * scale, 12 * scale], dtype=np.int64),
                        {'units': units},
                    )
                }
            )
            np.testing.assert_allclose(
                _resolve_lead_hours(ds), [6.0, 12.0], rtol=1e-9
            )

    def test_non_dim_init_time_coord_does_not_shadow_date_dim(self) -> None:
        """Verify 1-D non-dim init_time('date') coord does not shadow date."""
        dates = pd.DatetimeIndex(['2026-10-13T00:00:00', '2026-10-14T00:00:00'])
        leads = np.array([1, 2], dtype=np.int64)
        lats = np.linspace(41.5, 39.0, 11, dtype=np.float64)
        lons = np.linspace(-88.0, -85.5, 11, dtype=np.float64)
        shape = (len(dates), len(leads), len(lats), len(lons))

        temp = np.full(shape, 10.0, dtype=np.float32)
        temp[1, ...] = 22.0
        coords = {
            'date': dates,
            'init_time': ('date', dates),
            'lead_time': ('lead_time', leads, {'units': 'days'}),
            'latitude': lats,
            'longitude': lons,
        }
        dims = ['date', 'lead_time', 'latitude', 'longitude']
        ds_hres = xr.Dataset(
            data_vars={
                'hres_surface_net_solar_radiation': (
                    dims,
                    np.full(shape, 200.0, dtype=np.float32),
                    {'units': 'W/m^2'},
                ),
                'hres_surface_net_thermal_radiation': (
                    dims,
                    np.full(shape, -50.0, dtype=np.float32),
                    {'units': 'W/m^2'},
                ),
                'pressure_surface': (
                    dims,
                    np.full(shape, 101325.0, dtype=np.float32),
                    {'units': 'Pa'},
                ),
                'hres_temperature_2m': (dims, temp, {'units': 'degC'}),
                'hres_total_precipitation': (
                    dims,
                    np.full(shape, 5.0, dtype=np.float32),
                    {'units': 'mm/day'},
                ),
            },
            coords=coords,
        )
        ds_gc = xr.Dataset(
            data_vars={
                'graphcast_temperature_2m': (dims, temp, {'units': 'degC'}),
                'graphcast_total_precipitation': (
                    dims,
                    np.full(shape, 4.0, dtype=np.float32),
                    {'units': 'mm/day'},
                ),
            },
            coords=coords,
        )
        extractor = ForecastZarrExtractor(
            output_dir=self.root_path / 'shadow_coord',
            datasets={'hres': ds_hres, 'graphcast': ds_gc},
        )
        res = extractor.fetch_and_archive(
            catchment_feature=self.feat1, horizon_days=2
        )
        assert res['init_time'] == '2026-10-14T00:00:00'
        with xr.open_zarr(
            res['zarr_path'], consolidated=True, decode_timedelta=False
        ) as ds:
            np.testing.assert_allclose(
                ds['hres_temperature_2m'].to_numpy()[0, 0, :], [22.0, 22.0]
            )

    def test_same_day_00z_and_12z_not_mixed_and_multibasin_attrs(self) -> None:
        """Verify 00z/12z cycles do not mix and multi-basin attrs stay clean."""
        out_dir = self.root_path / 'cycle_merge'
        ds_h00, ds_g00 = _build_forecast_datasets(
            n_lead_days=3, init_time='2026-05-10T00:00:00'
        )
        ext_00 = ForecastZarrExtractor(
            output_dir=out_dir, datasets={'hres': ds_h00, 'graphcast': ds_g00}
        )
        ext_00.fetch_and_archive(catchment_feature=self.feat1, horizon_days=3)
        ext_00.fetch_and_archive(catchment_feature=self.feat2, horizon_days=3)
        with xr.open_zarr(
            str(out_dir / 'forecast_latest.zarr'),
            consolidated=True,
            decode_timedelta=False,
        ) as ds_multi:
            assert list(ds_multi.basin.to_numpy()) == [
                'WABASH_LOGANSPORT',
                'WABASH_TERRE_HAUTE',
            ]
            assert 'catchment_id' not in ds_multi.attrs
            assert 'Multi-Basin' in ds_multi.attrs['title']

        # Same calendar date but 12z cycle MUST replace, not mix with 00z!
        ds_h12, ds_g12 = _build_forecast_datasets(
            n_lead_days=3, init_time='2026-05-10T12:00:00'
        )
        ext_12 = ForecastZarrExtractor(
            output_dir=out_dir, datasets={'hres': ds_h12, 'graphcast': ds_g12}
        )
        ext_12.fetch_and_archive(catchment_feature=self.feat2, horizon_days=3)
        with xr.open_zarr(
            str(out_dir / 'forecast_latest.zarr'),
            consolidated=True,
            decode_timedelta=False,
        ) as ds_after:
            assert list(ds_after.basin.to_numpy()) == ['WABASH_TERRE_HAUTE']
            assert (
                ds_after.attrs['initialization_time'] == '2026-05-10T12:00:00'
            )

    def test_control_member_object_int_and_bytes_labels(self) -> None:
        """Verify object-dtype int and Zarr v2 bytes control member labels."""
        for idx, members in enumerate(
            (
                np.array([1, 0], dtype=object),
                np.array([b'1', b'0'], dtype='|S1'),
            )
        ):
            ds_hres, ds_aifs = _build_dynamical_like_datasets(
                include_net_radiation=True,
                control_temperature_c=12.0,
                perturbed_temperature_c=35.0,
                member_coords=members,
                hres_init_times=['2026-10-14T00:00:00'],
                gc_init_times=['2026-10-14T00:00:00'],
            )
            # Ensure control slice is set for b'0' as well as int 0.
            temp = ds_hres['temperature_2m'].to_numpy().copy()
            temp[:, :, 1, :, :] = 12.0
            temp[:, :, 0, :, :] = 35.0
            ds_hres['temperature_2m'] = (
                ds_hres['temperature_2m'].dims,
                temp,
                ds_hres['temperature_2m'].attrs,
            )
            extractor = ForecastZarrExtractor(
                output_dir=self.root_path / f'ctrl_variant_{idx}',
                datasets={'hres': ds_hres, 'graphcast': ds_aifs},
            )
            res = extractor.fetch_and_archive(
                catchment_feature=self.feat1, horizon_days=2
            )
            with xr.open_zarr(
                res['zarr_path'], consolidated=True, decode_timedelta=False
            ) as ds:
                np.testing.assert_allclose(
                    ds['hres_temperature_2m'].to_numpy()[0, 0, :], [12.0, 12.0]
                )

    def test_horizon_validation_rejects_nonfinite_and_over_cap(self) -> None:
        """Verify non-finite/bool/over-cap horizon values raise ValueError."""
        extractor = ForecastZarrExtractor(
            output_dir=self.root_path / 'bad_horizon',
            hres_zarr_uri=self.hres_zarr,
            graphcast_zarr_uri=self.gc_zarr,
        )
        for bad_hours in (
            float('inf'),
            float('-inf'),
            float('nan'),
            True,
            0,
            -24,
            361,
        ):
            with pytest.raises(ValueError, match='horizon_hours'):
                extractor.fetch_and_archive(
                    catchment_feature=self.feat1, horizon_hours=bad_hours
                )
        for bad_days in (0, -1, 16, True):
            with pytest.raises(ValueError, match='horizon_days'):
                extractor.fetch_and_archive(
                    catchment_feature=self.feat1, horizon_days=bad_days
                )
            with pytest.raises(ValueError, match='horizon_days'):
                extractor.fetch_and_archive_batch(
                    features=[self.feat1], horizon_days=bad_days
                )

    def test_variable_level_provenance_and_summary_source_metadata(
        self,
    ) -> None:
        """Verify per-var source_dataset attrs and summary source fields."""
        ds_hres, ds_aifs = _build_dynamical_like_datasets(
            include_net_radiation=True,
            hres_init_times=['2026-10-14T00:00:00'],
            gc_init_times=['2026-10-14T00:00:00'],
        )
        by_id = {
            DYNAMICAL_HRES_DATASET_ID: ds_hres,
            DYNAMICAL_GRAPHCAST_DATASET_ID: ds_aifs,
        }
        catalog = _MockDynamicalCatalog(
            datasets=_DYNAMICAL_CATALOG_SNAPSHOT,
            opener=lambda dataset_id: by_id[dataset_id],
        )
        self._patch_dynamical_catalog(catalog)

        extractor = ForecastZarrExtractor(output_dir=self.root_path / 'prov')
        res = extractor.fetch_and_archive(
            catchment_feature=self.feat1, horizon_days=2
        )
        assert res['source'] == 'dynamical.org'
        assert res['source_datasets'] == DYNAMICAL_DATASET_IDS

        with xr.open_zarr(
            res['zarr_path'], consolidated=True, decode_timedelta=False
        ) as ds:
            assert (
                ds['hres_temperature_2m'].attrs['source_dataset']
                == DYNAMICAL_HRES_DATASET_ID
            )
            assert (
                DYNAMICAL_HRES_DATASET_ID
                in ds['hres_temperature_2m'].attrs['description']
            )
            assert (
                ds['graphcast_temperature_2m'].attrs['source_dataset']
                == DYNAMICAL_GRAPHCAST_DATASET_ID
            )
            assert (
                DYNAMICAL_GRAPHCAST_DATASET_ID
                in ds['graphcast_temperature_2m'].attrs['description']
            )

    def test_dynamical_cache_defers_close_while_reader_active(self) -> None:
        """Verify retired cached datasets close only after readers finish."""
        ds_hres, ds_aifs = _build_dynamical_like_datasets(
            include_net_radiation=True
        )
        closed_ids: list[str] = []
        ds_hres.set_close(lambda: closed_ids.append('hres'))
        ds_aifs.set_close(lambda: closed_ids.append('graphcast'))
        by_id = {
            DYNAMICAL_HRES_DATASET_ID: ds_hres,
            DYNAMICAL_GRAPHCAST_DATASET_ID: ds_aifs,
        }
        catalog = _MockDynamicalCatalog(
            datasets=_DYNAMICAL_CATALOG_SNAPSHOT,
            opener=lambda dataset_id: by_id[dataset_id],
        )
        self._patch_dynamical_catalog(catalog)

        with _checkout_dynamical_datasets() as (h_out, g_out):
            assert h_out is ds_hres
            assert g_out is ds_aifs
            reset_dynamical_cache()
            # Must NOT close while checked out by an active reader!
            assert closed_ids == []
        # Now that the reader exited, both datasets must be closed cleanly.
        assert sorted(closed_ids) == ['graphcast', 'hres']

    def test_dynamical_cache_releases_lock_during_open_and_closes_dup(
        self,
    ) -> None:
        """Concurrent cold opens do not hold lock and close losing duplicate."""
        import threading  # noqa: PLC0415

        import frontend.forecast_zarr as fz  # noqa: PLC0415

        reset_dynamical_cache()
        entered = threading.Event()
        release = threading.Event()
        opened_pairs: list[tuple[str, xr.Dataset, xr.Dataset]] = []
        closed_tags: list[str] = []
        pair_lock = threading.Lock()

        def fake_open() -> tuple[xr.Dataset, xr.Dataset]:
            h_ds, g_ds = _build_dynamical_like_datasets(
                include_net_radiation=True
            )
            with pair_lock:
                tag = f'p{len(opened_pairs)}'
                opened_pairs.append((tag, h_ds, g_ds))
            h_ds.set_close(lambda t=tag: closed_tags.append(f'{t}_h'))
            g_ds.set_close(lambda t=tag: closed_tags.append(f'{t}_g'))
            if tag == 'p0':
                entered.set()
                assert release.wait(timeout=5.0)
            return h_ds, g_ds

        results: dict[str, tuple[xr.Dataset, xr.Dataset]] = {}

        def worker(name: str) -> None:
            with _checkout_dynamical_datasets() as pair:
                results[name] = pair
                if name == 't1':
                    release.set()

        with mock.patch.object(fz, '_open_fresh_dynamical_datasets', fake_open):
            t0 = threading.Thread(target=worker, args=('t0',))
            t0.start()
            assert entered.wait(timeout=5.0)
            # Lock must be unlocked while t0 is opening over network I/O.
            acquired = fz._DYNAMICAL_CACHE_LOCK.acquire(blocking=False)  # noqa: SLF001
            if acquired:
                fz._DYNAMICAL_CACHE_LOCK.release()  # noqa: SLF001
            assert acquired is True
            t1 = threading.Thread(target=worker, args=('t1',))
            t1.start()
            t0.join(timeout=5.0)
            t1.join(timeout=5.0)

        assert len(opened_pairs) == 2
        assert results['t0'] == results['t1']
        assert results['t1'] == (opened_pairs[1][1], opened_pairs[1][2])
        assert sorted(closed_tags) == ['p0_g', 'p0_h']
        reset_dynamical_cache()
        assert sorted(closed_tags) == ['p0_g', 'p0_h', 'p1_g', 'p1_h']

    def test_validate_geojson_polygon_type_shape_error_and_nan_z(self) -> None:
        """Verify bad type name, shape() error wrapping, and NaN Z check."""
        with pytest.raises(ValueError, match='got list'):
            zc.validate_geojson_polygon([], bad_type_exc=ValueError)  # type: ignore[arg-type]
        valid_poly = {
            'type': 'Polygon',
            'coordinates': [
                [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]]
            ],
        }
        with (
            mock.patch.object(
                zc.shapely.geometry,
                'shape',
                side_effect=ValueError('boom'),
            ),
            pytest.raises(KeyError, match='Invalid GeoJSON geometry'),
        ):
            zc.validate_geojson_polygon(valid_poly, bad_type_exc=KeyError)
        nan_z_poly = Polygon(
            [
                (0.0, 0.0, float('nan')),
                (1.0, 0.0, 0.0),
                (1.0, 1.0, 0.0),
                (0.0, 0.0, float('nan')),
            ]
        )
        with pytest.raises(ValueError, match='non-finite'):
            zc._validate_epsg4326_bounds(nan_z_poly)  # noqa: SLF001

        ring_2d_outer = [(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)]
        ring_3d_outer = [
            (0.0, 0.0, 10.0),
            (4.0, 0.0, 10.0),
            (4.0, 4.0, 10.0),
            (0.0, 4.0, 10.0),
        ]
        ring_2d_inner = [(1.0, 1.0), (3.0, 1.0), (3.0, 3.0), (1.0, 3.0)]
        ring_3d_inner = [
            (1.0, 1.0, 5.0),
            (3.0, 1.0, 5.0),
            (3.0, 3.0, 5.0),
            (1.0, 3.0, 5.0),
        ]
        zc._validate_epsg4326_bounds(  # noqa: SLF001
            Polygon(ring_3d_outer, [ring_2d_inner])
        )
        zc._validate_epsg4326_bounds(  # noqa: SLF001
            Polygon(ring_2d_outer, [ring_3d_inner])
        )
        nan_z_inner = [
            (1.0, 1.0, float('nan')),
            (3.0, 1.0, 5.0),
            (3.0, 3.0, 5.0),
            (1.0, 3.0, 5.0),
        ]
        with pytest.raises(ValueError, match='non-finite'):
            zc._validate_epsg4326_bounds(  # noqa: SLF001
                Polygon(ring_2d_outer, [nan_z_inner])
            )
        zc._validate_epsg4326_bounds(  # noqa: SLF001
            Polygon([(0, 0), (10, 0), (10, 10), (0, 10), (0, 0)], [[]])
        )
        for empty_geom in (
            Polygon(),
            Polygon([], [[]]),
            zc.shapely.geometry.MultiPolygon(),
            zc.shapely.geometry.LinearRing(),
        ):
            with pytest.raises(ValueError, match='non-finite'):
                zc._validate_epsg4326_bounds(empty_geom)  # noqa: SLF001
        with pytest.raises(ValueError, match='non-finite'):
            zc._validate_epsg4326_bounds(  # noqa: SLF001
                Polygon(ring_2d_outer, [[], nan_z_inner])
            )
        if zc._HAS_GET_COORDS_INCLUDE_M:  # noqa: SLF001
            mixed_m = Polygon(
                zc.shapely.from_wkt(
                    'LINEARRING M (0 0 1, 4 0 1, 4 4 1, 0 4 1, 0 0 1)'
                ),
                [ring_2d_inner],
            )
            zc._validate_epsg4326_bounds(mixed_m)  # noqa: SLF001
            nan_m = zc.shapely.from_wkt(
                'POLYGON M ((0 0 NaN, 4 0 1, 4 4 1, 0 4 1, 0 0 NaN))'
            )
            with pytest.raises(ValueError, match='non-finite'):
                zc._validate_epsg4326_bounds(nan_m)  # noqa: SLF001

    def test_dynamical_cache_reset_gen_race_and_close_exception(self) -> None:
        """Verify reset during open skips caching and close BaseException."""
        reset_dynamical_cache()
        closed: list[str] = []

        def _make_ds(tag: str) -> xr.Dataset:
            ds = xr.Dataset()
            ds.set_close(lambda: closed.append(tag))
            return ds

        def _open_with_reset() -> tuple[xr.Dataset, xr.Dataset]:
            pair = (_make_ds('h'), _make_ds('g'))
            reset_dynamical_cache()
            return pair

        with mock.patch.object(
            fz, '_open_fresh_dynamical_datasets', _open_with_reset
        ):
            with _checkout_dynamical_datasets():
                assert fz._DYNAMICAL_CACHE_ENTRY is None  # noqa: SLF001
                assert closed == []
            assert sorted(closed) == ['g', 'h']

        reset_dynamical_cache()
        pair_a = (_make_ds('ha'), _make_ds('ga'))
        pair_b = (_make_ds('hb'), _make_ds('gb'))
        calls = {'n': 0}

        def _open_race() -> tuple[xr.Dataset, xr.Dataset]:
            calls['n'] += 1
            if calls['n'] == 1:
                with fz._DYNAMICAL_CACHE_LOCK:  # noqa: SLF001
                    fz._DYNAMICAL_CACHE_ENTRY = fz._DynamicalCacheEntry(  # noqa: SLF001
                        ds_hres=pair_b[0],
                        ds_graphcast=pair_b[1],
                        created_at=fz.time.monotonic(),
                        active_readers=0,
                    )
                return pair_a
            return pair_b

        orig_close_datasets = fz._DynamicalCacheEntry.close_datasets  # noqa: SLF001

        def _boom_close(self_entry: fz._DynamicalCacheEntry) -> None:
            if self_entry.ds_hres is pair_a[0]:
                raise KeyboardInterrupt('abort close')
            orig_close_datasets(self_entry)

        with (
            mock.patch.object(fz, '_open_fresh_dynamical_datasets', _open_race),
            mock.patch.object(
                fz._DynamicalCacheEntry,  # noqa: SLF001
                'close_datasets',
                _boom_close,
            ),
            pytest.raises(KeyboardInterrupt, match='abort close'),
        ):
            fz._acquire_dynamical_entry()  # noqa: SLF001
        assert fz._DYNAMICAL_CACHE_ENTRY is not None  # noqa: SLF001
        assert fz._DYNAMICAL_CACHE_ENTRY.active_readers == 0  # noqa: SLF001
        reset_dynamical_cache()

    def test_horizon_hours_rounds_up_like_server(self) -> None:
        """Verify horizon_hours=25 rounds up to 2 days (matching server)."""
        ds_hres, ds_aifs = _build_dynamical_like_datasets(
            include_net_radiation=True,
            hres_init_times=['2026-10-14T00:00:00'],
            gc_init_times=['2026-10-14T00:00:00'],
        )
        extractor = ForecastZarrExtractor(
            output_dir=self.root_path / 'ceil_h',
            hres_zarr_uri=ds_hres,
            graphcast_zarr_uri=ds_aifs,
        )
        with (
            mock.patch.object(
                extractor,
                'fetch_and_archive_batch',
                return_value={'results': []},
            ) as mock_batch,
            pytest.raises(RuntimeError, match='Failed to extract'),
        ):
            extractor.fetch_and_archive(
                catchment_feature=self.feat1, horizon_hours=25
            )
        assert mock_batch.call_args.kwargs['horizon_days'] == 2


if __name__ == '__main__':
    unittest.main()
