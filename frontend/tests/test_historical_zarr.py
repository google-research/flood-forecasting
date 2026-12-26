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
"""Hermetic unit tests for historical weather Zarr extraction and helpers."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import shapely.geometry
import xarray as xr

from frontend._zarr_common import (
    MAX_POLYGON_VERTICES,
    _remote_storage_options,
    atomic_write_zarr_v2,
    parse_polygon_input,
    validate_output_dir,
    validate_positive_area_km2,
    validate_remote_zarr_url,
)
from frontend.historical_zarr import HistoricalZarrExtractor
from frontend.tests.conftest import make_symlink
from frontend.weather_sources import get_weather_source, list_weather_sources

_EXPECTED_JAN_DAYS = 31
_EXPECTED_MAY_DAYS = 15
_EXPECTED_BATCH_BASINS = 2


def _write_gridded_zarr(  # noqa: PLR0913, PLR0917
    zarr_path: Path,
    var_values: dict[str, float | np.ndarray],
    start_date: str = '2020-01-01',
    end_date: str = '2020-01-31',
    lats: np.ndarray | None = None,
    lons: np.ndarray | None = None,
    units_map: dict[str, str] | None = None,
    times: pd.DatetimeIndex | None = None,
    lead_time: tuple[np.ndarray, dict[str, Any]] | None = None,
) -> Path:
    """Create a real local Zarr v2 gridded store for hermetic testing."""
    time_axis = (
        times
        if times is not None
        else pd.date_range(start_date, end_date, freq='1D')
    )
    lat_arr = (
        lats
        if lats is not None
        else np.array([39.75, 40.0, 40.25, 40.5, 40.75], dtype=np.float64)
    )
    lon_arr = (
        lons
        if lons is not None
        else np.array([-87.75, -87.5, -87.25, -87.0, -86.75], dtype=np.float64)
    )
    shape_3d = (len(time_axis), len(lat_arr), len(lon_arr))
    units_lookup = units_map or {}

    data_vars: dict[str, Any] = {}
    for var_name, val in var_values.items():
        attrs = (
            {'units': units_lookup[var_name]}
            if var_name in units_lookup
            else {}
        )
        if lead_time is not None:
            lead_vals = lead_time[0]
            shape_4d = (
                len(time_axis),
                len(lead_vals),
                len(lat_arr),
                len(lon_arr),
            )
            arr = (
                val.astype(np.float32)
                if isinstance(val, np.ndarray)
                else np.full(shape_4d, float(val), dtype=np.float32)
            )
            data_vars[var_name] = (
                ['time', 'lead_time', 'latitude', 'longitude'],
                arr,
                attrs,
            )
        else:
            arr = (
                val.astype(np.float32)
                if isinstance(val, np.ndarray)
                else np.full(shape_3d, float(val), dtype=np.float32)
            )
            data_vars[var_name] = (
                ['time', 'latitude', 'longitude'],
                arr,
                attrs,
            )

    coords: dict[str, Any] = {
        'time': time_axis,
        'latitude': lat_arr,
        'longitude': lon_arr,
    }
    if lead_time is not None:
        coords['lead_time'] = ('lead_time', lead_time[0], lead_time[1])

    ds = xr.Dataset(data_vars=data_vars, coords=coords)
    ds.to_zarr(str(zarr_path), mode='w', zarr_format=2, consolidated=True)
    return zarr_path


@pytest.mark.unit
class HistoricalZarrExtractorTest(unittest.TestCase):
    """Tests hermetic historical Zarr extraction, units, and safety rules."""

    def setUp(self) -> None:
        """Set up temporary directory and synthetic gridded Zarr v2 stores."""
        super().setUp()
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.output_dir = Path(self.temp_dir.name) / 'output'
        self.archives_dir = Path(self.temp_dir.name) / 'archives'
        self.archives_dir.mkdir(parents=True, exist_ok=True)

        self.cpc_zarr = _write_gridded_zarr(
            self.archives_dir / 'cpc.zarr',
            {'cpc_precipitation': 12.5},
            start_date='2020-01-01',
            end_date='2020-01-31',
        )
        self.imerg_zarr = _write_gridded_zarr(
            self.archives_dir / 'imerg.zarr',
            {'imerg_precipitation': 8.25},
            start_date='2021-05-01',
            end_date='2021-05-15',
        )
        self.era5_zarr = _write_gridded_zarr(
            self.archives_dir / 'era5.zarr',
            {
                'era5land_total_precipitation': 4.5,
                'era5land_temperature_2m': 15.2,
                'era5land_surface_pressure': 101.3,
                'era5land_surface_net_solar_radiation': 185.0,
                'era5land_surface_net_thermal_radiation': -60.0,
                'era5land_dewpoint_temperature_2m': 9.8,
            },
            start_date='2020-01-01',
            end_date='2020-01-10',
        )

        self.extractor = HistoricalZarrExtractor(
            output_dir=self.output_dir,
            archive_uris={
                'cpc': self.cpc_zarr,
                'imerg': self.imerg_zarr,
                'era5': self.era5_zarr,
            },
        )

        self.sample_feature = {
            'type': 'Feature',
            'geometry': {
                'type': 'Polygon',
                'coordinates': [
                    [
                        [-87.5, 40.0],
                        [-87.0, 40.5],
                        [-87.0, 40.0],
                        [-87.5, 40.0],
                    ]
                ],
            },
            'properties': {
                'catchment_id': 'test_basin_01',
                'name': 'Test Watershed',
                'area_km2': 450.0,
            },
        }

    def test_weather_sources_registry(self) -> None:
        """Verify registered weather datasets use canonical variable names."""
        sources = list_weather_sources()
        source_ids = [s['id'] for s in sources]
        assert 'cpc' in source_ids
        assert 'imerg' in source_ids
        assert 'era5' in source_ids
        assert 'ifs' in source_ids
        assert 'graphcast' in source_ids

        cpc = get_weather_source('cpc')
        assert cpc.available_start == '1979-01-01'
        assert 'cpc_precipitation' in cpc.default_variables

        imerg = get_weather_source('imerg')
        assert imerg.available_start == '2000-06-01'
        assert 'imerg_precipitation' in imerg.default_variables

        era5 = get_weather_source('era5')
        assert 'era5land_total_precipitation' in era5.default_variables
        assert 'era5land_temperature_2m' in era5.default_variables

        ifs = get_weather_source('ifs')
        assert 'hres_total_precipitation' in ifs.default_variables
        assert 'hres_temperature_2m' in ifs.default_variables

        gc = get_weather_source('graphcast')
        assert 'graphcast_total_precipitation' in gc.default_variables

    def test_single_basin_historical_extraction(self) -> None:
        """Verify extracting weather data writes consolidated Zarr v2."""
        result = self.extractor.extract_and_archive(
            polygon_input=self.sample_feature,
            basin_id='test_basin_01',
            weather_source='cpc',
            start_date='2020-01-01',
            end_date='2020-01-31',
            freq='1D',
        )

        assert result['status'] == 'success'
        assert result['basin_id'] == 'test_basin_01'
        assert result['n_timesteps'] == _EXPECTED_JAN_DAYS
        assert self.extractor.master_zarr_path.exists()
        assert (self.extractor.master_zarr_path / '.zmetadata').is_file()
        assert not (self.output_dir / 'test_basin_01').exists()
        json.dumps(result, allow_nan=False)

        with xr.open_zarr(
            str(self.extractor.master_zarr_path),
            consolidated=True,
            decode_timedelta=False,
        ) as ds:
            assert 'basin' in ds.dims
            assert 'date' in ds.dims
            assert 'lead_time' not in ds.dims
            assert list(ds.basin.to_numpy()) == ['test_basin_01']
            assert len(ds.date) == _EXPECTED_JAN_DAYS
            assert 'basin_id' in ds.coords
            assert 'issue_time' in ds.coords
            assert ds['issue_time'].dims == ('date',)

            assert ds['cpc_precipitation'].dims == ('basin', 'date')
            assert ds['cpc_precipitation'].encoding.get('chunks') == (
                1,
                _EXPECTED_JAN_DAYS,
            )
            assert ds['basin'].encoding.get('chunks') == (1,)
            assert ds['cpc_precipitation'].attrs.get('units') == 'mm/day'
            assert '_ARRAY_DIMENSIONS' not in ds['cpc_precipitation'].attrs
            assert ds['latitude'].encoding.get('chunks') == (1,)

            np.testing.assert_allclose(
                ds['cpc_precipitation'].to_numpy(),
                np.full((1, _EXPECTED_JAN_DAYS), 12.5, dtype=np.float32),
                rtol=1e-5,
            )
            assert 'basin_area' in ds.data_vars
            assert 'area_km2' in ds.data_vars

    def test_sequential_two_call_append_and_coords(self) -> None:
        """Verify two sequential extract_and_archive calls append cleanly."""
        feat2 = {
            'type': 'Feature',
            'geometry': self.sample_feature['geometry'],
            'properties': {
                'catchment_id': 'test_basin_02',
                'area_km2': 720.0,
            },
        }
        res1 = self.extractor.extract_and_archive(
            polygon_input=self.sample_feature,
            weather_source='era5',
            start_date='2020-01-01',
            end_date='2020-01-10',
        )
        assert res1['total_basins_in_master'] == 1

        with xr.open_zarr(
            str(self.extractor.master_zarr_path),
            consolidated=True,
            decode_timedelta=False,
        ) as ds1:
            assert 'basin_id' in ds1.coords
            assert 'issue_time' in ds1.coords
            assert ds1['era5land_total_precipitation'].shape == (1, 10)

        res2 = self.extractor.extract_and_archive(
            polygon_input=feat2,
            weather_source='era5',
            start_date='2020-01-01',
            end_date='2020-01-10',
        )
        assert res2['total_basins_in_master'] == _EXPECTED_BATCH_BASINS

        with xr.open_zarr(
            str(self.extractor.master_zarr_path),
            consolidated=True,
            decode_timedelta=False,
        ) as ds2:
            assert list(ds2.basin.to_numpy()) == [
                'test_basin_01',
                'test_basin_02',
            ]
            assert ds2['era5land_total_precipitation'].shape == (2, 10)
            assert ds2['issue_time'].dims == ('date',)
            assert 'area_km2' in ds2
            assert 'latitude' in ds2
            assert 'longitude' in ds2

    def test_multi_basin_batch_append_and_metadata(self) -> None:
        """Verify batch extraction merges once and returns date/source meta."""
        feat2 = {
            'type': 'Feature',
            'geometry': self.sample_feature['geometry'],
            'properties': {
                'catchment_id': 'test_basin_02',
                'name': 'Second Watershed',
                'area_km2': 720.0,
            },
        }

        batch_res = self.extractor.extract_and_archive_batch(
            features=[self.sample_feature, feat2],
            weather_source='imerg',
            start_date='2021-05-01',
            end_date='2021-05-15',
            freq='1D',
        )

        assert batch_res['status'] == 'success'
        assert batch_res['basins_extracted_count'] == _EXPECTED_BATCH_BASINS
        assert batch_res['total_basins_in_master'] == _EXPECTED_BATCH_BASINS
        assert batch_res['start_date'] == '2021-05-01'
        assert batch_res['end_date'] == '2021-05-15'
        assert batch_res['weather_source_name'] == 'NASA GPM IMERG Final Run'
        json.dumps(batch_res, allow_nan=False)

        with xr.open_zarr(
            str(self.extractor.master_zarr_path),
            consolidated=True,
            decode_timedelta=False,
        ) as ds:
            assert len(ds.basin) == _EXPECTED_BATCH_BASINS
            assert 'test_basin_01' in ds.basin.to_numpy()
            assert 'test_basin_02' in ds.basin.to_numpy()
            assert len(ds.date) == _EXPECTED_MAY_DAYS
            assert 'imerg_precipitation' in ds.data_vars
            assert ds['imerg_precipitation'].dims == ('basin', 'date')
            assert ds['imerg_precipitation'].encoding.get('chunks') == (
                1,
                _EXPECTED_MAY_DAYS,
            )
            np.testing.assert_allclose(
                ds['imerg_precipitation'].to_numpy(),
                np.full(
                    (_EXPECTED_BATCH_BASINS, _EXPECTED_MAY_DAYS),
                    8.25,
                    dtype=np.float32,
                ),
                rtol=1e-5,
            )

    def test_0_360_longitude_grid_for_us_basin(self) -> None:
        """Verify [0, 360) longitude grids extract exact non-NaN US values."""
        lons_360 = np.array(
            [272.25, 272.5, 272.75, 273.0, 273.25], dtype=np.float64
        )
        zarr_360 = _write_gridded_zarr(
            self.archives_dir / 'cpc_360.zarr',
            {'cpc_precipitation': 14.75},
            start_date='2020-01-01',
            end_date='2020-01-05',
            lons=lons_360,
        )
        res = self.extractor.extract_and_archive(
            polygon_input=self.sample_feature,
            weather_source='cpc',
            archive_uri=zarr_360,
            start_date='2020-01-01',
            end_date='2020-01-05',
        )
        assert res['status'] == 'success'
        with xr.open_zarr(
            str(self.extractor.master_zarr_path),
            consolidated=True,
            decode_timedelta=False,
        ) as ds:
            vals = ds['cpc_precipitation'].to_numpy()
            assert np.all(np.isfinite(vals))
            np.testing.assert_allclose(vals, 14.75, rtol=1e-5)

    def test_unit_conversions_and_negative_precip_clamp(self) -> None:
        """Verify K->C, Pa/hPa->kPa, m->mm/d, J/m^2->W/m^2, rate, and clamp."""
        # Test K, Pa, m, J m**-2, and negative packing noise with NaN cell.
        lats = np.array([39.75, 40.0, 40.25, 40.5, 40.75], dtype=np.float64)
        lons = np.array(
            [-87.75, -87.5, -87.25, -87.0, -86.75], dtype=np.float64
        )
        precip_m = np.full((3, len(lats), len(lons)), 0.012, dtype=np.float32)
        precip_m[1, :, :] = -1e-6  # Packing noise -> clamped to 0.0
        precip_m[2, :, :] = np.nan  # Missing day -> stays NaN

        era5_raw = _write_gridded_zarr(
            self.archives_dir / 'era5_raw_units.zarr',
            {
                'tp': precip_m,
                't2m': 288.15,
                'd2m': 280.15,
                'sp': 101325.0,
                'ssr': 8_640_000.0,
                'str': -4_320_000.0,
            },
            start_date='2020-01-01',
            end_date='2020-01-03',
            lats=lats,
            lons=lons,
            units_map={
                'tp': 'm',
                't2m': 'K',
                'd2m': 'kelvin',
                'sp': 'Pa',
                'ssr': 'J m**-2',
                'str': 'J/m^2',
            },
        )
        res = self.extractor.extract_and_archive(
            polygon_input=self.sample_feature,
            weather_source='era5',
            archive_uri=era5_raw,
            start_date='2020-01-01',
            end_date='2020-01-03',
        )
        # Strict RFC 8259 JSON serialization must pass even with NaN day!
        encoded = json.dumps(res, allow_nan=False)
        assert 'null' in encoded

        with xr.open_zarr(
            str(self.extractor.master_zarr_path),
            consolidated=True,
            decode_timedelta=False,
        ) as ds:
            tp = ds['era5land_total_precipitation'].to_numpy()[0]
            np.testing.assert_allclose(tp[0], 12.0, rtol=1e-4)
            assert tp[1] == 0.0
            assert np.isnan(tp[2])
            np.testing.assert_allclose(
                ds['era5land_temperature_2m'].to_numpy(), 15.0, rtol=1e-4
            )
            np.testing.assert_allclose(
                ds['era5land_dewpoint_temperature_2m'].to_numpy(),
                7.0,
                rtol=1e-4,
            )
            np.testing.assert_allclose(
                ds['era5land_surface_pressure'].to_numpy(), 101.325, rtol=1e-4
            )
            np.testing.assert_allclose(
                ds['era5land_surface_net_solar_radiation'].to_numpy(),
                100.0,
                rtol=1e-4,
            )
            np.testing.assert_allclose(
                ds['era5land_surface_net_thermal_radiation'].to_numpy(),
                -50.0,
                rtol=1e-4,
            )

        # Also test hPa pressure and kg m**-2 s**-1 precipitation rate.
        hpa_rate_zarr = _write_gridded_zarr(
            self.archives_dir / 'era5_hpa_rate.zarr',
            {
                'sp': 1013.25,
                'tp': 2.0 / 86400.0,
            },
            start_date='2020-01-01',
            end_date='2020-01-02',
            units_map={'sp': 'hPa', 'tp': 'kg m**-2 s**-1'},
        )
        self.extractor.extract_and_archive(
            polygon_input=self.sample_feature,
            basin_id='basin_hpa',
            weather_source='era5',
            variables=['era5land_surface_pressure', 'total_precipitation'],
            archive_uri=hpa_rate_zarr,
            start_date='2020-01-01',
            end_date='2020-01-02',
        )
        with xr.open_zarr(
            str(self.extractor.master_zarr_path),
            consolidated=True,
            decode_timedelta=False,
        ) as ds:
            np.testing.assert_allclose(
                ds['era5land_surface_pressure']
                .sel(basin='basin_hpa')
                .to_numpy()[:2],
                101.325,
                rtol=1e-4,
            )
            np.testing.assert_allclose(
                ds['era5land_total_precipitation']
                .sel(basin='basin_hpa')
                .to_numpy()[:2],
                2.0,
                rtol=1e-4,
            )

    def test_disjoint_dates_keep_issue_time_1d_and_preserve_other_vars(
        self,
    ) -> None:
        """Verify disjoint dates keep 1-D issue_time and keep prior vars."""
        # First extract test_basin_01 with CPC on Jan 1-5.
        self.extractor.extract_and_archive(
            polygon_input=self.sample_feature,
            basin_id='test_basin_01',
            weather_source='cpc',
            start_date='2020-01-01',
            end_date='2020-01-05',
        )
        # Re-extract test_basin_01 with ERA5 on Jan 1-5 -> CPC must survive!
        self.extractor.extract_and_archive(
            polygon_input=self.sample_feature,
            basin_id='test_basin_01',
            weather_source='era5',
            start_date='2020-01-01',
            end_date='2020-01-05',
        )
        # Append test_basin_02 with IMERG on disjoint May 1-5 dates.
        feat2 = {
            'type': 'Feature',
            'geometry': self.sample_feature['geometry'],
            'properties': {'catchment_id': 'test_basin_02', 'area_km2': 600.0},
        }
        self.extractor.extract_and_archive(
            polygon_input=feat2,
            weather_source='imerg',
            start_date='2021-05-01',
            end_date='2021-05-05',
        )

        with xr.open_zarr(
            str(self.extractor.master_zarr_path),
            consolidated=True,
            decode_timedelta=False,
        ) as ds:
            assert ds['issue_time'].dims == ('date',)
            assert not np.any(pd.isna(ds['issue_time'].to_numpy()))
            assert len(ds.date) == 10
            # test_basin_01 retained both CPC and ERA5 on Jan 1-5.
            b1_cpc = (
                ds['cpc_precipitation']
                .sel(basin='test_basin_01')
                .to_numpy()[:5]
            )
            b1_era5 = (
                ds['era5land_total_precipitation']
                .sel(basin='test_basin_01')
                .to_numpy()[:5]
            )
            np.testing.assert_allclose(b1_cpc, 12.5, rtol=1e-5)
            np.testing.assert_allclose(b1_era5, 4.5, rtol=1e-5)

    def test_leading_zero_usgs_id_and_zarr_v2_bytes_coords_roundtrip(
        self,
    ) -> None:
        """Verify leading-zero IDs and Zarr v2 bytes coords merge cleanly."""
        # Seed master store with byte-encoded basin coordinate b'01013500'.
        dates = pd.date_range('2020-01-01', '2020-01-03', freq='1D')
        seed_ds = xr.Dataset(
            data_vars={
                'cpc_precipitation': (
                    ['basin', 'date'],
                    np.full((1, 3), 9.0, dtype=np.float32),
                ),
                'basin_area': (['basin'], np.array([300.0], dtype=np.float32)),
                'area_km2': (['basin'], np.array([300.0], dtype=np.float32)),
                'latitude': (['basin'], np.array([40.2], dtype=np.float32)),
                'longitude': (['basin'], np.array([-87.2], dtype=np.float32)),
            },
            coords={
                'basin': np.array([b'01013500'], dtype='|S8'),
                'basin_id': ('basin', np.array([b'01013500'], dtype='|S8')),
                'date': dates,
                'issue_time': ('date', dates),
            },
        )
        seed_ds.to_zarr(
            str(self.extractor.master_zarr_path),
            mode='w',
            zarr_format=2,
            consolidated=True,
        )

        # Append a second leading-zero basin; byte coord must decode cleanly.
        usgs_feat = {
            'type': 'Feature',
            'id': '01022500',
            'geometry': self.sample_feature['geometry'],
            'properties': {'area_km2': 550.0},
        }
        res = self.extractor.extract_and_archive(
            polygon_input=usgs_feat,
            weather_source='cpc',
            start_date='2020-01-01',
            end_date='2020-01-03',
        )
        assert res['basin_id'] == '01022500'
        assert res['all_basins'] == ['01013500', '01022500']

        with xr.open_zarr(
            str(self.extractor.master_zarr_path),
            consolidated=True,
            decode_timedelta=False,
        ) as ds:
            assert list(ds.basin.to_numpy()) == ['01013500', '01022500']
            np.testing.assert_allclose(
                ds['cpc_precipitation'].sel(basin='01013500').to_numpy(), 9.0
            )
            np.testing.assert_allclose(
                ds['cpc_precipitation'].sel(basin='01022500').to_numpy(), 12.5
            )

    def test_lead_time_coords_and_inclusive_end_date_preserved(self) -> None:
        """Verify actual lead_time coords/units and inclusive end_date."""
        times = pd.DatetimeIndex(['2020-01-01T12:00:00', '2020-01-02T12:00:00'])
        lead_hours = np.array([6, 12, 18, 24], dtype=np.int64)
        ifs_zarr = _write_gridded_zarr(
            self.archives_dir / 'ifs_leads.zarr',
            {'hres_total_precipitation': 3.5},
            times=times,
            lead_time=(lead_hours, {'units': 'hours'}),
        )
        res = self.extractor.extract_and_archive(
            polygon_input=self.sample_feature,
            weather_source='ifs',
            variables=['hres_total_precipitation'],
            archive_uri=ifs_zarr,
            start_date='2020-01-01T00:00:00Z',
            end_date='2020-01-02',
        )
        assert res['n_timesteps'] == 2
        assert res['lead_time_steps'] == [6, 12, 18, 24]
        with xr.open_zarr(
            str(self.extractor.master_zarr_path),
            consolidated=True,
            decode_timedelta=False,
        ) as ds:
            np.testing.assert_array_equal(ds.lead_time.to_numpy(), lead_hours)
            assert ds.lead_time.attrs.get('units') == 'hours'

    def test_missing_uri_reports_actionable_config_hint(self) -> None:
        """Verify missing archive URIs emit actionable env/arg hints."""
        bare_extractor = HistoricalZarrExtractor(
            output_dir=Path(self.temp_dir.name) / 'bare_out'
        )
        cleaned_env = {
            k: v
            for k, v in os.environ.items()
            if not (
                k.startswith('OPENHYDRONET_') and k.endswith('_ARCHIVE_URI')
            )
        }
        with mock.patch.dict(os.environ, cleaned_env, clear=True):
            with pytest.raises(
                FileNotFoundError, match='OPENHYDRONET_ERA5_ARCHIVE_URI'
            ):
                bare_extractor.extract_and_archive(
                    polygon_input=self.sample_feature,
                    weather_source='era5',
                    start_date='2020-01-01',
                    end_date='2020-01-05',
                )
            with pytest.raises(FileNotFoundError, match='archive_uri='):
                bare_extractor.extract_and_archive(
                    polygon_input=self.sample_feature,
                    weather_source='graphcast',
                    start_date='2020-01-01',
                    end_date='2020-01-05',
                )

    def test_atomic_write_rollback_preserves_existing_master_store(
        self,
    ) -> None:
        """Verify write/swap failure preserves existing master Zarr store."""
        self.extractor.extract_and_archive(
            polygon_input=self.sample_feature,
            basin_id='preserved_basin',
            weather_source='cpc',
            start_date='2020-01-01',
            end_date='2020-01-03',
        )

        # Simulate a failure during the swap step after old -> bak move.
        orig_replace = Path.replace
        call_count = 0

        def _fail_second_replace(self_path: Path, target: Path) -> Path:
            nonlocal call_count
            call_count += 1
            if call_count == 2:
                raise OSError('Simulated atomic swap failure')
            return orig_replace(self_path, target)

        dummy_ds = xr.Dataset(
            data_vars={
                'cpc_precipitation': (
                    ['basin', 'date'],
                    np.zeros((1, 2), dtype=np.float32),
                )
            },
            coords={
                'basin': ['corrupt_basin'],
                'date': pd.date_range('2020-01-01', periods=2, freq='1D'),
            },
        )
        with (
            mock.patch.object(Path, 'replace', _fail_second_replace),
            pytest.raises(OSError, match='Simulated atomic swap failure'),
        ):
            atomic_write_zarr_v2(
                dummy_ds,
                self.extractor.master_zarr_path,
                chunk_spec={'basin': 1, 'date': 2},
            )

        # Original master store must be rolled back intact.
        with xr.open_zarr(
            str(self.extractor.master_zarr_path),
            consolidated=True,
            decode_timedelta=False,
        ) as ds:
            assert list(ds.basin.to_numpy()) == ['preserved_basin']
            np.testing.assert_allclose(ds['cpc_precipitation'].to_numpy(), 12.5)

    def test_missing_archive_raises_file_not_found(self) -> None:
        """Verify a missing Zarr archive raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            self.extractor.extract_and_archive(
                polygon_input=self.sample_feature,
                weather_source='cpc',
                archive_uri=self.archives_dir / 'does_not_exist.zarr',
                start_date='2020-01-01',
                end_date='2020-01-05',
            )

    def test_missing_area_km2_raises_value_error(self) -> None:
        """Verify missing or non-positive area_km2 raises ValueError."""
        bad_feature = {
            'type': 'Feature',
            'geometry': self.sample_feature['geometry'],
            'properties': {'catchment_id': 'no_area_basin'},
        }
        with pytest.raises(ValueError, match='area_km2'):
            self.extractor.extract_and_archive(
                polygon_input=bad_feature,
                weather_source='cpc',
                start_date='2020-01-01',
                end_date='2020-01-05',
            )

    def test_common_validation_helpers(self) -> None:
        """Verify area fallthrough, small areas, polygon rules, and SSRF."""
        poly = shapely.geometry.box(-87.5, 40.0, -87.0, 40.5)
        # None area_km2 falls through to SUB_AREA; small areas stay > 0.
        assert (
            validate_positive_area_km2(
                {'area_km2': None, 'SUB_AREA': 0.002}, poly
            )
            == 0.002
        )
        with pytest.raises(ValueError, match='area_km2'):
            validate_positive_area_km2({'area_km2': True}, poly)

        # GeoJSON properties: null and feature['id'] priority.
        _, props, cid = parse_polygon_input(
            {
                'type': 'Feature',
                'id': '01013500',
                'geometry': shapely.geometry.mapping(poly),
                'properties': None,
            }
        )
        assert cid == '01013500'
        assert props == {}

        # Multi-feature FeatureCollection rejected explicitly.
        with pytest.raises(ValueError, match='single-feature'):
            parse_polygon_input(
                {
                    'type': 'FeatureCollection',
                    'features': [self.sample_feature, self.sample_feature],
                }
            )

        # Path traversal basin_id rejected.
        with pytest.raises(ValueError, match='Invalid basin_id'):
            parse_polygon_input(self.sample_feature, basin_id='../escape')

        # Oversized polygon vertex count rejected.
        angles = np.linspace(0, 2 * np.pi, MAX_POLYGON_VERTICES + 5)
        huge_ring = [
            (-87.2 + 0.1 * np.cos(a), 40.2 + 0.1 * np.sin(a)) for a in angles
        ]
        with pytest.raises(ValueError, match='vertex count'):
            parse_polygon_input(shapely.geometry.Polygon(huge_ring))

        # Symlink output directory and dangerous root rejected.
        link_dir = Path(self.temp_dir.name) / 'symlink_out'
        make_symlink(link_dir, self.output_dir)
        with pytest.raises(ValueError, match='symlink'):
            validate_output_dir(link_dir)
        with pytest.raises(ValueError, match='dangerous root'):
            validate_output_dir(Path('/'))

        # Remote URL scheme + SSRF validation.
        for bad_url in (
            'http://example.com/archive.zarr',
            'https://127.0.0.1/archive.zarr',
            'https://169.254.169.254/latest/meta-data',
            'https://10.0.0.5/archive.zarr',
            'https://localhost/archive.zarr',
            'file:///etc/passwd',
        ):
            with pytest.raises(ValueError, match=r'.'):
                validate_remote_zarr_url(bad_url)
        assert (
            validate_remote_zarr_url('gs://example-bucket/path/store.zarr')
            == 'gs://example-bucket/path/store.zarr'
        )

    def test_sub_80_percent_coverage_returns_nan(self) -> None:
        """Verify < 80% valid spatial coverage produces NaN."""
        lats = np.array([40.1, 40.3, 40.5, 40.7], dtype=np.float64)
        lons = np.array([-87.7, -87.5, -87.3, -87.1], dtype=np.float64)
        grid = np.full((5, len(lats), len(lons)), 10.0, dtype=np.float32)
        # Mask half the grid with NaN -> 50% coverage (< 80% threshold).
        grid[:, :, :2] = np.nan

        sparse_zarr = _write_gridded_zarr(
            self.archives_dir / 'sparse_cpc.zarr',
            {'cpc_precipitation': grid},
            start_date='2020-01-01',
            end_date='2020-01-05',
            lats=lats,
            lons=lons,
        )
        box_feature = {
            'type': 'Feature',
            'geometry': {
                'type': 'Polygon',
                'coordinates': [
                    [
                        [-87.8, 40.0],
                        [-87.0, 40.0],
                        [-87.0, 40.8],
                        [-87.8, 40.8],
                        [-87.8, 40.0],
                    ]
                ],
            },
            'properties': {
                'catchment_id': 'partial_nan_basin',
                'area_km2': 1200.0,
            },
        }
        res = self.extractor.extract_and_archive(
            polygon_input=box_feature,
            weather_source='cpc',
            archive_uri=sparse_zarr,
            start_date='2020-01-01',
            end_date='2020-01-05',
        )
        json.dumps(res, allow_nan=False)
        with xr.open_zarr(
            str(self.extractor.master_zarr_path),
            consolidated=True,
            decode_timedelta=False,
        ) as ds:
            vals = (
                ds['cpc_precipitation']
                .sel(basin='partial_nan_basin')
                .to_numpy()
            )
            assert np.all(np.isnan(vals))

    def test_incremental_date_and_lead_extension_preserves_prior_data(
        self,
    ) -> None:
        """Verify date/lead extension preserves prior data and updates hits."""
        # Extract Jan 1-5 for test_basin_01 (value = 12.5).
        self.extractor.extract_and_archive(
            polygon_input=self.sample_feature,
            basin_id='test_basin_01',
            weather_source='cpc',
            start_date='2020-01-01',
            end_date='2020-01-05',
        )
        # Extend SAME basin & variable to Jan 6-10 (value = 25.0).
        cpc_ext = _write_gridded_zarr(
            self.archives_dir / 'cpc_ext.zarr',
            {'cpc_precipitation': 25.0},
            start_date='2020-01-06',
            end_date='2020-01-10',
        )
        self.extractor.extract_and_archive(
            polygon_input=self.sample_feature,
            basin_id='test_basin_01',
            weather_source='cpc',
            archive_uri=cpc_ext,
            start_date='2020-01-06',
            end_date='2020-01-10',
        )
        with xr.open_zarr(
            str(self.extractor.master_zarr_path),
            consolidated=True,
            decode_timedelta=False,
        ) as ds:
            vals = ds['cpc_precipitation'].sel(basin='test_basin_01').to_numpy()
            assert len(vals) == 10
            np.testing.assert_allclose(vals[:5], 12.5, rtol=1e-5)
            np.testing.assert_allclose(vals[5:], 25.0, rtol=1e-5)

        # Re-extracting an overlapping slice with legitimate NaN updates only
        # that slice while leaving prior and later dates intact.
        cpc_nan = _write_gridded_zarr(
            self.archives_dir / 'cpc_nan.zarr',
            {'cpc_precipitation': np.nan},
            start_date='2020-01-03',
            end_date='2020-01-04',
        )
        self.extractor.extract_and_archive(
            polygon_input=self.sample_feature,
            basin_id='test_basin_01',
            weather_source='cpc',
            archive_uri=cpc_nan,
            start_date='2020-01-03',
            end_date='2020-01-04',
        )
        with xr.open_zarr(
            str(self.extractor.master_zarr_path),
            consolidated=True,
            decode_timedelta=False,
        ) as ds:
            vals = ds['cpc_precipitation'].sel(basin='test_basin_01').to_numpy()
            np.testing.assert_allclose(vals[:2], 12.5, rtol=1e-5)
            assert np.all(np.isnan(vals[2:4]))
            np.testing.assert_allclose(vals[4], 12.5, rtol=1e-5)
            np.testing.assert_allclose(vals[5:], 25.0, rtol=1e-5)

        # Verify 3D lead_time incremental extension preserves prior leads.
        lead_ext = HistoricalZarrExtractor(
            output_dir=Path(self.temp_dir.name) / 'lead_ext'
        )
        ifs_a = _write_gridded_zarr(
            self.archives_dir / 'ifs_a.zarr',
            {'hres_total_precipitation': 4.0},
            start_date='2020-01-01',
            end_date='2020-01-01',
            lead_time=(np.array([6, 12], dtype=np.int64), {'units': 'hours'}),
        )
        ifs_b = _write_gridded_zarr(
            self.archives_dir / 'ifs_b.zarr',
            {'hres_total_precipitation': 9.0},
            start_date='2020-01-01',
            end_date='2020-01-01',
            lead_time=(np.array([18, 24], dtype=np.int64), {'units': 'hours'}),
        )
        lead_ext.extract_and_archive(
            polygon_input=self.sample_feature,
            weather_source='ifs',
            variables=['hres_total_precipitation'],
            archive_uri=ifs_a,
            start_date='2020-01-01',
            end_date='2020-01-01',
        )
        lead_ext.extract_and_archive(
            polygon_input=self.sample_feature,
            weather_source='ifs',
            variables=['hres_total_precipitation'],
            archive_uri=ifs_b,
            start_date='2020-01-01',
            end_date='2020-01-01',
        )
        with xr.open_zarr(
            str(lead_ext.master_zarr_path),
            consolidated=True,
            decode_timedelta=False,
        ) as ds:
            vals_3d = ds['hres_total_precipitation'].to_numpy()[0, 0, :]
            np.testing.assert_allclose(vals_3d, [4.0, 4.0, 9.0, 9.0], rtol=1e-5)

    def test_batch_single_write_and_duplicate_basin_dedup(self) -> None:
        """Verify batch writes master once and deduplicates repeat basin IDs."""
        feat2 = {
            'type': 'Feature',
            'geometry': self.sample_feature['geometry'],
            'properties': {'catchment_id': 'test_basin_02', 'area_km2': 720.0},
        }
        feat1_updated = {
            **self.sample_feature,
            'properties': {
                **self.sample_feature['properties'],
                'area_km2': 999.0,
            },
        }
        with mock.patch(
            'frontend._zarr_common.atomic_write_zarr_v2',
            wraps=atomic_write_zarr_v2,
        ) as mock_write:
            res = self.extractor.extract_and_archive_batch(
                features=[self.sample_feature, feat2, feat1_updated],
                weather_source='cpc',
                start_date='2020-01-01',
                end_date='2020-01-05',
            )
        mock_write.assert_called_once()
        assert res['basins_extracted_count'] == _EXPECTED_BATCH_BASINS
        with xr.open_zarr(
            str(self.extractor.master_zarr_path),
            consolidated=True,
            decode_timedelta=False,
        ) as ds:
            assert list(ds.basin.to_numpy()) == [
                'test_basin_01',
                'test_basin_02',
            ]
            np.testing.assert_allclose(
                ds['area_km2'].sel(basin='test_basin_01').to_numpy(), 999.0
            )

    def test_invalid_freq_rejected_and_daily_aliases_accepted(self) -> None:
        """Verify unsupported freq fails loudly while daily aliases succeed."""
        for bad_freq in ('1H', '6H', 'weekly', ''):
            with pytest.raises(ValueError, match='Unsupported freq'):
                self.extractor.extract_and_archive(
                    polygon_input=self.sample_feature,
                    weather_source='cpc',
                    start_date='2020-01-01',
                    end_date='2020-01-03',
                    freq=bad_freq,
                )
            with pytest.raises(ValueError, match='Unsupported freq'):
                self.extractor.extract_and_archive_batch(
                    features=[self.sample_feature],
                    weather_source='cpc',
                    start_date='2020-01-01',
                    end_date='2020-01-03',
                    freq=bad_freq,
                )

        res = self.extractor.extract_and_archive(
            polygon_input=self.sample_feature,
            weather_source='cpc',
            start_date='2020-01-01',
            end_date='2020-01-03',
            freq='daily',
        )
        assert res['status'] == 'success'
        with xr.open_zarr(
            str(self.extractor.master_zarr_path),
            consolidated=True,
            decode_timedelta=False,
        ) as ds:
            assert ds.attrs.get('temporal_resolution') == '1D'

    def test_remote_url_hardening_and_https_storage_options(self) -> None:
        """Verify :: chaining, embedded creds, redirects, and aiohttp gate."""
        for bad_url in (
            'gs://b/s.zarr::http://169.254.169.254/latest',
            'simplecache::https://example.com/s.zarr',
            'https://u:p@example.com/s.zarr',
            'gs://u:p@bucket/s.zarr',
            'gs:///path/store.zarr',
            'https://:443/store.zarr',
        ):
            with pytest.raises(ValueError, match=r'.'):
                validate_remote_zarr_url(bad_url)

        https_opts = _remote_storage_options('https')
        assert https_opts['allow_redirects'] is False
        assert 'timeout' in https_opts['client_kwargs']

        with (
            mock.patch.dict(sys.modules, {'aiohttp': None}),
            pytest.raises(ImportError, match='aiohttp'),
        ):
            _remote_storage_options('https')

    def test_lexical_symlink_ancestor_bypass_and_protected_dirs(self) -> None:
        """Verify <dir>/sym/../target and protected OS dirs are rejected."""
        base = Path(self.temp_dir.name)
        real_parent = base / 'real_parent'
        real_parent.mkdir(parents=True, exist_ok=True)
        sym = base / 'sym'
        make_symlink(sym, real_parent)

        with pytest.raises(ValueError, match=r'\.\.|traversal'):
            validate_output_dir(sym / '..' / 'target')
        with pytest.raises(
            ValueError, match=r'dangerous root|protected directory'
        ):
            validate_output_dir(Path(tempfile.gettempdir()))
        if sys.platform != 'win32':
            with pytest.raises(
                ValueError, match=r'dangerous root|protected directory'
            ):
                validate_output_dir(Path('/tmp'))  # noqa: S108
            with pytest.raises(ValueError, match='system directory'):
                validate_output_dir(Path('/etc/openhydronet_test'))

    def test_atomic_write_regular_file_and_cache_invalidation_order(
        self,
    ) -> None:
        """Verify regular file target is rejected and cache clears on swap."""
        dummy_ds = xr.Dataset(
            data_vars={
                'cpc_precipitation': (
                    ['basin', 'date'],
                    np.ones((1, 2), dtype=np.float32),
                )
            },
            coords={
                'basin': ['b1'],
                'date': pd.date_range('2020-01-01', periods=2, freq='1D'),
            },
        )
        regular_file = self.output_dir / 'regular.zarr'
        self.output_dir.mkdir(parents=True, exist_ok=True)
        regular_file.write_text('not a zarr dir', encoding='utf-8')
        with pytest.raises(ValueError, match='not a directory'):
            atomic_write_zarr_v2(
                dummy_ds, regular_file, chunk_spec={'basin': 1, 'date': 2}
            )
        assert regular_file.read_text(encoding='utf-8') == 'not a zarr dir'

        # Verify cache invalidates immediately after swap even if bak cleanup
        # fails.
        store_path = self.output_dir / 'existing_store.zarr'
        atomic_write_zarr_v2(
            dummy_ds, store_path, chunk_spec={'basin': 1, 'date': 2}
        )
        with (
            mock.patch(
                'frontend._zarr_common.invalidate_zarr_inspect_cache'
            ) as mock_inv,
            mock.patch(
                'frontend._common.safe_rmtree',
                side_effect=OSError('simulated bak cleanup failure'),
            ),
            pytest.raises(OSError, match='simulated bak cleanup failure'),
        ):
            atomic_write_zarr_v2(
                dummy_ds, store_path, chunk_spec={'basin': 1, 'date': 2}
            )
        mock_inv.assert_called_once_with(store_path.resolve())

        # Optional coerce_string_coords writes object/vlen-utf8 string coords.
        bytes_ds = xr.Dataset(
            data_vars={'v': (['basin'], np.array([1.0], dtype=np.float32))},
            coords={'basin': ('basin', np.array([b'b1'], dtype='|S4'))},
        )
        obj_store = self.output_dir / 'obj_coords.zarr'
        atomic_write_zarr_v2(
            bytes_ds,
            obj_store,
            chunk_spec={'basin': 1},
            coerce_string_coords=True,
        )
        zarray = json.loads(
            (obj_store / 'basin' / '.zarray').read_text(encoding='utf-8')
        )
        assert zarray['dtype'] == '|O'
        assert zarray['chunks'] == [1]

    def test_pre_parse_vertex_cap_and_epsg4326_bounds(self) -> None:
        """Verify pre-parse vertex cap, EPSG:4326 bounds, and RFC 7946 split."""
        angles = np.linspace(0, 2 * np.pi, MAX_POLYGON_VERTICES + 5)
        huge_ring = [
            [-87.2 + 0.1 * float(np.cos(a)), 40.2 + 0.1 * float(np.sin(a))]
            for a in angles
        ]
        huge_geojson = {
            'type': 'Feature',
            'geometry': {'type': 'Polygon', 'coordinates': [huge_ring]},
            'properties': {'basin_id': 'huge_poly', 'area_km2': 100.0},
        }
        with (
            mock.patch('frontend._zarr_common.shapely.geometry.shape') as m_shp,
            pytest.raises(ValueError, match='vertex count'),
        ):
            parse_polygon_input(huge_geojson)
        m_shp.assert_not_called()

        # Projected / out-of-bounds EPSG:4326 coordinates rejected.
        with pytest.raises(ValueError, match='EPSG:4326'):
            parse_polygon_input(
                shapely.geometry.box(
                    500_000.0, 4_400_000.0, 501_000.0, 4_401_000.0
                )
            )
        with pytest.raises(ValueError, match='EPSG:4326'):
            parse_polygon_input(shapely.geometry.box(-10.0, 89.0, 10.0, 95.0))

        # Unsplit polygon spanning > 180 deg longitude rejected.
        with pytest.raises(ValueError, match='180 degrees'):
            parse_polygon_input(shapely.geometry.box(-179.0, 10.0, 179.0, 11.0))

        # RFC 7946 split antimeridian MultiPolygon is accepted.
        split_antimeridian = shapely.geometry.MultiPolygon(
            [
                shapely.geometry.box(179.0, 10.0, 180.0, 11.0),
                shapely.geometry.box(-180.0, 10.0, -179.0, 11.0),
            ]
        )
        geom, _, _ = parse_polygon_input(
            split_antimeridian, basin_id='fiji_split'
        )
        assert isinstance(geom, shapely.geometry.MultiPolygon)


if __name__ == '__main__':
    unittest.main()
