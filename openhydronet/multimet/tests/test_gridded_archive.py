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

"""Unit tests for gridded Zarr archive extraction and data invariants."""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING

import fsspec
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely.geometry
import xarray as xr

from openhydronet.multimet.timeseries_extractors.config import (
    DEFAULT_STORAGE_PATHS,
    MISSING_FRACTION_VAR,
    PRODUCT_BANDS,
    Product,
)
from openhydronet.multimet.timeseries_extractors.cpc import CPCExtractor
from openhydronet.multimet.timeseries_extractors.era5_land import (
    ERA5LandExtractor,
)
from openhydronet.multimet.timeseries_extractors.gridded_archive import (
    _WARNED_MISSING_VARS,
    GriddedArchiveError,
    extract_forecast_from_archive,
    extract_nowcast_from_archive,
    open_gridded_archive,
)
from openhydronet.multimet.timeseries_extractors.hres import HRESExtractor
from openhydronet.multimet.timeseries_extractors.imerg import IMERGExtractor
from openhydronet.multimet.timeseries_extractors.runner import (
    _build_parser,
    extract_multimet_serial,
)
from openhydronet.multimet.timeseries_extractors.zarr_writer import (
    check_zarr_store_exists,
)
from openhydronet.multimet.utils.zonal import (
    ZonalWeightCalculator,
    ZonalWeightMatrix,
)

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit


def test_no_hardcoded_gs_bucket_paths_in_config() -> None:
    """Verify no hardcoded ``gs://`` bucket URIs exist in storage defaults."""
    for prod, paths_map in DEFAULT_STORAGE_PATHS.items():
        for key, val in paths_map.items():
            assert not str(val).startswith(('gs://', 'gcs://')), (
                f'Found prohibited hardcoded GCS bucket URI in '
                f'DEFAULT_STORAGE_PATHS[{prod}][{key!r}] = {val!r}'
            )


def test_out_of_domain_basin_never_snaps_to_nearest_cell() -> None:
    """Verify an out-of-domain basin gets zero weight and NaN, not a snap."""
    lats = np.linspace(35.0, 45.0, 21, dtype=np.float64)
    lons = np.linspace(-95.0, -80.0, 31, dtype=np.float64)

    in_domain_poly = shapely.geometry.box(-88.0, 39.0, -87.0, 40.0)
    out_of_domain_poly = shapely.geometry.box(10.0, 48.0, 11.0, 49.0)

    gdf = gpd.GeoDataFrame(
        {'geometry': [in_domain_poly, out_of_domain_poly]},
        index=['basin_us', 'basin_europe'],
        crs='EPSG:4326',
    )

    calc = ZonalWeightCalculator(lats, lons, cell_res_lat=0.5, cell_res_lon=0.5)
    lat_eu, lon_eu, w_eu = calc.compute_weights(
        'basin_europe', out_of_domain_poly
    )
    assert len(w_eu) == 0
    assert len(lat_eu) == 0
    assert len(lon_eu) == 0

    matrix = ZonalWeightMatrix.from_geodataframe(
        gdf, lats, lons, cell_res_lat=0.5, cell_res_lon=0.5
    )
    assert bool(matrix.has_weights[0]) is True
    assert bool(matrix.has_weights[1]) is False

    grid_2d = np.full((len(lats), len(lons)), 25.0, dtype=np.float32)
    vals, missing = matrix.reduce_2d_with_coverage(grid_2d)
    assert np.isclose(vals[0], 25.0)
    assert np.isclose(missing[0], 0.0)
    assert np.isnan(vals[1])
    assert np.isclose(missing[1], 1.0)


def test_partial_coverage_missing_fraction_matches_cookie_cutter() -> None:
    """Verify 80% valid basin coverage threshold and missing_fraction."""
    lats = np.array([40.5], dtype=np.float64)
    lons = np.array([-89.5, -88.5, -87.5, -86.5, -85.5], dtype=np.float64)
    poly = shapely.geometry.box(-90.0, 40.0, -85.0, 41.0)
    gdf = gpd.GeoDataFrame(
        {'geometry': [poly]}, index=['coastal_basin'], crs='EPSG:4326'
    )
    matrix = ZonalWeightMatrix.from_geodataframe(
        gdf, lats, lons, cell_res_lat=1.0, cell_res_lon=1.0
    )

    grid_80 = np.array([[10.0, 10.0, 10.0, 10.0, np.nan]], dtype=np.float32)
    vals_80, missing_80 = matrix.reduce_2d_with_coverage(grid_80)
    assert np.isclose(vals_80[0], 10.0, atol=1e-4)
    assert np.isclose(float(missing_80[0]), 0.20, atol=1e-4)

    grid_40 = np.array([[10.0, 10.0, np.nan, np.nan, np.nan]], dtype=np.float32)
    vals_40, missing_40 = matrix.reduce_2d_with_coverage(grid_40)
    assert np.isnan(vals_40[0])
    assert np.isclose(float(missing_40[0]), 0.60, atol=1e-4)


def test_check_zarr_store_exists_does_not_mask_storage_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify storage OSErrors propagate directly and are never masked."""

    class ValidFS:
        def exists(self, path: str) -> bool:
            return path.endswith('zarr.json')

    monkeypatch.setattr(
        fsspec.core,
        'url_to_fs',
        lambda url: (ValidFS(), url.removeprefix('gs://')),
    )
    assert check_zarr_store_exists('gs://example-bucket/test.zarr') is True

    class AlwaysFailingFS:
        def exists(self, path: str) -> bool:
            del path
            raise OSError('403 Forbidden: persistent permission failure')

    monkeypatch.setattr(
        fsspec.core,
        'url_to_fs',
        lambda url: (AlwaysFailingFS(), url.removeprefix('gs://')),
    )
    with pytest.raises(OSError, match='403 Forbidden'):
        check_zarr_store_exists('gs://example-bucket/test.zarr')


def test_multi_band_missing_fraction_uses_maximum_across_bands(
    tmp_path: Path, us_basins_gdf: gpd.GeoDataFrame
) -> None:
    """Verify missing_fraction is aggregated via np.maximum across bands."""
    lats = np.linspace(-89.75, 89.75, 360, dtype=np.float32)
    lons = np.linspace(-179.75, 179.75, 720, dtype=np.float32)
    times = pd.date_range('2022-05-01', '2022-05-02', freq='D')

    precip = np.full((len(times), len(lats), len(lons)), 12.5, dtype=np.float32)
    stations = np.full(
        (len(times), len(lats), len(lons)), 5.0, dtype=np.float32
    )
    _, min_lat, _, max_lat = us_basins_gdf.total_bounds
    # Keep stations active outside the basins on day 0 (so it is not treated as
    # an unpublished all-NaN band day) while completely missing over all basins.
    stations[0, (lats >= min_lat - 0.5) & (lats <= max_lat + 0.5), :] = np.nan

    ds_archive = xr.Dataset(
        data_vars={
            'cpc_precipitation': (['time', 'latitude', 'longitude'], precip),
            'cpc_num_stations': (['time', 'latitude', 'longitude'], stations),
        },
        coords={'time': times.to_numpy(), 'latitude': lats, 'longitude': lons},
    )
    store_path = tmp_path / 'cpc_missing_band.zarr'
    ds_archive.to_zarr(store_path)

    ext = CPCExtractor(data_dir=str(store_path), source='archive')
    ds_out = ext.extract_for_basins(
        us_basins_gdf, start_date='2022-05-01', end_date='2022-05-02'
    )
    assert np.allclose(ds_out['cpc_missing_fraction'].to_numpy()[:, 0], 1.0)
    assert np.allclose(ds_out['cpc_missing_fraction'].to_numpy()[:, 1], 0.0)


def test_cpc_archive_extraction_and_deduplicated_warning(
    tmp_path: Path,
    us_basins_gdf: gpd.GeoDataFrame,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Test CPC archive extraction and single warning for missing stations."""
    _WARNED_MISSING_VARS.clear()
    lats = np.linspace(-89.75, 89.75, 360, dtype=np.float32)
    lons = np.linspace(-179.75, 179.75, 720, dtype=np.float32)
    times = pd.date_range('2022-05-01', '2022-05-03', freq='D')

    precip = np.full((len(times), len(lats), len(lons)), 12.5, dtype=np.float32)
    ds_archive = xr.Dataset(
        data_vars={
            'cpc_precipitation': (['time', 'latitude', 'longitude'], precip),
        },
        coords={'time': times.to_numpy(), 'latitude': lats, 'longitude': lons},
    )
    store_path = tmp_path / 'cpc_daily_surface.zarr'
    ds_archive.to_zarr(store_path)

    ext = CPCExtractor(data_dir=str(store_path), source='archive')
    with caplog.at_level(logging.WARNING):
        ds_out1 = ext.extract_for_basins(
            us_basins_gdf, start_date='2022-05-01', end_date='2022-05-03'
        )
        ext.extract_for_basins(
            us_basins_gdf, start_date='2022-05-01', end_date='2022-05-03'
        )

    assert 'cpc_precipitation' in ds_out1.data_vars
    assert 'cpc_num_stations' in ds_out1.data_vars
    assert 'cpc_missing_fraction' in ds_out1.data_vars
    assert np.allclose(ds_out1['cpc_precipitation'].to_numpy(), 12.5, atol=1e-3)
    assert np.all(np.isnan(ds_out1['cpc_num_stations'].to_numpy()))
    assert np.allclose(ds_out1['cpc_missing_fraction'].to_numpy(), 0.0)

    station_warnings = [
        rec for rec in caplog.records if 'cpc_num_stations' in rec.getMessage()
    ]
    assert len(station_warnings) == 1


def test_era5_land_archive_extraction_with_min_max_temperature(
    tmp_path: Path, us_basins_gdf: gpd.GeoDataFrame
) -> None:
    """Test ERA5-Land archive extraction on descending lats with 39 bands."""
    lats = np.linspace(90.0, -90.0, 181, dtype=np.float32)
    lons = np.linspace(-180.0, 179.0, 360, dtype=np.float32)
    times = pd.date_range('2021-07-01', '2021-07-02', freq='D')

    data_vars = {}
    for idx, band in enumerate(PRODUCT_BANDS[Product.ERA5_LAND]):
        val = 10.0 + float(idx)
        if band == 'era5land_temperature_2m_min':
            val = 14.0
        elif band == 'era5land_temperature_2m':
            val = 20.0
        elif band == 'era5land_temperature_2m_max':
            val = 26.0
        data_vars[band] = (
            ['time', 'latitude', 'longitude'],
            np.full((len(times), len(lats), len(lons)), val, dtype=np.float32),
        )

    ds_archive = xr.Dataset(
        data_vars=data_vars,
        coords={'time': times.to_numpy(), 'latitude': lats, 'longitude': lons},
    )
    store_path = tmp_path / 'era5_land_daily_surface.zarr'
    ds_archive.to_zarr(store_path)

    ext = ERA5LandExtractor(data_dir=str(store_path), source='archive')
    ds_out = ext.extract_for_basins(
        us_basins_gdf, start_date='2021-07-01', end_date='2021-07-02'
    )
    for band in PRODUCT_BANDS[Product.ERA5_LAND]:
        assert band in ds_out.data_vars
    assert MISSING_FRACTION_VAR[Product.ERA5_LAND] in ds_out.data_vars
    assert np.allclose(
        ds_out['era5land_temperature_2m_min'].to_numpy(), 14.0, atol=1e-3
    )
    assert np.allclose(
        ds_out['era5land_temperature_2m'].to_numpy(), 20.0, atol=1e-3
    )
    assert np.allclose(
        ds_out['era5land_temperature_2m_max'].to_numpy(), 26.0, atol=1e-3
    )
    assert np.allclose(ds_out['era5land_missing_fraction'].to_numpy(), 0.0)


def test_hres_archive_extraction_unit_conversion_and_lon_wrapping(
    tmp_path: Path, us_basins_gdf: gpd.GeoDataFrame
) -> None:
    """Test HRES archive extraction from [0, 360) lons and native units."""
    lats = np.linspace(-90.0, 90.0, 181, dtype=np.float32)
    lons = np.linspace(0.0, 359.0, 360, dtype=np.float32)
    times = pd.date_range('2023-03-01', '2023-03-02', freq='D')
    leads = np.arange(1, 11, dtype=np.int32)
    shape = (len(times), len(leads), len(lats), len(lons))

    ds_archive = xr.Dataset(
        data_vars={
            'temperature_2m': (
                ['time', 'lead_time', 'latitude', 'longitude'],
                np.full(shape, 293.15, dtype=np.float32),
            ),
            'surface_pressure': (
                ['time', 'lead_time', 'latitude', 'longitude'],
                np.full(shape, 101325.0, dtype=np.float32),
            ),
            'total_precipitation': (
                ['time', 'lead_time', 'latitude', 'longitude'],
                np.full(shape, 0.015, dtype=np.float32),
            ),
            'surface_net_solar_radiation': (
                ['time', 'lead_time', 'latitude', 'longitude'],
                np.full(shape, 86400.0 * 200.0, dtype=np.float32),
            ),
            'surface_net_thermal_radiation': (
                ['time', 'lead_time', 'latitude', 'longitude'],
                np.full(shape, -86400.0 * 50.0, dtype=np.float32),
            ),
        },
        coords={
            'time': times.to_numpy(),
            'lead_time': leads,
            'latitude': lats,
            'longitude': lons,
        },
    )
    store_path = tmp_path / 'hres_daily_surface.zarr'
    ds_archive.to_zarr(store_path)

    ext = HRESExtractor(data_dir=str(store_path), source='archive')
    ds_out = ext.extract_for_basins(
        us_basins_gdf, start_date='2023-03-01', end_date='2023-03-02'
    )
    assert ds_out['hres_temperature_2m'].shape == (len(us_basins_gdf), 2, 10)
    assert np.issubdtype(ds_out['lead_time'].dtype, np.timedelta64)
    assert np.allclose(
        ds_out['hres_temperature_2m'].to_numpy(), 20.0, atol=1e-2
    )
    assert np.allclose(
        ds_out['hres_surface_pressure'].to_numpy(), 101.325, atol=1e-2
    )
    assert np.allclose(
        ds_out['hres_total_precipitation'].to_numpy(), 15.0, atol=1e-2
    )
    assert np.allclose(
        ds_out['hres_surface_net_solar_radiation'].to_numpy(), 200.0, atol=1e-2
    )
    assert np.allclose(
        ds_out['hres_surface_net_thermal_radiation'].to_numpy(),
        -50.0,
        atol=1e-2,
    )
    assert np.allclose(ds_out['hres_missing_fraction'].to_numpy(), 0.0)


def test_strict_validation_missing_dates_and_non_overlapping_window(
    tmp_path: Path, us_basins_gdf: gpd.GeoDataFrame
) -> None:
    """Verify omitting dates or requesting non-overlapping dates raises."""
    lats = np.linspace(-89.75, 89.75, 36, dtype=np.float32)
    lons = np.linspace(-179.75, 179.75, 72, dtype=np.float32)
    times = pd.date_range('2020-01-01', '2020-01-05', freq='D')
    ds_archive = xr.Dataset(
        data_vars={
            'imerg_precipitation': (
                ['time', 'latitude', 'longitude'],
                np.full(
                    (len(times), len(lats), len(lons)), 4.0, dtype=np.float32
                ),
            ),
        },
        coords={'time': times.to_numpy(), 'latitude': lats, 'longitude': lons},
    )
    store_path = tmp_path / 'imerg_daily_surface.zarr'
    ds_archive.to_zarr(store_path)

    ext = IMERGExtractor(data_dir=str(store_path), source='archive')
    with pytest.raises(ValueError, match='start_date and end_date'):
        ext.extract_for_basins(us_basins_gdf)

    with pytest.raises(GriddedArchiveError, match='no overlap'):
        ext.extract_for_basins(
            us_basins_gdf, start_date='2025-01-01', end_date='2025-01-05'
        )


def test_serial_runner_with_archive_stores(
    tmp_path: Path, us_basins_gdf: gpd.GeoDataFrame
) -> None:
    """Test extract_multimet_serial end-to-end with explicit archive_stores."""
    lats = np.linspace(-89.75, 89.75, 360, dtype=np.float32)
    lons = np.linspace(-179.75, 179.75, 720, dtype=np.float32)
    times = pd.date_range('2022-01-01', '2022-01-02', freq='D')

    cpc_store = tmp_path / 'cpc_archive.zarr'
    xr.Dataset(
        data_vars={
            'cpc_precipitation': (
                ['time', 'latitude', 'longitude'],
                np.full((2, 360, 720), 6.0, dtype=np.float32),
            ),
            'cpc_num_stations': (
                ['time', 'latitude', 'longitude'],
                np.full((2, 360, 720), 4.0, dtype=np.float32),
            ),
        },
        coords={'time': times.to_numpy(), 'latitude': lats, 'longitude': lons},
    ).to_zarr(cpc_store)

    out_dir = tmp_path / 'output_stores'
    stores = extract_multimet_serial(
        basins=us_basins_gdf,
        output_dir=out_dir,
        products=['CPC'],
        start_date='2022-01-01',
        end_date='2022-01-02',
        source='archive',
        archive_stores={'CPC': str(cpc_store)},
    )
    assert 'CPC' in stores
    with xr.open_zarr(stores['CPC']) as ds_written:
        assert np.allclose(
            ds_written['cpc_precipitation'].to_numpy(), 6.0, atol=1e-3
        )
        assert np.allclose(
            ds_written['cpc_num_stations'].to_numpy(), 4.0, atol=1e-3
        )
        assert np.allclose(
            ds_written['cpc_missing_fraction'].to_numpy(), 0.0, atol=1e-3
        )


def test_runner_requires_explicit_basins_and_output_flags(
    tmp_path: Path,
) -> None:
    """Verify runner CLI requires explicit basins_path and output_dir flags."""
    parser = _build_parser()
    basins_arg = str(tmp_path / 'basins.geojson')
    output_arg = str(tmp_path / 'out_stores')

    with pytest.raises(SystemExit):
        parser.parse_args(
            ['--start_date', '2022-01-01', '--end_date', '2022-01-02']
        )

    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                '--basins_path',
                basins_arg,
                '--start_date',
                '2022-01-01',
                '--end_date',
                '2022-01-02',
            ]
        )

    args = parser.parse_args(
        [
            '--basins_path',
            basins_arg,
            '--output_dir',
            output_arg,
            '--start_date',
            '2022-01-01',
            '--end_date',
            '2022-01-02',
        ]
    )
    assert args.basins_path == [basins_arg]
    assert args.output_dir == output_arg


def test_hres_archive_01_deg_grid_with_precomputed_weights_matrix(
    tmp_path: Path,
) -> None:
    """Verify HRESExtractor(source='archive') uses 0.1-deg grid & weights."""
    ext_arch_default = HRESExtractor(
        data_dir='gs://example-bucket/hres_01deg.zarr', source='archive'
    )
    assert ext_arch_default.lats is None
    assert ext_arch_default.lons is None

    ext_wb2 = HRESExtractor(source='wb2')
    assert ext_wb2.lats.shape == (721,)
    assert ext_wb2.lons.shape == (1440,)
    assert np.isclose(abs(ext_wb2.lats[1] - ext_wb2.lats[0]), 0.25)

    lats = np.round(np.arange(38.0, 42.05, 0.1, dtype=np.float64), 4)
    lons = np.round(np.arange(-90.0, -85.95, 0.1, dtype=np.float64), 4)
    times = pd.date_range('2023-06-01', '2023-06-02', freq='D')
    leads = np.arange(1, 11, dtype=np.int32)
    shape = (len(times), len(leads), len(lats), len(lons))

    store_path = tmp_path / 'hres_01deg.zarr'
    xr.Dataset(
        data_vars={
            'temperature_2m': (
                ['time', 'lead_time', 'latitude', 'longitude'],
                np.full(shape, 295.15, dtype=np.float32),
            ),
            'surface_pressure': (
                ['time', 'lead_time', 'latitude', 'longitude'],
                np.full(shape, 100000.0, dtype=np.float32),
            ),
            'total_precipitation': (
                ['time', 'lead_time', 'latitude', 'longitude'],
                np.full(shape, 0.010, dtype=np.float32),
            ),
        },
        coords={
            'time': times.to_numpy(),
            'lead_time': leads,
            'latitude': lats,
            'longitude': lons,
        },
    ).to_zarr(store_path)

    basin_gdf = gpd.GeoDataFrame(
        {'geometry': [shapely.geometry.box(-88.5, 39.5, -87.5, 40.5)]},
        index=pd.Index(['b_01deg'], name='basin'),
        crs='EPSG:4326',
    )

    ext = HRESExtractor(data_dir=str(store_path), source='archive')
    np.testing.assert_allclose(ext.lats, lats)
    np.testing.assert_allclose(ext.lons, lons)

    precomputed_wm = ZonalWeightMatrix.from_geodataframe(
        basin_gdf, ext.lats, ext.lons, cell_res_lat=0.1, cell_res_lon=0.1
    )
    ds_out = ext.extract_for_basins(
        basin_gdf,
        start_date='2023-06-01',
        end_date='2023-06-02',
        weights_matrix=precomputed_wm,
    )
    assert np.allclose(
        ds_out['hres_temperature_2m'].to_numpy(), 22.0, atol=1e-2
    )
    assert np.allclose(
        ds_out['hres_surface_pressure'].to_numpy(), 100.0, atol=1e-2
    )
    assert np.allclose(
        ds_out['hres_total_precipitation'].to_numpy(), 10.0, atol=1e-2
    )
    assert np.allclose(ds_out['hres_missing_fraction'].to_numpy(), 0.0)


def test_hres_archive_wb2_all_nan_radiation_does_not_mark_missing_fraction_1(
    tmp_path: Path,
) -> None:
    """Verify all-NaN WB2 radiation bands do not inflate missing_fraction."""
    lats = np.array([39.5, 40.5], dtype=np.float32)
    lons = np.array([-88.5, -87.5], dtype=np.float32)
    times = pd.date_range('2020-05-01', '2020-05-02', freq='D')
    leads = np.arange(1, 11, dtype=np.int32)
    shape = (len(times), len(leads), len(lats), len(lons))

    temp = np.full(shape, 293.15, dtype=np.float32)
    pres = np.full(shape, 101325.0, dtype=np.float32)
    precip = np.full(shape, 0.005, dtype=np.float32)
    temp[1, 0, :, :] = np.nan
    pres[1, 0, :, :] = np.nan
    precip[1, 0, :, :] = np.nan

    store_path = tmp_path / 'hres_wb2_radiation_nan.zarr'
    xr.Dataset(
        data_vars={
            'temperature_2m': (
                ['time', 'lead_time', 'latitude', 'longitude'],
                temp,
            ),
            'surface_pressure': (
                ['time', 'lead_time', 'latitude', 'longitude'],
                pres,
            ),
            'total_precipitation': (
                ['time', 'lead_time', 'latitude', 'longitude'],
                precip,
            ),
            'surface_net_solar_radiation': (
                ['time', 'lead_time', 'latitude', 'longitude'],
                np.full(shape, np.nan, dtype=np.float32),
            ),
            'surface_net_thermal_radiation': (
                ['time', 'lead_time', 'latitude', 'longitude'],
                np.full(shape, np.nan, dtype=np.float32),
            ),
        },
        coords={
            'time': times.to_numpy(),
            'lead_time': leads,
            'latitude': lats,
            'longitude': lons,
        },
    ).to_zarr(store_path)

    basin_gdf = gpd.GeoDataFrame(
        {'geometry': [shapely.geometry.box(-89.0, 39.0, -87.0, 41.0)]},
        index=pd.Index(['b_wb2'], name='basin'),
        crs='EPSG:4326',
    )

    ext = HRESExtractor(data_dir=str(store_path), source='archive')
    ds_out = ext.extract_for_basins(
        basin_gdf, start_date='2020-05-01', end_date='2020-05-02'
    )
    assert np.allclose(ds_out['hres_missing_fraction'].to_numpy()[0, 0, :], 0.0)
    assert np.allclose(
        ds_out['hres_temperature_2m'].to_numpy()[0, 0, :], 20.0, atol=1e-2
    )
    assert np.all(
        np.isnan(ds_out['hres_surface_net_solar_radiation'].to_numpy())
    )
    assert np.isclose(ds_out['hres_missing_fraction'].to_numpy()[0, 1, 0], 1.0)
    assert np.allclose(
        ds_out['hres_missing_fraction'].to_numpy()[0, 1, 1:], 0.0
    )


def test_extract_nowcast_from_archive_transposes_dimension_order(
    tmp_path: Path,
) -> None:
    """Verify extract_nowcast_from_archive transposes non-standard dims."""
    lats = np.array([39.5, 40.5], dtype=np.float32)
    lons = np.array([-88.5, -87.5], dtype=np.float32)
    times = pd.date_range('2022-05-01', '2022-05-03', freq='D')

    vals = np.empty((len(lats), len(times), len(lons)), dtype=np.float32)
    for t_idx, val in enumerate((1.0, 5.0, 9.0)):
        vals[:, t_idx, :] = val

    store_path = tmp_path / 'cpc_transposed.zarr'
    xr.Dataset(
        data_vars={
            'cpc_precipitation': (['latitude', 'time', 'longitude'], vals),
        },
        coords={'time': times.to_numpy(), 'latitude': lats, 'longitude': lons},
    ).to_zarr(store_path)

    basin_gdf = gpd.GeoDataFrame(
        {'geometry': [shapely.geometry.box(-89.0, 39.0, -87.0, 41.0)]},
        index=pd.Index(['b_trans'], name='basin'),
        crs='EPSG:4326',
    )

    ds_out = extract_nowcast_from_archive(
        Product.CPC,
        str(store_path),
        basin_gdf,
        start_date='2022-05-01',
        end_date='2022-05-03',
    )
    np.testing.assert_allclose(
        ds_out['cpc_precipitation'].to_numpy()[0], [1.0, 5.0, 9.0], atol=1e-4
    )
    np.testing.assert_allclose(
        ds_out['cpc_missing_fraction'].to_numpy()[0], 0.0
    )


def test_open_gridded_archive_probes_zarr_v3_consolidated_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify open_gridded_archive uses consolidated=True for v3 with meta."""
    store_path = tmp_path / 'v3_consolidated.zarr'
    store_path.mkdir()
    (store_path / 'zarr.json').write_text(
        json.dumps(
            {
                'zarr_format': 3,
                'node_type': 'group',
                'consolidated_metadata': {'kind': 'inline', 'metadata': {}},
            }
        ),
        encoding='utf-8',
    )

    observed: dict[str, object] = {}

    def _fake_open_zarr(
        store: object, *, consolidated: bool, decode_timedelta: bool
    ) -> xr.Dataset:
        observed['store'] = store
        observed['consolidated'] = consolidated
        observed['decode_timedelta'] = decode_timedelta
        return xr.Dataset()

    monkeypatch.setattr(xr, 'open_zarr', _fake_open_zarr)
    with open_gridded_archive(store_path) as ds:
        assert isinstance(ds, xr.Dataset)

    assert observed['consolidated'] is True
    assert observed['decode_timedelta'] is False


def test_archive_grid_with_both_minus180_and_plus180_avoids_duplicate_lon(
    tmp_path: Path,
) -> None:
    """Verify [-180, ..., +180] longitude grids do not duplicate -180.0."""
    lats = np.array([39.5, 40.5], dtype=np.float32)
    lons = np.array([-180.0, -88.5, -87.5, 180.0], dtype=np.float32)
    times = pd.date_range('2022-05-01', '2022-05-02', freq='D')

    store_path = tmp_path / 'cpc_both_180.zarr'
    xr.Dataset(
        data_vars={
            'cpc_precipitation': (
                ['time', 'latitude', 'longitude'],
                np.full(
                    (len(times), len(lats), len(lons)), 7.5, dtype=np.float32
                ),
            ),
        },
        coords={'time': times.to_numpy(), 'latitude': lats, 'longitude': lons},
    ).to_zarr(store_path)

    basin_gdf = gpd.GeoDataFrame(
        {'geometry': [shapely.geometry.box(-89.0, 39.0, -87.0, 41.0)]},
        index=pd.Index(['b_180'], name='basin'),
        crs='EPSG:4326',
    )
    ds_out = extract_nowcast_from_archive(
        Product.CPC,
        str(store_path),
        basin_gdf,
        start_date='2022-05-01',
        end_date='2022-05-02',
        use_bounding_box=False,
    )
    np.testing.assert_allclose(
        ds_out['cpc_precipitation'].to_numpy(), 7.5, atol=1e-4
    )
    np.testing.assert_allclose(ds_out['cpc_missing_fraction'].to_numpy(), 0.0)


def test_archive_mismatched_precomputed_weights_raises_instead_of_rebuilding(
    tmp_path: Path,
) -> None:
    """Verify mismatched precomputed weights fail loudly, never rebuild."""
    lats = np.array([39.5, 40.5], dtype=np.float32)
    lons = np.array([-88.5, -87.5], dtype=np.float32)
    times = pd.date_range('2022-05-01', '2022-05-02', freq='D')
    store_path = tmp_path / 'cpc_mismatch.zarr'
    xr.Dataset(
        data_vars={
            'cpc_precipitation': (
                ['time', 'latitude', 'longitude'],
                np.full(
                    (len(times), len(lats), len(lons)), 3.0, dtype=np.float32
                ),
            ),
        },
        coords={'time': times.to_numpy(), 'latitude': lats, 'longitude': lons},
    ).to_zarr(store_path)

    # Precomputed weights built on a disjoint grid (Europe)
    eu_gdf = gpd.GeoDataFrame(
        {'geometry': [shapely.geometry.box(10.0, 48.0, 12.0, 50.0)]},
        index=pd.Index(['b_eu'], name='basin'),
        crs='EPSG:4326',
    )
    eu_weights = ZonalWeightMatrix.from_geodataframe(
        eu_gdf,
        np.array([48.5, 49.5], dtype=np.float64),
        np.array([10.5, 11.5], dtype=np.float64),
        cell_res_lat=1.0,
        cell_res_lon=1.0,
    )
    placeholder_gdf = gpd.GeoDataFrame(
        {'geometry': [None]},
        index=pd.Index(['b_eu'], name='basin'),
        crs='EPSG:4326',
    )

    with pytest.raises(ValueError, match='cannot be aligned'):
        extract_nowcast_from_archive(
            Product.CPC,
            str(store_path),
            placeholder_gdf,
            start_date='2022-05-01',
            end_date='2022-05-02',
            weights_matrix=eu_weights,
            use_bounding_box=False,
        )


def test_archive_aligns_0_360_and_antimeridian_precomputed_weights(
    tmp_path: Path,
) -> None:
    """B7: gridded_archive aligns [0, 360) and antimeridian weights."""
    # 1. [0, 360) precomputed weights for US basin (-88.5, -87.5 -> 271.5+)
    lats = np.array([39.5, 40.5], dtype=np.float32)
    lons = np.array([-89.5, -88.5, -87.5, -86.5], dtype=np.float32)
    times = pd.date_range('2022-05-01', '2022-05-02', freq='D')
    store_us = tmp_path / 'cpc_us.zarr'
    xr.Dataset(
        data_vars={
            'cpc_precipitation': (
                ['time', 'latitude', 'longitude'],
                np.full(
                    (len(times), len(lats), len(lons)), 8.0, dtype=np.float32
                ),
            ),
        },
        coords={'time': times.to_numpy(), 'latitude': lats, 'longitude': lons},
    ).to_zarr(store_us)

    us_gdf = gpd.GeoDataFrame(
        {'geometry': [shapely.geometry.box(-89.0, 39.0, -87.0, 41.0)]},
        index=pd.Index(['b_us'], name='basin'),
        crs='EPSG:4326',
    )
    wm_360 = ZonalWeightMatrix.from_geodataframe(
        us_gdf,
        np.array([39.5, 40.5], dtype=np.float64),
        np.array([271.5, 272.5], dtype=np.float64),
        cell_res_lat=1.0,
        cell_res_lon=1.0,
    )
    ds_us = extract_nowcast_from_archive(
        Product.CPC,
        str(store_us),
        us_gdf,
        start_date='2022-05-01',
        end_date='2022-05-02',
        weights_matrix=wm_360,
        use_bounding_box=False,
    )
    np.testing.assert_allclose(
        ds_us['cpc_precipitation'].to_numpy(), 8.0, atol=1e-4
    )

    # 2. Antimeridian-crossing precomputed weights (-179.5 and +179.5)
    anti_lons = np.array([-179.5, -178.5, 178.5, 179.5], dtype=np.float32)
    store_anti = tmp_path / 'cpc_antimeridian.zarr'
    xr.Dataset(
        data_vars={
            'cpc_precipitation': (
                ['time', 'latitude', 'longitude'],
                np.full(
                    (len(times), len(lats), len(anti_lons)),
                    6.5,
                    dtype=np.float32,
                ),
            ),
        },
        coords={
            'time': times.to_numpy(),
            'latitude': lats,
            'longitude': anti_lons,
        },
    ).to_zarr(store_anti)

    anti_gdf = gpd.GeoDataFrame(
        {
            'geometry': [
                shapely.geometry.MultiPolygon(
                    [
                        shapely.geometry.box(179.0, 39.0, 180.0, 41.0),
                        shapely.geometry.box(-180.0, 39.0, -179.0, 41.0),
                    ]
                )
            ]
        },
        index=pd.Index(['b_anti'], name='basin'),
        crs='EPSG:4326',
    )
    wm_anti = ZonalWeightMatrix.from_geodataframe(
        anti_gdf,
        np.array([39.5, 40.5], dtype=np.float64),
        np.array([179.5, -179.5], dtype=np.float64),
        cell_res_lat=1.0,
        cell_res_lon=1.0,
    )
    ds_anti = extract_nowcast_from_archive(
        Product.CPC,
        str(store_anti),
        anti_gdf,
        start_date='2022-05-01',
        end_date='2022-05-02',
        weights_matrix=wm_anti,
        use_bounding_box=False,
    )
    np.testing.assert_allclose(
        ds_anti['cpc_precipitation'].to_numpy(), 6.5, atol=1e-4
    )


def test_nowcast_all_nan_secondary_band_and_non_integer_leads(
    tmp_path: Path, us_basins_gdf: gpd.GeoDataFrame
) -> None:
    """Verify all-NaN secondary band stays ignored and 30h leads raise."""
    from openhydronet.multimet.timeseries_extractors import (  # noqa: PLC0415
        gridded_archive,
    )

    lats = np.linspace(-89.75, 89.75, 360, dtype=np.float32)
    lons = np.linspace(-179.75, 179.75, 720, dtype=np.float32)
    times = pd.date_range('2022-05-01', '2022-05-02', freq='D')
    precip = np.full((len(times), len(lats), len(lons)), 4.0, dtype=np.float32)
    stations = np.full(precip.shape, np.nan, dtype=np.float32)
    store_path = tmp_path / 'cpc_nan_stations.zarr'
    xr.Dataset(
        data_vars={
            'cpc_precipitation': (['time', 'latitude', 'longitude'], precip),
            'cpc_num_stations': (['time', 'latitude', 'longitude'], stations),
        },
        coords={'time': times.to_numpy(), 'latitude': lats, 'longitude': lons},
    ).to_zarr(store_path)

    ds_out = extract_nowcast_from_archive(
        Product.CPC,
        str(store_path),
        us_basins_gdf,
        start_date='2022-05-01',
        end_date='2022-05-02',
    )
    assert np.allclose(ds_out['cpc_missing_fraction'].to_numpy(), 0.0)

    bad_sub = xr.Dataset(
        coords={'lead_time': np.array([np.timedelta64(30, 'h')])}
    )
    with pytest.raises(ValueError, match='whole-day'):
        gridded_archive._align_forecast_leads(bad_sub, lead_days=10)  # noqa: SLF001


def test_nowcast_missing_fraction_is_batch_size_invariant(
    tmp_path: Path, us_basins_gdf: gpd.GeoDataFrame
) -> None:
    """Verify per-day active-band masking does not depend on batch length."""
    lats = np.linspace(37.25, 41.75, 10, dtype=np.float32)
    lons = np.linspace(-88.75, -84.25, 10, dtype=np.float32)
    times = pd.date_range('2022-05-01', '2022-05-03', freq='D')
    precip = np.full((3, len(lats), len(lons)), 4.0, dtype=np.float32)
    precip[2] = np.nan
    stations = np.full(precip.shape, np.nan, dtype=np.float32)
    stations[0] = 2.0
    store_path = tmp_path / 'cpc_batch_inv.zarr'
    xr.Dataset(
        data_vars={
            'cpc_precipitation': (['time', 'latitude', 'longitude'], precip),
            'cpc_num_stations': (['time', 'latitude', 'longitude'], stations),
        },
        coords={'time': times.to_numpy(), 'latitude': lats, 'longitude': lons},
    ).to_zarr(store_path)

    ds_single = extract_nowcast_from_archive(
        Product.CPC,
        str(store_path),
        us_basins_gdf,
        start_date='2022-05-02',
        end_date='2022-05-02',
    )
    ds_multi = extract_nowcast_from_archive(
        Product.CPC,
        str(store_path),
        us_basins_gdf,
        start_date='2022-05-01',
        end_date='2022-05-03',
    )
    np.testing.assert_allclose(
        ds_multi['cpc_missing_fraction'].to_numpy()[:, 1],
        ds_single['cpc_missing_fraction'].to_numpy()[:, 0],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        ds_multi['cpc_missing_fraction'].to_numpy()[:, :2], 0.0, atol=1e-6
    )
    np.testing.assert_allclose(
        ds_multi['cpc_missing_fraction'].to_numpy()[:, 2], 1.0, atol=1e-6
    )


def test_align_forecast_leads_rejects_non_integral_bool_and_non_finite() -> (
    None
):
    """Verify _align_forecast_leads accepts exact ints and rejects bad types."""
    from openhydronet.multimet.timeseries_extractors import (  # noqa: PLC0415
        gridded_archive,
    )

    for valid in (
        np.array([1, 2], dtype=int),
        np.array([1.0, 2.0], dtype=float),
        np.array([1, 2.0], dtype=object),
    ):
        ds_ok = xr.Dataset(coords={'lead_time': valid})
        assert gridded_archive._align_forecast_leads(ds_ok, 10) == (  # noqa: SLF001
            [0, 1],
            [0, 1],
        )

    for bad in (
        np.array([0.5, 1.5], dtype=float),
        np.array([1.0, np.nan], dtype=float),
        np.array([1.0, np.inf], dtype=float),
        np.array([1e300], dtype=float),
        np.array([True, False], dtype=bool),
        np.array([True, 1], dtype=object),
        np.array([None, 1], dtype=object),
        np.array(['1'], dtype=object),
        np.array(['1', '2']),
    ):
        ds_bad = xr.Dataset(coords={'lead_time': bad})
        with pytest.raises(ValueError, match='lead_time'):
            gridded_archive._align_forecast_leads(ds_bad, 10)  # noqa: SLF001


def _write_hres_0p1_archive(store_path: Path) -> None:
    """Write a small 0.1-deg HRES archive with 100.0 at (50.0, 5.0)."""
    lats = np.round(np.arange(49.0, 51.01, 0.1, dtype=np.float64), 4)
    lons = np.round(np.arange(4.0, 6.01, 0.1, dtype=np.float64), 4)
    times = pd.date_range('2024-06-01', periods=2, freq='D')
    leads = np.array([np.timedelta64(1, 'D')])
    vals = np.zeros((2, 1, len(lats), len(lons)), dtype=np.float32)
    lat_i = int(np.argmin(np.abs(lats - 50.0)))
    lon_i = int(np.argmin(np.abs(lons - 5.0)))
    vals[:, :, lat_i, lon_i] = 100.0
    xr.Dataset(
        data_vars={
            band: (['time', 'lead_time', 'latitude', 'longitude'], vals.copy())
            for band in PRODUCT_BANDS[Product.HRES]
        },
        coords={
            'time': times.to_numpy(),
            'lead_time': leads,
            'latitude': lats,
            'longitude': lons,
        },
    ).to_zarr(store_path)


def test_hres_archive_rejects_mismatched_025_weights_and_single_cell(
    tmp_path: Path,
) -> None:
    """Verify 0.25-deg weights fail on 0.1-deg archive and 1-cell works."""
    from openhydronet.multimet.timeseries_extractors import (  # noqa: PLC0415
        _common,
    )

    store_path = tmp_path / 'hres_0p1.zarr'
    _write_hres_0p1_archive(store_path)
    lats_025 = np.arange(49.0, 51.01, 0.25, dtype=np.float64)
    lons_025 = np.arange(4.0, 6.01, 0.25, dtype=np.float64)

    for poly in (
        shapely.geometry.box(4.9, 49.9, 5.1, 50.1),
        shapely.geometry.box(5.0, 50.0, 5.5, 50.5),
    ):
        gdf = gpd.GeoDataFrame({'geometry': [poly]}, index=['b1'])
        wm_025 = ZonalWeightMatrix.from_geodataframe(
            gdf, lats_025, lons_025, cell_res_lat=0.25, cell_res_lon=0.25
        )
        with pytest.raises(ValueError, match='spacing mismatch'):
            extract_forecast_from_archive(
                Product.HRES,
                str(store_path),
                gdf,
                start_date='2024-06-01',
                end_date='2024-06-01',
                weights_matrix=wm_025,
            )

    # strict_weights=False warns and rebuilds on spacing mismatch.
    gdf_small = gpd.GeoDataFrame(
        {'geometry': [shapely.geometry.box(4.9, 49.9, 5.1, 50.1)]},
        index=['b1'],
    )
    wm_025 = ZonalWeightMatrix.from_geodataframe(
        gdf_small, lats_025, lons_025, cell_res_lat=0.25, cell_res_lon=0.25
    )
    lats_01 = np.round(np.arange(49.5, 50.51, 0.1, dtype=np.float64), 4)
    lons_01 = np.round(np.arange(4.5, 5.51, 0.1, dtype=np.float64), 4)
    rebuilt = _common.align_or_build_weights(
        gdf_small,
        lats_01,
        lons_01,
        weights_matrix=wm_025,
        strict_weights=False,
        default_res=0.1,
    )
    assert rebuilt.grid_shape == (len(lats_01), len(lons_01))

    # Single-cell archive and weight matrix do not crash spacing inference.
    one_store = tmp_path / 'hres_1cell.zarr'
    xr.Dataset(
        data_vars={
            band: (
                ['time', 'lead_time', 'latitude', 'longitude'],
                np.full((1, 1, 1, 1), 7.0, dtype=np.float32),
            )
            for band in PRODUCT_BANDS[Product.HRES]
        },
        coords={
            'time': pd.date_range('2024-06-01', periods=1).to_numpy(),
            'lead_time': np.array([np.timedelta64(1, 'D')]),
            'latitude': np.array([50.0]),
            'longitude': np.array([5.0]),
        },
    ).to_zarr(one_store)
    wm_one = ZonalWeightMatrix.from_geodataframe(
        gdf_small,
        np.array([50.0]),
        np.array([5.0]),
        cell_res_lat=0.5,
        cell_res_lon=0.5,
    )
    ds_one = extract_forecast_from_archive(
        Product.HRES,
        str(one_store),
        gdf_small,
        start_date='2024-06-01',
        end_date='2024-06-01',
        weights_matrix=wm_one,
        use_bounding_box=False,
    )
    hres_one = ds_one['hres_total_precipitation'].to_numpy()
    np.testing.assert_allclose(hres_one[0, 0, 0], 7.0)
    assert np.isnan(hres_one[0, 0, 1:]).all()


def test_remote_hres_archive_invalidates_stale_weights_and_caches_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify remote HRES resolves coords on driver before weight lookup."""
    from openhydronet.multimet.timeseries_extractors import (  # noqa: PLC0415
        dask_runner,
        gridded_archive,
    )

    local_store = tmp_path / 'hres_0p1.zarr'
    _write_hres_0p1_archive(local_store)
    remote_uri = 'gs://fake-bucket/hres_0p1.zarr'

    ext = HRESExtractor(remote_uri, source='archive')
    assert ext.lats is None
    assert ext.lons is None

    def _fake_open(uri: str, **_kwargs: object) -> xr.Dataset:
        assert uri == remote_uri
        return xr.open_zarr(local_store, consolidated=False)

    monkeypatch.setattr(gridded_archive, 'open_gridded_archive', _fake_open)
    monkeypatch.setattr(dask_runner, 'open_gridded_archive', _fake_open)

    gdf = gpd.GeoDataFrame(
        {'geometry': [shapely.geometry.box(4.9, 49.9, 5.1, 50.1)]},
        index=pd.Index(['b1'], name='basin'),
        crs='EPSG:4326',
    )
    stale_cache = tmp_path / 'stale_cache'
    wm_025 = ZonalWeightMatrix.from_geodataframe(
        gdf,
        np.arange(49.0, 51.01, 0.25, dtype=np.float64),
        np.arange(4.0, 6.01, 0.25, dtype=np.float64),
        cell_res_lat=0.25,
        cell_res_lon=0.25,
    )
    wm_025.save(stale_cache / 'weights_hres.npz')

    # Serial runner invalidates stale 0.25-deg cache and yields ~25.0 (not 100).
    serial_out = extract_multimet_serial(
        gdf,
        tmp_path / 'serial_out',
        products=['HRES'],
        start_date='2024-06-01',
        end_date='2024-06-01',
        source='archive',
        archive_stores={'HRES': remote_uri},
        weights_cache=str(stale_cache),
    )
    with xr.open_zarr(serial_out['HRES'], consolidated=True) as ds_serial:
        val = float(ds_serial['hres_total_precipitation'].to_numpy()[0, 0, 0])
        assert val == pytest.approx(25.0, abs=0.5)

    # Dask runner invalidates stale 0.25-deg cache and scatters 0.1-deg weights.
    captured_weights: list[ZonalWeightMatrix | None] = []
    cached_before_dispatch: list[bool] = []
    fresh_cache = tmp_path / 'fresh_cache'

    def _fake_run_batches(_client: object, **kwargs: object) -> None:
        wm = kwargs['weights_matrix']
        assert wm is None or isinstance(wm, ZonalWeightMatrix)
        captured_weights.append(wm)
        cached_before_dispatch.append(
            (fresh_cache / 'weights_hres.npz').exists()
        )

    monkeypatch.setattr(dask_runner, '_run_dask_batches', _fake_run_batches)
    monkeypatch.setattr(dask_runner, 'init_dask_client', lambda **_kw: object())

    dask_runner.extract_product_dask(
        'HRES',
        gdf,
        tmp_path / 'dask_stale_out',
        start_date='2024-06-01',
        end_date='2024-06-02',
        source='archive',
        data_dir=remote_uri,
        weights_cache=str(stale_cache),
    )
    assert captured_weights[-1] is not None
    assert abs(
        float(captured_weights[-1].lats[1] - captured_weights[-1].lats[0])
    ) == pytest.approx(0.1)

    # Uncached remote archive builds & writes weights_hres.npz once on driver.
    dask_runner.extract_product_dask(
        'HRES',
        gdf,
        tmp_path / 'dask_fresh_out',
        start_date='2024-06-01',
        end_date='2024-06-02',
        source='archive',
        data_dir=remote_uri,
        weights_cache=str(fresh_cache),
    )
    assert captured_weights[-1] is not None
    assert cached_before_dispatch[-1] is True
    saved = ZonalWeightMatrix.load(fresh_cache / 'weights_hres.npz')
    assert abs(float(saved.lats[1] - saved.lats[0])) == pytest.approx(0.1)


def test_regional_archive_global_weights_and_readonly_era5_land(
    tmp_path: Path,
) -> None:
    """Regional archives accept boundary drops, reject interior holes."""
    from dask.distributed import Client  # noqa: PLC0415

    from openhydronet.multimet.timeseries_extractors import (  # noqa: PLC0415
        _common,
        dask_runner,
    )

    # 1. Regional 0.5-deg CPC archive with basin 90% inside / 10% outside.
    cpc_lats = np.arange(38.25, 42.0, 0.5, dtype=np.float64)
    cpc_lons = np.arange(-92.75, -89.5, 0.5, dtype=np.float64)
    times = pd.date_range('2022-05-01', periods=2, freq='D')
    cpc_store = tmp_path / 'cpc_regional.zarr'
    xr.Dataset(
        data_vars={
            'cpc_precipitation': (
                ['time', 'latitude', 'longitude'],
                np.full(
                    (len(times), len(cpc_lats), len(cpc_lons)),
                    12.0,
                    dtype=np.float32,
                ),
            ),
            'cpc_num_stations': (
                ['time', 'latitude', 'longitude'],
                np.full(
                    (len(times), len(cpc_lats), len(cpc_lons)),
                    3.0,
                    dtype=np.float32,
                ),
            ),
        },
        coords={
            'time': times.to_numpy(),
            'latitude': cpc_lats,
            'longitude': cpc_lons,
        },
    ).to_zarr(cpc_store)

    gdf = gpd.GeoDataFrame(
        {'geometry': [shapely.geometry.box(-90.4, 39.8, -89.4, 40.2)]},
        index=pd.Index(['b_edge'], name='basin'),
        crs='EPSG:4326',
    )
    cpc_ext = CPCExtractor(source='archive', data_dir=str(cpc_store))
    global_wm = _common.load_or_build_cached_weights(
        None,
        'CPC',
        gdf,
        cpc_ext,
        use_bounding_box=True,
        build_if_missing=True,
    )
    assert global_wm is not None
    ds_direct = extract_nowcast_from_archive(
        Product.CPC,
        str(cpc_store),
        gdf,
        start_date='2022-05-01',
        end_date='2022-05-02',
        weights_matrix=global_wm,
    )
    np.testing.assert_allclose(
        ds_direct['cpc_missing_fraction'].to_numpy(), 0.10, atol=1e-2
    )
    np.testing.assert_allclose(
        ds_direct['cpc_precipitation'].to_numpy(), 12.0, atol=1e-3
    )

    serial_stores = extract_multimet_serial(
        gdf,
        tmp_path / 'cpc_serial_out',
        products=['CPC'],
        start_date='2022-05-01',
        end_date='2022-05-02',
        source='archive',
        archive_stores={'CPC': str(cpc_store)},
        weights_cache=str(tmp_path / 'cpc_serial_cache'),
    )
    with xr.open_zarr(serial_stores['CPC'], consolidated=True) as ds_ser:
        np.testing.assert_allclose(
            ds_ser['cpc_missing_fraction'].to_numpy(), 0.10, atol=1e-2
        )

    # 2. Regional 0.1-deg ERA5_LAND archive with read-only lats/lons property.
    e5_lats = np.round(np.arange(39.5, 40.51, 0.1, dtype=np.float64), 4)
    e5_lons = np.round(np.arange(-90.5, -89.79, 0.1, dtype=np.float64), 4)
    e5_store = tmp_path / 'era5_regional.zarr'
    xr.Dataset(
        data_vars={
            band: (
                ['time', 'latitude', 'longitude'],
                np.full(
                    (len(times), len(e5_lats), len(e5_lons)),
                    5.0,
                    dtype=np.float32,
                ),
            )
            for band in PRODUCT_BANDS[Product.ERA5_LAND]
        },
        coords={
            'time': times.to_numpy(),
            'latitude': e5_lats,
            'longitude': e5_lons,
        },
    ).to_zarr(e5_store)
    e5_gdf = gpd.GeoDataFrame(
        {'geometry': [shapely.geometry.box(-90.3, 39.8, -89.9, 40.2)]},
        index=pd.Index(['b_e5'], name='basin'),
        crs='EPSG:4326',
    )
    e5_serial = extract_multimet_serial(
        e5_gdf,
        tmp_path / 'e5_serial_out',
        products=['ERA5_LAND'],
        start_date='2022-05-01',
        end_date='2022-05-02',
        source='archive',
        archive_stores={'ERA5_LAND': str(e5_store)},
        weights_cache=str(tmp_path / 'e5_cache'),
    )
    with xr.open_zarr(e5_serial['ERA5_LAND'], consolidated=True) as ds_e5:
        np.testing.assert_allclose(
            ds_e5['era5land_missing_fraction'].to_numpy(), 0.0, atol=1e-4
        )

    with Client(
        processes=False,
        n_workers=1,
        threads_per_worker=1,
        dashboard_address=None,
    ) as client:
        dask_cpc_store = dask_runner.extract_product_dask(
            'CPC',
            gdf,
            tmp_path / 'cpc_dask_out',
            start_date='2022-05-01',
            end_date='2022-05-02',
            source='archive',
            data_dir=str(cpc_store),
            weights_cache=str(tmp_path / 'cpc_dask_cache'),
            client=client,
        )
        dask_e5_store = dask_runner.extract_product_dask(
            'ERA5_LAND',
            e5_gdf,
            tmp_path / 'e5_dask_out',
            start_date='2022-05-01',
            end_date='2022-05-02',
            source='archive',
            data_dir=str(e5_store),
            weights_cache=str(tmp_path / 'e5_dask_cache'),
            client=client,
        )
    with xr.open_zarr(dask_cpc_store, consolidated=True) as ds_dask:
        np.testing.assert_allclose(
            ds_dask['cpc_missing_fraction'].to_numpy(), 0.10, atol=1e-2
        )
    with xr.open_zarr(dask_e5_store, consolidated=True) as ds_e5_dask:
        np.testing.assert_allclose(
            ds_e5_dask['era5land_missing_fraction'].to_numpy(), 0.0, atol=1e-4
        )

    # 3. Missing interior longitude still raises ValueError when strict.
    full_lats = np.array([39.75, 40.0, 40.25], dtype=np.float64)
    full_lons = np.array(
        [-90.0, -89.75, -89.5, -89.25, -89.0], dtype=np.float64
    )
    hole_lons = np.array([-90.0, -89.75, -89.25, -89.0], dtype=np.float64)
    hole_gdf = gpd.GeoDataFrame(
        {'geometry': [shapely.geometry.box(-89.9, 39.8, -89.1, 40.2)]},
        index=['b_hole'],
        crs='EPSG:4326',
    )
    hole_wm = ZonalWeightMatrix.from_geodataframe(
        hole_gdf, full_lats, full_lons, cell_res_lat=0.25, cell_res_lon=0.25
    )
    with pytest.raises(ValueError, match='interior nonzero weights'):
        _common.align_or_build_weights(
            hole_gdf,
            full_lats,
            hole_lons,
            weights_matrix=hole_wm,
            strict_weights=True,
        )

    # 4. Antimeridian regional cutout allows basin straddling -178.75.
    anti_full_lons = np.concatenate(
        [
            np.arange(179.0, 180.0, 0.25, dtype=np.float64),
            np.arange(-180.0, -178.25, 0.25, dtype=np.float64),
        ]
    )
    anti_sub_lons = np.concatenate(
        [
            np.arange(179.0, 180.0, 0.25, dtype=np.float64),
            np.arange(-180.0, -178.75, 0.25, dtype=np.float64),
        ]
    )
    anti_lats = np.array([19.75, 20.0, 20.25], dtype=np.float64)
    anti_gdf = gpd.GeoDataFrame(
        {'geometry': [shapely.geometry.box(-179.5, 19.8, -178.5, 20.2)]},
        index=['b_anti'],
        crs='EPSG:4326',
    )
    anti_wm = ZonalWeightMatrix.from_geodataframe(
        anti_gdf,
        anti_lats,
        anti_full_lons,
        cell_res_lat=0.25,
        cell_res_lon=0.25,
    )
    anti_cropped = _common.align_or_build_weights(
        anti_gdf,
        anti_lats,
        anti_sub_lons,
        weights_matrix=anti_wm,
        strict_weights=True,
    )
    assert anti_cropped.grid_shape == (len(anti_lats), len(anti_sub_lons))
    assert anti_cropped.row_weight_sums[0] < anti_wm.row_weight_sums[0]


@pytest.mark.unit
def test_singleton_archive_coords_and_full_globe_lon_holes(
    tmp_path: Path,
) -> None:
    """1x1 archive keeps extractor step; full-globe/tied lon holes fail."""
    from openhydronet.multimet.timeseries_extractors import (  # noqa: PLC0415
        _common,
    )

    # 1x1 CPC cutout inherits 0.5-deg cell resolution from extractor.
    cpc_ext = CPCExtractor(source='archive', data_dir=str(tmp_path))
    one_gdf = gpd.GeoDataFrame(
        {'geometry': [shapely.geometry.box(-90.45, 40.05, -90.05, 40.45)]},
        index=['b_one'],
        crs='EPSG:4326',
    )
    wm_one = _common.load_or_build_cached_weights(
        None,
        'CPC',
        one_gdf,
        cpc_ext,
        archive_coords=(np.array([40.25]), np.array([-90.25])),
    )
    assert wm_one is not None
    assert wm_one.grid_shape == (1, 1)
    np.testing.assert_allclose(wm_one.row_weight_sums, [1.0])

    # Full-globe single missing column (10.0) and tied gaps raise ValueError.
    globe_lats = np.array([0.0, 1.0], dtype=np.float64)
    globe_lons = np.arange(-180.0, 180.0, 1.0, dtype=np.float64)
    globe_gdf = gpd.GeoDataFrame(
        {'geometry': [shapely.geometry.box(9.6, 0.1, 10.4, 0.9)]},
        index=['b_globe'],
        crs='EPSG:4326',
    )
    globe_wm = ZonalWeightMatrix.from_geodataframe(
        globe_gdf, globe_lats, globe_lons, cell_res_lat=1.0, cell_res_lon=1.0
    )
    for dropped in ([10.0], [10.0, 20.0], [10.0, 11.0, 20.0, 21.0]):
        sub_lons = globe_lons[~np.isin(globe_lons, dropped)]
        with pytest.raises(ValueError, match='interior nonzero weights'):
            _common.align_or_build_weights(
                globe_gdf,
                globe_lats,
                sub_lons,
                weights_matrix=globe_wm,
                strict_weights=True,
            )
