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

"""Unit tests for dynamical.org Icechunk loaders and catchment extractors."""

from __future__ import annotations

import dataclasses
import datetime
import warnings
from typing import TYPE_CHECKING

import dask.array as da
import distributed
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from shapely.geometry import box

from openhydronet.multimet.timeseries_extractors import dynamical as dyn_mod
from openhydronet.multimet.timeseries_extractors import (
    realtime as realtime_mod,
)
from openhydronet.multimet.timeseries_extractors.config import (
    ENSEMBLE_MEMBER_BANDS,
    ENSEMBLE_MISSING_FRACTION_VAR,
    ENSEMBLE_STAT_SUFFIXES,
    PRODUCT_BANDS,
    Product,
)
from openhydronet.multimet.timeseries_extractors.dask_runner import (
    extract_product_dask,
)
from openhydronet.multimet.timeseries_extractors.dynamical import (
    AIFSEnsExtractor,
    AIFSExtractor,
    DynamicalDataLoader,
    DynamicalIMERGExtractor,
    GEFSExtractor,
    GFSExtractor,
    IFSEnsExtractor,
    _align_or_build_weights_matrix,
    _build_compressed_weight_matrix,
    _gather_active_cells,
    _infer_lon_step,
    find_latest_dynamical_forecast_date,
    list_catalog_datasets,
)
from openhydronet.multimet.timeseries_extractors.realtime import (
    RealtimeForcingFetcher,
    fetch_realtime_multimet,
)
from openhydronet.multimet.timeseries_extractors.runner import (
    extract_multimet_serial,
)
from openhydronet.multimet.timeseries_extractors.zarr_writer import (
    MultiMetZarrWriter,
)
from openhydronet.multimet.utils.zonal import ZonalWeightMatrix

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

pytestmark = pytest.mark.unit


@dataclasses.dataclass(frozen=True)
class _MockDynamicalCatalog:
    """Typed mock for dynamical_catalog module in unit tests."""

    datasets: tuple[str, ...] = (
        'ecmwf-aifs-single-forecast',
        'ecmwf-aifs-ens-forecast',
        'ecmwf-ifs-ens-forecast-15-day-0-25-degree',
        'noaa-gfs-forecast',
        'noaa-gefs-forecast-35-day',
        'nasa-imerg-analysis-early',
    )
    opener: Callable[[str], xr.Dataset] | None = None

    def list(self) -> list[str]:
        return list(self.datasets)

    def open(self, dataset_id: str) -> xr.Dataset:
        if self.opener is None:
            raise RuntimeError(
                f'No mock dataset opener configured for {dataset_id}'
            )
        return self.opener(dataset_id)


def _make_disjoint_basins_gdf() -> gpd.GeoDataFrame:
    """Create two disjoint basins separated by empty grid chunks."""
    return gpd.GeoDataFrame(
        {
            'basin_id': ['basin_west', 'basin_east'],
            'geometry': [
                box(-120.0, 40.0, -119.5, 40.5),
                box(-75.0, 35.0, -74.5, 35.5),
            ],
        },
        crs='EPSG:4326',
    ).set_index('basin_id')


def _provider_synthetic_config(
    provider: str,
) -> tuple[dict[str, float], set[str], tuple[str, ...]]:
    """Return base values, step-interval vars, and ensemble dims."""
    if provider == 'ecmwf':
        return (
            {
                'dew_point_temperature_2m': 10.0,
                'downward_long_wave_radiation_flux_surface': 320.0,
                'downward_short_wave_radiation_flux_surface': 250.0,
                'pressure_surface': 100000.0,
                'temperature_2m': 20.0,
                'precipitation_surface': 2.0 / 86400.0,
                'wind_u_10m': 3.5,
                'wind_v_10m': -1.5,
            },
            {
                'downward_long_wave_radiation_flux_surface',
                'downward_short_wave_radiation_flux_surface',
                'precipitation_surface',
            },
            (
                'init_time',
                'lead_time',
                'ensemble_member',
                'latitude',
                'longitude',
            ),
        )
    return (
        {
            'downward_long_wave_radiation_flux_surface': 300.0,
            'downward_short_wave_radiation_flux_surface': 200.0,
            'pressure_surface': 98000.0,
            'temperature_2m': 15.0,
            'maximum_temperature_2m': 18.0,
            'minimum_temperature_2m': 12.0,
            'precipitation_surface': 4.0 / 86400.0,
            'wind_u_10m': 2.0,
            'wind_v_10m': 1.0,
        },
        {
            'downward_long_wave_radiation_flux_surface',
            'downward_short_wave_radiation_flux_surface',
            'maximum_temperature_2m',
            'minimum_temperature_2m',
            'precipitation_surface',
        },
        (
            'init_time',
            'ensemble_member',
            'lead_time',
            'latitude',
            'longitude',
        ),
    )


def _make_time_lead_array(  # noqa: PLR0913
    n_t: int,
    lead_hours: Sequence[int],
    var_name: str,
    base_val: float,
    *,
    provider: str,
    step_interval_vars: set[str],
    unpopulated_last_init: bool,
) -> np.ndarray:
    """Construct the (n_t, n_l) base value profile for one synthetic var."""
    tl = np.full((n_t, len(lead_hours)), base_val, dtype=np.float32)
    for l_i, h in enumerate(lead_hours):
        if h == 0 and var_name in step_interval_vars:
            tl[:, l_i] = np.nan
        elif h > 0 and provider == 'noaa':
            hour_of_day = ((h - 1) % 24) + 1
            if var_name == 'maximum_temperature_2m':
                tl[:, l_i] = base_val + (6.0 if hour_of_day == 24 else 1.0)
            elif var_name == 'minimum_temperature_2m':
                tl[:, l_i] = base_val - (5.0 if hour_of_day == 24 else 1.0)
    if unpopulated_last_init:
        tl[-1, -1] = np.nan
    return tl


def _build_synthetic_forecast_dataset(
    init_times: Sequence[str],
    lead_hours: Sequence[int],
    *,
    provider: str = 'ecmwf',
    ensemble_members: int | None = None,
    unpopulated_last_init: bool = False,
) -> xr.Dataset:
    """Build a lazy Dask-backed synthetic ECMWF or NOAA 0.25-deg dataset."""
    lats = np.linspace(90.0, -90.0, 721, dtype=np.float64)
    lons = np.linspace(-180.0, 179.75, 1440, dtype=np.float64)
    init_idx = pd.to_datetime(init_times)
    leads = np.array(
        [np.timedelta64(h, 'h') for h in lead_hours], dtype='timedelta64[ns]'
    )
    n_t, n_l, n_y, n_x = len(init_idx), len(leads), len(lats), len(lons)
    raw_base, step_interval_vars, ens_dim_order = _provider_synthetic_config(
        provider
    )

    coords: dict[str, object] = {
        'init_time': init_idx,
        'lead_time': leads,
        'latitude': lats,
        'longitude': lons,
    }
    if ensemble_members is not None:
        coords['ensemble_member'] = np.arange(ensemble_members, dtype=np.int64)

    east_mask = da.from_array((lons >= -97.0).astype(np.float32), chunks=16)
    data_vars: dict[str, tuple[tuple[str, ...], da.Array]] = {}

    for var_name, base_val in raw_base.items():
        scale = (
            (1.0 / 86400.0)
            if var_name == 'precipitation_surface'
            else (1000.0 if var_name == 'pressure_surface' else 1.0)
        )
        tl = _make_time_lead_array(
            n_t,
            lead_hours,
            var_name,
            base_val,
            provider=provider,
            step_interval_vars=step_interval_vars,
            unpopulated_last_init=unpopulated_last_init,
        )
        if ensemble_members is None:
            tl_da = da.from_array(tl[:, :, None, None], chunks=(1, n_l, 1, 1))
            spatial_da = da.zeros(
                (1, 1, n_y, n_x), dtype=np.float32, chunks=(1, 1, 8, 16)
            )
            arr_da = tl_da + spatial_da
            if provider == 'ecmwf':
                arr_da = arr_da + east_mask[None, None, None, :] * np.float32(
                    scale
                )
            data_vars[var_name] = (
                ('init_time', 'lead_time', 'latitude', 'longitude'),
                arr_da.rechunk((1, n_l, 8, 16)),
            )
        else:
            m_offsets = np.arange(ensemble_members, dtype=np.float32) * (
                np.float32(scale)
            )
            tlm = tl[:, :, None] + m_offsets[None, None, :]
            if provider == 'noaa':
                tlm = np.transpose(tlm, (0, 2, 1))
                chunks = (1, ensemble_members, n_l, 8, 16)
                tlm_chunks = (1, ensemble_members, n_l, 1, 1)
            else:
                chunks = (1, n_l, ensemble_members, 8, 16)
                tlm_chunks = (1, n_l, ensemble_members, 1, 1)
            tlm_da = da.from_array(tlm[:, :, :, None, None], chunks=tlm_chunks)
            spatial_da = da.zeros(
                (1, 1, 1, n_y, n_x), dtype=np.float32, chunks=(1, 1, 1, 8, 16)
            )
            data_vars[var_name] = (
                ens_dim_order,
                (tlm_da + spatial_da).rechunk(chunks),
            )

    return xr.Dataset(data_vars, coords=coords)


def test_active_chunk_compressed_csr_exact_and_skips_inactive_chunks() -> None:
    """Compressed CSR + active-chunk gather matches full-grid reduction."""
    gdf = _make_disjoint_basins_gdf()
    lats = np.linspace(42.0, 34.0, 33, dtype=np.float64)
    lons = np.linspace(-121.0, -73.0, 193, dtype=np.float64)

    full_weights = ZonalWeightMatrix.from_geodataframe(gdf, lats, lons)
    active_cols, compressed_weights = _build_compressed_weight_matrix(
        full_weights
    )
    assert len(active_cols) < len(lats) * len(lons)

    rng = np.random.default_rng(42)
    raw_grid = rng.uniform(0.0, 50.0, size=(4, len(lats), len(lons))).astype(
        np.float32
    )
    raw_grid[1, 6, 4] = np.nan
    raw_grid[2, 15, 90] = np.nan

    accessed_chunks: set[tuple[int, int]] = set()

    def _track_block(
        block: np.ndarray, block_info: dict | None = None
    ) -> np.ndarray:
        if block_info is not None and 0 in block_info:
            loc = block_info[0]['chunk-location']
            accessed_chunks.add((int(loc[1]), int(loc[2])))
        return block

    dask_raw = da.from_array(raw_grid, chunks=(4, 8, 16))
    tracked_dask = da.map_blocks(_track_block, dask_raw, dtype=np.float32)
    ds_xr = xr.Dataset(
        {'temperature_2m': (('time', 'latitude', 'longitude'), tracked_dask)},
        coords={'time': np.arange(4), 'latitude': lats, 'longitude': lons},
    )

    gathered = _gather_active_cells(
        ds_xr, ['temperature_2m'], active_cols, len(lons)
    )
    active_cells = gathered['temperature_2m']
    assert active_cells.shape == (4, len(active_cols))

    assert len(accessed_chunks) <= 6
    middle_lon_chunks = {
        c_lon for _, c_lon in accessed_chunks if 2 <= c_lon <= 10
    }
    assert not middle_lon_chunks

    mean_comp, miss_comp = compressed_weights.reduce_3d_with_coverage(
        active_cells[:, :, np.newaxis]
    )
    mean_full, miss_full = full_weights.reduce_3d_with_coverage(raw_grid)

    np.testing.assert_array_equal(mean_comp, mean_full)
    np.testing.assert_array_equal(miss_comp, miss_full)


def test_dynamical_data_loader_spatial_subset_and_timeseries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify DynamicalDataLoader slicing, subsetting, and timeseries."""
    gdf = _make_disjoint_basins_gdf()
    lead_hours = list(range(0, 49, 6))
    ds = _build_synthetic_forecast_dataset(
        ['2026-03-01T00:00:00'], lead_hours, provider='ecmwf'
    )
    loader = DynamicalDataLoader('ecmwf-aifs-single-forecast', ds=ds)

    monkeypatch.setattr(
        dyn_mod,
        'dynamical_catalog',
        _MockDynamicalCatalog(opener=lambda _id: ds),
    )
    assert 'ecmwf-aifs-single-forecast' in list_catalog_datasets()
    slices = loader.compute_spatial_slices(gdf, buffer=0.25)
    assert slices['latitude'].start < slices['latitude'].stop
    assert slices['longitude'].start < slices['longitude'].stop

    sub = loader.load_spatial_subset(
        gdf,
        variables=['temperature_2m'],
        start_date='2026-03-01',
        end_date='2026-03-01',
    )
    assert 'temperature_2m' in sub.data_vars

    ts = loader.extract_basin_timeseries(
        gdf,
        variables=['temperature_2m'],
        start_date='2026-03-01',
        end_date='2026-03-01',
    )
    assert ts['temperature_2m'].dims == ('basin', 'date', 'lead_time')
    assert list(ts['basin'].values) == ['basin_west', 'basin_east']
    np.testing.assert_allclose(
        ts['temperature_2m'].sel(basin='basin_west'), 20.0
    )
    np.testing.assert_allclose(
        ts['temperature_2m'].sel(basin='basin_east'), 21.0
    )


def test_aifs_extractor_variables_units_and_lead0_nan() -> None:
    """AIFSExtractor extracts all 8 ECMWF variables and handles lead=0 NaN."""
    gdf = _make_disjoint_basins_gdf()
    lead_hours = list(range(0, 241, 6))
    ds = _build_synthetic_forecast_dataset(
        ['2026-03-01T00:00:00', '2026-03-02T00:00:00'],
        lead_hours,
        provider='ecmwf',
    )
    loader = DynamicalDataLoader(AIFSExtractor.DEFAULT_DATASET_ID, ds=ds)
    extractor = AIFSExtractor(loader=loader)

    out = extractor.extract_for_basins(
        gdf, start_date='2026-03-01', end_date='2026-03-02'
    )
    assert set(PRODUCT_BANDS[Product.AIFS]).issubset(set(out.data_vars))
    assert 'aifs_missing_fraction' in out.data_vars
    assert out.sizes['basin'] == 2
    assert out.sizes['date'] == 2
    assert out.sizes['lead_time'] == 10

    np.testing.assert_allclose(
        out['aifs_temperature_2m'].sel(basin='basin_west'), 20.0, rtol=1e-5
    )
    np.testing.assert_allclose(
        out['aifs_temperature_2m'].sel(basin='basin_east'), 21.0, rtol=1e-5
    )
    np.testing.assert_allclose(
        out['aifs_dewpoint_temperature_2m'].sel(basin='basin_west'),
        10.0,
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        out['aifs_surface_pressure'].sel(basin='basin_west'), 100.0, rtol=1e-5
    )
    np.testing.assert_allclose(
        out['aifs_total_precipitation'].sel(basin='basin_west'), 2.0, rtol=1e-5
    )
    np.testing.assert_allclose(
        out['aifs_total_precipitation'].sel(basin='basin_east'), 3.0, rtol=1e-5
    )
    np.testing.assert_allclose(
        out['aifs_downward_short_wave_radiation'].sel(basin='basin_west'),
        250.0,
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        out['aifs_downward_long_wave_radiation'].sel(basin='basin_west'),
        320.0,
        rtol=1e-5,
    )
    np.testing.assert_allclose(out['aifs_missing_fraction'], 0.0, atol=1e-6)


def test_trapezoidal_state_integration_and_noaa_6h_reset_rad() -> None:
    """Verify trapezoidal state integration and NOAA 6h reset radiation."""
    gdf = _make_disjoint_basins_gdf()
    lead_hours = list(range(0, 49, 3))
    ds = _build_synthetic_forecast_dataset(
        ['2026-03-01T00:00:00'], lead_hours, provider='noaa'
    )

    temp_profile = np.full((1, len(lead_hours), 1, 1), 20.0, dtype=np.float32)
    temp_profile[:, 0, :, :] = 10.0
    temp_profile[:, 8, :, :] = 30.0
    temp_profile[:, 16, :, :] = 10.0
    spatial_zeros = da.zeros(
        (1, 1, ds.sizes['latitude'], ds.sizes['longitude']),
        dtype=np.float32,
        chunks=(1, 1, 8, 16),
    )
    ds['temperature_2m'] = (
        ('init_time', 'lead_time', 'latitude', 'longitude'),
        (
            da.from_array(temp_profile, chunks=(1, len(lead_hours), 1, 1))
            + spatial_zeros
        ).rechunk((1, len(lead_hours), 8, 16)),
    )

    sw_profile = np.full((1, len(lead_hours), 1, 1), np.nan, dtype=np.float32)
    for l_i, h in enumerate(lead_hours):
        if h > 0:
            sw_profile[:, l_i, :, :] = 240.0 if (h % 6 == 0) else 100.0
    ds['downward_short_wave_radiation_flux_surface'] = (
        ('init_time', 'lead_time', 'latitude', 'longitude'),
        (
            da.from_array(sw_profile, chunks=(1, len(lead_hours), 1, 1))
            + spatial_zeros
        ).rechunk((1, len(lead_hours), 8, 16)),
    )

    loader = DynamicalDataLoader(GFSExtractor.DEFAULT_DATASET_ID, ds=ds)
    extractor = GFSExtractor(loader=loader, lead_days=2)
    out = extractor.extract_for_basins(
        gdf, start_date='2026-03-01', end_date='2026-03-01'
    )

    np.testing.assert_allclose(
        out['gfs_temperature_2m'].isel(date=0, lead_time=0), 20.0, rtol=1e-5
    )
    np.testing.assert_allclose(
        out['gfs_temperature_2m'].isel(date=0, lead_time=1), 20.0, rtol=1e-5
    )
    np.testing.assert_allclose(
        out['gfs_downward_short_wave_radiation'].isel(date=0), 240.0, rtol=1e-5
    )


def test_gfs_extractor_nonuniform_leads_min_max_temp_and_spinup() -> None:
    """Verify GFSExtractor 1h+3h steps, Tmin/Tmax, and spinup_only_before."""
    gdf = _make_disjoint_basins_gdf()
    lead_hours = list(range(25)) + list(range(27, 241, 3))
    ds = _build_synthetic_forecast_dataset(
        ['2026-03-01T00:00:00', '2026-03-02T00:00:00'],
        lead_hours,
        provider='noaa',
    )
    loader = DynamicalDataLoader(GFSExtractor.DEFAULT_DATASET_ID, ds=ds)
    out = GFSExtractor(loader=loader).extract_for_basins(
        gdf,
        start_date='2026-03-01',
        end_date='2026-03-02',
        spinup_only_before='2026-03-02',
    )
    assert set(PRODUCT_BANDS[Product.GFS]).issubset(set(out.data_vars))

    d0 = out.isel(date=0)
    assert np.all(np.isfinite(d0['gfs_total_precipitation'].isel(lead_time=0)))
    assert np.all(
        np.isnan(d0['gfs_total_precipitation'].isel(lead_time=slice(1, None)))
    )
    np.testing.assert_allclose(
        d0['gfs_missing_fraction'].isel(lead_time=0), 0.0, atol=1e-6
    )
    np.testing.assert_allclose(
        d0['gfs_missing_fraction'].isel(lead_time=slice(1, None)), 1.0
    )

    d1 = out.isel(date=1)
    np.testing.assert_allclose(d1['gfs_total_precipitation'], 4.0, rtol=1e-5)
    np.testing.assert_allclose(d1['gfs_surface_pressure'], 98.0, rtol=1e-5)
    np.testing.assert_allclose(d1['gfs_temperature_2m_max'], 24.0, rtol=1e-5)
    np.testing.assert_allclose(d1['gfs_temperature_2m_min'], 7.0, rtol=1e-5)
    np.testing.assert_allclose(d1['gfs_missing_fraction'], 0.0, atol=1e-6)


def test_ensemble_extractors_summary_stats_and_4d_members(
    tmp_path: Path,
) -> None:
    """Verify IFS_ENS, AIFS_ENS, and GEFS 7 ensemble stats & 4D members."""
    gdf = _make_disjoint_basins_gdf()
    lead_hours = list(range(0, 241, 6))
    n_members = 11

    ifs_ds = _build_synthetic_forecast_dataset(
        ['2026-03-01T00:00:00'],
        lead_hours,
        provider='ecmwf',
        ensemble_members=n_members,
    )
    ifs_loader = DynamicalDataLoader(
        IFSEnsExtractor.DEFAULT_DATASET_ID, ds=ifs_ds
    )
    ifs_out = IFSEnsExtractor(
        loader=ifs_loader, include_ensemble_members=True
    ).extract_for_basins(gdf, start_date='2026-03-01', end_date='2026-03-01')

    assert len(PRODUCT_BANDS[Product.IFS_ENS]) == 8 * len(
        ENSEMBLE_STAT_SUFFIXES
    )
    assert set(ENSEMBLE_MEMBER_BANDS[Product.IFS_ENS]).issubset(
        set(ifs_out.data_vars)
    )
    assert ENSEMBLE_MISSING_FRACTION_VAR[Product.IFS_ENS] in ifs_out.data_vars

    expected_members = np.arange(2.0, 2.0 + n_members, dtype=np.float32)
    np.testing.assert_allclose(
        ifs_out['ifs_ens_total_precipitation_mean'].sel(basin='basin_west'),
        float(np.mean(expected_members)),
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        ifs_out['ifs_ens_total_precipitation_std'].sel(basin='basin_west'),
        float(np.std(expected_members, ddof=1)),
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        ifs_out['ifs_ens_total_precipitation_p50'].sel(basin='basin_west'),
        float(np.percentile(expected_members, 50)),
        rtol=1e-5,
    )

    writer = MultiMetZarrWriter(str(tmp_path))
    store_path = writer.write_or_append(ifs_out, Product.IFS_ENS)
    with xr.open_zarr(store_path) as reloaded:
        assert reloaded['ifs_ens_total_precipitation_ensemble'].shape == (
            2,
            1,
            n_members,
            10,
        )

    gefs_ds = _build_synthetic_forecast_dataset(
        ['2026-03-01T00:00:00'],
        lead_hours,
        provider='noaa',
        ensemble_members=n_members,
    )
    gefs_out = GEFSExtractor(
        loader=DynamicalDataLoader(GEFSExtractor.DEFAULT_DATASET_ID, ds=gefs_ds)
    ).extract_for_basins(gdf, start_date='2026-03-01', end_date='2026-03-01')
    np.testing.assert_allclose(
        gefs_out['gefs_temperature_2m_max_mean'], 29.0, rtol=1e-5
    )

    aifs_ens_out = AIFSEnsExtractor(
        loader=DynamicalDataLoader(
            AIFSEnsExtractor.DEFAULT_DATASET_ID, ds=ifs_ds
        )
    ).extract_for_basins(gdf, start_date='2026-03-01', end_date='2026-03-01')
    assert set(PRODUCT_BANDS[Product.AIFS_ENS]).issubset(
        set(aifs_ens_out.data_vars)
    )


def test_ensemble_partial_and_all_nan_member_dropout() -> None:
    """Missing ensemble members drop cleanly without RuntimeWarnings."""
    gdf = _make_disjoint_basins_gdf()
    lead_hours = list(range(0, 73, 6))
    n_members = 3
    ds = _build_synthetic_forecast_dataset(
        ['2026-03-01T00:00:00'],
        lead_hours,
        provider='ecmwf',
        ensemble_members=n_members,
    )

    tlm = np.full((1, len(lead_hours), n_members), np.nan, dtype=np.float32)
    for m in range(n_members):
        tlm[0, 1:, m] = (2.0 + m) / 86400.0
    tlm[0, 1:5, 0] = np.nan
    tlm[0, 5:9, 0] = np.nan
    tlm[0, 5:9, 2] = np.nan
    tlm[0, 9:13, :] = np.nan

    tlm_da = da.from_array(
        tlm[:, :, :, None, None], chunks=(1, len(lead_hours), n_members, 1, 1)
    )
    spatial_da = da.zeros(
        (1, 1, 1, ds.sizes['latitude'], ds.sizes['longitude']),
        dtype=np.float32,
        chunks=(1, 1, 1, 8, 16),
    )
    ds['precipitation_surface'] = (
        ('init_time', 'lead_time', 'ensemble_member', 'latitude', 'longitude'),
        (tlm_da + spatial_da).rechunk((1, len(lead_hours), n_members, 8, 16)),
    )

    extractor = IFSEnsExtractor(
        loader=DynamicalDataLoader(IFSEnsExtractor.DEFAULT_DATASET_ID, ds=ds),
        lead_days=3,
        include_ensemble_members=True,
    )
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        out = extractor.extract_for_basins(
            gdf, start_date='2026-03-01', end_date='2026-03-01'
        )

    np.testing.assert_allclose(
        out['ifs_ens_total_precipitation_mean'].isel(date=0, lead_time=0),
        3.5,
        rtol=1e-5,
    )
    assert np.all(
        np.isnan(
            out['ifs_ens_total_precipitation_std'].isel(date=0, lead_time=1)
        )
    )
    np.testing.assert_allclose(
        out['ifs_ens_missing_fraction'].isel(date=0, lead_time=2),
        1.0,
        atol=1e-6,
    )


def test_dynamical_imerg_half_hourly_to_daily_and_incomplete_day() -> None:
    """DynamicalIMERGExtractor aggregates 48 half-hour steps & aligns chunks."""
    gdf = _make_disjoint_basins_gdf()
    lats = np.linspace(89.95, -89.95, 1800, dtype=np.float64)
    lons = np.linspace(-179.95, 179.95, 3600, dtype=np.float64)

    times = pd.date_range(
        '2026-03-01T00:00:00', '2026-03-02T23:30:00', freq='30min'
    ).append(pd.date_range('2026-03-03T00:00:00', periods=20, freq='30min'))

    east_mask = da.from_array((lons >= -97.0).astype(np.float32), chunks=30)
    time_da = da.full(
        (len(times), 1, 1),
        np.float32(36.0 / 86400.0),
        dtype=np.float32,
        chunks=(48, 1, 1),
    )
    spatial_da = da.zeros(
        (1, len(lats), len(lons)), dtype=np.float32, chunks=(1, 15, 30)
    )
    arr_da = (
        time_da + spatial_da + east_mask[None, None, :] * np.float32(48 / 86400)
    ).rechunk((48, 15, 30))

    imerg_ds = xr.Dataset(
        {'precipitation_surface': (('time', 'latitude', 'longitude'), arr_da)},
        coords={'time': times, 'latitude': lats, 'longitude': lons},
    )
    loader = DynamicalDataLoader(
        DynamicalIMERGExtractor.DEFAULT_DATASET_ID, ds=imerg_ds
    )
    ext_5d = DynamicalIMERGExtractor(loader=loader, batch_days=5)
    assert ext_5d.chunk_anchor() == pd.Timestamp('2026-03-01')
    windows = ext_5d._iter_chunk_aligned_windows(  # noqa: SLF001
        pd.Timestamp('2026-03-28'), pd.Timestamp('2026-04-02')
    )
    assert windows == [
        (pd.Timestamp('2026-03-28'), pd.Timestamp('2026-03-30')),
        (pd.Timestamp('2026-03-31'), pd.Timestamp('2026-04-02')),
    ]

    out = DynamicalIMERGExtractor(
        loader=loader, batch_days=1
    ).extract_for_basins(gdf, start_date='2026-03-01', end_date='2026-03-03')
    np.testing.assert_allclose(
        out['dynamical_imerg_precipitation']
        .sel(basin='basin_west')
        .isel(date=[0, 1]),
        36.0,
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        out['dynamical_imerg_precipitation']
        .sel(basin='basin_east')
        .isel(date=[0, 1]),
        84.0,
        rtol=1e-5,
    )
    assert np.all(np.isnan(out['dynamical_imerg_precipitation'].isel(date=2)))


def test_find_latest_dynamical_forecast_date_and_realtime_fetcher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify latest-date discovery, hotstart 4D updates, and runners."""
    gdf = _make_disjoint_basins_gdf()
    lead_hours = list(range(0, 241, 6))
    today = pd.Timestamp(datetime.datetime.now(datetime.UTC).date())
    d_m3 = (today - pd.Timedelta(days=3)).strftime('%Y-%m-%d')
    d_m2 = (today - pd.Timedelta(days=2)).strftime('%Y-%m-%d')
    d_m1 = (today - pd.Timedelta(days=1)).strftime('%Y-%m-%d')
    d_0 = today.strftime('%Y-%m-%d')

    ds_aifs = _build_synthetic_forecast_dataset(
        [
            f'{d_m2}T00:00:00',
            f'{d_m1}T00:00:00',
            f'{d_m1}T12:00:00',
            f'{d_0}T00:00:00',
        ],
        lead_hours,
        provider='ecmwf',
        unpopulated_last_init=True,
    )
    aifs_loader = DynamicalDataLoader(
        AIFSExtractor.DEFAULT_DATASET_ID, ds=ds_aifs
    )

    latest_dt = find_latest_dynamical_forecast_date(
        AIFSExtractor.DEFAULT_DATASET_ID,
        reference_date=None,
        require_full_10d=True,
        loader=aifs_loader,
    )
    assert latest_dt == pd.Timestamp(d_m1)

    monkeypatch.setattr(
        realtime_mod,
        'find_latest_hres_open_data_date',
        lambda **_kw: pd.Timestamp(d_0),
    )
    mixed_fetcher = RealtimeForcingFetcher(
        output_dir=tmp_path / 'mixed_check',
        dynamical_loaders={'AIFS': aifs_loader},
    )
    assert mixed_fetcher.resolve_reference_date(
        'latest', products=['HRES', 'AIFS']
    ) == pd.Timestamp(d_m1)

    ds_ifs_ens = _build_synthetic_forecast_dataset(
        [f'{d_m3}T00:00:00', f'{d_m2}T00:00:00', f'{d_m1}T00:00:00'],
        lead_hours,
        provider='ecmwf',
        ensemble_members=4,
    )
    ifs_ens_loader = DynamicalDataLoader(
        IFSEnsExtractor.DEFAULT_DATASET_ID, ds=ds_ifs_ens
    )
    rt_ens_dir = tmp_path / 'realtime_ens'
    fetch_realtime_multimet(
        basins=gdf,
        output_dir=rt_ens_dir,
        mode='hotstart',
        reference_date=d_m2,
        lookback_days=1,
        products=['IFS_ENS'],
        full_forecast_days=2,
        include_ensemble_members=True,
        dynamical_loaders={'IFS_ENS': ifs_ens_loader},
    )
    res_day2 = fetch_realtime_multimet(
        basins=gdf,
        output_dir=rt_ens_dir,
        mode='hotstart',
        reference_date=d_m1,
        lookback_days=1,
        products=['IFS_ENS'],
        full_forecast_days=3,
        include_ensemble_members=True,
        dynamical_loaders={'IFS_ENS': ifs_ens_loader},
    )
    with xr.open_zarr(res_day2.stores['IFS_ENS']) as z_ens:
        assert z_ens.sizes['date'] == 3
        assert z_ens.sizes['ensemble_member'] == 4
        assert np.all(
            np.isfinite(z_ens['ifs_ens_total_precipitation_ensemble'].values)
        )

    monkeypatch.setattr(
        dyn_mod,
        'dynamical_catalog',
        _MockDynamicalCatalog(
            opener=lambda ds_id: (
                ds_ifs_ens
                if ds_id == IFSEnsExtractor.DEFAULT_DATASET_ID
                else ds_aifs
            )
        ),
    )
    serial_stores = extract_multimet_serial(
        basins=gdf,
        start_date=d_m2,
        end_date=d_m1,
        output_dir=str(tmp_path / 'serial_out'),
        products=['AIFS', 'IFS_ENS'],
        include_ensemble_members=True,
    )
    with xr.open_zarr(serial_stores['IFS_ENS']) as sds:
        assert np.all(
            np.isfinite(sds['ifs_ens_total_precipitation_ensemble'].values)
        )

    with distributed.Client(
        processes=False,
        n_workers=1,
        threads_per_worker=1,
        dashboard_address=None,
    ) as dask_client:
        dask_store = extract_product_dask(
            product='IFS_ENS',
            basins=gdf,
            output_dir=str(tmp_path / 'dask_out'),
            start_date=d_m2,
            end_date=d_m1,
            client=dask_client,
            include_ensemble_members=True,
            show_progress=False,
            loader=ifs_ens_loader,
        )
    with xr.open_zarr(dask_store) as dds:
        assert dds.sizes['date'] == 2
        assert dds.sizes['ensemble_member'] == 4


def test_precomputed_weights_matrix_cropping_with_stripped_worker_gdf() -> None:
    """Precomputed 0.5-deg weights crop cleanly with stripped worker GDF."""
    gdf = _make_disjoint_basins_gdf()
    lead_hours = list(range(0, 49, 6))
    ds_aifs = _build_synthetic_forecast_dataset(
        ['2026-03-01T00:00:00'], lead_hours, provider='ecmwf'
    )
    loader = DynamicalDataLoader(AIFSExtractor.DEFAULT_DATASET_ID, ds=ds_aifs)
    extractor = AIFSExtractor(loader=loader, lead_days=2)

    wide_slices = loader.compute_spatial_slices(gdf, buffer=0.5)
    wide_lats = ds_aifs.latitude.to_numpy()[wide_slices['latitude']]
    wide_lons = ds_aifs.longitude.to_numpy()[wide_slices['longitude']]
    precomputed_wm = ZonalWeightMatrix.from_geodataframe(
        gdf, wide_lats, wide_lons, cell_res_lat=0.25, cell_res_lon=0.25
    )

    minx, miny, maxx, maxy = gdf.total_bounds
    worker_gdf = gpd.GeoDataFrame(
        {'geometry': [box(minx, miny, maxx, maxy), None]},
        index=gdf.index,
        crs='EPSG:4326',
    )

    out_worker = extractor.extract_for_basins(
        worker_gdf,
        start_date='2026-03-01',
        end_date='2026-03-01',
        weights_matrix=precomputed_wm,
    )
    out_direct = extractor.extract_for_basins(
        gdf, start_date='2026-03-01', end_date='2026-03-01'
    )
    np.testing.assert_allclose(
        out_worker['aifs_total_precipitation'].values,
        out_direct['aifs_total_precipitation'].values,
        rtol=1e-6,
    )


def test_outer_edge_cell_included_with_default_buffer() -> None:
    """B8 regression: 0.25-deg outer-edge cell is included (buffer=None)."""
    # Basin spans [40.0, 40.14] x [-120.0, -119.86]. The cell centered at 40.25
    # covers [40.125, 40.375], overlapping the basin's outer edge! Old
    # buffer=0.1 only reached 40.24 and dropped the 40.25 cell.
    edge_basin = gpd.GeoDataFrame(
        {'basin_id': ['edge'], 'geometry': [box(-120.0, 40.0, -119.86, 40.14)]},
        crs='EPSG:4326',
    ).set_index('basin_id')
    lead_hours = list(range(0, 49, 6))
    ds = _build_synthetic_forecast_dataset(
        ['2026-03-01T00:00:00'], lead_hours, provider='ecmwf'
    )
    loader = DynamicalDataLoader(AIFSExtractor.DEFAULT_DATASET_ID, ds=ds)
    ext = AIFSExtractor(loader=loader, lead_days=2)

    out_bbox = ext.extract_for_basins(
        edge_basin,
        start_date='2026-03-01',
        end_date='2026-03-01',
        use_bounding_box=True,
    )
    out_full = ext.extract_for_basins(
        edge_basin,
        start_date='2026-03-01',
        end_date='2026-03-01',
        use_bounding_box=False,
    )
    np.testing.assert_allclose(
        out_bbox['aifs_missing_fraction'].values, 0.0, atol=1e-6
    )
    np.testing.assert_allclose(
        out_bbox['aifs_temperature_2m'].values,
        out_full['aifs_temperature_2m'].values,
        rtol=1e-6,
    )


def test_batch_days_chunking_matches_unchunked_bit_for_bit() -> None:
    """B8 regression: batch_days chunking matches unchunked output exactly."""
    gdf = _make_disjoint_basins_gdf()
    lead_hours = list(range(0, 49, 6))
    dates = [f'2026-03-0{d}T00:00:00' for d in range(1, 6)]
    ds_ens = _build_synthetic_forecast_dataset(
        dates, lead_hours, provider='ecmwf', ensemble_members=4
    )
    loader = DynamicalDataLoader(IFSEnsExtractor.DEFAULT_DATASET_ID, ds=ds_ens)
    ext = IFSEnsExtractor(
        loader=loader, lead_days=2, include_ensemble_members=True
    )

    out_chunked = ext.extract_for_basins(
        gdf, start_date='2026-03-01', end_date='2026-03-05', batch_days=2
    )
    out_single = ext.extract_for_basins(
        gdf, start_date='2026-03-01', end_date='2026-03-05', batch_days=30
    )
    for var in out_single.data_vars:
        np.testing.assert_array_equal(
            out_chunked[var].values, out_single[var].values
        )


def test_find_latest_tolerates_single_nan_member_and_polar_mask() -> None:
    """find_latest succeeds with 1 NaN member out of 5 and polar NaN mask."""
    lead_hours = list(range(0, 241, 6))
    today = pd.Timestamp(datetime.datetime.now(datetime.UTC).date())
    d_0 = today.strftime('%Y-%m-%d')
    ds = _build_synthetic_forecast_dataset(
        [f'{d_0}T00:00:00'], lead_hours, provider='ecmwf', ensemble_members=5
    )

    # Set North Pole (lat index 0) to NaN everywhere AND set ensemble member 0
    # to NaN everywhere — valid run must still be discovered!
    for var in ds.data_vars:
        arr = ds[var].to_numpy()
        arr[:, :, 0, :, :] = np.nan
        arr[:, :, :, 0, :] = np.nan
        ds[var] = (ds[var].dims, arr)

    loader = DynamicalDataLoader(IFSEnsExtractor.DEFAULT_DATASET_ID, ds=ds)
    found = find_latest_dynamical_forecast_date(
        IFSEnsExtractor.DEFAULT_DATASET_ID,
        reference_date='latest',
        require_full_10d=True,
        loader=loader,
    )
    assert found == today


def test_antimeridian_dlon_and_0_360_weight_alignment() -> None:
    """Antimeridian lon step is 0.25 (not 359.75) and [0,360) aligns cleanly."""
    antimeridian_lons = np.array([179.5, 179.75, -180.0, -179.75])
    assert np.isclose(_infer_lon_step(antimeridian_lons, 1.0), 0.25)

    basin = gpd.GeoDataFrame(
        {'basin_id': ['us'], 'geometry': [box(-120.0, 40.0, -119.5, 40.5)]},
        crs='EPSG:4326',
    ).set_index('basin_id')
    lats = np.array([41.0, 40.75, 40.5, 40.25, 40.0, 39.75, 39.5])
    lons_180 = np.array([-120.5, -120.25, -120.0, -119.75, -119.5, -119.25])
    lons_360 = lons_180 % 360.0

    wm_180 = ZonalWeightMatrix.from_geodataframe(
        basin, lats, lons_180, cell_res_lat=0.25, cell_res_lon=0.25
    )
    ds_360 = xr.Dataset(
        {
            'temperature_2m': (
                ('latitude', 'longitude'),
                np.ones((len(lats), len(lons_360)), dtype=np.float32),
            )
        },
        coords={'latitude': lats, 'longitude': lons_360},
    )
    _, aligned_wm = _align_or_build_weights_matrix(
        ds_360, basin, weights_matrix=wm_180
    )
    assert aligned_wm.grid_shape == (len(lats), len(lons_360))


def test_load_spatial_subset_preserves_subdaily_timestamps() -> None:
    """I5: load_spatial_subset preserves sub-daily 06:00..18:00 timestamps."""
    times = pd.date_range('2025-01-01 00:00', '2025-01-02 00:00', freq='6h')
    lats = np.array([40.5, 40.25, 40.0], dtype=np.float64)
    lons = np.array([-120.25, -120.0, -119.75], dtype=np.float64)
    ds = xr.Dataset(
        {
            'temperature_2m': (
                ('time', 'latitude', 'longitude'),
                np.ones((len(times), len(lats), len(lons)), dtype=np.float32),
            )
        },
        coords={'time': times, 'latitude': lats, 'longitude': lons},
    )
    basin = gpd.GeoDataFrame(
        {'basin_id': ['us'], 'geometry': [box(-120.2, 40.1, -119.8, 40.4)]},
        crs='EPSG:4326',
    ).set_index('basin_id')
    loader = DynamicalDataLoader('synthetic-subdaily', ds=ds)

    sub = loader.load_spatial_subset(
        basin,
        start_date='2025-01-01T06:00:00',
        end_date='2025-01-01T18:00:00',
    )
    actual_times = pd.DatetimeIndex(sub['time'].to_numpy())
    expected_times = pd.DatetimeIndex(
        ['2025-01-01 06:00:00', '2025-01-01 12:00:00', '2025-01-01 18:00:00']
    )
    assert actual_times.equals(expected_times)

    sub_date_only = loader.load_spatial_subset(
        basin,
        start_date='2025-01-01',
        end_date='2025-01-01',
    )
    assert len(sub_date_only['time']) == 4


def test_dynamical_non_utc_timezone_converted_to_utc() -> None:
    """Non-UTC tz-aware timestamps convert to UTC rather than stripping tz."""
    from openhydronet.multimet.timeseries_extractors import (  # noqa: PLC0415
        dynamical as dyn_mod,
    )

    # 2025-01-01 19:00-05:00 == 2025-01-02 00:00 UTC
    ny_times = pd.date_range(
        '2025-01-01 19:00:00', periods=1, freq='D', tz='America/New_York'
    )
    converted = dyn_mod._normalize_utc_index(ny_times.to_numpy())  # noqa: SLF001
    assert converted.tz is None
    assert converted[0] == pd.Timestamp('2025-01-02 00:00:00')

    leads = pd.to_timedelta([0, 24, 240], unit='h')
    shape = (1, 3, 4, 4)
    ds = xr.Dataset(
        {
            v: (
                ('init_time', 'lead_time', 'latitude', 'longitude'),
                np.ones(shape, dtype=np.float32),
            )
            for v in (
                'temperature_2m',
                'precipitation_surface',
                'wind_u_10m',
                'wind_v_10m',
            )
        },
        coords={
            'init_time': ny_times.to_numpy(),
            'lead_time': leads,
            'latitude': np.linspace(40.0, 40.75, 4),
            'longitude': np.linspace(-120.0, -119.25, 4),
        },
    )
    loader = DynamicalDataLoader('synthetic-tz', ds=ds)
    latest = dyn_mod.find_latest_dynamical_forecast_date(
        'synthetic-tz', reference_date='2025-01-02', loader=loader
    )
    assert latest == pd.Timestamp('2025-01-02')


def test_dynamical_extractor_does_not_close_injected_loader() -> None:
    """Context-exiting an extractor closes only a loader it owns."""
    closed = {'count': 0}

    class _FakeLoader:
        time_dim = 'init_time'
        lat_coord = 'latitude'
        lon_coord = 'longitude'
        ds = xr.Dataset(
            coords={
                'latitude': np.array([40.0, 40.25]),
                'longitude': np.array([-120.0, -119.75]),
            }
        )

        def close(self) -> None:
            closed['count'] += 1

    from openhydronet.multimet.timeseries_extractors.dynamical import (  # noqa: PLC0415
        AIFSExtractor,
    )

    with AIFSExtractor(loader=_FakeLoader()):  # type: ignore[arg-type]
        pass
    assert closed['count'] == 0
