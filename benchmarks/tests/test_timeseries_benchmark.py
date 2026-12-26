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

"""Unit tests for gridded archive and timeseries benchmarks."""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING, Any, Self

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import requests
import shapely.geometry
import xarray as xr

from benchmarks import gridded_archive_builders as grid_bench
from benchmarks import timeseries_extractors as ts_bench
from benchmarks.tests.conftest import write_zarr_v2
from openhydronet.multimet.gridded_archive_builders.build_cpc_archive import (
    CPC_LATS,
    CPC_LONS,
    CPC_VARIABLE,
)
from openhydronet.multimet.gridded_archive_builders.build_imerg_archive import (
    IMERG_LATS,
    IMERG_LONS,
    IMERG_VARIABLE,
)
from openhydronet.multimet.timeseries_extractors.config import Product
from openhydronet.multimet.timeseries_extractors.gridded_archive import (
    extract_from_archive,
    open_gridded_archive,
)
from openhydronet.multimet.timeseries_extractors.zarr_writer import (
    MultiMetZarrWriter,
)
from openhydronet.multimet.utils.geometry import geodesic_area_km2

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from openhydronet.multimet.utils.zonal import ZonalWeightMatrix

pytestmark = pytest.mark.unit

_MIN_MAE_REVISED = 0.01
_UNCOND_PENALTY_THRESH = -1e8


def _write_synthetic_cpc_zarr(  # noqa: PLR0913 - test data helper kwargs
    path: Path,
    dates: pd.DatetimeIndex,
    *,
    lats: np.ndarray | None = None,
    lons: np.ndarray | None = None,
    values: np.ndarray | None = None,
    var_name: str = CPC_VARIABLE,
) -> Path:
    """Write a synthetic gridded CPC/IMERG Zarr v2 store."""
    lat_arr = (
        np.arange(44.25, 47.25, 0.5, dtype=np.float32) if lats is None else lats
    )
    lon_arr = (
        np.arange(9.25, 14.25, 0.5, dtype=np.float32) if lons is None else lons
    )
    if values is None:
        values = np.stack(
            [
                np.full(
                    (len(lat_arr), len(lon_arr)),
                    float(idx + 1) * 3.0,
                    dtype=np.float32,
                )
                for idx in range(len(dates))
            ],
            axis=0,
        )
    ds = xr.Dataset(
        data_vars={var_name: (['time', 'latitude', 'longitude'], values)},
        coords={
            'time': dates.to_numpy(),
            'latitude': lat_arr,
            'longitude': lon_arr,
        },
    )
    return write_zarr_v2(ds, path)


def _write_basins_parquet(
    path: Path,
    rows: Sequence[dict[str, Any]],
) -> Path:
    """Write a benchmark basins Parquet file from compact row dicts."""
    pd.DataFrame(rows).to_parquet(path, index=False)
    return path


def _write_canonical_store(
    canon_root: Path,
    entries: Sequence[
        tuple[Product, Path, gpd.GeoDataFrame, Sequence[pd.DatetimeIndex]]
    ],
) -> Path:
    """Populate a canonical MultiMet Zarr store via ``extract_from_archive``."""
    writer = MultiMetZarrWriter(canon_root)
    for prod_enum, grid_zarr, gdf, windows in entries:
        for d_win in windows:
            ds_part = extract_from_archive(
                prod_enum,
                grid_zarr,
                gdf,
                d_win[0].strftime('%Y-%m-%d'),
                d_win[-1].strftime('%Y-%m-%d'),
                use_bounding_box=False,
            )
            writer.write_or_append(ds_part, prod_enum)
    return canon_root


def _write_synthetic_imerg_daily_nc4(
    nc_path: Path, date_str: str, grid_lat_lon: np.ndarray
) -> None:
    """Write a synthetic V07 IMERG daily NetCDF-4 granule."""
    transposed = grid_lat_lon.T[np.newaxis, :, :].astype(np.float32)
    ds = xr.Dataset(
        data_vars={'precipitation': (['time', 'lon', 'lat'], transposed)},
        coords={
            'time': pd.DatetimeIndex([date_str]),
            'lon': IMERG_LONS,
            'lat': IMERG_LATS,
        },
    )
    ds.to_netcdf(nc_path, engine='netcdf4')


def _build_synthetic_cpc_and_hres_stores(
    tmp_path: Path,
    all_dates: pd.DatetimeIndex,
    dates_w1: pd.DatetimeIndex,
    dates_w2: pd.DatetimeIndex,
    canon_gdf: gpd.GeoDataFrame,
) -> tuple[Path, Path, Path]:
    """Create synthetic CPC/HRES gridded archives and canonical Zarr stores."""
    cpc_lats = np.arange(-40.25, 50.5, 0.5, dtype=np.float32)
    cpc_lons = np.arange(5.25, 25.5, 0.5, dtype=np.float32)
    cpc_lon_grid, cpc_lat_grid = np.meshgrid(cpc_lons, cpc_lats)
    cpc_pat = (0.2 * np.abs(cpc_lat_grid) + 0.3 * np.abs(cpc_lon_grid)).astype(
        np.float32
    )
    time_factors = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)[
        :, np.newaxis, np.newaxis
    ]
    cpc_grid_zarr = _write_synthetic_cpc_zarr(
        tmp_path / 'cpc_grid.zarr',
        all_dates,
        lats=cpc_lats,
        lons=cpc_lons,
        values=time_factors * cpc_pat[np.newaxis, :, :],
    )

    hres_lats = np.arange(-40.0, 50.25, 0.25, dtype=np.float32)
    hres_lons = np.arange(5.0, 25.25, 0.25, dtype=np.float32)
    hres_lon_grid, hres_lat_grid = np.meshgrid(hres_lons, hres_lats)
    hres_pat = (
        0.2 * np.abs(hres_lat_grid) + 0.3 * np.abs(hres_lon_grid)
    ).astype(np.float32)
    leads = np.arange(1, 11, dtype=np.int64)
    lead_factors = np.linspace(1.0, 1.9, 10, dtype=np.float32)[
        np.newaxis, :, np.newaxis, np.newaxis
    ]
    hres_base_4d = (
        time_factors[:, np.newaxis, :, :]
        * lead_factors
        * hres_pat[np.newaxis, np.newaxis, :, :]
    )
    hres_rad_4d = hres_base_4d.copy()
    hres_rad_4d[2:, :, :, :] = np.nan
    hres_grid_zarr = write_zarr_v2(
        xr.Dataset(
            data_vars={
                'hres_surface_net_solar_radiation': (
                    ['time', 'lead_time', 'latitude', 'longitude'],
                    hres_rad_4d,
                ),
                'hres_surface_net_thermal_radiation': (
                    ['time', 'lead_time', 'latitude', 'longitude'],
                    hres_rad_4d,
                ),
                'hres_surface_pressure': (
                    ['time', 'lead_time', 'latitude', 'longitude'],
                    hres_base_4d + np.float32(100.0),
                ),
                'hres_temperature_2m': (
                    ['time', 'lead_time', 'latitude', 'longitude'],
                    hres_base_4d,
                ),
                'hres_total_precipitation': (
                    ['time', 'lead_time', 'latitude', 'longitude'],
                    hres_base_4d,
                ),
            },
            coords={
                'time': all_dates.to_numpy(),
                'lead_time': leads,
                'latitude': hres_lats,
                'longitude': hres_lons,
            },
        ),
        tmp_path / 'hres_grid.zarr',
    )

    canon_root = _write_canonical_store(
        tmp_path / 'canonical_v1_1',
        [
            (Product.CPC, cpc_grid_zarr, canon_gdf, (dates_w1, dates_w2)),
            (Product.HRES, hres_grid_zarr, canon_gdf, (dates_w1, dates_w2)),
        ],
    )
    return cpc_grid_zarr, hres_grid_zarr, canon_root


def test_gridded_archive_benchmark_imerg_local_exact_parity(
    tmp_path: Path,
) -> None:
    """Test rebuilding a 2-day IMERG archive from local nc4 vs reference."""
    local_nc_dir = tmp_path / 'imerg_nc4'
    local_nc_dir.mkdir(parents=True, exist_ok=True)

    dates = pd.date_range('2024-01-01', '2024-01-02', freq='1D')
    grids = []
    for idx, dt in enumerate(dates):
        grid = np.full(
            (len(IMERG_LATS), len(IMERG_LONS)),
            float(idx + 2.5),
            dtype=np.float32,
        )
        grid[0:10, 0:10] = np.nan
        grids.append(grid)
        ymd = dt.strftime('%Y%m%d')
        nc_file = (
            local_nc_dir
            / f'3B-DAY-E.MS.MRG.3IMERG.{ymd}-S000000-E235959.V07B.nc4'
        )
        _write_synthetic_imerg_daily_nc4(nc_file, dt.strftime('%Y-%m-%d'), grid)

    ref_zarr = _write_synthetic_cpc_zarr(
        tmp_path / 'ref_imerg.zarr',
        dates,
        lats=IMERG_LATS,
        lons=IMERG_LONS,
        values=np.stack(grids, axis=0),
        var_name=IMERG_VARIABLE,
    )

    out_dir = tmp_path / 'bench_imerg_out'
    rc = grid_bench.main(
        [
            '--product',
            'IMERG',
            '--start-date',
            '2024-01-01',
            '--end-date',
            '2024-01-02',
            '--imerg-source',
            'local',
            '--imerg-local-dir',
            str(local_nc_dir),
            '--imerg-local-format',
            'nc4',
            '--reference-zarr',
            str(ref_zarr),
            '--output-dir',
            str(out_dir),
            '--num-workers',
            '1',
        ]
    )
    assert rc == 0

    for fname in (
        'summary_metrics.csv',
        'daily_metrics.csv',
        'benchmark_report.md',
    ):
        assert (out_dir / fname).exists()

    summary_df = pd.read_csv(out_dir / 'summary_metrics.csv')
    assert len(summary_df) == 1
    row = summary_df.iloc[0]
    assert row['product'] == 'IMERG'
    assert row['variable'] == IMERG_VARIABLE
    assert bool(row['time_exact_match']) is True
    assert bool(row['lat_exact_match']) is True
    assert bool(row['lon_exact_match']) is True
    assert np.isclose(row['rebuilt_only_nan_pct'], 0.0)
    assert np.isclose(row['ref_only_nan_pct'], 0.0)
    assert np.isclose(row['mae'], 0.0)
    assert np.isclose(row['rmse'], 0.0)
    assert np.isclose(row['pearson_r'], 1.0)
    assert np.isclose(row['frac_exact_match'], 1.0)


def test_gridded_archive_cli_rejects_plaintext_secret_flags(
    tmp_path: Path,
) -> None:
    """M5: CLI must not expose plaintext Earthdata password or token flags."""
    parser = grid_bench.build_arg_parser()
    help_text = parser.format_help().lower()

    base_args = [
        '--product',
        'IMERG',
        '--start-date',
        '2024-01-01',
        '--end-date',
        '2024-01-02',
        '--reference-zarr',
        str(tmp_path / 'ref.zarr'),
        '--output-dir',
        str(tmp_path / 'out'),
    ]
    for prefix in ('--earthdata-', '--earthdata_'):
        for secret_kind in ('password', 'token'):
            flag = f'{prefix}{secret_kind}'
            assert flag not in help_text
            with pytest.raises(SystemExit):
                parser.parse_args([*base_args, flag, 'x'])


def test_compare_gridded_archives_detects_bias_and_nan_mismatch(
    tmp_path: Path,
) -> None:
    """Test compare_gridded_archives with perturbation and NaN diff."""
    dates = pd.date_range('2020-01-01', '2020-01-03', freq='1D')
    rng = np.random.default_rng(42)
    ref_data = rng.uniform(
        0.0, 50.0, size=(len(dates), len(CPC_LATS), len(CPC_LONS))
    ).astype(np.float32)
    ref_data[:, 0:5, 0:5] = np.nan

    reb_data = ref_data.copy() + np.float32(1e-3)
    reb_data[0, 10, 10] = np.nan
    reb_data[1, 20, 20] = np.nan

    ref_zarr = _write_synthetic_cpc_zarr(
        tmp_path / 'cpc_ref.zarr',
        dates,
        lats=CPC_LATS,
        lons=CPC_LONS,
        values=ref_data,
    )
    reb_zarr = _write_synthetic_cpc_zarr(
        tmp_path / 'cpc_reb.zarr',
        dates,
        lats=CPC_LATS,
        lons=CPC_LONS,
        values=reb_data,
    )

    summary_df, daily_df = grid_bench.compare_gridded_archives(
        product='CPC',
        rebuilt_zarr=str(reb_zarr),
        reference_zarr=str(ref_zarr),
        start_date='2020-01-01',
        end_date='2020-01-03',
    )
    assert len(summary_df) == 1
    assert len(daily_df) == 3
    row = summary_df.iloc[0]
    assert int(row['rebuilt_only_nan_count']) == 2
    assert int(row['ref_only_nan_count']) == 0
    assert np.isclose(row['bias'], 1e-3, atol=1e-5)
    assert np.isclose(row['mae'], 1e-3, atol=1e-5)
    assert np.isclose(row['pearson_r'], 1.0, atol=1e-6)


def test_timeseries_benchmark_end_to_end_with_polygon_revision(
    tmp_path: Path,
) -> None:
    """Test benchmarks.timeseries_extractors across CPC and HRES."""
    poly_camels = shapely.geometry.box(10.0, 45.0, 11.0, 46.0)
    poly_cl_unrevised = shapely.geometry.box(20.0, -35.0, 20.5, -34.5)
    poly_cl_revised = shapely.geometry.box(20.0, -35.0, 22.0, -33.0)
    poly_unmatched = shapely.geometry.box(-100.0, 35.0, -99.0, 36.0)

    area_camels = geodesic_area_km2(poly_camels)
    dataset_parquet = _write_basins_parquet(
        tmp_path / 'benchmark_basins.parquet',
        [
            {
                'gauge_id': 'camels_01',
                'dataset': 'camels',
                'size_tier': '4_large',
                'ref_area_km2': area_camels,
                'geometry_wkt': poly_camels.wkt,
            },
            {
                'gauge_id': 'camelscl_rev',
                'dataset': 'camelscl',
                'size_tier': '3_medium',
                'ref_area_km2': geodesic_area_km2(poly_cl_unrevised),
                'geometry_wkt': poly_cl_revised.wkt,
            },
            {
                'gauge_id': 'unmatched_99',
                'dataset': 'camels',
                'size_tier': '4_large',
                'ref_area_km2': area_camels,
                'geometry_wkt': poly_unmatched.wkt,
            },
        ],
    )

    loaded_gdf = ts_bench.load_benchmark_dataset(str(dataset_parquet))
    assert len(loaded_gdf) == 3
    assert bool(loaded_gdf.loc['camels_01', 'is_geometry_revised']) is False
    assert bool(loaded_gdf.loc['camelscl_rev', 'is_geometry_revised']) is True

    dates_w1 = pd.date_range('2020-06-01', '2020-06-02', freq='1D')
    dates_w2 = pd.date_range('2023-09-01', '2023-09-02', freq='1D')
    canon_gdf = gpd.GeoDataFrame(
        {'geometry': [poly_camels, poly_cl_unrevised]},
        index=['camels_01', 'camelscl_rev'],
        crs='EPSG:4326',
    )
    cpc_grid_zarr, hres_grid_zarr, canon_root = (
        _build_synthetic_cpc_and_hres_stores(
            tmp_path, dates_w1.append(dates_w2), dates_w1, dates_w2, canon_gdf
        )
    )

    out_dir = tmp_path / 'ts_bench_out'
    reconstructed_dir = tmp_path / 'reconstructed_zarr'
    rc = ts_bench.main(
        [
            '--dataset',
            str(dataset_parquet),
            '--canonical-dir',
            str(canon_root),
            '--archive-store',
            f'CPC={cpc_grid_zarr}',
            '--archive-store',
            f'HRES={hres_grid_zarr}',
            '--date-windows',
            '2020-06-01:2020-06-02',
            '2023-09-01:2023-09-02',
            '--save-reconstructed-zarr',
            str(reconstructed_dir),
            '--output-dir',
            str(out_dir),
            '--num-workers',
            '2',
        ]
    )
    assert rc == 0

    for expected_file in (
        'summary_metrics.csv',
        'metrics_by_size_tier.csv',
        'metrics_by_dataset.csv',
        'metrics_by_window.csv',
        'hres_metrics_by_lead.csv',
        'per_basin_metrics.parquet',
        'benchmark_report.md',
    ):
        assert (out_dir / expected_file).exists(), f'Missing {expected_file}'
    assert (reconstructed_dir / 'CPC' / 'timeseries.zarr').exists()
    assert (reconstructed_dir / 'HRES' / 'timeseries.zarr').exists()

    summary_df = pd.read_csv(out_dir / 'summary_metrics.csv')
    unrev_cpc = summary_df[
        (summary_df['product'] == 'CPC')
        & (summary_df['basin_subset'] == 'unrevised_geometry')
    ].iloc[0]
    assert int(unrev_cpc['n_basins']) == 1
    assert np.isclose(unrev_cpc['mae'], 0.0, atol=1e-6)
    assert np.isclose(unrev_cpc['pearson_r'], 1.0, atol=1e-6)
    assert np.isclose(unrev_cpc['median_nse'], 1.0, atol=1e-6)
    assert np.isclose(unrev_cpc['uncond_median_nse'], 1.0, atol=1e-6)

    all_cpc = summary_df[
        (summary_df['product'] == 'CPC')
        & (summary_df['basin_subset'] == 'all_matched')
    ].iloc[0]
    assert int(all_cpc['n_basins']) == 2
    assert float(all_cpc['mae']) > _MIN_MAE_REVISED

    win_df = pd.read_csv(out_dir / 'metrics_by_window.csv')
    tier3_solar = win_df[
        (win_df['product'] == 'HRES')
        & (win_df['variable'] == 'hres_surface_net_solar_radiation')
        & (win_df['basin_subset'] == 'unrevised_geometry')
        & (win_df['window'] == '2023-09-01:2023-09-02')
    ].iloc[0]
    assert np.isclose(tier3_solar['both_nan_pct'], 100.0)
    assert np.isclose(tier3_solar['both_valid_pct'], 0.0)

    lead_df = pd.read_csv(out_dir / 'hres_metrics_by_lead.csv')
    t2m_leads = lead_df[
        (lead_df['variable'] == 'hres_temperature_2m')
        & (lead_df['basin_subset'] == 'unrevised_geometry')
        & (lead_df['upstream_tier'] == 'ALL')
    ]
    assert len(t2m_leads) == 10
    assert np.allclose(t2m_leads['mae'].to_numpy(), 0.0, atol=1e-6)

    for forbidden in ('ERA5_LAND', 'GRAPHCAST'):
        with pytest.raises(ValueError, match='Unsupported benchmark product'):
            ts_bench.run_timeseries_benchmark(
                dataset_path=str(dataset_parquet),
                canonical_dir=str(canon_root),
                archive_stores={forbidden: str(cpc_grid_zarr)},
                date_windows=['2020-06-01:2020-06-02'],
                output_dir=str(tmp_path / 'forbidden_out'),
            )


def test_timeseries_benchmark_preserves_none_geometry_as_extracted_only_nan(
    tmp_path: Path,
) -> None:
    """Verify None geometry_wkt flags extracted_only_nan without fallback."""
    poly_valid = shapely.geometry.box(10.0, 45.0, 11.0, 46.0)
    poly_failed_canon = shapely.geometry.box(12.0, 45.0, 13.0, 46.0)
    area_valid = geodesic_area_km2(poly_valid)

    dataset_parquet = _write_basins_parquet(
        tmp_path / 'cascade_basins.parquet',
        [
            {
                'gauge_id': 'camels_ok',
                'dataset': 'camels',
                'size_tier': '4_large',
                'ref_area_km2': area_valid,
                'geometry_wkt': poly_valid.wkt,
            },
            {
                'gauge_id': 'camels_failed_delin',
                'dataset': 'camels',
                'size_tier': '4_large',
                'ref_area_km2': area_valid,
                'geometry_wkt': None,
            },
        ],
    )
    dates = pd.date_range('2020-06-01', '2020-06-02', freq='1D')
    cpc_grid_zarr = _write_synthetic_cpc_zarr(
        tmp_path / 'cpc_grid_none.zarr', dates
    )
    canon_gdf = gpd.GeoDataFrame(
        {'geometry': [poly_valid, poly_failed_canon]},
        index=['camels_ok', 'camels_failed_delin'],
        crs='EPSG:4326',
    )
    canon_root = _write_canonical_store(
        tmp_path / 'canon_none_test',
        [(Product.CPC, cpc_grid_zarr, canon_gdf, (dates,))],
    )

    out_dir = tmp_path / 'ts_none_out'
    res = ts_bench.run_timeseries_benchmark(
        dataset_path=str(dataset_parquet),
        canonical_dir=str(canon_root),
        archive_stores={'CPC': str(cpc_grid_zarr)},
        date_windows=['2020-06-01:2020-06-02'],
        output_dir=str(out_dir),
        num_workers=1,
    )
    all_row = (
        res['summary']
        .loc[res['summary']['basin_subset'] == 'all_matched']
        .iloc[0]
    )
    assert int(all_row['n_basins']) == 2
    assert int(all_row['total_points']) == 4
    assert int(all_row['both_valid_count']) == 2
    assert int(all_row['extracted_only_nan_count']) == 2
    assert bool(all_row['has_extracted_only_nan_discrepancy']) is True
    assert np.isclose(all_row['median_nse'], 1.0)
    assert all_row['uncond_p10_nse'] <= _UNCOND_PENALTY_THRESH
    assert 'DISCREPANCY (2)' in (out_dir / 'benchmark_report.md').read_text(
        encoding='utf-8'
    )


def test_timeseries_benchmark_intersects_basins_across_all_products(
    tmp_path: Path,
) -> None:
    """Basins must be intersected across ALL requested canonical products."""
    poly_a = shapely.geometry.box(10.0, 45.0, 11.0, 46.0)
    poly_b = shapely.geometry.box(12.0, 45.0, 13.0, 46.0)
    area_a = geodesic_area_km2(poly_a)

    dataset_parquet = _write_basins_parquet(
        tmp_path / 'two_basins.parquet',
        [
            {
                'gauge_id': 'camels_a',
                'dataset': 'camels',
                'size_tier': '4_large',
                'ref_area_km2': area_a,
                'geometry_wkt': poly_a.wkt,
            },
            {
                'gauge_id': 'camels_b',
                'dataset': 'camels',
                'size_tier': '4_large',
                'ref_area_km2': area_a,
                'geometry_wkt': poly_b.wkt,
            },
        ],
    )
    dates = pd.date_range('2020-06-01', '2020-06-02', freq='1D')
    cpc_zarr = _write_synthetic_cpc_zarr(tmp_path / 'cpc_grid.zarr', dates)
    imerg_zarr = _write_synthetic_cpc_zarr(
        tmp_path / 'imerg_grid.zarr', dates, var_name=IMERG_VARIABLE
    )
    gdf_both = gpd.GeoDataFrame(
        {'geometry': [poly_a, poly_b]},
        index=['camels_a', 'camels_b'],
        crs='EPSG:4326',
    )
    gdf_only_a = gpd.GeoDataFrame(
        {'geometry': [poly_a]}, index=['camels_a'], crs='EPSG:4326'
    )
    canon_root = _write_canonical_store(
        tmp_path / 'canon_multi',
        [
            (Product.CPC, cpc_zarr, gdf_both, (dates,)),
            (Product.IMERG, imerg_zarr, gdf_only_a, (dates,)),
        ],
    )

    res = ts_bench.run_timeseries_benchmark(
        dataset_path=str(dataset_parquet),
        canonical_dir=str(canon_root),
        archive_stores={'CPC': str(cpc_zarr), 'IMERG': str(imerg_zarr)},
        date_windows=['2020-06-01:2020-06-02'],
        output_dir=str(tmp_path / 'intersect_out'),
        num_workers=1,
    )
    assert set(res['per_basin']['gauge_id'].unique()) == {'camels_a'}


def test_load_benchmark_dataset_gcs_and_hres_tier_label(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Windows-safe file:// URI, GCS check, and HRES Tier 2 label."""
    tier2_label = ts_bench.classify_hres_upstream_tier(
        pd.Timestamp('2023-02-01'), pd.Timestamp('2023-03-01')
    )
    assert 'internal' not in tier2_label.lower()
    assert tier2_label == 'Tier 2 (0.1 deg Archive: 2023-01-11..2023-07-11)'

    poly = shapely.geometry.box(10.0, 45.0, 11.0, 46.0)
    pq_file = _write_basins_parquet(
        tmp_path / 'uri_basins.parquet',
        [{'gauge_id': 'b1', 'geometry_wkt': poly.wkt}],
    )
    gdf = ts_bench.load_benchmark_dataset(pq_file.as_uri())
    assert list(gdf.index) == ['b1']

    monkeypatch.setattr(ts_bench, 'gcs_path_exists', lambda _uri: False)
    with pytest.raises(FileNotFoundError, match=r'gs://fake-bucket/missing'):
        ts_bench.load_benchmark_dataset('gs://fake-bucket/missing.parquet')


def test_build_product_weight_matrix_global_lon_grid_and_wrapping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B1: Weight matrix handles [-180..+180] and [0..360) grids cleanly."""
    dates = pd.date_range('2020-06-01', '2020-06-01', freq='1D')
    basins = gpd.GeoDataFrame(
        {'geometry': [shapely.geometry.box(10.0, 45.0, 12.0, 47.0)]},
        index=['b_eu'],
        crs='EPSG:4326',
    )
    captured_res: list[float] = []
    orig_from_gdf = ts_bench.ZonalWeightMatrix.from_geodataframe

    def _spy_from_gdf(  # noqa: PLR0913 - mirrors ZonalWeightMatrix API
        basins_gdf: gpd.GeoDataFrame,
        lats: np.ndarray,
        lons: np.ndarray,
        *,
        cell_res_lat: float,
        cell_res_lon: float,
        num_workers: int = 8,
    ) -> ZonalWeightMatrix:
        captured_res.append(float(cell_res_lon))
        return orig_from_gdf(
            basins_gdf,
            lats,
            lons,
            cell_res_lat=cell_res_lat,
            cell_res_lon=cell_res_lon,
            num_workers=num_workers,
        )

    monkeypatch.setattr(
        ts_bench.ZonalWeightMatrix, 'from_geodataframe', _spy_from_gdf
    )

    # Global [-180..+180] grid with descending latitudes.
    lats_desc = np.arange(50.0, 40.0, -1.0, dtype=np.float64)
    lons_180 = np.arange(-180.0, 181.0, 1.0, dtype=np.float64)
    zarr_180 = _write_synthetic_cpc_zarr(
        tmp_path / 'grid_180.zarr', dates, lats=lats_desc, lons=lons_180
    )
    mat_180 = ts_bench.build_product_weight_matrix(
        'CPC', str(zarr_180), basins, num_workers=1
    )
    assert captured_res[-1] == 1.0
    assert mat_180.matrix.nnz > 0
    assert int(np.sum(np.isclose(mat_180.lons, -180.0))) == 1

    # Wrapped [0..360) grid with 180 -> -180 without creating a -180 duplicate.
    lons_360 = np.arange(0.0, 360.0, 1.0, dtype=np.float64)
    zarr_360 = _write_synthetic_cpc_zarr(
        tmp_path / 'grid_360.zarr', dates, lats=lats_desc, lons=lons_360
    )
    mat_360 = ts_bench.build_product_weight_matrix(
        'CPC', str(zarr_360), basins, num_workers=1
    )
    assert captured_res[-1] == 1.0
    assert mat_360.matrix.nnz > 0
    assert int(np.sum(np.isclose(mat_360.lons, -180.0))) == 1


def test_load_benchmark_dataset_formats_crs_area_and_validation(
    tmp_path: Path,
) -> None:
    """B2: GeoJSON null-geom preservation, EPSG:3857 reproject, ref area."""
    # GeoJSON with None and empty geometry preserved (zero-drop invariant).
    geojson_path = tmp_path / 'basins_null.geojson'
    geojson_path.write_text(
        json.dumps(
            {
                'type': 'FeatureCollection',
                'features': [
                    {
                        'type': 'Feature',
                        'properties': {
                            'gauge_id': 'g_valid',
                            'reference_area_km2': 10000.0,
                        },
                        'geometry': {
                            'type': 'Polygon',
                            'coordinates': [
                                [
                                    [10.0, 45.0],
                                    [11.0, 45.0],
                                    [11.0, 46.0],
                                    [10.0, 46.0],
                                    [10.0, 45.0],
                                ]
                            ],
                        },
                    },
                    {
                        'type': 'Feature',
                        'properties': {'gauge_id': 'g_null'},
                        'geometry': None,
                    },
                    {
                        'type': 'Feature',
                        'properties': {'gauge_id': 'g_empty'},
                        'geometry': {'type': 'Polygon', 'coordinates': []},
                    },
                ],
            }
        ),
        encoding='utf-8',
    )
    gdf_gj = ts_bench.load_benchmark_dataset(str(geojson_path))
    assert list(gdf_gj.index) == ['g_valid', 'g_null', 'g_empty']
    assert np.isclose(gdf_gj.loc['g_valid', 'ref_area_km2'], 10000.0)
    assert math.isfinite(gdf_gj.loc['g_valid', 'area_rel_diff'])
    assert gdf_gj.loc['g_null', 'geometry'].is_empty
    assert gdf_gj.loc['g_empty', 'geometry'].is_empty

    # Projected EPSG:3857 GeoParquet reprojected to EPSG:4326, no ref area col.
    geopq_path = tmp_path / 'proj_3857.geoparquet'
    gpd.GeoDataFrame(
        {'gauge_id': ['g_3857']},
        geometry=[shapely.geometry.box(10.0, 45.0, 11.0, 46.0)],
        crs='EPSG:4326',
    ).to_crs('EPSG:3857').to_parquet(geopq_path)
    gdf_pq = ts_bench.load_benchmark_dataset(str(geopq_path))
    assert gdf_pq.crs.equals('EPSG:4326')
    minx, miny, maxx, maxy = gdf_pq.loc['g_3857', 'geometry'].bounds
    assert 9.9 <= minx <= 10.1
    assert 10.9 <= maxx <= 11.1
    assert 44.9 <= miny <= 45.1
    assert 45.9 <= maxy <= 46.1
    assert math.isnan(gdf_pq.loc['g_3857', 'area_rel_diff'])
    assert bool(gdf_pq.loc['g_3857', 'is_geometry_revised']) is False

    # Null basin ID rejected.
    null_id_pq = _write_basins_parquet(
        tmp_path / 'null_id.parquet',
        [
            {
                'gauge_id': None,
                'geometry_wkt': shapely.geometry.box(10, 45, 11, 46).wkt,
            }
        ],
    )
    with pytest.raises(ValueError, match='missing basin IDs'):
        ts_bench.load_benchmark_dataset(str(null_id_pq))

    # SSRF schemes rejected.
    for bad_uri in (
        'http://169.254.169.254/latest/meta-data',
        'local:///etc/hosts',
        'simplecache::gs://bucket/basins.parquet',
        'file://evil/share/basins.parquet',
    ):
        with pytest.raises(ValueError, match=r'Unsupported|Chained'):
            ts_bench.load_benchmark_dataset(bad_uri)


def test_align_canonical_slice_integer_hour_leads_and_bytes_basins(
    tmp_path: Path,
) -> None:
    """B3: Integer hour lead_time (decode_timedelta=False) and |S basins."""
    dates = pd.date_range('2020-06-01', '2020-06-02', freq='1D')
    leads_hours = np.arange(24, 241, 24, dtype=np.int64)
    vals = np.arange(2 * 2 * 10, dtype=np.float32).reshape(2, 2, 10)
    ds_raw = xr.Dataset(
        data_vars={
            'hres_temperature_2m': (['basin', 'date', 'lead_time'], vals)
        },
        coords={
            'basin': np.array([b'camels_01', b'camels_02'], dtype='|S12'),
            'date': dates.to_numpy(),
            'lead_time': ('lead_time', leads_hours, {'units': 'hours'}),
        },
    )
    canon_store = write_zarr_v2(ds_raw, tmp_path / 'canon_hours.zarr')

    with open_gridded_archive(str(canon_store)) as ds_canon:
        # Confirm decode_timedelta=False preserved integer hours + units attr.
        assert np.issubdtype(ds_canon['lead_time'].dtype, np.integer)
        assert ds_canon['lead_time'].attrs.get('units') == 'hours'
        basin_map = {
            ts_bench._decode_basin_id(b): b  # noqa: SLF001
            for b in ds_canon['basin'].to_numpy()
        }
        aligned = ts_bench._align_canonical_slice(  # noqa: SLF001
            ds_canon,
            basin_map,
            ['camels_01', 'camels_02'],
            dates,
            is_forecast=True,
            lead_days=10,
        )
        got = aligned['hres_temperature_2m'].to_numpy()
        assert list(aligned['basin'].to_numpy()) == ['camels_01', 'camels_02']
        assert list(aligned['lead_time'].to_numpy()) == list(range(1, 11))
        assert np.all(np.isfinite(got))
        assert np.allclose(got, vals)


def test_extract_window_with_chunking_trailing_uncovered_chunk(
    tmp_path: Path,
) -> None:
    """B4: Uncovered trailing chunk fills NaNs and missing_fraction == 1.0."""
    dates = pd.date_range('2020-06-01', '2020-06-02', freq='1D')
    cpc_zarr = _write_synthetic_cpc_zarr(tmp_path / 'cpc_2d.zarr', dates)
    basins = gpd.GeoDataFrame(
        {'geometry': [shapely.geometry.box(10.0, 45.0, 11.0, 46.0)]},
        index=['b1'],
        crs='EPSG:4326',
    )
    weights = ts_bench.build_product_weight_matrix(
        'CPC', str(cpc_zarr), basins, num_workers=1
    )
    ds_out = ts_bench.extract_window_with_chunking(
        'CPC',
        str(cpc_zarr),
        basins,
        pd.Timestamp('2020-06-01'),
        pd.Timestamp('2020-06-04'),
        weights_matrix=weights,
        max_days_per_chunk=2,
    )
    assert len(ds_out['date']) == 4
    precip = ds_out['cpc_precipitation'].sel(basin='b1').to_numpy()
    mfrac = ds_out['cpc_missing_fraction'].sel(basin='b1').to_numpy()
    assert np.all(np.isfinite(precip[:2]))
    assert np.allclose(mfrac[:2], 0.0)
    assert np.all(np.isnan(precip[2:]))
    assert np.allclose(mfrac[2:], 1.0)


def test_compute_array_metrics_unconditional_penalties_and_zero_mean_kge() -> (
    None
):
    """B5+I3: 100% extracted-only NaN -> -1e9; zero-mean KGE not penalized."""
    can = np.array([[1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0]])
    all_nan_ext = np.full_like(can, np.nan)
    m_fail = ts_bench.compute_array_metrics(all_nan_ext, can)
    assert m_fail['both_valid_count'] == 0
    assert m_fail['extracted_only_nan_count'] == 8
    assert m_fail['uncond_median_nse'] == -1e9
    assert m_fail['uncond_p10_nse'] == -1e9
    assert m_fail['uncond_median_kge'] == -1e9
    assert m_fail['uncond_p10_kge'] == -1e9

    # Basin 0 has c_mean == 0 (finite NSE, NaN KGE) + 1 missing day.
    # Basin 1 is valid with KGE == 1.0. Basin 0 must NOT penalize KGE to -1e9.
    can_mix = np.array([[-1.0, 1.0, -1.0, 1.0, 0.0], [1.0, 2.0, 3.0, 4.0, 5.0]])
    ext_mix = np.array(
        [[-1.0, 1.0, -1.0, 1.0, np.nan], [1.0, 2.0, 3.0, 4.0, 5.0]]
    )
    m_mix = ts_bench.compute_array_metrics(ext_mix, can_mix)
    assert np.isclose(m_mix['median_nse'], 1.0)
    assert np.isclose(m_mix['uncond_median_nse'], 1.0)
    assert np.isclose(m_mix['uncond_median_kge'], 1.0)
    assert np.isclose(m_mix['uncond_p10_kge'], 1.0)

    # Alone, the c_mean == 0 basin with 1 missing day keeps KGE as NaN.
    m_zero = ts_bench.compute_array_metrics(ext_mix[:1], can_mix[:1])
    assert np.isclose(m_zero['uncond_median_nse'], 1.0)
    assert math.isnan(m_zero['uncond_median_kge'])
    assert math.isnan(m_zero['uncond_p10_kge'])


def test_self_overwrite_rejected_and_rerun_overwrites_with_missing_fraction(
    tmp_path: Path,
) -> None:
    """B6+I4: Self-overwrite rejected; rerun overwrites & sets missing_frac."""
    poly_a = shapely.geometry.box(10.0, 45.0, 11.0, 46.0)
    poly_b = shapely.geometry.box(12.0, 45.0, 13.0, 46.0)
    dates_archive = pd.date_range('2020-06-01', '2020-06-03', freq='1D')
    cpc_zarr = _write_synthetic_cpc_zarr(
        tmp_path / 'cpc_rerun.zarr', dates_archive
    )

    gdf_all = gpd.GeoDataFrame(
        {'geometry': [poly_a, poly_b]},
        index=['b_a', 'b_b'],
        crs='EPSG:4326',
    )
    canon_root = _write_canonical_store(
        tmp_path / 'canon_rerun',
        [(Product.CPC, cpc_zarr, gdf_all, (dates_archive,))],
    )

    pq_one = _write_basins_parquet(
        tmp_path / 'one.parquet',
        [{'gauge_id': 'b_a', 'geometry_wkt': poly_a.wkt}],
    )
    pq_two = _write_basins_parquet(
        tmp_path / 'two.parquet',
        [
            {'gauge_id': 'b_a', 'geometry_wkt': poly_a.wkt},
            {'gauge_id': 'b_b', 'geometry_wkt': poly_b.wkt},
        ],
    )

    # Self-overwrite rejections (exact path & file:// URI alias).
    with pytest.raises(ValueError, match='Refusing to overwrite --canonical'):
        ts_bench.run_timeseries_benchmark(
            dataset_path=str(pq_one),
            canonical_dir=str(canon_root),
            archive_stores={'CPC': str(cpc_zarr)},
            date_windows=['2020-06-01:2020-06-02'],
            save_reconstructed_zarr=canon_root.as_uri(),
            output_dir=str(tmp_path / 'err_ts'),
        )
    with pytest.raises(ValueError, match='Refusing to overwrite --reference'):
        grid_bench.run_gridded_archive_benchmark(
            product='CPC',
            start_date='2020-06-01',
            end_date='2020-06-02',
            reference_zarr=str(cpc_zarr),
            rebuilt_zarr=cpc_zarr.as_uri(),
            output_dir=str(tmp_path / 'err_grid'),
        )

    # Run 1 writes 1 basin on 06-01..06-02; Run 2 overwrites with 2 basins and
    # 06-02..06-04 (06-04 missing from archive -> cpc_missing_fraction == 1.0).
    recon_dir = tmp_path / 'recon_shared'
    ts_bench.run_timeseries_benchmark(
        dataset_path=str(pq_one),
        canonical_dir=str(canon_root),
        archive_stores={'CPC': str(cpc_zarr)},
        date_windows=['2020-06-01:2020-06-02'],
        save_reconstructed_zarr=str(recon_dir),
        output_dir=str(tmp_path / 'out_r1'),
        num_workers=1,
    )
    ts_bench.run_timeseries_benchmark(
        dataset_path=str(pq_two),
        canonical_dir=str(canon_root),
        archive_stores={'CPC': str(cpc_zarr)},
        date_windows=['2020-06-02:2020-06-04'],
        save_reconstructed_zarr=str(recon_dir),
        output_dir=str(tmp_path / 'out_r2'),
        num_workers=1,
    )

    with open_gridded_archive(str(recon_dir / 'CPC' / 'timeseries.zarr')) as ds:
        assert list(ds['basin'].to_numpy()) == ['b_a', 'b_b']
        got_dates = pd.DatetimeIndex(pd.to_datetime(ds['date'].to_numpy()))
        assert list(got_dates.strftime('%Y-%m-%d')) == [
            '2020-06-02',
            '2020-06-03',
            '2020-06-04',
        ]
        mfrac = ds['cpc_missing_fraction'].transpose('basin', 'date').to_numpy()
        assert np.allclose(mfrac[:, :2], 0.0)
        assert np.allclose(mfrac[:, 2], 1.0)


class _FakeResp:
    def __init__(
        self,
        *,
        status_code: int = 200,
        url: str = 'https://gpm1.gesdisc.eosdis.nasa.gov/file.nc4',
        headers: dict[str, str] | None = None,
        history: tuple[object, ...] = (),
    ) -> None:
        self.status_code = status_code
        self.url = url
        self.headers = headers or {'Content-Type': 'application/x-netcdf'}
        self.history = history

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None


def test_verify_gesdisc_access_security_and_session_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B7: Reject HTML login/HTTP downgrade, forward URL, close session."""
    closed_count = 0
    cmr_calls: list[tuple[str, dict[str, object]]] = []
    next_resp: list[_FakeResp] = []

    class _FakeSession:
        def __init__(self, **_kw: object) -> None:
            self.token = 'test-bearer'  # noqa: S105
            self.username = None
            self.password = None

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_exc: object) -> None:
            nonlocal closed_count
            closed_count += 1

        def get(self, _url: str, **_kw: object) -> _FakeResp:
            return next_resp[0]

    def _fake_cmr(
        short_name: str, _dt: pd.Timestamp, **kwargs: object
    ) -> list[str]:
        cmr_calls.append((short_name, kwargs))
        return ['https://gpm1.gesdisc.eosdis.nasa.gov/data/granule.nc4']

    monkeypatch.setattr(grid_bench, 'EarthdataSession', _FakeSession)
    monkeypatch.setattr(grid_bench, 'query_cmr_granules', _fake_cmr)

    url_v07 = (
        'https://gpm1.gesdisc.eosdis.nasa.gov/data/GPM_L3/GPM_3IMERGDF.07/'
    )
    # 1) HTTP 200 HTML Earthdata Login redirect rejected.
    next_resp[:] = [
        _FakeResp(
            status_code=200,
            url='https://urs.earthdata.nasa.gov/oauth/authorize',
            headers={'Content-Type': 'text/html; charset=utf-8'},
        )
    ]
    ok, status, msg = grid_bench.verify_gesdisc_access(
        pd.Timestamp('2024-01-01'), gesdisc_url=url_v07
    )
    assert ok is False
    assert status == 200
    assert 'HTML redirect' in msg
    assert cmr_calls[-1][0] == 'GPM_3IMERGDF'
    assert cmr_calls[-1][1]['version'] == '07'

    # 2) HTTPS -> HTTP downgrade in redirect history rejected.
    downgrade_hop = _FakeResp(
        status_code=302, url='http://insecure.example.com/file.nc4'
    )
    next_resp[:] = [_FakeResp(status_code=200, history=(downgrade_hop,))]
    ok2, _, msg2 = grid_bench.verify_gesdisc_access(
        pd.Timestamp('2024-01-01'), gesdisc_url=url_v07
    )
    assert ok2 is False
    assert 'non-HTTPS' in msg2

    # 3) Trailing-dot Earthdata Login host (Safety M5) rejected even without
    # HTML content-type or /oauth path.
    next_resp[:] = [
        _FakeResp(
            status_code=200,
            url='https://urs.earthdata.nasa.gov./approve',
            headers={'Content-Type': 'application/octet-stream'},
        )
    ]
    ok_dot, status_dot, msg_dot = grid_bench.verify_gesdisc_access(
        pd.Timestamp('2024-01-01'), gesdisc_url=url_v07
    )
    assert ok_dot is False
    assert status_dot == 200
    assert 'HTML redirect' in msg_dot

    # 4) Authenticated HTTPS NetCDF response succeeds.
    next_resp[:] = [_FakeResp(status_code=200)]
    ok3, status3, _ = grid_bench.verify_gesdisc_access(
        pd.Timestamp('2024-01-01'), gesdisc_url=url_v07
    )
    assert ok3 is True
    assert status3 == 200
    assert closed_count == 4


def test_verify_gesdisc_access_handles_cmr_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Return (False, status, msg) when query_cmr_granules raises."""

    class _FakeSession:
        def __init__(self, **_kw: object) -> None:
            self.token = 'test-bearer'  # noqa: S105
            self.username = None
            self.password = None

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

    monkeypatch.setattr(grid_bench, 'EarthdataSession', _FakeSession)

    resp_401 = requests.Response()
    resp_401.status_code = 401

    def _raise_http(*_a: object, **_kw: object) -> list[str]:
        raise requests.HTTPError('401 Unauthorized', response=resp_401)

    monkeypatch.setattr(grid_bench, 'query_cmr_granules', _raise_http)
    ok, status, msg = grid_bench.verify_gesdisc_access(
        pd.Timestamp('2024-01-01')
    )
    assert ok is False
    assert status == 401
    assert 'CMR granule query failed' in msg

    def _raise_conn(*_a: object, **_kw: object) -> list[str]:
        raise requests.ConnectionError('connection reset')

    monkeypatch.setattr(grid_bench, 'query_cmr_granules', _raise_conn)
    ok_c, status_c, msg_c = grid_bench.verify_gesdisc_access(
        pd.Timestamp('2024-01-01')
    )
    assert ok_c is False
    assert status_c == 0
    assert 'CMR granule query failed' in msg_c


def test_compare_gridded_archives_precision_alignment_dates_and_cli(
    tmp_path: Path,
) -> None:
    """B8: rtol=0 lon check, flipped/360 canon, float64, dup dates, CLI."""
    dates = pd.date_range('2020-01-01', '2020-01-02', freq='1D')
    lats = np.array([-10.0, 0.0, 10.0], dtype=np.float64)
    lons_ref = np.array([-179.0, 0.0, 179.0], dtype=np.float64)
    ref_vals = np.full((2, 3, 3), 1e7, dtype=np.float64)
    ref_zarr = _write_synthetic_cpc_zarr(
        tmp_path / 'ref_f64.zarr',
        dates,
        lats=lats,
        lons=lons_ref,
        values=ref_vals,
    )

    # 1) 1e-3 longitude shift at 179 deg must fail (rtol=0.0, atol=1e-5).
    lons_shifted = np.array([-179.0, 0.0, 179.001], dtype=np.float64)
    shift_zarr = _write_synthetic_cpc_zarr(
        tmp_path / 'shift.zarr',
        dates,
        lats=lats,
        lons=lons_shifted,
        values=ref_vals,
    )
    with pytest.raises(ValueError, match='Longitude mismatch persists'):
        grid_bench.compare_gridded_archives(
            product='CPC',
            rebuilt_zarr=str(shift_zarr),
            reference_zarr=str(ref_zarr),
            start_date='2020-01-01',
            end_date='2020-01-02',
        )

    # 2) Flipped latitudes + [0, 360) longitudes + float64 1e-4 perturbation +
    # tz-aware ISO date strings.
    lons_360 = np.array([0.0, 179.0, 181.0], dtype=np.float64)
    # Map reference columns (-179, 0, 179) -> (0, 179, 181) and flip lat.
    reb_vals = np.empty_like(ref_vals)
    for idx_t in range(2):
        # Assign distinct values per (lat, lon) plus 1e-4 to prove alignment.
        base = ref_vals[idx_t] + np.arange(9, dtype=np.float64).reshape(3, 3)
        ref_vals[idx_t] = base
        # Reorder lon columns: (-179, 0, 179) -> (0, 179, 181).
        reb_vals[idx_t] = base[::-1, [1, 2, 0]] + 1e-4
    ref_zarr = _write_synthetic_cpc_zarr(
        tmp_path / 'ref_f64_2.zarr',
        dates,
        lats=lats,
        lons=lons_ref,
        values=ref_vals,
    )
    reb_zarr = _write_synthetic_cpc_zarr(
        tmp_path / 'reb_flipped_360.zarr',
        dates,
        lats=lats[::-1],
        lons=lons_360,
        values=reb_vals,
    )
    summary_df, _ = grid_bench.compare_gridded_archives(
        product='CPC',
        rebuilt_zarr=str(reb_zarr),
        reference_zarr=str(ref_zarr),
        start_date='2020-01-01T00:00:00Z',
        end_date='2020-01-02T00:00:00+00:00',
    )
    row = summary_df.iloc[0]
    assert bool(row['lat_exact_match']) is False
    assert bool(row['lon_exact_match']) is False
    assert np.isclose(row['mae'], 1e-4, atol=1e-7)

    # 3) Duplicate floored dates rejected.
    dup_dates = pd.DatetimeIndex(['2020-01-01T00:00', '2020-01-01T12:00'])
    dup_zarr = _write_synthetic_cpc_zarr(
        tmp_path / 'dup_dates.zarr',
        dup_dates,
        lats=lats,
        lons=lons_ref,
        values=ref_vals,
    )
    with pytest.raises(ValueError, match='duplicate floored dates'):
        grid_bench.compare_gridded_archives(
            product='CPC',
            rebuilt_zarr=str(dup_zarr),
            reference_zarr=str(ref_zarr),
            start_date='2020-01-01',
            end_date='2020-01-02',
        )

    # 4) CLI parser.error exits (SystemExit(2)).
    for cli_fn, argv in (
        (
            grid_bench.main,
            [
                '--product',
                'CPC',
                '--start-date',
                '2020-01-05',
                '--end-date',
                '2020-01-01',
                '--reference-zarr',
                str(ref_zarr),
                '--output-dir',
                str(tmp_path / 'cli_out1'),
            ],
        ),
        (
            grid_bench.main,
            [
                '--product',
                'IMERG',
                '--start-date',
                '2020-01-01',
                '--end-date',
                '2020-01-02',
                '--imerg-source',
                'local',
                '--reference-zarr',
                str(ref_zarr),
                '--output-dir',
                str(tmp_path / 'cli_out2'),
            ],
        ),
        (
            ts_bench.main,
            [
                '--dataset',
                str(tmp_path / 'd.parquet'),
                '--canonical-dir',
                str(tmp_path / 'canon'),
                '--archive-store',
                'INVALID_NO_EQUALS',
                '--date-windows',
                '2020-01-01:2020-01-02',
                '--output-dir',
                str(tmp_path / 'cli_out3'),
            ],
        ),
    ):
        with pytest.raises(SystemExit) as exc_info:
            cli_fn(argv)
        assert exc_info.value.code == 2


def test_store_uri_ssrf_whitespace_overlap_and_gcp_project_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Safety B5 + SWE 2 I4: SSRF, whitespace, overlap, and GCS save guard."""
    bad_uris = (
        'http://169.254.169.254/latest/meta-data',
        'simplecache::gs://bucket/archive.zarr',
        'memory://inmem.zarr',
    )
    valid_ref = str(tmp_path / 'ref.zarr')
    valid_reb = str(tmp_path / 'reb.zarr')

    # Gridded archive SSRF rejections (compare, run, and CLI).
    for bad in bad_uris:
        with pytest.raises(ValueError, match=r'Unsupported|Chained'):
            grid_bench.compare_gridded_archives(
                product='CPC',
                rebuilt_zarr=bad,
                reference_zarr=valid_ref,
                start_date='2020-01-01',
                end_date='2020-01-02',
            )
        with pytest.raises(ValueError, match=r'Unsupported|Chained'):
            grid_bench.compare_gridded_archives(
                product='CPC',
                rebuilt_zarr=valid_reb,
                reference_zarr=bad,
                start_date='2020-01-01',
                end_date='2020-01-02',
            )
        with pytest.raises(ValueError, match=r'Unsupported|Chained'):
            grid_bench.run_gridded_archive_benchmark(
                product='CPC',
                start_date='2020-01-01',
                end_date='2020-01-02',
                reference_zarr=bad,
                output_dir=str(tmp_path / 'out_bad'),
            )
        with pytest.raises(SystemExit) as exc_info:
            grid_bench.main(
                [
                    '--product',
                    'CPC',
                    '--start-date',
                    '2020-01-01',
                    '--end-date',
                    '2020-01-02',
                    '--reference-zarr',
                    valid_ref,
                    '--rebuilt-zarr',
                    bad,
                    '--output-dir',
                    str(tmp_path / 'out_cli_bad'),
                ]
            )
        assert exc_info.value.code == 2

    # Whitespace-only --rebuilt-zarr and --save-reconstructed-zarr rejected.
    with pytest.raises(ValueError, match='non-empty'):
        grid_bench.run_gridded_archive_benchmark(
            product='CPC',
            start_date='2020-01-01',
            end_date='2020-01-02',
            reference_zarr=valid_ref,
            rebuilt_zarr='   ',
            output_dir=str(tmp_path / 'out_ws'),
        )
    with pytest.raises(SystemExit) as exc_info:
        grid_bench.main(
            [
                '--product',
                'CPC',
                '--start-date',
                '2020-01-01',
                '--end-date',
                '2020-01-02',
                '--reference-zarr',
                valid_ref,
                '--rebuilt-zarr',
                '   ',
                '--output-dir',
                str(tmp_path / 'out_ws_cli'),
            ]
        )
    assert exc_info.value.code == 2

    # gs:// vs gcs:// / GS:// and parent/child self-overwrite rejections.
    overlap_pairs = (
        ('gs://my-bucket/dir/cpc.zarr', 'gcs://my-bucket/dir/cpc.zarr'),
        ('gs://my-bucket/dir/cpc.zarr', 'GS://my-bucket/dir/cpc.zarr'),
        ('gs://my-bucket/dir', 'gs://my-bucket/dir/cpc.zarr'),
        ('gs://my-bucket/dir/cpc.zarr', 'gs://my-bucket/dir'),
        (str(tmp_path / 'parent'), str(tmp_path / 'parent' / 'child.zarr')),
        (str(tmp_path / 'parent' / 'child.zarr'), str(tmp_path / 'parent')),
    )
    for loc_a, loc_b in overlap_pairs:
        with pytest.raises(ValueError, match='Refusing to overwrite'):
            grid_bench.run_gridded_archive_benchmark(
                product='CPC',
                start_date='2020-01-01',
                end_date='2020-01-02',
                reference_zarr=loc_a,
                rebuilt_zarr=loc_b,
                output_dir=str(tmp_path / 'out_ov_g'),
            )
        with pytest.raises(ValueError, match='Refusing to overwrite'):
            ts_bench.run_timeseries_benchmark(
                dataset_path=str(tmp_path / 'd.parquet'),
                canonical_dir=loc_a,
                archive_stores={'CPC': valid_ref},
                date_windows=['2020-01-01:2020-01-02'],
                save_reconstructed_zarr=loc_b,
                output_dir=str(tmp_path / 'out_ov_ts'),
            )

    # Timeseries SSRF & whitespace-only save_reconstructed_zarr rejections.
    for bad in (*bad_uris, 'local:///etc/hosts'):
        for kw in (
            {'canonical_dir': bad, 'archive_stores': {'CPC': valid_ref}},
            {'canonical_dir': valid_ref, 'archive_stores': {'CPC': bad}},
            {
                'canonical_dir': valid_ref,
                'archive_stores': {'CPC': valid_reb},
                'save_reconstructed_zarr': bad,
            },
        ):
            with pytest.raises(ValueError, match=r'Unsupported|Chained'):
                ts_bench.run_timeseries_benchmark(
                    dataset_path=str(tmp_path / 'd.parquet'),
                    date_windows=['2020-01-01:2020-01-02'],
                    output_dir=str(tmp_path / 'out_ts_bad'),
                    **kw,
                )
    with pytest.raises(ValueError, match='non-empty'):
        ts_bench.run_timeseries_benchmark(
            dataset_path=str(tmp_path / 'd.parquet'),
            canonical_dir=valid_ref,
            archive_stores={'CPC': valid_reb},
            date_windows=['2020-01-01:2020-01-02'],
            save_reconstructed_zarr='   ',
            output_dir=str(tmp_path / 'out_ts_ws'),
        )
    with pytest.raises(SystemExit) as exc_info:
        ts_bench.main(
            [
                '--dataset',
                str(tmp_path / 'd.parquet'),
                '--canonical-dir',
                valid_ref,
                '--archive-store',
                f'CPC={bad_uris[0]}',
                '--date-windows',
                '2020-01-01:2020-01-02',
                '--output-dir',
                str(tmp_path / 'out_ts_cli'),
            ]
        )
    assert exc_info.value.code == 2

    # configure_gcp_project called when ONLY save_reconstructed_zarr is gs://.
    gcp_calls: list[str | None] = []
    monkeypatch.setattr(
        ts_bench,
        'configure_gcp_project',
        lambda proj=None: gcp_calls.append(proj) or proj,
    )

    def _stop_after_gcp(*_a: object, **_kw: object) -> gpd.GeoDataFrame:
        raise RuntimeError('reached_dataset_load')

    monkeypatch.setattr(ts_bench, 'load_benchmark_dataset', _stop_after_gcp)
    with pytest.raises(RuntimeError, match='reached_dataset_load'):
        ts_bench.run_timeseries_benchmark(
            dataset_path=str(tmp_path / 'd.parquet'),
            canonical_dir=valid_ref,
            archive_stores={'CPC': valid_reb},
            date_windows=['2020-01-01:2020-01-02'],
            save_reconstructed_zarr='gs://my-bucket/reconstructed',
            output_dir=str(tmp_path / 'out_gcp_only'),
            project='my-gcp-project',
        )
    assert gcp_calls == ['my-gcp-project']

    # file:// URIs decode to local paths cleanly in _validate_benchmark_request.
    canon_dir = tmp_path / 'canon_file_uri'
    arch_zarr = tmp_path / 'arch_file_uri.zarr'
    save_dir = tmp_path / 'save_file_uri'
    res_can, res_stores, res_prods, res_save = (
        ts_bench._validate_benchmark_request(  # noqa: SLF001
            canon_dir.as_uri(),
            str(tmp_path / 'out_file_uri'),
            {'CPC': arch_zarr.as_uri()},
            None,
            save_reconstructed_zarr=save_dir.as_uri(),
        )
    )
    assert res_can == str(canon_dir)
    assert res_stores == {'CPC': str(arch_zarr)}
    assert res_prods == ['CPC']
    assert res_save == str(save_dir)


def test_aggregate_daily_metrics_small_std_and_mixed_scale_covariance(
    tmp_path: Path,
) -> None:
    """SWE 2 I1: Small-std parity and tiny-sx + large-sy within-day cov."""
    # 1) Small-std (sx = sy = 1e-10) exact pearson_r parity.
    rng = np.random.default_rng(123)
    raw_x = rng.normal(size=(2, 4, 5))
    raw_y = 0.8 * raw_x + 0.6 * rng.normal(size=(2, 4, 5))
    reb_small = ((raw_x - np.mean(raw_x)) / np.std(raw_x)) * 1e-10
    ref_small = ((raw_y - np.mean(raw_y)) / np.std(raw_y)) * 1e-10

    full_small = grid_bench._compute_grid_comparison_metrics(  # noqa: SLF001
        reb_small, ref_small
    )
    daily_small: list[dict[str, Any]] = []
    cov_sums_small: list[float] = []
    max_val_small = 0.0
    sampler_small = grid_bench._BoundedErrorSampler()  # noqa: SLF001
    for day_idx in range(2):
        dm, abs_err, cov_s, d_max = grid_bench._compute_day_comparison(  # noqa: SLF001
            reb_small[day_idx], ref_small[day_idx]
        )
        sampler_small.add(abs_err)
        daily_small.append(dm)
        cov_sums_small.append(cov_s)
        max_val_small = max(max_val_small, d_max)

    agg_exact = grid_bench._aggregate_daily_metrics(  # noqa: SLF001
        daily_small,
        sampler_small,
        daily_cov_sums=cov_sums_small,
        max_abs_val=max_val_small,
    )
    agg_fallback = grid_bench._aggregate_daily_metrics(  # noqa: SLF001
        daily_small, sampler_small
    )
    expected_r = float(np.corrcoef(reb_small.ravel(), ref_small.ravel())[0, 1])
    assert math.isfinite(agg_exact['pearson_r'])
    assert np.isclose(agg_exact['pearson_r'], expected_r, atol=1e-12)
    assert np.isclose(
        agg_exact['pearson_r'], full_small['pearson_r'], atol=1e-12
    )
    assert np.isclose(agg_fallback['pearson_r'], expected_r, atol=1e-12)

    # 2) Tiny within-day sx_d = 5e-13 + large sy_d = 5e5 on Day 0 (where
    # Day 0 pearson_r is NaN) pooled with Day 1 giving finite pooled pearson_r.
    sign_pat = np.array([[-1.0, 1.0], [1.0, -1.0]], dtype=np.float64)
    reb_3d = np.stack([5e-13 * sign_pat, 2e-6 * sign_pat], axis=0)
    ref_3d = np.stack([5e5 * sign_pat, np.zeros((2, 2), dtype=np.float64)])
    full_mix = grid_bench._compute_grid_comparison_metrics(  # noqa: SLF001
        reb_3d, ref_3d
    )
    dates = pd.date_range('2020-01-01', '2020-01-02', freq='1D')
    lats = np.array([10.0, 11.0], dtype=np.float64)
    lons = np.array([20.0, 21.0], dtype=np.float64)
    reb_zarr = _write_synthetic_cpc_zarr(
        tmp_path / 'mix_reb.zarr', dates, lats=lats, lons=lons, values=reb_3d
    )
    ref_zarr = _write_synthetic_cpc_zarr(
        tmp_path / 'mix_ref.zarr', dates, lats=lats, lons=lons, values=ref_3d
    )
    summary_df, daily_df = grid_bench.compare_gridded_archives(
        product='CPC',
        rebuilt_zarr=str(reb_zarr),
        reference_zarr=str(ref_zarr),
        start_date='2020-01-01',
        end_date='2020-01-02',
    )
    assert math.isnan(daily_df.iloc[0]['pearson_r'])
    pooled_r = float(summary_df.iloc[0]['pearson_r'])
    assert pooled_r > 2e-7
    assert np.isclose(pooled_r, full_mix['pearson_r'], rtol=1e-12, atol=1e-15)


def test_bounded_error_sampler_reservoir_transition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shortening 2 I2 + Formal #3: Exact -> Algorithm-R reservoir mode."""
    monkeypatch.setattr(grid_bench, '_MAX_EXACT_PERCENTILE_CELLS', 50)
    monkeypatch.setattr(grid_bench, '_RESERVOIR_SIZE', 20)

    sampler = grid_bench._BoundedErrorSampler()  # noqa: SLF001
    empty_pcts = sampler.percentiles()
    assert all(math.isnan(v) for v in empty_pcts.values())

    # Exact mode while total seen <= 50.
    first_chunk = np.linspace(0.0, 30.0, 30, dtype=np.float64)
    sampler.add(first_chunk)
    assert sampler._chunks is not None  # noqa: SLF001
    exact_pcts = sampler.percentiles()
    for key, q in zip(
        grid_bench._PCT_KEYS,  # noqa: SLF001
        grid_bench._PERCENTILE_QS,  # noqa: SLF001
        strict=True,
    ):
        assert np.isclose(exact_pcts[key], float(np.percentile(first_chunk, q)))

    # Transition past 50 into Algorithm-R reservoir of size 20.
    rng = np.random.default_rng(7)
    stream = rng.uniform(0.0, 100.0, size=1000)
    for idx in range(0, len(stream), 35):
        sampler.add(stream[idx : idx + 35])
    assert sampler._chunks is None  # noqa: SLF001
    assert sampler._res is not None  # noqa: SLF001
    assert sampler._res.shape == (20,)  # noqa: SLF001
    assert sampler._seen == 30 + len(stream)  # noqa: SLF001

    res_pcts = sampler.percentiles()
    vals = [res_pcts[k] for k in grid_bench._PCT_KEYS]  # noqa: SLF001
    assert all(math.isfinite(v) and 0.0 <= v <= 100.0 for v in vals)
    assert vals == sorted(vals)
    assert abs(res_pcts['p50_abs_err'] - 50.0) < 25.0


def test_compare_gridded_archives_float32_imerg_360_canonicalization(
    tmp_path: Path,
) -> None:
    """SWE 2 I2: float32 0.1 deg [0, 360) IMERG matches; 1e-3 shift fails."""
    dates = pd.date_range('2024-01-01', '2024-01-01', freq='1D')
    lats = IMERG_LATS[:4].astype(np.float32)
    lons_360 = np.linspace(0.05, 359.95, 3600, dtype=np.float32)

    rng = np.random.default_rng(99)
    ref_vals = rng.uniform(0.0, 20.0, size=(1, len(lats), 3600)).astype(
        np.float32
    )
    # Permute [-179.95..179.95] -> [0.05..359.95]: east half first, then west.
    reb_vals = np.concatenate(
        [ref_vals[:, :, 1800:], ref_vals[:, :, :1800]], axis=2
    )

    ref_zarr = _write_synthetic_cpc_zarr(
        tmp_path / 'imerg_ref_180.zarr',
        dates,
        lats=lats,
        lons=IMERG_LONS.astype(np.float32),
        values=ref_vals,
        var_name=IMERG_VARIABLE,
    )
    reb_zarr = _write_synthetic_cpc_zarr(
        tmp_path / 'imerg_reb_360.zarr',
        dates,
        lats=lats,
        lons=lons_360,
        values=reb_vals,
        var_name=IMERG_VARIABLE,
    )
    summary_df, _ = grid_bench.compare_gridded_archives(
        product='IMERG',
        rebuilt_zarr=str(reb_zarr),
        reference_zarr=str(ref_zarr),
        start_date='2024-01-01',
        end_date='2024-01-01',
    )
    row = summary_df.iloc[0]
    assert bool(row['lon_exact_match']) is False
    assert np.isclose(row['mae'], 0.0)
    assert np.isclose(row['max_abs_err'], 0.0)
    assert int(row['rebuilt_only_nan_count']) == 0

    # A 1e-3 longitude shift must still be rejected.
    lons_shifted = (IMERG_LONS + 1e-3).astype(np.float32)
    shifted_zarr = _write_synthetic_cpc_zarr(
        tmp_path / 'imerg_shifted.zarr',
        dates,
        lats=lats,
        lons=lons_shifted,
        values=ref_vals,
        var_name=IMERG_VARIABLE,
    )
    with pytest.raises(ValueError, match='Longitude mismatch persists'):
        grid_bench.compare_gridded_archives(
            product='IMERG',
            rebuilt_zarr=str(shifted_zarr),
            reference_zarr=str(ref_zarr),
            start_date='2024-01-01',
            end_date='2024-01-01',
        )


def test_align_canonical_slice_rejects_duplicate_floored_dates() -> None:
    """SWE 2 Minor #3: Reject duplicate floored dates in canonical store."""
    dup_dates = pd.DatetimeIndex(['2020-06-01T00:00', '2020-06-01T12:00'])
    ds_dup = xr.Dataset(
        data_vars={
            'cpc_precipitation': (
                ['basin', 'date'],
                np.ones((1, 2), dtype=np.float32),
            )
        },
        coords={'basin': ['b1'], 'date': dup_dates.to_numpy()},
    )
    with pytest.raises(ValueError, match='duplicate floored dates'):
        ts_bench._align_canonical_slice(  # noqa: SLF001
            ds_dup,
            {'b1': 'b1'},
            ['b1'],
            pd.date_range('2020-06-01', '2020-06-01', freq='1D'),
            is_forecast=False,
        )


def test_compute_per_basin_nse_kge_edge_cases() -> None:
    """Vectorized per-basin NSE/KGE preserves NaN, inf, and constant rules."""
    ext = np.array(
        [
            [1.0, 2.0, 3.0, np.nan],  # exact match with NaN
            [5.0, np.inf, 5.0, 5.0],  # constant match with inf
            [6.0, 6.0, 6.0, 6.0],  # constant mismatch
            [2.0, 2.0, 2.0, 2.0],  # constant ext, varying can
            [-1.0, 0.0, 1.0, 0.0],  # zero-mean can -> KGE undefined
            [1.0, np.nan, np.nan, np.nan],  # < 2 valid points
            [2.0, 4.0, 6.0, 8.0],  # scaled 2x of can
        ],
        dtype=np.float64,
    )
    can = np.array(
        [
            [1.0, 2.0, 3.0, 99.0],
            [5.0, 5.0, 5.0, 5.0],
            [5.0, 5.0, 5.0, 5.0],
            [1.0, 2.0, 3.0, 2.0],
            [-1.0, 0.0, 1.0, 0.0],
            [1.0, 2.0, 3.0, 4.0],
            [1.0, 2.0, 3.0, 4.0],
        ],
        dtype=np.float64,
    )
    r_arr, nse, kge = ts_bench.compute_per_basin_nse_kge(ext, can)
    assert np.allclose([r_arr[0], nse[0], kge[0]], 1.0)
    assert np.allclose([r_arr[1], nse[1], kge[1]], 1.0)
    assert all(np.isnan(v) for v in (r_arr[2], nse[2], kge[2]))
    assert np.isnan(r_arr[3])
    assert np.isclose(nse[3], 0.0)
    assert np.isnan(kge[3])
    assert np.isclose(r_arr[4], 1.0)
    assert np.isclose(nse[4], 1.0)
    assert np.isnan(kge[4])
    assert all(np.isnan(v) for v in (r_arr[5], nse[5], kge[5]))
    assert np.isclose(r_arr[6], 1.0)
    assert np.isclose(kge[6], 1.0 - np.sqrt(2.0))

    empty_r, empty_nse, empty_kge = ts_bench.compute_per_basin_nse_kge(
        np.empty((0, 3)), np.empty((0, 3))
    )
    assert empty_r.shape == empty_nse.shape == empty_kge.shape == (0,)
