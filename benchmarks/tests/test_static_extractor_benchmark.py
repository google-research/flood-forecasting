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

"""Unit tests for ``benchmarks.static_extractor``."""

from __future__ import annotations

import importlib
import math
import os
from typing import TYPE_CHECKING

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from benchmarks import static_extractor as se_bench
from openhydronet.multimet.static_extractor import ATTRIBUTE_DEFINITIONS
from openhydronet.multimet.static_extractor.schema import (
    ATTRIBUTE_REGISTRY,
    SOURCE_ERA5_CLIMATE,
)

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit


@pytest.fixture
def synthetic_hydroatlas_layer(tmp_path: Path) -> Path:
    """Create a synthetic shapefile mimicking BasinATLAS Level 12 sub-basins."""
    polys = [
        box(-100.0, 40.0, -99.5, 40.5),
        box(-99.5, 40.0, -99.0, 40.5),
    ]
    data: dict[str, list[float | int]] = {
        'HYBAS_ID': [101, 102],
        'NEXT_DOWN': [102, 0],
        'SUB_AREA': [2500.0, 2500.0],
        'UP_AREA': [2500.0, 5000.0],
        'ele_mt_sav': [1.0, 3.0],
        'slp_dg_sav': [10.0, 30.0],
        'pre_mm_syr': [800.0, 1200.0],
        'tmp_dc_syr': [100.0, 200.0],
        'ari_ix_sav': [50.0, 150.0],
        'cly_pc_sav': [20.0, 40.0],
        'snd_pc_sav': [50.0, 30.0],
        'slt_pc_sav': [30.0, 30.0],
        'for_pc_sse': [60.0, 20.0],
        'crp_pc_sse': [10.0, 50.0],
        'urb_pc_sse': [5.0, 15.0],
        'gwt_cm_sav': [100.0, 300.0],
        'swc_pc_syr': [40.0, 60.0],
        'inu_pc_smx': [2.0, 8.0],
        'glc_cl_smj': [12, 16],
        'clz_cl_smj': [5, 5],
        'lit_cl_smj': [1, 3],
        'dis_m3_pyr': [15.0, 45.0],
        'run_mm_syr': [300.0, 500.0],
    }
    assert 'ele_mt_sav' in ATTRIBUTE_DEFINITIONS

    gdf = gpd.GeoDataFrame(data, geometry=polys, crs='EPSG:4326')
    shp_path = tmp_path / 'synthetic_basinatlas.shp'
    gdf.to_file(shp_path)
    return shp_path


def test_benchmark_module_runs_end_to_end_and_reports_unconditional_metrics(
    synthetic_hydroatlas_layer: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify static_extractor computes conditional/unconditional metrics."""
    basin_poly_1 = box(-100.0, 40.0, -99.5, 40.5)
    basin_poly_2 = box(-99.75, 40.0, -99.25, 40.5)
    df = pd.DataFrame(
        {
            'gauge_id': [
                'bench_ok_1',
                'bench_ok_2',
                'bench_none_geom',
                'bench_out_of_cov',
            ],
            'dataset': ['camels', 'camels', 'camels', 'camels'],
            'size_tier': ['2_small', '2_small', '2_small', '2_small'],
            'country': ['USA', 'USA', 'USA', 'USA'],
            'ref_area_km2': [2500.0, 2500.0, 2500.0, 2500.0],
            'geometry_wkt': [basin_poly_1.wkt, basin_poly_2.wkt, None, None],
            'delineation_status': [
                'SUCCESS',
                'SUCCESS',
                'AREA_HINT_FAILURE',
                'OUT_OF_COVERAGE: latitude >= 60',
            ],
            'ref_ele_mt_sav': [1.0, 2.0, 2.0, 2.0],
            'ref_clz_cl_smj': [5.0, 5.0, 5.0, 5.0],
        }
    )
    dataset_parquet = tmp_path / 'bench.parquet'
    df.to_parquet(dataset_parquet)

    out_dir = tmp_path / 'bench_results'
    attr_metrics_df, basin_metrics_df = se_bench.run_benchmark(
        dataset_path=str(dataset_parquet),
        gdb_path=str(synthetic_hydroatlas_layer),
        era5_source='none',
        workers=1,
        output_dir=str(out_dir),
    )
    assert (out_dir / 'benchmark_attribute_metrics.csv').exists()
    assert (out_dir / 'benchmark_basin_metrics.csv').exists()
    assert (out_dir / 'benchmark_report.md').exists()
    assert len(basin_metrics_df) == 4

    ele_row = attr_metrics_df[
        attr_metrics_df['attribute'] == 'ele_mt_sav'
    ].iloc[0]
    assert int(ele_row['n']) == 2
    assert int(ele_row['pred_nan_when_ref_valid']) == 1
    assert np.isclose(ele_row['mae'], 0.0, atol=1e-4)
    assert np.isclose(
        ele_row['unconditional_within_1pct_pct'],
        100.0 * 2.0 / 3.0,
        atol=1e-2,
    )

    clz_row = attr_metrics_df[
        attr_metrics_df['attribute'] == 'clz_cl_smj'
    ].iloc[0]
    assert np.isclose(clz_row['accuracy_pct'], 100.0)
    assert np.isclose(
        clz_row['unconditional_accuracy_pct'], 100.0 * 2.0 / 3.0, atol=1e-2
    )

    captured = capsys.readouterr().out
    assert 'In-Coverage Success Rate' in captured
    assert 'Unconditional Acc % (NaN=wrong)' in captured


def test_compute_continuous_and_categorical_penalizes_missing() -> None:
    """Verify continuous and categorical metrics penalize NaN predictions."""
    y_true = np.array([100.0, 200.0, 300.0, 400.0])
    y_pred = np.array([100.0, 200.0, 300.0, np.nan])
    cont = se_bench.compute_continuous_metrics(y_true, y_pred)
    assert cont['n'] == 3
    assert cont['pred_nan_when_ref_valid'] == 1
    assert np.isclose(cont['pearson_r'], 1.0)
    assert np.isclose(cont['penalized_pearson_r'], 0.75)
    assert np.isclose(cont['unconditional_within_1pct_pct'], 75.0)

    cat = se_bench.compute_categorical_metrics(
        np.array([1.0, 2.0, 1.0, 2.0]),
        np.array([1.0, 2.0, 1.0, np.nan]),
    )
    assert cat['n'] == 3
    assert cat['pred_nan_when_ref_valid'] == 1
    assert np.isclose(cat['accuracy_pct'], 100.0)
    assert np.isclose(cat['unconditional_accuracy_pct'], 75.0)


def test_constant_reference_continuous_attribute_not_penalized_to_zero() -> (
    None
):
    """Exact matches on constant attributes must not receive penalized_r=0."""
    y_true = np.array([5.0, 5.0, 5.0, 5.0])
    exact = se_bench.compute_continuous_metrics(
        y_true, np.array([5.0, 5.0, 5.0, 5.0])
    )
    assert np.isclose(exact['pearson_r'], 1.0)
    assert np.isclose(exact['penalized_pearson_r'], 1.0)
    assert np.isclose(exact['r2'], 1.0)
    assert np.isclose(exact['mae'], 0.0)

    partial = se_bench.compute_continuous_metrics(
        y_true, np.array([5.0, 5.0, 5.0, np.nan])
    )
    assert np.isclose(partial['pearson_r'], 1.0)
    assert np.isclose(partial['penalized_pearson_r'], 0.75)

    mismatch = se_bench.compute_continuous_metrics(
        y_true, np.array([9.0, 9.0, 9.0, 9.0])
    )
    assert np.isnan(mismatch['pearson_r'])
    assert np.isclose(mismatch['penalized_pearson_r'], 0.0)


def test_compute_continuous_metrics_edge_cases() -> None:
    """Verify n==1, +/-inf masking, scale-invariance, and negative r penalty."""
    single = se_bench.compute_continuous_metrics(
        np.array([42.0]), np.array([42.0])
    )
    assert single['n'] == 1
    assert np.isclose(single['mae'], 0.0)
    assert np.isclose(single['unconditional_within_1pct_pct'], 100.0)
    assert math.isnan(single['pearson_r'])
    assert math.isnan(single['penalized_pearson_r'])

    with_inf = se_bench.compute_continuous_metrics(
        np.array([1.0, 2.0, np.inf, 4.0]),
        np.array([1.0, 2.0, 3.0, -np.inf]),
    )
    assert with_inf['n'] == 2
    assert with_inf['ref_nan_count'] == 1
    assert with_inf['pred_nan_when_ref_valid'] == 1
    assert np.isclose(with_inf['mae'], 0.0)
    assert np.isclose(with_inf['pearson_r'], 1.0)

    # Scale-invariant constant detection at tiny magnitude (1e-15).
    tiny_exact = se_bench.compute_continuous_metrics(
        np.array([1e-15, 1e-15, 1e-15]), np.array([1e-15, 1e-15, 1e-15])
    )
    assert np.isclose(tiny_exact['pearson_r'], 1.0)
    assert np.isclose(tiny_exact['r2'], 1.0)

    tiny_mismatch = se_bench.compute_continuous_metrics(
        np.array([1e-15, 1e-15, 1e-15]), np.array([2e-15, 2e-15, 2e-15])
    )
    assert math.isnan(tiny_mismatch['pearson_r'])
    assert np.isclose(tiny_mismatch['penalized_pearson_r'], 0.0)

    tiny_linear = se_bench.compute_continuous_metrics(
        np.array([1e-15, 2e-15, 3e-15]), np.array([1e-15, 2e-15, 3e-15])
    )
    assert np.isclose(tiny_linear['pearson_r'], 1.0)

    # Missingness must never move negative Pearson r upward toward 0.
    neg_r = se_bench.compute_continuous_metrics(
        np.array([1.0, 2.0, 3.0, 4.0]), np.array([3.0, 2.0, 1.0, np.nan])
    )
    assert np.isclose(neg_r['pearson_r'], -1.0)
    assert np.isclose(neg_r['penalized_pearson_r'], -1.0)


def test_hydrosheds_latitude_bounds_asymmetric() -> None:
    """Verify HydroSHEDS latitude bounds are [-56.0, 60.0], not abs(lat)<60."""
    assert se_bench._is_in_hydrosheds_lat_bounds(-56.0)  # noqa: SLF001
    assert se_bench._is_in_hydrosheds_lat_bounds(60.0)  # noqa: SLF001
    assert not se_bench._is_in_hydrosheds_lat_bounds(-56.1)  # noqa: SLF001
    assert not se_bench._is_in_hydrosheds_lat_bounds(-58.0)  # noqa: SLF001
    assert not se_bench._is_in_hydrosheds_lat_bounds(60.1)  # noqa: SLF001


def test_missing_geometry_status_handles_na_and_lat_bounds_precedence() -> None:
    """B8: NaN/pd.NA status produces no 'nan'/TypeError; lat bounds win."""
    classify = se_bench._classify_missing_geometry_status  # noqa: SLF001
    assert (
        classify({'delineation_status': np.nan, 'latitude': 45.0})
        == 'MISSING_GEOMETRY'
    )
    assert (
        classify({'delineation_status': pd.NA, 'latitude': 45.0})
        == 'MISSING_GEOMETRY'
    )
    assert classify(
        {
            'delineation_status': 'DELINEATION_FAILURE: no channel',
            'latitude': 65.0,
        }
    ).startswith('OUT_OF_COVERAGE')
    assert classify(
        {
            'delineation_status': 'DELINEATION_FAILURE: no channel',
            'latitude': -57.0,
        }
    ).startswith('OUT_OF_COVERAGE')
    assert (
        classify(
            {
                'delineation_status': 'OUT_OF_COVERAGE: arctic',
                'latitude': 45.0,
            }
        )
        == 'OUT_OF_COVERAGE: arctic'
    )


def test_ref_na_values_and_all_nan_ref_column_not_penalized_to_zero() -> None:
    """None/pd.NA ref values work cleanly; all-NaN ref is not penalized to 0."""
    df = pd.DataFrame(
        {
            'gauge_id': ['g1', 'g2', 'g3'],
            'ref_ele_mt_sav': pd.Series([10.0, None, pd.NA], dtype='object'),
            'ref_slp_dg_sav': pd.Series([None, pd.NA, np.nan], dtype='object'),
            'ref_clz_cl_smj': pd.Series([5, pd.NA, None], dtype='object'),
        }
    )
    results = [
        {
            'gauge_id': 'g1',
            'dataset': 'camels',
            'size_tier': '2_small',
            'abs_area_err_pct': 0.0,
            'elapsed_sec': 0.1,
            'status': 'SUCCESS',
            'extracted_attrs': {
                'ele_mt_sav': 10.0,
                'slp_dg_sav': 20.0,
                'clz_cl_smj': 5.0,
            },
        },
        {
            'gauge_id': 'g2',
            'dataset': 'camels',
            'size_tier': '2_small',
            'abs_area_err_pct': 0.0,
            'elapsed_sec': 0.1,
            'status': 'SUCCESS',
            'extracted_attrs': {
                'ele_mt_sav': 15.0,
                'slp_dg_sav': 25.0,
                'clz_cl_smj': 5.0,
            },
        },
        {
            'gauge_id': 'g3',
            'dataset': 'camels',
            'size_tier': '2_small',
            'abs_area_err_pct': 0.0,
            'elapsed_sec': 0.1,
            'status': 'SUCCESS',
            'extracted_attrs': {
                'ele_mt_sav': 20.0,
                'slp_dg_sav': 30.0,
                'clz_cl_smj': 5.0,
            },
        },
    ]
    attr_df, attr_names = se_bench._aggregate_attribute_metrics(  # noqa: SLF001
        df, results, era5_source='none'
    )
    basin_df = pd.DataFrame(
        [
            {k: v for k, v in r.items() if k != 'extracted_attrs'}
            for r in results
        ]
    )
    basin_df = se_bench._attach_basin_error_summaries(  # noqa: SLF001
        df, results, basin_df, attr_names
    )
    assert np.isclose(basin_df.loc[0, 'median_attr_rel_err_pct'], 0.0)
    assert math.isnan(basin_df.loc[1, 'median_attr_rel_err_pct'])
    assert np.isclose(basin_df.loc[0, 'categorical_acc_pct'], 100.0)

    ele_row = attr_df.loc[attr_df['attribute'] == 'ele_mt_sav'].iloc[0]
    assert int(ele_row['ref_nan_count']) == 2
    assert int(ele_row['n']) == 1

    slp_row = attr_df.loc[attr_df['attribute'] == 'slp_dg_sav'].iloc[0]
    assert int(slp_row['ref_nan_count']) == 3
    assert int(slp_row['n']) == 0
    assert math.isnan(slp_row['penalized_pearson_r'])
    assert math.isnan(slp_row['unconditional_within_1pct_pct'])

    # All-NaN ref column must NOT drag Topography Penalized Mean r down to 0.0.
    cont_for_dom = attr_df[attr_df['type'] == 'continuous'].copy()
    cont_for_dom.loc[
        cont_for_dom['attribute'] == 'ele_mt_sav',
        ['pearson_r', 'penalized_pearson_r'],
    ] = [1.0, 1.0]
    dom_rows = se_bench._build_domain_rows(  # noqa: SLF001
        attr_df, cont_for_dom
    )
    topo_row = next(r for r in dom_rows if r[0] == 'Topography')
    assert topo_row[3] == '1.0000'


def test_get_attribute_category_matches_registry_and_includes_other() -> None:
    """Verify category registry alignment and 'Other' domain table row."""
    for name in ('clz_cl_smj', 'cls_cl_smj', 'run_mm_syr'):
        assert se_bench.get_attribute_category(name) == 'Climate (HydroATLAS)'

    for name, defn in ATTRIBUTE_REGISTRY.items():
        expected = (
            'Caravan ERA5 Climate'
            if defn.source == SOURCE_ERA5_CLIMATE
            else se_bench._REGISTRY_CATEGORY_TO_DOMAIN.get(  # noqa: SLF001
                defn.category, 'Other'
            )
        )
        assert se_bench.get_attribute_category(name) == expected

    assert se_bench.get_attribute_category('custom_mystery_attr') == 'Other'

    base_row = {
        'attribute': 'ele_mt_sav',
        'category': 'Topography',
        'type': 'continuous',
        'pearson_r': 0.99,
        'penalized_pearson_r': 0.99,
        'med_rel_error_pct': 0.1,
        'max_rel_error_pct': 0.2,
        'max_abs_error': 1.0,
    }
    no_other_df = pd.DataFrame([base_row])
    doms_without = [
        r[0]
        for r in se_bench._build_domain_rows(  # noqa: SLF001
            no_other_df, no_other_df
        )
    ]
    assert 'Other' not in doms_without

    with_other_df = pd.DataFrame(
        [
            base_row,
            {
                **base_row,
                'attribute': 'custom_mystery_attr',
                'category': 'Other',
            },
        ]
    )
    doms_with = [
        r[0]
        for r in se_bench._build_domain_rows(  # noqa: SLF001
            with_other_df, with_other_df
        )
    ]
    assert 'Other' in doms_with


def test_import_has_no_env_side_effects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reloading benchmarks.static_extractor must not mutate OMP_NUM_THREADS."""
    monkeypatch.setenv('OMP_NUM_THREADS', 'sentinel-7')
    importlib.reload(se_bench)
    assert os.environ.get('OMP_NUM_THREADS') == 'sentinel-7'

    monkeypatch.delenv('OMP_NUM_THREADS', raising=False)
    importlib.reload(se_bench)
    assert 'OMP_NUM_THREADS' not in os.environ


def test_load_benchmark_parquet_supports_uri_gcs_and_rejects_ssrf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify file:// URI (Windows-safe), GCS existence, and SSRF guards."""
    pq_file = tmp_path / 'sample.parquet'
    pd.DataFrame({'gauge_id': ['g1'], 'val': [1.0]}).to_parquet(
        pq_file, index=False
    )

    df_loaded, label = se_bench._load_benchmark_parquet(  # noqa: SLF001
        pq_file.as_uri()
    )
    assert label == 'sample.parquet'
    assert list(df_loaded['gauge_id']) == ['g1']

    monkeypatch.setattr(se_bench, 'gcs_path_exists', lambda _uri: False)
    with pytest.raises(FileNotFoundError, match=r'gs://fake-bucket/missing'):
        se_bench._load_benchmark_parquet(  # noqa: SLF001
            'gs://fake-bucket/missing.parquet'
        )

    for bad_uri in (
        'http://169.254.169.254/latest/meta-data/',
        'local:///etc/hosts',
        'simplecache::gs://bucket/data.parquet',
        'file://evil/share/bench.parquet',
    ):
        with pytest.raises(ValueError, match=r'Unsupported|Chained'):
            se_bench._load_benchmark_parquet(bad_uri)  # noqa: SLF001


def test_run_benchmark_without_dataset_column(
    synthetic_hydroatlas_layer: Path, tmp_path: Path
) -> None:
    """run_benchmark works cleanly when 'dataset' column is absent."""
    poly_1 = box(-100.0, 40.0, -99.5, 40.5)
    poly_2 = box(-99.75, 40.0, -99.25, 40.5)
    df_cont = pd.DataFrame(
        {
            'gauge_id': ['na_1', 'na_2', 'eu_1'],
            'continent': ['North America', 'North America', 'Europe'],
            'size_tier': ['2_small', '2_small', '2_small'],
            'ref_area_km2': [2500.0, 2500.0, 2500.0],
            'geometry_wkt': [poly_1.wkt, poly_2.wkt, poly_1.wkt],
            'ref_ele_mt_sav': [1.0, 2.0, 1.0],
            'ref_clz_cl_smj': [5.0, 5.0, 5.0],
        }
    )
    pq_cont = tmp_path / 'no_dataset_col.parquet'
    df_cont.to_parquet(pq_cont, index=False)

    out_dir = tmp_path / 'out_no_dataset'
    attr_df, basin_df = se_bench.run_benchmark(
        dataset_path=pq_cont,
        gdb_path=synthetic_hydroatlas_layer,
        era5_source='none',
        regions=['North America'],
        workers=1,
        output_dir=out_dir,
    )
    assert len(basin_df) == 2
    assert list(basin_df['gauge_id']) == ['na_1', 'na_2']
    assert set(basin_df['dataset']) == {'unknown'}
    assert not attr_df.empty
    assert (out_dir / 'benchmark_report.md').exists()

    # Also verify missing both 'dataset' and 'continent' columns succeeds.
    pq_min = tmp_path / 'minimal.parquet'
    df_cont.drop(columns=['continent']).to_parquet(pq_min, index=False)
    _, min_basin_df = se_bench.run_benchmark(
        dataset_path=pq_min,
        gdb_path=synthetic_hydroatlas_layer,
        era5_source='none',
        workers=1,
        output_dir=tmp_path / 'out_minimal',
    )
    assert len(min_basin_df) == 3
