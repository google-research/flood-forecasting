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

"""Unit tests for MultiMet zonal weights, sparse reduction, and climate."""

from __future__ import annotations

from typing import TYPE_CHECKING

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely.geometry

from openhydronet.multimet.utils.climate import (
    calculate_knoben_moisture_and_seasonality,
    compute_caravan_climate_metrics,
    compute_caravan_climate_metrics_2d,
    pressure_to_kpa,
)
from openhydronet.multimet.utils.zonal import (
    ZonalWeightCalculator,
    ZonalWeightMatrix,
    weighted_mean_valid_with_coverage,
)

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit


@pytest.fixture
def us_grid() -> tuple[np.ndarray, np.ndarray]:
    """Return a 0.1-degree regional grid covering the US basin fixture."""
    return np.arange(42.0, 37.0, -0.1), np.arange(-89.0, -84.0, 0.1)


@pytest.fixture
def us_calculator(
    us_grid: tuple[np.ndarray, np.ndarray],
) -> ZonalWeightCalculator:
    """Return a ZonalWeightCalculator initialized on the US regional grid."""
    lats, lons = us_grid
    return ZonalWeightCalculator(lats, lons)


@pytest.fixture
def us_matrix(
    us_basins_gdf: gpd.GeoDataFrame, us_grid: tuple[np.ndarray, np.ndarray]
) -> ZonalWeightMatrix:
    """Return a ZonalWeightMatrix built for the 5-basin US fixture."""
    lats, lons = us_grid
    return ZonalWeightMatrix.from_geodataframe(
        us_basins_gdf, lats, lons, cell_res_lat=0.1, cell_res_lon=0.1
    )


def test_zonal_weights_normalization_and_caching(
    us_basins_gdf: gpd.GeoDataFrame, us_calculator: ZonalWeightCalculator
) -> None:
    """Verify normalized positive weights and per-basin cache identity."""
    for b_id, row in us_basins_gdf.iterrows():
        lat_idx, lon_idx, weights = us_calculator.compute_weights(
            str(b_id), row['geometry']
        )
        assert len(lat_idx) > 0
        assert len(lat_idx) == len(lon_idx) == len(weights)
        assert np.all(weights >= 0.0)
        assert np.isclose(float(np.sum(weights)), 1.0, atol=1e-4)

    first_id = str(us_basins_gdf.index[0])
    first_geom = us_basins_gdf.loc[first_id, 'geometry']
    assert us_calculator.compute_weights(
        first_id, first_geom
    ) is us_calculator.compute_weights(first_id, first_geom)


def test_reduce_grid_uniform_and_partial_nans(
    us_basins_gdf: gpd.GeoDataFrame,
    us_calculator: ZonalWeightCalculator,
    us_grid: tuple[np.ndarray, np.ndarray],
) -> None:
    """Verify uniform reduction and 80% valid coverage gating with NaNs."""
    lats, lons = us_grid
    uniform = np.full((len(lats), len(lons)), 42.0, dtype=np.float32)
    for b_id, row in us_basins_gdf.iterrows():
        val = us_calculator.reduce_grid(uniform, str(b_id), row['geometry'])
        assert np.isclose(val, 42.0, atol=1e-4)

    partial = np.full((len(lats), len(lons)), 10.0, dtype=np.float32)
    partial[:, : len(lons) // 2] = np.nan
    for b_id, row in us_basins_gdf.iterrows():
        val, miss = us_calculator.reduce_grid_with_coverage(
            partial, str(b_id), row['geometry']
        )
        if miss <= 0.20 + 1e-6:
            assert np.isclose(val, 10.0, atol=1e-4)
        else:
            assert np.isnan(val)


@pytest.fixture
def five_cell_setup() -> tuple[
    np.ndarray,
    np.ndarray,
    shapely.geometry.Polygon,
    ZonalWeightCalculator,
    ZonalWeightMatrix,
]:
    """Return a 1x5 unit-cell grid, covering polygon, calculator, and matrix."""
    lats = np.array([40.5], dtype=np.float64)
    lons = np.array([-89.5, -88.5, -87.5, -86.5, -85.5], dtype=np.float64)
    poly = shapely.geometry.box(-90.0, 40.0, -85.0, 41.0)
    gdf = gpd.GeoDataFrame(
        {'geometry': [poly]}, index=['test_basin'], crs='EPSG:4326'
    )
    calc = ZonalWeightCalculator(lats, lons, cell_res_lat=1.0, cell_res_lon=1.0)
    matrix = ZonalWeightMatrix.from_geodataframe(
        gdf, lats, lons, cell_res_lat=1.0, cell_res_lon=1.0
    )
    return lats, lons, poly, calc, matrix


def test_80_percent_minimum_valid_coverage_threshold(
    five_cell_setup: tuple[
        np.ndarray,
        np.ndarray,
        shapely.geometry.Polygon,
        ZonalWeightCalculator,
        ZonalWeightMatrix,
    ],
) -> None:
    """Verify 80% valid coverage succeeds and 60% returns NaN across APIs."""
    _, _, poly, calc, matrix = five_cell_setup

    grid_80 = np.array([[10.0, 10.0, 10.0, 10.0, np.nan]], dtype=np.float32)
    grid_60 = np.array([[10.0, 10.0, 10.0, np.nan, np.nan]], dtype=np.float32)

    assert np.allclose(
        calc.reduce_grid_with_coverage(grid_80, 'test_basin', poly),
        (10.0, 0.20),
        atol=1e-4,
    )
    v_2d, m_2d = matrix.reduce_2d_with_coverage(grid_80)
    assert np.isclose(v_2d[0], 10.0, atol=1e-4)
    assert np.isclose(m_2d[0], 0.20, atol=1e-4)

    v_60, m_60 = calc.reduce_grid_with_coverage(grid_60, 'test_basin', poly)
    assert np.isnan(v_60)
    assert np.isclose(m_60, 0.40, atol=1e-4)

    v_3d, m_3d = matrix.reduce_3d_with_coverage(np.stack([grid_80, grid_60]))
    assert np.isclose(v_3d[0, 0], 10.0, atol=1e-4)
    assert np.isnan(v_3d[0, 1])
    assert np.allclose(m_3d[0], [0.20, 0.40], atol=1e-4)

    w_equal = np.full(5, 0.2, dtype=np.float32)
    assert np.allclose(
        weighted_mean_valid_with_coverage(grid_80[0], w_equal),
        (10.0, 0.20),
        atol=1e-4,
    )
    val_bad, miss_bad = weighted_mean_valid_with_coverage(grid_60[0], w_equal)
    assert np.isnan(val_bad)
    assert np.isclose(miss_bad, 0.40, atol=1e-4)


def test_zonal_weight_matrix_sparse_reduction_and_shape_guards(
    us_basins_gdf: gpd.GeoDataFrame,
    us_matrix: ZonalWeightMatrix,
    us_grid: tuple[np.ndarray, np.ndarray],
) -> None:
    """Verify 2D/3D/4D reductions and reject transposed grid shapes."""
    lats, lons = us_grid
    n_basins = len(us_basins_gdf)
    assert us_matrix.num_basins == n_basins
    assert us_matrix.grid_shape == (len(lats), len(lons))

    field_2d = np.full((len(lats), len(lons)), 25.0, dtype=np.float32)
    assert np.allclose(us_matrix.reduce_2d(field_2d), 25.0, atol=1e-4)

    n_steps, n_leads = 5, 4
    field_3d = np.empty((n_steps, len(lats), len(lons)), dtype=np.float32)
    for t in range(n_steps):
        field_3d[t] = 10.0 + t
    res_3d = us_matrix.reduce_3d(field_3d)
    assert res_3d.shape == (n_basins, n_steps)
    for t in range(n_steps):
        assert np.allclose(res_3d[:, t], 10.0 + t, atol=1e-4)

    field_4d = np.empty(
        (n_steps, n_leads, len(lats), len(lons)), dtype=np.float32
    )
    for t in range(n_steps):
        for k in range(n_leads):
            field_4d[t, k] = t * 10.0 + k
    res_4d = us_matrix.reduce_4d(field_4d)
    assert res_4d.shape == (n_basins, n_steps, n_leads)
    for t in range(n_steps):
        for k in range(n_leads):
            assert np.allclose(res_4d[:, t, k], t * 10.0 + k, atol=1e-4)

    # Non-square grid to verify transposed (lon, lat) shapes raise ValueError.
    rect_lats = np.array([40.5, 39.5], dtype=np.float64)
    rect_lons = np.array([-88.5, -87.5, -86.5], dtype=np.float64)
    poly = shapely.geometry.box(-89.0, 39.0, -86.0, 41.0)
    rect_gdf = gpd.GeoDataFrame({'geometry': [poly]}, index=['b'])
    rect_calc = ZonalWeightCalculator(
        rect_lats, rect_lons, cell_res_lat=1.0, cell_res_lon=1.0
    )
    rect_mat = ZonalWeightMatrix.from_geodataframe(
        rect_gdf, rect_lats, rect_lons, cell_res_lat=1.0, cell_res_lon=1.0
    )

    with pytest.raises(ValueError, match='Expected 2D grid'):
        rect_calc.reduce_grid(np.ones((3, 2), dtype=np.float32), 'b', poly)
    with pytest.raises(ValueError, match='Expected 2D grid'):
        rect_mat.reduce_2d(np.ones((3, 2), dtype=np.float32))
    with pytest.raises(ValueError, match='Expected 3D grid'):
        rect_mat.reduce_3d(np.ones((2, 3, 2), dtype=np.float32))
    with pytest.raises(ValueError, match='Expected 4D grid'):
        rect_mat.reduce_4d(np.ones((2, 2, 3, 2), dtype=np.float32))


def test_zonal_weight_matrix_atomic_serialization_and_subset(
    us_matrix: ZonalWeightMatrix,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify atomic .npz save/load round-trip, failure safety, and subset."""
    save_path = tmp_path / 'weights.npz'
    us_matrix.save(save_path)
    assert save_path.exists()
    assert list(tmp_path.glob('*.npz')) == [save_path]

    loaded = ZonalWeightMatrix.load(save_path)
    assert loaded.num_basins == us_matrix.num_basins
    assert loaded.basin_ids == us_matrix.basin_ids
    assert np.allclose(loaded.lats, us_matrix.lats)
    assert np.allclose(loaded.lons, us_matrix.lons)

    sub_ids = us_matrix.basin_ids[:2]
    sub_matrix = loaded.subset(sub_ids)
    assert sub_matrix.num_basins == 2
    assert sub_matrix.basin_ids == sub_ids

    original_bytes = save_path.read_bytes()

    def _fail_save(*_args: object, **_kwargs: object) -> None:
        raise OSError('simulated disk full')

    monkeypatch.setattr(np, 'savez_compressed', _fail_save)
    with pytest.raises(OSError, match='simulated disk full'):
        us_matrix.save(save_path)
    assert save_path.read_bytes() == original_bytes
    assert list(tmp_path.glob('*.npz')) == [save_path]


def test_zonal_crop_to_coords_preserves_total_weights_for_coverage(
    five_cell_setup: tuple[
        np.ndarray,
        np.ndarray,
        shapely.geometry.Polygon,
        ZonalWeightCalculator,
        ZonalWeightMatrix,
    ],
) -> None:
    """Verify cropping out >20% of a basin reports true missingness and NaN."""
    lats, lons, _, _, matrix = five_cell_setup

    cropped_60 = matrix.crop_to_coords(lats, lons[:3])
    finite_subgrid = np.array([[10.0, 10.0, 10.0]], dtype=np.float32)
    vals_2d, miss_2d = cropped_60.reduce_2d_with_coverage(finite_subgrid)
    assert np.isnan(vals_2d[0])
    assert np.isclose(miss_2d[0], 0.40, atol=1e-4)

    vals_3d, miss_3d = cropped_60.reduce_3d_with_coverage(
        np.stack([finite_subgrid, finite_subgrid])
    )
    assert np.all(np.isnan(vals_3d[0]))
    assert np.allclose(miss_3d[0], 0.40, atol=1e-4)

    cropped_80 = matrix.crop_to_coords(lats, lons[:4])
    vals_80, miss_80 = cropped_80.reduce_2d_with_coverage(
        np.array([[10.0, 10.0, 10.0, 10.0]], dtype=np.float32)
    )
    assert np.isclose(vals_80[0], 10.0, atol=1e-4)
    assert np.isclose(miss_80[0], 0.20, atol=1e-4)


def test_zonal_crop_to_coords_allow_dropped_weights_guard() -> None:
    """Verify allow_dropped_weights=False rejects 0.25->0.5 deg subsampling."""
    lats_025 = np.arange(49.0, 51.01, 0.25, dtype=np.float64)
    lons_025 = np.arange(4.0, 6.01, 0.25, dtype=np.float64)
    basin = shapely.geometry.box(4.8, 49.8, 5.2, 50.2)
    gdf = gpd.GeoDataFrame({'geometry': [basin]}, index=['b1'])
    matrix = ZonalWeightMatrix.from_geodataframe(
        gdf, lats_025, lons_025, cell_res_lat=0.25, cell_res_lon=0.25
    )

    # Full-coverage subset dropping only zero-weight outer cells succeeds.
    tight = matrix.crop_to_coords(
        np.arange(49.5, 50.51, 0.25),
        np.arange(4.5, 5.51, 0.25),
        allow_dropped_weights=False,
    )
    assert np.allclose(tight.row_weight_sums, matrix.row_weight_sums)

    # 0.5-deg GCD subsample is allowed by default, rejected when strict.
    gcd_lats = np.arange(49.0, 51.01, 0.5, dtype=np.float64)
    gcd_lons = np.arange(4.0, 6.01, 0.5, dtype=np.float64)
    permissive = matrix.crop_to_coords(gcd_lats, gcd_lons)
    assert permissive.row_weight_sums[0] < matrix.row_weight_sums[0]

    with pytest.raises(ValueError, match=r'dropped nonzero weights.*1/1'):
        matrix.crop_to_coords(gcd_lats, gcd_lons, allow_dropped_weights=False)


def test_limited_domain_outside_grid_basin_reports_true_missing_fraction(
    tmp_path: Path,
) -> None:
    """Verify basin 90% outside a limited grid reports ~0.90 missing and NaN."""
    lats = np.array([40.5], dtype=np.float64)
    lons = np.array([-89.5], dtype=np.float64)
    poly = shapely.geometry.box(-90.0, 40.0, -80.0, 41.0)
    gdf = gpd.GeoDataFrame(
        {'geometry': [poly]}, index=['mostly_outside'], crs='EPSG:4326'
    )

    calc = ZonalWeightCalculator(lats, lons, cell_res_lat=1.0, cell_res_lon=1.0)
    _, _, weights = calc.compute_weights('mostly_outside', poly)
    assert np.isclose(float(np.sum(weights)), 0.10, atol=1e-3)

    grid = np.array([[25.0]], dtype=np.float32)
    val_calc, miss_calc = calc.reduce_grid_with_coverage(
        grid, 'mostly_outside', poly
    )
    assert np.isnan(val_calc)
    assert np.isclose(miss_calc, 0.90, atol=1e-3)

    matrix = ZonalWeightMatrix.from_geodataframe(
        gdf, lats, lons, cell_res_lat=1.0, cell_res_lon=1.0
    )
    saved = tmp_path / 'limited_domain.npz'
    matrix.save(saved)
    reloaded = ZonalWeightMatrix.load(saved)
    vals_r, miss_r = reloaded.reduce_2d_with_coverage(grid)
    assert np.isnan(vals_r[0])
    assert np.isclose(miss_r[0], 0.90, atol=1e-3)


@pytest.mark.parametrize(
    ('lats', 'poly_bounds'),
    [
        (np.array([89.5, 88.5]), (0.0, 88.0, 1.0, 90.0)),
        (np.array([-89.5, -88.5]), (0.0, -90.0, 1.0, -88.0)),
    ],
)
def test_polar_exact_spherical_band_weights(
    lats: np.ndarray, poly_bounds: tuple[float, float, float, float]
) -> None:
    """Verify exact spherical latitude-band weights near +/-90 deg (1:3)."""
    lons = np.array([0.5], dtype=np.float64)
    poly = shapely.geometry.box(*poly_bounds)
    calc = ZonalWeightCalculator(lats, lons, cell_res_lat=1.0, cell_res_lon=1.0)
    lat_idx, _, weights = calc.compute_weights('polar', poly)
    by_lat = dict(zip(lat_idx.tolist(), weights.tolist(), strict=True))
    assert by_lat[0] == pytest.approx(0.25, abs=5e-4)
    assert by_lat[1] == pytest.approx(0.75, abs=5e-4)


def test_0_360_west_hemisphere_and_antimeridian_wrap() -> None:
    """Verify [0, 360) Western Hemisphere weights and -180 deg cell wrapping."""
    lats = np.array([40.5], dtype=np.float64)
    lons_360 = np.array([270.5, 271.5], dtype=np.float64)
    west_poly = shapely.geometry.box(-90.0, 40.0, -89.0, 41.0)
    calc_360 = ZonalWeightCalculator(
        lats, lons_360, cell_res_lat=1.0, cell_res_lon=1.0
    )
    _, lon_idx, weights = calc_360.compute_weights('west', west_poly)
    assert lon_idx.tolist() == [0]
    assert np.isclose(float(np.sum(weights)), 1.0, atol=1e-6)

    # Cell at -180.0 (1 deg wide) wraps [179.5, 180.0] across the antimeridian.
    lons_am = np.arange(-180.0, 180.0, 1.0)
    east_edge_poly = shapely.geometry.box(179.5, 40.0, 180.0, 41.0)
    calc_am = ZonalWeightCalculator(
        lats, lons_am, cell_res_lat=1.0, cell_res_lon=1.0
    )
    _, am_lon_idx, am_weights = calc_am.compute_weights('am', east_edge_poly)
    assert am_lon_idx.tolist() == [0]
    assert np.isclose(float(np.sum(am_weights)), 1.0, atol=1e-6)


def test_disjoint_multipolygon_outside_grid_and_nonfinite_weights() -> None:
    """Verify outside polygons yield empty weights and bad weights fail."""
    lats = np.array([40.5], dtype=np.float64)
    lons = np.array([-89.5], dtype=np.float64)
    # Centroid sits at (-89.5, 40.5) inside the grid, but neither polygon hits.
    disjoint = shapely.geometry.MultiPolygon(
        [
            shapely.geometry.box(-92.0, 40.0, -91.0, 41.0),
            shapely.geometry.box(-88.0, 40.0, -87.0, 41.0),
        ]
    )
    calc = ZonalWeightCalculator(lats, lons, cell_res_lat=1.0, cell_res_lon=1.0)
    lat_idx, lon_idx, weights = calc.compute_weights('disjoint', disjoint)
    assert len(lat_idx) == len(lon_idx) == len(weights) == 0
    val, miss = calc.reduce_grid_with_coverage(
        np.array([[15.0]], dtype=np.float32), 'disjoint', disjoint
    )
    assert np.isnan(val)
    assert miss == 1.0

    for bad_w in (
        np.array([np.nan, 0.5]),
        np.array([np.inf, 0.5]),
        np.array([-0.1, 1.1]),
    ):
        with pytest.raises(ValueError, match='finite and non-negative'):
            weighted_mean_valid_with_coverage(np.array([1.0, 2.0]), bad_w)


def test_climate_utils_knoben_condensation_pressure_parity_and_hyperarid() -> (
    None
):
    """Verify Knoben condensation, pressure auto-hPa, 2D parity, hyper-arid."""
    dates = pd.date_range('2020-01-01', '2020-12-31', freq='D')

    for p_val in (0.0, 0.5):
        prcp = pd.Series(p_val, index=dates)
        pet = pd.Series(-0.2, index=dates)
        mi, seas = calculate_knoben_moisture_and_seasonality(prcp, pet)
        assert np.isfinite(mi)
        assert -1.0 <= mi <= 1.0
        assert np.isfinite(seas)
        assert 0.0 <= seas <= 2.0

    assert pressure_to_kpa(np.array([1013.25]), None, 'sp')[0] == pytest.approx(
        101.325, rel=1e-6
    )

    rng = np.random.default_rng(7)
    prcp_1d = pd.Series(rng.uniform(0.0, 12.0, len(dates)), index=dates)
    temp_1d = pd.Series(
        15.0 * np.sin(np.linspace(0.0, 2.0 * np.pi, len(dates))), index=dates
    )
    pet_e5_1d = pd.Series(rng.uniform(-0.2, 5.0, len(dates)), index=dates)
    pet_fao_1d = pd.Series(rng.uniform(0.5, 6.0, len(dates)), index=dates)

    m1 = compute_caravan_climate_metrics(
        prcp_1d, temp_1d, pet_era5=pet_e5_1d, pet_fao=pet_fao_1d
    )
    m2 = compute_caravan_climate_metrics_2d(
        dates,
        np.column_stack([prcp_1d.to_numpy(), np.zeros(len(dates))]),
        np.column_stack([temp_1d.to_numpy(), np.full(len(dates), 25.0)]),
        pet_era5=np.column_stack(
            [pet_e5_1d.to_numpy(), np.full(len(dates), 4.0)]
        ),
        pet_fao=np.column_stack(
            [pet_fao_1d.to_numpy(), np.full(len(dates), 5.0)]
        ),
    )
    for key, val_1d in m1.items():
        val_2d = float(m2[key][0])
        if np.isnan(val_1d):
            assert np.isnan(val_2d)
        else:
            assert val_2d == pytest.approx(val_1d, abs=1e-4)

    # Hyper-arid basin (all-zero precip): low_prec_freq == 1.0, aridity is NaN.
    assert float(m2['low_prec_freq'][1]) == pytest.approx(1.0)
    assert float(m2['high_prec_freq'][1]) == pytest.approx(0.0)
    assert np.isnan(float(m2['aridity'][1]))
