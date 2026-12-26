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

"""Unit and integration tests for MultiMet spatial bounding box utilities."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pytest
import shapely.geometry
import xarray as xr

from openhydronet.multimet.utils.spatial import (
    BoundingBox,
    bboxes_intersect,
    find_lat_lon_dims,
    slice_coordinates_by_bounds,
    slice_dataset_by_bounds,
)
from openhydronet.multimet.utils.zonal import ZonalWeightMatrix

pytestmark = pytest.mark.unit


def _make_grid_ds(
    lats: np.ndarray,
    lons: np.ndarray,
    *,
    lat_name: str = 'latitude',
    lon_name: str = 'longitude',
    var_name: str = 'temp',
) -> xr.Dataset:
    """Create a synthetic 2D gridded xarray Dataset."""
    data = np.arange(len(lats) * len(lons), dtype=np.float32).reshape(
        (len(lats), len(lons))
    )
    return xr.Dataset(
        {var_name: ([lat_name, lon_name], data)},
        coords={lat_name: lats, lon_name: lons},
    )


def test_bounding_box_init_and_validation() -> None:
    """Verify valid construction and range/finiteness validation errors."""
    bbox = BoundingBox(min_lon=-88.0, min_lat=39.0, max_lon=-86.0, max_lat=41.0)
    assert bbox.lon_span == 2.0
    assert bbox.lat_span == 2.0
    assert not bbox.is_global()
    assert not bbox.crosses_prime_meridian
    assert not bbox.crosses_antimeridian

    with pytest.raises(ValueError, match='cannot be greater than max_lat'):
        BoundingBox(min_lon=0.0, min_lat=50.0, max_lon=10.0, max_lat=40.0)
    with pytest.raises(ValueError, match='Latitude bounds'):
        BoundingBox(min_lon=0.0, min_lat=-95.0, max_lon=10.0, max_lat=40.0)
    for bad_min_lon, bad_max_lon in ((350.0, 10.0), (-200.0, 10.0)):
        with pytest.raises(ValueError, match='Longitude bounds'):
            BoundingBox(
                min_lon=bad_min_lon,
                min_lat=0.0,
                max_lon=bad_max_lon,
                max_lat=10.0,
            )
    with pytest.raises(ValueError, match='must be finite'):
        BoundingBox(min_lon=float('nan'), min_lat=0.0, max_lon=1.0, max_lat=1.0)


def test_bounding_box_empty_inputs_and_negative_buffer() -> None:
    """Verify empty GDFs/geometries and negative buffers raise ValueError."""
    empty_gdf = gpd.GeoDataFrame(columns=['geometry'], crs='EPSG:4326')
    with pytest.raises(ValueError, match='empty GeoDataFrame'):
        BoundingBox.from_geodataframe(empty_gdf)
    with pytest.raises(ValueError, match='empty geometry'):
        BoundingBox.from_geometry(shapely.geometry.Polygon())

    bbox = BoundingBox(min_lon=-10.0, min_lat=10.0, max_lon=10.0, max_lat=20.0)
    with pytest.raises(ValueError, match='>= 0'):
        bbox.buffer(-0.5)
    with pytest.raises(ValueError, match='>= 0'):
        bbox.buffer(float('nan'))


def test_bounding_box_meridian_crossings() -> None:
    """Verify prime meridian, antimeridian, and global [0, 360] intervals."""
    pm_box = BoundingBox(min_lon=-3.0, min_lat=40.0, max_lon=5.0, max_lat=50.0)
    assert pm_box.crosses_prime_meridian
    assert not pm_box.crosses_antimeridian
    assert pm_box.lon_span == 8.0
    assert pm_box.to_0_360_ranges() == [(357.0, 360.0), (0.0, 5.0)]

    am_box = BoundingBox(
        min_lon=175.0, min_lat=-20.0, max_lon=-175.0, max_lat=-15.0
    )
    assert am_box.crosses_antimeridian
    assert not am_box.crosses_prime_meridian
    assert am_box.lon_span == 10.0
    assert am_box.to_0_360_ranges() == [(175.0, 185.0)]

    global_box = BoundingBox(
        min_lon=-180.0, min_lat=-90.0, max_lon=180.0, max_lat=90.0
    )
    assert global_box.is_global()
    assert global_box.to_0_360_ranges() == [(0.0, 360.0)]


def test_bounding_box_buffer_clamp_and_from_gdf(
    us_basins_gdf: gpd.GeoDataFrame,
) -> None:
    """Verify polar buffer clamping and GeoDataFrame conversion helpers."""
    bbox = BoundingBox(
        min_lon=-88.0, min_lat=-89.8, max_lon=-86.0, max_lat=89.8
    )
    buf = bbox.buffer(0.5)
    assert (buf.min_lon, buf.min_lat, buf.max_lon, buf.max_lat) == (
        -88.5,
        -90.0,
        -85.5,
        90.0,
    )

    gdf_box = BoundingBox.from_geodataframe(us_basins_gdf, buffer_degrees=0.5)
    assert gdf_box.min_lon < -87.0
    assert gdf_box.max_lon > -86.0
    assert gdf_box.min_lat < 39.0
    assert gdf_box.max_lat > 40.0
    assert gdf_box.to_tuple()[0] == gdf_box.min_lon
    assert gdf_box.as_dict()['min_lon'] == gdf_box.min_lon


def test_find_lat_lon_dims() -> None:
    """Verify automatic and explicit lat/lon coordinate detection."""
    ds1 = xr.Dataset(coords={'latitude': [1, 2], 'longitude': [3, 4]})
    assert find_lat_lon_dims(ds1) == ('latitude', 'longitude')
    assert find_lat_lon_dims(
        xr.Dataset(coords={'lat': [1, 2], 'lon': [3, 4]})
    ) == ('lat', 'lon')
    assert find_lat_lon_dims(xr.Dataset(coords={'y': [1, 2], 'x': [3, 4]})) == (
        'y',
        'x',
    )
    assert find_lat_lon_dims(ds1, lat_dim='latitude', lon_dim='longitude') == (
        'latitude',
        'longitude',
    )
    assert find_lat_lon_dims({'latitude': [1], 'longitude': [2]}) == (
        'latitude',
        'longitude',
    )
    assert find_lat_lon_dims({'lat': [1], 'lon': [2]}) == ('lat', 'lon')
    with pytest.raises(ValueError, match='Could not automatically detect'):
        find_lat_lon_dims(xr.Dataset(coords={'a': [1], 'b': [2]}))


def test_bboxes_intersect() -> None:
    """Verify 2D bounding-box intersection checks."""
    box = (0.0, 0.0, 10.0, 10.0)
    assert bboxes_intersect(box, (5.0, 5.0, 15.0, 15.0)) is True
    assert bboxes_intersect(box, (10.0, 0.0, 20.0, 10.0)) is True
    assert bboxes_intersect(box, (10.1, 0.0, 20.0, 10.0)) is False
    assert bboxes_intersect(box, (0.0, 10.1, 10.0, 20.0)) is False


def test_slice_coordinates_by_bounds_standard_and_subgrid_wraps() -> None:
    """Verify standard slicing plus antimeridian and prime-meridian subgrids."""
    lats_desc = np.linspace(90.0, -90.0, 181)
    lons_wgs = np.linspace(-180.0, 179.0, 360)
    lons_360 = np.linspace(0.0, 359.0, 360)

    bbox = BoundingBox(min_lon=-88.0, min_lat=39.0, max_lon=-86.0, max_lat=41.0)
    sub_lats, sub_lons, _, _ = slice_coordinates_by_bounds(
        lats_desc, lons_wgs, bbox
    )
    assert np.allclose(sub_lats, [41.0, 40.0, 39.0])
    assert np.allclose(sub_lons, [-88.0, -87.0, -86.0])

    # Fiji antimeridian sub-grid box must snap to +/-180, never near 0 deg.
    fiji_box = BoundingBox(
        min_lon=179.8, min_lat=-17.6, max_lon=-179.9, max_lat=-17.4
    )
    _, fiji_wgs_lons, _, _ = slice_coordinates_by_bounds(
        lats_desc, lons_wgs, fiji_box
    )
    assert np.allclose(fiji_wgs_lons, [-180.0])

    _, fiji_360_lons, _, _ = slice_coordinates_by_bounds(
        lats_desc, lons_360, fiji_box
    )
    assert np.allclose(fiji_360_lons, [180.0])

    # Narrow box just west of 0 deg on a [0, 359] grid wraps to [0.0].
    west_zero_box = BoundingBox(
        min_lon=-0.15, min_lat=40.0, max_lon=-0.05, max_lat=40.2
    )
    _, pm_360_lons, _, _ = slice_coordinates_by_bounds(
        lats_desc, lons_360, west_zero_box
    )
    assert np.allclose(pm_360_lons, [0.0])


def test_slice_dataset_0_360_and_prime_meridian_variants() -> None:
    """Verify 0..360 grids, prime meridian crossings, and explicit lon range."""
    ds = _make_grid_ds(
        np.linspace(90.0, -90.0, 181), np.linspace(0.0, 359.0, 360)
    )

    us_sliced = slice_dataset_by_bounds(
        ds,
        BoundingBox(min_lon=-88.0, min_lat=39.0, max_lon=-86.0, max_lat=41.0),
    )
    assert us_sliced['temp'].shape == (3, 3)
    assert np.allclose(us_sliced['latitude'].to_numpy(), [41.0, 40.0, 39.0])
    assert np.allclose(us_sliced['longitude'].to_numpy(), [-88.0, -87.0, -86.0])

    pm_sliced = slice_dataset_by_bounds(
        ds, BoundingBox(min_lon=-3.0, min_lat=48.0, max_lon=3.0, max_lat=52.0)
    )
    assert np.allclose(
        pm_sliced['longitude'].to_numpy(),
        [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0],
    )

    # min_lon < 0 and max_lon == 0.0 must include [-10..0] monotonically.
    edge_sliced = slice_dataset_by_bounds(
        ds, BoundingBox(min_lon=-10.0, min_lat=40.0, max_lon=0.0, max_lat=50.0)
    )
    assert np.allclose(
        edge_sliced['longitude'].to_numpy(), np.arange(-10.0, 1.0, 1.0)
    )

    # Explicit target_lon_range='minus180_180' overrides normalize_lons_to_180.
    forced_180 = slice_dataset_by_bounds(
        ds,
        BoundingBox(min_lon=-88.0, min_lat=39.0, max_lon=-86.0, max_lat=41.0),
        target_lon_range='minus180_180',
        normalize_lons_to_180=False,
    )
    assert np.allclose(
        forced_180['longitude'].to_numpy(), [-88.0, -87.0, -86.0]
    )

    with pytest.raises(ValueError, match='Unsupported target_lon_range'):
        slice_dataset_by_bounds(
            ds,
            BoundingBox(min_lon=-10.0, min_lat=0.0, max_lon=10.0, max_lat=10.0),
            target_lon_range='invalid',
        )


def test_slice_dataset_ascending_wgs84_and_global_normalization() -> None:
    """Verify ascending WGS84 slicing and global [0, 360) normalization."""
    ds_wgs = _make_grid_ds(
        np.linspace(-90.0, 90.0, 181),
        np.linspace(-180.0, 179.0, 360),
        lat_name='lat',
        lon_name='lon',
        var_name='precip',
    )
    sliced = slice_dataset_by_bounds(
        ds_wgs,
        BoundingBox(min_lon=10.0, min_lat=45.0, max_lon=15.0, max_lat=50.0),
    )
    assert np.allclose(sliced['lat'].to_numpy(), np.arange(45.0, 51.0))
    assert np.allclose(sliced['lon'].to_numpy(), np.arange(10.0, 16.0))

    global_box = BoundingBox(-180.0, -90.0, 180.0, 90.0)
    ds_global_wgs = _make_grid_ds(
        np.linspace(90.0, -90.0, 19),
        np.linspace(-180.0, 180.0, 37),
        lat_name='lat',
        lon_name='lon',
        var_name='val',
    )
    assert slice_dataset_by_bounds(ds_global_wgs, global_box)['val'].shape == (
        19,
        37,
    )

    ds_global_360 = _make_grid_ds(
        np.linspace(90.0, -90.0, 19),
        np.linspace(0.0, 350.0, 36),
        var_name='val',
    )
    norm = slice_dataset_by_bounds(ds_global_360, global_box)
    out_lons = norm['longitude'].to_numpy()
    assert float(np.min(out_lons)) >= -180.0
    assert float(np.max(out_lons)) <= 180.0
    assert np.all(np.diff(out_lons) > 0)
    assert norm['val'].shape == (19, 36)


def test_crop_weight_matrix_to_coords_and_bounds_parity() -> None:
    """Verify full vs cropped ZonalWeightMatrix reduction parity."""
    lats = np.linspace(45.0, 35.0, 101)
    lons = np.linspace(-92.0, -82.0, 101)
    b1 = shapely.geometry.box(-88.5, 39.5, -87.5, 40.5)
    b2 = shapely.geometry.box(-85.0, 36.0, -84.0, 37.0)
    gdf = gpd.GeoDataFrame({'geometry': [b1, b2]}, index=['basin_A', 'basin_B'])

    full_matrix = ZonalWeightMatrix.from_geodataframe(
        gdf, lats, lons, cell_res_lat=0.1, cell_res_lon=0.1
    )
    sub_bbox = BoundingBox.from_geometry(b1, buffer_degrees=0.5)
    sub_lats, sub_lons, lat_idx, lon_idx = slice_coordinates_by_bounds(
        lats, lons, sub_bbox
    )
    cropped = full_matrix.crop_to_coords(sub_lats, sub_lons)
    assert cropped.grid_shape == (len(sub_lats), len(sub_lons))
    assert cropped.num_basins == 2

    rng = np.random.default_rng(42)
    full_2d = rng.standard_normal((len(lats), len(lons))).astype(np.float32)
    sub_2d = full_2d[lat_idx[:, None], lon_idx[None, :]]
    assert np.isclose(
        full_matrix.reduce_2d(full_2d)[0],
        cropped.reduce_2d(sub_2d)[0],
        atol=1e-6,
    )
    assert np.isnan(cropped.reduce_2d(sub_2d)[1])

    full_3d = rng.standard_normal((5, len(lats), len(lons))).astype(np.float32)
    sub_3d = full_3d[:, lat_idx[:, None], lon_idx[None, :]]
    assert np.allclose(
        full_matrix.reduce_3d(full_3d)[0, :],
        cropped.reduce_3d(sub_3d)[0, :],
        atol=1e-6,
    )
    assert np.all(np.isnan(cropped.reduce_3d(sub_3d)[1, :]))

    by_bounds = full_matrix.crop_to_bounds(b1, buffer_degrees=0.4)
    assert by_bounds.grid_shape[0] < full_matrix.grid_shape[0]
    assert np.isclose(
        by_bounds.reduce_2d(np.ones(by_bounds.grid_shape, dtype=np.float32))[0],
        1.0,
        atol=1e-5,
    )


def test_crop_to_coords_matches_prime_meridian_0_360_sliced_dataset() -> None:
    """Verify crop_to_coords matches [-180, 180] normalized 0..360 slices."""
    lats = np.linspace(55.0, 45.0, 11)
    lons_360 = np.linspace(0.0, 359.0, 360)
    ds_360 = _make_grid_ds(lats, lons_360)
    pm_poly = shapely.geometry.box(-2.0, 49.0, 2.0, 51.0)
    gdf = gpd.GeoDataFrame({'geometry': [pm_poly]}, index=['uk_fr'])

    full_mat = ZonalWeightMatrix.from_geodataframe(
        gdf, lats, lons_360, cell_res_lat=1.0, cell_res_lon=1.0
    )
    sliced = slice_dataset_by_bounds(
        ds_360,
        BoundingBox(min_lon=-3.0, min_lat=48.0, max_lon=3.0, max_lat=52.0),
    )
    cropped = full_mat.crop_to_coords(
        sliced['latitude'].to_numpy(), sliced['longitude'].to_numpy()
    )
    assert np.isclose(
        full_mat.reduce_2d(ds_360['temp'].to_numpy())[0],
        cropped.reduce_2d(sliced['temp'].to_numpy())[0],
        atol=1e-5,
    )
