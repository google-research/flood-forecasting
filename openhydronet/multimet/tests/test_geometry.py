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

"""Unit tests for MultiMet geometry utilities."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock

import fsspec
import geopandas as gpd
import pytest
from shapely.geometry import MultiPolygon, Polygon

from openhydronet.multimet import utils as mm_utils
from openhydronet.multimet.utils import geometry as geom_mod
from openhydronet.multimet.utils.geometry import (
    extract_polygonal,
    find_all_dataset_dirs,
    geodesic_area_km2,
    get_bounding_box,
    load_basin_geometries,
)

pytestmark = pytest.mark.unit

_EXPECTED_BASINS = [
    'us_03338780',
    'us_03340800',
    'us_03346000',
    'us_03364500',
    'us_03366500',
]


def test_load_basin_geometries(us_basins_gdf: gpd.GeoDataFrame) -> None:
    """Verify standard GeoJSON loading yields valid indexed WGS84 polygons."""
    assert len(us_basins_gdf) == 5
    assert us_basins_gdf.crs is not None
    for b_id in _EXPECTED_BASINS:
        assert b_id in us_basins_gdf.index
        geom = us_basins_gdf.loc[b_id, 'geometry']
        assert not geom.is_empty
        assert geom.is_valid
        assert geom.contains(geom.representative_point())


def test_get_bounding_box(us_basins_gdf: gpd.GeoDataFrame) -> None:
    """Verify buffered bounding box bounds around the US basin fixture."""
    minx, miny, maxx, maxy = get_bounding_box(us_basins_gdf, buffer_degrees=0.5)
    assert minx < -87.0
    assert maxx > -86.0
    assert miny < 39.0
    assert maxy > 40.0


def test_load_basin_geometries_from_dict() -> None:
    """Verify loading from an in-memory GeoJSON FeatureCollection dict."""
    poly = Polygon([[-87.5, 40.0], [-87.0, 40.0], [-87.0, 40.5], [-87.5, 40.0]])
    features_dict = {
        'type': 'FeatureCollection',
        'features': [
            {
                'type': 'Feature',
                'properties': {'basin_id': 'test_basin_1'},
                'geometry': poly.__geo_interface__,
            }
        ],
    }
    gdf = load_basin_geometries(features_dict)
    assert len(gdf) == 1
    assert 'test_basin_1' in gdf.index


@pytest.mark.parametrize('source_kind', ['list', 'comma_str', 'dir', 'glob'])
def test_load_multiple_sources(
    us_basins_geojson_path: Path, tmp_path: Path, source_kind: str
) -> None:
    """Verify loading split files via list, comma string, directory, or glob."""
    full_gdf = gpd.read_file(str(us_basins_geojson_path))
    sub_dir = tmp_path / 'nested' / 'shapes'
    sub_dir.mkdir(parents=True)
    p1 = sub_dir / 'part1.geojson'
    p2 = sub_dir / 'part2.geojson'
    full_gdf.iloc[:2].to_file(str(p1), driver='GeoJSON')
    full_gdf.iloc[2:].to_file(str(p2), driver='GeoJSON')

    source_map = {
        'list': [str(p1), str(p2)],
        'comma_str': f'{p1},{p2}',
        'dir': sub_dir,
        'glob': str(tmp_path / '**/*.geojson'),
    }
    combined_gdf = load_basin_geometries(source_map[source_kind])
    assert len(combined_gdf) == 5
    for b_id in _EXPECTED_BASINS:
        assert b_id in combined_gdf.index


def test_load_basin_geometries_deduplication(
    us_basins_geojson_path: Path, tmp_path: Path
) -> None:
    """Verify duplicate IDs are dropped by default or rejected when strict."""
    full_gdf = gpd.read_file(str(us_basins_geojson_path))
    p1 = tmp_path / 'part1.geojson'
    p2 = tmp_path / 'part2.geojson'
    full_gdf.iloc[:2].to_file(str(p1), driver='GeoJSON')
    full_gdf.iloc[1:3].to_file(str(p2), driver='GeoJSON')

    gdf_dedup = load_basin_geometries([str(p1), str(p2)], drop_duplicates=True)
    assert len(gdf_dedup) == 3

    with pytest.raises(ValueError, match='duplicate basin IDs'):
        load_basin_geometries([str(p1), str(p2)], drop_duplicates=False)


def test_load_nonexistent_source_raises_error(tmp_path: Path) -> None:
    """Verify missing files and empty directories raise FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_basin_geometries(tmp_path / 'nonexistent_file.geojson')

    empty_dir = tmp_path / 'empty_dir'
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError, match='No supported geometry files'):
        load_basin_geometries(empty_dir)


def test_remote_geometry_resolution_filters_gauge_points(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify remote directory discovery skips point gauge shapefiles."""
    mock_fs = MagicMock()
    mock_fs.isdir.return_value = True
    mock_fs.find.return_value = [
        'my-bucket/shapes/camels/camels_basin_shapes.shp',
        'my-bucket/shapes/camels/camels_gauges.shp',
        'my-bucket/shapes/hysets/hysets_basin_shapes.shp',
    ]
    monkeypatch.setattr(
        fsspec.core, 'url_to_fs', lambda _url: (mock_fs, 'my-bucket/shapes/')
    )

    resolved = geom_mod._resolve_geometry_sources('gs://my-bucket/shapes/')  # noqa: SLF001
    assert resolved == [
        'gs://my-bucket/shapes/camels/camels_basin_shapes.shp',
        'gs://my-bucket/shapes/hysets/hysets_basin_shapes.shp',
    ]


def test_local_glob_excludes_gauge_point_shapefiles(
    us_basins_gdf: gpd.GeoDataFrame, tmp_path: Path
) -> None:
    """Verify local glob resolution skips *_gauges.shp consistently."""
    basins_shp = tmp_path / 'camels_basins.shp'
    gauges_shp = tmp_path / 'camels_gauges.shp'
    us_basins_gdf.iloc[:2].to_file(str(basins_shp))
    us_basins_gdf.iloc[2:3].to_file(str(gauges_shp))

    resolved = geom_mod._resolve_geometry_sources(str(tmp_path / '*.shp'))  # noqa: SLF001
    assert resolved == [str(basins_shp)]


def test_local_path_containing_comma_is_not_split(
    us_basins_geojson_path: Path, tmp_path: Path
) -> None:
    """Verify existing local file paths with commas are not comma-split."""
    full_gdf = gpd.read_file(str(us_basins_geojson_path))
    comma_dir = tmp_path / 'region,north'
    comma_dir.mkdir()
    comma_file = comma_dir / 'basins,v1.geojson'
    full_gdf.iloc[:2].to_file(str(comma_file), driver='GeoJSON')

    assert len(load_basin_geometries(str(comma_file))) == 2
    assert len(load_basin_geometries(comma_file)) == 2


def test_remote_shapefile_caching_uses_private_dir_and_rejects_traversal(
    us_basins_geojson_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify remote .shp caching uses 0o700 private dir and rejects '..'."""
    cache_root = tmp_path / 'xdg_cache'
    monkeypatch.setenv('XDG_CACHE_HOME', str(cache_root))

    for bad_name in ('../escape.shp', '..', 'a/b.shp', 'a\\b.shp'):
        with pytest.raises(ValueError, match='Unsafe'):
            geom_mod._validate_safe_cache_filename(bad_name)  # noqa: SLF001

    src_shp = tmp_path / 'src.shp'
    gpd.read_file(str(us_basins_geojson_path)).iloc[:1].to_file(str(src_shp))
    sidecars = {
        ext: src_shp.with_suffix(ext).read_bytes()
        for ext in ('.shp', '.shx', '.dbf', '.prj')
        if src_shp.with_suffix(ext).exists()
    }

    def _fake_exists(remote_path: str) -> bool:
        return Path(remote_path).suffix in sidecars

    def _fake_get_file(remote_path: str, local_path: str) -> None:
        ext = Path(remote_path).suffix
        Path(local_path).write_bytes(sidecars[ext])

    ok_fs = MagicMock()
    ok_fs.exists.side_effect = _fake_exists
    ok_fs.get_file.side_effect = _fake_get_file

    cached = geom_mod._cache_remote_geometry_bundle(  # noqa: SLF001
        ok_fs,
        'bucket/shapes/test_basin.shp',
        'gs://bucket/shapes/test_basin.shp',
    )
    assert cached.exists()
    assert str(cache_root) in str(cached)
    for ext in sidecars:
        assert cached.with_suffix(ext).exists()
    if hasattr(os, 'geteuid'):
        geom_cache_dir = cache_root / 'openhydronet' / 'geometries'
        assert (geom_cache_dir.lstat().st_mode & 0o077) == 0


def test_ensure_private_cache_dir_rejects_group_or_world_accessible(
    tmp_path: Path,
) -> None:
    """Verify _ensure_private_cache_dir rejects directories with 0o755 mode."""
    if not hasattr(os, 'geteuid'):
        pytest.skip('POSIX file permissions required')
    unsafe_dir = tmp_path / 'shared_cache'
    unsafe_dir.mkdir(mode=0o755)
    unsafe_dir.chmod(0o755)
    with pytest.raises(PermissionError, match='group/others'):
        geom_mod._ensure_private_cache_dir(unsafe_dir)  # noqa: SLF001


def test_geodesic_area_km2_handles_winding_orders_and_holes() -> None:
    """Verify geodesic area handles mixed CCW/CW MultiPolygons and CCW holes."""
    sq_ccw = Polygon([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
    sq_cw = Polygon([(2.0, 0.0), (2.0, 1.0), (3.0, 1.0), (3.0, 0.0)])
    mixed_mp = MultiPolygon([sq_ccw, sq_cw])
    area_mixed = geodesic_area_km2(mixed_mp)
    assert area_mixed == pytest.approx(24617.6, rel=1e-3)

    outer_ccw = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]
    hole_ccw = [(0.5, 0.5), (1.5, 0.5), (1.5, 1.5), (0.5, 1.5)]
    poly_with_ccw_hole = Polygon(outer_ccw, [hole_ccw])
    area_hole = geodesic_area_km2(poly_with_ccw_hole)
    assert area_hole == pytest.approx(36924.2, rel=1e-3)

    assert geodesic_area_km2(None) == 0.0
    assert geodesic_area_km2(Polygon()) == 0.0


def test_load_basin_geometries_strips_linestring_artifacts_on_repair() -> None:
    """Verify make_valid repair drops dangling LineString artifacts."""
    spiky = Polygon(
        [
            (0.0, 0.0),
            (2.0, 0.0),
            (2.0, 2.0),
            (1.0, 2.0),
            (1.0, 3.0),
            (1.0, 2.0),
            (0.0, 2.0),
            (0.0, 0.0),
        ]
    )
    assert not spiky.is_valid
    raw_gdf = gpd.GeoDataFrame(
        {'basin_id': ['spiky_1'], 'geometry': [spiky]}, crs='EPSG:4326'
    )
    repaired = load_basin_geometries(raw_gdf)
    geom = repaired.loc['spiky_1', 'geometry']
    assert geom.is_valid
    assert geom.geom_type in {'Polygon', 'MultiPolygon'}
    assert geom.area == pytest.approx(4.0, abs=1e-9)


def test_load_basin_geometries_rejects_nan_ids() -> None:
    """Verify missing or NaN basin IDs raise a ValueError."""
    poly = Polygon([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
    gdf = gpd.GeoDataFrame(
        {'basin_id': ['valid_1', None], 'geometry': [poly, poly]},
        crs='EPSG:4326',
    )
    with pytest.raises(ValueError, match='missing/NaN basin IDs'):
        load_basin_geometries(gdf)


def test_find_all_dataset_dirs_and_crs_reprojection(
    us_basins_gdf: gpd.GeoDataFrame, tmp_path: Path
) -> None:
    """Verify recursive dataset discovery and automatic CRS reprojection."""
    ds_a = tmp_path / 'camels'
    ds_b = tmp_path / 'shapes'
    ds_a.mkdir()
    ds_b.mkdir()
    us_basins_gdf.iloc[:2].to_file(str(ds_a / 'camels_basin_shapes.shp'))
    us_basins_gdf.iloc[:1].to_file(str(ds_a / 'camels_gauges.shp'))
    us_basins_gdf.iloc[2:4].to_file(str(ds_b / 'region_a.geojson'))
    us_basins_gdf.iloc[4:].to_file(str(ds_b / 'region_b.geojson'))

    discovered = find_all_dataset_dirs(tmp_path)
    assert discovered['camels'] == ds_a / 'camels_basin_shapes.shp'
    assert discovered['region_a'] == ds_b / 'region_a.geojson'
    assert discovered['region_b'] == ds_b / 'region_b.geojson'

    projected = us_basins_gdf.to_crs('EPSG:3857').reset_index()
    reloaded = load_basin_geometries(projected, id_column='basin_id')
    assert reloaded.crs is not None
    assert reloaded.crs.to_epsg() == 4326
    minx, miny, maxx, maxy = reloaded.total_bounds
    assert -90.0 < minx < maxx < -80.0
    assert 35.0 < miny < maxy < 45.0


def test_load_basin_geometries_normalizes_custom_geometry_column(
    tmp_path: Path,
) -> None:
    """Verify non-default geometry column names (e.g. 'geom') are renamed."""
    poly = Polygon([(-87.5, 40.0), (-87.0, 40.0), (-87.0, 40.5), (-87.5, 40.0)])
    gdf = gpd.GeoDataFrame(
        {'basin_id': ['custom_geom_1'], 'geom': [poly]},
        geometry='geom',
        crs='EPSG:4326',
    )
    pq_path = tmp_path / 'custom_geom.geoparquet'
    gdf.to_parquet(pq_path)

    loaded_mem = load_basin_geometries(gdf)
    loaded_pq = load_basin_geometries(pq_path)
    for loaded in (loaded_mem, loaded_pq):
        assert loaded.geometry.name == 'geometry'
        assert 'geometry' in loaded.columns
        assert 'custom_geom_1' in loaded.index
        assert loaded.loc['custom_geom_1', 'geometry'].is_valid

    assert mm_utils.extract_polygonal is extract_polygonal
