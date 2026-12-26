# Copyright 2025 Google LLC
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

"""Unit and integration tests for DEM catchment delineation module."""

from __future__ import annotations

import concurrent.futures
import csv
import io
import json
import logging
import math
import os
import sys
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
import requests
from rasterio.transform import from_origin
from shapely.geometry import LineString, Point, Polygon, box, shape

from openhydronet.multimet.catchment_delineation import (
    DEM_ALIASES,
    DEM_DATASETS,
    HYDROSHEDS_90M,
    INFLOW_MAP,
    MERIT_HYDRO_90M,
    RES_DEG,
    TILE_CELLS,
    BaseUnitCatchmentLayer,
    CatchmentAreaMismatchError,
    CatchmentCoverageError,
    CredentialsProtocol,
    DemDelineator,
    ElevationTiles,
    GlobalElevationGrid,
    HydroBasinsLayer,
    MeritBasinsLayer,
    Partition,
    Reach,
    RiverNetwork,
    UnitCatchment,
    UnitCatchmentDelineator,
    clip_unit_catchment_to_pour_point,
    delineate_hybrid,
    download_merit_d8_tile,
    download_tile_from_gcs,
    get_c_bfs_lib,
    get_required_tiles_for_bbox,
    is_coord_in_coverage,
    is_tile_available,
    is_tile_in_coverage,
    latlon_to_tile_key,
    list_available_tiles,
    precache_tiles_for_coords,
    resolve_dem_dataset,
    tile_key_to_filename,
)
from openhydronet.multimet.catchment_delineation import (
    _c_bfs as c_bfs_mod,
)
from openhydronet.multimet.catchment_delineation import (
    _hydrography_io as hydro_io,
)
from openhydronet.multimet.catchment_delineation import (
    delineator as cd_del,
)
from openhydronet.multimet.catchment_delineation import (
    gcs as cd_gcs,
)
from openhydronet.multimet.catchment_delineation import (
    merit as merit_mod,
)
from openhydronet.multimet.catchment_delineation.cli import (
    _extract_caravan_subdataset,
    _sanitize_feature_for_export,
    _write_partition_outputs,
    load_coords_from_csv,
    load_coords_from_file,
    main,
    parse_coord_str,
)
from openhydronet.multimet.catchment_delineation.tools import (
    download_merit_d8_tiles as merit_cli,
)
from openhydronet.multimet.catchment_delineation.tools import (
    slice_continental_dems as slice_cli,
)
from openhydronet.multimet.utils.gcs import is_gcs_path, normalize_gcs_path

if TYPE_CHECKING:
    import subprocess

pytestmark = pytest.mark.unit

_EAST_D8: int = 1
_SOUTH_D8: int = 4
_WEST_D8: int = 16
_NORTH_D8: int = 64

_NO_POSIX_C_COMPILER = (
    sys.platform == 'win32'
    or not hasattr(os, 'geteuid')
    or c_bfs_mod._find_trusted_compiler() is None  # noqa: SLF001
)
_SKIP_C_BFS = pytest.mark.skipif(
    _NO_POSIX_C_COMPILER, reason='Requires POSIX with a trusted C compiler'
)


def _write_d8_tile(
    directory: Path,
    filename: str = 'n40w090.npy',
    arr: np.ndarray | None = None,
) -> Path:
    """Create a 5x5 degree uint8 D8 tile in ``directory``."""
    directory.mkdir(parents=True, exist_ok=True)
    tile_file = directory / filename
    if arr is None:
        arr = np.zeros((TILE_CELLS, TILE_CELLS), dtype=np.uint8)
        for r_c in (381, 1000, 2000):
            for c_c in (1000, 1473, 2000):
                arr[r_c - 1, c_c] = _SOUTH_D8
                arr[r_c - 2, c_c] = _SOUTH_D8
                arr[r_c - 1, c_c + 1] = _WEST_D8
                arr[r_c, c_c - 1] = _EAST_D8
    np.save(tile_file, arr)
    return tile_file


def _write_tif(
    path: Path,
    arr: np.ndarray,
    origin: tuple[float, float],
    *,
    res_deg: float = RES_DEG,
    crs: str = 'EPSG:4326',
) -> Path:
    """Write a single-band uint8 GeoTIFF."""
    west, north = origin
    with rasterio.open(
        path,
        'w',
        driver='GTiff',
        height=arr.shape[0],
        width=arr.shape[1],
        count=1,
        dtype='uint8',
        crs=crs,
        transform=from_origin(west, north, res_deg, res_deg),
    ) as dst:
        dst.write(arr, 1)
    return path


def _bfs_area(
    delin: DemDelineator,
    tile_key: tuple[int, int],
    cell: tuple[int, int],
) -> tuple[float, int]:
    """Return (area_km2, cell_count) for a direct BFS from ``cell``."""
    vt, cnt = delin._traverse_upstream_bfs(tile_key, cell)  # noqa: SLF001
    return cd_del._compute_visited_area_km2(vt), cnt  # noqa: SLF001


def _write_elevation_tiles(
    directory: Path,
    tiles: dict[str, np.ndarray],
) -> ElevationTiles:
    """Write elevation tile arrays into ``directory`` and return loader."""
    directory.mkdir(parents=True, exist_ok=True)
    for fname, arr in tiles.items():
        np.save(directory / fname, arr)
    return ElevationTiles(directory)


def _write_hydrorivers_shp(
    shp_path: Path,
    reaches: list[dict[str, Any]],
) -> Path:
    """Write a synthetic HydroRIVERS shapefile with sensible defaults."""
    shp_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    geoms: list[LineString] = []
    for rec in reaches:
        geoms.append(rec['geometry'])
        rid = int(rec['HYRIV_ID'])
        rows.append(
            {
                'HYRIV_ID': rid,
                'NEXT_DOWN': int(rec.get('NEXT_DOWN', 0)),
                'MAIN_RIV': int(rec.get('MAIN_RIV', rid)),
                'LENGTH_KM': float(rec.get('LENGTH_KM', 2.0)),
                'DIST_DN_KM': float(rec.get('DIST_DN_KM', 0.0)),
                'DIST_UP_KM': float(rec.get('DIST_UP_KM', 2.0)),
                'CATCH_SKM': float(rec.get('CATCH_SKM', 1.0)),
                'UPLAND_SKM': float(rec.get('UPLAND_SKM', 1.0)),
                'DIS_AV_CMS': float(rec.get('DIS_AV_CMS', 1.0)),
                'ORD_STRA': int(rec.get('ORD_STRA', 2)),
                'ORD_CLAS': int(rec.get('ORD_CLAS', 1)),
                'ORD_FLOW': int(rec.get('ORD_FLOW', 5)),
                'HYBAS_L12': int(rec.get('HYBAS_L12', rid)),
            }
        )
    gpd.GeoDataFrame(rows, geometry=geoms, crs='EPSG:4326').to_file(shp_path)
    return shp_path


def _write_hydrobasins_shp(
    basins_dir: Path, filename: str = 'hybas_na_lev12_v1c.shp'
) -> Path:
    """Write a 2-unit synthetic HydroBASINS shapefile."""
    basins_dir.mkdir(parents=True, exist_ok=True)
    out_shp = basins_dir / filename
    gpd.GeoDataFrame(
        {
            'HYBAS_ID': [1001, 1002],
            'NEXT_DOWN': [1002, 0],
            'NEXT_SINK': [1002, 1002],
            'MAIN_BAS': [1002, 1002],
            'DIST_SINK': [3.0, 0.0],
            'DIST_MAIN': [3.0, 0.0],
            'SUB_AREA': [1.2, 1.5],
            'UP_AREA': [1.2, 2.7],
            'PFAF_ID': [71201, 71202],
            'ENDO': [0, 0],
            'COAST': [0, 0],
            'ORDER': [2, 3],
            'SORT': [1, 2],
        },
        geometry=[
            box(-88.79, 39.68, -88.77, 39.70),
            box(-88.79, 39.66, -88.77, 39.68),
        ],
        crs='EPSG:4326',
    ).to_file(out_shp)
    return out_shp


def _reset_c_lib(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reset module-level C BFS state cleanly."""
    monkeypatch.setattr(c_bfs_mod, '_C_BFS_STATE', c_bfs_mod._CBfsState())  # noqa: SLF001


def _make_stream_response(
    payload: bytes,
    *,
    status_code: int = 200,
    headers: dict[str, str] | None = None,
) -> MagicMock:
    """Create a mock streaming ``requests.Response`` object."""
    resp = MagicMock()
    resp.status_code = status_code
    resp.headers = headers or {}
    resp.content = payload
    resp.iter_content.return_value = [payload] if payload else []
    resp.raise_for_status.return_value = None
    resp.close.return_value = None
    return resp


def test_tile_key_filename_and_frozen_descriptors() -> None:
    """Verify tile key formatting, coverage alignment, and public exports."""
    assert Partition is not None
    assert Reach is not None
    assert UnitCatchment is not None
    assert BaseUnitCatchmentLayer is not None
    assert CredentialsProtocol is not None

    lat_top, lon_left = latlon_to_tile_key(39.6828, -88.7729)
    assert (lat_top, lon_left) == (40, -90)
    assert tile_key_to_filename(lat_top, lon_left) == 'n40w090.npy'

    lat_s, lon_e = latlon_to_tile_key(-12.4, 25.6)
    assert (lat_s, lon_e) == (-10, 25)
    assert tile_key_to_filename(lat_s, lon_e) == 's10e025.npy'

    assert not is_tile_in_coverage(41, -90)
    assert not is_tile_in_coverage(40, -89)
    assert isinstance(INFLOW_MAP, tuple)
    assert HYDROSHEDS_90M.public_tiles_uri is None
    assert MERIT_HYDRO_90M.public_tiles_uri is None
    with pytest.raises(TypeError, match='does not support item assignment'):
        DEM_DATASETS['x'] = HYDROSHEDS_90M  # type: ignore[index]
    with pytest.raises(TypeError, match='does not support item assignment'):
        DEM_ALIASES['x'] = 'hydrosheds_90m'  # type: ignore[index]
    with pytest.raises(TypeError, match='Expected a DemDataset or str'):
        resolve_dem_dataset(123)  # type: ignore[arg-type]


def test_get_required_tiles_for_bbox_exact_and_borders() -> None:
    """Bbox tile lookup returns exact count without over-stepping bounds."""
    assert get_required_tiles_for_bbox(36.0, -89.0, 39.0, -86.0) == {(40, -90)}
    assert get_required_tiles_for_bbox(
        56.0, -89.0, 59.0, -86.0, dataset=HYDROSHEDS_90M
    ) == {(60, -90)}
    assert get_required_tiles_for_bbox(
        86.0, 11.0, 89.0, 14.0, dataset=MERIT_HYDRO_90M
    ) == {(90, 10)}
    assert get_required_tiles_for_bbox(
        34.9, -90.1, 35.1, -89.9, dataset=HYDROSHEDS_90M
    ) == {(35, -95), (35, -90), (40, -95), (40, -90)}
    assert (
        get_required_tiles_for_bbox(
            70.0, 10.0, 80.0, 15.0, dataset=HYDROSHEDS_90M
        )
        == set()
    )

    with pytest.raises(ValueError, match='min_lat'):
        get_required_tiles_for_bbox(40.0, -90.0, 35.0, -85.0)
    with pytest.raises(ValueError, match='min_lon'):
        get_required_tiles_for_bbox(35.0, -80.0, 40.0, -90.0)


def test_parse_coord_str_and_explicit_paths() -> None:
    """Validate coordinate parsing and explicit tile-source requirements."""
    lat, lon = parse_coord_str('39.6828,-88.7729')
    assert pytest.approx(lat, abs=1e-4) == 39.6828
    assert pytest.approx(lon, abs=1e-4) == -88.7729

    lat2, lon2 = parse_coord_str('40.5   -86.2')
    assert pytest.approx(lat2, abs=1e-4) == 40.5
    assert pytest.approx(lon2, abs=1e-4) == -86.2

    with pytest.raises(ValueError, match='Invalid coordinate format'):
        parse_coord_str('invalid_coord')
    with pytest.raises(ValueError, match='explicit tile source is required'):
        DemDelineator()
    with pytest.raises(ValueError, match='explicit cache_dir is required'):
        DemDelineator(gcs_uri='gs://test-bucket/tiles')


def test_load_coords_csv_strict_columns_leading_zeros_and_caravan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify CSV loading, leading-zero ID preservation, and Caravan crawl."""
    csv_file = tmp_path / 'test_coords.csv'
    with csv_file.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['gauge_id', 'latitude', 'longitude'])
        writer.writerow(['01013500', '39.6828', '-88.7729'])
        writer.writerow(['', '40.4172', '-86.8858'])

    coords, ids = load_coords_from_csv(csv_file)
    assert len(coords) == 2
    assert ids == ['01013500', None]
    assert pytest.approx(coords[0][0], abs=1e-4) == 39.6828

    monkeypatch.chdir(tmp_path)
    for missing_name in ('coordinates.csv', 'caravan', 'caravan_coordinates'):
        with pytest.raises(FileNotFoundError, match='does not exist'):
            load_coords_from_file(missing_name)

    survey_csv = tmp_path / 'survey.csv'
    pd.DataFrame(
        {
            'survey_year': [1999.0],
            'max_flow': [500.0],
            'latitude': [39.6828],
            'longitude': [-88.7729],
        }
    ).to_csv(survey_csv, index=False)
    s_coords, _ = load_coords_from_file(survey_csv)
    assert pytest.approx(s_coords[0][0], abs=1e-4) == 39.6828

    bad_csv = tmp_path / 'bbox.csv'
    pd.DataFrame({'xmin': [1.0], 'ymin': [2.0]}).to_csv(bad_csv, index=False)
    with pytest.raises(ValueError, match='explicit lat column'):
        load_coords_from_file(bad_csv)

    ambig_csv = tmp_path / 'ambig.csv'
    pd.DataFrame(
        {'lat': [10.0], 'latitude': [39.6828], 'longitude': [-88.7729]}
    ).to_csv(ambig_csv, index=False)
    with pytest.raises(ValueError, match='Ambiguous lat columns'):
        load_coords_from_file(ambig_csv)

    attr_dir = tmp_path / 'caravan_root' / 'attributes' / 'camels'
    attr_dir.mkdir(parents=True)
    pd.DataFrame(
        {
            'gauge_id': ['camels_01013500'],
            'gauge_lat': [39.6828],
            'gauge_lon': [-88.7729],
        }
    ).to_csv(attr_dir / 'attributes_other_camels.csv', index=False)
    c_coords, c_ids = load_coords_from_file(tmp_path / 'caravan_root')
    assert c_ids == ['camels_01013500']
    assert pytest.approx(c_coords[0][0], abs=1e-4) == 39.6828


@pytest.mark.parametrize('backend', ['numpy', 'c'])
def test_dem_traversal_cross_tile_and_max_cells(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    """Verify single-tile, cross-tile seam, and max_cells on C and NumPy."""
    if backend == 'numpy':
        monkeypatch.setattr(cd_del, 'get_c_bfs_lib', lambda: None)
    else:
        _reset_c_lib(monkeypatch)

    south = np.zeros((TILE_CELLS, TILE_CELLS), dtype=np.uint8)
    north = np.zeros((TILE_CELLS, TILE_CELLS), dtype=np.uint8)
    col = 1200
    for row in (0, 1, 2):
        south[row, col] = _SOUTH_D8
    for row in (TILE_CELLS - 1, TILE_CELLS - 2, TILE_CELLS - 3):
        north[row, col] = _SOUTH_D8
    south[99, 100] = _SOUTH_D8
    south[98, 100] = _SOUTH_D8
    south[99, 101] = _WEST_D8
    tiles_dir = tmp_path / 'tiles'
    _write_d8_tile(tiles_dir, 'n40w090.npy', south)
    _write_d8_tile(tiles_dir, 'n45w090.npy', north)

    delineator = DemDelineator(tiles_dir=tiles_dir)
    single = delineator.delineate(
        lat=40.0 - 100.0 * RES_DEG,
        lon=-90.0 + 100.0 * RES_DEG,
        snap_window_cells=1,
    )
    assert single['properties']['upstream_cells_count'] == 4
    assert single['properties']['area_km2'] > 0
    assert single['geometry']['type'] in ('Polygon', 'MultiPolygon')
    assert is_tile_available(40, -90, tiles_dir)
    assert list_available_tiles(tiles_dir) == ['n40w090.npy', 'n45w090.npy']
    assert 'river_name' not in single['properties']['reach_attributes']
    assert 'stream_order' not in single['properties']['reach_attributes']
    assert single['properties']['catchment_id'].startswith('catchment_dem_n')
    assert '_w' in single['properties']['catchment_id']

    seam_lat = 40.0 - 3 * RES_DEG
    seam_lon = -90.0 + col * RES_DEG
    cross = delineator.delineate(
        lat=seam_lat, lon=seam_lon, snap_window_cells=0
    )
    assert cross['properties']['upstream_cells_count'] == 7
    assert cross['properties']['tiles_spanned_count'] == 2

    with pytest.raises(CatchmentCoverageError, match='exceeded max_cells=5'):
        delineator.delineate(
            lat=seam_lat, lon=seam_lon, snap_window_cells=0, max_cells=5
        )
    with pytest.raises(ValueError, match='non-negative'):
        delineator.delineate(
            lat=seam_lat, lon=seam_lon, snap_window_cells=0, max_cells=-1
        )


def test_delineator_floor_pixel_indexing_and_cell_center_outlet(
    tmp_path: Path,
) -> None:
    """0.75 inside cell (100, 150) maps to (100, 150) & outlet lies inside."""
    arr = np.zeros((TILE_CELLS, TILE_CELLS), dtype=np.uint8)
    arr[99, 150] = _SOUTH_D8
    arr[100, 149] = _EAST_D8
    _write_d8_tile(tmp_path, 'n40w090.npy', arr)

    delin = DemDelineator(tiles_dir=tmp_path)
    lat_in = 40.0 - 100.75 * RES_DEG
    lon_in = -90.0 + 150.75 * RES_DEG

    assert cd_del._latlon_to_cell(40.0, -90.0, 40.0, -90.0) == (0, 0)  # noqa: SLF001
    assert cd_del._latlon_to_cell(35.0, -85.0, 40.0, -90.0) == (5999, 5999)  # noqa: SLF001
    assert cd_del._latlon_to_cell(lat_in, lon_in, 40.0, -90.0) == (100, 150)  # noqa: SLF001

    feat = delin.delineate(lat=lat_in, lon=lon_in, snap_window_cells=0)
    outlet = feat['properties']['outlet']
    assert outlet['reach_id'] == 'DEM_100_150'
    expected_lat = round(40.0 - 100.5 * RES_DEG, 5)
    expected_lon = round(-90.0 + 150.5 * RES_DEG, 5)
    assert outlet['latitude'] == expected_lat
    assert outlet['longitude'] == expected_lon
    poly = shape(feat['geometry'])
    assert poly.contains(Point(outlet['longitude'], outlet['latitude']))


def test_shared_cache_dir_isolates_dem_datasets(tmp_path: Path) -> None:
    """Shared cache_dir stores hydrosheds_90m and merit_hydro_90m separately."""
    shared_cache = tmp_path / 'shared_cache'

    hs_arr = np.zeros((TILE_CELLS, TILE_CELLS), dtype=np.uint8)
    hs_arr[99, 100] = _SOUTH_D8
    merit_arr = np.zeros((TILE_CELLS, TILE_CELLS), dtype=np.uint8)
    merit_arr[99, 100] = _SOUTH_D8
    merit_arr[98, 100] = _SOUTH_D8
    merit_arr[97, 100] = _SOUTH_D8

    def _hs_fetcher(lat_top: int, lon_left: int, target_dir: Path) -> Path:
        return _write_d8_tile(
            target_dir, tile_key_to_filename(lat_top, lon_left), hs_arr
        )

    def _merit_fetcher(lat_top: int, lon_left: int, target_dir: Path) -> Path:
        return _write_d8_tile(
            target_dir, tile_key_to_filename(lat_top, lon_left), merit_arr
        )

    hs_delin = DemDelineator(
        dataset=HYDROSHEDS_90M,
        cache_dir=shared_cache,
        tile_fetcher=_hs_fetcher,
    )
    merit_delin = DemDelineator(
        dataset=MERIT_HYDRO_90M,
        cache_dir=shared_cache,
        tile_fetcher=_merit_fetcher,
    )

    lat = 40.0 - 100.5 * RES_DEG
    lon = -90.0 + 100.5 * RES_DEG
    hs_feat = hs_delin.delineate(lat=lat, lon=lon, snap_window_cells=0)
    merit_feat = merit_delin.delineate(lat=lat, lon=lon, snap_window_cells=0)

    assert (shared_cache / 'hydrosheds_90m' / 'n40w090.npy').is_file()
    assert (shared_cache / 'merit_hydro_90m' / 'n40w090.npy').is_file()
    assert hs_feat['properties']['upstream_cells_count'] == 2
    assert merit_feat['properties']['upstream_cells_count'] == 4

    hs_delin.clean_created_cache()
    assert not (shared_cache / 'hydrosheds_90m' / 'n40w090.npy').exists()
    assert (shared_cache / 'merit_hydro_90m' / 'n40w090.npy').is_file()


def test_missing_tile_aborts_single_and_continues_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Single delineation raises FileNotFoundError; batch emits MISSING."""
    assert not issubclass(CatchmentCoverageError, FileNotFoundError)

    empty_dir = tmp_path / 'empty'
    empty_dir.mkdir()
    with pytest.raises(
        FileNotFoundError, match=r'Missing flow direction tile.*n40w090\.npy'
    ):
        DemDelineator(tiles_dir=empty_dir).delineate_point(
            lat=39.6828, lon=-88.7729
        )

    south = np.zeros((TILE_CELLS, TILE_CELLS), dtype=np.uint8)
    col = 1200
    for row in (0, 1, 2):
        south[row, col] = _SOUTH_D8
    tiles_dir = tmp_path / 'partial'
    _write_d8_tile(tiles_dir, 'n40w090.npy', south)

    lat = 40.0 - 3 * RES_DEG
    lon = -90.0 + col * RES_DEG
    local_delin = DemDelineator(tiles_dir=tiles_dir)
    with pytest.raises(FileNotFoundError, match=r'n45w090\.npy'):
        local_delin.delineate_point(lat=lat, lon=lon, snap_window_cells=0)
    with pytest.raises(FileNotFoundError, match=r'n45w090\.npy'):
        local_delin.delineate(
            lat=lat, lon=lon, snap_window_cells=0, expected_area_km2=0.50
        )

    # Batch delineation degrades missing ocean/neighbor tile into MISSING_DATA.
    fc = local_delin.delineate_batch(
        coords=[(39.5, -89.5), (lat, lon)],
        ids=['ok_basin', 'missing_neighbor'],
        snap_window_cells=0,
    )
    assert fc['features'][0]['properties']['status'] == 'SUCCESS'
    assert fc['features'][1]['geometry'] is None
    assert 'n45w090.npy' in fc['features'][1]['properties']['status']
    assert str(tiles_dir) not in fc['features'][1]['properties']['status']

    def _fail_download(*_args: object, **_kwargs: object) -> Path:
        raise RuntimeError('Simulated GCS 503 failure')

    monkeypatch.setattr(cd_del, 'download_tile_from_gcs', _fail_download)
    gcs_delin = DemDelineator(
        gcs_uri='gs://test-bucket/tiles', cache_dir=tiles_dir
    )
    with pytest.raises(RuntimeError, match='Simulated GCS 503 failure'):
        gcs_delin.delineate(lat=lat, lon=lon, snap_window_cells=0)


def test_delineate_batch_missing_in_means_nan_out(tmp_path: Path) -> None:
    """Out-of-coverage or NaN coords emit MISSING_DATA with non-null IDs."""
    _write_d8_tile(tmp_path)
    delineator = DemDelineator(tiles_dir=tmp_path)
    coords = [(39.6828, -88.7729), (65.0, -150.0), (float('nan'), -88.0)]
    ids = ['valid_1', 'ooc_north', None]
    fc = delineator.delineate_batch(coords=coords, ids=ids)

    assert len(fc['features']) == 3
    assert fc['features'][0]['geometry'] is not None
    assert fc['features'][0]['properties']['status'] == 'SUCCESS'

    for missing_feat in fc['features'][1:]:
        assert missing_feat['geometry'] is None
        assert math.isnan(missing_feat['properties']['area_km2'])
        assert missing_feat['properties']['status'].startswith('MISSING_DATA')
        assert missing_feat['properties']['catchment_id']
        assert missing_feat['properties']['gauge_id']

    incomplete_feat = {
        'type': 'Feature',
        'properties': {'catchment_id': 'g1'},
        'geometry': {'type': 'Polygon', 'coordinates': []},
    }
    with pytest.raises(KeyError, match='missing required area'):
        _sanitize_feature_for_export(incomplete_feat)


def test_cli_coords_negative_unknown_ext_and_idless_csv(
    tmp_path: Path,
) -> None:
    """Test RFC 8259 JSON, negative --coords, and ID-less CSV outputs."""
    tiles_dir = tmp_path / 'tiles'
    _write_d8_tile(tiles_dir)
    _write_d8_tile(tiles_dir, 's30e150.npy')

    out_coords = tmp_path / 'coords_out.geojson'
    rc = main(
        [
            '--coords',
            '39.6828,-88.7729',
            '65.0,-150.0',
            '--tiles-dir',
            str(tiles_dir),
            '-o',
            str(out_coords),
        ]
    )
    assert rc == 0
    raw_coords = out_coords.read_text(encoding='utf-8')
    assert 'NaN' not in raw_coords
    assert 'Infinity' not in raw_coords

    def _reject_non_finite(token: str) -> Any:  # noqa: ANN401
        raise AssertionError(f'Non-RFC-8259 JSON constant found: {token}')

    parsed = json.loads(raw_coords, parse_constant=_reject_non_finite)
    assert len(parsed['features']) == 2
    assert parsed['features'][0]['geometry'] is not None
    missing = parsed['features'][1]
    assert missing['geometry'] is None
    assert missing['properties']['gauge_id'].startswith('catchment_dem_n65')
    assert missing['properties']['area'] is None
    assert missing['properties']['gauge_lat'] is None

    # Negative latitude in --coords must not be parsed as an unknown CLI flag.
    out_neg = tmp_path / 'neg_coords.geojson'
    rc_neg = main(
        [
            '--coords',
            '-33.1,151.2',
            '--tiles-dir',
            str(tiles_dir),
            '-o',
            str(out_neg),
        ]
    )
    assert rc_neg == 0
    neg_fc = json.loads(out_neg.read_text(encoding='utf-8'))
    assert len(neg_fc['features']) == 1
    assert neg_fc['features'][0]['geometry'] is not None

    idless_csv = tmp_path / 'idless.csv'
    pd.DataFrame(
        {
            'latitude': [39.6828, 65.0, float('nan')],
            'longitude': [-88.7729, -150.0, -88.0],
        }
    ).to_csv(idless_csv, index=False)
    out_csv = tmp_path / 'csv_out.geojson'
    rc2 = main(
        [
            '--csv',
            str(idless_csv),
            '--tiles-dir',
            str(tiles_dir),
            '-o',
            str(out_csv),
        ]
    )
    assert rc2 == 0
    parsed_csv = json.loads(
        out_csv.read_text(encoding='utf-8'), parse_constant=_reject_non_finite
    )
    assert len(parsed_csv['features']) == 3
    assert parsed_csv['features'][2]['properties']['gauge_id'] == (
        'catchment_dem_nan_w880000'
    )
    assert parsed_csv['features'][2]['properties']['area'] is None

    assert main(['--lat', '39.68', '--tiles-dir', str(tiles_dir)]) == 1


def test_clean_cache_preserves_preexisting_tiles_and_fetcher_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--clean-cache preserves user tiles_dir and pre-existing cache tiles."""
    user_tiles_dir = tmp_path / 'user_tiles'
    _write_d8_tile(user_tiles_dir)
    user_readme = user_tiles_dir / 'USER_NOTES.txt'
    user_readme.write_text('do not delete', encoding='utf-8')

    rc = main(
        [
            '--lat',
            '39.6828',
            '--lon',
            '-88.7729',
            '--tiles-dir',
            str(user_tiles_dir),
            '--clean-cache',
            '-o',
            str(tmp_path / 'out_local.geojson'),
        ]
    )
    assert rc == 0
    assert user_readme.is_file()
    assert (user_tiles_dir / 'n40w090.npy').is_file()

    empty_tiles = tmp_path / 'empty_tiles'
    empty_tiles.mkdir()
    fetcher_cache = tmp_path / 'fetcher_cache'
    preexisting_tile = _write_d8_tile(
        fetcher_cache / 'hydrosheds_90m', 'n40w090.npy'
    )
    fetcher_calls: list[tuple[int, int]] = []

    def _fetcher(lat_top: int, lon_left: int, target_dir: Path) -> Path:
        fetcher_calls.append((lat_top, lon_left))
        return _write_d8_tile(
            target_dir, tile_key_to_filename(lat_top, lon_left)
        )

    delin_f = DemDelineator(
        tiles_dir=empty_tiles,
        cache_dir=fetcher_cache,
        tile_fetcher=_fetcher,
    )
    delin_f.delineate(lat=39.6828, lon=-88.7729, snap_window_cells=1)
    assert fetcher_calls == []
    delin_f.get_tile(45, -90)
    assert fetcher_calls == [(45, -90)]
    delin_f.clean_created_cache()
    assert preexisting_tile.is_file()
    assert not (fetcher_cache / 'hydrosheds_90m' / 'n45w090.npy').exists()

    cache_dir = tmp_path / 'gcs_cache'
    cache_dir.mkdir()
    preexisting = cache_dir / 'keep_me.txt'
    preexisting.write_text('keep', encoding='utf-8')

    def _mock_dl(
        lat_top: int,
        lon_left: int,
        target_dir: str | Path,
        source_uri: str,
        *,
        created_files: set[Path] | None = None,
    ) -> Path:
        del source_uri
        path = _write_d8_tile(
            Path(target_dir), tile_key_to_filename(lat_top, lon_left)
        )
        if created_files is not None:
            created_files.add(path)
        return path

    monkeypatch.setattr(cd_del, 'download_tile_from_gcs', _mock_dl)
    rc2 = main(
        [
            '--lat',
            '39.6828',
            '--lon',
            '-88.7729',
            '--gcs-uri',
            'gs://test-bucket/tiles',
            '--cache-dir',
            str(cache_dir),
            '--clean-cache',
            '-o',
            str(tmp_path / 'out_gcs.geojson'),
        ]
    )
    assert rc2 == 0
    assert preexisting.is_file()
    assert not (cache_dir / 'hydrosheds_90m' / 'n40w090.npy').exists()


def test_cli_preserve_caravan_dirs_upfront_validation_and_guards(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify Caravan exports, upfront ID validation, and traversal guards."""
    tiles_dir = tmp_path / 'tiles'
    _write_d8_tile(tiles_dir)

    # Invalid Caravan ID must fail upfront BEFORE checking tiles_dir!
    bad_csv = tmp_path / 'bad_caravan.csv'
    pd.DataFrame(
        {
            'gauge_id': ['bad_id_no_valid_prefix', '../evil_01'],
            'gauge_lat': [39.6828, 38.3333],
            'gauge_lon': [-88.7729, -86.8858],
        }
    ).to_csv(bad_csv, index=False)
    rc_bad_caravan = main(
        [
            '--csv',
            str(bad_csv),
            '--tiles-dir',
            str(tmp_path / 'nonexistent_tiles_dir'),
            '--output-dir',
            str(tmp_path / 'caravan_bad_out'),
            '--preserve-caravan-dirs',
        ]
    )
    assert rc_bad_caravan == 1
    assert 'Invalid Caravan subdataset name' in capsys.readouterr().err

    csv_file = tmp_path / 'caravan_multi.csv'
    pd.DataFrame(
        {
            'gauge_id': ['camels_01013500', 'grdc_6340110'],
            'gauge_lat': [39.6828, 38.3333],
            'gauge_lon': [-88.7729, -86.8858],
        }
    ).to_csv(csv_file, index=False)

    out_dir = tmp_path / 'caravan_root'
    rc = main(
        [
            '--csv',
            str(csv_file),
            '--tiles-dir',
            str(tiles_dir),
            '--output-dir',
            str(out_dir),
            '--preserve-caravan-dirs',
            '--format',
            'geoparquet',
        ]
    )
    assert rc == 0
    camels_pq = (
        out_dir / 'shapefiles' / 'camels' / 'camels_basin_shapes.geoparquet'
    )
    assert camels_pq.is_file()
    assert (
        out_dir / 'shapefiles' / 'grdc' / 'grdc_basin_shapes.geoparquet'
    ).is_file()
    assert list(gpd.read_parquet(camels_pq)['gauge_id']) == ['camels_01013500']

    assert _extract_caravan_subdataset('camels_01013500') == 'camels'
    assert (
        _extract_caravan_subdataset('CARAVAN_camels-us_01013500') == 'camels-us'
    )
    for bad_id in (
        '../../../../var/pwn_001',
        'foo/bar_01',
        '.._01',
        '.hidden_01',
        r'camels\evil_01',
        'CARAVAN_../escape_01',
        'con_01',
        'nul_01',
    ):
        with pytest.raises(ValueError, match='Invalid Caravan subdataset name'):
            _extract_caravan_subdataset(bad_id)

    base_out = tmp_path / 'out_guard'
    with pytest.raises(ValueError, match='Invalid Caravan subdataset name'):
        _write_partition_outputs(
            target_folder=str(base_out),
            subdataset='../escape',
            sanitized_features=[],
            formats=['geojson'],
            base_dir=base_out,
        )
    with pytest.raises(ValueError, match='outside output directory'):
        _write_partition_outputs(
            target_folder=str(tmp_path / 'outside'),
            subdataset='safe-ds',
            sanitized_features=[],
            formats=['geojson'],
            base_dir=base_out,
        )

    if sys.platform != 'win32':
        outside = tmp_path / 'sym_outside'
        outside.mkdir()
        sym_out = tmp_path / 'sym_out'
        sym_out.mkdir()
        (sym_out / 'shapefiles').symlink_to(outside)
        rc_sym = main(
            [
                '--csv',
                str(csv_file),
                '--tiles-dir',
                str(tiles_dir),
                '--output-dir',
                str(sym_out),
                '--preserve-caravan-dirs',
                '--format',
                'geojson',
            ]
        )
        assert rc_sym == 1
        assert 'Refusing to write partition' in capsys.readouterr().err


def test_gcs_helpers() -> None:
    """Verify GCS URI detection and normalization helpers."""
    assert is_gcs_path('gs://bucket/path')
    assert is_gcs_path('gcs://bucket/path')
    assert not is_gcs_path('/local/path')
    assert normalize_gcs_path('gs:/bucket/path') == 'gs://bucket/path'
    with pytest.raises(ValueError, match='Cannot normalize'):
        normalize_gcs_path('')


def test_area_hint_snapping_max_cells_and_error_logging(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify area-hint snapping, max_cells skipping, and ERROR logging."""
    tile_arr = np.zeros((TILE_CELLS, TILE_CELLS), dtype=np.uint8)
    tile_arr[99, 100] = _SOUTH_D8
    tile_arr[98, 100] = _SOUTH_D8
    for row in range(71, 101):
        tile_arr[row, 135] = _SOUTH_D8
    for row in range(10, 181):
        tile_arr[row, 200] = _SOUTH_D8
    for row in range(171, 181):
        tile_arr[row, 220] = _SOUTH_D8
    _write_d8_tile(tmp_path, 'n40w090.npy', tile_arr)

    delin = DemDelineator(tiles_dir=tmp_path)
    lat = 40.0 - 100 * RES_DEG
    lon = -90.0 + 100 * RES_DEG
    assert (
        delin.delineate(lat=lat, lon=lon, snap_window_cells=12)['properties'][
            'upstream_cells_count'
        ]
        == 3
    )
    with_hint = delin.delineate(
        lat=lat,
        lon=lon,
        snap_window_cells=12,
        expected_area_km2=0.20,
        area_tolerance=0.40,
    )
    assert with_hint['properties']['upstream_cells_count'] == 30

    vt_over, cnt_over = delin._traverse_upstream_bfs(  # noqa: SLF001
        (40, -90), (180, 200), max_cells=25, abort_on_limit=False
    )
    assert vt_over == {}
    assert cnt_over == -1
    feat_cap = delin.delineate(
        lat=40.0 - 180 * RES_DEG,
        lon=-90.0 + 200 * RES_DEG,
        snap_window_cells=5,
        max_cells=25,
        expected_area_km2=0.064,
        area_tolerance=0.25,
    )
    assert feat_cap['properties']['upstream_cells_count'] == 10

    with (
        caplog.at_level(logging.ERROR),
        pytest.raises(CatchmentAreaMismatchError, match='AREA HINT FAILURE'),
    ):
        delin.delineate(
            lat=lat,
            lon=lon,
            expected_area_km2=5000.0,
            catchment_id='bad_gauge_99',
        )
    assert '[AREA HINT FAILURE]' in caplog.text
    assert 'bad_gauge_99' in caplog.text

    out_file = tmp_path / 'should_not_exist.geojson'
    rc = main(
        [
            '--lat',
            str(lat),
            '--lon',
            str(lon),
            '--tiles-dir',
            str(tmp_path),
            '--expected-area',
            '5000.0',
            '-o',
            str(out_file),
        ]
    )
    assert rc == 1
    assert not out_file.exists()


def test_area_hint_high_lat_probe_cap_and_window_bound(tmp_path: Path) -> None:
    """High-lat probe_cap accepts in-range matches and trace stays in window."""
    high_tile = np.zeros((TILE_CELLS, TILE_CELLS), dtype=np.uint8)
    high_tile[119, 100] = _SOUTH_D8
    high_tile[121:5501, 140] = _NORTH_D8
    high_tile[5300:5500, 141:156] = _WEST_D8
    _write_d8_tile(tmp_path, 'n80w090.npy', high_tile)

    merit_delin = DemDelineator(tiles_dir=tmp_path, dataset=MERIT_HYDRO_90M)
    lat_hi = 80.0 - 120 * RES_DEG
    lon_hi = -90.0 + 100 * RES_DEG
    true_area, true_cnt = _bfs_area(merit_delin, (80, -90), (120, 140))
    cell_area_hi = (RES_DEG * 111.0) ** 2 * math.cos(math.radians(lat_hi))
    tol = 0.08
    min_cells_hi = int((true_area / cell_area_hi) * 0.95 * (1.0 - tol))
    assert true_cnt < min_cells_hi

    matched = merit_delin.delineate(
        lat=lat_hi,
        lon=lon_hi,
        snap_window_cells=5,
        expected_area_km2=true_area,
        area_tolerance=tol,
    )
    assert abs(matched['properties']['area_km2'] - true_area) / true_area <= tol
    assert (
        true_cnt - 80
        <= matched['properties']['upstream_cells_count']
        <= true_cnt
    )

    pole_tile = np.zeros((TILE_CELLS, TILE_CELLS), dtype=np.uint8)
    pole_tile[5399, 100] = _SOUTH_D8
    pole_tile[100:5400, 140] = _SOUTH_D8
    pole_tile[100:350, 141:166] = _WEST_D8
    _write_d8_tile(tmp_path, 'n80w090.npy', pole_tile)
    merit_pole = DemDelineator(tiles_dir=tmp_path, dataset=MERIT_HYDRO_90M)
    pole_area, pole_cnt = _bfs_area(merit_pole, (80, -90), (5400, 140))
    pole_hit = merit_pole.delineate(
        lat=80.0 - 5400 * RES_DEG,
        lon=-90.0 + 100 * RES_DEG,
        snap_window_cells=5,
        expected_area_km2=pole_area,
        area_tolerance=0.05,
    )
    assert (
        abs(pole_hit['properties']['area_km2'] - pole_area) / pole_area <= 0.05
    )
    assert pole_hit['properties']['upstream_cells_count'] >= pole_cnt - 80

    mid_tile = np.zeros((TILE_CELLS, TILE_CELLS), dtype=np.uint8)
    mid_tile[100, 100:250] = _EAST_D8
    mid_tile[101:201, 250] = _NORTH_D8
    mid_tile[131:156, 100:110] = _WEST_D8
    mid_tile[131:156, 100] = _NORTH_D8
    _write_d8_tile(tmp_path, 'n40w090.npy', mid_tile)

    delin = DemDelineator(tiles_dir=tmp_path)
    close_area, close_cnt = _bfs_area(delin, (40, -90), (130, 100))

    res = delin.delineate(
        lat=40.0 - 100 * RES_DEG,
        lon=-90.0 + 100 * RES_DEG,
        snap_window_cells=5,
        expected_area_km2=close_area,
        area_tolerance=0.10,
    )
    assert res['properties']['outlet']['reach_id'] in {
        'DEM_130_100',
        'DEM_131_100',
    }
    assert abs(res['properties']['upstream_cells_count'] - close_cnt) <= 1

    mid_tile[130:160, 100:115] = 0
    _write_d8_tile(tmp_path, 'n40w090.npy', mid_tile)
    delin_far = DemDelineator(tiles_dir=tmp_path)
    with pytest.raises(CatchmentAreaMismatchError, match='AREA HINT FAILURE'):
        delin_far.delineate(
            lat=40.0 - 100 * RES_DEG,
            lon=-90.0 + 100 * RES_DEG,
            snap_window_cells=5,
            expected_area_km2=close_area,
            area_tolerance=0.10,
        )


def test_dem_datasets_merit_high_lat_and_domain_boundaries(
    tmp_path: Path,
) -> None:
    """MERIT supports 60N-90N & -60S; HydroSHEDS enforces -56..60N."""
    assert resolve_dem_dataset('hydrosheds') == HYDROSHEDS_90M
    assert resolve_dem_dataset('merit') == MERIT_HYDRO_90M
    assert resolve_dem_dataset(MERIT_HYDRO_90M) == MERIT_HYDRO_90M
    with pytest.raises(ValueError, match='Unknown DEM dataset'):
        resolve_dem_dataset('nonexistent_dem')

    assert not is_coord_in_coverage(63.5, -145.2, dataset=HYDROSHEDS_90M)
    assert is_coord_in_coverage(63.5, -145.2, dataset=MERIT_HYDRO_90M)
    assert not is_tile_in_coverage(65, -150, dataset=HYDROSHEDS_90M)
    assert is_tile_in_coverage(65, -150, dataset=MERIT_HYDRO_90M)

    assert latlon_to_tile_key(39.5, 180.0) == (40, 175)
    assert latlon_to_tile_key(-60.0, 10.5, dataset=MERIT_HYDRO_90M) == (-55, 10)
    assert latlon_to_tile_key(39.5, 185.0) == (40, 185)
    assert latlon_to_tile_key(-65.0, 10.5, dataset=MERIT_HYDRO_90M) == (-65, 10)

    hi_arr = np.zeros((TILE_CELLS, TILE_CELLS), dtype=np.uint8)
    hi_arr[200:215, 300] = _SOUTH_D8
    _write_d8_tile(tmp_path, 'n65w150.npy', hi_arr)

    east_arr = np.zeros((TILE_CELLS, TILE_CELLS), dtype=np.uint8)
    east_arr[599, TILE_CELLS - 2] = _SOUTH_D8
    east_arr[600, TILE_CELLS - 3] = _EAST_D8
    _write_d8_tile(tmp_path, 'n40e175.npy', east_arr)

    south_arr = np.zeros((TILE_CELLS, TILE_CELLS), dtype=np.uint8)
    south_arr[TILE_CELLS - 3, 600] = _SOUTH_D8
    south_arr[TILE_CELLS - 4, 600] = _SOUTH_D8
    _write_d8_tile(tmp_path, 's55e010.npy', south_arr)

    hs_delin = DemDelineator(tiles_dir=tmp_path, dataset='hydrosheds_90m')
    with pytest.raises(
        CatchmentCoverageError,
        match=r'outside the global DEM coverage domain \(-56\.0° to 60\.0°',
    ):
        hs_delin.delineate_point(
            lat=65.0 - 210 * RES_DEG, lon=-150.0 + 300 * RES_DEG
        )

    _, _, _, best_c, start_key, _ = hs_delin.snap_outlet(
        lat=40.0 - 600 * RES_DEG, lon=180.0, snap_window_cells=0
    )
    assert start_key == (40, 175)
    assert best_c == TILE_CELLS - 1
    assert (
        hs_delin.delineate_point(
            lat=40.0 - 600 * RES_DEG, lon=180.0, snap_window_cells=2
        )['properties']['upstream_cells_count']
        >= 2
    )

    merit_delin = DemDelineator(tiles_dir=tmp_path, dataset='merit_hydro_90m')
    feat = merit_delin.delineate_point(
        lat=65.0 - 210 * RES_DEG,
        lon=-150.0 + 300 * RES_DEG,
        snap_window_cells=5,
    )
    assert feat['properties']['dem_id'] == 'merit_hydro_90m'
    assert feat['properties']['upstream_cells_count'] >= 10

    _, _, best_r, _, s_key, _ = merit_delin.snap_outlet(
        lat=-60.0, lon=10.0 + 600 * RES_DEG, snap_window_cells=0
    )
    assert s_key == (-55, 10)
    assert best_r == TILE_CELLS - 1


def test_elevation_tiles_global_grid_edges_and_validation(
    tmp_path: Path,
) -> None:
    """Verify ElevationTiles (-60S), GlobalElevationGrid bounds, and NaNs."""
    rng = np.random.default_rng(42)
    tile_arr = rng.integers(100, 200, size=(TILE_CELLS, TILE_CELLS)).astype(
        np.int16
    )
    tile_arr[10, 20] = -9999
    south_arr = np.full((TILE_CELLS, TILE_CELLS), 100, dtype=np.int16)
    south_arr[TILE_CELLS - 1, 0] = 420
    tiles = _write_elevation_tiles(
        tmp_path / 'elv_tiles',
        {'n40w090.npy': tile_arr, 's55e010.npy': south_arr},
    )

    assert tiles.has_tile(40, -90)
    nodata_lat = 40.0 - 10 * RES_DEG
    nodata_lon = -90.0 + 20 * RES_DEG
    assert np.isnan(
        tiles.sample(np.array([nodata_lat]), np.array([nodata_lon]))[0]
    )
    assert tiles.sample(np.array([-60.0]), np.array([10.0]))[
        0
    ] == pytest.approx(420.0)
    nan_out = tiles.sample(
        np.array([39.5, np.nan, np.inf, 39.5]),
        np.array([-89.5, -89.5, -89.5, np.nan]),
    )
    assert np.isfinite(nan_out[0])
    assert np.all(np.isnan(nan_out[1:]))

    reg_npy = tmp_path / 'reg.npy'
    np.save(reg_npy, tile_arr.astype(np.float32))
    reg_grid = GlobalElevationGrid(
        reg_npy,
        res_deg=5.0 / TILE_CELLS,
        top_lat=40.0,
        bottom_lat=35.0,
        left_lon=-90.0,
        right_lon=-85.0,
    )
    lats = np.array([39.999, 39.5, 38.001, 35.001])
    lons = np.array([-89.999, -89.5, -86.001, -85.001])
    np.testing.assert_allclose(
        tiles.sample(lats, lons), reg_grid.sample(lats, lons), equal_nan=True
    )

    with pytest.raises(ValueError, match='top_lat'):
        GlobalElevationGrid(reg_npy, res_deg=1.0, top_lat=10.0, bottom_lat=20.0)
    with pytest.raises(ValueError, match='right_lon'):
        GlobalElevationGrid(reg_npy, res_deg=1.0, left_lon=20.0, right_lon=10.0)
    bad_1d = tmp_path / 'bad_1d.npy'
    np.save(bad_1d, np.ones(10, dtype=np.float32))
    with pytest.raises(ValueError, match='non-empty 2D array'):
        GlobalElevationGrid(bad_1d, res_deg=1.0).sample(
            np.array([0.0]), np.array([0.0])
        )

    east_npy = tmp_path / 'east_regional.npy'
    east_grid_arr = np.full((20, 10), 150.0, dtype=np.float32)
    east_grid_arr[:, -1] = 333.0
    np.save(east_npy, east_grid_arr)
    east_grid = GlobalElevationGrid(
        east_npy,
        res_deg=1.0,
        top_lat=10.0,
        bottom_lat=-10.0,
        left_lon=170.0,
        right_lon=180.0,
    )
    e_out = east_grid.sample(
        np.array([0.0, np.nan, -np.inf]), np.array([180.0, 175.0, 175.0])
    )
    assert e_out[0] == pytest.approx(333.0)
    assert np.isnan(e_out[1])
    assert np.isnan(e_out[2])


def test_hydrobasins_level12_selection_and_rejection(tmp_path: Path) -> None:
    """HydroBasinsLayer selects lev12 alongside other levels & rejects bad."""
    mixed_ok = tmp_path / 'mixed_ok'
    _write_hydrobasins_shp(mixed_ok, 'hybas_na_lev12_v1c.shp')
    _write_hydrobasins_shp(mixed_ok, 'hybas_na_lev06_v1c.shp')
    layer = HydroBasinsLayer(mixed_ok)
    assert [p.name for p in layer.partitions] == ['hybas_na_lev12_v1c.shp']

    only_lev06 = tmp_path / 'only_lev06'
    _write_hydrobasins_shp(only_lev06, 'hybas_na_lev06_v1c.shp')
    with pytest.raises(ValueError, match='requires Level 12'):
        HydroBasinsLayer(only_lev06)

    custom_ok = tmp_path / 'custom_ok'
    _write_hydrobasins_shp(custom_ok, 'synthetic_units.shp')
    assert len(HydroBasinsLayer(custom_ok).partitions) == 1


def test_vector_delineator_bowtie_repair_and_partial_area_fallback() -> None:
    """Repair bowtie upstream units & recompute geodesic area on null area."""
    bowtie = Polygon(
        [(-88.79, 39.68), (-88.77, 39.70), (-88.77, 39.68), (-88.79, 39.70)]
    )
    assert not bowtie.is_valid
    outlet_box = box(-88.79, 39.66, -88.77, 39.68)

    class _FakeLayer:
        dataset = 'hydroatlas'

        def upstream_units(
            self, _unit_id: int, *, max_units: int | None = None
        ) -> list[UnitCatchment]:
            del max_units
            return [
                UnitCatchment(
                    unit_id=1001, next_down=1002, area_km2=0.0, geometry=bowtie
                ),
                UnitCatchment(
                    unit_id=1002,
                    next_down=0,
                    area_km2=5.0,
                    geometry=outlet_box,
                ),
            ]

        def get_unit(self, _unit_id: int) -> UnitCatchment:
            return UnitCatchment(
                unit_id=1002, next_down=0, area_km2=5.0, geometry=outlet_box
            )

        def try_locate_unit(self, _lat: float, _lon: float) -> int | None:
            return 1002

        def locate_unit(self, _lat: float, _lon: float) -> int:
            return 1002

    vec_delin = UnitCatchmentDelineator(_FakeLayer())
    res = vec_delin.delineate_ridgeline(1002)
    assert res.geometry.is_valid
    # Must fall back to geodesic area (~5.7 km2) instead of partial sum (5.0)!
    assert res.area_km2 == pytest.approx(5.7, abs=0.2)

    reach = LineString([(-88.78, 39.68), (-88.78, 39.66)])
    exact = vec_delin.delineate_exact_pour_point(1002, 39.67, -88.78, reach)
    assert exact.geometry.is_valid
    assert exact.area_km2 > 0.0


def test_hydrography_vector_clip_and_hybrid_delineation(
    tmp_path: Path,
) -> None:
    """Verify RiverNetwork, VectorCatchment, clip, & hybrid over/under-est."""
    rivers_shp = _write_hydrorivers_shp(
        tmp_path / 'rivers' / 'HydroRIVERS_v10_na.shp',
        [
            {
                'HYRIV_ID': 101,
                'NEXT_DOWN': 102,
                'MAIN_RIV': 102,
                'LENGTH_KM': 2.5,
                'DIST_DN_KM': 3.0,
                'CATCH_SKM': 1.2,
                'UPLAND_SKM': 1.2,
                'ORD_STRA': 2,
                'HYBAS_L12': 1001,
                'geometry': LineString([(-88.78, 39.70), (-88.78, 39.68)]),
            },
            {
                'HYRIV_ID': 102,
                'NEXT_DOWN': 0,
                'MAIN_RIV': 102,
                'LENGTH_KM': 3.0,
                'CATCH_SKM': 1.5,
                'UPLAND_SKM': 2.7,
                'ORD_STRA': 3,
                'HYBAS_L12': 1002,
                'geometry': LineString([(-88.78, 39.68), (-88.78, 39.66)]),
            },
        ],
    )
    basins_dir = tmp_path / 'basins'
    _write_hydrobasins_shp(basins_dir)
    dem_dir = tmp_path / 'dem'
    _write_d8_tile(dem_dir)

    network = RiverNetwork.from_hydrorivers(rivers_shp)
    reaches = network.query_reaches(
        (-88.80, 39.65, -88.75, 39.71), min_stream_order=1
    )
    assert len(reaches) == 2
    with pytest.raises(ValueError, match='must be finite'):
        network.query_reaches(min_upstream_area_km2=float('nan'))

    snap = network.snap_to_reach(39.67, -88.78)
    assert snap.reach.reach_id == 102

    unit_layer = HydroBasinsLayer(basins_dir)
    vec_delin = UnitCatchmentDelineator(unit_layer)
    vec_res = vec_delin.delineate_exact_pour_point(
        1002, snap.lat, snap.lon, snap.reach.geometry
    )
    assert vec_res.outlet_unit_id == 1002
    assert set(vec_res.unit_ids) == {1001, 1002}
    assert vec_res.area_km2 == pytest.approx(5.7, rel=1e-3)
    assert vec_res.geometry.bounds == (-88.79, 39.67, -88.77, 39.7)

    dup_line = LineString([(-88.78, 39.68), (-88.78, 39.68), (-88.78, 39.66)])
    clipped = clip_unit_catchment_to_pour_point(
        box(-88.79, 39.66, -88.77, 39.68), dup_line, 39.67, -88.78
    )
    assert clipped.bounds == pytest.approx((-88.79, 39.67, -88.77, 39.68))

    rev_line = LineString([(-88.78, 39.66), (-88.78, 39.68)])
    rev_res = vec_delin.delineate_exact_pour_point(
        1002, 39.67, -88.78, rev_line
    )
    assert rev_res.geometry.bounds == pytest.approx(
        (-88.79, 39.67, -88.77, 39.7)
    )

    bowtie = Polygon([(-1, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)])
    repaired = clip_unit_catchment_to_pour_point(
        bowtie, LineString([(0, 1), (0, -1)]), 0.0, 0.0
    )
    assert repaired.area > 0

    with pytest.raises(TypeError, match='Polygon or MultiPolygon'):
        clip_unit_catchment_to_pour_point(
            'not_a_poly',  # type: ignore[arg-type]
            dup_line,
            39.67,
            -88.78,
        )

    dem_delin = DemDelineator(tiles_dir=dem_dir)
    hyb_feat = delineate_hybrid(dem_delin, network, 39.6828, -88.7729)
    assert hyb_feat['type'] == 'Feature'
    assert hyb_feat['properties']['delineation_mode'] == 'hybrid'
    assert hyb_feat['properties']['area_km2'] == pytest.approx(0.0329, abs=1e-4)

    with pytest.raises(TypeError, match='unexpected keyword argument'):
        delineate_hybrid(
            dem_delin,
            network,
            39.6828,
            -88.7729,
            not_a_real_kwarg=True,  # type: ignore[call-arg]
        )

    hyb_keep = delineate_hybrid(
        dem_delin,
        network,
        39.6828,
        -88.7729,
        max_snap_distance_m=1500.0,
        hint_area_range_km2=(1.0, 50000.0),
        area_underestimate_ratio=0.9,
        area_tolerance=0.05,
    )
    assert hyb_keep['properties']['delineation_mode'] == 'hybrid'
    assert hyb_keep['properties']['hybrid_area_mismatch'] is True

    # Massive overestimate triggers area-hint retry too!
    mock_dem = MagicMock()
    mock_dem.delineate.side_effect = [
        {
            'type': 'Feature',
            'properties': {'area_km2': 5000.0, 'outlet': {}},
            'geometry': {'type': 'Polygon', 'coordinates': []},
        },
        {
            'type': 'Feature',
            'properties': {'area_km2': 105.0, 'outlet': {}},
            'geometry': {'type': 'Polygon', 'coordinates': []},
        },
    ]
    mock_net = MagicMock()
    mock_net.try_snap_to_reach.return_value = MagicMock(
        lat=39.67,
        lon=-88.78,
        distance_m=10.0,
        reach=MagicMock(
            reach_id=102,
            dataset='hydroatlas',
            upstream_area_km2=100.0,
            stream_order=3,
            length_km=2.0,
            next_down=0,
            extra={},
        ),
    )
    hyb_over = delineate_hybrid(mock_dem, mock_net, 39.67, -88.78)
    assert mock_dem.delineate.call_count == 2
    assert hyb_over['properties']['area_km2'] == 105.0
    assert 'hybrid_area_mismatch' not in hyb_over['properties']


def test_river_snap_distance_filter_cos_lat_and_antimeridian(
    tmp_path: Path,
) -> None:
    """Enforce max_distance_m before scoring, cos(lat) scaling, & +-180 wrap."""
    riv_shp = _write_hydrorivers_shp(
        tmp_path / 'snap_dist.shp',
        [
            {
                'HYRIV_ID': 10,
                'UPLAND_SKM': 1.0,
                'geometry': LineString([(0.00135, -0.01), (0.00135, 0.01)]),
            },
            {
                'HYRIV_ID': 20,
                'UPLAND_SKM': 100000.0,
                'geometry': LineString([(0.0036, -0.01), (0.0036, 0.01)]),
            },
        ],
    )
    net = RiverNetwork.from_hydrorivers(riv_shp)
    snap = net.try_snap_to_reach(0.0, 0.0, max_distance_m=250.0)
    assert snap is not None
    assert snap.reach.reach_id == 10
    assert snap.distance_m <= 250.0

    eu_shp = _write_hydrorivers_shp(
        tmp_path / 'eu.shp',
        [
            {
                'HYRIV_ID': 201,
                'UPLAND_SKM': 10.0,
                'geometry': LineString([(10.004, 59.95), (10.004, 60.05)]),
            }
        ],
    )
    snap_hi = RiverNetwork.from_hydrorivers(eu_shp).try_snap_to_reach(
        60.0, 10.0, max_distance_m=250.0
    )
    assert snap_hi is not None
    assert 200.0 <= snap_hi.distance_m <= 245.0

    anti_shp = _write_hydrorivers_shp(
        tmp_path / 'anti.shp',
        [
            {
                'HYRIV_ID': 1,
                'geometry': LineString([(179.9, 0.0), (179.95, 0.0)]),
            },
            {
                'HYRIV_ID': 2,
                'geometry': LineString([(-179.999, -0.01), (-179.999, 0.01)]),
            },
        ],
    )
    anti_net = RiverNetwork.from_hydrorivers(anti_shp)
    reaches = anti_net.query_reaches((179.8, -1.0, -179.8, 1.0))
    assert {r.reach_id for r in reaches} == {1, 2}

    anti_snap = anti_net.try_snap_to_reach(0.0, 179.999, max_distance_m=250.0)
    assert anti_snap is not None
    assert anti_snap.reach.reach_id == 2
    assert 200.0 <= anti_snap.distance_m <= 240.0
    assert -180.0 <= anti_snap.lon <= 180.0


def test_merit_basins_separate_dirs_and_no_uparea_overcount(
    tmp_path: Path,
) -> None:
    """MeritBasinsLayer supports separate dirs & never falls back to uparea."""
    riv_dir = tmp_path / 'merit_rivers'
    cat_dir = tmp_path / 'merit_cats'
    riv_dir.mkdir()
    cat_dir.mkdir()

    gpd.GeoDataFrame(
        {
            'COMID': [71000001, 71000002],
            'NextDownID': [71000002, 0],
            'order': [1, 2],
            'uparea': [100.0, 500.0],
            'lengthkm': [2.0, 3.0],
        },
        geometry=[
            LineString([(-88.78, 39.70), (-88.78, 39.68)]),
            LineString([(-88.78, 39.68), (-88.78, 39.66)]),
        ],
        crs='EPSG:4326',
    ).to_file(riv_dir / 'riv_pfaf_71_MERIT_Hydro_v07_Basins_v01.shp')

    gpd.GeoDataFrame(
        {'COMID': [71000001, 71000002], 'uparea': [100.0, 500.0]},
        geometry=[
            box(-88.79, 39.68, -88.77, 39.70),
            box(-88.79, 39.66, -88.77, 39.68),
        ],
        crs='EPSG:4326',
    ).to_file(cat_dir / 'cat_pfaf_71_MERIT_Hydro_v07_Basins_v01.shp')

    layer = MeritBasinsLayer(cat_dir, rivers_dir=riv_dir)
    assert layer.locate_unit(39.67, -88.78) == 71000002
    assert layer.get_unit(71000002).area_km2 == 0.0

    delin = UnitCatchmentDelineator(layer)
    res = delin.delineate_ridgeline(71000002)
    assert 5.0 < res.area_km2 < 12.0

    out_json = tmp_path / 'merit_cli.geojson'
    rc = main(
        [
            '--dem',
            'merit',
            '--mode',
            'ridgeline',
            '--merit-rivers-dir',
            str(riv_dir),
            '--merit-catchments-dir',
            str(cat_dir),
            '--lat',
            '39.67',
            '--lon',
            '-88.78',
            '-o',
            str(out_json),
        ]
    )
    assert rc == 0
    feat = json.loads(out_json.read_text(encoding='utf-8'))['features'][0]
    assert 5.0 < feat['properties']['area_km2'] < 12.0


def test_non_dem_cli_batch_continues_past_out_of_coverage(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Non-DEM CLI batch emits MISSING_DATA on OOC gauges & warns on flags."""
    basins_dir = tmp_path / 'basins'
    _write_hydrobasins_shp(basins_dir)
    out_json = tmp_path / 'ridgeline_batch.geojson'

    with caplog.at_level(logging.WARNING):
        rc = main(
            [
                '--mode',
                'ridgeline',
                '--hydrobasins-dir',
                str(basins_dir),
                '--coords',
                '39.67,-88.78',
                '0.0,0.0',
                '--workers',
                '2',
                '-o',
                str(out_json),
            ]
        )
    assert rc == 0
    assert 'Ignoring DEM-only option(s)' in caplog.text
    fc = json.loads(out_json.read_text(encoding='utf-8'))
    assert len(fc['features']) == 2
    assert fc['features'][0]['geometry'] is not None
    assert fc['features'][1]['geometry'] is None
    assert fc['features'][1]['properties']['status'].startswith('MISSING_DATA')


def test_slice_continental_dems_ocean_tiles_overwrite_and_validation(
    tmp_path: Path,
) -> None:
    """Write ocean tiles, support --overwrite, & reject bad resolution/CRS."""
    tif1 = tmp_path / 'sa_south.tif'
    tif2 = tmp_path / 'sa_overlap.tif'
    ocean_tif = tmp_path / 'ocean.tif'
    out_dir = tmp_path / 'sliced'

    arr1 = np.zeros((1200, TILE_CELLS), dtype=np.uint8)
    arr1[10, 20] = _SOUTH_D8
    arr1[10, 21] = 3
    _write_tif(tif1, arr1, (-70.0, -55.0))

    arr2 = np.zeros((1800, TILE_CELLS), dtype=np.uint8)
    arr2[1000, 30] = _WEST_D8
    _write_tif(tif2, arr2, (-70.0, -55.5))

    # All-zero ocean raster must still produce a 5x5 tile!
    _write_tif(ocean_tif, np.zeros((100, 100), dtype=np.uint8), (-80.0, -55.0))

    rc = slice_cli.main(
        [
            '--input-tifs',
            str(tif1),
            str(tif2),
            str(ocean_tif),
            '--output-dir',
            str(out_dir),
            '-w',
            '1',
        ]
    )
    assert rc == 0
    tile_path = out_dir / 's55w070.npy'
    ocean_path = out_dir / 's55w080.npy'
    assert tile_path.is_file()
    assert ocean_path.is_file()
    assert int(np.count_nonzero(np.load(ocean_path, allow_pickle=False))) == 0

    loaded = np.load(tile_path, allow_pickle=False)
    assert loaded.shape == (TILE_CELLS, TILE_CELLS)
    assert loaded.dtype == np.uint8
    assert int(loaded[10, 20]) == _SOUTH_D8
    assert int(loaded[10, 21]) == 0
    assert int(loaded[1600, 30]) == _WEST_D8
    assert not list(out_dir.glob('.*'))

    # --overwrite replaces existing tile cleanly.
    arr_new = np.zeros((1200, TILE_CELLS), dtype=np.uint8)
    arr_new[10, 20] = _EAST_D8
    tif_new = _write_tif(tmp_path / 'sa_new.tif', arr_new, (-70.0, -55.0))
    assert (
        slice_cli.main(
            [
                '--input-tifs',
                str(tif_new),
                '--output-dir',
                str(out_dir),
                '-w',
                '1',
                '--overwrite',
            ]
        )
        == 0
    )
    assert int(np.load(tile_path, allow_pickle=False)[10, 20]) == _EAST_D8

    # Wrong resolution (1% off RES_DEG) raises ValueError under 1e-6 tol.
    bad_res = _write_tif(
        tmp_path / 'bad_res.tif',
        np.zeros((10, 10), dtype=np.uint8),
        (-70.0, -55.0),
        res_deg=RES_DEG * 1.01,
    )
    with pytest.raises(ValueError, match='resolution'):
        slice_cli.main(
            ['--input-tifs', str(bad_res), '--output-dir', str(out_dir)]
        )

    # Projected CRS raises ValueError.
    bad_crs = _write_tif(
        tmp_path / 'bad_crs.tif',
        np.zeros((10, 10), dtype=np.uint8),
        (0.0, 0.0),
        crs='EPSG:3857',
    )
    with pytest.raises(ValueError, match='geographic WGS84'):
        slice_cli.main(
            ['--input-tifs', str(bad_crs), '--output-dir', str(out_dir)]
        )


def test_merit_download_cas_and_midbody_chunked_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify MERIT fetcher security, CAS 401, & ChunkedEncodingError retry."""
    assert merit_mod._EE_SCOPES == (  # noqa: SLF001
        'https://www.googleapis.com/auth/earthengine.readonly',
    )
    assert not merit_mod.VALID_D8_CODES.flags.writeable

    seen_redirects: list[object] = []

    def mock_post(url: str, **kwargs: object) -> MagicMock:
        del url
        seen_redirects.append(kwargs.get('allow_redirects'))
        raw_data = kwargs.get('data', b'')
        parsed = json.loads(bytes(raw_data).decode('utf-8'))  # type: ignore[arg-type]
        lat = parsed['grid']['affineTransform']['translateY']
        val = 1 if lat == 45.0 else _SOUTH_D8
        buf = io.BytesIO()
        np.savez(buf, dir=np.full((3000, 6000), val, dtype=np.uint8))
        return _make_stream_response(buf.getvalue())

    monkeypatch.setattr('requests.post', mock_post)
    monkeypatch.setattr(
        merit_mod, '_get_access_token', lambda **_kwargs: 'fake_token'
    )

    out_path = download_merit_d8_tile(
        45, -90, tmp_path, ee_project='test-ee-proj'
    )
    loaded = np.load(out_path, allow_pickle=False)
    assert out_path == tmp_path / 'n45w090.npy'
    assert seen_redirects == [False, False]
    assert loaded.shape == (TILE_CELLS, TILE_CELLS)
    assert (int(loaded[0, 0]), int(loaded[3000, 0])) == (1, _SOUTH_D8)

    token_calls: list[str | None] = []

    def fake_get_token(
        *,
        credentials: object = None,
        force_refresh: bool = False,
        failed_token: str | None = None,
    ) -> str:
        del credentials, force_refresh
        token_calls.append(failed_token)
        return f'tok_{len(token_calls)}'

    small_buf = io.BytesIO()
    np.savez(small_buf, dir=np.ones((10, 10), dtype=np.uint8))
    valid_bytes = small_buf.getvalue()
    responses: list[str | int] = [401, 'chunk_err', 503, 200]

    def fake_retry_post(url: str, **_kwargs: object) -> MagicMock:
        del url
        item = responses.pop(0)
        if item == 'chunk_err':
            resp = _make_stream_response(b'')
            resp.iter_content.side_effect = (
                requests.exceptions.ChunkedEncodingError('mid-body drop')
            )
            return resp
        code = int(item)
        return _make_stream_response(
            valid_bytes if code == 200 else b'err', status_code=code
        )

    monkeypatch.setattr(merit_mod, '_get_access_token', fake_get_token)
    monkeypatch.setattr('requests.post', fake_retry_post)
    monkeypatch.setattr(merit_mod.time, 'sleep', lambda _s: None)

    arr = merit_mod.fetch_merit_d8_half_tile(
        45.0, -90.0, ee_project='test-ee', retries=5
    )
    assert arr.shape == (10, 10)
    assert token_calls == [None, 'tok_1', None, None]

    monkeypatch.undo()
    refresh_count = 0
    initial_val = f'tok_{refresh_count}'

    class _FakeCreds:
        valid = True
        token: str | None = initial_val

        def refresh(self, _request: object) -> None:
            nonlocal refresh_count
            refresh_count += 1
            self.token = f'tok_refreshed_{refresh_count}'

    creds = _FakeCreds()
    assert (
        merit_mod._get_access_token(creds, failed_token=initial_val)  # noqa: SLF001
        == merit_mod._get_access_token(creds, failed_token=initial_val)  # noqa: SLF001
        == 'tok_refreshed_1'
    )
    assert refresh_count == 1


def test_merit_shape_guard_and_cli_bbox_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify half-tile shape guard, CLI aliases, & swapped --bbox error."""
    monkeypatch.setattr(
        merit_mod,
        'fetch_merit_d8_half_tile',
        lambda *_a, **_kw: np.ones((10, 10), dtype=np.uint8),
    )
    with pytest.raises(ValueError, match='Unexpected MERIT-Hydro half-tile'):
        download_merit_d8_tile(
            50, -90, tmp_path / 'bad_shape', ee_project='test-ee'
        )

    # Swapped --bbox (lat/lon instead of lon/lat -> outside -60..90) returns 1.
    assert (
        merit_cli.main(
            [
                '--output-dir',
                str(tmp_path / 'swapped_out'),
                '--project',
                'proj-1',
                '--bbox',
                '35',
                '-90',
                '45',
                '-80',
            ]
        )
        == 1
    )
    # Inverted --bbox (min_lon >= max_lon) returns 1.
    assert (
        merit_cli.main(
            [
                '--output-dir',
                str(tmp_path / 'inv_out'),
                '--project',
                'proj-1',
                '--bbox',
                '-80',
                '35',
                '-90',
                '45',
            ]
        )
        == 1
    )

    ref_dir = tmp_path / 'ref_tiles'
    ref_dir.mkdir()
    (ref_dir / 'n40w090.npy').write_bytes(b'x')
    (ref_dir / 'not_a_tile.npy').write_bytes(b'x')
    dl_dir = tmp_path / 'dl_tiles'
    dl_dir.mkdir()
    (dl_dir / 'n40w090.npy').write_bytes(b'truncated')
    downloaded: list[tuple[int, int]] = []

    def _fake_dl_tile(
        lat_top: int, lon_left: int, target_dir: Path, *, ee_project: str
    ) -> Path:
        del ee_project
        downloaded.append((lat_top, lon_left))
        return target_dir / tile_key_to_filename(lat_top, lon_left)

    monkeypatch.setattr(merit_cli, 'download_merit_d8_tile', _fake_dl_tile)
    rc = merit_cli.main(
        [
            '--output-dir',
            str(dl_dir),
            '--project',
            'proj-1',
            '--reference-tiles-dir',
            str(ref_dir),
            '-w',
            '1',
        ]
    )
    assert rc == 0
    assert downloaded == [(40, -90)]


@_SKIP_C_BFS
def test_c_bfs_kernel_fresh_compile_scrubbed_env_and_compiler_trust(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify per-process C BFS compile, scrubbed env, trust, & fallback."""
    _reset_c_lib(monkeypatch)
    monkeypatch.setenv('UNTRUSTED_CALLER_SECRET', 'should_not_leak')
    captured_envs: list[dict[str, str] | None] = []
    real_run = c_bfs_mod.subprocess.run

    def _spy_run(
        *args: Any,  # noqa: ANN401
        **kwargs: Any,  # noqa: ANN401
    ) -> subprocess.CompletedProcess[Any]:
        captured_envs.append(kwargs.get('env'))
        return real_run(*args, **kwargs)

    monkeypatch.setattr(c_bfs_mod.subprocess, 'run', _spy_run)
    barrier = threading.Barrier(4, timeout=10.0)

    def _init() -> object:
        barrier.wait()
        return get_c_bfs_lib()

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: _init(), range(4)))

    assert all(lib is not None for lib in results)
    assert len({id(lib) for lib in results}) == 1
    assert len(captured_envs) == 1
    assert captured_envs[0] is not None
    assert set(captured_envs[0].keys()) == {'PATH', 'TMPDIR', 'HOME'}
    assert 'UNTRUSTED_CALLER_SECRET' not in captured_envs[0]

    # Reject compiler in a world/group-writable directory (even if sticky!).
    ww_dir = tmp_path / 'ww_bin'
    ww_dir.mkdir()
    fake_cc = ww_dir / 'gcc'
    fake_cc.write_text('#!/bin/sh\nexit 0\n', encoding='utf-8')
    fake_cc.chmod(0o755)
    ww_dir.chmod(0o1777)
    monkeypatch.setattr(c_bfs_mod.shutil, 'which', lambda _n: str(fake_cc))
    assert c_bfs_mod._find_trusted_compiler() is None  # noqa: SLF001

    # Fallback cleanly to NumPy (returns None) when CDLL raises OSError.
    monkeypatch.undo()
    _reset_c_lib(monkeypatch)
    monkeypatch.setattr(
        c_bfs_mod.ctypes,
        'CDLL',
        MagicMock(side_effect=OSError('noexec tmpdir')),
    )
    assert get_c_bfs_lib() is None


@pytest.mark.parametrize('backend', ['numpy', 'c'])
def test_out_of_coverage_error_reports_longitude_not_latitude(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    """North-boundary coverage error must report longitude, not latitude."""
    tile = np.zeros((TILE_CELLS, TILE_CELLS), dtype=np.uint8)
    col = 1200
    tile[0, col] = _SOUTH_D8
    _write_d8_tile(tmp_path, 'n60w090.npy', tile)

    if backend == 'c':
        _reset_c_lib(monkeypatch)
    else:
        monkeypatch.setattr(cd_del, 'get_c_bfs_lib', lambda: None)

    delin = DemDelineator(tiles_dir=tmp_path)
    with pytest.raises(CatchmentCoverageError, match=r'-89\.0000°'):
        delin.delineate(
            lat=60.0 - RES_DEG, lon=-90.0 + col * RES_DEG, snap_window_cells=0
        )


def test_download_tile_from_gcs_validation_concurrency_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validate GCS URIs, isolate concurrent tempfiles, and clean up errors."""
    for bad_uri in ('/local/tiles', 'file:///etc', 'gs://your-bucket/../evil'):
        with pytest.raises(
            ValueError, match=r'Expected a gs://|Path traversal'
        ):
            download_tile_from_gcs(40, -90, tmp_path, bad_uri)

    payload = b'synthetic-tile-bytes'
    barrier = threading.Barrier(4, timeout=10.0)
    concurrent_tmp_counts: list[int] = []
    seen_timeouts: list[int | None] = []

    def _fake_open(
        _uri: str, _mode: str = 'rb', *, timeout: int | None = None
    ) -> io.BytesIO:
        seen_timeouts.append(timeout)
        barrier.wait()
        concurrent_tmp_counts.append(
            len(list(tmp_path.glob('.n40w090.npy.*.tmp')))
        )
        barrier.wait()
        return io.BytesIO(payload)

    monkeypatch.setattr(cd_gcs.fsspec, 'open', _fake_open)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        paths = list(
            pool.map(
                lambda _: download_tile_from_gcs(
                    40, -90, tmp_path, 'gs://your-bucket/tiles'
                ),
                range(4),
            )
        )

    assert all(p == tmp_path / 'n40w090.npy' for p in paths)
    assert all(t is not None and t > 0 for t in seen_timeouts)
    assert max(concurrent_tmp_counts) == 4
    assert (tmp_path / 'n40w090.npy').read_bytes() == payload
    assert not list(tmp_path.glob('.n40w090.npy.*'))

    def _empty_open(*_args: object, **_kwargs: object) -> io.BytesIO:
        return io.BytesIO(b'')

    monkeypatch.setattr(cd_gcs.fsspec, 'open', _empty_open)
    with pytest.raises(RuntimeError, match='Downloaded empty DEM tile'):
        download_tile_from_gcs(50, -90, tmp_path, 'gs://your-bucket/tiles')
    assert not (tmp_path / 'n50w090.npy').exists()
    assert not list(tmp_path.glob('.n50w090.npy.*'))


def test_hydrography_io_nullable_dbf_and_antimeridian() -> None:
    """Verify _hydrography_io handles nullable attributes cleanly."""
    assert hydro_io.is_null_value(pd.NA) is True
    assert hydro_io.is_null_value(pd.NaT) is True
    assert (
        hydro_io.safe_int_at(
            np.array([None, float('nan'), pd.NA], dtype=object), 0, 7
        )
        == 7
    )
    assert (
        hydro_io.safe_int_at(
            np.array([None, float('nan'), pd.NA], dtype=object), 1, 7
        )
        == 7
    )
    assert hydro_io.safe_int_at(np.array([pd.NA], dtype=object), 0, 7) == 7
    assert (
        hydro_io.safe_float_at(np.array([pd.NA], dtype=object), 0, 2.5) == 2.5
    )
    assert (
        hydro_io.safe_float_at(np.array([float('inf')], dtype=float), 0, 2.5)
        == 2.5
    )
    assert hydro_io.split_antimeridian_bbox((179.0, -1.0, -179.0, 1.0)) == (
        (179.0, -1.0, 180.0, 1.0),
        (-180.0, -1.0, -179.0, 1.0),
    )


def test_precache_skips_missing_tile_and_parallel_cli_continues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing tile is skipped during precache and parallel CLI continues."""
    cache_dir = tmp_path / 'gcs_cache'

    def _fake_download(
        lat_top: int,
        lon_left: int,
        target_dir: str | Path,
        source_uri: str,
        *,
        created_files: set[Path] | None = None,
        **_kwargs: object,
    ) -> Path:
        del source_uri
        if (lat_top, lon_left) == (45, -90):
            raise FileNotFoundError('gs://bucket/n45w090.npy not found')
        dest = Path(target_dir) / tile_key_to_filename(lat_top, lon_left)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b'ok')
        if created_files is not None:
            created_files.add(dest)
        return dest

    monkeypatch.setattr(cd_gcs, 'download_tile_from_gcs', _fake_download)
    created = precache_tiles_for_coords(
        coords=[(39.6828, -88.7729), (44.5, -88.5)],
        cache_dir=cache_dir,
        gcs_uri='gs://test-bucket/tiles',
        max_workers=2,
    )
    assert created == {(cache_dir / 'n40w090.npy').resolve()}
    assert not (cache_dir / 'n45w090.npy').exists()

    # Parallel CLI (--workers 2) on 2-basin CSV: one valid tile, one missing.
    tiles_dir = tmp_path / 'tiles'
    _write_d8_tile(tiles_dir, 'n40w090.npy')
    csv_path = tmp_path / 'two_basins.csv'
    pd.DataFrame(
        {
            'gauge_id': ['valid_basin', 'missing_tile_basin'],
            'latitude': [39.6828, 44.5],
            'longitude': [-88.7729, -88.5],
        }
    ).to_csv(csv_path, index=False)
    out_path = tmp_path / 'parallel_out.geojson'
    rc = main(
        [
            '--csv',
            str(csv_path),
            '--tiles-dir',
            str(tiles_dir),
            '--workers',
            '2',
            '-o',
            str(out_path),
        ]
    )
    assert rc == 0
    fc = json.loads(out_path.read_text(encoding='utf-8'))
    assert [f['properties']['gauge_id'] for f in fc['features']] == [
        'valid_basin',
        'missing_tile_basin',
    ]
    assert fc['features'][0]['properties']['status'] == 'SUCCESS'
    assert fc['features'][1]['properties']['status'].startswith('MISSING_DATA')
    assert fc['features'][1]['geometry'] is None


def test_cli_clean_error_handling_and_upfront_output_check(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify upfront -o check, CLI error messages, and GCS CSV validation."""
    tiles_dir = tmp_path / 'tiles'
    _write_d8_tile(tiles_dir)

    # Bad -o extension must fail upfront without instantiating DemDelineator.
    delineator_called = False

    def _fail_if_called(*_args: object, **_kwargs: object) -> None:
        nonlocal delineator_called
        delineator_called = True
        raise AssertionError('DemDelineator must not run for bad -o ext')

    monkeypatch.setattr(
        'openhydronet.multimet.catchment_delineation.cli.DemDelineator',
        _fail_if_called,
    )
    rc_ext = main(
        [
            '--lat',
            '39.6828',
            '--lon',
            '-88.7729',
            '--tiles-dir',
            str(tiles_dir),
            '-o',
            str(tmp_path / 'out.gpkg'),
        ]
    )
    assert rc_ext == 1
    assert not delineator_called
    assert 'Unsupported output vector format' in capsys.readouterr().err
    monkeypatch.undo()

    # Missing tile source names CLI flags, not Python kwargs.
    rc_no_src = main(['--lat', '39.6828', '--lon', '-88.7729'])
    assert rc_no_src == 1
    err_no_src = capsys.readouterr().err
    assert '--tiles-dir' in err_no_src
    assert '--gcs-uri' in err_no_src
    assert 'download-merit-d8-tiles' in err_no_src
    assert 'tile_fetcher' not in err_no_src

    # Missing --csv, nonexistent --tiles-dir, malformed --coords, and
    # --mode ridgeline without --hydrobasins-dir all return 1 cleanly.
    for argv, expected_substr in (
        (
            [
                '--csv',
                str(tmp_path / 'does_not_exist.csv'),
                '--tiles-dir',
                str(tiles_dir),
            ],
            'does not exist',
        ),
        (
            [
                '--lat',
                '39.6828',
                '--lon',
                '-88.7729',
                '--tiles-dir',
                str(tmp_path / 'missing_tiles_dir'),
            ],
            'does not exist',
        ),
        (
            ['--coords', 'not_a_coord', '--tiles-dir', str(tiles_dir)],
            'Invalid coordinate format',
        ),
        (
            ['--mode', 'ridgeline', '--lat', '39.6828', '--lon', '-88.7729'],
            '--hydrobasins-dir',
        ),
        (
            [
                '--csv',
                'gs://test-bucket/../evil.csv',
                '--tiles-dir',
                str(tiles_dir),
            ],
            'Path traversal',
        ),
    ):
        rc = main(argv)
        assert rc == 1
        err = capsys.readouterr().err
        assert 'Error:' in err
        assert expected_substr in err


def test_snap_outlet_stitches_across_tile_border(tmp_path: Path) -> None:
    """Snapping near a tile edge must score rivers entering from neighbors."""
    north = np.zeros((TILE_CELLS, TILE_CELLS), dtype=np.uint8)
    south = np.zeros((TILE_CELLS, TILE_CELLS), dtype=np.uint8)

    main_col = 1200
    trib_col = 1203
    # Main stem: 40 cells in north tile flowing south into row 0..5 of south.
    for r in range(TILE_CELLS - 40, TILE_CELLS):
        north[r, main_col] = _SOUTH_D8
    for r in range(5):
        south[r, main_col] = _SOUTH_D8

    # Small local tributary entirely inside south tile: 15 upstream cells
    # draining north into (5, trib_col) -> 16 total cells (> 6 in-tile cells
    # of main stem, but << 46 stitched cells of main stem).
    for r in range(6, 21):
        south[r, trib_col] = _NORTH_D8

    tiles_dir = tmp_path / 'border_tiles'
    _write_d8_tile(tiles_dir, 'n45w090.npy', north)
    _write_d8_tile(tiles_dir, 'n40w090.npy', south)

    delin = DemDelineator(tiles_dir=tiles_dir)
    # Gauge placed at (row=5, col=1202) in south tile: closer to tributary
    # (1 cell away) than main stem (2 cells away).
    gauge_lat = 40.0 - (5 + 0.5) * RES_DEG
    gauge_lon = -90.0 + (1202 + 0.5) * RES_DEG
    feat = delin.delineate(lat=gauge_lat, lon=gauge_lon, snap_window_cells=6)
    assert feat['properties']['status'] == 'SUCCESS'
    assert feat['properties']['upstream_cells_count'] == 46
    assert feat['properties']['tiles_spanned_count'] == 2
    assert feat['properties']['outlet']['reach_id'] == f'DEM_5_{main_col}'

    # Verify snapping when the best outlet itself lies in the adjacent tile.
    north_only = np.zeros((TILE_CELLS, TILE_CELLS), dtype=np.uint8)
    for r in range(TILE_CELLS - 25, TILE_CELLS - 1):
        north_only[r, main_col] = _SOUTH_D8
    south_empty = np.zeros((TILE_CELLS, TILE_CELLS), dtype=np.uint8)
    tiles_dir2 = tmp_path / 'cross_snap_tiles'
    _write_d8_tile(tiles_dir2, 'n45w090.npy', north_only)
    _write_d8_tile(tiles_dir2, 'n40w090.npy', south_empty)

    delin2 = DemDelineator(tiles_dir=tiles_dir2)
    border_lat = 40.0 - 1.5 * RES_DEG
    border_lon = -90.0 + (main_col + 0.5) * RES_DEG
    _, _, best_r, best_c, best_key, _ = delin2.snap_outlet(
        border_lat, border_lon, snap_window_cells=4
    )
    assert best_key == (45, -90)
    assert best_r == TILE_CELLS - 1
    assert best_c == main_col


def test_c_bfs_timeout_caches_after_one_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TimeoutExpired during C BFS compile retries once then caches failure."""
    _reset_c_lib(monkeypatch)
    attempts = 0

    def _timeout_run(*_args: object, **_kwargs: object) -> None:
        nonlocal attempts
        attempts += 1
        raise c_bfs_mod.subprocess.TimeoutExpired(cmd='gcc', timeout=30)

    monkeypatch.setattr(
        c_bfs_mod, '_find_trusted_compiler', lambda: '/usr/bin/gcc'
    )
    monkeypatch.setattr(c_bfs_mod.subprocess, 'run', _timeout_run)

    assert get_c_bfs_lib() is None
    assert attempts == 1
    assert get_c_bfs_lib() is None
    assert attempts == 2
    # Third call uses cached failure without invoking the compiler again.
    assert get_c_bfs_lib() is None
    assert attempts == 2


def test_missing_gcs_and_malformed_tile_status_sanitized(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing GCS tiles and malformed local tiles emit path-free status."""

    def _missing_gcs_open(*_args: object, **_kwargs: object) -> None:
        raise FileNotFoundError('private-bucket/secret-prefix/n45w090.npy')

    monkeypatch.setattr(
        'openhydronet.multimet.catchment_delineation.gcs.fsspec.open',
        _missing_gcs_open,
    )
    delin_gcs = DemDelineator(
        gcs_uri='gs://private-bucket/secret-prefix',
        cache_dir=tmp_path / 'gcs_cache',
    )
    with pytest.raises(FileNotFoundError) as exc_info:
        delin_gcs.delineate(lat=44.5, lon=-88.5)
    assert 'n45w090.npy' in str(exc_info.value)
    assert 'private-bucket' not in str(exc_info.value)

    missing_feat = delin_gcs.delineate_or_missing(
        lat=44.5, lon=-88.5, catchment_id='gcs_missing'
    )
    gcs_status = missing_feat['properties']['status']
    assert gcs_status.startswith('MISSING_DATA:')
    assert 'n45w090.npy' in gcs_status
    assert 'private-bucket' not in gcs_status
    assert '/tmp/' not in gcs_status  # noqa: S108

    # Malformed local tile (wrong shape) reports basename only in ValueError.
    bad_dir = tmp_path / 'bad_tiles'
    bad_dir.mkdir(parents=True, exist_ok=True)
    np.save(bad_dir / 'n40w090.npy', np.zeros((10, 10), dtype=np.uint8))
    delin_bad = DemDelineator(tiles_dir=bad_dir)
    with pytest.raises(ValueError, match=r'Invalid DEM tile n40w090\.npy') as e:
        delin_bad.get_tile(40, -90)
    assert '/tmp/' not in str(e.value)  # noqa: S108
    assert str(tmp_path) not in str(e.value)

    # build_missing_feature strips local paths and GCS bucket URIs.
    sanitized_feat = cd_del.build_missing_feature(
        39.6828,
        -88.7729,
        'path_leak',
        f'Failed reading {bad_dir / "n40w090.npy"} from '
        'gs://private-bucket/secret-prefix/n40w090.npy',
    )
    sanitized_status = sanitized_feat['properties']['status']
    assert '/tmp/' not in sanitized_status  # noqa: S108
    assert 'private-bucket' not in sanitized_status
    assert 'n40w090.npy' in sanitized_status


def test_area_hint_resets_to_gauge_tile_after_cross_border_snap(
    tmp_path: Path,
) -> None:
    """Area-hint search resets to gauge tile after a cross-border snap miss."""
    north = np.zeros((TILE_CELLS, TILE_CELLS), dtype=np.uint8)
    south = np.zeros((TILE_CELLS, TILE_CELLS), dtype=np.uint8)

    # Large 40-cell channel terminating at the southern edge of north tile so
    # initial snap_outlet snaps cross-border into (45, -90).
    main_col = 1200
    for r in range(TILE_CELLS - 40, TILE_CELLS - 1):
        north[r, main_col] = _SOUTH_D8
    north[TILE_CELLS - 1, main_col] = _EAST_D8

    # Smaller 10-cell tributary inside south tile (within search_w=80, outside
    # snap_window_cells=4) whose area matches expected_area_km2.
    trib_col = 1210
    for r in range(6, 15):
        south[r, trib_col] = _NORTH_D8
    south[5, trib_col] = _NORTH_D8

    tiles_dir = tmp_path / 'cross_border_hint'
    _write_d8_tile(tiles_dir, 'n45w090.npy', north)
    _write_d8_tile(tiles_dir, 'n40w090.npy', south)

    delin = DemDelineator(tiles_dir=tiles_dir)
    border_lat = 40.0 - 1.5 * RES_DEG
    border_lon = -90.0 + (main_col + 0.5) * RES_DEG

    # Confirm initial snap crosses into north tile (45, -90).
    _, _, _, _, snap_key, _ = delin.snap_outlet(
        border_lat, border_lon, snap_window_cells=4
    )
    assert snap_key == (45, -90)

    # 10 cells at ~40N is ~0.065 km2; 40 cells is ~0.26 km2 (> max_area).
    cell_area_km2 = (RES_DEG * 111.0) ** 2 * math.cos(math.radians(40.0))
    target_km2 = 10.0 * cell_area_km2
    feat = delin.delineate(
        lat=border_lat,
        lon=border_lon,
        snap_window_cells=4,
        expected_area_km2=target_km2,
        area_tolerance=0.30,
    )
    assert feat['properties']['status'] == 'SUCCESS'
    assert feat['properties']['upstream_cells_count'] == 10
    assert feat['properties']['outlet']['reach_id'] == f'DEM_5_{trib_col}'


def test_area_hint_failure_reports_oversized_channel(tmp_path: Path) -> None:
    """Area-hint mismatch error notes when a larger channel exceeded max."""
    grid = np.zeros((TILE_CELLS, TILE_CELLS), dtype=np.uint8)
    # 200-cell channel flowing south to (3000, 3000), plus isolated 1-cell
    # hillslope at (3000, 3001).
    for r in range(2801, 3000):
        grid[r, 3000] = _SOUTH_D8
    grid[3000, 3000] = _SOUTH_D8
    grid[3000, 3001] = _EAST_D8

    tiles_dir = tmp_path / 'oversized_hint'
    _write_d8_tile(tiles_dir, 'n40w090.npy', grid)
    delin = DemDelineator(tiles_dir=tiles_dir)

    lat = 40.0 - (3000 + 0.5) * RES_DEG
    lon = -90.0 + (3000 + 0.5) * RES_DEG
    # Target ~50 cells (~0.33 km2); allowed max ~0.50 km2 (~75 cells).
    # The 200-cell channel (~1.3 km2) exceeds hint_cap / max_area while the
    # 1-cell hillslope is ~0.006 km2.
    cell_area_km2 = (RES_DEG * 111.0) ** 2 * math.cos(math.radians(lat))
    target_km2 = 50.0 * cell_area_km2
    with pytest.raises(
        CatchmentAreaMismatchError,
        match=(
            r'a larger channel \(> .* km2\) also exceeded the allowed maximum'
        ),
    ):
        delin.delineate(
            lat=lat,
            lon=lon,
            snap_window_cells=4,
            expected_area_km2=target_km2,
            area_tolerance=0.50,
            catchment_id='unit_mistake',
        )
