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

"""Hermetic unit tests for hydrography snapping and catchment delineation."""

from __future__ import annotations

import os
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from unittest import mock

import geopandas as gpd
import numpy as np
import pyogrio
import pytest
from shapely.geometry import LineString, box

import frontend.config as _frontend_config
import frontend.delineator as _delineator
from frontend.config import (
    HYDRO_DATASETS,
    resolve_hydro_dataset_id,
    resolve_hydrography_paths,
)
from frontend.delineator import (
    DEFAULT_MAX_CELLS,
    HydroDelineator,
    find_merit_shp,
    get_dem_delineator,
    get_dem_lock,
    get_river_network,
    get_vector_delineator,
    reset_delineator_caches,
)
from frontend.river_indexer import reset_river_indexer_caches

_TILE_CELLS: int = 6000
_RES_DEG: float = 5.0 / 6000.0
_MIN_DEM_AREA_KM2: float = 10.0
_MIN_UPSTREAM_CELLS: int = 1000


def _stamp_d8_basin(  # noqa: PLR0913
    grid: np.ndarray,
    lat_top: float,
    lon_left: float,
    lat: float,
    lon: float,
    *,
    n_rows: int,
    half_width: int,
) -> None:
    """Stamp a rectangular D8 drainage basin draining into ``(lat, lon)``."""
    r0 = round((lat_top - lat) / _RES_DEG)
    c0 = round((lon - lon_left) / _RES_DEG)
    r_start = max(1, r0 - n_rows + 1)
    c_start = max(1, c0 - half_width)
    c_end = min(_TILE_CELLS - 2, c0 + half_width)
    grid[r_start:r0, c_start : c_end + 1] = 4
    grid[r0, c_start:c0] = 1
    grid[r0, c0 + 1 : c_end + 1] = 16
    grid[r0, c0] = 4


def _build_hermetic_hydro_fixtures(root: Path) -> None:
    """Populate synthetic 90m D8 tiles and vector shapefiles under ``root``."""
    hs_dir = root / 'dem' / 'hydrosheds_90m' / 'tiles_5deg'
    mh_dir = root / 'dem' / 'merit_hydro_90m' / 'tiles_5deg'
    hs_dir.mkdir(parents=True, exist_ok=True)
    mh_dir.mkdir(parents=True, exist_ok=True)

    hs_grid = np.zeros((_TILE_CELLS, _TILE_CELLS), dtype=np.uint8)
    mh_grid = np.zeros((_TILE_CELLS, _TILE_CELLS), dtype=np.uint8)
    for pt_lat, pt_lon in (
        (39.6828, -88.7729),
        (39.4600, -87.4100),
        (38.6000, -86.8000),
    ):
        _stamp_d8_basin(
            hs_grid, 40.0, -90.0, pt_lat, pt_lon, n_rows=45, half_width=20
        )
        _stamp_d8_basin(
            mh_grid, 40.0, -90.0, pt_lat, pt_lon, n_rows=50, half_width=20
        )
    np.save(hs_dir / 'n40w090.npy', hs_grid)
    np.save(mh_dir / 'n40w090.npy', mh_grid)

    hr_dir = root / 'river_networks' / 'hydrorivers'
    hr_dir.mkdir(parents=True, exist_ok=True)
    hr_gdf = gpd.GeoDataFrame(
        {
            'HYRIV_ID': np.array([70000001, 70000002], dtype=np.int32),
            'NEXT_DOWN': np.array([0, 0], dtype=np.int32),
            'MAIN_RIV': np.array([70000001, 70000002], dtype=np.int32),
            'LENGTH_KM': np.array([8.9, 8.9], dtype=np.float64),
            'DIST_DN_KM': np.array([120.0, 240.0], dtype=np.float64),
            'UPLAND_SKM': np.array([12.1, 45.0], dtype=np.float64),
            'ORD_STRA': np.array([4, 5], dtype=np.int32),
            'ORD_CLAS': np.array([1, 1], dtype=np.int32),
            'HYBAS_L12': np.array([7120000001, 7120000002], dtype=np.int64),
            'CATCH_SKM': np.array([12.1, 45.0], dtype=np.float64),
            'DIS_AV_CMS': np.array([1.5, 8.2], dtype=np.float64),
        },
        geometry=[
            LineString([(-88.7729, 39.7200), (-88.7729, 39.6400)]),
            LineString([(-86.8000, 38.6400), (-86.8000, 38.5600)]),
        ],
        crs='EPSG:4326',
    )
    pyogrio.write_dataframe(hr_gdf, str(hr_dir / 'HydroRIVERS_v10.shp'))

    hb_dir = root / 'hydro_basins' / 'hydrobasins_units'
    hb_dir.mkdir(parents=True, exist_ok=True)
    hb_gdf = gpd.GeoDataFrame(
        {
            'HYBAS_ID': np.array([7120000001, 7120000002], dtype=np.int64),
            'NEXT_DOWN': np.array([0, 0], dtype=np.int64),
            'SUB_AREA': np.array([12.1, 45.0], dtype=np.float64),
            'UP_AREA': np.array([12.1, 45.0], dtype=np.float64),
            'MAIN_BAS': np.array([7120000001, 7120000002], dtype=np.int64),
        },
        geometry=[
            box(-88.80, 39.64, -88.74, 39.72),
            box(-86.84, 38.56, -86.76, 38.64),
        ],
        crs='EPSG:4326',
    )
    pyogrio.write_dataframe(hb_gdf, str(hb_dir / 'hybas_na_lev12_v1c.shp'))

    mr_dir = root / 'river_networks' / 'merit_rivers'
    mr_dir.mkdir(parents=True, exist_ok=True)
    mr_riv_gdf = gpd.GeoDataFrame(
        {
            'COMID': np.array([74000001, 74000002], dtype=np.int32),
            'NextDownID': np.array([0, 0], dtype=np.int32),
            'uparea': np.array([42.5, 13.5], dtype=np.float64),
            'lengthkm': np.array([8.9, 8.9], dtype=np.float64),
            'order': np.array([5, 4], dtype=np.int32),
            'sinuosity': np.array([1.1, 1.1], dtype=np.float64),
            'slope': np.array([0.001, 0.001], dtype=np.float64),
        },
        geometry=[
            LineString([(-87.4100, 39.5000), (-87.4100, 39.4200)]),
            LineString([(-88.7729, 39.7200), (-88.7729, 39.6400)]),
        ],
        crs='EPSG:4326',
    )
    pyogrio.write_dataframe(mr_riv_gdf, str(mr_dir / 'riv_pfaf_74.shp'))

    mr_cat_gdf = gpd.GeoDataFrame(
        {
            'COMID': np.array([74000001, 74000002], dtype=np.int32),
            'unitarea': np.array([42.5, 13.5], dtype=np.float64),
            'uparea': np.array([42.5, 13.5], dtype=np.float64),
        },
        geometry=[
            box(-87.45, 39.42, -87.37, 39.50),
            box(-88.80, 39.64, -88.74, 39.72),
        ],
        crs='EPSG:4326',
    )
    pyogrio.write_dataframe(mr_cat_gdf, str(mr_dir / 'cat_pfaf_74.shp'))


def _patch_hydro_config(stack: ExitStack, root: Path) -> None:
    """Patch all ``frontend.config`` hydrography and DEM paths onto stack."""
    stack.enter_context(
        mock.patch.dict(
            _frontend_config.DEM_TILE_LOCATIONS,
            {
                'hydrosheds_90m': (
                    root / 'dem' / 'hydrosheds_90m' / 'tiles_5deg',
                ),
                'merit_hydro_90m': (
                    root / 'dem' / 'merit_hydro_90m' / 'tiles_5deg',
                ),
            },
            clear=True,
        )
    )
    for attr, value in (
        ('RIVER_NETWORKS_DIR', root / 'river_networks'),
        ('HYDRO_BASINS_DIR', root / 'hydro_basins'),
        ('CACHE_DIR', root / 'cache'),
        (
            'OPENHYDRONET_HYDRORIVERS_SHP_CACHE_PATH',
            root / 'missing_cache' / 'HydroRIVERS_v10.shp',
        ),
        (
            'OPENHYDRONET_HYDROBASINS_CACHE_DIR',
            root / 'missing_cache' / 'hydrobasins',
        ),
        (
            'OPENHYDRONET_MERIT_BASINS_CACHE_DIR',
            root / 'missing_cache' / 'merit_basins',
        ),
    ):
        stack.enter_context(mock.patch.object(_frontend_config, attr, value))


@pytest.mark.unit
class HydroDelineatorTest(unittest.TestCase):
    """Hermetic tests for ``HydroDelineator`` across vector and 90m D8 modes."""

    _stack: ExitStack
    _root: Path

    @classmethod
    def setUpClass(cls) -> None:
        """Create synthetic hydrography and DEM fixtures in a temp directory."""
        super().setUpClass()
        cls._stack = ExitStack()
        cls.addClassCleanup(cls._stack.close)
        tmp_dir = cls._stack.enter_context(tempfile.TemporaryDirectory())
        cls._root = Path(tmp_dir)
        _build_hermetic_hydro_fixtures(cls._root)
        _patch_hydro_config(cls._stack, cls._root)
        reset_delineator_caches()
        reset_river_indexer_caches()

    @classmethod
    def tearDownClass(cls) -> None:
        """Reset module caches before class cleanups close fixtures."""
        reset_delineator_caches()
        reset_river_indexer_caches()
        super().tearDownClass()

    def tearDown(self) -> None:
        """Isolate module caches between individual test methods."""
        reset_delineator_caches()
        reset_river_indexer_caches()
        super().tearDown()

    def test_merit_hydro_delineation(self) -> None:
        """Test MERIT-Basins vector catchment delineation."""
        delineator = HydroDelineator(dataset_id='merit-hydro')
        result = delineator.delineate_catchment(lat=39.46, lon=-87.41)

        assert result['type'] == 'Feature'
        props = result['properties']
        assert props['dataset'] == 'merit-hydro'
        assert props['area_km2'] > 0
        assert props['gauge_id'] == props['catchment_id']
        assert 'latitude' in props['outlet']
        assert 'longitude' in props['outlet']
        assert result['geometry']['type'] in ('Polygon', 'MultiPolygon')

    def test_hydroatlas_delineation(self) -> None:
        """Test HydroATLAS / HydroBASINS Level 12 catchment delineation."""
        delineator = HydroDelineator(dataset_id='hydroatlas')
        result = delineator.delineate_catchment(lat=38.60, lon=-86.80)

        props = result['properties']
        assert props['dataset'] == 'hydroatlas'
        assert props['area_km2'] > 0
        assert 'reach_id' in props['outlet']

    def test_exact_pour_point_and_vector_gauge_id(self) -> None:
        """Test vector modes include ``gauge_id`` and clip at pour point."""
        delineator = HydroDelineator(dataset_id='hydroatlas')
        res_official = delineator.delineate_catchment(
            lat=39.6828, lon=-88.7729, mode='official_ridgeline'
        )
        res_exact = delineator.delineate_catchment(
            lat=39.6828, lon=-88.7729, mode='exact_pour_point'
        )
        res_unit = delineator.delineate_catchment(
            lat=39.6828, lon=-88.7729, mode='unit_catchment'
        )

        for res in (res_official, res_exact, res_unit):
            assert (
                res['properties']['gauge_id']
                == (res['properties']['catchment_id'])
            )

        assert res_exact['type'] == 'Feature'
        assert res_exact['properties']['delineation_mode'] == 'exact_pour_point'
        assert 'mode_fallback' not in res_exact['properties']
        assert (
            'Exact Pour-Point' in res_exact['properties']['delineation_method']
        )

        snapped_lat = res_exact['properties']['outlet']['latitude']
        exact_min_lat = res_exact['properties']['bbox']['min_lat']
        official_min_lat = res_official['properties']['bbox']['min_lat']

        assert exact_min_lat == pytest.approx(snapped_lat, abs=1e-3)
        assert exact_min_lat > official_min_lat

    def test_exact_pour_point_fallback_reports_actual_mode(self) -> None:
        """Verify exact_pour_point fallback stamps actual ridgeline mode."""
        delineator = HydroDelineator(dataset_id='hydroatlas')
        res = delineator.delineate_catchment(
            lat=39.6828,
            lon=-88.7729,
            snap_radius_km=0.0,
            mode='exact_pour_point',
        )
        props = res['properties']
        assert props['delineation_mode'] == 'official_ridgeline'
        assert props['requested_delineation_mode'] == 'exact_pour_point'
        assert props['mode_fallback'] is True

    def test_dem_flow_direction_delineation_passes_max_cells(self) -> None:
        """Test DEM flow direction routing and finite ``max_cells`` guard."""
        delineator = HydroDelineator(dataset_id='hydroatlas')
        with mock.patch.object(
            _delineator,
            'delineate_hybrid',
            wraps=_delineator.delineate_hybrid,
        ) as spy_hybrid:
            res_dem = delineator.delineate_catchment(
                lat=39.6828, lon=-88.7729, mode='dem_flow_direction'
            )

        assert spy_hybrid.call_count == 1
        assert spy_hybrid.call_args.kwargs['max_cells'] == DEFAULT_MAX_CELLS
        assert res_dem['type'] == 'Feature'
        assert res_dem['properties']['delineation_mode'] == 'dem_flow_direction'
        assert (
            'DEM Digital Elevation'
            in res_dem['properties']['delineation_method']
        )
        assert res_dem['properties']['area_km2'] > _MIN_DEM_AREA_KM2
        assert (
            res_dem['properties']['upstream_cells_count'] > _MIN_UPSTREAM_CELLS
        )
        assert res_dem['geometry']['type'] in ('Polygon', 'MultiPolygon')

    def test_one_to_one_dem_river_network_mapping(self) -> None:
        """Test 1:1 association between DEM ID and River Network."""
        assert resolve_hydro_dataset_id('hydrosheds_90m') == 'hydroatlas'
        assert resolve_hydro_dataset_id('merit_hydro_90m') == 'merit-hydro'
        assert HYDRO_DATASETS['hydroatlas']['dem_id'] == 'hydrosheds_90m'
        assert HYDRO_DATASETS['merit-hydro']['dem_id'] == 'merit_hydro_90m'

        delin_hs = HydroDelineator(dataset_id='hydrosheds_90m')
        assert delin_hs.dataset_id == 'hydroatlas'
        res_hs = delin_hs.delineate_catchment(lat=38.60, lon=-86.80)
        assert res_hs['properties']['dem_id'] == 'hydrosheds_90m'
        assert 'HydroRIVERS' in res_hs['properties']['river_network']

        delin_mh = HydroDelineator(dataset_id='merit_hydro_90m')
        assert delin_mh.dataset_id == 'merit-hydro'
        res_mh = delin_mh.delineate_catchment(lat=39.46, lon=-87.41)
        assert res_mh['properties']['dem_id'] == 'merit_hydro_90m'
        assert 'MERIT-Basins' in res_mh['properties']['river_network']

    def test_input_validation_rejects_invalid_args(self) -> None:
        """Verify invalid dataset, mode, coordinates, and snap_radius raise."""
        for bad_ds in ('unknown_dataset', '', '   '):
            with pytest.raises(ValueError, match='Unknown dataset'):
                HydroDelineator(dataset_id=bad_ds)
            with pytest.raises(ValueError, match='Unknown dataset'):
                get_river_network(bad_ds)
            with pytest.raises(ValueError, match='Unknown dataset'):
                get_vector_delineator(bad_ds)

        delin = HydroDelineator('hydroatlas')
        with pytest.raises(ValueError, match='Unsupported delineation mode'):
            delin.delineate_catchment(39.68, -88.77, mode='invalid_mode')

        for bad_lat, bad_lon in (
            (float('nan'), -88.77),
            (39.68, float('inf')),
            (float('-inf'), -88.77),
            (91.0, 0.0),
            (-90.1, 0.0),
            (True, 0.0),
            (10.0, False),
        ):
            with pytest.raises(ValueError, match=r'Latitude|Coordinates'):
                delin.snap_to_river(bad_lat, bad_lon)
            with pytest.raises(ValueError, match=r'Latitude|Coordinates'):
                delin.delineate_catchment(bad_lat, bad_lon)

        for bad_radius in (-0.1, 50.1, float('nan'), float('inf'), True):
            with pytest.raises(ValueError, match='snap_radius_km'):
                delin.snap_to_river(39.68, -88.77, snap_radius_km=bad_radius)
            with pytest.raises(ValueError, match='snap_radius_km'):
                delin.delineate_catchment(
                    39.68, -88.77, snap_radius_km=bad_radius
                )

    def test_four_quadrant_hemisphere_ids_and_lon_wrapping(self) -> None:
        """Verify all 4 hemispheres produce distinct IDs and proper labels."""
        delin = HydroDelineator('hydroatlas')
        quadrants = [
            (10.0, 20.0, 'n10000_e20000', '10.0000°N, 20.0000°E'),
            (-10.0, 20.0, 's10000_e20000', '10.0000°S, 20.0000°E'),
            (10.0, -20.0, 'n10000_w20000', '10.0000°N, 20.0000°W'),
            (-10.0, -20.0, 's10000_w20000', '10.0000°S, 20.0000°W'),
        ]
        seen_ids: set[str] = set()
        for lat, lon, expected_key, expected_label in quadrants:
            s_lat, s_lon, dist_m, attrs = delin.snap_to_river(
                lat, lon, snap_radius_km=0.0
            )
            assert s_lat == lat
            assert s_lon == lon
            assert dist_m == 0.0
            assert attrs['reach_id'] == f'POINT_{expected_key}'
            assert expected_label in attrs['river_name']
            seen_ids.add(attrs['reach_id'])
        assert len(seen_ids) == 4

        # Unwrapped longitude wraps into [-180, 180], preserving +180.0.
        _, wrapped_lon, _, _ = delin.snap_to_river(
            39.6828, 271.2271, snap_radius_km=0.0
        )
        assert wrapped_lon == pytest.approx(-88.7729, abs=1e-4)
        _, east_180, _, _ = delin.snap_to_river(0.0, 180.0, snap_radius_km=0.0)
        assert east_180 == 180.0

    def test_zero_snap_radius_skips_snapping_in_dem_mode(self) -> None:
        """Verify ``snap_radius_km=0.0`` bypasses river snapping cleanly."""
        delin = HydroDelineator('hydroatlas')
        res = delin.delineate_catchment(
            lat=39.6828,
            lon=-88.7729,
            snap_radius_km=0.0,
            mode='dem_flow_direction',
        )
        props = res['properties']
        assert props['outlet']['reach_id'].startswith('POINT_n39683_w88773')
        assert props['area_km2'] > _MIN_DEM_AREA_KM2

    def test_find_merit_shp_prefix_allowlist_and_resolution(self) -> None:
        """Verify ``find_merit_shp`` allowlists prefix and locates files."""
        cat_path = find_merit_shp(74000001, 'cat')
        riv_path = find_merit_shp(74000001, 'riv')
        assert cat_path is not None
        assert cat_path.name == 'cat_pfaf_74.shp'
        assert riv_path is not None
        assert riv_path.name == 'riv_pfaf_74.shp'
        assert find_merit_shp(1, 'cat') is None

        for bad_prefix in ('../cat', 'invalid', '*', ''):
            with pytest.raises(ValueError, match='Invalid MERIT shapefile'):
                find_merit_shp(74000001, bad_prefix)
        with pytest.raises(ValueError, match='COMID'):
            find_merit_shp(comid=True, prefix='cat')  # type: ignore[arg-type]

    def test_reset_caches_preserves_dem_lock_and_blocks_during_bfs(
        self,
    ) -> None:
        """Verify cache reset preserves DEM locks and waits for traversal."""
        dem_delin = get_dem_delineator('hydrosheds_90m')
        lock_before = get_dem_lock('hydrosheds_90m')
        closed_event = threading.Event()
        orig_close = dem_delin.close_tile_cache

        def _tracked_close() -> None:
            orig_close()
            closed_event.set()

        with mock.patch.object(
            dem_delin, 'close_tile_cache', side_effect=_tracked_close
        ):
            with lock_before:
                reset_thread = threading.Thread(target=reset_delineator_caches)
                reset_thread.start()
                # Reset must wait for dem_lock before closing tile mmaps.
                assert not closed_event.wait(timeout=0.1)
            reset_thread.join(timeout=5.0)
            assert not reset_thread.is_alive()
            assert closed_event.is_set()

        assert get_dem_lock('hydrosheds_90m') is lock_before

    def test_dem_lock_reentrant_on_tiles_dir_change_no_self_deadlock(
        self,
    ) -> None:
        """Verify holding ``dem_lock`` while refreshing tiles_dir succeeds."""
        with ExitStack() as stack:
            tmp_root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            dir_a = tmp_root / 'empty_dem'
            dir_b = tmp_root / 'populated_dem'
            dir_a.mkdir(parents=True, exist_ok=True)
            dir_b.mkdir(parents=True, exist_ok=True)
            stack.enter_context(
                mock.patch.dict(
                    _frontend_config.DEM_TILE_LOCATIONS,
                    {'hydrosheds_90m': (dir_a, dir_b)},
                    clear=True,
                )
            )
            reset_delineator_caches()

            initial = get_dem_delineator('hydrosheds_90m')
            assert initial.tiles_dir == dir_a.resolve()
            np.save(dir_b / 'n40w090.npy', np.zeros((4, 4), dtype=np.uint8))

            dem_lock = get_dem_lock('hydrosheds_90m')

            def _refresh_under_lock() -> _delineator.DemDelineator:
                with dem_lock:
                    return get_dem_delineator('hydrosheds_90m')

            with (
                mock.patch.object(
                    initial,
                    'close_tile_cache',
                    wraps=initial.close_tile_cache,
                ) as close_spy,
                ThreadPoolExecutor(max_workers=1) as pool,
            ):
                refreshed = pool.submit(_refresh_under_lock).result(timeout=5.0)

            assert refreshed.tiles_dir == dir_b.resolve()
            assert close_spy.call_count == 1

    def test_merit_ee_project_requires_explicit_env_var(self) -> None:
        """Verify MERIT fetcher ignores generic ``GOOGLE_CLOUD_PROJECT``."""
        with mock.patch.dict(
            os.environ, {'GOOGLE_CLOUD_PROJECT': 'generic-gcp'}, clear=False
        ):
            os.environ.pop('OPENHYDRONET_EE_PROJECT', None)
            reset_delineator_caches()
            assert get_dem_delineator('merit_hydro_90m').tile_fetcher is None

        with mock.patch.dict(
            os.environ, {'OPENHYDRONET_EE_PROJECT': 'my-ee-proj'}, clear=False
        ):
            reset_delineator_caches()
            assert (
                get_dem_delineator('merit_hydro_90m').tile_fetcher is not None
            )

    def test_delineator_and_login_tab_ui_structure(self) -> None:
        """Verify top header removal, Account tab, and Delineation UI."""
        html_path = (
            Path(__file__).resolve().parent.parent / 'static' / 'index.html'
        )
        html = html_path.read_text(encoding='utf-8')

        assert '<header class="hidden" aria-hidden="true">' in html
        assert 'data-tab="tab-login"' not in html
        assert 'id="loginTabBtn"' not in html
        assert '<section id="tab-login"' not in html
        assert 'data-tab="tab-account"' in html
        assert '<section id="tab-account"' in html
        assert 'id="loginTabUsernameInput"' in html
        assert 'id="loginTabSubmitBtn"' in html
        assert '1. River Network' in html
        assert '>River Network</label>' in html
        assert 'data-alias="demSelect"' in html
        assert 'data-dem-id="hydrosheds_90m"' in html
        assert 'data-dem-id="merit_hydro_90m"' in html

    def test_late_populated_datasets_recover_without_cache_reset(self) -> None:
        """Verify river, vector, and DEM singletons recover on file arrival."""
        with ExitStack() as stack:
            late_root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            empty_dem = late_root / 'empty_dem'
            populated_dem = late_root / 'dem' / 'hydrosheds_90m' / 'tiles_5deg'
            empty_dem.mkdir(parents=True, exist_ok=True)
            _patch_hydro_config(stack, late_root)
            stack.enter_context(
                mock.patch.dict(
                    _frontend_config.DEM_TILE_LOCATIONS,
                    {'hydrosheds_90m': (empty_dem, populated_dem)},
                )
            )
            # Empty local dir must not shadow populated cache.
            (_frontend_config.HYDRO_BASINS_DIR / 'hydrobasins_units').mkdir(
                parents=True, exist_ok=True
            )
            reset_delineator_caches()

            assert get_river_network('hydroatlas') is None
            assert get_vector_delineator('hydroatlas') is None
            with pytest.raises(ValueError, match=r'searched '):
                HydroDelineator('hydroatlas').delineate_catchment(
                    lat=39.6828, lon=-88.7729, mode='official_ridgeline'
                )
            initial_dem = get_dem_delineator('hydrosheds_90m')
            assert initial_dem.tiles_dir == empty_dem.resolve()

            # Populate files without calling reset_delineator_caches.
            _build_hermetic_hydro_fixtures(late_root)
            paths = resolve_hydrography_paths()
            assert paths['hydrorivers_shp'].is_file()
            assert any(paths['hydrobasins_dir'].glob('*.shp'))

            assert get_river_network('hydroatlas') is not None
            assert get_vector_delineator('hydroatlas') is not None
            updated_dem = get_dem_delineator('hydrosheds_90m')
            assert updated_dem.tiles_dir == populated_dem.resolve()

            with mock.patch.object(
                updated_dem,
                'close_tile_cache',
                wraps=updated_dem.close_tile_cache,
            ) as close_spy:
                res = HydroDelineator('hydroatlas').delineate_catchment(
                    lat=39.6828, lon=-88.7729, mode='dem_flow_direction'
                )
                assert (
                    res['properties']['outlet']['reach_id'] == 'HYRIV_70000001'
                )
                reset_delineator_caches()
                assert close_spy.call_count == 1


if __name__ == '__main__':
    unittest.main()
