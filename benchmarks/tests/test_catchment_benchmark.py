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

"""Unit tests for catchment delineation benchmark, builder, and common."""

from __future__ import annotations

import json
import math
import nturl2path
import sys
import urllib.request
from pathlib import Path, PureWindowsPath
from typing import TYPE_CHECKING, Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely.wkt
from shapely.geometry import LineString, Polygon, box

import benchmarks._common as common_mod
import benchmarks.catchment_delineation as cd_bench
from benchmarks.catchment_delineation import (
    _evaluate_single_basin,
    compute_iou_and_metrics,
    run_benchmark,
    summarize_results,
)
from benchmarks.tests.conftest import symlink_or_skip
from benchmarks.tools import build_benchmark_dataset
from openhydronet.multimet.catchment_delineation import (
    TILE_CELLS,
    RiverNetwork,
)
from openhydronet.multimet.catchment_delineation import gcs as dem_gcs
from openhydronet.multimet.catchment_delineation.datasets import (
    MERIT_HYDRO_90M,
    DemDataset,
)
from openhydronet.multimet.utils.geometry import geodesic_area_km2

if TYPE_CHECKING:
    from collections.abc import Iterable

pytestmark = pytest.mark.unit

_SOUTH_D8 = 4
_WEST_D8 = 16
_EAST_D8 = 1
_CHANNEL_LAT = 35.0 + (6000 - 2998.5) * (5.0 / 6000)
_CHANNEL_LON = -90.0 + 3001.5 * (5.0 / 6000)
_CHANNEL_WKT = box(-87.500, 37.499, -87.498, 37.502).wkt
_WIDE_WKT = box(-87.6, 37.4, -87.4, 37.6).wkt


def _make_basin_row(
    gauge_id: str | int = 'test_001',
    *,
    area_col: str = 'reference_area_km2',
    **overrides: object,
) -> dict[str, Any]:
    """Build a canonical benchmark basin input row dictionary."""
    row: dict[str, Any] = {
        'gauge_id': gauge_id,
        'continent': 'North America',
        'hemisphere': 'NW',
        'size_tier': '1_micro',
        'latitude': _CHANNEL_LAT,
        'longitude': _CHANNEL_LON,
        area_col: 0.03,
        'geometry_wkt': _CHANNEL_WKT,
    }
    if 'lat' in overrides:
        row['latitude'] = overrides.pop('lat')
    if 'lon' in overrides:
        row['longitude'] = overrides.pop('lon')
    if 'ref_area_km2' in overrides and area_col != 'ref_area_km2':
        row[area_col] = overrides.pop('ref_area_km2')
    row.update(overrides)
    return row


def _write_synthetic_tile(
    directory: Path, filename: str = 'n40w090.npy'
) -> Path:
    """Create a synthetic 5x5 degree tile with several small D8 basins."""
    directory.mkdir(parents=True, exist_ok=True)
    tile_file = directory / filename
    arr = np.zeros((TILE_CELLS, TILE_CELLS), dtype=np.uint8)
    for r_c in (381, 1000, 2000):
        for c_c in (1000, 1473, 2000):
            arr[r_c - 1, c_c] = _SOUTH_D8
            arr[r_c - 2, c_c] = _SOUTH_D8
            arr[r_c - 1, c_c + 1] = _WEST_D8
            arr[r_c, c_c - 1] = _EAST_D8
    np.save(tile_file, arr)
    return tile_file


@pytest.fixture(scope='module')
def synthetic_tile_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create a module-scoped synthetic 5x5 deg D8 tile n40w090."""
    tile_dir = tmp_path_factory.mktemp('synthetic_tiles')
    grid = np.zeros((6000, 6000), dtype=np.uint8)
    grid[3000, 3000] = 64  # North
    grid[2999, 3000] = 64  # North
    grid[2998, 3000] = 1  # East
    grid[2998, 3001] = 1  # East (outlet)
    np.save(tile_dir / 'n40w090.npy', grid)
    return tile_dir


@pytest.fixture(scope='module')
def channel_tile_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create a module-scoped multi-outlet synthetic 5x5 deg D8 tile."""
    tile_dir = tmp_path_factory.mktemp('channel_tiles')
    _write_synthetic_tile(tile_dir)
    return tile_dir


class TestCatchmentBenchmarkModule:
    """Tests for ``benchmarks.catchment_delineation``."""

    def test_evaluate_single_basin_success(
        self, synthetic_tile_dir: Path
    ) -> None:
        """Verify successful single-basin delineation produces valid metrics."""
        res, _ = _evaluate_single_basin(
            _make_basin_row(),
            tiles_dir=str(synthetic_tile_dir),
            gcs_uri=None,
            cache_dir=None,
            snap_window_cells=5,
            use_area_hint=True,
            save_geometries=False,
        )
        assert res['gauge_id'] == 'test_001'
        assert res['status'] == 'SUCCESS'
        assert res['del_area_km2'] > 0
        assert res['iou'] >= 0.0

    def test_evaluate_single_basin_out_of_coverage(
        self, synthetic_tile_dir: Path
    ) -> None:
        """Verify out-of-coverage basins report NaN unconditional IoU."""
        row = _make_basin_row(
            'arctic_001',
            lat=65.0,
            lon=-140.0,
            ref_area_km2=150.0,
            geometry_wkt=box(-140.1, 64.9, -139.9, 65.1).wkt,
            size_tier='2_small',
        )
        res, _ = _evaluate_single_basin(
            row,
            tiles_dir=str(synthetic_tile_dir),
            gcs_uri=None,
            cache_dir=None,
            snap_window_cells=5,
            use_area_hint=True,
            save_geometries=False,
        )
        assert res['status'].startswith('OUT_OF_COVERAGE')
        assert np.isnan(res['iou'])
        assert np.isnan(res['iou_unconditional'])

    def test_evaluate_single_basin_area_hint_failure_and_report_penalization(
        self, synthetic_tile_dir: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Verify area-hint failures are penalized to 0.0 in summaries."""
        row_fail = _make_basin_row(
            'hint_fail_001',
            ref_area_km2=5000.0,
            geometry_wkt=_WIDE_WKT,
            size_tier='4_large',
        )
        res_fail, _ = _evaluate_single_basin(
            row_fail,
            tiles_dir=str(synthetic_tile_dir),
            snap_window_cells=5,
            use_area_hint=True,
            save_geometries=True,
        )
        assert res_fail['status'].startswith('AREA_HINT_FAILURE')
        assert res_fail['iou_unconditional'] == 0.0
        assert res_fail['del_geometry_wkt'] is None

        res_ok, _ = _evaluate_single_basin(
            dict(row_fail, gauge_id='ok_001', reference_area_km2=0.03),
            tiles_dir=str(synthetic_tile_dir),
            snap_window_cells=5,
            use_area_hint=True,
            save_geometries=True,
        )
        assert res_ok['status'] == 'SUCCESS'
        assert res_ok['del_geometry_wkt'] is not None

        summarize_results(pd.DataFrame([res_ok, res_fail]), total_time=1.0)
        captured = capsys.readouterr().out
        assert 'UNCONDITIONAL IN-COVERAGE METRICS' in captured
        assert (
            'CONDITIONAL SUCCESS METRICS (status == SUCCESS only)' in captured
        )
        assert 'Unconditional IoU Lower Tail : Min=' in captured

    def test_run_benchmark_and_export_redelineated_dataset(
        self, synthetic_tile_dir: Path, tmp_path: Path
    ) -> None:
        """Verify run_benchmark exports metrics and redelineated Parquet."""
        dataset_path = tmp_path / 'bench_in.parquet'
        pd.DataFrame(
            [
                _make_basin_row('ok_001', area_col='ref_area_km2'),
                _make_basin_row(
                    'fail_002',
                    ref_area_km2=5000.0,
                    geometry_wkt=_WIDE_WKT,
                    area_col='ref_area_km2',
                    size_tier='4_large',
                ),
            ]
        ).to_parquet(dataset_path, index=False)

        output_path = tmp_path / 'bench_out.parquet'
        export_path = tmp_path / 'redelineated.parquet'
        res_df = run_benchmark(
            dataset_path=dataset_path,
            tiles_dir=synthetic_tile_dir,
            workers=1,
            snap_window_cells=5,
            use_area_hint=True,
            output_path=output_path,
            save_geometries=True,
            export_redelineated_dataset_path=export_path,
        )
        assert len(res_df) == 2
        assert output_path.exists()
        assert export_path.exists()

        exported = pd.read_parquet(export_path)
        assert len(exported) == 2
        ok_wkt = exported.loc[
            exported['gauge_id'] == 'ok_001', 'geometry_wkt'
        ].iloc[0]
        fail_row = exported.loc[exported['gauge_id'] == 'fail_002'].iloc[0]
        assert ok_wkt is not None
        assert pd.isna(fail_row['geometry_wkt'])
        assert fail_row['delineation_status'].startswith('AREA_HINT_FAILURE')

    def test_benchmark_metrics_return_nan_not_zero(
        self, channel_tile_dir: Path, tmp_path: Path
    ) -> None:
        """Metric failures or zero ref areas must return NaN, not 0.0."""
        poly = box(0, 0, 1, 1)
        metrics = compute_iou_and_metrics(poly, poly, 0.0, 100.0)
        assert all(math.isnan(val) for val in metrics)

        bench_pq = tmp_path / 'bench.parquet'
        pd.DataFrame(
            [
                _make_basin_row(
                    'valid_1',
                    lat=39.6828,
                    lon=-88.7729,
                    geometry_wkt=box(-88.78, 39.68, -88.77, 39.69).wkt,
                ),
                _make_basin_row(
                    'ooc_1',
                    lat=65.0,
                    lon=-150.0,
                    ref_area_km2=100.0,
                    geometry_wkt=box(-150.1, 64.9, -149.9, 65.1).wkt,
                ),
            ]
        ).to_parquet(bench_pq, index=False)

        res_df = run_benchmark(
            dataset_path=bench_pq, tiles_dir=channel_tile_dir, workers=1
        )
        ooc_row = res_df[res_df['gauge_id'] == 'ooc_1'].iloc[0]
        assert math.isnan(ooc_row['iou'])
        assert math.isnan(ooc_row['area_bias_pct'])

    def test_hybrid_mode_caches_river_network_and_does_not_swallow_bugs(
        self,
        channel_tile_dir: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Verify RiverNetwork loads once per cache key and bugs propagate."""
        rivers_shp = tmp_path / 'HydroRIVERS_v10_na.shp'
        gpd.GeoDataFrame(
            {
                'HYRIV_ID': [101],
                'NEXT_DOWN': [0],
                'MAIN_RIV': [101],
                'LENGTH_KM': [2.5],
                'DIST_DN_KM': [0.0],
                'DIST_UP_KM': [2.5],
                'CATCH_SKM': [1.2],
                'UPLAND_SKM': [1.2],
                'DIS_AV_CMS': [0.5],
                'ORD_STRA': [2],
                'ORD_CLAS': [1],
                'ORD_FLOW': [6],
                'HYBAS_L12': [1001],
            },
            geometry=[LineString([(-88.78, 39.70), (-88.78, 39.68)])],
            crs='EPSG:4326',
        ).to_file(rivers_shp)

        cd_bench._get_cached_river_network.cache_clear()  # noqa: SLF001
        load_calls = 0
        orig_from_hydrorivers = RiverNetwork.from_hydrorivers

        def _counting_from_hydrorivers(path: str | Path) -> RiverNetwork:
            nonlocal load_calls
            load_calls += 1
            return orig_from_hydrorivers(path)

        monkeypatch.setattr(
            RiverNetwork, 'from_hydrorivers', _counting_from_hydrorivers
        )
        row = _make_basin_row(
            'hyb_1',
            lat=39.6828,
            lon=-88.7729,
            geometry_wkt=box(-88.78, 39.68, -88.77, 39.69).wkt,
        )
        res1, _ = _evaluate_single_basin(
            row,
            tiles_dir=str(channel_tile_dir),
            mode='hybrid',
            river_network_path=str(rivers_shp),
        )
        res2, _ = _evaluate_single_basin(
            row,
            tiles_dir=str(channel_tile_dir),
            mode='hybrid',
            river_network_path=str(rivers_shp),
        )
        assert res1['status'] == 'SUCCESS'
        assert res2['status'] == 'SUCCESS'
        assert load_calls == 1

        def _unexpected_bug(*_args: object, **_kwargs: object) -> None:
            raise TypeError('unexpected programming bug')

        monkeypatch.setattr(cd_bench, 'delineate_hybrid', _unexpected_bug)
        with pytest.raises(TypeError, match='unexpected programming bug'):
            _evaluate_single_basin(
                row,
                tiles_dir=str(channel_tile_dir),
                mode='hybrid',
                river_network_path=str(rivers_shp),
            )

    def test_get_cached_river_network_routes_gdb_and_merit_dirs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Route RiverATLAS .gdb/dirs to from_hydrorivers, not MERIT."""
        gdb_dir = tmp_path / 'RiverATLAS_v10.gdb'
        gdb_dir.mkdir()
        regional_dir = tmp_path / 'RiverATLAS_regional'
        regional_dir.mkdir()
        (regional_dir / 'RiverATLAS_v10_na.shp').write_bytes(b'')
        shp_file = tmp_path / 'HydroRIVERS_v10_na.shp'
        shp_file.write_bytes(b'')
        merit_dir = tmp_path / 'merit_rivers'
        merit_dir.mkdir()
        (merit_dir / 'riv_pfaf_71_MERIT_Hydro_v07_Basins_v01.shp').write_bytes(
            b''
        )
        merit_empty_dir = tmp_path / 'merit_empty'
        merit_empty_dir.mkdir()
        merit_nested = tmp_path / 'merit_nested'
        (merit_nested / 'pfaf_level_02').mkdir(parents=True)
        (merit_nested / 'pfaf_level_02' / 'riv_pfaf_71.shp').write_bytes(b'')
        gpkg_file = tmp_path / 'RiverATLAS_v10.gpkg'
        gpkg_file.write_bytes(b'')
        parquet_file = tmp_path / 'HydroRIVERS_v10.parquet'
        parquet_file.write_bytes(b'')

        calls: list[tuple[str, Path]] = []

        def _fake_hydro(path: str | Path) -> object:
            calls.append(('hydrorivers', Path(path)))
            return ('hydrorivers', Path(path))

        def _fake_merit(path: str | Path) -> object:
            calls.append(('merit', Path(path)))
            return ('merit', Path(path))

        monkeypatch.setattr(RiverNetwork, 'from_hydrorivers', _fake_hydro)
        monkeypatch.setattr(RiverNetwork, 'from_merit_basins', _fake_merit)
        cd_bench._get_cached_river_network.cache_clear()  # noqa: SLF001
        try:
            assert cd_bench._get_cached_river_network(  # noqa: SLF001
                str(gdb_dir), 'hydrosheds_90m'
            ) == ('hydrorivers', gdb_dir)
            assert cd_bench._get_cached_river_network(  # noqa: SLF001
                str(regional_dir), 'hydrosheds_90m'
            ) == ('hydrorivers', regional_dir)
            assert cd_bench._get_cached_river_network(  # noqa: SLF001
                str(shp_file), 'hydrosheds_90m'
            ) == ('hydrorivers', shp_file)
            assert cd_bench._get_cached_river_network(  # noqa: SLF001
                str(merit_dir), 'hydrosheds_90m'
            ) == ('merit', merit_dir)
            assert cd_bench._get_cached_river_network(  # noqa: SLF001
                str(merit_empty_dir), 'merit_hydro_90m'
            ) == ('merit', merit_empty_dir)
            assert cd_bench._get_cached_river_network(  # noqa: SLF001
                str(merit_nested), 'hydrosheds_90m'
            ) == ('merit', merit_nested)
            for hydro_path in (
                gdb_dir,
                regional_dir,
                shp_file,
                gpkg_file,
                parquet_file,
            ):
                assert cd_bench._get_cached_river_network(  # noqa: SLF001
                    str(hydro_path), 'merit_hydro_90m'
                ) == ('hydrorivers', hydro_path)
        finally:
            cd_bench._get_cached_river_network.cache_clear()  # noqa: SLF001

        assert calls == [
            ('hydrorivers', gdb_dir),
            ('hydrorivers', regional_dir),
            ('hydrorivers', shp_file),
            ('merit', merit_dir),
            ('merit', merit_empty_dir),
            ('merit', merit_nested),
            ('hydrorivers', gdb_dir),
            ('hydrorivers', regional_dir),
            ('hydrorivers', shp_file),
            ('hydrorivers', gpkg_file),
            ('hydrorivers', parquet_file),
        ]

    def test_get_cached_river_network_geoparquet_nested_and_symlink_safe(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Route .geoparquet & nested RiverATLAS dirs; ignore symlink dirs."""
        geopq = tmp_path / 'RiverATLAS_v10.geoparquet'
        geopq.write_bytes(b'')
        nested_shp_dir = tmp_path / 'ra_dir'
        (nested_shp_dir / 'RiverATLAS_v10_shp').mkdir(parents=True)
        (
            nested_shp_dir / 'RiverATLAS_v10_shp' / 'RiverATLAS_v10_eu.shp'
        ).write_bytes(b'')
        nested_gdb_dir = tmp_path / 'ra_gdb_dir'
        (nested_gdb_dir / 'RiverATLAS_v10' / 'RiverATLAS_Data_v10.gdb').mkdir(
            parents=True
        )

        merit_loop = tmp_path / 'merit_with_loop'
        merit_loop.mkdir()
        (merit_loop / 'loop').symlink_to(merit_loop, target_is_directory=True)
        (merit_loop / 'ext_ra').symlink_to(
            nested_shp_dir, target_is_directory=True
        )
        (merit_loop / 'riv_pfaf_71.shp').write_bytes(b'')

        monkeypatch.setattr(
            RiverNetwork, 'from_hydrorivers', lambda p: ('hydrorivers', Path(p))
        )
        monkeypatch.setattr(
            RiverNetwork, 'from_merit_basins', lambda p: ('merit', Path(p))
        )
        cd_bench._get_cached_river_network.cache_clear()  # noqa: SLF001
        try:
            for hydro_path in (geopq, nested_shp_dir, nested_gdb_dir):
                assert cd_bench._get_cached_river_network(  # noqa: SLF001
                    str(hydro_path), 'merit_hydro_90m'
                ) == ('hydrorivers', hydro_path)
            assert cd_bench._get_cached_river_network(  # noqa: SLF001
                str(merit_loop), 'merit_hydro_90m'
            ) == ('merit', merit_loop)
        finally:
            cd_bench._get_cached_river_network.cache_clear()  # noqa: SLF001

    def test_contains_hydrorivers_ignores_gdb_file_and_file_symlinks(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Ignore regular .gdb files plus live/dangling symlinked sources."""
        gdb_file_dir = tmp_path / 'gdb_file_dir'
        gdb_file_dir.mkdir()
        (gdb_file_dir / 'RiverATLAS_v10.gdb').write_bytes(b'not a dir')
        assert not cd_bench._contains_hydrorivers_source(gdb_file_dir)  # noqa: SLF001

        real_shp = tmp_path / 'outside.shp'
        real_shp.write_bytes(b'')
        sym_shp_dir = tmp_path / 'sym_shp_dir'
        sym_shp_dir.mkdir()
        symlink_or_skip(sym_shp_dir / 'RiverATLAS_v10_na.shp', real_shp)

        dangling_dir = tmp_path / 'dangling_dir'
        dangling_dir.mkdir()
        symlink_or_skip(
            dangling_dir / 'HydroRIVERS_v10.geoparquet',
            tmp_path / 'missing_target.geoparquet',
        )

        monkeypatch.setattr(
            RiverNetwork, 'from_hydrorivers', lambda p: ('hydrorivers', Path(p))
        )
        monkeypatch.setattr(
            RiverNetwork, 'from_merit_basins', lambda p: ('merit', Path(p))
        )
        cd_bench._get_cached_river_network.cache_clear()  # noqa: SLF001
        try:
            for candidate in (gdb_file_dir, sym_shp_dir, dangling_dir):
                assert not cd_bench._contains_hydrorivers_source(candidate)  # noqa: SLF001
                assert cd_bench._get_cached_river_network(  # noqa: SLF001
                    str(candidate), 'merit_hydro_90m'
                ) == ('merit', candidate)
        finally:
            cd_bench._get_cached_river_network.cache_clear()  # noqa: SLF001

    def test_gcs_precache_uses_dataset_cache_dir_merit_and_skips_missing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """B1: GCS precache uses dataset_cache_dir, MERIT >60N, skips 404."""
        dataset_path = tmp_path / 'merit_basins.parquet'
        pd.DataFrame(
            [
                _make_basin_row('arctic_merit', lat=65.0, lon=-140.0),
                _make_basin_row('midlat_merit', lat=37.5, lon=-87.5),
            ]
        ).to_parquet(dataset_path, index=False)

        cache_dir = tmp_path / 'gcs_cache'
        expected_ds_dir = (cache_dir / MERIT_HYDRO_90M.id).resolve()
        precache_calls: list[dict[str, Any]] = []
        download_calls: list[tuple[int, int, Path, DemDataset | None]] = []

        orig_precache = dem_gcs.precache_tiles_for_coords

        def _spy_precache(
            coords: Iterable[tuple[float, float]],
            *,
            cache_dir: str | Path,
            gcs_uri: str,
            dataset: DemDataset | None = None,
        ) -> set[Path]:
            precache_calls.append(
                {
                    'cache_dir': Path(cache_dir),
                    'gcs_uri': gcs_uri,
                    'dataset': dataset,
                }
            )
            return orig_precache(
                coords, cache_dir=cache_dir, gcs_uri=gcs_uri, dataset=dataset
            )

        def _fake_download(  # noqa: PLR0913 - matches download_tile_from_gcs
            lat_top: int,
            lon_left: int,
            target_dir: str | Path,
            source_uri: str,
            *,
            created_files: set[Path] | None = None,
            dataset: DemDataset | None = None,
        ) -> Path:
            del source_uri
            tdir = Path(target_dir)
            download_calls.append((lat_top, lon_left, tdir, dataset))
            if lat_top > 60:
                raise FileNotFoundError(f'Missing ocean/arctic tile {lat_top}')
            tdir.mkdir(parents=True, exist_ok=True)
            tile_file = tdir / f'n{lat_top:02d}w{abs(lon_left):03d}.npy'
            tile_file.write_bytes(b'stub')
            if created_files is not None:
                created_files.add(tile_file)
            return tile_file

        def _stub_eval(
            rows: list[dict[str, Any]], *_args: object, **_kwargs: object
        ) -> list[dict[str, Any]]:
            return [
                {
                    'gauge_id': r['gauge_id'],
                    'continent': r['continent'],
                    'hemisphere': r['hemisphere'],
                    'size_tier': r['size_tier'],
                    'iou': float('nan'),
                    'dice': float('nan'),
                    'abs_area_err_pct': float('nan'),
                    'status': 'OUT_OF_COVERAGE: stub',
                }
                for r in rows
            ]

        monkeypatch.setattr(
            cd_bench, 'precache_tiles_for_coords', _spy_precache
        )
        monkeypatch.setattr(dem_gcs, 'download_tile_from_gcs', _fake_download)
        monkeypatch.setattr(cd_bench, '_evaluate_basins', _stub_eval)

        res_df = run_benchmark(
            dataset_path=dataset_path,
            gcs_uri='gs://fake-bucket/merit-tiles',
            cache_dir=cache_dir,
            dataset=MERIT_HYDRO_90M,
            workers=1,
        )
        assert len(res_df) == 2
        assert len(precache_calls) == 1
        assert precache_calls[0]['cache_dir'] == expected_ds_dir
        assert precache_calls[0]['dataset'] == MERIT_HYDRO_90M
        attempted_lats = {lat_top for lat_top, _, _, _ in download_calls}
        assert (
            65 in attempted_lats
        )  # 65.0N tile attempted under MERIT_HYDRO_90M
        assert 40 in attempted_lats
        assert all(
            tdir == expected_ds_dir and ds == MERIT_HYDRO_90M
            for _, _, tdir, ds in download_calls
        )

    def test_boundary_crossing_coverage_error_classified_as_out_of_coverage(
        self, synthetic_tile_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """B2: Boundary-crossing DEM coverage errors classify as OOC (NaN)."""
        ooc_msg = (
            'Watershed extends north past the DEM coverage boundary (60.0°N)'
        )

        # Direct coverage error from delineate_safe.
        monkeypatch.setattr(
            cd_bench.DemDelineator,
            'delineate_safe',
            lambda *_a, **_kw: (None, ooc_msg),
        )
        res_direct, _ = _evaluate_single_basin(
            _make_basin_row('boundary_direct'),
            tiles_dir=str(synthetic_tile_dir),
            snap_window_cells=5,
        )
        assert res_direct['status'].startswith('OUT_OF_COVERAGE')
        assert math.isnan(res_direct['iou'])
        assert math.isnan(res_direct['iou_unconditional'])
        assert math.isnan(res_direct['dice_unconditional'])

        # Area-hint failure that reveals a coverage boundary on no-hint retry.
        def _hint_then_ooc(
            _self: object,
            *,
            expected_area_km2: float | None = None,
            **_kw: object,
        ) -> tuple[None, str]:
            if expected_area_km2 is not None:
                return None, 'AREA HINT FAILURE: no match'
            return None, ooc_msg

        monkeypatch.setattr(
            cd_bench.DemDelineator, 'delineate_safe', _hint_then_ooc
        )
        res_fallback, _ = _evaluate_single_basin(
            _make_basin_row('boundary_hint'),
            tiles_dir=str(synthetic_tile_dir),
            use_area_hint=True,
        )
        assert res_fallback['status'].startswith('OUT_OF_COVERAGE')
        assert math.isnan(res_fallback['iou_unconditional'])

        # Non-coverage failure still maps to DELINEATION_FAILURE with 0.0.
        monkeypatch.setattr(
            cd_bench.DemDelineator,
            'delineate_safe',
            lambda *_a, **_kw: (None, 'Empty watershed polygon'),
        )
        res_fail, _ = _evaluate_single_basin(
            _make_basin_row('real_fail'),
            tiles_dir=str(synthetic_tile_dir),
        )
        assert res_fail['status'].startswith('DELINEATION_FAILURE')
        assert res_fail['iou_unconditional'] == 0.0
        assert res_fail['dice_unconditional'] == 0.0

    def test_hybrid_mode_requires_river_network_path_api_and_cli(
        self,
        synthetic_tile_dir: Path,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """B3: Hybrid mode requires river_network_path and no tile_fetcher."""
        dataset_path = tmp_path / 'hybrid_req.parquet'
        pd.DataFrame([_make_basin_row()]).to_parquet(dataset_path, index=False)

        with pytest.raises(ValueError, match='river_network_path is required'):
            run_benchmark(
                dataset_path=dataset_path,
                tiles_dir=synthetic_tile_dir,
                mode='hybrid',
                river_network_path=None,
            )

        with pytest.raises(SystemExit) as exc_info:
            cd_bench.main(
                [
                    '--dataset',
                    str(dataset_path),
                    '--tiles-dir',
                    str(synthetic_tile_dir),
                    '--mode',
                    'hybrid',
                ]
            )
        assert exc_info.value.code == 2
        assert '--river-network-path' in capsys.readouterr().err
        assert (
            'tile_fetcher' not in cd_bench._build_parser().format_help()  # noqa: SLF001
        )

    def test_export_redelineated_dataset_preserves_int64_gauge_id(
        self, synthetic_tile_dir: Path, tmp_path: Path
    ) -> None:
        """B4: int64 gauge_id keeps non-null geometry_wkt & status on export."""
        dataset_path = tmp_path / 'int64_ids.parquet'
        export_path = tmp_path / 'int64_redelineated.parquet'
        df_in = pd.DataFrame(
            [
                _make_basin_row(1013500, area_col='ref_area_km2'),
                _make_basin_row(
                    1013501,
                    ref_area_km2=5000.0,
                    geometry_wkt=_WIDE_WKT,
                    area_col='ref_area_km2',
                    size_tier='4_large',
                ),
            ]
        )
        assert df_in['gauge_id'].dtype == np.int64
        df_in.to_parquet(dataset_path, index=False)

        run_benchmark(
            dataset_path=dataset_path,
            tiles_dir=synthetic_tile_dir,
            workers=1,
            snap_window_cells=5,
            export_redelineated_dataset_path=export_path,
        )
        exported = pd.read_parquet(export_path)
        assert exported['gauge_id'].dtype == np.int64
        ok_row = exported.loc[exported['gauge_id'] == 1013500].iloc[0]
        fail_row = exported.loc[exported['gauge_id'] == 1013501].iloc[0]
        assert ok_row['delineation_status'] == 'SUCCESS'
        assert isinstance(ok_row['geometry_wkt'], str)
        assert ok_row['geometry_wkt']
        assert pd.isna(fail_row['geometry_wkt'])
        assert fail_row['delineation_status'].startswith('AREA_HINT_FAILURE')

    def test_geodesic_iou_repairs_bowtie_and_handles_null_geometry_wkt(
        self, synthetic_tile_dir: Path
    ) -> None:
        """Verify make_valid on bowtie polygons and null geometry_wkt guard."""
        bowtie = Polygon([(0.0, 0.0), (1.0, 1.0), (1.0, 0.0), (0.0, 1.0)])
        assert not bowtie.is_valid
        iou, dice, bias, abs_err = compute_iou_and_metrics(
            bowtie, bowtie, 100.0, 100.0
        )
        assert np.isclose(iou, 1.0)
        assert np.isclose(dice, 1.0)
        assert np.isclose(bias, 0.0)
        assert np.isclose(abs_err, 0.0)

        for null_wkt in (None, float('nan')):
            res, _ = _evaluate_single_basin(
                _make_basin_row('null_geom', geometry_wkt=null_wkt),
                tiles_dir=str(synthetic_tile_dir),
                snap_window_cells=5,
            )
            assert res['status'] == 'SUCCESS'
            assert res['del_area_km2'] > 0
            assert math.isnan(res['iou'])

    def test_clean_cache_runs_on_worker_failure_and_empty_filter_raises(
        self,
        synthetic_tile_dir: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Verify clean_cache finally cleanup and empty-filter ValueError."""
        dataset_path = tmp_path / 'filter_and_cache.parquet'
        pd.DataFrame([_make_basin_row()]).to_parquet(dataset_path, index=False)

        with pytest.raises(ValueError, match='No basins remain after applying'):
            run_benchmark(
                dataset_path=dataset_path,
                tiles_dir=synthetic_tile_dir,
                continents=['Antarctica'],
                workers=1,
            )

        cache_dir = tmp_path / 'ephemeral_cache'
        created_tile = (cache_dir / 'hydrosheds_90m' / 'n40w090.npy').resolve()

        def _fake_precache(*_args: object, **_kwargs: object) -> set[Path]:
            created_tile.parent.mkdir(parents=True, exist_ok=True)
            created_tile.write_bytes(b'cached')
            return {created_tile}

        def _boom(*_args: object, **_kwargs: object) -> None:
            raise RuntimeError('simulated worker crash')

        monkeypatch.setattr(
            cd_bench, 'precache_tiles_for_coords', _fake_precache
        )
        monkeypatch.setattr(cd_bench, '_evaluate_basins', _boom)

        with pytest.raises(RuntimeError, match='simulated worker crash'):
            run_benchmark(
                dataset_path=dataset_path,
                gcs_uri='gs://fake-bucket/tiles',
                cache_dir=cache_dir,
                clean_cache=True,
                workers=1,
            )
        assert not created_tile.exists()

    def test_success_with_null_geometry_wkt_not_penalized_to_zero(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """SUCCESS rows lacking reference polygons stay NaN, not 0.0."""
        res_df = pd.DataFrame(
            [
                {
                    'gauge_id': 'ok_with_geom',
                    'continent': 'North America',
                    'hemisphere': 'NW',
                    'size_tier': '1_micro',
                    'iou': 0.90,
                    'dice': 0.95,
                    'abs_area_err_pct': 2.0,
                    'status': 'SUCCESS',
                },
                {
                    'gauge_id': 'ok_null_geom',
                    'continent': 'North America',
                    'hemisphere': 'NW',
                    'size_tier': '1_micro',
                    'iou': float('nan'),
                    'dice': float('nan'),
                    'abs_area_err_pct': 1.0,
                    'status': 'SUCCESS',
                },
                {
                    'gauge_id': 'fail_in_cov',
                    'continent': 'North America',
                    'hemisphere': 'NW',
                    'size_tier': '1_micro',
                    'iou': float('nan'),
                    'dice': float('nan'),
                    'abs_area_err_pct': float('nan'),
                    'status': 'AREA_HINT_FAILURE: no channel',
                },
            ]
        )
        summary = summarize_results(res_df, total_time=0.5)
        captured = capsys.readouterr().out

        # Unconditional evaluates [0.90, NaN, 0.0] -> median 0.45, >=0.80: 50%.
        assert np.isclose(summary['unconditional_median_iou'], 0.45)
        assert np.isclose(summary['unconditional_mean_iou'], 0.45)
        assert np.isclose(summary['unconditional_pct_iou_80'], 50.0)
        assert np.isclose(summary['unconditional_median_dice'], 0.475)
        assert np.isclose(summary['unconditional_mean_dice'], 0.475)
        assert 'uncond med IoU=0.450 (>=0.80:  50.0%)' in captured

        # All-SUCCESS with null reference geometries yields NaN, never 0.0.
        only_null_succ = res_df.iloc[[1]].copy()
        null_summary = summarize_results(only_null_succ, total_time=0.1)
        assert math.isnan(null_summary['unconditional_median_iou'])
        assert math.isnan(null_summary['unconditional_pct_iou_80'])

    def test_repeated_workers1_clean_cache_and_midrun_failure_cleanup(
        self,
        synthetic_tile_dir: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Repeated workers=1 clean_cache runs close mmaps and clean tiles."""
        tile_bytes = (synthetic_tile_dir / 'n40w090.npy').read_bytes()
        dataset_path = tmp_path / 'repeat_gcs.parquet'
        pd.DataFrame([_make_basin_row('b1')]).to_parquet(
            dataset_path, index=False
        )
        cache_dir = tmp_path / 'gcs_repeat_cache'
        expected_tile = (cache_dir / 'hydrosheds_90m' / 'n40w090.npy').resolve()

        close_calls = 0
        orig_close = cd_bench.DemDelineator.close_tile_cache

        def _spy_close(self: cd_bench.DemDelineator) -> None:
            nonlocal close_calls
            close_calls += 1
            orig_close(self)

        def _fake_download(  # noqa: PLR0913 - matches download_tile_from_gcs
            lat_top: int,
            lon_left: int,
            target_dir: str | Path,
            source_uri: str,
            *,
            created_files: set[Path] | None = None,
            dataset: DemDataset | None = None,
        ) -> Path:
            del source_uri, dataset
            tdir = Path(target_dir)
            tdir.mkdir(parents=True, exist_ok=True)
            tile_file = (
                tdir / cd_bench.tile_key_to_filename(lat_top, lon_left)
            ).resolve()
            tile_file.write_bytes(tile_bytes)
            if created_files is not None:
                created_files.add(tile_file)
            return tile_file

        monkeypatch.setattr(
            cd_bench.DemDelineator, 'close_tile_cache', _spy_close
        )
        monkeypatch.setattr(dem_gcs, 'download_tile_from_gcs', _fake_download)
        monkeypatch.setattr(
            cd_bench.DemDelineator,
            '_fetch_missing_tile',
            lambda self, lat, lon, _name: _fake_download(
                lat,
                lon,
                self.dataset_cache_dir or tmp_path,
                self.gcs_uri or '',
                created_files=self.created_cache_files,
            ),
        )

        # Back-to-back runs with clean_cache=True must each succeed and clean.
        for _ in range(2):
            res_df = run_benchmark(
                dataset_path=dataset_path,
                gcs_uri='gs://fake-bucket/tiles',
                cache_dir=cache_dir,
                clean_cache=True,
                snap_window_cells=5,
                workers=1,
            )
            assert res_df.loc[0, 'status'] == 'SUCCESS'
            assert not expected_tile.exists()
            assert cd_bench._WORKER_STATE.delineator is None  # noqa: SLF001
            assert cd_bench._WORKER_STATE.key is None  # noqa: SLF001
        assert close_calls >= 2

        # Mid-run failure after basin 1 downloads on-demand tile must clean it.
        two_basins = tmp_path / 'two_basins.parquet'
        pd.DataFrame(
            [_make_basin_row('b1'), _make_basin_row('b2_boom')]
        ).to_parquet(two_basins, index=False)
        monkeypatch.setattr(
            cd_bench, 'precache_tiles_for_coords', lambda *_a, **_kw: set()
        )
        orig_eval_single = cd_bench._evaluate_single_basin  # noqa: SLF001

        def _eval_then_boom(
            row_dict: dict[str, Any], **kw: object
        ) -> tuple[dict[str, Any], list[str]]:
            if row_dict['gauge_id'] == 'b2_boom':
                raise RuntimeError('mid-run boom')
            return orig_eval_single(row_dict, **kw)  # type: ignore[arg-type]

        monkeypatch.setattr(cd_bench, '_evaluate_single_basin', _eval_then_boom)
        with pytest.raises(RuntimeError, match='mid-run boom'):
            run_benchmark(
                dataset_path=two_basins,
                gcs_uri='gs://fake-bucket/tiles',
                cache_dir=cache_dir,
                clean_cache=True,
                snap_window_cells=5,
                workers=1,
            )
        assert not expected_tile.exists()

    def test_gcs_missing_starting_tile_classified_as_out_of_coverage(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Missing GCS starting tile maps to OUT_OF_COVERAGE; neighbor fails."""
        dataset_path = tmp_path / 'gcs_ooc.parquet'
        pd.DataFrame([_make_basin_row('ocean_gcs')]).to_parquet(
            dataset_path, index=False
        )
        cache_dir = tmp_path / 'gcs_ooc_cache'

        def _missing_tile(
            lat_top: int, lon_left: int, *_args: object, **_kwargs: object
        ) -> Path:
            fname = cd_bench.tile_key_to_filename(lat_top, lon_left)
            raise FileNotFoundError(f'Tile {fname} not found in GCS')

        monkeypatch.setattr(dem_gcs, 'download_tile_from_gcs', _missing_tile)
        monkeypatch.setattr(
            cd_bench.DemDelineator,
            '_fetch_missing_tile',
            lambda _self, lat, lon, _name: _missing_tile(lat, lon),
        )
        res_df = run_benchmark(
            dataset_path=dataset_path,
            gcs_uri='gs://fake-bucket/tiles',
            cache_dir=cache_dir,
            workers=1,
        )
        row = res_df.iloc[0]
        assert row['status'].startswith('OUT_OF_COVERAGE')
        assert math.isnan(row['iou_unconditional'])
        assert math.isnan(row['dice_unconditional'])

        # Missing *neighbor* tile must still classify as DELINEATION_FAILURE.
        def _missing_neighbor(*_args: object, **_kwargs: object) -> None:
            raise FileNotFoundError(
                'Missing flow direction tile n45w090.npy for (45, -90).'
            )

        monkeypatch.setattr(
            cd_bench.DemDelineator, 'delineate_safe', _missing_neighbor
        )
        res_nb = run_benchmark(
            dataset_path=dataset_path,
            gcs_uri='gs://fake-bucket/tiles',
            cache_dir=cache_dir,
            workers=1,
        )
        nb_row = res_nb.iloc[0]
        assert nb_row['status'].startswith('DELINEATION_FAILURE')
        assert nb_row['iou_unconditional'] == 0.0


class TestCommonHelpers:
    """Tests for shared URI, filesystem, and sampling helpers in ``_common``."""

    def test_decode_file_uri_and_resolve_dataset_path_windows_and_ssrf(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Verify Windows file:///C:/... URIs and remote/SSRF rejections."""
        pq_file = tmp_path / 'sample.parquet'
        pd.DataFrame({'gauge_id': ['g1']}).to_parquet(pq_file, index=False)
        resolved, is_remote, label = common_mod.resolve_benchmark_dataset_path(
            pq_file.as_uri()
        )
        assert Path(resolved) == pq_file
        assert is_remote is False
        assert label == 'sample.parquet'

        with pytest.raises(ValueError, match=r'Unsupported remote file://'):
            common_mod.decode_file_uri('file://evil/share/bench.parquet')

        for bad_uri, pattern in (
            ('http://169.254.169.254/latest/meta-data', 'Unsupported URI'),
            ('local:///etc/hosts', 'Unsupported URI'),
            ('simplecache::gs://bucket/data.parquet', 'Chained fsspec'),
            ('file://evil/share/bench.parquet', r'Unsupported remote file://'),
        ):
            with pytest.raises(ValueError, match=pattern):
                common_mod.resolve_benchmark_dataset_path(
                    bad_uri, check_exists=False
                )

        # Simulate Windows url2pathname + WindowsPath for file:///C:/...
        class _FakeWindowsPath(PureWindowsPath):
            def expanduser(self) -> _FakeWindowsPath:
                return self

        monkeypatch.setattr(
            urllib.request, 'url2pathname', nturl2path.url2pathname
        )
        win_uri = 'file:///C:/data/my%20bench.parquet'
        assert common_mod.decode_file_uri(win_uri) == (
            r'C:\data\my bench.parquet'
        )
        monkeypatch.setattr(common_mod, 'Path', _FakeWindowsPath)
        w_res, w_remote, w_label = common_mod.resolve_benchmark_dataset_path(
            win_uri, check_exists=False
        )
        assert w_res == r'C:\data\my bench.parquet'
        assert w_remote is False
        assert w_label == 'my bench.parquet'

    def test_safe_rmtree_within_and_filter_and_sample_benchmark_df(
        self, tmp_path: Path
    ) -> None:
        """Verify safe_rmtree_within guards and exact stratified sampling."""
        parent = tmp_path / 'parent'
        child = parent / 'child'
        outside = tmp_path / 'outside'
        child.mkdir(parents=True)
        outside.mkdir(parents=True)
        (child / 'a.txt').write_text('x', encoding='utf-8')

        link = parent / 'sym_child'
        with pytest.raises(ValueError, match='outside'):
            common_mod.safe_rmtree_within(parent / '..' / 'outside', parent)
        nonexistent_escape = parent / '..' / 'new_dir'
        assert not nonexistent_escape.exists()
        with pytest.raises(ValueError, match='outside'):
            common_mod.safe_rmtree_within(nonexistent_escape, parent)
        with pytest.raises(ValueError, match='outside'):
            common_mod.safe_rmtree_within(parent, parent)
        with pytest.raises(ValueError, match='dangerous root'):
            common_mod.safe_rmtree_within(Path('/'), Path('/'))

        # Nonexistent path strictly inside parent returns cleanly.
        common_mod.safe_rmtree_within(parent / 'does_not_exist', parent)
        common_mod.safe_rmtree_within(child, parent)
        assert not child.exists()
        assert outside.exists()

        df = pd.DataFrame(
            {
                'gauge_id': [f'g{i}' for i in range(12)],
                'continent': ['Europe'] * 6 + ['Asia'] * 6,
                'size_tier': (['Small'] * 3 + ['Large'] * 3) * 2,
            }
        )
        for k in (2, 5, 9):
            sampled = common_mod.filter_and_sample_benchmark_df(df, samples=k)
            assert len(sampled) == k
        only_eu = common_mod.filter_and_sample_benchmark_df(
            df, regions=['Europe'], size_tiers=['Small'], samples=2
        )
        assert len(only_eu) == 2
        assert set(only_eu['continent']) == {'Europe'}
        with pytest.raises(ValueError, match='positive integer'):
            common_mod.filter_and_sample_benchmark_df(df, samples=0)

        # Keep symlink test last so Windows without symlink rights only skips
        # the symlink assertion rather than the assertions above.
        symlink_or_skip(link, outside)
        with pytest.raises(ValueError, match='symlink'):
            common_mod.safe_rmtree_within(link, parent)

    def test_stratified_sample_nan_groups_and_region_col(self) -> None:
        """NaN strata must not crash or drop rows below requested sample n."""
        df = pd.DataFrame(
            {
                'gauge_id': [f'g{i}' for i in range(6)],
                'continent': ['Europe', 'Europe', np.nan, np.nan, 'Asia', None],
                'size_tier': ['Small', np.nan, 'Small', None, 'Large', 'Large'],
                'dataset': ['camels', 'camels', 'hysets', 'hysets', 'gb', 'gb'],
            }
        )
        for k in (1, 3, 5):
            sampled = common_mod.filter_and_sample_benchmark_df(df, samples=k)
            assert len(sampled) == k
        by_ds = common_mod.filter_and_sample_benchmark_df(
            df, regions=['hysets'], samples=1, region_col='dataset'
        )
        assert len(by_ds) == 1
        assert set(by_ds['dataset']) == {'hysets'}

    def test_decode_file_uri_hardening(self) -> None:
        """Reject UNC/SMB, encoded backslashes, chained ::, NUL, .., HTTP."""
        for bad_uri, pattern in (
            ('file:////evil/share', r'Unsafe file://'),
            ('file://localhost//evil/share', r'Unsafe file://'),
            ('file:///%5c%5cevil/share', r'Unsafe file://'),
            ('file:///tmp/foo%3a%3abar', r'Unsafe file://'),
            ('file:///tmp/foo%00bar', r'Unsafe file://'),
            ('file:///tmp/a/../b', r'Unsafe file://'),
            ('http://localhost/x', r'Expected a file://'),
        ):
            with pytest.raises(ValueError, match=pattern):
                common_mod.decode_file_uri(bad_uri)

    def test_resolve_dataset_path_gcs_case_and_s3_validation(self) -> None:
        """Validate GS/GCS case normalization, Path('gs://...'), and S3."""
        for raw_uri in (
            'GS://my-bucket/dir/bench.parquet',
            'GCS://my-bucket/dir/bench.parquet',
            Path('gs://my-bucket/dir/bench.parquet'),
        ):
            resolved, is_remote, label = (
                common_mod.resolve_benchmark_dataset_path(
                    raw_uri, check_exists=False
                )
            )
            assert resolved == 'gs://my-bucket/dir/bench.parquet'
            assert is_remote is True
            assert label == 'bench.parquet'

        for bad_gcs in (
            'GS://my-bucket/dir/../secret.parquet',
            'GCS://my-bucket/dir/*.parquet',
            'GS://my-bucket/dir/*.parquet',
            'GCS://my-bucket/dir/../secret.parquet',
        ):
            with pytest.raises(
                ValueError, match=r'(?i)traversal|wildcard|invalid'
            ):
                common_mod.resolve_benchmark_dataset_path(
                    bad_gcs, check_exists=False
                )

        s3_res, s3_remote, s3_label = common_mod.resolve_benchmark_dataset_path(
            's3://valid-bucket-1/sub/bench.parquet', check_exists=False
        )
        assert s3_res == 's3://valid-bucket-1/sub/bench.parquet'
        assert s3_remote is True
        assert s3_label == 'bench.parquet'

        for bad_s3 in (
            's3:///no-bucket/bench.parquet',
            's3://Bad_Bucket/bench.parquet',
            's3://a/bench.parquet',
            's3://valid-bucket-1/a/../secret.parquet',
            's3://valid-bucket-1/a/*.parquet',
            's3://valid-bucket-1/a/[0-9].parquet',
            's3://valid-bucket-1/a\\b.parquet',
            's3://valid-bucket-1/a\x00b.parquet',
        ):
            with pytest.raises(ValueError, match=r'Invalid S3|Unsafe S3'):
                common_mod.resolve_benchmark_dataset_path(
                    bad_s3, check_exists=False
                )

    def test_same_storage_location_and_overlap(self, tmp_path: Path) -> None:
        """Check gs/gcs/GS, ~/, and parent/child overlap semantics."""
        assert common_mod.same_storage_location(
            'gs://bkt/dir/sub/', 'gcs://bkt/dir/sub'
        )
        assert common_mod.same_storage_location(
            'GS://bkt/dir/a/../sub', 'gs://bkt/dir/sub'
        )
        assert common_mod.same_storage_location('~/demo', Path.home() / 'demo')
        assert not common_mod.same_storage_location('gs://bkt/a', 'gs://bkt/b')
        assert not common_mod.same_storage_location(None, 'gs://bkt/a')

        assert common_mod.storage_locations_overlap(
            'gs://bkt/parent', 'GCS://bkt/parent/child'
        )
        assert common_mod.storage_locations_overlap(
            'GS://bkt/parent/child', 'gs://bkt/parent'
        )
        assert not common_mod.storage_locations_overlap(
            'gs://bkt/parent', 'gs://bkt/parent_other'
        )
        assert common_mod.storage_locations_overlap(
            tmp_path / 'p', tmp_path / 'p' / 'child'
        )
        assert not common_mod.storage_locations_overlap(
            tmp_path / 'p', tmp_path / 'p_other'
        )
        assert not common_mod.storage_locations_overlap(
            'gs://bkt/p', tmp_path / 'p'
        )

    def test_compute_mask_and_error_stats_shape_scale_and_single_point(
        self,
    ) -> None:
        """Check shape mismatch, small-scale invariance, and 1-pt var_ratio."""
        spec = common_mod.MaskErrorSpec(
            lhs_name='pred',
            rhs_name='ref',
            include_var_ratio=True,
            include_pearson=True,
        )
        with pytest.raises(ValueError, match='Shape mismatch'):
            common_mod.compute_mask_and_error_stats(
                np.ones((2, 3)), np.ones((3, 2)), spec
            )

        tiny_linear = common_mod.compute_mask_and_error_stats(
            np.array([1e-15, 2e-15, 3e-15]),
            np.array([2e-15, 4e-15, 6e-15]),
            spec,
        )
        assert np.isclose(tiny_linear['pearson_r'], 1.0)
        assert np.isclose(tiny_linear['var_ratio'], 0.25)

        tiny_const = common_mod.compute_mask_and_error_stats(
            np.array([1e-15, 1e-15, 1e-15]),
            np.array([1e-15, 1e-15, 1e-15]),
            spec,
        )
        assert np.isclose(tiny_const['pearson_r'], 1.0)
        assert np.isclose(tiny_const['var_ratio'], 1.0)

        single_pt = common_mod.compute_mask_and_error_stats(
            np.array([5.0]), np.array([5.0]), spec
        )
        assert math.isnan(single_pt['pearson_r'])
        assert math.isnan(single_pt['var_ratio'])


class TestBuildBenchmarkDatasetCLI:
    """Tests for ``benchmarks.tools.build_benchmark_dataset``."""

    def test_cli_requires_explicit_flags(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Verify CLI exits with error when required flags are omitted."""
        monkeypatch.setattr(sys, 'argv', ['build-benchmark-dataset'])
        with pytest.raises(SystemExit):
            build_benchmark_dataset.main()

    def test_missing_world_geojson_raises_file_not_found(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Verify missing world GeoJSON raises FileNotFoundError."""
        dummy_shp = tmp_path / 'test_basin_shapes.shp'
        dummy_shp.write_text('dummy', encoding='utf-8')
        monkeypatch.setattr(
            sys,
            'argv',
            [
                'build-benchmark-dataset',
                '--shapes',
                str(dummy_shp),
                '--world-geojson',
                str(tmp_path / 'nonexistent_world.geojson'),
                '--output',
                str(tmp_path / 'out.parquet'),
            ],
        )
        with pytest.raises(
            FileNotFoundError, match='World GeoJSON file does not exist'
        ):
            build_benchmark_dataset.main()

    def test_missing_shapes_raises_file_not_found(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Verify missing shapes path raises FileNotFoundError."""
        world_geojson = tmp_path / 'world.geojson'
        world_geojson.write_text(
            json.dumps({'type': 'FeatureCollection', 'features': []}),
            encoding='utf-8',
        )
        monkeypatch.setattr(
            sys,
            'argv',
            [
                'build-benchmark-dataset',
                '--shapes',
                str(tmp_path / 'nonexistent_dir'),
                '--world-geojson',
                str(world_geojson),
                '--output',
                str(tmp_path / 'out.parquet'),
            ],
        )
        with pytest.raises(
            FileNotFoundError, match='Shapefile path does not exist'
        ):
            build_benchmark_dataset.main()

    def test_happy_path_leading_zeros_reprojection_and_missing_crs(
        self, tmp_path: Path
    ) -> None:
        """Verify end-to-end build with leading zeros, CRSs, and Australia."""
        # Projected world GeoJSON (EPSG:3857) with uppercase CONTINENT.
        world_path = tmp_path / 'world_3857.geojson'
        gpd.GeoDataFrame(
            {'CONTINENT': ['North America', 'Europe', 'Australia']},
            geometry=[
                box(-100.0, 25.0, -60.0, 55.0),
                box(0.0, 35.0, 25.0, 60.0),
                box(110.0, -45.0, 155.0, -10.0),
            ],
            crs='EPSG:4326',
        ).to_crs('EPSG:3857').to_file(world_path, driver='GeoJSON')

        # Coordinate CSV with leading-zero USGS ID and a blank ID row.
        coords_csv = tmp_path / 'coords.csv'
        coords_csv.write_text(
            'gauge_id,latitude,longitude,calculated_drain_area\n'
            '01013500,45.5,-70.5,250.0\n'
            '   ,45.5,-70.5,100.0\n'
            'eu_001,48.5,10.5,0.0\n'
            'aus_001,-33.5,149.5,500.0\n',
            encoding='utf-8',
        )

        # Projected EPSG:3035 shapefile (European basin, area backfilled).
        eu_poly_wgs84 = box(10.0, 48.0, 11.0, 49.0)
        eu_shp = tmp_path / 'eu_basin_shapes.shp'
        gpd.GeoDataFrame(
            {'gauge_id': ['eu_001', '   ']},
            geometry=[eu_poly_wgs84, box(11.0, 48.0, 12.0, 49.0)],
            crs='EPSG:4326',
        ).to_crs('EPSG:3035').to_file(eu_shp)

        # WGS84 shapefile with leading-zero USGS ID and Australian basin.
        global_shp = tmp_path / 'global_basin_shapes.shp'
        gpd.GeoDataFrame(
            {'gauge_id': ['01013500', 'aus_001', '']},
            geometry=[
                box(-71.0, 45.0, -70.0, 46.0),
                box(149.0, -34.0, 150.0, -33.0),
                box(-72.0, 45.0, -71.5, 45.5),
            ],
            crs='EPSG:4326',
        ).to_file(global_shp)

        out_pq = tmp_path / 'benchmark_out.parquet'
        rc = build_benchmark_dataset.main(
            [
                '--shapes',
                str(eu_shp),
                str(global_shp),
                '--coords-csv',
                str(coords_csv),
                '--world-geojson',
                str(world_path),
                '--output',
                str(out_pq),
            ]
        )
        assert rc == 0
        out_df = pd.read_parquet(out_pq)
        assert set(out_df['gauge_id']) == {'01013500', 'eu_001', 'aus_001'}
        aus_row = out_df.loc[out_df['gauge_id'] == 'aus_001'].iloc[0]
        assert aus_row['continent'] == 'Oceania'

        eu_row = out_df.loc[out_df['gauge_id'] == 'eu_001'].iloc[0]
        assert eu_row['continent'] == 'Europe'
        eu_geom = shapely.wkt.loads(eu_row['geometry_wkt'])
        minx, miny, maxx, maxy = eu_geom.bounds
        assert 9.9 <= minx <= 10.1
        assert 10.9 <= maxx <= 11.1
        assert 47.9 <= miny <= 48.1
        assert 48.9 <= maxy <= 49.1
        expected_eu_area = geodesic_area_km2(eu_geom)
        assert np.isclose(
            eu_row['reference_area_km2'], expected_eu_area, rtol=1e-2
        )

        # Shapefile without CRS must be rejected.
        nocrs_shp = tmp_path / 'nocrs_basin_shapes.shp'
        gpd.GeoDataFrame(
            {'gauge_id': ['01013500']},
            geometry=[box(-71.0, 45.0, -70.0, 46.0)],
            crs='EPSG:4326',
        ).to_file(nocrs_shp)
        nocrs_shp.with_suffix('.prj').unlink()

        with pytest.raises(ValueError, match='has no CRS defined'):
            build_benchmark_dataset.main(
                [
                    '--shapes',
                    str(nocrs_shp),
                    '--coords-csv',
                    str(coords_csv),
                    '--world-geojson',
                    str(world_path),
                    '--output',
                    str(tmp_path / 'should_fail.parquet'),
                ]
            )

    def test_shapefile_fallback_columns_without_and_with_partial_coords_csv(
        self, tmp_path: Path
    ) -> None:
        """Shapefile lat/lon/area fallbacks work without or with partial CSV."""
        world_path = tmp_path / 'world.geojson'
        gpd.GeoDataFrame(
            {'continent': ['North America', 'Europe']},
            geometry=[
                box(-100.0, 25.0, -60.0, 55.0),
                box(0.0, 35.0, 25.0, 60.0),
            ],
            crs='EPSG:4326',
        ).to_file(world_path, driver='GeoJSON')

        # Include a blank-ID row in the middle to force non-contiguous index.
        shp_path = tmp_path / 'fallback_basin_shapes.shp'
        gpd.GeoDataFrame(
            {
                'gauge_id': ['na_1', '   ', 'eu_1', 'na_2'],
                'lat': [45.5, 40.0, 48.5, 42.5],
                'lon': [-70.5, -80.0, 10.5, -75.5],
                'area': [120.0, 50.0, 340.0, 85.0],
            },
            geometry=[
                box(-71.0, 45.0, -70.0, 46.0),
                box(-81.0, 39.5, -80.0, 40.5),
                box(10.0, 48.0, 11.0, 49.0),
                box(-76.0, 42.0, -75.0, 43.0),
            ],
            crs='EPSG:4326',
        ).to_file(shp_path)

        # Case 1: No --coords-csv at all (pure shapefile fallback columns).
        out_no_csv = tmp_path / 'no_csv.parquet'
        rc_no_csv = build_benchmark_dataset.main(
            [
                '--shapes',
                str(shp_path),
                '--world-geojson',
                str(world_path),
                '--output',
                str(out_no_csv),
            ]
        )
        assert rc_no_csv == 0
        df_no_csv = pd.read_parquet(out_no_csv).set_index('gauge_id')
        assert set(df_no_csv.index) == {'na_1', 'eu_1', 'na_2'}
        assert np.isclose(df_no_csv.loc['na_1', 'latitude'], 45.5)
        assert np.isclose(df_no_csv.loc['na_1', 'reference_area_km2'], 120.0)
        assert np.isclose(df_no_csv.loc['eu_1', 'longitude'], 10.5)
        assert np.isclose(df_no_csv.loc['eu_1', 'reference_area_km2'], 340.0)
        assert np.isclose(df_no_csv.loc['na_2', 'reference_area_km2'], 85.0)

        # Case 2: Partial --coords-csv (overrides na_1, NaN area for eu_1,
        # omits na_2 completely, and contains a blank-ID row).
        partial_csv = tmp_path / 'partial_coords.csv'
        partial_csv.write_text(
            'gauge_id,latitude,longitude,calculated_drain_area\n'
            'na_1,45.6,-70.6,999.0\n'
            '   ,40.0,-80.0,10.0\n'
            'eu_1,48.5,10.5,\n',
            encoding='utf-8',
        )
        out_partial = tmp_path / 'partial_csv.parquet'
        rc_partial = build_benchmark_dataset.main(
            [
                '--shapes',
                str(shp_path),
                '--coords-csv',
                str(partial_csv),
                '--world-geojson',
                str(world_path),
                '--output',
                str(out_partial),
            ]
        )
        assert rc_partial == 0
        df_part = pd.read_parquet(out_partial).set_index('gauge_id')
        assert set(df_part.index) == {'na_1', 'eu_1', 'na_2'}
        assert np.isclose(df_part.loc['na_1', 'latitude'], 45.6)
        assert np.isclose(df_part.loc['na_1', 'reference_area_km2'], 999.0)
        assert np.isclose(df_part.loc['eu_1', 'reference_area_km2'], 340.0)
        assert np.isclose(df_part.loc['na_2', 'latitude'], 42.5)
        assert np.isclose(df_part.loc['na_2', 'reference_area_km2'], 85.0)
