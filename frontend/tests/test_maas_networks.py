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

"""Unit tests for `frontend.maas_networks` and `build_river_pyramids`."""

from __future__ import annotations

import concurrent.futures
import json
import logging
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest import mock

import geopandas as gpd
import numpy as np
import pyogrio
import pytest
from shapely.geometry import LineString

import frontend.config as _frontend_config
import frontend.maas_networks as mn
import frontend.maas_pyramids as mp
from frontend.maas_pyramids import (
    FLOODHUB_PYRAMID_LOD,
    GEOGLOWS_LOD,
    GLOFAS_LOD,
    pyramid_signature,
    save_network_pyramid,
)
from frontend.river_indexer import get_river_indexer, reset_river_indexer_caches
from frontend.tests.conftest import make_symlink
from frontend.tools import build_river_pyramids

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@pytest.fixture(autouse=True)
def maas_dirs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[Path, Path]]:
    """Isolate `RIVER_NETWORKS_DIR`, `CACHE_DIR`, and all in-memory caches."""
    rn_dir = tmp_path / 'river_networks'
    cache_dir = tmp_path / 'cache'
    rn_dir.mkdir()
    cache_dir.mkdir()
    monkeypatch.setattr(_frontend_config, 'RIVER_NETWORKS_DIR', rn_dir)
    monkeypatch.setattr(_frontend_config, 'CACHE_DIR', cache_dir)
    mn.reset_maas_network_caches()
    reset_river_indexer_caches()
    yield rn_dir, cache_dir
    mn.reset_maas_network_caches()
    reset_river_indexer_caches()


def _empty_level(
    *,
    is_floodhub: bool = False,
    is_geoglows: bool = False,
) -> dict[str, np.ndarray]:
    """Return an empty pyramid level with matching metadata arrays."""
    lvl: dict[str, np.ndarray] = {
        'coords': np.zeros((0, 2), dtype=np.float32),
        'offsets': np.zeros(1, dtype=np.int64),
        'bbox': np.zeros((0, 4), dtype=np.float32),
        'amin': np.zeros(0, dtype=np.float32),
        'amax': np.zeros(0, dtype=np.float32),
    }
    if is_floodhub:
        lvl['river_id'] = np.zeros(0, dtype=np.int32)
        lvl['hybas_l12'] = np.zeros(0, dtype=np.int64)
        lvl['has_forecast'] = np.zeros(0, dtype=np.uint8)
        lvl['stream_order'] = np.zeros(0, dtype=np.int8)
    elif is_geoglows:
        lvl['river_id'] = np.zeros(0, dtype=np.int32)
    return lvl


def _level_from_lines(
    lines: list[list[tuple[float, float]]],
    *,
    amin: float = 500.0,
    amax: float = 1200.0,
    extra: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Construct a valid CSR level dictionary from coordinate sequences."""
    coords_list: list[tuple[float, float]] = []
    offsets = [0]
    bboxes: list[list[float]] = []
    for line in lines:
        coords_list.extend(line)
        offsets.append(len(coords_list))
        arr = np.asarray(line, dtype=np.float32)
        bboxes.append(
            [
                float(np.nanmin(arr[:, 0]))
                if np.any(np.isfinite(arr[:, 0]))
                else np.nan,
                float(np.nanmin(arr[:, 1]))
                if np.any(np.isfinite(arr[:, 1]))
                else np.nan,
                float(np.nanmax(arr[:, 0]))
                if np.any(np.isfinite(arr[:, 0]))
                else np.nan,
                float(np.nanmax(arr[:, 1]))
                if np.any(np.isfinite(arr[:, 1]))
                else np.nan,
            ]
        )
    n = len(lines)
    out: dict[str, np.ndarray] = {
        'coords': np.asarray(coords_list, dtype=np.float32).reshape(-1, 2),
        'offsets': np.asarray(offsets, dtype=np.int64),
        'bbox': np.asarray(bboxes, dtype=np.float32).reshape(-1, 4),
        'amin': np.full(n, amin, dtype=np.float32),
        'amax': np.full(n, amax, dtype=np.float32),
    }
    if extra:
        out.update(extra)
    return out


def _save_multi_level_pyramid(
    path: Path,
    model: str,
    level_overrides: dict[int, dict[str, np.ndarray]],
    **extra: np.ndarray,
) -> None:
    """Save a 9-level pyramid for `model` with selected levels populated."""
    table = {
        'glofas': GLOFAS_LOD,
        'geoglows': GEOGLOWS_LOD,
        'floodhub': FLOODHUB_PYRAMID_LOD,
    }[model]
    levels = [
        level_overrides.get(
            i,
            _empty_level(
                is_floodhub=(model == 'floodhub'),
                is_geoglows=(model == 'geoglows'),
            ),
        )
        for i in range(len(table))
    ]
    save_network_pyramid(path, levels, pyramid_signature(table), **extra)


@pytest.mark.unit
def test_get_model_network_validation_errors() -> None:
    """Verify unknown model, invalid zoom/bbox, and high-zoom span guard."""
    with pytest.raises(ValueError, match='Unknown MaaS model'):
        mn.get_model_network('cama_flood', -10.0, -10.0, 10.0, 10.0, zoom=4)
    with pytest.raises(ValueError, match='Unknown MaaS model'):
        mn.get_cached_network('cama_flood')

    for bad_zoom in (-1, 23, True, 4.5):
        with pytest.raises(ValueError, match='zoom'):
            mn.get_model_network(
                'glofas',
                -10.0,
                -10.0,
                10.0,
                10.0,
                zoom=bad_zoom,  # type: ignore[arg-type]
            )

    for bbox in (
        (float('nan'), 0.0, 10.0, 10.0),
        (0.0, float('inf'), 10.0, 10.0),
        (True, 0.0, 10.0, 10.0),  # type: ignore[arg-type]
        (0.0, 20.0, 10.0, 10.0),  # inverted lat
        (0.0, -95.0, 10.0, 10.0),  # lat < -90
        (0.0, 0.0, 10.0, 95.0),  # lat > 90
    ):
        with pytest.raises(ValueError, match=r'Bounding box|latitude'):
            mn.get_model_network('glofas', *bbox, zoom=4)

    # High-zoom span guard at zoom 10 (max span = 5.625 deg)
    with pytest.raises(ValueError, match='exceeds maximum'):
        mn.get_model_network('glofas', -10.0, -10.0, 10.0, 10.0, zoom=10)


@pytest.mark.unit
def test_antimeridian_split_and_hydro_river_fallback_no_lut(
    maas_dirs: tuple[Path, Path],
) -> None:
    """Verify antimeridian queries work with cached indexer and absent LUT."""
    rn_dir, _ = maas_dirs
    z2_path = rn_dir / 'global_pyramids' / 'global_rivers_fast_z2.geojson'
    z2_path.parent.mkdir(parents=True)
    z2_path.write_text(
        json.dumps(
            {
                'type': 'FeatureCollection',
                'features': [
                    {
                        'type': 'Feature',
                        'geometry': {
                            'type': 'LineString',
                            'coordinates': [[175.0, 0.0], [176.0, 1.0]],
                        },
                        'properties': {
                            'reach_id': 'HYRIV_101',
                            'stream_order': 9,
                            'upstream_area_km2': 50_000.0,
                        },
                    }
                ],
            }
        ),
        encoding='utf-8',
    )

    with (
        mock.patch.object(mn, 'get_active_flood_keys', return_value=set()),
        mock.patch.object(
            mn, 'enrich_network_features_live', return_value=(0, 0)
        ),
        mock.patch.object(mn, 'get_last_refresh_iso', return_value=None),
    ):
        res = mn.get_model_network('floodhub', 170.0, -10.0, -170.0, 10.0, 3)

    assert res['properties']['model'] == 'floodhub'
    assert len(res['features']) == 1
    # Absent FloodHub LUT must set has_forecast=False (never True!).
    assert res['features'][0]['properties']['has_forecast'] is False
    assert res['properties']['forecast_feature_count'] == 0


@pytest.mark.unit
def test_active_flood_promotion_finer_level_zoom3_and_zoom7(
    maas_dirs: tuple[Path, Path],
) -> None:
    """Verify promotion uses strictly finer level even when base feats empty."""
    rn_dir, _ = maas_dirs
    # Populate ONLY level 5 (min_area = 1000 km²); levels 0..4 are EMPTY so
    # both zoom=3 (level 0) and zoom=7 (level 4) have empty base feats and
    # MUST promote from level 5 (never level 2 which is coarser than zoom 7!).
    fine_lvl = _level_from_lines(
        [[(10.0, 20.0), (11.0, 21.0)]],
        extra={
            'river_id': np.array([777], dtype=np.int32),
            'hybas_l12': np.array([9009], dtype=np.int64),
            'has_forecast': np.array([1], dtype=np.uint8),
            'stream_order': np.array([6], dtype=np.int8),
        },
    )
    _save_multi_level_pyramid(
        rn_dir / 'floodhub' / 'floodhub_network_v1.npz',
        'floodhub',
        {5: fine_lvl},
    )
    # Also write LUT + multi-gauge catalog with collision on hybas_l12=9009
    # to confirm max(...) severity (3 > 1) and stream_order are preserved.
    np.savez(
        rn_dir / 'hydrorivers_floodhub_v1.npz',
        hyriv_id=np.array([777, 111], dtype=np.int32),
        hybas_l12=np.array([9009, 1001], dtype=np.int64),
        has_forecast=np.array([True, False], dtype=np.bool_),
    )
    np.savez(
        rn_dir / 'floodhub_gauges_v1.npz',
        gauge_id=np.array(['hybas_9009_a', 'hybas_9009_b']),
        lat=np.array([20.5, 20.5], dtype=np.float32),
        lon=np.array([10.5, 10.5], dtype=np.float32),
        hybas_id=np.array([9009, 9009], dtype=np.int64),
        has_forecast=np.array([True, True], dtype=np.bool_),
        quality_verified=np.array([True, True], dtype=np.bool_),
        severity_rank=np.array([3, 1], dtype=np.int8),
    )

    for zoom in (3, 7):
        with (
            mock.patch.object(
                mn, 'get_active_flood_keys', return_value={'hybas_9009'}
            ),
            mock.patch.object(
                mn, 'enrich_network_features_live', return_value=(1, 0)
            ) as enrich_mock,
            mock.patch.object(mn, 'get_last_refresh_iso', return_value=None),
        ):
            res = mn.get_model_network('floodhub', 5.0, 15.0, 15.0, 25.0, zoom)

        assert len(res['features']) == 1
        props = res['features'][0]['properties']
        assert props['promoted_flood'] is True
        assert props['gauge_id'] == 'hybas_9009'
        assert props['stream_order'] == 6
        assert props['severity_rank'] == 3
        assert res['properties']['forecast_feature_count'] == 1
        enrich_mock.assert_called_once()


@pytest.mark.unit
def test_glofas_ows_promotion_does_not_clip_arctic_or_antarctic(
    maas_dirs: tuple[Path, Path],
) -> None:
    """Verify Arctic (>75°), Antarctic (<-60°), and NaN lines aren't clipped."""
    rn_dir, _ = maas_dirs
    fine_lvl = _level_from_lines(
        [
            # Arctic lat 75.01..76.0 -> must NOT clip onto OWS row 0!
            [(10.0, 75.01), (11.0, 76.0)],
            # Antarctic lat -60.5..-61.0 -> must NOT clip onto row 2699!
            [(10.0, -60.5), (11.0, -61.0)],
            # In-bounds lat 40.0 -> row = floor((75 - 40) / 0.05) = 700
            [(10.0, 40.0), (10.5, 40.0)],
            # NaN coordinates -> skipped cleanly
            [(float('nan'), 40.0), (10.5, float('nan'))],
        ]
    )
    # Give row 3 a valid bbox so it enters OWS sampling path safely.
    fine_lvl['bbox'][3] = [10.0, 39.0, 11.0, 41.0]
    _save_multi_level_pyramid(
        rn_dir / 'glofas_v4' / 'glofas_network_v1.npz',
        'glofas',
        {5: fine_lvl},
        cell_lin=np.zeros(0, dtype=np.int64),
        cell_area=np.zeros(0, dtype=np.float32),
    )

    ows_grid = np.zeros((2700, 7200), dtype=np.uint8)
    ows_grid[0, :] = 3  # Top row flood (Arctic must NOT sample this!)
    ows_grid[2699, :] = 3  # Bottom row flood (Antarctic must NOT sample this!)
    # col = floor((10.0 - (-180.0)) / 0.05) = 3800, row = 700
    ows_grid[700, 3800] = 2

    with (
        mock.patch.object(mn, 'get_active_flood_keys', return_value=set()),
        mock.patch.object(mn, 'get_glofas_ows_grid', return_value=ows_grid),
        mock.patch.object(
            mn, 'enrich_network_features_live', return_value=(1, 0)
        ),
        mock.patch.object(mn, 'get_last_refresh_iso', return_value=None),
    ):
        res = mn.get_model_network('glofas', 0.0, -80.0, 20.0, 85.0, zoom=3)

    assert len(res['features']) == 1
    coords = res['features'][0]['geometry']['coordinates']
    assert coords[0][1] == pytest.approx(40.0, abs=1e-3)
    assert res['features'][0]['properties']['promoted_flood'] is True


@pytest.mark.unit
def test_refresh_runs_on_empty_feats_and_debounces_per_model() -> None:
    """Verify `refresh=True` runs even on empty feats and obeys 15s cooldown."""
    now = [1000.0]
    with (
        mock.patch.object(mn.time, 'monotonic', side_effect=lambda: now[0]),
        mock.patch.object(mn, 'clear_live_status_cache') as clear_mock,
    ):
        mn.get_model_network('glofas', -5, -5, 5, 5, zoom=3, refresh=True)
        mn.get_model_network('glofas', -5, -5, 5, 5, zoom=3, refresh=True)
        assert clear_mock.call_count == 1
        clear_mock.assert_called_with('glofas')

        # Independent model is not blocked by glofas cooldown.
        mn.get_model_network('geoglows', -5, -5, 5, 5, zoom=3, refresh=True)
        assert clear_mock.call_count == 2

        # Advancing past cooldown allows glofas refresh again.
        now[0] += 16.0
        mn.get_model_network('glofas', -5, -5, 5, 5, zoom=3, refresh=True)
        assert clear_mock.call_count == 3


@pytest.mark.unit
def test_corrupt_floodhub_lut_recovers_gracefully(
    maas_dirs: tuple[Path, Path],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify corrupt LUT `.npz` logs a warning and returns `None`."""
    rn_dir, _ = maas_dirs
    (rn_dir / 'hydrorivers_floodhub_v1.npz').write_bytes(b'corrupt-bytes')
    caplog.set_level(logging.WARNING, logger=mp.logger.name)
    assert mn._get_floodhub_lut() is None  # noqa: SLF001
    assert any('FloodHub LUT' in rec.message for rec in caplog.records)


@pytest.mark.unit
def test_snap_geoglows_reach_gpkg_fallback_without_target_area(
    maas_dirs: tuple[Path, Path],
) -> None:
    """Verify GPKG fallback works even when `target_area_km2` is `None`."""
    rn_dir, _ = maas_dirs
    gg_dir = rn_dir / 'geoglows_v2'
    gg_dir.mkdir(parents=True)
    gdf = gpd.GeoDataFrame(
        [
            {
                'LINKNO': 760123456,
                'geometry': LineString([(10.0, 20.0), (10.1, 20.1)]),
            }
        ],
        geometry='geometry',
        crs='EPSG:4326',
    )
    pyogrio.write_dataframe(gdf, gg_dir / 'global_streams_simplified.gpkg')
    np.savez(
        gg_dir / 'geoglows_attrs_v1.npz',
        linkno=np.array([760123456], dtype=np.int32),
        area_km2=np.array([500.0], dtype=np.float32),
        ds_linkno=np.array([0], dtype=np.int32),
    )

    with mock.patch.object(mn, '_network', return_value=None):
        snapped = mn.snap_geoglows_reach(20.05, 10.05, target_area_km2=None)
    assert snapped is not None
    assert snapped['river_id'] == 760123456


@pytest.mark.unit
def test_build_river_pyramids_cli_validation_atomic_and_discovery(
    maas_dirs: tuple[Path, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify CLI flag validation, atomic GeoJSON, and maas_networks load."""
    rn_dir, cache_dir = maas_dirs

    # --help lists valid model choices.
    help_text = build_river_pyramids._build_parser().format_help()  # noqa: SLF001
    for choice in ('glofas', 'geoglows', 'floodhub'):
        assert choice in help_text

    # No source flags -> non-zero exit with helpful error.
    rc = build_river_pyramids.main(['--output-dir', str(cache_dir)])
    assert rc != 0
    assert 'At least one source flag' in capsys.readouterr().err

    # Unknown model -> non-zero exit.
    rc_bad = build_river_pyramids.main(
        [
            '--output-dir',
            str(cache_dir),
            '--river-networks-dir',
            str(rn_dir),
            '--models',
            'cama_flood',
        ]
    )
    assert rc_bad != 0
    assert 'Unknown model' in capsys.readouterr().err

    # Unsafe output dir -> non-zero exit.
    rc_root = build_river_pyramids.main(
        [
            '--output-dir',
            '/',
            '--river-networks-dir',
            str(rn_dir),
        ]
    )
    assert rc_root != 0

    # Missing input directory/file fails BEFORE creating output_dir.
    for kwargs in (
        {'river_networks_dir': tmp_path / 'missing_rn'},
        {'hydrorivers_shp': tmp_path / 'missing.shp'},
        {'merit_rivers_dir': tmp_path / 'missing_merit'},
    ):
        missing_out = tmp_path / 'never_created_out'
        with pytest.raises(FileNotFoundError):
            build_river_pyramids.run_build(output_dir=missing_out, **kwargs)
        assert not missing_out.exists()

    # End-to-end build -> canonical layout immediately discovered by
    # `maas_networks` under CACHE_DIR without writing into RIVER_NETWORKS_DIR.
    shp = rn_dir / 'hydrorivers' / 'HydroRIVERS_v10.shp'
    shp.parent.mkdir(parents=True)
    gdf = gpd.GeoDataFrame(
        [
            {
                'HYRIV_ID': 555,
                'NEXT_DOWN': 0,
                'UPLAND_SKM': 30_000.0,
                'ORD_STRA': 8,
                'HYBAS_L12': 7001,
                'geometry': LineString([(5.0, 10.0), (6.0, 11.0)]),
            }
        ],
        geometry='geometry',
        crs='EPSG:4326',
    )
    pyogrio.write_dataframe(gdf, shp)
    rc_ok = build_river_pyramids.main(
        [
            '--output-dir',
            str(cache_dir),
            '--river-networks-dir',
            str(rn_dir),
            '--models',
            'floodhub',
        ]
    )
    assert rc_ok == 0
    assert (cache_dir / 'floodhub' / 'floodhub_network_v1.npz').is_file()
    assert not (rn_dir / 'floodhub' / 'floodhub_network_v1.npz').exists()

    loaded = mn.get_cached_network('floodhub')
    assert loaded is not None
    assert len(loaded['levels'][0]['offsets']) - 1 == 1

    # GeoJSON pyramids via `run_build` land in `output_dir / 'global_pyramids'`
    # and are immediately discovered by `frontend.river_indexer`.
    fake_reach = SimpleNamespace(
        reach_id=42,
        dataset='hydroatlas',
        stream_order=9,
        upstream_area_km2=60_000.0,
        next_down=0,
        length_km=10.0,
        geometry=LineString([(0.0, 0.0), (0.5, 0.001), (1.0, 0.0)]),
        extra={},
    )
    fake_net = SimpleNamespace(query_reaches=lambda **_kw: [fake_reach])
    with (
        mock.patch.object(
            build_river_pyramids.RiverNetwork,
            'from_hydrorivers',
            return_value=fake_net,
        ),
        mock.patch(
            'frontend.river_indexer.mapping',
            wraps=lambda g: {
                'type': 'LineString',
                'coordinates': list(g.coords),
            },
        ) as map_mock,
    ):
        summary = build_river_pyramids.run_build(
            output_dir=rn_dir,
            hydrorivers_shp=shp,
        )
    assert summary['geojson'] == {
        'global_rivers_fast_z2.geojson': 1,
        'global_rivers_fast_z4.geojson': 1,
    }
    # Called once for z2 + once for z4 (NOT twice per reach!).
    assert map_mock.call_count == 2
    z2_path = rn_dir / 'global_pyramids' / 'global_rivers_fast_z2.geojson'
    assert z2_path.is_file()
    z2_data = json.loads(z2_path.read_text(encoding='utf-8'))
    assert len(z2_data['features'][0]['geometry']['coordinates']) == 2

    # Confirm runtime `river_indexer` discovers the CLI-built GeoJSON pyramid.
    reset_river_indexer_caches()
    indexed = get_river_indexer('hydroatlas').get_rivers_in_bbox(
        -10.0, -10.0, 10.0, 10.0, zoom=2
    )
    assert len(indexed['features']) == 1


@pytest.mark.unit
def test_build_river_pyramids_rejects_symlink_inputs_and_dest(
    maas_dirs: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    """Verify symlinked CLI source dirs and GeoJSON outputs are rejected."""
    rn_dir, cache_dir = maas_dirs
    link_src = tmp_path / 'symlink_rn'
    make_symlink(link_src, rn_dir)
    rc_sym = build_river_pyramids.main(
        [
            '--output-dir',
            str(cache_dir),
            '--river-networks-dir',
            str(link_src),
        ]
    )
    assert rc_sym != 0

    real_file = tmp_path / 'real.geojson'
    real_file.write_text('{}', encoding='utf-8')
    gj_dir = tmp_path / 'gj_sym'
    gj_dir.mkdir()
    make_symlink(gj_dir / 'global_rivers_fast_z2.geojson', real_file)
    fake_net = SimpleNamespace(query_reaches=lambda **_kw: [])
    with pytest.raises(ValueError, match='symlink'):
        build_river_pyramids._write_geojson_pyramids(  # noqa: SLF001
            fake_net,  # type: ignore[arg-type]
            gj_dir,
            prefix='global_rivers_fast',
            z2_min_order=8,
            z4_min_order=7,
        )

    # Symlinked MERIT-Basins shapefile and symlinked subdir are rejected.
    merit_dir = tmp_path / 'merit_sym_file'
    merit_dir.mkdir()
    make_symlink(merit_dir / 'riv_pfaf_74.shp', real_file)
    with pytest.raises(ValueError, match='symlink'):
        build_river_pyramids.run_build(
            output_dir=cache_dir / 'out_merit_file',
            merit_rivers_dir=merit_dir,
        )

    merit_sub_dir = tmp_path / 'merit_sym_sub'
    merit_sub_dir.mkdir()
    make_symlink(merit_sub_dir / 'pfaf_level_02', rn_dir)
    with pytest.raises(ValueError, match='symlink'):
        build_river_pyramids.run_build(
            output_dir=cache_dir / 'out_merit_sub',
            merit_rivers_dir=merit_sub_dir,
        )


@pytest.mark.unit
def test_concurrent_load_and_reset_thread_safety(
    maas_dirs: tuple[Path, Path],
) -> None:
    """Verify concurrent multi-model loading and cache resets never race."""
    rn_dir, _ = maas_dirs
    lvl = _level_from_lines([[(1.0, 2.0), (2.0, 3.0)]])
    _save_multi_level_pyramid(
        rn_dir / 'glofas_v4' / 'glofas_network_v1.npz', 'glofas', {0: lvl}
    )
    _save_multi_level_pyramid(
        rn_dir / 'geoglows_v2' / 'geoglows_network_v1.npz',
        'geoglows',
        {0: {**lvl, 'river_id': np.array([760000001], dtype=np.int32)}},
    )
    _save_multi_level_pyramid(
        rn_dir / 'floodhub' / 'floodhub_network_v1.npz',
        'floodhub',
        {
            0: {
                **lvl,
                'river_id': np.array([1], dtype=np.int32),
                'hybas_l12': np.array([10], dtype=np.int64),
                'has_forecast': np.array([1], dtype=np.uint8),
                'stream_order': np.array([8], dtype=np.int8),
            }
        },
    )

    def _worker(tid: int) -> None:
        models = ('glofas', 'geoglows', 'floodhub')
        for step in range(15):
            if step % 5 == 0 and tid == 0:
                mn.reset_maas_network_caches()
            model = models[(tid + step) % 3]
            net = mn.get_cached_network(model)
            assert net is not None
            assert len(net['levels'][0]['offsets']) - 1 == 1

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(_worker, i) for i in range(6)]
        for fut in futs:
            fut.result()


@pytest.mark.unit
def test_readonly_source_builds_into_cache_dir_and_search_subdirs(
    maas_dirs: tuple[Path, Path],
) -> None:
    """Verify source builds write only to CACHE_DIR and search all subdirs."""
    rn_dir, cache_dir = maas_dirs
    shp = rn_dir / 'hydrorivers' / 'HydroRIVERS_v10.shp'
    shp.parent.mkdir(parents=True)
    gdf = gpd.GeoDataFrame(
        [
            {
                'HYRIV_ID': 808,
                'NEXT_DOWN': 0,
                'UPLAND_SKM': 30_000.0,
                'ORD_STRA': 8,
                'HYBAS_L12': 2002,
                'geometry': LineString([(2.0, 3.0), (3.0, 4.0)]),
            }
        ],
        geometry='geometry',
        crs='EPSG:4326',
    )
    pyogrio.write_dataframe(gdf, shp)

    net = mn.get_cached_network('floodhub')
    assert net is not None
    assert (cache_dir / 'floodhub' / 'floodhub_network_v1.npz').is_file()
    assert not (rn_dir / 'floodhub' / 'floodhub_network_v1.npz').exists()

    # Alternate `geoglows/` (not `geoglows_v2/`) subdir is discovered.
    lvl = _level_from_lines(
        [[(1.0, 2.0), (2.0, 3.0)]],
        extra={'river_id': np.array([760000010], dtype=np.int32)},
    )
    _save_multi_level_pyramid(
        rn_dir / 'geoglows' / 'geoglows_network_v1.npz', 'geoglows', {5: lvl}
    )
    with (
        mock.patch.object(
            mn, 'get_active_flood_keys', return_value={'760000010', '²'}
        ),
        mock.patch.object(
            mn, 'enrich_network_features_live', return_value=(1, 0)
        ),
        mock.patch.object(mn, 'get_last_refresh_iso', return_value=None),
    ):
        res = mn.get_model_network('geoglows', 0.0, 0.0, 5.0, 5.0, zoom=3)
    assert len(res['features']) == 1
    assert res['features'][0]['properties']['river_id'] == 760000010
    assert res['features'][0]['properties']['promoted_flood'] is True


@pytest.mark.unit
def test_get_model_network_reports_truncation_cap(
    maas_dirs: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify OOM truncation flag when pyramid features exceed the hard cap."""
    rn_dir, _ = maas_dirs
    monkeypatch.setattr(mn, 'MAX_EXTRACTED_FEATURES', 2)
    lvl = _level_from_lines(
        [
            [(0.0, 0.0), (0.5, 0.5)],
            [(1.0, 0.0), (1.5, 0.5)],
            [(2.0, 0.0), (2.5, 0.5)],
            [(3.0, 0.0), (3.5, 0.5)],
        ]
    )
    _save_multi_level_pyramid(
        rn_dir / 'glofas_v4' / 'glofas_network_v1.npz', 'glofas', {0: lvl}
    )
    with (
        mock.patch.object(mn, 'get_active_flood_keys', return_value=set()),
        mock.patch.object(mn, 'get_glofas_ows_grid', return_value=None),
        mock.patch.object(
            mn, 'enrich_network_features_live', return_value=(0, 0)
        ),
        mock.patch.object(mn, 'get_last_refresh_iso', return_value=None),
    ):
        res = mn.get_model_network('glofas', -10.0, -10.0, 10.0, 10.0, zoom=3)
    assert len(res['features']) == 2
    assert res['properties']['truncated'] is True
    assert res['properties']['max_features'] == 2


@pytest.mark.unit
def test_floodhub_promotion_masks_unforecasted_siblings_and_oversized_keys(
    maas_dirs: tuple[Path, Path],
) -> None:
    """Verify promotion excludes unforecasted siblings and handles huge keys."""
    rn_dir, _ = maas_dirs
    # Two sibling reaches in the same hybas_l12=9009: reach 777 has forecast,
    # reach 778 has_forecast=0 and must NOT be promoted!
    fine_lvl = _level_from_lines(
        [
            [(10.0, 20.0), (11.0, 21.0)],
            [(10.2, 20.2), (11.2, 21.2)],
        ],
        extra={
            'river_id': np.array([777, 778], dtype=np.int32),
            'hybas_l12': np.array([9009, 9009], dtype=np.int64),
            'has_forecast': np.array([1, 0], dtype=np.uint8),
            'stream_order': np.array([6, 5], dtype=np.int8),
        },
    )
    _save_multi_level_pyramid(
        rn_dir / 'floodhub' / 'floodhub_network_v1.npz',
        'floodhub',
        {5: fine_lvl},
    )
    huge_keys = {
        'hybas_9009',
        'hybas_99999999999999999999999999999',
        'hybas_9223372036854775808',
    }
    with (
        mock.patch.object(mn, 'get_active_flood_keys', return_value=huge_keys),
        mock.patch.object(
            mn, 'enrich_network_features_live', return_value=(1, 0)
        ),
        mock.patch.object(mn, 'get_last_refresh_iso', return_value=None),
    ):
        res = mn.get_model_network('floodhub', 5.0, 15.0, 15.0, 25.0, zoom=3)

    assert len(res['features']) == 1
    assert res['features'][0]['properties']['river_id'] == 'HYRIV_777'
    assert res['features'][0]['properties']['has_forecast'] is True

    # GEOGLOWS oversized digit keys must not raise OverflowError on int32 cast.
    gg_lvl = _level_from_lines(
        [[(1.0, 2.0), (2.0, 3.0)]],
        extra={'river_id': np.array([760000010], dtype=np.int32)},
    )
    _save_multi_level_pyramid(
        rn_dir / 'geoglows_v2' / 'geoglows_network_v1.npz',
        'geoglows',
        {5: gg_lvl},
    )
    huge_gg_keys = {
        '760000010',
        '2147483648',
        '99999999999999999999999999999',
    }
    with (
        mock.patch.object(
            mn, 'get_active_flood_keys', return_value=huge_gg_keys
        ),
        mock.patch.object(
            mn, 'enrich_network_features_live', return_value=(1, 0)
        ),
        mock.patch.object(mn, 'get_last_refresh_iso', return_value=None),
    ):
        gg_res = mn.get_model_network('geoglows', 0.0, 0.0, 5.0, 5.0, zoom=3)

    assert len(gg_res['features']) == 1
    assert gg_res['features'][0]['properties']['river_id'] == 760000010


@pytest.mark.unit
def test_debounced_refresh_preserves_promotion_and_single_network_lookup(
    maas_dirs: tuple[Path, Path],
) -> None:
    """Verify debounced refresh keeps promotion and fetches `_network` once."""
    rn_dir, _ = maas_dirs
    fine_lvl = _level_from_lines(
        [[(10.0, 20.0), (11.0, 21.0)]],
        extra={'river_id': np.array([760000099], dtype=np.int32)},
    )
    _save_multi_level_pyramid(
        rn_dir / 'geoglows_v2' / 'geoglows_network_v1.npz',
        'geoglows',
        {5: fine_lvl},
        reach_lat=np.array([20.5], dtype=np.float32),
        reach_lon=np.array([10.5], dtype=np.float32),
        reach_linkno=np.array([760000099], dtype=np.int32),
        reach_area=np.array([5000.0], dtype=np.float32),
    )

    now = [2000.0]
    with (
        mock.patch.object(mn.time, 'monotonic', side_effect=lambda: now[0]),
        mock.patch.object(mn, 'clear_live_status_cache') as clear_mock,
        mock.patch.object(
            mn, 'get_active_flood_keys', return_value={'760000099'}
        ),
        mock.patch.object(
            mn, 'enrich_network_features_live', return_value=(1, 0)
        ),
        mock.patch.object(mn, 'get_last_refresh_iso', return_value=None),
        mock.patch.object(
            mn,
            '_network',
            wraps=mn._network,  # noqa: SLF001
        ) as net_spy,
    ):
        # 1st refresh=True clears live cache and skips promotion.
        res1 = mn.get_model_network(
            'geoglows', 5.0, 15.0, 15.0, 25.0, zoom=7, refresh=True
        )
        assert clear_mock.call_count == 1
        assert len(res1['features']) == 0
        assert net_spy.call_count == 1
        assert len(res1['properties']['prediction_points']) == 1

        # 2nd refresh=True within 15s cooldown is debounced and MUST promote!
        now[0] += 5.0
        res2 = mn.get_model_network(
            'geoglows', 5.0, 15.0, 15.0, 25.0, zoom=7, refresh=True
        )
        assert clear_mock.call_count == 1
        assert len(res2['features']) == 1
        assert res2['features'][0]['properties']['promoted_flood'] is True
        assert net_spy.call_count == 2

        # refresh=True still executes at zoom >= _PROMOTE_MAX_ZOOM.
        now[0] += 20.0
        mn.get_model_network(
            'geoglows', 10.0, 20.0, 11.0, 21.0, zoom=10, refresh=True
        )
        assert clear_mock.call_count == 2


@pytest.mark.unit
def test_empty_levels_and_empty_floodhub_lut_fallback(
    maas_dirs: tuple[Path, Path],
) -> None:
    """Verify 0-level pyramid and empty FloodHub LUT never raise IndexError."""
    rn_dir, _ = maas_dirs
    z2_path = rn_dir / 'global_pyramids' / 'global_rivers_fast_z2.geojson'
    z2_path.parent.mkdir(parents=True)
    z2_path.write_text(
        json.dumps(
            {
                'type': 'FeatureCollection',
                'features': [
                    {
                        'type': 'Feature',
                        'geometry': {
                            'type': 'LineString',
                            'coordinates': [[10.0, 20.0], [11.0, 21.0]],
                        },
                        'properties': {
                            'reach_id': 'HYRIV_101',
                            'stream_order': 9,
                            'upstream_area_km2': 50_000.0,
                        },
                    }
                ],
            }
        ),
        encoding='utf-8',
    )
    np.savez(
        rn_dir / 'hydrorivers_floodhub_v1.npz',
        hyriv_id=np.zeros(0, dtype=np.int32),
        hybas_l12=np.zeros(0, dtype=np.int64),
        has_forecast=np.zeros(0, dtype=np.bool_),
    )
    with (
        mock.patch.object(mn, '_network', return_value={'levels': []}),
        mock.patch.object(mn, 'get_active_flood_keys', return_value=set()),
        mock.patch.object(
            mn, 'enrich_network_features_live', return_value=(0, 0)
        ),
        mock.patch.object(mn, 'get_last_refresh_iso', return_value=None),
    ):
        res = mn.get_model_network('floodhub', 5.0, 15.0, 15.0, 25.0, zoom=3)

    assert len(res['features']) == 1
    assert res['features'][0]['properties']['has_forecast'] is False


@pytest.mark.unit
def test_file_stamp_and_fallback_paths_reject_symlinks(
    maas_dirs: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    """Verify `_file_stamp` and fallback loaders reject symlink swaps."""
    rn_dir, _ = maas_dirs
    lvl = _level_from_lines([[(1.0, 2.0), (2.0, 3.0)]])
    real_pyr = tmp_path / 'external_glofas.npz'
    _save_multi_level_pyramid(real_pyr, 'glofas', {0: lvl})

    # Seed cache via real file first, then test symlink swap to same target.
    real_stamp = mn._file_stamp(real_pyr)  # noqa: SLF001
    assert real_stamp is not None
    link_pyr = rn_dir / 'glofas_v4' / 'glofas_network_v1.npz'
    link_pyr.parent.mkdir(parents=True)
    make_symlink(link_pyr, real_pyr)
    with pytest.raises(ValueError, match='symlink'):
        mn._file_stamp(link_pyr)  # noqa: SLF001
    with pytest.raises(ValueError, match='non-regular'):
        mn._file_stamp(rn_dir)  # noqa: SLF001
    assert mn._file_stamp(tmp_path / 'missing.npz') is None  # noqa: SLF001
    with pytest.raises(ValueError, match='symlink'):
        mn.get_cached_network('glofas')

    # Symlinked FloodHub catalog rejected by _build_hybas_severity_map.
    cat_dir = tmp_path / 'cat_sym'
    cat_dir.mkdir()
    make_symlink(cat_dir / 'floodhub_gauges_v1.npz', real_pyr)
    with pytest.raises(ValueError, match='symlink'):
        mn._build_hybas_severity_map(cat_dir)  # noqa: SLF001

    # Symlinked GEOGLOWS GPKG fallback rejected by snap_geoglows_reach.
    gg_dir = rn_dir / 'geoglows_v2'
    gg_dir.mkdir(parents=True)
    make_symlink(gg_dir / 'global_streams_simplified.gpkg', real_pyr)
    (gg_dir / 'geoglows_attrs_v1.npz').write_bytes(b'x')
    with (
        mock.patch.object(mn, '_network', return_value=None),
        pytest.raises(ValueError, match='symlink'),
    ):
        mn.snap_geoglows_reach(20.0, 10.0)

    # Symlinked GEOGLOWS attrs fallback rejected by snap_geoglows_reach.
    (gg_dir / 'global_streams_simplified.gpkg').unlink()
    (gg_dir / 'global_streams_simplified.gpkg').write_bytes(b'x')
    (gg_dir / 'geoglows_attrs_v1.npz').unlink()
    make_symlink(gg_dir / 'geoglows_attrs_v1.npz', real_pyr)
    with (
        mock.patch.object(mn, '_network', return_value=None),
        pytest.raises(ValueError, match='symlink'),
    ):
        mn.snap_geoglows_reach(20.0, 10.0)

    # Symlinked FloodHub LUT rejected by _get_floodhub_lut.
    make_symlink(rn_dir / 'hydrorivers_floodhub_v1.npz', real_pyr)
    with pytest.raises(ValueError, match='symlink'):
        mn._get_floodhub_lut()  # noqa: SLF001


@pytest.mark.unit
def test_merit_rivers_dir_rejects_symlink_and_nonregular_sidecars(
    tmp_path: Path,
) -> None:
    """Verify MERIT shapefile validation checks all sibling sidecars."""
    outside = tmp_path / 'outside.dat'
    outside.write_bytes(b'data')
    for suffix in ('.dbf', '.shx', '.prj', '.cpg', '.qix', '.sbn', '.sbx'):
        merit_dir = tmp_path / f'merit_{suffix.lstrip(".")}'
        merit_dir.mkdir()
        (merit_dir / 'riv_pfaf_74.shp').write_bytes(b'shp')
        make_symlink(merit_dir / f'riv_pfaf_74{suffix}', outside)
        with pytest.raises(ValueError, match='symlink'):
            build_river_pyramids._validate_merit_rivers_dir(merit_dir)  # noqa: SLF001

    dangling_dir = tmp_path / 'merit_dangling'
    dangling_dir.mkdir()
    (dangling_dir / 'riv_pfaf_74.shp').write_bytes(b'shp')
    make_symlink(dangling_dir / 'riv_pfaf_74.dbf', tmp_path / 'missing.dbf')
    with pytest.raises(ValueError, match='symlink'):
        build_river_pyramids._validate_merit_rivers_dir(dangling_dir)  # noqa: SLF001

    from frontend.maas_pyramids import find_hydrorivers_shp  # noqa: PLC0415

    for suffix in ('.DBF', '.SHX', '.PRJ', '.CPG', '.Dbf'):
        upper_dir = tmp_path / f'merit_upper_{suffix.lstrip(".")}'
        upper_dir.mkdir()
        (upper_dir / 'riv_pfaf_74.shp').write_bytes(b'shp')
        make_symlink(upper_dir / f'riv_pfaf_74{suffix}', outside)
        with pytest.raises(ValueError, match='symlink'):
            build_river_pyramids._validate_merit_rivers_dir(upper_dir)  # noqa: SLF001

        hr_root = tmp_path / f'hr_upper_{suffix.lstrip(".")}'
        hr_dir = hr_root / 'hydrorivers'
        hr_dir.mkdir(parents=True)
        (hr_dir / 'HydroRIVERS_v10.shp').write_bytes(b'shp')
        make_symlink(hr_dir / f'HydroRIVERS_v10{suffix}', outside)
        with pytest.raises(ValueError, match='symlink'):
            find_hydrorivers_shp([hr_root])
