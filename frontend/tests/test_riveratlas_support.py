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

"""Unit tests verifying CC-BY-4.0 RiverATLAS v1.0 discovery and pyramids."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from unittest import mock

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString

from frontend import config as frontend_config
from frontend import delineator as frontend_delineator
from frontend.maas_pyramids import (
    build_all_pyramids,
    build_floodhub_pyramid,
    find_hydrorivers_shp,
    resolve_riveratlas_vector_files,
)
from frontend.tests.conftest import make_symlink
from frontend.tools import build_river_pyramids
from openhydronet.multimet.catchment_delineation.hydrography import (
    resolve_hydrorivers_sources,
)

if TYPE_CHECKING:
    from pathlib import Path


def _write_riveratlas(
    dest: Path,
    *,
    hyriv_id: int,
    coords: tuple[float, float] = (-88.0, 40.0),
    upland_skm: float = 25000.0,
    layer: str | None = None,
) -> None:
    """Write a synthetic RiverATLAS v1.0 file with HydroRIVERS schema."""
    lon0, lat0 = coords
    gdf = gpd.GeoDataFrame(
        {
            'HYRIV_ID': [hyriv_id],
            'NEXT_DOWN': [0],
            'MAIN_RIV': [hyriv_id],
            'LENGTH_KM': [20.0],
            'DIST_DN_KM': [50.0],
            'CATCH_SKM': [100.0],
            'UPLAND_SKM': [upland_skm],
            'DIS_AV_CMS': [120.0],
            'ORD_STRA': [8],
            'ORD_CLAS': [1],
            'HYBAS_L12': [7120000099],
        },
        geometry=[LineString([(lon0, lat0), (lon0 + 0.5, lat0 + 0.25)])],
        crs='EPSG:4326',
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    suffix = dest.suffix.lower()
    if suffix in ('.parquet', '.geoparquet'):
        gdf.to_parquet(dest)
    elif suffix == '.gdb':
        gdf.to_file(dest, driver='OpenFileGDB', layer=layer or 'RiverATLAS_v10')
    elif suffix == '.gpkg':
        gdf.to_file(dest, driver='GPKG', layer=layer)
    else:
        gdf.to_file(dest)


def _patch_config_roots(
    tmp_path: Path,
    *,
    river_networks: Path,
    default_hr: Path,
) -> tuple[Any, ...]:
    """Return a context manager stack isolating config hydrography roots."""
    return (
        mock.patch.object(
            frontend_config, 'RIVER_NETWORKS_DIR', river_networks
        ),
        mock.patch.object(
            frontend_config,
            'OPENHYDRONET_RIVERATLAS_CACHE_DIR',
            tmp_path / 'empty_ra',
        ),
        mock.patch.object(
            frontend_config,
            'OPENHYDRONET_HYDROATLAS_CACHE_DIR',
            tmp_path / 'empty_ha',
        ),
        mock.patch.object(
            frontend_config,
            'OPENHYDRONET_DATA_CACHE_DIR',
            tmp_path / 'empty_cache',
        ),
        mock.patch.object(
            frontend_config,
            'OPENHYDRONET_HYDRORIVERS_SHP_CACHE_PATH',
            default_hr,
        ),
    )


@pytest.mark.unit
def test_config_prefers_riveratlas_over_hydrorivers(tmp_path: Path) -> None:
    """Verify resolve_hydrography_paths discovers RiverATLAS v1.0 first."""
    river_networks = tmp_path / 'river_networks'
    ra_gpkg = river_networks / 'riveratlas' / 'RiverATLAS_v10.gpkg'
    hr_shp = river_networks / 'hydrorivers' / 'HydroRIVERS_v10.shp'
    _write_riveratlas(ra_gpkg, hyriv_id=1001, coords=(-88.0, 40.0))
    _write_riveratlas(hr_shp, hyriv_id=1002, coords=(-88.0, 40.0))

    default_hr = tmp_path / 'empty_hr.shp'
    p1, p2, p3, p4, p5 = _patch_config_roots(
        tmp_path, river_networks=river_networks, default_hr=default_hr
    )
    with p1, p2, p3, p4, p5:
        paths = frontend_config.resolve_hydrography_paths()
        assert paths['hydrorivers_shp'] == ra_gpkg
        assert paths['riveratlas_path'] == ra_gpkg


@pytest.mark.unit
def test_config_empty_riveratlas_dir_does_not_shadow_default_or_hydrorivers(
    tmp_path: Path,
) -> None:
    """Verify an empty `riveratlas/` dir never shadows fallback/HydroRIVERS."""
    river_networks = tmp_path / 'river_networks'
    (river_networks / 'riveratlas').mkdir(parents=True)
    default_hr = tmp_path / 'default_cache' / 'HydroRIVERS_v10.shp'

    p1, p2, p3, p4, p5 = _patch_config_roots(
        tmp_path, river_networks=river_networks, default_hr=default_hr
    )
    with p1, p2, p3, p4, p5:
        # Without HydroRIVERS_v10.shp, falls back to default cache path.
        paths_empty = frontend_config.resolve_hydrography_paths()
        assert paths_empty['hydrorivers_shp'] == default_hr

        # With HydroRIVERS_v10.shp present, discovers HydroRIVERS_v10.shp.
        hr_shp = river_networks / 'hydrorivers' / 'HydroRIVERS_v10.shp'
        _write_riveratlas(hr_shp, hyriv_id=1003, coords=(-88.0, 40.0))
        paths_hr = frontend_config.resolve_hydrography_paths()
        assert paths_hr['hydrorivers_shp'] == hr_shp


@pytest.mark.unit
def test_find_hydrorivers_shp_prefers_regional_riveratlas_over_hydrorivers(
    tmp_path: Path,
) -> None:
    """Regional `riveratlas/RiverATLAS_v10_*.shp` beats `HydroRIVERS_v10`."""
    root = tmp_path / 'shared_root'
    ra_dir = root / 'riveratlas'
    _write_riveratlas(
        ra_dir / 'RiverATLAS_v10_na.shp', hyriv_id=71001, coords=(-90.0, 38.0)
    )
    _write_riveratlas(
        root / 'hydrorivers' / 'HydroRIVERS_v10.shp',
        hyriv_id=71002,
        coords=(-90.0, 38.0),
    )
    assert find_hydrorivers_shp((root,)) == ra_dir


@pytest.mark.unit
@pytest.mark.parametrize(
    'filename',
    [
        'RiverATLAS_v10.gdb',
        'RiverATLAS_v10.parquet',
        'RiverATLAS_v10.geoparquet',
    ],
)
def test_gdb_and_parquet_across_config_pyramids_and_delineator(
    tmp_path: Path,
    filename: str,
) -> None:
    """Verify `.gdb`/`.parquet`/`.geoparquet` work end-to-end."""
    river_networks = tmp_path / 'river_networks'
    ra_path = river_networks / 'riveratlas' / filename
    _write_riveratlas(ra_path, hyriv_id=72001, coords=(-88.0, 40.0))
    default_hr = tmp_path / 'default_hr.shp'

    p1, p2, p3, p4, p5 = _patch_config_roots(
        tmp_path, river_networks=river_networks, default_hr=default_hr
    )
    with p1, p2, p3, p4, p5:
        paths = frontend_config.resolve_hydrography_paths()
        assert paths['hydrorivers_shp'] == ra_path

        found = find_hydrorivers_shp((river_networks,))
        assert found == ra_path

        pyr = build_floodhub_pyramid(ra_path)
        assert len(pyr['levels'][-1]['offsets']) - 1 == 1

        # Verify frontend.delineator.get_river_network('hydroatlas') works.
        with mock.patch.dict(
            frontend_delineator._RIVER_NETWORKS,  # noqa: SLF001
            {},
            clear=True,
        ):
            net = frontend_delineator.get_river_network('hydroatlas')
            assert net is not None
            reaches = net.query_reaches()
            assert [r.reach_id for r in reaches] == [72001]


@pytest.mark.unit
def test_empty_gdb_rejected_by_config_and_pyramids(tmp_path: Path) -> None:
    """Verify an empty `.gdb` directory is ignored/rejected."""
    river_networks = tmp_path / 'river_networks'
    empty_gdb = river_networks / 'riveratlas' / 'RiverATLAS_v10.gdb'
    empty_gdb.mkdir(parents=True)
    default_hr = tmp_path / 'default_hr.shp'

    p1, p2, p3, p4, p5 = _patch_config_roots(
        tmp_path, river_networks=river_networks, default_hr=default_hr
    )
    with p1, p2, p3, p4, p5:
        paths = frontend_config.resolve_hydrography_paths()
        assert paths['hydrorivers_shp'] == default_hr

    assert find_hydrorivers_shp((river_networks,)) is None
    with pytest.raises(FileNotFoundError, match='gdbtable'):
        build_floodhub_pyramid(empty_gdb)


@pytest.mark.unit
def test_find_and_build_floodhub_pyramid_from_riveratlas_gpkg_and_dir(
    tmp_path: Path,
) -> None:
    """Verify MaaS discovery & pyramids support RiverATLAS .gpkg & dirs."""
    gpkg_root = tmp_path / 'gpkg_case'
    gpkg_path = gpkg_root / 'riveratlas' / 'RiverATLAS_v10.gpkg'
    _write_riveratlas(gpkg_path, hyriv_id=7100001, coords=(-88.5, 40.0))

    found = find_hydrorivers_shp((gpkg_root,))
    assert found == gpkg_path
    pyr = build_floodhub_pyramid(gpkg_path)
    assert len(pyr['levels']) > 0
    assert any(len(lvl['offsets']) > 1 for lvl in pyr['levels'])

    # Regional shapefile directory case (from RiverATLAS_Data_v10_shp.zip)
    reg_root = tmp_path / 'regional_case'
    reg_dir = reg_root / 'riveratlas'
    _write_riveratlas(
        reg_dir / 'RiverATLAS_v10_na.shp',
        hyriv_id=7100002,
        coords=(-90.0, 38.0),
    )
    _write_riveratlas(
        reg_dir / 'RiverATLAS_v10_eu.shp',
        hyriv_id=2100003,
        coords=(10.0, 48.0),
    )
    found_dir = find_hydrorivers_shp((reg_root,))
    assert found_dir == reg_dir

    pyr_reg = build_floodhub_pyramid(reg_dir)
    finest = pyr_reg['levels'][-1]
    assert len(finest['offsets']) - 1 == 2

    # CLI --riveratlas-path builds UI z2/z4 GeoJSON pyramids cleanly.
    out_dir = tmp_path / 'pyramids_out'
    rc = build_river_pyramids.main(
        ['--output-dir', str(out_dir), '--riveratlas-path', str(reg_dir)]
    )
    assert rc == 0
    assert (
        out_dir / 'global_pyramids' / 'global_rivers_fast_z2.geojson'
    ).is_file()
    assert (
        out_dir / 'global_pyramids' / 'global_rivers_fast_z4.geojson'
    ).is_file()


@pytest.mark.unit
def test_build_floodhub_pyramid_duplicates_nulls_empty_and_multilayer_gdb(
    tmp_path: Path,
) -> None:
    """Verify dedup, nullable ints, 0-row filter, and multi-layer `.gdb`."""
    # Duplicate HYRIV_ID across regional files is deduplicated.
    dup_dir = tmp_path / 'dup_reg'
    _write_riveratlas(
        dup_dir / 'RiverATLAS_v10_na.shp', hyriv_id=80001, coords=(-90.0, 38.0)
    )
    _write_riveratlas(
        dup_dir / 'RiverATLAS_v10_eu.shp', hyriv_id=80001, coords=(-90.0, 38.0)
    )
    pyr_dup = build_floodhub_pyramid(dup_dir)
    assert len(pyr_dup['levels'][-1]['offsets']) - 1 == 1

    # Nullable ints in Parquet: NaN HYRIV_ID dropped, other NaNs filled with 0.
    null_pq = tmp_path / 'RiverATLAS_v10.parquet'
    gdf_nulls = gpd.GeoDataFrame(
        {
            'HYRIV_ID': [81001.0, np.nan],
            'NEXT_DOWN': [np.nan, 0.0],
            'UPLAND_SKM': [25000.0, 25000.0],
            'ORD_STRA': [np.nan, 7.0],
            'HYBAS_L12': [np.nan, 123.0],
        },
        geometry=[
            LineString([(-88.0, 40.0), (-87.5, 40.2)]),
            LineString([(-89.0, 41.0), (-88.5, 41.2)]),
        ],
        crs='EPSG:4326',
    )
    gdf_nulls.to_parquet(null_pq)
    pyr_null = build_floodhub_pyramid(null_pq)
    assert len(pyr_null['levels'][-1]['offsets']) - 1 == 1

    # 0 rows passing UPLAND_SKM >= 50 produces an empty pyramid cleanly.
    small_gpkg = tmp_path / 'small.gpkg'
    _write_riveratlas(
        small_gpkg, hyriv_id=82001, coords=(-88.0, 40.0), upland_skm=10.0
    )
    pyr_empty = build_floodhub_pyramid(small_gpkg)
    assert len(pyr_empty['levels'][-1]['offsets']) - 1 == 0

    # Multi-layer .gdb combines all river layers and ignores metadata layers.
    multi_gdb = tmp_path / 'multi_fh.gdb'
    gpd.GeoDataFrame(
        {'META': ['v10']},
        geometry=[LineString([(0.0, 0.0), (1.0, 1.0)])],
        crs='EPSG:4326',
    ).to_file(multi_gdb, driver='OpenFileGDB', layer='00_meta')
    _write_riveratlas(
        multi_gdb,
        hyriv_id=83001,
        coords=(-88.0, 40.0),
        layer='RiverATLAS_v10_na',
    )
    _write_riveratlas(
        multi_gdb,
        hyriv_id=83002,
        coords=(10.0, 48.0),
        layer='RiverATLAS_v10_eu',
    )
    pyr_gdb = build_floodhub_pyramid(multi_gdb)
    assert len(pyr_gdb['levels'][-1]['offsets']) - 1 == 2


@pytest.mark.unit
def test_build_all_pyramids_floodhub_and_missing_source_error(
    tmp_path: Path,
) -> None:
    """Verify `build_all_pyramids(..., models=('floodhub',))` and errors."""
    empty_rn = tmp_path / 'empty_rn'
    empty_rn.mkdir()
    with pytest.raises(FileNotFoundError, match='RiverATLAS_v10'):
        build_all_pyramids(empty_rn, models=('floodhub',))

    rn_dir = tmp_path / 'rn_with_ra'
    _write_riveratlas(
        rn_dir / 'riveratlas' / 'RiverATLAS_v10.gpkg',
        hyriv_id=84001,
        coords=(-88.0, 40.0),
    )
    out_dir = tmp_path / 'out_all'
    counts = build_all_pyramids(
        rn_dir, output_dir=out_dir, models=('floodhub',)
    )
    assert 'floodhub' in counts
    assert counts['floodhub'][-1] == 1


@pytest.mark.unit
def test_find_hydrorivers_shp_and_run_build_reject_symlinks(
    tmp_path: Path,
) -> None:
    """Verify symlinked dirs, child `.shp`, and `.gdb` children are rejected."""
    real_dir = tmp_path / 'real_ra'
    real_shp = real_dir / 'RiverATLAS_v10_na.shp'
    _write_riveratlas(real_shp, hyriv_id=7100009, coords=(-85.0, 39.0))

    # Symlinked riveratlas directory.
    search_root = tmp_path / 'search_dir_link'
    search_root.mkdir()
    (search_root / 'riveratlas').symlink_to(real_dir)
    with pytest.raises(ValueError, match='symlink'):
        find_hydrorivers_shp((search_root,))

    # Symlinked child .shp inside a real riveratlas/ directory.
    child_link_root = tmp_path / 'search_child_link'
    ra_sub = child_link_root / 'riveratlas'
    ra_sub.mkdir(parents=True)
    (ra_sub / 'RiverATLAS_v10_na.shp').symlink_to(real_shp)
    with pytest.raises(ValueError, match='symlink'):
        find_hydrorivers_shp((child_link_root,))
    with pytest.raises(ValueError, match='symlink'):
        build_river_pyramids.run_build(
            output_dir=tmp_path / 'out_link_child',
            hydrorivers_shp=ra_sub,
        )

    # Symlinked file inside a .gdb directory.
    gdb_root = tmp_path / 'search_gdb_link'
    gdb_dir = gdb_root / 'riveratlas' / 'RiverATLAS_v10.gdb'
    _write_riveratlas(gdb_dir, hyriv_id=7100010, coords=(-85.0, 39.0))
    decoy = tmp_path / 'decoy.txt'
    decoy.write_text('decoy', encoding='utf-8')
    (gdb_dir / 'sneaky_link.gdbtable').symlink_to(decoy)
    with pytest.raises(ValueError, match='symlink'):
        find_hydrorivers_shp((gdb_root,))
    with pytest.raises(ValueError, match='symlink'):
        build_river_pyramids.run_build(
            output_dir=tmp_path / 'out_link_gdb',
            hydrorivers_shp=gdb_dir,
        )


@pytest.mark.unit
def test_geoparquet_preserves_forecast_reach_between_50_and_100_km2(
    tmp_path: Path,
) -> None:
    """Verify a 60 km2 FloodHub reach (has_fc=True) survives GeoParquet read."""
    pq_path = tmp_path / 'RiverATLAS_v10.geoparquet'
    gdf = gpd.GeoDataFrame(
        {
            'HYRIV_ID': [91001, 91002, 91003],
            'NEXT_DOWN': [0, 0, 0],
            'UPLAND_SKM': [60.0, 60.0, 40.0],
            'ORD_STRA': [4, 4, 3],
            'HYBAS_L12': [101, 102, 103],
        },
        geometry=[
            LineString([(-88.0, 40.0), (-87.9, 40.1)]),
            LineString([(-88.5, 40.5), (-88.4, 40.6)]),
            LineString([(-89.0, 41.0), (-88.9, 41.1)]),
        ],
        crs='EPSG:4326',
    )
    gdf.to_parquet(pq_path)
    lut_path = tmp_path / 'hydrorivers_floodhub_v1.npz'
    np.savez(
        lut_path,
        hyriv_id=np.array([91001, 91002, 91003], dtype=np.int32),
        hybas_l12=np.array([101, 102, 103], dtype=np.int64),
        has_forecast=np.array([True, False, True], dtype=np.bool_),
    )
    pyr = build_floodhub_pyramid(pq_path, lut_path)
    finest = pyr['levels'][-1]
    assert len(finest['offsets']) - 1 == 1
    assert list(finest['river_id']) == [91001]


@pytest.mark.unit
def test_empty_gdb_alongside_regional_shp_and_dir_named_shp(
    tmp_path: Path,
) -> None:
    """Empty `.gdb` falls through to regional `.shp`; dir `.shp` ignored."""
    rn = tmp_path / 'rn'
    ra_dir = rn / 'riveratlas'
    empty_gdb = ra_dir / 'RiverATLAS_v10.gdb'
    empty_gdb.mkdir(parents=True)
    fake_shp_dir = ra_dir / 'RiverATLAS_v10_fake.shp'
    fake_shp_dir.mkdir()
    default_hr = tmp_path / 'default_hr.shp'

    p1, p2, p3, p4, p5 = _patch_config_roots(
        tmp_path, river_networks=rn, default_hr=default_hr
    )
    with p1, p2, p3, p4, p5:
        assert frontend_config.resolve_hydrography_paths()[
            'hydrorivers_shp'
        ] == (default_hr)
    assert find_hydrorivers_shp((rn,)) is None
    with pytest.raises(FileNotFoundError):
        resolve_riveratlas_vector_files(ra_dir)
    with pytest.raises(FileNotFoundError):
        resolve_hydrorivers_sources(ra_dir)

    reg_shp = ra_dir / 'RiverATLAS_v10_na.shp'
    _write_riveratlas(reg_shp, hyriv_id=92001, coords=(-90.0, 38.0))
    with p1, p2, p3, p4, p5:
        assert (
            frontend_config.resolve_hydrography_paths()['hydrorivers_shp']
            == ra_dir
        )
    assert find_hydrorivers_shp((rn,)) == ra_dir
    assert resolve_riveratlas_vector_files(ra_dir) == [reg_shp]
    assert [s.path for s in resolve_hydrorivers_sources(ra_dir)] == [
        reg_shp.resolve()
    ]
    with pytest.raises(FileNotFoundError, match='gdbtable'):
        resolve_riveratlas_vector_files(empty_gdb)


@pytest.mark.unit
@pytest.mark.parametrize(
    'rel_parts',
    [
        ('RiverATLAS_Data_v10.gdb', 'RiverATLAS_v10.gdb'),
        ('RiverATLAS_Data_v10_shp', 'RiverATLAS_v10_af.shp'),
        ('RiverATLAS_Data_v10.gdb',),
    ],
)
def test_nested_riveratlas_layouts_consistent_across_layers(
    tmp_path: Path, rel_parts: tuple[str, ...]
) -> None:
    """Nested Figshare zip layouts resolve consistently in all 3 modules."""
    rn = tmp_path / 'rn'
    ra_dir = rn / 'riveratlas'
    target = ra_dir.joinpath(*rel_parts)
    _write_riveratlas(target, hyriv_id=93001, coords=(20.0, 0.0))
    default_hr = tmp_path / 'default_hr.shp'

    p1, p2, p3, p4, p5 = _patch_config_roots(
        tmp_path, river_networks=rn, default_hr=default_hr
    )
    with p1, p2, p3, p4, p5:
        assert (
            frontend_config.resolve_hydrography_paths()['hydrorivers_shp']
            == ra_dir
        )
    assert find_hydrorivers_shp((rn,)) == ra_dir
    assert resolve_riveratlas_vector_files(ra_dir) == [target]
    assert [s.path for s in resolve_hydrorivers_sources(ra_dir)] == [
        target.resolve()
    ]


@pytest.mark.unit
def test_hydrorivers_in_riveratlas_dir_does_not_beat_later_riveratlas_cache(
    tmp_path: Path,
) -> None:
    """HydroRIVERS inside `riveratlas/` yields to a later RiverATLAS root."""
    rn = tmp_path / 'rn'
    _write_riveratlas(
        rn / 'riveratlas' / 'HydroRIVERS_v10_na.shp', hyriv_id=94001
    )
    cache_ra = tmp_path / 'cache_ra'
    cache_gpkg = cache_ra / 'RiverATLAS_v10.gpkg'
    _write_riveratlas(cache_gpkg, hyriv_id=94002)

    with (
        mock.patch.object(frontend_config, 'RIVER_NETWORKS_DIR', rn),
        mock.patch.object(
            frontend_config, 'OPENHYDRONET_RIVERATLAS_CACHE_DIR', cache_ra
        ),
        mock.patch.object(
            frontend_config,
            'OPENHYDRONET_HYDROATLAS_CACHE_DIR',
            tmp_path / 'empty_ha',
        ),
        mock.patch.object(
            frontend_config,
            'OPENHYDRONET_DATA_CACHE_DIR',
            tmp_path / 'empty_cache',
        ),
        mock.patch.object(
            frontend_config,
            'OPENHYDRONET_HYDRORIVERS_SHP_CACHE_PATH',
            tmp_path / 'default_hr.shp',
        ),
    ):
        assert (
            frontend_config.resolve_hydrography_paths()['hydrorivers_shp']
            == cache_gpkg
        )


@pytest.mark.unit
def test_symlinked_dbf_sidecar_and_subdir_rejected(tmp_path: Path) -> None:
    """Verify symlinked `.dbf` sidecars and nested link subdirs fail."""
    rn = tmp_path / 'rn'
    ra_dir = rn / 'riveratlas'
    shp = ra_dir / 'RiverATLAS_v10_na.shp'
    _write_riveratlas(shp, hyriv_id=95001)
    real_dbf = tmp_path / 'outside.dbf'
    real_dbf.write_bytes(shp.with_suffix('.dbf').read_bytes())
    shp.with_suffix('.dbf').unlink()
    shp.with_suffix('.dbf').symlink_to(real_dbf)

    with pytest.raises(ValueError, match='symlink'):
        find_hydrorivers_shp((rn,))
    with pytest.raises(ValueError, match='symlink'):
        resolve_riveratlas_vector_files(ra_dir)
    with pytest.raises(ValueError, match='symlink'):
        resolve_riveratlas_vector_files(shp)

    rn2 = tmp_path / 'rn2'
    ra_dir2 = rn2 / 'riveratlas'
    ra_dir2.mkdir(parents=True)
    outside = tmp_path / 'outside_dir'
    outside.mkdir()
    (ra_dir2 / 'link_sub').symlink_to(outside)
    with pytest.raises(ValueError, match='symlink'):
        find_hydrorivers_shp((rn2,))


@pytest.mark.unit
def test_wrapper_gdb_dir_resolves_to_parent_riveratlas_dir(
    tmp_path: Path,
) -> None:
    """Wrapper `RiverATLAS_v10.gdb/RiverATLAS_v10.gdb` yields `riveratlas/`."""
    rn = tmp_path / 'rn'
    ra_dir = rn / 'riveratlas'
    inner_gdb = ra_dir / 'RiverATLAS_v10.gdb' / 'RiverATLAS_v10.gdb'
    inner_gdb.mkdir(parents=True)
    (inner_gdb / 'a00000001.gdbtable').write_bytes(b'stub')
    default_hr = tmp_path / 'default_hr.shp'

    p1, p2, p3, p4, p5 = _patch_config_roots(
        tmp_path, river_networks=rn, default_hr=default_hr
    )
    with p1, p2, p3, p4, p5:
        resolved = frontend_config.resolve_hydrography_paths()
        assert resolved['hydrorivers_shp'] == ra_dir
        assert resolved['riveratlas_path'] == ra_dir
    assert find_hydrorivers_shp((rn,)) == ra_dir
    assert resolve_riveratlas_vector_files(ra_dir) == [inner_gdb]


@pytest.mark.unit
def test_uppercase_symlinked_sidecars_rejected(tmp_path: Path) -> None:
    """Case-variant sibling sidecars (`.DBF`, `.SHX`, `.PRJ`, `.CPG`) fail."""
    outside = tmp_path / 'outside.dat'
    outside.write_bytes(b'secret')
    for suffix in ('.DBF', '.SHX', '.PRJ', '.CPG'):
        rn = tmp_path / f'rn_{suffix.lstrip(".")}'
        ra_dir = rn / 'riveratlas'
        ra_dir.mkdir(parents=True)
        shp = ra_dir / 'RiverATLAS_v10_na.shp'
        shp.write_bytes(b'shp')
        make_symlink(ra_dir / f'RiverATLAS_v10_na{suffix}', outside)
        with pytest.raises(ValueError, match='symlink'):
            find_hydrorivers_shp((rn,))
        with pytest.raises(ValueError, match='symlink'):
            resolve_riveratlas_vector_files(ra_dir)
        with pytest.raises(ValueError, match='symlink'):
            resolve_riveratlas_vector_files(shp)
