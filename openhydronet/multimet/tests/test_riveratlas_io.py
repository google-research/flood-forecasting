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

"""Unit tests for RiverATLAS v1.0 vector I/O, caching, and CLI integration."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest import mock

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import pytest
from shapely.geometry import LineString

from openhydronet.multimet.catchment_delineation import (
    _hydrography_io as hydro_io,
)
from openhydronet.multimet.catchment_delineation import cli, hydrography
from openhydronet.multimet.catchment_delineation.hydrography import (
    RiverNetwork,
    is_readable_vector_source,
    list_river_layers,
)

if TYPE_CHECKING:
    from pathlib import Path


def _make_riveratlas_gdf(
    rows: list[dict[str, object]],
    *,
    extra_dummy_cols: int = 0,
) -> gpd.GeoDataFrame:
    """Build a synthetic RiverATLAS GeoDataFrame with HydroRIVERS schema."""
    data: dict[str, list[object]] = {
        'HYRIV_ID': [],
        'NEXT_DOWN': [],
        'MAIN_RIV': [],
        'LENGTH_KM': [],
        'DIST_DN_KM': [],
        'CATCH_SKM': [],
        'UPLAND_SKM': [],
        'DIS_AV_CMS': [],
        'ORD_STRA': [],
        'ORD_CLAS': [],
        'HYBAS_L12': [],
    }
    geoms: list[LineString] = []
    for row in rows:
        data['HYRIV_ID'].append(row['HYRIV_ID'])
        data['NEXT_DOWN'].append(row.get('NEXT_DOWN', 0))
        data['MAIN_RIV'].append(row.get('MAIN_RIV', row['HYRIV_ID']))
        data['LENGTH_KM'].append(row.get('LENGTH_KM', 15.0))
        data['DIST_DN_KM'].append(row.get('DIST_DN_KM', 40.0))
        data['CATCH_SKM'].append(row.get('CATCH_SKM', 80.0))
        data['UPLAND_SKM'].append(row.get('UPLAND_SKM', 5000.0))
        data['DIS_AV_CMS'].append(row.get('DIS_AV_CMS', 50.0))
        data['ORD_STRA'].append(row.get('ORD_STRA', 6))
        data['ORD_CLAS'].append(row.get('ORD_CLAS', 1))
        data['HYBAS_L12'].append(row.get('HYBAS_L12', 712000001))
        lon0 = float(row['lon0'])
        lat0 = float(row['lat0'])
        geoms.append(LineString([(lon0, lat0), (lon0 + 0.4, lat0 + 0.2)]))
    for i in range(extra_dummy_cols):
        data[f'DUMMY_ATTR_{i:03d}'] = [float(i)] * len(rows)
    return gpd.GeoDataFrame(data, geometry=geoms, crs='EPSG:4326')


@pytest.mark.unit
def test_openfilegdb_single_and_multilayer_with_bbox_pruning(
    tmp_path: Path,
) -> None:
    """Verify multi-layer `.gdb` ignores non-river layers and prunes by bbox."""
    # Empty .gdb directory is rejected.
    empty_gdb = tmp_path / 'RiverATLAS_v10.gdb'
    empty_gdb.mkdir()
    assert not is_readable_vector_source(empty_gdb)
    with pytest.raises(FileNotFoundError):
        hydro_io.resolve_hydrorivers_sources(empty_gdb)

    # .gdb with only non-river metadata layer raises ValueError.
    meta_only_gdb = tmp_path / 'meta_only.gdb'
    meta_gdf = gpd.GeoDataFrame(
        {'META_KEY': ['version']},
        geometry=[LineString([(0.0, 0.0), (1.0, 1.0)])],
        crs='EPSG:4326',
    )
    meta_gdf.to_file(meta_only_gdb, driver='OpenFileGDB', layer='metadata')
    assert is_readable_vector_source(meta_only_gdb)
    with pytest.raises(ValueError, match='HYRIV_ID'):
        hydro_io.resolve_hydrorivers_sources(meta_only_gdb)

    # Multi-layer .gdb: non-river layer 0 + two river layers in NA and EU.
    multi_gdb = tmp_path / 'multi.gdb'
    meta_gdf.to_file(multi_gdb, driver='OpenFileGDB', layer='00_metadata')
    na_gdf = _make_riveratlas_gdf(
        [{'HYRIV_ID': 71001, 'lon0': -88.0, 'lat0': 40.0, 'ORD_STRA': 7}]
    )
    eu_gdf = _make_riveratlas_gdf(
        [{'HYRIV_ID': 21002, 'lon0': 10.0, 'lat0': 48.0, 'ORD_STRA': 6}]
    )
    na_gdf.to_file(multi_gdb, driver='OpenFileGDB', layer='RiverATLAS_v10_na')
    eu_gdf.to_file(multi_gdb, driver='OpenFileGDB', layer='RiverATLAS_v10_eu')

    layers = list_river_layers(multi_gdb, required_id_col='HYRIV_ID')
    assert [name for name, _ in layers] == [
        'RiverATLAS_v10_na',
        'RiverATLAS_v10_eu',
    ]

    net = RiverNetwork.from_riveratlas(multi_gdb)
    all_reaches = net.query_reaches()
    assert {r.reach_id for r in all_reaches} == {71001, 21002}

    # Bbox pruning should only invoke read_raw_layer on the EU layer.
    with mock.patch.object(
        hydro_io, 'read_raw_layer', wraps=hydro_io.read_raw_layer
    ) as spy_read:
        eu_reaches = net.query_reaches(bbox=(9.0, 47.0, 11.0, 49.0))
        assert [r.reach_id for r in eu_reaches] == [21002]
        assert spy_read.call_count == 1
        assert spy_read.call_args.kwargs['layer'] == 'RiverATLAS_v10_eu'


@pytest.mark.unit
@pytest.mark.parametrize('suffix', ['.geoparquet', '.parquet'])
@pytest.mark.parametrize('bbox_mode', ['without_bbox', 'with_bbox'])
def test_geoparquet_and_parquet_filters_bbox_and_nulls(
    tmp_path: Path,
    suffix: str,
    bbox_mode: str,
) -> None:
    """Verify `.geoparquet`/`.parquet` reading with filters, bbox, and nulls."""
    write_covering_bbox = bbox_mode == 'with_bbox'
    gdf = _make_riveratlas_gdf(
        [
            {
                'HYRIV_ID': 101,
                'lon0': -88.0,
                'lat0': 40.0,
                'ORD_STRA': 7,
                'UPLAND_SKM': 5000.0,
            },
            {
                'HYRIV_ID': 102,
                'lon0': -88.1,
                'lat0': 40.1,
                'ORD_STRA': 3,
                'UPLAND_SKM': 20.0,
            },
            {
                'HYRIV_ID': 103,
                'lon0': -88.2,
                'lat0': 40.2,
                'ORD_STRA': np.nan,
                'UPLAND_SKM': np.nan,
            },
            {
                'HYRIV_ID': 201,
                'lon0': 10.0,
                'lat0': 48.0,
                'ORD_STRA': 8,
                'UPLAND_SKM': 9000.0,
            },
        ]
    )
    pq_path = tmp_path / f'RiverATLAS_v10{suffix}'
    gdf.to_parquet(pq_path, write_covering_bbox=write_covering_bbox)

    net = RiverNetwork.from_riveratlas(pq_path)

    # Order and area filters exclude low values AND nulls.
    filtered = net.query_reaches(
        min_stream_order=5, min_upstream_area_km2=100.0
    )
    assert {r.reach_id for r in filtered} == {101, 201}

    # Bbox filter restricts spatially and handles empty misses cleanly.
    na_only = net.query_reaches(
        bbox=(-89.0, 39.5, -87.0, 41.0), min_stream_order=5
    )
    assert [r.reach_id for r in na_only] == [101]

    miss = net.query_reaches(bbox=(140.0, -35.0, 145.0, -30.0))
    assert miss == []

    # Without filters, null attributes fall back safely to defaults.
    all_reaches = {r.reach_id: r for r in net.query_reaches()}
    assert set(all_reaches) == {101, 102, 103, 201}
    assert all_reaches[103].stream_order == 1
    assert all_reaches[103].upstream_area_km2 == 0.0


@pytest.mark.unit
@pytest.mark.parametrize('suffix', ['.geoparquet', '.parquet'])
def test_parquet_where_raises_and_list_river_layers_checks_id_col(
    tmp_path: Path, suffix: str
) -> None:
    """Verify Parquet rejects SQL where=, checks id col, and handles pd.NA."""
    pq_path = tmp_path / f'RiverATLAS_v10{suffix}'
    _make_riveratlas_gdf(
        [{'HYRIV_ID': 301, 'lon0': -88.0, 'lat0': 40.0}]
    ).to_parquet(pq_path)
    with pytest.raises(NotImplementedError, match='where='):
        hydro_io.read_raw_layer(pq_path, where='ORD_STRA >= 5')

    assert list_river_layers(pq_path, required_id_col='HYRIV_ID') == [
        (None, None)
    ]
    assert list_river_layers(pq_path, required_id_col='MISSING_COL') == []

    no_id_pq = tmp_path / f'no_id{suffix}'
    gpd.GeoDataFrame(
        {'OTHER': [1]},
        geometry=[LineString([(0.0, 0.0), (1.0, 1.0)])],
        crs='EPSG:4326',
    ).to_parquet(no_id_pq)
    assert list_river_layers(no_id_pq, required_id_col='HYRIV_ID') == []

    assert hydro_io.is_null_value(pd.NA)
    assert hydro_io.is_null_value(pd.NaT)
    assert hydro_io.is_null_value(None)
    assert hydro_io.is_null_value(float('nan'))
    assert not hydro_io.is_null_value(0)


@pytest.mark.unit
def test_read_reaches_projects_only_required_columns(tmp_path: Path) -> None:
    """Verify `_read_reaches` requests only the 11 required schema columns."""
    gdf = _make_riveratlas_gdf(
        [{'HYRIV_ID': 501, 'lon0': -88.0, 'lat0': 40.0}],
        extra_dummy_cols=40,
    )
    gpkg = tmp_path / 'RiverATLAS_v10.gpkg'
    gdf.to_file(gpkg, driver='GPKG')

    with mock.patch.object(
        hydro_io, 'read_raw_layer', wraps=hydro_io.read_raw_layer
    ) as spy_read:
        reaches = hydro_io.read_hydrorivers(gpkg)
        assert [r.reach_id for r in reaches] == [501]
        requested_cols = spy_read.call_args.kwargs['columns']
        assert len(requested_cols) == 11
        assert 'HYRIV_ID' in requested_cols
        assert not any(c.startswith('DUMMY_ATTR_') for c in requested_cols)


@pytest.mark.unit
def test_river_network_caches_resolved_sources(tmp_path: Path) -> None:
    """Verify `RiverNetwork.from_riveratlas` does not re-resolve on queries."""
    gpkg = tmp_path / 'RiverATLAS_v10.gpkg'
    _make_riveratlas_gdf(
        [{'HYRIV_ID': 601, 'lon0': -88.0, 'lat0': 40.0}]
    ).to_file(gpkg, driver='GPKG')

    net = RiverNetwork.from_riveratlas(gpkg)
    with (
        mock.patch.object(
            hydro_io,
            'resolve_hydrorivers_sources',
            side_effect=AssertionError('should not re-resolve'),
        ),
        mock.patch.object(
            hydrography,
            'resolve_hydrorivers_sources',
            side_effect=AssertionError('should not re-resolve'),
        ),
    ):
        reaches = net.query_reaches()
        assert [r.reach_id for r in reaches] == [601]


@pytest.mark.unit
def test_nested_gdb_and_gpkg_discovery(tmp_path: Path) -> None:
    """Verify `resolve_hydrorivers_sources` discovers nested `.gdb`/`.gpkg`."""
    nested_gdb_root = tmp_path / 'nested_gdb_case'
    gdb_path = nested_gdb_root / 'extracted' / 'RiverATLAS_v10.gdb'
    gdb_path.parent.mkdir(parents=True)
    _make_riveratlas_gdf(
        [{'HYRIV_ID': 701, 'lon0': -88.0, 'lat0': 40.0}]
    ).to_file(gdb_path, driver='OpenFileGDB', layer='RiverATLAS_v10')

    sources_gdb = hydro_io.resolve_hydrorivers_sources(nested_gdb_root)
    assert len(sources_gdb) == 1
    assert sources_gdb[0].path == gdb_path.resolve()
    assert sources_gdb[0].layer == 'RiverATLAS_v10'

    nested_gpkg_root = tmp_path / 'nested_gpkg_case'
    gpkg_path = nested_gpkg_root / 'sub' / 'RiverATLAS_v10.gpkg'
    gpkg_path.parent.mkdir(parents=True)
    _make_riveratlas_gdf(
        [{'HYRIV_ID': 702, 'lon0': 10.0, 'lat0': 48.0}]
    ).to_file(gpkg_path, driver='GPKG')

    sources_gpkg = hydro_io.resolve_hydrorivers_sources(nested_gpkg_root)
    assert len(sources_gpkg) == 1
    assert sources_gpkg[0].path == gpkg_path.resolve()


@pytest.mark.unit
def test_cli_riveratlas_path_arg_and_error_message(tmp_path: Path) -> None:
    """Verify `--riveratlas-path` alias and missing-flag error message."""
    parser = cli._build_parser()  # noqa: SLF001
    sample_gpkg = str(tmp_path / 'RiverATLAS_v10.gpkg')
    args = parser.parse_args(
        ['--mode', 'hybrid', '--riveratlas-path', sample_gpkg]
    )
    assert args.hydrorivers_shp == sample_gpkg

    missing_args = parser.parse_args(['--mode', 'hybrid'])
    with pytest.raises(ValueError, match='--riveratlas-path'):
        cli._build_hydrography_for_cli(  # noqa: SLF001
            missing_args, is_merit=False
        )


@pytest.mark.unit
@pytest.mark.parametrize(
    ('suffix', 'driver'), [('.gpkg', 'GPKG'), ('.gdb', 'OpenFileGDB')]
)
def test_list_river_layers_skips_non_spatial_tables(
    tmp_path: Path, suffix: str, driver: str
) -> None:
    """Verify attribute-only layers with HYRIV_ID are skipped for bbox reads."""
    container = tmp_path / f'RiverATLAS_v10{suffix}'
    _make_riveratlas_gdf(
        [{'HYRIV_ID': 901, 'lon0': -88.0, 'lat0': 40.0}]
    ).to_file(container, driver=driver, layer='RiverATLAS_v10')
    pyogrio.write_dataframe(
        pd.DataFrame({'HYRIV_ID': [901], 'NOTE': ['lookup']}),
        container,
        driver=driver,
        layer='lookup_table',
    )

    layers = list_river_layers(container, required_id_col='HYRIV_ID')
    assert [name for name, _ in layers] == ['RiverATLAS_v10']

    reaches = hydro_io.read_hydrorivers(
        container, bbox=(-89.0, 39.0, -87.0, 41.0)
    )
    assert [r.reach_id for r in reaches] == [901]


@pytest.mark.unit
def test_bare_riveratlas_data_gdb_and_gpkg_nested_discovery(
    tmp_path: Path,
) -> None:
    """Verify bare `RiverATLAS_Data_v10.gdb`/`.gpkg` are discovered."""
    gdb_root = tmp_path / 'gdb_root'
    bare_gdb = gdb_root / 'RiverATLAS_Data_v10.gdb'
    bare_gdb.parent.mkdir(parents=True)
    _make_riveratlas_gdf(
        [{'HYRIV_ID': 902, 'lon0': 10.0, 'lat0': 48.0}]
    ).to_file(bare_gdb, driver='OpenFileGDB', layer='RiverATLAS_v10')
    assert [s.path for s in hydro_io.resolve_hydrorivers_sources(gdb_root)] == [
        bare_gdb.resolve()
    ]

    gpkg_root = tmp_path / 'gpkg_root'
    bare_gpkg = gpkg_root / 'RiverATLAS_Data_v10.gpkg'
    bare_gpkg.parent.mkdir(parents=True)
    _make_riveratlas_gdf(
        [{'HYRIV_ID': 903, 'lon0': 10.0, 'lat0': 48.0}]
    ).to_file(bare_gpkg, driver='GPKG')
    assert [
        s.path for s in hydro_io.resolve_hydrorivers_sources(gpkg_root)
    ] == [bare_gpkg.resolve()]
