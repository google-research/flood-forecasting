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

from typing import TYPE_CHECKING
from unittest import mock

import geopandas as gpd
import pytest
from shapely.geometry import LineString

from frontend import config as frontend_config
from frontend.maas_pyramids import (
    build_floodhub_pyramid,
    find_hydrorivers_shp,
)
from frontend.tools import build_river_pyramids

if TYPE_CHECKING:
    from pathlib import Path


def _write_riveratlas(
    dest: Path,
    *,
    hyriv_id: int,
    lon0: float,
    lat0: float,
) -> None:
    """Write a synthetic RiverATLAS v1.0 file with HydroRIVERS schema."""
    gdf = gpd.GeoDataFrame(
        {
            'HYRIV_ID': [hyriv_id],
            'NEXT_DOWN': [0],
            'MAIN_RIV': [hyriv_id],
            'LENGTH_KM': [20.0],
            'DIST_DN_KM': [50.0],
            'CATCH_SKM': [100.0],
            'UPLAND_SKM': [25000.0],
            'DIS_AV_CMS': [120.0],
            'ORD_STRA': [8],
            'ORD_CLAS': [1],
            'HYBAS_L12': [7120000099],
        },
        geometry=[LineString([(lon0, lat0), (lon0 + 0.5, lat0 + 0.25)])],
        crs='EPSG:4326',
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    driver = 'GPKG' if dest.suffix.lower() == '.gpkg' else None
    gdf.to_file(dest, driver=driver)


@pytest.mark.unit
def test_config_prefers_riveratlas_over_hydrorivers(tmp_path: Path) -> None:
    """Verify resolve_hydrography_paths discovers RiverATLAS v1.0 first."""
    river_networks = tmp_path / 'river_networks'
    ra_gpkg = river_networks / 'riveratlas' / 'RiverATLAS_v10.gpkg'
    hr_shp = river_networks / 'hydrorivers' / 'HydroRIVERS_v10.shp'
    _write_riveratlas(ra_gpkg, hyriv_id=1001, lon0=-88.0, lat0=40.0)
    _write_riveratlas(hr_shp, hyriv_id=1002, lon0=-88.0, lat0=40.0)

    with (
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
            tmp_path / 'empty_hr.shp',
        ),
    ):
        paths = frontend_config.resolve_hydrography_paths()
        assert paths['hydrorivers_shp'] == ra_gpkg
        assert paths['riveratlas_path'] == ra_gpkg


@pytest.mark.unit
def test_find_and_build_floodhub_pyramid_from_riveratlas_gpkg_and_dir(
    tmp_path: Path,
) -> None:
    """Verify MaaS discovery & pyramids support RiverATLAS .gpkg & dirs."""
    gpkg_root = tmp_path / 'gpkg_case'
    gpkg_path = gpkg_root / 'riveratlas' / 'RiverATLAS_v10.gpkg'
    _write_riveratlas(gpkg_path, hyriv_id=7100001, lon0=-88.5, lat0=40.0)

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
        lon0=-90.0,
        lat0=38.0,
    )
    _write_riveratlas(
        reg_dir / 'RiverATLAS_v10_eu.shp',
        hyriv_id=2100003,
        lon0=10.0,
        lat0=48.0,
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
def test_find_hydrorivers_shp_rejects_riveratlas_symlink(
    tmp_path: Path,
) -> None:
    """Verify symlinked RiverATLAS directory/file is rejected."""
    real_dir = tmp_path / 'real_ra'
    _write_riveratlas(
        real_dir / 'RiverATLAS_v10_na.shp',
        hyriv_id=7100009,
        lon0=-85.0,
        lat0=39.0,
    )
    search_root = tmp_path / 'search'
    search_root.mkdir()
    (search_root / 'riveratlas').symlink_to(real_dir)
    with pytest.raises(ValueError, match='symlink'):
        find_hydrorivers_shp((search_root,))
