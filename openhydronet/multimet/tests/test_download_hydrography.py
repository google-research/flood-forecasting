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

"""Unit tests for download-hydrography and core RiverATLAS v1.0 support."""

from __future__ import annotations

import socket
import tempfile
import zipfile
from pathlib import Path
from unittest import mock

import geopandas as gpd
import pytest
from shapely.geometry import LineString

from openhydronet.multimet.catchment_delineation._hydrography_io import (
    resolve_hydrorivers_sources,
)
from openhydronet.multimet.catchment_delineation.hydrography import (
    RiverNetwork,
)
from openhydronet.multimet.catchment_delineation.tools import (
    download_hydrography as dl,
)


def _write_riveratlas_file(
    dest: Path,
    *,
    hyriv_id: int,
    lon0: float,
    lat0: float,
) -> None:
    """Write a minimal synthetic RiverATLAS v1.0 vector file."""
    gdf = gpd.GeoDataFrame(
        {
            'HYRIV_ID': [hyriv_id],
            'NEXT_DOWN': [0],
            'MAIN_RIV': [hyriv_id],
            'LENGTH_KM': [12.5],
            'DIST_DN_KM': [100.0],
            'CATCH_SKM': [25.0],
            'UPLAND_SKM': [5000.0],
            'DIS_AV_CMS': [42.0],
            'ORD_STRA': [6],
            'ORD_CLAS': [1],
            'HYBAS_L12': [7120000001],
        },
        geometry=[LineString([(lon0, lat0), (lon0 + 0.2, lat0 + 0.1)])],
        crs='EPSG:4326',
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    driver = 'GPKG' if dest.suffix.lower() == '.gpkg' else None
    gdf.to_file(dest, driver=driver)


@pytest.mark.unit
def test_cli_list_outputs_all_datasets(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify --list prints every registered dataset and exits 0."""
    rc = dl.main(['--list'])
    assert rc == 0
    out = capsys.readouterr().out
    for name in dl.DATASET_CATALOG:
        assert name in out
    assert '--accept-hydrosheds-license' in out


@pytest.mark.unit
def test_hydrosheds_requires_explicit_license_acceptance(
    tmp_path: Path,
) -> None:
    """Verify HydroSHEDS v1 datasets refuse execution without license flag."""
    out_dir = tmp_path / 'downloads'
    with pytest.raises(PermissionError, match='accept-hydrosheds-license'):
        dl.run_download(
            dataset='hydrosheds-dir-3s',
            output_dir=out_dir,
            regions=['na'],
            dry_run=True,
        )

    rc = dl.main(
        [
            '--dataset',
            'hydrorivers',
            '--output-dir',
            str(out_dir),
            '--dry-run',
        ]
    )
    assert rc == 2


@pytest.mark.unit
def test_build_download_specs_for_all_direct_datasets() -> None:
    """Verify verified upstream URL generation for every direct dataset."""
    dir_specs = dl.build_download_specs('hydrosheds-dir-3s', regions=['na,eu'])
    assert [s.filename for s in dir_specs] == ['na_dir_3s.zip', 'eu_dir_3s.zip']
    assert all(
        s.url.startswith('https://data.hydrosheds.org/file/hydrosheds-v1-dir/')
        for s in dir_specs
    )

    ov_specs = dl.build_download_specs('hydrosheds-overviews')
    assert len(ov_specs) == 4
    assert {s.filename for s in ov_specs} == {
        'hyd_glo_dem_30s.zip',
        'hyd_glo_dem_15s.zip',
        'hyd_glo_dir_30s.zip',
        'hyd_glo_dir_15s.zip',
    }

    ra_gdb = dl.build_download_specs('riveratlas', riveratlas_format='gdb')
    assert ra_gdb[0].filename == 'RiverATLAS_Data_v10.gdb.zip'
    assert ra_gdb[0].url == 'https://ndownloader.figshare.com/files/20087321'

    ra_shp = dl.build_download_specs('riveratlas', riveratlas_format='shp')
    assert ra_shp[0].filename == 'RiverATLAS_Data_v10_shp.zip'
    assert ra_shp[0].url == 'https://ndownloader.figshare.com/files/20087486'

    geo_specs = dl.build_download_specs('geoglows-v2')
    assert [s.filename for s in geo_specs] == [
        'global_streams_simplified.gpkg',
        'v2-model-table.parquet',
    ]

    glofas_specs = dl.build_download_specs(
        'glofas-v4', base_url_override='https://example.org/glofas_v4/'
    )
    assert [s.url for s in glofas_specs] == [
        'https://example.org/glofas_v4/upArea_repaired.nc',
        'https://example.org/glofas_v4/ldd_repaired.nc',
    ]

    with pytest.raises(ValueError, match='Unknown region code'):
        dl.build_download_specs('hydrosheds-dir-3s', regions=['zz'])


@pytest.mark.unit
def test_validate_public_https_url_blocks_ssrf_and_http() -> None:
    """Verify non-HTTPS, credentialed, loopback, and private URLs fail."""
    for bad_url in (
        'http://data.hydrosheds.org/file/test.zip',
        'ftp://data.hydrosheds.org/file/test.zip',
        'https://user:pass@data.hydrosheds.org/file/test.zip',
        'https://localhost/secret',
        'https://127.0.0.1/secret',
        'https://169.254.169.254/latest/meta-data/',
        'https://10.0.0.1/internal',
        'https://[::1]/secret',
    ):
        with pytest.raises(ValueError, match=r'https|local|non-public|Invalid'):
            dl.validate_public_https_url(bad_url)

    with mock.patch(
        'socket.getaddrinfo',
        return_value=[
            (socket.AF_INET, socket.SOCK_STREAM, 6, '', ('93.184.216.34', 443))
        ],
    ):
        assert (
            dl.validate_public_https_url('https://example.com/data.zip')
            == 'https://example.com/data.zip'
        )

    with (
        mock.patch(
            'socket.getaddrinfo',
            return_value=[
                (
                    socket.AF_INET,
                    socket.SOCK_STREAM,
                    6,
                    '',
                    ('192.168.1.5', 443),
                )
            ],
        ),
        pytest.raises(ValueError, match='non-public IP'),
    ):
        dl.validate_public_https_url('https://rebind.example.com/data.zip')


@pytest.mark.unit
def test_validate_output_directory_rejects_dangerous_roots_and_symlinks(
    tmp_path: Path,
) -> None:
    """Verify unsafe roots and symlink paths are rejected."""
    for unsafe in (
        Path('/'),
        Path.home(),
        Path(tempfile.gettempdir()),
        Path.cwd(),
    ):
        with pytest.raises(ValueError, match='unsafe root'):
            dl.validate_output_directory(unsafe)

    real_dir = tmp_path / 'real'
    real_dir.mkdir()
    link_dir = tmp_path / 'link'
    link_dir.symlink_to(real_dir)
    with pytest.raises(ValueError, match='symlink'):
        dl.validate_output_directory(link_dir / 'sub')


@pytest.mark.unit
def test_safe_extract_zip_blocks_zipslip_symlinks_and_zipbombs(
    tmp_path: Path,
) -> None:
    """Verify ZIP extraction rejects traversal, symlinks, and oversize data."""
    dest = tmp_path / 'extract'

    traversal_zip = tmp_path / 'traversal.zip'
    with zipfile.ZipFile(traversal_zip, 'w') as zf:
        zf.writestr('../escape.txt', 'bad')
    with pytest.raises(ValueError, match='traversal'):
        dl.safe_extract_zip(traversal_zip, dest)

    symlink_zip = tmp_path / 'symlink.zip'
    with zipfile.ZipFile(symlink_zip, 'w') as zf:
        info = zipfile.ZipInfo('evil_link')
        info.create_system = 3
        info.external_attr = 0o120777 << 16
        zf.writestr(info, '/etc/passwd')
    with pytest.raises(ValueError, match='symlink'):
        dl.safe_extract_zip(symlink_zip, dest)

    bomb_zip = tmp_path / 'bomb.zip'
    with zipfile.ZipFile(bomb_zip, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr('big.bin', b'0' * 4096)
    with pytest.raises(ValueError, match='exceeds limit'):
        dl.safe_extract_zip(bomb_zip, dest, max_extract_bytes=1024)


@pytest.mark.unit
def test_download_and_extract_atomic_with_mocked_stream(
    tmp_path: Path,
) -> None:
    """Verify streaming download, atomic .part replace, and safe extraction."""
    src_zip = tmp_path / 'sample.zip'
    with zipfile.ZipFile(src_zip, 'w') as zf:
        zf.writestr('nested/sample.txt', 'hello openhydronet')
    payload = src_zip.read_bytes()

    fake_resp = mock.MagicMock()
    fake_resp.is_redirect = False
    fake_resp.is_permanent_redirect = False
    fake_resp.raise_for_status.return_value = None
    fake_resp.iter_content.return_value = [payload[:32], payload[32:]]
    fake_resp.__enter__.return_value = fake_resp
    fake_resp.__exit__.return_value = False

    out_root = tmp_path / 'out_data'
    with (
        mock.patch.object(
            dl, 'validate_public_https_url', side_effect=lambda u: u
        ),
        mock.patch('requests.get', return_value=fake_resp) as mock_get,
    ):
        results = dl.run_download(
            dataset='riveratlas',
            output_dir=out_root,
            riveratlas_format='gdb',
            extract=True,
        )

    assert len(results) == 1
    assert mock_get.call_count == 1
    assert (out_root / 'riveratlas' / 'nested' / 'sample.txt').read_text(
        encoding='utf-8'
    ) == 'hello openhydronet'
    assert not (
        out_root / 'riveratlas' / '.RiverATLAS_Data_v10.gdb.zip.part'
    ).exists()


@pytest.mark.unit
def test_install_from_archive_for_merit_basins_and_glofas(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify portal guidance and local archive install for MERIT and GloFAS."""
    out_root = tmp_path / 'installed'

    # Without --from-archive or --base-url, prints portal instructions cleanly.
    assert dl.run_download(dataset='merit-basins', output_dir=out_root) == []
    assert 'reachhydro.org' in capsys.readouterr().out

    # Local MERIT-Basins zip install validates riv_pfaf_*.shp presence.
    merit_zip = tmp_path / 'merit_sample.zip'
    with zipfile.ZipFile(merit_zip, 'w') as zf:
        zf.writestr('pfaf_level_02/riv_pfaf_74_MERIT.shp', b'fake')
    installed_merit = dl.run_download(
        dataset='merit-basins',
        output_dir=out_root,
        from_archive=merit_zip,
    )
    assert any(p.name == 'riv_pfaf_74_MERIT.shp' for p in installed_merit)

    # Local GloFAS v4 directory install validates both NetCDF grids.
    glofas_src = tmp_path / 'glofas_src'
    glofas_src.mkdir()
    (glofas_src / 'upArea_repaired.nc').write_bytes(b'nc1')
    (glofas_src / 'ldd_repaired.nc').write_bytes(b'nc2')
    installed_glofas = dl.run_download(
        dataset='glofas-v4',
        output_dir=out_root,
        from_archive=glofas_src,
    )
    assert {p.name for p in installed_glofas} == {
        'upArea_repaired.nc',
        'ldd_repaired.nc',
    }


@pytest.mark.unit
def test_river_network_from_riveratlas_gpkg_and_regional_dir(
    tmp_path: Path,
) -> None:
    """Verify RiverNetwork reads RiverATLAS .gpkg and regional .shp dirs."""
    gpkg_path = tmp_path / 'riveratlas_single' / 'RiverATLAS_v10.gpkg'
    _write_riveratlas_file(gpkg_path, hyriv_id=70000001, lon0=-88.5, lat0=40.2)

    net_gpkg = RiverNetwork.from_riveratlas(gpkg_path)
    reaches_gpkg = net_gpkg.query_reaches(
        bbox=(-89.0, 39.5, -88.0, 41.0), min_stream_order=5
    )
    assert [r.reach_id for r in reaches_gpkg] == [70000001]

    reg_dir = tmp_path / 'riveratlas_regional'
    _write_riveratlas_file(
        reg_dir / 'RiverATLAS_v10_na.shp',
        hyriv_id=70000002,
        lon0=-90.0,
        lat0=38.0,
    )
    _write_riveratlas_file(
        reg_dir / 'RiverATLAS_v10_eu.shp',
        hyriv_id=20000003,
        lon0=10.0,
        lat0=48.0,
    )
    sources = resolve_hydrorivers_sources(reg_dir)
    assert len(sources) == 2

    net_reg = RiverNetwork.from_riveratlas(reg_dir)
    eu_only = net_reg.query_reaches(bbox=(9.0, 47.0, 11.0, 49.0))
    assert [r.reach_id for r in eu_only] == [20000003]
    all_reaches = net_reg.query_reaches()
    assert {r.reach_id for r in all_reaches} == {70000002, 20000003}
