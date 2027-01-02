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

import logging
import math
import os
import socket
import tempfile
import zipfile
from pathlib import Path
from unittest import mock

import geopandas as gpd
import pytest
import requests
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
from openhydronet.utils import safety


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


def _make_fake_response(
    payload: bytes,
    *,
    status_code: int = 200,
    headers: dict[str, str] | None = None,
    chunks: list[bytes] | None = None,
) -> mock.MagicMock:
    """Create a minimal mock ``requests.Response`` for streaming tests."""
    resp = mock.MagicMock()
    resp.status_code = status_code
    resp.headers = (
        {'Content-Length': str(len(payload))} if headers is None else headers
    )
    resp.raise_for_status.return_value = None
    resp.iter_content.return_value = (
        [payload[:32], payload[32:]] if chunks is None else chunks
    )
    return resp


@pytest.mark.unit
def test_cli_list_outputs_all_datasets(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify --list prints datasets, flags, regions, and formats."""
    rc = dl.main(['--list'])
    assert rc == 0
    out = capsys.readouterr().out
    for name in dl.DATASET_CATALOG:
        assert name in out
    assert '--accept-hydrosheds-license' in out
    assert 'manual portal download; install via --from-archive' in out
    assert '--from-archive or --base-url' in out
    assert (
        'Regions     : af, as, au, eu, na, sa (default: all continents)' in out
    )
    assert 'Formats     : gdb, shp (default: gdb)' in out


@pytest.mark.unit
def test_cli_missing_required_args_and_error_exit_codes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify usage errors exit 2 while I/O, HTTP, and zip errors exit 1."""
    assert dl.main([]) == 2
    assert '--dataset is required' in capsys.readouterr().err

    assert dl.main(['--dataset', 'riveratlas']) == 2
    assert '--output-dir is required' in capsys.readouterr().err

    out_dir = tmp_path / 'out'
    with mock.patch.object(
        dl, 'run_download', side_effect=PermissionError('disk denied')
    ):
        assert (
            dl.main(['--dataset', 'riveratlas', '--output-dir', str(out_dir)])
            == 1
        )
    assert 'disk denied' in capsys.readouterr().err

    with mock.patch.object(
        dl, 'run_download', side_effect=requests.RequestException('timeout')
    ):
        assert (
            dl.main(['--dataset', 'riveratlas', '--output-dir', str(out_dir)])
            == 1
        )

    bad_zip = tmp_path / 'corrupt.zip'
    bad_zip.write_bytes(b'not-a-zip')
    assert (
        dl.main(
            [
                '--dataset',
                'merit-basins',
                '--output-dir',
                str(out_dir),
                '--from-archive',
                str(bad_zip),
            ]
        )
        == 1
    )


@pytest.mark.unit
def test_hydrosheds_requires_explicit_license_acceptance(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify HydroSHEDS v1 raises LicenseRequiredError and exits 2."""
    out_dir = tmp_path / 'downloads'
    with pytest.raises(
        dl.LicenseRequiredError, match='accept-hydrosheds-license'
    ):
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
    assert '--dataset riveratlas' in capsys.readouterr().err


@pytest.mark.unit
def test_build_download_specs_and_validation() -> None:
    """Verify upstream URL generation, region parsing, and override guards."""
    dir_specs = dl.build_download_specs('hydrosheds-dir-3s', regions=['na,eu'])
    assert [s.filename for s in dir_specs] == ['na_dir_3s.zip', 'eu_dir_3s.zip']
    assert all(
        s.url.startswith('https://data.hydrosheds.org/file/hydrosheds-v1-dir/')
        for s in dir_specs
    )

    all_specs = dl.build_download_specs('hydrosheds-dir-3s', regions=['all'])
    assert len(all_specs) == len(dl.HYDROSHEDS_3S_REGIONS)

    ov_specs = dl.build_download_specs('hydrosheds-overviews')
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

    # Trailing slash falls back to <dataset>.zip; reserved names rejected.
    trailing = dl.build_download_specs(
        'riveratlas', url_override='https://example.org/files/'
    )
    assert trailing[0].filename == 'riveratlas.zip'
    with pytest.raises(ValueError, match='Invalid URL filename'):
        dl.build_download_specs(
            'riveratlas', url_override='https://example.org/files/CON'
        )

    with pytest.raises(ValueError, match='Unknown region code'):
        dl.build_download_specs('hydrosheds-dir-3s', regions=['zz'])
    with pytest.raises(ValueError, match='Unknown region code'):
        dl.build_download_specs('hydrosheds-dir-3s', regions=['all,zz'])
    with pytest.raises(ValueError, match='No valid region codes'):
        dl.build_download_specs('hydrosheds-dir-3s', regions=[','])

    with pytest.raises(ValueError, match='Cannot combine --url'):
        dl.build_download_specs(
            'glofas-v4',
            url_override='https://example.org/a.nc',
            base_url_override='https://example.org/base',
        )
    with pytest.raises(ValueError, match='only supported for glofas-v4'):
        dl.build_download_specs(
            'riveratlas', base_url_override='https://example.org/base'
        )


@pytest.mark.unit
def test_validate_public_https_url_blocks_ssrf_and_http() -> None:
    """Verify non-HTTPS, credentialed, loopback, CGNAT, and NAT64 URLs fail."""
    for bad_url in (
        'http://data.hydrosheds.org/file/test.zip',
        'ftp://data.hydrosheds.org/file/test.zip',
        'https://user:pass@data.hydrosheds.org/file/test.zip',
        'https://localhost/secret',
        'https://localhost./secret',
        'https://foo.localhost/secret',
        'https://foo.local/secret',
        'https://127.0.0.1/secret',
        'https://100.64.0.1/internal',
        'https://169.254.169.254/latest/meta-data/',
        'https://10.0.0.1/internal',
        'https://[::1]/secret',
    ):
        with pytest.raises(
            ValueError,
            match=r'https|local|public IP|credentials|without "::"',
        ):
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

    for private_ip in ('192.168.1.5', '64:ff9b::169.254.169.254'):
        family = socket.AF_INET6 if ':' in private_ip else socket.AF_INET
        sockaddr = (
            (private_ip, 443, 0, 0) if ':' in private_ip else (private_ip, 443)
        )
        with (
            mock.patch(
                'socket.getaddrinfo',
                return_value=[(family, socket.SOCK_STREAM, 6, '', sockaddr)],
            ),
            pytest.raises(ValueError, match='non-public IP'),
        ):
            dl.validate_public_https_url('https://rebind.example.com/data.zip')


@pytest.mark.unit
def test_validate_output_directory_rejects_dangerous_roots_and_symlinks(
    tmp_path: Path,
) -> None:
    """Verify unsafe roots (with helpful cwd guidance) and symlinks fail."""
    with pytest.raises(
        ValueError, match=r'dangerous root.*Pass a dedicated subdirectory'
    ):
        dl.validate_output_directory(Path.cwd())

    for unsafe in (
        Path('/'),
        Path.home(),
        Path(tempfile.gettempdir()),
        Path('/usr/share/openhydronet'),
    ):
        with pytest.raises(
            ValueError, match=r'dangerous root|protected|system directory'
        ):
            dl.validate_output_directory(unsafe)

    real_dir = tmp_path / 'real'
    real_dir.mkdir()
    link_dir = tmp_path / 'link'
    link_dir.symlink_to(real_dir)
    with pytest.raises(ValueError, match='symlink'):
        dl.validate_output_directory(link_dir / 'sub')


@pytest.mark.unit
def test_safe_extract_zip_blocks_zipslip_symlinks_reserved_and_limits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ZIP extraction rejects traversal, backslashes, reserved, bombs."""
    dest = tmp_path / 'extract'

    for name, pattern in (
        ('../escape.txt', 'traversal'),
        ('sub\\..\\escape.txt', 'unsafe path characters'),
        ('C:evil.txt', 'drive-qualified'),
        ('nested/CON.txt', 'reserved filename'),
        ('nested/CON .txt', 'reserved filename'),
        ('foo:ads', 'alternate data stream'),
        ('.', 'destination-root'),
    ):
        bad_zip = tmp_path / f'bad_{abs(hash(name))}.zip'
        with zipfile.ZipFile(bad_zip, 'w') as zf:
            zf.writestr(name, 'bad')
        with pytest.raises(ValueError, match=pattern):
            dl.safe_extract_zip(bad_zip, dest)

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
    with pytest.raises(ValueError, match=r'exceeds limit.*GiB'):
        dl.safe_extract_zip(bomb_zip, dest, max_extract_bytes=1024)

    many_zip = tmp_path / 'many.zip'
    with zipfile.ZipFile(many_zip, 'w') as zf:
        zf.writestr('a.txt', '1')
        zf.writestr('b.txt', '2')
        zf.writestr('c.txt', '3')
    monkeypatch.setattr(dl, '_MAX_ARCHIVE_MEMBERS', 2)
    with pytest.raises(ValueError, match='exceeding limit of 2'):
        dl.safe_extract_zip(many_zip, dest)


@pytest.mark.unit
def test_safe_extract_zip_rejects_preexisting_symlinks_inside_dest(
    tmp_path: Path,
) -> None:
    """Verify pre-existing file/dir symlinks inside dest_dir are rejected."""
    dest = tmp_path / 'extract'
    dest.mkdir()
    victim = dest / 'victim.txt'
    victim.write_text('do-not-overwrite', encoding='utf-8')
    (dest / 'sub.txt').symlink_to(victim)

    file_zip = tmp_path / 'overwrite_link.zip'
    with zipfile.ZipFile(file_zip, 'w') as zf:
        zf.writestr('sub.txt', 'pwned')
    with pytest.raises(ValueError, match='symlink'):
        dl.safe_extract_zip(file_zip, dest)
    assert victim.read_text(encoding='utf-8') == 'do-not-overwrite'

    outside = tmp_path / 'outside'
    outside.mkdir()
    inside_real = dest / 'real_in'
    inside_real.mkdir()
    for link_name, target_dir in (('sub', outside), ('sub_in', inside_real)):
        (dest / link_name).symlink_to(target_dir)
        dir_zip = tmp_path / f'{link_name}_dir.zip'
        with zipfile.ZipFile(dir_zip, 'w') as zf:
            zf.writestr(f'{link_name}/pwn.txt', 'pwned')
        with pytest.raises(ValueError, match='symlink'):
            dl.safe_extract_zip(dir_zip, dest)
        assert not (target_dir / 'pwn.txt').exists()


@pytest.mark.unit
def test_download_extract_overwrite_and_no_extract(tmp_path: Path) -> None:
    """Verify atomic download, --no-extract, and overwrite=False/True."""
    src_zip = tmp_path / 'sample.zip'
    with zipfile.ZipFile(src_zip, 'w') as zf:
        zf.writestr('nested/sample.txt', 'hello openhydronet')
    payload = src_zip.read_bytes()

    out_root = tmp_path / 'out_data'
    with (
        mock.patch.object(
            safety,
            'resolve_public_https_ips',
            side_effect=lambda u, **_kw: (u, ('93.184.216.34',)),
        ),
        mock.patch.object(
            requests.Session,
            'get',
            side_effect=lambda *_a, **_kw: _make_fake_response(payload),
        ) as mock_get,
    ):
        # First call with extract=False keeps archive without extracting.
        res_no_ext = dl.run_download(
            dataset='riveratlas',
            output_dir=out_root,
            riveratlas_format='gdb',
            extract=False,
        )
        assert len(res_no_ext) == 1
        assert mock_get.call_count == 1
        assert not (out_root / 'riveratlas' / 'nested' / 'sample.txt').exists()

        # Second call with overwrite=False skips download & skips extraction.
        dl.run_download(
            dataset='riveratlas',
            output_dir=out_root,
            riveratlas_format='gdb',
            extract=True,
            overwrite=False,
        )
        assert mock_get.call_count == 1
        assert not (out_root / 'riveratlas' / 'nested' / 'sample.txt').exists()

        # Third call with overwrite=True re-downloads and extracts.
        dl.run_download(
            dataset='riveratlas',
            output_dir=out_root,
            riveratlas_format='gdb',
            extract=True,
            overwrite=True,
        )
        assert mock_get.call_count == 2
        assert (out_root / 'riveratlas' / 'nested' / 'sample.txt').read_text(
            encoding='utf-8'
        ) == 'hello openhydronet'
        assert not list((out_root / 'riveratlas').glob('*.part'))


@pytest.mark.unit
def test_download_truncated_and_empty_stream_clean_up_part(
    tmp_path: Path,
) -> None:
    """Verify truncated Content-Length and empty streams fail cleanly."""
    dest = tmp_path / 'out' / 'file.bin'

    with (
        mock.patch.object(
            safety,
            'resolve_public_https_ips',
            return_value=('https://example.org/file.bin', ('93.184.216.34',)),
        ),
        mock.patch.object(
            requests.Session,
            'get',
            return_value=_make_fake_response(
                b'short', headers={'Content-Length': '100'}, chunks=[b'short']
            ),
        ),
        pytest.raises(OSError, match='Incomplete download'),
    ):
        dl.download_file_atomic('https://example.org/file.bin', dest)
    assert not dest.exists()
    assert not list(dest.parent.glob('*.part'))

    with (
        mock.patch.object(
            safety,
            'resolve_public_https_ips',
            return_value=('https://example.org/file.bin', ('93.184.216.34',)),
        ),
        mock.patch.object(
            requests.Session,
            'get',
            return_value=_make_fake_response(b'', headers={}, chunks=[]),
        ),
        pytest.raises(OSError, match='Empty response body'),
    ):
        dl.download_file_atomic('https://example.org/file.bin', dest)
    assert not dest.exists()


@pytest.mark.unit
def test_redirect_chain_valid_ssrf_missing_location_and_limit(
    tmp_path: Path,
) -> None:
    """Verify redirect hopping, SSRF block on hop, missing Location, and cap."""
    dest = tmp_path / 'out' / 'redir.bin'
    hop1 = _make_fake_response(
        b'', status_code=302, headers={'Location': 'https://cdn.example.org/f'}
    )
    hop2 = _make_fake_response(b'okdata', status_code=200)

    with (
        mock.patch.object(
            safety,
            'resolve_public_https_ips',
            side_effect=lambda u, **_kw: (u, ('93.184.216.34',)),
        ),
        mock.patch.object(
            requests.Session, 'get', side_effect=[hop1, hop2]
        ) as mock_get,
    ):
        dl.download_file_atomic('https://example.org/start', dest)
    assert dest.read_bytes() == b'okdata'
    assert mock_get.call_count == 2
    assert mock_get.call_args_list[0].args[0] == 'https://93.184.216.34/start'
    assert mock_get.call_args_list[0].kwargs['headers']['Host'] == 'example.org'

    # Redirect to private IP blocked.
    ssrf_hop = _make_fake_response(
        b'', status_code=302, headers={'Location': 'https://127.0.0.1/secret'}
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
                    ('93.184.216.34', 443),
                )
            ],
        ),
        mock.patch.object(requests.Session, 'get', return_value=ssrf_hop),
        pytest.raises(ValueError, match='public IP'),
    ):
        dl.download_file_atomic(
            'https://example.org/start', tmp_path / 'out' / 'ssrf.bin'
        )

    # 302 without Location raises OSError.
    no_loc = _make_fake_response(b'', status_code=302, headers={})
    with (
        mock.patch.object(
            safety,
            'resolve_public_https_ips',
            side_effect=lambda u, **_kw: (u, ('93.184.216.34',)),
        ),
        mock.patch.object(requests.Session, 'get', return_value=no_loc),
        pytest.raises(OSError, match='without Location header'),
    ):
        dl.download_file_atomic(
            'https://example.org/start', tmp_path / 'out' / 'noloc.bin'
        )

    # Exceeding _MAX_REDIRECTS raises OSError.
    loop_hop = _make_fake_response(
        b'', status_code=301, headers={'Location': 'https://example.org/loop'}
    )
    with (
        mock.patch.object(
            safety,
            'resolve_public_https_ips',
            side_effect=lambda u, **_kw: (u, ('93.184.216.34',)),
        ),
        mock.patch.object(requests.Session, 'get', return_value=loop_hop),
        pytest.raises(OSError, match='Exceeded'),
    ):
        dl.download_file_atomic(
            'https://example.org/loop', tmp_path / 'out' / 'loop.bin'
        )


@pytest.mark.unit
def test_dry_run_and_invalid_max_extract_gb(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify dry-run validates SSRF/archive inputs and max_extract_gb."""
    out_root = tmp_path / 'out'

    for bad_gb in (0.0, -1.0, math.inf, math.nan):
        with pytest.raises(ValueError, match='finite positive'):
            dl.run_download(
                dataset='riveratlas',
                output_dir=out_root,
                dry_run=True,
                max_extract_gb=bad_gb,
            )

    res = dl.run_download(
        dataset='riveratlas', output_dir=out_root, dry_run=True
    )
    assert len(res) == 1
    assert '[dry-run]' in capsys.readouterr().out

    with pytest.raises(ValueError, match='public IP'):
        dl.run_download(
            dataset='riveratlas',
            output_dir=out_root,
            url_override='https://127.0.0.1/data.zip',
            dry_run=True,
        )

    with pytest.raises(FileNotFoundError, match='does not exist'):
        dl.run_download(
            dataset='merit-basins',
            output_dir=out_root,
            from_archive=tmp_path / 'missing.zip',
            dry_run=True,
        )

    real_file = tmp_path / 'real.zip'
    real_file.write_bytes(b'x')
    sym_file = tmp_path / 'sym.zip'
    sym_file.symlink_to(real_file)
    with pytest.raises(ValueError, match='symlink'):
        dl.run_download(
            dataset='merit-basins',
            output_dir=out_root,
            from_archive=sym_file,
            dry_run=True,
        )

    with pytest.raises(ValueError, match='Cannot combine --from-archive'):
        dl.run_download(
            dataset='merit-basins',
            output_dir=out_root,
            from_archive=real_file,
            url_override='https://example.org/a.zip',
        )


@pytest.mark.unit
def test_install_from_archive_merit_glofas_and_edge_cases(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify portal guidance, staging, flattening, warnings, and guards."""
    out_root = tmp_path / 'installed'

    # Without --from-archive, prints portal instructions and NC notice.
    assert dl.run_download(dataset='merit-basins', output_dir=out_root) == []
    captured = capsys.readouterr()
    assert 'reachhydro.org' in captured.out
    assert 'No files were downloaded.' in captured.out
    assert 'CC-BY-NC-SA 4.0 (Non-Commercial)' in captured.err

    # Empty zip fails validation for any dataset.
    empty_zip = tmp_path / 'empty.zip'
    with zipfile.ZipFile(empty_zip, 'w'):
        pass
    with pytest.raises(ValueError, match='no installable files'):
        dl.run_download(
            dataset='riveratlas',
            output_dir=out_root,
            from_archive=empty_zip,
        )

    # Local MERIT-Basins zip with only riv warns, and allows two-step cat add.
    merit_riv_zip = tmp_path / 'merit_riv.zip'
    with zipfile.ZipFile(merit_riv_zip, 'w') as zf:
        zf.writestr('pfaf_level_02/riv_pfaf_74_MERIT.shp', b'fake-riv')
    with caplog.at_level(logging.WARNING):
        installed_merit = dl.run_download(
            dataset='merit-basins',
            output_dir=out_root,
            from_archive=merit_riv_zip,
        )
    assert any(p.name == 'riv_pfaf_74_MERIT.shp' for p in installed_merit)
    assert 'without cat_pfaf_*.shp' in caplog.text

    # Re-installing same file without --overwrite fails; disjoint cat succeeds.
    with pytest.raises(ValueError, match='already exists'):
        dl.run_download(
            dataset='merit-basins',
            output_dir=out_root,
            from_archive=merit_riv_zip,
        )
    merit_cat_zip = tmp_path / 'merit_cat.zip'
    with zipfile.ZipFile(merit_cat_zip, 'w') as zf:
        zf.writestr('pfaf_level_02/cat_pfaf_74_MERIT.shp', b'fake-cat')
    installed_cat = dl.run_download(
        dataset='merit-basins',
        output_dir=out_root,
        from_archive=merit_cat_zip,
    )
    assert any(p.name == 'cat_pfaf_74_MERIT.shp' for p in installed_cat)

    # Nested GloFAS v4 zip is flattened into glofas_v4 root.
    glofas_nested = tmp_path / 'glofas_nested.zip'
    with zipfile.ZipFile(glofas_nested, 'w') as zf:
        zf.writestr('deep/sub/upArea_repaired.nc', b'nc1')
        zf.writestr('other/ldd_repaired.nc', b'nc2')
    installed_glofas = dl.run_download(
        dataset='glofas-v4',
        output_dir=out_root,
        from_archive=glofas_nested,
    )
    assert {p.name for p in installed_glofas} == {
        'upArea_repaired.nc',
        'ldd_repaired.nc',
    }
    assert (out_root / 'glofas_v4' / 'upArea_repaired.nc').is_file()
    assert (out_root / 'glofas_v4' / 'ldd_repaired.nc').is_file()

    # Duplicate GloFAS grid fails.
    glofas_dup = tmp_path / 'glofas_dup.zip'
    with zipfile.ZipFile(glofas_dup, 'w') as zf:
        zf.writestr('a/upArea_repaired.nc', b'1')
        zf.writestr('b/upArea_repaired.nc', b'2')
        zf.writestr('a/ldd_repaired.nc', b'3')
    with pytest.raises(ValueError, match='Multiple matches'):
        dl.run_download(
            dataset='glofas-v4',
            output_dir=out_root,
            from_archive=glofas_dup,
            overwrite=True,
        )

    # Missing ldd_repaired.nc fails.
    glofas_missing = tmp_path / 'glofas_missing'
    glofas_missing.mkdir()
    (glofas_missing / 'upArea_repaired.nc').write_bytes(b'nc1')
    with pytest.raises(ValueError, match=r'ldd_repaired\.nc'):
        dl.run_download(
            dataset='glofas-v4',
            output_dir=out_root,
            from_archive=glofas_missing,
            overwrite=True,
        )

    # Self-copy and nested-copy are rejected.
    with pytest.raises(ValueError, match='must not equal or contain'):
        dl.run_download(
            dataset='glofas-v4',
            output_dir=out_root,
            from_archive=out_root / 'glofas_v4',
            overwrite=True,
        )
    with pytest.raises(ValueError, match='must not equal or contain'):
        dl.run_download(
            dataset='glofas-v4',
            output_dir=out_root,
            from_archive=out_root,
            overwrite=True,
        )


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


@pytest.mark.unit
def test_download_errors_strip_query_and_fragment(tmp_path: Path) -> None:
    """Verify redirect, empty-body, and Content-Length errors strip secrets."""
    req_url = 'https://example.org/data.zip?token=supersecret#fragsecret'
    loop_hop = _make_fake_response(
        b'', status_code=302, headers={'Location': req_url}
    )
    empty_resp = _make_fake_response(b'', headers={}, chunks=[])
    bad_len_resp = _make_fake_response(
        b'x', headers={'Content-Length': 'not-an-int'}, chunks=[b'x']
    )

    for idx, (resp, pattern) in enumerate(
        (
            (loop_hop, 'Exceeded'),
            (empty_resp, 'Empty response body'),
            (bad_len_resp, 'Invalid Content-Length'),
        )
    ):
        with (
            mock.patch.object(
                safety,
                'resolve_public_https_ips',
                side_effect=lambda u, **_kw: (u, ('93.184.216.34',)),
            ),
            mock.patch.object(requests.Session, 'get', return_value=resp),
            pytest.raises(OSError, match=pattern) as exc_info,
        ):
            dl.download_file_atomic(req_url, tmp_path / f'out_{idx}.zip')
        msg = str(exc_info.value)
        assert 'supersecret' not in msg
        assert 'fragsecret' not in msg


@pytest.mark.unit
def test_copy_local_dir_rejects_symlink_subdir_and_fdopen_closes_fd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify symlinked subdirs, member caps, and fdopen cleanup."""
    src = tmp_path / 'src'
    src.mkdir()
    outside = tmp_path / 'outside'
    outside.mkdir()
    (outside / 'a.txt').write_text('x', encoding='utf-8')
    (src / 'sublink').symlink_to(outside)
    with pytest.raises(ValueError, match='symlink'):
        dl.run_download(
            dataset='riveratlas', output_dir=tmp_path / 'out', from_archive=src
        )

    many = tmp_path / 'many'
    (many / 'a').mkdir(parents=True)
    (many / 'b').mkdir()
    (many / 'c.txt').write_text('1', encoding='utf-8')
    monkeypatch.setattr(dl, '_MAX_ARCHIVE_MEMBERS', 2)
    with pytest.raises(ValueError, match='exceeds 2 entries'):
        dl.run_download(
            dataset='riveratlas',
            output_dir=tmp_path / 'out2',
            from_archive=many,
        )

    monkeypatch.setattr(dl, '_MAX_ARCHIVE_MEMBERS', 100)
    (many / 'a' / 'f.txt').write_text('hi', encoding='utf-8')
    real_close = os.close
    closed: list[int] = []

    def _track_close(fd: int) -> None:
        if fd in {4200, 9900}:
            closed.append(fd)
        else:
            real_close(fd)

    with (
        mock.patch.object(dl, 'open_nofollow_regular_fd', return_value=4200),
        mock.patch.object(os, 'fdopen', side_effect=OSError('fdopen boom')),
        mock.patch.object(os, 'close', side_effect=_track_close),
        pytest.raises(OSError, match='fdopen boom'),
    ):
        dl.run_download(
            dataset='riveratlas',
            output_dir=tmp_path / 'out3',
            from_archive=many / 'a',
        )
    assert closed == [4200]

    zpath = tmp_path / 'one.zip'
    with zipfile.ZipFile(zpath, 'w') as zf:
        zf.writestr('a.txt', 'hello')
    closed.clear()
    with (
        mock.patch.object(dl, 'open_nofollow_regular_fd', return_value=9900),
        mock.patch.object(os, 'fdopen', side_effect=OSError('fdopen boom')),
        mock.patch.object(os, 'close', side_effect=_track_close),
        pytest.raises(OSError, match='fdopen boom'),
    ):
        dl.safe_extract_zip(zpath, tmp_path / 'ext')
    assert closed == [9900]
