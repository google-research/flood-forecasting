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

"""User-run upstream downloader for hydrography and MaaS static datasets.

Fetches third-party datasets directly from their official upstream publishers
to a user-specified directory without redistributing restricted files through
OpenHydroNet. HydroSHEDS v1 downloads require explicit acceptance of the
HydroSHEDS License Agreement via ``--accept-hydrosheds-license``.
"""

from __future__ import annotations

import argparse
import ipaddress
import logging
import os
import shutil
import socket
import stat
import sys
import tempfile
import urllib.parse
import zipfile
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

import requests

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

logger = logging.getLogger(__name__)

_EXIT_OK: Final[int] = 0
_EXIT_IO_ERROR: Final[int] = 1
_EXIT_USAGE_ERROR: Final[int] = 2

_CONNECT_TIMEOUT_S: Final[float] = 15.0
_READ_TIMEOUT_S: Final[float] = 120.0
_STREAM_CHUNK_BYTES: Final[int] = 1024 * 1024
_MAX_REDIRECTS: Final[int] = 5
_DEFAULT_MAX_EXTRACT_GB: Final[float] = 64.0
_BYTES_PER_GIB: Final[int] = 1024**3
_USER_AGENT: Final[str] = 'OpenHydroNet-Hydrography-Downloader/1.0'

HYDROSHEDS_LICENSE_URL: Final[str] = 'https://www.hydrosheds.org/terms-of-use'
HYDROSHEDS_3S_REGIONS: Final[tuple[str, ...]] = (
    'af',
    'as',
    'au',
    'eu',
    'na',
    'sa',
)
HYDRORIVERS_REGIONS: Final[tuple[str, ...]] = (
    'af',
    'ar',
    'as',
    'au',
    'eu',
    'gr',
    'na',
    'sa',
    'si',
)

_HYDROSHEDS_DATA_BASE: Final[str] = 'https://data.hydrosheds.org/file'
_RIVERATLAS_FIGSHARE_URLS: Final[Mapping[str, tuple[str, str]]] = (
    MappingProxyType(
        {
            'gdb': (
                'RiverATLAS_Data_v10.gdb.zip',
                'https://ndownloader.figshare.com/files/20087321',
            ),
            'shp': (
                'RiverATLAS_Data_v10_shp.zip',
                'https://ndownloader.figshare.com/files/20087486',
            ),
        }
    )
)
_GEOGLOWS_V2_FILES: Final[tuple[tuple[str, str], ...]] = (
    (
        'global_streams_simplified.gpkg',
        (
            'https://geoglows-v2.s3.us-west-2.amazonaws.com/'
            'hydrography-global/global_streams_simplified.gpkg'
        ),
    ),
    (
        'v2-model-table.parquet',
        (
            'https://geoglows-v2.s3.us-west-2.amazonaws.com/'
            'tables/v2-model-table.parquet'
        ),
    ),
)
_GLOFAS_V4_FILES: Final[tuple[str, ...]] = (
    'upArea_repaired.nc',
    'ldd_repaired.nc',
)
_MERIT_BASINS_PORTAL_URL: Final[str] = (
    'https://www.reachhydro.org/home/params/merit-basins'
)
_GLOFAS_JRC_PORTAL_URL: Final[str] = (
    'https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/CEMS-GLOFAS/'
)
_POSIX_SYSTEM_ROOTS: Final[tuple[Path, ...]] = (
    Path('/bin'),
    Path('/boot'),
    Path('/dev'),
    Path('/etc'),
    Path('/lib'),
    Path('/lib64'),
    Path('/proc'),
    Path('/root'),
    Path('/sbin'),
    Path('/sys'),
    Path('/usr/bin'),
    Path('/usr/lib'),
    Path('/usr/sbin'),
    Path('/usr/share'),
)


@dataclass(frozen=True)
class DownloadSpec:
    """Single upstream file download specification."""

    filename: str
    url: str
    extract_subdir: str | None = None


@dataclass(frozen=True)
class DatasetInfo:
    """Metadata, license summary, and target layout for a dataset."""

    name: str
    summary: str
    license_name: str
    attribution: str
    subdir: str
    requires_hydrosheds_license: bool = False
    portal_only_without_override: bool = False
    portal_url: str = ''


DATASET_CATALOG: Final[Mapping[str, DatasetInfo]] = MappingProxyType(
    {
        'hydrosheds-dir-3s': DatasetInfo(
            name='hydrosheds-dir-3s',
            summary=(
                'HydroSHEDS v1 3-arcsecond (~90 m) continental D8 flow-'
                'direction grids (input to slice-continental-dems).'
            ),
            license_name='HydroSHEDS License Agreement (non-redistributable)',
            attribution=(
                'Lehner, B., Verdin, K., & Jarvis, A. (2008). Eos, 89(10). '
                f'Terms: {HYDROSHEDS_LICENSE_URL}'
            ),
            subdir='hydrosheds_dir_3s',
            requires_hydrosheds_license=True,
            portal_url='https://www.hydrosheds.org/hydrosheds-core-downloads',
        ),
        'hydrosheds-dem-3s': DatasetInfo(
            name='hydrosheds-dem-3s',
            summary=(
                'HydroSHEDS v1 3-arcsecond (~90 m) continental void-filled '
                'DEM grids.'
            ),
            license_name='HydroSHEDS License Agreement (non-redistributable)',
            attribution=(
                'Lehner, B., Verdin, K., & Jarvis, A. (2008). Eos, 89(10). '
                f'Terms: {HYDROSHEDS_LICENSE_URL}'
            ),
            subdir='hydrosheds_dem_3s',
            requires_hydrosheds_license=True,
            portal_url='https://www.hydrosheds.org/hydrosheds-core-downloads',
        ),
        'hydrosheds-con-3s': DatasetInfo(
            name='hydrosheds-con-3s',
            summary=(
                'HydroSHEDS v1 3-arcsecond (~90 m) continental hydrologically '
                'conditioned DEM grids.'
            ),
            license_name='HydroSHEDS License Agreement (non-redistributable)',
            attribution=(
                'Lehner, B., Verdin, K., & Jarvis, A. (2008). Eos, 89(10). '
                f'Terms: {HYDROSHEDS_LICENSE_URL}'
            ),
            subdir='hydrosheds_con_3s',
            requires_hydrosheds_license=True,
            portal_url='https://www.hydrosheds.org/hydrosheds-core-downloads',
        ),
        'hydrosheds-overviews': DatasetInfo(
            name='hydrosheds-overviews',
            summary=(
                'HydroSHEDS v1 global 30s and 15s DEM and flow-direction '
                'overview rasters.'
            ),
            license_name='HydroSHEDS License Agreement (non-redistributable)',
            attribution=(
                'Lehner, B., Verdin, K., & Jarvis, A. (2008). Eos, 89(10). '
                f'Terms: {HYDROSHEDS_LICENSE_URL}'
            ),
            subdir='hydrosheds_overviews',
            requires_hydrosheds_license=True,
            portal_url='https://www.hydrosheds.org/hydrosheds-core-downloads',
        ),
        'hydrorivers': DatasetInfo(
            name='hydrorivers',
            summary=(
                'HydroRIVERS v1.0 global or continental river reach '
                'shapefiles (prefer CC-BY-4.0 riveratlas when redistributing).'
            ),
            license_name='HydroSHEDS License Agreement',
            attribution=(
                'Lehner, B., & Grill, G. (2013). Hydrological Processes, '
                f'27(15), 2171-2186. Terms: {HYDROSHEDS_LICENSE_URL}'
            ),
            subdir='HydroRIVERS_v10_shp',
            requires_hydrosheds_license=True,
            portal_url='https://www.hydrosheds.org/products/hydrorivers',
        ),
        'riveratlas': DatasetInfo(
            name='riveratlas',
            summary=(
                'HydroATLAS / RiverATLAS v1.0 open global river network '
                '(.gdb or regional .shp) from Figshare.'
            ),
            license_name='CC-BY-4.0',
            attribution=(
                'Linke, S., Lehner, B., et al. (2019). Scientific Data, 6, '
                '283. DOI: 10.6084/m9.figshare.9890531.v1.'
            ),
            subdir='riveratlas',
            portal_url='https://doi.org/10.6084/m9.figshare.9890531.v1',
        ),
        'merit-basins': DatasetInfo(
            name='merit-basins',
            summary=(
                'MERIT-Basins vector river reaches (riv_pfaf_*.shp) and unit '
                'catchments (cat_pfaf_*.shp) via ReachHydro or local archive.'
            ),
            license_name='CC-BY-NC-SA 4.0',
            attribution=(
                'Lin, P., Pan, M., Beck, H. E., et al. (2019). Water '
                f'Resources Research, 55(8). Portal: {_MERIT_BASINS_PORTAL_URL}'
            ),
            subdir='merit_basins',
            portal_only_without_override=True,
            portal_url=_MERIT_BASINS_PORTAL_URL,
        ),
        'geoglows-v2': DatasetInfo(
            name='geoglows-v2',
            summary=(
                'GEOGLOWS v2 TDX-Hydro global simplified river streams (.gpkg) '
                'and model lookup table (.parquet) from AWS Open Data.'
            ),
            license_name='CC-BY-4.0',
            attribution=(
                'GEOGLOWS v2 Global Hydrological Model (AWS Open Data '
                's3://geoglows-v2, CC-BY-4.0).'
            ),
            subdir='geoglows_v2',
            portal_url='https://registry.opendata.aws/geoglows-v2/',
        ),
        'glofas-v4': DatasetInfo(
            name='glofas-v4',
            summary=(
                'Copernicus GloFAS v4 LISFLOOD static routing grids '
                '(upArea_repaired.nc, ldd_repaired.nc) via JRC portal, '
                '--base-url, or --from-archive.'
            ),
            license_name='CC-BY-4.0 (Copernicus CEMS / EC-JRC)',
            attribution=(
                'Contains Copernicus Emergency Management Service (CEMS) '
                'GloFAS information; neither the European Commission nor '
                'ECMWF is responsible for any use made of the data.'
            ),
            subdir='glofas_v4',
            portal_only_without_override=True,
            portal_url=_GLOFAS_JRC_PORTAL_URL,
        ),
    }
)


def _assert_no_symlinks(path: Path, *, label: str) -> Path:
    """Reject symlink components in `path` without following them."""
    expanded = Path(path).expanduser()
    if not expanded.is_absolute():
        expanded = Path.cwd() / expanded
    current = Path(expanded.anchor)
    for part in expanded.parts[1:]:
        if part == '..':
            raise ValueError(f'{label} must not contain ".." segments: {path}')
        current = current / part
        if current.is_symlink():
            raise ValueError(f'{label} traverses a symlink: {current}')
    return expanded


def validate_output_directory(output_dir: Path) -> Path:
    """Validate that `output_dir` is a safe non-root, non-system path."""
    checked = _assert_no_symlinks(output_dir, label='output_dir')
    resolved = checked.resolve()
    forbidden = {
        Path(resolved.anchor).resolve(),
        Path.home().resolve(),
        Path(tempfile.gettempdir()).resolve(),
        Path.cwd().resolve(),
    }
    if resolved in forbidden:
        raise ValueError(
            f'Refusing unsafe root directory as --output-dir: {resolved}'
        )
    if os.name == 'posix':
        if resolved == Path('/usr'):
            raise ValueError(
                f'Refusing system path as --output-dir: {resolved}'
            )
        for sys_root in _POSIX_SYSTEM_ROOTS:
            if resolved == sys_root or sys_root in resolved.parents:
                raise ValueError(
                    f'Refusing system path as --output-dir: {resolved}'
                )
    return resolved


def _is_non_public_ip(
    ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address,
) -> bool:
    """Return True if an IP address is loopback, private, link-local, etc."""
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped:
        ip_obj = ip_obj.ipv4_mapped
    return bool(
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def _validate_resolved_host(host: str, port: int) -> None:
    """Ensure every DNS address resolved for `host` is a public IP."""
    try:
        addrinfos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ValueError(f'Could not resolve hostname {host!r}: {exc}') from exc
    if not addrinfos:
        raise ValueError(f'Hostname {host!r} resolved to no addresses.')
    for info in addrinfos:
        addr_ip = ipaddress.ip_address(info[4][0])
        if _is_non_public_ip(addr_ip):
            raise ValueError(
                f'Refusing URL whose host {host!r} resolves to non-public IP '
                f'{addr_ip}.'
            )


def validate_public_https_url(url: str) -> str:
    """Validate that `url` uses HTTPS and resolves only to public IPs."""
    cleaned = url.strip()
    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme.lower() != 'https':
        raise ValueError(f'Only https:// URLs are permitted, got: {cleaned!r}')
    if not parsed.hostname or parsed.username or parsed.password:
        raise ValueError(f'Invalid or credentialed URL: {cleaned!r}')
    host = parsed.hostname.lower()
    if host in {'localhost', 'localhost.localdomain'} or host.endswith(
        '.local'
    ):
        raise ValueError(f'Refusing local hostname in URL: {host!r}')
    try:
        ip_literal = ipaddress.ip_address(host)
    except ValueError:
        _validate_resolved_host(host, parsed.port or 443)
        return cleaned
    if _is_non_public_ip(ip_literal):
        raise ValueError(f'Refusing non-public IP in URL: {host!r}')
    return cleaned


def _parse_regions(
    raw_regions: Sequence[str] | None,
    *,
    allowed: Sequence[str],
    default: Sequence[str],
) -> tuple[str, ...]:
    """Normalize and validate comma-separated or repeated region codes."""
    if not raw_regions:
        return tuple(default)
    parsed: list[str] = []
    allowed_set = set(allowed)
    for item in raw_regions:
        for tok in item.split(','):
            code = tok.strip().lower()
            if not code:
                continue
            if code == 'all':
                return tuple(allowed)
            if code not in allowed_set:
                raise ValueError(
                    f'Unknown region code {code!r}; expected one of '
                    f'{", ".join(allowed)} or "all".'
                )
            if code not in parsed:
                parsed.append(code)
    if not parsed:
        return tuple(default)
    return tuple(parsed)


def _build_hydrosheds_specs(
    dataset: str,
    regions: Sequence[str] | None,
) -> list[DownloadSpec]:
    """Build HydroSHEDS v1 download specs for 3s, overview, or HydroRIVERS."""
    if dataset == 'hydrosheds-overviews':
        return [
            DownloadSpec(
                filename=f'hyd_glo_{layer}_{res}.zip',
                url=(
                    f'{_HYDROSHEDS_DATA_BASE}/hydrosheds-v1-{layer}/'
                    f'hyd_glo_{layer}_{res}.zip'
                ),
            )
            for layer in ('dem', 'dir')
            for res in ('30s', '15s')
        ]
    if dataset == 'hydrorivers':
        if not regions:
            return [
                DownloadSpec(
                    filename='HydroRIVERS_v10_shp.zip',
                    url=(
                        f'{_HYDROSHEDS_DATA_BASE}/HydroRIVERS/'
                        'HydroRIVERS_v10_shp.zip'
                    ),
                )
            ]
        selected = _parse_regions(
            regions,
            allowed=HYDRORIVERS_REGIONS,
            default=HYDRORIVERS_REGIONS,
        )
        return [
            DownloadSpec(
                filename=f'HydroRIVERS_v10_{reg}_shp.zip',
                url=(
                    f'{_HYDROSHEDS_DATA_BASE}/HydroRIVERS/'
                    f'HydroRIVERS_v10_{reg}_shp.zip'
                ),
            )
            for reg in selected
        ]
    layer = dataset.split('-')[1]
    selected = _parse_regions(
        regions,
        allowed=HYDROSHEDS_3S_REGIONS,
        default=HYDROSHEDS_3S_REGIONS,
    )
    return [
        DownloadSpec(
            filename=f'{reg}_{layer}_3s.zip',
            url=(
                f'{_HYDROSHEDS_DATA_BASE}/hydrosheds-v1-{layer}/'
                f'{reg}_{layer}_3s.zip'
            ),
        )
        for reg in selected
    ]


def build_download_specs(
    dataset: str,
    *,
    regions: Sequence[str] | None = None,
    riveratlas_format: str = 'gdb',
    url_override: str | None = None,
    base_url_override: str | None = None,
) -> list[DownloadSpec]:
    """Build verified upstream download specifications for `dataset`."""
    if dataset not in DATASET_CATALOG:
        raise ValueError(
            f'Unknown dataset {dataset!r}. Run with --list to see choices.'
        )
    if url_override:
        clean_url = url_override.strip()
        filename = (
            Path(urllib.parse.urlsplit(clean_url).path).name or f'{dataset}.zip'
        )
        return [DownloadSpec(filename=filename, url=clean_url)]
    if DATASET_CATALOG[dataset].requires_hydrosheds_license:
        return _build_hydrosheds_specs(dataset, regions)
    if dataset == 'riveratlas':
        fmt = riveratlas_format.strip().lower()
        if fmt not in _RIVERATLAS_FIGSHARE_URLS:
            raise ValueError(
                f'Unsupported --format {riveratlas_format!r} for riveratlas; '
                'choose "gdb" or "shp".'
            )
        fname, url = _RIVERATLAS_FIGSHARE_URLS[fmt]
        return [DownloadSpec(filename=fname, url=url)]
    if dataset == 'geoglows-v2':
        return [
            DownloadSpec(filename=fname, url=url)
            for fname, url in _GEOGLOWS_V2_FILES
        ]
    if dataset == 'glofas-v4' and base_url_override:
        base = base_url_override.strip().rstrip('/')
        return [
            DownloadSpec(filename=fname, url=f'{base}/{fname}')
            for fname in _GLOFAS_V4_FILES
        ]
    return []


def _open_validated_stream(url: str) -> requests.Response:
    """Open an HTTPS stream, re-validating every redirect hop against SSRF."""
    current = validate_public_https_url(url)
    for _ in range(_MAX_REDIRECTS + 1):
        resp = requests.get(
            current,
            headers={'User-Agent': _USER_AGENT},
            stream=True,
            allow_redirects=False,
            timeout=(_CONNECT_TIMEOUT_S, _READ_TIMEOUT_S),
        )
        if resp.is_redirect or resp.is_permanent_redirect:
            location = resp.headers.get('Location')
            resp.close()
            if not location:
                raise OSError(
                    f'Redirect without Location header from {current}'
                )
            current = validate_public_https_url(
                urllib.parse.urljoin(current, location)
            )
            continue
        resp.raise_for_status()
        return resp
    raise OSError(f'Exceeded {_MAX_REDIRECTS} redirects while fetching {url}')


def download_file_atomic(
    url: str,
    dest_path: Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Stream `url` to a `.part` file and atomically replace `dest_path`."""
    checked_dest = _assert_no_symlinks(dest_path, label='destination file')
    if checked_dest.exists() and not overwrite:
        logger.info('Skipping existing file: %s', checked_dest)
        return checked_dest
    checked_dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = checked_dest.with_name(f'.{checked_dest.name}.part')
    try:
        with _open_validated_stream(url) as resp, tmp_path.open('wb') as fh:
            for chunk in resp.iter_content(chunk_size=_STREAM_CHUNK_BYTES):
                if chunk:
                    fh.write(chunk)
        tmp_path.replace(checked_dest)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    logger.info('Downloaded %s', checked_dest)
    return checked_dest


def _validate_zip_member_target(
    info: zipfile.ZipInfo,
    resolved_dest: Path,
) -> Path:
    """Validate one zip member against symlink and path-traversal attacks."""
    mode = (info.external_attr >> 16) & 0o170000
    if stat.S_ISLNK(mode):
        raise ValueError(
            f'Refusing symlink member in zip archive: {info.filename!r}'
        )
    member_path = Path(info.filename)
    if member_path.is_absolute() or '..' in member_path.parts:
        raise ValueError(
            f'Refusing unsafe path traversal member in zip: {info.filename!r}'
        )
    if member_path.drive:
        raise ValueError(
            f'Refusing drive-qualified zip member: {info.filename!r}'
        )
    target = (resolved_dest / member_path).resolve()
    if target != resolved_dest and resolved_dest not in target.parents:
        raise ValueError(
            f'Zip member escapes destination dir: {info.filename!r}'
        )
    return target


def safe_extract_zip(
    zip_path: Path,
    dest_dir: Path,
    *,
    max_extract_bytes: int = int(_DEFAULT_MAX_EXTRACT_GB * _BYTES_PER_GIB),
) -> list[Path]:
    """Extract a ZIP archive while blocking ZipSlip, symlinks, and ZipBombs."""
    checked_zip = _assert_no_symlinks(zip_path, label='zip archive')
    checked_dest = _assert_no_symlinks(dest_dir, label='extract directory')
    resolved_dest = checked_dest.resolve()
    resolved_dest.mkdir(parents=True, exist_ok=True)

    extracted: list[Path] = []
    total_written = 0
    with zipfile.ZipFile(checked_zip, 'r') as zf:
        for info in zf.infolist():
            target = _validate_zip_member_target(info, resolved_dest)
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if total_written + info.file_size > max_extract_bytes:
                raise ValueError(
                    f'Archive uncompressed size exceeds limit '
                    f'({max_extract_bytes} bytes).'
                )
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, 'r') as src, target.open('wb') as dst:
                while buf := src.read(_STREAM_CHUNK_BYTES):
                    total_written += len(buf)
                    if total_written > max_extract_bytes:
                        dst.close()
                        target.unlink(missing_ok=True)
                        raise ValueError(
                            f'Archive uncompressed stream exceeds limit '
                            f'({max_extract_bytes} bytes).'
                        )
                    dst.write(buf)
            extracted.append(target)
    return extracted


def _copy_local_dir(source_dir: Path, target_dir: Path) -> None:
    """Copy files from `source_dir` into `target_dir`, rejecting symlinks."""
    for src_file in sorted(source_dir.rglob('*')):
        if src_file.is_symlink():
            raise ValueError(f'Refusing symlink in archive dir: {src_file}')
        if src_file.is_file():
            dest = target_dir / src_file.relative_to(source_dir)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, dest)


def _validate_installed_files(dataset: str, target_dir: Path) -> list[Path]:
    """Validate expected dataset files are present under `target_dir`."""
    if dataset == 'merit-basins':
        found = sorted(target_dir.rglob('riv_pfaf_*.shp')) + sorted(
            target_dir.rglob('cat_pfaf_*.shp')
        )
        if not found:
            raise ValueError(
                'Installed MERIT-Basins archive contains neither '
                f'riv_pfaf_*.shp nor cat_pfaf_*.shp under {target_dir}.'
            )
        return found
    if dataset == 'glofas-v4':
        found_nc: list[Path] = []
        for req_name in _GLOFAS_V4_FILES:
            matches = sorted(target_dir.rglob(req_name))
            if not matches:
                raise ValueError(
                    f'Missing required GloFAS v4 grid {req_name!r} under '
                    f'{target_dir}.'
                )
            found_nc.append(matches[0])
        return found_nc
    return sorted(p for p in target_dir.rglob('*') if p.is_file())


def _install_local_archive(
    dataset: str,
    source_path: Path,
    target_dir: Path,
    *,
    max_extract_bytes: int,
) -> list[Path]:
    """Install and validate a user-downloaded archive or directory."""
    checked_src = _assert_no_symlinks(source_path, label='--from-archive')
    if not checked_src.exists():
        raise FileNotFoundError(
            f'--from-archive path does not exist: {checked_src}'
        )
    target_dir.mkdir(parents=True, exist_ok=True)
    if checked_src.is_file() and checked_src.suffix.lower() == '.zip':
        safe_extract_zip(
            checked_src, target_dir, max_extract_bytes=max_extract_bytes
        )
    elif checked_src.is_dir():
        _copy_local_dir(checked_src, target_dir)
    else:
        raise ValueError(
            f'--from-archive must be a .zip file or directory: {checked_src}'
        )
    return _validate_installed_files(dataset, target_dir)


def _print_catalog(stream: object = None) -> None:
    """Write a human-readable catalog of supported upstream datasets."""
    out = stream if stream is not None else sys.stdout
    out.write('Supported upstream datasets for download-hydrography:\n\n')
    for info in DATASET_CATALOG.values():
        flag_note = (
            ' [requires --accept-hydrosheds-license]'
            if info.requires_hydrosheds_license
            else ''
        )
        out.write(f'  {info.name}{flag_note}\n')
        out.write(f'    Description : {info.summary}\n')
        out.write(f'    License     : {info.license_name}\n')
        out.write(f'    Subdirectory: <output-dir>/{info.subdir}\n')
        if info.portal_url:
            out.write(f'    Source      : {info.portal_url}\n')
        out.write('\n')


def _print_portal_instructions(info: DatasetInfo, target_dir: Path) -> None:
    """Print official download instructions for portal-distributed datasets."""
    sys.stdout.write(
        f'\nDataset: {info.name}\n'
        f'License: {info.license_name}\n'
        f'Attribution: {info.attribution}\n'
        f'Official portal: {info.portal_url}\n'
        f'Target directory: {target_dir}\n\n'
    )
    if info.name == 'merit-basins':
        sys.stdout.write(
            'MERIT-Basins is distributed by ReachHydro via Google Drive, '
            'Globus, and TPDC.\n'
            '1. Download the pfaf_level_01 or pfaf_level_02 river '
            '(riv_pfaf_*.shp) and catchment\n'
            '   (cat_pfaf_*.shp) archives from the ReachHydro portal above.\n'
            '2. Install and validate them locally with:\n'
            '     download-hydrography --dataset merit-basins '
            f'--output-dir "{target_dir.parent}" '
            '--from-archive /path/to/merit_basins.zip\n'
        )
    elif info.name == 'glofas-v4':
        sys.stdout.write(
            'Download upArea_repaired.nc and ldd_repaired.nc from the '
            'Copernicus CEMS / EC-JRC\n'
            'LISFLOOD static maps portal above, then install them with:\n'
            '  download-hydrography --dataset glofas-v4 '
            f'--output-dir "{target_dir.parent}" '
            '--from-archive /path/to/glofas_v4_dir\n'
            'Or pass --base-url https://<mirror>/glofas_v4 to download '
            'directly.\n'
        )


def run_download(  # noqa: PLR0913 - flat explicit CLI entrypoint API
    *,
    dataset: str,
    output_dir: Path,
    regions: Sequence[str] | None = None,
    riveratlas_format: str = 'gdb',
    accept_hydrosheds_license: bool = False,
    from_archive: Path | None = None,
    url_override: str | None = None,
    base_url_override: str | None = None,
    extract: bool = True,
    overwrite: bool = False,
    dry_run: bool = False,
    max_extract_gb: float = _DEFAULT_MAX_EXTRACT_GB,
) -> list[Path]:
    """Validate license/paths and execute upstream download or install."""
    if dataset not in DATASET_CATALOG:
        raise ValueError(
            f'Unknown dataset {dataset!r}. Run with --list to see choices.'
        )
    if max_extract_gb <= 0:
        raise ValueError('--max-extract-gb must be positive.')

    info = DATASET_CATALOG[dataset]
    if info.requires_hydrosheds_license and not accept_hydrosheds_license:
        raise PermissionError(
            f'Dataset {dataset!r} is governed by the HydroSHEDS License '
            f'Agreement ({HYDROSHEDS_LICENSE_URL}). Re-run with '
            '--accept-hydrosheds-license after reviewing the terms.'
        )

    safe_root = validate_output_directory(output_dir)
    target_dir = safe_root / info.subdir
    max_bytes = int(max_extract_gb * _BYTES_PER_GIB)

    logger.info(
        'Dataset %s | License: %s | Attribution: %s',
        info.name,
        info.license_name,
        info.attribution,
    )

    if from_archive is not None:
        if dry_run:
            sys.stdout.write(
                f'[dry-run] Would install {from_archive} -> {target_dir}\n'
            )
            return [target_dir]
        return _install_local_archive(
            dataset, from_archive, target_dir, max_extract_bytes=max_bytes
        )

    specs = build_download_specs(
        dataset,
        regions=regions,
        riveratlas_format=riveratlas_format,
        url_override=url_override,
        base_url_override=base_url_override,
    )
    if not specs and info.portal_only_without_override:
        _print_portal_instructions(info, target_dir)
        return []

    outputs: list[Path] = []
    for spec in specs:
        dest = target_dir / spec.filename
        if dry_run:
            sys.stdout.write(f'[dry-run] {spec.url} -> {dest}\n')
            outputs.append(dest)
            continue
        downloaded = download_file_atomic(spec.url, dest, overwrite=overwrite)
        outputs.append(downloaded)
        if extract and downloaded.suffix.lower() == '.zip':
            safe_extract_zip(
                downloaded, target_dir, max_extract_bytes=max_bytes
            )
    return outputs


def _build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for ``download-hydrography``."""
    parser = argparse.ArgumentParser(
        description=(
            'Download third-party hydrography and MaaS static datasets '
            'directly from their official upstream providers.'
        ),
    )
    parser.add_argument(
        '--list',
        action='store_true',
        help='List all supported datasets, licenses, and sources, then exit.',
    )
    parser.add_argument(
        '--dataset',
        choices=tuple(DATASET_CATALOG.keys()),
        help='Dataset identifier to download or install.',
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=None,
        help='Explicit safe root directory where dataset subfolder is written.',
    )
    parser.add_argument(
        '--regions',
        nargs='+',
        default=None,
        help=(
            'Continental region codes (e.g. na eu, or "all") for HydroSHEDS '
            '3s and regional HydroRIVERS downloads.'
        ),
    )
    parser.add_argument(
        '--format',
        dest='riveratlas_format',
        choices=('gdb', 'shp'),
        default='gdb',
        help='Archive format for --dataset riveratlas (default: gdb).',
    )
    parser.add_argument(
        '--accept-hydrosheds-license',
        action='store_true',
        help=(
            'Confirm acceptance of the HydroSHEDS License Agreement '
            f'({HYDROSHEDS_LICENSE_URL}). Required for HydroSHEDS v1 datasets.'
        ),
    )
    parser.add_argument(
        '--from-archive',
        type=Path,
        default=None,
        help=(
            'Install and validate a locally downloaded .zip or directory '
            '(useful for merit-basins and glofas-v4).'
        ),
    )
    parser.add_argument(
        '--url',
        type=str,
        default=None,
        help='Optional explicit https:// URL override for single-file fetch.',
    )
    parser.add_argument(
        '--base-url',
        type=str,
        default=None,
        help=(
            'Optional explicit https:// base URL for multi-file datasets '
            '(e.g. glofas-v4 mirror hosting upArea_repaired.nc & '
            'ldd_repaired.nc).'
        ),
    )
    parser.add_argument(
        '--no-extract',
        action='store_true',
        help='Keep downloaded .zip archives without extracting them.',
    )
    parser.add_argument(
        '--overwrite',
        action='store_true',
        help='Re-download files even if they already exist on disk.',
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Print upstream URLs and target paths without downloading.',
    )
    parser.add_argument(
        '--max-extract-gb',
        type=float,
        default=_DEFAULT_MAX_EXTRACT_GB,
        help=(
            'Safety cap on uncompressed archive size in GiB '
            f'(default: {_DEFAULT_MAX_EXTRACT_GB}).'
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for ``download-hydrography``."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(levelname)s %(name)s: %(message)s',
    )
    args = _build_parser().parse_args(argv)
    if args.list:
        _print_catalog()
        return _EXIT_OK
    if not args.dataset:
        sys.stderr.write(
            'Error: --dataset is required (or pass --list to view options).\n'
        )
        return _EXIT_USAGE_ERROR
    if args.output_dir is None:
        sys.stderr.write('Error: --output-dir is required.\n')
        return _EXIT_USAGE_ERROR
    try:
        run_download(
            dataset=args.dataset,
            output_dir=args.output_dir,
            regions=args.regions,
            riveratlas_format=args.riveratlas_format,
            accept_hydrosheds_license=args.accept_hydrosheds_license,
            from_archive=args.from_archive,
            url_override=args.url,
            base_url_override=args.base_url,
            extract=not args.no_extract,
            overwrite=args.overwrite,
            dry_run=args.dry_run,
            max_extract_gb=args.max_extract_gb,
        )
    except (PermissionError, ValueError, TypeError) as exc:
        sys.stderr.write(f'Error: {exc}\n')
        return _EXIT_USAGE_ERROR
    except (OSError, requests.RequestException) as exc:
        sys.stderr.write(f'Error: {exc}\n')
        return _EXIT_IO_ERROR
    return _EXIT_OK


if __name__ == '__main__':
    raise SystemExit(main())
