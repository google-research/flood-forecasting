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
import contextlib
import logging
import math
import os
import stat
import sys
import tempfile
import urllib.parse
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, override

import requests
from requests.adapters import HTTPAdapter

from openhydronet.utils.file_paths import (
    WINDOWS_RESERVED_NAMES,
    atomic_replace_file,
    atomic_write_path,
    validate_safe_path_segment,
)
from openhydronet.utils.safety import (
    assert_no_symlink_components,
    is_link_or_junction,
    open_nofollow_regular_fd,
    resolve_public_https_ips,
    validate_safe_directory,
)
from openhydronet.utils.safety import (
    validate_public_https_url as _validate_public_https_url,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

__all__ = [
    'DATASET_CATALOG',
    'HYDRORIVERS_REGIONS',
    'HYDROSHEDS_3S_REGIONS',
    'HYDROSHEDS_LICENSE_URL',
    'DatasetInfo',
    'DownloadSpec',
    'LicenseRequiredError',
    'build_download_specs',
    'download_file_atomic',
    'main',
    'run_download',
    'safe_extract_zip',
    'validate_output_directory',
    'validate_public_https_url',
]

logger = logging.getLogger(__name__)

_EXIT_OK: Final[int] = 0
_EXIT_IO_ERROR: Final[int] = 1
_EXIT_USAGE_ERROR: Final[int] = 2

_CONNECT_TIMEOUT_S: Final[float] = 15.0
_READ_TIMEOUT_S: Final[float] = 120.0
_STREAM_CHUNK_BYTES: Final[int] = 1024 * 1024
_MAX_REDIRECTS: Final[int] = 5
_MAX_ARCHIVE_MEMBERS: Final[int] = 100_000
_DEFAULT_MAX_EXTRACT_GB: Final[float] = 64.0
_BYTES_PER_GIB: Final[int] = 1024**3
_USER_AGENT: Final[str] = 'OpenHydroNet-Hydrography-Downloader/1.0'
_REDIRECT_STATUSES: Final[frozenset[int]] = frozenset({301, 302, 303, 307, 308})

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
_HYDROSHEDS_CORE_PORTAL: Final[str] = (
    'https://www.hydrosheds.org/hydrosheds-core-downloads'
)
_HYDROSHEDS_V1_LICENSE: Final[str] = (
    'HydroSHEDS License Agreement (non-redistributable)'
)
_HYDROSHEDS_V1_ATTRIBUTION: Final[str] = (
    'Lehner, B., Verdin, K., & Jarvis, A. (2008). Eos, 89(10). '
    f'Terms: {HYDROSHEDS_LICENSE_URL}'
)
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


class LicenseRequiredError(ValueError):
    """Raised when a restricted dataset is requested without license opt-in."""


@dataclass(frozen=True, slots=True)
class DownloadSpec:
    """Single upstream file download specification."""

    filename: str
    url: str


@dataclass(frozen=True, slots=True)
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
    portal_instructions: str = ''
    regions: tuple[str, ...] = ()
    formats: tuple[str, ...] = ()


def _hydrosheds_v1_info(
    name: str,
    summary: str,
    subdir: str,
    *,
    regions: tuple[str, ...] = HYDROSHEDS_3S_REGIONS,
) -> DatasetInfo:
    """Construct a HydroSHEDS v1 core catalog entry."""
    return DatasetInfo(
        name=name,
        summary=summary,
        license_name=_HYDROSHEDS_V1_LICENSE,
        attribution=_HYDROSHEDS_V1_ATTRIBUTION,
        subdir=subdir,
        requires_hydrosheds_license=True,
        portal_url=_HYDROSHEDS_CORE_PORTAL,
        regions=regions,
    )


_CATALOG_ENTRIES: Final[tuple[DatasetInfo, ...]] = (
    _hydrosheds_v1_info(
        'hydrosheds-dir-3s',
        'HydroSHEDS v1 3-arcsecond (~90 m) continental D8 flow-direction '
        'grids (input to slice-continental-dems).',
        'hydrosheds_dir_3s',
    ),
    _hydrosheds_v1_info(
        'hydrosheds-dem-3s',
        'HydroSHEDS v1 3-arcsecond (~90 m) continental void-filled DEM grids.',
        'hydrosheds_dem_3s',
    ),
    _hydrosheds_v1_info(
        'hydrosheds-con-3s',
        'HydroSHEDS v1 3-arcsecond (~90 m) continental hydrologically '
        'conditioned DEM grids.',
        'hydrosheds_con_3s',
    ),
    _hydrosheds_v1_info(
        'hydrosheds-overviews',
        'HydroSHEDS v1 global 30s and 15s DEM and flow-direction overview '
        'rasters.',
        'hydrosheds_overviews',
        regions=(),
    ),
    DatasetInfo(
        name='hydrorivers',
        summary=(
            'HydroRIVERS v1.0 global or continental river reach shapefiles '
            '(prefer CC-BY-4.0 riveratlas when redistributing).'
        ),
        license_name=_HYDROSHEDS_V1_LICENSE,
        attribution=(
            'Lehner, B., & Grill, G. (2013). Hydrological Processes, '
            f'27(15), 2171-2186. Terms: {HYDROSHEDS_LICENSE_URL}'
        ),
        subdir='HydroRIVERS_v10_shp',
        requires_hydrosheds_license=True,
        portal_url='https://www.hydrosheds.org/products/hydrorivers',
        regions=HYDRORIVERS_REGIONS,
    ),
    DatasetInfo(
        name='riveratlas',
        summary=(
            'HydroATLAS / RiverATLAS v1.0 open global river network '
            '(.gdb or regional .shp) from Figshare.'
        ),
        license_name='CC-BY-4.0',
        attribution=(
            'Linke, S., Lehner, B., et al. (2019). Scientific Data, 6, 283. '
            'DOI: 10.6084/m9.figshare.9890531.v1.'
        ),
        subdir='riveratlas',
        portal_url='https://doi.org/10.6084/m9.figshare.9890531.v1',
        formats=('gdb', 'shp'),
    ),
    DatasetInfo(
        name='merit-basins',
        summary=(
            'MERIT-Basins vector river reaches (riv_pfaf_*.shp) and unit '
            'catchments (cat_pfaf_*.shp) via ReachHydro or local archive.'
        ),
        license_name='CC-BY-NC-SA 4.0 (Non-Commercial)',
        attribution=(
            'Lin, P., Pan, M., Beck, H. E., et al. (2019). Water Resources '
            f'Research, 55(8). Portal: {_MERIT_BASINS_PORTAL_URL}'
        ),
        subdir='merit_basins',
        portal_only_without_override=True,
        portal_url=_MERIT_BASINS_PORTAL_URL,
        portal_instructions=(
            'MERIT-Basins is distributed by ReachHydro via Google Drive, '
            'Globus, and TPDC (National Tibetan Plateau Data Center).\n'
            '1. Download the pfaf_level_01 or pfaf_level_02 river '
            '(riv_pfaf_*.shp) and catchment\n'
            '   (cat_pfaf_*.shp) archives from the ReachHydro portal above.\n'
            '2. Install and validate them locally (--from-archive accepts a '
            '.zip file or an extracted directory):\n'
            '     download-hydrography --dataset merit-basins '
            '--output-dir "{output_dir}" '
            '--from-archive /path/to/merit_basins.zip\n'
        ),
    ),
    DatasetInfo(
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
    DatasetInfo(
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
        portal_instructions=(
            'Download upArea_repaired.nc and ldd_repaired.nc from the '
            'Copernicus CEMS / EC-JRC\n'
            'LISFLOOD static maps portal above, then install them '
            '(--from-archive accepts a .zip file or an extracted directory):\n'
            '  download-hydrography --dataset glofas-v4 '
            '--output-dir "{output_dir}" '
            '--from-archive /path/to/glofas_v4_dir\n'
            'Or pass --base-url https://<mirror>/glofas_v4 to download '
            'directly.\n'
        ),
    ),
)

DATASET_CATALOG: Final[Mapping[str, DatasetInfo]] = MappingProxyType(
    {info.name: info for info in _CATALOG_ENTRIES}
)


def _get_dataset_info(dataset: str) -> DatasetInfo:
    """Look up a registered dataset or raise a clear ``ValueError``."""
    info = DATASET_CATALOG.get(dataset)
    if info is None:
        raise ValueError(
            f'Unknown dataset {dataset!r}. Run with --list to see choices.'
        )
    return info


def validate_output_directory(output_dir: Path) -> Path:
    """Validate that ``output_dir`` is a safe non-root, non-system path."""
    return validate_safe_directory(output_dir, label='--output-dir')


def validate_public_https_url(url: str) -> str:
    """Validate that ``url`` uses HTTPS and resolves only to public IPs."""
    return _validate_public_https_url(url, label='download URL')


def _parse_regions(
    raw_regions: Sequence[str] | None,
    *,
    allowed: Sequence[str],
) -> tuple[str, ...]:
    """Normalize and validate comma-separated or repeated region codes."""
    if raw_regions is None:
        return tuple(allowed)
    parsed: list[str] = []
    allowed_set = set(allowed)
    saw_all = False
    for item in raw_regions:
        for tok in item.split(','):
            code = tok.strip().lower()
            if not code:
                continue
            if code == 'all':
                saw_all = True
                continue
            if code not in allowed_set:
                raise ValueError(
                    f'Unknown region code {code!r}; expected one of '
                    f'{", ".join(allowed)} or "all".'
                )
            if code not in parsed:
                parsed.append(code)
    if not saw_all and not parsed:
        raise ValueError(
            f'No valid region codes provided; expected one of '
            f'{", ".join(allowed)} or "all".'
        )
    if saw_all:
        return tuple(allowed)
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
        selected = _parse_regions(regions, allowed=HYDRORIVERS_REGIONS)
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
    selected = _parse_regions(regions, allowed=HYDROSHEDS_3S_REGIONS)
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
    """Build verified upstream download specifications for ``dataset``."""
    info = _get_dataset_info(dataset)
    if url_override and base_url_override:
        raise ValueError('Cannot combine --url with --base-url.')
    if base_url_override and dataset != 'glofas-v4':
        raise ValueError(
            f'--base-url is only supported for glofas-v4, not {dataset!r}.'
        )
    if url_override:
        clean_url = url_override.strip()
        url_path = urllib.parse.urlsplit(clean_url).path
        if not url_path or url_path.endswith('/'):
            filename = f'{dataset}.zip'
        else:
            raw_name = PurePosixPath(url_path).name
            filename = validate_safe_path_segment(
                raw_name, label='URL filename'
            )
        return [DownloadSpec(filename=filename, url=clean_url)]
    if info.requires_hydrosheds_license:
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


class _PinnedHTTPSAdapter(HTTPAdapter):
    """HTTPAdapter pinning TLS connections to pre-validated IP addresses."""

    def __init__(self, *, server_hostname: str) -> None:
        self._server_hostname = server_hostname
        super().__init__(pool_connections=1, pool_maxsize=1)

    @override
    def init_poolmanager(
        self,
        connections: int,
        maxsize: int,
        block: bool = False,
        **pool_kwargs: object,
    ) -> None:
        pool_kwargs['assert_hostname'] = self._server_hostname
        pool_kwargs['server_hostname'] = self._server_hostname
        super().init_poolmanager(
            connections, maxsize, block=block, **pool_kwargs
        )


def _request_pinned_ips(
    session: requests.Session,
    parsed: urllib.parse.SplitResult,
    ips: tuple[str, ...],
    *,
    host_header: str,
) -> requests.Response:
    """Connect to the first reachable validated IP while preserving SNI."""
    last_exc: requests.ConnectionError | None = None
    headers = {
        'Accept-Encoding': 'identity',
        'Host': host_header,
        'User-Agent': _USER_AGENT,
    }
    for ip in ips:
        ip_host = f'[{ip}]' if ':' in ip else ip
        pinned_netloc = f'{ip_host}:{parsed.port}' if parsed.port else ip_host
        pinned_url = urllib.parse.urlunsplit(
            (parsed.scheme, pinned_netloc, parsed.path, parsed.query, '')
        )
        try:
            return session.get(
                pinned_url,
                headers=headers,
                stream=True,
                allow_redirects=False,
                timeout=(_CONNECT_TIMEOUT_S, _READ_TIMEOUT_S),
            )
        except requests.ConnectionError as exc:
            last_exc = exc
    if last_exc is not None:
        raise last_exc
    raise OSError(f'No validated IP addresses available for {host_header}')


@contextlib.contextmanager
def _open_validated_stream(url: str) -> Iterator[requests.Response]:
    """Open an IP-pinned HTTPS stream, re-validating every redirect hop."""
    current = url
    for _ in range(_MAX_REDIRECTS + 1):
        validated, ips = resolve_public_https_ips(current, label='download URL')
        parsed = urllib.parse.urlsplit(validated)
        host = (parsed.hostname or '').strip().rstrip('.').lower()
        session = requests.Session()
        session.trust_env = False
        session.mount('https://', _PinnedHTTPSAdapter(server_hostname=host))
        resp: requests.Response | None = None
        try:
            resp = _request_pinned_ips(
                session, parsed, ips, host_header=parsed.netloc
            )
            if resp.status_code not in _REDIRECT_STATUSES:
                resp.raise_for_status()
        except BaseException:
            if resp is not None:
                resp.close()
            session.close()
            raise
        if resp.status_code in _REDIRECT_STATUSES:
            location = resp.headers.get('Location')
            status_code = resp.status_code
            resp.close()
            session.close()
            if not location:
                raise OSError(
                    f'Redirect ({status_code}) without Location header '
                    f'from {validated}'
                )
            current = urllib.parse.urljoin(validated, location)
            continue
        try:
            yield resp
        finally:
            resp.close()
            session.close()
        return
    raise OSError(f'Exceeded {_MAX_REDIRECTS} redirects while fetching {url}')


def _parse_content_length(
    resp: requests.Response,
    *,
    url: str,
    max_download_bytes: int | None,
) -> int | None:
    """Validate optional ``Content-Length`` header against size limits."""
    raw_cl = resp.headers.get('Content-Length')
    if raw_cl is None or resp.headers.get('Content-Encoding'):
        return None
    try:
        expected_len = int(raw_cl)
    except (TypeError, ValueError) as exc:
        raise OSError(
            f'Invalid Content-Length header {raw_cl!r} from {url}'
        ) from exc
    if expected_len < 0:
        raise OSError(f'Negative Content-Length header {raw_cl!r} from {url}')
    if max_download_bytes is not None and expected_len > max_download_bytes:
        raise ValueError(
            f'Download size ({expected_len / _BYTES_PER_GIB:.1f} GiB) exceeds '
            f'limit ({max_download_bytes / _BYTES_PER_GIB:.1f} GiB). '
            'Raise --max-extract-gb if needed.'
        )
    return expected_len


def download_file_atomic(
    url: str,
    dest_path: Path,
    *,
    overwrite: bool = False,
    max_download_bytes: int | None = None,
) -> Path:
    """Stream ``url`` to a ``.part`` file and atomically replace dest_path."""
    checked_dest = assert_no_symlink_components(
        dest_path, label='destination file'
    )
    if checked_dest.is_dir():
        raise ValueError(f'Destination path is a directory: {checked_dest}')
    if checked_dest.exists() and not overwrite:
        logger.info(
            'Skipping existing file: %s (pass --overwrite to re-download)',
            checked_dest,
        )
        return checked_dest
    logger.info('Downloading %s -> %s ...', url, checked_dest)
    with (
        _open_validated_stream(url) as resp,
        atomic_write_path(checked_dest, suffix='.part') as tmp_path,
    ):
        expected_len = _parse_content_length(
            resp, url=url, max_download_bytes=max_download_bytes
        )
        bytes_written = 0
        fd = open_nofollow_regular_fd(
            tmp_path, flags=os.O_WRONLY | os.O_TRUNC, mode=0o600
        )
        with os.fdopen(fd, 'wb') as fh:
            for chunk in resp.iter_content(chunk_size=_STREAM_CHUNK_BYTES):
                if not chunk:
                    continue
                bytes_written += len(chunk)
                if (
                    max_download_bytes is not None
                    and bytes_written > max_download_bytes
                ):
                    raise ValueError(
                        'Download stream exceeds limit '
                        f'({max_download_bytes / _BYTES_PER_GIB:.1f} GiB). '
                        'Raise --max-extract-gb if needed.'
                    )
                fh.write(chunk)
        if expected_len is not None and bytes_written != expected_len:
            raise OSError(
                f'Incomplete download for {url}: received {bytes_written} '
                f'bytes, expected {expected_len}.'
            )
        if expected_len is None and bytes_written == 0:
            raise OSError(f'Empty response body received from {url}.')
    logger.info('Downloaded %s (%d bytes)', checked_dest, bytes_written)
    return checked_dest


def _validate_zip_member_target(
    info: zipfile.ZipInfo,
    resolved_dest: Path,
) -> Path:
    """Validate one zip member against symlink, traversal, and Windows names."""
    mode = (info.external_attr >> 16) & 0o170000
    if stat.S_ISLNK(mode):
        raise ValueError(
            f'Refusing symlink member in zip archive: {info.filename!r}'
        )
    if '\x00' in info.filename or '\\' in info.filename:
        raise ValueError(
            f'Refusing unsafe path characters in zip member: {info.filename!r}'
        )
    if PureWindowsPath(info.filename).drive:
        raise ValueError(
            f'Refusing drive-qualified zip member: {info.filename!r}'
        )
    posix_member = PurePosixPath(info.filename)
    if posix_member.is_absolute() or '..' in posix_member.parts:
        raise ValueError(
            f'Refusing unsafe path traversal member in zip: {info.filename!r}'
        )
    for part in posix_member.parts:
        if part.split('.', 1)[0].lower() in WINDOWS_RESERVED_NAMES:
            raise ValueError(
                f'Refusing reserved filename in zip member: {info.filename!r}'
            )
    target = (resolved_dest / Path(*posix_member.parts)).resolve()
    if not target.is_relative_to(resolved_dest):
        raise ValueError(
            f'Zip member escapes destination dir: {info.filename!r}'
        )
    if is_link_or_junction(target):
        raise ValueError(f'Refusing to overwrite symlink target: {target}')
    return target


def safe_extract_zip(
    zip_path: Path,
    dest_dir: Path,
    *,
    max_extract_bytes: int = int(_DEFAULT_MAX_EXTRACT_GB * _BYTES_PER_GIB),
) -> list[Path]:
    """Extract a ZIP archive while blocking ZipSlip, symlinks, and ZipBombs."""
    checked_zip = assert_no_symlink_components(zip_path, label='zip archive')
    resolved_dest = assert_no_symlink_components(
        dest_dir, label='extract directory'
    )
    resolved_dest.mkdir(parents=True, exist_ok=True)
    limit_gib = max_extract_bytes / _BYTES_PER_GIB

    extracted: list[Path] = []
    total_written = 0
    with zipfile.ZipFile(checked_zip, 'r') as zf:
        infos = zf.infolist()
        if len(infos) > _MAX_ARCHIVE_MEMBERS:
            raise ValueError(
                f'Archive has {len(infos)} members, exceeding limit of '
                f'{_MAX_ARCHIVE_MEMBERS}.'
            )
        for info in infos:
            target = _validate_zip_member_target(info, resolved_dest)
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if total_written + info.file_size > max_extract_bytes:
                raise ValueError(
                    f'Archive uncompressed size exceeds limit '
                    f'({limit_gib:.1f} GiB). Raise --max-extract-gb if needed.'
                )
            target.parent.mkdir(parents=True, exist_ok=True)
            assert_no_symlink_components(target, label='extract target')
            fd = open_nofollow_regular_fd(
                target,
                flags=os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
                mode=0o600,
            )
            with zf.open(info, 'r') as src, os.fdopen(fd, 'wb') as dst:
                while buf := src.read(_STREAM_CHUNK_BYTES):
                    total_written += len(buf)
                    if total_written > max_extract_bytes:
                        dst.close()
                        target.unlink(missing_ok=True)
                        raise ValueError(
                            f'Archive uncompressed stream exceeds limit '
                            f'({limit_gib:.1f} GiB). '
                            'Raise --max-extract-gb if needed.'
                        )
                    dst.write(buf)
            extracted.append(target)
    return extracted


def _copy_local_dir(
    source_dir: Path,
    stage_dir: Path,
    *,
    max_extract_bytes: int,
) -> None:
    """Copy regular files from ``source_dir`` to ``stage_dir`` safely."""
    total_written = 0
    member_count = 0
    limit_gib = max_extract_bytes / _BYTES_PER_GIB
    for entry in sorted(source_dir.rglob('*')):
        member_count += 1
        if member_count > _MAX_ARCHIVE_MEMBERS:
            raise ValueError(
                f'Source directory exceeds maximum of {_MAX_ARCHIVE_MEMBERS} '
                'entries.'
            )
        if is_link_or_junction(entry):
            raise ValueError(f'Refusing symlink in archive dir: {entry}')
        if entry.is_dir():
            continue
        st = entry.lstat()
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f'Refusing non-regular file in archive: {entry}')
        dest = stage_dir / entry.relative_to(source_dir)
        dest.parent.mkdir(parents=True, exist_ok=True)
        src_fd = open_nofollow_regular_fd(entry, flags=os.O_RDONLY)
        dst_fd = open_nofollow_regular_fd(
            dest,
            flags=os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
            mode=0o600,
        )
        with os.fdopen(src_fd, 'rb') as src_fh, os.fdopen(dst_fd, 'wb') as dfh:
            while buf := src_fh.read(_STREAM_CHUNK_BYTES):
                total_written += len(buf)
                if total_written > max_extract_bytes:
                    raise ValueError(
                        f'Copied archive size exceeds limit '
                        f'({limit_gib:.1f} GiB). '
                        'Raise --max-extract-gb if needed.'
                    )
                dfh.write(buf)


def _flatten_glofas_stage(stage_dir: Path) -> None:
    """Move required GloFAS v4 NetCDF grids to ``stage_dir`` root."""
    matched: dict[str, Path] = {}
    for req_name in _GLOFAS_V4_FILES:
        matches = sorted(p for p in stage_dir.rglob(req_name) if p.is_file())
        if not matches:
            raise ValueError(
                f'Missing required GloFAS v4 grid {req_name!r} in archive.'
            )
        if len(matches) > 1:
            raise ValueError(
                f'Multiple matches found for GloFAS v4 grid {req_name!r}: '
                f'{[str(m.relative_to(stage_dir)) for m in matches]}'
            )
        matched[req_name] = matches[0]
    for req_name, src in matched.items():
        dst = stage_dir / req_name
        if src != dst:
            atomic_replace_file(src, dst)
    for path in sorted(stage_dir.rglob('*'), reverse=True):
        if path.parent == stage_dir and path.name in _GLOFAS_V4_FILES:
            continue
        if path.is_dir():
            with contextlib.suppress(OSError):
                path.rmdir()


def _validate_installed_files(dataset: str, stage_dir: Path) -> list[Path]:
    """Validate expected dataset files are present under ``stage_dir``."""
    all_files = sorted(p for p in stage_dir.rglob('*') if p.is_file())
    if not all_files:
        raise ValueError(
            f'Archive for {dataset!r} contained no installable files.'
        )
    if dataset == 'merit-basins':
        riv = sorted(stage_dir.rglob('riv_pfaf_*.shp'))
        cat = sorted(stage_dir.rglob('cat_pfaf_*.shp'))
        if not riv and not cat:
            raise ValueError(
                'Installed MERIT-Basins archive contains neither '
                'riv_pfaf_*.shp nor cat_pfaf_*.shp.'
            )
        if riv and not cat:
            logger.warning(
                'MERIT-Basins archive contains riv_pfaf_*.shp without '
                'cat_pfaf_*.shp; install unit catchments in a second '
                '--from-archive call if needed.'
            )
        elif cat and not riv:
            logger.warning(
                'MERIT-Basins archive contains cat_pfaf_*.shp without '
                'riv_pfaf_*.shp; install river reaches in a second '
                '--from-archive call if needed.'
            )
    elif dataset == 'glofas-v4':
        for req_name in _GLOFAS_V4_FILES:
            if not (stage_dir / req_name).is_file():
                raise ValueError(
                    f'Missing required GloFAS v4 grid {req_name!r}.'
                )
    return all_files


def _check_archive_source(source_path: Path, target_dir: Path) -> Path:
    """Validate ``--from-archive`` path and block self/nested copies."""
    checked_src = assert_no_symlink_components(
        source_path, label='--from-archive'
    )
    if not checked_src.exists():
        raise FileNotFoundError(
            f'--from-archive path does not exist: {checked_src}'
        )
    if checked_src == target_dir or target_dir.is_relative_to(checked_src):
        raise ValueError(
            f'--from-archive source ({checked_src}) must not equal or contain '
            f'target directory ({target_dir}).'
        )
    return checked_src


def _install_local_archive(
    dataset: str,
    source_path: Path,
    target_dir: Path,
    *,
    max_extract_bytes: int,
    overwrite: bool = False,
) -> list[Path]:
    """Install and validate a user-downloaded archive or directory."""
    checked_target = assert_no_symlink_components(
        target_dir, label='target directory'
    )
    checked_src = _check_archive_source(source_path, checked_target)
    checked_target.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(
        dir=checked_target.parent,
        prefix=f'.{checked_target.name}.stage.',
    ) as tmp_stage:
        stage_dir = Path(tmp_stage)
        if checked_src.is_file() and checked_src.suffix.lower() == '.zip':
            safe_extract_zip(
                checked_src, stage_dir, max_extract_bytes=max_extract_bytes
            )
        elif checked_src.is_dir():
            _copy_local_dir(
                checked_src, stage_dir, max_extract_bytes=max_extract_bytes
            )
        else:
            raise ValueError(
                f'--from-archive must be a .zip file or directory: '
                f'{checked_src}'
            )
        if dataset == 'glofas-v4':
            _flatten_glofas_stage(stage_dir)
        staged_files = _validate_installed_files(dataset, stage_dir)

        plan: list[tuple[Path, Path]] = []
        for src_file in staged_files:
            rel = src_file.relative_to(stage_dir)
            dst_file = checked_target / rel
            assert_no_symlink_components(dst_file, label='destination file')
            if dst_file.exists() and not overwrite:
                raise ValueError(
                    f'Destination file already exists: {dst_file} '
                    '(pass --overwrite to replace).'
                )
            plan.append((src_file, dst_file))

        checked_target.mkdir(parents=True, exist_ok=True)
        installed: list[Path] = []
        for src_file, dst_file in plan:
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            atomic_replace_file(src_file, dst_file)
            installed.append(dst_file)
        return installed


def _print_catalog() -> None:
    """Write a human-readable catalog of supported upstream datasets."""
    out = sys.stdout
    out.write('Supported upstream datasets for download-hydrography:\n\n')
    for info in DATASET_CATALOG.values():
        notes: list[str] = []
        if info.requires_hydrosheds_license:
            notes.append('[requires --accept-hydrosheds-license]')
        if info.portal_only_without_override:
            via = (
                '--from-archive or --base-url'
                if info.name == 'glofas-v4'
                else '--from-archive'
            )
            notes.append(f'[manual portal download; install via {via}]')
        suffix = f' {" ".join(notes)}' if notes else ''
        out.write(f'  {info.name}{suffix}\n')
        out.write(f'    Description : {info.summary}\n')
        out.write(f'    License     : {info.license_name}\n')
        out.write(f'    Subdirectory: <output-dir>/{info.subdir}\n')
        if info.regions:
            default_note = (
                'global archive'
                if info.name == 'hydrorivers'
                else 'all continents'
            )
            out.write(
                f'    Regions     : {", ".join(info.regions)} '
                f'(default: {default_note})\n'
            )
        if info.formats:
            out.write(
                f'    Formats     : {", ".join(info.formats)} '
                f'(default: {info.formats[0]})\n'
            )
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
    if info.portal_instructions:
        sys.stdout.write(
            info.portal_instructions.format(output_dir=target_dir.parent)
        )
    sys.stdout.write('No files were downloaded.\n')


def _validate_run_options(  # noqa: PLR0913 - mirrors run_download CLI options
    info: DatasetInfo,
    *,
    regions: Sequence[str] | None,
    riveratlas_format: str,
    accept_hydrosheds_license: bool,
    from_archive: Path | None,
    url_override: str | None,
    base_url_override: str | None,
    max_extract_gb: float,
) -> None:
    """Validate CLI option combinations, license opt-in, and limits."""
    if not math.isfinite(max_extract_gb) or max_extract_gb <= 0:
        raise ValueError('--max-extract-gb must be a finite positive number.')
    if from_archive is not None and (url_override or base_url_override):
        raise ValueError(
            'Cannot combine --from-archive with --url or --base-url.'
        )
    if regions and not info.regions:
        logger.warning(
            '--regions is ignored for dataset %r (no regional partitions).',
            info.name,
        )
    if riveratlas_format != 'gdb' and info.name != 'riveratlas':
        logger.warning(
            '--format %r is ignored for dataset %r (only used by riveratlas).',
            riveratlas_format,
            info.name,
        )
    if info.requires_hydrosheds_license and not accept_hydrosheds_license:
        msg = (
            f'Dataset {info.name!r} is governed by the HydroSHEDS License '
            f'Agreement ({HYDROSHEDS_LICENSE_URL}). Re-run with '
            '--accept-hydrosheds-license after reviewing the terms.'
        )
        if info.name == 'hydrorivers':
            msg += (
                ' Tip: for an open CC-BY-4.0 alternative with the same river '
                'network, use --dataset riveratlas.'
            )
        raise LicenseRequiredError(msg)


def _fetch_and_maybe_extract(
    spec: DownloadSpec,
    target_dir: Path,
    *,
    extract: bool,
    overwrite: bool,
    max_bytes: int,
) -> Path:
    """Download one spec and extract it if it is a newly fetched ZIP."""
    dest = target_dir / spec.filename
    already_existed = dest.exists()
    downloaded = download_file_atomic(
        spec.url,
        dest,
        overwrite=overwrite,
        max_download_bytes=max_bytes,
    )
    is_zip = downloaded.suffix.lower() == '.zip' or (
        not downloaded.suffix and zipfile.is_zipfile(downloaded)
    )
    if extract and is_zip:
        if already_existed and not overwrite:
            logger.info(
                'Skipping extraction for existing archive %s '
                '(pass --overwrite to re-download and re-extract)',
                downloaded,
            )
        else:
            safe_extract_zip(
                downloaded, target_dir, max_extract_bytes=max_bytes
            )
    return downloaded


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
    info = _get_dataset_info(dataset)
    _validate_run_options(
        info,
        regions=regions,
        riveratlas_format=riveratlas_format,
        accept_hydrosheds_license=accept_hydrosheds_license,
        from_archive=from_archive,
        url_override=url_override,
        base_url_override=base_url_override,
        max_extract_gb=max_extract_gb,
    )
    if dataset == 'merit-basins':
        sys.stderr.write(
            'Note: MERIT-Basins is licensed CC-BY-NC-SA 4.0 (Non-Commercial).\n'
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
        checked_src = _check_archive_source(from_archive, target_dir)
        if dry_run:
            sys.stdout.write(
                f'[dry-run] Would install {checked_src} -> {target_dir}\n'
            )
            return [target_dir]
        return _install_local_archive(
            dataset,
            checked_src,
            target_dir,
            max_extract_bytes=max_bytes,
            overwrite=overwrite,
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

    if url_override or base_url_override:
        for spec in specs:
            validate_public_https_url(spec.url)

    outputs: list[Path] = []
    for spec in specs:
        dest = target_dir / spec.filename
        if dry_run:
            sys.stdout.write(f'[dry-run] {spec.url} -> {dest}\n')
            outputs.append(dest)
            continue
        outputs.append(
            _fetch_and_maybe_extract(
                spec,
                target_dir,
                extract=extract,
                overwrite=overwrite,
                max_bytes=max_bytes,
            )
        )
    return outputs


def _build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for ``download-hydrography``."""
    parser = argparse.ArgumentParser(
        description=(
            'Download third-party hydrography and Models-as-a-Service (MaaS) '
            'static datasets directly from their official upstream providers.'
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
            'Continental region codes or "all". HydroSHEDS 3s: '
            f'{", ".join(HYDROSHEDS_3S_REGIONS)}; HydroRIVERS: '
            f'{", ".join(HYDRORIVERS_REGIONS)}.'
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
        help='Re-download or replace files even if they already exist on disk.',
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
            'Safety cap on download and uncompressed archive size in GiB '
            f'(default: {_DEFAULT_MAX_EXTRACT_GB}).'
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for ``download-hydrography``."""
    if not logging.getLogger().handlers:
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
    except (LicenseRequiredError, ValueError, TypeError) as exc:
        sys.stderr.write(f'Error: {exc}\n')
        return _EXIT_USAGE_ERROR
    except (OSError, requests.RequestException, zipfile.BadZipFile) as exc:
        sys.stderr.write(f'Error: {exc}\n')
        return _EXIT_IO_ERROR
    return _EXIT_OK


if __name__ == '__main__':
    raise SystemExit(main())
