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

"""User-run upstream downloader for hydrography and MaaS static datasets."""

from __future__ import annotations

import argparse
import contextlib
import functools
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
    from collections.abc import Iterable, Iterator, Mapping, Sequence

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

_EXIT_OK, _EXIT_IO_ERROR, _EXIT_USAGE_ERROR = 0, 1, 2
_TIMEOUT = (15.0, 120.0)
_STREAM_CHUNK_BYTES = 1024 * 1024
_MAX_REDIRECTS = 5
_MAX_ARCHIVE_MEMBERS = 100_000
_DEFAULT_MAX_EXTRACT_GB = 64.0
_BYTES_PER_GIB = 1024**3
_WRITE_NEW_FLAGS = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
_USER_AGENT = 'OpenHydroNet-Hydrography-Downloader/1.0'
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})

HYDROSHEDS_LICENSE_URL = 'https://www.hydrosheds.org/terms-of-use'
HYDROSHEDS_3S_REGIONS = ('af', 'as', 'au', 'eu', 'na', 'sa')
HYDRORIVERS_REGIONS = ('af', 'ar', 'as', 'au', 'eu', 'gr', 'na', 'sa', 'si')

_HS_BASE = 'https://data.hydrosheds.org/file'
_HS_PORTAL = 'https://www.hydrosheds.org/hydrosheds-core-downloads'
_HS_LICENSE = 'HydroSHEDS License Agreement (non-redistributable)'
_HS_ATTR = (
    'Lehner, B., Verdin, K., & Jarvis, A. (2008). Eos, 89(10). '
    f'Terms: {HYDROSHEDS_LICENSE_URL}'
)
_FIGSHARE = 'https://ndownloader.figshare.com/files'
_RIVERATLAS_FIGSHARE_URLS = MappingProxyType(
    {
        'gdb': ('RiverATLAS_Data_v10.gdb.zip', f'{_FIGSHARE}/20087321'),
        'shp': ('RiverATLAS_Data_v10_shp.zip', f'{_FIGSHARE}/20087486'),
    }
)
_GEO_S3 = 'https://geoglows-v2.s3.us-west-2.amazonaws.com'
_GEOGLOWS_V2_FILES = (
    (
        'global_streams_simplified.gpkg',
        f'{_GEO_S3}/hydrography-global/global_streams_simplified.gpkg',
    ),
    ('v2-model-table.parquet', f'{_GEO_S3}/tables/v2-model-table.parquet'),
)
_GLOFAS_V4_FILES = ('upArea_repaired.nc', 'ldd_repaired.nc')
_MERIT_PORTAL = 'https://www.reachhydro.org/home/params/merit-basins'
_GLOFAS_PORTAL = 'https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/CEMS-GLOFAS/'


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
    portal_example: str = ''
    regions: tuple[str, ...] = ()
    formats: tuple[str, ...] = ()


def _hs_info(
    name: str, summary: str, subdir: str, regions: tuple[str, ...]
) -> DatasetInfo:
    """Construct a HydroSHEDS v1 core catalog entry."""
    return DatasetInfo(
        name,
        summary,
        _HS_LICENSE,
        _HS_ATTR,
        subdir,
        requires_hydrosheds_license=True,
        portal_url=_HS_PORTAL,
        regions=regions,
    )


_CATALOG_ENTRIES = (
    *(
        _hs_info(
            f'hydrosheds-{s}', desc, f'hydrosheds_{s.replace("-", "_")}', r
        )
        for s, desc, r in (
            (
                'dir-3s',
                'HydroSHEDS v1 3s D8 flow-direction grids.',
                HYDROSHEDS_3S_REGIONS,
            ),
            (
                'dem-3s',
                'HydroSHEDS v1 3s void-filled DEM grids.',
                HYDROSHEDS_3S_REGIONS,
            ),
            (
                'con-3s',
                'HydroSHEDS v1 3s conditioned DEM grids.',
                HYDROSHEDS_3S_REGIONS,
            ),
            ('overviews', 'HydroSHEDS v1 global 30s/15s overviews.', ()),
        )
    ),
    DatasetInfo(
        'hydrorivers',
        'HydroRIVERS v1.0 reach shapefiles (prefer CC-BY-4.0 riveratlas).',
        _HS_LICENSE,
        'Lehner, B., & Grill, G. (2013). Hydrol. Process., 27(15), 2171-2186. '
        f'Terms: {HYDROSHEDS_LICENSE_URL}',
        'HydroRIVERS_v10_shp',
        requires_hydrosheds_license=True,
        portal_url='https://www.hydrosheds.org/products/hydrorivers',
        regions=HYDRORIVERS_REGIONS,
    ),
    DatasetInfo(
        'riveratlas',
        'RiverATLAS v1.0 global river network (.gdb or .shp) from Figshare.',
        'CC-BY-4.0',
        'Linke, S., Lehner, B., et al. (2019). Sci. Data, 6, 283. '
        'DOI: 10.6084/m9.figshare.9890531.v1.',
        'riveratlas',
        portal_url='https://doi.org/10.6084/m9.figshare.9890531.v1',
        formats=('gdb', 'shp'),
    ),
    DatasetInfo(
        'merit-basins',
        'MERIT-Basins rivers (riv_pfaf_*.shp) and catchments (cat_pfaf_*.shp).',
        'CC-BY-NC-SA 4.0 (Non-Commercial)',
        f'Lin, P., Pan, M., et al. (2019). WRR, 55(8). Portal: {_MERIT_PORTAL}',
        'merit_basins',
        portal_only_without_override=True,
        portal_url=_MERIT_PORTAL,
        portal_instructions=(
            'Download pfaf_level_01/02 riv_pfaf_*.shp and cat_pfaf_*.shp from '
            'the ReachHydro portal above (Drive, Globus, or TPDC).'
        ),
        portal_example='/path/to/merit_basins.zip',
    ),
    DatasetInfo(
        'geoglows-v2',
        'GEOGLOWS v2 TDX-Hydro streams (.gpkg) and model table (.parquet).',
        'CC-BY-4.0',
        'GEOGLOWS v2 (AWS Open Data s3://geoglows-v2, CC-BY-4.0).',
        'geoglows_v2',
        portal_url='https://registry.opendata.aws/geoglows-v2/',
    ),
    DatasetInfo(
        'glofas-v4',
        'Copernicus GloFAS v4 routing grids (upArea/ldd_repaired.nc).',
        'CC-BY-4.0 (Copernicus CEMS / EC-JRC)',
        'Contains Copernicus CEMS GloFAS info; EC/ECMWF bear no liability.',
        'glofas_v4',
        portal_only_without_override=True,
        portal_url=_GLOFAS_PORTAL,
        portal_instructions=(
            'Download upArea_repaired.nc and ldd_repaired.nc from the '
            'Copernicus CEMS / EC-JRC portal above (or pass --base-url).'
        ),
        portal_example='/path/to/glofas_v4_dir',
    ),
)

DATASET_CATALOG: Final[Mapping[str, DatasetInfo]] = MappingProxyType(
    {info.name: info for info in _CATALOG_ENTRIES}
)


def _get_dataset_info(dataset: str) -> DatasetInfo:
    """Look up a registered dataset or raise ``ValueError``."""
    if (info := DATASET_CATALOG.get(dataset)) is None:
        raise ValueError(f'Unknown dataset {dataset!r}. Run --list.')
    return info


def validate_output_directory(output_dir: Path) -> Path:
    """Validate that ``output_dir`` is a safe non-root, non-system path."""
    return validate_safe_directory(output_dir, label='--output-dir')


def validate_public_https_url(url: str) -> str:
    """Validate that ``url`` uses HTTPS and resolves only to public IPs."""
    return _validate_public_https_url(url, label='download URL')


def _parse_regions(
    raw_regions: Sequence[str] | None, *, allowed: Sequence[str]
) -> tuple[str, ...]:
    """Normalize and validate comma-separated or repeated region codes."""
    if raw_regions is None:
        return tuple(allowed)
    tokens = [
        t.strip().lower()
        for item in raw_regions
        for t in item.split(',')
        if t.strip()
    ]
    allowed_set = set(allowed)
    for code in tokens:
        if code != 'all' and code not in allowed_set:
            raise ValueError(
                f'Unknown region code {code!r}; expected one of '
                f'{", ".join(allowed)} or "all".'
            )
    if not tokens:
        raise ValueError(
            f'No valid region codes; expected {", ".join(allowed)} or "all".'
        )
    return tuple(allowed) if 'all' in tokens else tuple(dict.fromkeys(tokens))


def _build_hydrosheds_specs(
    dataset: str, regions: Sequence[str] | None
) -> list[DownloadSpec]:
    """Build HydroSHEDS v1 download specs for 3s, overview, or HydroRIVERS."""

    def _hs_spec(folder: str, fname: str) -> DownloadSpec:
        return DownloadSpec(fname, f'{_HS_BASE}/{folder}/{fname}')

    if dataset == 'hydrosheds-overviews':
        return [
            _hs_spec(f'hydrosheds-v1-{ly}', f'hyd_glo_{ly}_{res}.zip')
            for ly in ('dem', 'dir')
            for res in ('30s', '15s')
        ]
    if dataset == 'hydrorivers':
        if not regions:
            return [_hs_spec('HydroRIVERS', 'HydroRIVERS_v10_shp.zip')]
        return [
            _hs_spec('HydroRIVERS', f'HydroRIVERS_v10_{r}_shp.zip')
            for r in _parse_regions(regions, allowed=HYDRORIVERS_REGIONS)
        ]
    layer = dataset.split('-')[1]
    return [
        _hs_spec(f'hydrosheds-v1-{layer}', f'{r}_{layer}_3s.zip')
        for r in _parse_regions(regions, allowed=HYDROSHEDS_3S_REGIONS)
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
        clean = url_override.strip()
        upath = urllib.parse.urlsplit(clean).path
        seg = PurePosixPath(upath).name
        name = (
            f'{dataset}.zip'
            if not upath or upath.endswith('/')
            else validate_safe_path_segment(seg, label='URL filename')
        )
        return [DownloadSpec(name, clean)]
    if info.requires_hydrosheds_license:
        return _build_hydrosheds_specs(dataset, regions)
    if dataset == 'riveratlas':
        if pair := _RIVERATLAS_FIGSHARE_URLS.get(
            riveratlas_format.strip().lower()
        ):
            return [DownloadSpec(*pair)]
        raise ValueError(f'Unsupported --format {riveratlas_format!r}.')
    if dataset == 'geoglows-v2':
        return [DownloadSpec(*pair) for pair in _GEOGLOWS_V2_FILES]
    if dataset == 'glofas-v4' and base_url_override:
        base = base_url_override.strip().rstrip('/')
        return [DownloadSpec(f, f'{base}/{f}') for f in _GLOFAS_V4_FILES]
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
        super().init_poolmanager(connections, maxsize, block, **pool_kwargs)


def _request_pinned_ips(
    session: requests.Session,
    parsed: urllib.parse.SplitResult,
    ips: tuple[str, ...],
) -> requests.Response:
    """Connect to the first reachable validated IP while preserving SNI."""
    last_exc: requests.ConnectionError | None = None
    kw = {
        'headers': {
            'Accept-Encoding': 'identity',
            'Host': parsed.netloc,
            'User-Agent': _USER_AGENT,
        },
        'stream': True,
        'allow_redirects': False,
        'timeout': _TIMEOUT,
    }
    for ip in ips:
        host = f'[{ip}]' if ':' in ip else ip
        netloc = f'{host}:{parsed.port}' if parsed.port else host
        url = urllib.parse.urlunsplit(
            (parsed.scheme, netloc, parsed.path, parsed.query, '')
        )
        try:
            return session.get(url, **kw)
        except requests.ConnectionError as exc:
            last_exc = exc
    if last_exc is not None:
        raise last_exc
    raise OSError(f'No validated IP addresses available for {parsed.netloc}')


@contextlib.contextmanager
def _open_validated_stream(url: str) -> Iterator[requests.Response]:
    """Open an IP-pinned HTTPS stream, re-validating every redirect hop."""
    current = url
    for _ in range(_MAX_REDIRECTS + 1):
        validated, ips = resolve_public_https_ips(current, label='download URL')
        parsed = urllib.parse.urlsplit(validated)
        host = (parsed.hostname or '').strip().rstrip('.').lower()
        with contextlib.ExitStack() as stack:
            session = stack.enter_context(requests.Session())
            session.trust_env = False
            session.mount('https://', _PinnedHTTPSAdapter(server_hostname=host))
            resp = _request_pinned_ips(session, parsed, ips)
            stack.callback(resp.close)
            if resp.status_code in _REDIRECT_STATUSES:
                if not (loc := resp.headers.get('Location')):
                    raise OSError(
                        f'Redirect {resp.status_code} without Location header'
                    )
                current = urllib.parse.urljoin(validated, loc)
                continue
            resp.raise_for_status()
            yield resp
            return
    raise OSError(f'Exceeded {_MAX_REDIRECTS} redirects while fetching {url}')


def _check_size_limit(size: int, max_bytes: int | None, label: str) -> None:
    """Raise ``ValueError`` when ``size`` exceeds ``max_bytes``."""
    if max_bytes is not None and size > max_bytes:
        raise ValueError(
            f'{label} exceeds limit ({max_bytes / _BYTES_PER_GIB:.1f} GiB). '
            'Raise --max-extract-gb if needed.'
        )


def _write_bounded_chunks(  # noqa: PLR0913 - shared bounded O_NOFOLLOW sink
    chunks: Iterable[bytes],
    dest: Path,
    *,
    flags: int,
    max_bytes: int | None,
    prior: int = 0,
    label: str,
    unlink_on_overflow: bool = False,
) -> int:
    """Stream chunks to ``dest`` via ``O_NOFOLLOW`` enforcing ``max_bytes``."""
    written = 0
    fd = open_nofollow_regular_fd(dest, flags=flags, mode=0o600)
    with os.fdopen(fd, 'wb') as fh:
        for chunk in chunks:
            if not chunk:
                continue
            written += len(chunk)
            if max_bytes is not None and prior + written > max_bytes:
                if unlink_on_overflow:
                    fh.close()
                    dest.unlink(missing_ok=True)
                _check_size_limit(prior + written, max_bytes, label)
            fh.write(chunk)
    return written


def _parse_content_length(
    resp: requests.Response, url: str, max_bytes: int | None
) -> int | None:
    """Validate optional ``Content-Length`` header against size limits."""
    raw = resp.headers.get('Content-Length')
    if raw is None or resp.headers.get('Content-Encoding'):
        return None
    try:
        expected = int(raw)
    except (TypeError, ValueError) as exc:
        raise OSError(f'Invalid Content-Length {raw!r} from {url}') from exc
    if expected < 0:
        raise OSError(f'Negative Content-Length {raw!r} from {url}')
    _check_size_limit(expected, max_bytes, 'Download size')
    return expected


def download_file_atomic(
    url: str,
    dest_path: Path,
    *,
    overwrite: bool = False,
    max_download_bytes: int | None = None,
) -> Path:
    """Stream ``url`` to a ``.part`` file and atomically replace dest_path."""
    checked = assert_no_symlink_components(dest_path, label='destination file')
    if checked.is_dir():
        raise ValueError(f'Destination path is a directory: {checked}')
    if checked.exists() and not overwrite:
        return checked
    with (
        _open_validated_stream(url) as resp,
        atomic_write_path(checked, suffix='.part') as tmp,
    ):
        expected = _parse_content_length(resp, url, max_download_bytes)
        written = _write_bounded_chunks(
            resp.iter_content(_STREAM_CHUNK_BYTES),
            tmp,
            flags=os.O_WRONLY | os.O_TRUNC,
            max_bytes=max_download_bytes,
            label='Download stream',
        )
        if expected is not None and written != expected:
            raise OSError(f'Incomplete download: {written} != {expected}.')
        if expected is None and written == 0:
            raise OSError(f'Empty response body received from {url}.')
    logger.info('Downloaded %s (%d bytes)', checked, written)
    return checked


def _validate_zip_member_target(
    info: zipfile.ZipInfo, resolved_dest: Path
) -> Path:
    """Validate one zip member against symlink, traversal, and Windows names."""
    name, posix = info.filename, PurePosixPath(info.filename)
    bad_name = any(
        p.split('.', 1)[0].lower() in WINDOWS_RESERVED_NAMES
        for p in posix.parts
    )
    for bad, reason in (
        (stat.S_ISLNK((info.external_attr >> 16) & 0o170000), 'symlink member'),
        ('\x00' in name or '\\' in name, 'unsafe path characters'),
        (bool(PureWindowsPath(name).drive), 'drive-qualified member'),
        (posix.is_absolute() or '..' in posix.parts, 'unsafe path traversal'),
        (bad_name, 'reserved filename'),
    ):
        if bad:
            raise ValueError(f'Refusing {reason} in zip member: {name!r}')
    target = assert_no_symlink_components(
        resolved_dest / Path(*posix.parts), label='extract target'
    )
    if not target.is_relative_to(resolved_dest):
        raise ValueError(f'Zip member escapes destination dir: {name!r}')
    return target


def safe_extract_zip(
    zip_path: Path,
    dest_dir: Path,
    *,
    max_extract_bytes: int = int(_DEFAULT_MAX_EXTRACT_GB * _BYTES_PER_GIB),
) -> list[Path]:
    """Extract a ZIP archive while blocking ZipSlip, symlinks, and ZipBombs."""
    checked_zip = assert_no_symlink_components(zip_path, label='zip archive')
    dest = assert_no_symlink_components(dest_dir, label='extract directory')
    dest.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    total = 0
    with zipfile.ZipFile(checked_zip, 'r') as zf:
        infos = zf.infolist()
        if len(infos) > _MAX_ARCHIVE_MEMBERS:
            raise ValueError(
                f'Archive has {len(infos)} members, exceeding limit of '
                f'{_MAX_ARCHIVE_MEMBERS}.'
            )
        for info in infos:
            target = _validate_zip_member_target(info, dest)
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            _check_size_limit(
                total + info.file_size, max_extract_bytes, 'Archive'
            )
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, 'r') as src:
                it = iter(functools.partial(src.read, _STREAM_CHUNK_BYTES), b'')
                total += _write_bounded_chunks(
                    it,
                    target,
                    flags=_WRITE_NEW_FLAGS,
                    max_bytes=max_extract_bytes,
                    prior=total,
                    label='Archive stream',
                    unlink_on_overflow=True,
                )
            extracted.append(target)
    return extracted


def _copy_local_dir(src_dir: Path, stage_dir: Path, max_bytes: int) -> None:
    """Copy regular files from ``src_dir`` to ``stage_dir`` safely."""
    total = 0
    for count, entry in enumerate(sorted(src_dir.rglob('*')), start=1):
        if count > _MAX_ARCHIVE_MEMBERS:
            raise ValueError(
                f'Source directory exceeds {_MAX_ARCHIVE_MEMBERS} entries.'
            )
        if is_link_or_junction(entry):
            raise ValueError(f'Refusing symlink in archive dir: {entry}')
        if entry.is_dir():
            continue
        if not stat.S_ISREG(entry.lstat().st_mode):
            raise ValueError(f'Refusing non-regular file in archive: {entry}')
        dest = stage_dir / entry.relative_to(src_dir)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with os.fdopen(
            open_nofollow_regular_fd(entry, flags=os.O_RDONLY), 'rb'
        ) as fh:
            it = iter(functools.partial(fh.read, _STREAM_CHUNK_BYTES), b'')
            total += _write_bounded_chunks(
                it,
                dest,
                flags=_WRITE_NEW_FLAGS,
                max_bytes=max_bytes,
                prior=total,
                label='Copied archive size',
            )


def _flatten_glofas_stage(stage_dir: Path) -> None:
    """Move required GloFAS v4 NetCDF grids to ``stage_dir`` root."""
    matched: list[tuple[Path, Path]] = []
    for name in _GLOFAS_V4_FILES:
        hits = sorted(p for p in stage_dir.rglob(name) if p.is_file())
        if not hits:
            raise ValueError(f'Missing required GloFAS v4 grid {name!r}.')
        if len(hits) > 1:
            rels = [str(m.relative_to(stage_dir)) for m in hits]
            raise ValueError(f'Multiple matches for GloFAS {name!r}: {rels}')
        matched.append((hits[0], stage_dir / name))
    for src, dst in matched:
        if src != dst:
            atomic_replace_file(src, dst)
    for path in sorted(stage_dir.rglob('*'), reverse=True):
        if path.is_dir():
            with contextlib.suppress(OSError):
                path.rmdir()


def _validate_installed_files(dataset: str, stage_dir: Path) -> list[Path]:
    """Validate expected dataset files are present under ``stage_dir``."""
    files = sorted(p for p in stage_dir.rglob('*') if p.is_file())
    if not files:
        raise ValueError(f'Archive for {dataset!r} had no installable files.')
    if dataset == 'merit-basins':
        riv = any(stage_dir.rglob('riv_pfaf_*.shp'))
        cat = any(stage_dir.rglob('cat_pfaf_*.shp'))
        if not riv and not cat:
            raise ValueError(
                'MERIT-Basins archive contains neither riv_pfaf_*.shp nor '
                'cat_pfaf_*.shp.'
            )
        if riv != cat:
            have, need = ('riv', 'cat') if riv else ('cat', 'riv')
            logger.warning(
                'MERIT-Basins archive contains %s_pfaf_*.shp without '
                '%s_pfaf_*.shp.',
                have,
                need,
            )
    return files


def _check_archive_source(source_path: Path, target_dir: Path) -> Path:
    """Validate ``--from-archive`` path and block self/nested copies."""
    src = assert_no_symlink_components(source_path, label='--from-archive')
    if not src.exists():
        raise FileNotFoundError(f'--from-archive does not exist: {src}')
    if src == target_dir or target_dir.is_relative_to(src):
        raise ValueError(
            f'--from-archive ({src}) must not equal or contain {target_dir}.'
        )
    return src


def _install_local_archive(
    dataset: str, src: Path, target: Path, *, max_bytes: int, overwrite: bool
) -> list[Path]:
    """Install and validate a user-downloaded archive or directory."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=target.parent, prefix=f'.{target.name}.stage.'
    ) as tmp:
        stage = Path(tmp)
        if src.is_file() and src.suffix.lower() == '.zip':
            safe_extract_zip(src, stage, max_extract_bytes=max_bytes)
        elif src.is_dir():
            _copy_local_dir(src, stage, max_bytes)
        else:
            raise ValueError(
                f'--from-archive must be a .zip file or directory: {src}'
            )
        if dataset == 'glofas-v4':
            _flatten_glofas_stage(stage)
        plan: list[tuple[Path, Path]] = []
        for sfile in _validate_installed_files(dataset, stage):
            dfile = target / sfile.relative_to(stage)
            assert_no_symlink_components(dfile, label='destination file')
            if dfile.exists() and not overwrite:
                raise ValueError(f'Destination already exists: {dfile}')
            plan.append((sfile, dfile))
        target.mkdir(parents=True, exist_ok=True)
        for sfile, dfile in plan:
            dfile.parent.mkdir(parents=True, exist_ok=True)
            atomic_replace_file(sfile, dfile)
        return [dst for _, dst in plan]


def _print_catalog() -> None:
    """Write a human-readable catalog of supported upstream datasets."""
    lines = ['Supported upstream datasets for download-hydrography:\n']
    for i in DATASET_CATALOG.values():
        via = (
            '--from-archive or --base-url'
            if i.name == 'glofas-v4'
            else '--from-archive'
        )
        notes = (
            ['[requires --accept-hydrosheds-license]']
            if i.requires_hydrosheds_license
            else []
        )
        if i.portal_only_without_override:
            notes.append(f'[manual portal download; install via {via}]')
        tag = f' {" ".join(notes)}' if notes else ''
        lines.append(
            f'  {i.name}{tag}\n    Description : {i.summary}\n'
            f'    License     : {i.license_name}\n'
            f'    Subdirectory: <output-dir>/{i.subdir}'
        )
        if i.regions:
            dft = (
                'global archive'
                if i.name == 'hydrorivers'
                else 'all continents'
            )
            lines.append(
                f'    Regions     : {", ".join(i.regions)} (default: {dft})'
            )
        if i.formats:
            fmts = ', '.join(i.formats)
            lines.append(f'    Formats     : {fmts} (default: {i.formats[0]})')
        if i.portal_url:
            lines.append(f'    Source      : {i.portal_url}')
        lines.append('')
    sys.stdout.write('\n'.join(lines) + '\n')


def _print_portal_instructions(info: DatasetInfo, target_dir: Path) -> None:
    """Print official download instructions for portal-distributed datasets."""
    lines = [
        f'\nDataset: {info.name}\nLicense: {info.license_name}',
        f'Attribution: {info.attribution}\nOfficial portal: {info.portal_url}',
        f'Target directory: {target_dir}\n',
    ]
    if info.portal_instructions:
        lines.append(info.portal_instructions)
    if info.portal_example:
        cmd = (
            f'  download-hydrography --dataset {info.name} '
            f'--output-dir "{target_dir.parent}" '
            f'--from-archive {info.portal_example}'
        )
        lines += ['Install via --from-archive (.zip or directory):', cmd]
    lines.append('No files were downloaded.\n')
    sys.stdout.write('\n'.join(lines))


def _validate_run_options(  # noqa: PLR0913 - mirrors run_download CLI options
    info: DatasetInfo,
    regions: Sequence[str] | None,
    fmt: str,
    from_archive: Path | None,
    max_gb: float,
    *,
    accepted: bool,
    has_url: bool,
) -> None:
    """Validate CLI option combinations, license opt-in, and limits."""
    if not math.isfinite(max_gb) or max_gb <= 0:
        raise ValueError('--max-extract-gb must be a finite positive number.')
    if from_archive is not None and has_url:
        raise ValueError('Cannot combine --from-archive with --url/--base-url.')
    if regions and not info.regions:
        logger.warning('--regions is ignored for dataset %r.', info.name)
    if fmt != 'gdb' and info.name != 'riveratlas':
        logger.warning('--format is ignored for dataset %r.', info.name)
    if info.requires_hydrosheds_license and not accepted:
        tip = (
            ' Tip: use --dataset riveratlas.'
            if info.name == 'hydrorivers'
            else ''
        )
        raise LicenseRequiredError(
            f'{info.name!r} requires --accept-hydrosheds-license '
            f'({HYDROSHEDS_LICENSE_URL}).{tip}'
        )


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
    existed = dest.exists()
    got = download_file_atomic(
        spec.url, dest, overwrite=overwrite, max_download_bytes=max_bytes
    )
    is_zip = got.suffix.lower() == '.zip' or (
        not got.suffix and zipfile.is_zipfile(got)
    )
    if extract and is_zip and (overwrite or not existed):
        safe_extract_zip(got, target_dir, max_extract_bytes=max_bytes)
    elif extract and is_zip:
        logger.info('Skipping extraction for existing archive %s', got)
    return got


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
        regions,
        riveratlas_format,
        from_archive,
        max_extract_gb,
        accepted=accept_hydrosheds_license,
        has_url=bool(url_override or base_url_override),
    )
    if dataset == 'merit-basins':
        sys.stderr.write(
            'Note: MERIT-Basins is licensed CC-BY-NC-SA 4.0 (Non-Commercial).\n'
        )
    target = validate_output_directory(output_dir) / info.subdir
    max_bytes = int(max_extract_gb * _BYTES_PER_GIB)
    logger.info('Dataset %s | License: %s', info.name, info.license_name)
    if from_archive is not None:
        dst = assert_no_symlink_components(target, label='target dir')
        src = _check_archive_source(from_archive, dst)
        if dry_run:
            sys.stdout.write(f'[dry-run] Would install {src} -> {dst}\n')
            return [dst]
        return _install_local_archive(
            dataset, src, dst, max_bytes=max_bytes, overwrite=overwrite
        )
    specs = build_download_specs(
        dataset,
        regions=regions,
        riveratlas_format=riveratlas_format,
        url_override=url_override,
        base_url_override=base_url_override,
    )
    if not specs and info.portal_only_without_override:
        _print_portal_instructions(info, target)
        return []
    if url_override or base_url_override:
        for spec in specs:
            validate_public_https_url(spec.url)
    if dry_run:
        lines = [f'[dry-run] {s.url} -> {target / s.filename}\n' for s in specs]
        sys.stdout.write(''.join(lines))
        return [target / s.filename for s in specs]
    return [
        _fetch_and_maybe_extract(
            s, target, extract=extract, overwrite=overwrite, max_bytes=max_bytes
        )
        for s in specs
    ]


_BOOL_FLAGS = (
    ('--list', 'List datasets and exit.'),
    ('--accept-hydrosheds-license', f'Accept {HYDROSHEDS_LICENSE_URL}.'),
    ('--no-extract', 'Keep .zip archives without extracting.'),
    ('--overwrite', 'Replace existing files.'),
    ('--dry-run', 'Print planned actions without downloading.'),
)
_PATH_FLAGS = (
    ('--output-dir', 'Safe root directory for dataset subfolder.'),
    ('--from-archive', 'Install a local .zip or directory.'),
)


def _build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for ``download-hydrography``."""
    p = argparse.ArgumentParser(description='Download upstream hydrography.')
    p.add_argument('--dataset', choices=tuple(DATASET_CATALOG), help='Dataset.')
    for flag, help_text in _BOOL_FLAGS:
        p.add_argument(flag, action='store_true', help=help_text)
    for flag, help_text in _PATH_FLAGS:
        p.add_argument(flag, type=Path, help=help_text)
    p.add_argument('--url', dest='url_override', help='Explicit HTTPS URL.')
    p.add_argument('--base-url', dest='base_url_override', help='Mirror URL.')
    p.add_argument('--regions', nargs='+', help='Region codes or "all".')
    p.add_argument(
        '--format',
        dest='riveratlas_format',
        choices=('gdb', 'shp'),
        default='gdb',
        help='RiverATLAS format (default: gdb).',
    )
    p.add_argument(
        '--max-extract-gb',
        type=float,
        default=_DEFAULT_MAX_EXTRACT_GB,
        help=f'Max size in GiB (default: {_DEFAULT_MAX_EXTRACT_GB}).',
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for ``download-hydrography``."""
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=logging.INFO, format='%(levelname)s: %(message)s'
        )
    opts = vars(_build_parser().parse_args(argv))
    if opts.pop('list'):
        _print_catalog()
        return _EXIT_OK
    if not opts['dataset'] or opts['output_dir'] is None:
        missing = '--dataset' if not opts['dataset'] else '--output-dir'
        sys.stderr.write(f'Error: {missing} is required.\n')
        return _EXIT_USAGE_ERROR
    opts['extract'] = not opts.pop('no_extract')
    try:
        run_download(**opts)
    except (LicenseRequiredError, ValueError, TypeError) as exc:
        sys.stderr.write(f'Error: {exc}\n')
        return _EXIT_USAGE_ERROR
    except (OSError, requests.RequestException, zipfile.BadZipFile) as exc:
        sys.stderr.write(f'Error: {exc}\n')
        return _EXIT_IO_ERROR
    return _EXIT_OK


if __name__ == '__main__':
    raise SystemExit(main())
