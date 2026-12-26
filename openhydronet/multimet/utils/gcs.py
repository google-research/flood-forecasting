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
"""Shared Google Cloud Storage utilities for MultiMet data workflows."""

from __future__ import annotations

import configparser
import contextlib
import functools
import logging
import os
import re
import secrets
import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path, PurePath
from typing import TYPE_CHECKING, Any

from openhydronet.utils.file_paths import (
    atomic_write_path,
    is_dangerous_root,
)

if TYPE_CHECKING:
    import gcsfs

logger = logging.getLogger(__name__)
_GCS_BUCKET_RE = re.compile(r'^[a-z0-9][a-z0-9._-]{1,61}[a-z0-9]$')
_WILDCARD_CHARS = frozenset('*?[]')
_GCP_PROJECT_ENV_KEYS = (
    'GOOGLE_CLOUD_PROJECT',
    'GOOGLE_CLOUD_QUOTA_PROJECT',
    'CLOUDSDK_CORE_PROJECT',
    'GCP_PROJECT',
    'GCLOUD_PROJECT',
)


def make_gcs_filesystem(
    *,
    timeout: float | None = None,
    project: str | None = None,
    token: Any = None,  # noqa: ANN401 - gcsfs accepts str, credentials, or None
    aiohttp_timeout: Any = None,  # noqa: ANN401 - aiohttp.ClientTimeout or kwargs
    session_kwargs: Mapping[str, Any] | None = None,
) -> gcsfs.GCSFileSystem:
    """Instantiate a ``gcsfs.GCSFileSystem`` with optional auth and timeouts."""
    import gcsfs  # noqa: PLC0415 - lazy optional cloud dependency

    kwargs: dict[str, Any] = {}
    if timeout is not None:
        kwargs['requests_timeout'] = timeout
        kwargs['timeout'] = timeout
    if project:
        kwargs['project'] = project
    if token is not None:
        kwargs['token'] = token
    merged_session_kwargs = dict(session_kwargs) if session_kwargs else {}
    if aiohttp_timeout is not None:
        if isinstance(aiohttp_timeout, Mapping):
            import aiohttp  # noqa: PLC0415 - lazy optional cloud dependency

            merged_session_kwargs['timeout'] = aiohttp.ClientTimeout(
                **aiohttp_timeout
            )
        else:
            merged_session_kwargs['timeout'] = aiohttp_timeout
    if merged_session_kwargs:
        kwargs['session_kwargs'] = merged_session_kwargs
    return gcsfs.GCSFileSystem(**kwargs)


_make_gcs_filesystem = make_gcs_filesystem


def split_local_or_gcs(
    path: str | PurePath | None,
    gcs_uri: str | None = None,
) -> tuple[Path | None, str | None]:
    """Split a local-or-GCS path and explicit GCS URI into ``(local, gcs)``."""
    if path is not None and is_gcs_path(path):
        return None, gcs_uri or str(path)
    return (Path(path) if path else None), gcs_uri


def _coerce_gcs_candidate(path: str | PurePath) -> str:
    """Convert a path or URI candidate to a stripped string."""
    raw = path.as_posix() if isinstance(path, PurePath) else str(path)
    raw = raw.strip()
    if raw.startswith(('gs:\\', 'gcs:\\')):
        return raw.replace('\\', '/')
    return raw


def is_gcs_path(path: str | PurePath | None) -> bool:
    """Return whether ``path`` is a Google Cloud Storage URI."""
    if path is None:
        return False
    return _coerce_gcs_candidate(path).startswith(
        ('gs://', 'gcs://', 'gs:/', 'gcs:/')
    )


def normalize_gcs_path(path: str | PurePath) -> str:
    """Normalize a GCS URI, restoring double slashes collapsed by ``Path``."""
    if path is None:
        raise ValueError('Cannot normalize a None path.')
    raw = _coerce_gcs_candidate(path)
    if not raw:
        raise ValueError('Cannot normalize an empty path.')
    if raw.startswith('gs:/') and not raw.startswith('gs://'):
        return 'gs://' + raw[4:]
    if raw.startswith('gcs:/') and not raw.startswith('gcs://'):
        return 'gcs://' + raw[5:]
    return raw


def validate_gcs_uri(
    uri: str | PurePath, *, allow_wildcards: bool = False
) -> str:
    """Validate a GCS URI and normalize ``gcs://`` to ``gs://``."""
    normalized = normalize_gcs_path(uri)
    if normalized.startswith('gcs://'):
        normalized = 'gs://' + normalized[6:]
    if not normalized.startswith('gs://'):
        raise ValueError(f'Expected a gs:// or gcs:// URI, got {str(uri)!r}.')
    bucket, _, obj_path = normalized[5:].partition('/')
    if not _GCS_BUCKET_RE.fullmatch(bucket):
        raise ValueError(f'Invalid GCS bucket name in URI: {normalized!r}.')
    if any(seg == '..' for seg in obj_path.split('/')):
        raise ValueError(
            f'Path traversal ("..") not allowed in URI: {normalized!r}.'
        )
    if not allow_wildcards and any(ch in _WILDCARD_CHARS for ch in obj_path):
        raise ValueError(
            f'Wildcards are not allowed in GCS URI: {normalized!r}.'
        )
    return normalized


def strip_gcs_prefix(gcs_uri: str) -> str:
    """Strip the ``gs://`` or ``gcs://`` prefix from a GCS URI."""
    normalized = normalize_gcs_path(gcs_uri)
    if normalized.startswith('gs://'):
        return normalized[5:]
    if normalized.startswith('gcs://'):
        return normalized[6:]
    return normalized


def _open_gcs(
    uri: str | PurePath,
    *,
    timeout: int | None = None,
    allow_wildcards: bool = False,
) -> tuple[gcsfs.GCSFileSystem, str, str]:
    """Validate ``uri`` and return ``(fs, remote_path, normalized_uri)``."""
    normalized = validate_gcs_uri(uri, allow_wildcards=allow_wildcards)
    fs = _make_gcs_filesystem(timeout=timeout)
    return fs, strip_gcs_prefix(normalized), normalized


def _is_unsafe_segment(part: str) -> bool:
    """Return True if ``part`` is a traversal, empty, or Windows drive token."""
    return (
        part in ('', '.', '..')
        or bool(os.path.splitdrive(part)[0])
        or part[1:2] == ':'
    )


def _is_gcs_directory_placeholder(remote_obj: str, clean_src: str) -> bool:
    """Return True if ``remote_obj`` is a safe GCS folder placeholder."""
    obj = (
        strip_gcs_prefix(remote_obj)
        if is_gcs_path(remote_obj)
        else str(remote_obj)
    )
    prefix = clean_src.rstrip('/')
    if obj == prefix:
        return True
    if not obj.startswith(f'{prefix}/') or not obj.endswith('/'):
        return False
    rel = obj[len(prefix) + 1 :].rstrip('/')
    if '\\' in rel or '\x00' in rel:
        return False
    if not rel:
        return True
    return not any(_is_unsafe_segment(part) for part in rel.split('/'))


def _resolve_safe_member_path(
    remote_obj: str,
    clean_src: str,
    resolved_root: Path,
) -> Path:
    """Resolve and validate a remote GCS member path under ``resolved_root``."""
    obj = (
        strip_gcs_prefix(remote_obj)
        if is_gcs_path(remote_obj)
        else str(remote_obj)
    )
    prefix = clean_src.rstrip('/')
    if obj.startswith(f'{prefix}/'):
        rel = obj[len(prefix) + 1 :]
    elif obj == prefix:
        rel = ''
    else:
        raise ValueError(
            f'Remote GCS object {remote_obj!r} is outside prefix {prefix!r}.'
        )
    if not rel or rel.startswith('/') or '\\' in rel or '\x00' in rel:
        raise ValueError(
            f'Unsafe relative GCS path {rel!r} from {remote_obj!r}.'
        )
    parts = rel.split('/')
    if any(_is_unsafe_segment(part) for part in parts):
        raise ValueError(f'Unsafe path segment in GCS object {remote_obj!r}.')
    local_dest = (resolved_root / Path(*parts)).resolve()
    if (
        not local_dest.is_relative_to(resolved_root)
        or local_dest == resolved_root
    ):
        raise ValueError(
            f'GCS object {remote_obj!r} resolves outside {resolved_root}.'
        )
    return local_dest


def _download_directory_members(
    fs: gcsfs.GCSFileSystem,
    clean_src: str,
    target_root: Path,
) -> int:
    """Download validated remote objects under ``clean_src`` into target dir."""
    resolved_root = target_root.resolve()
    count = 0
    for remote_obj in fs.find(clean_src):
        if _is_gcs_directory_placeholder(remote_obj, clean_src):
            continue
        local_dest = _resolve_safe_member_path(
            remote_obj, clean_src, resolved_root
        )
        local_dest.parent.mkdir(parents=True, exist_ok=True)
        fs.get_file(remote_obj, str(local_dest))
        count += 1
    return count


def _swap_staged_directory(stage_dir: Path, dest_path: Path) -> None:
    """Replace ``dest_path`` with ``stage_dir`` using backup-rename recovery."""
    backup_path: Path | None = None
    if dest_path.exists() or dest_path.is_symlink():
        candidate = (
            dest_path.parent
            / f'.{dest_path.name}.{os.getpid()}.{secrets.token_hex(6)}.bak'
        )
        try:
            dest_path.rename(candidate)
            backup_path = candidate
        except FileNotFoundError:
            backup_path = None
    try:
        stage_dir.rename(dest_path)
    except OSError:
        if (
            backup_path is not None
            and (backup_path.exists() or backup_path.is_symlink())
            and not dest_path.exists()
            and not dest_path.is_symlink()
        ):
            with contextlib.suppress(OSError):
                backup_path.rename(dest_path)
        raise
    if backup_path is not None:
        with contextlib.suppress(OSError):
            if backup_path.is_symlink() or backup_path.is_file():
                backup_path.unlink(missing_ok=True)
            elif backup_path.is_dir():
                shutil.rmtree(backup_path)


def gcs_path_exists(gcs_uri: str, timeout: int | None = None) -> bool:
    """Check whether a GCS URI or glob pattern matches any objects."""
    fs, remote_path, _ = _open_gcs(
        gcs_uri, timeout=timeout, allow_wildcards=True
    )
    clean_uri = remote_path.rstrip('/')
    if any(ch in _WILDCARD_CHARS for ch in clean_uri):
        return bool(fs.glob(clean_uri))
    return bool(fs.exists(clean_uri))


def read_bytes_from_gcs(source_uri: str, timeout: int | None = None) -> bytes:
    """Read a remote GCS object directly into memory as bytes."""
    fs, remote_path, normalized = _open_gcs(source_uri, timeout=timeout)
    if not fs.exists(remote_path):
        raise FileNotFoundError(
            f'Remote GCS object does not exist: {normalized}'
        )
    data = fs.cat_file(remote_path)
    if isinstance(data, str):
        return data.encode('utf-8')
    return bytes(data)


def download_file_from_gcs(
    source_uri: str,
    dest_path: str | Path,
    timeout: int = 120,
) -> Path:
    """Atomically download a single file from a GCS URI to a local path."""
    if not dest_path:
        raise ValueError('dest_path must be explicitly provided.')

    fs, remote_path, normalized_src = _open_gcs(source_uri, timeout=timeout)
    if not fs.exists(remote_path):
        raise FileNotFoundError(
            f'Remote GCS file does not exist: {normalized_src}'
        )
    target_file = Path(dest_path).expanduser()
    with atomic_write_path(target_file) as tmp_file:
        fs.get(remote_path, str(tmp_file))
        if not tmp_file.exists() or tmp_file.stat().st_size == 0:
            raise FileNotFoundError(
                f'Downloaded file from {normalized_src} is empty or missing.'
            )
    return target_file


def download_directory_from_gcs(
    source_uri: str,
    dest_dir: str | Path,
    timeout: int = 600,
) -> Path:
    """Atomically download a validated directory from GCS into ``dest_dir``.

    Existing contents of ``dest_dir`` are replaced once the remote directory
    has been staged locally.
    """
    if not dest_dir:
        raise ValueError('dest_dir must be explicitly provided.')

    fs, remote_path, normalized = _open_gcs(source_uri, timeout=timeout)
    normalized_src = normalized.rstrip('/')
    clean_src = remote_path.rstrip('/')
    dest_path = Path(dest_dir).expanduser()
    if is_dangerous_root(dest_path):
        raise ValueError(
            f'Refusing to replace dangerous target directory: {dest_path}'
        )
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    if not fs.exists(clean_src):
        raise FileNotFoundError(
            f'GCS directory does not exist at {normalized_src}.'
        )

    stage_dir = Path(
        tempfile.mkdtemp(
            prefix=f'.{dest_path.name}.', suffix='.tmp', dir=dest_path.parent
        )
    )
    try:
        _download_directory_members(fs, clean_src, stage_dir)
        if not any(stage_dir.iterdir()):
            raise FileNotFoundError(
                f'GCS directory {normalized_src} contains no files.'
            )
        _swap_staged_directory(stage_dir, dest_path)
    finally:
        if stage_dir.exists():
            with contextlib.suppress(OSError):
                shutil.rmtree(stage_dir)
    return dest_path


def download_hydroatlas_from_gcs(
    target_dir: str | Path,
    source_uri: str,
) -> Path:
    """Download BasinATLAS_v10.gdb from GCS into ``target_dir``."""
    if not target_dir:
        raise ValueError('target_dir must be explicitly provided.')
    validate_gcs_uri(source_uri)

    target_path = Path(target_dir).expanduser()
    dest_path = (
        target_path
        if target_path.name.endswith('.gdb')
        else target_path / 'BasinATLAS_v10.gdb'
    )

    if dest_path.exists() and any(dest_path.iterdir()):
        logger.debug('BasinATLAS GDB already exists at: %s', dest_path)
        return dest_path

    logger.info(
        'Downloading HydroATLAS GDB from %s to %s...', source_uri, dest_path
    )
    return download_directory_from_gcs(
        source_uri=source_uri, dest_dir=dest_path
    )


def sync_gcs_directory(
    gcs_uri: str, local_dest: str | Path, timeout: int = 600
) -> Path:
    """Sync validated objects from a GCS directory into a local directory."""
    if not local_dest:
        raise ValueError('local_dest must be explicitly provided.')

    fs, remote_path, normalized = _open_gcs(gcs_uri, timeout=timeout)
    clean_src = remote_path.rstrip('/')
    dest_path = Path(local_dest).expanduser()
    dest_path.mkdir(parents=True, exist_ok=True)
    logger.debug(
        'Syncing %s/ to local directory %s...',
        normalized.rstrip('/'),
        dest_path,
    )
    if not fs.exists(clean_src):
        raise FileNotFoundError(f'GCS directory does not exist: {gcs_uri}')
    _download_directory_members(fs, clean_src, dest_path)
    return dest_path


def _prepare_gcs_upload(
    local_path: str | Path,
    gcs_uri: str,
    *,
    require_file: bool = False,
    timeout: int = 600,
) -> tuple[Path, gcsfs.GCSFileSystem, str]:
    """Validate local source path and GCS URI for upload."""
    if not local_path:
        raise ValueError('local_path must be explicitly provided.')
    local_p = Path(local_path).expanduser()
    if require_file:
        if not local_p.is_file():
            raise FileNotFoundError(
                f'Local file {local_p} not found for GCS upload.'
            )
    elif not local_p.exists():
        raise FileNotFoundError(
            f'Local path {local_p} not found for GCS upload.'
        )
    fs, _, normalized = _open_gcs(gcs_uri, timeout=timeout)
    return local_p, fs, normalized


def upload_to_gcs(
    local_path: str | Path, gcs_dest_uri: str, timeout: int = 600
) -> None:
    """Upload a local file or directory to a GCS destination directory URI."""
    local_p, fs, normalized = _prepare_gcs_upload(
        local_path, gcs_dest_uri, timeout=timeout
    )
    gcs_dest_clean = normalized.rstrip('/') + '/'
    target_uri = (
        f'{gcs_dest_clean}{local_p.name}'
        if local_p.is_file()
        else gcs_dest_clean
    )
    logger.debug('Uploading %s to %s...', local_p, target_uri)
    clean_target = strip_gcs_prefix(target_uri)
    if local_p.is_file():
        fs.put(str(local_p), clean_target)
    else:
        fs.put(
            f'{local_p.as_posix().rstrip("/")}/', clean_target, recursive=True
        )
    logger.debug(
        'Successfully uploaded %s to %s via gcsfs.', local_p.name, target_uri
    )


def upload_file_to_gcs(
    local_path: str | Path, gcs_uri: str, timeout: int = 120
) -> None:
    """Upload a single local file to an explicit GCS object URI."""
    local_p, fs, normalized = _prepare_gcs_upload(
        local_path, gcs_uri, require_file=True, timeout=timeout
    )
    fs.put(str(local_p), strip_gcs_prefix(normalized))


def _resolve_gcloud_config_dir(
    cloudsdk_config: str | None,
    home: str | None,
    appdata: str | None,
) -> Path:
    """Resolve the gcloud configuration directory from cached env inputs."""
    if cloudsdk_config and cloudsdk_config.strip():
        return Path(cloudsdk_config.strip())
    home_path = Path(home) if home else Path.home()
    if os.name == 'nt':
        return (
            Path(appdata) / 'gcloud'
            if appdata
            else home_path / 'AppData' / 'Roaming' / 'gcloud'
        )
    return home_path / '.config' / 'gcloud'


@functools.lru_cache(maxsize=8)
def _read_gcloud_default_project(
    cloudsdk_config: str | None,
    active_config_env: str | None,
    home: str | None,
    appdata: str | None,
) -> str | None:
    """Read the default GCP project from gcloud configuration files."""
    cfg_dir = _resolve_gcloud_config_dir(cloudsdk_config, home, appdata)
    if not cfg_dir.is_dir():
        return None

    active_name = (active_config_env or '').strip()
    if not active_name:
        active_file = cfg_dir / 'active_config'
        try:
            active_name = (
                active_file.read_text(encoding='utf-8').strip()
                if active_file.is_file()
                else 'default'
            ) or 'default'
        except (OSError, UnicodeDecodeError):
            active_name = 'default'

    parser = configparser.ConfigParser()
    for candidate in (
        cfg_dir / 'configurations' / f'config_{active_name}',
        cfg_dir / 'properties',
    ):
        if not candidate.is_file():
            continue
        try:
            parser.read(candidate, encoding='utf-8')
        except (configparser.Error, OSError, UnicodeDecodeError):
            logger.debug('Ignoring unreadable gcloud config: %s', candidate)
            continue
        if parser.has_option('core', 'project'):
            proj = parser.get('core', 'project').strip()
            if proj and proj != '(unset)':
                logger.debug(
                    'Auto-detected GCP project from gcloud config: %s', proj
                )
                return proj
    return None


def _gcloud_default_project() -> str | None:
    """Read the active gcloud configuration file for the default project."""
    return _read_gcloud_default_project(
        os.environ.get('CLOUDSDK_CONFIG'),
        os.environ.get('CLOUDSDK_ACTIVE_CONFIG_NAME'),
        os.environ.get('HOME') or os.environ.get('USERPROFILE'),
        os.environ.get('APPDATA'),
    )


def auto_detect_gcp_project(
    explicit_project: str | None = None,
) -> str | None:
    """Resolve the active GCP project from argument, environment, or gcloud."""
    if explicit_project and str(explicit_project).strip():
        return str(explicit_project).strip()

    for env_key in _GCP_PROJECT_ENV_KEYS:
        val = os.environ.get(env_key)
        if val and val.strip():
            return val.strip()

    return _gcloud_default_project()


def configure_gcp_project(project: str | None = None) -> str | None:
    """Detect and activate GCP project context across env and fsspec."""
    detected = auto_detect_gcp_project(project)
    if not detected:
        return None

    os.environ['GOOGLE_CLOUD_PROJECT'] = detected
    os.environ['CLOUDSDK_CORE_PROJECT'] = detected

    import fsspec.config  # noqa: PLC0415 - lazy fsspec config hook

    fsspec.config.conf.setdefault('gs', {})['project'] = detected
    fsspec.config.conf.setdefault('gcs', {})['project'] = detected
    return detected


__all__ = [
    'auto_detect_gcp_project',
    'configure_gcp_project',
    'download_directory_from_gcs',
    'download_file_from_gcs',
    'download_hydroatlas_from_gcs',
    'gcs_path_exists',
    'is_gcs_path',
    'make_gcs_filesystem',
    'normalize_gcs_path',
    'read_bytes_from_gcs',
    'split_local_or_gcs',
    'strip_gcs_prefix',
    'sync_gcs_directory',
    'upload_file_to_gcs',
    'upload_to_gcs',
    'validate_gcs_uri',
]
