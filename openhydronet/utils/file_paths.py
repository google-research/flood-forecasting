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
"""Shared filenames and cache path helpers for OpenHydroNet."""

import os
import re
from pathlib import Path, PurePath

ATTRIBUTES_ZARR_NAME = 'attributes.zarr'
SCALER_ZARR_NAME = 'scaler.zarr'
STREAMFLOW_ZARR_NAME = 'streamflow.zarr'
TIMESERIES_ZARR_NAME = 'timeseries.zarr'

_SAFE_SEGMENT_RE = re.compile(r'^[A-Za-z0-9._-]+$')
_WINDOWS_RESERVED_NAMES = frozenset(
    {
        'con',
        'prn',
        'aux',
        'nul',
        *(f'com{i}' for i in range(1, 10)),
        *(f'lpt{i}' for i in range(1, 10)),
    }
)


def _to_posix(path: PurePath | str) -> str:
    return (
        path.as_posix()
        if isinstance(path, PurePath)
        else str(path).replace('\\', '/')
    )


def get_cache_root() -> Path:
    """Return user-private cache root honoring safe absolute XDG_CACHE_HOME.

    Resolves ``XDG_CACHE_HOME/openhydronet`` when ``XDG_CACHE_HOME`` is a safe
    absolute path (no NUL bytes, no ``..`` traversal, and no cross-user
    ``~otheruser`` tilde expansion), otherwise falls back to
    ``~/.cache/openhydronet``. Computed lazily so importing this module never
    touches the filesystem or freezes ``HOME``.

    Returns
    -------
    Path
        Path to the OpenHydroNet cache root directory.
    """
    xdg_cache = os.environ.get('XDG_CACHE_HOME', '').strip()
    if xdg_cache and '\x00' not in xdg_cache:
        if xdg_cache.startswith('~') and not (
            xdg_cache == '~' or xdg_cache.startswith(('~/', '~\\'))
        ):
            return Path.home() / '.cache' / 'openhydronet'
        candidate = Path(xdg_cache).expanduser()
        if candidate.is_absolute() and '..' not in candidate.parts:
            return candidate / 'openhydronet'
    return Path.home() / '.cache' / 'openhydronet'


def is_gcs_uri(path: PurePath | str) -> bool:
    """Return True if ``path`` refers to a ``gs://`` URI.

    Also matches ``gs:/...`` produced when ``pathlib.Path`` collapses ``//``.
    """
    return _to_posix(path).startswith('gs:/')


def normalize_gcs_uri(path: PurePath | str) -> str:
    """Normalize a ``gs://`` or Path-collapsed ``gs:/`` URI."""
    normalized = _to_posix(path)
    if not normalized.startswith('gs:/'):
        msg = f'Not a GCS URI: {path!r}'
        raise ValueError(msg)
    rest = normalized.removeprefix('gs:/').strip('/')
    if not rest:
        msg = f'Invalid GCS URI (missing bucket): {path!r}'
        raise ValueError(msg)
    return f'gs://{rest}'


def is_zarr_dir(path: Path) -> bool:
    """Return True if ``path`` is an existing local Zarr store directory."""
    return path.is_dir() and any(
        (path / marker).exists()
        for marker in ('.zgroup', 'zarr.json', '.zmetadata')
    )


def validate_safe_path_segment(name: str, *, label: str = 'name') -> str:
    """Validate that ``name`` is a single safe path/URI component."""
    stem = name.split('.', 1)[0].lower() if isinstance(name, str) else ''
    if (
        not isinstance(name, str)
        or not _SAFE_SEGMENT_RE.fullmatch(name)
        or name.startswith('.')
        or name.endswith('.')
        or '..' in name
        or stem in _WINDOWS_RESERVED_NAMES
        or Path(name).name != name
    ):
        msg = (
            f'Invalid {label} {name!r}: must be a single path component '
            'containing only ASCII letters, digits, ".", "_", or "-" '
            '(no leading/trailing dots, traversal, or reserved device names).'
        )
        raise ValueError(msg)
    return name


__all__ = [
    'ATTRIBUTES_ZARR_NAME',
    'SCALER_ZARR_NAME',
    'STREAMFLOW_ZARR_NAME',
    'TIMESERIES_ZARR_NAME',
    'get_cache_root',
    'is_gcs_uri',
    'is_zarr_dir',
    'normalize_gcs_uri',
    'validate_safe_path_segment',
]
