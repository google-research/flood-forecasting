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
"""Shared filenames, cache paths, JSON, and atomic file replacement helpers."""

from __future__ import annotations

import contextlib
import errno
import json
import math
import numbers
import os
import re
import stat
import sys
import tempfile
import threading
import time
from collections.abc import Mapping
from decimal import Decimal
from pathlib import Path, PurePath
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterator

ATTRIBUTES_ZARR_NAME = 'attributes.zarr'
SCALER_ZARR_NAME = 'scaler.zarr'
STREAMFLOW_ZARR_NAME = 'streamflow.zarr'
TIMESERIES_ZARR_NAME = 'timeseries.zarr'

_SAFE_SEGMENT_RE = re.compile(r'^[A-Za-z0-9._-]+$')
WINDOWS_RESERVED_NAMES = frozenset(
    {
        'con',
        'prn',
        'aux',
        'nul',
        *(f'com{i}' for i in range(1, 10)),
        *(f'lpt{i}' for i in range(1, 10)),
    }
)

_WIN_REPLACE_ATTEMPTS = 5
_WIN_REPLACE_RETRY_DELAY_S = 0.02
_DEFAULT_FILE_MODE = 0o666
_FILE_PERM_MASK = 0o777
_PRIVATE_DIR_MODE = 0o700
_GROUP_OTHER_MASK = 0o077
_UMASK_LOCK = threading.Lock()


def is_link_or_junction(path: Path | str) -> bool:
    """Return True if ``path`` is a symlink or Windows NTFS junction."""
    target = path if isinstance(path, Path) else Path(path)
    if target.is_symlink():
        return True
    isjunction = getattr(os.path, 'isjunction', None)
    return bool(isjunction is not None and isjunction(target))


def _get_process_umask() -> int:
    """Return the current process umask without mutating state on Linux."""
    status_path = Path('/proc/self/status')
    with contextlib.suppress(OSError, ValueError):
        for line in status_path.read_text(encoding='utf-8').splitlines():
            if line.startswith('Umask:'):
                return int(line.split(':', 1)[1].strip(), 8)
    with _UMASK_LOCK:
        current = os.umask(0o077)
        os.umask(current)
    return current


def _resolve_atomic_write_mode(dest_path: Path, mode: int | None) -> int:
    """Return permission bits for an atomic write to ``dest_path``."""
    if mode is not None:
        return mode
    with contextlib.suppress(OSError):
        st = dest_path.lstat()
        if not stat.S_ISLNK(st.st_mode):
            return stat.S_IMODE(st.st_mode) & _FILE_PERM_MASK
    return _DEFAULT_FILE_MODE & ~_get_process_umask()


def _to_posix(path: PurePath | str) -> str:
    return (
        path.as_posix()
        if isinstance(path, PurePath)
        else str(path).replace('\\', '/')
    )


def get_cache_root() -> Path:
    """Return user-private cache root honoring safe absolute XDG_CACHE_HOME."""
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


def is_dangerous_root(path: str | Path) -> bool:
    """Return True if ``path`` is or contains root, home, temp, or cwd."""
    try:
        resolved = Path(path).expanduser().resolve()
    except (OSError, RuntimeError):
        return True
    if resolved == resolved.parent:
        return True
    dangerous: set[Path] = set()
    for getter in (
        lambda: Path('/'),
        Path.home,
        lambda: Path(tempfile.gettempdir()),
        Path.cwd,
    ):
        with contextlib.suppress(OSError, RuntimeError):
            dangerous.add(getter().resolve())
    return any(
        root == resolved or root.is_relative_to(resolved) for root in dangerous
    )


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
        or stem in WINDOWS_RESERVED_NAMES
        or Path(name).name != name
    ):
        msg = (
            f'Invalid {label} {name!r}: must be a single path component '
            'containing only ASCII letters, digits, ".", "_", or "-" '
            '(no leading/trailing dots, traversal, or reserved device names).'
        )
        raise ValueError(msg)
    return name


def atomic_replace_file(src: Path, dst: Path) -> None:
    """Atomically replace ``dst`` with ``src`` (retrying Win lock errors)."""
    for attempt in range(_WIN_REPLACE_ATTEMPTS):
        try:
            src.replace(dst)
        except PermissionError:
            if sys.platform != 'win32' or attempt == _WIN_REPLACE_ATTEMPTS - 1:
                raise
            time.sleep(_WIN_REPLACE_RETRY_DELAY_S)
        else:
            return


@contextlib.contextmanager
def atomic_write_path(
    dest: str | Path,
    *,
    suffix: str = '.tmp',
    mode: int | None = None,
) -> Iterator[Path]:
    """Yield an exclusive sibling temp path and atomically replace ``dest``."""
    dest_path = Path(dest)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=dest_path.parent,
        prefix=f'.{dest_path.name}.',
        suffix=suffix,
        delete=False,
    ) as handle:
        tmp_path = Path(handle.name)
    try:
        yield tmp_path
        tmp_path.chmod(_resolve_atomic_write_mode(dest_path, mode))
        atomic_replace_file(tmp_path, dest_path)
    finally:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)


def _is_numpy_object(obj: object) -> bool:
    """Return True if ``obj`` originates from the ``numpy`` package."""
    return type(obj).__module__.split('.', 1)[0] == 'numpy'


def _to_finite_float(obj: numbers.Real | Decimal) -> float | None:
    """Convert a real or ``Decimal`` scalar to a finite float, or ``None``."""
    if isinstance(obj, Decimal) and not obj.is_finite():
        return None
    try:
        fval = float(obj)
    except (OverflowError, ValueError):
        return None
    return fval if math.isfinite(fval) else None


def _is_numpy_temporal(obj: object) -> bool:
    """Return True if ``obj`` is a NumPy ``datetime64`` or ``timedelta64``."""
    return _is_numpy_object(obj) and type(obj).__name__ in (
        'datetime64',
        'timedelta64',
    )


def _is_numpy_temporal_array(obj: object) -> bool:
    """Return True if ``obj`` is a NumPy datetime64/timedelta64 array."""
    dtype = getattr(obj, 'dtype', None)
    return (
        _is_numpy_object(obj)
        and getattr(dtype, 'kind', None) in ('M', 'm')
        and getattr(obj, 'shape', None) is not None
    )


def _sanitize_masked_temporal(data: Any, mask: Any) -> Any:  # noqa: ANN401
    """Convert a NumPy temporal ``(data, mask)`` pair to JSON values."""
    if data.ndim == 0:
        if bool(mask[()]):
            return None
        text = str(data[()])
        return None if text == 'NaT' else text
    return [
        _sanitize_masked_temporal(d_item, m_item)
        for d_item, m_item in zip(data, mask, strict=True)
    ]


def _sanitize_plain_temporal(arr: Any) -> Any:  # noqa: ANN401
    """Convert a plain NumPy temporal array to strings (``NaT`` -> ``None``)."""
    if arr.shape == ():
        text = str(arr[()])
        return None if text == 'NaT' else text
    return [_sanitize_plain_temporal(item) for item in arr]


def _sanitize_numpy_temporal_array(obj: Any) -> Any:  # noqa: ANN401
    """Convert a NumPy temporal array to strings (``NaT`` -> ``None``)."""
    np_mod = sys.modules.get('numpy')
    if np_mod is not None and isinstance(obj, np_mod.ma.MaskedArray):
        return _sanitize_masked_temporal(
            np_mod.asarray(obj.data), np_mod.ma.getmaskarray(obj)
        )
    if np_mod is not None:
        obj = np_mod.asarray(obj)
    return _sanitize_plain_temporal(obj)


def _sanitize_scalar(obj: Any, seen: set[int]) -> Any:  # noqa: ANN401
    """Convert scalar, path, Decimal, or NumPy values to strict JSON types."""
    if isinstance(obj, PurePath):
        return str(obj)
    if _is_numpy_temporal(obj):
        text = str(obj)
        return None if text == 'NaT' else text
    if isinstance(obj, numbers.Integral):
        return int(obj)
    if isinstance(obj, (Decimal, numbers.Real)):
        return _to_finite_float(obj)
    if _is_numpy_object(obj):
        return _sanitize_numpy_container(obj, seen)
    return obj


def _sanitize_numpy_container(obj: Any, seen: set[int]) -> Any:  # noqa: ANN401
    """Convert a NumPy array or scalar with ``tolist()`` to JSON types."""
    if _is_numpy_temporal_array(obj):
        return _sanitize_numpy_temporal_array(obj)
    if callable(getattr(obj, 'tolist', None)):
        obj_id = id(obj)
        if obj_id in seen:
            raise ValueError('Circular reference detected')
        seen.add(obj_id)
        try:
            converted = obj.tolist()
            if converted is obj:
                raise ValueError('Circular reference detected')
            return _sanitize_json_value(converted, seen)
        finally:
            seen.discard(obj_id)
    return obj


def _sanitize_key(key: Any) -> str | int | float | bool | None:  # noqa: ANN401
    """Convert a mapping key into a strict RFC 8259 JSON-compatible scalar."""
    if key is None or isinstance(key, (str, bool)):
        return key
    if _is_numpy_temporal(key):
        text = str(key)
        return None if text == 'NaT' else text
    if isinstance(key, numbers.Integral):
        return int(key)
    if isinstance(key, (numbers.Real, Decimal)):
        fval = _to_finite_float(key)
        return str(key) if fval is None else fval
    sanitized = _sanitize_scalar(key, set())
    if sanitized is None or isinstance(sanitized, (str, int, float, bool)):
        return sanitized
    return str(sanitized)


def _sanitize_json_value(obj: Any, seen: set[int]) -> Any:  # noqa: ANN401
    """Recursive worker for :func:`sanitize_json_value` with cycle detection."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, Mapping):
        obj_id = id(obj)
        if obj_id in seen:
            raise ValueError('Circular reference detected')
        seen.add(obj_id)
        try:
            return {
                _sanitize_key(k): _sanitize_json_value(v, seen)
                for k, v in obj.items()
            }
        finally:
            seen.discard(obj_id)
    if isinstance(obj, (list, tuple)):
        obj_id = id(obj)
        if obj_id in seen:
            raise ValueError('Circular reference detected')
        seen.add(obj_id)
        try:
            return [_sanitize_json_value(v, seen) for v in obj]
        finally:
            seen.discard(obj_id)
    return _sanitize_scalar(obj, seen)


def sanitize_json_value(obj: Any) -> Any:  # noqa: ANN401
    """Recursively convert values for strict RFC 8259 JSON serialization.

    Converts non-finite floats and ``Decimal`` values (``NaN``/``Inf``) to
    ``None``, NumPy scalars, ``datetime64``/``timedelta64``, and arrays to
    native Python values, tuples to lists, ``PurePath`` instances to strings,
    and mapping keys to JSON-compatible scalars. Raises ``ValueError`` on
    circular container references.
    """
    return _sanitize_json_value(obj, set())


def dumps_strict_json(
    payload: Any,  # noqa: ANN401
    *,
    sanitize: bool = False,
    indent: int | None = None,
    sort_keys: bool = False,
) -> str:
    """Serialize ``payload`` as strict RFC 8259 JSON (``allow_nan=False``)."""
    data = sanitize_json_value(payload) if sanitize else payload
    return json.dumps(data, allow_nan=False, indent=indent, sort_keys=sort_keys)


def atomic_write_json(  # noqa: PLR0913
    path: str | Path,
    payload: Any,  # noqa: ANN401
    *,
    sanitize: bool = False,
    indent: int | None = 2,
    sort_keys: bool = False,
    reject_symlinks: bool = True,
    suffix: str = '.tmp',
    mode: int | None = None,
) -> Path:
    """Atomically write strict RFC 8259 JSON to ``path``."""
    dest = Path(path)
    if reject_symlinks:
        from openhydronet.utils.safety import (  # noqa: PLC0415
            assert_no_symlink_components,
        )

        dest = assert_no_symlink_components(dest, label='JSON output path')
    serialized = dumps_strict_json(
        payload, sanitize=sanitize, indent=indent, sort_keys=sort_keys
    )
    with atomic_write_path(dest, suffix=suffix, mode=mode) as tmp_path:
        tmp_path.write_text(serialized, encoding='utf-8')
    return dest


def _mkdir_private_hierarchy(resolved: Path) -> None:
    """Create ``resolved`` with 0o700, keeping cache-root subdirs private."""
    cache_root: Path | None = None
    with contextlib.suppress(OSError, RuntimeError):
        cache_root = get_cache_root().resolve()
    if cache_root is not None and (
        resolved == cache_root or resolved.is_relative_to(cache_root)
    ):
        cache_root.parent.mkdir(parents=True, exist_ok=True)
        cur = cache_root
        cur.mkdir(mode=_PRIVATE_DIR_MODE, exist_ok=True)
        for part in resolved.relative_to(cache_root).parts:
            cur /= part
            cur.mkdir(mode=_PRIVATE_DIR_MODE, exist_ok=True)
    else:
        resolved.parent.mkdir(parents=True, exist_ok=True)
        resolved.mkdir(mode=_PRIVATE_DIR_MODE, exist_ok=True)


def _verify_private_dir_posix(
    resolved: Path, *, auto_chmod: bool, label: str
) -> None:
    """Verify ownership and 0o700 permissions via an ``O_NOFOLLOW`` dir fd."""
    open_flags = (
        os.O_RDONLY
        | getattr(os, 'O_DIRECTORY', 0)
        | getattr(os, 'O_NOFOLLOW', 0)
    )
    try:
        fd = os.open(resolved, open_flags)
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOTDIR):
            raise PermissionError(
                f'{label} is not a directory: {resolved}'
            ) from exc
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISDIR(st.st_mode):
            raise PermissionError(f'{label} is not a directory: {resolved}')
        if st.st_uid != os.geteuid():
            raise PermissionError(
                f'{label} is not owned by current user: {resolved}'
            )
        if (st.st_mode & _GROUP_OTHER_MASK) == 0:
            return
        if not auto_chmod:
            raise PermissionError(
                f'{label} is accessible by group/others: {resolved}'
            )
        os.fchmod(fd, _PRIVATE_DIR_MODE)
        if (os.fstat(fd).st_mode & _GROUP_OTHER_MASK) != 0:
            raise PermissionError(
                f'Failed to restrict {label} permissions to 0o700: {resolved}'
            )
    finally:
        os.close(fd)


def ensure_private_cache_dir(
    path: str | Path,
    *,
    auto_chmod: bool = False,
    label: str = 'cache directory',
) -> Path:
    """Create and verify a user-private (0o700) non-symlink cache directory."""
    from openhydronet.utils.safety import (  # noqa: PLC0415
        validate_safe_directory,
    )

    resolved = validate_safe_directory(path, label=label)
    try:
        pre_stat = resolved.lstat()
    except FileNotFoundError:
        pre_stat = None
    if pre_stat is not None and not stat.S_ISDIR(pre_stat.st_mode):
        raise PermissionError(f'{label} is not a directory: {resolved}')

    _mkdir_private_hierarchy(resolved)

    if hasattr(os, 'geteuid') and hasattr(os, 'fchmod'):
        _verify_private_dir_posix(resolved, auto_chmod=auto_chmod, label=label)
        return resolved

    st = resolved.lstat()
    if is_link_or_junction(resolved) or not stat.S_ISDIR(st.st_mode):
        raise PermissionError(f'{label} is not a directory: {resolved}')
    return resolved


__all__ = [
    'ATTRIBUTES_ZARR_NAME',
    'SCALER_ZARR_NAME',
    'STREAMFLOW_ZARR_NAME',
    'TIMESERIES_ZARR_NAME',
    'WINDOWS_RESERVED_NAMES',
    'atomic_replace_file',
    'atomic_write_json',
    'atomic_write_path',
    'dumps_strict_json',
    'ensure_private_cache_dir',
    'get_cache_root',
    'is_dangerous_root',
    'is_gcs_uri',
    'is_link_or_junction',
    'is_zarr_dir',
    'normalize_gcs_uri',
    'sanitize_json_value',
    'validate_safe_path_segment',
]
