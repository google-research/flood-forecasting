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
"""Lightweight shared I/O, locking, and scalar helpers for ``frontend/``.

Kept free of heavy scientific imports (no NumPy/pandas/xarray) and free of
sibling ``frontend.*`` imports so any frontend module can depend on it without
circular imports.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import threading
import uuid
import weakref
from collections.abc import Mapping
from datetime import date, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from openhydronet.maas.config import parse_finite_float
from openhydronet.utils.file_paths import (
    WINDOWS_RESERVED_NAMES,
    atomic_write_path,
    is_dangerous_root,
    sanitize_json_value,
)
from openhydronet.utils.file_paths import (
    atomic_write_json as _oh_atomic_write_json,
)
from openhydronet.utils.safety import (
    assert_no_symlink_components,
    is_link_or_junction,
    read_nofollow_regular_bytes,
    safe_rmtree,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from collections.abc import Set as AbstractSet

DEFAULT_MAX_READ_BYTES: int = 64 * 1024 * 1024
_DEFAULT_MAX_JSON_DEPTH: int = 32
_MAX_FILENAME_TOKEN_LEN: int = 120
_ASCII_PRINTABLE_MIN: int = 32
_ASCII_DEL: int = 127
_ZARR_FORMAT_V2: int = 2
_ZARR_FORMAT_V3: int = 3
_ISO_DATE_PREFIX_RE = re.compile(
    r'^(\d{4})[-/](\d{2})[-/](\d{2})'
    r'(?:[T\s]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?$'
)


class WeakLock:
    """Weak-referenceable wrapper around a re-entrant ``threading.RLock``.

    CPython 3.12's ``_thread.lock`` / ``_thread.RLock`` objects do not support
    weak references directly.
    """

    __slots__ = ('__weakref__', '_lock')

    def __init__(self) -> None:
        self._lock = threading.RLock()

    def __enter__(self) -> None:
        self._lock.acquire()

    def __exit__(self, *_exc: object) -> None:
        self._lock.release()


class KeyedLockPool:
    """Thread-safe pool of weak-referenced re-entrant locks keyed by string."""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._locks: weakref.WeakValueDictionary[str, WeakLock] = (
            weakref.WeakValueDictionary()
        )

    def get(self, key: str) -> WeakLock:
        """Return the live :class:`WeakLock` for ``key``, creating if absent."""
        with self._guard:
            lock = self._locks.get(key) or WeakLock()
            self._locks[key] = lock
            return lock


_ZARR_LOCK_POOL = KeyedLockPool()


@contextlib.contextmanager
def zarr_path_lock(path: Path | str) -> Iterator[None]:
    """Acquire the process-wide per-path re-entrant lock for ``path``."""
    lock = _ZARR_LOCK_POOL.get(str(Path(path).expanduser().resolve()))
    with lock:
        yield


def atomic_write_text(
    path: Path | str,
    text: str,
    *,
    reject_symlinks: bool = True,
    suffix: str = '.tmp',
    mode: int | None = None,
) -> Path:
    """Atomically write UTF-8 ``text`` to ``path`` via a sibling temp file."""
    dest = (
        assert_no_symlink_components(path, label='output path')
        if reject_symlinks
        else Path(path)
    )
    with atomic_write_path(dest, suffix=suffix, mode=mode) as tmp_path:
        tmp_path.write_text(text, encoding='utf-8')
    return dest


def atomic_write_json(  # noqa: PLR0913
    path: Path | str,
    payload: object,
    *,
    sanitize_non_finite: bool = True,
    indent: int | None = 2,
    sort_keys: bool = False,
    reject_symlinks: bool = True,
    suffix: str = '.tmp',
) -> Path:
    """Atomically write strict RFC 8259 JSON to ``path``."""
    return _oh_atomic_write_json(
        path,
        payload,
        sanitize=sanitize_non_finite,
        indent=indent,
        sort_keys=sort_keys,
        reject_symlinks=reject_symlinks,
        suffix=suffix,
    )


def read_text_nofollow(
    path: Path | str,
    *,
    max_bytes: int | None = DEFAULT_MAX_READ_BYTES,
    missing_ok: bool = False,
    label: str = 'file',
) -> str | None:
    """Read a UTF-8 regular file without following symlinks or junctions."""
    raw = read_nofollow_regular_bytes(
        path, max_bytes=max_bytes, missing_ok=missing_ok, label=label
    )
    return None if raw is None else raw.decode('utf-8')


def _reject_json_constant(token: str) -> Any:  # noqa: ANN401
    raise ValueError(f'Non-finite JSON constant not allowed: {token!r}')


def read_json_nofollow(
    path: Path | str,
    *,
    max_bytes: int | None = DEFAULT_MAX_READ_BYTES,
    missing_ok: bool = False,
    reject_non_finite: bool = False,
    label: str = 'JSON file',
) -> Any:  # noqa: ANN401
    """Read and parse a regular JSON file without following symlinks."""
    text = read_text_nofollow(
        path, max_bytes=max_bytes, missing_ok=missing_ok, label=label
    )
    if text is None:
        return None
    return json.loads(
        text,
        parse_constant=_reject_json_constant if reject_non_finite else None,
    )


def _sanitize_bounded(obj: object, depth: int, max_depth: int) -> Any:  # noqa: ANN401
    if depth > max_depth:
        raise ValueError(
            f'sanitize_for_json exceeded maximum recursion depth ({max_depth}).'
        )
    if isinstance(obj, Mapping):
        return {
            str(k): _sanitize_bounded(v, depth + 1, max_depth)
            for k, v in obj.items()
        }
    if isinstance(obj, (list, tuple)):
        return [_sanitize_bounded(v, depth + 1, max_depth) for v in obj]
    if type(obj).__module__ == 'numpy' and type(obj).__name__ == 'ndarray':
        if getattr(obj, 'ndim', None) == 0:
            return _sanitize_bounded(obj.item(), depth + 1, max_depth)  # type: ignore[attr-defined]
        return _sanitize_bounded(obj.tolist(), depth + 1, max_depth)  # type: ignore[attr-defined]
    return sanitize_json_value(obj)


def sanitize_for_json(
    obj: object, *, max_depth: int | None = _DEFAULT_MAX_JSON_DEPTH
) -> Any:  # noqa: ANN401
    """Convert non-finite floats and NumPy values for strict RFC 8259 JSON."""
    if max_depth is None:
        return sanitize_json_value(obj)
    if max_depth < 0:
        raise ValueError(f'max_depth must be non-negative, got {max_depth}.')
    return _sanitize_bounded(obj, 0, max_depth)


def decode_coord(val: object) -> str:
    """Decode a Zarr coordinate element (bytes, str, or scalar) into str."""
    if isinstance(val, (bytes, bytearray, memoryview)):
        return bytes(val).decode('utf-8', errors='replace')
    return str(val)


finite_float = parse_finite_float


def clean_float(val: object, *, decimals: int | None = 4) -> float | None:
    """Convert a numeric value (not str/bool) to a rounded finite float."""
    if isinstance(val, (str, bytes)):
        return None
    if getattr(val, 'size', None) == 1 and callable(getattr(val, 'item', None)):
        val = val.item()  # type: ignore[union-attr]
    fval = parse_finite_float(val)
    return (
        None
        if fval is None
        else (fval if decimals is None else round(fval, decimals))
    )


def require_finite_float(val: object, *, name: str = 'value') -> float:
    """Convert ``val`` to a finite float or raise ``ValueError``."""
    fval = parse_finite_float(val)
    if fval is None:
        raise ValueError(f'{name} must be a finite number, got {val!r}.')
    return fval


def has_control_chars(value: str) -> bool:
    """Return True if ``value`` contains any ASCII control character."""
    return any(
        ord(ch) < _ASCII_PRINTABLE_MIN or ord(ch) == _ASCII_DEL for ch in value
    )


def walk_dir_bytes(
    root_dir: Path, skip_dirs: AbstractSet[str] | None = None
) -> int:
    """Sum regular non-symlink/junction file sizes under ``root_dir``."""
    if is_link_or_junction(root_dir) or not root_dir.is_dir():
        return 0
    total = 0
    for root, dirs, files in os.walk(root_dir, followlinks=False):
        root_path = Path(root)
        dirs[:] = [
            d
            for d in dirs
            if not is_link_or_junction(root_path / d)
            and (skip_dirs is None or str(root_path / d) not in skip_dirs)
        ]
        for fname in files:
            fpath = root_path / fname
            with contextlib.suppress(OSError):
                if not is_link_or_junction(fpath) and fpath.is_file():
                    total += fpath.stat().st_size
    return total


def _is_regular_marker(directory: Path, name: str) -> bool:
    marker = directory / name
    return not is_link_or_junction(marker) and marker.is_file()


def probe_local_zarr(path: Path) -> tuple[bool, int | None, bool]:
    """Return ``(exists, zarr_format, consolidated)`` for a local Zarr dir."""
    if is_link_or_junction(path) or not path.is_dir():
        return False, None, False
    if _is_regular_marker(path, 'zarr.json'):
        return True, _ZARR_FORMAT_V3, False
    if _is_regular_marker(path, '.zmetadata'):
        return True, _ZARR_FORMAT_V2, True
    if _is_regular_marker(path, '.zgroup'):
        return True, _ZARR_FORMAT_V2, False
    return False, None, False


def atomic_swap_zarr_dir(
    stage_dir: Path,
    target_dir: Path,
    *,
    lock_path: Path | None = None,
    on_swapped: Callable[[], object] | None = None,
) -> None:
    """Atomically swap sibling ``stage_dir`` into ``target_dir`` with backup."""
    resolved_target = assert_no_symlink_components(
        target_dir, label='Zarr target'
    )
    resolved_stage = assert_no_symlink_components(
        stage_dir, label='Zarr staging dir'
    )
    if is_dangerous_root(target_dir) or is_dangerous_root(resolved_target):
        raise ValueError(f'Refusing dangerous root Zarr target: {target_dir}')
    if (
        resolved_stage == resolved_target
        or resolved_stage.parent != resolved_target.parent
    ):
        raise ValueError(
            f'Zarr staging dir {stage_dir} must be a sibling of {target_dir}.'
        )
    bak_dir = resolved_target.with_name(
        f'.{resolved_target.name}.bak.{uuid.uuid4().hex[:12]}'
    )
    with zarr_path_lock(lock_path or resolved_target):
        if is_link_or_junction(resolved_target) or is_link_or_junction(
            resolved_stage
        ):
            raise ValueError(
                f'Refusing symlink or junction Zarr swap: {resolved_target}'
            )
        had_existing = resolved_target.exists()
        if had_existing and not resolved_target.is_dir():
            raise ValueError(
                f'Zarr target exists and is not a directory: {resolved_target}'
            )
        if had_existing:
            resolved_target.replace(bak_dir)
        try:
            resolved_stage.replace(resolved_target)
        except BaseException:
            if (
                had_existing
                and not resolved_target.exists()
                and bak_dir.exists()
                and not is_link_or_junction(bak_dir)
            ):
                bak_dir.replace(resolved_target)
            raise
        try:
            if on_swapped is not None:
                on_swapped()
        finally:
            if had_existing and (
                bak_dir.exists() or is_link_or_junction(bak_dir)
            ):
                safe_rmtree(
                    bak_dir,
                    root=resolved_target.parent,
                    direct_child_only=True,
                    label='Zarr backup',
                )


def parse_iso_calendar_date(raw_val: object) -> date | None:
    """Parse an ISO calendar date/timestamp into a ``datetime.date`` or None."""
    try:
        if isinstance(raw_val, datetime):
            res = raw_val.date()
            return res if type(res) is date else None
        if isinstance(raw_val, date):
            return raw_val if isinstance(raw_val.year, int) else None
        match = _ISO_DATE_PREFIX_RE.match(str(raw_val or '').strip())
        return (
            date(int(match[1]), int(match[2]), int(match[3])) if match else None
        )
    except ValueError:
        return None


def format_date_str(ts: object) -> str:
    """Format a date- or timestamp-like value as ``YYYY-MM-DD``."""
    parsed = parse_iso_calendar_date(ts)
    if parsed is None:
        raise ValueError(f'Invalid date value: {ts!r}')
    return parsed.isoformat()


def lru_set[K, V](
    cache: dict[K, V], key: K, value: V, max_entries: int
) -> None:
    """Insert or refresh ``key`` in ``cache`` with bounded LRU eviction."""
    cache.pop(key, None)
    while cache and len(cache) >= max_entries:
        cache.pop(next(iter(cache)))
    if max_entries > 0:
        cache[key] = value


def normalize_user_key(username: str | None, *, default: str = 'guest') -> str:
    """Return a canonical stripped lowercase profile username key."""
    return (username or default).strip().lower() or default


def sanitize_filename_token(raw: str, *, fallback: str = 'basin') -> str:
    """Sanitize ``raw`` into a collision-free ASCII filename stem."""
    text = str(raw).strip()
    cleaned = ''.join(
        ch for ch in text if (ch.isascii() and ch.isalnum()) or ch in ('_', '-')
    )
    stem = cleaned or fallback
    base = stem.split('.', 1)[0].lower()
    needs_suffix = (
        not text
        or cleaned != text
        or len(stem) > _MAX_FILENAME_TOKEN_LEN
        or stem in ('.', '..')
        or stem.startswith('.')
        or base in WINDOWS_RESERVED_NAMES
    )
    if not needs_suffix:
        return stem
    digest = hashlib.sha256(text.encode('utf-8')).hexdigest()[:8]
    max_stem = _MAX_FILENAME_TOKEN_LEN - len(digest) - 1
    truncated = stem[:max_stem].lstrip('.') or fallback[:max_stem]
    if not truncated or truncated.startswith('.'):
        truncated = 'basin'
    return f'{truncated}_{digest}'


__all__ = [
    'DEFAULT_MAX_READ_BYTES',
    'KeyedLockPool',
    'WeakLock',
    'atomic_swap_zarr_dir',
    'atomic_write_json',
    'atomic_write_text',
    'clean_float',
    'decode_coord',
    'finite_float',
    'format_date_str',
    'has_control_chars',
    'lru_set',
    'normalize_user_key',
    'parse_iso_calendar_date',
    'probe_local_zarr',
    'read_json_nofollow',
    'read_text_nofollow',
    'require_finite_float',
    'sanitize_filename_token',
    'sanitize_for_json',
    'walk_dir_bytes',
    'zarr_path_lock',
]
