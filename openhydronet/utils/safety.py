# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Shared filesystem, symlink, and SSRF safety helpers for OpenHydroNet."""

from __future__ import annotations

import contextlib
import errno
import ipaddress
import os
import shutil
import socket
import stat
import sys
import tempfile
from pathlib import Path
from typing import Literal, overload
from urllib.parse import urlsplit

from openhydronet.utils.file_paths import is_dangerous_root, is_link_or_junction
from openhydronet.utils.http import validate_https_url

__all__ = [
    'assert_no_symlink_components',
    'assert_safe_sqlite_path',
    'is_link_or_junction',
    'open_nofollow_regular_fd',
    'read_nofollow_regular_bytes',
    'resolve_public_https_ips',
    'safe_rmtree',
    'validate_public_https_url',
    'validate_regular_file',
    'validate_safe_directory',
]

_POSIX_TMP_DIR = Path('/', 'tmp')
_POSIX_PRIVATE_TMP_DIR = Path('/', 'private', 'tmp')

_POSIX_SYSTEM_SUBTREES: tuple[Path, ...] = (
    Path('/etc'),
    Path('/private/etc'),
    Path('/bin'),
    Path('/sbin'),
    Path('/lib'),
    Path('/lib64'),
    Path('/usr/bin'),
    Path('/usr/sbin'),
    Path('/usr/lib'),
    Path('/usr/lib64'),
    Path('/usr/share'),
    Path('/boot'),
    Path('/dev'),
    Path('/proc'),
    Path('/sys'),
    Path('/root'),
    Path('/System'),
    Path('/Library'),
    Path('/Applications'),
)

_POSIX_EXACT_UNSAFE: tuple[Path, ...] = (
    Path('/'),
    Path('/usr'),
    Path('/var'),
    Path('/private'),
    Path('/private/var'),
    _POSIX_TMP_DIR,
    _POSIX_PRIVATE_TMP_DIR,
    Path('/home'),
    Path('/Users'),
)

_WINDOWS_SYSTEM_ENV_VARS: tuple[str, ...] = (
    'SYSTEMROOT',
    'SystemRoot',
    'WINDIR',
    'ProgramFiles',
    'ProgramFiles(x86)',
    'ProgramData',
)

_SQLITE_SIDECAR_SUFFIXES: tuple[str, ...] = ('-wal', '-shm', '-journal')
_NAT64_WELL_KNOWN_PREFIX = ipaddress.IPv6Network('64:ff9b::/96')
_NAT64_LOCAL_PREFIX = ipaddress.IPv6Network('64:ff9b:1::/48')


def _expand_raw_and_resolved(candidates: tuple[Path, ...]) -> frozenset[Path]:
    """Return raw and resolved ``Path`` objects for existing/named roots."""
    expanded: set[Path] = set()
    for p in candidates:
        expanded.add(p)
        try:
            expanded.add(p.resolve())
        except OSError:
            continue
    return frozenset(expanded)


def _system_subtrees() -> frozenset[Path]:
    """Return platform-appropriate protected OS directory subtrees."""
    if sys.platform == 'win32':
        raw = tuple(
            Path(val)
            for var in _WINDOWS_SYSTEM_ENV_VARS
            if (val := os.environ.get(var, '').strip())
        )
        return _expand_raw_and_resolved(raw)
    return _expand_raw_and_resolved(_POSIX_SYSTEM_SUBTREES)


def _exact_unsafe_roots() -> frozenset[Path]:
    """Return exact directories that may never be used as storage roots."""
    tmp_root = Path(tempfile.gettempdir())
    if sys.platform == 'win32':
        return _expand_raw_and_resolved((tmp_root,))
    return _expand_raw_and_resolved((*_POSIX_EXACT_UNSAFE, tmp_root))


def _os_boundary_prefixes() -> frozenset[Path]:
    """Return OS-managed prefix dirs that may themselves be OS symlinks.

    On macOS, ``/var -> /private/var`` and ``/tmp -> /private/tmp`` are OS
    symlinks; user-created symlinks *beneath* them are still rejected.
    """
    candidates = (
        Path('/var'),
        _POSIX_TMP_DIR,
        Path('/private'),
        Path('/private/var'),
        _POSIX_PRIVATE_TMP_DIR,
    )
    prefixes = set(_expand_raw_and_resolved(candidates))
    tmp_path = Path(tempfile.gettempdir())
    prefixes.add(tmp_path)
    prefixes.update(tmp_path.parents)
    try:
        tmp_resolved = tmp_path.resolve()
        prefixes.add(tmp_resolved)
        prefixes.update(tmp_resolved.parents)
    except OSError:
        pass
    return frozenset(prefixes)


def assert_no_symlink_components(
    path: Path | str,
    *,
    label: str = 'path',
    allow_os_prefix_symlinks: bool = True,
) -> Path:
    """Reject ``..`` traversal and user symlinks/junctions along ``path``.

    Walks raw (un-normalized) path components *before* lexical collapse so
    patterns like ``<dir>/sym/../target`` cannot hide a symlinked ancestor.

    Args:
        path: Local filesystem path to inspect.
        label: Human-readable label for error messages.
        allow_os_prefix_symlinks: Whether OS-managed prefix symlinks (such as
            macOS ``/var -> /private/var`` or ``/tmp -> /private/tmp``) are
            permitted above user directories.

    Returns:
        The resolved ``Path`` after verifying no disallowed symlinks exist.

    Raises:
        ValueError: If ``path`` contains ``..``, is drive-relative, or
            traverses a symlink/junction.
    """
    raw = Path(path).expanduser()
    if raw.drive and not raw.root:
        raise ValueError(f'{label} must not be a drive-relative path: {path}')
    if '..' in raw.parts:
        raise ValueError(
            f'{label} must not contain parent traversal (..): {path}'
        )

    if raw.is_absolute():
        cur = Path(raw.anchor)
        parts = raw.parts[1:]
    else:
        cur = Path.cwd()
        parts = raw.parts

    os_prefixes = _os_boundary_prefixes() if allow_os_prefix_symlinks else ()
    for part in parts:
        if part in ('', '.'):
            continue
        cur = cur / part
        if is_link_or_junction(cur) and cur not in os_prefixes:
            raise ValueError(f'{label} must not traverse a symlink: {cur}')

    return cur.resolve()


def _user_root_dirs() -> frozenset[Path]:
    """Return resolved cwd, home, and system temp root directories."""
    roots: set[Path] = set()
    for candidate in (Path.cwd(), Path.home(), Path(tempfile.gettempdir())):
        with contextlib.suppress(OSError):
            roots.add(candidate.resolve())
    return frozenset(roots)


def _assert_not_in_subtrees(
    path: Path, subtrees: frozenset[Path], *, label: str
) -> None:
    """Raise ``ValueError`` if ``path`` is inside any protected OS subtree."""
    for protected in subtrees:
        if path == protected or path.is_relative_to(protected):
            raise ValueError(
                f'Refusing to use system directory as {label}: {path}'
            )


def validate_safe_directory(
    path: Path | str,
    *,
    label: str = 'directory',
) -> Path:
    """Validate that ``path`` is a safe, non-symlink, non-system directory.

    Blocks filesystem roots, home directory, current working directory,
    temporary root directories, parent traversal (``..``), drive-relative
    paths, symlink/junction ancestors, and protected Linux, macOS, and Windows
    OS subtrees.

    Args:
        path: Candidate directory path.
        label: Human-readable label for error messages.

    Returns:
        The resolved safe ``Path``.

    Raises:
        ValueError: If ``path`` is empty, traverses a symlink, or targets a
            dangerous root or protected OS directory.
    """
    if isinstance(path, str) and not path.strip():
        raise ValueError(f'{label} must be a non-empty path.')
    raw = Path(path).expanduser()

    subtrees = _system_subtrees()
    _assert_not_in_subtrees(raw, subtrees, label=label)

    resolved = assert_no_symlink_components(raw, label=label)

    if resolved in _user_root_dirs():
        raise ValueError(
            f'Refusing to use dangerous root (current working directory, '
            f'home directory, or system temp root) as {label}: {resolved}. '
            'Pass a dedicated subdirectory instead '
            '(e.g. ~/.cache/openhydronet/data or ./hydrography_data).'
        )

    if is_dangerous_root(resolved):
        raise ValueError(
            f'Refusing to use dangerous root as {label}: {resolved}'
        )

    exact_unsafe = _exact_unsafe_roots()
    if raw in exact_unsafe or resolved in exact_unsafe:
        raise ValueError(
            f'Refusing to use protected directory as {label}: {resolved}'
        )

    _assert_not_in_subtrees(resolved, subtrees, label=label)
    return resolved


def validate_regular_file(
    path: Path | str,
    *,
    label: str = 'file',
) -> Path:
    """Validate no symlink components and verify ``path`` is a regular file.

    Args:
        path: Local file path to inspect.
        label: Human-readable label for error messages.

    Returns:
        The resolved ``Path`` after verifying it is an existing regular file.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If ``path`` traverses a symlink/junction or is not a
            regular file (e.g. directory or FIFO).
    """
    resolved = assert_no_symlink_components(path, label=label)
    if is_link_or_junction(resolved):
        raise ValueError(f'Refusing symlink {label}: {resolved}')
    st = resolved.lstat()
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise ValueError(f'{label} must be a regular file: {resolved}')
    return resolved


def _parse_ip_literal(
    host: str,
) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """Return an ``ip_address`` if ``host`` is an IP literal, else ``None``."""
    cleaned = host.split('%', 1)[0].strip('[]')
    try:
        addr = ipaddress.ip_address(cleaned)
    except ValueError:
        return None
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return addr.ipv4_mapped
    return addr


def _is_non_public_address(
    addr: ipaddress.IPv4Address | ipaddress.IPv6Address,
) -> bool:
    """Return True if ``addr`` is private, loopback, NAT64, or reserved."""
    if isinstance(addr, ipaddress.IPv6Address):
        if addr.ipv4_mapped is not None:
            return _is_non_public_address(addr.ipv4_mapped)
        if addr in _NAT64_WELL_KNOWN_PREFIX or addr in _NAT64_LOCAL_PREFIX:
            return True
        if addr.sixtofour is not None and _is_non_public_address(
            addr.sixtofour
        ):
            return True
        if addr.teredo is not None:
            server_ip, client_ip = addr.teredo
            if _is_non_public_address(server_ip) or _is_non_public_address(
                client_ip
            ):
                return True
    return (
        not addr.is_global
        or addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


def _is_non_public_ip(ip_str: str) -> bool:
    """Return True if ``ip_str`` is non-public (private/multicast/reserved)."""
    addr = _parse_ip_literal(ip_str)
    return addr is None or _is_non_public_address(addr)


def _resolve_public_ips_for_host(
    host: str, port: int, *, label: str
) -> tuple[str, ...]:
    """Resolve ``host`` and verify all DNS results are globally routable."""
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ValueError(
            f'Failed to resolve host for {label}: {host!r}'
        ) from exc

    if not infos:
        raise ValueError(f'No DNS records found for {label}: {host!r}')

    ips: list[str] = []
    for info in infos:
        ip_text = str(info[4][0])
        if _is_non_public_ip(ip_text):
            raise ValueError(
                f'{label} resolves to non-public IP {ip_text!r} for {host!r}'
            )
        if ip_text not in ips:
            ips.append(ip_text)
    return tuple(ips)


def _validate_https_host_and_parse(
    url: str,
    *,
    label: str,
) -> tuple[str, str, int, ipaddress.IPv4Address | ipaddress.IPv6Address | None]:
    """Validate HTTPS syntax, local hosts, and IP literals."""
    if not isinstance(url, str) or '::' in url:
        raise ValueError(f'{label} must be a plain https:// URL without "::".')
    validated = validate_https_url(url, require_https=True, label=label)
    parsed = urlsplit(validated)
    host = (parsed.hostname or '').strip().rstrip('.').lower()
    if not host:
        raise ValueError(f'{label} must include a valid hostname.')
    if host in {'localhost', 'localhost.localdomain'} or host.endswith(
        ('.localhost', '.local')
    ):
        raise ValueError(f'{label} must not target localhost: {host!r}')

    literal = _parse_ip_literal(host)
    if literal is not None and _is_non_public_address(literal):
        raise ValueError(
            f'{label} must target a public IP address, got {host!r}'
        )
    return validated, host, parsed.port or 443, literal


def resolve_public_https_ips(
    url: str,
    *,
    label: str = 'https:// URL',
) -> tuple[str, tuple[str, ...]]:
    """Validate ``url`` and return ``(validated_url, resolved_public_ips)``.

    Allows callers to validate once and pin outbound connections to the
    verified IP addresses without performing a second DNS lookup.

    Args:
        url: Candidate URL string.
        label: Context label included in error messages.

    Returns:
        Tuple of ``(validated_url, public_ip_strings)``.

    Raises:
        ValueError: If ``url`` violates any HTTPS or public-host restriction.
    """
    validated, host, port, literal = _validate_https_host_and_parse(
        url, label=label
    )
    if literal is not None:
        return validated, (str(literal),)
    return validated, _resolve_public_ips_for_host(host, port, label=label)


def validate_public_https_url(
    url: str,
    *,
    label: str = 'https:// URL',
    resolve_dns: bool = True,
) -> str:
    """Validate that ``url`` is an HTTPS URL pointing to a public host.

    Rejects non-HTTPS schemes, ``fsspec`` protocol chaining (``::``), embedded
    credentials (``user:pass@``), missing hostnames, private/loopback/link-local
    IP literals, and (when ``resolve_dns=True``) hostnames resolving to any
    non-public IP address.

    Args:
        url: Candidate URL string.
        label: Context label included in error messages.
        resolve_dns: When True, resolve the hostname via ``socket.getaddrinfo``
            and reject any non-public IP address.

    Returns:
        The validated URL string.

    Raises:
        ValueError: If ``url`` violates any HTTPS or public-host restriction.
    """
    if resolve_dns:
        validated, _ = resolve_public_https_ips(url, label=label)
        return validated
    validated, _, _, _ = _validate_https_host_and_parse(url, label=label)
    return validated


def _assert_regular_fd(fd: int, path: Path) -> None:
    """Raise ``ValueError`` if open descriptor ``fd`` is not a regular file."""
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f'Refusing to open non-regular file: {path}')


def open_nofollow_regular_fd(
    path: Path,
    *,
    flags: int | None = None,
    mode: int = 0o600,
) -> int:
    """Open ``path`` refusing symlinks, FIFOs, and non-regular files.

    Sets ``O_NOFOLLOW``, ``O_NONBLOCK`` (so FIFOs fail immediately instead of
    blocking), and Windows ``O_BINARY``, then verifies ``S_ISREG`` on the
    opened file descriptor via ``os.fstat``.

    Args:
        path: Local file path to open.
        flags: Base ``os.open`` flags (defaults to ``os.O_RDONLY``).
        mode: File creation mode when ``O_CREAT`` is in ``flags``.

    Returns:
        Open integer file descriptor. Caller must close it.

    Raises:
        ValueError: If the opened target is a symlink or non-regular file.
        OSError: If opening fails (e.g. ``FileNotFoundError``, ``ELOOP``).
    """
    base_flags = os.O_RDONLY if flags is None else flags
    open_flags = (
        base_flags
        | getattr(os, 'O_NOFOLLOW', 0)
        | getattr(os, 'O_NONBLOCK', 0)
        | getattr(os, 'O_BINARY', 0)
    )
    if is_link_or_junction(path):
        raise ValueError(f'Refusing to open symlink: {path}')
    fd = os.open(path, open_flags, mode)
    try:
        _assert_regular_fd(fd, path)
    except BaseException:
        os.close(fd)
        raise
    return fd


def _open_nofollow_for_read(
    path: Path | str,
    *,
    check_ancestors: bool,
    missing_ok: bool,
    label: str,
) -> int | None:
    """Validate path and open a regular non-symlink fd, or None if missing."""
    if check_ancestors:
        target = assert_no_symlink_components(path, label=label)
    else:
        target = Path(path)
        if is_link_or_junction(target):
            raise ValueError(f'Refusing to open symlink: {target}')

    try:
        return open_nofollow_regular_fd(target)
    except FileNotFoundError:
        if missing_ok:
            return None
        raise
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f'Refusing to open symlink: {target}') from exc
        if exc.errno == errno.EISDIR:
            raise ValueError(
                f'Refusing to open non-regular file: {target}'
            ) from exc
        raise


@overload
def read_nofollow_regular_bytes(
    path: Path | str,
    *,
    max_bytes: int | None = None,
    missing_ok: Literal[False] = False,
    label: str = 'file',
    check_ancestors: bool = True,
    return_stat: Literal[False] = False,
) -> bytes: ...


@overload
def read_nofollow_regular_bytes(
    path: Path | str,
    *,
    max_bytes: int | None = None,
    missing_ok: Literal[True],
    label: str = 'file',
    check_ancestors: bool = True,
    return_stat: Literal[False] = False,
) -> bytes | None: ...


@overload
def read_nofollow_regular_bytes(
    path: Path | str,
    *,
    max_bytes: int | None = None,
    missing_ok: Literal[False] = False,
    label: str = 'file',
    check_ancestors: bool = True,
    return_stat: Literal[True],
) -> tuple[bytes, os.stat_result]: ...


@overload
def read_nofollow_regular_bytes(
    path: Path | str,
    *,
    max_bytes: int | None = None,
    missing_ok: Literal[True],
    label: str = 'file',
    check_ancestors: bool = True,
    return_stat: Literal[True],
) -> tuple[bytes, os.stat_result] | tuple[None, None]: ...


@overload
def read_nofollow_regular_bytes(
    path: Path | str,
    *,
    max_bytes: int | None = None,
    missing_ok: bool = False,
    label: str = 'file',
    check_ancestors: bool = True,
    return_stat: bool = False,
) -> bytes | tuple[bytes, os.stat_result] | tuple[None, None] | None: ...


def read_nofollow_regular_bytes(  # noqa: PLR0913
    path: Path | str,
    *,
    max_bytes: int | None = None,
    missing_ok: bool = False,
    label: str = 'file',
    check_ancestors: bool = True,
    return_stat: bool = False,
) -> bytes | tuple[bytes, os.stat_result] | tuple[None, None] | None:
    """Read bytes from a regular non-symlink file with an optional size cap."""
    if max_bytes is not None and (
        isinstance(max_bytes, bool)
        or not isinstance(max_bytes, int)
        or max_bytes < 0
    ):
        raise ValueError(
            f'max_bytes must be a non-negative integer, got {max_bytes!r}.'
        )
    fd = _open_nofollow_for_read(
        path,
        check_ancestors=check_ancestors,
        missing_ok=missing_ok,
        label=label,
    )
    if fd is None:
        return (None, None) if return_stat else None

    try:
        st = os.fstat(fd)
        if max_bytes is not None and st.st_size > max_bytes:
            raise ValueError(
                f'{label} exceeds maximum allowed size ({max_bytes} bytes)'
            )
        with os.fdopen(fd, 'rb') as handle:
            fd = -1
            data = (
                handle.read(max_bytes + 1)
                if max_bytes is not None
                else handle.read()
            )
    finally:
        if fd >= 0:
            os.close(fd)

    if max_bytes is not None and len(data) > max_bytes:
        raise ValueError(
            f'{label} exceeds maximum allowed size ({max_bytes} bytes)'
        )
    return (data, st) if return_stat else data


def assert_safe_sqlite_path(
    db_path: Path | str,
    *,
    label: str = 'SQLite cache',
) -> Path:
    """Reject symlink components and non-regular SQLite DB or sidecar files."""
    resolved = assert_no_symlink_components(db_path, label=label)
    candidates = (
        resolved,
        *(Path(f'{resolved}{suffix}') for suffix in _SQLITE_SIDECAR_SUFFIXES),
    )
    for cand in candidates:
        if is_link_or_junction(cand):
            raise ValueError(
                f'Refusing symlink or junction {label} path: {cand}'
            )
        try:
            st = cand.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            raise ValueError(f'Refusing non-regular {label} path: {cand}')
    return resolved


def _assert_contained_in_root(
    target: Path | str,
    resolved_target: Path,
    root: Path | str,
    *,
    direct_child_only: bool,
    label: str,
) -> None:
    """Verify ``resolved_target`` is safely contained within ``root``."""
    if isinstance(root, str) and not root.strip():
        raise ValueError('root must be a non-empty path.')
    raw_root = Path(root).expanduser()
    if is_link_or_junction(raw_root):
        raise ValueError(f'Refusing to delete under symlink root: {root}')
    resolved_root = assert_no_symlink_components(raw_root, label='root')
    if resolved_target == resolved_root:
        raise ValueError(
            f'Refusing to remove root {label} itself: {resolved_target}'
        )
    if direct_child_only:
        if resolved_target.parent != resolved_root:
            raise ValueError(
                f'Refusing to remove {label} {target} that is not a '
                f'direct child of {root}'
            )
    elif not resolved_target.is_relative_to(resolved_root):
        raise ValueError(
            f'Refusing to remove {label} {target} outside root {root}'
        )


def safe_rmtree(
    target: Path | str,
    *,
    root: Path | str | None = None,
    direct_child_only: bool = False,
    allow_file: bool = False,
    label: str = 'directory',
) -> None:
    """Safely remove ``target`` after symlink, root, and containment checks."""
    if isinstance(target, str) and not target.strip():
        raise ValueError(f'{label} must be a non-empty path.')
    raw_target = Path(target).expanduser()
    if is_link_or_junction(raw_target):
        raise ValueError(f'Refusing to remove symlink {label}: {target}')
    resolved_target = validate_safe_directory(raw_target, label=label)

    if root is not None:
        _assert_contained_in_root(
            target,
            resolved_target,
            root,
            direct_child_only=direct_child_only,
            label=label,
        )

    if is_link_or_junction(resolved_target):
        raise ValueError(f'Refusing to remove symlink {label}: {target}')
    try:
        st = resolved_target.lstat()
    except FileNotFoundError:
        return
    if stat.S_ISLNK(st.st_mode):
        raise ValueError(f'Refusing to remove symlink {label}: {target}')
    if stat.S_ISREG(st.st_mode) and allow_file:
        resolved_target.unlink()
        return
    if not stat.S_ISDIR(st.st_mode):
        raise ValueError(
            f'Refusing to remove non-directory {label}: {resolved_target}'
        )
    shutil.rmtree(resolved_target)
