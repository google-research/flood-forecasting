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
"""Shared filesystem, symlink, and SSRF safety helpers for ``frontend/``."""

from __future__ import annotations

import ipaddress
import os
import socket
import stat
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

from openhydronet.utils.file_paths import is_dangerous_root
from openhydronet.utils.http import validate_https_url

__all__ = [
    'assert_no_symlink_components',
    'is_link_or_junction',
    'open_nofollow_regular_fd',
    'validate_public_https_url',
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


def is_link_or_junction(path: Path) -> bool:
    """Return True if ``path`` is a symlink or Windows NTFS junction."""
    if path.is_symlink():
        return True
    isjunction = getattr(os.path, 'isjunction', None)
    return bool(isjunction is not None and isjunction(path))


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
        ValueError: If ``path`` contains ``..`` or traverses a symlink/junction.
    """
    raw = Path(path).expanduser()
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


def validate_safe_directory(
    path: Path | str,
    *,
    label: str = 'directory',
) -> Path:
    """Validate that ``path`` is a safe, non-symlink, non-system directory.

    Blocks filesystem roots, home directory, current working directory,
    temporary root directories, parent traversal (``..``), symlink/junction
    ancestors, and protected Linux, macOS, and Windows OS subtrees.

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
    if '..' in raw.parts:
        raise ValueError(
            f'{label} must not contain parent traversal (..): {path}'
        )

    subtrees = _system_subtrees()
    for protected in subtrees:
        if raw == protected or raw.is_relative_to(protected):
            raise ValueError(
                f'Refusing to use system directory as {label}: {raw}'
            )

    resolved = assert_no_symlink_components(raw, label=label)

    if is_dangerous_root(raw) or is_dangerous_root(resolved):
        raise ValueError(
            f'Refusing to use dangerous root as {label}: {resolved}'
        )

    exact_unsafe = _exact_unsafe_roots()
    if raw in exact_unsafe or resolved in exact_unsafe:
        raise ValueError(
            f'Refusing to use protected directory as {label}: {resolved}'
        )

    for protected in subtrees:
        if resolved == protected or resolved.is_relative_to(protected):
            raise ValueError(
                f'Refusing to use system directory as {label}: {resolved}'
            )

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
    """Return True if ``addr`` is private, loopback, multicast, or reserved."""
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


def _assert_host_resolves_public(host: str, port: int, *, label: str) -> None:
    """Verify all DNS results for ``host`` are globally routable IPs."""
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ValueError(
            f'Failed to resolve host for {label}: {host!r}'
        ) from exc

    if not infos:
        raise ValueError(f'No DNS records found for {label}: {host!r}')

    for info in infos:
        ip_text = str(info[4][0])
        if _is_non_public_ip(ip_text):
            raise ValueError(
                f'{label} resolves to non-public IP {ip_text!r} for {host!r}'
            )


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
    if not isinstance(url, str) or '::' in url:
        raise ValueError(f'{label} must be a plain https:// URL without "::".')
    validated = validate_https_url(url, require_https=True, label=label)
    parsed = urlsplit(validated)
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(f'{label} must not contain embedded credentials.')
    host = (parsed.hostname or '').strip().rstrip('.').lower()
    if not host:
        raise ValueError(f'{label} must include a valid hostname.')
    if host in {'localhost', 'localhost.localdomain'} or host.endswith(
        '.localhost'
    ):
        raise ValueError(f'{label} must not target localhost: {host!r}')

    literal = _parse_ip_literal(host)
    if literal is not None:
        if _is_non_public_address(literal):
            raise ValueError(
                f'{label} must target a public IP address, got {host!r}'
            )
        return validated

    if resolve_dns:
        _assert_host_resolves_public(host, parsed.port or 443, label=label)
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
