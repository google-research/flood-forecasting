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
import re
import shutil
import socket
import stat
import sys
import tempfile
from pathlib import Path, PureWindowsPath
from typing import TYPE_CHECKING, Literal, NoReturn, overload, override
from urllib.parse import urljoin, urlsplit, urlunsplit

import requests
from requests.adapters import HTTPAdapter

from openhydronet.utils.file_paths import is_dangerous_root, is_link_or_junction
from openhydronet.utils.http import validate_https_url

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping
    from urllib.parse import SplitResult

__all__ = [
    'PinnedHTTPSAdapter',
    'assert_no_symlink_components',
    'assert_not_system_directory',
    'assert_safe_sqlite_path',
    'is_link_or_junction',
    'open_nofollow_regular_fd',
    'open_pinned_https_stream',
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
_ORCHIDV2_PREFIX = ipaddress.IPv6Network('2001:20::/28')
_BRACKETED_SEGMENT_RE = re.compile(r'\[[^\[\]]*\]')
_DEFAULT_PINNED_TIMEOUT: tuple[float, float] = (15.0, 120.0)
_DEFAULT_MAX_REDIRECTS: int = 5
_REDIRECT_STATUSES: frozenset[int] = frozenset({301, 302, 303, 307, 308})
_SENSITIVE_REDIRECT_HEADERS: frozenset[str] = frozenset(
    {'authorization', 'proxy-authorization', 'cookie'}
)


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
    symlinks; user-created symlinks *beneath* them are still rejected. On
    other platforms no prefix symlink exemptions are granted.
    """
    if sys.platform != 'darwin':
        return frozenset()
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
    with contextlib.suppress(OSError):
        tmp_resolved = tmp_path.resolve()
        prefixes.add(tmp_resolved)
        prefixes.update(tmp_resolved.parents)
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
    if (
        isinstance(raw, PureWindowsPath) and bool(raw.drive) != bool(raw.root)
    ) or (raw.drive and not raw.root):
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
    for getter in (Path.cwd, Path.home, lambda: Path(tempfile.gettempdir())):
        with contextlib.suppress(OSError, RuntimeError):
            roots.add(getter().resolve())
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


def assert_not_system_directory(
    path: Path | str,
    *,
    label: str = 'directory',
) -> None:
    """Reject protected OS subtrees and exact unsafe root directories.

    Checks both the expanded path and its resolved target without rejecting
    ``..`` segments or symlinked ancestor directories.
    """
    raw = Path(path).expanduser()
    try:
        resolved = raw.resolve()
    except (OSError, RuntimeError) as exc:
        raise ValueError(f'Cannot resolve {label}: {raw}') from exc
    candidates = (raw,) if resolved == raw else (raw, resolved)
    subtrees = _system_subtrees()
    exact_unsafe = _exact_unsafe_roots()
    for candidate in candidates:
        _assert_not_in_subtrees(candidate, subtrees, label=label)
        if candidate in exact_unsafe:
            raise ValueError(
                f'Refusing to use protected directory as {label}: {candidate}'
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

    _assert_not_in_subtrees(raw, _system_subtrees(), label=label)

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

    assert_not_system_directory(resolved, label=label)
    if raw != resolved:
        assert_not_system_directory(raw, label=label)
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


def _parse_legacy_ipv4(cleaned: str) -> ipaddress.IPv4Address | None:
    """Parse non-canonical IPv4 literals (e.g. ``127.1``) via ``inet_aton``."""
    if ':' in cleaned:
        return None
    try:
        return ipaddress.IPv4Address(socket.inet_aton(cleaned))
    except OSError:
        return None


def _parse_ip_literal(
    host: str,
) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """Return an ``ip_address`` if ``host`` is an IP literal, else ``None``."""
    cleaned = '' if '%' in host else host.strip('[]')
    if not cleaned:
        return None
    try:
        addr = ipaddress.ip_address(cleaned)
    except ValueError:
        return _parse_legacy_ipv4(cleaned)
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
        if (
            addr in _NAT64_WELL_KNOWN_PREFIX
            or addr in _NAT64_LOCAL_PREFIX
            or addr in _ORCHIDV2_PREFIX
        ):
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
        or bool(getattr(addr, 'is_site_local', False))
    )


def _is_non_public_ip(ip_str: str) -> bool:
    """Return True if ``ip_str`` is non-public (private/multicast/reserved)."""
    if '%' in ip_str:
        return True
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


def _has_disallowed_double_colon(url: str) -> bool:
    """Return True if ``::`` appears before ``://`` or outside ``[]``."""
    before_authority, sep, after_scheme = url.partition('://')
    if '::' in before_authority:
        return True
    if not sep:
        return False
    authority = after_scheme.split('/', 1)[0].split('?', 1)[0].split('#', 1)[0]
    outside_brackets = _BRACKETED_SEGMENT_RE.sub('', authority)
    return '::' in outside_brackets


def _validate_https_host_and_parse(
    url: str,
    *,
    label: str,
) -> tuple[str, str, int, ipaddress.IPv4Address | ipaddress.IPv6Address | None]:
    """Validate HTTPS syntax, local hosts, and IP literals."""
    if not isinstance(url, str) or _has_disallowed_double_colon(url):
        raise ValueError(f'{label} must be a plain https:// URL without "::".')
    validated = validate_https_url(url, require_https=True, label=label)
    parsed = urlsplit(validated)
    host = (parsed.hostname or '').strip().rstrip('.').lower()
    if not host:
        raise ValueError(f'{label} must include a valid hostname.')
    if '%' in host or '\\' in host:
        raise ValueError(
            f'{label} contains disallowed character in hostname: {host!r}'
        )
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


def _strip_url_query_fragment(url: str) -> str:
    """Return ``url`` without query string, fragment, or embedded userinfo."""
    try:
        parsed = urlsplit(url)
    except ValueError:
        return '<invalid URL>'
    netloc = parsed.netloc.rsplit('@', 1)[-1]
    return urlunsplit((parsed.scheme, netloc, parsed.path, '', ''))


def _sanitize_url_in_message(msg: str, raw_url: str) -> str:
    """Replace ``raw_url`` (and its query/fragment) with a redacted URL."""
    safe = _strip_url_query_fragment(raw_url)
    if safe == raw_url:
        return msg
    stripped = raw_url.strip(' ')
    candidates = (raw_url, stripped) if stripped != raw_url else (raw_url,)
    variants: set[str] = set()
    for candidate in candidates:
        if not candidate:
            continue
        variants.add(candidate)
        variants.add(repr(candidate)[1:-1])
        bs = candidate.replace('\\', '\\\\')
        variants.add(bs.replace("'", "\\'"))
        variants.add(bs.replace('"', '\\"'))
    sanitized = msg
    for variant in sorted(variants, key=len, reverse=True):
        sanitized = sanitized.replace(variant, safe)
    return sanitized


class PinnedHTTPSAdapter(HTTPAdapter):
    """HTTPAdapter pinning TLS connections to pre-validated IP addresses."""

    def __init__(
        self,
        *,
        server_hostname: str,
        pool_connections: int = 1,
        pool_maxsize: int = 1,
    ) -> None:
        """Initialize the adapter verifying TLS against ``server_hostname``."""
        self._server_hostname = server_hostname
        super().__init__(
            pool_connections=pool_connections, pool_maxsize=pool_maxsize
        )

    @override
    def init_poolmanager(
        self,
        connections: int,
        maxsize: int,
        block: bool = False,
        **pool_kwargs: object,
    ) -> None:
        """Attach SNI and certificate hostname verification kwargs."""
        pool_kwargs['assert_hostname'] = self._server_hostname
        pool_kwargs['server_hostname'] = self._server_hostname
        super().init_poolmanager(connections, maxsize, block, **pool_kwargs)


def _request_pinned_ips(
    session: requests.Session,
    parsed: SplitResult,
    ips: tuple[str, ...],
    *,
    headers: Mapping[str, str],
    timeout: float | tuple[float, float],
) -> requests.Response:
    """Connect to the first reachable validated IP while preserving SNI."""
    last_exc: requests.ConnectionError | None = None
    req_headers = {k: v for k, v in headers.items() if k.lower() != 'host'}
    if not any(k.lower() == 'accept-encoding' for k in req_headers):
        req_headers['Accept-Encoding'] = 'identity'
    req_headers['Host'] = parsed.netloc

    for ip in ips:
        host = f'[{ip}]' if ':' in ip else ip
        netloc = f'{host}:{parsed.port}' if parsed.port else host
        pinned_url = urlunsplit(
            (parsed.scheme, netloc, parsed.path, parsed.query, '')
        )
        try:
            return session.get(
                pinned_url,
                headers=req_headers,
                stream=True,
                allow_redirects=False,
                timeout=timeout,
            )
        except requests.exceptions.SSLError:
            raise
        except requests.ConnectionError as exc:
            last_exc = exc
    if last_exc is not None:
        raise last_exc
    raise OSError(f'No validated IP addresses available for {parsed.netloc}')


def _get_header_ci(headers: Mapping[str, str], name: str) -> str | None:
    """Look up a header value case-insensitively."""
    target = name.lower()
    for key, val in headers.items():
        if key.lower() == target:
            return val
    return None


def _new_pinned_session(host: str) -> requests.Session:
    """Create a ``trust_env=False`` HTTPS-only session pinned to ``host``."""
    session = requests.Session()
    session.trust_env = False
    for adapter in list(session.adapters.values()):
        adapter.close()
    session.adapters.clear()
    session.mount('https://', PinnedHTTPSAdapter(server_hostname=host))
    return session


def _resolve_pinned_hop(
    current: str, *, label: str
) -> tuple[str, tuple[str, ...]]:
    """Resolve public HTTPS IPs while stripping query/fragment from errors."""
    try:
        return resolve_public_https_ips(current, label=label)
    except ValueError as exc:
        raise ValueError(_sanitize_url_in_message(str(exc), current)) from None


def _raise_for_status_redacted(resp: requests.Response, safe_url: str) -> None:
    """Call ``resp.raise_for_status()`` without leaking query or fragment."""
    try:
        resp.raise_for_status()
    except requests.HTTPError as exc:
        scrubbed_response: requests.Response | None = None
        if exc.response is not None:
            scrubbed_response = requests.Response()
            scrubbed_response.status_code = exc.response.status_code
            scrubbed_response.reason = exc.response.reason
            scrubbed_response.headers.update(
                {
                    key: val
                    for key, val in exc.response.headers.items()
                    if key.lower() != 'set-cookie'
                }
            )
            scrubbed_response.url = safe_url
            scrubbed_response.request = None
            scrubbed_response.history = []
            scrubbed_response._content = b''  # noqa: SLF001
            scrubbed_response._content_consumed = True  # noqa: SLF001
        redacted = requests.HTTPError(
            f'HTTP {resp.status_code} Error for url: {safe_url}',
            response=scrubbed_response,
        )
        redacted.request = None
        raise redacted from None


def _reraise_redacted_request_error(
    exc: requests.RequestException, safe_url: str
) -> NoReturn:
    """Re-raise ``exc`` preserving its class without leaking URL details."""
    if isinstance(exc, requests.exceptions.SSLError):
        message = f'TLS/SSL error for {safe_url}'
    elif isinstance(exc, requests.Timeout):
        message = f'Request timed out for {safe_url}'
    elif isinstance(exc, requests.ConnectionError):
        message = f'Connection error for {safe_url}'
    else:
        message = f'HTTP request error for {safe_url}'
    exc_type = type(exc)
    if exc_type is not requests.RequestException and issubclass(
        exc_type, requests.RequestException
    ):
        try:
            redacted = exc_type(message)
        except TypeError:
            redacted = requests.RequestException(message)
    else:
        redacted = requests.RequestException(message)
    redacted.request = None
    redacted.response = None
    raise redacted from None


@contextlib.contextmanager
def open_pinned_https_stream(  # noqa: PLR0913
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    timeout: float | tuple[float, float] = _DEFAULT_PINNED_TIMEOUT,
    max_redirects: int = _DEFAULT_MAX_REDIRECTS,
    label: str = 'https:// URL',
    raise_for_status: bool = True,
) -> Iterator[requests.Response]:
    """Open an IP-pinned HTTPS stream, re-validating every redirect hop.

    Disables environment proxies/netrc (``trust_env=False``) and pins each hop
    to the pre-resolved public IP(s) with SNI and certificate hostname checks
    set to the validated hostname. Query strings and fragments are stripped
    from raised error messages.
    """
    if (
        isinstance(max_redirects, bool)
        or not isinstance(max_redirects, int)
        or max_redirects < 0
    ):
        raise ValueError(
            f'max_redirects must be an integer >= 0, got {max_redirects!r}.'
        )
    current = url
    hop_headers: dict[str, str] = dict(headers) if headers else {}
    prev_origin: tuple[str, str, int] | None = None
    for _ in range(max_redirects + 1):
        validated, ips = _resolve_pinned_hop(current, label=label)
        parsed = urlsplit(validated)
        host = (parsed.hostname or '').strip().rstrip('.').lower()
        origin = (parsed.scheme, host, parsed.port or 443)
        if prev_origin is not None and origin != prev_origin:
            hop_headers = {
                k: v
                for k, v in hop_headers.items()
                if k.lower() not in _SENSITIVE_REDIRECT_HEADERS
            }
        prev_origin = origin
        safe_current = _strip_url_query_fragment(validated)
        with contextlib.ExitStack() as stack:
            session = stack.enter_context(_new_pinned_session(host))
            try:
                resp = _request_pinned_ips(
                    session,
                    parsed,
                    ips,
                    headers=hop_headers,
                    timeout=timeout,
                )
            except requests.RequestException as exc:
                _reraise_redacted_request_error(exc, safe_current)
            stack.callback(resp.close)
            if resp.status_code in _REDIRECT_STATUSES:
                loc = _get_header_ci(resp.headers, 'Location')
                if not loc:
                    raise OSError(
                        f'Redirect {resp.status_code} without Location header '
                        f'from {safe_current}'
                    )
                current = urljoin(validated, loc)
                continue
            if raise_for_status:
                _raise_for_status_redacted(resp, safe_current)
            yield resp
            return
    safe_initial = _strip_url_query_fragment(url)
    raise OSError(
        f'Exceeded {max_redirects} redirects while fetching {safe_initial}'
    )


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
        if sys.platform == 'win32' and exc.errno == errno.EACCES:
            with contextlib.suppress(OSError):
                if not stat.S_ISREG(target.lstat().st_mode):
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
    if (
        is_link_or_junction(raw_root)
        and raw_root not in _os_boundary_prefixes()
    ):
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
