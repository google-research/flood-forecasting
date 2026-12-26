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
"""Shared HTTP session, URL validation, and bounded response reading helpers."""

from __future__ import annotations

import contextlib
import json
import math
import numbers
import re
import threading
import time
import urllib.parse
import weakref
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any, Literal, overload

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

if TYPE_CHECKING:
    from collections.abc import Collection, Iterator, Sequence
    from typing import Self

HTTP_RETRY_STATUS_FORCELIST: tuple[int, ...] = (429, 500, 502, 503, 504)
DEFAULT_MAX_RESPONSE_BYTES: int = 64 * 1024 * 1024
DEFAULT_MAX_JSON_BYTES: int = 16 * 1024 * 1024
_DEFAULT_CHUNK_SIZE: int = 65536
_ASCII_SPACE: int = 0x20
_ASCII_DEL: int = 0x7F
_DEFAULT_TIMEOUT_MSG: str = 'HTTP response read timed out.'
_TIMEOUT_TUPLE_LEN: int = 2
_DEFAULT_MAX_REDIRECTS: int = 5
_REDIRECT_STATUSES: frozenset[int] = frozenset({301, 302, 303, 307, 308})
_REDIRECT_STATUS_MIN: int = 300
_REDIRECT_STATUS_MAX: int = 400
_SENSITIVE_REDIRECT_HEADERS: frozenset[str] = frozenset(
    {'authorization', 'proxy-authorization', 'cookie'}
)
_SENSITIVE_REDIRECT_HEADER_SUPPRESSIONS: dict[str, None] = {
    'Authorization': None,
    'Proxy-Authorization': None,
    'Cookie': None,
}


def noop_auth(
    request: requests.PreparedRequest,
) -> requests.PreparedRequest:
    """Return ``request`` unchanged, overriding ``session.auth`` and netrc."""
    return request


def suppress_redirect_credentials(
    headers: Mapping[str, str | None] | None,
) -> dict[str, str | None]:
    """Strip sensitive headers and set ``None`` sentinels for ``requests``.

    Dropping a key alone allows ``requests.Session`` to fall back to
    ``session.headers``; setting canonical keys to ``None`` causes
    ``requests`` to delete matching session headers regardless of casing.
    """
    cleaned: dict[str, str | None] = (
        {
            k: v
            for k, v in headers.items()
            if k.lower() not in _SENSITIVE_REDIRECT_HEADERS
        }
        if headers
        else {}
    )
    cleaned.update(_SENSITIVE_REDIRECT_HEADER_SUPPRESSIONS)
    return cleaned


def _validate_positive_int(value: object, *, label: str) -> int:
    """Validate that ``value`` is a non-bool integer strictly greater than 0."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f'{label} must be a positive integer, got {value!r}.')
    return value


def _clamp_timeout_to_deadline(
    timeout: float | tuple[float, float],
    deadline: float | None,
    timeout_msg: str | None = None,
) -> float | tuple[float, float]:
    """Clamp ``timeout`` to remaining monotonic time before ``deadline``."""
    if deadline is None:
        return timeout
    remaining = deadline - time.monotonic()
    if remaining <= 0.0:
        raise TimeoutError(timeout_msg or _DEFAULT_TIMEOUT_MSG)
    if isinstance(timeout, tuple):
        return (min(timeout[0], remaining), min(timeout[1], remaining))
    return min(timeout, remaining)


def _coerce_finite_real(value: object) -> float | None:
    """Coerce a non-bool real scalar to a finite float, or return ``None``."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return None
    try:
        fval = float(value)
    except OverflowError:
        return None
    return fval if math.isfinite(fval) else None


def validate_timeout(timeout_s: float, *, label: str = 'timeout_s') -> float:
    """Validate that ``timeout_s`` is a finite positive real number."""
    val = _coerce_finite_real(timeout_s)
    if val is None or val <= 0.0:
        raise ValueError(f'`{label}` must be a finite positive number.')
    return val


def _validate_request_timeout(timeout: float | tuple[float, float]) -> None:
    """Validate a scalar or ``(connect, read)`` request timeout."""
    if isinstance(timeout, tuple):
        if len(timeout) != _TIMEOUT_TUPLE_LEN:
            raise ValueError(
                '`timeout` tuple must contain exactly 2 finite positive '
                'numbers.'
            )
        validate_timeout(timeout[0], label='timeout[0]')
        validate_timeout(timeout[1], label='timeout[1]')
        return
    validate_timeout(timeout, label='timeout')


def _validate_deadline(deadline: float | None) -> float | None:
    """Validate an optional monotonic deadline scalar."""
    if deadline is None:
        return None
    val = _coerce_finite_real(deadline)
    if val is None:
        raise ValueError(
            f'`deadline` must be a finite number, got {deadline!r}.'
        )
    return val


def _check_deadline(
    deadline: float | None, timeout_msg: str | None = None
) -> None:
    """Raise ``TimeoutError`` when monotonic clock passes ``deadline``."""
    if deadline is not None and time.monotonic() > deadline:
        raise TimeoutError(timeout_msg or _DEFAULT_TIMEOUT_MSG)


def close_response(resp: object) -> None:
    """Close an HTTP response object when it exposes a callable ``close``."""
    close_fn = getattr(resp, 'close', None)
    if callable(close_fn):
        close_fn()


def sanitize_secret_text(text: str, secret: str) -> str:
    """Redact raw, URL-encoded (any hex case), and JSON-escaped secrets."""
    if not secret:
        return text
    sanitized = text
    quoted = urllib.parse.quote(secret, safe='')
    quoted_slash = urllib.parse.quote(secret, safe='/')
    quoted_plus = urllib.parse.quote_plus(secret)
    json_escaped = json.dumps(secret)[1:-1]
    encoded_tokens = sorted(
        {
            tok
            for tok in (quoted, quoted_slash, quoted_plus, json_escaped)
            if tok and tok != secret
        },
        key=len,
        reverse=True,
    )
    for token in encoded_tokens:
        sanitized = re.sub(
            re.escape(token), '***', sanitized, flags=re.IGNORECASE
        )
    return (
        sanitized.replace(secret, '***') if secret in sanitized else sanitized
    )


class _BoundedRedirectSession(requests.Session):
    """``requests.Session`` that never buffers unbounded 3xx bodies."""

    def __init__(self, *, disable_redirects: bool = False) -> None:
        super().__init__()
        self._disable_redirects = disable_redirects

    def get_redirect_target(self, resp: requests.Response) -> str | None:
        """Disable redirects when requested, or discard 3xx bodies safely."""
        if self._disable_redirects:
            return None
        target = super().get_redirect_target(resp)
        if target is not None:
            if not (isinstance(resp, requests.Response) and resp.raw is None):
                resp.close()
            resp._content = b''  # noqa: SLF001
            resp._content_consumed = True  # noqa: SLF001
        return target


def build_http_session(  # noqa: PLR0913
    *,
    retries: int = 3,
    backoff_factor: float = 0.4,
    status_forcelist: Sequence[int] = HTTP_RETRY_STATUS_FORCELIST,
    mount_http: bool = True,
    pool_maxsize: int = 16,
    disable_redirects: bool = False,
    trust_env: bool = True,
) -> requests.Session:
    """Create a ``requests.Session`` with bounded retry & connection pool."""
    if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
        raise ValueError(f'retries must be an integer >= 0, got {retries!r}.')
    bf = _coerce_finite_real(backoff_factor)
    if bf is None or bf < 0.0:
        raise ValueError(
            f'backoff_factor must be finite and >= 0, got {backoff_factor!r}.'
        )
    if (
        isinstance(pool_maxsize, bool)
        or not isinstance(pool_maxsize, int)
        or pool_maxsize < 1
    ):
        raise ValueError(
            f'pool_maxsize must be an integer >= 1, got {pool_maxsize!r}.'
        )

    sess = _BoundedRedirectSession(disable_redirects=disable_redirects)
    sess.trust_env = trust_env
    for default_adapter in list(sess.adapters.values()):
        default_adapter.close()
    sess.adapters.clear()

    retry = Retry(
        total=retries,
        backoff_factor=bf,
        status_forcelist=list(status_forcelist),
        raise_on_status=False,
        respect_retry_after_header=False,
    )
    adapter = HTTPAdapter(
        max_retries=retry,
        pool_connections=pool_maxsize,
        pool_maxsize=pool_maxsize,
    )
    sess.mount('https://', adapter)
    if mount_http:
        sess.mount('http://', adapter)
    return sess


class ThreadLocalSessionMixin:
    """Mixin providing thread-local ``requests.Session`` pooling and cleanup."""

    def __init__(
        self,
        *,
        session: requests.Session | None = None,
        mount_http: bool = True,
        disable_redirects: bool = False,
    ) -> None:
        """Initialize the injected session or thread-local session pool."""
        self._injected_session: requests.Session | None = session
        self._mount_http: bool = mount_http
        self._disable_redirects: bool = disable_redirects
        self._thread_local: threading.local = threading.local()
        self._owned_sessions: list[requests.Session] = []
        self._thread_sessions: list[
            tuple[weakref.ref[threading.Thread], requests.Session]
        ] = []
        self._sessions_lock: threading.Lock = threading.Lock()

    def _create_session(self) -> requests.Session:
        """Create a new owned thread-local session; override in subclasses."""
        return (
            build_http_session(
                mount_http=self._mount_http,
                disable_redirects=True,
            )
            if self._disable_redirects
            else build_http_session(mount_http=self._mount_http)
        )

    def _pop_dead_thread_sessions_locked(self) -> list[requests.Session]:
        """Detach sessions owned by exited/collected threads (lock held)."""
        if not self._thread_sessions:
            return []
        alive: list[tuple[weakref.ref[threading.Thread], requests.Session]] = []
        stale: list[requests.Session] = []
        dead_ids: set[int] = set()
        for ref, owned in self._thread_sessions:
            owner = ref()
            if owner is None or not owner.is_alive():
                stale.append(owned)
                dead_ids.add(id(owned))
            else:
                alive.append((ref, owned))
        if dead_ids:
            self._thread_sessions = alive
            self._owned_sessions = [
                s for s in self._owned_sessions if id(s) not in dead_ids
            ]
        return stale

    @property
    def session(self) -> requests.Session:
        """Return the injected or thread-local ``requests.Session``."""
        injected = self._injected_session
        if injected is not None:
            return injected
        stale: list[requests.Session] = []
        try:
            with self._sessions_lock:
                local_state = self._thread_local
                sess: requests.Session | None = getattr(
                    local_state, 'session', None
                )
                if sess is None:
                    stale = self._pop_dead_thread_sessions_locked()
                    sess = self._create_session()
                    self._owned_sessions.append(sess)
                    self._thread_sessions.append(
                        (weakref.ref(threading.current_thread()), sess)
                    )
                    local_state.session = sess
                return sess
        finally:
            for old_sess in stale:
                with contextlib.suppress(Exception):
                    old_sess.close()

    @session.setter
    def session(self, value: requests.Session | None) -> None:
        """Override the injected session for testing or custom transports."""
        self._injected_session = value

    def close(self) -> None:
        """Close all internally owned thread-local HTTP sessions."""
        with self._sessions_lock:
            sessions = self._owned_sessions
            self._owned_sessions = []
            self._thread_sessions = []
            self._thread_local = threading.local()
        with contextlib.ExitStack() as stack:
            for sess in reversed(sessions):
                stack.callback(sess.close)

    def __enter__(self) -> Self:
        """Enter context manager and return ``self``."""
        return self

    def __exit__(self, *_: object) -> None:
        """Close owned sessions on context-manager exit."""
        self.close()


def validate_https_url(
    url: str,
    *,
    require_https: bool = True,
    label: str = 'URL',
) -> str:
    """Validate an HTTP(S) URL, rejecting control chars, bad hosts, & creds."""
    if not isinstance(url, str):
        raise TypeError(
            f'{label} must be a non-empty string, got {type(url).__name__}.'
        )
    cleaned = url.strip(' ')
    if not cleaned:
        raise ValueError(f'{label} must be a non-empty URL.')
    if '\\' in cleaned or any(
        ord(ch) <= _ASCII_SPACE or ord(ch) == _ASCII_DEL or ch.isspace()
        for ch in cleaned
    ):
        raise ValueError(
            f'{label} must not contain whitespace, control characters, '
            'or backslashes.'
        )

    parsed = urllib.parse.urlparse(cleaned)
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(f'{label} must not contain embedded credentials.')

    scheme = parsed.scheme.lower()
    if require_https:
        if scheme != 'https':
            raise ValueError(f'{label} must use https://, got {cleaned!r}.')
    elif scheme not in ('http', 'https'):
        raise ValueError(
            f'{label} must use http:// or https://, got {cleaned!r}.'
        )

    if not parsed.hostname:
        raise ValueError(f'{label} is missing a hostname: {cleaned!r}.')

    try:
        _ = parsed.port
    except ValueError as exc:
        raise ValueError(f'{label} has an invalid port: {cleaned!r}.') from exc
    return f'{scheme}{cleaned[len(parsed.scheme) :]}'


def validate_https_url_for_credentials(
    url: str,
    secret: str,
    *,
    label: str = 'base URL',
) -> str:
    """Validate a base URL, requiring HTTPS whenever ``secret`` is set."""
    has_secret = bool(secret.strip()) if isinstance(secret, str) else False
    return validate_https_url(url, require_https=has_secret, label=label)


def _normalize_allowed_hosts(
    allowed_hosts: Collection[str] | None,
) -> set[str] | None:
    """Normalize an optional allowed-hosts collection, rejecting bare strs."""
    if allowed_hosts is None:
        return None
    if isinstance(allowed_hosts, (str, bytes)):
        raise TypeError(
            'allowed_hosts must be a collection of hostnames, '
            'not a bare string.'
        )
    return {host.strip().lower().rstrip('.') for host in allowed_hosts}


def _validate_url_against_policy(
    url: str,
    *,
    require_https: bool,
    normalized_hosts: set[str] | None,
    label: str,
) -> str:
    """Validate URL syntax, scheme, and optional host allowlist."""
    cleaned = validate_https_url(url, require_https=require_https, label=label)
    if normalized_hosts is not None:
        host = (
            (urllib.parse.urlparse(cleaned).hostname or '').lower().rstrip('.')
        )
        if host not in normalized_hosts:
            raise ValueError(
                f'Response URL host {host!r} is not in allowed hosts '
                f'{sorted(normalized_hosts)}: {cleaned!r}.'
            )
    return cleaned


def validate_response_urls(
    resp: requests.Response,
    *,
    require_https: bool = True,
    allowed_hosts: Collection[str] | None = None,
) -> None:
    """Validate every URL hop in ``resp.history`` and the final ``resp.url``."""
    normalized_hosts = _normalize_allowed_hosts(allowed_hosts)

    hops: list[object] = []
    history = getattr(resp, 'history', None)
    if (
        history is not None
        and not isinstance(history, (str, bytes))
        and isinstance(history, Iterable)
    ):
        hops.extend(history)
    hops.append(resp)

    for hop in hops:
        hop_url = getattr(hop, 'url', None)
        if not isinstance(hop_url, str) or not hop_url:
            continue
        _validate_url_against_policy(
            hop_url,
            require_https=require_https,
            normalized_hosts=normalized_hosts,
            label='redirect URL',
        )


def _check_content_length(resp: object, max_bytes: int) -> None:
    """Reject responses whose declared ``Content-Length`` exceeds the cap."""
    headers = getattr(resp, 'headers', None)
    if not isinstance(headers, Mapping):
        return
    raw_value: object = None
    for key, val in headers.items():
        if isinstance(key, str) and key.lower() == 'content-length':
            raw_value = val
            break
    content_length: int | None = None
    if isinstance(raw_value, int) and not isinstance(raw_value, bool):
        content_length = raw_value if raw_value >= 0 else None
    elif isinstance(raw_value, str):
        text = raw_value.strip()
        if text.isascii() and text.isdigit():
            content_length = int(text)
    if content_length is not None and content_length > max_bytes:
        raise ValueError(
            f'Response Content-Length ({content_length} bytes) exceeds '
            f'maximum allowed size ({max_bytes} bytes).'
        )


def _iter_response_chunks(
    resp: object, chunk_size: int
) -> Iterator[object] | None:
    """Return a chunk iterator if ``resp`` provides a real ``iter_content``."""
    iter_fn = getattr(resp, 'iter_content', None)
    if not callable(iter_fn):
        return None
    chunks = iter_fn(chunk_size=chunk_size)
    if (
        not isinstance(chunks, Iterable)
        or isinstance(chunks, (bytes, bytearray, memoryview, str))
        or callable(chunks)
    ):
        return None
    return iter(chunks)


def _read_chunks_bounded(
    chunks: Iterator[object],
    *,
    max_bytes: int,
    deadline: float | None = None,
    timeout_msg: str | None = None,
) -> bytes:
    """Read byte chunks into memory while enforcing ``max_bytes`` & deadline."""
    deadline_val = _validate_deadline(deadline)
    _check_deadline(deadline_val, timeout_msg)
    buf = bytearray()
    for chunk in chunks:
        _check_deadline(deadline_val, timeout_msg)
        if not chunk:
            continue
        if not isinstance(chunk, (bytes, bytearray, memoryview)):
            raise TypeError(
                'Expected bytes chunks from response.iter_content(), '
                f'got {type(chunk).__name__}.'
            )
        chunk_len = (
            chunk.nbytes if isinstance(chunk, memoryview) else len(chunk)
        )
        if len(buf) + chunk_len > max_bytes:
            raise ValueError(
                'Response body size exceeds maximum allowed size '
                f'({max_bytes} bytes).'
            )
        buf.extend(chunk)
    _check_deadline(deadline_val, timeout_msg)
    return bytes(buf)


def _read_bounded_raw(
    resp: object,
    *,
    max_bytes: int,
    chunk_size: int,
    deadline: float | None = None,
    timeout_msg: str | None = None,
) -> bytes | None:
    """Read bounded body bytes via ``iter_content`` or ``content``, or None."""
    _validate_positive_int(max_bytes, label='max_bytes')
    _validate_positive_int(chunk_size, label='chunk_size')
    deadline_val = _validate_deadline(deadline)
    _check_deadline(deadline_val, timeout_msg)

    _check_content_length(resp, max_bytes)
    chunks = _iter_response_chunks(resp, chunk_size)
    if chunks is not None:
        return _read_chunks_bounded(
            chunks,
            max_bytes=max_bytes,
            deadline=deadline_val,
            timeout_msg=timeout_msg,
        )

    raw = getattr(resp, 'content', None)
    _check_deadline(deadline_val, timeout_msg)
    if isinstance(raw, (bytes, bytearray, memoryview)):
        raw_len = raw.nbytes if isinstance(raw, memoryview) else len(raw)
        if raw_len > max_bytes:
            raise ValueError(
                f'Response body size ({raw_len} bytes) exceeds maximum '
                f'allowed size ({max_bytes} bytes).'
            )
        return bytes(raw)
    return None


def read_bounded_bytes(
    resp: requests.Response,
    *,
    max_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
    chunk_size: int = _DEFAULT_CHUNK_SIZE,
    deadline: float | None = None,
    timeout_msg: str | None = None,
) -> bytes:
    """Stream an HTTP response body into ``bytes`` with size & deadline caps."""
    raw = _read_bounded_raw(
        resp,
        max_bytes=max_bytes,
        chunk_size=chunk_size,
        deadline=deadline,
        timeout_msg=timeout_msg,
    )
    if raw is None:
        content = getattr(resp, 'content', None)
        raise TypeError(
            'Expected bytes payload from response.content, '
            f'got {type(content).__name__}.'
        )
    return raw


def read_bounded_json(
    resp: requests.Response,
    *,
    max_bytes: int = DEFAULT_MAX_JSON_BYTES,
    deadline: float | None = None,
    timeout_msg: str | None = None,
) -> Any:  # noqa: ANN401
    """Decode a JSON HTTP response enforcing ``max_bytes`` & deadline caps."""
    deadline_val = _validate_deadline(deadline)
    raw = _read_bounded_raw(
        resp,
        max_bytes=max_bytes,
        chunk_size=_DEFAULT_CHUNK_SIZE,
        deadline=deadline_val,
        timeout_msg=timeout_msg,
    )
    if raw is None:
        try:
            data = resp.json()
        except RecursionError as exc:
            raise ValueError('Invalid JSON payload') from exc
        _check_deadline(deadline_val, timeout_msg)
        return data
    try:
        return json.loads(raw.decode('utf-8'))
    except (ValueError, RecursionError) as exc:
        raise ValueError('Invalid JSON payload') from exc


def _get_location_header(resp: object) -> str | None:
    """Return the response ``Location`` header value case-insensitively."""
    headers = getattr(resp, 'headers', None)
    if not isinstance(headers, Mapping):
        return None
    for key, val in headers.items():
        if isinstance(key, str) and key.lower() == 'location':
            return val if isinstance(val, str) else None
    return None


def _url_origin(url: str) -> tuple[str, str, int]:
    """Return normalized ``(scheme, hostname, port)`` for ``url``."""
    parsed = urllib.parse.urlparse(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or '').lower().rstrip('.')
    default_port = 443 if scheme == 'https' else 80
    return (scheme, host, parsed.port or default_port)


def _next_redirect_url(
    resp: object,
    *,
    status_code: int,
    current_url: str,
    require_https: bool,
    normalized_hosts: set[str] | None,
) -> str:
    """Extract and policy-validate the ``Location`` target of a redirect."""
    location = _get_location_header(resp)
    if not location:
        raise requests.HTTPError(
            f'Redirect {status_code} missing Location header.',
            response=resp if isinstance(resp, requests.Response) else None,
        )
    target = urllib.parse.urljoin(current_url, location)
    return _validate_url_against_policy(
        target,
        require_https=require_https,
        normalized_hosts=normalized_hosts,
        label='redirect URL',
    )


def _check_response_status(
    resp: requests.Response,
    status_code: object,
    ok_statuses: frozenset[int] | None,
) -> None:
    """Reject disallowed status codes, unfollowed 3xx responses, and errors."""
    if isinstance(status_code, int) and not isinstance(status_code, bool):
        if ok_statuses is not None and status_code not in ok_statuses:
            raise requests.HTTPError(
                f'Unexpected HTTP status {status_code}.',
                response=resp if isinstance(resp, requests.Response) else None,
            )
        if _REDIRECT_STATUS_MIN <= status_code < _REDIRECT_STATUS_MAX:
            raise requests.HTTPError(
                f'Unexpected HTTP redirect status {status_code}.',
                response=resp if isinstance(resp, requests.Response) else None,
            )
    resp.raise_for_status()


@overload
def request_bounded(
    session: requests.Session,
    url: str,
    *,
    as_json: Literal[False] = False,
    max_bytes: int | None = None,
    timeout: float | tuple[float, float] = 30.0,
    require_https: bool = True,
    allowed_hosts: Collection[str] | None = None,
    deadline: float | None = None,
    params: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
    timeout_msg: str | None = None,
    ok_statuses: Collection[int] | None = None,
    allow_redirects: bool = False,
    max_redirects: int = _DEFAULT_MAX_REDIRECTS,
) -> bytes: ...


@overload
def request_bounded(
    session: requests.Session,
    url: str,
    *,
    as_json: Literal[True],
    max_bytes: int | None = None,
    timeout: float | tuple[float, float] = 30.0,
    require_https: bool = True,
    allowed_hosts: Collection[str] | None = None,
    deadline: float | None = None,
    params: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
    timeout_msg: str | None = None,
    ok_statuses: Collection[int] | None = None,
    allow_redirects: bool = False,
    max_redirects: int = _DEFAULT_MAX_REDIRECTS,
) -> Any: ...  # noqa: ANN401


@overload
def request_bounded(
    session: requests.Session,
    url: str,
    *,
    as_json: bool,
    max_bytes: int | None = None,
    timeout: float | tuple[float, float] = 30.0,
    require_https: bool = True,
    allowed_hosts: Collection[str] | None = None,
    deadline: float | None = None,
    params: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
    timeout_msg: str | None = None,
    ok_statuses: Collection[int] | None = None,
    allow_redirects: bool = False,
    max_redirects: int = _DEFAULT_MAX_REDIRECTS,
) -> Any: ...  # noqa: ANN401


def request_bounded(  # noqa: PLR0913
    session: requests.Session,
    url: str,
    *,
    as_json: bool = False,
    max_bytes: int | None = None,
    timeout: float | tuple[float, float] = 30.0,
    require_https: bool = True,
    allowed_hosts: Collection[str] | None = None,
    deadline: float | None = None,
    params: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
    timeout_msg: str | None = None,
    ok_statuses: Collection[int] | None = None,
    allow_redirects: bool = False,
    max_redirects: int = _DEFAULT_MAX_REDIRECTS,
) -> Any:
    """Perform a streaming GET with URL/host validation and bounded read."""
    _validate_request_timeout(timeout)
    default_limit = (
        DEFAULT_MAX_JSON_BYTES if as_json else DEFAULT_MAX_RESPONSE_BYTES
    )
    limit = (
        default_limit
        if max_bytes is None
        else _validate_positive_int(max_bytes, label='max_bytes')
    )
    if (
        isinstance(max_redirects, bool)
        or not isinstance(max_redirects, int)
        or max_redirects < 0
    ):
        raise ValueError(
            f'max_redirects must be an integer >= 0, got {max_redirects!r}.'
        )
    ok_statuses_set = (
        frozenset(ok_statuses) if ok_statuses is not None else None
    )
    normalized_hosts = _normalize_allowed_hosts(allowed_hosts)
    current_url = _validate_url_against_policy(
        url,
        require_https=require_https,
        normalized_hosts=normalized_hosts,
        label='URL',
    )
    deadline_val = _validate_deadline(deadline)
    follow = bool(allow_redirects) and not bool(
        getattr(session, '_disable_redirects', False)
    )
    hop_params = params
    hop_headers: Mapping[str, str | None] | None = headers
    origin_changed = False
    total_attempts = max_redirects + 1 if follow else 1

    for hop in range(total_attempts):
        hop_timeout = _clamp_timeout_to_deadline(
            timeout, deadline_val, timeout_msg
        )
        req_kwargs: dict[str, Any] = {}
        if origin_changed:
            req_kwargs['auth'] = noop_auth
        resp = session.get(
            current_url,
            params=hop_params,
            headers=hop_headers,
            timeout=hop_timeout,
            stream=True,
            allow_redirects=False,
            **req_kwargs,
        )
        try:
            status_code = getattr(resp, 'status_code', None)
            if (
                follow
                and isinstance(status_code, int)
                and not isinstance(status_code, bool)
                and status_code in _REDIRECT_STATUSES
            ):
                if hop >= max_redirects:
                    raise requests.TooManyRedirects(
                        f'Exceeded {max_redirects} redirects.',
                        response=resp
                        if isinstance(resp, requests.Response)
                        else None,
                    )
                next_url = _next_redirect_url(
                    resp,
                    status_code=status_code,
                    current_url=current_url,
                    require_https=require_https,
                    normalized_hosts=normalized_hosts,
                )
                if not origin_changed and _url_origin(next_url) != _url_origin(
                    current_url
                ):
                    origin_changed = True
                if origin_changed:
                    hop_headers = suppress_redirect_credentials(hop_headers)
                current_url = next_url
                hop_params = None
                continue

            validate_response_urls(
                resp,
                require_https=require_https,
                allowed_hosts=allowed_hosts,
            )
            _check_response_status(resp, status_code, ok_statuses_set)
            if as_json:
                return read_bounded_json(
                    resp,
                    max_bytes=limit,
                    deadline=deadline_val,
                    timeout_msg=timeout_msg,
                )
            return read_bounded_bytes(
                resp,
                max_bytes=limit,
                deadline=deadline_val,
                timeout_msg=timeout_msg,
            )
        finally:
            close_response(resp)
    raise requests.TooManyRedirects(f'Exceeded {max_redirects} redirects.')


__all__ = [
    'DEFAULT_MAX_JSON_BYTES',
    'DEFAULT_MAX_RESPONSE_BYTES',
    'HTTP_RETRY_STATUS_FORCELIST',
    'ThreadLocalSessionMixin',
    'build_http_session',
    'close_response',
    'noop_auth',
    'read_bounded_bytes',
    'read_bounded_json',
    'request_bounded',
    'sanitize_secret_text',
    'suppress_redirect_credentials',
    'validate_https_url',
    'validate_https_url_for_credentials',
    'validate_response_urls',
    'validate_timeout',
]
