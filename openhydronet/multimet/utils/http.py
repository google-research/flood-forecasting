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
"""Shared HTTP download, NASA Earthdata auth, and CMR granule utilities."""

from __future__ import annotations

import dataclasses
import json
import logging
import netrc
import os
import time
import urllib.parse
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd
import requests

from openhydronet.utils.file_paths import atomic_write_path

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

logger = logging.getLogger(__name__)

DEFAULT_CMR_GRANULES_URL = 'https://cmr.earthdata.nasa.gov/search/granules.json'
DEFAULT_MAX_DOWNLOAD_BYTES: int = 5 * 1024 * 1024 * 1024  # 5 GiB safety cap
DEFAULT_MAX_CMR_RESPONSE_BYTES: int = 50 * 1024 * 1024  # 50 MiB CMR JSON cap

_DOWNLOAD_CHUNK_BYTES = 1024 * 1024
_AUTH_HTTP_STATUSES = frozenset({401, 403})
_HTTP_NOT_FOUND = 404
_TRANSIENT_HTTP_STATUSES = frozenset({429, 500, 502, 503, 504})

_EARTHDATA_EXACT_HOSTS: frozenset[str] = frozenset({'urs.earthdata.nasa.gov'})
_EARTHDATA_SUFFIX_HOSTS: tuple[str, ...] = (
    '.earthdata.nasa.gov',
    '.gesdisc.eosdis.nasa.gov',
)


def _is_allowed_earthdata_url(url: str | None) -> bool:
    """Return True iff ``url`` is HTTPS and targets an allowlisted NASA host."""
    if not url:
        return False
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme.lower() != 'https':
        return False
    host = (parsed.hostname or '').lower().rstrip('.')
    if not host or host.startswith('.'):
        return False
    if host in _EARTHDATA_EXACT_HOSTS:
        return True
    return any(host.endswith(suffix) for suffix in _EARTHDATA_SUFFIX_HOSTS)


def _validate_http_url(url: str, *, allow_http: bool = False) -> str:
    """Validate that ``url`` uses HTTPS (or HTTP when ``allow_http=True``)."""
    parsed = urllib.parse.urlparse(url)
    scheme = parsed.scheme.lower()
    allowed = ('https', 'http') if allow_http else ('https',)
    if scheme not in allowed or not parsed.netloc:
        if scheme == 'http' and not allow_http:
            raise ValueError(
                f'Plain HTTP URL rejected ({url!r}); use HTTPS or pass '
                'allow_http=True.'
            )
        raise ValueError(f'Invalid URL {url!r}: expected an HTTPS URL.')
    return url


def _validate_response_urls(
    resp: requests.Response, *, allow_http: bool
) -> None:
    """Reject HTTPS-to-HTTP redirect downgrades when ``allow_http=False``."""
    if allow_http:
        return
    for hop in (*getattr(resp, 'history', ()), resp):
        hop_url = getattr(hop, 'url', None)
        if hop_url:
            _validate_http_url(str(hop_url), allow_http=False)


def _check_http_status(
    resp: requests.Response,
    url: str,
    resource_label: str,
    *,
    raise_on_404: bool = True,
) -> bool:
    """Check HTTP status; return False on 404 when ``raise_on_404=False``."""
    if resp.status_code in _AUTH_HTTP_STATUSES:
        raise PermissionError(
            f'{resource_label} returned HTTP {resp.status_code} '
            f'Unauthorized for URL:\n  {url}\n'
            'Access requires authentication. For NASA Earthdata / GES DISC '
            'resources, register for a free NASA Earthdata Login account at '
            'https://urs.earthdata.nasa.gov and configure credentials via '
            '~/.netrc or the EARTHDATA_TOKEN environment variable.'
        )
    if resp.status_code == _HTTP_NOT_FOUND:
        if raise_on_404:
            raise FileNotFoundError(
                f'{resource_label} not published (HTTP 404): {url}'
            )
        return False
    resp.raise_for_status()
    return True


@dataclasses.dataclass(frozen=True)
class _StreamOptions:
    """Validation options for streaming an HTTP response to disk."""

    min_bytes: int
    max_bytes: int | None
    expected_magic: tuple[bytes, ...] | None
    resource_label: str


def _open_http_stream(
    url: str,
    *,
    session: requests.Session | None,
    headers: Mapping[str, str] | None,
    timeout: int,
) -> requests.Response:
    """Open a streaming HTTP GET response via ``session`` or ``requests``."""
    getter = session.get if session is not None else requests.get
    kwargs: dict[str, Any] = {'stream': True, 'timeout': timeout}
    if headers is not None:
        kwargs['headers'] = dict(headers)
    return getter(url, **kwargs)


def _check_html_response(
    resp: requests.Response, url: str, resource_label: str
) -> None:
    """Reject ``text/html`` responses when binary content is expected."""
    resp_headers = getattr(resp, 'headers', None) or {}
    content_type = str(resp_headers.get('Content-Type', '')).lower()
    if 'text/html' not in content_type:
        return
    resp_url = str(getattr(resp, 'url', '') or '')
    was_redirected = bool(getattr(resp, 'history', ()))
    lower_url = resp_url.lower()
    if (
        was_redirected
        or 'login' in lower_url
        or 'urs.earthdata.nasa.gov' in lower_url
    ):
        raise PermissionError(
            f'{resource_label} redirected to an HTML login page '
            f'({resp_url or url}); check authentication.'
        )
    raise ValueError(
        f'{resource_label} returned unexpected HTML '
        f'(Content-Type: {content_type!r}) for URL: {url}'
    )


def _stream_response_to_file(
    resp: requests.Response,
    dest_path: str | Path,
    url: str,
    opts: _StreamOptions,
) -> str:
    """Stream response chunks into an atomic staging file with validation."""
    expected_magic = opts.expected_magic
    max_magic = (
        max((len(m) for m in expected_magic), default=0)
        if expected_magic
        else 0
    )
    with atomic_write_path(dest_path) as tmp_path:
        written = 0
        prefix_buf = bytearray()
        with tmp_path.open('wb') as out_f:
            for chunk in resp.iter_content(chunk_size=_DOWNLOAD_CHUNK_BYTES):
                if not chunk:
                    continue
                written += len(chunk)
                if opts.max_bytes is not None and written > opts.max_bytes:
                    raise ValueError(
                        f'Downloaded {opts.resource_label} exceeded maximum '
                        f'allowed size ({opts.max_bytes} bytes): {url}'
                    )
                if expected_magic and len(prefix_buf) < max_magic:
                    prefix_buf.extend(chunk[: max_magic - len(prefix_buf)])
                out_f.write(chunk)
                if (
                    expected_magic
                    and written >= opts.min_bytes
                    and len(prefix_buf) >= max_magic
                    and not bytes(prefix_buf).startswith(expected_magic)
                ):
                    raise ValueError(
                        f'Downloaded {opts.resource_label} does not match '
                        f'expected file header: {url}'
                    )

        size = tmp_path.stat().st_size
        if size < opts.min_bytes:
            raise ValueError(
                f'Downloaded {opts.resource_label} is unexpectedly small '
                f'({size} bytes): {url}'
            )
        if expected_magic and not bytes(prefix_buf).startswith(expected_magic):
            raise ValueError(
                f'Downloaded {opts.resource_label} does not match expected '
                f'file header: {url}'
            )
    return str(dest_path)


def _retry_http_request[T](  # noqa: PLR0913 - internal retry helper
    request_fn: Callable[[], requests.Response],
    handle_response: Callable[[requests.Response], T],
    *,
    url: str,
    resource_label: str,
    max_retries: int,
    retry_backoff_seconds: float,
    allow_http: bool,
) -> T:
    """Execute an HTTP request with exponential-backoff transient retries."""
    for attempt in range(max_retries):
        retry_transient_status: int | None = None
        try:
            with request_fn() as resp:
                _validate_response_urls(resp, allow_http=allow_http)
                status_code = getattr(resp, 'status_code', None)
                if (
                    status_code in _TRANSIENT_HTTP_STATUSES
                    and attempt < max_retries - 1
                ):
                    retry_transient_status = int(status_code)
                else:
                    return handle_response(resp)
        except requests.HTTPError:
            raise
        except requests.RequestException as err:
            if attempt >= max_retries - 1:
                raise
            logger.warning(
                'Transient request error for %s (%s, attempt %d/%d): %s; '
                'retrying...',
                resource_label,
                url,
                attempt + 1,
                max_retries,
                err,
            )
            time.sleep(retry_backoff_seconds * (2**attempt))
            continue

        if retry_transient_status is not None:
            logger.warning(
                'Transient HTTP %d for %s (%s, attempt %d/%d); retrying...',
                retry_transient_status,
                resource_label,
                url,
                attempt + 1,
                max_retries,
            )
            time.sleep(retry_backoff_seconds * (2**attempt))

    raise RuntimeError(
        f'Failed to fetch {resource_label} from {url} after '
        f'{max_retries} attempts.'
    )


def download_http_file(  # noqa: PLR0913 - flat explicit public download kwargs
    url: str,
    dest_path: str | Path,
    *,
    session: requests.Session | None = None,
    headers: Mapping[str, str] | None = None,
    timeout: int = 180,
    min_bytes: int = 1024,
    max_bytes: int | None = DEFAULT_MAX_DOWNLOAD_BYTES,
    max_retries: int = 1,
    retry_backoff_seconds: float = 2.0,
    reject_html: bool = False,
    expected_magic: tuple[bytes, ...] | None = None,
    allow_http: bool = False,
    resource_label: str = 'HTTP resource',
) -> str:
    """Atomically download an HTTP resource to ``dest_path`` with checks."""
    _validate_http_url(url, allow_http=allow_http)
    if max_retries < 1:
        raise ValueError(f'max_retries must be >= 1, got {max_retries}.')
    opts = _StreamOptions(
        min_bytes=min_bytes,
        max_bytes=max_bytes,
        expected_magic=expected_magic,
        resource_label=resource_label,
    )

    def _handle_download(resp: requests.Response) -> str:
        _check_http_status(resp, url, resource_label, raise_on_404=True)
        if reject_html:
            _check_html_response(resp, url, resource_label)
        return _stream_response_to_file(resp, dest_path, url, opts)

    return _retry_http_request(
        lambda: _open_http_stream(
            url, session=session, headers=headers, timeout=timeout
        ),
        _handle_download,
        url=url,
        resource_label=resource_label,
        max_retries=max_retries,
        retry_backoff_seconds=retry_backoff_seconds,
        allow_http=allow_http,
    )


def check_http_url_exists(  # noqa: PLR0913 - flat explicit public kwargs
    url: str,
    *,
    session: requests.Session | None = None,
    headers: Mapping[str, str] | None = None,
    timeout: int = 30,
    allow_http: bool = False,
    resource_label: str = 'HTTP resource',
) -> bool:
    """Return True if an HTTP resource responds 2xx, False on HTTP 404."""
    _validate_http_url(url, allow_http=allow_http)
    with _open_http_stream(
        url, session=session, headers=headers, timeout=timeout
    ) as resp:
        _validate_response_urls(resp, allow_http=allow_http)
        return _check_http_status(resp, url, resource_label, raise_on_404=False)


def get_earthdata_credentials_from_netrc(
    netrc_path: str | None = None,
) -> tuple[str | None, str | None]:
    """Read NASA Earthdata credentials from explicit ``.netrc`` host entries.

    Looks up explicit ``urs.earthdata.nasa.gov`` or
    ``gpm1.gesdisc.eosdis.nasa.gov`` stanzas in ``netrc.hosts`` without falling
    back to a ``default`` stanza. Raises if ``netrc_path`` was explicitly
    provided and does not exist or cannot be parsed.
    """
    if netrc_path is not None:
        path = Path(netrc_path)
        if not path.exists():
            raise FileNotFoundError(
                f'Specified netrc_path does not exist: {netrc_path}'
            )
        parsed = netrc.netrc(str(path))
    else:
        default_path = Path('~/.netrc').expanduser()
        if not default_path.exists() and os.name == 'nt':
            default_path = Path('~/_netrc').expanduser()
        if not default_path.exists():
            return None, None
        parsed = netrc.netrc(str(default_path))

    for host in ('urs.earthdata.nasa.gov', 'gpm1.gesdisc.eosdis.nasa.gov'):
        auth_info = parsed.hosts.get(host)
        if auth_info:
            return auth_info[0], auth_info[2]
    return None, None


class EarthdataSession(requests.Session):
    """Custom ``requests.Session`` attaching auth only on HTTPS NASA hosts."""

    def __init__(
        self,
        username: str | None = None,
        password: str | None = None,
        token: str | None = None,
        netrc_path: str | None = None,
    ):
        """Initialize session credentials from args, env vars, or ``.netrc``."""
        super().__init__()
        token = token or os.environ.get('EARTHDATA_TOKEN')
        username = username or os.environ.get('EARTHDATA_USERNAME')
        password = password or os.environ.get('EARTHDATA_PASSWORD')

        if not (username and password) and not token:
            netrc_user, netrc_pass = get_earthdata_credentials_from_netrc(
                netrc_path
            )
            if netrc_user and netrc_pass:
                username, password = netrc_user, netrc_pass

        self.token = token
        self.username = username
        self.password = password

    def _apply_or_strip_auth(
        self, prepared_request: requests.PreparedRequest
    ) -> None:
        """Attach Earthdata credentials only for allowlisted HTTPS NASA URLs."""
        prepared_request.headers.pop('Authorization', None)
        if not _is_allowed_earthdata_url(prepared_request.url):
            return

        if self.token:
            prepared_request.headers['Authorization'] = f'Bearer {self.token}'
        elif self.username and self.password:
            prepared_request.prepare_auth((self.username, self.password))

    def prepare_request(
        self, request: requests.Request
    ) -> requests.PreparedRequest:
        """Prepare request while enforcing the HTTPS NASA host allowlist."""
        prepared = super().prepare_request(request)
        self._apply_or_strip_auth(prepared)
        return prepared

    def rebuild_auth(
        self,
        prepared_request: requests.PreparedRequest,
        response: requests.Response,
    ) -> None:
        """Preserve auth only across redirects to allowlisted HTTPS hosts."""
        del response
        self._apply_or_strip_auth(prepared_request)


def _read_cmr_json_response(
    resp: requests.Response,
    cmr_url: str,
    *,
    max_bytes: int,
) -> dict[str, Any]:
    """Decode a CMR JSON response while enforcing a ``max_bytes`` size cap."""
    resp_headers = getattr(resp, 'headers', None) or {}
    content_length = resp_headers.get('Content-Length')
    if content_length is not None:
        try:
            parsed_len = int(content_length)
        except (TypeError, ValueError):
            parsed_len = None
        if parsed_len is not None and parsed_len > max_bytes:
            raise ValueError(
                f'CMR response from {cmr_url} exceeded maximum allowed '
                f'size ({max_bytes} bytes).'
            )

    if isinstance(resp, requests.Response):
        buf = bytearray()
        for chunk in resp.iter_content(chunk_size=_DOWNLOAD_CHUNK_BYTES):
            if not chunk:
                continue
            buf.extend(chunk)
            if len(buf) > max_bytes:
                raise ValueError(
                    f'CMR response from {cmr_url} exceeded maximum allowed '
                    f'size ({max_bytes} bytes).'
                )
        return dict(json.loads(buf.decode('utf-8')))

    raw_content = getattr(resp, 'content', None)
    if (
        isinstance(raw_content, (bytes, bytearray))
        and len(raw_content) > max_bytes
    ):
        raise ValueError(
            f'CMR response from {cmr_url} exceeded maximum allowed size '
            f'({max_bytes} bytes).'
        )
    return dict(resp.json())


def _extract_cmr_data_urls(payload: Mapping[str, Any]) -> list[str]:
    """Extract sorted unique HTTPS data granule URLs from a CMR JSON payload."""
    entries = payload.get('feed', {}).get('entry', [])
    urls: list[str] = []
    for entry in entries:
        for link in entry.get('links', []):
            href = link.get('href', '')
            rel = link.get('rel', '')
            if (
                href.startswith('https://')
                and 'data#' in rel
                and not href.endswith(('.xml', '.dmrpp', '.s3'))
                and href.endswith(('.RT-H5', '.HDF5', '.h5', '.nc4', '.nc'))
            ):
                urls.append(href)
                break
    return sorted(set(urls))


def query_cmr_granules(  # noqa: PLR0913 - flat explicit CMR query kwargs
    short_name: str,
    date: pd.Timestamp,
    version: str = '07',
    cmr_url: str = DEFAULT_CMR_GRANULES_URL,
    timeout: int = 30,
    *,
    session: requests.Session | None = None,
    max_retries: int = 3,
    retry_backoff_seconds: float = 1.0,
    max_bytes: int = DEFAULT_MAX_CMR_RESPONSE_BYTES,
    allow_http: bool = False,
) -> list[str]:
    """Query NASA's Common Metadata Repository (CMR) for IMERG granule URLs."""
    _validate_http_url(cmr_url, allow_http=allow_http)
    if max_retries < 1:
        raise ValueError(f'max_retries must be >= 1, got {max_retries}.')
    if max_bytes < 1:
        raise ValueError(f'max_bytes must be >= 1, got {max_bytes}.')

    dt = pd.Timestamp(date)
    if dt.tzinfo is not None:
        dt = dt.tz_convert('UTC').tz_localize(None)
    start_iso = dt.strftime('%Y-%m-%dT00:00:00Z')
    end_iso = dt.strftime('%Y-%m-%dT23:59:59Z')
    params = {
        'short_name': short_name,
        'version': version,
        'temporal': f'{start_iso},{end_iso}',
        'page_size': 200,
    }
    getter = session.get if session is not None else requests.get

    def _handle_cmr(resp: requests.Response) -> list[str]:
        resp.raise_for_status()
        payload = _read_cmr_json_response(resp, cmr_url, max_bytes=max_bytes)
        return _extract_cmr_data_urls(payload)

    return _retry_http_request(
        lambda: getter(cmr_url, params=params, timeout=timeout, stream=True),
        _handle_cmr,
        url=cmr_url,
        resource_label='NASA CMR granule query',
        max_retries=max_retries,
        retry_backoff_seconds=retry_backoff_seconds,
        allow_http=allow_http,
    )


__all__ = [
    'DEFAULT_CMR_GRANULES_URL',
    'DEFAULT_MAX_CMR_RESPONSE_BYTES',
    'DEFAULT_MAX_DOWNLOAD_BYTES',
    'EarthdataSession',
    'check_http_url_exists',
    'download_http_file',
    'get_earthdata_credentials_from_netrc',
    'query_cmr_granules',
]
