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
"""Unit tests for openhydronet.utils.http and openhydronet.utils.locks."""

from __future__ import annotations

import concurrent.futures
import io
import json
import threading
import time
import types
import urllib.parse
from typing import TYPE_CHECKING, Any
from unittest import mock

import numpy as np
import pytest
import requests
from requests.adapters import BaseAdapter

from openhydronet.utils import http as http_utils
from openhydronet.utils import locks

if TYPE_CHECKING:
    from collections.abc import Iterator

_INVALID_URLS: tuple[str, ...] = (
    '',
    '   ',
    'ftp://example.com/file',
    'file:///etc/passwd',
    'https://:443/foo',
    'https:///foo',
    'https://user:pass@example.com/v1',
    'https://user@example.com/v1',
    'https://:pass@example.com/v1',
    'https://@example.com/v1',
    'https://example.com:badport/v1',
    'https://example.com:99999/v1',
    'https://example.com/v1\r\nX-Injected: 1',
    'https://example.com/v1\nfoo',
    'https://example.com/v1\tfoo',
    'https://example.com/v1\x00foo',
    'https://example.com/v1\x7ffoo',
    'https://example.com\\@evil.com/v1',
    'https://example.com/v1\\foo',
    'https://example.com/v1\u00a0foo',
    'https://example.com/v1\u2003foo',
)


def _stub_resp(**attrs: Any) -> Any:  # noqa: ANN401
    """Build a lightweight SimpleNamespace HTTP response stub."""
    attrs.setdefault('headers', {})
    return types.SimpleNamespace(**attrs)


class _TrackingSession:
    """Lightweight fake session that records whether close() was called."""

    def __init__(
        self, *, mount_http: bool = True, fail_close: bool = False
    ) -> None:
        self.mount_http = mount_http
        self.fail_close = fail_close
        self.closed = False
        self.close_count = 0

    def close(self) -> None:
        self.closed = True
        self.close_count += 1
        if self.fail_close:
            raise RuntimeError('session close boom')


class _Client(http_utils.ThreadLocalSessionMixin):
    """Concrete client subclass for testing ThreadLocalSessionMixin."""


@pytest.mark.unit
def test_netcdf_lock_acquire_and_release() -> None:
    """Process-wide NETCDF_LOCK acquires and releases cleanly."""
    assert not locks.NETCDF_LOCK.locked()
    with locks.NETCDF_LOCK:
        assert locks.NETCDF_LOCK.locked()
    assert not locks.NETCDF_LOCK.locked()


@pytest.mark.unit
def test_validate_timeout_and_sanitize_secret_text() -> None:
    """Check validate_timeout and sanitize_secret_text edge cases."""
    assert http_utils.validate_timeout(5) == 5.0
    assert http_utils.validate_timeout(np.int64(5)) == 5.0
    assert http_utils.validate_timeout(2.5) == 2.5
    for bad in (
        True,
        False,
        float('nan'),
        float('inf'),
        float('-inf'),
        0,
        -1.5,
        '5',
    ):
        with pytest.raises(ValueError, match='timeout_s'):
            http_utils.validate_timeout(bad)  # type: ignore[arg-type]

    secret = 'my secret+key/val=1'  # noqa: S105
    pct_upper = urllib.parse.quote(secret, safe='').upper()
    pct_lower = urllib.parse.quote(secret, safe='').lower()
    plus_form = urllib.parse.quote_plus(secret)
    raw_text = f'raw={secret} up={pct_upper} lo={pct_lower} plus={plus_form}'
    cleaned = http_utils.sanitize_secret_text(raw_text, secret)
    for token in (secret, pct_upper, pct_lower, plus_form):
        assert token not in cleaned
    assert cleaned == 'raw=*** up=*** lo=*** plus=***'
    assert http_utils.sanitize_secret_text('plain text', '') == 'plain text'

    # Secrets with '/', '"', '\\' are scrubbed across raw, quote(safe='/'),
    # and JSON-escaped forms.
    special_secret = 'tok/with"quote\\slash space'  # noqa: S105
    slash_safe = urllib.parse.quote(special_secret, safe='/')
    json_escaped = json.dumps(special_secret)[1:-1]
    special_text = (
        f'raw={special_secret} slash={slash_safe} json={json_escaped}'
    )
    cleaned_special = http_utils.sanitize_secret_text(
        special_text, special_secret
    )
    for token in (special_secret, slash_safe, json_escaped):
        assert token not in cleaned_special
    assert cleaned_special == 'raw=*** slash=*** json=***'


@pytest.mark.unit
def test_build_http_session_mounts_retry_and_validation() -> None:
    """build_http_session mounts adapters, applies retries, and checks args."""
    sess = http_utils.build_http_session(
        retries=5,
        backoff_factor=0.25,
        status_forcelist=(500, 503),
        mount_http=True,
        pool_maxsize=8,
    )
    try:
        assert set(sess.adapters) == {'https://', 'http://'}
        adapter = sess.get_adapter('https://example.com')
        assert adapter is sess.get_adapter('http://example.com')
        assert adapter.max_retries.total == 5
        assert adapter.max_retries.backoff_factor == 0.25
        assert list(adapter.max_retries.status_forcelist) == [500, 503]
        assert adapter.max_retries.raise_on_status is False
        assert adapter.max_retries.respect_retry_after_header is False
    finally:
        sess.close()

    https_only = http_utils.build_http_session(mount_http=False)
    try:
        assert list(https_only.adapters) == ['https://']
        with pytest.raises(requests.exceptions.InvalidSchema):
            https_only.get('http://example.com', timeout=1)
    finally:
        https_only.close()

    for kwargs, match in (
        ({'retries': -1}, 'retries'),
        ({'retries': True}, 'retries'),
        ({'backoff_factor': -0.5}, 'backoff_factor'),
        ({'backoff_factor': True}, 'backoff_factor'),
        ({'backoff_factor': float('nan')}, 'backoff_factor'),
        ({'backoff_factor': float('inf')}, 'backoff_factor'),
        ({'pool_maxsize': 0}, 'pool_maxsize'),
        ({'pool_maxsize': True}, 'pool_maxsize'),
    ):
        with pytest.raises(ValueError, match=match):
            http_utils.build_http_session(**kwargs)


@pytest.mark.unit
def test_thread_local_session_mixin_lifecycle_and_close_resilience(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Injected stay open; owned close per-thread even if one close raises."""
    injected = _TrackingSession()
    client_inj = _Client(session=injected)  # type: ignore[arg-type]
    assert client_inj.session is injected
    client_inj.close()
    assert not injected.closed

    created: list[_TrackingSession] = []

    def _fake_build(*, mount_http: bool = True) -> _TrackingSession:
        sess = _TrackingSession(mount_http=mount_http)
        created.append(sess)
        return sess

    monkeypatch.setattr(http_utils, 'build_http_session', _fake_build)

    with _Client(mount_http=False) as client:
        first = client.session
        assert client.session is first
        assert first.mount_http is False  # type: ignore[attr-defined]
        other: list[object] = []

        def _worker() -> None:
            s1 = client.session
            assert client.session is s1
            other.append(s1)

        t = threading.Thread(target=_worker)
        t.start()
        t.join()
        assert len(other) == 1
        assert other[0] is not first

    assert len(created) == 2
    assert all(s.closed and s.close_count == 1 for s in created)

    override = _TrackingSession()
    client.session = override  # type: ignore[assignment]
    assert client.session is override
    client.close()
    assert not override.closed

    # If one owned session's close() raises, remaining sessions still close.
    s_ok1 = _TrackingSession()
    s_fail = _TrackingSession(fail_close=True)
    s_ok2 = _TrackingSession()
    resilient = _Client()
    resilient._owned_sessions.extend([s_ok1, s_fail, s_ok2])  # type: ignore[arg-type]  # noqa: SLF001
    with pytest.raises(RuntimeError, match='session close boom'):
        resilient.close()
    assert s_ok1.closed
    assert s_fail.closed
    assert s_ok2.closed


@pytest.mark.unit
def test_thread_local_session_mixin_create_session_hook() -> None:
    """Subclasses can override _create_session while keeping lifecycle mgmt."""
    created: list[_TrackingSession] = []

    class _CustomClient(http_utils.ThreadLocalSessionMixin):
        def _create_session(self) -> requests.Session:
            sess = _TrackingSession(mount_http=False)
            created.append(sess)
            return sess  # type: ignore[return-value]

    with _CustomClient() as client:
        main_sess = client.session
        assert client.session is main_sess
        worker_sessions: list[object] = []

        def _worker() -> None:
            worker_sessions.append(client.session)

        t = threading.Thread(target=_worker)
        t.start()
        t.join()
        assert len(worker_sessions) == 1
        assert worker_sessions[0] is not main_sess

    assert len(created) == 2
    assert all(s.closed and s.close_count == 1 for s in created)


@pytest.mark.unit
def test_thread_local_session_mixin_concurrent_close_race(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent session access and close() never leak unclosed sessions."""
    created: list[_TrackingSession] = []
    created_lock = threading.Lock()

    def _fake_build(*, mount_http: bool = True) -> _TrackingSession:
        sess = _TrackingSession(mount_http=mount_http)
        with created_lock:
            created.append(sess)
        return sess

    monkeypatch.setattr(http_utils, 'build_http_session', _fake_build)
    client = _Client()
    stop_event = threading.Event()
    barrier = threading.Barrier(5)

    def _reader() -> None:
        barrier.wait()
        for _ in range(150):
            assert client.session is not None

    def _closer() -> None:
        barrier.wait()
        while not stop_event.is_set():
            client.close()

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        closer_fut = pool.submit(_closer)
        for fut in [pool.submit(_reader) for _ in range(4)]:
            fut.result()
        stop_event.set()
        closer_fut.result()

    client.close()
    assert created
    assert all(s.closed and s.close_count == 1 for s in created)


@pytest.mark.unit
def test_validate_https_url_and_credentials() -> None:
    """URL validation enforces scheme, host, port, control chars, & redact."""
    assert (
        http_utils.validate_https_url('  https://example.com/v1/test  ')
        == 'https://example.com/v1/test'
    )
    assert (
        http_utils.validate_https_url('HTTPS://example.com/a')
        == 'https://example.com/a'
    )
    assert (
        http_utils.validate_https_url(
            'HTTP://127.0.0.1:8080/a', require_https=False
        )
        == 'http://127.0.0.1:8080/a'
    )
    assert (
        http_utils.validate_https_url('https://[::1]:8443/v1')
        == 'https://[::1]:8443/v1'
    )
    assert (
        http_utils.validate_https_url(
            'http://127.0.0.1:8080/v1', require_https=False
        )
        == 'http://127.0.0.1:8080/v1'
    )
    with pytest.raises(TypeError, match='non-empty string'):
        http_utils.validate_https_url(None)  # type: ignore[arg-type]

    for bad_url in ('http://example.com/v1', *_INVALID_URLS):
        with pytest.raises(ValueError, match='URL') as exc:
            http_utils.validate_https_url(bad_url)
        assert 'user:pass' not in str(exc.value)
        assert 'pass@' not in str(exc.value)

    with pytest.raises(ValueError, match='http:// or https://'):
        http_utils.validate_https_url(
            'ftp://example.com/data', require_https=False
        )

    assert (
        http_utils.validate_https_url_for_credentials(
            ' https://api.example.com/v1 ', 'secret-token'
        )
        == 'https://api.example.com/v1'
    )
    for empty_secret in ('', '   '):
        assert (
            http_utils.validate_https_url_for_credentials(
                'http://127.0.0.1:8080/v1', empty_secret
            )
            == 'http://127.0.0.1:8080/v1'
        )
    with pytest.raises(ValueError, match='https://'):
        http_utils.validate_https_url_for_credentials(
            'http://api.example.com/v1', 'secret-token'
        )
    for bad_url in _INVALID_URLS:
        with pytest.raises(ValueError, match='base URL'):
            http_utils.validate_https_url_for_credentials(bad_url, '')


@pytest.mark.unit
def test_validate_response_urls_history_hosts_and_type_checks() -> None:
    """validate_response_urls catches downgrades, bad hosts, & bare strs."""
    ok_resp = _stub_resp(
        url='https://API.Example.COM/v1/data',
        history=[_stub_resp(url='https://example.com/redirect')],
    )
    http_utils.validate_response_urls(
        ok_resp, allowed_hosts=('example.com', 'api.example.com')
    )

    for bad_hosts in ('api.example.com', b'api.example.com'):
        with pytest.raises(TypeError, match='bare string'):
            http_utils.validate_response_urls(
                ok_resp,
                allowed_hosts=bad_hosts,  # type: ignore[arg-type]
            )

    downgrade_resp = _stub_resp(
        url='https://example.com/final',
        history=[
            _stub_resp(url='https://example.com/start'),
            _stub_resp(url='http://example.com/downgrade'),
        ],
    )
    with pytest.raises(ValueError, match='https://'):
        http_utils.validate_response_urls(downgrade_resp)
    http_utils.validate_response_urls(
        downgrade_resp, require_https=False, allowed_hosts={'example.com'}
    )

    for bad_resp in (
        _stub_resp(
            url='https://api.example.com/final',
            history=[_stub_resp(url='https://evil.example.org/bounce')],
        ),
        _stub_resp(url='https://evil.example.org/final', history=[]),
    ):
        with pytest.raises(ValueError, match='allowed hosts'):
            http_utils.validate_response_urls(
                bad_resp, allowed_hosts={'api.example.com'}
            )

    http_utils.validate_response_urls(mock.MagicMock())
    http_utils.validate_response_urls(_stub_resp(url=None, history=[]))
    http_utils.validate_response_urls(_stub_resp(url='', history=[]))


@pytest.mark.unit
def test_read_bounded_bytes_streaming_content_length_and_unicode() -> None:
    """read_bounded_bytes enforces caps, aborts early, and ignores Unicode ²."""
    for kw, match in (
        ({'max_bytes': 0}, 'max_bytes'),
        ({'max_bytes': True}, 'max_bytes'),
        ({'chunk_size': 0}, 'chunk_size'),
        ({'chunk_size': True}, 'chunk_size'),
    ):
        with pytest.raises(ValueError, match=match):
            http_utils.read_bounded_bytes(mock.MagicMock(), **kw)

    iterated = False

    def _boom_chunks(*, chunk_size: int) -> Iterator[bytes]:
        nonlocal iterated
        del chunk_size
        iterated = True
        yield b'should-not-read'

    cl_resp = _stub_resp(
        headers={'content-length': '100'}, iter_content=_boom_chunks
    )
    with pytest.raises(ValueError, match='Content-Length'):
        http_utils.read_bounded_bytes(cl_resp, max_bytes=16)
    assert not iterated

    # Non-ASCII digit like Unicode '²' in Content-Length is safely ignored.
    unicode_cl_resp = _stub_resp(headers={'Content-Length': '²'}, content=b'ok')
    assert http_utils.read_bounded_bytes(unicode_cl_resp, max_bytes=8) == b'ok'

    yielded: list[int] = []

    def _chunk_stream(*, chunk_size: int) -> Iterator[bytes]:
        del chunk_size
        for idx in range(5):
            yielded.append(idx)
            yield b'abcd'

    with pytest.raises(ValueError, match='exceeds maximum'):
        http_utils.read_bounded_bytes(
            _stub_resp(iter_content=_chunk_stream), max_bytes=10
        )
    assert yielded == [0, 1, 2]

    exact_resp = _stub_resp(
        headers={'Content-Length': '8'},
        iter_content=lambda **_: iter([b'', b'abcd', b'efgh']),
    )
    assert http_utils.read_bounded_bytes(exact_resp, max_bytes=8) == b'abcdefgh'

    real_resp = requests.Response()
    real_resp.status_code = 200
    real_resp.headers['Content-Length'] = '11'
    real_resp.raw = io.BytesIO(b'hello world')
    assert http_utils.read_bounded_bytes(real_resp, max_bytes=11) == (
        b'hello world'
    )

    stub_bytes = _stub_resp(content=b'0123456789')
    assert http_utils.read_bounded_bytes(stub_bytes, max_bytes=10) == (
        b'0123456789'
    )
    with pytest.raises(ValueError, match='exceeds maximum'):
        http_utils.read_bounded_bytes(stub_bytes, max_bytes=9)

    mock_c = mock.MagicMock(headers={}, content=b'abcdef')
    assert http_utils.read_bounded_bytes(mock_c, max_bytes=6) == b'abcdef'
    with pytest.raises(ValueError, match='exceeds maximum'):
        http_utils.read_bounded_bytes(mock_c, max_bytes=5)

    mock_s = mock.MagicMock(headers={})
    mock_s.iter_content.return_value = [b'ab', b'cd']
    assert http_utils.read_bounded_bytes(mock_s, max_bytes=4) == b'abcd'

    closed = {'n': 0}
    http_utils.close_response(
        _stub_resp(close=lambda: closed.__setitem__('n', 1))
    )
    assert closed['n'] == 1
    http_utils.close_response(object())


@pytest.mark.unit
def test_read_bounded_json_streaming_content_and_mock_fallback() -> None:
    """read_bounded_json enforces bounds on streams, bytes, and mock .json()."""
    with pytest.raises(ValueError, match='max_bytes'):
        http_utils.read_bounded_json(mock.MagicMock(), max_bytes=0)

    payload = {'status': 'ok', 'values': [1, 2, 3]}
    encoded = json.dumps(payload).encode('utf-8')
    n = len(encoded)

    stream_resp = _stub_resp(
        headers={'Content-Length': str(n)},
        iter_content=lambda **_: iter([encoded[:8], encoded[8:]]),
    )
    assert http_utils.read_bounded_json(stream_resp, max_bytes=n) == payload
    with pytest.raises(ValueError, match='Content-Length'):
        http_utils.read_bounded_json(stream_resp, max_bytes=n - 1)

    stream_no_cl = _stub_resp(
        iter_content=lambda **_: iter([encoded[:8], encoded[8:]])
    )
    with pytest.raises(ValueError, match='exceeds maximum'):
        http_utils.read_bounded_json(stream_no_cl, max_bytes=n - 1)

    bytes_resp = _stub_resp(content=encoded)
    assert http_utils.read_bounded_json(bytes_resp, max_bytes=n) == payload
    with pytest.raises(ValueError, match='exceeds maximum'):
        http_utils.read_bounded_json(bytes_resp, max_bytes=4)

    assert (
        http_utils.read_bounded_json(_stub_resp(json=lambda: payload))
        == payload
    )
    mock_j = mock.MagicMock(headers={})
    mock_j.json.return_value = payload
    assert http_utils.read_bounded_json(mock_j) == payload

    mock_big = mock.MagicMock(headers={'Content-Length': '9999'})
    mock_big.json.return_value = payload
    with pytest.raises(ValueError, match='Content-Length'):
        http_utils.read_bounded_json(mock_big, max_bytes=100)

    # Deeply nested JSON (bytes and fallback .json()) converts RecursionError
    # to ValueError.
    deep_bytes = (b'[' * 25_000) + (b']' * 25_000)
    with pytest.raises(ValueError, match='Invalid JSON'):
        http_utils.read_bounded_json(
            _stub_resp(content=deep_bytes), max_bytes=len(deep_bytes)
        )
    with (
        mock.patch.object(
            http_utils.json,
            'loads',
            side_effect=RecursionError('deep'),
        ),
        pytest.raises(ValueError, match='Invalid JSON'),
    ):
        http_utils.read_bounded_json(_stub_resp(content=b'{}'))
    with pytest.raises(ValueError, match='Invalid JSON'):
        http_utils.read_bounded_json(
            _stub_resp(json=mock.MagicMock(side_effect=RecursionError('deep')))
        )

    # memoryview chunks and raw content obey max_bytes accurately.
    mv_raw = memoryview(b'abcdef')
    assert (
        http_utils.read_bounded_bytes(_stub_resp(content=mv_raw), max_bytes=6)
        == b'abcdef'
    )
    with pytest.raises(ValueError, match='exceeds maximum'):
        http_utils.read_bounded_bytes(_stub_resp(content=mv_raw), max_bytes=5)
    mv_stream = _stub_resp(
        iter_content=lambda **_: iter([memoryview(b'abc'), memoryview(b'def')])
    )
    assert http_utils.read_bounded_bytes(mv_stream, max_bytes=6) == b'abcdef'


@pytest.mark.unit
def test_read_bounded_deadline_pre_expired_and_mid_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deadlines abort pre-read and mid-stream with default or custom msgs."""
    for bad_deadline in (True, float('nan'), float('inf')):
        with pytest.raises(ValueError, match='deadline'):
            http_utils.read_bounded_bytes(
                _stub_resp(content=b'ok'),
                deadline=bad_deadline,  # type: ignore[arg-type]
            )

    iterated = False

    def _never_iter(*, chunk_size: int) -> Iterator[bytes]:
        nonlocal iterated
        del chunk_size
        iterated = True
        yield b'x'

    expired = time.monotonic() - 1.0
    with pytest.raises(TimeoutError, match='HTTP response read timed out'):
        http_utils.read_bounded_bytes(
            _stub_resp(iter_content=_never_iter), deadline=expired
        )
    assert not iterated

    with pytest.raises(TimeoutError, match='custom deadline msg'):
        http_utils.read_bounded_json(
            _stub_resp(json=lambda: {'a': 1}),
            deadline=expired,
            timeout_msg='custom deadline msg',
        )

    # Mid-stream clock advances past deadline on second chunk.
    clock = iter([10.0, 10.0, 10.5, 11.5])
    monkeypatch.setattr(http_utils.time, 'monotonic', lambda: next(clock))
    seen: list[bytes] = []

    def _slow_chunks(*, chunk_size: int) -> Iterator[bytes]:
        del chunk_size
        for chunk in (b'{"a":', b'1}', b'extra'):
            seen.append(chunk)
            yield chunk

    with pytest.raises(TimeoutError, match='deadline exceeded'):
        http_utils.read_bounded_json(
            _stub_resp(iter_content=_slow_chunks),
            deadline=11.0,
            timeout_msg='deadline exceeded',
        )
    assert seen == [b'{"a":', b'1}']


@pytest.mark.unit
def test_request_bounded_validation_streaming_and_cleanup() -> None:
    """request_bounded validates URL/status/bounds and always closes resp."""
    closed_calls: list[int] = []

    def _make_resp(
        *,
        url: str = 'https://api.example.com/v1',
        payload: bytes = b'{"ok": true}',
        status_err: Exception | None = None,
        history: list[object] | None = None,
    ) -> Any:  # noqa: ANN401
        def _raise() -> None:
            if status_err is not None:
                raise status_err

        return _stub_resp(
            url=url,
            history=history or [],
            iter_content=lambda **_: iter([payload[:5], payload[5:]]),
            raise_for_status=_raise,
            close=lambda: closed_calls.append(1),
        )

    sess = mock.MagicMock(spec=requests.Session)
    sess.get.return_value = _make_resp()

    result = http_utils.request_bounded(
        sess,
        'https://api.example.com/v1',
        as_json=True,
        max_bytes=64,
        timeout=(5.0, 15.0),
        allowed_hosts=('api.example.com',),
        params={'q': '1'},
        headers={'Accept': 'application/json'},
    )
    assert result == {'ok': True}
    assert len(closed_calls) == 1
    sess.get.assert_called_once_with(
        'https://api.example.com/v1',
        params={'q': '1'},
        headers={'Accept': 'application/json'},
        timeout=(5.0, 15.0),
        stream=True,
        allow_redirects=False,
    )

    # Bytes mode works cleanly.
    sess.get.return_value = _make_resp(payload=b'raw-bytes')
    assert (
        http_utils.request_bounded(
            sess, 'https://api.example.com/bin', max_bytes=32
        )
        == b'raw-bytes'
    )
    assert len(closed_calls) == 2

    # HTTP error still closes response.
    sess.get.return_value = _make_resp(
        status_err=requests.HTTPError('503 Service Unavailable')
    )
    with pytest.raises(requests.HTTPError, match='503'):
        http_utils.request_bounded(sess, 'https://api.example.com/err')
    assert len(closed_calls) == 3

    # Redirect to disallowed host fails and still closes response.
    sess.get.return_value = _make_resp(url='https://evil.example.org/final')
    with pytest.raises(ValueError, match='allowed hosts'):
        http_utils.request_bounded(
            sess,
            'https://api.example.com/start',
            allowed_hosts={'api.example.com'},
        )
    assert len(closed_calls) == 4

    # Oversized body fails and closes response.
    sess.get.return_value = _make_resp(payload=b'0123456789')
    with pytest.raises(ValueError, match='exceeds maximum'):
        http_utils.request_bounded(
            sess, 'https://api.example.com/big', max_bytes=5
        )
    assert len(closed_calls) == 5

    # Pre-request checks reject HTTP downgrade, expired deadline, bad timeout.
    sess.get.reset_mock()
    with pytest.raises(ValueError, match='https://'):
        http_utils.request_bounded(sess, 'http://api.example.com/v1')
    with pytest.raises(TimeoutError, match='HTTP response read timed out'):
        http_utils.request_bounded(
            sess,
            'https://api.example.com/v1',
            deadline=time.monotonic() - 1.0,
        )
    with pytest.raises(ValueError, match='timeout'):
        http_utils.request_bounded(
            sess, 'https://api.example.com/v1', timeout=-1.0
        )
    with pytest.raises(ValueError, match='timeout'):
        http_utils.request_bounded(
            sess,
            'https://api.example.com/v1',
            timeout=(1.0,),  # type: ignore[arg-type]
        )
    sess.get.assert_not_called()


class _TrackingBytesIO(io.BytesIO):
    """BytesIO stream that counts reads and tracks close/release_conn calls."""

    def __init__(self, initial_bytes: bytes) -> None:
        super().__init__(initial_bytes)
        self.bytes_read = 0
        self.released = False

    def read(self, size: int | None = -1) -> bytes:
        data = super().read(size)
        self.bytes_read += len(data)
        return data

    def release_conn(self) -> None:
        self.released = True
        self.close()


@pytest.mark.unit
def test_bounded_redirect_session_disable_and_discard_3xx_body() -> None:
    """Verify disable_redirects=True leaves resp.next None & 3xx discards."""

    class _RedirectAdapter(BaseAdapter):
        def __init__(self) -> None:
            super().__init__()
            self.raw_302: _TrackingBytesIO | None = None

        def send(
            self,
            request: requests.PreparedRequest,
            **kwargs: object,  # noqa: ARG002
        ) -> requests.Response:
            resp = requests.Response()
            resp.request = request
            resp.url = str(request.url)
            if str(request.url).endswith('/start'):
                resp.status_code = 302
                resp.headers['Location'] = 'https://example.com/final'
                self.raw_302 = _TrackingBytesIO(b'x' * 4096)
                resp.raw = self.raw_302
            else:
                resp.status_code = 200
                resp.raw = _TrackingBytesIO(b'ok')
            return resp

        def close(self) -> None:
            return None

    # disable_redirects=True: resp.next is None and 0 bytes buffered on 302.
    adapter_disabled = _RedirectAdapter()
    sess_disabled = http_utils.build_http_session(disable_redirects=True)
    try:
        sess_disabled.mount('https://', adapter_disabled)
        resp = sess_disabled.get(
            'https://example.com/start', allow_redirects=False, stream=True
        )
        try:
            assert resp.status_code == 302
            assert resp.next is None
            assert resp.history == []
            assert adapter_disabled.raw_302 is not None
            assert adapter_disabled.raw_302.bytes_read == 0
        finally:
            resp.close()
    finally:
        sess_disabled.close()

    # disable_redirects=False: 3xx body is closed & zeroed before redirect.
    adapter_follow = _RedirectAdapter()
    sess_follow = http_utils.build_http_session(disable_redirects=False)
    try:
        sess_follow.mount('https://', adapter_follow)
        resp = sess_follow.get('https://example.com/start', stream=True)
        try:
            assert resp.status_code == 200
            assert resp.content == b'ok'
            assert len(resp.history) == 1
            assert resp.history[0].status_code == 302
            assert resp.history[0].content == b''
            assert adapter_follow.raw_302 is not None
            assert adapter_follow.raw_302.closed is True
            assert adapter_follow.raw_302.bytes_read == 0
        finally:
            resp.close()
    finally:
        sess_follow.close()

    # ThreadLocalSessionMixin forwards disable_redirects=True to built session.
    with _Client(mount_http=False, disable_redirects=True) as client_nr:
        assert getattr(client_nr.session, '_disable_redirects', False) is True


@pytest.mark.unit
def test_build_session_trust_env_and_thread_local_prunes_dead_threads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """build_http_session honors trust_env; mixin prunes exited threads."""
    s_default = http_utils.build_http_session()
    s_no_env = http_utils.build_http_session(trust_env=False)
    try:
        assert s_default.trust_env is True
        assert s_no_env.trust_env is False
    finally:
        s_default.close()
        s_no_env.close()

    created: list[_TrackingSession] = []

    def _fake_build(*, mount_http: bool = True) -> _TrackingSession:
        sess = _TrackingSession(mount_http=mount_http)
        created.append(sess)
        return sess

    monkeypatch.setattr(http_utils, 'build_http_session', _fake_build)
    with _Client() as client:
        for _ in range(3):
            t = threading.Thread(target=lambda: client.session)
            t.start()
            t.join()
        # Allocating on main thread prunes the 3 exited-thread sessions.
        _ = client.session
        assert len(created) == 4
        assert all(s.closed and s.close_count == 1 for s in created[:3])
        assert not created[3].closed
        assert len(client._owned_sessions) == 1  # noqa: SLF001
    assert created[3].close_count == 1


@pytest.mark.unit
def test_request_bounded_prechecks_deadline_clamp_status_and_redirects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """request_bounded validates ints, clamps timeout, & checks redirects."""
    sess = mock.MagicMock(spec=requests.Session)
    for bad in (0, -1, True, 1.5, '10'):
        with pytest.raises(ValueError, match='max_bytes'):
            http_utils.request_bounded(
                sess,
                'https://api.example.com/v1',
                max_bytes=bad,  # type: ignore[arg-type]
            )
    sess.get.assert_not_called()

    with pytest.raises(ValueError, match='chunk_size'):
        http_utils.read_bounded_bytes(
            _stub_resp(content=b'x'),
            chunk_size=1.5,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match='max_bytes'):
        http_utils.read_bounded_bytes(
            _stub_resp(content=b'x'),
            max_bytes=2.5,  # type: ignore[arg-type]
        )

    # Timeout clamping for scalar and (connect, read) tuple.
    monkeypatch.setattr(http_utils.time, 'monotonic', lambda: 100.0)
    sess.get.return_value = _stub_resp(
        url='https://api.example.com/v1',
        status_code=200,
        content=b'ok',
        raise_for_status=lambda: None,
        close=lambda: None,
    )
    assert (
        http_utils.request_bounded(
            sess, 'https://api.example.com/v1', timeout=30.0, deadline=102.5
        )
        == b'ok'
    )
    assert sess.get.call_args.kwargs['timeout'] == pytest.approx(2.5)
    http_utils.request_bounded(
        sess, 'https://api.example.com/v1', timeout=(1.0, 30.0), deadline=102.5
    )
    assert sess.get.call_args.kwargs['timeout'] == pytest.approx((1.0, 2.5))

    # Post-EOF deadline check catches timeout occurring during final read.
    clock = iter([10.0, 10.0, 10.0, 12.0])
    monkeypatch.setattr(http_utils.time, 'monotonic', lambda: next(clock))
    with pytest.raises(TimeoutError, match='HTTP response read timed out'):
        http_utils.read_bounded_bytes(
            _stub_resp(iter_content=lambda **_: iter([b'ok'])), deadline=11.0
        )
    monkeypatch.undo()

    # ok_statuses and default 3xx rejection.
    closed = 0

    def _mk(status: int, *, location: str | None = None) -> Any:  # noqa: ANN401
        hdrs = {'Location': location} if location else {}

        def _close() -> None:
            nonlocal closed
            closed += 1

        return _stub_resp(
            url='https://api.example.com/v1',
            status_code=status,
            headers=hdrs,
            content=b'data',
            raise_for_status=lambda: None,
            close=_close,
        )

    sess.get.return_value = _mk(204)
    with pytest.raises(requests.HTTPError, match='204'):
        http_utils.request_bounded(
            sess, 'https://api.example.com/v1', ok_statuses={200}
        )
    sess.get.return_value = _mk(302, location='https://api.example.com/next')
    with pytest.raises(requests.HTTPError, match='302'):
        http_utils.request_bounded(sess, 'https://api.example.com/v1')
    assert closed == 2

    # Manual redirect following closes intermediate response & validates hops.
    sess.get.reset_mock()
    sess.get.side_effect = [
        _mk(302, location='https://cdn.example.com/final'),
        _mk(200),
    ]
    assert (
        http_utils.request_bounded(
            sess,
            'https://api.example.com/start',
            allow_redirects=True,
            allowed_hosts={'api.example.com', 'cdn.example.com'},
            headers={'Authorization': 'Bearer tok'},
        )
        == b'data'
    )
    hop2_headers = sess.get.call_args_list[1].kwargs['headers']
    assert {k: hop2_headers[k] for k in ('Authorization', 'Cookie')} == {
        'Authorization': None,
        'Cookie': None,
    }
    assert closed == 4

    sess.get.reset_mock()
    sess.get.side_effect = [_mk(302, location='https://evil.example.org/x')]
    with pytest.raises(ValueError, match='allowed hosts'):
        http_utils.request_bounded(
            sess,
            'https://api.example.com/start',
            allow_redirects=True,
            allowed_hosts={'api.example.com'},
        )
    assert sess.get.call_count == 1
    assert closed == 5

    # Session with _disable_redirects=True ignores allow_redirects=True.
    sess._disable_redirects = True  # noqa: SLF001
    sess.get.side_effect = [_mk(302, location='https://api.example.com/next')]
    with pytest.raises(requests.HTTPError, match='302'):
        http_utils.request_bounded(
            sess, 'https://api.example.com/start', allow_redirects=True
        )


class _RecordingAdapter(BaseAdapter):
    """Minimal adapter recording prepared requests and returning canned hops."""

    def __init__(self, responses: list[tuple[int, dict[str, str]]]) -> None:
        super().__init__()
        self._responses = list(responses)
        self.sent: list[requests.PreparedRequest] = []

    def send(  # noqa: PLR0913, PLR0917
        self,
        request: requests.PreparedRequest,
        stream: bool = False,  # noqa: FBT001, FBT002
        timeout: float | tuple[float, float] | tuple[float, None] | None = None,
        verify: bool | str = True,  # noqa: FBT001, FBT002
        cert: bytes | str | tuple[bytes | str, bytes | str] | None = None,
        proxies: dict[str, str] | None = None,  # type: ignore[override]
    ) -> requests.Response:
        del stream, timeout, verify, cert, proxies
        self.sent.append(request)
        status, hdrs = self._responses.pop(0)
        resp = requests.Response()
        resp.request = request
        resp.status_code = status
        resp.url = request.url or ''
        resp.headers.update(hdrs)
        resp.raw = io.BytesIO(b'ok' if status == 200 else b'')
        return resp

    def close(self) -> None:
        return None


@pytest.mark.unit
def test_request_bounded_strips_session_auth_and_headers_cross_origin() -> None:
    """Cross-origin redirects drop session/per-call creds even on A->B->A."""
    adapter = _RecordingAdapter(
        [
            (302, {'Location': 'https://b.example.com/step2'}),
            (302, {'Location': 'https://a.example.com/back'}),
            (200, {}),
        ]
    )
    with requests.Session() as sess:
        sess.trust_env = False
        sess.mount('https://', adapter)
        sess.headers.update(
            {
                'authorization': 'Bearer sess-tok',
                'PROXY-AUTHORIZATION': 'Basic sess-proxy',
                'Cookie': 'sid=secret',
                'X-Keep': 'session-val',
            }
        )
        sess.auth = ('alice', 's3cr3t')
        body = http_utils.request_bounded(
            sess,
            'https://a.example.com/start',
            allow_redirects=True,
            allowed_hosts={'a.example.com', 'b.example.com'},
            headers={'Authorization': 'Bearer req-tok', 'X-Req': '1'},
        )
    assert body == b'ok'
    assert len(adapter.sent) == 3
    assert adapter.sent[0].headers['Authorization'] == 'Basic YWxpY2U6czNjcjN0'
    for hop_req in adapter.sent[1:]:
        lowered = {k.lower(): v for k, v in hop_req.headers.items()}
        assert 'authorization' not in lowered
        assert 'proxy-authorization' not in lowered
        assert 'cookie' not in lowered
        assert lowered['x-keep'] == 'session-val'
        assert lowered['x-req'] == '1'


@pytest.mark.unit
def test_request_bounded_same_origin_keeps_creds_and_omits_auth_kwarg() -> None:
    """Same-origin redirects keep credentials and skip the ``auth`` kwarg."""
    calls: list[dict[str, Any]] = []
    resps = [
        _stub_resp(
            url='https://a.example.com/1',
            status_code=302,
            headers={'Location': 'https://a.example.com/2'},
            content=b'',
            raise_for_status=lambda: None,
            close=lambda: None,
        ),
        _stub_resp(
            url='https://a.example.com/2',
            status_code=200,
            headers={},
            content=b'done',
            raise_for_status=lambda: None,
            close=lambda: None,
        ),
    ]

    class _StrictSession:
        def get(  # noqa: PLR0913
            self,
            url: str,
            *,
            params: object,
            headers: object,
            timeout: object,
            stream: bool,
            allow_redirects: bool,
        ) -> object:
            calls.append(
                {
                    'url': url,
                    'params': params,
                    'headers': headers,
                    'timeout': timeout,
                    'stream': stream,
                    'allow_redirects': allow_redirects,
                }
            )
            return resps.pop(0)

    out = http_utils.request_bounded(
        _StrictSession(),  # type: ignore[arg-type]
        'https://a.example.com/1',
        allow_redirects=True,
        headers={'Authorization': 'Bearer same'},
    )
    assert out == b'done'
    assert len(calls) == 2
    assert calls[1]['headers'] == {'Authorization': 'Bearer same'}
