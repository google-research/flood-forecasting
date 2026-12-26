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
"""Security tests for OpenHydroNet HTTP server hardening."""

from __future__ import annotations

import gc
import http.client
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
import weakref
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

from frontend import _model_catalog as mc
from frontend import jobs as jobs_mod
from frontend import profile_manager as pm_mod
from frontend import server as server_mod
from frontend.server import OpenHydroNetHandler
from frontend.tests.conftest import make_symlink

_MAX_POST_OVERFLOW = 16 * 1024 * 1024 + 1


@pytest.mark.unit
class ServerSecurityTest(unittest.TestCase):
    """Verify HTTP security hardening across traversal, CORS, CSRF, & input."""

    def setUp(self) -> None:
        """Create a temporary static directory and start the HTTP server."""
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root_dir = Path(self.temp_dir.name)
        self.static_dir = self.root_dir / 'static'
        self.static_dir.mkdir(parents=True, exist_ok=True)
        (self.static_dir / 'public.txt').write_text(
            'public_content',
            encoding='utf-8',
        )
        self.secret_file = self.root_dir / 'static_secret.txt'
        self.secret_file.write_text('secret_content', encoding='utf-8')

        self.patcher = mock.patch.object(
            server_mod,
            'STATIC_DIR',
            self.static_dir,
        )
        self.patcher.start()

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), OpenHydroNetHandler)
        self.port = self.server.server_port
        self.server_thread = threading.Thread(
            target=self.server.serve_forever,
            daemon=True,
        )
        self.server_thread.start()

    def tearDown(self) -> None:
        """Stop the test HTTP server and clean up the temporary directory."""
        self.server.shutdown()
        self.server.server_close()
        self.server_thread.join(timeout=5.0)
        self.patcher.stop()
        self.temp_dir.cleanup()

    def _raw_request(
        self,
        method: str,
        path: str,
        *,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=10)
        try:
            req_headers = dict(headers or {})
            conn.putrequest(
                method,
                path,
                skip_host='Host' in req_headers,
                skip_accept_encoding=True,
            )
            for k, v in req_headers.items():
                conn.putheader(k, v)
            if (
                body is not None
                and 'Content-Length' not in req_headers
                and 'Transfer-Encoding' not in req_headers
            ):
                conn.putheader('Content-Length', str(len(body)))
            conn.endheaders()
            if body:
                conn.send(body)
            resp = conn.getresponse()
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            return resp.status, resp_headers, resp.read()
        finally:
            conn.close()

    def _json_post(
        self,
        path: str,
        payload: object,
        *,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], dict[str, Any]]:
        body = json.dumps(payload).encode('utf-8')
        req_headers = {'Content-Type': 'application/json', **(headers or {})}
        status, resp_headers, raw = self._raw_request(
            'POST', path, body=body, headers=req_headers
        )
        return status, resp_headers, json.loads(raw.decode('utf-8'))

    def test_public_handler_export_is_openhydronet_only(self) -> None:
        """Verify server exports `OpenHydroNetHandler` cleanly."""
        assert hasattr(server_mod, 'OpenHydroNetHandler')
        assert 'OpenHydroNetHandler' in server_mod.__all__

    def test_static_path_traversal_blocked(self) -> None:
        """Ensure valid static files serve and traversal paths return 404."""
        status, headers, body = self._raw_request('GET', '/static/public.txt')
        assert status == 200
        assert body.decode('utf-8') == 'public_content'
        assert headers.get('content-length') == str(len(b'public_content'))

        for bad_path in (
            '/static/../static_secret.txt',
            '/static/%2e%2e/static_secret.txt',
        ):
            st_bad, _, _ = self._raw_request('GET', bad_path)
            assert st_bad == 404, bad_path

    def test_static_symlink_blocked(self) -> None:
        """Ensure symlinks inside the static directory return 404."""
        sym_path = self.static_dir / 'escape.txt'
        make_symlink(sym_path, self.secret_file)
        st_sym, _, _ = self._raw_request('GET', '/static/escape.txt')
        assert st_sym == 404

    def test_cors_strict_loopback_origin_validation(self) -> None:
        """Verify prefix-spoofed and absent origins never get reflected."""
        # Absent Origin: no Access-Control-Allow-Origin, Vary: Origin present.
        status, headers, _ = self._raw_request('GET', '/api/datasets')
        assert status == 200
        assert 'access-control-allow-origin' not in headers
        assert 'Origin' in headers.get('vary', '')
        assert 'X-User-Profile' in headers.get(
            'access-control-allow-headers', ''
        )

        # Valid loopback origins on the exact bound port are echoed verbatim.
        for allowed in (
            f'http://localhost:{self.port}',
            f'http://127.0.0.1:{self.port}',
            f'http://[::1]:{self.port}',
        ):
            st, hdrs, _ = self._raw_request(
                'GET', '/api/datasets', headers={'Origin': allowed}
            )
            assert st == 200
            assert hdrs.get('access-control-allow-origin') == allowed
            assert 'Origin' in hdrs.get('vary', '')

        # Cross-port loopback, spoofed, and malformed origins never get ACAO.
        wrong_port = self.port + 1 if self.port < 65535 else self.port - 1
        for disallowed in (
            f'http://localhost:{wrong_port}',
            f'http://127.0.0.1:{wrong_port}',
            'https://localhost',
            'http://localhost.evil.com',
            'http://127.0.0.1.evil.com',
            'https://evil.example',
            'http://user@localhost:8080',
            'http://localhost:8080/extra',
            'http://localhost:8080?q=1',
            'null',
        ):
            st, hdrs, _ = self._raw_request(
                'GET', '/api/datasets', headers={'Origin': disallowed}
            )
            assert st == 200
            assert 'access-control-allow-origin' not in hdrs, disallowed
            assert 'Origin' in hdrs.get('vary', '')

    def test_host_header_dns_rebinding_rejected(self) -> None:
        """Verify non-loopback `Host` headers return 403 on GET/POST/OPTIONS."""
        for bad_host in (
            'evil.example:8080',
            'localhost.evil.com:8080',
            '127.0.0.1.evil.com',
            'user@localhost:8080',
        ):
            for method, path in (
                ('GET', '/api/datasets'),
                ('OPTIONS', '/api/datasets'),
                ('POST', '/api/watersheds/clear'),
            ):
                headers = {'Host': bad_host}
                body = b'{}' if method == 'POST' else None
                if method == 'POST':
                    headers['Content-Type'] = 'application/json'
                st, _, _ = self._raw_request(
                    method, path, body=body, headers=headers
                )
                assert st == 403, (method, bad_host)

    def test_post_csrf_origin_referer_sec_fetch_and_content_type(self) -> None:
        """Verify CSRF defenses block cross-site and non-JSON POST requests."""
        for bad_headers in (
            {'Origin': 'https://evil.example'},
            {'Origin': 'http://localhost.evil.com'},
            {'Referer': 'https://evil.example/attack'},
            {'Referer': 'http://localhost.evil.com/page'},
            {'Sec-Fetch-Site': 'cross-site'},
        ):
            st, _, _ = self._json_post(
                '/api/watersheds/clear', {}, headers=bad_headers
            )
            assert st == 403, bad_headers

        # Non-JSON and missing Content-Type must be rejected with 415.
        for bad_ct_headers in (
            {'Content-Type': 'text/plain'},
            {'Content-Type': 'application/x-www-form-urlencoded'},
            {},
        ):
            st, _, _ = self._raw_request(
                'POST',
                '/api/watersheds/clear',
                body=b'{}',
                headers=bad_ct_headers,
            )
            assert st == 415, bad_ct_headers

        # Legitimate loopback Origin + same-origin + JSON succeeds.
        st_ok, _, payload = self._json_post(
            '/api/watersheds/clear',
            {},
            headers={
                'Origin': f'http://localhost:{self.port}',
                'Sec-Fetch-Site': 'same-origin',
            },
        )
        assert st_ok == 200
        assert payload['status'] == 'cleared'

    def test_bounded_post_body_and_safe_json_parsing(self) -> None:
        """Verify early 404, 413 cap, 411 chunked, and 400 malformed JSON."""
        # Unknown route returns 404 before reading oversized Content-Length.
        st_404, _, _ = self._raw_request(
            'POST',
            '/api/does-not-exist',
            body=None,
            headers={
                'Content-Type': 'application/json',
                'Content-Length': str(_MAX_POST_OVERFLOW),
            },
        )
        assert st_404 == 404

        # Known route with oversized Content-Length returns 413.
        st_413, _, _ = self._raw_request(
            'POST',
            '/api/watersheds/clear',
            body=None,
            headers={
                'Content-Type': 'application/json',
                'Content-Length': str(_MAX_POST_OVERFLOW),
            },
        )
        assert st_413 == 413

        # Transfer-Encoding: chunked returns 411.
        st_411, _, _ = self._raw_request(
            'POST',
            '/api/watersheds/clear',
            body=None,
            headers={
                'Content-Type': 'application/json',
                'Transfer-Encoding': 'chunked',
            },
        )
        assert st_411 == 411

        # Negative / non-integer Content-Length returns 400.
        for bad_cl in ('-1', 'notanint'):
            st_cl, _, _ = self._raw_request(
                'POST',
                '/api/watersheds/clear',
                body=None,
                headers={
                    'Content-Type': 'application/json',
                    'Content-Length': bad_cl,
                },
            )
            assert st_cl == 400, bad_cl

        # Malformed JSON, non-dict JSON, and NaN/Infinity return 400.
        for bad_body in (
            b'{not valid json',
            b'[1, 2, 3]',
            b'"just a string"',
            b'{"val": NaN}',
            b'{"val": Infinity}',
        ):
            st_json, _, _ = self._raw_request(
                'POST',
                '/api/watersheds/clear',
                body=bad_body,
                headers={'Content-Type': 'application/json'},
            )
            assert st_json == 400, bad_body

    def test_model_run_dir_rejected_over_http(self) -> None:
        """Verify client-supplied `model_run_dir` returns 400 on ML routes."""
        with (
            mock.patch.object(
                server_mod, 'run_hydrological_model_for_basin'
            ) as spy_run,
            mock.patch.object(
                server_mod, 'run_data_assimilation_for_basin'
            ) as spy_da,
        ):
            st_run, _, body_run = self._json_post(
                '/api/forecast/run-model',
                {
                    'catchment_id': 'basin_1',
                    'model_run_dir': '/etc/passwd',
                },
            )
            assert st_run == 400
            assert 'model_run_dir' in body_run['error']
            assert 'model_id' in body_run['error']
            spy_run.assert_not_called()

            st_da, _, body_da = self._json_post(
                '/api/forecast/assimilate',
                {
                    'catchment_id': 'basin_1',
                    'model_run_dir': '/tmp/arbitrary_model',  # noqa: S108
                },
            )
            assert st_da == 400
            assert 'model_run_dir' in body_da['error']
            assert 'model_id' in body_da['error']
            spy_da.assert_not_called()

    def test_invalid_username_rejected_with_400(self) -> None:
        """Verify unsafe usernames fail with HTTP 400 across all inputs."""
        for bad_user in ('../etc', 'a..b', 'alice/bob', '.hidden', 'bad;user'):
            st_hdr, _, _ = self._raw_request(
                'GET',
                '/api/watersheds',
                headers={'X-User-Profile': bad_user},
            )
            assert st_hdr == 400, ('header', bad_user)

            st_body, _, _ = self._json_post(
                '/api/watersheds/clear', {'username': bad_user}
            )
            assert st_body == 400, ('body', bad_user)

        st_q, _, _ = self._raw_request('GET', '/api/watersheds?username=a..b')
        assert st_q == 400

    def test_security_headers_and_sanitized_500_errors(self) -> None:
        """Verify security headers on responses and sanitized 500 errors."""
        status, headers, _ = self._raw_request('GET', '/api/datasets')
        assert status == 200
        assert headers.get('x-content-type-options') == 'nosniff'
        assert headers.get('x-frame-options') == 'DENY'
        assert headers.get('referrer-policy') == 'no-referrer'
        csp = headers.get('content-security-policy', '')
        assert "frame-ancestors 'none'" in csp
        assert "object-src 'none'" in csp
        assert "base-uri 'self'" in csp
        assert 'no-store' in headers.get('cache-control', '')

        with mock.patch.object(
            server_mod,
            'list_weather_sources',
            side_effect=RuntimeError('boom at /home/secret/private_file.dat'),
        ):
            st_500, _, raw_500 = self._raw_request(
                'GET', '/api/weather/sources'
            )
        assert st_500 == 500
        err_payload = json.loads(raw_500.decode('utf-8'))
        assert err_payload['error'] == 'Internal server error'
        assert '/home/secret' not in err_payload['error']

    def test_origin_rejects_tab_space_and_control_chars(self) -> None:
        """Verify tabs, spaces, and control chars in Origin/Referer fail."""
        tab_origin = f'http://local\thost:{self.port}'
        st_get, hdrs_get, _ = self._raw_request(
            'GET', '/api/datasets', headers={'Origin': tab_origin}
        )
        assert st_get == 200
        assert 'access-control-allow-origin' not in hdrs_get

        st_post, _, _ = self._json_post(
            '/api/watersheds/clear',
            {},
            headers={'Origin': tab_origin},
        )
        assert st_post == 403

        for bad_url in (
            'http://local\thost:8080',
            'http://local host:8080',
            'http://localhost:8080\x0b',
        ):
            assert not server_mod._is_loopback_http_url(  # noqa: SLF001
                bad_url, strict_origin=True
            )
            assert not server_mod._is_loopback_http_url(  # noqa: SLF001
                bad_url, strict_origin=False
            )

    def test_non_loopback_host_csrf_same_origin_allowed_cross_origin_blocked(
        self,
    ) -> None:
        """Verify `--host 0.0.0.0` allows same-origin POSTs, blocks others."""
        ext_server = ThreadingHTTPServer(
            ('0.0.0.0', 0),  # noqa: S104
            OpenHydroNetHandler,
        )
        ext_server.allowed_hosts = frozenset(  # type: ignore[attr-defined]
            {'192.168.1.50', 'hydro.example.com'}
        )
        ext_port = ext_server.server_port
        ext_thread = threading.Thread(
            target=ext_server.serve_forever, daemon=True
        )
        ext_thread.start()

        def _ext_request(
            path: str,
            *,
            body: bytes = b'{}',
            headers: dict[str, str],
        ) -> int:
            conn = http.client.HTTPConnection('127.0.0.1', ext_port, timeout=10)
            try:
                conn.putrequest(
                    'POST',
                    path,
                    skip_host='Host' in headers,
                    skip_accept_encoding=True,
                )
                for key, val in headers.items():
                    conn.putheader(key, val)
                conn.putheader('Content-Length', str(len(body)))
                conn.endheaders()
                conn.send(body)
                return conn.getresponse().status
            finally:
                conn.close()

        try:
            # Same-origin IP + port POST is allowed.
            assert (
                _ext_request(
                    '/api/watersheds/clear',
                    headers={
                        'Host': f'192.168.1.50:{ext_port}',
                        'Origin': f'http://192.168.1.50:{ext_port}',
                        'Sec-Fetch-Site': 'same-origin',
                        'Content-Type': 'application/json',
                    },
                )
                == 200
            )
            # Same-origin behind default-port HTTPS reverse proxy is allowed.
            assert (
                _ext_request(
                    '/api/watersheds/clear',
                    headers={
                        'Host': 'hydro.example.com',
                        'Origin': 'https://hydro.example.com',
                        'Referer': 'https://hydro.example.com/dashboard',
                        'Content-Type': 'application/json',
                    },
                )
                == 200
            )
            # Cross-origin, port mismatch, userinfo, tab, and cross-site fail.
            for bad_headers in (
                {
                    'Host': f'192.168.1.50:{ext_port}',
                    'Origin': 'https://evil.example',
                    'Content-Type': 'application/json',
                },
                {
                    'Host': f'192.168.1.50:{ext_port}',
                    'Origin': 'http://192.168.1.50:9999',
                    'Content-Type': 'application/json',
                },
                {
                    'Host': f'192.168.1.50:{ext_port}',
                    'Referer': 'https://evil.example/attack',
                    'Content-Type': 'application/json',
                },
                {
                    'Host': f'192.168.1.50:{ext_port}',
                    'Origin': f'http://192.168.1.50:{ext_port}',
                    'Sec-Fetch-Site': 'cross-site',
                    'Content-Type': 'application/json',
                },
                {
                    'Host': f'192.168.1.50:{ext_port}',
                    'Origin': f'http://user@192.168.1.50:{ext_port}',
                    'Content-Type': 'application/json',
                },
                {
                    'Host': f'192.168.1.50:{ext_port}',
                    'Origin': f'http://192.168.1.\t50:{ext_port}',
                    'Content-Type': 'application/json',
                },
            ):
                assert (
                    _ext_request(
                        '/api/watersheds/clear',
                        headers=bad_headers,
                    )
                    == 403
                ), bad_headers

            # Non-JSON Content-Type remains blocked with 415.
            assert (
                _ext_request(
                    '/api/watersheds/clear',
                    headers={
                        'Host': f'192.168.1.50:{ext_port}',
                        'Origin': f'http://192.168.1.50:{ext_port}',
                        'Content-Type': 'text/plain',
                    },
                )
                == 415
            )
            # Un-allowlisted Host header is rejected with 403.
            assert (
                _ext_request(
                    '/api/watersheds/clear',
                    headers={
                        'Host': 'unlisted.example.com',
                        'Origin': 'https://unlisted.example.com',
                        'Content-Type': 'application/json',
                    },
                )
                == 403
            )
        finally:
            ext_server.shutdown()
            ext_server.server_close()
            ext_thread.join(timeout=5.0)

    def test_save_watersheds_validates_area_km2_and_feature_caps(self) -> None:
        """Verify save_watersheds validates area_km2 & enforces feature caps."""

        def _make_ws(cid: str, area_km2: Any) -> dict[str, Any]:  # noqa: ANN401
            return {
                'type': 'Feature',
                'id': cid,
                'properties': {'catchment_id': cid, 'area_km2': area_km2},
                'geometry': {
                    'type': 'Polygon',
                    'coordinates': [
                        [[0.0, 0.0], [0.1, 0.0], [0.1, 0.1], [0.0, 0.0]]
                    ],
                },
            }

        # Numeric string coerced to float and None accepted.
        st_ok, _, body_ok = self._json_post(
            '/api/profile/save_watersheds',
            {
                'watersheds': [
                    _make_ws('ws_str', '42.5'),
                    _make_ws('ws_n', None),
                ]
            },
        )
        assert st_ok == 200
        assert body_ok['count'] == 2
        st_get, _, raw_ws = self._raw_request('GET', '/api/watersheds')
        assert st_get == 200
        saved = {
            f['properties']['catchment_id']: f['properties']['area_km2']
            for f in json.loads(raw_ws.decode('utf-8'))['features']
        }
        assert saved['ws_str'] == 42.5
        assert isinstance(saved['ws_str'], float)
        assert saved['ws_n'] is None

        # Non-numeric / non-finite area_km2 values rejected with HTTP 400.
        for bad_area in (
            'not-a-number',
            'NaN',
            'Infinity',
            '',
            {'km2': 10},
            [10],
            True,
        ):
            st_bad, _, err_body = self._json_post(
                '/api/profile/save_watersheds',
                {'watersheds': [_make_ws('ws_bad', bad_area)]},
            )
            assert st_bad == 400, bad_area
            assert 'area_km2' in err_body['error']

        # Oversized feature count rejected with HTTP 400.
        too_many = [
            _make_ws(f'ws_{i}', 10.0)
            for i in range(server_mod._MAX_UPLOAD_FEATURES + 1)  # noqa: SLF001
        ]
        st_cap, _, cap_body = self._json_post(
            '/api/profile/save_watersheds',
            {'watersheds': too_many},
        )
        assert st_cap == 400
        assert 'feature count' in cap_body['error']

    def test_inline_geojson_caps_on_weather_and_attributes_routes(self) -> None:
        """Verify inline features/polygon caps block oversized POSTs."""
        tiny_feat = {
            'type': 'Feature',
            'properties': {'catchment_id': 'b'},
            'geometry': {
                'type': 'Polygon',
                'coordinates': [
                    [[0.0, 0.0], [0.1, 0.0], [0.1, 0.1], [0.0, 0.0]]
                ],
            },
        }
        too_many = [tiny_feat] * (
            server_mod._MAX_UPLOAD_FEATURES + 1  # noqa: SLF001
        )
        for route in (
            '/api/weather/historical',
            '/api/weather/forecast',
            '/api/attributes/extract',
        ):
            st, _, body = self._json_post(route, {'features': too_many})
            assert st == 400, route
            assert 'feature count' in body['error']

        # Inline polygon exceeding vertex cap is rejected before execution.
        with mock.patch.object(server_mod, '_MAX_UPLOAD_VERTICES', 10):
            big_ring = [[float(i) * 0.01, 0.0] for i in range(12)]
            big_poly = {'type': 'Polygon', 'coordinates': [big_ring]}
            for route in (
                '/api/weather/historical',
                '/api/weather/forecast',
                '/api/attributes/extract',
            ):
                st_v, _, body_v = self._json_post(
                    route,
                    {'catchment_id': 'b1', 'polygon': big_poly},
                )
                assert st_v == 400, route
                assert 'vertex count' in body_v['error']

    def test_invalid_port_env_does_not_crash_help_or_port_override(
        self,
    ) -> None:
        """Verify invalid `$PORT` does not break `--help` or `--port`."""
        repo_root = Path(__file__).resolve().parents[2]
        env = {**os.environ, 'PORT': 'bad'}
        proc = subprocess.run(
            [sys.executable, '-m', 'frontend.server', '--help'],
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        assert proc.returncode == 0, proc.stderr
        assert 'python -m frontend.server' in proc.stdout

        with (
            mock.patch.dict(os.environ, {'PORT': 'bad'}),
            mock.patch.object(server_mod, 'run_server') as spy_run,
        ):
            server_mod.main(['--port', '8080'])
        spy_run.assert_called_once_with(port=8080, host='127.0.0.1')

        with (
            mock.patch.dict(os.environ, {'PORT': 'bad'}),
            mock.patch.object(server_mod, 'run_server') as spy_run_err,
            pytest.raises(SystemExit) as exc_info,
        ):
            server_mod.main([])
        assert exc_info.value.code == 2
        spy_run_err.assert_not_called()

        assert (
            server_mod._format_server_url('::1', 8080)  # noqa: SLF001
            == 'http://[::1]:8080'
        )
        assert (
            server_mod._format_server_url('0.0.0.0', 8080)  # noqa: S104, SLF001
            == 'http://localhost:8080'
        )

    def test_trailing_segments_weak_locks_and_bounded_async_poll(self) -> None:
        """Verify trailing-segment 404s, WeakValueDictionary locks, JobPool."""
        st_job, _, _ = self._raw_request('GET', '/api/jobs/job_123/extra')
        assert st_job == 404
        st_tile, _, _ = self._raw_request(
            'GET',
            '/api/weather/tiles/ecmwf_ifs/precipitation/0/2/1/1.png/extra',
        )
        assert st_tile == 404

        assert isinstance(
            server_mod._USER_LOCKS,  # noqa: SLF001
            weakref.WeakValueDictionary,
        )
        assert isinstance(
            server_mod._REALTIME_FETCH_LOCKS,  # noqa: SLF001
            weakref.WeakValueDictionary,
        )
        lock_ref = server_mod._user_lock('ephemeral_user')  # noqa: SLF001
        with lock_ref:
            assert 'ephemeral_user' in server_mod._USER_LOCKS  # noqa: SLF001
        del lock_ref
        gc.collect()
        assert 'ephemeral_user' not in server_mod._USER_LOCKS  # noqa: SLF001

        held_lock = server_mod._realtime_fetch_lock('held_user')  # noqa: SLF001
        assert 'held_user' in server_mod._REALTIME_FETCH_LOCKS  # noqa: SLF001
        server_mod.reset_server_caches()
        assert 'held_user' not in server_mod._REALTIME_FETCH_LOCKS  # noqa: SLF001
        del held_lock

        # Verify async_poll=True submits through JobManager (bounded pool).
        gate = threading.Event()

        def _slow_fetch(**_kwargs: Any) -> dict[str, Any]:  # noqa: ANN401
            gate.wait(timeout=2.0)
            return {'status': 'success'}

        try:
            with (
                mock.patch.object(server_mod, '_BG_FETCH_JOIN_TIMEOUT_S', 0.05),
                mock.patch.object(
                    server_mod,
                    'fetch_realtime_for_basin',
                    side_effect=_slow_fetch,
                ),
            ):
                st_async, _, async_body = self._json_post(
                    '/api/forecast/fetch-realtime',
                    {
                        'catchment_id': 'basin_async_1',
                        'mode': 'coldstart',
                        'async_poll': True,
                    },
                )
            assert st_async == 200
            assert async_body['status'] == 'running'
            assert async_body['async_in_progress'] is True
            assert async_body['job_id'].startswith('job_')
        finally:
            gate.set()
            jobs_mod.reset_job_manager(wait=True, cancel_futures=True)

    def test_job_errors_sanitized_without_mutating_job_manager(self) -> None:
        """Verify GET /api/jobs* redacts host paths while keeping raw store."""
        raw_err = 'Failed opening /tmp/secret/data.zarr and /home/alice/x.csv'
        raw_job: dict[str, Any] = {
            'job_id': 'job_leak_1',
            'status': 'failed',
            'error': raw_err,
        }
        fake_mgr = mock.Mock()
        fake_mgr.get_job.return_value = raw_job
        fake_mgr.list_jobs.return_value = [raw_job]

        with mock.patch.object(
            server_mod, 'get_job_manager', return_value=fake_mgr
        ):
            st_one, _, body_one = self._raw_request(
                'GET', '/api/jobs/job_leak_1'
            )
            st_all, _, body_all = self._raw_request('GET', '/api/jobs')

        assert st_one == 200
        assert st_all == 200
        one = json.loads(body_one.decode('utf-8'))
        listed = json.loads(body_all.decode('utf-8'))['jobs'][0]
        for rec in (one, listed):
            assert '/tmp/secret' not in rec['error']  # noqa: S108
            assert '/home/alice' not in rec['error']
            assert '<path>' in rec['error']
        assert raw_job['error'] == raw_err

    def test_readonly_gets_do_not_create_profile_dirs(self) -> None:
        """Verify read-only GETs never mkdir dirs for unknown usernames."""
        profiles_root = pm_mod.get_profile_manager().profiles_dir
        ghost = 'ghost_probe_user'
        cases = (
            (f'/api/watersheds?username={ghost}', 200),
            (f'/api/archives?username={ghost}', 200),
            (f'/api/attributes/extracted?username={ghost}', 200),
            (f'/api/attributes/csv?username={ghost}', 404),
            (f'/api/account/summary?username={ghost}', 404),
            (f'/api/profile/current?username={ghost}', 404),
        )
        for path, expected_status in cases:
            st, _, raw = self._raw_request('GET', path)
            assert st == expected_status, (path, st, raw)
            assert not (profiles_root / ghost).exists(), path

        for path, expected_status in (
            ('/api/watersheds', 200),
            ('/api/account/summary', 404),
        ):
            st, _, _ = self._raw_request(
                'GET', path, headers={'X-User-Profile': 'ghost_hdr_user'}
            )
            assert st == expected_status, path
        assert not (profiles_root / 'ghost_hdr_user').exists()

    def test_archives_exclude_zarr_v3_internal_metadata_json(self) -> None:
        """Verify GET /api/archives skips zarr.json inside *.zarr subtrees."""
        pm = pm_mod.get_profile_manager()
        p_dir = pm.get_profile_dir('zarrv3_user')
        z_dir = p_dir / 'statics' / 'attributes.zarr'
        (z_dir / 'ele_mt_sav').mkdir(parents=True, exist_ok=True)
        (z_dir / 'zarr.json').write_text('{"zarr_format": 3}', encoding='utf-8')
        (z_dir / 'ele_mt_sav' / 'zarr.json').write_text(
            '{"zarr_format": 3}', encoding='utf-8'
        )
        (p_dir / 'attributes' / 'caravan_hydroatlas_attributes.csv').write_text(
            'gauge_id,ele_mt_sav\nb1,100\n', encoding='utf-8'
        )
        st, _, raw = self._raw_request(
            'GET', '/api/archives?username=zarrv3_user'
        )
        assert st == 200
        names = [a['name'] for a in json.loads(raw.decode('utf-8'))['archives']]
        assert 'zarr.json' not in names
        assert 'caravan_hydroatlas_attributes.csv' in names

    def test_bad_json_types_rejected_with_400(self) -> None:
        """Verify non-str profile fields and non-list catchment_ids -> 400."""
        for route in ('/api/profile/create', '/api/profile/login'):
            for field in ('email', 'display_name'):
                for bad_val in (123, ['a'], {'k': 'v'}, True):
                    st, _, _ = self._json_post(
                        route, {'username': 'badtype_user', field: bad_val}
                    )
                    assert st == 400, (route, field, bad_val)
        assert not (
            pm_mod.get_profile_manager().profiles_dir / 'badtype_user'
        ).exists()

        for route in (
            '/api/weather/historical',
            '/api/weather/forecast',
            '/api/attributes/extract',
        ):
            for bad_ids in ('basin_1', '', 123, {'a': 1}, True):
                st, _, _ = self._json_post(route, {'catchment_ids': bad_ids})
                assert st == 400, (route, bad_ids)

        for route in ('/api/weather/historical', '/api/attributes/extract'):
            st, _, _ = self._json_post(route, {'basin_ids': 'basin_1'})
            assert st == 400, route

    def test_round2_hardening_host_csrf_ghost_headers_and_progress(
        self,
    ) -> None:
        """Verify R2 hardening across CORS/CSRF, ghost GETs, & headers."""
        # Cross-port loopback POST is blocked with 403.
        wrong_port = self.port + 1 if self.port < 65535 else self.port - 1
        st_cp, _, _ = self._json_post(
            '/api/watersheds/clear',
            {},
            headers={'Origin': f'http://localhost:{wrong_port}'},
        )
        assert st_cp == 403

        # Duplicate Host header returns 400.
        conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=10)
        try:
            conn.putrequest('GET', '/api/datasets', skip_host=True)
            conn.putheader('Host', f'127.0.0.1:{self.port}')
            conn.putheader('Host', f'localhost:{self.port}')
            conn.endheaders()
            assert conn.getresponse().status == 400
        finally:
            conn.close()

        # CSP includes form-action 'self'.
        _, hdrs, _ = self._raw_request('GET', '/api/datasets')
        assert "form-action 'self'" in hdrs.get('content-security-policy', '')

        # POST /api/weather/forecast rejects bad basin_ids just like historical.
        st_bi, _, _ = self._json_post(
            '/api/weather/forecast', {'basin_ids': 'b1'}
        )
        assert st_bi == 400

        # epochs > 500 rejected on assimilate & finetune run.
        st_ep1, _, _ = self._json_post(
            '/api/forecast/assimilate', {'catchment_id': 'b1', 'epochs': 501}
        )
        assert st_ep1 == 400
        st_ep2, _, _ = self._json_post(
            '/api/finetune/run', {'basin_id': 'b1', 'epochs': 501}
        )
        assert st_ep2 == 400

        # _sanitize_error_message redacts paths and secrets.
        redacted = server_mod._sanitize_error_message(  # noqa: SLF001
            r'C:/secret/a.py \\srv\share\b /cns/x api_key=abc '
            'Bearer tok123 https://u:p@example.com/r'
        )
        for leaked in ('secret', 'share', 'cns', 'abc', 'tok123', 'u:p'):
            assert leaked not in redacted

        # Ghost user hitting finetune/forecast GETs stays nonexistent (404).
        profiles_root = pm_mod.get_profile_manager().profiles_dir
        ghost = 'ghost_r2_user'
        for path in (
            f'/api/finetune/models?username={ghost}',
            f'/api/finetune/run-progress?username={ghost}&basin_id=b1',
            f'/api/forecast/status?username={ghost}',
            f'/api/forecast/fetch-progress?username={ghost}',
        ):
            self._raw_request('GET', path)
            assert not (profiles_root / ghost).exists(), path
        st_cur, _, _ = self._raw_request(
            'GET', f'/api/profile/current?username={ghost}'
        )
        assert st_cur == 404
        assert not (profiles_root / ghost).exists()

    def test_round2_wildcard_host_split_ratio_and_progress_store(self) -> None:
        """Verify wildcard Host rejection, split_ratio=None, ProgressStore."""
        # Wildcard 0.0.0.0 without allowed_hosts rejects arbitrary Host.
        wc = ThreadingHTTPServer(('0.0.0.0', 0), OpenHydroNetHandler)  # noqa: S104
        wc_thread = threading.Thread(target=wc.serve_forever, daemon=True)
        wc_thread.start()
        try:
            c2 = http.client.HTTPConnection('127.0.0.1', wc.server_port)
            try:
                c2.putrequest('GET', '/api/datasets', skip_host=True)
                c2.putheader('Host', 'evil.example.com')
                c2.endheaders()
                assert c2.getresponse().status == 403
            finally:
                c2.close()
        finally:
            wc.shutdown()
            wc.server_close()

        # POST /api/finetune/run omits split_ratio -> defaults to None.
        captured: dict[str, Any] = {}

        def _fake_run(**kw: Any) -> dict[str, Any]:  # noqa: ANN401
            captured.update(kw)
            return {'status': 'ok'}

        with mock.patch.object(server_mod, 'run_finetune_epochs', _fake_run):
            st_sr, _, _ = self._json_post(
                '/api/finetune/run', {'basin_id': 'b1', 'epochs': 1}
            )
        assert st_sr == 200
        assert captured['split_ratio'] is None

        # ProgressStore: active_only gating, LRU refresh, active eviction, pop.
        store: mc.ProgressStore[str] = mc.ProgressStore(2, with_cancel=True)
        ev_a = store.new_cancel_event('a')
        store.set('a', {'active': False})
        store.cancel('a', active_only=True)
        assert not ev_a.is_set()
        store.set('a', {'active': True})
        store.set('b', {'active': False})
        store.set('c', {'active': False})
        assert 'a' in store.by_user
        assert 'b' not in store.by_user
        assert store.cancel_events is not None
        assert 'b' not in store.cancel_events
        store.pop('a')
        assert 'a' not in store.cancel_events
        store.new_cancel_event('z')
        store.set('z', {'active': False})
        store.clear_matching(lambda k: k == 'z')
        assert 'z' not in store.cancel_events

        # resolve_basin_area_km2 forwards include_extended_keys to fallback.
        assert mc.resolve_basin_area_km2(
            'guest',
            'unknown_b',
            fallback_attrs={'AREA': 42.5},
            allow_missing=True,
            include_extended_keys=True,
        ) == pytest.approx(42.5)


if __name__ == '__main__':
    unittest.main()
