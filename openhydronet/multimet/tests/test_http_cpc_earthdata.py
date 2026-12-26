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

"""Tests for HTTPS, NASA Earthdata/IMERG, and NOAA CPC download utilities."""

from __future__ import annotations

import dataclasses
import datetime
import types
from typing import TYPE_CHECKING, Any, Self

import pandas as pd
import pytest
import requests

from openhydronet.multimet.tests.conftest import (
    write_psl_netcdf,
    write_synthetic_imerg_nc4,
)
from openhydronet.multimet.utils import cpc as cpc_utils
from openhydronet.multimet.utils import earthdata as earthdata_utils
from openhydronet.multimet.utils import http as http_utils

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

pytestmark = pytest.mark.unit


@dataclasses.dataclass
class _FakeHTTPResponse:
    """Reusable minimal HTTP response stub for streaming and JSON endpoints."""

    status_code: int = 200
    chunks: list[bytes] = dataclasses.field(default_factory=lambda: [b''])
    headers: dict[str, str] = dataclasses.field(default_factory=dict)
    url: str = 'https://example.com/resource'
    history: tuple[object, ...] = ()
    json_payload: dict[str, Any] | None = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        del args

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f'HTTP {self.status_code}')

    def iter_content(self, chunk_size: int = 1024) -> Iterator[bytes]:
        del chunk_size
        yield from self.chunks

    def json(self) -> dict[str, Any]:
        return self.json_payload or {}


class TestHttpEarthdataAndCpcUtilities:
    """Verify HTTP scheme/size guards, Earthdata auth/IMERG, and CPC helpers."""

    def test_https_enforcement_and_exact_min_bytes_and_url_exists(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Verify HTTP is blocked by default, min_bytes==size passes, status."""
        for bad_url in ('http://example.com/a.nc', 'ftp://example.com/a.nc'):
            with pytest.raises(ValueError, match=r'HTTP|HTTPS'):
                http_utils.download_http_file(bad_url, tmp_path / 'a.nc')
            with pytest.raises(ValueError, match=r'HTTP|HTTPS'):
                http_utils.check_http_url_exists(bad_url)

        status_code = 200
        monkeypatch.setattr(
            http_utils.requests,
            'get',
            lambda *_a, **_k: _FakeHTTPResponse(
                status_code=status_code, chunks=[b'a' * 16]
            ),
        )
        assert http_utils.check_http_url_exists('https://example.com/a') is True
        assert (
            http_utils.check_http_url_exists(
                'http://example.com/a', allow_http=True
            )
            is True
        )

        # size == min_bytes must succeed.
        exact_dest = tmp_path / 'exact.bin'
        http_utils.download_http_file(
            'https://example.com/a', exact_dest, min_bytes=16, max_bytes=16
        )
        assert exact_dest.stat().st_size == 16

        status_code = 404
        assert (
            http_utils.check_http_url_exists('https://example.com/a') is False
        )
        status_code = 401
        with pytest.raises(PermissionError, match='HTTP 401') as exc_info:
            http_utils.check_http_url_exists('https://example.com/a')
        err_msg = str(exc_info.value)
        assert '~/.netrc' in err_msg
        assert 'EARTHDATA_TOKEN' in err_msg
        assert 'https://urs.earthdata.nasa.gov' in err_msg

    def test_download_http_file_enforces_max_bytes_and_cleans_tmp(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Verify exceeding max_bytes aborts without leaving temp files."""
        monkeypatch.setattr(
            http_utils.requests,
            'get',
            lambda *_a, **_k: _FakeHTTPResponse(chunks=[b'x' * 2048]),
        )
        dest = tmp_path / 'payload.bin'
        with pytest.raises(ValueError, match='exceeded maximum allowed size'):
            http_utils.download_http_file(
                'https://example.com/payload.bin',
                dest,
                min_bytes=10,
                max_bytes=1024,
            )
        assert not dest.exists()
        assert list(tmp_path.glob('*.tmp.*')) == []

    def test_https_redirect_downgrade_rejected(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Verify HTTPS->HTTP redirects are rejected when allow_http=False."""
        downgraded_final = _FakeHTTPResponse(
            url='http://insecure.example.com/file.nc', chunks=[b'x' * 32]
        )
        downgraded_hop = _FakeHTTPResponse(
            url='https://example.com/final.nc',
            history=(types.SimpleNamespace(url='http://hop.example.com/step'),),
            chunks=[b'x' * 32],
        )
        for bad_resp in (downgraded_final, downgraded_hop):
            monkeypatch.setattr(
                http_utils.requests, 'get', lambda *_a, _r=bad_resp, **_k: _r
            )
            with pytest.raises(ValueError, match='Plain HTTP URL rejected'):
                http_utils.download_http_file(
                    'https://example.com/start.nc',
                    tmp_path / 'out.nc',
                    min_bytes=1,
                )
            with pytest.raises(ValueError, match='Plain HTTP URL rejected'):
                http_utils.check_http_url_exists('https://example.com/start.nc')

    def test_earthdata_session_allowlist_and_netrc_default_ignored(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Verify NASA HTTPS allowlist and .netrc default stanza stripping."""
        netrc_default = tmp_path / 'default_only.netrc'
        netrc_default.write_text(
            'default login anon password secret\n', encoding='utf-8'
        )
        netrc_default.chmod(0o600)
        assert http_utils.get_earthdata_credentials_from_netrc(
            str(netrc_default)
        ) == (None, None)

        # Even with NETRC pointing at a default stanza and no NASA creds,
        # EarthdataSession strips Authorization injected by requests trust_env.
        for var in (
            'EARTHDATA_TOKEN',
            'EARTHDATA_USERNAME',
            'EARTHDATA_PASSWORD',
        ):
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setenv('NETRC', str(netrc_default))
        unauth_sess = http_utils.EarthdataSession(netrc_path=str(netrc_default))
        prep_default = unauth_sess.prepare_request(
            requests.Request(
                'GET', 'https://urs.earthdata.nasa.gov/oauth/authorize'
            )
        )
        assert 'Authorization' not in prep_default.headers

        netrc_explicit = tmp_path / 'explicit.netrc'
        netrc_explicit.write_text(
            'machine urs.earthdata.nasa.gov login nasa_user password nasa_pw\n',
            encoding='utf-8',
        )
        netrc_explicit.chmod(0o600)
        assert http_utils.get_earthdata_credentials_from_netrc(
            str(netrc_explicit)
        ) == ('nasa_user', 'nasa_pw')

        sess = http_utils.EarthdataSession(token='secret-token')  # noqa: S106
        for ok_url in (
            'https://urs.earthdata.nasa.gov/oauth/authorize',
            'https://gpm1.gesdisc.eosdis.nasa.gov/data/file.nc4',
            'https://data.earthdata.nasa.gov/granule.h5',
        ):
            prep = sess.prepare_request(requests.Request('GET', ok_url))
            assert prep.headers.get('Authorization') == 'Bearer secret-token'

        for bad_url in (
            'http://urs.earthdata.nasa.gov/oauth/authorize',
            'http://gpm1.gesdisc.eosdis.nasa.gov/data/file.nc4',
            'https://evil.example.com/urs.earthdata.nasa.gov',
            'https://notearthdata.nasa.gov.evil.com/data',
        ):
            prep = sess.prepare_request(requests.Request('GET', bad_url))
            assert 'Authorization' not in prep.headers

        for redirect_url in (
            'https://evil.example.com/steal',
            'http://gpm1.gesdisc.eosdis.nasa.gov/downgrade',
        ):
            prep_r = requests.Request(
                'GET',
                redirect_url,
                headers={'Authorization': 'Bearer secret-token'},
            ).prepare()
            sess.rebuild_auth(prep_r, requests.Response())
            assert 'Authorization' not in prep_r.headers

    def test_earthdata_session_skips_basic_auth_on_cmr_hosts(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Verify CMR omits Basic auth (strips headers) while keeping Bearer."""
        for var in (
            'EARTHDATA_TOKEN',
            'EARTHDATA_USERNAME',
            'EARTHDATA_PASSWORD',
        ):
            monkeypatch.delenv(var, raising=False)

        basic_sess = http_utils.EarthdataSession(
            username='u',
            password='p',  # noqa: S106
        )
        for cmr_url in (
            'https://cmr.earthdata.nasa.gov/search/granules.json',
            'https://cmr.uat.earthdata.nasa.gov/search/granules.json',
            'https://cmr.sit.earthdata.nasa.gov/search/granules.json',
            'https://CMR.EARTHDATA.NASA.GOV./search/granules.json',
        ):
            prep = basic_sess.prepare_request(requests.Request('GET', cmr_url))
            assert 'Authorization' not in prep.headers

        for basic_url in (
            'https://urs.earthdata.nasa.gov/oauth/authorize',
            'https://gpm1.gesdisc.eosdis.nasa.gov/data/file.nc4',
            'https://data.gesdisc.earthdata.nasa.gov/data/file.nc4',
        ):
            prep = basic_sess.prepare_request(
                requests.Request('GET', basic_url)
            )
            assert prep.headers.get('Authorization', '').startswith('Basic ')

        # Pre-existing Authorization header is stripped on CMR with Basic creds.
        prep_pre = basic_sess.prepare_request(
            requests.Request(
                'GET',
                'https://cmr.earthdata.nasa.gov/search/granules.json',
                headers={'Authorization': 'Basic c3RhbGU6Y3JlZHM='},
            )
        )
        assert 'Authorization' not in prep_pre.headers

        # Redirect from URS -> CMR strips Basic auth via rebuild_auth.
        urs_resp = requests.Response()
        urs_resp.url = 'https://urs.earthdata.nasa.gov/oauth/authorize'
        prep_redir = requests.Request(
            'GET',
            'https://cmr.earthdata.nasa.gov/search/granules.json',
            headers={'Authorization': 'Basic dTpw'},
        ).prepare()
        basic_sess.rebuild_auth(prep_redir, urs_resp)
        assert 'Authorization' not in prep_redir.headers

        # Bearer token is still sent to CMR.
        token_sess = http_utils.EarthdataSession(token='tok')  # noqa: S106
        prep_tok = token_sess.prepare_request(
            requests.Request(
                'GET', 'https://cmr.earthdata.nasa.gov/search/granules.json'
            )
        )
        assert prep_tok.headers.get('Authorization') == 'Bearer tok'

    def test_download_daily_imerg_validation_retry_and_session_close(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Verify IMERG HTML rejection, magic/size checks, retry, and close."""
        monkeypatch.setattr(http_utils.time, 'sleep', lambda _s: None)
        url = 'https://gpm1.gesdisc.eosdis.nasa.gov/data/test.nc4'

        class _StubSession:
            def __init__(self, responses: list[_FakeHTTPResponse]) -> None:
                self._responses = iter(responses)

            def get(self, *_a: object, **_k: object) -> _FakeHTTPResponse:
                return next(self._responses)

        error_cases: list[
            tuple[_FakeHTTPResponse, type[Exception], str, dict[str, Any]]
        ] = [
            (
                _FakeHTTPResponse(
                    headers={'Content-Type': 'text/html; charset=utf-8'},
                    url='https://urs.earthdata.nasa.gov/oauth/authorize',
                    history=(object(),),
                    chunks=[b'<html>login</html>'],
                ),
                PermissionError,
                'HTML login',
                {},
            ),
            (
                _FakeHTTPResponse(chunks=[b'tiny_html_error']),
                ValueError,
                '15 bytes',
                {},
            ),
            (
                _FakeHTTPResponse(chunks=[b'BAD!' * 400]),
                ValueError,
                'expected file header',
                {},
            ),
            (
                _FakeHTTPResponse(chunks=[b'\x89HDF' + b'z' * 4096]),
                ValueError,
                'exceeded maximum allowed size',
                {'max_bytes': 2048},
            ),
        ]
        for idx, (resp, exc_type, pattern, extra_kw) in enumerate(error_cases):
            dest = tmp_path / f'err_{idx}.nc4'
            with pytest.raises(exc_type, match=pattern):
                earthdata_utils.download_daily_imerg(
                    url,
                    dest,
                    session=_StubSession([resp]),  # type: ignore[arg-type]
                    **extra_kw,
                )
            assert not dest.exists()

        # Transient 503 retries and succeeds; default session is closed on exit.
        closed_flag = {'closed': False}

        class _TrackedEarthdataSession:
            def __init__(self) -> None:
                self._responses = iter(
                    [
                        _FakeHTTPResponse(status_code=503),
                        _FakeHTTPResponse(chunks=[b'\x89HDF' + b'0' * 2048]),
                    ]
                )

            def __enter__(self) -> Self:
                return self

            def __exit__(self, *args: object) -> None:
                del args
                closed_flag['closed'] = True

            def get(self, *_a: object, **_k: object) -> _FakeHTTPResponse:
                return next(self._responses)

        monkeypatch.setattr(
            earthdata_utils, 'EarthdataSession', _TrackedEarthdataSession
        )
        ok_path = tmp_path / 'ok.nc4'
        out = earthdata_utils.download_daily_imerg(url, ok_path, max_retries=2)
        assert out == str(ok_path)
        assert ok_path.stat().st_size == 2052
        assert closed_flag['closed'] is True

    def test_query_cmr_granules_filters_links(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Verify CMR granule filtering keeps HTTPS data files only."""
        payload = {
            'feed': {
                'entry': [
                    {
                        'links': [
                            {
                                'href': 'https://data.nasa.gov/g1.nc4.xml',
                                'rel': 'http://esipfed.org/ns/fedsearch/1.1/data#',
                            },
                            {
                                'href': 'https://data.nasa.gov/g1.nc4',
                                'rel': 'http://esipfed.org/ns/fedsearch/1.1/data#',
                            },
                        ]
                    },
                    {
                        'links': [
                            {
                                'href': 'http://insecure.nasa.gov/g2.nc4',
                                'rel': 'http://esipfed.org/ns/fedsearch/1.1/data#',
                            },
                            {
                                'href': 'https://data.nasa.gov/g2.HDF5',
                                'rel': 'http://esipfed.org/ns/fedsearch/1.1/data#',
                            },
                        ]
                    },
                ]
            }
        }
        monkeypatch.setattr(
            http_utils.requests,
            'get',
            lambda *_a, **_k: _FakeHTTPResponse(json_payload=payload),
        )
        urls = http_utils.query_cmr_granules(
            'GPM_3IMERGDE', pd.Timestamp('2025-01-01')
        )
        assert urls == [
            'https://data.nasa.gov/g1.nc4',
            'https://data.nasa.gov/g2.HDF5',
        ]

    def test_cpc_corrupt_cache_and_date_types_and_branding(
        self, tmp_path: Path
    ) -> None:
        """Verify corrupt CPC cache detection, date/Timestamp slicing, attrs."""
        corrupt = tmp_path / 'precip.2025.nc'
        corrupt.write_bytes(b'not-a-netcdf-file' * 200)
        assert (
            cpc_utils.is_cached_cpc_netcdf_usable(
                corrupt, required_end_date='2025-01-02'
            )
            is False
        )
        html_file = tmp_path / 'precip.2024.nc'
        html_file.write_bytes(b'<html><body>error</body></html>' * 100)
        assert html_file.stat().st_size >= 1024
        assert (
            cpc_utils.is_cached_cpc_netcdf_usable(
                html_file, required_end_date=None
            )
            is False
        )

        valid_cache = tmp_path / 'valid_cache'
        valid_cache.mkdir()
        good_nc = write_psl_netcdf(
            valid_cache,
            2025,
            pd.date_range('2025-01-01', '2025-01-04'),
        )
        ds = cpc_utils.process_cpc_netcdf_to_dataset(
            good_nc,
            target_start_date=datetime.date(2025, 1, 2),
            target_end_date=pd.Timestamp('2025-01-03 15:30:00'),
        )
        assert ds is not None
        assert list(pd.to_datetime(ds['time'].to_numpy())) == [
            pd.Timestamp('2025-01-02'),
            pd.Timestamp('2025-01-03'),
        ]
        assert ds.attrs['title'] == (
            'OpenHydroNet NOAA CPC Global Unified Daily Precipitation Archive'
        )
        assert ds.attrs['institution'] == 'NOAA PSL / CPC / OpenHydroNet'

    def test_query_cmr_granules_retries_on_transient_503_and_caps_size(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Verify CMR retries transient 503 responses and enforces max_bytes."""
        monkeypatch.setattr(http_utils.time, 'sleep', lambda _s: None)
        payload = {
            'feed': {
                'entry': [
                    {
                        'links': [
                            {
                                'href': 'https://data.nasa.gov/g1.nc4',
                                'rel': 'http://esipfed.org/ns/fedsearch/1.1/data#',
                            }
                        ]
                    }
                ]
            }
        }
        responses = iter(
            [
                _FakeHTTPResponse(status_code=503),
                _FakeHTTPResponse(status_code=200, json_payload=payload),
            ]
        )
        monkeypatch.setattr(
            http_utils.requests, 'get', lambda *_a, **_k: next(responses)
        )
        urls = http_utils.query_cmr_granules(
            'GPM_3IMERGDE', pd.Timestamp('2025-01-01'), max_retries=2
        )
        assert urls == ['https://data.nasa.gov/g1.nc4']

        oversized = _FakeHTTPResponse(
            status_code=200,
            headers={'Content-Length': '2048'},
            json_payload=payload,
        )
        monkeypatch.setattr(
            http_utils.requests, 'get', lambda *_a, **_k: oversized
        )
        with pytest.raises(ValueError, match='exceeded maximum allowed size'):
            http_utils.query_cmr_granules(
                'GPM_3IMERGDE', pd.Timestamp('2025-01-01'), max_bytes=1024
            )

    def test_parse_imerg_netcdf_handles_cftime_julian_calendar(
        self, tmp_path: Path
    ) -> None:
        """Verify NASA V07 calendar='julian' (cftime.DatetimeJulian) files."""
        nc_path = tmp_path / 'imerg_julian.nc4'
        write_synthetic_imerg_nc4(
            nc_path,
            fill_value=9.25,
            transpose_dims=True,
            date='2024-06-15',
            calendar='julian',
        )
        grid = earthdata_utils.parse_imerg_netcdf_to_grid(
            nc_path, expected_date=pd.Timestamp('2024-06-15')
        )
        assert grid.shape == (
            earthdata_utils.LAT_COUNT,
            earthdata_utils.LON_COUNT,
        )
        assert float(grid[1, 1]) == pytest.approx(9.25)

        with pytest.raises(ValueError, match='does not match expected date'):
            earthdata_utils.parse_imerg_netcdf_to_grid(
                nc_path, expected_date=pd.Timestamp('2024-06-16')
            )

    def test_ensure_psl_cpc_netcdf_rejects_html_and_bad_magic(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Verify ensure_psl_cpc_netcdf rejects HTML and non-NetCDF payloads."""
        html_resp = _FakeHTTPResponse(
            headers={'Content-Type': 'text/html; charset=utf-8'},
            chunks=[b'<html><body>maintenance</body></html>' * 100],
        )
        monkeypatch.setattr(
            http_utils.requests, 'get', lambda *_a, **_k: html_resp
        )
        with pytest.raises(ValueError, match='unexpected HTML'):
            cpc_utils.ensure_psl_cpc_netcdf(2025, cache_dir=tmp_path)
        assert not (tmp_path / 'precip.2025.nc').exists()

        bad_magic_resp = _FakeHTTPResponse(chunks=[b'NOTNETCDF' * 300])
        monkeypatch.setattr(
            http_utils.requests, 'get', lambda *_a, **_k: bad_magic_resp
        )
        with pytest.raises(ValueError, match='expected file header'):
            cpc_utils.ensure_psl_cpc_netcdf(2025, cache_dir=tmp_path)
        assert not (tmp_path / 'precip.2025.nc').exists()

    def test_query_cmr_granules_normalizes_tz_aware_date_to_utc(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Verify tz-aware dates are converted to UTC before CMR formatting."""
        captured_params: dict[str, Any] = {}

        def fake_get(_url: str, **kwargs: object) -> _FakeHTTPResponse:
            params = kwargs.get('params')
            if isinstance(params, dict):
                captured_params.update(params)
            return _FakeHTTPResponse(json_payload={'feed': {'entry': []}})

        monkeypatch.setattr(http_utils.requests, 'get', fake_get)
        # 2025-01-01 22:00 UTC-5 is 2025-01-02 03:00 UTC.
        http_utils.query_cmr_granules(
            'GPM_3IMERGDE', pd.Timestamp('2025-01-01 22:00:00-05:00')
        )
        assert captured_params['temporal'] == (
            '2025-01-02T00:00:00Z,2025-01-02T23:59:59Z'
        )

    def test_validate_psl_cpc_dataset_and_shared_netcdf_header(
        self, tmp_path: Path
    ) -> None:
        """Verify validate_psl_cpc_dataset and has_valid_netcdf_header."""
        import xarray as xr  # noqa: PLC0415

        dates = pd.date_range('2024-01-01', '2024-01-03', freq='D')
        nc_path = write_psl_netcdf(tmp_path, 2024, dates)
        assert earthdata_utils.has_valid_netcdf_header(nc_path) is True
        assert cpc_utils._has_valid_cpc_header(nc_path) is True  # noqa: SLF001
        with xr.open_dataset(nc_path, decode_timedelta=False) as ds:
            parsed = cpc_utils.validate_psl_cpc_dataset(ds, nc_path)
            assert list(parsed) == list(dates)

    def test_earthdata_backslash_and_redirect_validated_before_fetch(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Verify backslash URLs rejected and redirects checked before GET."""
        assert (
            http_utils._is_allowed_earthdata_url(  # noqa: SLF001
                r'https://urs.earthdata.nasa.gov\@evil.example/data'
            )
            is False
        )

        seen_calls: list[tuple[str, dict[str, object]]] = []
        closed_redirects: list[bool] = []

        class _RedirectResp(_FakeHTTPResponse):
            def close(self) -> None:
                closed_redirects.append(True)

        def fake_get_downgrade(url: str, **kwargs: object) -> _FakeHTTPResponse:
            seen_calls.append((url, kwargs))
            return _RedirectResp(
                status_code=302,
                headers={'Location': 'http://insecure.example.com/file.nc'},
                url=url,
            )

        monkeypatch.setattr(http_utils.requests, 'get', fake_get_downgrade)
        with pytest.raises(ValueError, match='Plain HTTP URL rejected'):
            http_utils.download_http_file(
                'https://example.com/start.nc', tmp_path / 'out.nc', min_bytes=1
            )
        assert len(seen_calls) == 1
        assert seen_calls[0][1].get('allow_redirects') is False
        assert closed_redirects == [True]

        hop_calls: list[tuple[str, dict[str, object]]] = []

        def fake_get_xorigin(url: str, **kwargs: object) -> _FakeHTTPResponse:
            hop_calls.append((url, kwargs))
            if url == 'https://origin-a.example/file':
                return _RedirectResp(
                    status_code=302,
                    headers={'Location': 'https://origin-b.example/file'},
                    url=url,
                )
            return _FakeHTTPResponse(status_code=200, chunks=[b'ok'], url=url)

        monkeypatch.setattr(http_utils.requests, 'get', fake_get_xorigin)
        assert (
            http_utils.check_http_url_exists(
                'https://origin-a.example/file',
                headers={'Authorization': 'Bearer tok', 'X-Keep': '1'},
            )
            is True
        )
        assert len(hop_calls) == 2
        second_headers = hop_calls[1][1].get('headers')
        assert isinstance(second_headers, dict)
        assert 'Authorization' not in second_headers
        assert second_headers.get('X-Keep') == '1'

    def test_open_http_stream_strips_session_creds_and_preserves_earthdata(
        self,
    ) -> None:
        """Verify session headers/auth are stripped cross-origin, sticky."""
        import io  # noqa: PLC0415

        from requests.adapters import BaseAdapter  # noqa: PLC0415

        class _RecordingAdapter(BaseAdapter):
            def __init__(self, redirects: dict[str, str]) -> None:
                super().__init__()
                self.redirects = redirects
                self.seen: list[tuple[str, dict[str, str]]] = []

            def send(
                self, request: requests.PreparedRequest, **_kwargs: object
            ) -> requests.Response:
                url = str(request.url)
                self.seen.append((url, dict(request.headers)))
                resp = requests.Response()
                resp.url = url
                resp.request = request
                resp.raw = io.BytesIO(b'')
                if url in self.redirects:
                    resp.status_code = 302
                    resp.headers['Location'] = self.redirects[url]
                else:
                    resp.status_code = 200
                    resp._content = b'ok'  # noqa: SLF001
                return resp

            def close(self) -> None:
                pass

        # 1. Plain session: strip authorization, Cookie, Proxy-Auth, auth.
        plain = requests.Session()
        plain.headers['authorization'] = 'Bearer SECRET1'
        plain.headers['Cookie'] = 'sid=SECRET2'
        plain.headers['Proxy-Authorization'] = 'Basic PROXY'
        plain.auth = ('user', 'pass')
        plain_adapter = _RecordingAdapter(
            {
                'https://origin-a.example/start': (
                    'https://evil-b.example/hop'
                ),
                'https://evil-b.example/hop': ('https://origin-a.example/back'),
            }
        )
        plain.mount('https://', plain_adapter)
        with http_utils._open_http_stream(  # noqa: SLF001
            'https://origin-a.example/start',
            session=plain,
            headers={'Authorization': 'Bearer CALLER', 'X-Keep': '1'},
            timeout=10,
        ) as resp:
            assert resp.status_code == 200
        assert [u for u, _ in plain_adapter.seen] == [
            'https://origin-a.example/start',
            'https://evil-b.example/hop',
            'https://origin-a.example/back',
        ]
        # Both cross-origin hop and return to origin-a stay stripped (sticky).
        for _, hdrs in plain_adapter.seen[1:]:
            lower = {k.lower() for k in hdrs}
            assert 'authorization' not in lower
            assert 'cookie' not in lower
            assert 'proxy-authorization' not in lower
            assert hdrs.get('X-Keep') == '1'

        # 2. EarthdataSession retains token on NASA hosts, drops on S3 & leaks.
        ed = http_utils.EarthdataSession(token='ed-secret')  # noqa: S106
        ed.headers['Cookie'] = 'leaked=1'
        ed.headers['Proxy-Authorization'] = 'Basic PROXY'
        ed.auth = ('user', 'pass')
        ed.cookies.set('urs_guid', 'ok', domain='gpm1.gesdisc.eosdis.nasa.gov')
        ed_adapter = _RecordingAdapter(
            {
                'https://gpm1.gesdisc.eosdis.nasa.gov/start': (
                    'https://urs.earthdata.nasa.gov/oauth'
                ),
                'https://urs.earthdata.nasa.gov/oauth': (
                    'https://gpm1.gesdisc.eosdis.nasa.gov/data'
                ),
                'https://gpm1.gesdisc.eosdis.nasa.gov/data': (
                    'https://data.s3.amazonaws.com/granule.nc4'
                ),
            }
        )
        ed.mount('https://', ed_adapter)
        with http_utils._open_http_stream(  # noqa: SLF001
            'https://gpm1.gesdisc.eosdis.nasa.gov/start',
            session=ed,
            headers=None,
            timeout=10,
        ) as resp:
            assert resp.status_code == 200
        by_url = dict(ed_adapter.seen)
        assert (
            by_url['https://urs.earthdata.nasa.gov/oauth']['Authorization']
            == 'Bearer ed-secret'
        )
        gpm_back = by_url['https://gpm1.gesdisc.eosdis.nasa.gov/data']
        assert gpm_back['Authorization'] == 'Bearer ed-secret'
        assert gpm_back['Cookie'] == 'urs_guid=ok'
        assert 'Proxy-Authorization' not in gpm_back
        s3_hdrs = {
            k.lower()
            for k in by_url['https://data.s3.amazonaws.com/granule.nc4']
        }
        assert 'authorization' not in s3_hdrs
        assert 'cookie' not in s3_hdrs
        assert 'proxy-authorization' not in s3_hdrs

        # 3. Fixed-signature fake session without `auth` works same-origin.
        class _FixedSigSession:
            def get(
                self,
                url: str,
                *,
                stream: bool,
                timeout: int,
                allow_redirects: bool,
            ) -> _FakeHTTPResponse:
                assert (stream, timeout, allow_redirects) == (True, 5, False)
                return _FakeHTTPResponse(status_code=200, url=url)

        resp_fixed = http_utils._open_http_stream(  # noqa: SLF001
            'https://same.example/file',
            session=_FixedSigSession(),  # type: ignore[arg-type]
            headers=None,
            timeout=5,
        )
        assert resp_fixed.status_code == 200
