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

"""Offline unit tests for `openhydronet.maas` provider parsers and clients."""

from __future__ import annotations

import bz2
import gzip
import io
import json
import logging
import lzma
import math
import pickle
import struct
import subprocess
import sys
import tempfile
import time
import tracemalloc
import urllib.parse
import warnings
import zlib
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import cftime
import numpy as np
import pytest
import requests
import xarray as xr
from requests.adapters import BaseAdapter

import openhydronet.maas as maas_pkg
from openhydronet.maas.config import (
    CFS_TO_CMS,
    FEET_TO_METERS,
    PROVIDERS,
    MaaSConfig,
    ensure_utc,
    normalize_requested_models,
    parse_finite_float,
    parse_int,
    parse_iso_utc,
    utc_calendar_day,
    validate_lat_lon,
    validate_positive_int,
)
from openhydronet.maas.floodhub import (
    FH_SEVERITY_RANK,
    FloodHubClient,
    _bbox_lon_spans,
    _download_and_save_global_catalog,
    _pack_catalog_arrays,
    _raise_for_status_sanitized,
    _split_bbox_tiles,
    derive_floodhub_severity_from_forecast,
    load_or_build_floodhub_catalog,
    normalize_floodhub_severity,
    normalize_floodhub_trend,
    parse_floodhub_forecast_response,
    parse_floodhub_gauges_response,
    validate_gauge_id,
)
from openhydronet.maas.geoglows import (
    _MAX_ZMETADATA_BYTES,
    GeoGLOWSClient,
    _build_zarr_forecast_records,
    _decode_zarr_chunk_bounded,
    _fetch_forecast_from_cloudfront_zarr,
    _get_cloudfront_zarr_meta,
    _get_safe_zarr_codec,
    _get_zarr_rivid_index,
    _parse_cf_time_units,
    _resolve_geoglows_cache_file,
    extract_geoglows_zarr_series,
    extract_retrospective_series,
    lookup_cached_geoglows_return_periods,
    parse_geoglows_forecast_response,
    parse_geoglows_retrospective_response,
    parse_geoglows_return_periods_payload,
)
from openhydronet.maas.tests.conftest import (
    build_floodhub_forecast_payload,
    build_floodhub_metadata_payload,
    build_geoglows_forecast_payload,
    build_geoglows_retrospective_payload,
    mock_response,
    safe_symlink,
    write_floodhub_catalog_npz,
)
from openhydronet.maas.thresholds import thresholds_from_return_periods
from openhydronet.utils.safety import assert_no_symlink_components

_RIVER_ID = 720010511
_BOMB_LIMIT_BYTES = 2 * 1024 * 1024


def _make_zmeta(
    *,
    q_overrides: dict[str, Any] | None = None,
    q_attrs: dict[str, Any] | None = None,
    t_units: str = 'hours since 2026-4-1 6:00:00 UTC',
) -> dict[str, Any]:
    """Build a minimal consolidated CloudFront `.zmetadata` payload."""
    q_arr: dict[str, Any] = {
        'shape': [52, 2, 1],
        'chunks': [52, 2, 1],
        'dtype': '<f4',
        'order': 'C',
        'compressor': {'id': 'zlib', 'level': 1},
    }
    if q_overrides:
        q_arr.update(q_overrides)
    t_arr: dict[str, Any] = {
        'shape': [2],
        'chunks': [2],
        'dtype': '<i8',
        'order': 'C',
        'compressor': {'id': 'zlib', 'level': 1},
    }
    return {
        'metadata': {
            'Qout/.zarray': q_arr,
            'Qout/.zattrs': q_attrs
            if q_attrs is not None
            else {'_ARRAY_DIMENSIONS': ['ensemble', 'time', 'rivid']},
            'time/.zarray': t_arr,
            'time/.zattrs': {'units': t_units},
        }
    }


@pytest.mark.unit
class TestConfigAndParsers:
    """Tests `MaaSConfig`, numeric parsers, model normalization, lazy import."""

    def test_maas_config_secret_redaction_and_validation(
        self, tmp_path: Path
    ) -> None:
        """Verify API-key redaction, ASCII/control guards, timeout, & roots."""
        secret = 'SUPER_SECRET_TOKEN_XYZ'  # noqa: S105
        cfg = MaaSConfig(
            cache_dir=tmp_path / 'cache',
            river_networks_dir=tmp_path / 'nets',
            floodhub_api_key=secret,
        )
        assert secret not in repr(cfg)
        assert secret not in str(cfg)

        # Space-only API key normalizes to empty string.
        cfg_ws = MaaSConfig(
            cache_dir=tmp_path / 'cache',
            river_networks_dir=tmp_path / 'nets',
            floodhub_api_key='   ',
        )
        assert cfg_ws.floodhub_api_key == ''

        # Control chars, tabs, spaces inside key, and non-ASCII fail cleanly.
        for bad_key in (
            'secret_line1\nsecret_line2',
            'secret_cr\rvalue',
            'secret_nul\x00value',
            'secret_ctrl\x1fvalue',
            'secret_tab\tvalue',
        ):
            with pytest.raises(ValueError, match='printable ASCII') as exc:
                MaaSConfig(
                    cache_dir=tmp_path / 'cache',
                    river_networks_dir=tmp_path / 'nets',
                    floodhub_api_key=bad_key,
                )
            assert 'secret_' not in str(exc.value)

        for bad_timeout in (
            float('nan'),
            float('inf'),
            float('-inf'),
            0.0,
            -1.0,
            True,
            False,
        ):
            with pytest.raises(ValueError, match='http_timeout_s'):
                MaaSConfig(
                    cache_dir=tmp_path / 'cache',
                    river_networks_dir=tmp_path / 'nets',
                    http_timeout_s=bad_timeout,  # type: ignore[arg-type]
                )

        for bad_root in (
            Path('/'),
            Path.home(),
            Path(tempfile.gettempdir()),
            Path('/etc/sub'),
            Path('/usr/bin/sub'),
        ):
            with pytest.raises(ValueError, match='cache_dir'):
                MaaSConfig(
                    cache_dir=bad_root, river_networks_dir=tmp_path / 'nets'
                )
        for bad_net in (Path('/etc/sub'), Path('/usr/bin/sub')):
            with pytest.raises(ValueError, match='river_networks_dir'):
                MaaSConfig(
                    cache_dir=tmp_path / 'cache', river_networks_dir=bad_net
                )

        # Shared config validators and UTC date helpers.
        assert validate_lat_lon(38.5, -90.2) == (38.5, -90.2)
        for bad_b in (True, np.bool_(0)):
            with pytest.raises(TypeError, match='bool'):
                validate_lat_lon(bad_b, 0.0)
            with pytest.raises(ValueError, match='max_pages'):
                validate_positive_int(bad_b, label='max_pages')
        assert validate_positive_int(5, min_val=1, max_val=10) == 5
        with pytest.raises(ValueError, match='<= 10'):
            validate_positive_int(11, max_val=10)
        assert ensure_utc(datetime(2026, 4, 1, 12, 0)).tzinfo is UTC  # noqa: DTZ001
        assert parse_iso_utc('2026-04-01T23:00:00-05:00') == datetime(
            2026, 4, 2, 4, 0, tzinfo=UTC
        )
        assert parse_iso_utc('20260401', strict=True) is None
        assert utc_calendar_day(np.datetime64('2026-04-01T12:00:00')) == (
            2026,
            4,
            1,
        )

    def test_finite_float_int_parsers_and_model_aliases(self) -> None:
        """Verify scalar parsers and strict model-name normalization."""
        assert parse_finite_float('123.45') == pytest.approx(123.45)
        assert parse_finite_float('-1.5e2') == pytest.approx(-150.0)
        assert parse_finite_float(np.array(3.5)) == pytest.approx(3.5)
        flag_val: object = True
        for bad in ('nan', 'inf', flag_val, np.array([1.0, 2.0]), 10**400):
            assert parse_finite_float(bad) is None

        assert parse_int('720010511') == _RIVER_ID
        assert parse_int(np.array(7)) == 7
        for bad_i in (np.array([1, 2]), flag_val, 'abc'):
            assert parse_int(bad_i) is None

        assert normalize_requested_models(None) == list(PROVIDERS)
        assert normalize_requested_models(
            ['google_floodhub', 'copernicus_glofas', 'geoglows', 'floodhub']
        ) == ['floodhub', 'glofas', 'geoglows']
        with pytest.raises(TypeError, match='bare string'):
            normalize_requested_models('glofas')
        with pytest.raises(TypeError, match='must be a string'):
            normalize_requested_models([123])  # type: ignore[list-item]
        with pytest.raises(ValueError, match='Unknown model'):
            normalize_requested_models(['bogus'])
        with pytest.raises(ValueError, match='non-empty'):
            normalize_requested_models([])

    def test_package_lazy_import_and_all_exports(self) -> None:
        """Verify `import openhydronet.maas` stays lazy and resolves __all__."""
        script = (
            'import json, sys, openhydronet.maas as m; '
            'heavy = [mod for mod in '
            '("geopandas", "xarray", "scipy", "numcodecs") '
            'if mod in sys.modules]; '
            'resolved = [name for name in m.__all__ '
            'if getattr(m, name) is not None]; '
            'print(json.dumps({"heavy": heavy, "all_len": len(m.__all__), '
            '"resolved_len": len(resolved)}))'
        )
        proc = subprocess.run(  # noqa: S603
            [sys.executable, '-c', script],
            check=True,
            capture_output=True,
            text=True,
        )
        report = json.loads(proc.stdout)
        assert report['heavy'] == []
        assert report['resolved_len'] == report['all_len'] > 0

        assert set(maas_pkg.__all__).issubset(dir(maas_pkg))
        for symbol in maas_pkg.__all__:
            assert getattr(maas_pkg, symbol) is not None
        with pytest.raises(AttributeError, match='no attribute'):
            _ = maas_pkg.nonexistent_symbol_xyz


@pytest.mark.unit
class TestFloodHubProvider:
    """Tests Google FloodHub parsers, unit conversion, security, & catalog."""

    def test_parse_floodhub_gauges_forecast_and_null_payloads(self) -> None:
        """Verify gauge filtering, forecast parsing, severity, & null safety."""
        raw_gauges = {
            'floodStatuses': [
                {
                    'gaugeId': 'hybas_7120456780',
                    'gaugeLocation': {'latitude': 38.627, 'longitude': -90.199},
                    'severity': 'WARNING',
                    'forecastTrend': 'RISE',
                    'issuedTime': '2026-04-01T00:00:00Z',
                    'qualityVerified': True,
                    'source': 'HYBAS',
                },
                {
                    'gaugeId': 'hybas_null_island',
                    'gaugeLocation': {'latitude': None, 'longitude': 'NaN'},
                },
                {
                    'gaugeId': 'hybas_bad_coord',
                    'gaugeLocation': {'latitude': 95.0, 'longitude': -90.0},
                },
            ]
        }
        parsed_gauges = parse_floodhub_gauges_response(raw_gauges)
        assert len(parsed_gauges) == 1
        assert parsed_gauges[0]['gauge_id'] == 'hybas_7120456780'

        ref_now = datetime(2026, 4, 1, 12, 0, tzinfo=UTC)
        fc = parse_floodhub_forecast_response(
            build_floodhub_forecast_payload(
                'hybas_7120456780',
                values=[8200.0, 9800.0],
                issued_time='2026-04-01T00:00:00Z',
            ),
            build_floodhub_metadata_payload('hybas_7120456780'),
            'hybas_7120456780',
            now_utc=ref_now,
        )
        assert fc['status'] == 'live'
        assert fc['value_type'] == 'discharge_m3s'
        assert fc['data'][1]['discharge'] == pytest.approx(9800.0)
        assert derive_floodhub_severity_from_forecast(fc, now_utc=ref_now) == (
            'DANGER',
            'RISING',
        )

        # `forecasts: null` at outer or inner level never crashes.
        for null_payload in (
            None,
            {'forecasts': None},
            {'forecasts': {'g1': None}},
            {'forecasts': {'g1': {'forecasts': None}}},
        ):
            empty = parse_floodhub_forecast_response(null_payload, None, 'g1')
            assert empty['status'] == 'unavailable'
            assert empty['available'] is False
            assert empty['data'] == []

        assert normalize_floodhub_severity('EXTREME') == 'EXTREME_DANGER'
        assert normalize_floodhub_severity('SEVERE') == 'DANGER'
        assert normalize_floodhub_severity('ABOVE_NORMAL') == 'WARNING'
        assert normalize_floodhub_trend('RISE') == 'RISING'

    def test_floodhub_units_404_metadata_and_newest_first_issue(self) -> None:
        """Verify 404 metadata, multi-gauge match, CFS/FEET, & newest issue."""
        ref_now = datetime(2026, 4, 1, 12, 0, tzinfo=UTC)
        raw_fc = build_floodhub_forecast_payload(
            'gauge_target',
            values=[1000.0, 1200.0],
            issued_time='2026-04-01T00:00:00Z',
        )
        mock_sess = mock.MagicMock()
        mock_sess.get.side_effect = [
            mock_response(200, json_payload=raw_fc),
            mock_response(404),
        ]
        fc_404 = FloodHubClient(
            api_key='test-key', session=mock_sess
        ).fetch_forecast('gauge_target', now_utc=ref_now)
        assert fc_404['value_type'] == 'unknown'
        assert 'discharge' not in fc_404['data'][0]
        assert fc_404['data'][0]['value'] == pytest.approx(1000.0)

        multi_meta = {
            'gaugeModels': [
                {
                    'name': 'gaugeModels/gauge_other',
                    'gaugeId': 'gauge_other',
                    'gaugeValueUnit': 'METERS',
                },
                {
                    'name': 'gaugeModels/gauge_target',
                    'gaugeId': 'gauge_target',
                    'gaugeValueUnit': 'CUBIC_FEET_PER_SECOND',
                    'thresholds': {'warningLevel': 10000.0},
                },
            ]
        }
        fc_multi = parse_floodhub_forecast_response(
            raw_fc, multi_meta, 'gauge_target', now_utc=ref_now
        )
        assert fc_multi['value_type'] == 'discharge_m3s'
        assert fc_multi['data'][0]['discharge'] == pytest.approx(
            round(1000.0 * CFS_TO_CMS, 2)
        )

        # CFS sorting + NaN handling and FEET -> water_level_m conversion.
        fc_cfs = parse_floodhub_forecast_response(
            build_floodhub_forecast_payload(
                'usgs_07010000',
                values=['NaN', 10000.0],
                issued_time='2026-04-01T00:00:00Z',
                start_times=[
                    '2026-04-02T02:00:00+02:00',
                    '2026-04-01T00:00:00Z',
                ],
            ),
            build_floodhub_metadata_payload(
                'usgs_07010000', unit='CUBIC_FEET_PER_SECOND', warning=10000.0
            ),
            'usgs_07010000',
            now_utc=ref_now,
        )
        assert fc_cfs['data'][0]['time'] == '2026-04-01T00:00:00Z'
        assert fc_cfs['data'][0]['discharge'] == pytest.approx(
            round(10000.0 * CFS_TO_CMS, 2)
        )
        assert fc_cfs['data'][1]['discharge'] is None

        fc_ft = parse_floodhub_forecast_response(
            build_floodhub_forecast_payload(
                'stage_ft',
                values=[10.0, 20.0],
                issued_time='2026-04-01T00:00:00Z',
            ),
            build_floodhub_metadata_payload(
                'stage_ft', unit='FEET', warning=15.0, danger=18.0, extreme=25.0
            ),
            'stage_ft',
            now_utc=ref_now,
        )
        assert fc_ft['value_type'] == 'water_level_m'
        assert fc_ft['data'][1]['water_level_m'] == pytest.approx(
            round(20.0 * FEET_TO_METERS, 2)
        )
        assert derive_floodhub_severity_from_forecast(
            fc_ft, now_utc=ref_now
        ) == ('DANGER', 'RISING')

        # Newest-first issue selection skips all-NaN issue; negative trend OK.
        ref_2 = datetime(2026, 4, 2, 12, 0, tzinfo=UTC)
        newest_fc = {
            'forecasts': {
                'g_order': {
                    'forecasts': [
                        {
                            'issuedTime': '2026-04-02T06:00:00Z',
                            'forecastRanges': [
                                {
                                    'forecastStartTime': '2026-04-02T06:00:00Z',
                                    'value': 'NaN',
                                }
                            ],
                        },
                        {
                            'issuedTime': '2026-04-02T00:00:00Z',
                            'forecastRanges': [
                                {
                                    'forecastStartTime': '2026-04-02T00:00:00Z',
                                    'value': 555.0,
                                }
                            ],
                        },
                        {
                            'issuedTime': '2026-04-01T00:00:00Z',
                            'forecastRanges': [
                                {
                                    'forecastStartTime': '2026-04-01T00:00:00Z',
                                    'value': 111.0,
                                }
                            ],
                        },
                    ]
                }
            }
        }
        parsed = parse_floodhub_forecast_response(
            newest_fc,
            build_floodhub_metadata_payload('g_order'),
            'g_order',
            now_utc=ref_2,
        )
        assert parsed['issued_time'] == '2026-04-02T00:00:00Z'
        assert parsed['data'][0]['discharge'] == pytest.approx(555.0)
        assert parsed['nan_issues_skipped'] == 1

        neg_rising = {
            'value_type': 'water_level_m',
            'thresholds': {'warning_2yr': 1.0},
            'data': [
                {'time': '2026-04-02T00:00:00Z', 'water_level_m': -2.0},
                {'time': '2026-04-03T00:00:00Z', 'water_level_m': -1.5},
                {'time': '2026-04-04T00:00:00Z', 'water_level_m': -1.0},
            ],
        }
        neg_steady = {
            'value_type': 'water_level_m',
            'thresholds': {'warning_2yr': 1.0},
            'data': [
                {'time': '2026-04-02T00:00:00Z', 'water_level_m': -2.0},
                {'time': '2026-04-03T00:00:00Z', 'water_level_m': -2.02},
                {'time': '2026-04-04T00:00:00Z', 'water_level_m': -1.98},
            ],
        }
        assert derive_floodhub_severity_from_forecast(
            neg_rising, now_utc=ref_2
        ) == ('NO_FLOODING', 'RISING')
        assert derive_floodhub_severity_from_forecast(
            neg_steady, now_utc=ref_2
        ) == ('NO_FLOODING', 'STEADY')

    def test_floodhub_security_https_headers_and_redirects(
        self, tmp_path: Path
    ) -> None:
        """Verify HTTPS enforcement, mount_http=False, headers, & redirects."""
        with pytest.raises(ValueError, match='https://'):
            MaaSConfig(
                cache_dir=tmp_path / 'cache',
                river_networks_dir=tmp_path / 'nets',
                floodhub_api_key='secret-key',
                floodhub_base_url='http://floodforecasting.googleapis.com/v1',
            )
        with pytest.raises(ValueError, match='https://'):
            FloodHubClient(
                api_key='secret-key',
                base_url='http://floodforecasting.googleapis.com/v1',
            )

        with FloodHubClient(api_key='auth-key') as auth_client:
            assert 'http://' not in auth_client.session.adapters
        with FloodHubClient(api_key='') as anon_client:
            assert 'http://' in anon_client.session.adapters

        api_key = 'my+super/secret=key'
        encoded_key = urllib.parse.quote(api_key, safe='')
        mock_sess = mock.MagicMock()
        mock_sess.get.return_value = mock_response(200, json_payload={})
        mock_sess.post.return_value = mock_response(200, json_payload={})
        client = FloodHubClient(api_key=api_key, session=mock_sess)

        client.search_gauges_bbox(38.0, -91.0, 39.0, -90.0)
        assert mock_sess.post.call_args.kwargs['allow_redirects'] is False
        assert mock_sess.post.call_args.kwargs['headers'] == {
            'X-Goog-Api-Key': api_key
        }

        client.fetch_forecast('hybas_7120456780')
        assert mock_sess.get.call_count == 2
        for call in mock_sess.get.call_args_list:
            assert call.kwargs['allow_redirects'] is False
            assert call.kwargs['headers'] == {'X-Goog-Api-Key': api_key}
            assert 'key' not in (call.kwargs.get('params') or {})

        for resp in (
            mock_response(
                302,
                url=f'https://evil.test/?leak={api_key}',
                request_headers={'X-Goog-Api-Key': api_key, 'Accept': '*/*'},
            ),
            mock_response(
                403,
                url=f'https://example.test/?a={api_key}&b={encoded_key}',
                request_headers={'X-Goog-Api-Key': api_key},
            ),
        ):
            resp.next = SimpleNamespace(headers={'X-Goog-Api-Key': api_key})  # type: ignore[attr-defined]
            with pytest.raises(requests.HTTPError) as exc:
                _raise_for_status_sanitized(resp, api_key)
            assert api_key not in str(exc.value)
            assert encoded_key not in str(exc.value)
            assert 'X-Goog-Api-Key' not in resp.request.headers
            assert 'X-Goog-Api-Key' not in resp.next.headers  # type: ignore[attr-defined]

        # Real FloodHubClient 302 refused redirect leaves resp.next None and
        # strips X-Goog-Api-Key without buffering the 302 body.
        read_bytes = {'n': 0}

        class _Redirect302Adapter(BaseAdapter):
            def send(
                self,
                request: requests.PreparedRequest,
                **kwargs: object,  # noqa: ARG002
            ) -> requests.Response:
                r = requests.Response()
                r.status_code = 302
                r.url = str(request.url)
                r.request = request
                r.headers['Location'] = 'https://evil.example/steal'
                buf = io.BytesIO(b'redirect-body')

                def _tracked_read(size: int | None = -1) -> bytes:
                    data = io.BytesIO.read(buf, size)
                    read_bytes['n'] += len(data)
                    return data

                buf.read = _tracked_read  # type: ignore[method-assign]
                r.raw = buf
                return r

            def close(self) -> None:
                return None

        with FloodHubClient(api_key=api_key) as live_fh:
            live_fh.session.mount('https://', _Redirect302Adapter())
            with pytest.raises(requests.HTTPError) as redir_exc:
                live_fh.fetch_flood_status('hybas_7120456780')
            err_resp = redir_exc.value.response
            assert err_resp is not None
            assert err_resp.next is None
            assert 'X-Goog-Api-Key' not in err_resp.request.headers
            assert api_key not in str(redir_exc.value)
            assert read_bytes['n'] == 0

    def test_floodhub_transport_scrubbing_and_gauge_id_validation(self) -> None:
        """Verify ConnectionError/ChunkedEncodingError scrub & gauge_id ban."""
        api_key = 'my+super/secret=key'
        encoded_key = urllib.parse.quote(api_key, safe='')
        mock_sess = mock.MagicMock()
        client = FloodHubClient(api_key=api_key, session=mock_sess)

        # B3: ConnectionError scrubs request, response.request, history, & text.
        hop_req = SimpleNamespace(headers={'X-Goog-Api-Key': api_key})
        err_resp = mock_response(
            502,
            history=[SimpleNamespace(request=hop_req)],
            request_headers={'X-Goog-Api-Key': api_key},
        )
        conn_req = SimpleNamespace(headers={'X-Goog-Api-Key': api_key})
        mock_sess.get.side_effect = requests.ConnectionError(
            f'conn failed raw={api_key} enc={encoded_key}',
            request=conn_req,
            response=err_resp,
        )
        with pytest.raises(requests.ConnectionError) as c_exc:
            client.fetch_flood_status('hybas_7120456780')
        assert api_key not in str(c_exc.value)
        assert encoded_key not in str(c_exc.value)
        assert 'X-Goog-Api-Key' not in conn_req.headers
        assert 'X-Goog-Api-Key' not in err_resp.request.headers
        assert 'X-Goog-Api-Key' not in hop_req.headers

        # B3: Mid-stream ChunkedEncodingError scrubs response/request/history.
        stream_hop = SimpleNamespace(headers={'X-Goog-Api-Key': api_key})
        stream_req = SimpleNamespace(headers={'X-Goog-Api-Key': api_key})

        def _broken_stream() -> Any:  # noqa: ANN401
            yield b'{"floodStatuses":'
            raise requests.exceptions.ChunkedEncodingError(
                f'stream drop raw={api_key} enc={encoded_key}',
                request=stream_req,
            )

        stream_resp = mock_response(
            200,
            chunks=_broken_stream(),
            history=[SimpleNamespace(request=stream_hop)],
            request_headers={'X-Goog-Api-Key': api_key},
        )
        mock_sess.get.side_effect = None
        mock_sess.get.return_value = stream_resp
        with pytest.raises(requests.exceptions.ChunkedEncodingError) as s_exc:
            client.fetch_flood_status('hybas_7120456780')
        assert api_key not in str(s_exc.value)
        assert encoded_key not in str(s_exc.value)
        assert 'X-Goog-Api-Key' not in stream_req.headers
        assert 'X-Goog-Api-Key' not in stream_resp.request.headers
        assert 'X-Goog-Api-Key' not in stream_hop.headers

        for bad_gid in (
            '',
            '  ',
            '.',
            '..',
            '../evil',
            'a/b',
            'gid&key=1',
            'a?b=c',
            'a' * 129,
        ):
            with pytest.raises(ValueError, match='gauge_id'):
                client.fetch_forecast(bad_gid)
            with pytest.raises(ValueError, match='gauge_id'):
                client.fetch_flood_status(bad_gid)
        assert validate_gauge_id('a' * 128) == 'a' * 128
        assert validate_gauge_id(None, allow_none=True) is None
        assert validate_gauge_id('   ', allow_none=True) is None

    def test_floodhub_catalog_verified_prefilter_enrichment_and_bbox(
        self, tmp_path: Path
    ) -> None:
        """Verify UNKNOWN rank, malformed location, verified filter, & spans."""
        assert FH_SEVERITY_RANK['UNKNOWN'] == -1
        write_floodhub_catalog_npz(
            tmp_path / 'floodhub_gauges_v1.npz',
            [
                {
                    'gauge_id': 'hybas_7120000001',
                    'hybas_id': 7120000001,
                    'severity_rank': -1,
                    'upstream_area_km2': 50000.0,
                },
                {
                    'gauge_id': 'g_unver_huge1',
                    'quality_verified': False,
                    'upstream_area_km2': 900000.0,
                },
                {
                    'gauge_id': 'g_unver_huge2',
                    'quality_verified': False,
                    'upstream_area_km2': 800000.0,
                },
                {
                    'gauge_id': 'g_ver_small',
                    'quality_verified': True,
                    'upstream_area_km2': 1000.0,
                },
                {
                    'gauge_id': 'g_pacific',
                    'lat': 0.0,
                    'lon': -165.0,
                    'upstream_area_km2': 2000.0,
                },
                {
                    'gauge_id': 'g_wrong_lon',
                    'lat': 0.0,
                    'lon': 0.0,
                    'upstream_area_km2': 2000.0,
                },
            ],
        )
        assert load_or_build_floodhub_catalog(tmp_path) is not None

        mock_sess = mock.MagicMock()
        mock_sess.get.return_value = mock_response(
            200,
            json_payload={
                'floodStatuses': [
                    {
                        'gaugeId': 'hybas_7120000001',
                        'severity': 'SEVERE',
                        'forecastTrend': 'RISE',
                    }
                ]
            },
        )
        client = FloodHubClient(
            api_key='test-key', session=mock_sess, cache_dir=tmp_path
        )
        cached = client.lookup_cached_gauge('hybas_7120000001')
        assert cached is not None
        assert cached['severity'] == 'UNKNOWN'
        assert cached['severity_rank'] == -1

        enriched = client.enrich_forecast_status(
            'hybas_7120000001',
            {
                'value_type': 'discharge_m3s',
                'thresholds': {},
                'data': [{'time': '2026-04-01T00:00:00Z', 'discharge': 500.0}],
            },
        )
        assert enriched['severity'] == 'DANGER'
        assert enriched['severity_source'] == 'floodhub_flood_status'

        # I5: Malformed live gaugeLocation never crashes enrich_forecast_status.
        mock_sess.get.return_value = mock_response(
            200,
            json_payload={
                'floodStatuses': [
                    {
                        'gaugeId': 'g_not_in_cat',
                        'severity': 'WARNING',
                        'gaugeLocation': {'latitude': 'bad', 'longitude': None},
                    }
                ]
            },
        )
        bad_loc_out = client.enrich_forecast_status(
            'g_not_in_cat',
            {'value_type': 'discharge_m3s', 'thresholds': {}, 'data': []},
        )
        assert bad_loc_out['severity'] == 'WARNING'
        assert bad_loc_out['gauge_location'] is None

        # B7: include_non_verified=False filters BEFORE limit truncation.
        ver = client.query_cached_gauges_bbox(
            38.0, -91.0, 39.0, -90.0, include_non_verified=False, limit=2
        )
        assert ver is not None
        assert {g['gauge_id'] for g in ver} == {
            'hybas_7120000001',
            'g_ver_small',
        }
        assert (
            client.query_cached_gauges_bbox(38.0, -91.0, 39.0, -90.0, limit=0)
            == []
        )
        for bad_lim in (-1, True):
            with pytest.raises(ValueError, match='limit'):
                client.query_cached_gauges_bbox(
                    38.0, -91.0, 39.0, -90.0, limit=bad_lim
                )

        # Malformed JSON in _resolve_fallback_status preserves forecast data.
        mock_sess.get.return_value = mock_response(200, content=b'{bad-json')
        existing_fc = {
            'value_type': 'discharge_m3s',
            'thresholds': {},
            'data': [{'time': '2026-04-01T00:00:00Z', 'discharge': 777.0}],
        }
        preserved = client.enrich_forecast_status(
            'hybas_7120000001', existing_fc
        )
        assert preserved['data'] == existing_fc['data']
        assert preserved['severity'] == 'UNKNOWN'

        # I5: Wrapped lon span (190, 200) -> [(-170, -160)] with no leak;
        # (180, -180) does NOT expand to the full globe.
        assert _bbox_lon_spans(190.0, 200.0) == [(-170.0, -160.0)]
        assert _bbox_lon_spans(180.0, -180.0) == [
            (-180.0, -180.0),
            (180.0, 180.0),
        ]
        assert _bbox_lon_spans(180.0, -180.0) != [(-180.0, 180.0)]
        pac = client.query_cached_gauges_bbox(-10.0, 190.0, 10.0, 200.0)
        assert pac is not None
        assert [g['gauge_id'] for g in pac] == ['g_pacific']

        # Non-ASCII digit '²' in hybas_² does not crash catalog packing.
        packed = _pack_catalog_arrays(
            [
                [
                    {
                        'gaugeId': 'hybas_²',
                        'gaugeLocation': {'latitude': 38.6, 'longitude': -90.2},
                    }
                ]
            ]
        )
        assert packed['gauge_id'].tolist() == ['hybas_²']
        assert packed['hybas_id'].tolist() == [0]

        # Truncated .npz catalog raises ValueError (not BadZipFile).
        bad_cat_dir = tmp_path / 'trunc_cat'
        bad_cat_dir.mkdir()
        orig_cat = (tmp_path / 'floodhub_gauges_v1.npz').read_bytes()
        (bad_cat_dir / 'floodhub_gauges_v1.npz').write_bytes(orig_cat[:40])
        with pytest.raises(ValueError, match='Corrupt NPZ'):
            load_or_build_floodhub_catalog(bad_cat_dir)

    def test_floodhub_polar_tiles_pagination_and_area_scoring(
        self, tmp_path: Path
    ) -> None:
        """Verify polar 60-deg tiles, pagination, unknown-area, & inf area."""
        polar_tiles = _split_bbox_tiles(88.2, -180.0, 90.0, 180.0)
        assert len(polar_tiles) == 6
        assert all(hi - lo <= 60.0 + 1e-9 for _, _, lo, hi in polar_tiles)

        seen_bodies: list[dict[str, Any]] = []
        call_idx = {'n': 0}

        def fake_post(
            _url: str,
            *,
            json: dict[str, Any],
            **kwargs: object,  # noqa: ARG001
        ) -> Any:  # noqa: ANN401
            seen_bodies.append(json)
            call_idx['n'] += 1
            if call_idx['n'] == 1:
                return mock_response(
                    200,
                    json_payload={
                        'floodStatuses': [
                            {
                                'gaugeId': 'g_page1',
                                'gaugeLocation': {
                                    'latitude': 0.1,
                                    'longitude': 179.5,
                                },
                            }
                        ],
                        'nextPageToken': 'tok_2',
                    },
                )
            return mock_response(
                200,
                json_payload={
                    'floodStatuses': [
                        {
                            'gaugeId': 'g_page2',
                            'gaugeLocation': {
                                'latitude': 0.1,
                                'longitude': -179.5,
                            },
                        }
                    ]
                },
            )

        mock_sess = mock.MagicMock()
        mock_sess.post.side_effect = fake_post
        client = FloodHubClient(api_key='test-key', session=mock_sess)
        gauges = client.search_gauges_bbox(-1.0, 179.0, 1.0, -179.0)
        assert {g['gauge_id'] for g in gauges} == {'g_page1', 'g_page2'}

        seen_bodies.clear()
        client.find_nearest_gauge(89.1, 0.0, radius_km=100.0)
        assert len(seen_bodies) == 6
        for body in seen_bodies:
            verts = body['loop']['vertices']
            assert len(verts) == 3  # Polar triangle avoids degenerate cap.
            for v in verts:
                assert -90.0 <= v['latitude'] <= 90.0
                assert -180.0 <= v['longitude'] <= 180.0

        write_floodhub_catalog_npz(
            tmp_path / 'floodhub_gauges_v1.npz',
            [
                {
                    'gauge_id': 'g_matched',
                    'lat': 38.65,
                    'hybas_id': 7120000010,
                    'upstream_area_km2': 52000.0,
                },
                {
                    'gauge_id': 'g_unknown_area',
                    'lat': 38.627,
                    'upstream_area_km2': 0.0,
                },
            ],
        )
        cat_client = FloodHubClient(api_key='', cache_dir=tmp_path)
        assert (
            cat_client.find_nearest_gauge(
                38.627, -90.199, target_area_km2=50000.0
            )[0]
            == 'g_matched'
        )
        assert (
            cat_client.find_nearest_gauge(
                38.627, -90.199, target_area_km2=float('inf')
            )[0]
            == 'g_unknown_area'
        )

    def test_floodhub_download_global_catalog_tiling_and_symlink_ban(
        self, tmp_path: Path
    ) -> None:
        """Verify 12-tile catalog download, long IDs, max_pages, & symlinks."""
        long_gid = 'hybas_very_long_gauge_identifier_exceeding_32_characters_99'
        seen_tiles: list[tuple[float, float, float, float]] = []

        def cat_post(
            url: str,
            *,
            json: dict[str, Any],
            headers: dict[str, str],
            allow_redirects: bool,
            **kwargs: object,  # noqa: ARG001
        ) -> Any:  # noqa: ANN401
            assert allow_redirects is False
            assert 'catalog-secret' not in url
            assert headers == {'X-Goog-Api-Key': 'catalog-secret'}
            verts = json['loop']['vertices']
            lats = [v['latitude'] for v in verts]
            lons = [v['longitude'] for v in verts]
            seen_tiles.append((min(lats), max(lats), min(lons), max(lons)))
            return mock_response(
                200,
                json_payload={
                    'floodStatuses': [
                        {
                            'gaugeId': long_gid,
                            'gaugeLocation': {
                                'latitude': 80.0,
                                'longitude': 60.0,
                            },
                            'severity': 'WARNING',
                            'forecastTrend': 'RISE',
                            'qualityVerified': True,
                        }
                    ]
                },
            )

        out_path = tmp_path / 'dl_catalog.npz'
        with mock.patch('requests.Session.post', side_effect=cat_post):
            _download_and_save_global_catalog(
                out_path, api_key='catalog-secret'
            )
        assert len(seen_tiles) == 12
        assert min(t[0] for t in seen_tiles) == -90.0
        assert max(t[1] for t in seen_tiles) == 90.0
        with np.load(out_path, allow_pickle=False) as z:
            assert str(z['gauge_id'][0]) == long_gid

        page_counter = {'n': 0}

        def endless_post(_url: str, **kwargs: object) -> Any:  # noqa: ARG001, ANN401
            page_counter['n'] += 1
            return mock_response(
                200,
                json_payload={
                    'floodStatuses': [],
                    'nextPageToken': f'tok_{page_counter["n"]}',
                },
            )

        with (
            mock.patch('requests.Session.post', side_effect=endless_post),
            pytest.raises(RuntimeError, match='max_pages'),
        ):
            _download_and_save_global_catalog(
                tmp_path / 'endless.npz', api_key='catalog-secret', max_pages=2
            )

        # macOS OS system symlink exemption allows /tmp when symlinked.
        expected_tmp = Path('/tmp/maas_safe/catalog.npz').resolve()  # noqa: S108
        with (
            mock.patch('openhydronet.utils.safety.sys.platform', 'darwin'),
            mock.patch.object(
                Path,
                'is_symlink',
                autospec=True,
                side_effect=lambda p: p == Path('/tmp'),  # noqa: S108
            ),
        ):
            assert (
                assert_no_symlink_components('/tmp/maas_safe/catalog.npz')  # noqa: S108
                == expected_tmp
            )

    def test_floodhub_catalog_rejects_leaf_and_grandparent_symlinks(
        self, tmp_path: Path
    ) -> None:
        """Verify symlink leaf and grandparent paths are rejected."""
        victim = tmp_path / 'victim.npz'
        victim.write_bytes(b'keep')
        sym_cat = tmp_path / 'sym_catalog.npz'
        safe_symlink(sym_cat, victim)
        with pytest.raises(ValueError, match='symlink'):
            _download_and_save_global_catalog(sym_cat, api_key='catalog-secret')

        real_root = tmp_path / 'real_root'
        real_root.mkdir()
        sym_gp = tmp_path / 'gp_link'
        safe_symlink(sym_gp, real_root)
        gp_target = sym_gp / 'nested' / 'catalog.npz'
        with pytest.raises(ValueError, match='symlink'):
            assert_no_symlink_components(
                gp_target, label='FloodHub catalog path'
            )
        with pytest.raises(ValueError, match='symlink'):
            _download_and_save_global_catalog(
                gp_target, api_key='catalog-secret'
            )


@pytest.mark.unit
class TestGeoGLOWSProvider:
    """Tests GEOGLOWS v2 parsers, Zarr codec security, fallback, and client."""

    def test_parse_geoglows_forecast_rps_and_retrospective(self) -> None:
        """Verify sentinels, ensemble_52, nested RP conflicts, & retro fits."""
        raw_fc = {
            'datetime': [
                '2026-04-01T00:00:00Z',
                '2026-04-01T06:00:00Z',
                '2026-04-02T00:00:00Z',
            ],
            'flow_med': [1200.0, -9999.0, 1650.0],
            'flow_avg': [1210.0, '', 1660.0],
            'flow_25p': [1000.0, -9999.0, 1300.0],
            'flow_75p': [1450.0, -9999.0, 2000.0],
            'flow_min': [-5.0, -9999.0, 1100.0],
            'flow_max': [1800.0, -9999.0, 2600.0],
            'ensemble_01': [900.0, -9999.0, -10.0],
            'ensemble_02': [1750.0, -9999.0, 2500.0],
            'ensemble_52': [1225.0, -9999.0, 1690.0],
            'ensemble_²': [1050.0, -9999.0, 1500.0],
        }
        fc = parse_geoglows_forecast_response(raw_fc, _RIVER_ID)
        assert fc['status'] == 'live'
        assert len(fc['data']) == 2
        assert fc['data'][0]['flow_min'] is None
        assert fc['data'][0]['high_res'] == pytest.approx(1225.0)
        assert set(fc['ensemble_members']) == {
            'member01',
            'member02',
            'ensemble_²',
        }
        assert fc['ensemble_members']['member01'] == [900.0, None]
        assert fc['ensemble_members']['ensemble_²'] == [1050.0, 1500.0]

        zarr_rq = np.zeros((52, 2), dtype=np.float32)
        for m_idx in range(51):
            zarr_rq[m_idx, :] = [100.0 + m_idx, 200.0 + m_idx]
        zarr_rq[51, :] = [125.0, 225.0]
        zarr_records, zarr_members = _build_zarr_forecast_records(
            zarr_rq, ['2026-04-01T00:00:00Z', '2026-04-01T03:00:00Z']
        )
        assert len(zarr_records) == 2
        assert len(zarr_members) == 51
        assert zarr_members['member51'] == [150.0, 250.0]

        # I4: Conflicting river ID (top-level, per-key, or nested under `data`).
        for conflicting in (
            {
                'river_id': 999999999,
                'return_period_2': 100.0,
                'return_period_5': 200.0,
                'return_period_10': 300.0,
            },
            {
                'return_period_2': {'999999999': 100.0},
                'return_period_5': {'999999999': 200.0},
                'return_period_10': {'999999999': 300.0},
            },
            {
                'data': {
                    'river_id': 999999999,
                    'return_period_2': 100.0,
                    'return_period_5': 200.0,
                    'return_period_10': 300.0,
                }
            },
        ):
            assert (
                parse_geoglows_return_periods_payload(conflicting, _RIVER_ID)
                is None
            )

        sparse_rp = parse_geoglows_return_periods_payload(
            {
                'return_period_2': 1800.0,
                'return_period_5': 2400.0,
                'return_period_25': 3700.0,
                '²': 999.0,
            },
            _RIVER_ID,
        )
        assert sparse_rp is not None
        th = thresholds_from_return_periods(sparse_rp, 'GEOGLOWS v2')
        assert th is not None
        assert th['extreme_100yr'] > th['extreme_20yr'] > th['danger_5yr']

        # I4: extract_retrospective_series rejects mismatched river IDs cleanly.
        assert (
            extract_retrospective_series(
                {
                    'river_id': 999999999,
                    'datetime': ['2020-01-01'],
                    str(_RIVER_ID): [10.0],
                },
                _RIVER_ID,
            )
            is None
        )
        assert (
            extract_retrospective_series(
                {'datetime': ['2020-01-01'], '999999999': [10.0]}, _RIVER_ID
            )
            is None
        )

        retro_payload = build_geoglows_retrospective_payload(
            _RIVER_ID, start_year=2010, n_years=12
        )
        for method, needle in (
            ('gumbel', 'EV1'),
            ('gema', 'Bulletin 17C EMA'),
            ('weibull', 'Weibull'),
        ):
            res = parse_geoglows_retrospective_response(
                retro_payload, _RIVER_ID, method=method
            )
            assert res is not None
            assert res['years_of_record'] == 12
            assert res['period'] == '2010-01-01 to 2021-12-31'
            assert needle in res['source']

        # Metadata timestamps & datetime objects also format as YYYY-MM-DD.
        meta_retro = {
            **retro_payload,
            'metadata': {
                'start_date': datetime(2010, 1, 1, 0, 0, tzinfo=UTC),
                'end_date': '2021-12-31T00:00:00Z',
            },
        }
        meta_res = parse_geoglows_retrospective_response(
            meta_retro, _RIVER_ID, method='gumbel'
        )
        assert meta_res is not None
        assert meta_res['period'] == '2010-01-01 to 2021-12-31'

        times = retro_payload['datetime']
        for const_flow in (0.0, 42.0):
            assert (
                parse_geoglows_retrospective_response(
                    {
                        'datetime': times,
                        str(_RIVER_ID): [const_flow] * len(times),
                    },
                    _RIVER_ID,
                    method='gema',
                )
                is None
            )

    def test_geoglows_zarr_codec_roundtrips_bombs_and_corrupt_chunks(
        self,
    ) -> None:
        """Verify lzma/bz2 bombs, binary/none/gzip codecs, & corrupt chunks."""
        import numcodecs  # noqa: PLC0415

        # B1: 76-byte .xz 128 MiB dictionary bomb raises ValueError immediately.
        lzma_bomb = lzma.compress(
            b'\x00' * 1024,
            format=lzma.FORMAT_XZ,
            filters=[{'id': lzma.FILTER_LZMA2, 'dict_size': 128 * 1024 * 1024}],
        )
        assert len(lzma_bomb) < 128
        with pytest.raises(ValueError, match='Memory usage limit'):
            _decode_zarr_chunk_bounded(
                lzma_bomb,
                _get_safe_zarr_codec({'id': 'lzma', 'format': lzma.FORMAT_XZ}),
                expected_bytes=1024,
            )

        # 81-byte bz2 bomb expanding to 50 MiB aborts before allocating 50 MiB.
        bz2_bomb = bz2.compress(b'\x00' * (50 * 1024 * 1024))
        assert len(bz2_bomb) < 128
        tracemalloc.start()
        try:
            with pytest.raises(ValueError, match='exceeds expected size'):
                _decode_zarr_chunk_bounded(
                    bz2_bomb, _get_safe_zarr_codec({'id': 'bz2'}), 1024
                )
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert peak_bytes < _BOMB_LIMIT_BYTES

        # Round-trip, header/bomb, and trailing-byte checks across all codecs.
        payload = b'0123456789abcdef' * 16  # 256 bytes
        none_spec = _get_safe_zarr_codec(None)
        assert _decode_zarr_chunk_bounded(payload, none_spec, 256) == payload
        with pytest.raises(ValueError, match='Raw Zarr chunk size'):
            _decode_zarr_chunk_bounded(payload[:10], none_spec, 256)

        assert (
            _decode_zarr_chunk_bounded(
                gzip.compress(payload),
                _get_safe_zarr_codec({'id': 'gzip'}),
                256,
            )
            == payload
        )
        assert (
            _decode_zarr_chunk_bounded(
                lzma.compress(payload),
                _get_safe_zarr_codec({'id': 'lzma'}),
                256,
            )
            == payload
        )
        with pytest.raises(ValueError, match='Custom LZMA filters'):
            _get_safe_zarr_codec({'id': 'lzma', 'filters': [{'id': 1}]})
        with pytest.raises(ValueError, match='Disallowed LZMA format'):
            _get_safe_zarr_codec({'id': 'lzma', 'format': lzma.FORMAT_RAW})

        # Trailing bytes after EOF rejected for all stdlib codecs.
        for cid, compressed in (
            ('zlib', zlib.compress(payload) + b'trailing'),
            ('gzip', gzip.compress(payload) + b'trailing'),
            ('bz2', bz2.compress(payload) + b'trailing'),
            ('lzma', lzma.compress(payload) + b'trailing'),
        ):
            with pytest.raises(ValueError, match='trailing bytes'):
                _decode_zarr_chunk_bounded(
                    compressed, _get_safe_zarr_codec({'id': cid}), 256
                )

        for cid, codec_cls in (
            ('blosc', numcodecs.Blosc),
            ('lz4', numcodecs.LZ4),
            ('zstd', numcodecs.Zstd),
        ):
            spec = _get_safe_zarr_codec({'id': cid})
            encoded = bytes(codec_cls().encode(payload))
            assert _decode_zarr_chunk_bounded(encoded, spec, 256) == payload
            with pytest.raises(ValueError, match='uncompressed size'):
                _decode_zarr_chunk_bounded(encoded, spec, 512)
            with pytest.raises(ValueError, match=r'Truncated|Invalid'):
                _decode_zarr_chunk_bounded(b'\x00\x01', spec, 256)

        # Blosc trailing garbage & Zstd unknown Frame_Content_Size rejected.
        blosc_enc = bytes(numcodecs.Blosc().encode(payload))
        with pytest.raises(ValueError, match='Corrupt Blosc'):
            _decode_zarr_chunk_bounded(
                blosc_enc + b'\x00', _get_safe_zarr_codec({'id': 'blosc'}), 256
            )
        with pytest.raises(ValueError, match='Frame_Content_Size'):
            _decode_zarr_chunk_bounded(
                b'\x28\xb5\x2f\xfd\x00\x00\x00\x00',
                _get_safe_zarr_codec({'id': 'zstd'}),
                256,
            )

        # B2: Corrupt chunks for all 6 compressed codecs raise ValueError.
        for cid, bad_bytes in (
            ('zlib', b'corrupt-zlib'),
            ('bz2', b'corrupt-bz2'),
            ('lzma', b'corrupt-lzma'),
            ('blosc', struct.pack('<4I', 2, 256, 4, 24) + b'\xff' * 8),
            ('lz4', struct.pack('<I', 256) + b'\xff' * 8),
            ('zstd', b'\x28\xb5\x2f\xfd\x60' + struct.pack('<H', 0) + b'\xff'),
        ):
            with pytest.raises(ValueError, match=r'Failed|Corrupt|Invalid'):
                _decode_zarr_chunk_bounded(
                    bad_bytes, _get_safe_zarr_codec({'id': cid}), 256
                )

    def test_geoglows_zarr_metadata_validation_and_pickle_ban(self) -> None:
        """Verify pickle ban, Content-Length cap, and strict metadata rules."""
        mock_sess = mock.MagicMock()
        mock_sess.get.return_value = mock_response(
            200,
            json_payload=_make_zmeta(
                q_overrides={'compressor': {'id': 'pickle', 'protocol': 4}}
            ),
        )
        with (
            mock.patch.object(
                pickle,
                'loads',
                side_effect=AssertionError('pickle.loads must never run'),
            ),
            pytest.raises(ValueError, match='Disallowed Zarr compressor'),
        ):
            _get_cloudfront_zarr_meta(
                mock_sess,
                cloudfront_base_url='https://example.invalid/pickle-test',
            )

        mock_sess.get.return_value = mock_response(
            200,
            headers={'Content-Length': str(_MAX_ZMETADATA_BYTES + 1)},
            content=b'{}',
        )
        with pytest.raises(ValueError, match='Content-Length'):
            _get_cloudfront_zarr_meta(
                mock_sess,
                cloudfront_base_url='https://example.invalid/oversized-meta',
            )

        bad_cases: list[tuple[dict[str, Any], dict[str, Any], str]] = [
            ({'chunks': [52, 0, 1]}, {}, 'positive integers'),
            ({'chunks': [52, -1, 1]}, {}, 'positive integers'),
            ({'chunks': [52, 2]}, {}, 'sequence of length 3'),
            ({'filters': [{'id': 'delta', 'dtype': 'i4'}]}, {}, 'filters'),
            ({'dtype': '|O'}, {}, 'Disallowed Zarr dtype'),
            ({}, {'scale_factor': 0.1}, 'scale_factor'),
            ({'order': 'Z'}, {}, 'Invalid Zarr order'),
            ({'dimension_separator': ':'}, {}, 'dimension_separator'),
            ({}, {'_ARRAY_DIMENSIONS': ['time', 'rivid']}, '_ARRAY_DIMENSIONS'),
        ]
        for idx, (q_over, q_attr, match) in enumerate(bad_cases):
            mock_sess.get.return_value = mock_response(
                200,
                json_payload=_make_zmeta(q_overrides=q_over, q_attrs=q_attr),
            )
            with pytest.raises(ValueError, match=match):
                _get_cloudfront_zarr_meta(
                    mock_sess,
                    cloudfront_base_url=f'https://example.invalid/bad-{idx}',
                )

        for bad_units in ('not-cf-units', 'days since bad-date'):
            with pytest.raises(ValueError, match='Unsupported CF'):
                _parse_cf_time_units(bad_units)
        # >256-char and ReDoS CF units strings are rejected linearly (< 0.05s).
        for evil_units in (
            'days since' + ' ' * 500 + 'x\ny',
            'days since' + ' ' * 200 + 'x\ny',
        ):
            t0 = time.perf_counter()
            with pytest.raises(ValueError, match='CF'):
                _parse_cf_time_units(evil_units)
            assert time.perf_counter() - t0 < 0.05
        with pytest.raises(ValueError, match='npz_path'):
            lookup_cached_geoglows_return_periods(_RIVER_ID, None)

    def test_geoglows_cloudfront_order_f_identity_header_and_fallback(
        self, tmp_path: Path
    ) -> None:
        """Verify Fortran order, Accept-Encoding header, & corrupt fallback."""
        dt_utc, mult_hr = _parse_cf_time_units('hours since 2026-4-1 6:0:0 UTC')
        assert dt_utc == datetime(2026, 4, 1, 6, 0, tzinfo=UTC)
        assert mult_hr == 3600.0

        npy_path = tmp_path / 'geoglows_zarr_rivid_v1.npy'
        np.save(npy_path, np.array([100000001, _RIVER_ID], dtype=np.int64))

        fill_sentinel = np.float32(9.96921e36)
        chunk = np.full((52, 4, 2), -999.0, dtype='<f4')
        for m_idx in range(51):
            chunk[m_idx, 0, 1] = 100.0 + m_idx
            chunk[m_idx, 1, 1] = 200.0 + m_idx
        chunk[0, 0, 1] = fill_sentinel
        chunk[51, 0, 1], chunk[51, 1, 1] = 125.0, 225.0

        zmeta = _make_zmeta(
            q_overrides={
                'shape': [52, 2, 2],
                'chunks': [52, 4, 2],
                'order': 'F',
                'fill_value': float(fill_sentinel),
            }
        )
        encoded_t = zlib.compress(np.array([0, 6], dtype='<i8').tobytes())
        encoded_q = zlib.compress(chunk.tobytes(order='F'))

        mock_sess = mock.MagicMock()
        mock_sess.get.side_effect = [
            mock_response(200, json_payload=zmeta),
            mock_response(200, content=encoded_t),
            mock_response(200, content=encoded_q),
        ]
        res = _fetch_forecast_from_cloudfront_zarr(
            _RIVER_ID,
            session=mock_sess,
            npy_path=npy_path,
            timeout_s=25.0,
            cloudfront_base_url='https://example.invalid/order-f',
        )
        assert res is not None
        assert [r['time'] for r in res['data']] == [
            '2026-04-01T06:00:00Z',
            '2026-04-01T12:00:00Z',
        ]
        assert res['data'][0]['flow_min'] == pytest.approx(101.0)
        assert res['data'][0]['high_res'] == pytest.approx(125.0)
        assert res['ensemble_members']['member01'] == [None, 200.0]

        # Binary chunk GETs (`time/0` and `Qout/0.0.0`) send Accept-Encoding.
        binary_calls = mock_sess.get.call_args_list[1:]
        assert len(binary_calls) == 2
        for call in binary_calls:
            assert call.kwargs.get('headers') == {'Accept-Encoding': 'identity'}

        # B2: Corrupt CloudFront Zarr chunk cleanly falls back to REST.
        rest_fc = build_geoglows_forecast_payload()
        corrupt_sess = mock.MagicMock()
        corrupt_sess.get.side_effect = [
            mock_response(200, json_payload=zmeta),
            mock_response(200, content=encoded_t),
            mock_response(200, content=b'corrupt-zlib-chunk'),
            mock_response(200, json_payload=rest_fc),
        ]
        client = GeoGLOWSClient(
            session=corrupt_sess,
            cache_dir=tmp_path,
            cloudfront_base_url='https://example.invalid/corrupt-chunk',
        )
        fc_fallback = client.fetch_forecast(_RIVER_ID)
        assert fc_fallback['status'] == 'live'
        assert fc_fallback['data'][0]['flow_med'] == pytest.approx(2100.0)

        # B2: Corrupt `.npy` index file cleanly falls back to REST.
        bad_dir = tmp_path / 'bad_npy'
        bad_dir.mkdir()
        (bad_dir / 'geoglows_zarr_rivid_v1.npy').write_bytes(b'not-an-npy')
        npy_sess = mock.MagicMock()
        npy_sess.get.return_value = mock_response(200, json_payload=rest_fc)
        fc_bad_npy = GeoGLOWSClient(
            session=npy_sess, cache_dir=bad_dir
        ).fetch_forecast(_RIVER_ID)
        assert fc_bad_npy['status'] == 'live'

    def test_geoglows_cloudfront_recursion_stale_index_http_and_sentinel(
        self, tmp_path: Path
    ) -> None:
        """Verify RecursionError/stale-index fallback, http mount, & -1."""
        npy_path = tmp_path / 'geoglows_zarr_rivid_v1.npy'
        np.save(npy_path, np.array([100000001, _RIVER_ID], dtype=np.int64))
        rest_fc = build_geoglows_forecast_payload()

        # Deeply nested JSON (RecursionError) in CloudFront .zmetadata triggers
        # clean REST fallback.
        deep_meta = (b'[' * 25_000) + (b']' * 25_000)
        deep_sess = mock.MagicMock()
        deep_sess.get.side_effect = [
            mock_response(200, content=deep_meta),
            mock_response(200, json_payload=rest_fc),
        ]
        fc_deep = GeoGLOWSClient(
            session=deep_sess,
            cache_dir=tmp_path,
            cloudfront_base_url='https://example.invalid/deep-meta',
        ).fetch_forecast(_RIVER_ID)
        assert fc_deep['status'] == 'live'
        assert fc_deep['data'][0]['flow_med'] == pytest.approx(2100.0)

        # Stale rivid index length mismatch (len(rivids) != q_shape[2]) raises
        # in Zarr helper and triggers clean REST fallback in fetch_forecast.
        stale_meta = _make_zmeta(
            q_overrides={'shape': [52, 2, 5], 'chunks': [52, 2, 5]}
        )
        encoded_t = zlib.compress(np.array([0, 6], dtype='<i8').tobytes())
        stale_sess = mock.MagicMock()
        stale_sess.get.side_effect = [
            mock_response(200, json_payload=stale_meta),
            mock_response(200, content=encoded_t),
        ]
        with pytest.raises(ValueError, match='does not match'):
            _fetch_forecast_from_cloudfront_zarr(
                _RIVER_ID,
                session=stale_sess,
                npy_path=npy_path,
                cloudfront_base_url='https://example.invalid/stale-len',
            )
        stale_fb_sess = mock.MagicMock()
        stale_fb_sess.get.side_effect = [
            mock_response(200, json_payload=stale_meta),
            mock_response(200, content=encoded_t),
            mock_response(200, json_payload=rest_fc),
        ]
        fc_stale = GeoGLOWSClient(
            session=stale_fb_sess,
            cache_dir=tmp_path,
            cloudfront_base_url='https://example.invalid/stale-len-fb',
        ).fetch_forecast(_RIVER_ID)
        assert fc_stale['status'] == 'live'

        # CloudFront http:// URL mounts HTTP adapter; sentinel -1 -> None.
        with GeoGLOWSClient(
            cloudfront_base_url='http://127.0.0.1:8080'
        ) as http_cf:
            assert http_cf._mount_http is True  # noqa: SLF001
            assert 'http://' in http_cf.session.adapters
        with GeoGLOWSClient() as https_cf:
            assert https_cf._mount_http is False  # noqa: SLF001
            assert 'http://' not in https_cf.session.adapters

        sentinel_sess = mock.MagicMock()
        sentinel_sess.get.return_value = mock_response(
            200, json_payload={'river_id': -1}
        )
        assert (
            GeoGLOWSClient(
                session=sentinel_sess, use_local_index=False
            ).fetch_river_id(0.0, 0.0)
            is None
        )

    def test_geoglows_circuit_breakers_404_and_timeout_isolation(
        self, tmp_path: Path
    ) -> None:
        """Verify forecaststats/RP breakers, 404, timeout, & cache isolation."""
        npy_path = tmp_path / 'geoglows_zarr_rivid_v1.npy'
        np.save(npy_path, np.array([_RIVER_ID], dtype=np.int64))

        # I4: _forecaststats_broken_until short-circuits 2nd call (1 REST GET).
        zarr_calls = {'n': 0}

        def fail_zarr(*_args: object, **_kwargs: object) -> None:
            zarr_calls['n'] += 1
            raise requests.ConnectionError('cloudfront down')

        sess_500 = mock.MagicMock()
        sess_500.get.return_value = mock_response(500)
        client_a = GeoGLOWSClient(session=sess_500, cache_dir=tmp_path)
        with mock.patch(
            'openhydronet.maas.geoglows._fetch_forecast_from_cloudfront_zarr',
            side_effect=fail_zarr,
        ):
            with pytest.raises(requests.HTTPError):
                client_a.fetch_forecast(_RIVER_ID)
            assert zarr_calls['n'] == 1
            assert sess_500.get.call_count == 1
            # 2nd call short-circuits via _forecaststats_broken_until.
            fc_broken = client_a.fetch_forecast(_RIVER_ID)
            assert fc_broken['status'] == 'unavailable'
            assert sess_500.get.call_count == 1

        # Separate client instance is unaffected by client_a's breakers.
        sess_a_rp = mock.MagicMock()
        sess_a_rp.get.return_value = mock_response(500)
        client_a.session = sess_a_rp
        assert client_a.fetch_return_periods(_RIVER_ID) is None
        assert client_a.fetch_return_periods(_RIVER_ID) is None
        assert sess_a_rp.get.call_count == 1

        sess_ok = mock.MagicMock()
        sess_ok.get.return_value = mock_response(
            200,
            json_payload={
                'return_period_2': 100.0,
                'return_period_5': 200.0,
                'return_period_10': 300.0,
            },
        )
        assert (
            GeoGLOWSClient(
                session=sess_ok, use_cloudfront_zarr=False
            ).fetch_return_periods(_RIVER_ID)
            is not None
        )

        # REST 404 returns unavailable forecast instead of raising.
        sess_404 = mock.MagicMock()
        sess_404.get.return_value = mock_response(404)
        fc_404 = GeoGLOWSClient(
            session=sess_404, use_cloudfront_zarr=False
        ).fetch_forecast(_RIVER_ID)
        assert fc_404['available'] is False

        # Cache path isolation and caller timeout forwarding.
        assert (
            _resolve_geoglows_cache_file(
                tmp_path, 'geoglows_return_periods_v1.npz'
            )
            is None
        )
        p1, p2 = tmp_path / 'a.npy', tmp_path / 'b.npy'
        np.save(p1, np.array([100000001, 100000002], dtype=np.int32))
        np.save(p2, np.array([200000001, 200000002], dtype=np.int32))
        idx1, idx2 = _get_zarr_rivid_index(p1), _get_zarr_rivid_index(p2)
        assert idx1 is not None
        assert idx2 is not None
        assert idx1['sorted_rids'].tolist() == [100000001, 100000002]
        assert idx2['sorted_rids'].tolist() == [200000001, 200000002]

        t_sess = mock.MagicMock()
        t_sess.get.return_value = mock_response(
            200, json_payload=build_geoglows_forecast_payload()
        )
        GeoGLOWSClient(
            timeout_s=25.0, session=t_sess, use_cloudfront_zarr=False
        ).fetch_forecast(_RIVER_ID)
        assert t_sess.get.call_args.kwargs['timeout'] == 25.0

    def test_cached_rps_and_local_zarr_cftime_extraction(
        self, tmp_path: Path
    ) -> None:
        """Verify cached RP NPZ lookup and local Zarr/NetCDF extraction."""
        gg_dir = tmp_path / 'geoglows_v2'
        gg_dir.mkdir(parents=True, exist_ok=True)
        npz_path = gg_dir / 'geoglows_return_periods_v1.npz'
        np.savez_compressed(
            npz_path,
            river_id=np.array([_RIVER_ID], dtype=np.int32),
            return_periods=np.array([2, 5, 25], dtype=np.int32),
            gumbel_daily=np.array([[1800.0, 2400.0, 3700.0]], dtype=np.float32),
        )
        assert (
            _resolve_geoglows_cache_file(
                tmp_path, 'geoglows_return_periods_v1.npz'
            )
            == npz_path
        )
        cached = lookup_cached_geoglows_return_periods(_RIVER_ID, npz_path)
        assert cached is not None
        assert cached['return_period_2'] == pytest.approx(1800.0)
        assert cached['return_period_100'] > cached['return_period_25']

        # Truncated geoglows_return_periods_v1.npz raises ValueError.
        trunc_rp = gg_dir / 'geoglows_return_periods_trunc.npz'
        trunc_rp.write_bytes(npz_path.read_bytes()[:40])
        with pytest.raises(ValueError, match='Corrupt NPZ'):
            lookup_cached_geoglows_return_periods(_RIVER_ID, trunc_rp)

        times = np.array(
            [
                np.datetime64('2021-01-01'),
                np.datetime64('NaT'),
                np.datetime64('2021-01-03'),
            ],
            dtype='datetime64[ns]',
        )
        qout_ens = np.zeros((2, 3, 2), dtype=np.float32)
        qout_ens[0, :, 1] = [100.0, 200.0, 300.0]
        qout_ens[1, :, 1] = [150.0, np.nan, 350.0]
        ens_zarr = tmp_path / 'geoglows_ens.zarr'
        xr.Dataset(
            {'Qout': (('ensemble', 'time', 'rivid'), qout_ens)},
            coords={
                'ensemble': np.array([0, 1]),
                'time': times,
                'rivid': np.array([111, _RIVER_ID], dtype=np.int64),
            },
        ).to_zarr(ens_zarr, mode='w', zarr_format=2, consolidated=True)

        with pytest.raises(ValueError, match='ensemble_index'):
            extract_geoglows_zarr_series(ens_zarr, _RIVER_ID)
        with pytest.raises(TypeError, match='must be an integer'):
            extract_geoglows_zarr_series(
                ens_zarr, _RIVER_ID, ensemble_index=True
            )
        with pytest.raises(ValueError, match='out of range'):
            extract_geoglows_zarr_series(ens_zarr, _RIVER_ID, ensemble_index=5)
        with pytest.raises(KeyError, match='river_id 999 not found'):
            extract_geoglows_zarr_series(ens_zarr, 999, ensemble_index=0)

        records = extract_geoglows_zarr_series(
            ens_zarr, _RIVER_ID, ensemble_index=1
        )
        assert [r['time'] for r in records] == [
            '2021-01-01T00:00:00Z',
            '2021-01-03T00:00:00Z',
        ]
        assert [r['discharge'] for r in records] == [150.0, 350.0]

        cf_nc = tmp_path / 'geoglows_cftime.nc'
        xr.Dataset(
            {
                'Qout': (
                    ('time', 'rivid'),
                    np.array([[410.0], [np.nan]], dtype=np.float32),
                )
            },
            coords={
                'time': [
                    cftime.DatetimeNoLeap(2021, 5, 1, 6, 0, 0),
                    cftime.DatetimeNoLeap(2021, 5, 2, 12, 30, 0),
                ],
                'rivid': np.array([_RIVER_ID], dtype=np.int64),
            },
        ).to_netcdf(cf_nc)
        cf_records = extract_geoglows_zarr_series(cf_nc, _RIVER_ID)
        assert [r['time'] for r in cf_records] == [
            '2021-05-01T06:00:00Z',
            '2021-05-02T12:30:00Z',
        ]
        assert cf_records[0]['discharge'] == pytest.approx(410.0)
        assert math.isnan(cf_records[1]['discharge'])

    def test_corrupt_rp_cache_falls_back_to_rest_and_stat_race(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Verify corrupt RP NPZ falls back to REST and stat race skips it."""
        corrupt_dir = tmp_path / 'corrupt_rp_cache' / 'geoglows_v2'
        corrupt_dir.mkdir(parents=True)
        (corrupt_dir / 'geoglows_return_periods_v1.npz').write_bytes(b'corrupt')
        fb_sess = mock.MagicMock()
        fb_sess.get.return_value = mock_response(
            200,
            json_payload={
                'return_period_2': 110.0,
                'return_period_5': 220.0,
                'return_period_10': 330.0,
            },
        )
        with caplog.at_level(logging.WARNING, logger='openhydronet.maas'):
            fb_rp = GeoGLOWSClient(
                session=fb_sess, cache_dir=tmp_path / 'corrupt_rp_cache'
            ).fetch_return_periods(_RIVER_ID)
        assert fb_rp is not None
        assert fb_rp['return_period_2'] == pytest.approx(110.0)
        assert 'Ignoring corrupt local GEOGLOWS return-period cache' in (
            caplog.text
        )

        race_dir = tmp_path / 'race_cache'
        race_dir.mkdir()
        (race_dir / 'as_dir').mkdir()
        assert _resolve_geoglows_cache_file(race_dir, 'as_dir') is None
        with mock.patch.object(Path, 'lstat', side_effect=OSError('vanished')):
            assert _resolve_geoglows_cache_file(race_dir, 'gone.npz') is None


def test_maas_redirects_ok_statuses_and_cache_symlinks(
    tmp_path: Path,
) -> None:
    """Verify HTTP 200-only _get_bounded, disabled redirects, & symlink skip."""
    from openhydronet.maas import (  # noqa: PLC0415
        geoglows as gg_mod,
    )
    from openhydronet.maas import (  # noqa: PLC0415
        glofas as gf_mod,
    )

    for status in (204, 302, 304):
        sess = mock.MagicMock()
        sess.get.return_value = mock_response(status, json_payload={'a': 1})
        assert (
            gg_mod._get_bounded(  # noqa: SLF001
                sess,
                'https://example.com/x.json',
                timeout_s=5.0,
                as_json=True,
                max_bytes=1024,
            )
            is None
        )

    redirect_resp = requests.Response()
    redirect_resp.status_code = 302
    redirect_resp.headers['Location'] = 'https://evil.example/next'
    with GeoGLOWSClient() as gg_client, gf_mod.GloFASClient() as gf_client:
        assert gg_client.session.get_redirect_target(redirect_resp) is None
        assert gf_client.session.get_redirect_target(redirect_resp) is None

    outside = tmp_path / 'outside'
    outside.mkdir()
    real_file = outside / 'geoglows_return_periods_v1.npz'
    real_file.write_bytes(b'data')
    cache_dir = tmp_path / 'cache'
    (cache_dir / 'geoglows_v2').mkdir(parents=True)
    (cache_dir / 'geoglows_v2' / 'geoglows_return_periods_v1.npz').symlink_to(
        real_file
    )
    assert (
        _resolve_geoglows_cache_file(
            cache_dir, 'geoglows_return_periods_v1.npz'
        )
        is None
    )

    sym_parent_cache = tmp_path / 'sym_parent_cache'
    sym_parent_cache.mkdir()
    (sym_parent_cache / 'geoglows_v2').symlink_to(
        outside, target_is_directory=True
    )
    assert (
        _resolve_geoglows_cache_file(
            sym_parent_cache, 'geoglows_return_periods_v1.npz'
        )
        is None
    )


def test_maas_sqlite_series_ndarray_sorted_utc_and_cache_clear(
    tmp_path: Path,
) -> None:
    """Verify SQLite validation, dtype parity, ndarray, NaT, & cache clear."""
    import sqlite3  # noqa: PLC0415

    import openhydronet.maas as maas_pkg  # noqa: PLC0415
    from openhydronet.maas import (  # noqa: PLC0415
        fetcher as fetcher_mod,
    )
    from openhydronet.maas import (  # noqa: PLC0415
        geoglows as gg_mod,
    )

    assert set(maas_pkg.__all__) == set(maas_pkg._SYMBOL_TO_MODULE)  # noqa: SLF001

    bad_rp = tmp_path / 'bad_rp.npz'
    np.savez(
        bad_rp,
        river_id=np.array([[1, 2]]),
        return_periods=np.array([2, 5]),
        gumbel_daily=np.array([[10.0, 20.0]]),
    )
    with pytest.raises(ValueError, match='1-D river_id'):
        gg_mod._load_geoglows_rp_table(bad_rp)  # noqa: SLF001

    cache = fetcher_mod.SQLiteCache(tmp_path / 'cache.db')
    with pytest.raises(TypeError, match='cache_key must be a str'):
        cache.put(123, {'v': 1})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match='max_entries'):
        cache.put('k', {'v': 1}, max_entries=1 << 63)
    cache.put('k1', {'v': 1}, max_entries=2)
    cache.put('k2', {'v': 2}, max_entries=2)
    cache.put('k3', {'v': 3}, max_entries=2)
    assert cache.get('k1', 60.0) is None
    assert cache.get('k3', 60.0) == {'v': 3}

    journal = tmp_path / 'cache.db-journal'
    journal.write_bytes(b'')
    with mock.patch.object(
        cache, '_connect', side_effect=sqlite3.OperationalError('readonly')
    ):
        assert cache._read_row_ro_locked('k3') is None  # noqa: SLF001
    journal.unlink()
    with mock.patch.object(
        cache,
        '_connect',
        side_effect=sqlite3.OperationalError('database is locked'),
    ):
        assert cache._read_row_ro_locked('k3') is None  # noqa: SLF001

    empty_s = fetcher_mod._to_discharge_series([], [])  # noqa: SLF001
    nonempty_s = fetcher_mod._to_discharge_series(  # noqa: SLF001
        ['2025-01-01T00:00:00.123456Z'], [4.2]
    )
    assert empty_s.index.dtype == nonempty_s.index.dtype == 'datetime64[ns]'


def test_maas_ndarray_sorted_utc_and_cache_clear(tmp_path: Path) -> None:
    """Verify ndarray GloFAS inputs, index_of_sorted, NaT, & cache clear."""
    from datetime import timedelta, tzinfo  # noqa: PLC0415

    import pandas as pd  # noqa: PLC0415

    from openhydronet.maas import (  # noqa: PLC0415
        geoglows as gg_mod,
    )
    from openhydronet.maas import (  # noqa: PLC0415
        glofas as gf_mod,
    )
    from openhydronet.maas import (  # noqa: PLC0415
        networks as net_mod,
    )

    assert (
        gf_mod.compute_glofas_reanalysis_return_periods(
            {
                'daily': {
                    'time': np.array(['2025-01-01', '2025-01-02']),
                    'river_discharge': np.array([1.0, 2.0]),
                }
            },
            2025,
        )
        is None
    )

    res_2d = net_mod.index_of_sorted(np.array([], dtype=np.int64), [[1, 2]])  # type: ignore[arg-type]
    assert res_2d.shape == (1, 2)
    assert res_2d.tolist() == [[-1, -1]]
    assert int(net_mod.index_of_sorted(np.array([10, 20]), np.array(20))) == 1

    class _NullOffsetTZ(tzinfo):
        def utcoffset(self, dt: object) -> timedelta | None:
            del dt
            return None

        def dst(self, dt: object) -> timedelta | None:
            del dt
            return None

        def tzname(self, dt: object) -> str | None:
            del dt
            return None

    naive_like = datetime(2026, 4, 1, 12, 0, tzinfo=_NullOffsetTZ())
    assert ensure_utc(naive_like) == datetime(2026, 4, 1, 12, 0, tzinfo=UTC)
    with pytest.raises(ValueError, match='Cannot convert'):
        ensure_utc(pd.NaT)  # type: ignore[arg-type]

    mtime_cache = type(gg_mod._GEOGLOWS_RP_TABLE)()  # noqa: SLF001
    sample = tmp_path / 'sample.txt'
    sample.write_text('x', encoding='utf-8')
    calls = {'n': 0}

    def _loader(p: Path) -> str:
        del p
        calls['n'] += 1
        if calls['n'] == 1:
            mtime_cache.clear()
            return 'stale'
        return 'fresh'

    assert mtime_cache.get_or_load(sample, _loader) == 'stale'
    assert mtime_cache.get_or_load(sample, _loader) == 'fresh'


def test_geoglows_symlink_cache_dir_bad_coords_and_rp_periods(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify symlinked cache_dir, invalid fetch_river_id, & bad RP periods."""
    from openhydronet.maas import geoglows as gg_mod  # noqa: PLC0415

    # 1. Symlinked cache_dir (and symlinked ancestor) are rejected.
    real_cache = tmp_path / 'real_cache'
    (real_cache / 'geoglows_v2').mkdir(parents=True)
    (real_cache / 'geoglows_v2' / 'geoglows_return_periods_v1.npz').write_bytes(
        b'data'
    )
    sym_dir = tmp_path / 'sym_dir'
    sym_dir.symlink_to(real_cache, target_is_directory=True)
    assert (
        _resolve_geoglows_cache_file(sym_dir, 'geoglows_return_periods_v1.npz')
        is None
    )
    assert (
        _resolve_geoglows_cache_file(
            sym_dir / 'geoglows_v2', 'geoglows_return_periods_v1.npz'
        )
        is None
    )

    # 2. Invalid lat/lon raises ValueError before reading index or calling REST.
    net_cache = tmp_path / 'net_cache'
    net_cache.mkdir()
    (net_cache / 'geoglows_network_v1.npz').write_bytes(b'placeholder')
    sess = mock.MagicMock()
    client = GeoGLOWSClient(session=sess, cache_dir=net_cache)
    with (
        caplog.at_level(logging.WARNING, logger='openhydronet.maas'),
        pytest.raises(ValueError, match='could not convert string to float'),
    ):
        client.fetch_river_id('bad', 20.0)  # type: ignore[arg-type]
    for bad_lat, bad_lon in (
        (True, 20.0),
        (10.0, False),
        (np.True_, 20.0),
        (float('nan'), 20.0),
        (10.0, float('inf')),
        (float('-inf'), 20.0),
        (999.0, 20.0),
        (10.0, -181.0),
    ):
        with pytest.raises(ValueError, match='lat'):
            client.fetch_river_id(bad_lat, bad_lon)  # type: ignore[arg-type]
    assert 'Ignoring corrupt local GEOGLOWS snap index' not in caplog.text
    sess.get.assert_not_called()

    # 3. Malformed return_periods arrays are rejected and not cached.
    bad_cases = [
        ('len_mismatch', np.array([2, 5, 10]), np.ones((1, 5))),
        ('zero_d', np.array(2), np.ones((1, 1))),
        ('two_d', np.array([[2, 5]]), np.ones((1, 2))),
        ('bool_dtype', np.array([True, False]), np.ones((1, 2))),
        ('inf_val', np.array([2.0, np.inf]), np.ones((1, 2))),
        ('nan_val', np.array([2.0, np.nan]), np.ones((1, 2))),
        ('non_positive', np.array([-2, 0, 1]), np.ones((1, 3))),
        ('non_integral', np.array([1.5, 2.5, 5.5]), np.ones((1, 3))),
        ('huge_float', np.array([2.0, 1e16]), np.ones((1, 2))),
        (
            'huge_float32',
            np.array([2.0, 1e10], dtype=np.float32),
            np.ones((1, 2)),
        ),
    ]
    for name, periods, vals in bad_cases:
        npz_path = tmp_path / f'bad_{name}.npz'
        np.savez(
            npz_path,
            river_id=np.array([_RIVER_ID], dtype=np.int64),
            return_periods=periods,
            gumbel_daily=vals,
        )
        with pytest.raises(ValueError, match='return_periods'):
            gg_mod._load_geoglows_rp_table(npz_path)  # noqa: SLF001
        with pytest.raises(ValueError, match='return_periods'):
            gg_mod._load_geoglows_rp_table(npz_path)  # noqa: SLF001

    f16_path = tmp_path / 'ok_float16.npz'
    np.savez(
        f16_path,
        river_id=np.array([_RIVER_ID], dtype=np.int64),
        return_periods=np.array([2, 5, 10], dtype=np.float16),
        gumbel_daily=np.ones((1, 3), dtype=np.float32),
    )
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        loaded_f16 = gg_mod._load_geoglows_rp_table(f16_path)  # noqa: SLF001
    assert loaded_f16 is not None
    assert loaded_f16['return_periods'].tolist() == [2.0, 5.0, 10.0]

    # 4. fetch_return_periods treats OverflowError from local lookup as corrupt.
    ov_cache = tmp_path / 'ov_cache'
    ov_cache.mkdir()
    (ov_cache / 'geoglows_return_periods_v1.npz').write_bytes(b'data')
    ov_sess = mock.MagicMock()
    ov_sess.get.return_value = mock_response(
        200,
        json_payload={
            'return_period_2': 10.0,
            'return_period_5': 20.0,
            'return_period_10': 30.0,
        },
    )
    with mock.patch.object(
        gg_mod,
        'lookup_cached_geoglows_return_periods',
        side_effect=OverflowError('cannot convert float infinity'),
    ):
        rp = GeoGLOWSClient(
            session=ov_sess, cache_dir=ov_cache
        ).fetch_return_periods(_RIVER_ID)
    assert rp is not None
    assert rp['return_period_2'] == pytest.approx(10.0)
