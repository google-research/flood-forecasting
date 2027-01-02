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

"""Hermetic unit tests for `maas_live_status` and `maas_engine`."""

from __future__ import annotations

import ast
import inspect
import io
import json
import logging
import os
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any
from unittest import mock

import numpy as np
import pytest
import requests
from requests.structures import CaseInsensitiveDict

import frontend.config as frontend_config
from frontend import maas_engine, maas_live_status
from frontend.tests.conftest import make_symlink

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import Self


class _FakeResponse:
    """Minimal streaming HTTP response double verifying explicit closure."""

    def __init__(
        self,
        *,
        status_code: int = 200,
        json_data: Any = None,  # noqa: ANN401
        raw_bytes: bytes | None = None,
        headers: dict[str, str] | None = None,
        chunks: list[bytes] | None = None,
    ) -> None:
        self.status_code = status_code
        self.ok = 200 <= status_code < 300
        self.headers: CaseInsensitiveDict[str] = CaseInsensitiveDict(
            headers or {}
        )
        self._chunks = chunks
        if raw_bytes is not None:
            self.content = raw_bytes
        elif json_data is not None:
            self.content = json.dumps(json_data).encode('utf-8')
        else:
            self.content = b''
        self.closed = False

    def iter_content(self, chunk_size: int = 65536) -> Iterator[bytes]:
        """Yield response body chunks."""
        if self._chunks is not None:
            yield from self._chunks
            return
        for start in range(0, len(self.content), chunk_size):
            yield self.content[start : start + chunk_size]

    def close(self) -> None:
        """Mark response as closed."""
        self.closed = True


class _FakeSession:
    """Context-managed HTTP session double recording calls and cleanup."""

    def __init__(self, handler: Any) -> None:  # noqa: ANN401
        self._handler = handler
        self.calls: list[dict[str, Any]] = []
        self.closed = False

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Mark session as closed."""
        self.closed = True

    def get(self, url: str, **kwargs: Any) -> _FakeResponse:  # noqa: ANN401
        """Record a GET request and dispatch to the configured handler."""
        self.calls.append({'method': 'GET', 'url': url, **kwargs})
        return self._handler('GET', url, kwargs)

    def post(self, url: str, **kwargs: Any) -> _FakeResponse:  # noqa: ANN401
        """Record a POST request and dispatch to the configured handler."""
        self.calls.append({'method': 'POST', 'url': url, **kwargs})
        return self._handler('POST', url, kwargs)


def _make_png_bytes(
    width: int, height: int, rgba: tuple[int, int, int, int]
) -> bytes:
    """Encode a solid-color RGBA PNG of `(width, height)` into bytes."""
    image_mod = pytest.importorskip('PIL.Image')
    buf = io.BytesIO()
    with image_mod.new('RGBA', (width, height), rgba) as img:
        img.save(buf, format='PNG')
    return buf.getvalue()


@pytest.fixture(autouse=True)
def _isolate_maas_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[Path]:
    """Isolate config dirs, FloodHub key, live caches, and pooled fetcher."""
    cache_dir = tmp_path / 'maas_cache'
    net_dir = tmp_path / 'river_networks'
    cache_dir.mkdir(parents=True, exist_ok=True)
    net_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(frontend_config, 'CACHE_DIR', cache_dir)
    monkeypatch.setattr(frontend_config, 'RIVER_NETWORKS_DIR', net_dir)
    monkeypatch.setattr(
        frontend_config,
        'FLOODHUB_API_KEY_FILE',
        tmp_path / 'missing_floodhub_api_key',
    )
    monkeypatch.delenv('FLOODHUB_API_KEY', raising=False)

    maas_live_status.shutdown_live_status_executor(wait=True)
    maas_live_status.clear_live_status_cache(None)
    maas_engine.reset_maas_engine()
    yield tmp_path
    maas_live_status.shutdown_live_status_executor(wait=True)
    maas_live_status.clear_live_status_cache(None)
    maas_engine.reset_maas_engine()


def _patch_public_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub public-host validation so hermetic tests need no live DNS."""
    monkeypatch.setattr(
        maas_live_status,
        'validate_public_https_url',
        lambda url, **_kw: url,
    )


# ---------------------------------------------------------------------------
# FloodHub Live Status Tests
# ---------------------------------------------------------------------------


def _make_floodhub_handler(
    api_key: str,
    responses_created: list[_FakeResponse],
) -> Any:  # noqa: ANN401
    """Build a mock FloodHub HTTP handler testing auth, chunking, and units."""
    now = datetime.now(UTC)
    recent_iso = (now - timedelta(hours=1)).strftime('%Y-%m-%dT%H:%M:%SZ')
    older_iso = (now - timedelta(hours=30)).strftime('%Y-%m-%dT%H:%M:%SZ')
    tz_offset_start = (
        now - timedelta(minutes=30) + timedelta(hours=2)
    ).strftime('%Y-%m-%dT%H:%M:%S+02:00')
    future_start = (now + timedelta(hours=12)).strftime('%Y-%m-%dT%H:%M:%SZ')

    def handler(
        _method: str, url: str, kwargs: dict[str, Any]
    ) -> _FakeResponse:
        assert kwargs['headers'] == {'X-Goog-Api-Key': api_key}
        assert kwargs['allow_redirects'] is False
        assert kwargs['stream'] is True
        params = kwargs['params']
        assert all(k != 'key' for k, _ in params)

        if url.endswith('gauges:queryGaugeForecasts'):
            gids = [v for k, v in params if k == 'gaugeIds']
            assert len(gids) <= 40
            forecasts: dict[str, Any] = {}
            for gid in gids:
                if gid == 'hybas_cfs':
                    forecasts[gid] = {
                        'forecasts': [
                            {
                                'issuedTime': recent_iso,
                                'forecastRanges': [
                                    {
                                        'forecastStartTime': tz_offset_start,
                                        'value': 1000.0,
                                    },
                                    {
                                        'forecastStartTime': future_start,
                                        'value': 5000.0,
                                    },
                                ],
                            },
                            {
                                'issuedTime': older_iso,
                                'forecastRanges': [
                                    {
                                        'forecastStartTime': recent_iso,
                                        'value': 10.0,
                                    },
                                ],
                            },
                        ]
                    }
                elif gid == 'hybas_stage_m':
                    forecasts[gid] = {
                        'forecasts': [
                            {
                                'issuedTime': recent_iso,
                                'forecastRanges': [
                                    {
                                        'forecastStartTime': recent_iso,
                                        'value': 5.0,
                                    }
                                ],
                            }
                        ]
                    }
                elif gid == 'hybas_stage_ft':
                    forecasts[gid] = {
                        'forecasts': [
                            {
                                'issuedTime': recent_iso,
                                'forecastRanges': [
                                    {
                                        'forecastStartTime': recent_iso,
                                        'value': 20.0,
                                    }
                                ],
                            }
                        ]
                    }
            resp = _FakeResponse(json_data={'forecasts': forecasts})
        else:
            names = [v for k, v in params if k == 'names']
            assert len(names) <= 40
            models = [
                {
                    'gaugeId': 'hybas_cfs',
                    'gaugeValueUnit': 'CUBIC_FEET_PER_SECOND',
                    'thresholds': {
                        'warningLevel': 500.0,
                        'dangerLevel': 1500.0,
                        'extremeDangerLevel': 3000.0,
                    },
                },
                {
                    'gaugeId': 'hybas_stage_m',
                    'gaugeValueUnit': 'METERS',
                    'thresholds': {
                        'warningLevel': 4.0,
                        'dangerLevel': 6.0,
                        'extremeDangerLevel': 8.0,
                    },
                },
                {
                    'gaugeId': 'hybas_stage_ft',
                    'gaugeValueUnit': 'FEET',
                    'thresholds': {
                        'warningLevel': 15.0,
                        'dangerLevel': 25.0,
                        'extremeDangerLevel': 35.0,
                    },
                },
            ]
            resp = _FakeResponse(json_data={'gaugeModels': models})
        responses_created.append(resp)
        return resp

    return handler


@pytest.mark.unit
def test_floodhub_header_auth_chunking_units_and_gauge_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify header-only auth, <=40 chunking, CFS/stage units, & ID guard."""
    api_key = 'fh-unit-test-key'
    monkeypatch.setenv('FLOODHUB_API_KEY', api_key)
    _patch_public_dns(monkeypatch)

    responses_created: list[_FakeResponse] = []
    fake_sess = _FakeSession(_make_floodhub_handler(api_key, responses_created))
    monkeypatch.setattr(
        maas_live_status,
        'build_http_session',
        lambda **_kw: fake_sess,
    )

    # 83 valid gauges + 2 invalid injection gauges -> 3 chunks (40, 40, 3).
    valid_gids = [
        'hybas_cfs',
        'hybas_stage_m',
        'hybas_stage_ft',
        *[f'hybas_{i}' for i in range(80)],
    ]
    bad_gids = ['hybas_1/../admin', 'hybas_2?key=leak']
    maas_live_status._fetch_floodhub_batch_worker(valid_gids + bad_gids)  # noqa: SLF001

    assert fake_sess.closed is True
    assert len(responses_created) == 6
    assert all(r.closed for r in responses_created)
    sent_gids: list[str] = []
    for call in fake_sess.calls:
        for key, value in call['params']:
            if key == 'gaugeIds':
                sent_gids.append(value)
    assert len(sent_gids) == 83
    assert all(bad not in sent_gids for bad in bad_gids)

    # CFS gauge converted to m^3/s (~28.32 vs ~14.16 2-yr), not raw 1000.
    cfs_entry = maas_live_status._STATE.live_status['floodhub']['hybas_cfs']  # noqa: SLF001
    assert cfs_entry['current_flow_m3s'] == pytest.approx(28.32, abs=0.05)
    assert cfs_entry['return_period_2yr'] == pytest.approx(14.16, abs=0.05)
    assert cfs_entry['exceedance_rank'] == 1

    # Stage-only METERS and FEET gauges must NOT set discharge or styling score.
    stage_m = maas_live_status._STATE.live_status['floodhub']['hybas_stage_m']  # noqa: SLF001
    assert stage_m['exceedance_rank'] == 1
    assert stage_m['current_flow_m3s'] is None
    assert stage_m['return_period_2yr'] is None
    assert stage_m['flow_percentile'] is None

    stage_ft = maas_live_status._STATE.live_status['floodhub']['hybas_stage_ft']  # noqa: SLF001
    assert stage_ft['exceedance_rank'] == 1
    assert stage_ft['current_flow_m3s'] is None
    assert stage_ft['return_period_2yr'] is None
    assert stage_ft['flow_percentile'] is None

    # Gauges absent from upstream response are negative-cached (not pending).
    missing_feat = {
        'type': 'Feature',
        'properties': {
            'has_forecast': True,
            'gauge_id': 'hybas_0',
            'upstream_area_km2': 500.0,
        },
    }
    colored, pending = maas_live_status.enrich_network_features_live(
        'floodhub', [missing_feat], trigger_fetch=False
    )
    assert (colored, pending) == (0, 0)


@pytest.mark.unit
def test_floodhub_unset_key_never_sets_pending_or_spawns_workers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unset FLOODHUB_API_KEY must not mark features pending or spin-loop."""
    submit_mock = mock.MagicMock()
    monkeypatch.setattr(maas_live_status, '_submit_worker_locked', submit_mock)

    feats = [
        {
            'type': 'Feature',
            'properties': {
                'has_forecast': True,
                'gauge_id': 'hybas_1120001234',
                'upstream_area_km2': 1200.0,
            },
        }
    ]
    colored, pending = maas_live_status.enrich_network_features_live(
        'floodhub', feats, trigger_fetch=True
    )
    assert (colored, pending) == (0, 0)
    submit_mock.assert_not_called()
    assert maas_live_status._STATE.executor is None  # noqa: SLF001


@pytest.mark.unit
def test_floodhub_rejects_bad_gauge_id_in_enrich_and_scrubs_secrets_in_logs(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Reject bad gauge IDs in enrichment and scrub API keys from error logs."""
    api_key = 'AIzaSyTestFakeKey+123/XYZ'
    monkeypatch.setenv('FLOODHUB_API_KEY', api_key)
    _patch_public_dns(monkeypatch)

    bad_feat = {
        'type': 'Feature',
        'properties': {
            'has_forecast': True,
            'gauge_id': 'hybas_123/../evil',
            'upstream_area_km2': 250.0,
        },
    }
    colored, pending = maas_live_status.enrich_network_features_live(
        'floodhub', [bad_feat], trigger_fetch=False
    )
    assert (colored, pending) == (0, 0)

    def failing_handler(
        _method: str, _url: str, _kwargs: dict[str, Any]
    ) -> _FakeResponse:
        raise requests.ConnectionError(
            f'Upstream failure echoing {api_key} and '
            'AIzaSyTestFakeKey%2B123%2FXYZ'
        )

    monkeypatch.setattr(
        maas_live_status,
        'build_http_session',
        lambda **_kw: _FakeSession(failing_handler),
    )

    with caplog.at_level(logging.WARNING, logger=maas_live_status.__name__):
        maas_live_status._fetch_floodhub_batch_worker(['hybas_999'])  # noqa: SLF001

    assert api_key not in caplog.text
    assert 'AIzaSyTestFakeKey%2B123%2FXYZ' not in caplog.text
    assert '***' in caplog.text
    assert maas_live_status._STATE.backoff_until['floodhub'] > time.monotonic()  # noqa: SLF001


@pytest.mark.unit
def test_ssrf_private_url_rejected_before_http_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Private/non-HTTPS upstream URLs are blocked before opening sessions."""
    monkeypatch.setenv('FLOODHUB_API_KEY', 'valid-test-key')
    monkeypatch.setattr(
        maas_live_status,
        '_FLOODHUB_BASE_URL',
        'http://127.0.0.1:8080/v1',
    )
    session_factory = mock.MagicMock()
    monkeypatch.setattr(maas_live_status, 'build_http_session', session_factory)

    maas_live_status._fetch_floodhub_batch_worker(['hybas_101'])  # noqa: SLF001
    session_factory.assert_not_called()
    assert maas_live_status._STATE.backoff_until['floodhub'] > time.monotonic()  # noqa: SLF001


# ---------------------------------------------------------------------------
# GloFAS OWS RGB Decoding, PNG Bomb Guard & Polyline Sampling Tests
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_glofas_ows_rgb_decoding_no_yellow_false_positive() -> None:
    """Explicit yellow/red/purple thresholds ignore black/grey/blue/white."""
    # Isolated pixels spaced apart so 3x3 dilation halos do not overlap.
    rgba = np.zeros((15, 15, 4), dtype=np.uint8)
    # Non-flood opaque artifacts that previously triggered the catch-all yellow:
    rgba[1, 1] = (0, 0, 0, 255)  # black border
    rgba[1, 5] = (128, 128, 128, 255)  # grey label
    rgba[1, 9] = (20, 90, 220, 255)  # blue river
    rgba[1, 13] = (255, 255, 255, 255)  # white background
    rgba[5, 1] = (255, 255, 0, 10)  # transparent yellow (alpha <= 30)
    # True flood pixels:
    rgba[9, 2] = (255, 220, 20, 255)  # yellow -> rank 1
    rgba[9, 7] = (230, 50, 40, 255)  # red -> rank 2
    rgba[9, 12] = (160, 40, 200, 255)  # purple -> rank 3

    rank_grid = maas_live_status._decode_glofas_ows_rank_grid(rgba)  # noqa: SLF001
    assert rank_grid[1, 1] == 0
    assert rank_grid[1, 5] == 0
    assert rank_grid[1, 9] == 0
    assert rank_grid[1, 13] == 0
    assert rank_grid[5, 1] == 0

    # Flood cells and their 3x3 dilated neighbors carry expected ranks.
    assert rank_grid[9, 2] == 1
    assert rank_grid[8, 1] == 1
    assert rank_grid[9, 7] == 2
    assert rank_grid[10, 8] == 2
    assert rank_grid[9, 12] == 3
    assert rank_grid[8, 13] == 3


@pytest.mark.unit
def test_glofas_ows_rejects_wrong_dimension_png_before_convert(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Wrong-dimension / bomb PNGs reach Image.open and fail BEFORE convert."""
    image_mod = pytest.importorskip('PIL.Image')
    _patch_public_dns(monkeypatch)
    bad_png = _make_png_bytes(64, 64, (255, 220, 0, 255))
    resp = _FakeResponse(
        raw_bytes=bad_png,
        headers={'Content-Type': 'Image/PNG; charset=binary'},
    )
    fake_sess = _FakeSession(lambda *_a: resp)
    monkeypatch.setattr(
        maas_live_status, 'build_http_session', lambda **_kw: fake_sess
    )

    open_spy = mock.MagicMock(wraps=image_mod.open)
    convert_spy = mock.MagicMock(side_effect=AssertionError('must not decode'))
    monkeypatch.setattr(image_mod, 'open', open_spy)
    monkeypatch.setattr(image_mod.Image, 'convert', convert_spy)

    with caplog.at_level(logging.WARNING, logger=maas_live_status.__name__):
        maas_live_status._fetch_glofas_ows_grid_worker()  # noqa: SLF001

    open_spy.assert_called_once()
    assert open_spy.call_args.kwargs['formats'] == ('PNG',)
    convert_spy.assert_not_called()
    assert 'Unexpected GloFAS OWS tile size' in caplog.text
    assert resp.closed is True
    assert fake_sess.closed is True
    assert maas_live_status.get_glofas_ows_grid() is None
    assert maas_live_status._STATE.backoff_until['glofas'] > time.monotonic()  # noqa: SLF001


@pytest.mark.unit
def test_glofas_ows_rejects_invalid_content_type(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Non-PNG OWS responses (e.g. XML errors) fail before invoking PIL."""
    image_mod = pytest.importorskip('PIL.Image')
    _patch_public_dns(monkeypatch)
    resp = _FakeResponse(
        raw_bytes=b'<ServiceExceptionReport/>',
        headers={'Content-Type': 'text/xml; charset=utf-8'},
    )
    fake_sess = _FakeSession(lambda *_a: resp)
    monkeypatch.setattr(
        maas_live_status, 'build_http_session', lambda **_kw: fake_sess
    )

    open_spy = mock.MagicMock(side_effect=AssertionError('must not open'))
    monkeypatch.setattr(image_mod, 'open', open_spy)

    with caplog.at_level(logging.WARNING, logger=maas_live_status.__name__):
        maas_live_status._fetch_glofas_ows_grid_worker()  # noqa: SLF001

    open_spy.assert_not_called()
    assert 'unexpected content-type' in caplog.text.lower()
    assert resp.closed is True
    assert fake_sess.closed is True
    assert maas_live_status.get_glofas_ows_grid() is None
    assert maas_live_status._STATE.backoff_until['glofas'] > time.monotonic()  # noqa: SLF001

    # Case-insensitive lookup works on plain dicts too (not only CIDict).
    assert (
        maas_live_status._header_value(  # noqa: SLF001
            {'Content-Type': 'Image/PNG'}, 'content-type'
        )
        == 'Image/PNG'
    )


@pytest.mark.unit
def test_maas_live_status_pil_optional_lazy_import(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """`maas_live_status` has no top-level PIL import & degrades cleanly."""
    source_path = Path(maas_live_status.__file__)
    tree = ast.parse(source_path.read_text(encoding='utf-8'))
    top_level_imports: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_level_imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_level_imports.append(node.module)
    assert all(
        mod != 'PIL' and not mod.startswith('PIL.') for mod in top_level_imports
    )

    _patch_public_dns(monkeypatch)
    monkeypatch.setitem(sys.modules, 'PIL', None)
    monkeypatch.setitem(sys.modules, 'PIL.Image', None)
    fake_sess = _FakeSession(
        lambda *_a: (_ for _ in ()).throw(AssertionError('must not fetch'))
    )
    monkeypatch.setattr(
        maas_live_status, 'build_http_session', lambda **_kw: fake_sess
    )

    with caplog.at_level(logging.WARNING, logger=maas_live_status.__name__):
        tile = maas_live_status._fetch_glofas_ows_tile(  # noqa: SLF001
            fake_sess,  # type: ignore[arg-type]
            'https://ows.example.test/wms',
            '-60,-180,75,0',
            (3600, 2700),
        )
        assert tile is None
        maas_live_status._fetch_glofas_ows_grid_worker()  # noqa: SLF001

    assert 'Pillow is not installed' in caplog.text
    assert maas_live_status.get_glofas_ows_grid() is None
    assert maas_live_status._STATE.backoff_until['glofas'] > time.monotonic()  # noqa: SLF001


@pytest.mark.unit
def test_sample_glofas_ows_polyline_floor_bounds_nan_and_multiline() -> None:
    """Verify `math.floor`, `grid.shape`, NaN guard, & MultiLineString."""
    # Small grid (10x20) proves bounds use grid.shape, not (2700, 7200).
    small_grid = np.zeros((10, 20), dtype=np.uint8)
    small_grid[0, 0] = 3
    small_grid[2, 4] = 2

    # lat=75.02 -> (75.0 - 75.02)/0.05 = -0.4; math.floor -> -1 (out of bounds),
    # whereas int(-0.4) == 0 would falsely hit small_grid[0, 0] == 3!
    assert (
        maas_live_status.sample_glofas_ows_polyline(
            [[-179.98, 75.02]], small_grid
        )
        == 0
    )
    assert (
        maas_live_status.sample_glofas_ows_polyline(
            [[-180.02, 74.98]], small_grid
        )
        == 0
    )
    # Out-of-bounds for small_grid (row 100, col 100) must not raise IndexError.
    assert (
        maas_live_status.sample_glofas_ows_polyline(
            [[-175.0, 70.0]], small_grid
        )
        == 0
    )
    # Non-finite coordinates are safely ignored.
    assert (
        maas_live_status.sample_glofas_ows_polyline(
            [[float('nan'), 74.98], [float('inf'), float('-inf')]], small_grid
        )
        == 0
    )
    # MultiLineString samples all parts and finds cell (2, 4) -> rank 2.
    lon_col4 = -180.0 + 4.5 * 0.05
    lat_row2 = 75.0 - 2.5 * 0.05
    multiline = [
        [[-175.0, 70.0], [-174.0, 69.0]],
        [[float('nan'), 74.0], [lon_col4, lat_row2]],
    ]
    assert (
        maas_live_status.sample_glofas_ows_polyline(multiline, small_grid) == 2
    )

    # GloFAS enrichment sets honest flow_percentile=None (no fabricated number).
    maas_live_status._STATE.glofas_ows_grid = small_grid  # noqa: SLF001
    maas_live_status._STATE.glofas_ows_ts = time.time()  # noqa: SLF001
    feat = {
        'type': 'Feature',
        'geometry': {
            'type': 'LineString',
            'coordinates': [[lon_col4, lat_row2], [lon_col4, lat_row2]],
        },
        'properties': {'upstream_area_km2': 1000.0},
    }
    colored, pending = maas_live_status.enrich_network_features_live(
        'glofas', [feat], trigger_fetch=False
    )
    assert (colored, pending) == (1, 0)
    assert feat['properties']['exceedance_rank'] == 2
    assert feat['properties']['flow_percentile'] is None


# ---------------------------------------------------------------------------
# GEOGLOWS Live Status, Return Periods & ArcGIS Pagination/Error Tests
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_geoglows_rp_lookup_empty_dir_fallback_and_rank_alignment(
    tmp_path: Path,
) -> None:
    """Empty RIVER_NETWORKS_DIR falls back to CACHE_DIR; 50-yr != 100-yr."""
    # Create an EMPTY river_networks/geoglows_v2 dir; file lives in CACHE_DIR.
    (frontend_config.RIVER_NETWORKS_DIR / 'geoglows_v2').mkdir(
        parents=True, exist_ok=True
    )
    rp_file = (
        frontend_config.CACHE_DIR
        / 'geoglows_v2'
        / 'geoglows_return_periods_v1.npz'
    )
    rp_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        rp_file,
        river_id=np.array([760069805], dtype=np.int64),
        return_periods=np.array([2, 5, 10, 20, 25, 50, 100], dtype=np.int32),
        gumbel_daily=np.array(
            [[100.0, 200.0, 300.0, 400.0, 450.0, 600.0, 900.0]],
            dtype=np.float32,
        ),
    )

    found = maas_live_status._find_geoglows_rp_file()  # noqa: SLF001
    assert found == rp_file
    assert tmp_path in found.parents

    # Verify rank alignment: 50-yr stays rank 3 (20-yr+ extreme), 100-yr -> 4.
    e2 = maas_live_status._geoglows_entry_from_attrs(760069805, 50.0, 2, found)  # noqa: SLF001
    e5 = maas_live_status._geoglows_entry_from_attrs(760069805, 50.0, 5, found)  # noqa: SLF001
    e50 = maas_live_status._geoglows_entry_from_attrs(  # noqa: SLF001
        760069805, 50.0, 50, found
    )
    e100 = maas_live_status._geoglows_entry_from_attrs(  # noqa: SLF001
        760069805, 50.0, 100, found
    )
    assert e2['exceedance_rank'] == 1
    assert e5['exceedance_rank'] == 2
    assert e50['exceedance_rank'] == 3
    assert e100['exceedance_rank'] == 4
    assert e2['return_period_2yr'] == pytest.approx(100.0)


@pytest.mark.unit
def test_arcgis_pagination_and_http200_error_handling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ArcGIS paginates on exceededTransferLimit and fails on HTTP-200 error."""
    _patch_public_dns(monkeypatch)
    pages = [
        {
            'features': [
                {
                    'attributes': {
                        'comid': 760000001,
                        'meanflow': 12.5,
                        'returnperiod': 2,
                    }
                },
            ],
            'exceededTransferLimit': True,
        },
        {
            'features': [
                {
                    'attributes': {
                        'comid': 760000002,
                        'meanflow': 45.0,
                        'returnperiod': 50,
                    }
                },
            ],
            'exceededTransferLimit': False,
        },
    ]
    call_idx = {'n': 0}

    def paginated_handler(
        _method: str, _url: str, kwargs: dict[str, Any]
    ) -> _FakeResponse:
        idx = call_idx['n']
        call_idx['n'] += 1
        data = kwargs['data']
        if idx == 0:
            assert 'resultOffset' not in data
        else:
            assert data['resultOffset'] == '1'
        return _FakeResponse(json_data=pages[idx])

    with _FakeSession(paginated_handler) as sess:
        updates = maas_live_status._query_arcgis_geoglows(  # noqa: SLF001
            sess,  # type: ignore[arg-type]
            'https://livefeeds3.arcgis.com/query',
            'returnperiod >= 2',
            None,
            timeout=5.0,
        )
    assert set(updates) == {'760000001', '760000002'}
    assert updates['760000002']['exceedance_rank'] == 3

    # HTTP 200 payload with `error` triggers failure + provider outage backoff.
    def error_handler(
        _method: str, _url: str, _kwargs: dict[str, Any]
    ) -> _FakeResponse:
        return _FakeResponse(
            status_code=200,
            json_data={'error': {'code': 500, 'message': 'ArcGIS overload'}},
        )

    monkeypatch.setattr(
        maas_live_status,
        'build_http_session',
        lambda **_kw: _FakeSession(error_handler),
    )
    maas_live_status._fetch_geoglows_batch_worker([760000001])  # noqa: SLF001
    assert maas_live_status._STATE.backoff_until['geoglows'] > time.monotonic()  # noqa: SLF001


# ---------------------------------------------------------------------------
# Metrics Monotonicity, NaN Handling, Caching, Recovery & Lifecycle Tests
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_compute_live_flow_metrics_monotonicity_and_nan_safety() -> None:
    """Guard q20 fallback monotonicity and preserve NaN/inf flow as None."""
    # Rank inversion regression: q2=10, q5=40, q20=0, q=30 MUST be rank 1.
    metrics = maas_live_status.compute_live_flow_metrics(
        30.0, q2=10.0, q5=40.0, q20=0.0
    )
    assert metrics['exceedance_rank'] == 1
    assert metrics['current_flow_m3s'] == 30.0

    # NaN / inf flows must never become 0.0 m^3/s.
    nan_metrics = maas_live_status.compute_live_flow_metrics(
        float('nan'), q2=10.0, q5=40.0, min_rank=2
    )
    assert nan_metrics['current_flow_m3s'] is None
    assert nan_metrics['flow_percentile'] is None
    assert nan_metrics['exceedance_rank'] == 2
    assert nan_metrics['return_period_2yr'] == 10.0

    inf_metrics = maas_live_status.compute_live_flow_metrics(
        float('inf'), q2=10.0
    )
    assert inf_metrics['current_flow_m3s'] is None
    assert inf_metrics['flow_percentile'] is None


@pytest.mark.unit
def test_atomic_disk_caches_and_corrupt_recovery(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify atomic JSON/NPZ persistence, strict RFC 8259, & recovery."""
    # 1. Atomic JSON save + reload roundtrip.
    now_ts = time.time()
    maas_live_status._STATE.live_status['geoglows']['760069805'] = {  # noqa: SLF001
        'flow_percentile': 95.0,
        'exceedance_rank': 2,
        'current_flow_m3s': 210.0,
        'return_period_2yr': 100.0,
        'ts': now_ts,
    }
    maas_live_status._maybe_save_disk_cache(force=True)  # noqa: SLF001
    json_path = maas_live_status._disk_cache_path()  # noqa: SLF001
    assert json_path.is_file()

    # Force reload from disk.
    maas_live_status._STATE.live_status['geoglows'].clear()  # noqa: SLF001
    maas_live_status._STATE.disk_loaded_dir = None  # noqa: SLF001
    assert maas_live_status.get_active_flood_keys('geoglows') == {'760069805'}

    # 2. Corrupt JSON + corrupt NPZ recover cleanly with warnings (no raise).
    json_path.write_text('{not-valid-json', encoding='utf-8')
    ows_path = maas_live_status._glofas_ows_cache_path()  # noqa: SLF001
    ows_path.write_bytes(b'corrupt-not-a-zip-file')
    maas_live_status._STATE.live_status['geoglows'].clear()  # noqa: SLF001
    maas_live_status._STATE.glofas_ows_grid = None  # noqa: SLF001
    maas_live_status._STATE.disk_loaded_dir = None  # noqa: SLF001

    with caplog.at_level(logging.WARNING, logger=maas_live_status.__name__):
        assert maas_live_status.get_active_flood_keys('geoglows') == set()
        assert maas_live_status.get_glofas_ows_grid() is None
    assert 'corrupt' in caplog.text.lower()

    # 3. Non-RFC-8259 NaN / Infinity in JSON disk cache is rejected cleanly.
    json_path.write_text(
        '{"geoglows": {"760069805": {"exceedance_rank": 2, '
        '"current_flow_m3s": NaN, "ts": ' + str(time.time()) + '}}}',
        encoding='utf-8',
    )
    maas_live_status._STATE.live_status['geoglows'].clear()  # noqa: SLF001
    maas_live_status._STATE.disk_loaded_dir = None  # noqa: SLF001
    assert maas_live_status.get_active_flood_keys('geoglows') == set()

    # 4. Plain .npy file (not an NpzFile) is rejected cleanly before `with`.
    npy_buf = io.BytesIO()
    np.save(npy_buf, np.zeros((4, 4), dtype=np.uint8), allow_pickle=False)
    ows_path.write_bytes(npy_buf.getvalue())
    maas_live_status._STATE.disk_loaded_dir = None  # noqa: SLF001
    assert maas_live_status.get_glofas_ows_grid() is None

    # 5. Wrong-shape NPZ cache is rejected cleanly.
    np.savez_compressed(
        ows_path,
        rank_grid=np.zeros((10, 10), dtype=np.uint8),
        ts=np.array([time.time()], dtype=np.float64),
    )
    maas_live_status._STATE.disk_loaded_dir = None  # noqa: SLF001
    assert maas_live_status.get_glofas_ows_grid() is None


@pytest.mark.unit
def test_json_disk_cache_rejects_symlink(tmp_path: Path) -> None:
    """Symlinked JSON live status cache is refused cleanly."""
    outside = tmp_path / 'outside.json'
    outside.write_text(
        json.dumps(
            {
                'geoglows': {
                    '760069805': {'exceedance_rank': 2, 'ts': time.time()}
                }
            }
        ),
        encoding='utf-8',
    )
    json_path = maas_live_status._disk_cache_path()  # noqa: SLF001
    make_symlink(json_path, outside)
    maas_live_status._STATE.disk_loaded_dir = None  # noqa: SLF001
    assert maas_live_status.get_active_flood_keys('geoglows') == set()


@pytest.mark.unit
def test_clear_cache_generation_guard_validation_and_refresh_ts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Clear validates model, blocks stale workers, & resets refresh time."""
    maas_live_status._STATE.live_status['geoglows']['760069805'] = {  # noqa: SLF001
        'exceedance_rank': 1,
        'ts': time.time(),
    }
    with pytest.raises(ValueError, match='Unknown live-status model'):
        maas_live_status.clear_live_status_cache('not_a_model')
    # Invalid model must not wipe valid caches.
    assert '760069805' in maas_live_status._STATE.live_status['geoglows']  # noqa: SLF001

    stale_gen = maas_live_status._STATE.generation['geoglows']  # noqa: SLF001
    load_spy = mock.MagicMock()
    monkeypatch.setattr(maas_live_status, '_ensure_disk_cache_loaded', load_spy)
    maas_live_status.clear_live_status_cache(None)
    # Full clear skips disk loading and does NOT stamp a fresh refresh time.
    load_spy.assert_not_called()
    assert maas_live_status.get_last_refresh_iso('geoglows') is None
    assert maas_live_status.get_last_refresh_iso('floodhub') is None
    assert maas_live_status.get_last_refresh_iso('glofas') is None

    # Stale pre-clear worker cannot commit back into cleared state.
    committed = maas_live_status._commit_provider_batch(  # noqa: SLF001
        'geoglows',
        stale_gen,
        {'760069805': {'exceedance_rank': 3, 'ts': time.time()}},
    )
    assert committed is False
    assert maas_live_status._STATE.live_status['geoglows'] == {}  # noqa: SLF001


@pytest.mark.unit
def test_expired_entry_eviction_backoff_and_executor_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify expired eviction, outage backoff suppression, & lazy shutdown."""
    old_ts = time.time() - maas_live_status._LIVE_TTL_S - 60.0  # noqa: SLF001
    for i in range(60):
        maas_live_status._STATE.live_status['geoglows'][str(760000000 + i)] = {  # noqa: SLF001
            'exceedance_rank': 1,
            'ts': old_ts,
        }
    assert maas_live_status.get_active_flood_keys('geoglows') == set()
    # Expired entries must actually be purged from memory.
    assert maas_live_status._STATE.live_status['geoglows'] == {}  # noqa: SLF001

    # Outage backoff suppresses pending flag & new dispatches.
    maas_live_status._STATE.backoff_until['geoglows'] = time.monotonic() + 60.0  # noqa: SLF001
    submit_spy = mock.MagicMock()
    with monkeypatch.context() as mp:
        mp.setattr(maas_live_status, '_submit_worker_locked', submit_spy)
        feat = {
            'type': 'Feature',
            'properties': {'river_id': 760069805, 'upstream_area_km2': 500.0},
        }
        colored, pending = maas_live_status.enrich_network_features_live(
            'geoglows', [feat], trigger_fetch=True
        )
    assert (colored, pending) == (0, 0)
    submit_spy.assert_not_called()

    # Lazy executor logs scrubbed worker exceptions and shuts down cleanly.
    api_key = 'AIzaSyWorkerCrashFake+99/AB'
    monkeypatch.setenv('FLOODHUB_API_KEY', api_key)

    def boom() -> None:
        raise RuntimeError(
            f'simulated worker crash key={api_key} '
            'https://example.test/v1?api_key=leak456&ok=1'
        )

    with caplog.at_level(logging.ERROR, logger=maas_live_status.__name__):
        with maas_live_status._STATE.lock:  # noqa: SLF001
            fut = maas_live_status._submit_worker_locked(boom)  # noqa: SLF001
        with pytest.raises(RuntimeError, match='simulated worker crash'):
            fut.result(timeout=5.0)
        maas_live_status.shutdown_live_status_executor(wait=True)

    assert maas_live_status._STATE.executor is None  # noqa: SLF001
    assert 'Live status background worker failed.' in caplog.text
    assert api_key not in caplog.text
    assert 'leak456' not in caplog.text
    assert '***' in caplog.text


@pytest.mark.unit
def test_deadline_response_aborts_slow_stream() -> None:
    """Monotonic wall-clock deadline aborts slow streaming responses."""
    resp = _FakeResponse(chunks=[b'{"a":', b'1}'])
    expired_deadline = time.monotonic() - 1.0
    with pytest.raises(TimeoutError, match='deadline exceeded'):
        maas_live_status._read_bounded_json_with_deadline(  # noqa: SLF001
            resp,  # type: ignore[arg-type]
            deadline=expired_deadline,
        )


# ---------------------------------------------------------------------------
# `frontend.maas_engine` Tests
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_maas_engine_lazy_key_loader_and_file_hardening(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify lazy key loading, symlink/FIFO/size guards, & no frozen export."""
    assert not hasattr(maas_engine, 'DEFAULT_FLOODHUB_KEY')
    assert 'DEFAULT_FLOODHUB_KEY' not in maas_engine.__all__

    # Missing env & missing file -> empty string.
    assert maas_engine.load_default_floodhub_key() == ''

    # Regular key file loaded lazily.
    key_file = tmp_path / 'fh_key'
    key_file.write_text('file-key-123\n', encoding='utf-8')
    monkeypatch.setattr(frontend_config, 'FLOODHUB_API_KEY_FILE', key_file)
    assert maas_engine.load_default_floodhub_key() == 'file-key-123'

    # Env var overrides key file lazily without reload; spaces are stripped.
    monkeypatch.setenv('FLOODHUB_API_KEY', '  env-key-456  ')
    assert maas_engine.load_default_floodhub_key() == 'env-key-456'

    # Invalid control chars (embedded or trailing newline) are rejected and do
    # NOT silently fall back to the key file.
    for bad_env in ('bad\nkey', 'trailing-newline\n', '\n', '\t'):
        monkeypatch.setenv('FLOODHUB_API_KEY', bad_env)
        assert maas_engine.load_default_floodhub_key() == ''
    monkeypatch.delenv('FLOODHUB_API_KEY', raising=False)

    # Oversized key file (> 4 KiB) is rejected safely.
    big_file = tmp_path / 'big_key'
    big_file.write_text('A' * 5000, encoding='utf-8')
    monkeypatch.setattr(frontend_config, 'FLOODHUB_API_KEY_FILE', big_file)
    assert maas_engine.load_default_floodhub_key() == ''

    # FIFO (named pipe) is refused immediately without blocking on POSIX.
    if sys.platform != 'win32' and hasattr(os, 'mkfifo'):
        fifo_path = tmp_path / 'fifo_key'
        os.mkfifo(fifo_path)
        monkeypatch.setattr(frontend_config, 'FLOODHUB_API_KEY_FILE', fifo_path)
        assert maas_engine.load_default_floodhub_key() == ''


@pytest.mark.unit
def test_maas_engine_key_file_rejects_symlink(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Symlinked FloodHub key file is refused safely."""
    key_file = tmp_path / 'fh_key'
    key_file.write_text('file-key-123\n', encoding='utf-8')
    link_file = tmp_path / 'sym_key'
    make_symlink(link_file, key_file)
    monkeypatch.setattr(frontend_config, 'FLOODHUB_API_KEY_FILE', link_file)
    assert maas_engine.load_default_floodhub_key() == ''


@pytest.mark.unit
def test_maas_engine_pooled_fetcher_and_viewer_deferred_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pooled fetcher & viewer reuse, replace on close/rotate, defer close."""
    f1 = maas_engine.get_maas_fetcher()
    f2 = maas_engine.get_maas_fetcher()
    assert f1 is f2

    v1 = maas_engine.get_maas_viewer()
    v2 = maas_engine.get_maas_viewer()
    assert v1 is v2
    assert v1.fetcher is f1

    # Rotating config retires f1/v1 WITHOUT closing them mid-flight.
    with (
        mock.patch.object(f1, 'close', wraps=f1.close) as close_f1,
        mock.patch.object(v1, 'close', wraps=v1.close) as close_v1,
    ):
        monkeypatch.setenv('FLOODHUB_API_KEY', 'rotated-key-789')
        f3 = maas_engine.get_maas_fetcher()
        v3 = maas_engine.get_maas_viewer()
        assert f3 is not f1
        assert v3 is not v1
        assert v3.fetcher is f3
        close_f1.assert_not_called()
        close_v1.assert_not_called()

        # Externally closing active fetcher forces fresh open replacement.
        f3.close()
        f4 = maas_engine.get_maas_fetcher()
        v4 = maas_engine.get_maas_viewer()
        assert f4 is not f3
        assert v4 is not v3
        assert v4.fetcher is f4

        with (
            mock.patch.object(f4, 'close', wraps=f4.close) as close_f4,
            mock.patch.object(v4, 'close', wraps=v4.close) as close_v4,
        ):
            maas_engine.reset_maas_engine()
            close_f1.assert_called_once()
            close_v1.assert_called_once()
            close_f4.assert_called_once()
            close_v4.assert_called_once()

    assert maas_engine._STATE.fetcher is None  # noqa: SLF001
    assert maas_engine._STATE.viewer is None  # noqa: SLF001


@pytest.mark.unit
def test_maas_engine_unavailable_floodhub_reason_and_linkno_normalization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify missing-key reason, `as_linkno` normalization, & clean API."""
    # Missing API key returns complete unavailable payload with `reason`.
    unavail = maas_engine.fetch_floodhub_forecast('hybas_12345')
    assert unavail['available'] is False
    assert unavail['status'] == 'unavailable'
    assert unavail['reason'] == 'FLOODHUB_API_KEY is not configured'
    assert unavail['data'] == []

    # Dead `mean_flow` parameter removed from `fetch_geoglows_return_periods`.
    sig = inspect.signature(maas_engine.fetch_geoglows_return_periods)
    assert 'mean_flow' not in sig.parameters

    # `as_linkno` normalizes valid 9-digit strings and drops non-LINKNO IDs.
    fake_viewer = mock.MagicMock()
    fake_viewer.render_watershed_polygon.return_value = {'type': 'Feature'}
    fake_viewer.render_forecast_view.return_value = {'models': {}}
    monkeypatch.setattr(maas_engine, 'get_maas_viewer', lambda: fake_viewer)

    maas_engine.get_maas_watershed_polygon(
        38.6, -90.2, fabric='merit_reach', river_id='760069805'
    )
    assert (
        fake_viewer.render_watershed_polygon.call_args.kwargs['river_id']
        == 760069805
    )

    maas_engine.get_maas_watershed_polygon(
        38.6, -90.2, fabric='merit_reach', river_id='HYRIV_12345'
    )
    assert (
        fake_viewer.render_watershed_polygon.call_args.kwargs['river_id']
        is None
    )

    maas_engine.get_unified_maas_forecast(
        38.6,
        -90.2,
        river_id='760069805',
        requested_models=('glofas', 'geoglows'),
    )
    kw = fake_viewer.render_forecast_view.call_args.kwargs
    assert kw['river_id'] == 760069805
    assert kw['requested_models'] == ['glofas', 'geoglows']


@pytest.mark.unit
def test_ows_npz_atomic_roundtrip() -> None:
    """Atomic OWS NPZ cache roundtrips cleanly."""
    grid = np.zeros(
        (
            maas_live_status._GLOFAS_OWS_HEIGHT,  # noqa: SLF001
            maas_live_status._GLOFAS_OWS_WIDTH,  # noqa: SLF001
        ),
        dtype=np.uint8,
    )
    grid[10, 20] = 3
    now_ts = time.time()
    maas_live_status._save_ows_disk_cache(grid, now_ts)  # noqa: SLF001
    ows_path = maas_live_status._glofas_ows_cache_path()  # noqa: SLF001
    assert ows_path.is_file()

    maas_live_status._STATE.glofas_ows_grid = None  # noqa: SLF001
    maas_live_status._STATE.glofas_ows_ts = 0.0  # noqa: SLF001
    maas_live_status._STATE.disk_loaded_dir = None  # noqa: SLF001
    reloaded = maas_live_status.get_glofas_ows_grid()
    assert reloaded is not None
    assert reloaded.shape == grid.shape
    assert int(reloaded[10, 20]) == 3


@pytest.mark.unit
def test_ows_npz_cache_rejects_symlink(tmp_path: Path) -> None:
    """Symlinked GloFAS OWS NPZ cache file is refused cleanly."""
    outside_npz = tmp_path / 'outside_ows.npz'
    np.savez_compressed(
        outside_npz,
        rank_grid=np.zeros(
            (
                maas_live_status._GLOFAS_OWS_HEIGHT,  # noqa: SLF001
                maas_live_status._GLOFAS_OWS_WIDTH,  # noqa: SLF001
            ),
            dtype=np.uint8,
        ),
        ts=np.array([time.time()], dtype=np.float64),
    )
    ows_path = maas_live_status._glofas_ows_cache_path()  # noqa: SLF001
    make_symlink(ows_path, outside_npz)
    maas_live_status._STATE.glofas_ows_grid = None  # noqa: SLF001
    maas_live_status._STATE.disk_loaded_dir = None  # noqa: SLF001
    assert maas_live_status.get_glofas_ows_grid() is None


@pytest.mark.unit
def test_maas_engine_floodhub_caching_and_geoglows_linkno(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Configured FloodHub forecasts cache live data; GEOGLOWS uses linkno."""
    monkeypatch.setenv('FLOODHUB_API_KEY', 'live-key-cache-test')
    fetcher = maas_engine.get_maas_fetcher()
    live_payload = {
        'model': 'google_floodhub',
        'available': True,
        'status': 'live',
        'gauge_id': 'hybas_777',
        'data': [{'time': '2026-12-25T00:00:00Z', 'discharge': 42.0}],
    }
    with mock.patch.object(
        fetcher.floodhub, 'fetch_forecast', return_value=live_payload
    ) as fh_mock:
        first = maas_engine.fetch_floodhub_forecast('hybas_777')
        second = maas_engine.fetch_floodhub_forecast('hybas_777')
        assert first == live_payload
        assert second == live_payload
        fh_mock.assert_called_once_with('hybas_777')

    with (
        mock.patch.object(
            fetcher.geoglows, 'fetch_river_id', return_value=760069805
        ) as rid_mock,
        mock.patch.object(
            fetcher.geoglows,
            'fetch_forecast',
            return_value={'model': 'geoglows', 'available': True},
        ) as gg_mock,
    ):
        maas_engine.fetch_geoglows_forecast(38.6, -90.2, river_id='760069805')
        rid_mock.assert_not_called()
        gg_mock.assert_called_once_with(760069805)

        maas_engine.fetch_geoglows_forecast(38.6, -90.2, river_id='HYRIV_1')
        rid_mock.assert_called_once_with(38.6, -90.2)


# ---------------------------------------------------------------------------
# Hardening, Threshold Integrity & Disk I/O Tests
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_no_synthetic_threshold_fabrication_and_stage_gauge_honesty() -> None:
    """Ranks use only supplied thresholds; stage gauges keep negative values."""
    # Only q2 supplied -> extreme flow still ranks 1 (no fabricated q5/q20).
    only_q2 = maas_live_status.compute_live_flow_metrics(
        100.0, q2=10.0, q5=0.0, q20=0.0
    )
    assert only_q2['exceedance_rank'] == 1
    assert only_q2['flow_percentile'] is not None

    # q2 and q5 supplied, q20 missing -> flow >> q5 stays rank 2 (not 3).
    no_q20 = maas_live_status.compute_live_flow_metrics(
        200.0, q2=10.0, q5=40.0, q20=0.0
    )
    assert no_q20['exceedance_rank'] == 2

    # Stage gauge with negative datum-relative levels and thresholds:
    # must NOT clamp negative values to 0.0 or fabricate discharge ratios.
    now = datetime.now(UTC)
    now_iso = now.strftime('%Y-%m-%dT%H:%M:%SZ')
    stage_below = maas_live_status._extract_floodhub_entry_from_parsed(  # noqa: SLF001
        {
            'available': True,
            'value_type': 'water_level_m',
            'data': [{'time': now_iso, 'water_level_m': -1.0}],
            'thresholds': {
                'warning_2yr': -0.5,
                'danger_5yr': None,
                'extreme_20yr': None,
            },
        },
        now,
    )
    assert stage_below is not None
    assert stage_below['exceedance_rank'] == 0
    assert stage_below['flow_percentile'] is None
    assert stage_below['current_flow_m3s'] is None
    assert stage_below['return_period_2yr'] is None

    # Negative stage above negative warning threshold -> rank 1, not rank 3.
    stage_warn = maas_live_status._extract_floodhub_entry_from_parsed(  # noqa: SLF001
        {
            'available': True,
            'value_type': 'water_level_m',
            'data': [{'time': now_iso, 'water_level_m': 10.0}],
            'thresholds': {
                'warning_2yr': -0.5,
                'danger_5yr': None,
                'extreme_20yr': None,
            },
        },
        now,
    )
    assert stage_warn is not None
    assert stage_warn['exceedance_rank'] == 1
    assert stage_warn['flow_percentile'] is None

    # Unknown value_type also avoids clamping and discharge ratios.
    unknown_entry = maas_live_status._extract_floodhub_entry_from_parsed(  # noqa: SLF001
        {
            'available': True,
            'value_type': 'unknown',
            'data': [{'time': now_iso, 'value': -0.2}],
            'thresholds': {
                'warning_2yr': -0.5,
                'danger_5yr': 0.0,
                'extreme_20yr': None,
            },
        },
        now,
    )
    assert unknown_entry is not None
    assert unknown_entry['exceedance_rank'] == 1
    assert unknown_entry['flow_percentile'] is None
    assert unknown_entry['current_flow_m3s'] is None


@pytest.mark.unit
def test_live_status_model_validation_gauge_id_caps_and_immutability() -> None:
    """Validate PROVIDERS across public APIs, gauge ID caps, & clean exports."""
    for fn in (
        maas_live_status.get_active_flood_keys,
        maas_live_status.get_last_refresh_iso,
        maas_live_status.clear_live_status_cache,
    ):
        with pytest.raises(ValueError, match='Unknown live-status model'):
            fn('invalid_model')

    with pytest.raises(ValueError, match='Unknown live-status model'):
        maas_live_status.enrich_network_features_live('invalid_model', [])

    assert maas_live_status.get_active_flood_keys('glofas') == set()
    assert not hasattr(maas_live_status, 'grid_feature_key')
    assert isinstance(
        maas_live_status._RANK_MIN_STYLING_SCORE,  # noqa: SLF001
        MappingProxyType,
    )

    assert maas_live_status._is_valid_gauge_id('hybas_' + '1' * 122)  # noqa: SLF001
    assert not maas_live_status._is_valid_gauge_id('hybas_' + '1' * 123)  # noqa: SLF001
    assert not maas_live_status._is_valid_gauge_id('.')  # noqa: SLF001
    assert not maas_live_status._is_valid_gauge_id('..')  # noqa: SLF001
    assert not maas_live_status._is_valid_gauge_id('a..b')  # noqa: SLF001


@pytest.mark.unit
def test_disk_io_generation_recheck_monotonic_save_and_safe_unlink(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify stale writer abort, monotonic save throttle, & safe unlink."""
    maas_live_status._STATE.live_status['geoglows']['760069805'] = {  # noqa: SLF001
        'exceedance_rank': 2,
        'ts': time.time(),
    }
    stale_gen = maas_live_status._STATE.generation['geoglows']  # noqa: SLF001
    maas_live_status.clear_live_status_cache(None)

    # Stale JSON & OWS writers with old generation cannot resurrect deleted
    # cache files.
    maas_live_status._maybe_save_disk_cache(  # noqa: SLF001
        force=True, expected_model='geoglows', expected_gen=stale_gen
    )
    assert not maas_live_status._disk_cache_path().exists()  # noqa: SLF001

    stale_ows_gen = maas_live_status._STATE.generation['glofas'] - 1  # noqa: SLF001
    grid = np.zeros(
        (
            maas_live_status._GLOFAS_OWS_HEIGHT,  # noqa: SLF001
            maas_live_status._GLOFAS_OWS_WIDTH,  # noqa: SLF001
        ),
        dtype=np.uint8,
    )
    maas_live_status._save_ows_disk_cache(  # noqa: SLF001
        grid, time.time(), expected_gen=stale_ows_gen
    )
    assert not maas_live_status._glofas_ows_cache_path().exists()  # noqa: SLF001

    # Generation bump mid-write aborts atomic replace before file appears.
    maas_live_status._STATE.live_status['geoglows']['760069805'] = {  # noqa: SLF001
        'exceedance_rank': 2,
        'ts': time.time(),
    }
    real_write_text = Path.write_text

    def bump_on_write(self: Path, *args: Any, **kwargs: Any) -> int:  # noqa: ANN401
        written = real_write_text(self, *args, **kwargs)
        maas_live_status._STATE.generation['geoglows'] += 1  # noqa: SLF001
        return written

    with monkeypatch.context() as mp:
        mp.setattr(Path, 'write_text', bump_on_write)
        maas_live_status._maybe_save_disk_cache(force=True)  # noqa: SLF001
    assert not maas_live_status._disk_cache_path().exists()  # noqa: SLF001

    # disk_loaded_dir stays unset if disk loading fails mid-way.
    maas_live_status._STATE.disk_loaded_dir = None  # noqa: SLF001
    with monkeypatch.context() as mp:
        mp.setattr(
            maas_live_status,
            '_load_json_disk_cache_locked',
            mock.MagicMock(side_effect=RuntimeError('boom-load')),
        )
        with pytest.raises(RuntimeError, match='boom-load'):
            maas_live_status._ensure_disk_cache_loaded()  # noqa: SLF001
    assert maas_live_status._STATE.disk_loaded_dir is None  # noqa: SLF001

    # Backward wall-clock jump must NOT stall monotonic disk save throttling.
    mono_val = [1000.0]
    wall_val = [1_800_000_000.0]
    with monkeypatch.context() as mp:
        mp.setattr(maas_live_status.time, 'monotonic', lambda: mono_val[0])
        mp.setattr(maas_live_status.time, 'time', lambda: wall_val[0])
        maas_live_status._STATE.live_status['geoglows']['760069805'] = {  # noqa: SLF001
            'exceedance_rank': 2,
            'ts': wall_val[0],
        }
        maas_live_status._maybe_save_disk_cache(force=False)  # noqa: SLF001
        assert maas_live_status._disk_cache_path().is_file()  # noqa: SLF001

        # Within interval, save is throttled.
        maas_live_status._disk_cache_path().unlink()  # noqa: SLF001
        mono_val[0] += 1.0
        maas_live_status._maybe_save_disk_cache(force=False)  # noqa: SLF001
        assert not maas_live_status._disk_cache_path().exists()  # noqa: SLF001

        # Wall clock jumps back 1 hour; monotonic advances past save interval.
        wall_val[0] -= 3600.0
        mono_val[0] += maas_live_status._DISK_SAVE_MIN_INTERVAL_S  # noqa: SLF001
        maas_live_status._STATE.live_status['geoglows']['760069805']['ts'] = (  # noqa: SLF001
            wall_val[0]
        )
        maas_live_status._maybe_save_disk_cache(force=False)  # noqa: SLF001
        assert maas_live_status._disk_cache_path().is_file()  # noqa: SLF001

    # Safe unlink rejects unsafe directory (e.g. parent='/tmp').
    fake_path = Path('/tmp/live_network_status_v1.json')  # noqa: S108
    with mock.patch.object(Path, 'unlink') as unlink_spy:
        maas_live_status._safe_unlink_cache_file(  # noqa: SLF001
            fake_path, label='unsafe test file'
        )
        unlink_spy.assert_not_called()


@pytest.mark.unit
def test_geoglows_rp_flat_path_fd_cleanup_and_executor_cancel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify flat GEOGLOWS RP path, fd cleanup on fdopen error, & cancel."""
    flat_rp = frontend_config.CACHE_DIR / 'geoglows_return_periods_v1.npz'
    np.savez_compressed(
        flat_rp,
        river_id=np.array([760069805], dtype=np.int64),
        return_periods=np.array([2, 5, 20], dtype=np.int32),
        gumbel_daily=np.array([[10.0, 20.0, 30.0]], dtype=np.float32),
    )
    assert maas_live_status._find_geoglows_rp_file() == flat_rp  # noqa: SLF001

    # Symlinked RP file and symlinked subdir are rejected before is_file/stat.
    sym_rp = (
        frontend_config.RIVER_NETWORKS_DIR / 'geoglows_return_periods_v1.npz'
    )
    make_symlink(sym_rp, flat_rp)
    orig_is_file = Path.is_file
    checked_paths: list[Path] = []

    def spy_is_file(self: Path) -> bool:
        checked_paths.append(self)
        return orig_is_file(self)

    with monkeypatch.context() as mp:
        mp.setattr(Path, 'is_file', spy_is_file)
        assert maas_live_status._find_geoglows_rp_file() == flat_rp  # noqa: SLF001
    assert sym_rp not in checked_paths
    sym_rp.unlink()

    ext_dir = tmp_path / 'ext_gg'
    ext_dir.mkdir()
    (ext_dir / 'geoglows_return_periods_v1.npz').write_bytes(b'data')
    sym_sub = frontend_config.RIVER_NETWORKS_DIR / 'geoglows_v2'
    make_symlink(sym_sub, ext_dir)
    assert maas_live_status._find_geoglows_rp_file() == flat_rp  # noqa: SLF001
    sym_sub.unlink()

    # Raw fd is closed cleanly if os.fdopen fails in both modules.
    sample_file = tmp_path / 'sample.txt'
    sample_file.write_text('hello', encoding='utf-8')
    with (
        monkeypatch.context() as mp,
        mock.patch.object(os, 'close', wraps=os.close) as close_spy,
    ):
        mp.setattr(
            os, 'fdopen', mock.MagicMock(side_effect=OSError('fdopen fail'))
        )
        with pytest.raises(OSError, match='fdopen fail'):
            maas_live_status._read_local_file_bounded(  # noqa: SLF001
                sample_file, max_bytes=128, label='test'
            )
        assert close_spy.call_count == 1
        assert maas_engine._read_key_file_bytes(sample_file) is None  # noqa: SLF001
        assert close_spy.call_count == 2

    # shutdown_live_status_executor passes cancel_futures=not wait.
    fake_exec = mock.MagicMock()
    maas_live_status._STATE.executor = fake_exec  # noqa: SLF001
    maas_live_status.shutdown_live_status_executor(wait=False)
    fake_exec.shutdown.assert_called_once_with(wait=False, cancel_futures=True)

    fake_exec2 = mock.MagicMock()
    maas_live_status._STATE.executor = fake_exec2  # noqa: SLF001
    maas_live_status.shutdown_live_status_executor(wait=True)
    fake_exec2.shutdown.assert_called_once_with(wait=True, cancel_futures=False)


@pytest.mark.unit
def test_maas_engine_bool_rejection_gauge_validation_and_geoglows_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject bool coords/days, validate gauge_id upfront, & include reason."""
    # Upfront gauge_id validation runs even with no FLOODHUB_API_KEY set.
    with pytest.raises(TypeError, match='gauge_id'):
        maas_engine.fetch_floodhub_forecast(123)  # type: ignore[arg-type]
    for bad_gid in ('', '   ', '.', '..', '../admin', 'a' * 129, 'a?key=1'):
        with pytest.raises(ValueError, match='Invalid FloodHub'):
            maas_engine.fetch_floodhub_forecast(bad_gid)

    # Boolean pre-casts must NOT coerce True/False to float/int.
    bool_true: Any = True
    bool_false: Any = False
    with pytest.raises(TypeError):
        maas_engine.fetch_floodhub_gauges_bbox(bool_true, -90.0, 40.0, -80.0)
    with pytest.raises(TypeError):
        maas_engine.fetch_glofas_forecast(bool_true, -90.0)
    with pytest.raises(TypeError):
        maas_engine.fetch_glofas_forecast(38.6, -90.2, forecast_days=bool_true)
    with pytest.raises(TypeError):
        maas_engine.fetch_glofas_return_periods(bool_false, -90.2)
    with pytest.raises(TypeError):
        maas_engine.fetch_geoglows_river_id(bool_true, -90.2)
    with pytest.raises(TypeError):
        maas_engine.fetch_geoglows_forecast(bool_true, -90.2)
    with pytest.raises(TypeError):
        maas_engine.aggregate_maas_forecast(bool_true, -90.2)
    with pytest.raises(TypeError):
        maas_engine.get_unified_maas_forecast(bool_true, -90.2)
    with pytest.raises(TypeError):
        maas_engine.get_maas_watershed_polygon(bool_true, -90.2)
    with pytest.raises(TypeError, match='requested_models'):
        maas_engine.get_unified_maas_forecast(
            38.6, -90.2, requested_models='glofas'
        )

    # Unresolved GEOGLOWS reach returns explicit `reason`.
    fetcher = maas_engine.get_maas_fetcher()
    monkeypatch.setattr(
        fetcher.geoglows, 'fetch_river_id', mock.MagicMock(return_value=None)
    )
    unavail = maas_engine.fetch_geoglows_forecast(38.6, -90.2)
    assert unavail['available'] is False
    assert unavail['status'] == 'unavailable'
    assert unavail['river_id'] is None
    assert unavail['reason']
    assert 'ignored' in (maas_engine.get_unified_maas_forecast.__doc__ or '')


@pytest.mark.unit
def test_live_status_submit_rollback_shutdown_cancel_and_trust_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify submit error rollback, cancel_futures cleanup, and trust_env."""
    state = maas_live_status._STATE  # noqa: SLF001

    def _boom_submit(*_a: object, **_kw: object) -> object:
        raise RuntimeError('executor shutting down')

    monkeypatch.setattr(maas_live_status, '_submit_worker_locked', _boom_submit)
    with state.lock:
        with pytest.raises(RuntimeError, match='shutting down'):
            maas_live_status._dispatch_background_fetches_locked(  # noqa: SLF001
                'floodhub', {'hybas_1': 10.0}, {}, need_ows_grid=False
            )
        assert 'hybas_1' not in state.in_flight['floodhub']
        with pytest.raises(RuntimeError, match='shutting down'):
            maas_live_status._dispatch_background_fetches_locked(  # noqa: SLF001
                'glofas', {}, {}, need_ows_grid=True
            )
        assert state.glofas_ows_in_flight is False

    # shutdown_live_status_executor(wait=False) bumps gen & clears in_flight.
    with state.lock:
        prev_gen = dict(state.generation)
        state.in_flight['floodhub'].add('hybas_2')
        state.glofas_ows_in_flight = True
        state.executor = mock.MagicMock()
    maas_live_status.shutdown_live_status_executor(wait=False)
    with state.lock:
        assert all(state.generation[k] == prev_gen[k] + 1 for k in prev_gen)
        assert not state.in_flight['floodhub']
        assert state.glofas_ows_in_flight is False

    # load_default_floodhub_key error is guarded and clears in_flight.
    state.in_flight['floodhub'].add('hybas_3')
    monkeypatch.setattr(
        maas_live_status,
        'load_default_floodhub_key',
        mock.MagicMock(side_effect=OSError('key read error')),
    )
    maas_live_status._fetch_floodhub_batch_worker(['hybas_3'])  # noqa: SLF001
    assert 'hybas_3' not in state.in_flight['floodhub']

    # GloFAS OWS worker catches TypeError via _WORKER_ERRORS.
    state.glofas_ows_in_flight = True
    monkeypatch.setattr(
        maas_live_status,
        'validate_public_https_url',
        mock.MagicMock(side_effect=TypeError('bad type')),
    )
    maas_live_status._fetch_glofas_ows_grid_worker()  # noqa: SLF001
    assert state.glofas_ows_in_flight is False

    # All build_http_session calls pass trust_env=False.
    seen_kwargs: list[dict[str, object]] = []

    def _spy_session(**kw: object) -> object:
        seen_kwargs.append(dict(kw))
        raise RuntimeError('stop')

    _patch_public_dns(monkeypatch)
    monkeypatch.setattr(
        maas_live_status,
        'load_default_floodhub_key',
        lambda: 'test-key',
    )
    monkeypatch.setattr(maas_live_status, 'build_http_session', _spy_session)
    maas_live_status._fetch_floodhub_batch_worker(['hybas_4'])  # noqa: SLF001
    maas_live_status._fetch_geoglows_batch_worker([123456])  # noqa: SLF001
    maas_live_status._fetch_glofas_ows_grid_worker()  # noqa: SLF001
    assert len(seen_kwargs) == 3
    assert all(kw.get('trust_env') is False for kw in seen_kwargs)
