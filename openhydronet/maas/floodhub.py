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

"""Google FloodHub REST client and gauge/forecast normalizer."""

from __future__ import annotations

import concurrent.futures
import math
import re
import time
from collections.abc import (
    Iterable,
    Iterator,
    Mapping,
    MutableMapping,
    Sequence,
)
from datetime import UTC, datetime, timedelta
from http import HTTPStatus
from typing import TYPE_CHECKING, Any

import numpy as np
import requests

from openhydronet.maas._io import (
    MtimeFileCache,
    assert_no_symlink_in_path,
    open_npz_archive,
)
from openhydronet.maas.config import (
    CFS_TO_CMS,
    CFS_UNIT_TOKENS,
    CMS_UNIT_TOKENS,
    DEFAULT_HTTP_TIMEOUT_S,
    FEET_TO_METERS,
    FLOODHUB_BASE_URL,
    MAX_LAT,
    MAX_LON,
    MIN_LAT,
    MIN_LON,
    haversine_km,
    parse_finite_float,
    validate_api_key,
)
from openhydronet.utils.file_paths import atomic_write_path
from openhydronet.utils.http import (
    ThreadLocalSessionMixin,
    build_http_session,
    close_response,
    read_bounded_json,
    sanitize_secret_text,
    validate_https_url_for_credentials,
    validate_timeout,
)

if TYPE_CHECKING:
    from pathlib import Path

FH_SEVERITY_MAP: dict[str, str] = {
    'NO_FLOODING': 'NO_FLOODING',
    'ABOVE_NORMAL': 'WARNING',
    'SEVERE': 'DANGER',
    'EXTREME': 'EXTREME_DANGER',
    'WARNING': 'WARNING',
    'DANGER': 'DANGER',
    'EXTREME_DANGER': 'EXTREME_DANGER',
}
FH_TREND_MAP: dict[str, str] = {
    'RISE': 'RISING',
    'RISING': 'RISING',
    'FALL': 'FALLING',
    'FALLING': 'FALLING',
    'NO_CHANGE': 'STEADY',
    'STEADY': 'STEADY',
}
FH_SEVERITY_RANK: dict[str, int] = {
    'UNKNOWN': -1,
    'NO_FLOODING': 0,
    'WARNING': 1,
    'DANGER': 2,
    'EXTREME_DANGER': 3,
}

FLOODHUB_GAUGE_SEARCH_RADIUS_KM = 30.0

_MAX_CATALOG_PAGES = 100
_CATALOG_PAGE_SIZE = 20000
_CATALOG_TIMEOUT_S = 25.0
_DEFAULT_SEARCH_MAX_PAGES = 5
_TREND_TOLERANCE = 0.05
_KM_PER_DEG = 111.0
_HALF_CIRCLE_DEG = 180.0
_FULL_CIRCLE_DEG = 360.0
_MAX_TILE_LON_SPAN = 120.0
_MAX_POLAR_TILE_LON_SPAN = 60.0
_POLAR_LAT_THRESHOLD = 88.0
_DIST_SCORE_WEIGHT = 0.04
_UNKNOWN_AREA_PENALTY = 1.0
_MIN_LOG_AREA_KM2 = 10.0
_EPOCH_MIN_UTC = datetime.min.replace(tzinfo=UTC)
_GAUGE_ID_RE = re.compile(r'^[A-Za-z0-9_.:-]+$')
_METER_UNIT_TOKENS = frozenset({'meters', 'meter', 'm'})
_FEET_UNIT_TOKENS = frozenset({'feet', 'ft', 'foot'})
_UNSPECIFIED_UNIT = 'GAUGE_VALUE_UNIT_UNSPECIFIED'
_RANK_TO_SEVERITY: tuple[str, ...] = (
    'NO_FLOODING',
    'WARNING',
    'DANGER',
    'EXTREME_DANGER',
)
_VALUE_KEY_BY_TYPE: dict[str, str] = {
    'water_level_m': 'water_level_m',
    'unknown': 'value',
}
_LIVE_GAUGE_META_KEYS: tuple[str, ...] = (
    'lat',
    'lon',
    'source',
    'quality_verified',
    'severity',
    'forecast_trend',
    'issued_time',
)

_CATALOG_MEM_CACHE: MtimeFileCache[dict[str, Any]] = MtimeFileCache()


def _validate_gauge_id(gauge_id: str) -> str:
    """Validate a FloodHub `gauge_id` against path/query injection."""
    if not isinstance(gauge_id, str):
        raise TypeError('`gauge_id` must be a non-empty string.')
    cleaned = gauge_id.strip()
    if not cleaned or '..' in cleaned or not _GAUGE_ID_RE.match(cleaned):
        raise ValueError(
            f'Invalid FloodHub `gauge_id`: {gauge_id!r}. Expected only '
            'alphanumeric characters, underscores, hyphens, dots, or colons.'
        )
    return cleaned


def _scrub_auth_headers(obj: object) -> None:
    """Strip `X-Goog-Api-Key` from a request, response, & redirect history."""
    targets = [obj, getattr(obj, 'request', None), getattr(obj, 'next', None)]
    history = getattr(obj, 'history', None)
    if isinstance(history, Iterable) and not isinstance(history, (str, bytes)):
        for hop in history:
            targets.append(getattr(hop, 'request', None))
            targets.append(getattr(hop, 'next', None))
    for target in targets:
        headers = getattr(target, 'headers', None)
        if isinstance(headers, MutableMapping):
            for key in [
                k
                for k in headers
                if isinstance(k, str) and k.lower() == 'x-goog-api-key'
            ]:
                headers.pop(key, None)


def _scrub_exception_auth(
    exc: requests.RequestException,
    api_key: str,
) -> requests.RequestException:
    """Scrub API-key headers and text from a `RequestException`."""
    req, resp = getattr(exc, 'request', None), getattr(exc, 'response', None)
    _scrub_auth_headers(req)
    if resp is not None:
        _scrub_auth_headers(resp)
    sanitized = sanitize_secret_text(str(exc), api_key)
    try:
        return type(exc)(sanitized, request=req, response=resp)
    except TypeError:
        return requests.RequestException(sanitized, request=req, response=resp)


def _raise_for_status_sanitized(resp: requests.Response, api_key: str) -> None:
    """Raise on HTTP errors or refused redirects while scrubbing `api_key`."""
    status = getattr(resp, 'status_code', None)
    if (
        isinstance(status, int)
        and HTTPStatus.MULTIPLE_CHOICES <= status < HTTPStatus.BAD_REQUEST
    ):
        _scrub_auth_headers(resp)
        msg = sanitize_secret_text(
            f'{status} Redirect refused for FloodHub request.', api_key
        )
        raise requests.HTTPError(msg, response=resp)
    try:
        resp.raise_for_status()
    except requests.HTTPError as exc:
        _scrub_auth_headers(resp)
        raise _scrub_exception_auth(exc, api_key) from None


def _request_floodhub_json(  # noqa: PLR0913
    session: requests.Session,
    method: str,
    url: str,
    *,
    api_key: str,
    timeout_s: float,
    params: Mapping[str, Any] | None = None,
    json_body: Mapping[str, Any] | None = None,
    allow_404: bool = False,
) -> Mapping[str, Any] | None:
    """Run an authenticated FloodHub request with full secret scrubbing."""
    if method not in ('GET', 'POST'):
        raise ValueError(f'Unsupported FloodHub HTTP method: {method!r}.')
    req_fn = session.get if method == 'GET' else session.post
    kw = {'params': params} if method == 'GET' else {'json': json_body}
    try:
        resp = req_fn(
            url,
            headers={'X-Goog-Api-Key': api_key} if api_key else {},
            timeout=timeout_s,
            allow_redirects=False,
            stream=True,
            **kw,
        )
    except requests.RequestException as exc:
        raise _scrub_exception_auth(exc, api_key) from None

    try:
        if allow_404 and resp.status_code == HTTPStatus.NOT_FOUND:
            return None
        _raise_for_status_sanitized(resp, api_key)
        try:
            payload = read_bounded_json(resp)
        except requests.RequestException as exc:
            _scrub_auth_headers(resp)
            raise _scrub_exception_auth(exc, api_key) from None
        return payload if isinstance(payload, Mapping) else None
    finally:
        close_response(resp)


def _ensure_utc(now_utc: datetime | None) -> datetime:
    """Return a UTC-aware `datetime`, defaulting to `datetime.now(UTC)`."""
    if now_utc is None:
        return datetime.now(UTC)
    return (
        now_utc.replace(tzinfo=UTC)
        if now_utc.tzinfo is None
        else now_utc.astimezone(UTC)
    )


def _parse_iso_utc(raw: object) -> datetime | None:
    """Parse an ISO-8601 date or timestamp into a UTC-aware `datetime`."""
    if not isinstance(raw, str) or not (text := raw.strip()):
        return None
    try:
        return _ensure_utc(datetime.fromisoformat(text))
    except (ValueError, OverflowError):
        return None


def _parse_valid_lat_lon(loc: object) -> tuple[float, float] | None:
    """Return finite WGS84 `(lat, lon)` from a location mapping, or `None`."""
    if not isinstance(loc, Mapping):
        return None
    lat = parse_finite_float(loc.get('latitude'))
    lon = parse_finite_float(loc.get('longitude'))
    if (
        lat is None
        or lon is None
        or not (MIN_LAT <= lat <= MAX_LAT and MIN_LON <= lon <= MAX_LON)
    ):
        return None
    return lat, lon


def _classify_floodhub_unit(raw_unit: str) -> tuple[str, str, str, float]:
    """Map FloodHub `gaugeValueUnit` to `(value_type, unit, key, scale)`."""
    cleaned = raw_unit.strip()
    lo, hi = cleaned.lower(), cleaned.upper()
    if not lo or hi == _UNSPECIFIED_UNIT:
        return 'unknown', _UNSPECIFIED_UNIT, 'value', 1.0
    if lo in CMS_UNIT_TOKENS:
        return 'discharge_m3s', 'CUBIC_METERS_PER_SECOND', 'discharge', 1.0
    if lo in CFS_UNIT_TOKENS:
        return (
            'discharge_m3s',
            'CUBIC_METERS_PER_SECOND',
            'discharge',
            CFS_TO_CMS,
        )
    if lo in _METER_UNIT_TOKENS:
        return 'water_level_m', 'METERS', 'water_level_m', 1.0
    if lo in _FEET_UNIT_TOKENS:
        return 'water_level_m', 'METERS', 'water_level_m', FEET_TO_METERS
    return 'unknown', hi, 'value', 1.0


def normalize_floodhub_severity(raw: object) -> str:
    """Normalize raw FloodHub severity strings to canonical levels."""
    return FH_SEVERITY_MAP.get(str(raw or '').strip().upper(), 'UNKNOWN')


def normalize_floodhub_trend(raw: object) -> str:
    """Normalize raw FloodHub forecast trend strings to canonical levels."""
    return FH_TREND_MAP.get(str(raw or '').strip().upper(), 'UNKNOWN')


def parse_floodhub_gauges_response(
    payload: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    """Parse FloodHub `searchLatestFloodStatusByArea` JSON into gauge records.

    Records missing a valid `gaugeId` or finite WGS84 coordinates are skipped
    rather than defaulted to `(0.0, 0.0)`.
    """
    gauges: list[dict[str, Any]] = []
    if not isinstance(payload, Mapping):
        return gauges
    for st in payload.get('floodStatuses') or ():
        if not isinstance(st, Mapping):
            continue
        gid = str(st.get('gaugeId') or '').strip()
        coords = _parse_valid_lat_lon(st.get('gaugeLocation'))
        if not gid or coords is None:
            continue
        gauges.append(
            {
                'gauge_id': gid,
                'lat': coords[0],
                'lon': coords[1],
                'severity': str(st.get('severity') or 'UNKNOWN'),
                'forecast_trend': str(st.get('forecastTrend') or 'UNKNOWN'),
                'issued_time': str(st.get('issuedTime') or ''),
                'quality_verified': bool(st.get('qualityVerified', False)),
                'source': str(st.get('source') or 'HYBAS'),
            }
        )
    return gauges


def _convert_floodhub_value(
    raw_val: object, *, scale: float = 1.0
) -> float | None:
    """Parse a finite float and apply unit scaling when needed."""
    val = parse_finite_float(raw_val)
    return None if val is None else round(val * scale, 2)


def _match_gauge_model(
    models_list: object, gauge_id: str
) -> Mapping[str, Any] | None:
    """Select the `gaugeModels` entry belonging to `gauge_id`, if present."""
    if not isinstance(models_list, Sequence) or isinstance(
        models_list, (str, bytes)
    ):
        return None
    target = f'gaugeModels/{gauge_id}'
    for entry in models_list:
        if isinstance(entry, Mapping) and (
            entry.get('gaugeId') == gauge_id or entry.get('name') == target
        ):
            return entry
    only = models_list[0] if len(models_list) == 1 else None
    if isinstance(only, Mapping) and not (
        only.get('gaugeId') or only.get('name')
    ):
        return only
    return None


def _extract_floodhub_metadata(
    metadata_payload: Mapping[str, Any] | None, gauge_id: str
) -> tuple[str, str, str, str, float, dict[str, float | None]]:
    """Extract unit classification, conversion scale, and thresholds."""
    raw_unit = _UNSPECIFIED_UNIT
    raw_thresholds: Mapping[str, Any] = {}
    models_list = (
        metadata_payload.get('gaugeModels')
        if isinstance(metadata_payload, Mapping)
        else None
    )
    m_info = _match_gauge_model(models_list, gauge_id)
    if m_info is not None:
        raw_unit = (
            str(m_info.get('gaugeValueUnit') or '').strip() or _UNSPECIFIED_UNIT
        )
        if isinstance(th := m_info.get('thresholds'), Mapping):
            raw_thresholds = th

    value_type, norm_unit, value_key, scale = _classify_floodhub_unit(raw_unit)
    thresholds = {
        out_k: _convert_floodhub_value(raw_thresholds.get(api_k), scale=scale)
        for out_k, api_k in (
            ('warning_2yr', 'warningLevel'),
            ('danger_5yr', 'dangerLevel'),
            ('extreme_20yr', 'extremeDangerLevel'),
        )
    }
    return value_type, norm_unit, raw_unit, value_key, scale, thresholds


def _parse_issue_points(
    issue: Mapping[str, Any], *, value_key: str, scale: float
) -> tuple[list[dict[str, Any]], list[datetime]]:
    """Extract UTC-sorted points and finite timestamps for one issue."""
    parsed: list[tuple[datetime, dict[str, Any]]] = []
    finite_dts: list[datetime] = []
    for rng in issue.get('forecastRanges') or ():
        if not isinstance(rng, Mapping):
            continue
        start_dt = _parse_iso_utc(rng.get('forecastStartTime'))
        if start_dt is None:
            continue
        val = _convert_floodhub_value(rng.get('value'), scale=scale)
        if val is not None:
            finite_dts.append(start_dt)
        t_str = start_dt.strftime('%Y-%m-%dT%H:%M:%SZ')
        parsed.append((start_dt, {'time': t_str, value_key: val}))
    parsed.sort(key=lambda item: item[0])
    return [pt for _, pt in parsed], finite_dts


def _select_latest_forecast_issue(
    fcasts: Sequence[Any],
    *,
    fresh_cutoff_dt: datetime,
    value_key: str,
    scale: float,
) -> tuple[list[dict[str, Any]], str, str | None, int]:
    """Select the freshest non-all-NaN issue sorted descending by issue time."""
    candidates = []
    for idx, issue in enumerate(fcasts):
        if not isinstance(issue, Mapping):
            continue
        pts, finite_dts = _parse_issue_points(
            issue, value_key=value_key, scale=scale
        )
        raw_iss = str(issue.get('issuedTime') or '')
        iss_dt = _parse_iso_utc(raw_iss)
        iss_str = iss_dt.strftime('%Y-%m-%dT%H:%M:%SZ') if iss_dt else raw_iss
        max_dt = max(finite_dts) if finite_dts else _EPOCH_MIN_UTC
        candidates.append(
            (iss_dt or max_dt, max_dt, idx, pts, finite_dts, iss_str)
        )

    candidates.sort(key=lambda item: item[:3], reverse=True)
    nan_skipped = 0
    for _, _, _, pts, finite_dts, iss_str in candidates:
        if not finite_dts:
            nan_skipped += 1
            continue
        if max(finite_dts) >= fresh_cutoff_dt:
            return pts, iss_str, None, nan_skipped
        return (
            [],
            '',
            f'latest finite FloodHub forecast ({iss_str}) is stale',
            nan_skipped,
        )
    reason = (
        'FloodHub forecast values are all NaN'
        if candidates
        else 'no FloodHub forecasts issued'
    )
    return [], '', reason, nan_skipped


def parse_floodhub_forecast_response(
    forecast_payload: Mapping[str, Any] | None,
    metadata_payload: Mapping[str, Any] | None,
    gauge_id: str,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Parse FloodHub `queryGaugeForecasts` and `gaugeModels:batchGet` JSON.

    Converts `CUBIC_FEET_PER_SECOND` into `CUBIC_METERS_PER_SECOND` and
    `FEET` into `METERS`, tags `METERS` gauges as stage-only, and leaves
    missing/unspecified metadata units as `value_type='unknown'` so stage or
    CFS gauges never silently leak into `m³/s` discharge series.
    """
    ref_now = _ensure_utc(now_utc)
    vtype, unit, raw_unit, vkey, scale, thresholds = _extract_floodhub_metadata(
        metadata_payload, gauge_id
    )
    fmap = (
        forecast_payload.get('forecasts')
        if isinstance(forecast_payload, Mapping)
        else None
    )
    if isinstance(fmap, Mapping) and gauge_id in fmap:
        g_data = fmap[gauge_id]
        raw_fc = g_data.get('forecasts') if isinstance(g_data, Mapping) else ()
        fcasts: Sequence[Any] = (
            raw_fc
            if isinstance(raw_fc, Sequence)
            and not isinstance(raw_fc, (str, bytes))
            else ()
        )
        series, issued_time, reason, nan_skipped = (
            _select_latest_forecast_issue(
                fcasts,
                fresh_cutoff_dt=ref_now - timedelta(hours=24),
                value_key=vkey,
                scale=scale,
            )
        )
    else:
        series, issued_time, nan_skipped = [], '', 0
        reason = 'FloodHub forecast API unavailable'

    has_live = bool(series)
    return {
        'model': 'google_floodhub',
        'available': has_live,
        'status': 'live' if has_live else 'unavailable',
        'gauge_id': gauge_id,
        'issued_time': issued_time,
        'value_type': vtype,
        'unit': unit,
        'source_unit': raw_unit,
        'thresholds': thresholds,
        'data': series,
        'fallback_reason': None if has_live else reason,
        'nan_issues_skipped': nan_skipped,
    }


def _future_values(
    records: Sequence[Mapping[str, Any]],
    key: str,
    now_utc: datetime | None = None,
) -> list[float]:
    """Values of `key` at or after today's UTC date (all values if none)."""
    today_date = _ensure_utc(now_utc).date()
    future: list[float] = []
    all_vals: list[float] = []
    for rec in records or ():
        val = parse_finite_float(rec.get(key))
        if val is None:
            continue
        all_vals.append(val)
        dt = _parse_iso_utc(rec.get('time'))
        if dt is not None and dt.date() >= today_date:
            future.append(val)
    return future or all_vals


def derive_floodhub_severity_from_forecast(
    forecast: Mapping[str, Any],
    now_utc: datetime | None = None,
) -> tuple[str, str]:
    """Derive `(severity, trend)` from a FloodHub forecast vs. thresholds."""
    val_key = _VALUE_KEY_BY_TYPE.get(
        str(forecast.get('value_type') or 'discharge_m3s'), 'discharge'
    )
    vals = _future_values(forecast.get('data') or (), val_key, now_utc=now_utc)
    if not vals:
        return 'UNKNOWN', 'UNKNOWN'

    th = forecast.get('thresholds') or {}
    warn = parse_finite_float(th.get('warning_2yr'))
    danger = parse_finite_float(th.get('danger_5yr'))
    extreme = parse_finite_float(th.get('extreme_20yr'))
    peak = max(vals)
    severity = (
        'EXTREME_DANGER'
        if extreme is not None and peak >= extreme
        else 'DANGER'
        if danger is not None and peak >= danger
        else 'WARNING'
        if warn is not None and peak >= warn
        else 'NO_FLOODING'
        if warn is not None
        else 'UNKNOWN'
    )

    third = max(len(vals) // 3, 1)
    head = sum(vals[:third]) / third
    tail = sum(vals[-third:]) / third
    delta = _TREND_TOLERANCE * abs(head)
    trend = (
        'RISING'
        if tail > head + delta
        else ('FALLING' if tail < head - delta else 'STEADY')
    )
    return severity, trend


def _bbox_lon_spans(
    min_lon: float, max_lon: float
) -> list[tuple[float, float]]:
    """Normalize a longitude interval into valid `[-180, 180]` sub-spans."""
    lo, hi = float(min_lon), float(max_lon)
    if hi - lo >= _FULL_CIRCLE_DEG:
        return [(MIN_LON, MAX_LON)]
    n_lo = ((lo - MIN_LON) % _FULL_CIRCLE_DEG) + MIN_LON
    if n_lo >= MAX_LON:
        n_lo = MIN_LON
    n_hi = ((hi - MIN_LON) % _FULL_CIRCLE_DEG) + MIN_LON
    if (n_hi <= MIN_LON or n_hi >= MAX_LON) and (
        hi - lo
    ) % _FULL_CIRCLE_DEG != 0.0:
        n_hi = MAX_LON
    if n_lo == MIN_LON and n_hi == MIN_LON:
        return [(MIN_LON, MIN_LON), (MAX_LON, MAX_LON)]
    return [(n_lo, MAX_LON), (MIN_LON, n_hi)] if n_lo > n_hi else [(n_lo, n_hi)]


def _split_bbox_tiles(
    min_lat: float, min_lon: float, max_lat: float, max_lon: float
) -> list[tuple[float, float, float, float]]:
    """Split a bbox into valid, non-degenerate `[-180, 180]` API tiles."""
    lat0, lat1 = max(MIN_LAT, float(min_lat)), min(MAX_LAT, float(max_lat))
    if lat0 >= lat1:
        return []
    lat_bands = (
        [(MIN_LAT, 0.0), (0.0, MAX_LAT)]
        if lat0 <= MIN_LAT and lat1 >= MAX_LAT
        else [(lat0, lat1)]
    )
    tiles: list[tuple[float, float, float, float]] = []
    for band_lo, band_hi in lat_bands:
        max_span = (
            _MAX_POLAR_TILE_LON_SPAN
            if max(abs(band_lo), abs(band_hi)) >= _POLAR_LAT_THRESHOLD
            else _MAX_TILE_LON_SPAN
        )
        for span_lo, span_hi in _bbox_lon_spans(min_lon, max_lon):
            width = span_hi - span_lo
            if width <= 0.0:
                continue
            n_sub = max(1, math.ceil(width / max_span))
            step = width / n_sub
            for i in range(n_sub):
                sub_hi = span_hi if i == n_sub - 1 else span_lo + (i + 1) * step
                tiles.append((band_lo, band_hi, span_lo + i * step, sub_hi))
    return tiles


def _bbox_loop_vertices(
    lat0: float, lat1: float, lon0: float, lon1: float
) -> list[dict[str, float]]:
    """Return a CCW spherical loop (3-vertex triangle at poles, else 4-gon)."""
    if lat0 <= MIN_LAT:
        pts = ((MIN_LAT, lon0), (lat1, lon1), (lat1, lon0))
    elif lat1 >= MAX_LAT:
        pts = ((lat0, lon0), (lat0, lon1), (MAX_LAT, lon0))
    else:
        pts = ((lat0, lon0), (lat0, lon1), (lat1, lon1), (lat1, lon0))
    return [{'latitude': lat, 'longitude': lon} for lat, lon in pts]


def _iter_area_status_pages(  # noqa: PLR0913
    session: requests.Session,
    base_url: str,
    tile: tuple[float, float, float, float],
    *,
    api_key: str,
    timeout_s: float,
    page_size: int,
    include_non_verified: bool,
    max_pages: int,
    strict: bool,
) -> Iterator[Mapping[str, Any]]:
    """Yield paginated `searchLatestFloodStatusByArea` payloads for one tile."""
    url = f'{base_url}/floodStatus:searchLatestFloodStatusByArea'
    verts = _bbox_loop_vertices(*tile)
    page_token: str | None = None
    seen_tokens: set[str] = set()
    for _ in range(max_pages):
        body: dict[str, Any] = {
            'loop': {'vertices': verts},
            'pageSize': page_size,
            'includeNonQualityVerified': include_non_verified,
        }
        if page_token:
            body['pageToken'] = page_token
        payload = _request_floodhub_json(
            session,
            'POST',
            url,
            api_key=api_key,
            timeout_s=timeout_s,
            json_body=body,
            allow_404=not strict,
        )
        if payload is None:
            return
        yield payload
        next_token = payload.get('nextPageToken')
        if not next_token:
            return
        tok_str = str(next_token)
        if tok_str in seen_tokens:
            if strict:
                raise RuntimeError(
                    'Cyclic `nextPageToken` while downloading FloodHub catalog.'
                )
            return
        seen_tokens.add(tok_str)
        page_token = tok_str
    if strict:
        raise RuntimeError(
            f'FloodHub catalog pagination exceeded max_pages={max_pages}.'
        )


def _search_bbox_bounds(
    lat: float, lon: float, radius_km: float
) -> tuple[float, float, list[tuple[float, float]]]:
    """Compute clamped lat bounds and antimeridian-safe lon spans for radius."""
    dlat = radius_km / _KM_PER_DEG
    min_lat, max_lat = max(MIN_LAT, lat - dlat), min(MAX_LAT, lat + dlat)
    max_abs_lat = abs(lat) + dlat
    cos_lat = (
        0.0
        if max_abs_lat >= MAX_LAT
        else math.cos(math.radians(min(MAX_LAT, max_abs_lat)))
    )
    if cos_lat <= 0.0:
        return min_lat, max_lat, [(MIN_LON, MAX_LON)]
    dlon = radius_km / (_KM_PER_DEG * cos_lat)
    spans = (
        [(MIN_LON, MAX_LON)]
        if dlon >= _HALF_CIRCLE_DEG
        else _bbox_lon_spans(lon - dlon, lon + dlon)
    )
    return min_lat, max_lat, spans


def _catalog_bbox_mask(
    cat: Mapping[str, Any],
    min_lat: float,
    max_lat: float,
    lon_spans: Sequence[tuple[float, float]],
) -> np.ndarray:
    """Return a boolean mask selecting catalog entries inside the bbox."""
    lats, lons = cat['lat'], cat['lon']
    lon_mask = np.zeros(len(lons), dtype=np.bool_)
    for lo, hi in lon_spans:
        lon_mask |= (lons >= lo) & (lons <= hi)
    return (lats >= min_lat) & (lats <= max_lat) & lon_mask


def _catalog_gauge_record(
    cat: Mapping[str, Any], idx: int, *, include_rank: bool = True
) -> dict[str, Any]:
    """Build a normalized gauge metadata dict from catalog arrays at `idx`."""
    gid = str(cat['gauge_id'][idx])
    s_rank = int(cat['severity_rank'][idx])
    area = float(cat['upstream_area_km2'][idx])
    severity = (
        'UNKNOWN'
        if s_rank < 0
        else _RANK_TO_SEVERITY[min(s_rank, len(_RANK_TO_SEVERITY) - 1)]
    )
    record: dict[str, Any] = {
        'lat': round(float(cat['lat'][idx]), 5),
        'lon': round(float(cat['lon'][idx]), 5),
        'source': 'HYBAS'
        if gid.startswith('hybas_')
        else gid.split('_', maxsplit=1)[0],
        'quality_verified': bool(cat['quality_verified'][idx]),
        'severity': severity,
        'upstream_area_km2': round(area, 1) if area > 0.0 else None,
    }
    if include_rank:
        record.update(
            gauge_id=gid,
            severity_rank=s_rank,
            has_forecast=bool(cat['has_forecast'][idx]),
        )
    return record


def load_or_build_floodhub_catalog(
    cache_dir: Path | None,
    *,
    api_key: str = '',
    base_url: str = FLOODHUB_BASE_URL,
    build_if_missing: bool = False,
) -> dict[str, Any] | None:
    """Load (or optionally download and cache) the FloodHub gauge catalog."""
    if cache_dir is None:
        return None
    cat_path = cache_dir / 'floodhub_gauges_v1.npz'
    if not cat_path.exists():
        cleaned_key = (
            validate_api_key(api_key, label='api_key') if api_key else ''
        )
        if build_if_missing and cleaned_key:
            _download_and_save_global_catalog(
                cat_path, api_key=cleaned_key, base_url=base_url
            )

    def _load(path: Path) -> dict[str, Any]:
        with open_npz_archive(path) as z:
            gids = z['gauge_id']
            has_area = 'upstream_area_km2' in z.files
            has_ts = 'fetched_at' in z.files and len(z['fetched_at']) > 0
            return {
                'path': str(cat_path),
                'gauge_id': gids,
                'lat': z['lat'].astype(np.float32),
                'lon': z['lon'].astype(np.float32),
                'hybas_id': z['hybas_id'].astype(np.int64),
                'has_forecast': z['has_forecast'].astype(np.bool_),
                'quality_verified': z['quality_verified'].astype(np.bool_),
                'severity_rank': z['severity_rank'].astype(np.int8),
                'upstream_area_km2': (
                    z['upstream_area_km2'].astype(np.float32)
                    if has_area
                    else np.zeros(len(gids), dtype=np.float32)
                ),
                'fetched_at': int(z['fetched_at'][0]) if has_ts else 0,
            }

    return _CATALOG_MEM_CACHE.get_or_load(cat_path, _load, reject_empty=True)


def _pack_catalog_arrays(
    results: Sequence[Sequence[Any]],
) -> dict[str, np.ndarray]:
    """Deduplicate downloaded statuses and pack into typed NumPy arrays."""
    by_id: dict[str, tuple[float, float, Mapping[str, Any]]] = {}
    for sub in results:
        for st in sub:
            if not isinstance(st, Mapping):
                continue
            gid = str(st.get('gaugeId') or '').strip()
            coords = _parse_valid_lat_lon(st.get('gaugeLocation'))
            if gid and coords is not None:
                by_id[gid] = (coords[0], coords[1], st)

    gids = sorted(by_id)
    n = len(gids)
    lats, lons = np.empty(n, dtype=np.float32), np.empty(n, dtype=np.float32)
    hybas = np.zeros(n, dtype=np.int64)
    has_fc, q_ver = np.zeros(n, dtype=np.bool_), np.zeros(n, dtype=np.bool_)
    sev_rank = np.full(n, -1, dtype=np.int8)

    for i, gid in enumerate(gids):
        lats[i], lons[i], st = by_id[gid]
        if gid.startswith('hybas_') and gid[6:].isascii() and gid[6:].isdigit():
            hybas[i] = int(gid[6:])
        fc_rng = st.get('forecastTimeRange')
        has_rng = isinstance(fc_rng, Mapping) and any(fc_rng.values())
        has_fc[i] = (
            has_rng
            or normalize_floodhub_trend(st.get('forecastTrend')) != 'UNKNOWN'
        )
        q_ver[i] = bool(st.get('qualityVerified', False))
        sev_rank[i] = FH_SEVERITY_RANK.get(
            normalize_floodhub_severity(st.get('severity')), -1
        )

    max_len = max((len(g) for g in gids), default=1)
    return {
        'gauge_id': np.array(gids, dtype=f'U{max_len}'),
        'lat': lats,
        'lon': lons,
        'hybas_id': hybas,
        'has_forecast': has_fc,
        'quality_verified': q_ver,
        'severity_rank': sev_rank,
        'fetched_at': np.array([int(time.time())], dtype=np.int64),
    }


def _download_and_save_global_catalog(
    target_path: Path,
    *,
    api_key: str,
    base_url: str = FLOODHUB_BASE_URL,
    max_pages: int = _MAX_CATALOG_PAGES,
) -> None:
    """Download global FloodHub status tiles and persist atomically."""
    assert_no_symlink_in_path(target_path, label='FloodHub catalog path')
    cleaned_key = validate_api_key(api_key, label='api_key')
    cleaned_url = validate_https_url_for_credentials(
        base_url, cleaned_key, label='floodhub_base_url'
    ).rstrip('/')
    if max_pages <= 0:
        raise ValueError(f'`max_pages` must be positive, got {max_pages}.')

    tiles = [
        (lat0, lat1, float(lon0), float(lon0 + 60))
        for lon0 in range(-180, 180, 60)
        for lat0, lat1 in ((-90.0, 0.0), (0.0, 90.0))
    ]

    def _fetch_tile(tile: tuple[float, float, float, float]) -> list[Any]:
        with build_http_session(
            mount_http=not cleaned_key, disable_redirects=True
        ) as sess:
            pages = _iter_area_status_pages(
                sess,
                cleaned_url,
                tile,
                api_key=cleaned_key,
                timeout_s=_CATALOG_TIMEOUT_S,
                page_size=_CATALOG_PAGE_SIZE,
                include_non_verified=True,
                max_pages=max_pages,
                strict=True,
            )
            return [st for p in pages for st in (p.get('floodStatuses') or ())]

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        results = list(ex.map(_fetch_tile, tiles))

    arrays = _pack_catalog_arrays(results)
    assert_no_symlink_in_path(target_path, label='FloodHub catalog path')
    with atomic_write_path(target_path, suffix='.tmp.npz') as tmp_path:
        np.savez_compressed(tmp_path, **arrays)


class FloodHubClient(ThreadLocalSessionMixin):
    """Client for Google FloodHub FloodForecasting v1 REST endpoints."""

    def __init__(
        self,
        api_key: str,
        base_url: str = FLOODHUB_BASE_URL,
        timeout_s: float = DEFAULT_HTTP_TIMEOUT_S,
        session: requests.Session | None = None,
        cache_dir: Path | None = None,
    ) -> None:
        """Initialize the FloodHub HTTP client with header-based auth."""
        self.api_key = validate_api_key(api_key, label='api_key')
        self.base_url = validate_https_url_for_credentials(
            base_url, self.api_key, label='floodhub_base_url'
        ).rstrip('/')
        self.timeout_s = validate_timeout(timeout_s)
        self.cache_dir = cache_dir
        super().__init__(
            session=session,
            mount_http=not bool(self.api_key),
            disable_redirects=True,
        )

    def _load_catalog(self) -> dict[str, Any] | None:
        """Load the offline FloodHub gauge catalog if present in `cache_dir`."""
        return load_or_build_floodhub_catalog(
            self.cache_dir, api_key=self.api_key, base_url=self.base_url
        )

    def _get_json_or_none(
        self, url: str, params: Mapping[str, Any]
    ) -> Mapping[str, Any] | None:
        """Run an authenticated GET returning bounded JSON or `None` on 404."""
        return _request_floodhub_json(
            self.session,
            'GET',
            url,
            api_key=self.api_key,
            timeout_s=self.timeout_s,
            params=params,
            allow_404=True,
        )

    def search_gauges_bbox(  # noqa: PLR0913
        self,
        min_lat: float,
        min_lon: float,
        max_lat: float,
        max_lon: float,
        page_size: int = 100,
        *,
        include_non_verified: bool = True,
        max_pages: int = _DEFAULT_SEARCH_MAX_PAGES,
    ) -> list[dict[str, Any]]:
        """Query FloodHub gauges in a bbox (antimeridian-safe, paginated)."""
        if max_pages <= 0:
            raise ValueError(f'`max_pages` must be positive, got {max_pages}.')
        by_id: dict[str, dict[str, Any]] = {}
        for tile in _split_bbox_tiles(min_lat, min_lon, max_lat, max_lon):
            for payload in _iter_area_status_pages(
                self.session,
                self.base_url,
                tile,
                api_key=self.api_key,
                timeout_s=self.timeout_s,
                page_size=page_size,
                include_non_verified=include_non_verified,
                max_pages=max_pages,
                strict=False,
            ):
                for gauge in parse_floodhub_gauges_response(payload):
                    by_id[gauge['gauge_id']] = gauge
        return list(by_id.values())

    def fetch_forecast(
        self, gauge_id: str, now_utc: datetime | None = None
    ) -> dict[str, Any]:
        """Fetch 7-day forecast and thresholds for a FloodHub gauge."""
        gid, ref_now = _validate_gauge_id(gauge_id), _ensure_utc(now_utc)
        start_s = (ref_now - timedelta(days=7)).strftime('%Y-%m-%d')
        end_s = (ref_now + timedelta(days=1)).strftime('%Y-%m-%d')
        f_payload = self._get_json_or_none(
            f'{self.base_url}/gauges:queryGaugeForecasts',
            {
                'gaugeIds': gid,
                'issuedTimeStart': start_s,
                'issuedTimeEnd': end_s,
            },
        )
        m_payload = self._get_json_or_none(
            f'{self.base_url}/gaugeModels:batchGet',
            {'names': f'gaugeModels/{gid}'},
        )
        return parse_floodhub_forecast_response(
            f_payload, m_payload, gid, now_utc=ref_now
        )

    def fetch_flood_status(self, gauge_id: str) -> dict[str, Any] | None:
        """Fetch latest FloodHub flood status for `gauge_id`."""
        gid = _validate_gauge_id(gauge_id)
        payload = self._get_json_or_none(
            f'{self.base_url}/floodStatus:queryLatestFloodStatusByGaugeIds',
            {'gaugeIds': gid},
        )
        for st in (payload or {}).get('floodStatuses') or ():
            if isinstance(st, Mapping) and st.get('gaugeId') == gid:
                return dict(st)
        return None

    def lookup_cached_gauge(self, gauge_id: str) -> dict[str, Any] | None:
        """Look up a single FloodHub gauge in the local catalog in O(log N)."""
        if not gauge_id or (cat := self._load_catalog()) is None:
            return None
        gids = cat['gauge_id']
        pos = int(np.searchsorted(gids, gauge_id))
        if pos >= len(gids) or str(gids[pos]) != gauge_id:
            return None
        return _catalog_gauge_record(cat, pos, include_rank=True)

    def query_cached_gauges_bbox(  # noqa: PLR0913
        self,
        min_lat: float,
        min_lon: float,
        max_lat: float,
        max_lon: float,
        *,
        only_with_forecast: bool = True,
        min_area_km2: float = 0.0,
        limit: int = 2000,
        include_non_verified: bool = True,
    ) -> list[dict[str, Any]] | None:
        """Return pre-cached FloodHub gauges inside a bbox if available."""
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError(f'`limit` must be an integer >= 0, got {limit!r}.')
        if (cat := self._load_catalog()) is None:
            return None
        if limit == 0:
            return []
        mask = _catalog_bbox_mask(
            cat, min_lat, max_lat, _bbox_lon_spans(min_lon, max_lon)
        )
        if only_with_forecast:
            mask &= cat['has_forecast']
        if not include_non_verified:
            mask &= cat['quality_verified']
        if min_area_km2 > 0:
            mask &= (cat['upstream_area_km2'] >= min_area_km2) | (
                cat['hybas_id'] == 0
            )
        idxs = np.flatnonzero(mask)
        if len(idxs) > limit:
            idxs = idxs[np.argsort(-cat['upstream_area_km2'][idxs])[:limit]]
        return [_catalog_gauge_record(cat, int(idx)) for idx in idxs]

    def _find_nearest_in_catalog(
        self,
        cat: Mapping[str, Any],
        lat: float,
        lon: float,
        radius_km: float,
        *,
        target_area_km2: float | None,
    ) -> tuple[str | None, dict[str, Any] | None, float | None]:
        """Search the offline FloodHub catalog within `radius_km`."""
        min_lat, max_lat, lon_spans = _search_bbox_bounds(lat, lon, radius_km)
        cand_idx = np.flatnonzero(
            cat['has_forecast']
            & _catalog_bbox_mask(cat, min_lat, max_lat, lon_spans)
        )
        if len(cand_idx) == 0:
            return None, None, None

        parsed = parse_finite_float(target_area_km2)
        t_area = parsed if parsed is not None and parsed > 0.0 else None
        log_t = math.log10(max(t_area, _MIN_LOG_AREA_KM2)) if t_area else 0.0
        lats, lons, areas = cat['lat'], cat['lon'], cat['upstream_area_km2']
        best: tuple[float, float, int] | None = None
        for idx in cand_idx:
            d_km = haversine_km(lat, lon, float(lats[idx]), float(lons[idx]))
            if d_km > radius_km:
                continue
            score = d_km
            if t_area is not None:
                ga = float(areas[idx])
                pen = (
                    abs(math.log10(max(ga, _MIN_LOG_AREA_KM2)) - log_t)
                    if ga > 0.0
                    else _UNKNOWN_AREA_PENALTY
                )
                score = pen + _DIST_SCORE_WEIGHT * d_km
            if best is None or score < best[0]:
                best = (score, d_km, int(idx))

        if best is None:
            return None, None, None
        _, best_dist, best_idx = best
        return (
            str(cat['gauge_id'][best_idx]),
            _catalog_gauge_record(cat, best_idx, include_rank=False),
            round(best_dist, 2),
        )

    def _find_nearest_via_api(
        self, lat: float, lon: float, radius_km: float
    ) -> tuple[str | None, dict[str, Any] | None, float | None]:
        """Search live FloodHub area statuses within `radius_km`."""
        if not self.api_key:
            return None, None, None
        min_lat, max_lat, lon_spans = _search_bbox_bounds(lat, lon, radius_km)
        best: tuple[float, dict[str, Any]] | None = None
        for span_lo, span_hi in lon_spans:
            for g in self.search_gauges_bbox(
                min_lat, span_lo, max_lat, span_hi, include_non_verified=True
            ):
                glat, glon = (
                    parse_finite_float(g.get('lat')),
                    parse_finite_float(g.get('lon')),
                )
                if not g.get('gauge_id') or glat is None or glon is None:
                    continue
                d = haversine_km(lat, lon, glat, glon)
                if d <= radius_km and (best is None or d < best[0]):
                    best = (d, g)
        if best is None:
            return None, None, None
        dist_km, g = best
        meta = {k: g.get(k) for k in _LIVE_GAUGE_META_KEYS}
        return str(g['gauge_id']), meta, round(dist_km, 2)

    def find_nearest_gauge(
        self,
        lat: float,
        lon: float,
        radius_km: float = FLOODHUB_GAUGE_SEARCH_RADIUS_KM,
        *,
        target_area_km2: float | None = None,
    ) -> tuple[str | None, dict[str, Any] | None, float | None]:
        """Find closest FloodHub gauge with an active forecast within radius."""
        cat = self._load_catalog()
        if cat is not None:
            return self._find_nearest_in_catalog(
                cat, lat, lon, radius_km, target_area_km2=target_area_km2
            )
        return self._find_nearest_via_api(lat, lon, radius_km)

    def _resolve_fallback_status(
        self, gauge_id: str, meta: dict[str, Any], trend: str
    ) -> tuple[str, str, str, dict[str, Any]]:
        """Resolve severity & trend via live status first, then catalog."""
        try:
            status_obj = self.fetch_flood_status(gauge_id)
        except (requests.RequestException, ValueError):
            status_obj = None
        st = status_obj if isinstance(status_obj, Mapping) else {}
        live_sev = normalize_floodhub_severity(st.get('severity'))
        live_trend = normalize_floodhub_trend(st.get('forecastTrend'))
        updated_meta = meta
        if st and not updated_meta:
            coords = _parse_valid_lat_lon(st.get('gaugeLocation'))
            if coords is not None:
                updated_meta = {
                    'lat': coords[0],
                    'lon': coords[1],
                    'quality_verified': st.get('qualityVerified'),
                }

        def _pick_trend(cand: str) -> str:
            return cand if cand != 'UNKNOWN' else trend

        if live_sev != 'UNKNOWN':
            return (
                live_sev,
                _pick_trend(live_trend),
                'floodhub_flood_status',
                updated_meta,
            )
        cat_sev = normalize_floodhub_severity(updated_meta.get('severity'))
        if cat_sev != 'UNKNOWN':
            cat_tr = normalize_floodhub_trend(
                updated_meta.get('forecast_trend')
            )
            return (
                cat_sev,
                _pick_trend(cat_tr),
                'floodhub_catalog',
                updated_meta,
            )
        return 'UNKNOWN', _pick_trend(live_trend), 'unavailable', updated_meta

    def enrich_forecast_status(  # noqa: PLR0913
        self,
        gauge_id: str,
        forecast: Mapping[str, Any],
        *,
        lat: float | None = None,
        lon: float | None = None,
        gauge_meta: dict[str, Any] | None = None,
        dist_km: float | None = None,
    ) -> dict[str, Any]:
        """Enrich a FloodHub forecast payload with severity, trend, and meta."""
        meta = dict(gauge_meta or self.lookup_cached_gauge(gauge_id) or {})
        severity, trend = derive_floodhub_severity_from_forecast(forecast)
        if severity != 'UNKNOWN':
            sev_source = 'derived_from_forecast_and_thresholds'
        else:
            severity, trend, sev_source, meta = self._resolve_fallback_status(
                gauge_id, meta, trend
            )

        mlat, mlon = (
            parse_finite_float(meta.get('lat')),
            parse_finite_float(meta.get('lon')),
        )
        has_loc = mlat is not None and mlon is not None
        qlat, qlon = parse_finite_float(lat), parse_finite_float(lon)
        if (
            dist_km is None
            and has_loc
            and qlat is not None
            and qlon is not None
        ):
            dist_km = round(haversine_km(qlat, qlon, mlat, mlon), 2)

        return {
            **forecast,
            'severity': severity,
            'severity_rank': FH_SEVERITY_RANK.get(severity, -1),
            'trend': trend,
            'severity_source': sev_source,
            'gauge_location': {'lat': mlat, 'lon': mlon} if has_loc else None,
            'distance_km': dist_km,
            'quality_verified': meta.get('quality_verified'),
        }


__all__ = [
    'FH_SEVERITY_MAP',
    'FH_SEVERITY_RANK',
    'FH_TREND_MAP',
    'FLOODHUB_GAUGE_SEARCH_RADIUS_KM',
    'FloodHubClient',
    'derive_floodhub_severity_from_forecast',
    'load_or_build_floodhub_catalog',
    'normalize_floodhub_severity',
    'normalize_floodhub_trend',
    'parse_floodhub_forecast_response',
    'parse_floodhub_gauges_response',
]
