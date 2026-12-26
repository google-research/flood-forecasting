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

"""Real-time forecast flow status and exceedance enrichment for MaaS.

Maintains an in-memory and atomically disk-backed live forecast cache for all
three `openhydronet.maas` providers (`floodhub`, `geoglows`, `glofas`) and
populates uncached viewport reaches asynchronously in bounded background
batches so `/api/maas/network` responds quickly while coloring river segments
with real-time forecast exceedance classes.
"""

from __future__ import annotations

import atexit
import concurrent.futures
import contextlib
import io
import json
import logging
import math
import re
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from http import HTTPStatus
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, NoReturn

import numpy as np
import requests

import frontend.config as _frontend_config
from frontend.config import FLOODHUB_BASE_URL, GLOFAS_OWS_URL
from frontend.config import (
    GEOGLOWS_ARCGIS_LIVEFEEDS_URL as ARCGIS_GAUGES_QUERY_URL,
)
from frontend.maas_engine import load_default_floodhub_key
from frontend.maas_pyramids import (
    CORRUPT_ARCHIVE_ERRORS,
    MODEL_CANONICAL_SUBDIR,
    validate_model,
)
from openhydronet.maas.config import (
    GLOFAS_RES_DEG,
    MIN_LON,
    PROVIDERS,
    parse_finite_float,
    parse_int,
    parse_iso_utc,
)
from openhydronet.maas.floodhub import (
    parse_floodhub_forecast_response,
    validate_gauge_id,
)
from openhydronet.maas.geoglows import lookup_cached_geoglows_return_periods
from openhydronet.utils.file_paths import atomic_write_path
from openhydronet.utils.http import (
    DEFAULT_MAX_JSON_BYTES,
    build_http_session,
    close_response,
    read_bounded_bytes,
    read_bounded_json,
    sanitize_secret_text,
)
from openhydronet.utils.safety import (
    assert_no_symlink_components,
    is_link_or_junction,
    read_nofollow_regular_bytes,
    validate_public_https_url,
    validate_safe_directory,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

logger = logging.getLogger(__name__)

_CACHE_MODELS: tuple[str, ...] = ('floodhub', 'geoglows')

_LIVE_TTL_S: float = 1800.0
_DISK_SAVE_MIN_INTERVAL_S: float = 15.0
_OUTAGE_BACKOFF_S: float = 60.0
_NEGATIVE_CACHE_TTL_S: float = 300.0
_MAX_CACHE_ENTRIES_PER_PROVIDER: int = 50_000
_MAX_DISK_CACHE_BYTES: int = 32 * 1024 * 1024
_MAX_OWS_PNG_BYTES: int = 32 * 1024 * 1024
_JSON_READ_DEADLINE_S: float = 30.0
_OWS_READ_DEADLINE_S: float = 45.0
_HTTP_TIMEOUT_S: float = 12.0
_ARCGIS_BATCH_TIMEOUT_S: float = 15.0
_ARCGIS_GLOBAL_TIMEOUT_S: float = 10.0
_OWS_HTTP_TIMEOUT_S: float = 15.0
_ARCGIS_MAX_PAGES: int = 10
_BG_MAX_WORKERS: int = 4

_GLOFAS_OWS_HEIGHT: int = 2700
_GLOFAS_OWS_WIDTH: int = 7200
_GLOFAS_OWS_TILE_WIDTH: int = _GLOFAS_OWS_WIDTH // 2
GLOFAS_OWS_TOP_LAT: float = 75.0
GLOFAS_OWS_LEFT_LON: float = MIN_LON
GLOFAS_OWS_RES_DEG: float = GLOFAS_RES_DEG
_GLOFAS_OWS_WMS_LAYER: str = 'sumAL41EGE'
_GLOFAS_OWS_RGBA_CHANNELS: int = 4

# ECMWF GloFAS WMS `sumAL41EGE` RGBA thresholds:
# yellow -> rank 1 (>=2-yr), red -> rank 2 (>=5-yr), purple -> rank 3 (>=20-yr).
_OWS_ALPHA_MIN: int = 30
_OWS_PURPLE_R_MIN: int = 120
_OWS_PURPLE_B_MIN: int = 140
_OWS_PURPLE_BG_DIFF: int = 30
_OWS_RED_R_MIN: int = 190
_OWS_RED_G_MAX: int = 170
_OWS_RED_RG_DIFF: int = 50
_OWS_YELLOW_R_MIN: int = 180
_OWS_YELLOW_G_MIN: int = 160
_OWS_YELLOW_B_MAX: int = 120
_OWS_DILATION_KERNEL: int = 3

_MAX_SAMPLE_VERTICES: int = 5
_MIN_POLYLINE_VERTICES: int = 2
_MIN_COORD_DIM: int = 2
_MAX_FLOODHUB_IN_FLIGHT: int = 2000
_MAX_FLOODHUB_BATCH_SUBMIT: int = 1250
_FLOODHUB_CHUNK_SIZE: int = 40
_MAX_GEOGLOWS_IN_FLIGHT: int = 3000
_MAX_GEOGLOWS_BATCH_SUBMIT: int = 2200
_GEOGLOWS_CHUNK_SIZE: int = 500
_MIN_GLOBAL_GEOGLOWS_CACHE: int = 50

# Canonical exceedance ranks aligned with `EXCEEDANCE_CLASSES`:
# 1: >= 2-yr, 2: >= 5-yr, 3: >= 20-yr, 4: >= 100-yr.
_RP_RANK_1: int = 1
_RP_RANK_2: int = 2
_RP_RANK_3: int = 3
_RP_RANK_4: int = 4
_RP_YEARS_2: int = 2
_RP_YEARS_5: int = 5
_RP_YEARS_20: int = 20
_RP_YEARS_100: int = 100

_Q5_FALLBACK_FACTOR: float = 1.66
_Q20_Q2_FALLBACK_FACTOR: float = 2.50
_Q20_Q5_FALLBACK_FACTOR: float = 1.50
_FLOW_RATIO_KNOTS: tuple[float, ...] = (0.0, 0.12, 0.32, 0.65, 0.85, 1.00)
_STYLING_SCORE_KNOTS: tuple[float, ...] = (
    2.0,
    25.0,
    50.0,
    75.0,
    84.0,
    90.0,
    95.0,
    99.0,
    99.9,
)
_RANK_MIN_STYLING_SCORE: Mapping[int, float] = MappingProxyType(
    {
        _RP_RANK_1: 91.0,
        _RP_RANK_2: 96.0,
        _RP_RANK_3: 99.3,
        _RP_RANK_4: 99.8,
    }
)

_SECRET_QUERY_RE = re.compile(
    r'([?&](?:api_?key|key|token|access_token)=)([^&\s\'"#]+)',
    re.IGNORECASE,
)
_DEADLINE_TIMEOUT_MSG: str = 'HTTP response read deadline exceeded.'
_WORKER_ERRORS = (
    requests.RequestException,
    TimeoutError,
    ValueError,
    TypeError,
    RuntimeError,
    OSError,
)
_GLOFAS_OWS_URL = GLOFAS_OWS_URL
_ARCGIS_GEOGLOWS_URL = ARCGIS_GAUGES_QUERY_URL
_FLOODHUB_BASE_URL = FLOODHUB_BASE_URL


class _StaleCacheWriteError(Exception):
    """Abort an atomic disk write when cache generation changed mid-flight."""


@dataclass
class _LiveStatusState:
    """Thread-safe container for live status caches, backoffs, and workers."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    disk_io_lock: threading.RLock = field(default_factory=threading.RLock)
    live_status: dict[str, dict[str, dict[str, Any]]] = field(
        default_factory=lambda: {'floodhub': {}, 'geoglows': {}}
    )
    in_flight: dict[str, set[str]] = field(
        default_factory=lambda: {'floodhub': set(), 'geoglows': set()}
    )
    missing_until: dict[str, dict[str, float]] = field(
        default_factory=lambda: {'floodhub': {}, 'geoglows': {}}
    )
    backoff_until: dict[str, float] = field(
        default_factory=lambda: dict.fromkeys(PROVIDERS, 0.0)
    )
    generation: dict[str, int] = field(
        default_factory=lambda: dict.fromkeys(PROVIDERS, 0)
    )
    last_refresh_ts: dict[str, float] = field(
        default_factory=lambda: dict.fromkeys(PROVIDERS, 0.0)
    )
    executor: concurrent.futures.ThreadPoolExecutor | None = None
    disk_loaded_dir: Path | None = None
    last_disk_save: float = float('-inf')
    glofas_ows_grid: np.ndarray | None = None
    glofas_ows_ts: float = 0.0
    glofas_ows_in_flight: bool = False


_STATE = _LiveStatusState()


def _disk_cache_path() -> Path:
    """Return the path to the JSON live network status cache file."""
    return Path(_frontend_config.CACHE_DIR) / 'live_network_status_v1.json'


def _glofas_ows_cache_path() -> Path:
    """Return the path to the compressed GloFAS OWS rank grid cache file."""
    return Path(_frontend_config.CACHE_DIR) / 'glofas_ows_rank_grid_v1.npz'


def _validate_live_model(model: str) -> str:
    """Validate that `model` is a supported MaaS live-status provider."""
    return validate_model(model, label='live-status model')


def _is_valid_gauge_id(gauge_id: str) -> bool:
    """Return True if `gauge_id` is safe against path and query injection."""
    try:
        return validate_gauge_id(gauge_id) == gauge_id
    except (TypeError, ValueError):
        return False


def _scrub_log_text(text: str, secret: str = '') -> str:
    """Redact active FloodHub API keys and secret query parameters."""
    cleaned = sanitize_secret_text(text, secret) if secret else text
    return _SECRET_QUERY_RE.sub(r'\1***', cleaned)


def _header_value(headers: Any, name: str) -> str:  # noqa: ANN401
    """Look up HTTP header `name` case-insensitively across `headers`."""
    if not isinstance(headers, Mapping):
        return ''
    target = name.lower()
    for key, val in headers.items():
        if isinstance(key, str) and key.lower() == target:
            return '' if val is None else str(val)
    return ''


def _reject_json_constant(token: str) -> NoReturn:
    """Reject non-RFC-8259 JSON constants (`NaN`, `Infinity`, `-Infinity`)."""
    raise ValueError(f'Non-standard JSON constant {token!r} is not allowed.')


def _check_http_response(resp: requests.Response, label: str) -> None:
    """Reject redirects and non-2xx HTTP statuses."""
    status = getattr(resp, 'status_code', None)
    if (
        isinstance(status, int)
        and HTTPStatus.MULTIPLE_CHOICES <= status < HTTPStatus.BAD_REQUEST
    ):
        raise ValueError(f'Refused HTTP redirect ({status}) for {label}.')
    if not getattr(resp, 'ok', False):
        raise RuntimeError(f'{label} returned HTTP status {status}.')


def _read_bounded_json_with_deadline(
    resp: requests.Response,
    *,
    deadline: float,
    max_bytes: int = DEFAULT_MAX_JSON_BYTES,
) -> Any:  # noqa: ANN401
    """Read bounded JSON while enforcing a monotonic wall-clock deadline."""
    return read_bounded_json(
        resp,
        max_bytes=max_bytes,
        deadline=deadline,
        timeout_msg=_DEADLINE_TIMEOUT_MSG,
    )


def _read_local_file_bounded(
    path: Path,
    *,
    max_bytes: int,
    label: str,
) -> bytes:
    """Read a regular, non-symlink local file up to `max_bytes` bytes."""
    return read_nofollow_regular_bytes(path, max_bytes=max_bytes, label=label)


def _log_future_exception(future: concurrent.futures.Future[Any]) -> None:
    """Log any uncaught exception raised by a background worker future."""
    if future.cancelled():
        return
    exc = future.exception()
    if exc is not None:
        api_key = load_default_floodhub_key()
        detail = _scrub_log_text(f'{type(exc).__name__}: {exc}', api_key)
        logger.error('Live status background worker failed. %s', detail)


def _submit_worker_locked(
    fn: Any,  # noqa: ANN401
    *args: Any,  # noqa: ANN401
) -> concurrent.futures.Future[Any]:
    """Lazily initialize the worker pool and submit `fn(*args)` with logging."""
    if _STATE.executor is None:
        _STATE.executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=_BG_MAX_WORKERS,
            thread_name_prefix='maas-live-net',
        )
    future = _STATE.executor.submit(fn, *args)
    future.add_done_callback(_log_future_exception)
    return future


def shutdown_live_status_executor(*, wait: bool = False) -> None:
    """Shut down the lazy background live-status worker executor.

    Args:
        wait: If True, block until currently running worker tasks finish.
    """
    cancel_futures = not wait
    with _STATE.lock:
        executor = _STATE.executor
        _STATE.executor = None
        if cancel_futures:
            for provider in _STATE.generation:
                _STATE.generation[provider] += 1
            for bucket in _STATE.in_flight.values():
                bucket.clear()
            _STATE.glofas_ows_in_flight = False
    if executor is not None:
        executor.shutdown(wait=wait, cancel_futures=cancel_futures)


atexit.register(shutdown_live_status_executor)


def _prune_timed_dict[K, V](
    table: dict[K, V],
    *,
    is_expired: Callable[[V], bool],
    sort_key: Callable[[V], float],
) -> None:
    """Evict expired entries and trim `table` to the per-provider cap."""
    for k in [k for k, v in table.items() if is_expired(v)]:
        del table[k]
    if len(table) > _MAX_CACHE_ENTRIES_PER_PROVIDER:
        excess = len(table) - _MAX_CACHE_ENTRIES_PER_PROVIDER
        for k in sorted(table, key=lambda key: sort_key(table[key]))[:excess]:
            del table[k]


def _prune_provider_cache_locked(
    model: str,
    cutoff: float,
    mono_now: float | None = None,
) -> None:
    """Evict expired entries and cap cache size for `model`."""
    if model not in _STATE.live_status:
        return

    def _entry_ts(val: Mapping[str, Any]) -> float:
        return parse_finite_float(val.get('ts')) or 0.0

    _prune_timed_dict(
        _STATE.live_status[model],
        is_expired=lambda v: _entry_ts(v) < cutoff,
        sort_key=_entry_ts,
    )
    now_m = time.monotonic() if mono_now is None else mono_now
    _prune_timed_dict(
        _STATE.missing_until[model],
        is_expired=lambda exp: exp <= now_m,
        sort_key=lambda exp: exp,
    )


def _record_backoff(model: str, expected_gen: int) -> None:
    """Set a per-provider outage cooldown unless cache generation changed."""
    with _STATE.lock:
        if _STATE.generation[model] == expected_gen:
            _STATE.backoff_until[model] = time.monotonic() + _OUTAGE_BACKOFF_S


def _commit_provider_batch(
    model: str,
    expected_gen: int,
    updates: Mapping[str, dict[str, Any]],
    missing: Sequence[str] = (),
) -> bool:
    """Commit batch results if `expected_gen` still matches; return if live."""
    mono_now = time.monotonic()
    now_ts = time.time()
    cutoff = now_ts - _LIVE_TTL_S
    with _STATE.lock:
        if _STATE.generation[model] != expected_gen:
            return False
        _STATE.backoff_until[model] = 0.0
        if updates:
            _STATE.live_status[model].update(updates)
            for key in updates:
                _STATE.missing_until[model].pop(key, None)
            _STATE.last_refresh_ts[model] = now_ts
        for key in missing:
            _STATE.missing_until[model][key] = mono_now + _NEGATIVE_CACHE_TTL_S
        _prune_provider_cache_locked(model, cutoff, mono_now)
    return True


def _resolve_monotonic_thresholds(
    q2: object,
    q5: object,
    q20: object,
    q100: object = None,
    *,
    require_positive: bool = True,
) -> tuple[float | None, float | None, float | None, float | None]:
    """Validate strictly increasing supplied thresholds without fabrication."""
    resolved: list[float | None] = []
    prev_max: float | None = None
    for raw in (q2, q5, q20, q100):
        val = parse_finite_float(raw)
        if val is None or (require_positive and val <= 0.0):
            resolved.append(None)
            continue
        if prev_max is not None and val <= prev_max:
            resolved.append(None)
            continue
        resolved.append(val)
        prev_max = val
    return resolved[0], resolved[1], resolved[2], resolved[3]


def _rank_from_thresholds(  # noqa: PLR0913, PLR0917
    val: float,
    t2: float | None,
    t5: float | None,
    t20: float | None,
    t100: float | None,
    min_rank: int,
) -> int:
    """Compute canonical exceedance rank (0..4) from supplied thresholds."""
    rank = next(
        (
            r
            for thresh, r in (
                (t100, _RP_RANK_4),
                (t20, _RP_RANK_3),
                (t5, _RP_RANK_2),
                (t2, _RP_RANK_1),
            )
            if thresh is not None and val >= thresh
        ),
        0,
    )
    return max(rank, int(min_rank))


def compute_live_flow_metrics(  # noqa: PLR0913, PLR0917
    q_flow: float,
    q2: float,
    q5: float = 0.0,
    q20: float = 0.0,
    min_rank: int = 0,
    q100: float = 0.0,
) -> dict[str, Any]:
    """Convert real-time discharge and return-period thresholds to rank metrics.

    Exceedance ranks align with `EXCEEDANCE_CLASSES`: `0` (< 2-yr), `1`
    (>= 2-yr), `2` (>= 5-yr), `3` (>= 20-yr), and `4` (>= 100-yr) and are
    classified strictly against supplied monotonic positive thresholds without
    fabricating missing return periods. The `flow_percentile` field is a
    synthetic visual styling score (1.0-99.9) interpolated from `Q / Q2` and
    fallback ratio knots for map styling, not an empirical flow-duration
    percentile. Non-finite `q_flow` values remain `None` (never coerced to
    `0.0`).

    Args:
        q_flow: Real-time discharge in m³/s (or `NaN` when unavailable).
        q2: Two-year return-period threshold in m³/s (0 if absent).
        q5: Five-year return-period threshold in m³/s (0 if absent).
        q20: Twenty-year return-period threshold in m³/s (0 if absent).
        min_rank: Minimum exceedance rank floor from upstream provider alerts.
        q100: Hundred-year return-period threshold in m³/s (0 if absent).

    Returns:
        Dictionary with `flow_percentile`, `exceedance_rank`,
        `current_flow_m3s`, `return_period_2yr`, and UTC epoch `ts`.
    """
    q2_val, q5_val, q20_val, q100_val = _resolve_monotonic_thresholds(
        q2, q5, q20, q100, require_positive=True
    )
    qf_raw = parse_finite_float(q_flow)
    if qf_raw is None:
        return {
            'flow_percentile': None,
            'exceedance_rank': max(0, int(min_rank)),
            'current_flow_m3s': None,
            'return_period_2yr': (
                round(q2_val, 2) if q2_val is not None else None
            ),
            'ts': time.time(),
        }

    qf = max(0.0, qf_raw)
    rank = _rank_from_thresholds(
        qf, q2_val, q5_val, q20_val, q100_val, min_rank
    )
    if q2_val is not None:
        r = qf / q2_val
        r5 = (
            max(1.05, q5_val / q2_val)
            if q5_val is not None
            else _Q5_FALLBACK_FACTOR
        )
        r20 = (
            max(r5 + 0.10, q20_val / q2_val)
            if q20_val is not None
            else max(_Q20_Q2_FALLBACK_FACTOR, _Q20_Q5_FALLBACK_FACTOR * r5)
        )
        pct = float(
            np.interp(
                r,
                (*_FLOW_RATIO_KNOTS, r5, r20, r20 * 1.5),
                _STYLING_SCORE_KNOTS,
            )
        )
    else:
        pct = 50.0 if qf > 0.0 else 5.0

    min_pct = _RANK_MIN_STYLING_SCORE.get(min(rank, _RP_RANK_4))
    if min_pct is not None:
        pct = max(pct, min_pct)

    return {
        'flow_percentile': round(min(max(pct, 1.0), 99.9), 1),
        'exceedance_rank': int(rank),
        'current_flow_m3s': round(qf, 2),
        'return_period_2yr': round(q2_val, 2) if q2_val is not None else None,
        'ts': time.time(),
    }


def _safe_unlink_cache_file(path: Path, *, label: str) -> None:
    """Unlink a cache file inside a validated non-symlink directory."""
    try:
        validate_safe_directory(path.parent, label=f'{label} directory')
        assert_no_symlink_components(path, label=label)
        path.unlink(missing_ok=True)
    except (OSError, ValueError) as exc:
        logger.warning('Failed to remove %s (%s): %s', label, path, exc)


def clear_live_status_cache(model: str | None = None) -> None:
    """Clear cached live network flow status for `model` (or all if `None`).

    Args:
        model: Provider name (`'floodhub'`, `'geoglows'`, `'glofas'`), or
            `None` to clear every provider and delete disk caches.

    Raises:
        ValueError: If `model` is not `None` and not a known MaaS provider.
    """
    if model is not None:
        _validate_live_model(model)
        _ensure_disk_cache_loaded()

    clear_ows = model in (None, 'glofas')
    targets = PROVIDERS if model is None else (model,)
    with _STATE.disk_io_lock:
        with _STATE.lock:
            if model is None:
                _STATE.disk_loaded_dir = Path(_frontend_config.CACHE_DIR)
                _STATE.last_disk_save = float('-inf')
            for m in targets:
                _STATE.generation[m] += 1
                _STATE.last_refresh_ts[m] = 0.0
                _STATE.backoff_until[m] = 0.0
                if m in _STATE.live_status:
                    _STATE.live_status[m].clear()
                    _STATE.in_flight[m].clear()
                    _STATE.missing_until[m].clear()
            if clear_ows:
                _STATE.glofas_ows_grid = None
                _STATE.glofas_ows_ts = 0.0
                _STATE.glofas_ows_in_flight = False

        if clear_ows:
            _safe_unlink_cache_file(
                _glofas_ows_cache_path(), label='GloFAS OWS cache file'
            )
        if model is None:
            _safe_unlink_cache_file(
                _disk_cache_path(), label='live status JSON cache file'
            )
        elif model in _CACHE_MODELS:
            _maybe_save_disk_cache(force=True)


def get_active_flood_keys(model: str) -> set[str]:
    """Return cached reach keys with `exceedance_rank >= 1` for `model`."""
    _validate_live_model(model)
    if model not in _CACHE_MODELS:
        return set()
    _ensure_disk_cache_loaded()
    cutoff = time.time() - _LIVE_TTL_S
    with _STATE.lock:
        _prune_provider_cache_locked(model, cutoff)
        return {
            k
            for k, v in _STATE.live_status[model].items()
            if (parse_int(v.get('exceedance_rank')) or 0) >= _RP_RANK_1
        }


def get_glofas_ows_grid() -> np.ndarray | None:
    """Return cached 0.05-deg `(2700, 7200)` GloFAS exceedance rank grid."""
    _ensure_disk_cache_loaded()
    with _STATE.lock:
        if (
            _STATE.glofas_ows_grid is not None
            and (time.time() - _STATE.glofas_ows_ts) <= _LIVE_TTL_S
        ):
            return _STATE.glofas_ows_grid
    return None


def get_last_refresh_iso(model: str) -> str | None:
    """Return ISO-8601 UTC timestamp of the newest live entry for `model`."""
    _validate_live_model(model)
    _ensure_disk_cache_loaded()
    with _STATE.lock:
        tbl = _STATE.live_status.get(model) or {}
        ts = max(
            (parse_finite_float(v.get('ts')) or 0.0 for v in tbl.values()),
            default=0.0,
        )
        ts = max(ts, _STATE.last_refresh_ts.get(model, 0.0))
        if model == 'glofas':
            ts = max(ts, _STATE.glofas_ows_ts)
    if ts <= 0.0:
        return None
    return datetime.fromtimestamp(ts, tz=UTC).strftime('%Y-%m-%dT%H:%M:%SZ')


def _load_json_disk_cache_locked(cutoff: float) -> None:
    """Populate `_STATE.live_status` from `_disk_cache_path()` safely."""
    disk_path = _disk_cache_path()
    try:
        raw_bytes = _read_local_file_bounded(
            disk_path,
            max_bytes=_MAX_DISK_CACHE_BYTES,
            label='live status JSON cache',
        )
        if not raw_bytes:
            return
        raw = json.loads(
            raw_bytes.decode('utf-8'),
            parse_constant=_reject_json_constant,
        )
    except FileNotFoundError:
        return
    except (
        OSError,
        json.JSONDecodeError,
        UnicodeDecodeError,
        ValueError,
    ) as exc:
        logger.warning(
            'Ignoring corrupt live status JSON cache %s: %s', disk_path, exc
        )
        return

    if not isinstance(raw, dict):
        logger.warning(
            'Ignoring malformed live status JSON cache %s.', disk_path
        )
        return
    for model, table in raw.items():
        if model not in _STATE.live_status or not isinstance(table, dict):
            continue
        for k, v in table.items():
            if not isinstance(v, dict):
                continue
            ts_val = parse_finite_float(v.get('ts'))
            if (
                ts_val is not None
                and ts_val >= cutoff
                and parse_int(v.get('exceedance_rank')) is not None
            ):
                _STATE.live_status[model][str(k)] = v
        _prune_provider_cache_locked(model, cutoff)


def _parse_ows_archive_bytes(
    raw_bytes: bytes,
    cutoff: float,
) -> tuple[np.ndarray, float] | None:
    """Validate and extract `(rank_grid, ts)` from an OWS `.npz` buffer."""
    loaded = np.load(io.BytesIO(raw_bytes), allow_pickle=False)
    if not isinstance(loaded, np.lib.npyio.NpzFile):
        close_fn = getattr(loaded, 'close', None)
        if callable(close_fn):
            close_fn()
        raise TypeError('Expected .npz archive for GloFAS OWS cache.')
    with loaded as z:
        if 'ts' not in z.files or 'rank_grid' not in z.files:
            raise KeyError('Missing ts or rank_grid in GloFAS OWS cache.')
        ts_arr = z['ts']
        if ts_arr.size == 0:
            raise ValueError('Empty ts array in GloFAS OWS cache.')
        ts_val = parse_finite_float(ts_arr.flat[0])
        if ts_val is None or ts_val < cutoff:
            return None
        rank_grid = z['rank_grid']
        expected_shape = (_GLOFAS_OWS_HEIGHT, _GLOFAS_OWS_WIDTH)
        if rank_grid.shape != expected_shape:
            raise ValueError(
                f'Unexpected GloFAS OWS cache shape {rank_grid.shape}; '
                f'expected {expected_shape}.'
            )
        return rank_grid.astype(np.uint8, copy=False), ts_val


def _load_ows_disk_cache_locked(cutoff: float) -> None:
    """Populate `_STATE.glofas_ows_grid` from `_glofas_ows_cache_path()`."""
    ows_path = _glofas_ows_cache_path()
    try:
        raw_bytes = _read_local_file_bounded(
            ows_path,
            max_bytes=_MAX_DISK_CACHE_BYTES,
            label='GloFAS OWS rank grid cache',
        )
        if not raw_bytes:
            return
        parsed = _parse_ows_archive_bytes(raw_bytes, cutoff)
    except FileNotFoundError:
        return
    except CORRUPT_ARCHIVE_ERRORS as exc:
        logger.warning(
            'Ignoring corrupt GloFAS OWS cache %s: %s', ows_path, exc
        )
        return
    if parsed is not None:
        _STATE.glofas_ows_grid, _STATE.glofas_ows_ts = parsed


def _ensure_disk_cache_loaded() -> None:
    """Lazily populate in-memory live status tables from disk cache if valid."""
    cache_dir = Path(_frontend_config.CACHE_DIR)
    if _STATE.disk_loaded_dir == cache_dir:
        return
    with _STATE.disk_io_lock, _STATE.lock:
        if _STATE.disk_loaded_dir == cache_dir:
            return
        cutoff = time.time() - _LIVE_TTL_S
        _load_json_disk_cache_locked(cutoff)
        _load_ows_disk_cache_locked(cutoff)
        _STATE.disk_loaded_dir = cache_dir


def _generations_match_locked(expected_gens: Mapping[str, int]) -> bool:
    """Return True if all provider generations still match `expected_gens`."""
    return all(_STATE.generation[m] == gen for m, gen in expected_gens.items())


def _assert_generations_match(expected_gens: Mapping[str, int]) -> None:
    """Raise `_StaleCacheWriteError` if any provider generation changed."""
    with _STATE.lock:
        if not _generations_match_locked(expected_gens):
            raise _StaleCacheWriteError


def _snapshot_live_cache_for_disk(
    *,
    force: bool,
    mono_now: float,
    expected_model: str | None,
    expected_gen: int | None,
) -> tuple[dict[str, dict[str, dict[str, Any]]], dict[str, int]] | None:
    """Capture a pruned cache snapshot and provider generations if due."""
    with _STATE.lock:
        if (
            expected_model is not None
            and expected_gen is not None
            and _STATE.generation[expected_model] != expected_gen
        ):
            return None
        if (
            not force
            and mono_now - _STATE.last_disk_save < _DISK_SAVE_MIN_INTERVAL_S
        ):
            return None
        cutoff = time.time() - _LIVE_TTL_S
        expected_gens = {m: _STATE.generation[m] for m in _CACHE_MODELS}
        snapshot: dict[str, dict[str, dict[str, Any]]] = {}
        for m in _CACHE_MODELS:
            _prune_provider_cache_locked(m, cutoff, mono_now)
            snapshot[m] = dict(_STATE.live_status[m])
        return snapshot, expected_gens


def _atomic_save_if_fresh(  # noqa: PLR0913
    path: Path,
    *,
    suffix: str,
    dir_label: str,
    label: str,
    expected_gens: Mapping[str, int],
    write_fn: Callable[[Path], Any],
    throttle: bool = False,
    update_last_save: bool = False,
) -> bool:
    """Atomically write `path` under `_STATE.disk_io_lock` if still fresh."""
    with _STATE.disk_io_lock:
        with _STATE.lock:
            stale = not _generations_match_locked(expected_gens)
            throttled = (
                throttle
                and time.monotonic() - _STATE.last_disk_save
                < _DISK_SAVE_MIN_INTERVAL_S
            )
        if stale or throttled:
            return False
        try:
            validate_safe_directory(path.parent, label=dir_label)
            assert_no_symlink_components(path, label=label)
            with atomic_write_path(path, suffix=suffix) as tmp_path:
                write_fn(tmp_path)
                _assert_generations_match(expected_gens)
        except _StaleCacheWriteError:
            return False
        except (OSError, ValueError) as exc:
            logger.warning('Failed to save %s %s: %s', label, path, exc)
            return False
        if update_last_save:
            with _STATE.lock:
                _STATE.last_disk_save = time.monotonic()
        return True


def _maybe_save_disk_cache(
    *,
    force: bool = False,
    expected_model: str | None = None,
    expected_gen: int | None = None,
) -> None:
    """Persist non-expired live status entries to disk atomically."""
    mono_now = time.monotonic()
    if (
        not force
        and mono_now - _STATE.last_disk_save < _DISK_SAVE_MIN_INTERVAL_S
    ):
        return
    captured = _snapshot_live_cache_for_disk(
        force=force,
        mono_now=mono_now,
        expected_model=expected_model,
        expected_gen=expected_gen,
    )
    if captured is None:
        return
    snapshot, expected_gens = captured

    disk_path = _disk_cache_path()
    try:
        serialized = json.dumps(snapshot, allow_nan=False)
    except ValueError as exc:
        logger.warning(
            'Failed to serialize live status JSON cache %s: %s', disk_path, exc
        )
        return

    _atomic_save_if_fresh(
        disk_path,
        suffix='.tmp.json',
        dir_label='live status cache directory',
        label='live status JSON cache',
        expected_gens=expected_gens,
        write_fn=lambda tmp: tmp.write_text(serialized, encoding='utf-8'),
        throttle=not force,
        update_last_save=True,
    )


def _save_ows_disk_cache(
    dilated: np.ndarray,
    now_ts: float,
    expected_gen: int | None = None,
) -> None:
    """Atomically save the GloFAS OWS rank grid archive to disk."""
    with _STATE.lock:
        target_gen = (
            _STATE.generation['glofas']
            if expected_gen is None
            else expected_gen
        )
        if _STATE.generation['glofas'] != target_gen:
            return

    _atomic_save_if_fresh(
        _glofas_ows_cache_path(),
        suffix='.tmp.npz',
        dir_label='GloFAS OWS cache directory',
        label='GloFAS OWS cache file',
        expected_gens={'glofas': target_gen},
        write_fn=lambda tmp: np.savez_compressed(
            tmp,
            rank_grid=dilated,
            ts=np.asarray([now_ts], dtype=np.float64),
        ),
    )


def _find_geoglows_rp_file() -> Path | None:
    """Locate a non-empty `geoglows_return_periods_v1.npz` across data dirs."""
    filename = 'geoglows_return_periods_v1.npz'
    subdir = MODEL_CANONICAL_SUBDIR['geoglows']
    for base in dict.fromkeys(
        (
            Path(_frontend_config.RIVER_NETWORKS_DIR),
            Path(_frontend_config.CACHE_DIR),
        )
    ):
        for cand in (base / subdir / filename, base / filename):
            if is_link_or_junction(cand):
                logger.warning(
                    'Skipping symlinked GEOGLOWS RP archive %s', cand
                )
                continue
            try:
                resolved = assert_no_symlink_components(
                    cand, label='GEOGLOWS return-period archive'
                )
                if resolved.is_file() and resolved.stat().st_size > 0:
                    return cand
            except (OSError, ValueError) as exc:
                logger.warning(
                    'Skipping unreadable GEOGLOWS RP archive %s: %s', cand, exc
                )
    return None


def _select_current_forecast_value(
    points: Sequence[Any],
    vkey: str,
    now: datetime,
) -> float | None:
    """Select the current-time value from sorted FloodHub forecast points."""
    best_val: float | None = None
    for pt in points:
        if not isinstance(pt, Mapping):
            continue
        val = parse_finite_float(pt.get(vkey))
        if val is None:
            continue
        pt_dt = parse_iso_utc(pt.get('time'))
        if pt_dt is not None and pt_dt <= now:
            best_val = val
        elif best_val is None:
            best_val = val
            if pt_dt is not None and pt_dt > now:
                break
        else:
            break
    return best_val


def _extract_floodhub_entry_from_parsed(
    parsed: Mapping[str, Any],
    now: datetime,
) -> dict[str, Any] | None:
    """Convert a parsed FloodHub forecast payload into a live-status entry."""
    if not parsed.get('available'):
        return None
    vtype = str(parsed.get('value_type') or 'unknown')
    vkey = (
        'discharge'
        if vtype == 'discharge_m3s'
        else ('water_level_m' if vtype == 'water_level_m' else 'value')
    )
    best_val = _select_current_forecast_value(
        parsed.get('data') or (), vkey, now
    )
    if best_val is None:
        return None

    th = parsed.get('thresholds') or {}
    if vtype == 'discharge_m3s':
        q2 = parse_finite_float(th.get('warning_2yr')) or 0.0
        q5 = parse_finite_float(th.get('danger_5yr')) or 0.0
        q20 = parse_finite_float(th.get('extreme_20yr')) or 0.0
        return compute_live_flow_metrics(best_val, q2, q5, q20, min_rank=0)

    t2, t5, t20, _ = _resolve_monotonic_thresholds(
        th.get('warning_2yr'),
        th.get('danger_5yr'),
        th.get('extreme_20yr'),
        require_positive=False,
    )
    rank = _rank_from_thresholds(best_val, t2, t5, t20, None, min_rank=0)
    return {
        'flow_percentile': None,
        'exceedance_rank': int(rank),
        'current_flow_m3s': None,
        'return_period_2yr': None,
        'ts': time.time(),
    }


def _fetch_floodhub_json_chunk(
    sess: requests.Session,
    url: str,
    params: Sequence[tuple[str, str]],
    *,
    api_key: str,
    label: str,
) -> Mapping[str, Any]:
    """Run one header-authenticated, bounded FloodHub GET request."""
    deadline = time.monotonic() + _JSON_READ_DEADLINE_S
    resp = sess.get(
        url,
        params=params,
        headers={'X-Goog-Api-Key': api_key},
        timeout=_HTTP_TIMEOUT_S,
        allow_redirects=False,
        stream=True,
    )
    try:
        _check_http_response(resp, label)
        payload = _read_bounded_json_with_deadline(resp, deadline=deadline)
    finally:
        close_response(resp)
    if not isinstance(payload, Mapping):
        raise TypeError(f'{label} returned non-object JSON payload.')
    return payload


def _fetch_floodhub_chunk_entries(  # noqa: PLR0913
    sess: requests.Session,
    base_url: str,
    chunk: Sequence[str],
    *,
    api_key: str,
    now: datetime,
    start_str: str,
    end_str: str,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Fetch and normalize one chunk of FloodHub gauges."""
    fc_payload = _fetch_floodhub_json_chunk(
        sess,
        f'{base_url}/gauges:queryGaugeForecasts',
        [
            ('issuedTimeStart', start_str),
            ('issuedTimeEnd', end_str),
            *[('gaugeIds', g) for g in chunk],
        ],
        api_key=api_key,
        label='FloodHub queryGaugeForecasts',
    )
    gm_payload = _fetch_floodhub_json_chunk(
        sess,
        f'{base_url}/gaugeModels:batchGet',
        [('names', f'gaugeModels/{g}') for g in chunk],
        api_key=api_key,
        label='FloodHub gaugeModels:batchGet',
    )
    updates: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    for gid in chunk:
        parsed = parse_floodhub_forecast_response(
            fc_payload, gm_payload, gid, now_utc=now
        )
        entry = _extract_floodhub_entry_from_parsed(parsed, now)
        if entry is not None:
            updates[gid] = entry
        else:
            missing.append(gid)
    return updates, missing


@contextlib.contextmanager
def _provider_batch_guard(
    model: str,
    generation: int | None,
    in_flight_keys: Sequence[object],
    *,
    label: str,
    secret: str | Callable[[], str] = '',
) -> Iterator[int]:
    """Guard a provider batch worker with backoff & in-flight cleanup."""
    with _STATE.lock:
        expected_gen = (
            _STATE.generation[model] if generation is None else generation
        )
    try:
        yield expected_gen
    except _WORKER_ERRORS as exc:
        resolved_secret = secret() if callable(secret) else secret
        logger.warning(
            '%s live status batch failed: %s',
            label,
            _scrub_log_text(str(exc), resolved_secret),
        )
        _record_backoff(model, expected_gen)
    finally:
        with _STATE.lock:
            if _STATE.generation[model] == expected_gen:
                for key in in_flight_keys:
                    _STATE.in_flight[model].discard(str(key))


def _fetch_floodhub_batch_worker(
    gids: Sequence[str],
    generation: int | None = None,
) -> None:
    """Fetch live FloodHub forecasts and thresholds for `hybas_...` gauges."""
    valid_gids = [g for g in gids if _is_valid_gauge_id(g)]
    api_key = ''
    with _provider_batch_guard(
        'floodhub', generation, gids, label='FloodHub', secret=lambda: api_key
    ) as expected_gen:
        api_key = load_default_floodhub_key()
        if not api_key or not valid_gids:
            return
        base_url = validate_public_https_url(
            _FLOODHUB_BASE_URL, label='FloodHub API URL'
        ).rstrip('/')
        now = datetime.now(UTC)
        start_str = (now - timedelta(days=2)).strftime('%Y-%m-%d')
        end_str = (now + timedelta(days=1)).strftime('%Y-%m-%d')
        any_updates = False

        with build_http_session(
            mount_http=False, disable_redirects=True, trust_env=False
        ) as sess:
            for i in range(0, len(valid_gids), _FLOODHUB_CHUNK_SIZE):
                with _STATE.lock:
                    if _STATE.generation['floodhub'] != expected_gen:
                        return
                chunk = valid_gids[i : i + _FLOODHUB_CHUNK_SIZE]
                updates, missing = _fetch_floodhub_chunk_entries(
                    sess,
                    base_url,
                    chunk,
                    api_key=api_key,
                    now=now,
                    start_str=start_str,
                    end_str=end_str,
                )
                if not _commit_provider_batch(
                    'floodhub', expected_gen, updates, missing
                ):
                    return
                if updates:
                    any_updates = True
        if any_updates:
            _maybe_save_disk_cache(
                expected_model='floodhub', expected_gen=expected_gen
            )


def _geoglows_entry_from_attrs(
    cid: int,
    mf: float,
    rp_val: int,
    rp_path: Path | None,
) -> dict[str, Any]:
    """Build a GEOGLOWS live status entry aligned to 2/5/20/100-yr classes."""
    min_rank = _rank_from_thresholds(
        rp_val, _RP_YEARS_2, _RP_YEARS_5, _RP_YEARS_20, _RP_YEARS_100, 0
    )
    q2 = q5 = q20 = q100 = 0.0
    if rp_path is not None:
        try:
            rp_info = lookup_cached_geoglows_return_periods(cid, rp_path)
        except CORRUPT_ARCHIVE_ERRORS as exc:
            logger.warning(
                'Failed reading GEOGLOWS RPs from %s: %s', rp_path, exc
            )
            rp_info = None
        if rp_info is not None:
            q2, q5, q20, q100 = (
                parse_finite_float(rp_info.get(f'return_period_{yr}')) or 0.0
                for yr in (
                    _RP_YEARS_2,
                    _RP_YEARS_5,
                    _RP_YEARS_20,
                    _RP_YEARS_100,
                )
            )

    entry = compute_live_flow_metrics(
        mf, q2, q5, q20, min_rank=min_rank, q100=q100
    )
    entry['return_period_exceeded'] = rp_val
    return entry


def _query_arcgis_geoglows(  # noqa: PLR0913
    sess: requests.Session,
    url: str,
    where_clause: str,
    rp_path: Path | None,
    *,
    timeout: float,
    max_pages: int = _ARCGIS_MAX_PAGES,
) -> dict[str, dict[str, Any]]:
    """Query ArcGIS GEOGLOWS LiveFeeds with error checking and pagination."""
    updates: dict[str, dict[str, Any]] = {}
    result_offset = 0
    for _ in range(max_pages):
        data: dict[str, str] = {
            'where': where_clause,
            'outFields': 'comid,meanflow,returnperiod',
            'returnGeometry': 'false',
            'f': 'json',
        }
        if result_offset > 0:
            data['resultOffset'] = str(result_offset)

        deadline = time.monotonic() + _JSON_READ_DEADLINE_S
        resp = sess.post(
            url,
            data=data,
            timeout=timeout,
            allow_redirects=False,
            stream=True,
        )
        try:
            _check_http_response(resp, 'GEOGLOWS ArcGIS LiveFeeds')
            payload = _read_bounded_json_with_deadline(resp, deadline=deadline)
        finally:
            close_response(resp)

        if not isinstance(payload, Mapping):
            raise TypeError('GEOGLOWS ArcGIS LiveFeeds returned non-object.')
        if payload.get('error'):
            raise RuntimeError(
                f'GEOGLOWS ArcGIS LiveFeeds error: {payload.get("error")}'
            )

        feats = payload.get('features') or []
        for feat in feats:
            attrs = feat.get('attributes') if isinstance(feat, Mapping) else {}
            if not isinstance(attrs, Mapping):
                continue
            cid = parse_int(attrs.get('comid'))
            if cid is None or cid <= 0:
                continue
            mf_parsed = parse_finite_float(attrs.get('meanflow'))
            mf_val = float('nan') if mf_parsed is None else mf_parsed
            rp_val = parse_int(attrs.get('returnperiod')) or 0
            updates[str(cid)] = _geoglows_entry_from_attrs(
                cid, mf_val, rp_val, rp_path
            )

        if not payload.get('exceededTransferLimit') or not feats:
            break
        result_offset += len(feats)
    return updates


def _run_geoglows_queries(  # noqa: PLR0913
    sess: requests.Session,
    url: str,
    rids: Sequence[int],
    rp_path: Path | None,
    expected_gen: int,
    *,
    need_global_floods: bool,
) -> bool:
    """Run chunked ArcGIS reach queries and optional global flood sweep."""
    any_updates = False
    for i in range(0, len(rids), _GEOGLOWS_CHUNK_SIZE):
        with _STATE.lock:
            if _STATE.generation['geoglows'] != expected_gen:
                return False
        batch = rids[i : i + _GEOGLOWS_CHUNK_SIZE]
        in_clause = ','.join(str(int(x)) for x in batch)
        updates = _query_arcgis_geoglows(
            sess,
            url,
            f'comid IN ({in_clause})',
            rp_path,
            timeout=_ARCGIS_BATCH_TIMEOUT_S,
        )
        missing = [str(int(r)) for r in batch if str(int(r)) not in updates]
        if not _commit_provider_batch(
            'geoglows', expected_gen, updates, missing
        ):
            return False
        any_updates = any_updates or bool(updates)

    if need_global_floods:
        global_updates = _query_arcgis_geoglows(
            sess,
            url,
            'returnperiod >= 2',
            rp_path,
            timeout=_ARCGIS_GLOBAL_TIMEOUT_S,
        )
        if not _commit_provider_batch('geoglows', expected_gen, global_updates):
            return False
        any_updates = any_updates or bool(global_updates)
    return any_updates


def _fetch_geoglows_batch_worker(
    rids: Sequence[int],
    generation: int | None = None,
) -> None:
    """Fetch live GEOGLOWS `meanflow` and `returnperiod` from ArcGIS."""
    with _provider_batch_guard(
        'geoglows', generation, rids, label='GEOGLOWS'
    ) as expected_gen:
        url = validate_public_https_url(
            _ARCGIS_GEOGLOWS_URL, label='GEOGLOWS ArcGIS URL'
        )
        rp_path = _find_geoglows_rp_file()
        with _STATE.lock:
            if _STATE.generation['geoglows'] != expected_gen:
                return
            _prune_provider_cache_locked('geoglows', time.time() - _LIVE_TTL_S)
            need_global_floods = (
                len(_STATE.live_status['geoglows']) < _MIN_GLOBAL_GEOGLOWS_CACHE
            )

        with build_http_session(
            mount_http=False, disable_redirects=True, trust_env=False
        ) as sess:
            any_updates = _run_geoglows_queries(
                sess,
                url,
                rids,
                rp_path,
                expected_gen,
                need_global_floods=need_global_floods,
            )

        if any_updates:
            _maybe_save_disk_cache(
                expected_model='geoglows', expected_gen=expected_gen
            )


def _decode_glofas_ows_rank_grid(rgba_grid: np.ndarray) -> np.ndarray:
    """Decode an RGBA GloFAS `sumAL41EGE` raster into a 3x3-dilated rank grid.

    Maps ECMWF GloFAS OWS `sumAL41EGE` flood summary colors to canonical
    exceedance ranks:
    - Yellow (`R > 180`, `G > 160`, `B < 120`, `A > 30`) -> rank `1` (>= 2-yr)
    - Red (`R > 190`, `G < 170`, `R > G + 50`, `A > 30`) -> rank `2` (>= 5-yr)
    - Purple (`R > 120`, `B > 140`, `B > G + 30`, `A > 30`) -> rank `3`
      (>= 20-yr)
    Non-matching pixels (black/grey/blue/transparent) stay rank `0`. Applies a
    3x3 max-pooling dilation (0.05 deg halo) so simplified river polylines
    align with rasterized flood cells.
    """
    h_rows, w_cols = rgba_grid.shape[:2]
    r_ch = rgba_grid[:, :, 0].astype(np.int16)
    g_ch = rgba_grid[:, :, 1].astype(np.int16)
    b_ch = rgba_grid[:, :, 2].astype(np.int16)
    a_ch = rgba_grid[:, :, 3]

    rank_grid = np.zeros((h_rows, w_cols), dtype=np.uint8)
    mask = a_ch > _OWS_ALPHA_MIN
    purple = (
        mask
        & (r_ch > _OWS_PURPLE_R_MIN)
        & (b_ch > _OWS_PURPLE_B_MIN)
        & (b_ch > g_ch + _OWS_PURPLE_BG_DIFF)
    )
    red = (
        mask
        & (~purple)
        & (r_ch > _OWS_RED_R_MIN)
        & (g_ch < _OWS_RED_G_MAX)
        & (r_ch > g_ch + _OWS_RED_RG_DIFF)
    )
    yellow = (
        mask
        & (~purple)
        & (~red)
        & (r_ch > _OWS_YELLOW_R_MIN)
        & (g_ch > _OWS_YELLOW_G_MIN)
        & (b_ch < _OWS_YELLOW_B_MAX)
    )
    rank_grid[yellow] = _RP_RANK_1
    rank_grid[red] = _RP_RANK_2
    rank_grid[purple] = _RP_RANK_3

    padded = np.pad(rank_grid, 1, mode='edge')
    dilated = np.zeros_like(rank_grid)
    for dr in range(_OWS_DILATION_KERNEL):
        for dc in range(_OWS_DILATION_KERNEL):
            np.maximum(
                dilated,
                padded[dr : dr + h_rows, dc : dc + w_cols],
                out=dilated,
            )
    return dilated


def _fetch_glofas_ows_tile(
    sess: requests.Session,
    url: str,
    bbox: str,
    expected_tile_size: tuple[int, int],
) -> np.ndarray | None:
    """Fetch and dimension-verify one GloFAS `sumAL41EGE` PNG hemisphere."""
    try:
        from PIL import Image, UnidentifiedImageError  # noqa: PLC0415
    except ImportError:
        logger.warning(
            'Pillow is not installed; skipping GloFAS OWS PNG tile decode '
            '(install the optional `frontend` extra for live GloFAS OWS).'
        )
        return None

    deadline = time.monotonic() + _OWS_READ_DEADLINE_S
    resp = sess.get(
        url,
        params={
            'SERVICE': 'WMS',
            'REQUEST': 'GetMap',
            'VERSION': '1.3.0',
            'LAYERS': _GLOFAS_OWS_WMS_LAYER,
            'STYLES': 'default',
            'CRS': 'EPSG:4326',
            'BBOX': bbox,
            'WIDTH': str(_GLOFAS_OWS_TILE_WIDTH),
            'HEIGHT': str(_GLOFAS_OWS_HEIGHT),
            'FORMAT': 'image/png',
            'TRANSPARENT': 'TRUE',
        },
        timeout=_OWS_HTTP_TIMEOUT_S,
        allow_redirects=False,
        stream=True,
    )
    try:
        _check_http_response(resp, 'GloFAS OWS GetMap')
        content_type = _header_value(resp.headers, 'content-type')
        if 'image/png' not in content_type.lower():
            raise ValueError(
                f'GloFAS OWS returned unexpected content-type {content_type!r}.'
            )
        raw_bytes = read_bounded_bytes(
            resp,
            max_bytes=_MAX_OWS_PNG_BYTES,
            deadline=deadline,
            timeout_msg=_DEADLINE_TIMEOUT_MSG,
        )
    finally:
        close_response(resp)

    try:
        with Image.open(io.BytesIO(raw_bytes), formats=('PNG',)) as img:
            # Validate PNG header dimensions BEFORE pixel decode to block
            # decompression bombs and downstream shape mismatches.
            if img.size != expected_tile_size:
                raise ValueError(
                    f'Unexpected GloFAS OWS tile size {img.size}; '
                    f'expected {expected_tile_size}.'
                )
            with img.convert('RGBA') as rgba:
                tile = np.asarray(rgba, dtype=np.uint8)
    except (Image.DecompressionBombError, UnidentifiedImageError) as exc:
        raise ValueError(f'Invalid GloFAS OWS PNG tile: {exc}') from exc

    expected_shape = (
        _GLOFAS_OWS_HEIGHT,
        _GLOFAS_OWS_TILE_WIDTH,
        _GLOFAS_OWS_RGBA_CHANNELS,
    )
    if tile.shape != expected_shape:
        raise ValueError(f'Unexpected GloFAS OWS tile shape {tile.shape}.')
    return tile


def _fetch_glofas_ows_grid_worker(generation: int | None = None) -> None:
    """Fetch live 0.05-deg global GloFAS `sumAL41EGE` raster from ECMWF OWS."""
    with _STATE.lock:
        expected_gen = (
            _STATE.generation['glofas'] if generation is None else generation
        )
    expected_tile_size = (_GLOFAS_OWS_TILE_WIDTH, _GLOFAS_OWS_HEIGHT)
    try:
        url = validate_public_https_url(_GLOFAS_OWS_URL, label='GloFAS OWS URL')
        tiles: list[np.ndarray] = []
        with build_http_session(
            mount_http=False, disable_redirects=True, trust_env=False
        ) as sess:
            for bbox in ('-60,-180,75,0', '-60,0,75,180'):
                with _STATE.lock:
                    if _STATE.generation['glofas'] != expected_gen:
                        return
                tile = _fetch_glofas_ows_tile(
                    sess, url, bbox, expected_tile_size
                )
                if tile is None:
                    _record_backoff('glofas', expected_gen)
                    return
                tiles.append(tile)

        dilated = _decode_glofas_ows_rank_grid(np.concatenate(tiles, axis=1))
        now_ts = time.time()
        with _STATE.lock:
            if _STATE.generation['glofas'] != expected_gen:
                return
            _STATE.glofas_ows_grid = dilated
            _STATE.glofas_ows_ts = now_ts
            _STATE.last_refresh_ts['glofas'] = now_ts
            _STATE.backoff_until['glofas'] = 0.0
        _save_ows_disk_cache(dilated, now_ts, expected_gen=expected_gen)
    except _WORKER_ERRORS as exc:
        logger.warning('GloFAS OWS live status fetch failed: %s', exc)
        _record_backoff('glofas', expected_gen)
    finally:
        with _STATE.lock:
            if _STATE.generation['glofas'] == expected_gen:
                _STATE.glofas_ows_in_flight = False


def _is_coord_point(obj: object) -> bool:
    """Return True when `obj` looks like a GeoJSON `[lon, lat, ...]` point."""
    return (
        isinstance(obj, (list, tuple))
        and len(obj) >= _MIN_COORD_DIM
        and not isinstance(obj[0], (list, tuple, bool))
        and not isinstance(obj[1], (list, tuple, bool))
    )


def _iter_coordinate_lines(coords: Sequence[Any]) -> list[Sequence[Any]]:
    """Normalize `LineString` or `MultiLineString` coordinates into lines."""
    if not coords:
        return []
    if _is_coord_point(coords[0]):
        return [coords]
    return [
        line
        for line in coords
        if isinstance(line, (list, tuple)) and len(line) > 0
    ]


def sample_glofas_ows_polyline(coords: Sequence[Any], grid: np.ndarray) -> int:
    """Sample up to 5 vertices per line in `coords` against `grid`.

    Handles both `LineString` and `MultiLineString` geometries, checks indices
    against `grid.shape`, uses `math.floor` so negative out-of-bounds indices
    do not truncate to `0`, and skips non-finite vertices.
    """
    if not coords or getattr(grid, 'ndim', 0) != _MIN_COORD_DIM:
        return 0
    h_rows, w_cols = grid.shape
    if h_rows <= 0 or w_cols <= 0:
        return 0

    max_rank = 0
    for line in _iter_coordinate_lines(coords):
        n = len(line)
        indices = (
            (0, n // 4, n // 2, (n * 3) // 4, n - 1)
            if n >= _MAX_SAMPLE_VERTICES
            else range(n)
        )
        for idx in indices:
            pt = line[idx]
            if not _is_coord_point(pt):
                continue
            lon = parse_finite_float(pt[0])
            lat = parse_finite_float(pt[1])
            if lon is None or lat is None:
                continue
            r_idx = math.floor((GLOFAS_OWS_TOP_LAT - lat) / GLOFAS_OWS_RES_DEG)
            c_idx = math.floor((lon - GLOFAS_OWS_LEFT_LON) / GLOFAS_OWS_RES_DEG)
            if 0 <= r_idx < h_rows and 0 <= c_idx < w_cols:
                max_rank = max(max_rank, int(grid[r_idx, c_idx]))
    return max_rank


def _glofas_anchor_lat_lon(
    coords: Sequence[Any],
) -> tuple[float, float] | None:
    """Return finite `(lat, lon)` of the GloFAS polyline anchor vertex."""
    lines = _iter_coordinate_lines(coords)
    if not lines:
        return None
    line = lines[0]
    pt = line[-1] if len(line) >= _MIN_POLYLINE_VERTICES else line[0]
    if not _is_coord_point(pt):
        return None
    lon = parse_finite_float(pt[0])
    lat = parse_finite_float(pt[1])
    if lon is None or lat is None:
        return None
    return lat, lon


def _apply_live_entry(
    props: dict[str, Any],
    entry: Mapping[str, Any],
) -> None:
    """Copy a cached live-status entry onto GeoJSON feature properties."""
    props['flow_percentile'] = entry.get('flow_percentile')
    props['exceedance_rank'] = int(entry.get('exceedance_rank', 0))
    props['current_flow_m3s'] = entry.get('current_flow_m3s')
    props['return_period_2yr'] = entry.get('return_period_2yr')
    if entry.get('return_period_exceeded') is not None:
        props['return_period_exceeded'] = entry['return_period_exceeded']


def _enrich_keyed_feature_locked[K](  # noqa: PLR0913
    model: str,
    props: dict[str, Any],
    cache_key: str,
    queue_key: K,
    area: float,
    *,
    cutoff: float,
    mono_now: float,
    can_fetch: bool,
    missing: dict[K, float],
) -> tuple[bool, bool]:
    """Enrich a FloodHub or GEOGLOWS feature in-place from cache or queue."""
    entry = _STATE.live_status[model].get(cache_key)
    entry_ts = (
        parse_finite_float(entry.get('ts')) if entry is not None else None
    )
    if entry is not None and entry_ts is not None and entry_ts >= cutoff:
        _apply_live_entry(props, entry)
        return True, False
    if not can_fetch or mono_now < _STATE.missing_until[model].get(
        cache_key, 0.0
    ):
        return False, False
    if cache_key not in _STATE.in_flight[model] and area > missing.get(
        queue_key, -1.0
    ):
        missing[queue_key] = area
    return False, True


def _enrich_glofas_feature(
    feat: dict[str, Any],
    props: dict[str, Any],
    *,
    ows_grid: np.ndarray | None,
    in_backoff: bool,
) -> tuple[bool, bool]:
    """Enrich a GloFAS feature in-place using the live OWS rank grid."""
    coords = (feat.get('geometry') or {}).get('coordinates') or []
    if not coords:
        return False, False
    anchor = _glofas_anchor_lat_lon(coords)
    if anchor is None:
        return False, False
    lat, lon = anchor
    if not props.get('river_id'):
        props['river_id'] = f'{lat:.3f},{lon:.3f}'
    if ows_grid is not None:
        props['exceedance_rank'] = sample_glofas_ows_polyline(coords, ows_grid)
        # OWS only yields discrete flood color bands (no discharge value),
        # so flow_percentile remains None rather than a fabricated score.
        props['flow_percentile'] = None
        return True, False
    if in_backoff:
        return False, False
    return False, True


def _enrich_single_feature_locked(  # noqa: PLR0913
    model: str,
    feat: dict[str, Any],
    *,
    cutoff: float,
    mono_now: float,
    has_fh_key: bool,
    in_backoff: bool,
    ows_grid: np.ndarray | None,
    missing_fh: dict[str, float],
    missing_gg: dict[int, float],
) -> tuple[bool, bool]:
    """Enrich one GeoJSON feature in-place under `_STATE.lock`."""
    props = feat.get('properties')
    if not isinstance(props, dict):
        return False, False
    area = parse_finite_float(props.get('upstream_area_km2')) or 0.0
    if model == 'floodhub':
        gid = str(props.get('gauge_id') or '').strip()
        if not props.get('has_forecast') or not gid:
            return False, False
        return _enrich_keyed_feature_locked(
            'floodhub',
            props,
            gid,
            gid,
            area,
            cutoff=cutoff,
            mono_now=mono_now,
            can_fetch=(
                has_fh_key
                and not in_backoff
                and gid.startswith('hybas_')
                and _is_valid_gauge_id(gid)
            ),
            missing=missing_fh,
        )
    if model == 'geoglows':
        rid = parse_int(props.get('river_id'))
        if rid is None or rid <= 0:
            return False, False
        return _enrich_keyed_feature_locked(
            'geoglows',
            props,
            str(rid),
            rid,
            area,
            cutoff=cutoff,
            mono_now=mono_now,
            can_fetch=not in_backoff,
            missing=missing_gg,
        )
    return _enrich_glofas_feature(
        feat, props, ows_grid=ows_grid, in_backoff=in_backoff
    )


def _submit_top_area_batch_locked[K](
    model: str,
    missing: Mapping[K, float],
    *,
    max_in_flight: int,
    max_submit: int,
    worker: Callable[[list[K], int], None],
) -> None:
    """Queue up to `max_submit` highest-area uncached keys for `model`."""
    if not missing or len(_STATE.in_flight[model]) >= max_in_flight:
        return
    batch = [
        key
        for key, _ in sorted(
            missing.items(), key=lambda kv: kv[1], reverse=True
        )[:max_submit]
    ]
    keys = [str(k) for k in batch]
    _STATE.in_flight[model].update(keys)
    try:
        _submit_worker_locked(worker, batch, _STATE.generation[model])
    except BaseException:
        for key in keys:
            _STATE.in_flight[model].discard(key)
        raise


def _dispatch_background_fetches_locked(
    model: str,
    missing_fh: dict[str, float],
    missing_gg: dict[int, float],
    *,
    need_ows_grid: bool,
) -> None:
    """Submit asynchronous batch fetch workers for uncached viewport reaches."""
    if model == 'floodhub':
        _submit_top_area_batch_locked(
            'floodhub',
            missing_fh,
            max_in_flight=_MAX_FLOODHUB_IN_FLIGHT,
            max_submit=_MAX_FLOODHUB_BATCH_SUBMIT,
            worker=_fetch_floodhub_batch_worker,
        )
    elif model == 'geoglows':
        _submit_top_area_batch_locked(
            'geoglows',
            missing_gg,
            max_in_flight=_MAX_GEOGLOWS_IN_FLIGHT,
            max_submit=_MAX_GEOGLOWS_BATCH_SUBMIT,
            worker=_fetch_geoglows_batch_worker,
        )
    elif (
        model == 'glofas' and need_ows_grid and not _STATE.glofas_ows_in_flight
    ):
        _STATE.glofas_ows_in_flight = True
        try:
            _submit_worker_locked(
                _fetch_glofas_ows_grid_worker,
                _STATE.generation['glofas'],
            )
        except BaseException:
            _STATE.glofas_ows_in_flight = False
            raise


def enrich_network_features_live(
    model: str,
    feats: Sequence[dict[str, Any]],
    *,
    trigger_fetch: bool = True,
) -> tuple[int, int]:
    """Attach live exceedance ranks (and discharge metrics when available).

    Args:
        model: Provider name (`'floodhub'`, `'geoglows'`, or `'glofas'`).
        feats: GeoJSON feature sequence whose `'properties'` dicts are mutated
            in-place.
        trigger_fetch: Whether to dispatch background workers for uncached
            reaches in the viewport.

    Returns:
        Tuple `(colored_count, pending_count)` without blocking on network I/O.

    Raises:
        ValueError: If `model` is not a known MaaS provider.
    """
    _validate_live_model(model)
    if not feats:
        return 0, 0

    _ensure_disk_cache_loaded()
    has_fh_key = (
        bool(load_default_floodhub_key()) if model == 'floodhub' else False
    )
    cutoff = time.time() - _LIVE_TTL_S
    mono_now = time.monotonic()

    with _STATE.lock:
        if model in _CACHE_MODELS:
            _prune_provider_cache_locked(model, cutoff, mono_now)
        in_backoff = mono_now < _STATE.backoff_until[model]
        ows_grid = (
            _STATE.glofas_ows_grid
            if (
                model == 'glofas'
                and _STATE.glofas_ows_grid is not None
                and cutoff <= _STATE.glofas_ows_ts
            )
            else None
        )

        colored = 0
        viewport_pending = 0
        missing_fh: dict[str, float] = {}
        missing_gg: dict[int, float] = {}

        for feat in feats:
            c_flag, p_flag = _enrich_single_feature_locked(
                model,
                feat,
                cutoff=cutoff,
                mono_now=mono_now,
                has_fh_key=has_fh_key,
                in_backoff=in_backoff,
                ows_grid=ows_grid,
                missing_fh=missing_fh,
                missing_gg=missing_gg,
            )
            colored += int(c_flag)
            viewport_pending += int(p_flag)

        if trigger_fetch and not in_backoff:
            _dispatch_background_fetches_locked(
                model,
                missing_fh,
                missing_gg,
                need_ows_grid=(model == 'glofas' and viewport_pending > 0),
            )

    return colored, viewport_pending


__all__ = [
    'GLOFAS_OWS_LEFT_LON',
    'GLOFAS_OWS_RES_DEG',
    'GLOFAS_OWS_TOP_LAT',
    'clear_live_status_cache',
    'compute_live_flow_metrics',
    'enrich_network_features_live',
    'get_active_flood_keys',
    'get_glofas_ows_grid',
    'get_last_refresh_iso',
    'sample_glofas_ows_polyline',
    'shutdown_live_status_executor',
]
