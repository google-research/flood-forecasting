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
"""HTTP server for OpenHydroNet using standard library `http.server`."""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import gzip
import json
import logging
import math
import mimetypes
import os
import re
import threading
import urllib.parse
import weakref
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import requests
from shapely.errors import GEOSException
from shapely.geometry import mapping, shape
from shapely.ops import unary_union

from frontend._safety import (
    assert_no_symlink_components,
    is_link_or_junction,
    open_nofollow_regular_fd,
    validate_public_https_url,
)
from frontend.config import (
    DEFAULT_LOCAL_SERVER_URL,
    HISTORICAL_MASTER_ZARR_NAME,
    HYDRO_DATASETS,
    RAINVIEWER_MAPS_URL,
    STATIC_DIR,
    resolve_hydro_dataset_id,
)
from frontend.delineator import HydroDelineator
from frontend.finetune_service import (
    clear_finetune_data,
    get_finetune_run_progress,
    get_finetune_workspace_status,
    list_finetune_models,
    reset_finetune_session,
    run_finetune_epochs,
    save_finetune_checkpoint_to_inventory,
    upload_finetune_csv,
)
from frontend.forecast_zarr import (
    ForecastZarrExtractor,
    reset_dynamical_cache,
)
from frontend.historical_zarr import HistoricalZarrExtractor
from frontend.jobs import get_job_manager, reset_job_manager
from frontend.maas_engine import (
    fetch_floodhub_gauges_bbox,
    get_maas_fetcher,
    get_maas_watershed_polygon,
    get_unified_maas_forecast,
    shutdown_maas_engine,
)
from frontend.maas_live_status import shutdown_live_status_executor
from frontend.maas_networks import get_model_network
from frontend.profile_manager import (
    find_zarr_dirs,
    get_profile_manager,
    is_valid_watershed_name,
)
from frontend.realtime_forecast_service import (
    cancel_realtime_fetch,
    cancel_variational_assimilation,
    clear_realtime_streamflow_csv,
    evict_forecast_model_cache,
    fetch_realtime_for_basin,
    get_realtime_fetch_progress,
    get_realtime_run_progress,
    get_variational_assimilation_progress,
    inspect_realtime_stores_for_basin,
    is_valid_issue_date_str,
    list_forecast_models,
    run_data_assimilation_for_basin,
    run_hydrological_model_for_basin,
    upload_realtime_streamflow_csv,
    validate_streamflow_csv_request,
)
from frontend.river_indexer import (
    HydroRiverNetwork,
    get_river_indexer,
    reset_river_indexer_caches,
)
from frontend.static_attributes import (
    ATTRIBUTE_REGISTRY,
    build_attribute_card_payload,
    build_map_layer_geojson,
    build_schema_payload,
    card_payload_from_cache_entry,
    get_attributes_extractor,
    sanitize_for_json,
)
from frontend.weather_engine import (
    SUPPORTED_MODELS,
    SUPPORTED_VARIABLES,
    generate_raster_tile,
    generate_weather_frame,
    get_catchment_weather_summary,
    get_frame_index,
    get_sync_status,
    get_weather_models_info,
    get_weather_probe,
    get_wind_vectors,
)
from frontend.weather_engine import (
    reload_if_changed as reload_weather_if_changed,
)
from frontend.weather_sources import list_weather_sources
from frontend.weather_sync import (
    run_sync_subprocess,
    start_background_sync,
    stop_background_sync,
)
from frontend.weather_viewer.tiles import FRAME_VARIABLES
from openhydronet.maas.glofas import (
    DEFAULT_GLOFAS_REFERENCE,
    GLOFAS_REFERENCE_FIELDS,
)
from openhydronet.multimet.static_extractor import (
    UnsupportedHydroATLASLevelError,
)
from openhydronet.utils.file_paths import atomic_write_path

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
    from types import TracebackType

    from frontend.dem_tile_server import DemTileServer
    from frontend.profile_manager import ProfileManager
    from openhydronet.multimet.static_extractor import StaticAttributesExtractor

logger = logging.getLogger(__name__)

_INT_RE = re.compile(r'^[+-]?\d+$')
_FLOAT_RE = re.compile(r'^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$')
_USERNAME_RE = re.compile(r'^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$')
_ABS_PATH_RE = re.compile(
    r'(?:[A-Za-z]:\\[^\s\'"]+|'
    r'/(?:tmp|var|etc|home|Users|private|usr|opt|root|google|mnt|srv|'
    r'proc|sys|dev|Volumes)/[^\s\'"]*)'
)

_GZIP_MIN_BYTES = 1024
_MAX_POST_BODY_BYTES = 16 * 1024 * 1024
_MAX_RADAR_RESPONSE_BYTES = 1024 * 1024
_RADAR_CHUNK_BYTES = 64 * 1024
_RADAR_FETCH_TIMEOUT_S = 5.0
_REQUEST_SOCKET_TIMEOUT_S = 30.0
_BG_FETCH_JOIN_TIMEOUT_S = 1.5

_DEFAULT_PORT = 8080
_DEFAULT_HOST = '127.0.0.1'
_MIN_PORT = 1
_MAX_PORT = 65535
_HTTP_DEFAULT_PORT = 80
_HTTPS_DEFAULT_PORT = 443
_ASCII_SPACE = 0x20
_ASCII_DEL = 0x7F
_GUEST_USERNAME = 'guest'
_DEFAULT_MODEL_ID = 'google-floodhub-settings-110-epochs'

_BBOX_LEN = 4
_COORD_PAIR_MIN_LEN = 2
_JOBS_ID_PARTS = 3
_DEM_TILE_PARTS = 3
_WEATHER_FRAME_PARTS = 6
_WEATHER_TILE_MIN_PARTS = 9
_MAX_LAT = 90.0
_MAX_LON = 180.0
_DEFAULT_ATTR_ZOOM = 7
_DEFAULT_RIVERS_ZOOM = 7
_DEFAULT_MAAS_ZOOM = 6
_DEFAULT_WIND_SUBSAMPLE = 2
_DEFAULT_LOOKBACK_DAYS = 14
_MIN_LOOKBACK_DAYS = 1
_MAX_LOOKBACK_DAYS = 18250
_DEFAULT_FORECAST_HORIZON_DAYS = 10
_MAX_FORECAST_HORIZON_DAYS = 15
_HOURS_PER_DAY = 24
_DEFAULT_FINETUNE_LEAD_TIME = 7
_DEFAULT_FINETUNE_EPOCHS = 5
_DEFAULT_FINETUNE_SPLIT_RATIO = 0.7
_DEFAULT_DA_RHO = 0.65
_DEFAULT_DA_ALPHA = 1.0
_DEFAULT_DA_VAR_WINDOW = 14
_DEFAULT_DA_NUDGE_WINDOW = 1
_DEFAULT_DA_REG_WEIGHT = 0.5
_DEFAULT_DA_LR = 0.01
_DEFAULT_DA_EPOCHS = 5
_DEFAULT_DA_CLIP_NORM = 1.0
_MAX_UPLOAD_FEATURES = 500
_MAX_UPLOAD_VERTICES = 200_000
_FRAME_CACHE_MAX_AGE_S = 86400
_TILE_CACHE_MAX_AGE_S = 300
_LAT_KM_PER_DEG = 111.0
_BYTES_PER_MIB = 1024 * 1024
_JOBS_LIST_LIMIT = 20

_LOOPBACK_HOSTS = frozenset({'localhost', '127.0.0.1', '::1'})
_LOOPBACK_BIND_HOSTS = frozenset(
    {'localhost', '127.0.0.1', '::1', '::ffff:127.0.0.1'}
)
_NO_STORE_CACHE_CONTROL = 'no-store, no-cache, must-revalidate'
_CONTENT_SECURITY_POLICY = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline' https://cdn.tailwindcss.com "
    'https://unpkg.com https://cdn.jsdelivr.net; '
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com "
    'https://unpkg.com; '
    "font-src 'self' https://fonts.gstatic.com data:; "
    "img-src 'self' data: blob: https:; "
    "connect-src 'self'; "
    "frame-ancestors 'none'; "
    "object-src 'none'; "
    "base-uri 'self'"
)
_MODEL_RUN_DIR_REJECT_MSG = (
    'model_run_dir is not accepted over HTTP; pass model_id instead.'
)
_MISSING_FINETUNE_BASIN_MSG = (
    'No clipped watershed found in account. Please delineate or '
    'upload a catchment polygon first.'
)
_VARIATIONAL_DA_METHODS = frozenset(
    {'variational', 'embedding', 'latent_variational', '4dvar', '4d_var'}
)

_CACHE_LOCK = threading.Lock()
_delineators: dict[str, HydroDelineator] = {}
_dem_tile_server: DemTileServer | None = None


class _WeakLock:
    """Weak-referenceable context-manager wrapper around a threading lock."""

    __slots__ = ('__weakref__', '_lock')

    def __init__(self, lock: Any) -> None:  # noqa: ANN401
        self._lock = lock

    def acquire(
        self,
        *,
        blocking: bool = True,
        timeout: float = -1,
    ) -> bool:
        """Acquire the wrapped lock."""
        return bool(self._lock.acquire(blocking=blocking, timeout=timeout))

    def release(self) -> None:
        """Release the wrapped lock."""
        self._lock.release()

    def __enter__(self) -> bool:
        """Acquire the wrapped lock on context entry."""
        return bool(self._lock.__enter__())

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Release the wrapped lock on context exit."""
        self._lock.__exit__(exc_type, exc_val, exc_tb)


_USER_LOCKS_GUARD = threading.Lock()
_USER_LOCKS: weakref.WeakValueDictionary[str, _WeakLock] = (
    weakref.WeakValueDictionary()
)
_REALTIME_FETCH_LOCKS: weakref.WeakValueDictionary[str, _WeakLock] = (
    weakref.WeakValueDictionary()
)


def _user_lock(username: str) -> _WeakLock:
    """Return a per-user reentrant lock for profile read-modify-write steps."""
    with _USER_LOCKS_GUARD:
        lock = _USER_LOCKS.get(username)
        if lock is None:
            lock = _WeakLock(threading.RLock())
            _USER_LOCKS[username] = lock
        return lock


def _realtime_fetch_lock(username: str) -> _WeakLock:
    """Return a per-user lock serializing real-time forcing downloads."""
    with _USER_LOCKS_GUARD:
        lock = _REALTIME_FETCH_LOCKS.get(username)
        if lock is None:
            lock = _WeakLock(threading.Lock())
            _REALTIME_FETCH_LOCKS[username] = lock
        return lock


def _get_river_indexer(dataset: str) -> HydroRiverNetwork | None:
    """Return a lazily initialized `HydroRiverNetwork` for `dataset`."""
    resolved = resolve_hydro_dataset_id(dataset)
    if resolved not in HYDRO_DATASETS:
        return None
    return get_river_indexer(resolved)


def _get_delineator(dataset: str) -> HydroDelineator | None:
    """Return a lazily initialized `HydroDelineator` for `dataset`."""
    resolved = resolve_hydro_dataset_id(dataset)
    if resolved not in HYDRO_DATASETS:
        return None
    with _CACHE_LOCK:
        delineator = _delineators.get(resolved)
        if delineator is None:
            delineator = HydroDelineator(resolved)
            _delineators[resolved] = delineator
        return delineator


def get_dem_tile_server() -> DemTileServer:
    """Return the singleton `DemTileServer` instance (lazily importing PIL)."""
    global _dem_tile_server  # noqa: PLW0603
    with _CACHE_LOCK:
        if _dem_tile_server is None:
            try:
                from frontend.dem_tile_server import (  # noqa: PLC0415
                    DemTileServer as _DemTileServer,
                )
            except ImportError as exc:
                raise ImportError(
                    'Pillow (PIL) is required for DEM tile rendering; '
                    'install the frontend extra (e.g. '
                    '`pip install -e ".[frontend]"`).'
                ) from exc
            _dem_tile_server = _DemTileServer()
        return _dem_tile_server


def reset_server_caches() -> None:
    """Reset server-level delineator, river indexer, DEM, and lock caches."""
    global _dem_tile_server  # noqa: PLW0603
    with _CACHE_LOCK:
        _delineators.clear()
        dem_srv = _dem_tile_server
        _dem_tile_server = None
    with _USER_LOCKS_GUARD:
        _USER_LOCKS.clear()
        _REALTIME_FETCH_LOCKS.clear()
    if dem_srv is not None:
        with contextlib.suppress(Exception):
            dem_srv.close()
    reset_river_indexer_caches()


def _parse_strict_int(value: object) -> int | None:
    """Parse an exact integer (no bools, no fractional floats)."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isfinite(value) and value.is_integer():
            return int(value)
        return None
    if isinstance(value, str):
        s = value.strip()
        if _INT_RE.fullmatch(s):
            return int(s)
    return None


def _parse_float(value: object) -> float | None:
    """Parse a finite float from a scalar or string without raising."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    if isinstance(value, str):
        s = value.strip()
        if _FLOAT_RE.fullmatch(s):
            fval = float(s)
            if math.isfinite(fval):
                return fval
    return None


def _reject_non_finite(token: str) -> Any:  # noqa: ANN401
    """Reject RFC 8259 non-standard JSON constants (`NaN`, `Infinity`)."""
    raise ValueError(f'Non-finite JSON constant not allowed: {token}')


def _q_str(
    query: dict[str, list[str]],
    key: str,
    default: str = '',
) -> str:
    """Return the first stripped query value for `key`, or `default`."""
    values = query.get(key)
    if not values:
        return default
    return values[0].strip() or default


def _q_opt_str(query: dict[str, list[str]], *keys: str) -> str | None:
    """Return the first non-empty stripped query value across `keys`."""
    for key in keys:
        val = _q_str(query, key)
        if val:
            return val
    return None


def _check_bounds(
    kind: str,
    key: str,
    value: float,
    min_val: float | None,
    max_val: float | None,
) -> None:
    """Validate optional `[min_val, max_val]` bounds for a numeric value."""
    if min_val is not None and value < min_val:
        raise ValueError(f'{kind} {key!r} must be >= {min_val}.')
    if max_val is not None and value > max_val:
        raise ValueError(f'{kind} {key!r} must be <= {max_val}.')


def _q_int(
    query: dict[str, list[str]],
    key: str,
    default: int | None = None,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int | None:
    """Parse an integer query parameter; raise `ValueError` if invalid."""
    values = query.get(key)
    if not values or not values[0].strip():
        return default
    raw = values[0].strip()
    parsed = _parse_strict_int(raw)
    if parsed is None:
        raise ValueError(f'Invalid integer parameter {key!r}: {raw!r}')
    _check_bounds('Parameter', key, parsed, min_val, max_val)
    return parsed


def _q_float(
    query: dict[str, list[str]],
    key: str,
    default: float | None = None,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
) -> float | None:
    """Parse a finite float query parameter; raise `ValueError` if invalid."""
    values = query.get(key)
    if not values or not values[0].strip():
        return default
    raw = values[0].strip()
    parsed = _parse_float(raw)
    if parsed is None:
        raise ValueError(f'Invalid numeric parameter {key!r}: {raw!r}')
    _check_bounds('Parameter', key, parsed, min_val, max_val)
    return parsed


def _body_int(  # noqa: PLR0913
    data: dict[str, Any],
    key: str,
    default: int | None = None,
    *,
    aliases: tuple[str, ...] = (),
    min_val: int | None = None,
    max_val: int | None = None,
) -> int | None:
    """Parse an integer JSON body field without clobbering `0`."""
    raw: object = None
    found_key = key
    for candidate in (key, *aliases):
        if candidate in data and data[candidate] is not None:
            raw = data[candidate]
            found_key = candidate
            break
    if raw is None:
        return default
    parsed = _parse_strict_int(raw)
    if parsed is None:
        raise ValueError(f'Invalid integer field {found_key!r}: {raw!r}')
    _check_bounds('Field', found_key, parsed, min_val, max_val)
    return parsed


def _body_float(  # noqa: PLR0913
    data: dict[str, Any],
    key: str,
    default: float | None = None,
    *,
    aliases: tuple[str, ...] = (),
    min_val: float | None = None,
    max_val: float | None = None,
) -> float | None:
    """Parse a finite float JSON body field without clobbering `0.0`."""
    raw: object = None
    found_key = key
    for candidate in (key, *aliases):
        if candidate in data and data[candidate] is not None:
            raw = data[candidate]
            found_key = candidate
            break
    if raw is None:
        return default
    parsed = _parse_float(raw)
    if parsed is None:
        raise ValueError(f'Invalid numeric field {found_key!r}: {raw!r}')
    _check_bounds('Field', found_key, parsed, min_val, max_val)
    return parsed


def _parse_lat_lon(
    query: dict[str, list[str]],
    default_lat: float,
    default_lon: float,
) -> tuple[float, float]:
    """Parse bounded `(lat, lon)` query parameters, preserving `0.0`."""
    lat = _q_float(
        query, 'lat', default_lat, min_val=-_MAX_LAT, max_val=_MAX_LAT
    )
    lon = _q_float(
        query, 'lon', default_lon, min_val=-_MAX_LON, max_val=_MAX_LON
    )
    return (
        default_lat if lat is None else lat,
        default_lon if lon is None else lon,
    )


def _parse_bbox_query(
    query: dict[str, list[str]],
    default_bbox: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Parse `(min_lon, min_lat, max_lon, max_lat)` from `bbox` or scalars."""
    bbox_param = _q_str(query, 'bbox')
    if bbox_param:
        parts = [p.strip() for p in bbox_param.split(',')]
        if len(parts) != _BBOX_LEN:
            raise ValueError(
                'Invalid bbox parameter; expected '
                'min_lon,min_lat,max_lon,max_lat.'
            )
        parsed = [_parse_float(p) for p in parts]
        if any(v is None for v in parsed):
            raise ValueError(
                'Invalid bbox parameter; coordinates must be finite numbers.'
            )
        v0, v1, v2, v3 = (float(v) if v is not None else 0.0 for v in parsed)
        return (v0, v1, v2, v3)
    d_min_lon, d_min_lat, d_max_lon, d_max_lat = default_bbox
    min_lon = _q_float(query, 'min_lon', d_min_lon)
    min_lat = _q_float(query, 'min_lat', d_min_lat)
    max_lon = _q_float(query, 'max_lon', d_max_lon)
    max_lat = _q_float(query, 'max_lat', d_max_lat)
    return (
        d_min_lon if min_lon is None else min_lon,
        d_min_lat if min_lat is None else min_lat,
        d_max_lon if max_lon is None else max_lon,
        d_max_lat if max_lat is None else max_lat,
    )


def _parse_river_and_reach_id(
    query: dict[str, list[str]],
    *,
    allow_hyriv_in_river_id: bool = True,
) -> tuple[int | None, str | None]:
    """Parse `river_id` (int) and `reach_id` (str), routing `HYRIV_*`."""
    river_id_str = _q_opt_str(query, 'river_id')
    reach_id = _q_opt_str(query, 'reach_id')
    if not river_id_str:
        return None, reach_id
    if allow_hyriv_in_river_id and river_id_str.upper().startswith('HYRIV_'):
        return None, reach_id or river_id_str
    parsed_rid = _parse_strict_int(river_id_str)
    if parsed_rid is None:
        raise ValueError(f'Invalid river_id: {river_id_str!r}')
    return parsed_rid, reach_id


def _validate_username(raw: object) -> str:
    """Validate and normalize a request username to match `ProfileManager`."""
    if not isinstance(raw, str):
        raise TypeError('Username must be a string.')
    if raw != raw.strip():
        raise ValueError(
            'Username must not contain leading or trailing whitespace.'
        )
    if not _USERNAME_RE.fullmatch(raw) or '..' in raw or raw.endswith('.'):
        raise ValueError(
            'Invalid username; use 1-64 characters of letters, digits, '
            '".", "_", or "-", starting with a letter or digit and without '
            '"..".'
        )
    return raw.lower()


def _sanitize_error_message(exc: BaseException) -> str:
    """Sanitize a client-facing error message so host paths are redacted."""
    msg = str(exc).strip()
    if not msg:
        return 'Invalid request.'
    return _ABS_PATH_RE.sub('<path>', msg)


def _safe_disposition_filename(name: str) -> str:
    """Return a header-safe ASCII filename for `Content-Disposition`."""
    safe = re.sub(r'[^A-Za-z0-9._-]', '_', name).strip('._')
    return safe or 'download'


def _format_server_url(raw_host: str, port: int) -> str:
    """Build an HTTP server URL with IPv6 hosts properly bracketed."""
    stripped = raw_host.strip()
    host = (
        'localhost'
        if stripped in ('0.0.0.0', '::', '')  # noqa: S104
        else stripped
    )
    if ':' in host and not host.startswith('['):
        host = f'[{host}]'
    return f'http://{host}:{port}'


def _has_control_chars(value: str) -> bool:
    """Return True if `value` contains any ASCII control character."""
    return any(ord(ch) < _ASCII_SPACE or ord(ch) == _ASCII_DEL for ch in value)


def _parse_host_header(
    raw_host: str | None,
) -> tuple[str, int | None] | None:
    """Parse an HTTP `Host` header into `(lowercased_host, port)`."""
    if not raw_host:
        return None
    host_str = raw_host.strip()
    if (
        not host_str
        or host_str.endswith(':')
        or any(
            ch in host_str
            for ch in ('/', '?', '#', '@', ' ', '\t', '\r', '\n', '\x00')
        )
        or _has_control_chars(host_str)
    ):
        return None
    parsed = urllib.parse.urlsplit(f'http://{host_str}')
    try:
        port = parsed.port
    except ValueError:
        return None
    if (
        parsed.username is not None
        or parsed.password is not None
        or parsed.path
        or parsed.query
        or parsed.fragment
        or parsed.hostname is None
    ):
        return None
    return parsed.hostname.lower(), port


def _parse_http_url_origin(
    raw: str,
    *,
    strict_origin: bool,
) -> tuple[str, str, int] | None:
    """Validate an `http(s)` Origin or Referer into `(scheme, host, port)`."""
    forbidden = (
        ('\r', '\n', '\x00', '\t', ' ', '?', '#')
        if strict_origin
        else ('\r', '\n', '\x00', '\t', ' ')
    )
    if (
        not raw
        or raw != raw.strip()
        or any(ch in raw for ch in forbidden)
        or _has_control_chars(raw)
    ):
        return None
    parsed = urllib.parse.urlsplit(raw)
    has_invalid_parts = (
        parsed.scheme not in ('http', 'https')
        or parsed.username is not None
        or parsed.password is not None
        or (
            strict_origin
            and bool(parsed.path or parsed.query or parsed.fragment)
        )
    )
    if has_invalid_parts:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    host = parsed.hostname
    if host is None:
        return None
    if strict_origin:
        authority = raw.split('://', 1)[1]
        if '/' in authority or '@' in authority or authority.endswith(':'):
            return None
    effective_port = (
        port
        if port is not None
        else (
            _HTTPS_DEFAULT_PORT
            if parsed.scheme == 'https'
            else _HTTP_DEFAULT_PORT
        )
    )
    return parsed.scheme, host.lower(), effective_port


def _is_loopback_http_url(raw: str, *, strict_origin: bool) -> bool:
    """Validate an `http(s)` loopback Origin (strict) or Referer URL."""
    parsed = _parse_http_url_origin(raw, strict_origin=strict_origin)
    return parsed is not None and parsed[1] in _LOOPBACK_HOSTS


def _is_same_host_http_url(
    raw: str,
    raw_host: str | None,
    *,
    strict_origin: bool,
) -> bool:
    """Return True iff `raw` is an `http(s)` URL matching `raw_host`."""
    parsed_url = _parse_http_url_origin(raw, strict_origin=strict_origin)
    parsed_host = _parse_host_header(raw_host)
    if parsed_url is None or parsed_host is None:
        return False
    scheme, url_host, url_port = parsed_url
    req_host, req_port = parsed_host
    default_port = (
        _HTTPS_DEFAULT_PORT if scheme == 'https' else _HTTP_DEFAULT_PORT
    )
    effective_req_port = default_port if req_port is None else req_port
    return url_host == req_host and url_port == effective_req_port


def _is_allowed_loopback_origin(origin: str) -> bool:
    """Return True iff `origin` is a strict loopback `http(s)` origin."""
    return _is_loopback_http_url(origin, strict_origin=True)


def _is_allowed_loopback_referer(referer: str) -> bool:
    """Return True iff `referer` is an `http(s)` URL with a loopback host."""
    return _is_loopback_http_url(referer, strict_origin=False)


def _feature_catchment_id(feature: dict[str, Any]) -> str:
    """Extract canonical catchment ID from a GeoJSON watershed feature."""
    raw_props = feature.get('properties')
    props = raw_props if isinstance(raw_props, dict) else {}
    for candidate in (
        props.get('catchment_id'),
        props.get('basin_id'),
        props.get('id'),
        feature.get('id'),
    ):
        if candidate is not None and str(candidate).strip():
            return str(candidate).strip()
    return ''


def _watersheds_by_id(
    watersheds: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Index watershed features by canonical catchment ID."""
    indexed: dict[str, dict[str, Any]] = {}
    for feat in watersheds:
        if not isinstance(feat, dict):
            continue
        cid = _feature_catchment_id(feat)
        if cid:
            indexed[cid] = feat
    return indexed


def _read_regular_file_bytes(path: Path, *, label: str) -> bytes:
    """Read a regular local file after verifying no symlink traversal."""
    resolved = assert_no_symlink_components(path, label=label)
    fd = open_nofollow_regular_fd(resolved)
    try:
        with os.fdopen(fd, 'rb') as handle:
            fd = -1
            return handle.read()
    finally:
        if fd >= 0:
            os.close(fd)


def _read_extracted_attributes_cache(json_cache_path: Path) -> dict[str, Any]:
    """Read `extracted_attributes.json` safely, recovering from corruption."""
    if not json_cache_path.exists() and not is_link_or_junction(
        json_cache_path
    ):
        return {}
    raw_bytes = _read_regular_file_bytes(
        json_cache_path, label='extracted_attributes.json'
    )
    try:
        raw_text = raw_bytes.decode('utf-8').strip()
        if not raw_text:
            return {}
        cached, _ = json.JSONDecoder().raw_decode(raw_text)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        logger.warning(
            'Ignoring corrupt attributes cache %s (%s); recovering cleanly.',
            json_cache_path.name,
            exc,
        )
        return {}
    if not isinstance(cached, dict):
        return {}
    raw_by_id = cached.get('results_by_id', cached)
    return dict(raw_by_id) if isinstance(raw_by_id, dict) else {}


def _write_extracted_attributes_cache(
    json_cache_path: Path,
    results_by_id: dict[str, Any],
) -> None:
    """Atomically persist `extracted_attributes.json` without symlink follow."""
    assert_no_symlink_components(
        json_cache_path.parent, label='attributes directory'
    )
    if is_link_or_junction(json_cache_path):
        raise ValueError(
            f'Refusing to write through symlink: {json_cache_path.name}'
        )
    json_cache_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(
        sanitize_for_json({'results_by_id': results_by_id}),
        indent=2,
        allow_nan=False,
    )
    with atomic_write_path(json_cache_path) as tmp_path:
        tmp_path.write_text(serialized, encoding='utf-8')


def _count_coord_vertices(coords: object, remaining: int) -> int:
    """Count GeoJSON vertices recursively and enforce a strict vertex cap."""
    if not isinstance(coords, list):
        raise TypeError('GeoJSON coordinates must be arrays.')
    if not coords:
        return 0
    first = coords[0]
    if isinstance(first, (int, float)) and not isinstance(first, bool):
        if len(coords) < _COORD_PAIR_MIN_LEN:
            raise ValueError('GeoJSON position must contain at least [x, y].')
        if any(
            isinstance(v, bool)
            or not isinstance(v, (int, float))
            or not math.isfinite(float(v))
            for v in coords[:_COORD_PAIR_MIN_LEN]
        ):
            raise ValueError('GeoJSON coordinates must be finite numbers.')
        if remaining < 1:
            raise ValueError(
                'Uploaded GeoJSON exceeds maximum vertex count '
                f'({_MAX_UPLOAD_VERTICES}).'
            )
        return 1
    total = 0
    for item in coords:
        count = _count_coord_vertices(item, remaining - total)
        total += count
        if total > remaining:
            raise ValueError(
                'Uploaded GeoJSON exceeds maximum vertex count '
                f'({_MAX_UPLOAD_VERTICES}).'
            )
    return total


def _consume_feature_collection_budget(
    feats: object,
    feature_budget: list[int] | None,
) -> list[Any]:
    """Validate `FeatureCollection.features` and decrement feature budget."""
    if not isinstance(feats, list):
        raise TypeError('FeatureCollection must contain features list.')
    if feature_budget is not None:
        feature_budget[0] -= len(feats)
        exceeded = feature_budget[0] < 0
    else:
        exceeded = len(feats) > _MAX_UPLOAD_FEATURES
    if exceeded:
        raise ValueError(
            'GeoJSON payload exceeds maximum feature count '
            f'({_MAX_UPLOAD_FEATURES}).'
        )
    return feats


def _count_geometry_vertices(
    geom_dict: object,
    remaining: int,
    *,
    feature_budget: list[int] | None = None,
) -> int:
    """Count total vertices across a GeoJSON geometry or collection."""
    if not isinstance(geom_dict, dict):
        return 0
    gtype = geom_dict.get('type')
    if gtype == 'FeatureCollection':
        feats = _consume_feature_collection_budget(
            geom_dict.get('features'), feature_budget
        )
        total = 0
        for feat in feats:
            total += _count_geometry_vertices(
                feat, remaining - total, feature_budget=feature_budget
            )
        return total
    if gtype == 'Feature' or (
        'geometry' in geom_dict and 'coordinates' not in geom_dict
    ):
        return _count_geometry_vertices(
            geom_dict.get('geometry'), remaining, feature_budget=feature_budget
        )
    if gtype == 'GeometryCollection':
        geoms = geom_dict.get('geometries')
        if not isinstance(geoms, list):
            raise ValueError('GeometryCollection must contain geometries list.')
        total = 0
        for sub in geoms:
            total += _count_geometry_vertices(
                sub, remaining - total, feature_budget=feature_budget
            )
        return total
    if 'coordinates' in geom_dict:
        return _count_coord_vertices(geom_dict['coordinates'], remaining)
    return 0


def _validate_geojson_limits(
    features: list[Any],
    *,
    label: str = 'GeoJSON payload',
) -> None:
    """Enforce feature-count and vertex-count caps on GeoJSON features."""
    if len(features) > _MAX_UPLOAD_FEATURES:
        raise ValueError(
            f'{label} exceeds maximum feature count ({_MAX_UPLOAD_FEATURES}).'
        )
    remaining_vertices = _MAX_UPLOAD_VERTICES
    feature_budget = [_MAX_UPLOAD_FEATURES - len(features)]
    for feat in features:
        if isinstance(feat, dict):
            used = _count_geometry_vertices(
                feat, remaining_vertices, feature_budget=feature_budget
            )
            remaining_vertices -= used


def _validate_inline_polygon(polygon_input: object) -> None:
    """Enforce feature and vertex caps on an inline polygon/GeoJSON payload."""
    if isinstance(polygon_input, list):
        _validate_geojson_limits(polygon_input, label='Polygon payload')
        return
    if isinstance(polygon_input, dict):
        _count_geometry_vertices(polygon_input, _MAX_UPLOAD_VERTICES)


def _validate_watershed_feature(
    feat: object,
    idx: int,
    remaining_vertices: int,
) -> tuple[dict[str, Any], int]:
    """Validate one GeoJSON Feature, its vertex budget, and `area_km2`."""
    if not isinstance(feat, dict) or feat.get('type') != 'Feature':
        raise ValueError(f'watersheds[{idx}] is not a GeoJSON Feature object.')
    if 'geometry' not in feat:
        raise ValueError(f"watersheds[{idx}] is missing its 'geometry' member.")
    geom_obj = feat.get('geometry')
    used_vertices = 0
    if geom_obj is not None:
        if not isinstance(geom_obj, dict):
            raise ValueError(
                f'watersheds[{idx}].geometry must be a GeoJSON geometry '
                'object or null.'
            )
        try:
            used_vertices = _count_geometry_vertices(
                geom_obj, remaining_vertices
            )
        except (ValueError, TypeError) as exc:
            raise ValueError(
                f'watersheds[{idx}] has invalid geometry: {exc}'
            ) from exc

    raw_props = feat.get('properties')
    if raw_props is not None and not isinstance(raw_props, dict):
        raise ValueError(
            f'watersheds[{idx}].properties must be an object or null.'
        )
    if isinstance(raw_props, dict) and 'area_km2' in raw_props:
        raw_area = raw_props['area_km2']
        if raw_area is not None:
            parsed_area = _parse_float(raw_area)
            if parsed_area is None:
                raise ValueError(
                    f'watersheds[{idx}].properties.area_km2 must be a finite '
                    'number or null.'
                )
            feat = {
                **feat,
                'properties': {**raw_props, 'area_km2': parsed_area},
            }
    return feat, used_vertices


def _normalize_uploaded_feature(
    feat: dict[str, Any],
    idx: int,
) -> tuple[dict[str, Any], dict[str, Any], float] | None:
    """Normalize a user-uploaded GeoJSON feature into a Polygon feature."""
    geom_dict = feat.get('geometry', feat)
    if not isinstance(geom_dict, dict) or 'type' not in geom_dict:
        return None
    try:
        geom = shape(geom_dict)
    except (GEOSException, ValueError, TypeError) as exc:
        raise ValueError(
            f'Invalid GeoJSON geometry at feature {idx}: {exc}'
        ) from exc
    if geom.is_empty:
        return None
    if geom.geom_type not in ('Polygon', 'MultiPolygon'):
        if geom.geom_type != 'GeometryCollection':
            return None
        polys = [
            g for g in geom.geoms if g.geom_type in ('Polygon', 'MultiPolygon')
        ]
        if not polys:
            return None
        try:
            geom = unary_union(polys)
        except (GEOSException, ValueError) as exc:
            raise ValueError(
                f'Invalid GeometryCollection at feature {idx}: {exc}'
            ) from exc

    cent = geom.centroid
    raw_props = feat.get('properties')
    props = dict(raw_props) if isinstance(raw_props, dict) else {}
    cid = (
        props.get('catchment_id')
        or props.get('gauge_id')
        or props.get('station_id')
        or props.get('basin_id')
        or props.get('id')
        or props.get('site_no')
        or props.get('huc8')
        or props.get('HUC8')
        or props.get('huc10')
        or props.get('huc12')
        or f'user_basin_{idx + 1}'
    )
    name = (
        props.get('name')
        or props.get('station_name')
        or props.get('basin_name')
        or props.get('SITE_NAME')
        or f'Watershed {idx + 1} ({cid})'
    )
    lon_scale = _LAT_KM_PER_DEG * float(np.cos(np.radians(cent.y)))
    calc_area = float(geom.area * _LAT_KM_PER_DEG * lon_scale)
    prop_area = _parse_float(props.get('area_km2'))
    if prop_area is None:
        prop_area = _parse_float(props.get('area'))
    area_km2 = round(
        prop_area if (prop_area is not None and prop_area > 0.0) else calc_area,
        2,
    )
    bbox = [round(float(b), 5) for b in geom.bounds]
    norm_f = {
        'type': 'Feature',
        'geometry': mapping(geom),
        'properties': {
            **props,
            'catchment_id': str(cid),
            'name': str(name),
            'area_km2': area_km2,
            'dataset_name': 'Custom User-Uploaded Watershed',
            'delineation_method': 'User GeoJSON Polygon',
            'upstream_reaches_count': 1,
            'stream_order': props.get('stream_order', 3),
            'outlet': {
                'latitude': round(float(cent.y), 4),
                'longitude': round(float(cent.x), 4),
                'snap_distance_m': 0,
            },
            'bbox': bbox,
        },
    }
    summary = {
        'catchment_id': str(cid),
        'name': str(name),
        'area_km2': area_km2,
        'latitude': round(float(cent.y), 4),
        'longitude': round(float(cent.x), 4),
        'bbox': bbox,
    }
    return norm_f, summary, area_km2


def _default_lead_time_for_model(username: str, model_id: str) -> int:
    """Return the selected fine-tune model's lead time, or the default `7`."""
    target = model_id.strip().lower()
    with contextlib.suppress(Exception):
        for entry in list_finetune_models(username):
            if str(entry.get('model_id') or '').strip().lower() == target:
                lead = _parse_strict_int(entry.get('lead_time'))
                if lead is not None and lead >= 1:
                    return lead
    return _DEFAULT_FINETUNE_LEAD_TIME


class _ReuseThreadingHTTPServer(ThreadingHTTPServer):
    """Multi-threaded HTTP server with safe reuse and non-blocking shutdown."""

    allow_reuse_address = True
    daemon_threads = True
    block_on_close = False


class OpenHydroNetHandler(BaseHTTPRequestHandler):
    """HTTP request handler for OpenHydroNet JSON API and static assets."""

    timeout = _REQUEST_SOCKET_TIMEOUT_S

    def _send_security_headers(self) -> None:
        """Write baseline security headers onto the current HTTP response."""
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('X-Frame-Options', 'DENY')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.send_header('Content-Security-Policy', _CONTENT_SECURITY_POLICY)

    def _send_cors_headers(
        self,
        *,
        include_methods: bool = True,
        vary_accept_encoding: bool = False,
    ) -> None:
        """Write strict loopback CORS headers and `Vary` onto the response."""
        origin = self.headers.get('Origin')
        if origin is not None and _is_allowed_loopback_origin(origin):
            self.send_header('Access-Control-Allow-Origin', origin)
        vary = 'Origin, Accept-Encoding' if vary_accept_encoding else 'Origin'
        self.send_header('Vary', vary)
        if include_methods:
            self.send_header(
                'Access-Control-Allow-Methods',
                'GET, POST, OPTIONS',
            )
            self.send_header(
                'Access-Control-Allow-Headers',
                'Content-Type, Authorization, X-User-Profile',
            )

    def _send_bytes(  # noqa: PLR0913
        self,
        content: bytes,
        *,
        content_type: str,
        status: int = HTTPStatus.OK,
        include_methods: bool = False,
        cache_control: str | None = None,
        disposition: str | None = None,
    ) -> None:
        """Write a binary/text response with `Content-Length` & headers."""
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(content)))
        if disposition:
            self.send_header('Content-Disposition', disposition)
        if cache_control:
            self.send_header('Cache-Control', cache_control)
        self._send_security_headers()
        self._send_cors_headers(include_methods=include_methods)
        self.end_headers()
        self.wfile.write(content)

    def _send_tile_png(
        self,
        tile_bytes: bytes,
        status: int = HTTPStatus.OK,
        max_age: int = _TILE_CACHE_MAX_AGE_S,
    ) -> None:
        """Send a PNG raster tile or weather frame response with caching."""
        self._send_bytes(
            tile_bytes,
            content_type='image/png',
            status=status,
            include_methods=False,
            cache_control=f'public, max-age={max_age}',
        )

    def _send_json(self, data: object, status: int = HTTPStatus.OK) -> None:
        """Serialize `data` as strict JSON (optional gzip) & write response."""
        body = json.dumps(
            sanitize_for_json(data),
            allow_nan=False,
        ).encode('utf-8')
        accept_enc = self.headers.get('Accept-Encoding', '')
        gzipped = 'gzip' in accept_enc and len(body) > _GZIP_MIN_BYTES
        payload = gzip.compress(body) if gzipped else body
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        if gzipped:
            self.send_header('Content-Encoding', 'gzip')
        self.send_header('Content-Length', str(len(payload)))
        self.send_header('Cache-Control', _NO_STORE_CACHE_CONTROL)
        self._send_security_headers()
        self._send_cors_headers(vary_accept_encoding=gzipped)
        self.end_headers()
        self.wfile.write(payload)

    def _send_error(
        self,
        message: str,
        status: int = HTTPStatus.BAD_REQUEST,
        code: str | None = None,
    ) -> None:
        """Send a structured JSON error payload."""
        payload: dict[str, Any] = {
            'error': message,
            'message': message,
            'status': 'error',
        }
        if code:
            payload['code'] = code
        self._send_json(payload, status=status)

    def _bound_host(self) -> str:
        """Return the lowercased bind address of the listening socket."""
        addr = getattr(self.server, 'server_address', None)
        return (
            str(addr[0]).strip().lower()
            if isinstance(addr, tuple) and len(addr) >= 1
            else ''
        )

    def _validate_host_header(self) -> bool:
        """Reject non-loopback `Host` headers when bound to loopback."""
        if self._bound_host() not in _LOOPBACK_BIND_HOSTS:
            return True
        raw_host = self.headers.get('Host')
        if not raw_host:
            self._send_error(
                'Missing Host header.', status=HTTPStatus.FORBIDDEN
            )
            return False
        parsed_host = _parse_host_header(raw_host)
        if parsed_host is None or parsed_host[0] not in _LOOPBACK_HOSTS:
            self._send_error(
                'Forbidden Host header.', status=HTTPStatus.FORBIDDEN
            )
            return False
        return True

    def _validate_post_csrf(self) -> bool:
        """Enforce CSRF protections (Sec-Fetch-Site, Origin, Referer, JSON)."""
        sec_fetch_site = (
            (self.headers.get('Sec-Fetch-Site') or '').strip().lower()
        )
        if sec_fetch_site == 'cross-site':
            self._send_error(
                'Cross-site POST requests are forbidden.',
                status=HTTPStatus.FORBIDDEN,
            )
            return False
        is_loopback = self._bound_host() in _LOOPBACK_BIND_HOSTS
        raw_host = self.headers.get('Host')
        origin = self.headers.get('Origin')
        if origin is not None:
            origin_ok = (
                _is_allowed_loopback_origin(origin)
                if is_loopback
                else _is_same_host_http_url(
                    origin, raw_host, strict_origin=True
                )
            )
            if not origin_ok:
                self._send_error(
                    'Forbidden Origin header.',
                    status=HTTPStatus.FORBIDDEN,
                )
                return False
        referer = self.headers.get('Referer')
        if referer is not None:
            referer_ok = (
                _is_allowed_loopback_referer(referer)
                if is_loopback
                else _is_same_host_http_url(
                    referer, raw_host, strict_origin=False
                )
            )
            if not referer_ok:
                self._send_error(
                    'Forbidden Referer header.',
                    status=HTTPStatus.FORBIDDEN,
                )
                return False
        raw_ct = self.headers.get('Content-Type')
        media_type = raw_ct.split(';', 1)[0].strip().lower() if raw_ct else ''
        if media_type != 'application/json':
            self._send_error(
                'Content-Type must be application/json.',
                status=HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
            )
            return False
        return True

    def _parse_content_length(self) -> int | None:
        """Validate `Transfer-Encoding` and `Content-Length` headers."""
        if self.headers.get('Transfer-Encoding'):
            self._send_error(
                'Transfer-Encoding is not supported; send Content-Length.',
                status=HTTPStatus.LENGTH_REQUIRED,
            )
            return None
        raw_cl = self.headers.get('Content-Length')
        if raw_cl is None or not raw_cl.strip():
            return 0
        parsed_cl = _parse_strict_int(raw_cl)
        if parsed_cl is None or parsed_cl < 0:
            self._send_error(
                'Invalid Content-Length header.',
                status=HTTPStatus.BAD_REQUEST,
            )
            return None
        if parsed_cl > _MAX_POST_BODY_BYTES:
            self._send_error(
                'Request body exceeds maximum allowed size.',
                status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            )
            return None
        return parsed_cl

    def _read_post_json_body(self) -> dict[str, Any] | None:
        """Read and strictly parse a bounded JSON object POST body."""
        content_length = self._parse_content_length()
        if content_length is None:
            return None
        if content_length == 0:
            return {}
        try:
            raw_bytes = self.rfile.read(content_length)
            body_text = raw_bytes.decode('utf-8').strip()
            parsed = (
                json.loads(body_text, parse_constant=_reject_non_finite)
                if body_text
                else {}
            )
        except (BrokenPipeError, ConnectionResetError):
            return None
        except (
            OSError,
            UnicodeDecodeError,
            json.JSONDecodeError,
            ValueError,
        ) as exc:
            self._send_error(
                f'Invalid JSON request body: {_sanitize_error_message(exc)}',
                status=HTTPStatus.BAD_REQUEST,
            )
            return None
        if not isinstance(parsed, dict):
            self._send_error(
                'Request body must be a JSON object.',
                status=HTTPStatus.BAD_REQUEST,
            )
            return None
        return parsed

    def _handle_request_exception(
        self, method: str, path: str, exc: Exception
    ) -> None:
        """Map domain and unexpected exceptions to sanitized HTTP responses."""
        if isinstance(
            exc,
            (
                ValueError,
                TypeError,
                UnsupportedHydroATLASLevelError,
                GEOSException,
            ),
        ):
            self._send_error(
                _sanitize_error_message(exc),
                status=HTTPStatus.BAD_REQUEST,
            )
            return
        if isinstance(exc, (FileNotFoundError, LookupError)):
            self._send_error(
                _sanitize_error_message(exc),
                status=HTTPStatus.NOT_FOUND,
            )
            return
        if isinstance(exc, RuntimeError):
            msg_lower = str(exc).lower()
            if 'maximum pending jobs limit' in msg_lower:
                self._send_error(
                    'Too many background jobs queued; please retry later.',
                    status=HTTPStatus.TOO_MANY_REQUESTS,
                )
                return
            if 'jobmanager has been shut down' in msg_lower:
                self._send_error(
                    'Background job service is shutting down.',
                    status=HTTPStatus.SERVICE_UNAVAILABLE,
                )
                return
        logger.error('Unhandled exception in %s %s', method, path, exc_info=exc)
        self._send_error(
            'Internal server error',
            status=HTTPStatus.INTERNAL_SERVER_ERROR,
        )

    def _get_request_username(
        self,
        data: dict[str, Any] | None = None,
    ) -> str:
        """Resolve & strictly validate username from body, header, or query."""
        pm = get_profile_manager()
        if data and 'username' in data and data['username'] is not None:
            raw_body = data['username']
            if raw_body != '':
                return _validate_username(raw_body)
        header_user = self.headers.get('X-User-Profile')
        if header_user is not None and header_user != '':
            return _validate_username(header_user)
        parsed = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(parsed.query)
        if 'username' in q and q['username'] and q['username'][0] != '':
            return _validate_username(q['username'][0])
        return pm.active_username

    def _get_server_url(self) -> str:
        """Build the server base URL from the bound `server_address`."""
        addr = getattr(self.server, 'server_address', None)
        if isinstance(addr, tuple) and len(addr) >= _COORD_PAIR_MIN_LEN:
            return _format_server_url(str(addr[0]), int(addr[1]))
        return DEFAULT_LOCAL_SERVER_URL

    def do_OPTIONS(self) -> None:
        """Handle CORS pre-flight requests."""
        if not self._validate_host_header():
            return
        self._send_bytes(
            b'',
            content_type='text/plain',
            status=HTTPStatus.OK,
            include_methods=True,
        )

    def do_GET(self) -> None:
        """Dispatch HTTP GET requests across JSON API and static routes."""
        if not self._validate_host_header():
            return
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        query = urllib.parse.parse_qs(parsed.query)

        try:
            handler = self._GET_ROUTES.get(path)
            if handler is not None:
                handler(self, query)
                return
            if self._dispatch_prefix_get(path):
                return
            self._send_error('Not Found', status=HTTPStatus.NOT_FOUND)
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:  # noqa: BLE001
            self._handle_request_exception('GET', path, exc)

    def _dispatch_prefix_get(self, path: str) -> bool:
        """Dispatch prefix-matched GET endpoints; return True if handled."""
        if path.startswith('/api/jobs'):
            self._get_jobs(path)
            return True
        if path.startswith('/api/weather/frames/'):
            self._get_weather_frame(path)
            return True
        if path.startswith('/api/weather/tiles/'):
            self._get_weather_tile(path)
            return True
        if path.startswith('/api/tiles/dem/'):
            self._get_dem_tile(path)
            return True
        if path.startswith('/static/'):
            self._get_static_asset(path)
            return True
        return False

    def _get_datasets(self, _query: dict[str, list[str]]) -> None:
        self._send_json({'datasets': list(HYDRO_DATASETS.values())})

    def _get_weather_sources(self, _query: dict[str, list[str]]) -> None:
        self._send_json({'sources': list_weather_sources()})

    def _get_attributes_schema(self, _query: dict[str, list[str]]) -> None:
        self._send_json(build_schema_payload())

    def _get_attributes_map_layer(self, query: dict[str, list[str]]) -> None:
        attribute = _q_str(query, 'attribute', 'ele_mt_sav')
        if attribute not in ATTRIBUTE_REGISTRY:
            self._send_error(
                f"Unknown attribute '{attribute}'",
                status=HTTPStatus.BAD_REQUEST,
            )
            return
        zoom = _q_int(query, 'zoom', _DEFAULT_ATTR_ZOOM, min_val=0)
        level = _q_int(query, 'level')
        bbox = _parse_bbox_query(query, (-90.0, 35.0, -80.0, 45.0))
        extractor = get_attributes_extractor()
        layer_geojson = build_map_layer_geojson(
            extractor,
            bbox=bbox,
            zoom=_DEFAULT_ATTR_ZOOM if zoom is None else zoom,
            attribute=attribute,
            level=level,
        )
        self._send_json(layer_geojson)

    def _get_attributes_extracted(self, _query: dict[str, list[str]]) -> None:
        user = self._get_request_username()
        pm = get_profile_manager()
        json_cache_path = (
            pm.get_attributes_dir(user) / 'extracted_attributes.json'
        )
        results_by_id: dict[str, Any] = {}
        with _user_lock(user):
            raw_by_id = _read_extracted_attributes_cache(json_cache_path)
        for cid, payload in raw_by_id.items():
            if isinstance(payload, dict):
                results_by_id[cid] = card_payload_from_cache_entry(cid, payload)
        results_list = list(results_by_id.values())
        self._send_json(
            {
                'status': 'success',
                'username': user,
                'count': len(results_list),
                'results': results_list,
                'results_by_id': results_by_id,
            }
        )

    def _get_hydro_rivers(self, query: dict[str, list[str]]) -> None:
        raw_dataset = _q_opt_str(query, 'dataset', 'dem') or 'hydroatlas'
        network = _get_river_indexer(raw_dataset)
        if network is None:
            self._send_error(
                f'Unknown hydrography dataset: {raw_dataset}',
                status=HTTPStatus.BAD_REQUEST,
            )
            return
        zoom = _q_int(query, 'zoom', _DEFAULT_RIVERS_ZOOM, min_val=0)
        min_order = _q_int(query, 'min_order', min_val=0)
        min_lon, min_lat, max_lon, max_lat = _parse_bbox_query(
            query, (-180.0, -90.0, 180.0, 90.0)
        )
        geojson = network.get_rivers_in_bbox(
            min_lon=min_lon,
            min_lat=min_lat,
            max_lon=max_lon,
            max_lat=max_lat,
            zoom=_DEFAULT_RIVERS_ZOOM if zoom is None else zoom,
            min_stream_order=min_order,
            prefer_cache=_q_str(query, 'lod') == 'fast',
        )
        self._send_json(geojson)

    def _get_watersheds(self, _query: dict[str, list[str]]) -> None:
        user = self._get_request_username()
        pm = get_profile_manager()
        features = pm.load_watersheds(username=user)
        self._send_json(
            {
                'type': 'FeatureCollection',
                'count': len(features),
                'features': features,
            }
        )

    def _get_jobs(self, path: str) -> None:
        parts = [p for p in path.split('/') if p]
        job_mgr = get_job_manager()
        if len(parts) == _JOBS_ID_PARTS and parts[1] == 'jobs':
            job_id = parts[2]
            job = job_mgr.get_job(job_id)
            if job is None:
                self._send_error(
                    f"Job '{job_id}' not found",
                    status=HTTPStatus.NOT_FOUND,
                )
                return
            self._send_json(job)
            return
        if path == '/api/jobs':
            self._send_json({'jobs': job_mgr.list_jobs(limit=_JOBS_LIST_LIMIT)})
            return
        self._send_error('Not Found', status=HTTPStatus.NOT_FOUND)

    def _get_profile_current(self, _query: dict[str, list[str]]) -> None:
        user = self._get_request_username()
        pm = get_profile_manager()
        self._send_json(
            {
                'active_username': user,
                'profile': pm.get_profile_info(user),
                'available_profiles': pm.list_profiles(),
            }
        )

    def _get_profile_list(self, _query: dict[str, list[str]]) -> None:
        pm = get_profile_manager()
        self._send_json(
            {
                'active_username': pm.active_username,
                'profiles': pm.list_profiles(),
            }
        )

    def _get_account_summary(self, _query: dict[str, list[str]]) -> None:
        user = self._get_request_username()
        pm = get_profile_manager()
        self._send_json(pm.get_account_summary(user))

    def _get_forecast_info(self, _query: dict[str, list[str]]) -> None:
        extractor = ForecastZarrExtractor()
        self._send_json(extractor.get_latest_issue_info())

    def _get_weather_models(self, _query: dict[str, list[str]]) -> None:
        self._send_json(
            {
                'models': get_weather_models_info(),
                'variables': list(SUPPORTED_VARIABLES.values()),
                'sync': get_sync_status(),
            }
        )

    def _get_weather_frame(self, path: str) -> None:
        parts = path.strip('/').split('/')
        if len(parts) != _WEATHER_FRAME_PARTS:
            self._send_error(
                'Expected /api/weather/frames/{model}/{variable}/{step}.png',
                status=HTTPStatus.BAD_REQUEST,
            )
            return
        model, variable, leaf = parts[3], parts[4], parts[5]
        if model not in SUPPORTED_MODELS or variable not in FRAME_VARIABLES:
            self._send_error(
                f'Unsupported weather frame request: {model}/{variable}',
                status=HTTPStatus.BAD_REQUEST,
            )
            return
        if leaf == 'index.json':
            self._send_json(get_frame_index(model, variable))
            return
        if not leaf.endswith('.png'):
            self._send_error(
                'Invalid frame path; expected {step}.png or index.json.',
                status=HTTPStatus.BAD_REQUEST,
            )
            return
        step = _parse_strict_int(leaf.removesuffix('.png'))
        if step is None or step < 0:
            self._send_error(
                'Invalid frame step', status=HTTPStatus.BAD_REQUEST
            )
            return
        png = generate_weather_frame(model, variable, step)
        self._send_tile_png(png, max_age=_FRAME_CACHE_MAX_AGE_S)

    def _get_weather_tile(self, path: str) -> None:
        parts = path.strip('/').split('/')
        if len(parts) != _WEATHER_TILE_MIN_PARTS:
            self._send_error('Not Found', status=HTTPStatus.NOT_FOUND)
            return
        model, variable = parts[3], parts[4]
        step = _parse_strict_int(parts[5])
        z = _parse_strict_int(parts[6])
        x = _parse_strict_int(parts[7])
        y = _parse_strict_int(parts[8].split('.')[0])
        if (
            model not in SUPPORTED_MODELS
            or variable not in SUPPORTED_VARIABLES
            or step is None
            or z is None
            or x is None
            or y is None
        ):
            self._send_error(
                'Invalid weather tile parameters',
                status=HTTPStatus.BAD_REQUEST,
            )
            return
        tile_bytes = generate_raster_tile(model, variable, step, z, x, y)
        self._send_tile_png(tile_bytes)

    def _get_weather_wind_vectors(self, query: dict[str, list[str]]) -> None:
        model = _q_str(query, 'model', 'ecmwf_ifs')
        step = _q_int(query, 'step', 0, min_val=0)
        subsample = _q_int(
            query, 'subsample', _DEFAULT_WIND_SUBSAMPLE, min_val=1
        )
        self._send_json(
            get_wind_vectors(
                model,
                0 if step is None else step,
                _DEFAULT_WIND_SUBSAMPLE if subsample is None else subsample,
            )
        )

    def _get_weather_probe(self, query: dict[str, list[str]]) -> None:
        lat, lon = _parse_lat_lon(query, 40.0, -86.0)
        self._send_json(get_weather_probe(lat, lon))

    def _get_weather_catchment_summary(
        self,
        query: dict[str, list[str]],
    ) -> None:
        step = _q_int(query, 'step', 0, min_val=0)
        watershed_id = _q_opt_str(query, 'catchment_id')
        user = self._get_request_username()
        user_watersheds = get_profile_manager().load_watersheds(user)
        matched_ws: dict[str, Any] | None = None
        if watershed_id:
            matched_ws = _watersheds_by_id(user_watersheds).get(watershed_id)
        if matched_ws is None and user_watersheds:
            matched_ws = user_watersheds[0]
        if matched_ws is None:
            self._send_error(
                'No active catchment found for weather summary.',
                status=HTTPStatus.NOT_FOUND,
            )
            return
        model = _q_str(query, 'model', 'ecmwf_ifs')
        self._send_json(
            get_catchment_weather_summary(
                matched_ws, 0 if step is None else step, model
            )
        )

    def _get_weather_radar_times(self, _query: dict[str, list[str]]) -> None:
        url = validate_public_https_url(
            RAINVIEWER_MAPS_URL,
            label='RainViewer maps URL',
            resolve_dns=False,
        )
        try:
            with requests.get(
                url,
                headers={'User-Agent': 'OpenHydroNet/1.0'},
                timeout=_RADAR_FETCH_TIMEOUT_S,
                allow_redirects=False,
                stream=True,
            ) as resp:
                resp.raise_for_status()
                chunks: list[bytes] = []
                total = 0
                for chunk in resp.iter_content(chunk_size=_RADAR_CHUNK_BYTES):
                    total += len(chunk)
                    if total > _MAX_RADAR_RESPONSE_BYTES:
                        self._send_error(
                            'Upstream radar response exceeded size limit.',
                            status=HTTPStatus.BAD_GATEWAY,
                        )
                        return
                    chunks.append(chunk)
                raw = b''.join(chunks)
        except requests.Timeout:
            self._send_error(
                'Upstream radar service timed out.',
                status=HTTPStatus.GATEWAY_TIMEOUT,
            )
            return
        except requests.RequestException:
            logger.warning(
                'Failed to fetch RainViewer radar times', exc_info=True
            )
            self._send_error(
                'Upstream radar service unavailable.',
                status=HTTPStatus.BAD_GATEWAY,
            )
            return
        try:
            data = json.loads(raw.decode('utf-8'))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_error(
                'Invalid JSON from upstream radar service.',
                status=HTTPStatus.BAD_GATEWAY,
            )
            return
        self._send_json(data)

    def _get_maas_models(self, _query: dict[str, list[str]]) -> None:
        self._send_json(
            {
                'models': [
                    {
                        'id': 'floodhub',
                        'name': 'Google FloodHub',
                        'type': 'AI / Physics',
                        'horizon_days': 7,
                        'units': 'm³/s',
                        'status': 'operational',
                    },
                    {
                        'id': 'glofas',
                        'name': 'Copernicus GloFAS',
                        'type': '30-Day Ensemble (CEMS)',
                        'horizon_days': 15,
                        'units': 'm³/s',
                        'status': 'operational',
                    },
                    {
                        'id': 'geoglows',
                        'name': 'GEOGLOWS ECMWF',
                        'type': '15-Day 51-Member Ensemble',
                        'horizon_days': 15,
                        'units': 'm³/s',
                        'status': 'operational',
                    },
                ]
            }
        )

    def _get_maas_gauges(self, query: dict[str, list[str]]) -> None:
        min_lon, min_lat, max_lon, max_lat = _parse_bbox_query(
            query, (-118.0, 32.0, -116.0, 34.0)
        )
        gauges = fetch_floodhub_gauges_bbox(min_lat, min_lon, max_lat, max_lon)
        self._send_json({'gauges': gauges, 'count': len(gauges)})

    def _get_maas_network(self, query: dict[str, list[str]]) -> None:
        model = _q_str(query, 'model', 'glofas').lower()
        zoom = _q_int(query, 'zoom', _DEFAULT_MAAS_ZOOM, min_val=0)
        min_lon, min_lat, max_lon, max_lat = _parse_bbox_query(
            query, (-180.0, -60.0, 180.0, 75.0)
        )
        refresh = _q_str(query, 'refresh', '0').lower() in ('1', 'true', 'yes')
        self._send_json(
            get_model_network(
                model,
                min_lon,
                min_lat,
                max_lon,
                max_lat,
                _DEFAULT_MAAS_ZOOM if zoom is None else zoom,
                refresh=refresh,
            )
        )

    def _get_maas_forecast(self, query: dict[str, list[str]]) -> None:
        lat, lon = _parse_lat_lon(query, 32.756, -117.252)
        gauge_id = _q_opt_str(query, 'gauge_id')
        river_id, reach_id = _parse_river_and_reach_id(query)
        upstream_area_km2 = _q_float(query, 'upstream_area_km2')
        area_min_km2 = _q_float(query, 'area_min_km2')
        network = _q_opt_str(query, 'network')
        models_str = _q_str(query, 'models', 'floodhub,glofas,geoglows')
        requested_models = [
            m.strip().lower() for m in models_str.split(',') if m.strip()
        ]
        glofas_reference = _q_str(
            query, 'glofas_reference', DEFAULT_GLOFAS_REFERENCE
        ).lower()
        if glofas_reference not in GLOFAS_REFERENCE_FIELDS:
            self._send_error(
                'Invalid glofas_reference; expected one of '
                f'{sorted(GLOFAS_REFERENCE_FIELDS)}',
                status=HTTPStatus.BAD_REQUEST,
            )
            return
        data = get_unified_maas_forecast(
            lat,
            lon,
            gauge_id=gauge_id,
            river_id=river_id,
            requested_models=requested_models,
            reach_id=reach_id,
            upstream_area_km2=upstream_area_km2,
            area_min_km2=area_min_km2,
            network=network,
            glofas_reference=glofas_reference,
        )
        self._send_json(data)

    def _get_maas_watershed(self, query: dict[str, list[str]]) -> None:
        lat, lon = _parse_lat_lon(query, 32.756, -117.252)
        fabric = _q_opt_str(query, 'geofabric', 'fabric') or 'hydroatlas_full'
        gauge_id = _q_opt_str(query, 'gauge_id')
        river_id, _ = _parse_river_and_reach_id(
            query, allow_hyriv_in_river_id=False
        )
        data = get_maas_watershed_polygon(
            lat,
            lon,
            fabric=fabric,
            gauge_id=gauge_id,
            river_id=river_id,
        )
        self._send_json(data)

    def _get_maas_reaches(self, query: dict[str, list[str]]) -> None:
        lat, lon = _parse_lat_lon(query, 32.756, -117.252)
        gauge_id = _q_opt_str(query, 'gauge_id')
        river_id, reach_id = _parse_river_and_reach_id(query)
        upstream_area_km2 = _q_float(query, 'upstream_area_km2')
        network = _q_opt_str(query, 'network')
        reaches = get_maas_fetcher().resolve_reaches(
            lat,
            lon,
            upstream_area_km2=upstream_area_km2,
            network=network,
            river_id=river_id,
            reach_id=reach_id,
            gauge_id=gauge_id,
        )
        self._send_json(reaches)

    def _get_finetune_models(self, _query: dict[str, list[str]]) -> None:
        user = self._get_request_username()
        self._send_json(
            {
                'models': list_finetune_models(user),
                'forecast_models': list_forecast_models(user),
            }
        )

    def _send_finetune_call(self, fn: Callable[[], dict[str, Any]]) -> None:
        """Execute a fine-tuning service call, mapping domain errors to 400."""
        try:
            payload = fn()
        except (
            ValueError,
            FileNotFoundError,
            KeyError,
            RuntimeError,
            TypeError,
        ) as exc:
            self._send_error(
                _sanitize_error_message(exc), status=HTTPStatus.BAD_REQUEST
            )
            return
        self._send_json(payload)

    def _get_finetune_status(self, query: dict[str, list[str]]) -> None:
        user = self._get_request_username()
        raw_basin_id = _q_opt_str(query, 'basin_id', 'catchment_id') or ''
        basin_id = self._resolve_finetune_basin_id(user, raw_basin_id)
        model_id = _q_str(query, 'model_id', _DEFAULT_MODEL_ID)
        split_ratio = _q_float(query, 'split_ratio')
        forcing_mode = _q_opt_str(query, 'forcing_mode')
        self._send_finetune_call(
            lambda: get_finetune_workspace_status(
                username=user,
                basin_id=basin_id,
                model_id=model_id,
                split_ratio=split_ratio,
                forcing_mode=forcing_mode,
            )
        )

    def _get_finetune_run_progress(self, query: dict[str, list[str]]) -> None:
        user = self._get_request_username()
        raw_basin_id = _q_opt_str(query, 'basin_id', 'catchment_id') or ''
        basin_id = self._resolve_finetune_basin_id(user, raw_basin_id)
        self._send_json(get_finetune_run_progress(user, basin_id))

    def _resolve_forecast_query_catchments(
        self,
        user: str,
        query: dict[str, list[str]],
    ) -> tuple[str | None, list[str]]:
        """Extract single and batch catchment IDs from forecast query args."""
        catchment_id = _q_opt_str(query, 'catchment_id', 'basin_id')
        raw_cids = query.get('catchment_ids', []) + query.get('basin_ids', [])
        catchment_ids = [
            part.strip()
            for item in raw_cids
            if item
            for part in str(item).split(',')
            if part.strip()
        ]
        if not catchment_id and catchment_ids:
            catchment_id = catchment_ids[0]
        if not catchment_id:
            ws = get_profile_manager().load_watersheds(user)
            if ws:
                catchment_id = _feature_catchment_id(ws[0]) or None
        return catchment_id, catchment_ids

    def _get_forecast_status(self, query: dict[str, list[str]]) -> None:
        user = self._get_request_username()
        lookback_days = _q_int(
            query,
            'nowcast_lookback_days',
            _DEFAULT_LOOKBACK_DAYS,
            min_val=_MIN_LOOKBACK_DAYS,
            max_val=_MAX_LOOKBACK_DAYS,
        )
        query_upstream = _q_str(query, 'query_upstream', '1') not in (
            '0',
            'false',
            'False',
        )
        requested_issue_date = _q_opt_str(
            query, 'issue_date', 'requested_issue_date'
        )
        model_id = _q_str(query, 'model_id', _DEFAULT_MODEL_ID)
        if not is_valid_issue_date_str(requested_issue_date):
            self._send_error(
                f'Invalid issue_date {requested_issue_date!r}; expected '
                'YYYY-MM-DD.',
                status=HTTPStatus.BAD_REQUEST,
            )
            return

        catchment_id, catchment_ids = self._resolve_forecast_query_catchments(
            user, query
        )
        if not catchment_id:
            self._send_json(
                {
                    'status': 'no_catchment',
                    'username': user,
                    'basin_id': None,
                    'model_id': model_id,
                    'available_models': list_forecast_models(user),
                    'selected_catchment_ids': [],
                    'catchments_status': {},
                    'issue_date': None,
                    'expected_state_date': None,
                    'saved_state': {'exists': False, 'state_date': None},
                    'is_state_from_previous_day': False,
                    'can_fetch_hotstart': False,
                    'can_run_coldstart': False,
                    'can_run_hotstart': False,
                    'coldstart_status_message': (
                        'Select or delineate a catchment first.'
                    ),
                    'hotstart_status_message': (
                        'Select or delineate a catchment first.'
                    ),
                    'nowcast_products': {},
                    'forecast_products': {},
                    'input_products': {},
                }
            )
            return

        payload = inspect_realtime_stores_for_basin(
            username=user,
            basin_id=catchment_id,
            nowcast_lookback_days=(
                _DEFAULT_LOOKBACK_DAYS
                if lookback_days is None
                else lookback_days
            ),
            query_upstream_if_empty=query_upstream,
            basin_ids=catchment_ids or None,
            requested_issue_date=requested_issue_date,
            model_id=model_id,
        )
        self._send_json(payload)

    def _get_forecast_fetch_progress(self, query: dict[str, list[str]]) -> None:
        user = self._get_request_username()
        catchment_id, catchment_ids = self._resolve_forecast_query_catchments(
            user, query
        )
        payload = get_realtime_fetch_progress(
            username=user,
            catchment_id=catchment_id,
            catchment_ids=catchment_ids or None,
        )
        self._send_json(payload)

    def _get_forecast_run_progress(self, query: dict[str, list[str]]) -> None:
        user = self._get_request_username()
        catchment_id, catchment_ids = self._resolve_forecast_query_catchments(
            user, query
        )
        payload = get_realtime_run_progress(
            username=user,
            catchment_id=catchment_id,
            catchment_ids=catchment_ids or None,
        )
        self._send_json(payload)

    def _get_forecast_assimilate_progress(
        self,
        query: dict[str, list[str]],
    ) -> None:
        user = self._get_request_username()
        catchment_id = _q_opt_str(query, 'catchment_id', 'basin_id')
        payload = get_variational_assimilation_progress(
            username=user,
            catchment_id=catchment_id,
        )
        self._send_json(payload)

    def _get_archives(self, _query: dict[str, list[str]]) -> None:
        user = self._get_request_username()
        pm = get_profile_manager()
        archives: list[dict[str, Any]] = []
        seen_paths: set[str] = set()

        self._collect_historical_archives(user, pm, archives, seen_paths)
        self._collect_forecast_archives(user, pm, archives, seen_paths)
        self._collect_attribute_archives(user, pm, archives, seen_paths)
        self._collect_polygon_archives(user, pm, archives, seen_paths)
        self._send_json({'archives': archives})

    def _collect_historical_archives(
        self,
        user: str,
        pm: ProfileManager,
        archives: list[dict[str, Any]],
        seen_paths: set[str],
    ) -> None:
        p_dir = pm.get_profile_dir(user)
        hist_dirs = (
            pm.get_historical_dir(user),
            pm.get_dynamics_dir(user),
            pm.get_targets_dir(user),
            p_dir / 'archives',
        )
        for base_dir in hist_dirs:
            if not base_dir.exists():
                continue
            for item in find_zarr_dirs(base_dir):
                if 'forecast' in item.name or str(item) in seen_paths:
                    continue
                seen_paths.add(str(item))
                meta = pm.inspect_zarr_store(
                    item,
                    p_dir,
                    default_category='Historical Data',
                )
                basin_list = list(meta.get('basins') or [])
                n_times = int(meta.get('n_timesteps') or 0)
                size_bytes = int(meta.get('size_bytes') or 0)
                is_master = (
                    item.name == HISTORICAL_MASTER_ZARR_NAME
                    or len(basin_list) > 1
                )
                cid = (
                    f'HISTORICAL_{len(basin_list)}_BASINS'
                    if is_master
                    else (
                        basin_list[0]
                        if basin_list
                        else (
                            item.parent.name
                            if item.parent != base_dir
                            else item.stem
                        )
                    )
                )
                archives.append(
                    {
                        'catchment_id': cid,
                        'name': item.name,
                        'filename': item.name,
                        'type': (
                            'master_historical' if is_master else 'historical'
                        ),
                        'category': 'Historical Data',
                        'size_bytes': size_bytes,
                        'size_mb': round(size_bytes / _BYTES_PER_MIB, 3),
                        'total_basins': len(basin_list),
                        'basins': basin_list,
                        'n_timesteps': n_times,
                        'path': str(item),
                    }
                )

    def _collect_forecast_archives(
        self,
        user: str,
        pm: ProfileManager,
        archives: list[dict[str, Any]],
        seen_paths: set[str],
    ) -> None:
        p_dir = pm.get_profile_dir(user)
        fc_dirs = [pm.get_forecast_dir(user)]
        rt_dir = p_dir / 'realtime'
        if rt_dir.exists():
            fc_dirs.append(rt_dir)
        for base_dir in fc_dirs:
            if not base_dir.exists():
                continue
            for item in find_zarr_dirs(base_dir):
                if str(item) in seen_paths:
                    continue
                seen_paths.add(str(item))
                meta = pm.inspect_zarr_store(
                    item,
                    p_dir,
                    default_category='Forecast Weather',
                )
                mfc_basins = list(meta.get('basins') or [])
                mfc_lead = int(
                    meta.get('lead_time_days') or meta.get('n_timesteps') or 0
                )
                size_bytes = int(meta.get('size_bytes') or 0)
                cid = (
                    f'FORECAST_{len(mfc_basins)}_BASINS'
                    if len(mfc_basins) > 1
                    else (mfc_basins[0] if mfc_basins else item.stem)
                )
                archives.append(
                    {
                        'catchment_id': cid,
                        'name': item.name,
                        'filename': item.name,
                        'type': 'forecast',
                        'category': 'Forecast Weather',
                        'size_bytes': size_bytes,
                        'size_mb': round(size_bytes / _BYTES_PER_MIB, 3),
                        'total_basins': len(mfc_basins),
                        'basins': mfc_basins,
                        'lead_time_days': mfc_lead,
                        'path': str(item),
                    }
                )

    def _collect_attribute_archives(
        self,
        user: str,
        pm: ProfileManager,
        archives: list[dict[str, Any]],
        seen_paths: set[str],
    ) -> None:
        quoted_user = urllib.parse.quote(user, safe='')
        for base_dir in (pm.get_attributes_dir(user), pm.get_statics_dir(user)):
            if not base_dir.exists():
                continue
            for ext in ('*.csv', '*.json', '*.parquet', '*.nc'):
                for attr_file in base_dir.rglob(ext):
                    if (
                        str(attr_file) in seen_paths
                        or is_link_or_junction(attr_file)
                        or not attr_file.is_file()
                    ):
                        continue
                    seen_paths.add(str(attr_file))
                    size_bytes = attr_file.stat().st_size
                    archives.append(
                        {
                            'catchment_id': attr_file.stem,
                            'name': attr_file.name,
                            'filename': attr_file.name,
                            'type': 'attributes',
                            'category': 'Static Attributes',
                            'size_bytes': size_bytes,
                            'size_mb': round(size_bytes / _BYTES_PER_MIB, 3),
                            'download_url': (
                                f'/api/attributes/csv?username={quoted_user}'
                                if attr_file.suffix == '.csv'
                                else None
                            ),
                            'path': str(attr_file),
                        }
                    )

    def _collect_polygon_archives(
        self,
        user: str,
        pm: ProfileManager,
        archives: list[dict[str, Any]],
        seen_paths: set[str],
    ) -> None:
        has_watersheds = bool(pm.load_watersheds(user))
        base_dir = pm.get_polygons_dir(user)
        if not base_dir.exists():
            return
        for ext in ('*.geojson', '*.json', '*.shp', '*.gpkg'):
            for poly_file in base_dir.glob(ext):
                if poly_file.name == 'watersheds.json' and not has_watersheds:
                    continue
                if (
                    str(poly_file) in seen_paths
                    or is_link_or_junction(poly_file)
                    or not poly_file.is_file()
                ):
                    continue
                seen_paths.add(str(poly_file))
                size_bytes = poly_file.stat().st_size
                archives.append(
                    {
                        'catchment_id': poly_file.stem,
                        'name': poly_file.name,
                        'filename': poly_file.name,
                        'type': 'polygons',
                        'category': 'Polygons & Boundaries',
                        'size_bytes': size_bytes,
                        'size_mb': round(size_bytes / _BYTES_PER_MIB, 3),
                        'path': str(poly_file),
                    }
                )

    def _get_attributes_csv(self, _query: dict[str, list[str]]) -> None:
        user = self._get_request_username()
        pm = get_profile_manager()
        csv_candidates = (
            pm.get_attributes_dir(user) / 'caravan_hydroatlas_attributes.csv',
            pm.get_profile_dir(user)
            / 'archives'
            / 'caravan_hydroatlas_attributes.csv',
        )
        csv_path = next(
            (p for p in csv_candidates if p.exists() or is_link_or_junction(p)),
            None,
        )
        if csv_path is None:
            self._send_error(
                'Caravan attributes CSV has not been extracted yet.',
                status=HTTPStatus.NOT_FOUND,
            )
            return
        content = _read_regular_file_bytes(
            csv_path, label='caravan_hydroatlas_attributes.csv'
        )
        self._send_bytes(
            content,
            content_type='text/csv; charset=utf-8',
            disposition='attachment; filename="attributes.csv"',
            cache_control=_NO_STORE_CACHE_CONTROL,
        )

    def _get_dem_tile(self, path: str) -> None:
        parts = path.removeprefix('/api/tiles/dem/').split('/')
        if len(parts) != _DEM_TILE_PARTS or not parts[2].endswith('.png'):
            self._send_error(
                'Invalid tile coordinates', status=HTTPStatus.BAD_REQUEST
            )
            return
        z = _parse_strict_int(parts[0])
        x = _parse_strict_int(parts[1])
        y = _parse_strict_int(parts[2].removesuffix('.png'))
        if z is None or x is None or y is None:
            self._send_error(
                'Invalid tile coordinates', status=HTTPStatus.BAD_REQUEST
            )
            return
        tile_bytes = get_dem_tile_server().render_tile(z, x, y)
        self._send_tile_png(tile_bytes)

    def _get_index_html(self, _query: dict[str, list[str]]) -> None:
        index_path = STATIC_DIR / 'index.html'
        try:
            content = _read_regular_file_bytes(index_path, label='index.html')
        except (FileNotFoundError, ValueError, OSError):
            self._send_error('Not Found', status=HTTPStatus.NOT_FOUND)
            return
        self._send_bytes(
            content,
            content_type='text/html; charset=utf-8',
            cache_control=_NO_STORE_CACHE_CONTROL,
        )

    def _get_static_asset(self, path: str) -> None:
        rel_path = urllib.parse.unquote(path.removeprefix('/static/'))
        if (
            not rel_path
            or '\x00' in rel_path
            or rel_path.startswith('/')
            or '\\' in rel_path
        ):
            self._send_error('Not Found', status=HTTPStatus.NOT_FOUND)
            return
        try:
            static_root = assert_no_symlink_components(
                STATIC_DIR, label='static dir'
            )
            resolved = assert_no_symlink_components(
                STATIC_DIR / rel_path, label='static asset'
            )
            if not resolved.is_relative_to(static_root) or (
                resolved == static_root
            ):
                self._send_error('Not Found', status=HTTPStatus.NOT_FOUND)
                return
            content = _read_regular_file_bytes(resolved, label='static asset')
        except (FileNotFoundError, ValueError, OSError):
            self._send_error('Not Found', status=HTTPStatus.NOT_FOUND)
            return

        mime, _ = mimetypes.guess_type(str(resolved))
        suffix = resolved.suffix.lower()
        if suffix in ('.csv', '.zip'):
            content_type = (
                'text/csv; charset=utf-8'
                if suffix == '.csv'
                else (mime or 'application/zip')
            )
            safe_name = _safe_disposition_filename(resolved.name)
            self._send_bytes(
                content,
                content_type=content_type,
                disposition=f'attachment; filename="{safe_name}"',
            )
            return
        self._send_bytes(
            content,
            content_type=mime or 'application/octet-stream',
        )

    def do_POST(self) -> None:
        """Dispatch HTTP POST requests across JSON API endpoints."""
        if not self._validate_host_header():
            return
        if not self._validate_post_csrf():
            return
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        handler = self._POST_ROUTES.get(path)
        if handler is None:
            self._send_error('Not Found', status=HTTPStatus.NOT_FOUND)
            return

        data = self._read_post_json_body()
        if data is None:
            return
        try:
            handler(self, data)
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:  # noqa: BLE001
            self._handle_request_exception('POST', path, exc)

    def _submit_or_run_job(  # noqa: PLR0913
        self,
        *,
        run_async: bool,
        job_type: str,
        task_fn: Callable[..., dict[str, Any]],
        task_kwargs: dict[str, Any],
        queued_response: dict[str, Any],
        metadata: dict[str, Any],
        notify_email: str = '',
    ) -> None:
        """Submit `task_fn` to `JobManager` when async or execute inline."""
        if run_async:
            job_id = get_job_manager().submit_job(
                job_type=job_type,
                task_fn=task_fn,
                notify_email=notify_email or None,
                server_url=self._get_server_url(),
                metadata=metadata,
                **task_kwargs,
            )
            self._send_json(
                {'status': 'queued', 'job_id': job_id, **queued_response}
            )
            return
        self._send_json(task_fn(**task_kwargs))

    def _validate_forecast_mode(  # noqa: PLR0913
        self,
        *,
        mode: str,
        user: str,
        catchment_id: object,
        catchment_ids: Any,  # noqa: ANN401
        model_id: str,
        capability_key: str,
        action_label: str,
    ) -> bool:
        """Validate `coldstart`/`hotstart` mode and hot-start readiness."""
        norm_mode = mode.lower().strip().replace('-', '').replace('_', '')
        if norm_mode not in ('coldstart', 'hotstart'):
            self._send_error(
                f"Invalid mode {mode!r}; expected 'coldstart' or 'hotstart'.",
                status=HTTPStatus.BAD_REQUEST,
            )
            return False
        if norm_mode == 'hotstart':
            status_info = inspect_realtime_stores_for_basin(
                username=user,
                basin_id=str(catchment_id or ''),
                basin_ids=catchment_ids,
                model_id=model_id,
            )
            if not status_info.get(capability_key, False):
                msg = status_info.get('hotstart_status_message', '')
                self._send_error(
                    f'Cannot {action_label} in Hot-Start mode: {msg}',
                    status=HTTPStatus.BAD_REQUEST,
                )
                return False
        return True

    def _require_finetune_basin(
        self,
        user: str,
        data: dict[str, Any],
        *,
        missing_message: str = _MISSING_FINETUNE_BASIN_MSG,
    ) -> str | None:
        """Resolve a fine-tuning basin ID or send HTTP 400 if none exists."""
        basin_id = self._resolve_finetune_basin_id(
            user, data.get('basin_id') or data.get('catchment_id')
        )
        if not basin_id:
            self._send_error(missing_message, status=HTTPStatus.BAD_REQUEST)
            return None
        return basin_id

    def _post_delineate(self, data: dict[str, Any]) -> None:
        raw_dataset = (
            data.get('dataset')
            or data.get('dem')
            or data.get('dem_id')
            or 'hydroatlas'
        )
        lat = _body_float(data, 'latitude', min_val=-_MAX_LAT, max_val=_MAX_LAT)
        lon = _body_float(
            data, 'longitude', min_val=-_MAX_LON, max_val=_MAX_LON
        )
        snap_radius = _body_float(data, 'snap_radius_km', min_val=0.0)
        mode = str(data.get('mode') or 'dem_flow_direction')

        if lat is None or lon is None:
            self._send_error(
                'Missing latitude or longitude', status=HTTPStatus.BAD_REQUEST
            )
            return

        delineator = _get_delineator(str(raw_dataset))
        if delineator is None:
            self._send_error(
                f'Unknown hydrography dataset: {raw_dataset}',
                status=HTTPStatus.BAD_REQUEST,
            )
            return

        user = self._get_request_username(data)
        pm = get_profile_manager()
        geojson = delineator.delineate_catchment(
            lat=lat,
            lon=lon,
            snap_radius_km=snap_radius,
            mode=mode,
        )
        catchment_id = str(geojson['properties']['catchment_id'])
        geojson['properties']['source'] = 'delineated'

        with _user_lock(user):
            existing_feats = pm.load_watersheds(user)
            updated = False
            for i, ef in enumerate(existing_feats):
                if _feature_catchment_id(ef) == catchment_id:
                    existing_name = (ef.get('properties') or {}).get('name')
                    if isinstance(existing_name, str) and existing_name.strip():
                        geojson['properties']['name'] = existing_name.strip()
                    existing_feats[i] = geojson
                    updated = True
                    break
            if not updated:
                existing_feats.append(geojson)
            pm.save_watersheds(existing_feats, username=user)
        self._send_json(geojson)

    def _post_watersheds_delete(self, data: dict[str, Any]) -> None:
        user = self._get_request_username(data)
        pm = get_profile_manager()
        catchment_id = data.get('catchment_id')
        if not catchment_id or not str(catchment_id).strip():
            self._send_error(
                'Missing catchment_id to delete', status=HTTPStatus.BAD_REQUEST
            )
            return
        cid = str(catchment_id).strip()
        with _user_lock(user):
            existing_feats = pm.load_watersheds(user)
            new_feats = [
                f for f in existing_feats if _feature_catchment_id(f) != cid
            ]
            deleted = len(new_feats) < len(existing_feats)
            pm.save_watersheds(new_feats, username=user)
            if deleted:
                with contextlib.suppress(ValueError):
                    clear_finetune_data(username=user, basin_id=cid)

        self._send_json(
            {
                'status': 'deleted' if deleted else 'not_found',
                'catchment_id': cid,
                'remaining_count': len(new_feats),
            }
        )

    def _post_watersheds_rename(self, data: dict[str, Any]) -> None:
        user = self._get_request_username(data)
        pm = get_profile_manager()
        catchment_id = data.get('catchment_id')
        new_name = data.get('name')

        if (
            not isinstance(catchment_id, str)
            or not catchment_id.strip()
            or not is_valid_watershed_name(new_name)
        ):
            self._send_error(
                'Missing catchment_id or valid name (1-120 printable chars)',
                status=HTTPStatus.BAD_REQUEST,
            )
            return

        clean_id = catchment_id.strip()
        clean_name = str(new_name).strip()

        with _user_lock(user):
            existing_feats = pm.load_watersheds(user)
            if clean_id not in _watersheds_by_id(existing_feats):
                self._send_error(
                    'Catchment not found', status=HTTPStatus.NOT_FOUND
                )
                return
            updated_feature = pm.rename_watershed(
                clean_id,
                clean_name,
                username=user,
            )
        self._send_json(
            {
                'status': 'renamed',
                'feature': sanitize_for_json(updated_feature),
            }
        )

    def _post_watersheds_clear(self, data: dict[str, Any]) -> None:
        user = self._get_request_username(data)
        pm = get_profile_manager()
        with _user_lock(user):
            existing_ids = [
                cid
                for feat in pm.load_watersheds(user)
                if (cid := _feature_catchment_id(feat))
            ]
            pm.save_watersheds([], username=user)
            for cid in existing_ids:
                with contextlib.suppress(ValueError):
                    clear_finetune_data(username=user, basin_id=cid)
            attr_dir = pm.get_attributes_dir(user)
            for fname in (
                'extracted_attributes.json',
                'caravan_hydroatlas_attributes.csv',
            ):
                fpath = attr_dir / fname
                if not is_link_or_junction(fpath):
                    fpath.unlink(missing_ok=True)
        self._send_json({'status': 'cleared', 'remaining_count': 0})

    def _post_profile_login(self, data: dict[str, Any]) -> None:
        raw_username = data.get('username')
        clean_user = (
            _GUEST_USERNAME
            if raw_username is None or raw_username == ''
            else _validate_username(raw_username)
        )
        create_if_missing = bool(data.get('create_if_missing', True))
        pm = get_profile_manager()
        if (
            not create_if_missing
            and clean_user != _GUEST_USERNAME
            and not pm.account_exists(clean_user)
        ):
            self._send_error(
                f"Account '{clean_user}' does not exist. Click "
                "'Create Account' to make a new account.",
                status=HTTPStatus.NOT_FOUND,
            )
            return

        prof = pm.login_profile(
            username=clean_user,
            email=data.get('email'),
            display_name=data.get('display_name'),
            settings=data.get('settings'),
            create_if_missing=create_if_missing,
        )
        active_user = str(prof.get('username') or _GUEST_USERNAME)
        loaded_feats = pm.load_watersheds(active_user)
        self._send_json(
            {
                'status': 'success',
                'message': f"Logged in as '{active_user}'",
                'profile': prof,
                'watersheds': loaded_feats,
                'count': len(loaded_feats),
                'account_summary': pm.get_account_summary(active_user),
            }
        )

    def _post_profile_create(self, data: dict[str, Any]) -> None:
        raw_username = data.get('username')
        pm = get_profile_manager()
        if not isinstance(raw_username, str) or not raw_username.strip():
            self._send_error(
                'Please enter a username (letters, numbers, _, -, .).',
                status=HTTPStatus.BAD_REQUEST,
            )
            return
        clean_user = _validate_username(raw_username)
        if clean_user == _GUEST_USERNAME:
            self._send_error(
                "'guest' is reserved for the guest session. "
                'Choose another username.',
                status=HTTPStatus.BAD_REQUEST,
            )
            return
        if pm.account_exists(clean_user):
            self._send_error(
                f"Account '{clean_user}' already exists. Sign in instead.",
                status=HTTPStatus.CONFLICT,
            )
            return

        prof = pm.create_account(
            username=clean_user,
            email=data.get('email'),
            display_name=data.get('display_name'),
        )
        created_user = str(prof.get('username') or clean_user)
        self._send_json(
            {
                'status': 'success',
                'message': f"Created account '{created_user}'",
                'profile': prof,
                'watersheds': [],
                'count': 0,
                'account_summary': pm.get_account_summary(created_user),
            }
        )

    def _post_profile_delete(self, data: dict[str, Any]) -> None:
        raw_username = data.get('username')
        pm = get_profile_manager()
        if not isinstance(raw_username, str) or not raw_username.strip():
            self._send_error(
                'Specify an account username to remove.',
                status=HTTPStatus.BAD_REQUEST,
                code='invalid_account',
            )
            return
        try:
            clean_user = _validate_username(raw_username)
        except ValueError as exc:
            self._send_error(
                str(exc),
                status=HTTPStatus.BAD_REQUEST,
                code='invalid_account',
            )
            return
        if clean_user == _GUEST_USERNAME:
            self._send_error(
                'The guest session cannot be removed.',
                status=HTTPStatus.BAD_REQUEST,
                code='invalid_account',
            )
            return
        with _user_lock(clean_user):
            if not pm.account_exists(clean_user):
                self._send_error(
                    f"Account '{clean_user}' does not exist.",
                    status=HTTPStatus.NOT_FOUND,
                    code='account_not_found',
                )
                return

            removed = pm.delete_account(clean_user)
        prof = pm.get_profile_info(pm.active_username)
        loaded_feats = pm.load_watersheds(pm.active_username)
        self._send_json(
            {
                'status': 'success',
                'message': f"Removed account '{removed}'",
                'removed': removed,
                'profile': prof,
                'watersheds': loaded_feats,
                'count': len(loaded_feats),
                'account_summary': pm.get_account_summary(pm.active_username),
            }
        )

    def _post_profile_logout(self, _data: dict[str, Any]) -> None:
        pm = get_profile_manager()
        prof = pm.logout_profile()
        loaded_feats = pm.load_watersheds(_GUEST_USERNAME)
        self._send_json(
            {
                'status': 'success',
                'message': 'Switched to Guest profile',
                'profile': prof,
                'watersheds': loaded_feats,
                'count': len(loaded_feats),
                'account_summary': pm.get_account_summary(_GUEST_USERNAME),
            }
        )

    def _post_profile_settings(self, data: dict[str, Any]) -> None:
        """Merge `settings` into the requesting user's `profile.json`."""
        user = self._get_request_username(data)
        settings = data.get('settings')
        if not isinstance(settings, dict):
            self._send_error(
                "Expected a 'settings' object mapping preference names to"
                ' values.',
                status=HTTPStatus.BAD_REQUEST,
            )
            return
        pm = get_profile_manager()
        if user != _GUEST_USERNAME and not pm.account_exists(user):
            self._send_error(
                f"Account '{user}' does not exist.",
                status=HTTPStatus.NOT_FOUND,
                code='account_not_found',
            )
            return
        prof = pm.save_settings(settings, username=user)
        self._send_json(
            {
                'status': 'saved',
                'username': prof['username'],
                'profile': prof,
            }
        )

    @staticmethod
    def _parse_watersheds_payload(
        payload: object,
    ) -> list[dict[str, Any]] | str:
        """Validate a `watersheds` payload into a list of GeoJSON Features."""
        if isinstance(payload, dict):
            if payload.get('type') != 'FeatureCollection':
                return (
                    "'watersheds' object must be a GeoJSON FeatureCollection."
                )
            payload = payload.get('features')
        if not isinstance(payload, list):
            return (
                "'watersheds' must be a list of GeoJSON Features or a"
                ' FeatureCollection.'
            )
        if len(payload) > _MAX_UPLOAD_FEATURES:
            return (
                'Watersheds payload exceeds maximum feature count '
                f'({_MAX_UPLOAD_FEATURES}).'
            )
        normalized: list[dict[str, Any]] = []
        remaining_vertices = _MAX_UPLOAD_VERTICES
        for idx, feat in enumerate(payload):
            try:
                norm_feat, used = _validate_watershed_feature(
                    feat, idx, remaining_vertices
                )
            except ValueError as exc:
                return str(exc)
            remaining_vertices -= used
            normalized.append(norm_feat)
        return normalized

    def _post_profile_save_watersheds(self, data: dict[str, Any]) -> None:
        """Persist the profile's watersheds and rebuild catchment artifacts."""
        user = self._get_request_username(data)
        pm = get_profile_manager()
        with _user_lock(user):
            if 'watersheds' in data:
                parsed = self._parse_watersheds_payload(data['watersheds'])
                if isinstance(parsed, str):
                    self._send_error(parsed, status=HTTPStatus.BAD_REQUEST)
                    return
                features = parsed
            else:
                features = pm.load_watersheds(user)
            pm.save_watersheds(features, username=user)
            basin_ids = [
                _feature_catchment_id(f) for f in pm.load_watersheds(user)
            ]
        self._send_json(
            {
                'status': 'saved',
                'count': len(basin_ids),
                'username': user,
                'catchment_ids': basin_ids,
            }
        )

    @staticmethod
    def _extract_raw_geojson_features(polygon_data: object) -> list[Any]:
        if isinstance(polygon_data, list):
            return polygon_data
        if not isinstance(polygon_data, dict):
            return []
        gtype = polygon_data.get('type')
        if gtype == 'FeatureCollection':
            features = polygon_data.get('features', [])
            return list(features) if isinstance(features, list) else []
        if gtype == 'Feature':
            return [polygon_data]
        return [
            {
                'type': 'Feature',
                'geometry': polygon_data.get('geometry', polygon_data),
                'properties': polygon_data.get('properties', {}),
            }
        ]

    @staticmethod
    def _merge_watershed_features(
        existing_feats: list[dict[str, Any]],
        new_feats: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        index_by_id = {
            _feature_catchment_id(f): i for i, f in enumerate(existing_feats)
        }
        for nf in new_feats:
            cid = _feature_catchment_id(nf)
            if cid in index_by_id:
                existing_feats[index_by_id[cid]] = nf
            else:
                index_by_id[cid] = len(existing_feats)
                existing_feats.append(nf)
        return existing_feats

    def _post_polygons_upload(self, data: dict[str, Any]) -> None:
        polygon_data = data.get('polygon') or data.get('geojson') or data
        if not polygon_data:
            self._send_error(
                'No polygon or GeoJSON payload provided',
                status=HTTPStatus.BAD_REQUEST,
            )
            return

        raw_features = self._extract_raw_geojson_features(polygon_data)
        if not raw_features:
            self._send_error(
                'No features found in GeoJSON', status=HTTPStatus.BAD_REQUEST
            )
            return
        _validate_geojson_limits(raw_features, label='Uploaded GeoJSON')

        normalized_features: list[dict[str, Any]] = []
        summaries: list[dict[str, Any]] = []
        total_area = 0.0
        for idx, feat in enumerate(raw_features):
            if not isinstance(feat, dict):
                continue
            parsed_feat = _normalize_uploaded_feature(feat, idx)
            if parsed_feat is None:
                continue
            norm_f, summary, area_km2 = parsed_feat
            normalized_features.append(norm_f)
            summaries.append(summary)
            total_area += area_km2

        if not normalized_features:
            self._send_error(
                'No valid Polygon / MultiPolygon features could be parsed.',
                status=HTTPStatus.BAD_REQUEST,
            )
            return

        user = self._get_request_username(data)
        pm = get_profile_manager()
        with _user_lock(user):
            merged = self._merge_watershed_features(
                pm.load_watersheds(user),
                normalized_features,
            )
            pm.save_watersheds(merged, username=user)

        all_minx = min(f['properties']['bbox'][0] for f in normalized_features)
        all_miny = min(f['properties']['bbox'][1] for f in normalized_features)
        all_maxx = max(f['properties']['bbox'][2] for f in normalized_features)
        all_maxy = max(f['properties']['bbox'][3] for f in normalized_features)
        self._send_json(
            {
                'type': 'FeatureCollection',
                'count': len(normalized_features),
                'total_area_km2': round(total_area, 2),
                'bbox': [all_minx, all_miny, all_maxx, all_maxy],
                'summary': summaries,
                'features': normalized_features,
            }
        )

    def _post_weather_historical(self, data: dict[str, Any]) -> None:
        user = self._get_request_username(data)
        catchment_id = data.get('catchment_id')
        catchment_ids = data.get('catchment_ids') or data.get('basin_ids')
        extract_all = bool(data.get('all_active', False))
        start_date = data.get('start_date')
        end_date = data.get('end_date')
        weather_source = str(
            data.get('weather_source')
            or data.get('source')
            or data.get('dataset')
            or 'era5'
        )
        frequency = str(data.get('frequency', '1D'))
        variables = data.get('variables')
        notify_email = str(data.get('notify_email') or '').strip()
        run_async = bool(data.get('async') or 'notify_email' in data)

        pm = get_profile_manager()
        extractor = HistoricalZarrExtractor(
            output_dir=pm.get_historical_dir(user)
        )
        user_watersheds = pm.load_watersheds(user)
        ws_by_id = _watersheds_by_id(user_watersheds)

        if (
            extract_all
            or catchment_ids
            or (not catchment_id and data.get('features'))
        ):
            features_to_extract = self._resolve_batch_features(
                data,
                catchment_ids,
                extract_all=extract_all,
                ws_by_id=ws_by_id,
                user_watersheds=user_watersheds,
            )
            if not features_to_extract:
                self._send_error(
                    'No basins found to extract in batch',
                    status=HTTPStatus.BAD_REQUEST,
                )
                return
            self._submit_or_run_job(
                run_async=run_async,
                job_type='historical_weather_batch',
                task_fn=extractor.extract_and_archive_batch,
                task_kwargs={
                    'features': features_to_extract,
                    'start_date': start_date,
                    'end_date': end_date,
                    'weather_source': weather_source,
                    'freq': frequency,
                    'variables': variables,
                },
                queued_response={
                    'message': (
                        'Historical extraction job submitted for '
                        f'{len(features_to_extract)} basins.'
                    ),
                    'batch': True,
                    'basin_count': len(features_to_extract),
                    'notify_email': notify_email,
                    'weather_source': weather_source,
                },
                metadata={
                    'weather_source': weather_source,
                    'basin_count': len(features_to_extract),
                    'start_date': start_date,
                    'end_date': end_date,
                },
                notify_email=notify_email,
            )
            return

        polygon_input = data.get('polygon') or data.get('geometry')
        if polygon_input is not None:
            _validate_inline_polygon(polygon_input)
        if not polygon_input and catchment_id is not None:
            polygon_input = ws_by_id.get(str(catchment_id))
        if not polygon_input and not catchment_id:
            self._send_error(
                'catchment_id, catchment_ids, or polygon geometry is required',
                status=HTTPStatus.BAD_REQUEST,
            )
            return
        if not polygon_input:
            self._send_error(
                f"Catchment '{catchment_id}' not found. Please delineate a "
                'basin or supply polygon first.',
                status=HTTPStatus.NOT_FOUND,
            )
            return
        self._submit_or_run_job(
            run_async=run_async,
            job_type='historical_weather_single',
            task_fn=extractor.extract_and_archive,
            task_kwargs={
                'polygon_input': polygon_input,
                'basin_id': catchment_id,
                'start_date': start_date,
                'end_date': end_date,
                'weather_source': weather_source,
                'freq': frequency,
                'variables': variables,
            },
            queued_response={
                'message': (
                    'Historical extraction job submitted for basin '
                    f'{catchment_id}.'
                ),
                'batch': False,
                'basin_id': catchment_id,
                'notify_email': notify_email,
                'weather_source': weather_source,
            },
            metadata={
                'weather_source': weather_source,
                'basin_id': catchment_id,
                'start_date': start_date,
                'end_date': end_date,
            },
            notify_email=notify_email,
        )

    def _resolve_batch_features(
        self,
        data: dict[str, Any],
        catchment_ids: list[str] | None,
        *,
        extract_all: bool,
        ws_by_id: dict[str, dict[str, Any]],
        user_watersheds: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        if data.get('features'):
            raw_features = data['features']
            if not isinstance(raw_features, list):
                raise ValueError(
                    "'features' must be a list of GeoJSON features."
                )
            _validate_geojson_limits(raw_features, label='features')
            return list(raw_features)
        if catchment_ids:
            return [
                ws_by_id[str(cid)]
                for cid in catchment_ids
                if str(cid) in ws_by_id
            ]
        if extract_all:
            return user_watersheds
        return []

    @staticmethod
    def _parse_forecast_horizon_days(data: dict[str, Any]) -> int:
        """Parse `horizon_days` or `horizon_hours` without overlap."""
        if 'horizon_days' in data and data['horizon_days'] is not None:
            parsed_days = _body_int(
                data,
                'horizon_days',
                min_val=1,
                max_val=_MAX_FORECAST_HORIZON_DAYS,
            )
            return (
                _DEFAULT_FORECAST_HORIZON_DAYS
                if parsed_days is None
                else parsed_days
            )
        if 'horizon_hours' in data and data['horizon_hours'] is not None:
            parsed_hours = _body_int(
                data,
                'horizon_hours',
                min_val=1,
                max_val=_MAX_FORECAST_HORIZON_DAYS * _HOURS_PER_DAY,
            )
            hours = (
                _DEFAULT_FORECAST_HORIZON_DAYS * _HOURS_PER_DAY
                if parsed_hours is None
                else parsed_hours
            )
            return max(
                1,
                min(
                    (hours + _HOURS_PER_DAY - 1) // _HOURS_PER_DAY,
                    _MAX_FORECAST_HORIZON_DAYS,
                ),
            )
        return _DEFAULT_FORECAST_HORIZON_DAYS

    def _post_weather_forecast(self, data: dict[str, Any]) -> None:
        user = self._get_request_username(data)
        pm = get_profile_manager()

        catchment_id = data.get('catchment_id')
        catchment_ids = data.get('catchment_ids') or []
        extract_all = bool(
            data.get('all_active')
            or data.get('extract_all')
            or data.get('batch')
        )
        notify_email = str(data.get('notify_email') or '').strip()
        run_async = bool(data.get('async') or notify_email)
        horizon_days = self._parse_forecast_horizon_days(data)

        extractor = ForecastZarrExtractor(output_dir=pm.get_forecast_dir(user))
        user_watersheds = pm.load_watersheds(username=user)
        ws_by_id = _watersheds_by_id(user_watersheds)
        features_to_extract = self._resolve_batch_features(
            data,
            catchment_ids,
            extract_all=extract_all,
            ws_by_id=ws_by_id,
            user_watersheds=user_watersheds,
        )

        if extract_all or len(features_to_extract) > 1:
            if not features_to_extract:
                self._send_error(
                    'No watershed polygons found in user profile to extract '
                    'forecast for.',
                    status=HTTPStatus.BAD_REQUEST,
                )
                return
            self._submit_or_run_job(
                run_async=run_async,
                job_type='realtime_forecast_batch',
                task_fn=extractor.fetch_and_archive_batch,
                task_kwargs={
                    'features': features_to_extract,
                    'horizon_days': horizon_days,
                },
                queued_response={
                    'message': (
                        'Real-time forecast extraction job queued for '
                        f'{len(features_to_extract)} basins.'
                    ),
                    'batch': True,
                    'basin_count': len(features_to_extract),
                    'notify_email': notify_email,
                },
                metadata={
                    'source': 'dynamical.org',
                    'basin_count': len(features_to_extract),
                    'horizon_days': horizon_days,
                    'username': user,
                },
                notify_email=notify_email,
            )
            return

        polygon_input = data.get('polygon') or data.get('geometry')
        if polygon_input is not None:
            _validate_inline_polygon(polygon_input)
        if not polygon_input and features_to_extract:
            polygon_input = features_to_extract[0]
        elif not polygon_input and catchment_id is not None:
            polygon_input = ws_by_id.get(str(catchment_id))

        if not polygon_input and not catchment_id:
            self._send_error(
                'catchment_id, polygon, or features list is required',
                status=HTTPStatus.BAD_REQUEST,
            )
            return
        if not polygon_input:
            self._send_error(
                f"Catchment '{catchment_id}' not found in active profile.",
                status=HTTPStatus.NOT_FOUND,
            )
            return
        self._submit_or_run_job(
            run_async=run_async,
            job_type='realtime_forecast_single',
            task_fn=extractor.fetch_and_archive,
            task_kwargs={
                'catchment_feature': polygon_input,
                'basin_id': catchment_id,
                'horizon_days': horizon_days,
            },
            queued_response={
                'message': (
                    'Real-time forecast extraction queued for basin '
                    f'{catchment_id}.'
                ),
                'batch': False,
                'catchment_id': catchment_id,
                'notify_email': notify_email,
            },
            metadata={
                'source': 'dynamical.org',
                'catchment_id': catchment_id,
                'horizon_days': horizon_days,
                'username': user,
            },
            notify_email=notify_email,
        )

    def _post_attributes_extract(self, data: dict[str, Any]) -> None:
        user = self._get_request_username(data)
        pm = get_profile_manager()
        is_batch = bool(
            data.get('all_active', False) or data.get('scope') == 'all'
        )
        catchment_ids_input = (
            data.get('catchment_ids') or data.get('basin_ids') or []
        )
        features_input = data.get('features', [])
        catchment_id = data.get('catchment_id')
        polygon_input = data.get('polygon') or data.get('geometry')
        if polygon_input is not None:
            _validate_inline_polygon(polygon_input)
        era5_source = str(data.get('era5_source') or 'hybas')

        extractor = get_attributes_extractor()
        user_watersheds = pm.load_watersheds(user)
        ws_by_id = _watersheds_by_id(user_watersheds)

        if (
            is_batch
            or catchment_ids_input
            or features_input
            or (not polygon_input and not catchment_id and user_watersheds)
        ):
            target_features = self._resolve_batch_features(
                {'features': features_input},
                catchment_ids_input,
                extract_all=True,
                ws_by_id=ws_by_id,
                user_watersheds=user_watersheds,
            )
            if not target_features:
                self._send_error(
                    'No matching active or uploaded catchments to extract '
                    'attributes for.',
                    status=HTTPStatus.BAD_REQUEST,
                )
                return
            normalized_batch = self._normalize_attribute_batch(target_features)
            results = extractor.extract_attributes_batch(
                normalized_batch,
                era5_source=era5_source,
            )
            csv_path, existing_by_id = self._persist_extracted_attributes(
                user, pm, extractor, results
            )
            ui_results = [build_attribute_card_payload(r) for r in results]
            ui_existing = {
                cid: card_payload_from_cache_entry(cid, p)
                for cid, p in existing_by_id.items()
            }
            first = ui_results[0] if ui_results else {}
            self._send_json(
                {
                    'status': 'success',
                    'batch': True,
                    'count': len(ui_results),
                    'csv_path': str(csv_path),
                    'results': ui_results,
                    'results_by_id': ui_existing,
                    'catchment_id': first.get('catchment_id'),
                    'summary': first.get('summary', {}),
                    'categories': first.get('categories', {}),
                    'attributes': first.get('attributes', {}),
                    'processed_attributes': first.get(
                        'processed_attributes',
                        {},
                    ),
                    'flat_attributes': first.get('flat_attributes', {}),
                    'intersected_subbasins_count': sum(
                        int(r.get('intersected_subbasins_count', 0))
                        for r in ui_results
                    ),
                }
            )
            return

        if not polygon_input and catchment_id is not None:
            polygon_input = ws_by_id.get(str(catchment_id))
        if not polygon_input and not catchment_id:
            self._send_error(
                'catchment_id, catchment_ids, features, or polygon geometry '
                'is required',
                status=HTTPStatus.BAD_REQUEST,
            )
            return
        if not polygon_input:
            self._send_error(
                f"Catchment '{catchment_id}' not found. Please delineate a "
                'basin or upload a polygon first.',
                status=HTTPStatus.NOT_FOUND,
            )
            return
        result = extractor.extract_attributes_for_polygon(
            polygon_input,
            catchment_id=catchment_id,
            era5_source=era5_source,
        )
        csv_path, existing_by_id = self._persist_extracted_attributes(
            user, pm, extractor, [result]
        )
        ui_payload = build_attribute_card_payload(result)
        ui_existing = {
            cid: card_payload_from_cache_entry(cid, p)
            for cid, p in existing_by_id.items()
        }
        self._send_json(
            {
                **ui_payload,
                'status': 'success',
                'batch': False,
                'count': 1,
                'csv_path': str(csv_path),
                'results': [ui_payload],
                'results_by_id': ui_existing,
            }
        )

    def _normalize_attribute_batch(
        self,
        target_features: list[Any],
    ) -> list[Any]:
        normalized: list[Any] = []
        for idx, feat in enumerate(target_features):
            if isinstance(feat, dict):
                f_copy = dict(feat)
                props = dict(f_copy.get('properties') or {})
                if not (props.get('gauge_id') or props.get('catchment_id')):
                    props['catchment_id'] = str(
                        f_copy.get('id') or f'basin_{idx + 1}'
                    )
                f_copy['properties'] = props
                normalized.append(f_copy)
            else:
                normalized.append(feat)
        return normalized

    def _persist_extracted_attributes(
        self,
        user: str,
        pm: ProfileManager,
        extractor: StaticAttributesExtractor,
        new_results: list[Any],
    ) -> tuple[Path, dict[str, Any]]:
        attr_dir = pm.get_attributes_dir(user)
        json_cache_path = attr_dir / 'extracted_attributes.json'
        with _user_lock(user):
            existing_by_id = _read_extracted_attributes_cache(json_cache_path)
            for r in new_results:
                cid = str(
                    r.catchment_id
                    if hasattr(r, 'catchment_id')
                    else r.get('catchment_id', 'basin')
                )
                existing_by_id[cid] = (
                    r.to_dict()
                    if hasattr(r, 'to_dict')
                    else dataclasses.asdict(r)
                )
            _write_extracted_attributes_cache(json_cache_path, existing_by_id)
            csv_path = attr_dir / 'caravan_hydroatlas_attributes.csv'
            all_results = list(existing_by_id.values()) or new_results
            extractor.export_caravan_csv(all_results, csv_path)
            caravan_csv_dir = pm.get_caravan_attributes_dir(user)
            caravan_csv_dir.mkdir(parents=True, exist_ok=True)
            extractor.export_caravan_csv(
                all_results,
                caravan_csv_dir / 'caravan_hydroatlas_attributes.csv',
            )

            master_zarr = (
                pm.get_historical_dir(user) / HISTORICAL_MASTER_ZARR_NAME
            )
            if master_zarr.exists() and not is_link_or_junction(master_zarr):
                meta = pm.inspect_zarr_store(
                    master_zarr, pm.get_profile_dir(user)
                )
                basin_set = set(meta.get('basins') or ())
                for r in new_results:
                    cid = str(
                        r.catchment_id
                        if hasattr(r, 'catchment_id')
                        else r.get('catchment_id', 'basin')
                    )
                    if cid in basin_set:
                        extractor.append_attributes_to_zarr(master_zarr, cid, r)
            return csv_path, dict(existing_by_id)

    def _post_forecast_fetch_realtime(self, data: dict[str, Any]) -> None:
        user = self._get_request_username(data)
        catchment_id = data.get('catchment_id') or data.get('basin_id')
        catchment_ids = data.get('catchment_ids') or data.get('basin_ids')
        mode = str(data.get('mode', 'coldstart'))
        reference_date = data.get('reference_date', 'latest')
        products = data.get('products')
        lookback_days = _body_int(
            data,
            'lookback_days',
            aliases=('nowcast_lookback_days',),
            min_val=_MIN_LOOKBACK_DAYS,
            max_val=_MAX_LOOKBACK_DAYS,
        )
        overwrite = bool(data.get('overwrite', False))
        model_id = str(data.get('model_id') or _DEFAULT_MODEL_ID).strip()

        if not self._validate_forecast_mode(
            mode=mode,
            user=user,
            catchment_id=catchment_id,
            catchment_ids=catchment_ids,
            model_id=model_id,
            capability_key='can_fetch_hotstart',
            action_label='fetch',
        ):
            return

        fetch_kwargs: dict[str, Any] = {
            'username': user,
            'basin_id': catchment_id,
            'basin_ids': catchment_ids,
            'mode': mode,
            'reference_date': reference_date,
            'products': products,
            'lookback_days': lookback_days,
            'overwrite': overwrite,
            'model_id': model_id,
        }
        async_poll = bool(data.get('async_poll', False))
        if async_poll:
            done_event = threading.Event()
            result_box: dict[str, Any] = {}

            def _bg_fetch() -> dict[str, Any]:
                try:
                    with _realtime_fetch_lock(user):
                        payload = fetch_realtime_for_basin(**fetch_kwargs)
                except Exception as exc:
                    result_box['error'] = exc
                    raise
                else:
                    result_box['payload'] = payload
                    return payload
                finally:
                    done_event.set()

            job_id = get_job_manager().submit_job(
                job_type='realtime_forcing_fetch',
                task_fn=_bg_fetch,
                server_url=self._get_server_url(),
                metadata={
                    'username': user,
                    'basin_id': catchment_id,
                    'mode': mode,
                    'model_id': model_id,
                },
            )
            if not done_event.wait(timeout=_BG_FETCH_JOIN_TIMEOUT_S):
                self._send_json(
                    {
                        'status': 'running',
                        'async_in_progress': True,
                        'job_id': job_id,
                        'message': 'Real-time download started in background.',
                    }
                )
                return
            if 'error' in result_box:
                raise result_box['error']
            self._send_json(result_box['payload'])
            return

        with _realtime_fetch_lock(user):
            payload = fetch_realtime_for_basin(**fetch_kwargs)
        self._send_json(payload)

    def _post_forecast_cancel_fetch(self, data: dict[str, Any]) -> None:
        user = self._get_request_username(data)
        payload = cancel_realtime_fetch(username=user)
        self._send_json(payload)

    def _post_jobs_cancel(self, data: dict[str, Any]) -> None:
        user = self._get_request_username(data)
        job_id = str(data.get('job_id') or '').strip()
        job_mgr = get_job_manager()
        if job_id:
            cancelled_job = job_mgr.cancel_job(job_id)
            if cancelled_job is None:
                self._send_error(
                    f'Job not found: {job_id}', status=HTTPStatus.NOT_FOUND
                )
                return
            self._send_json(
                {
                    'status': 'cancelled',
                    'job': cancelled_job,
                    'cancelled_job_ids': [job_id],
                }
            )
            return

        cancelled_ids = job_mgr.cancel_all_active_jobs()
        rt_cancel = cancel_realtime_fetch(username=user)
        self._send_json(
            {
                'status': 'cancelled',
                'cancelled_job_ids': cancelled_ids,
                'realtime_fetch_cancelled': bool(rt_cancel.get('was_active')),
                'message': 'Stopped all active downloads.',
            }
        )

    def _post_forecast_run_model(self, data: dict[str, Any]) -> None:
        if data.get('model_run_dir') is not None:
            self._send_error(
                _MODEL_RUN_DIR_REJECT_MSG, status=HTTPStatus.BAD_REQUEST
            )
            return
        user = self._get_request_username(data)
        catchment_id = data.get('catchment_id') or data.get('basin_id')
        catchment_ids = data.get('catchment_ids') or data.get('basin_ids')
        mode = str(data.get('mode', 'coldstart'))
        model_id = str(data.get('model_id') or _DEFAULT_MODEL_ID).strip()
        requested_issue_date = data.get('requested_issue_date') or data.get(
            'issue_date'
        )
        precip_overrides = data.get('precip_overrides')
        temp_overrides = data.get('temp_overrides')
        product_overrides = data.get('product_overrides')
        is_what_if = bool(data.get('is_what_if', False))

        if not self._validate_forecast_mode(
            mode=mode,
            user=user,
            catchment_id=catchment_id,
            catchment_ids=catchment_ids,
            model_id=model_id,
            capability_key='can_run_hotstart',
            action_label='run model',
        ):
            return

        payload = run_hydrological_model_for_basin(
            username=user,
            basin_id=catchment_id,
            basin_ids=catchment_ids,
            mode=mode,
            model_id=model_id,
            requested_issue_date=requested_issue_date,
            precip_overrides=precip_overrides,
            temp_overrides=temp_overrides,
            product_overrides=product_overrides,
            is_what_if=is_what_if,
        )
        self._send_json(payload)

    def _post_forecast_upload_streamflow(self, data: dict[str, Any]) -> None:
        user = self._get_request_username(data)
        catchment_id = data.get('catchment_id') or data.get('basin_id')
        cid_str = str(catchment_id) if catchment_id else None
        csv_content = str(data.get('csv_content') or data.get('csv') or '')
        filename = str(data.get('filename') or 'streamflow.csv')
        err_msg = validate_streamflow_csv_request(csv_content, cid_str)
        if err_msg is not None:
            self._send_error(err_msg, status=HTTPStatus.BAD_REQUEST)
            return
        payload = upload_realtime_streamflow_csv(
            username=user,
            catchment_id=cid_str,
            csv_content=csv_content,
            filename=filename,
        )
        self._send_json(payload)

    def _post_forecast_clear_streamflow(self, data: dict[str, Any]) -> None:
        user = self._get_request_username(data)
        catchment_id = data.get('catchment_id') or data.get('basin_id')
        cid_str = str(catchment_id or '').strip()
        if not cid_str:
            self._send_error(
                'catchment_id is required', status=HTTPStatus.BAD_REQUEST
            )
            return
        payload = clear_realtime_streamflow_csv(
            username=user,
            catchment_id=cid_str,
        )
        self._send_json(payload)

    def _post_forecast_assimilate(self, data: dict[str, Any]) -> None:
        if data.get('model_run_dir') is not None:
            self._send_error(
                _MODEL_RUN_DIR_REJECT_MSG, status=HTTPStatus.BAD_REQUEST
            )
            return
        user = self._get_request_username(data)
        catchment_id = data.get('catchment_id') or data.get('basin_id')
        cid_str = str(catchment_id or '').strip()
        if not cid_str:
            self._send_error(
                'catchment_id is required', status=HTTPStatus.BAD_REQUEST
            )
            return
        method = str(data.get('method') or 'nudging').strip()
        rho = _body_float(data, 'rho', _DEFAULT_DA_RHO)
        alpha = _body_float(data, 'alpha', _DEFAULT_DA_ALPHA)
        is_var = method.lower().replace('-', '_') in _VARIATIONAL_DA_METHODS
        default_win = (
            _DEFAULT_DA_VAR_WINDOW if is_var else _DEFAULT_DA_NUDGE_WINDOW
        )
        window_days = _body_int(
            data,
            'window_days',
            default_win,
            aliases=('assimilation_window',),
        )
        reg_weight = _body_float(
            data,
            'regularization_weight',
            _DEFAULT_DA_REG_WEIGHT,
            aliases=('bg_weight',),
        )
        lr = _body_float(
            data,
            'initial_learning_rate',
            _DEFAULT_DA_LR,
            aliases=('learning_rate',),
        )
        epochs = _body_int(data, 'epochs', _DEFAULT_DA_EPOCHS)
        loss = str(data.get('loss') or 'MSE').strip()
        assimilation_components = data.get('assimilation_components')
        clip_norm = _body_float(
            data, 'clip_gradient_norm', _DEFAULT_DA_CLIP_NORM
        )
        tolerance = _body_float(data, 'early_stopping_tolerance')
        continue_session = bool(data.get('continue_session'))
        reset = bool(data.get('reset'))
        from_step = _body_int(data, 'from_step')
        model_id = str(data.get('model_id') or _DEFAULT_MODEL_ID).strip()
        issue_date = data.get('issue_date')
        forecast_series = data.get('forecast') or data.get('forecast_series')
        hindcast_series = data.get('hindcast_tail') or data.get(
            'hindcast_series'
        )
        observed_series = data.get('observed_streamflow') or data.get(
            'observed_series'
        )
        try:
            payload = run_data_assimilation_for_basin(
                username=user,
                catchment_id=cid_str,
                method=method,
                rho=_DEFAULT_DA_RHO if rho is None else rho,
                alpha=_DEFAULT_DA_ALPHA if alpha is None else alpha,
                window_days=(
                    default_win if window_days is None else window_days
                ),
                issue_date=str(issue_date).strip() if issue_date else None,
                forecast_series=(
                    forecast_series
                    if isinstance(forecast_series, list)
                    else None
                ),
                hindcast_series=(
                    hindcast_series
                    if isinstance(hindcast_series, list)
                    else None
                ),
                observed_series=(
                    observed_series
                    if isinstance(observed_series, list)
                    else None
                ),
                regularization_weight=(
                    _DEFAULT_DA_REG_WEIGHT if reg_weight is None else reg_weight
                ),
                initial_learning_rate=_DEFAULT_DA_LR if lr is None else lr,
                epochs=_DEFAULT_DA_EPOCHS if epochs is None else epochs,
                loss=loss,
                assimilation_components=assimilation_components,
                clip_gradient_norm=(
                    _DEFAULT_DA_CLIP_NORM if clip_norm is None else clip_norm
                ),
                early_stopping_tolerance=tolerance,
                continue_session=continue_session,
                reset=reset,
                from_step=from_step,
                model_id=model_id,
                precip_overrides=(
                    data.get('precip_overrides')
                    if isinstance(data.get('precip_overrides'), dict)
                    else None
                ),
                temp_overrides=(
                    data.get('temp_overrides')
                    if isinstance(data.get('temp_overrides'), dict)
                    else None
                ),
                product_overrides=(
                    data.get('product_overrides')
                    if isinstance(data.get('product_overrides'), dict)
                    else None
                ),
            )
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            self._send_error(
                _sanitize_error_message(exc), status=HTTPStatus.BAD_REQUEST
            )
            return
        self._send_json(payload)

    def _post_forecast_cancel_assimilate(self, data: dict[str, Any]) -> None:
        user = self._get_request_username(data)
        payload = cancel_variational_assimilation(username=user)
        self._send_json(payload)

    def _resolve_finetune_basin_id(
        self, user: str, raw_basin_id: object
    ) -> str:
        basin_id = str(raw_basin_id or '').strip()
        if not basin_id:
            ws = get_profile_manager().load_watersheds(user)
            if ws:
                basin_id = _feature_catchment_id(ws[0])
        return basin_id

    def _post_finetune_upload_csv(self, data: dict[str, Any]) -> None:
        user = self._get_request_username(data)
        basin_id = self._require_finetune_basin(user, data)
        if basin_id is None:
            return
        data_type = str(data.get('data_type') or '').strip()
        csv_content = str(data.get('csv_content') or data.get('csv') or '')
        if not data_type or not csv_content.strip():
            self._send_error(
                'Both data_type and non-empty csv_content are required.',
                status=HTTPStatus.BAD_REQUEST,
            )
            return
        filename = str(data.get('filename') or f'{data_type}.csv')
        raw_units = data.get('units')
        units = str(raw_units) if raw_units is not None else None
        area_km2 = _body_float(data, 'area_km2')
        model_id = str(data.get('model_id') or _DEFAULT_MODEL_ID).strip()
        explicit_lead = _body_int(data, 'lead_time', min_val=1)
        lead_time = (
            explicit_lead
            if explicit_lead is not None
            else _default_lead_time_for_model(user, model_id)
        )
        forcing_mode = str(data.get('forcing_mode') or '').strip() or None

        def _do_upload() -> dict[str, Any]:
            upload_info = upload_finetune_csv(
                username=user,
                basin_id=basin_id,
                data_type=data_type,
                csv_content=csv_content,
                filename=filename,
                units=units,
                area_km2=area_km2,
                target_lead_time=lead_time,
            )
            target_basin_id = str(upload_info.get('basin_id') or basin_id)
            status_payload = get_finetune_workspace_status(
                username=user,
                basin_id=target_basin_id,
                model_id=model_id,
                forcing_mode=forcing_mode,
            )
            return {
                'status': 'uploaded',
                'upload': upload_info,
                'workspace': status_payload,
            }

        self._send_finetune_call(_do_upload)

    def _post_finetune_clear_data(self, data: dict[str, Any]) -> None:
        user = self._get_request_username(data)
        basin_id = self._require_finetune_basin(
            user, data, missing_message='basin_id is required.'
        )
        if basin_id is None:
            return
        model_id = str(data.get('model_id') or _DEFAULT_MODEL_ID).strip()

        def _do_clear() -> dict[str, Any]:
            clear_finetune_data(username=user, basin_id=basin_id)
            status_payload = get_finetune_workspace_status(
                username=user,
                basin_id=basin_id,
                model_id=model_id,
            )
            return {'status': 'cleared', 'workspace': status_payload}

        self._send_finetune_call(_do_clear)

    def _post_finetune_run(self, data: dict[str, Any]) -> None:
        user = self._get_request_username(data)
        basin_id = self._require_finetune_basin(user, data)
        if basin_id is None:
            return
        model_id = str(data.get('model_id') or _DEFAULT_MODEL_ID).strip()
        epochs = _body_int(data, 'epochs', _DEFAULT_FINETUNE_EPOCHS, min_val=1)
        learning_rate = _body_float(data, 'learning_rate')
        loss = data.get('loss')
        lr_strategy = data.get('learning_rate_strategy')
        batch_size = _body_int(data, 'batch_size', min_val=1)
        finetune_modules = data.get('finetune_modules')
        split_ratio = _body_float(
            data, 'split_ratio', _DEFAULT_FINETUNE_SPLIT_RATIO
        )
        forcing_mode = str(data.get('forcing_mode') or '').strip() or None
        self._send_finetune_call(
            lambda: run_finetune_epochs(
                username=user,
                basin_id=basin_id,
                model_id=model_id,
                epochs=_DEFAULT_FINETUNE_EPOCHS if epochs is None else epochs,
                learning_rate=learning_rate,
                loss=str(loss) if loss else None,
                learning_rate_strategy=(
                    str(lr_strategy) if lr_strategy else None
                ),
                batch_size=batch_size,
                finetune_modules=finetune_modules,
                split_ratio=(
                    _DEFAULT_FINETUNE_SPLIT_RATIO
                    if split_ratio is None
                    else split_ratio
                ),
                forcing_mode=forcing_mode,
            )
        )

    def _post_finetune_reset(self, data: dict[str, Any]) -> None:
        user = self._get_request_username(data)
        basin_id = self._require_finetune_basin(
            user, data, missing_message='basin_id is required.'
        )
        if basin_id is None:
            return
        model_id = str(data.get('model_id') or _DEFAULT_MODEL_ID).strip()
        split_ratio = _body_float(data, 'split_ratio')
        forcing_mode = str(data.get('forcing_mode') or '').strip() or None
        self._send_finetune_call(
            lambda: reset_finetune_session(
                username=user,
                basin_id=basin_id,
                model_id=model_id,
                split_ratio=split_ratio,
                forcing_mode=forcing_mode,
            )
        )

    def _post_finetune_save_model(self, data: dict[str, Any]) -> None:
        user = self._get_request_username(data)
        basin_id = self._require_finetune_basin(user, data)
        if basin_id is None:
            return
        model_id = str(data.get('model_id') or _DEFAULT_MODEL_ID).strip()
        epoch = _body_int(data, 'epoch', min_val=0)
        if epoch is None:
            self._send_error(
                'A valid non-negative integer epoch is required.',
                status=HTTPStatus.BAD_REQUEST,
            )
            return
        model_name = str(
            data.get('model_name') or data.get('name') or ''
        ).strip()
        if not model_name:
            self._send_error(
                'Please provide a non-empty name for the saved model.',
                status=HTTPStatus.BAD_REQUEST,
            )
            return

        def _do_save() -> dict[str, Any]:
            result = save_finetune_checkpoint_to_inventory(
                username=user,
                basin_id=basin_id,
                model_id=model_id,
                epoch=epoch,
                model_name=model_name,
            )
            evict_forecast_model_cache()
            result['forecast_models'] = list_forecast_models(user)
            return result

        self._send_finetune_call(_do_save)

    def _post_weather_refresh(self, data: dict[str, Any]) -> None:
        req_model = data.get('model')
        req_models = data.get('models')
        force = bool(data.get('force', False))
        async_mode = bool(data.get('async', True))

        if 'models' in data and req_models is not None:
            if not isinstance(req_models, list) or not req_models:
                self._send_error(
                    "'models' must be a non-empty list of model IDs.",
                    status=HTTPStatus.BAD_REQUEST,
                )
                return
            if not all(isinstance(m, str) for m in req_models):
                self._send_error(
                    "Each entry in 'models' must be a string model ID.",
                    status=HTTPStatus.BAD_REQUEST,
                )
                return
            target_models = [m.strip() for m in req_models]
        elif req_model is not None and req_model != '':
            if not isinstance(req_model, str):
                self._send_error(
                    "'model' must be a string model ID.",
                    status=HTTPStatus.BAD_REQUEST,
                )
                return
            clean_model = req_model.strip()
            target_models = (
                list(SUPPORTED_MODELS.keys())
                if clean_model == 'all'
                else [clean_model]
            )
        else:
            target_models = list(SUPPORTED_MODELS.keys())

        for m in target_models:
            if m not in SUPPORTED_MODELS:
                self._send_error(
                    f"Unsupported model '{m}'", status=HTTPStatus.BAD_REQUEST
                )
                return

        def _sync_task() -> dict[str, Any]:
            status = run_sync_subprocess(models=target_models, force=force)
            reload_weather_if_changed()
            return {
                'sync': get_sync_status(),
                'models': get_weather_models_info(),
                'requested_models': target_models,
                'result': status,
            }

        self._submit_or_run_job(
            run_async=async_mode,
            job_type='weather_viewer_refresh',
            task_fn=_sync_task,
            task_kwargs={},
            queued_response={
                'requested_models': target_models,
                'message': 'Weather sync queued in background',
            },
            metadata={'models': target_models, 'force': force},
        )

    def log_message(self, fmt: str, *args: object) -> None:
        """Log HTTP access events via standard logger."""
        logger.info('[%s] %s', self.log_date_time_string(), fmt % args)

    _GET_ROUTES: ClassVar[
        MappingProxyType[
            str, Callable[[OpenHydroNetHandler, dict[str, list[str]]], None]
        ]
    ] = MappingProxyType(
        {
            '/api/datasets': _get_datasets,
            '/api/weather/sources': _get_weather_sources,
            '/api/attributes/schema': _get_attributes_schema,
            '/api/attributes/map-layer': _get_attributes_map_layer,
            '/api/attributes/extracted': _get_attributes_extracted,
            '/api/hydro/rivers': _get_hydro_rivers,
            '/api/watersheds': _get_watersheds,
            '/api/profile/current': _get_profile_current,
            '/api/profile/list': _get_profile_list,
            '/api/account/summary': _get_account_summary,
            '/api/weather/forecast/info': _get_forecast_info,
            '/api/weather/models': _get_weather_models,
            '/api/weather/wind-vectors': _get_weather_wind_vectors,
            '/api/weather/probe': _get_weather_probe,
            '/api/weather/catchment-summary': _get_weather_catchment_summary,
            '/api/weather/radar-times': _get_weather_radar_times,
            '/api/maas/models': _get_maas_models,
            '/api/maas/gauges': _get_maas_gauges,
            '/api/maas/network': _get_maas_network,
            '/api/maas/forecast': _get_maas_forecast,
            '/api/maas/watershed': _get_maas_watershed,
            '/api/maas/reaches': _get_maas_reaches,
            '/api/forecast/status': _get_forecast_status,
            '/api/forecast/fetch-progress': _get_forecast_fetch_progress,
            '/api/forecast/run-progress': _get_forecast_run_progress,
            '/api/forecast/assimilate-progress': (
                _get_forecast_assimilate_progress
            ),
            '/api/finetune/models': _get_finetune_models,
            '/api/finetune/status': _get_finetune_status,
            '/api/finetune/run-progress': _get_finetune_run_progress,
            '/api/archives': _get_archives,
            '/api/attributes/csv': _get_attributes_csv,
            '/': _get_index_html,
            '/index.html': _get_index_html,
        }
    )

    _POST_ROUTES: ClassVar[
        MappingProxyType[
            str, Callable[[OpenHydroNetHandler, dict[str, Any]], None]
        ]
    ] = MappingProxyType(
        {
            '/api/delineate': _post_delineate,
            '/api/watersheds/delete': _post_watersheds_delete,
            '/api/watersheds/rename': _post_watersheds_rename,
            '/api/watersheds/clear': _post_watersheds_clear,
            '/api/profile/login': _post_profile_login,
            '/api/profile/create': _post_profile_create,
            '/api/profile/delete': _post_profile_delete,
            '/api/profile/logout': _post_profile_logout,
            '/api/profile/settings': _post_profile_settings,
            '/api/profile/save_watersheds': _post_profile_save_watersheds,
            '/api/polygons/upload': _post_polygons_upload,
            '/api/weather/historical': _post_weather_historical,
            '/api/weather/forecast': _post_weather_forecast,
            '/api/attributes/extract': _post_attributes_extract,
            '/api/forecast/fetch-realtime': _post_forecast_fetch_realtime,
            '/api/forecast/cancel-fetch': _post_forecast_cancel_fetch,
            '/api/forecast/run-model': _post_forecast_run_model,
            '/api/forecast/upload-streamflow': _post_forecast_upload_streamflow,
            '/api/forecast/clear-streamflow': _post_forecast_clear_streamflow,
            '/api/forecast/assimilate': _post_forecast_assimilate,
            '/api/forecast/cancel-assimilate': _post_forecast_cancel_assimilate,
            '/api/finetune/upload-csv': _post_finetune_upload_csv,
            '/api/finetune/clear-data': _post_finetune_clear_data,
            '/api/finetune/run': _post_finetune_run,
            '/api/finetune/reset': _post_finetune_reset,
            '/api/finetune/save-model': _post_finetune_save_model,
            '/api/weather/refresh': _post_weather_refresh,
            '/api/jobs/cancel': _post_jobs_cancel,
        }
    )


def _start_maas_warmup() -> None:
    """Preload MaaS network pyramids in a background daemon thread."""

    def _warmup() -> None:
        for model_name in ('glofas', 'geoglows', 'floodhub'):
            try:
                get_model_network(model_name, -180.0, -85.0, 180.0, 85.0, 3)
            except Exception:
                logger.exception(
                    'MaaS pyramid warmup failed for %s', model_name
                )

    threading.Thread(
        target=_warmup,
        name='MaaSPyramidWarmup',
        daemon=True,
    ).start()


def run_server(port: int = _DEFAULT_PORT, host: str = _DEFAULT_HOST) -> None:
    """Start the multi-threaded OpenHydroNet HTTP server with clean shutdown."""
    if host.strip().lower() not in _LOOPBACK_BIND_HOSTS:
        logger.warning(
            'WARNING: Binding OpenHydroNet Web Server to non-loopback '
            'interface %r without authentication. Do not expose this server '
            'directly to untrusted networks.',
            host,
        )

    get_profile_manager().clear_guest_data()
    _start_maas_warmup()
    start_background_sync(on_finished=reload_weather_if_changed)

    httpd = _ReuseThreadingHTTPServer((host, port), OpenHydroNetHandler)
    url = _format_server_url(host, httpd.server_port)
    logger.info('OpenHydroNet Web Server listening at %s', url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        logger.info('Shutting down OpenHydroNet Web Server...')
    finally:
        for cleanup_name, cleanup_fn in (
            ('http_server', httpd.server_close),
            (
                'job_manager',
                lambda: reset_job_manager(wait=False, cancel_futures=True),
            ),
            ('maas_engine', shutdown_maas_engine),
            (
                'live_status_executor',
                lambda: shutdown_live_status_executor(wait=False),
            ),
            ('weather_sync', stop_background_sync),
            ('dynamical_cache', reset_dynamical_cache),
            ('server_caches', reset_server_caches),
        ):
            try:
                cleanup_fn()
            except Exception:
                logger.exception('Error shutting down %s', cleanup_name)


def _resolve_default_port() -> int:
    """Resolve CLI default port from `$PORT` or `_DEFAULT_PORT`."""
    raw_port = os.environ.get('PORT', '').strip()
    if not raw_port:
        return _DEFAULT_PORT
    parsed = _parse_strict_int(raw_port)
    if parsed is None or not (_MIN_PORT <= parsed <= _MAX_PORT):
        raise ValueError(
            f'Invalid PORT environment variable {raw_port!r}; expected '
            f'integer in [{_MIN_PORT}, {_MAX_PORT}].'
        )
    return parsed


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for the OpenHydroNet Web Server."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    )
    parser = argparse.ArgumentParser(
        prog='python -m frontend.server',
        description='OpenHydroNet Web Server',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        '--port',
        '-p',
        type=int,
        default=None,
        help=(
            'Port to run the server on '
            f'(overrides $PORT; fallback {_DEFAULT_PORT})'
        ),
    )
    parser.add_argument(
        '--host',
        type=str,
        default=_DEFAULT_HOST,
        help='Host address to bind to',
    )
    args = parser.parse_args(argv)
    if args.port is None:
        try:
            port = _resolve_default_port()
        except ValueError as exc:
            parser.error(str(exc))
    else:
        port = args.port
        if not (_MIN_PORT <= port <= _MAX_PORT):
            parser.error(f'--port must be between {_MIN_PORT} and {_MAX_PORT}.')
    run_server(port=port, host=args.host)


if __name__ == '__main__':
    main()

__all__ = [
    'HTTPServer',
    'OpenHydroNetHandler',
    'ThreadingHTTPServer',
    'get_dem_tile_server',
    'main',
    'reset_server_caches',
    'run_server',
]
