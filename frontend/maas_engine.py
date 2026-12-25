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

"""Frontend adapter for the Models-as-a-Service (MaaS) Hub tab.

Delegates backend provider HTTP queries, Zarr extraction, reach snapping,
and return-period calculations to `openhydronet.maas` (`MaaSConfig`,
`MaaSDataFetcher`, `openhydronet.maas.floodhub`, `openhydronet.maas.glofas`,
`openhydronet.maas.geoglows`, `openhydronet.maas.networks`,
`openhydronet.maas.thresholds`), and UI presentation, multi-model consensus
rows, aligned chart timelines, and watershed polygons to `frontend.maas_viewer`
(`MaaSViewer`).
"""

from __future__ import annotations

import atexit
import contextlib
import logging
import math
import os
import re
import threading
from dataclasses import dataclass, field
from numbers import Real
from pathlib import Path
from typing import TYPE_CHECKING, Any

import frontend.config as _frontend_config
from frontend._safety import (
    assert_no_symlink_components,
    open_nofollow_regular_fd,
)
from frontend.maas_viewer import MaaSViewer
from openhydronet.maas.config import (
    MAX_LAT,
    MAX_LON,
    MIN_LAT,
    MIN_LON,
    MaaSConfig,
    validate_api_key,
)
from openhydronet.maas.fetcher import MaaSDataFetcher, SQLiteCache
from openhydronet.maas.glofas import DEFAULT_GLOFAS_REFERENCE
from openhydronet.maas.networks import as_linkno

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__name__)

_MAX_API_KEY_FILE_BYTES: int = 4096
_FLOODHUB_RAW_FORECAST_CACHE_MAX_AGE_S: float = 1800.0
_MISSING_KEY_REASON: str = 'FLOODHUB_API_KEY is not configured'
_UNRESOLVED_GEOGLOWS_REASON: str = 'No GEOGLOWS reach resolved for location'
_GAUGE_ID_RE = re.compile(r'^[A-Za-z0-9_.:-]{1,128}$')


@dataclass
class _EngineState:
    """Thread-safe holder for pooled `MaaSDataFetcher` and `MaaSViewer`."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    config: MaaSConfig | None = None
    fetcher: MaaSDataFetcher | None = None
    viewer: MaaSViewer | None = None
    retired_fetchers: list[MaaSDataFetcher] = field(default_factory=list)
    retired_viewers: list[MaaSViewer] = field(default_factory=list)


_STATE = _EngineState()


def _validate_lat_lon(lat: object, lon: object) -> tuple[float, float]:
    """Validate finite WGS84 `(lat, lon)` coordinates, rejecting booleans."""
    if isinstance(lat, bool) or isinstance(lon, bool):
        raise TypeError('`lat` and `lon` must be finite numbers, not bool.')
    if not isinstance(lat, Real) or not isinstance(lon, Real):
        raise TypeError('`lat` and `lon` must be finite real numbers.')
    flat, flon = float(lat), float(lon)
    if not (math.isfinite(flat) and math.isfinite(flon)):
        raise ValueError(f'`lat` and `lon` must be finite: ({lat!r}, {lon!r}).')
    if not (MIN_LAT <= flat <= MAX_LAT):
        raise ValueError(
            f'`lat` must be in [{MIN_LAT}, {MAX_LAT}], got {flat}.'
        )
    if not (MIN_LON <= flon <= MAX_LON):
        raise ValueError(
            f'`lon` must be in [{MIN_LON}, {MAX_LON}], got {flon}.'
        )
    return flat, flon


def _validate_positive_int(value: object, *, label: str) -> int:
    """Validate that `value` is a strictly positive integer (not a bool)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f'`{label}` must be a positive integer.')
    if value < 1:
        raise ValueError(f'`{label}` must be >= 1, got {value}.')
    return value


def _validate_gauge_id(gauge_id: str) -> str:
    """Validate a FloodHub `gauge_id` against cache-key and path injection."""
    if not isinstance(gauge_id, str):
        raise TypeError(
            '`gauge_id` must be a non-empty string, '
            f'got {type(gauge_id).__name__}.'
        )
    cleaned = gauge_id.strip()
    if (
        not cleaned
        or cleaned in ('.', '..')
        or '..' in cleaned
        or not _GAUGE_ID_RE.fullmatch(cleaned)
    ):
        raise ValueError(
            f'Invalid FloodHub `gauge_id` {gauge_id!r}; expected 1-128 '
            'characters matching [A-Za-z0-9_.:-] without "." or "..".'
        )
    return cleaned


def _read_key_file_bytes(key_file: Path) -> bytes | None:
    """Read up to `_MAX_API_KEY_FILE_BYTES` from a non-symlink regular file."""
    fd = -1
    try:
        assert_no_symlink_components(key_file, label='FLOODHUB_API_KEY_FILE')
        fd = open_nofollow_regular_fd(key_file)
        handle = os.fdopen(fd, 'rb')
        fd = -1
        with handle:
            raw = handle.read(_MAX_API_KEY_FILE_BYTES + 1)
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        logger.warning('Ignoring unreadable key file %s: %s', key_file, exc)
        return None
    finally:
        if fd >= 0:
            os.close(fd)

    if len(raw) > _MAX_API_KEY_FILE_BYTES:
        logger.warning(
            'Ignoring oversized key file (> %d bytes): %s',
            _MAX_API_KEY_FILE_BYTES,
            key_file,
        )
        return None
    return raw


def _read_floodhub_key_file(key_file: Path) -> str:
    """Read and validate a regular, non-symlink FloodHub key file (<= 4 KiB)."""
    raw = _read_key_file_bytes(key_file)
    if not raw:
        return ''
    try:
        text = raw.decode('utf-8').strip()
        return (
            validate_api_key(text, label='FLOODHUB_API_KEY_FILE')
            if text
            else ''
        )
    except UnicodeDecodeError:
        logger.warning('Ignoring non-UTF-8 key file: %s', key_file)
        return ''
    except ValueError as exc:
        logger.warning('Ignoring invalid key file %s: %s', key_file, exc)
        return ''


def load_default_floodhub_key() -> str:
    """Lazily load and validate the FloodHub API key from env or key file.

    Returns:
        Validated FloodHub API key string, or `''` if unset or invalid.
    """
    env_raw = os.environ.get('FLOODHUB_API_KEY', '').strip(' ')
    if env_raw:
        try:
            return validate_api_key(env_raw, label='FLOODHUB_API_KEY')
        except ValueError as exc:
            logger.warning('Ignoring invalid FLOODHUB_API_KEY: %s', exc)
            return ''
    return _read_floodhub_key_file(Path(_frontend_config.FLOODHUB_API_KEY_FILE))


def get_maas_config() -> MaaSConfig:
    """Build an explicit `MaaSConfig` from `frontend.config` and environment.

    Returns:
        Validated `MaaSConfig` for the active directories and API key.
    """
    return MaaSConfig(
        river_networks_dir=Path(_frontend_config.RIVER_NETWORKS_DIR),
        cache_dir=Path(_frontend_config.CACHE_DIR),
        floodhub_api_key=load_default_floodhub_key(),
    )


def get_maas_fetcher() -> MaaSDataFetcher:
    """Return a config-keyed pooled `MaaSDataFetcher` instance.

    Reuses the active fetcher while `MaaSConfig` is unchanged and open so HTTP
    connection pools and provider circuit breakers persist across calls;
    retires replaced instances and defers closing them to
    `shutdown_maas_engine()` / `reset_maas_engine()` so concurrent requests are
    never interrupted mid-flight.

    Returns:
        Active pooled `MaaSDataFetcher`.
    """
    cfg = get_maas_config()
    with _STATE.lock:
        if (
            _STATE.fetcher is not None
            and _STATE.config == cfg
            and not getattr(_STATE.fetcher, '_closed', False)
        ):
            return _STATE.fetcher
        if _STATE.viewer is not None:
            _STATE.retired_viewers.append(_STATE.viewer)
            _STATE.viewer = None
        if _STATE.fetcher is not None:
            _STATE.retired_fetchers.append(_STATE.fetcher)
        fetcher = MaaSDataFetcher(cfg)
        _STATE.config = cfg
        _STATE.fetcher = fetcher
        return fetcher


def shutdown_maas_engine() -> None:
    """Close active and retired `MaaSViewer` and `MaaSDataFetcher` resources."""
    with _STATE.lock:
        viewers = list(_STATE.retired_viewers)
        if _STATE.viewer is not None:
            viewers.append(_STATE.viewer)
        fetchers = list(_STATE.retired_fetchers)
        if _STATE.fetcher is not None:
            fetchers.append(_STATE.fetcher)
        _STATE.viewer = None
        _STATE.fetcher = None
        _STATE.config = None
        _STATE.retired_viewers.clear()
        _STATE.retired_fetchers.clear()
    with contextlib.ExitStack() as stack:
        for fetcher in fetchers:
            stack.callback(fetcher.close)
        for viewer in viewers:
            stack.callback(viewer.close)


def reset_maas_engine() -> None:
    """Reset the pooled MaaS engine state, closing active and retired pools."""
    shutdown_maas_engine()


atexit.register(shutdown_maas_engine)


def get_maas_viewer() -> MaaSViewer:
    """Return a pooled `MaaSViewer` backed by the pooled `MaaSDataFetcher`.

    Returns:
        Active pooled `MaaSViewer` bound to the active configuration and
        pooled fetcher.
    """
    fetcher = get_maas_fetcher()
    with _STATE.lock:
        if _STATE.viewer is not None and _STATE.viewer.fetcher is fetcher:
            return _STATE.viewer
        if _STATE.viewer is not None:
            _STATE.retired_viewers.append(_STATE.viewer)
        viewer = MaaSViewer(fetcher.config, fetcher=fetcher)
        _STATE.viewer = viewer
        return viewer


def fetch_floodhub_gauges_bbox(
    min_lat: float,
    min_lon: float,
    max_lat: float,
    max_lon: float,
) -> list[dict[str, Any]]:
    """Fetch FloodHub gauges inside `(min_lat, min_lon, max_lat, max_lon)`.

    Args:
        min_lat: Southern latitude bound in decimal degrees.
        min_lon: Western longitude bound in decimal degrees.
        max_lat: Northern latitude bound in decimal degrees.
        max_lon: Eastern longitude bound in decimal degrees.

    Returns:
        List of normalized FloodHub gauge metadata dictionaries.
    """
    return get_maas_fetcher().fetch_gauges((min_lat, min_lon, max_lat, max_lon))


def _is_live_floodhub_forecast(payload: dict[str, Any]) -> bool:
    """Return True when a FloodHub forecast dict represents live data."""
    return bool(payload.get('available') and payload.get('status') == 'live')


def fetch_floodhub_forecast(gauge_id: str) -> dict[str, Any]:
    """Fetch 7-day forecast and return-period thresholds for a FloodHub gauge.

    Args:
        gauge_id: FloodHub gauge identifier (e.g. `'hybas_1120001234'`).

    Returns:
        Normalized FloodHub forecast dictionary, or an unavailable payload
        with `reason` when `FLOODHUB_API_KEY` is not configured.

    Raises:
        TypeError: If `gauge_id` is not a string.
        ValueError: If `gauge_id` is empty or fails safety validation.
    """
    cleaned_gid = _validate_gauge_id(gauge_id)
    fetcher = get_maas_fetcher()
    if not fetcher.config.floodhub_api_key.strip():
        return {
            'model': 'google_floodhub',
            'available': False,
            'status': 'unavailable',
            'gauge_id': cleaned_gid,
            'issued_time': '',
            'value_type': 'unknown',
            'unit': 'GAUGE_VALUE_UNIT_UNSPECIFIED',
            'thresholds': {
                'warning_2yr': None,
                'danger_5yr': None,
                'extreme_20yr': None,
            },
            'data': [],
            'reason': _MISSING_KEY_REASON,
            'fallback_reason': _MISSING_KEY_REASON,
        }
    cache = getattr(fetcher, 'flood_cache', None)
    if isinstance(cache, SQLiteCache):
        cached = cache.get_or_set(
            f'floodhub_raw_fc_{cleaned_gid}',
            _FLOODHUB_RAW_FORECAST_CACHE_MAX_AGE_S,
            lambda: fetcher.floodhub.fetch_forecast(cleaned_gid),
            enabled=fetcher.config.use_cache,
            accept=_is_live_floodhub_forecast,
        )
        if cached is not None:
            return cached
    return fetcher.floodhub.fetch_forecast(cleaned_gid)


def fetch_glofas_forecast(
    lat: float,
    lon: float,
    forecast_days: int = 15,
) -> dict[str, Any]:
    """Fetch GloFAS v4 ensemble forecast via `openhydronet.maas`.

    Args:
        lat: Latitude in decimal degrees.
        lon: Longitude in decimal degrees.
        forecast_days: Number of daily forecast steps to request.

    Returns:
        Normalized GloFAS forecast dictionary.
    """
    flat, flon = _validate_lat_lon(lat, lon)
    days = _validate_positive_int(forecast_days, label='forecast_days')
    return get_maas_fetcher().glofas.fetch_forecast(
        flat, flon, forecast_days=days
    )


def fetch_glofas_return_periods(
    lat: float,
    lon: float,
    method: str = 'gema',
) -> dict[str, Any] | None:
    """Fetch or compute GloFAS v4 reanalysis return periods.

    Args:
        lat: Latitude in decimal degrees.
        lon: Longitude in decimal degrees.
        method: Return-period method (`'gema'`, `'gumbel'`, or `'weibull'`).

    Returns:
        Return-period discharge dictionary in m³/s, or `None` if unavailable.
    """
    return get_maas_fetcher().fetch_return_periods(
        'glofas', lat=lat, lon=lon, method=method
    )


def fetch_geoglows_river_id(lat: float, lon: float) -> int | None:
    """Resolve the 9-digit GEOGLOWS `LINKNO` reach ID at `(lat, lon)`.

    Args:
        lat: Latitude in decimal degrees.
        lon: Longitude in decimal degrees.

    Returns:
        Nine-digit GEOGLOWS v2 reach ID, or `None` if unresolved.
    """
    flat, flon = _validate_lat_lon(lat, lon)
    return get_maas_fetcher().geoglows.fetch_river_id(flat, flon)


def fetch_geoglows_forecast(
    lat: float,
    lon: float,
    river_id: int | str | None = None,
) -> dict[str, Any]:
    """Fetch GEOGLOWS v2 ensemble forecast via `openhydronet.maas`.

    Args:
        lat: Latitude in decimal degrees.
        lon: Longitude in decimal degrees.
        river_id: Optional 9-digit GEOGLOWS `LINKNO` reach ID.

    Returns:
        Normalized GEOGLOWS forecast dictionary.
    """
    flat, flon = _validate_lat_lon(lat, lon)
    fetcher = get_maas_fetcher()
    rid = as_linkno(river_id)
    if rid is None:
        rid = fetcher.geoglows.fetch_river_id(flat, flon)
    if rid is None:
        return {
            'model': 'geoglows',
            'available': False,
            'status': 'unavailable',
            'river_id': None,
            'data': [],
            'reason': _UNRESOLVED_GEOGLOWS_REASON,
        }
    return fetcher.geoglows.fetch_forecast(rid)


def fetch_geoglows_return_periods(
    river_id: int | str,
    method: str = 'gema',
) -> dict[str, Any] | None:
    """Fetch or compute GEOGLOWS v2 return periods via `openhydronet.maas`.

    Args:
        river_id: Nine-digit GEOGLOWS v2 `LINKNO` reach ID.
        method: Return-period method (`'gema'`, `'gumbel'`, or `'weibull'`).

    Returns:
        Return-period discharge dictionary in m³/s, or `None` if unavailable.
    """
    return get_maas_fetcher().fetch_return_periods(
        'geoglows', reach_id=river_id, method=method
    )


def aggregate_maas_forecast(
    lat: float,
    lon: float,
    gauge_id: str | None = None,
    river_id: int | str | None = None,
) -> dict[str, Any]:
    """Fetch multi-model forecasts via `MaaSDataFetcher.fetch_forecasts`.

    Args:
        lat: Latitude in decimal degrees.
        lon: Longitude in decimal degrees.
        gauge_id: Optional FloodHub gauge identifier.
        river_id: Optional 9-digit GEOGLOWS `LINKNO` reach ID.

    Returns:
        Multi-model forecast bundle returned by `MaaSDataFetcher`.
    """
    return get_maas_fetcher().fetch_forecasts(
        lat,
        lon,
        gauge_id=gauge_id,
        river_id=as_linkno(river_id),
    )


def get_unified_maas_forecast(  # noqa: PLR0913, PLR0917
    lat: float,
    lon: float,
    gauge_id: str | None = None,
    river_id: int | str | None = None,
    requested_models: Sequence[str] | None = None,
    reach_id: str | None = None,
    upstream_area_km2: float | str | None = None,
    area_min_km2: float | str | None = None,
    network: str | None = None,
    glofas_reference: str = DEFAULT_GLOFAS_REFERENCE,
) -> dict[str, Any]:
    """Render unified 3-provider MaaS forecast view via `MaaSViewer`.

    Args:
        lat: Probe latitude in decimal degrees.
        lon: Probe longitude in decimal degrees.
        gauge_id: Optional FloodHub gauge identifier.
        river_id: Optional 9-digit GEOGLOWS `LINKNO` reach ID.
        requested_models: Optional sequence of provider names to query.
        reach_id: Optional HydroRIVERS reach identifier.
        upstream_area_km2: Optional upstream drainage area hint in km².
        area_min_km2: Optional keyword retained for `frontend.server`
            compatibility; ignored by `MaaSViewer` and `MaaSDataFetcher`.
        network: Optional clicked river network identifier.
        glofas_reference: Native GloFAS series (`'control'`, `'median'`, or
            `'mean'`) used for the hydrograph, consensus, and exceedance.

    Returns:
        Unified MaaS viewer payload with models, consensus, and timelines.
    """
    if isinstance(requested_models, (str, bytes)):
        raise TypeError(
            'requested_models must be a sequence of model names, '
            'not a bare string or bytes.'
        )
    models_arg: list[str] | None = (
        list(requested_models) if requested_models is not None else None
    )
    return get_maas_viewer().render_forecast_view(
        lat,
        lon,
        gauge_id=gauge_id,
        river_id=as_linkno(river_id),
        reach_id=reach_id,
        requested_models=models_arg,
        upstream_area_km2=upstream_area_km2,
        area_min_km2=area_min_km2,
        network=network,
        glofas_reference=glofas_reference,
    )


def get_maas_watershed_polygon(  # noqa: PLR0913, PLR0917
    lat: float,
    lon: float,
    fabric: str = 'hydroatlas_full',
    gauge_id: str | None = None,
    river_id: int | str | None = None,
    geofabric: str | None = None,
) -> dict[str, Any]:
    """Render watershed polygon for the selected hydrofabric via `MaaSViewer`.

    Args:
        lat: Probe latitude in decimal degrees.
        lon: Probe longitude in decimal degrees.
        fabric: Hydrofabric (`'hydroatlas_full'`, `'hydroatlas_unit'`,
            `'glofas_cell'`, or `'merit_reach'`).
        gauge_id: Optional FloodHub gauge identifier.
        river_id: Optional 9-digit GEOGLOWS `LINKNO` reach ID.
        geofabric: Optional override alias for `fabric`.

    Returns:
        GeoJSON `Feature` dictionary for the resolved watershed polygon.
    """
    return get_maas_viewer().render_watershed_polygon(
        lat,
        lon,
        fabric=fabric,
        gauge_id=gauge_id,
        river_id=as_linkno(river_id),
        geofabric=geofabric,
    )


__all__ = [
    'aggregate_maas_forecast',
    'fetch_floodhub_forecast',
    'fetch_floodhub_gauges_bbox',
    'fetch_geoglows_forecast',
    'fetch_geoglows_return_periods',
    'fetch_geoglows_river_id',
    'fetch_glofas_forecast',
    'fetch_glofas_return_periods',
    'get_maas_config',
    'get_maas_fetcher',
    'get_maas_viewer',
    'get_maas_watershed_polygon',
    'get_unified_maas_forecast',
    'load_default_floodhub_key',
    'reset_maas_engine',
    'shutdown_maas_engine',
]
