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
"""OpenHydroNet weather visualization UI adapter for the Weather Viewer tab.

Delegates all backend forecast stream loading, grid slicing, wind vector
extraction, point meteograms, and catchment weather summaries to
`frontend.weather_fetcher`, and all Web Mercator tile rendering, indexed PNG
animation frame encoding, and colormaps to `frontend.weather_viewer`.

When a model stream has not yet been synced to local disk, tile and animation
frame endpoints pass `strict=False` so the UI receives transparent PNGs and
`data_source='unavailable'` metadata rather than HTTP 500 errors, while synced
models render their native archived streams without substitution.

The loaded forecast run is an immutable `_LoadedRun`. `reload_if_changed()`
builds the new run first and then swaps it in atomically, so HTTP handler
threads that started on the previous run keep a consistent set of arrays and
metadata until they finish; the previous run's memory maps are closed once no
request references them any more.
"""

from __future__ import annotations

import datetime
import logging
import os
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

from frontend.config import OPENHYDRONET_WEATHER_PREWARM_FRAMES_ENV
from frontend.weather_fetcher.config import (
    N_LAT,
    N_LON,
    NUM_STEPS,
    RUN_METADATA_FILE,
    STEP_HOURS,
    SUPPORTED_MODELS,
    SUPPORTED_VARIABLES,
)
from frontend.weather_fetcher.fetcher import (
    EMPTY_STREAM_STATE,
    StreamState,
    dir_signature,
    fetch_catchment_summary,
    fetch_point_timeseries,
    fetch_wind_grid,
    format_sync_status,
    get_model_data_info_from_streams,
    load_stream_state,
    parse_init_time,
    retire_stream_state,
    wind_grid_step_deg,
)
from frontend.weather_fetcher.fetcher import (
    file_step_for_lead as _file_step_for_lead,
)
from frontend.weather_fetcher.fetcher import (
    rate_file_steps as _rate_file_steps,  # noqa: F401
)
from frontend.weather_fetcher.sync import (
    current_run_dir as _current_run_dir,
)
from frontend.weather_sync import (
    CHECK_INTERVAL_MINUTES,
    is_background_sync_running,
)
from frontend.weather_sync import (
    weather_data_root as _weather_data_root,
)
from frontend.weather_viewer.tiles import (
    FRAME_SIZE,
    FRAME_VERSION,
    TILE_VERSION,
    compute_frame_index,
    render_raster_tile,
    render_weather_frame,
)
from frontend.weather_viewer.tiles import (
    evict_frame_cache_for_files as _evict_frame_cache_for_files,
)
from openhydronet.utils.safety import (
    is_link_or_junction,
    open_nofollow_regular_fd,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

MODEL_BADGES: dict[str, str] = {
    'ecmwf_hres': 'HRES',
    'ecmwf_ifs': 'ENS Control',
    'ecmwf_aifs': 'AI 10-Day',
    'noaa_gfs': 'GFS Physics',
    'noaa_gefs': 'GEFS Control',
    'noaa_hrrr': '3km Physics 48-Hour',
    'nasa_imerg': 'Satellite Obs',
    'noaa_cpc': 'Gauge Obs',
}

__all__ = [
    'CANDIDATE_DATA_DIRS',
    'FRAME_SIZE',
    'MODEL_BADGES',
    'N_LAT',
    'N_LON',
    'RUN_METADATA_FILE',
    'SUPPORTED_MODELS',
    'SUPPORTED_VARIABLES',
    'generate_raster_tile',
    'generate_weather_frame',
    'get_catchment_weather_summary',
    'get_frame_index',
    'get_model_data_info',
    'get_sync_status',
    'get_weather_models_info',
    'get_weather_probe',
    'get_wind_vectors',
    'init_weather_streams',
    'reload_if_changed',
]

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
# Streams copied next to the frontend (used when no run has been synced).
DATA_DIR = BASE_DIR / 'data' / 'forecasts'
_WARM_READ_CHUNK_BYTES: int = 8 << 20


def _weather_data_root_path() -> Path:
    """Return the active weather data root dynamically from the environment."""
    return Path(_weather_data_root())


_DEFAULT_CANDIDATE_DATA_DIRS: tuple[Path, ...] = (
    _weather_data_root_path() / 'current',
    DATA_DIR,
)

# Searched in order; the first directory holding `.bin` streams is loaded.
# Tests may mutate this list in-place; when left at its initial value, the
# first entry tracks `$OPENHYDRONET_WEATHER_DATA_DIR` dynamically.
CANDIDATE_DATA_DIRS: list[Path] = list(_DEFAULT_CANDIDATE_DATA_DIRS)


def _candidate_data_dirs() -> list[Path]:
    """Return candidate directories, tracking live env changes unless custom."""
    if tuple(CANDIDATE_DATA_DIRS) != _DEFAULT_CANDIDATE_DATA_DIRS:
        return list(CANDIDATE_DATA_DIRS)
    return [_weather_data_root_path() / 'current', DATA_DIR]


_LoadedRun = StreamState
_EMPTY_RUN = EMPTY_STREAM_STATE
_RUN: StreamState = _EMPTY_RUN
_INITIALIZED = False
_INIT_LOCK = threading.Lock()


def _find_data_dir() -> Path | None:
    """Return the first concrete directory that holds `.bin` streams."""
    for c_dir in _candidate_data_dirs():
        resolved: Path | None
        if c_dir.name == 'current' and (
            is_link_or_junction(c_dir) or (c_dir.parent / 'runs').is_dir()
        ):
            parent = c_dir.parent
            if not parent.is_dir() or is_link_or_junction(parent):
                continue
            resolved = _current_run_dir(parent)
        elif is_link_or_junction(c_dir) or not c_dir.is_dir():
            continue
        else:
            resolved = c_dir.resolve()
        if (
            resolved is not None
            and resolved.is_dir()
            and any(resolved.glob('*.bin'))
        ):
            return resolved
    return None


def _swap_run(new_run: StreamState) -> StreamState:
    """Install `new_run` and return the run it replaced."""
    global _RUN  # noqa: PLW0603
    old = _RUN
    _RUN = new_run
    return old


def _install_streams(target_dir: Path | None) -> None:
    """Load the streams of `target_dir` (`None`: no run)."""
    new_run = load_stream_state(target_dir)
    closed = retire_stream_state(
        _swap_run(new_run), on_retire=_evict_frame_cache_for_files
    )
    if closed:
        logger.info('[WeatherEngine] Closed %d retired stream maps', closed)
    warm_flag = os.environ.get('OPENHYDRONET_WEATHER_WARM_CACHE', '1')
    if new_run.stream_info and warm_flag == '1':
        threading.Thread(
            target=_warm_caches,
            args=(new_run,),
            name='weather-cache-warmup',
            daemon=True,
        ).start()


def _sync_loaded_run(*, only_if_uninitialized: bool) -> bool:
    """Initialize or reload the active forecast run under ``_INIT_LOCK``."""
    global _INITIALIZED  # noqa: PLW0603
    with _INIT_LOCK:
        if only_if_uninitialized and _INITIALIZED:
            return False
        target_dir = _find_data_dir()
        if not _INITIALIZED:
            if target_dir is None:
                logger.info(
                    '[WeatherEngine] No synced forecast streams in %s',
                    [str(d) for d in _candidate_data_dirs()],
                )
            _install_streams(target_dir)
            _INITIALIZED = True
            return target_dir is not None
        if target_dir is None:
            if _RUN.signature is None:
                return False
            logger.info(
                '[WeatherEngine] Synced forecast streams removed;'
                ' unloading active run.'
            )
        elif dir_signature(target_dir) == _RUN.signature:
            return False
        else:
            logger.info(
                '[WeatherEngine] Loading new forecast run from %s',
                target_dir.resolve(),
            )
        _install_streams(target_dir)
        return True


def init_weather_streams() -> None:
    """Memory-map the forecast streams found in the candidate directories."""
    if not _INITIALIZED:
        _sync_loaded_run(only_if_uninitialized=True)


def _current_run() -> StreamState:
    """Return the loaded run, initialising the engine on first use."""
    init_weather_streams()
    return _RUN


def reload_if_changed() -> bool:
    """Switch to a newer downloaded run if there is one; `True` if it did."""
    return _sync_loaded_run(only_if_uninitialized=False)


def get_sync_status() -> dict[str, Any]:
    """Return last automatic check status for new runs and what is loaded.

    `sync_status_found` is `False` when no synchronizer has written
    `sync_status.json` yet; `last_result` is then `'never'` and the other status
    fields are `None`.
    """
    return format_sync_status(
        _weather_data_root_path(),
        loaded_dir=_current_run().directory,
        auto_update=is_background_sync_running(),
        check_interval_minutes=CHECK_INTERVAL_MINUTES,
        default_message='No automatic update has run yet.',
        include_extras=False,
    )


def _warm_caches(run: _LoadedRun) -> None:
    try:
        _warm_page_cache(
            run, [info['file'] for info in run.stream_info.values()]
        )
        _prewarm_frames(run)
    except Exception:
        logger.exception('[WeatherEngine] Cache warmup failed')


def _warm_page_cache(run: _LoadedRun, paths: Sequence[str]) -> None:
    """Read each file once so later random access hits the OS page cache."""
    for path in paths:
        if _RUN is not run:
            return
        try:
            fd = open_nofollow_regular_fd(Path(path))
        except (OSError, ValueError):
            continue
        try:
            with os.fdopen(fd, 'rb') as f_handle:
                fd = -1
                while _RUN is run and f_handle.read(_WARM_READ_CHUNK_BYTES):
                    pass
        except OSError:
            continue
        finally:
            if fd >= 0:
                os.close(fd)


def _prewarm_frames(run: _LoadedRun) -> None:
    """Render the rain frames of every model in `run`, so Play starts fast.

    Stops as soon as `run` is no longer the loaded run.
    """
    if os.environ.get(OPENHYDRONET_WEATHER_PREWARM_FRAMES_ENV, '1') != '1':
        return
    for model_key in SUPPORTED_MODELS:
        if _RUN is not run:
            return
        if f'{model_key}_precip' not in run.stream_info:
            continue
        index = compute_frame_index(
            run.stream_info,
            model_key=model_key,
            var_key='precipitation',
            strict=False,
        )
        for step in index['frame_steps']:
            if _RUN is not run:
                return
            render_weather_frame(
                run.arrays,
                run.stream_info,
                model_key=model_key,
                var_key='precipitation',
                step_idx=step,
                strict=False,
            )


def _lead_hours_for_step(step_idx: int) -> int:
    """Return lead hours of a bounded 3-hourly viewer step."""
    if (
        isinstance(step_idx, bool)
        or not isinstance(step_idx, int)
        or step_idx < 0
        or step_idx >= NUM_STEPS
    ):
        msg = (
            f'step must be an integer in [0, {NUM_STEPS - 1}],'
            f' got {step_idx!r}.'
        )
        raise ValueError(msg)
    return step_idx * STEP_HOURS


def _valid_time_iso(
    run: StreamState, model_key: str, lead_h: int
) -> str | None:
    """Return UTC valid time of `lead_h` for the model's loaded run."""
    init_time = get_model_data_info_from_streams(run.stream_info, model_key)[
        'init_time'
    ]
    if not init_time:
        return None
    valid = parse_init_time(init_time) + datetime.timedelta(hours=lead_h)
    return valid.strftime('%Y-%m-%dT%H:%M:%SZ')


def _model_info(run: _LoadedRun, model_key: str) -> dict[str, Any]:
    info = get_model_data_info_from_streams(run.stream_info, model_key)
    return {
        **info,
        'tile_version': TILE_VERSION,
        'frame_version': FRAME_VERSION,
    }


def get_model_data_info(model_key: str) -> dict[str, Any]:
    """Return metadata and availability status for `model_key`.

    `data_source` is `'archived_run'` when the model has synced streams and
    `'unavailable'` otherwise (then `init_time` is `None` and `max_lead_hours`
    is 0).

    Raises:
        ValueError: If `model_key` is not a supported model.
    """
    return _model_info(_current_run(), model_key)


def get_weather_models_info() -> list[dict[str, Any]]:
    """Return `SUPPORTED_MODELS` entries plus stream availability metadata."""
    reload_if_changed()
    run = _current_run()
    models_info = []
    for key, spec in SUPPORTED_MODELS.items():
        info = {**spec, **_model_info(run, key)}
        info['badge'] = MODEL_BADGES.get(key, '')
        models_info.append(info)
    return models_info


def generate_raster_tile(  # noqa: PLR0913, PLR0917
    model_key: str, var_key: str, step_idx: int, z: int, x: int, y: int
) -> bytes:
    """Render a 256x256 Web Mercator PNG tile (transparent when unsynced)."""
    run = _current_run()
    return render_raster_tile(
        run.arrays,
        run.stream_info,
        model_key=model_key,
        var_key=var_key,
        step_idx=step_idx,
        z=z,
        x=x,
        y=y,
        bilinear=False,
        strict=False,
    )


def get_frame_index(model_key: str, var_key: str) -> dict[str, Any]:
    """Return which frame each 3-hourly viewer step shows.

    Serves `/api/weather/frames/{model}/{variable}/index.json`.
    """
    run = _current_run()
    return compute_frame_index(
        run.stream_info, model_key=model_key, var_key=var_key, strict=False
    )


def generate_weather_frame(
    model_key: str, var_key: str, step_idx: int
) -> bytes:
    """Render a whole-world PNG frame for one viewer step."""
    run = _current_run()
    return render_weather_frame(
        run.arrays,
        run.stream_info,
        model_key=model_key,
        var_key=var_key,
        step_idx=step_idx,
        strict=False,
    )


def _unavailable_wind(
    run: _LoadedRun, model_key: str, lead_h: int, reason: str
) -> dict[str, Any]:
    """Return an empty wind payload with `nx = ny = 0` and `reason`."""
    return {
        'header': {
            'model': model_key,
            'step_hours': lead_h,
            'valid_time': _valid_time_iso(run, model_key, lead_h),
            'nx': 0,
            'ny': 0,
            'lo1': None,
            'la1': None,
            'dx': None,
            'dy': None,
            'data_source': 'unavailable',
            'missing_count': 0,
            'reason': reason,
        },
        'u': [],
        'v': [],
    }


def get_wind_vectors(
    model_key: str, step_idx: int = 0, subsample: int = 2
) -> dict[str, Any]:
    """Return downsampled global 10 m U/V wind matrices for streamlines.

    When the model has no synced wind streams, or did not store the requested
    lead, the payload carries no vectors (`u` and `v` are empty, `nx` and `ny`
    are 0, `header.data_source` is `'unavailable'` and `header.reason` says why)
    so the viewer stops drawing particles for that step. Masked cells of a real
    grid are `None`.

    Raises:
        ValueError: If `model_key`, `step_idx`, or `subsample` is invalid.
    """
    if model_key not in SUPPORTED_MODELS:
        msg = f"Unknown weather model '{model_key}'"
        raise ValueError(msg)
    lead_h = _lead_hours_for_step(step_idx)
    wind_grid_step_deg(None, subsample)
    valid_subsample = int(subsample)
    run = _current_run()
    u_stream = f'{model_key}_u10'
    v_stream = f'{model_key}_v10'
    if u_stream not in run.arrays or v_stream not in run.arrays:
        return _unavailable_wind(
            run,
            model_key,
            lead_h,
            f"No synced wind streams for '{model_key}'.",
        )
    fu = _file_step_for_lead(run.stream_info[u_stream], lead_h, is_rate=False)
    fv = _file_step_for_lead(run.stream_info[v_stream], lead_h, is_rate=False)
    if fu is None or fv is None:
        return _unavailable_wind(
            run,
            model_key,
            lead_h,
            (
                f"'{model_key}' did not store wind at lead {lead_h} h"
                f' (stored leads: {run.stream_info[u_stream]["lead_hours"]}).'
            ),
        )
    return fetch_wind_grid(
        run.arrays,
        run.stream_info,
        model_key=model_key,
        step_idx=step_idx,
        subsample=valid_subsample,
    )


def get_weather_probe(lat: float, lon: float) -> dict[str, Any]:
    """Return comparative multi-model meteograms at `(lat, lon)`.

    Every supported model is listed; models without synced data report
    `data_source='unavailable'` and `None` curves.

    Raises:
        FileNotFoundError: If no model is synced at all.
        ValueError: If the coordinates are invalid.
    """
    run = _current_run()
    probe = fetch_point_timeseries(
        run.arrays,
        run.stream_info,
        lat=lat,
        lon=lon,
        models=list(SUPPORTED_MODELS.keys()),
        strict=False,
    )
    for m_key, m_data in probe['models'].items():
        m_data['tile_version'] = TILE_VERSION
        m_data['frame_version'] = FRAME_VERSION
        if 'badge' not in m_data:
            m_data['badge'] = MODEL_BADGES.get(m_key, '')
    return probe


def get_catchment_weather_summary(
    geojson_feature: Mapping[str, Any],
    step_idx: int = 0,
    model_key: str = 'ecmwf_ifs',
) -> dict[str, Any]:
    """Compute area-weighted basin precipitation and temperature for one step.

    Args:
        geojson_feature: GeoJSON Feature with a Polygon/MultiPolygon geometry
          and an `id` or `properties.catchment_id`.
        step_idx: 3-hourly viewer step.
        model_key: Supported model key.

    Returns:
        Dictionary of catchment-averaged precipitation and temperature metrics.

    Raises:
        FileNotFoundError: If the model's precipitation stream is not synced.
        KeyError: If the feature has no identifier.
        ValueError: If `model_key`, `step_idx`, or the geometry is invalid.
    """
    run = _current_run()
    return fetch_catchment_summary(
        run.arrays,
        run.stream_info,
        geojson_feature=geojson_feature,
        step_idx=step_idx,
        model_key=model_key,
    )
