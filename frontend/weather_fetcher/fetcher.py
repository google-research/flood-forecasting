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

"""Weather data fetching engine for gridded NWP forecasts, points, and basins.

All functions read the float16 binary planes written by
``frontend.weather_fetcher.sync``. Missing data stays missing: grid cells that
are ``NaN`` on disk stay ``NaN`` (JSON ``null``), never ``0.0``, and forecast
leads that a model did not store are reported as ``None``.
"""

from __future__ import annotations

import collections
import dataclasses
import datetime
import errno
import functools
import logging
import math
import mmap
import os
import threading
import types
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import shapely.geometry
import shapely.validation
import xarray as xr

from frontend._safety import is_link_or_junction, open_nofollow_regular_fd
from frontend.weather_fetcher.config import (
    DYNAMICAL_MODELS,
    GRID_DEG,
    MAX_LEAD_HOURS,
    MODEL_NATIVE_LEAD_HOURS,
    N_LAT,
    N_LON,
    NUM_STEPS,
    RUN_METADATA_FILE,
    STEP_HOURS,
    STREAM_FILES,
    STREAM_SUFFIX,
    STREAM_VARIABLES,
    SUPPORTED_MODELS,
    run_lead_hours,
)
from frontend.weather_fetcher.sync import (
    current_run_dir,
    list_available_runs,
    load_run_metadata,
    read_sync_status,
    require_data_dir,
)
from openhydronet.multimet.utils.geometry import geodesic_area_km2
from openhydronet.multimet.utils.zonal import (
    MIN_VALID_COVERAGE_FRACTION,
    ZonalWeightCalculator,
    weighted_mean_valid_with_coverage,
)

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable
    from pathlib import Path
    from typing import Self

StreamHandle = tuple[mmap.mmap, int, int, int, bool]

logger = logging.getLogger(__name__)

# Read-only grid cell centres of the stored 0.25 deg global planes.
GRID_LATS: np.ndarray = np.linspace(90.0, -90.0, N_LAT, dtype=np.float64)
GRID_LATS.setflags(write=False)
GRID_LONS: np.ndarray = np.linspace(
    -180.0, 180.0, N_LON, endpoint=False, dtype=np.float64
)
GRID_LONS.setflags(write=False)

WIND_BASE_STEP_DEG: float = 1.0
WIND_MAX_SUBSAMPLE: int = 4

_LAT_MIN_DEG: float = -90.0
_LAT_MAX_DEG: float = 90.0
_LAT_SPAN_DEG: float = 180.0
_LON_MIN_DEG: float = -180.0
_LON_MAX_DEG: float = 360.0
_LON_SPAN_MAX_DEG: float = 360.0
_POLYGON_MAX_LON_DEG: float = 180.0
_POLYGON_MAX_LON_SPAN_DEG: float = 180.0
_LEAD_TOLERANCE_H: float = 1e-6
_MAX_VALID_LEAD_HOURS: float = 1_000_000.0
_MAX_VALID_STEP_IDX: int = int(_MAX_VALID_LEAD_HOURS // STEP_HOURS)
_MAX_STORED_LEAD_HOURS: int = 1_000
_MAX_SAMPLE_GRID_CELLS: int = 4 * N_LAT * N_LON
_BBOX_LEN: int = 4
_BYTES_PER_FLOAT16: int = 2
_MAX_GEOJSON_VERTICES: int = 50_000
_MAX_GEOJSON_RINGS: int = 1_000

_ALL_VARIABLES: tuple[str, ...] = (
    'precipitation',
    'accumulated_precip',
    'temperature',
    'pressure',
    'wind',
)
_PROBE_STREAM_SUFFIX: dict[str, str] = {
    **STREAM_SUFFIX,
    'wind_u': 'u10',
    'wind_v': 'v10',
}

_XARRAY_VAR_META: dict[str, dict[str, str]] = {
    'precipitation': {'units': 'mm/h', 'long_name': 'Precipitation rate'},
    'accumulated_precip': {
        'units': 'mm',
        'long_name': 'Accumulated precipitation',
    },
    'temperature': {'units': 'degC', 'long_name': '2m temperature'},
    'pressure': {'units': 'hPa', 'long_name': 'Mean sea level pressure'},
    'wind_u': {'units': 'm/s', 'long_name': '10m U wind component'},
    'wind_v': {'units': 'm/s', 'long_name': '10m V wind component'},
}
_XARRAY_COORD_ATTRS: dict[str, dict[str, str]] = {
    'latitude': {
        'units': 'degrees_north',
        'standard_name': 'latitude',
        'long_name': 'Latitude',
    },
    'longitude': {
        'units': 'degrees_east',
        'standard_name': 'longitude',
        'long_name': 'Longitude',
    },
    'lead_time': {
        'standard_name': 'forecast_period',
        'long_name': 'Forecast lead time',
    },
    'valid_time': {
        'standard_name': 'time',
        'long_name': 'Valid time (UTC)',
    },
}

# File-backed accumulation cache keyed by (file, stream_id, init_time,
# mtime_ns, st_ino, n_steps, leads, k). In-memory streams bypass caching.
_AccumBaseKey = tuple[str, str, str | None, int, int, int, tuple[int, ...]]
_AccumKey = tuple[str, str, str | None, int, int, int, tuple[int, ...], int]
_ACCUM_GRID_CACHE: collections.OrderedDict[_AccumKey, np.ndarray] = (
    collections.OrderedDict()
)
_ACCUM_GRID_CACHE_SIZE: int = 32
_ACCUM_GRID_LOCK = threading.Lock()


def clear_accum_grid_cache() -> None:
    """Clear the incremental accumulated precipitation grid cache."""
    with _ACCUM_GRID_LOCK:
        _ACCUM_GRID_CACHE.clear()


def _evict_accum_grid_cache(files: Iterable[str]) -> None:
    """Drop cached accumulation grids computed from the given binary files."""
    retired = {f for f in files if f}
    if not retired:
        return
    with _ACCUM_GRID_LOCK:
        for key in [k for k in _ACCUM_GRID_CACHE if k[0] in retired]:
            del _ACCUM_GRID_CACHE[key]


def _try_float(value: object) -> float:
    """Convert a non-bool value to float, returning NaN on failure."""
    if isinstance(value, (bool, np.bool_)):
        return float('nan')
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return float('nan')


def _require_model(model_key: str) -> None:
    """Raise ValueError if ``model_key`` is not a supported model."""
    if model_key not in SUPPORTED_MODELS:
        raise ValueError(f"Unknown weather model '{model_key}'")


def _require_stream(
    arrays: Mapping[str, np.ndarray],
    stream_info: Mapping[str, Mapping[str, Any]],
    stream_id: str,
) -> tuple[np.ndarray, Mapping[str, Any]]:
    """Return ``(array, info)`` for ``stream_id`` or raise FileNotFoundError."""
    info, arr = stream_info.get(stream_id), arrays.get(stream_id)
    if not info or arr is None:
        raise FileNotFoundError(
            f"Weather stream '{stream_id}' not found in synced data directory."
        )
    return arr, info


def _variables_from_streams(stream_suffixes: Collection[str]) -> list[str]:
    """Map available stream suffixes to physical variable keys."""
    variables: list[str] = []
    if 'precip' in stream_suffixes:
        variables.extend(('precipitation', 'accumulated_precip'))
    if 'temp' in stream_suffixes:
        variables.append('temperature')
    if 'mslp' in stream_suffixes:
        variables.append('pressure')
    if 'u10' in stream_suffixes and 'v10' in stream_suffixes:
        variables.append('wind')
    return variables


def _validate_lat_lon(lat_arr: np.ndarray, lon_arr: np.ndarray) -> None:
    """Raise ValueError for non-finite or out-of-range coordinates."""
    if lat_arr.size and (
        not np.all(np.isfinite(lat_arr))
        or float(lat_arr.min()) < _LAT_MIN_DEG
        or float(lat_arr.max()) > _LAT_MAX_DEG
    ):
        raise ValueError(
            'Latitudes must be finite and within [-90, 90] degrees.'
        )
    if lon_arr.size and (
        not np.all(np.isfinite(lon_arr))
        or float(lon_arr.min()) < _LON_MIN_DEG
        or float(lon_arr.max()) > _LON_MAX_DEG
    ):
        raise ValueError(
            'Longitudes must be finite and within [-180, 360] degrees.'
        )


def _validate_sample_grid_size(
    lat_arr: np.ndarray, lon_arr: np.ndarray
) -> None:
    """Reject target grids larger than ``_MAX_SAMPLE_GRID_CELLS``."""
    n_cells = int(lat_arr.size) * int(lon_arr.size)
    if n_cells > _MAX_SAMPLE_GRID_CELLS:
        raise ValueError(
            f'Requested grid size {lat_arr.size}x{lon_arr.size} ({n_cells}'
            f' cells) exceeds maximum allowed {_MAX_SAMPLE_GRID_CELLS}.'
        )


def _validate_step_idx(step_idx: int) -> int:
    """Return ``step_idx`` as a bounded non-negative int or raise ValueError."""
    if (
        isinstance(step_idx, (bool, np.bool_))
        or not isinstance(step_idx, (int, np.integer))
        or not 0 <= int(step_idx) <= _MAX_VALID_STEP_IDX
    ):
        raise ValueError(
            'step_idx must be a non-negative integer <='
            f' {_MAX_VALID_STEP_IDX}, got {step_idx!r}.'
        )
    return int(step_idx)


def _validate_lead_hours(lead_hours: float) -> float:
    """Return ``lead_hours`` as a bounded non-negative float or raise."""
    value = _try_float(lead_hours)
    if not math.isfinite(value) or not 0.0 <= value <= _MAX_VALID_LEAD_HOURS:
        raise ValueError(
            'lead_hours must be a finite number in'
            f' [0, {_MAX_VALID_LEAD_HOURS:g}], got {lead_hours!r}.'
        )
    return value


def _resolve_lead_hours(
    step_idx: int | None, lead_hours: float | None
) -> float:
    """Resolve ``lead_hours`` from either ``lead_hours`` or ``step_idx``."""
    if lead_hours is not None:
        return _validate_lead_hours(lead_hours)
    if step_idx is not None:
        return float(_validate_step_idx(step_idx) * STEP_HOURS)
    raise ValueError('Must provide either lead_hours or step_idx.')


def _parse_init_time(init_time: object) -> datetime.datetime:
    """Parse an ISO-8601 run issue time into an aware UTC datetime."""
    parsed = datetime.datetime.fromisoformat(str(init_time))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=datetime.UTC)
    return parsed.astimezone(datetime.UTC)


def _open_stream_fd(fpath: Path, real_dir: Path) -> tuple[int, os.stat_result]:
    """Open a regular stream file inside ``real_dir`` without symlinks."""
    if is_link_or_junction(fpath):
        raise ValueError(f'Refusing to open symlinked stream file: {fpath}')
    resolved = fpath.resolve()
    if not resolved.is_relative_to(real_dir):
        raise ValueError(
            f'Stream file {fpath} resolves outside {real_dir}: {resolved}'
        )
    try:
        fd = open_nofollow_regular_fd(fpath)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(
                f'Refusing to open symlinked stream file: {fpath}'
            ) from exc
        raise
    try:
        file_stat = os.fstat(fd)
    except OSError:
        os.close(fd)
        raise
    return fd, file_stat


def _parse_stream_leads(
    model_key: str,
    fpath: Path,
    n_steps: int,
    run: Mapping[str, Any],
) -> tuple[int, ...]:
    """Extract and validate strictly increasing lead hours for one stream."""
    run_leads = run.get('lead_hours')
    if run_leads:
        if any(isinstance(h, (bool, np.bool_)) for h in run_leads):
            raise ValueError(
                f'Lead hours for {model_key!r} must be integers, got'
                f' {run_leads!r}.'
            )
        lead_hours = tuple(int(h) for h in run_leads)
        if len(lead_hours) != n_steps:
            raise ValueError(
                f'{fpath.name} holds {n_steps} planes but {RUN_METADATA_FILE}'
                f' lists {len(lead_hours)} lead hours for {model_key!r}.'
            )
    else:
        if int(run.get('lead_steps') or 0) != n_steps:
            raise ValueError(
                f'{fpath.name} holds {n_steps} planes but {RUN_METADATA_FILE}'
                f' records lead_steps={run.get("lead_steps")} for'
                f' {model_key!r}.'
            )
        lead_hours = tuple(run_lead_hours(model_key, n_steps))
    if (
        tuple(sorted(set(lead_hours))) != lead_hours
        or lead_hours[0] < 0
        or lead_hours[-1] > _MAX_STORED_LEAD_HOURS
    ):
        raise ValueError(
            f'Lead hours for {model_key!r} must be strictly increasing within'
            f' [0, {_MAX_STORED_LEAD_HOURS}], got {lead_hours}.'
        )
    return lead_hours


def _validate_stream_spec(
    stream_id: str,
    fpath: Path,
    file_stat: os.stat_result,
    runs: Mapping[str, Mapping[str, Any]],
    plane_bytes: int,
) -> tuple[int, tuple[int, ...], Mapping[str, Any]]:
    """Validate one stream file against run metadata and return its layout."""
    model_key, suffix = stream_id.rsplit('_', 1)
    run = runs.get(model_key)
    if run is None:
        raise ValueError(
            f'{fpath.name} is not described by {RUN_METADATA_FILE} (no entry'
            f' for model {model_key!r}).'
        )
    file_size = int(file_stat.st_size)
    if file_size < plane_bytes or file_size % plane_bytes != 0:
        raise ValueError(
            f'{fpath} is truncated or corrupt: {file_size} bytes is not a'
            f' positive multiple of the {plane_bytes}-byte {N_LAT}x{N_LON}'
            ' float16 plane size.'
        )
    n_steps = file_size // plane_bytes
    native_leads = MODEL_NATIVE_LEAD_HOURS.get(model_key, ())
    max_steps = len(native_leads) if native_leads else NUM_STEPS
    if n_steps > max_steps:
        raise ValueError(
            f'{fpath.name} holds {n_steps} planes, exceeding maximum allowed'
            f' {max_steps} for {model_key!r}.'
        )
    lead_hours = _parse_stream_leads(model_key, fpath, n_steps, run)
    raw_offset = run.get('mslp_offset_hpa')
    if (suffix == 'mslp' or raw_offset is not None) and not math.isfinite(
        _try_float(raw_offset)
    ):
        raise ValueError(
            f'mslp_offset_hpa for {model_key!r} must be finite, got'
            f' {raw_offset!r}.'
        )
    return n_steps, lead_hours, run


def scan_streams(
    target_dir: str | Path,
) -> tuple[
    dict[str, StreamHandle],
    dict[str, dict[str, Any]],
    dict[str, np.ndarray],
]:
    """Memory-map every forecast binary stream in ``target_dir``.

    Every ``<model>_<stream>.bin`` file must be a regular non-symlink file
    inside ``target_dir``, described by ``latest_dynamical_meta.json``, and
    holding ``len(lead_hours)`` complete ``721 x 1440`` float16 planes.

    Raises:
      FileNotFoundError: If stream files exist without readable run metadata.
      ValueError: If a stream file is a symlink, non-regular, truncated,
        oversized, corrupt, or inconsistent with recorded lead hours.
    """
    resolved_dir = require_data_dir(target_dir)
    if not resolved_dir.exists() or not resolved_dir.is_dir():
        return {}, {}, {}

    real_dir = resolved_dir.resolve()
    present = [
        (stream_id, real_dir / fname, is_precip)
        for stream_id, fname, is_precip in STREAM_FILES
        if is_link_or_junction(real_dir / fname) or (real_dir / fname).exists()
    ]
    if not present:
        return {}, {}, {}

    runs = load_run_metadata(real_dir)
    if not runs:
        raise FileNotFoundError(
            f'{real_dir} holds forecast stream files but no readable'
            f' {RUN_METADATA_FILE}; run init time and lead hours are unknown.'
        )

    plane_bytes = N_LAT * N_LON * _BYTES_PER_FLOAT16
    handles: dict[str, StreamHandle] = {}
    infos: dict[str, dict[str, Any]] = {}
    arrays: dict[str, np.ndarray] = {}
    try:
        for stream_id, fpath, is_precip in present:
            fd, file_stat = _open_stream_fd(fpath, real_dir)
            try:
                n_steps, lead_hours, run = _validate_stream_spec(
                    stream_id, fpath, file_stat, runs, plane_bytes
                )
                mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
            finally:
                os.close(fd)
            model_key, suffix = stream_id.rsplit('_', 1)
            handles[stream_id] = (mm, n_steps, N_LAT, N_LON, is_precip)
            arrays[stream_id] = np.frombuffer(
                mm, dtype=np.float16, count=n_steps * N_LAT * N_LON
            ).reshape(n_steps, N_LAT, N_LON)
            infos[stream_id] = {
                'model': model_key,
                'stream': suffix,
                'file': str(fpath),
                'n_steps': n_steps,
                'lead_hours': lead_hours,
                'archived_run': True,
                'init_time': run['init_time'],
                'downloaded_utc': run.get('downloaded_utc'),
                'title': run.get('title'),
                'offset': (
                    float(run['mslp_offset_hpa']) if suffix == 'mslp' else 0.0
                ),
                'mtime_ns': int(file_stat.st_mtime_ns),
                'ino': int(file_stat.st_ino),
                'size_bytes': n_steps * plane_bytes,
            }
    except BaseException:
        arrays.clear()
        close_unreferenced_mmaps(handles)
        raise

    return handles, infos, arrays


def close_unreferenced_mmaps(handles: Mapping[str, StreamHandle]) -> int:
    """Close mappings in ``handles`` that no NumPy view references any more.

    Mappings still exported to live NumPy views raise ``BufferError`` on
    ``close()`` and remain open until garbage collected. ``handles`` is never
    mutated.
    """
    closed = 0
    for handle in handles.values():
        mm = handle[0]
        if mm.closed:
            continue
        try:
            mm.close()
        except BufferError:
            continue
        closed += 1
    return closed


def get_model_data_info_from_streams(
    stream_info: Mapping[str, Mapping[str, Any]],
    model_key: str,
) -> dict[str, Any]:
    """Inspect stream metadata to report available variables and run info."""
    _require_model(model_key)

    present_suffixes: list[str] = []
    init_time = downloaded_utc = title = None
    max_lead = MAX_LEAD_HOURS
    stored_leads: list[int] | None = None

    all_suffixes = tuple(STREAM_VARIABLES)
    for suffix in all_suffixes:
        info = stream_info.get(f'{model_key}_{suffix}')
        if not info or not info.get('archived_run'):
            continue
        present_suffixes.append(suffix)
        init_time = init_time or info.get('init_time')
        downloaded_utc = downloaded_utc or info.get('downloaded_utc')
        title = title or info.get('title')
        leads = info.get('lead_hours')
        if leads:
            max_lead = min(max_lead, int(leads[-1]))
            if stored_leads is None:
                stored_leads = [int(h) for h in leads]

    real_vars = _variables_from_streams(present_suffixes)
    has_data = bool(real_vars)
    model_streams = DYNAMICAL_MODELS.get(model_key, {}).get(
        'streams', all_suffixes
    )
    return {
        'data_source': 'archived_run' if has_data else 'unavailable',
        'init_time': init_time if has_data else None,
        'max_lead_hours': max_lead if has_data else 0,
        'stored_lead_hours': stored_leads if has_data else None,
        'supported_variables': _variables_from_streams(model_streams),
        'real_variables': real_vars,
        'missing_variables': [v for v in _ALL_VARIABLES if v not in real_vars],
        'downloaded_utc': downloaded_utc if has_data else None,
        'dataset_title': title if has_data else None,
    }


def file_step_for_lead(
    info: Mapping[str, Any],
    lead_h: float,
    is_rate: bool,  # noqa: FBT001
) -> int | None:
    """Return the index of the stored plane to use for ``lead_h``, or None.

    Rain-rate planes (``is_rate=True``) hold interval-mean rates, so ``lead_h``
    maps to the first stored lead ``>= lead_h`` (lead 0 maps to the first
    interval). State variables (``is_rate=False``) require an exact lead match.
    """
    leads = info['lead_hours']
    lead_val = _try_float(lead_h)
    if (
        not leads
        or not math.isfinite(lead_val)
        or not 0 <= lead_val <= leads[-1]
    ):
        return None
    if is_rate:
        target = lead_val if lead_val > 0 else _LEAD_TOLERANCE_H
        return next((i for i, lead in enumerate(leads) if lead >= target), None)
    return next(
        (
            i
            for i, lead in enumerate(leads)
            if abs(float(lead) - lead_val) < _LEAD_TOLERANCE_H
        ),
        None,
    )


def rate_file_steps(info: Mapping[str, Any], lead_h: float) -> list[int]:
    """Return rain-rate plane indices covering ``lead_h``.

    When stored sub-3h intervals cleanly partition ``(lead_h - STEP_HOURS,
    lead_h]`` ending at ``lead_h``, returns all indices in that partition so
    callers can compute the duration-weighted 3-hour mean. Otherwise returns
    ``[first]``, the single stored interval containing ``lead_h``.
    """
    first = file_step_for_lead(info, lead_h, is_rate=True)
    if first is None:
        return []
    leads = info['lead_hours']
    if (
        lead_h <= 0
        or first == 0
        or abs(float(leads[first]) - float(lead_h)) >= _LEAD_TOLERANCE_H
    ):
        return [first]
    window_start = float(lead_h) - STEP_HOURS
    if window_start < -_LEAD_TOLERANCE_H:
        return [first]
    steps = [
        i
        for i in range(1, first + 1)
        if float(leads[i - 1]) >= window_start - _LEAD_TOLERANCE_H
    ]
    if (
        steps
        and abs(float(leads[steps[0] - 1]) - window_start) < _LEAD_TOLERANCE_H
    ):
        return steps
    return [first]


def _rate_step_weights(
    info: Mapping[str, Any], file_steps: Sequence[int]
) -> np.ndarray:
    """Return normalized interval-duration weights for ``file_steps``."""
    leads = info.get('lead_hours')
    if leads and all(0 < step < len(leads) for step in file_steps):
        durations = np.array(
            [float(leads[s] - leads[s - 1]) for s in file_steps],
            dtype=np.float64,
        )
        if np.all(durations > 0.0):
            return durations / durations.sum()
    return np.full(len(file_steps), 1.0 / len(file_steps), dtype=np.float64)


def grid_indices(
    lats: np.ndarray,
    lons: np.ndarray,
    n_lat: int = N_LAT,
    n_lon: int = N_LON,
    grid_deg: float = GRID_DEG,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute nearest-cell row and column indices on a global regular grid."""
    lat_arr = np.asarray(lats, dtype=np.float64)
    lon_arr = np.asarray(lons, dtype=np.float64)
    _validate_lat_lon(lat_arr, lon_arr)
    rows = np.clip(
        np.floor((_LAT_MAX_DEG - lat_arr) / grid_deg + 0.5), 0, n_lat - 1
    ).astype(np.intp)
    cols = (
        np.floor(
            ((lon_arr - _LON_MIN_DEG) % _LON_SPAN_MAX_DEG) / grid_deg + 0.5
        ).astype(np.intp)
        % n_lon
    )
    return rows, cols


def bilinear_sample_grid(
    plane: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    grid_deg: float = GRID_DEG,
    min_valid_weight: float = MIN_VALID_COVERAGE_FRACTION,
) -> np.ndarray:
    """Bilinearly sample a global ``(lat, lon)`` plane on ``lats`` x ``lons``.

    Longitudes wrap across the antimeridian, rows clamp at the poles, and
    samples with less than ``min_valid_weight`` finite weight stay ``NaN``.
    """
    n_lat, n_lon = plane.shape
    lat_arr = np.asarray(lats, dtype=np.float64)
    lon_arr = np.asarray(lons, dtype=np.float64)
    _validate_sample_grid_size(lat_arr, lon_arr)
    _validate_lat_lon(lat_arr, lon_arr)

    row_f = np.clip((_LAT_MAX_DEG - lat_arr) / grid_deg, 0.0, float(n_lat - 1))
    col_f = ((lon_arr - _LON_MIN_DEG) % _LON_SPAN_MAX_DEG) / grid_deg

    r0 = np.floor(row_f).astype(np.intp)
    r1 = np.minimum(r0 + 1, n_lat - 1)
    dr = (row_f - r0).astype(np.float32)[:, None]

    c0 = np.floor(col_f).astype(np.intp) % n_lon
    c1 = (c0 + 1) % n_lon
    dc = (col_f - np.floor(col_f)).astype(np.float32)[None, :]

    corners = (
        (plane[np.ix_(r0, c0)].astype(np.float32), (1.0 - dr) * (1.0 - dc)),
        (plane[np.ix_(r0, c1)].astype(np.float32), (1.0 - dr) * dc),
        (plane[np.ix_(r1, c0)].astype(np.float32), dr * (1.0 - dc)),
        (plane[np.ix_(r1, c1)].astype(np.float32), dr * dc),
    )
    out_shape = (lat_arr.size, lon_arr.size)
    numerator = np.zeros(out_shape, dtype=np.float32)
    valid_weight = np.zeros(out_shape, dtype=np.float32)
    for values, weight in corners:
        finite = np.isfinite(values)
        full_weight = np.broadcast_to(weight, out_shape)
        numerator += np.where(
            finite, full_weight * np.where(finite, values, 0.0), 0.0
        )
        valid_weight += np.where(finite, full_weight, 0.0)

    enough = valid_weight >= (min_valid_weight - _LEAD_TOLERANCE_H)
    return np.where(
        enough, numerator / np.maximum(valid_weight, 1e-12), np.nan
    ).astype(np.float32)


def _sample_plane(  # noqa: PLR0913
    plane: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    *,
    bilinear: bool = False,
    grid_deg: float = GRID_DEG,
    offset: float = 0.0,
) -> np.ndarray:
    """Sample a 2D global plane onto ``(lats, lons)`` as float32."""
    if (
        not bilinear
        and lats is GRID_LATS
        and lons is GRID_LONS
        and plane.shape == (N_LAT, N_LON)
    ):
        if not offset and plane.dtype == np.float32:
            return plane
        values = plane.astype(np.float32, copy=True)
    else:
        _validate_sample_grid_size(np.asarray(lats), np.asarray(lons))
        if bilinear:
            values = bilinear_sample_grid(plane, lats, lons, grid_deg=grid_deg)
        else:
            rows, cols = grid_indices(
                lats,
                lons,
                n_lat=plane.shape[0],
                n_lon=plane.shape[1],
                grid_deg=grid_deg,
            )
            values = plane[np.ix_(rows, cols)].astype(np.float32, copy=False)
    if offset:
        if not values.flags.writeable:
            values = values.copy()
        values += np.float32(offset)
    return values


def sample_stream_grid(  # noqa: PLR0913, PLR0917
    arrays: Mapping[str, np.ndarray],
    stream_info: Mapping[str, Mapping[str, Any]],
    stream_id: str,
    file_step: int,
    lats: np.ndarray,
    lons: np.ndarray,
    bilinear: bool = False,  # noqa: FBT001, FBT002
) -> np.ndarray:
    """Sample one stored plane on a ``(lats, lons)`` grid in physical units."""
    arr, info = _require_stream(arrays, stream_info, stream_id)
    return _sample_plane(
        arr[file_step],
        lats,
        lons,
        bilinear=bilinear,
        grid_deg=GRID_DEG,
        offset=float(info.get('offset', 0.0)),
    )


def mean_rate_grid(  # noqa: PLR0913, PLR0917
    arrays: Mapping[str, np.ndarray],
    stream_info: Mapping[str, Mapping[str, Any]],
    stream_id: str,
    file_steps: Sequence[int],
    lats: np.ndarray,
    lons: np.ndarray,
    bilinear: bool = False,  # noqa: FBT001, FBT002
) -> np.ndarray:
    """Compute duration-weighted mean rain rate over stored planes."""
    if not file_steps:
        raise ValueError('file_steps must be non-empty.')
    sampled = [
        sample_stream_grid(
            arrays, stream_info, stream_id, step, lats, lons, bilinear=bilinear
        )
        for step in file_steps
    ]
    if len(sampled) == 1:
        return sampled[0]
    weights = _rate_step_weights(stream_info[stream_id], file_steps)
    stacked = np.stack(sampled, axis=0).astype(np.float64)
    return np.tensordot(weights, stacked, axes=([0], [0])).astype(np.float32)


def _accum_cache_base_key(
    stream_id: str,
    info: Mapping[str, Any],
    n_steps: int,
    leads: Sequence[int],
) -> _AccumBaseKey | None:
    """Build cache key for file-backed streams, or None for in-memory ones."""
    file_path = str(info.get('file') or '')
    if not file_path:
        return None
    return (
        file_path,
        stream_id,
        info.get('init_time'),
        int(info.get('mtime_ns') or 0),
        int(info.get('ino') or 0),
        int(n_steps),
        tuple(int(h) for h in leads),
    )


def _lookup_accum_cache(
    base_key: _AccumBaseKey, k: int
) -> tuple[np.ndarray | None, int, np.ndarray | None]:
    """Return ``(exact_hit, best_prior_k, best_prior_total)`` from cache."""
    cache_key = (*base_key, k)
    start_k = 0
    start_total: np.ndarray | None = None
    with _ACCUM_GRID_LOCK:
        cached = _ACCUM_GRID_CACHE.get(cache_key)
        if cached is not None:
            _ACCUM_GRID_CACHE.move_to_end(cache_key)
            return cached, k, None
        for key, c_total in _ACCUM_GRID_CACHE.items():
            if key[:-1] == base_key and start_k <= key[-1] < k:
                start_k = key[-1]
                start_total = c_total
    return None, start_k, start_total


def _store_accum_cache(cache_key: _AccumKey, total: np.ndarray) -> None:
    """Insert ``total`` into the bounded LRU accumulation cache."""
    with _ACCUM_GRID_LOCK:
        _ACCUM_GRID_CACHE[cache_key] = total
        _ACCUM_GRID_CACHE.move_to_end(cache_key)
        while len(_ACCUM_GRID_CACHE) > _ACCUM_GRID_CACHE_SIZE:
            _ACCUM_GRID_CACHE.popitem(last=False)


def compute_accumulated_precip_grid(
    arrays: Mapping[str, np.ndarray],
    stream_info: Mapping[str, Mapping[str, Any]],
    model_key: str,
    lead_h: float,
) -> tuple[np.ndarray, float] | None:
    """Compute rain (mm) accumulated from forecast start to ``lead_h``.

    Returns ``(grid, grid_deg)`` where ``grid`` is a read-only float32 array,
    or ``None`` when ``lead_h`` lies beyond the run. Returns a read-only NaN
    grid if the stream's first stored lead is strictly positive.
    """
    lead_h = _validate_lead_hours(lead_h)
    stream_id = f'{model_key}_precip'
    arr_obj, info = _require_stream(arrays, stream_info, stream_id)
    leads = info['lead_hours']
    if not leads or lead_h > leads[-1]:
        return None
    if leads[0] > 0:
        nan_grid = np.full(arr_obj.shape[1:], np.nan, dtype=np.float32)
        nan_grid.flags.writeable = False
        return nan_grid, GRID_DEG

    k = max(i for i, lead in enumerate(leads) if lead <= lead_h)
    n_steps = int(arr_obj.shape[0])
    base_key = _accum_cache_base_key(stream_id, info, n_steps, leads)
    start_k = 0
    start_total: np.ndarray | None = None
    if base_key is not None:
        cached, start_k, start_total = _lookup_accum_cache(base_key, k)
        if cached is not None:
            return cached, GRID_DEG

    if start_total is None:
        domain_plane = arr_obj[1] if n_steps > 1 else arr_obj[0]
        total = np.where(
            np.isfinite(domain_plane.astype(np.float32)), 0.0, np.nan
        ).astype(np.float32)
    else:
        total = start_total.copy()
    for i in range(start_k + 1, k + 1):
        total += arr_obj[i].astype(np.float32) * np.float32(
            leads[i] - leads[i - 1]
        )
    total.flags.writeable = False

    if base_key is not None:
        _store_accum_cache((*base_key, k), total)
    return total, GRID_DEG


def _sample_accumulated_grid(  # noqa: PLR0913, PLR0917
    arrays: Mapping[str, np.ndarray],
    stream_info: Mapping[str, Mapping[str, Any]],
    model_key: str,
    lead_h: float,
    lats: np.ndarray,
    lons: np.ndarray,
    *,
    bilinear: bool,
) -> np.ndarray | None:
    """Sample accumulated precipitation onto ``(lats, lons)``."""
    accumulated = compute_accumulated_precip_grid(
        arrays, stream_info, model_key, lead_h
    )
    if accumulated is None:
        return None
    grid, res = accumulated
    return _sample_plane(grid, lats, lons, bilinear=bilinear, grid_deg=res)


def fetch_forecast_grid(  # noqa: PLR0913, PLR0917
    arrays: Mapping[str, np.ndarray],
    stream_info: Mapping[str, Mapping[str, Any]],
    model_key: str,
    var_key: str,
    step_idx: int | None = None,
    lead_hours: float | None = None,
    lats: np.ndarray | None = None,
    lons: np.ndarray | None = None,
    bilinear: bool = False,  # noqa: FBT001, FBT002
) -> np.ndarray | None:
    """Fetch a 2D physical forecast array for ``(model_key, var_key, step)``.

    Returns ``None`` when the lead is beyond the run or, for state variables,
    when the model did not store that exact lead. Masked cells are ``NaN``.
    """
    _require_model(model_key)
    lead_h = _resolve_lead_hours(step_idx, lead_hours)
    target_lats = GRID_LATS if lats is None else lats
    target_lons = GRID_LONS if lons is None else lons
    if target_lats is not GRID_LATS or target_lons is not GRID_LONS:
        _validate_sample_grid_size(
            np.asarray(target_lats), np.asarray(target_lons)
        )

    if var_key == 'accumulated_precip':
        return _sample_accumulated_grid(
            arrays,
            stream_info,
            model_key,
            lead_h,
            target_lats,
            target_lons,
            bilinear=bilinear,
        )
    suffix = STREAM_SUFFIX.get(var_key)
    if suffix is None:
        raise ValueError(
            f"Unsupported scalar forecast grid variable '{var_key}'."
        )
    stream_id = f'{model_key}_{suffix}'
    _, info = _require_stream(arrays, stream_info, stream_id)
    if suffix == 'precip':
        rate_steps = rate_file_steps(info, lead_h)
        if not rate_steps:
            return None
        return mean_rate_grid(
            arrays,
            stream_info,
            stream_id,
            rate_steps,
            target_lats,
            target_lons,
            bilinear=bilinear,
        )
    file_step = file_step_for_lead(info, lead_h, is_rate=False)
    if file_step is None:
        return None
    return sample_stream_grid(
        arrays,
        stream_info,
        stream_id,
        file_step,
        target_lats,
        target_lons,
        bilinear=bilinear,
    )


def compute_wind_speed_and_direction(
    u: np.ndarray, v: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute wind speed (m/s) and meteorological direction in ``[0, 360)``.

    Direction is ``NaN`` where wind is calm (``speed == 0``) or non-finite.
    """
    u_arr = np.asarray(u, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    both_finite = np.isfinite(u_arr) & np.isfinite(v_arr)
    speed = np.where(both_finite, np.hypot(u_arr, v_arr), np.nan)
    raw_dir = np.mod(
        np.degrees(np.arctan2(-u_arr, -v_arr)) + _LON_SPAN_MAX_DEG,
        _LON_SPAN_MAX_DEG,
    )
    direction = np.where(both_finite & (speed > 0.0), raw_dir, np.nan)
    return speed, direction


def _resolve_base_time(
    stream_info: Mapping[str, Mapping[str, Any]], model_key: str
) -> datetime.datetime:
    """Return the forecast issue time recorded in the run metadata."""
    init_time = get_model_data_info_from_streams(stream_info, model_key).get(
        'init_time'
    )
    if not init_time:
        raise ValueError(
            f"No run init time is recorded for '{model_key}'; valid times"
            ' cannot be computed.'
        )
    return _parse_init_time(init_time)


def _wind_grid_step_deg(resolution_deg: float | None, subsample: int) -> float:
    """Validate wind spacing arguments and return the grid step in degrees."""
    if (
        isinstance(subsample, (bool, np.bool_))
        or not isinstance(subsample, (int, np.integer))
        or not 1 <= int(subsample) <= WIND_MAX_SUBSAMPLE
    ):
        raise ValueError(
            f'subsample must be an integer in [1, {WIND_MAX_SUBSAMPLE}], got'
            f' {subsample!r}.'
        )
    if resolution_deg is not None:
        step = _try_float(resolution_deg)
        if not math.isfinite(step) or step < GRID_DEG:
            raise ValueError(
                f'resolution_deg must be a finite number >= {GRID_DEG}, got'
                f' {resolution_deg!r}.'
            )
        return step
    return WIND_BASE_STEP_DEG * int(subsample)


def _validate_wind_bbox(
    bbox: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Validate wind bbox and return ``(lo1, min_lat, lo2, max_lat)``."""
    if (
        not isinstance(bbox, Sequence)
        or isinstance(bbox, (str, bytes))
        or len(bbox) != _BBOX_LEN
    ):
        raise ValueError(f'bbox must be 4 finite numbers, got {bbox!r}.')
    min_lon, min_lat, max_lon, max_lat = (_try_float(b) for b in bbox)
    if not all(math.isfinite(b) for b in (min_lon, min_lat, max_lon, max_lat)):
        raise ValueError(f'bbox must be finite, got {bbox!r}.')
    if not (
        _LAT_MIN_DEG <= min_lat <= _LAT_MAX_DEG
        and _LAT_MIN_DEG <= max_lat <= _LAT_MAX_DEG
    ):
        raise ValueError(
            f'bbox latitudes must lie within [-90, 90] degrees: {bbox!r}.'
        )
    if min_lat >= max_lat:
        raise ValueError(f'bbox min_lat must be less than max_lat: {bbox!r}.')
    if not (
        _LON_MIN_DEG <= min_lon <= _LON_MAX_DEG
        and _LON_MIN_DEG <= max_lon <= _LON_MAX_DEG
    ):
        raise ValueError(
            f'bbox longitudes must lie within [-180, 360] degrees: {bbox!r}.'
        )
    lo1, lo2 = min_lon, max_lon
    if lo2 < lo1:
        lo2 += _LON_SPAN_MAX_DEG
    if not 0.0 < (lo2 - lo1) <= _LON_SPAN_MAX_DEG:
        raise ValueError(
            f'bbox longitude span must lie in (0, 360] degrees: {bbox!r}.'
        )
    return lo1, min_lat, lo2, max_lat


def _wind_sample_axes(
    bbox: tuple[float, float, float, float] | None,
    step_deg: float,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Build latitude and header longitude axes for a wind grid query."""
    if bbox is not None:
        lo1, la2, lo2, la1 = _validate_wind_bbox(bbox)
        ny = int(np.floor((la1 - la2) / step_deg + 0.5)) + 1
        nx = int(np.floor((lo2 - lo1) / step_deg + 0.5)) + 1
    else:
        la1, lo1 = _LAT_MAX_DEG, _LON_MIN_DEG
        ny = int(np.floor(_LAT_SPAN_DEG / step_deg)) + 1
        nx = max(1, int(np.floor(_LON_SPAN_MAX_DEG / step_deg)))
    if nx * ny > N_LAT * N_LON:
        raise ValueError(
            f'Wind grid size {nx}x{ny} exceeds native grid {N_LON}x{N_LAT}.'
        )
    lats = np.clip(
        la1 - step_deg * np.arange(ny, dtype=np.float64),
        _LAT_MIN_DEG,
        _LAT_MAX_DEG,
    )
    lons_header = lo1 + step_deg * np.arange(nx, dtype=np.float64)
    return la1, lo1, lats, lons_header


def _to_json_list(values: np.ndarray) -> list[float | None]:
    """Convert a 2D array to a flat JSON-ready list of rounded floats/None."""
    return [
        round(float(x), 2) if math.isfinite(x) else None
        for x in values.astype(np.float64).ravel().tolist()
    ]


def fetch_wind_grid(  # noqa: PLR0913, PLR0917
    arrays: Mapping[str, np.ndarray],
    stream_info: Mapping[str, Mapping[str, Any]],
    model_key: str,
    step_idx: int | None = None,
    lead_hours: float | None = None,
    resolution_deg: float | None = None,
    subsample: int = 2,
    bbox: tuple[float, float, float, float] | None = None,
    bilinear: bool = False,  # noqa: FBT001, FBT002
) -> dict[str, Any]:
    """Fetch 10 m U/V wind components on a coarse grid plus grid metadata.

    A grid vector is masked to ``None`` in both ``u`` and ``v`` whenever either
    component is non-finite.
    """
    _require_model(model_key)
    u_stream, v_stream = f'{model_key}_u10', f'{model_key}_v10'
    _, u_info = _require_stream(arrays, stream_info, u_stream)
    _, v_info = _require_stream(arrays, stream_info, v_stream)

    step_deg = _wind_grid_step_deg(resolution_deg, subsample)
    lead_h = _resolve_lead_hours(step_idx, lead_hours)
    fu = file_step_for_lead(u_info, lead_h, is_rate=False)
    fv = file_step_for_lead(v_info, lead_h, is_rate=False)
    if fu is None or fv is None:
        raise ValueError(
            f"Lead hour {lead_h}h is not stored for '{model_key}' wind (stored"
            f' leads: {u_info["lead_hours"]}).'
        )

    la1, lo1, lats, lons_header = _wind_sample_axes(bbox, step_deg)
    lons_sample = (
        (lons_header - _LON_MIN_DEG) % _LON_SPAN_MAX_DEG
    ) + _LON_MIN_DEG
    u = sample_stream_grid(
        arrays, stream_info, u_stream, fu, lats, lons_sample, bilinear=bilinear
    )
    v = sample_stream_grid(
        arrays, stream_info, v_stream, fv, lats, lons_sample, bilinear=bilinear
    )
    valid = np.isfinite(u) & np.isfinite(v)
    valid_dt = _resolve_base_time(stream_info, model_key) + datetime.timedelta(
        hours=lead_h
    )
    return {
        'header': {
            'model': model_key,
            'step_hours': lead_h,
            'valid_time': valid_dt.strftime('%Y-%m-%dT%H:%M:%SZ'),
            'nx': len(lons_header),
            'ny': len(lats),
            'lo1': float(lo1),
            'la1': float(la1),
            'dx': step_deg,
            'dy': step_deg,
            'data_source': 'archived_run',
            'missing_count': int(valid.size - np.count_nonzero(valid)),
        },
        'u': _to_json_list(np.where(valid, u, np.nan)),
        'v': _to_json_list(np.where(valid, v, np.nan)),
    }


def round_or_none(value: float | None, digits: int) -> float | None:
    """Round finite floats to ``digits`` decimals; None if missing/nonfinite."""
    if value is None or not math.isfinite(value):
        return None
    return round(float(value), digits)


def extract_point_value(  # noqa: PLR0913, PLR0917
    arrays: Mapping[str, np.ndarray],
    stream_info: Mapping[str, Mapping[str, Any]],
    model_key: str,
    var_key: str,
    lead_h: float,
    lat: float,
    lon: float,
) -> float | None:
    """Extract one nearest-cell forecast value at ``(lat, lon)``, or None."""
    suffix = _PROBE_STREAM_SUFFIX.get(var_key)
    if suffix is None:
        raise ValueError(f"Unsupported probe variable '{var_key}'")
    lead_val = _validate_lead_hours(lead_h)
    if var_key == 'accumulated_precip':
        return extract_accumulation_series(
            arrays, stream_info, model_key, lat, lon, [lead_val]
        )[0]
    arr, info = _require_stream(arrays, stream_info, f'{model_key}_{suffix}')
    rows, cols = grid_indices(
        np.array([lat], dtype=np.float64), np.array([lon], dtype=np.float64)
    )
    if suffix == 'precip':
        rate_steps = rate_file_steps(info, lead_val)
        if not rate_steps:
            return None
        values = arr[rate_steps, rows[0], cols[0]].astype(np.float64)
        value = (
            float(values[0])
            if len(rate_steps) == 1
            else float(np.dot(_rate_step_weights(info, rate_steps), values))
        )
    else:
        file_step = file_step_for_lead(info, lead_val, is_rate=False)
        if file_step is None:
            return None
        value = float(arr[file_step, rows[0], cols[0]]) + float(
            info.get('offset', 0.0)
        )
    return value if math.isfinite(value) else None


def _cumulative_totals(rates: np.ndarray, leads: Sequence[int]) -> np.ndarray:
    """Compute cumulative rain (mm) per stored lead from interval-mean rates."""
    n = len(leads)
    totals = np.empty(n, dtype=np.float64)
    domain_rate = rates[1] if n > 1 else rates[0]
    totals[0] = 0.0 if np.isfinite(domain_rate) else np.nan
    for i in range(1, n):
        totals[i] = totals[i - 1] + float(rates[i]) * float(
            leads[i] - leads[i - 1]
        )
    return totals


def _accum_series_from_column(
    rates: np.ndarray,
    leads: Sequence[int],
    lead_hours: Sequence[float],
) -> list[float | None]:
    """Evaluate validated ``lead_hours`` against one cell's precip column."""
    validated = [_validate_lead_hours(lh) for lh in lead_hours]
    if not leads or leads[0] > 0:
        return [None] * len(validated)
    totals = _cumulative_totals(rates, leads)
    return [
        None
        if lead_h > leads[-1]
        else (
            float(totals[idx])
            if math.isfinite(
                totals[
                    idx := max(
                        i for i, lead in enumerate(leads) if lead <= lead_h
                    )
                ]
            )
            else None
        )
        for lead_h in validated
    ]


def extract_accumulation_series(  # noqa: PLR0913, PLR0917
    arrays: Mapping[str, np.ndarray],
    stream_info: Mapping[str, Mapping[str, Any]],
    model_key: str,
    lat: float,
    lon: float,
    lead_hours: Sequence[float],
) -> list[float | None]:
    """Compute cumulative rain (mm) since forecast start at ``(lat, lon)``."""
    arr, info = _require_stream(arrays, stream_info, f'{model_key}_precip')
    rows, cols = grid_indices(
        np.array([lat], dtype=np.float64), np.array([lon], dtype=np.float64)
    )
    return _accum_series_from_column(
        arr[:, rows[0], cols[0]].astype(np.float64),
        info['lead_hours'],
        lead_hours,
    )


def _aligned_state_column(
    arrays: Mapping[str, np.ndarray],
    stream_info: Mapping[str, Mapping[str, Any]],
    stream_id: str,
    cell: tuple[int, int],
    lead_hours: Sequence[int],
) -> np.ndarray | None:
    """Return a float64 1D series at ``cell`` aligned to ``lead_hours``."""
    info, arr = stream_info.get(stream_id), arrays.get(stream_id)
    if not info or arr is None:
        return None
    col = arr[:, cell[0], cell[1]].astype(np.float64) + float(
        info.get('offset', 0.0)
    )
    lead_to_idx = {int(h): i for i, h in enumerate(info['lead_hours'])}
    return np.array(
        [
            col[idx] if (idx := lead_to_idx.get(lh)) is not None else np.nan
            for lh in lead_hours
        ],
        dtype=np.float64,
    )


def _rounded_series(
    values: np.ndarray | None, n_leads: int, digits: int
) -> list[float | None]:
    """Round a 1D float series to JSON-ready floats/None."""
    if values is None:
        return [None] * n_leads
    return [round_or_none(float(v), digits) for v in values]


def _point_curves_for_model(  # noqa: PLR0913
    arrays: Mapping[str, np.ndarray],
    stream_info: Mapping[str, Mapping[str, Any]],
    m_key: str,
    cell: tuple[int, int],
    lead_hours: Sequence[int],
    *,
    strict: bool,
) -> dict[str, Any]:
    """Extract all meteogram curves and metadata for one model at one cell."""
    if strict:
        _require_stream(arrays, stream_info, f'{m_key}_precip')
    data_info = get_model_data_info_from_streams(stream_info, m_key)
    n_leads = len(lead_hours)

    p_info, p_arr = (
        stream_info.get(f'{m_key}_precip'),
        arrays.get(f'{m_key}_precip'),
    )
    if p_info and p_arr is not None:
        p_col = p_arr[:, cell[0], cell[1]].astype(np.float64)
        precip_curve = [
            round_or_none(
                float(p_col[steps[0]])
                if len(steps) == 1
                else float(
                    np.dot(_rate_step_weights(p_info, steps), p_col[steps])
                ),
                2,
            )
            if (steps := rate_file_steps(p_info, lh))
            else None
            for lh in lead_hours
        ]
        accum_curve = [
            round_or_none(a, 1)
            for a in _accum_series_from_column(
                p_col, p_info['lead_hours'], lead_hours
            )
        ]
    else:
        precip_curve = [None] * n_leads
        accum_curve = [None] * n_leads

    u_vec = _aligned_state_column(
        arrays, stream_info, f'{m_key}_u10', cell, lead_hours
    )
    v_vec = _aligned_state_column(
        arrays, stream_info, f'{m_key}_v10', cell, lead_hours
    )
    if u_vec is not None and v_vec is not None:
        speeds, dirs = compute_wind_speed_and_direction(u_vec, v_vec)
        full_circle = int(_LON_SPAN_MAX_DEG)
        wind_spd = _rounded_series(speeds, n_leads, 1)
        wind_dir: list[int | None] = [
            round(float(d)) % full_circle if math.isfinite(d) else None
            for d in dirs
        ]
    else:
        wind_spd = [None] * n_leads
        wind_dir = [None] * n_leads

    return {
        'name': SUPPORTED_MODELS[m_key]['name'],
        'precip_rate_mmh': precip_curve,
        'accum_precip_mm': accum_curve,
        'temp_c': _rounded_series(
            _aligned_state_column(
                arrays, stream_info, f'{m_key}_temp', cell, lead_hours
            ),
            n_leads,
            1,
        ),
        'wind_speed_mps': wind_spd,
        'wind_direction_deg': wind_dir,
        'pressure_hpa': _rounded_series(
            _aligned_state_column(
                arrays, stream_info, f'{m_key}_mslp', cell, lead_hours
            ),
            n_leads,
            1,
        ),
        **data_info,
    }


def fetch_point_timeseries(  # noqa: PLR0913, PLR0917
    arrays: Mapping[str, np.ndarray],
    stream_info: Mapping[str, Mapping[str, Any]],
    lat: float,
    lon: float,
    models: Sequence[str] | None = None,
    strict: bool = True,  # noqa: FBT001, FBT002
) -> dict[str, Any]:
    """Fetch multi-model meteogram series at ``(lat, lon)`` on 3-hourly leads.

    Duplicate model keys in ``models`` are deduplicated preserving order.
    """
    rows, cols = grid_indices(
        np.array([lat], dtype=np.float64), np.array([lon], dtype=np.float64)
    )
    cell = (int(rows[0]), int(cols[0]))
    lead_hours = [i * STEP_HOURS for i in range(NUM_STEPS)]
    now_utc = datetime.datetime.now(datetime.UTC).replace(
        minute=0, second=0, microsecond=0
    )

    target_models = (
        list(dict.fromkeys(models))
        if models is not None
        else [m for m in SUPPORTED_MODELS if f'{m}_precip' in stream_info]
    )
    for m_key in target_models:
        _require_model(m_key)
    if not target_models or not any(
        f'{m}_precip' in stream_info for m in target_models
    ):
        raise FileNotFoundError(
            'No synced forecast models available in data directory for point'
            ' probe.'
        )

    return {
        'latitude': round(float(lat), 4),
        'longitude': round(float(lon), 4),
        'query_time_utc': now_utc.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'lead_hours': lead_hours,
        'models': {
            m_key: _point_curves_for_model(
                arrays,
                stream_info,
                m_key,
                cell,
                lead_hours,
                strict=strict,
            )
            for m_key in target_models
        },
    }


def _check_geojson_complexity(geom_type: str, coords: Sequence[Any]) -> None:
    """Enforce ring and vertex count caps on raw GeoJSON coordinates."""
    polygons = [coords] if geom_type == 'Polygon' else coords
    if len(polygons) > _MAX_GEOJSON_RINGS:
        raise ValueError(
            f'Catchment geometry has {len(polygons)} polygons, exceeding'
            f' maximum {_MAX_GEOJSON_RINGS}.'
        )
    ring_count = vertex_count = 0
    for poly_rings in polygons:
        if (
            not isinstance(poly_rings, Sequence)
            or isinstance(poly_rings, (str, bytes))
            or not poly_rings
        ):
            raise ValueError('Catchment polygon rings must be non-empty lists.')
        ring_count += len(poly_rings)
        if ring_count > _MAX_GEOJSON_RINGS:
            raise ValueError(
                f'Catchment geometry has more than {_MAX_GEOJSON_RINGS} rings.'
            )
        for ring in poly_rings:
            if (
                not isinstance(ring, Sequence)
                or isinstance(ring, (str, bytes))
                or not ring
            ):
                raise ValueError(
                    'Catchment polygon rings must contain coordinate lists.'
                )
            vertex_count += len(ring)
            if vertex_count > _MAX_GEOJSON_VERTICES:
                raise ValueError(
                    'Catchment geometry exceeds maximum'
                    f' {_MAX_GEOJSON_VERTICES} vertices.'
                )


def geojson_polygon_to_shapely(
    geometry: Mapping[str, Any],
) -> shapely.geometry.base.BaseGeometry:
    """Convert a GeoJSON Polygon/MultiPolygon mapping to a valid Shapely shape.

    RFC 7946 antimeridian-split ``MultiPolygon`` geometries are accepted: the
    180-degree longitude span limit is checked per constituent ``Polygon``.
    """
    if not isinstance(geometry, Mapping) or geometry.get('type') not in (
        'Polygon',
        'MultiPolygon',
    ):
        gtype = geometry.get('type') if isinstance(geometry, Mapping) else None
        raise ValueError(
            'Catchment geometry must be a GeoJSON Polygon or MultiPolygon, got'
            f' {gtype!r}.'
        )
    coords = geometry.get('coordinates')
    if (
        not isinstance(coords, Sequence)
        or isinstance(coords, (str, bytes))
        or not coords
    ):
        raise ValueError('Catchment geometry has no coordinates.')
    _check_geojson_complexity(str(geometry['type']), coords)

    polygon = shapely.geometry.shape(dict(geometry))
    if polygon.is_empty:
        raise ValueError('Catchment geometry is empty.')
    if not polygon.is_valid:
        raise ValueError(
            'Catchment geometry is not a valid polygon:'
            f' {shapely.validation.explain_validity(polygon)}.'
        )
    minx, miny, maxx, maxy = polygon.bounds
    if (
        not all(math.isfinite(b) for b in (minx, miny, maxx, maxy))
        or minx < _LON_MIN_DEG
        or maxx > _POLYGON_MAX_LON_DEG
        or miny < _LAT_MIN_DEG
        or maxy > _LAT_MAX_DEG
    ):
        raise ValueError(
            'Catchment geometry must use EPSG:4326 degrees within'
            f' [-180, 180] x [-90, 90]; bounds are {polygon.bounds}.'
        )
    parts = (
        polygon.geoms
        if isinstance(polygon, shapely.geometry.MultiPolygon)
        else (polygon,)
    )
    for part in parts:
        p_minx, _, p_maxx, _ = part.bounds
        if p_maxx - p_minx > _POLYGON_MAX_LON_SPAN_DEG:
            raise ValueError(
                'Catchment geometry spans more than 180 degrees of longitude;'
                ' polygons crossing the antimeridian must be split at +/-180'
                ' first.'
            )
    return polygon


@functools.lru_cache(maxsize=1)
def _zonal_weight_calculator() -> ZonalWeightCalculator:
    """Return a cached zonal weight calculator for the native 0.25 deg grid."""
    return ZonalWeightCalculator(
        GRID_LATS, GRID_LONS, cell_res_lat=GRID_DEG, cell_res_lon=GRID_DEG
    )


def _basin_cell_values(  # noqa: PLR0913, PLR0917
    arrays: Mapping[str, np.ndarray],
    stream_id: str,
    file_steps: Sequence[int],
    lat_idx: np.ndarray,
    lon_idx: np.ndarray,
    offset: float,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Return per-cell values (weighted mean over ``file_steps``) at cells."""
    stacked = np.stack(
        [
            arrays[stream_id][step][lat_idx, lon_idx].astype(np.float64)
            for step in file_steps
        ],
        axis=0,
    )
    if len(file_steps) == 1:
        return stacked[0] + offset
    if weights is None:
        return stacked.mean(axis=0) + offset
    return np.tensordot(weights, stacked, axes=([0], [0])) + offset


def _parse_catchment_feature(
    geojson_feature: Mapping[str, Any],
) -> tuple[Any, shapely.geometry.base.BaseGeometry, float, str]:
    """Validate a catchment GeoJSON Feature and compute or validate its area."""
    if not isinstance(geojson_feature, Mapping):
        raise ValueError(  # noqa: TRY004
            'Catchment feature must be a GeoJSON Feature mapping.'
        )
    raw_props = geojson_feature.get('properties')
    if raw_props is None:
        props: Mapping[str, Any] = {}
    elif isinstance(raw_props, Mapping):
        props = raw_props
    else:
        raise ValueError(
            'Catchment feature properties must be a mapping or None.'
        )

    catchment_id = props.get('catchment_id')
    if catchment_id is None or (
        isinstance(catchment_id, str) and not catchment_id.strip()
    ):
        catchment_id = geojson_feature.get('id')
    if (
        catchment_id is None
        or isinstance(catchment_id, (bool, np.bool_))
        or str(catchment_id).strip() == ''
    ):
        raise KeyError(
            "Catchment feature needs an 'id' or 'properties.catchment_id'."
        )
    polygon = geojson_polygon_to_shapely(geojson_feature.get('geometry') or {})

    raw_area = props.get('area_km2')
    if raw_area is None:
        return catchment_id, polygon, geodesic_area_km2(polygon), 'geometry'
    area_km2 = _try_float(raw_area)
    if not math.isfinite(area_km2) or area_km2 <= 0.0:
        raise ValueError(
            f'properties.area_km2 must be a positive number, got {raw_area!r}.'
        )
    return catchment_id, polygon, area_km2, 'properties'


def _basin_temp_summary(  # noqa: PLR0913, PLR0917
    arrays: Mapping[str, np.ndarray],
    stream_info: Mapping[str, Mapping[str, Any]],
    model_key: str,
    lead_h: float,
    lat_idx: np.ndarray,
    lon_idx: np.ndarray,
    weights: np.ndarray,
) -> tuple[float, float]:
    """Compute area-weighted basin temperature mean and missing fraction."""
    temp_stream = f'{model_key}_temp'
    temp_info = stream_info.get(temp_stream)
    if not temp_info or temp_stream not in arrays or not len(weights):
        return float('nan'), 1.0
    temp_step = file_step_for_lead(temp_info, lead_h, is_rate=False)
    if temp_step is None:
        return float('nan'), 1.0
    cell_temps = _basin_cell_values(
        arrays,
        temp_stream,
        [temp_step],
        lat_idx,
        lon_idx,
        float(temp_info.get('offset', 0.0)),
    )
    return weighted_mean_valid_with_coverage(cell_temps, weights)


def _catchment_centroid(
    polygon: shapely.geometry.base.BaseGeometry,
) -> tuple[float, float]:
    """Return ``(lat, lon)`` centroid, handling antimeridian-split shapes."""
    if isinstance(polygon, shapely.geometry.MultiPolygon):
        minx, _, maxx, _ = polygon.bounds
        if maxx - minx > _POLYGON_MAX_LON_SPAN_DEG:
            shifted_bounds: list[tuple[float, float]] = []
            weighted_lon = weighted_lat = total_area = 0.0
            for part in polygon.geoms:
                p_minx, _, p_maxx, _ = part.bounds
                part_centroid = part.centroid
                shift = _LON_SPAN_MAX_DEG if part_centroid.x < 0.0 else 0.0
                shifted_bounds.append((p_minx + shift, p_maxx + shift))
                area = float(part.area)
                weighted_lon += (float(part_centroid.x) + shift) * area
                weighted_lat += float(part_centroid.y) * area
                total_area += area
            shifted_span = max(b[1] for b in shifted_bounds) - min(
                b[0] for b in shifted_bounds
            )
            if total_area > 0.0 and shifted_span < (maxx - minx):
                lon = weighted_lon / total_area
                if lon > _POLYGON_MAX_LON_DEG:
                    lon -= _LON_SPAN_MAX_DEG
                return weighted_lat / total_area, lon
    centroid = polygon.centroid
    return float(centroid.y), float(centroid.x)


def fetch_catchment_summary(  # noqa: PLR0913, PLR0917
    arrays: Mapping[str, np.ndarray],
    stream_info: Mapping[str, Mapping[str, Any]],
    geojson_feature: Mapping[str, Any],
    model_key: str,
    step_idx: int | None = None,
    lead_hours: float | None = None,
) -> dict[str, Any]:
    """Compute exact area-weighted basin statistics for a catchment polygon."""
    _require_model(model_key)
    precip_stream = f'{model_key}_precip'
    _, precip_info = _require_stream(arrays, stream_info, precip_stream)
    lead_h = _resolve_lead_hours(step_idx, lead_hours)
    catchment_id, polygon, area_km2, area_source = _parse_catchment_feature(
        geojson_feature
    )

    lat_idx, lon_idx, weights = (
        _zonal_weight_calculator().compute_weights_uncached(polygon)
    )
    data_info = get_model_data_info_from_streams(stream_info, model_key)
    valid_dt = _resolve_base_time(stream_info, model_key) + datetime.timedelta(
        hours=lead_h
    )

    mean_rate = max_rate = float('nan')
    rate_missing = 1.0
    rate_steps = rate_file_steps(precip_info, lead_h)
    if rate_steps and len(weights):
        step_w = (
            _rate_step_weights(precip_info, rate_steps)
            if len(rate_steps) > 1
            else None
        )
        cell_rates = _basin_cell_values(
            arrays, precip_stream, rate_steps, lat_idx, lon_idx, 0.0, step_w
        )
        mean_rate, rate_missing = weighted_mean_valid_with_coverage(
            cell_rates, weights
        )
        if math.isfinite(mean_rate):
            max_rate = float(np.nanmax(cell_rates))

    mean_temp, temp_missing = _basin_temp_summary(
        arrays, stream_info, model_key, lead_h, lat_idx, lon_idx, weights
    )

    window_h = int(data_info['max_lead_hours'] or 0)
    accum_mean, accum_missing = float('nan'), 1.0
    accumulated = compute_accumulated_precip_grid(
        arrays, stream_info, model_key, window_h
    )
    if accumulated is not None and len(weights):
        accum_mean, accum_missing = weighted_mean_valid_with_coverage(
            accumulated[0][lat_idx, lon_idx].astype(np.float64), weights
        )

    centroid_lat, centroid_lon = _catchment_centroid(polygon)
    return {
        'catchment_id': catchment_id,
        'area_km2': round(area_km2, 1),
        'area_km2_source': area_source,
        'step_hours': lead_h,
        'valid_time_utc': valid_dt.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'basin_mean_precip_mmh': round_or_none(mean_rate, 2),
        'basin_max_precip_mmh': round_or_none(max_rate, 2),
        'basin_accumulated_10d_mm': round_or_none(accum_mean, 1),
        'basin_mean_temp_c': round_or_none(mean_temp, 1),
        'missing_area_fraction': {
            'precipitation': round(float(rate_missing), 3),
            'accumulated_precip': round(float(accum_missing), 3),
            'temperature': round(float(temp_missing), 3),
        },
        'grid_cells': len(weights),
        'centroid': {
            'latitude': round(centroid_lat, 4),
            'longitude': round(centroid_lon, 4),
        },
        'model': model_key,
        'data_source': data_info['data_source'],
        'accumulation_hours': window_h,
    }


@dataclasses.dataclass(frozen=True)
class _StreamState:
    """Immutable snapshot of one loaded run (swapped atomically on reload)."""

    handles: Mapping[str, StreamHandle]
    stream_info: Mapping[str, Mapping[str, Any]]
    arrays: Mapping[str, np.ndarray]
    signature: tuple[str, int] | None
    directory: Path | None


_EMPTY_STATE = _StreamState(
    handles=types.MappingProxyType({}),
    stream_info=types.MappingProxyType({}),
    arrays=types.MappingProxyType({}),
    signature=None,
    directory=None,
)


def _default_xarray_variables(real_vars: Sequence[str]) -> list[str]:
    """Derive default xarray variables from a model's synced real variables."""
    selected = [
        v
        for v in ('precipitation', 'temperature', 'pressure')
        if v in real_vars
    ]
    if 'wind' in real_vars:
        selected.extend(('wind_u', 'wind_v'))
    return selected


def _extract_xarray_cube(
    arrays: Mapping[str, np.ndarray],
    stream_info: Mapping[str, Mapping[str, Any]],
    model_key: str,
    var_key: str,
    leads_h: Sequence[int],
) -> np.ndarray:
    """Extract a ``(lead_time, N_LAT, N_LON)`` float32 cube directly."""
    if var_key == 'accumulated_precip':
        cube = np.full((len(leads_h), N_LAT, N_LON), np.nan, dtype=np.float32)
        for i, lead in enumerate(leads_h):
            res = compute_accumulated_precip_grid(
                arrays, stream_info, model_key, lead
            )
            if res is not None:
                cube[i] = res[0]
        return cube

    arr, s_info = _require_stream(
        arrays, stream_info, f'{model_key}_{_PROBE_STREAM_SUFFIX[var_key]}'
    )
    offset = float(s_info.get('offset', 0.0))
    stored_leads = [int(h) for h in s_info['lead_hours']]
    if stored_leads == list(leads_h):
        cube = arr.astype(np.float32, copy=True)
        if offset:
            cube += np.float32(offset)
        return cube

    cube = np.full((len(leads_h), N_LAT, N_LON), np.nan, dtype=np.float32)
    lead_to_idx = {h: i for i, h in enumerate(stored_leads)}
    for i, lead in enumerate(leads_h):
        idx = lead_to_idx.get(int(lead))
        if idx is not None:
            cube[i] = arr[idx]
    if offset:
        cube += np.float32(offset)
    return cube


def streams_to_xarray(
    arrays: Mapping[str, np.ndarray],
    stream_info: Mapping[str, Mapping[str, Any]],
    model_key: str,
    variables: Sequence[str] | None = None,
) -> xr.Dataset:
    """Convert stored planes to an ``xarray.Dataset`` with CF metadata.

    Reads stored binary planes directly (without viewer lead-0 substitution)
    and stores ``valid_time`` as tz-naive UTC ``datetime64[ns]`` so the
    dataset serializes cleanly with ``Dataset.to_netcdf()``.
    """
    _require_model(model_key)
    info = get_model_data_info_from_streams(stream_info, model_key)
    if info['data_source'] == 'unavailable' or not info['stored_lead_hours']:
        raise FileNotFoundError(f"Model '{model_key}' has no synced data.")

    selected_vars = (
        _default_xarray_variables(info['real_variables'])
        if variables is None
        else list(variables)
    )
    for var_key in selected_vars:
        if var_key not in _XARRAY_VAR_META:
            raise ValueError(f"Unsupported xarray variable '{var_key}'.")

    init_time = info['init_time']
    if not init_time:
        raise ValueError(
            f"No run init time is recorded for '{model_key}'; valid times"
            ' cannot be computed.'
        )
    leads_h: list[int] = list(info['stored_lead_hours'])
    ds_vars = {
        var_key: (
            ['lead_time', 'latitude', 'longitude'],
            _extract_xarray_cube(
                arrays, stream_info, model_key, var_key, leads_h
            ),
            dict(_XARRAY_VAR_META[var_key]),
        )
        for var_key in selected_vars
    }

    init_utc_naive = pd.Timestamp(_parse_init_time(init_time)).tz_localize(None)
    lead_time = pd.to_timedelta(leads_h, unit='h')
    valid_time = (init_utc_naive + lead_time).to_numpy(dtype='datetime64[ns]')
    init_attr = (
        init_time.isoformat()
        if hasattr(init_time, 'isoformat')
        else str(init_time)
    )
    coord_data = {
        'lead_time': (['lead_time'], lead_time),
        'valid_time': (['lead_time'], valid_time),
        'latitude': (['latitude'], GRID_LATS),
        'longitude': (['longitude'], GRID_LONS),
    }
    return xr.Dataset(
        data_vars=ds_vars,
        coords={
            name: (*spec, dict(_XARRAY_COORD_ATTRS[name]))
            for name, spec in coord_data.items()
        },
        attrs={'init_time': init_attr},
    )


class WeatherDataFetcher:
    """Backend weather data fetcher for synced gridded NWP forecast runs.

    Requires an explicit ``data_dir`` and reads only binary planes written by
    ``frontend.weather_fetcher.sync``. ``reload_if_changed()`` swaps in newer
    runs atomically; call ``close()`` (or use as a context manager) when done.
    A closed fetcher cannot be reloaded.

    Attributes:
        data_dir: Resolved root directory containing synced forecast runs and
            ``sync_status.json``.
    """

    def __init__(self, data_dir: str | Path):
        """Initialize the fetcher and memory-map the active run streams."""
        self.data_dir: Path = require_data_dir(data_dir)
        self._lock = threading.RLock()
        self._closed = False
        self._state: _StreamState = _EMPTY_STATE
        self._load_streams()

    def __enter__(self) -> Self:
        """Enter the context manager and return this fetcher."""
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Close idle memory maps upon leaving the context manager."""
        del exc_info
        self.close()

    @property
    def handles(self) -> Mapping[str, StreamHandle]:
        """Read-only view of memory-map handles of the loaded run."""
        return self._state.handles

    @property
    def stream_info(self) -> Mapping[str, Mapping[str, Any]]:
        """Read-only view of stream metadata of the loaded run."""
        return self._state.stream_info

    @property
    def arrays(self) -> Mapping[str, np.ndarray]:
        """Read-only view of ``(step, lat, lon)`` float16 arrays."""
        return self._state.arrays

    def snapshot(
        self,
    ) -> tuple[Mapping[str, np.ndarray], Mapping[str, Mapping[str, Any]]]:
        """Return a consistent read-only ``(arrays, stream_info)`` pair."""
        state = self._state
        return state.arrays, state.stream_info

    def _resolve_active_dir(self) -> Path:
        active = current_run_dir(self.data_dir)
        return active if active is not None else self.data_dir

    def _compute_signature(self, target_dir: Path) -> tuple[str, int] | None:
        if not target_dir.exists():
            return None
        resolved = target_dir.resolve()
        meta_file = resolved / RUN_METADATA_FILE
        mtime = meta_file.stat().st_mtime_ns if meta_file.exists() else 0
        return (str(resolved), mtime)

    def _swap_state(self, new_state: _StreamState) -> _StreamState:
        with self._lock:
            old = self._state
            self._state = new_state
            return old

    def _retire_state(self, state: _StreamState) -> int:
        files = [info['file'] for info in state.stream_info.values()]
        handles = state.handles
        del state
        _evict_accum_grid_cache(files)
        return close_unreferenced_mmaps(handles)

    def close(self) -> None:
        """Release the loaded run and mark this fetcher closed."""
        with self._lock:
            self._closed = True
            self._retire_state(self._swap_state(_EMPTY_STATE))

    def _load_streams(self) -> None:
        with self._lock:
            target_dir = self._resolve_active_dir()
            handles, infos, arrays = scan_streams(target_dir)
            new_state = _StreamState(
                handles=types.MappingProxyType(handles),
                stream_info=types.MappingProxyType(
                    {k: types.MappingProxyType(v) for k, v in infos.items()}
                ),
                arrays=types.MappingProxyType(arrays),
                signature=self._compute_signature(target_dir),
                directory=(
                    target_dir.resolve() if target_dir.exists() else None
                ),
            )
            del handles, infos, arrays
            self._retire_state(self._swap_state(new_state))

    def reload_if_changed(self) -> bool:
        """Reload streams if a newer run was swapped into ``data_dir``."""
        with self._lock:
            if self._closed:
                raise RuntimeError(
                    'WeatherDataFetcher is closed and cannot be reloaded.'
                )
            target_dir = self._resolve_active_dir()
            if self._compute_signature(target_dir) == self._state.signature:
                return False
            self._load_streams()
            return True

    def list_available_runs(self) -> list[dict[str, Any]]:
        """List all available synced forecast runs in ``data_dir``."""
        return list_available_runs(self.data_dir)

    def get_model_info(self, model_key: str) -> dict[str, Any]:
        """Return metadata and availability status for ``model_key``."""
        return get_model_data_info_from_streams(self.stream_info, model_key)

    def get_all_models_info(self) -> list[dict[str, Any]]:
        """Return metadata and availability status for all supported models."""
        _, stream_info = self.snapshot()
        return [
            {**info, **get_model_data_info_from_streams(stream_info, key)}
            for key, info in SUPPORTED_MODELS.items()
        ]

    def get_sync_status(self) -> dict[str, Any]:
        """Return sync status from ``<data_dir>/sync_status.json``."""
        try:
            raw_status = read_sync_status(self.data_dir)
        except (ValueError, OSError) as exc:
            logger.warning(
                'Ignoring unreadable sync status in %s: %s', self.data_dir, exc
            )
            raw_status = {}
        status = dict(raw_status) if isinstance(raw_status, Mapping) else {}
        found = bool(status)
        loaded_dir = self._state.directory
        result: dict[str, Any] = {
            'last_check_utc': None,
            'last_success_utc': None,
            'last_result': 'never',
            'message': 'No synchronization has run yet.',
            'check_interval_minutes': None,
            'models': {},
            'errors': {},
            'updated_models': [],
            'source': None,
            'sources': {},
        }
        if found:
            result.update(status)
        result['sync_status_found'] = found
        result['auto_update'] = False
        result['data_dir'] = str(loaded_dir) if loaded_dir else None
        return result

    def fetch_forecast_grid(  # noqa: PLR0913, PLR0917
        self,
        model_key: str,
        var_key: str,
        step_idx: int | None = None,
        lead_hours: float | None = None,
        lats: np.ndarray | None = None,
        lons: np.ndarray | None = None,
        bilinear: bool = False,  # noqa: FBT001, FBT002
    ) -> np.ndarray | None:
        """Fetch a 2D forecast grid for ``(model_key, var_key, step_idx)``."""
        arrays, info = self.snapshot()
        return fetch_forecast_grid(
            arrays,
            info,
            model_key,
            var_key,
            step_idx,
            lead_hours,
            lats,
            lons,
            bilinear,
        )

    def fetch_wind_grid(  # noqa: PLR0913, PLR0917
        self,
        model_key: str,
        step_idx: int | None = None,
        lead_hours: float | None = None,
        resolution_deg: float | None = None,
        subsample: int = 2,
        bbox: tuple[float, float, float, float] | None = None,
        bilinear: bool = False,  # noqa: FBT001, FBT002
    ) -> dict[str, Any]:
        """Fetch coarse 10 m U/V wind component arrays and grid metadata."""
        arrays, info = self.snapshot()
        return fetch_wind_grid(
            arrays,
            info,
            model_key,
            step_idx,
            lead_hours,
            resolution_deg,
            subsample,
            bbox,
            bilinear,
        )

    def to_xarray(
        self,
        model_key: str,
        variables: Sequence[str] | None = None,
    ) -> xr.Dataset:
        """Convert stored planes to an ``xarray.Dataset`` with CF metadata."""
        arrays, info = self.snapshot()
        return streams_to_xarray(arrays, info, model_key, variables)

    def fetch_point_timeseries(
        self,
        lat: float,
        lon: float,
        models: Sequence[str] | None = None,
        strict: bool = True,  # noqa: FBT001, FBT002
    ) -> dict[str, Any]:
        """Fetch multi-model meteogram time series at ``(lat, lon)``."""
        arrays, info = self.snapshot()
        return fetch_point_timeseries(arrays, info, lat, lon, models, strict)

    def fetch_catchment_summary(
        self,
        geojson_feature: Mapping[str, Any],
        model_key: str,
        step_idx: int | None = None,
        lead_hours: float | None = None,
    ) -> dict[str, Any]:
        """Compute area-weighted catchment precipitation/temperature stats."""
        arrays, info = self.snapshot()
        return fetch_catchment_summary(
            arrays, info, geojson_feature, model_key, step_idx, lead_hours
        )
