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
"""WebMercator XYZ PNG raster tile and full-world animation frame renderer."""

from __future__ import annotations

import collections
import functools
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from frontend.weather_fetcher.config import (
    NUM_STEPS,
    STEP_HOURS,
    STREAM_SUFFIX,
    SUPPORTED_MODELS,
    SUPPORTED_VARIABLES,
)
from frontend.weather_fetcher.fetcher import (
    fetch_forecast_grid,
    file_step_for_lead,
    get_model_data_info_from_streams,
    rate_file_steps,
)
from frontend.weather_viewer.colormaps import (
    _is_strict_int,
    colorize_indexed,
    colorize_rgba,
    encode_indexed_png,
    encode_rgba_png,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

TILE_VERSION: str = '3'
FRAME_SIZE: int = 1440
FRAME_VERSION: str = '1'
MERCATOR_MAX_LAT: float = 85.0511287798
MAX_ZOOM: int = 22
DEFAULT_TILE_SIZE: int = 256
MAX_TILE_SIZE: int = 512
FRAME_VARIABLES: tuple[str, ...] = (
    'precipitation',
    'accumulated_precip',
    'temperature',
    'pressure',
)

_FRAME_CACHE: collections.OrderedDict[tuple[Any, ...], bytes] = (
    collections.OrderedDict()
)
_FRAME_CACHE_LIMIT_BYTES: int = 384 << 20
_FRAME_CACHE_BYTES: int = 0
_FRAME_CACHE_GENERATION: int = 0
_FRAME_LOCK = threading.Lock()


def _validate_tile_coords(
    z: int, x: int, y: int, tile_size: int = DEFAULT_TILE_SIZE
) -> None:
    """Validate Web Mercator tile coordinates and pixel dimensions."""
    for name, val in (('z', z), ('x', x), ('y', y)):
        if not _is_strict_int(val):
            raise ValueError(f'Tile coordinate {name} must be int; got {val!r}')
    if not (0 <= z <= MAX_ZOOM):
        raise ValueError(f'Tile zoom z must be in [0, {MAX_ZOOM}]; got {z}')
    n_tiles = 1 << z
    if not (0 <= x < n_tiles) or not (0 <= y < n_tiles):
        raise ValueError(
            f'Tile ({z}, {x}, {y}) out of range for z={z} (0..{n_tiles - 1})'
        )
    if not _is_strict_int(tile_size) or not (1 <= tile_size <= MAX_TILE_SIZE):
        raise ValueError(
            f'tile_size must be an int in [1, {MAX_TILE_SIZE}];'
            f' got {tile_size!r}'
        )


def _validate_step_idx(step_idx: int, *, strict: bool) -> int | None:
    """Validate a 3-hourly viewer step index without silent clamping.

    Raises:
        ValueError: If ``step_idx`` is not a non-negative int, or if
          ``strict=True`` and ``step_idx >= NUM_STEPS``.

    Returns:
        Validated step index, or ``None`` when ``strict=False`` and
        ``step_idx >= NUM_STEPS``.
    """
    if not _is_strict_int(step_idx) or step_idx < 0:
        raise ValueError(
            f'step_idx must be a non-negative int; got {step_idx!r}'
        )
    if step_idx >= NUM_STEPS:
        if strict:
            raise ValueError(
                f'step_idx must be in [0, {NUM_STEPS - 1}]; got {step_idx}'
            )
        return None
    return step_idx


def _mercator_grid(
    z: int, x: int, y: int, size: int
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Mercator pixel-centre latitudes and longitudes."""
    n = float(1 << z)
    frac = (np.arange(size, dtype=np.float64) + 0.5) / float(size)
    lons = (x + frac) / n * 360.0 - 180.0
    lats = np.degrees(np.arctan(np.sinh(np.pi * (1.0 - 2.0 * (y + frac) / n))))
    return lats, lons


def clear_frame_cache() -> None:
    """Clear the in-memory rendered animation frame cache."""
    global _FRAME_CACHE_BYTES, _FRAME_CACHE_GENERATION  # noqa: PLW0603
    with _FRAME_LOCK:
        _FRAME_CACHE.clear()
        _FRAME_CACHE_BYTES = 0
        _FRAME_CACHE_GENERATION += 1


def evict_frame_cache_for_files(files: Iterable[str]) -> int:
    """Evict cached animation frames backed by any stream path in ``files``."""
    global _FRAME_CACHE_BYTES, _FRAME_CACHE_GENERATION  # noqa: PLW0603
    retired = {str(path) for path in files if path}
    if not retired:
        return 0
    removed = 0
    with _FRAME_LOCK:
        for key in [k for k in _FRAME_CACHE if k[0] in retired]:
            png = _FRAME_CACHE.pop(key)
            _FRAME_CACHE_BYTES -= len(png)
            removed += 1
        _FRAME_CACHE_GENERATION += 1
    return removed


def tile_coordinates(
    z: int, x: int, y: int, tile_size: int = DEFAULT_TILE_SIZE
) -> tuple[np.ndarray, np.ndarray]:
    """Return latitudes (rows) and longitudes (columns) of a Mercator tile."""
    _validate_tile_coords(z, x, y, tile_size)
    return _mercator_grid(z, x, y, tile_size)


@functools.cache
def frame_coordinates() -> tuple[np.ndarray, np.ndarray]:
    """Return latitudes (rows) and longitudes (columns) of a world frame."""
    lats, lons = _mercator_grid(0, 0, 0, FRAME_SIZE)
    lats.flags.writeable = False
    lons.flags.writeable = False
    return lats, lons


@functools.cache
def transparent_tile() -> bytes:
    """Return a cached 256x256 fully transparent RGBA PNG tile."""
    return encode_rgba_png(
        np.zeros((DEFAULT_TILE_SIZE, DEFAULT_TILE_SIZE, 4), np.uint8)
    )


@functools.cache
def empty_frame() -> bytes:
    """Return a cached 1x1 transparent indexed PNG frame."""
    return encode_indexed_png(
        np.zeros((1, 1), np.uint8), np.zeros((1, 4), np.uint8)
    )


def _step_signature(
    info: Mapping[str, Any], var_key: str, suffix: str, lead_h: int
) -> tuple[tuple[Any, ...], float] | None:
    """Compute ``(signature_tuple, natural_lead_hours)`` for a loaded stream."""
    leads = info.get('lead_hours') or ()
    if not leads:
        return None
    result: tuple[tuple[Any, ...], float] | None = None
    if var_key == 'accumulated_precip':
        if leads[0] == 0 and 0 <= lead_h <= leads[-1]:
            k = max(i for i, lead in enumerate(leads) if lead <= lead_h)
            result = (('accumulated', k), float(leads[k]))
    elif suffix == 'precip':
        rate_steps = rate_file_steps(info, lead_h)
        if rate_steps:
            result = (('rate', *rate_steps), float(leads[rate_steps[-1]]))
    else:
        file_step = file_step_for_lead(info, lead_h, is_rate=False)
        if file_step is not None:
            result = (('plane', file_step), float(leads[file_step]))
    return result


def _frame_signature_from_streams(
    stream_info: Mapping[str, Mapping[str, Any]],
    model_key: str,
    var_key: str,
    step: int,
    *,
    strict: bool = True,
) -> tuple[tuple[Any, ...], float] | None:
    """Return ``(signature_tuple, natural_lead_hours)`` for a viewer step."""
    suffix = STREAM_SUFFIX.get(var_key)
    if suffix is None:
        return None
    stream_id = f'{model_key}_{suffix}'
    info = stream_info.get(stream_id)
    if not info:
        if strict:
            msg = f"Weather stream '{stream_id}' not found in synced data."
            raise FileNotFoundError(msg)
        return None
    return _step_signature(info, var_key, suffix, step * STEP_HOURS)


def _frame_index_payload(  # noqa: PLR0913
    *,
    model_key: str,
    var_key: str,
    init_time: str | None,
    data_source: str,
    max_step: int,
    step_frames: list[int | None],
    frame_steps: list[int],
) -> dict[str, Any]:
    """Build the standardized response dict for ``compute_frame_index``."""
    return {
        'model': model_key,
        'variable': var_key,
        'init_time': init_time,
        'data_source': data_source,
        'frame_version': FRAME_VERSION,
        'tile_version': TILE_VERSION,
        'projection': 'EPSG:3857',
        'width': FRAME_SIZE,
        'height': FRAME_SIZE,
        'bounds': [[-MERCATOR_MAX_LAT, -180.0], [MERCATOR_MAX_LAT, 180.0]],
        'step_hours': STEP_HOURS,
        'max_step': max_step,
        'step_frames': step_frames,
        'frame_steps': frame_steps,
    }


def compute_frame_index(
    stream_info: Mapping[str, Mapping[str, Any]],
    model_key: str,
    var_key: str,
    *,
    strict: bool = True,
) -> dict[str, Any]:
    """Compute the frame deduplication index for animation frames."""
    if model_key not in SUPPORTED_MODELS:
        msg = f"Unknown weather model '{model_key}'"
        raise ValueError(msg)
    if var_key not in FRAME_VARIABLES:
        msg = f"Layer '{var_key}' has no animation frames"
        raise ValueError(msg)

    non_empty_streams = {
        sid: info for sid, info in stream_info.items() if info.get('lead_hours')
    }
    data_info = get_model_data_info_from_streams(non_empty_streams, model_key)
    if not data_info['real_variables']:
        if strict:
            msg = f"No synced forecast run found for model '{model_key}'."
            raise FileNotFoundError(msg)
        return _frame_index_payload(
            model_key=model_key,
            var_key=var_key,
            init_time=None,
            data_source='unavailable',
            max_step=0,
            step_frames=[None] * NUM_STEPS,
            frame_steps=[],
        )

    max_step = min(
        NUM_STEPS - 1, int(data_info['max_lead_hours'] // STEP_HOURS)
    )
    sigs = [
        _frame_signature_from_streams(
            non_empty_streams, model_key, var_key, s, strict=strict
        )
        if s <= max_step
        else None
        for s in range(NUM_STEPS)
    ]
    groups: dict[tuple[Any, ...], list[int]] = {}
    natural: dict[tuple[Any, ...], float] = {}
    for s, sig in enumerate(sigs):
        if sig is not None:
            groups.setdefault(sig[0], []).append(s)
            natural[sig[0]] = sig[1]
    rep_of: dict[tuple[Any, ...], int] = {}
    for key, steps in groups.items():
        exact = [s for s in steps if s * STEP_HOURS == natural[key]]
        rep_of[key] = exact[0] if exact else steps[0]
    step_frames = [None if sig is None else rep_of[sig[0]] for sig in sigs]
    return _frame_index_payload(
        model_key=model_key,
        var_key=var_key,
        init_time=data_info['init_time'],
        data_source=(
            'archived_run'
            if var_key in data_info['real_variables']
            else 'unavailable'
        ),
        max_step=max_step,
        step_frames=step_frames,
        frame_steps=sorted(set(rep_of.values())),
    )


def evaluate_tile_field(  # noqa: PLR0913, PLR0917
    arrays: Mapping[str, np.ndarray],
    stream_info: Mapping[str, Mapping[str, Any]],
    model_key: str,
    var_key: str,
    step_idx: int,
    lats: np.ndarray,
    lons: np.ndarray,
    *,
    bilinear: bool = False,
    strict: bool = True,
) -> np.ndarray | None:
    """Evaluate physical field values on `(lats, lons)` from synced streams."""
    if model_key not in SUPPORTED_MODELS:
        raise ValueError(f"Unknown weather model '{model_key}'")
    if var_key not in SUPPORTED_VARIABLES:
        msg = f"Unsupported weather variable '{var_key}'."
        raise ValueError(msg)
    suffix = STREAM_SUFFIX.get(var_key)
    if suffix is None:
        if strict:
            msg = f"Unsupported scalar forecast grid variable '{var_key}'."
            raise ValueError(msg)
        return None
    stream_id = f'{model_key}_{suffix}'
    if not strict and (stream_id not in stream_info or stream_id not in arrays):
        return None
    return fetch_forecast_grid(
        arrays,
        stream_info,
        model_key=model_key,
        var_key=var_key,
        step_idx=step_idx,
        lats=lats,
        lons=lons,
        bilinear=bilinear,
    )


def render_raster_tile(  # noqa: PLR0913, PLR0917
    arrays: Mapping[str, np.ndarray],
    stream_info: Mapping[str, Mapping[str, Any]],
    model_key: str,
    var_key: str,
    step_idx: int,
    z: int,
    x: int,
    y: int,
    *,
    bilinear: bool = True,
    strict: bool = True,
) -> bytes:
    """Render a 256x256 Web Mercator PNG tile from synced model streams."""
    if model_key not in SUPPORTED_MODELS:
        raise ValueError(f"Unknown weather model '{model_key}'")
    if var_key not in SUPPORTED_VARIABLES:
        msg = f"Unsupported weather variable '{var_key}'."
        raise ValueError(msg)
    if strict and var_key not in STREAM_SUFFIX:
        msg = f"Unsupported scalar forecast grid variable '{var_key}'."
        raise ValueError(msg)
    lats, lons = tile_coordinates(z, x, y)
    step = _validate_step_idx(step_idx, strict=strict)
    if step is None:
        return transparent_tile()
    values = evaluate_tile_field(
        arrays,
        stream_info,
        model_key,
        var_key,
        step,
        lats,
        lons,
        bilinear=bilinear,
        strict=strict,
    )
    if values is None:
        return transparent_tile()
    rgba = colorize_rgba(var_key, values)
    rgba[np.abs(lats) > MERCATOR_MAX_LAT] = 0
    return encode_rgba_png(rgba)


def _stream_file_stamp(
    info: Mapping[str, Any], stream_file: str
) -> tuple[int, int]:
    """Return ``(mtime_ns, ino)`` from stream metadata or stat on disk."""
    recorded_mtime = info.get('mtime_ns')
    recorded_ino = info.get('ino')
    if recorded_mtime is not None and recorded_ino is not None:
        return int(recorded_mtime), int(recorded_ino)
    disk_mtime = 0
    disk_ino = 0
    if stream_file:
        try:
            st = Path(stream_file).stat()
            disk_mtime = st.st_mtime_ns
            disk_ino = st.st_ino
        except OSError:
            pass
    mtime_ns = int(recorded_mtime) if recorded_mtime is not None else disk_mtime
    ino = int(recorded_ino) if recorded_ino is not None else disk_ino
    return mtime_ns, ino


def render_weather_frame(  # noqa: PLR0913
    arrays: Mapping[str, np.ndarray],
    stream_info: Mapping[str, Mapping[str, Any]],
    model_key: str,
    var_key: str,
    step_idx: int,
    *,
    strict: bool = True,
) -> bytes:
    """Render a whole-world indexed PNG animation frame for one viewer step."""
    global _FRAME_CACHE_BYTES  # noqa: PLW0603
    step = _validate_step_idx(step_idx, strict=strict)
    index = compute_frame_index(stream_info, model_key, var_key, strict=strict)
    if step is None:
        return empty_frame()
    rep = index['step_frames'][step]
    if rep is None:
        return empty_frame()

    suffix = STREAM_SUFFIX.get(var_key, '')
    stream_id = f'{model_key}_{suffix}'
    info = stream_info.get(stream_id) or {}
    stream_file = str(info.get('file') or '')
    key: tuple[Any, ...] | None = None
    generation = -1
    if stream_file:
        mtime_ns, ino = _stream_file_stamp(info, stream_file)
        leads = tuple(info.get('lead_hours') or ())
        arr = arrays.get(stream_id)
        n_steps = int(
            info.get('n_steps') or (arr.shape[0] if arr is not None else 0)
        )
        key = (
            stream_file,
            mtime_ns,
            ino,
            n_steps,
            leads,
            model_key,
            var_key,
            rep,
            index['init_time'],
        )
        with _FRAME_LOCK:
            generation = _FRAME_CACHE_GENERATION
            cached = _FRAME_CACHE.get(key)
            if cached is not None:
                _FRAME_CACHE.move_to_end(key)
                return cached

    lats, lons = frame_coordinates()
    values = evaluate_tile_field(
        arrays,
        stream_info,
        model_key,
        var_key,
        rep,
        lats,
        lons,
        bilinear=False,
        strict=strict,
    )
    if values is None:
        return empty_frame()

    png = encode_indexed_png(*colorize_indexed(var_key, values))
    if key is not None:
        with _FRAME_LOCK:
            if (
                generation == _FRAME_CACHE_GENERATION
                and key not in _FRAME_CACHE
            ):
                _FRAME_CACHE[key] = png
                _FRAME_CACHE_BYTES += len(png)
                while (
                    _FRAME_CACHE_BYTES > _FRAME_CACHE_LIMIT_BYTES
                    and len(_FRAME_CACHE) > 1
                ):
                    _, old = _FRAME_CACHE.popitem(last=False)
                    _FRAME_CACHE_BYTES -= len(old)
    return png
