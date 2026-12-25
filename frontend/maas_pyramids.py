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

"""Frontend MaaS river-network map pyramids, UI constants, and click resolver.

Holds the web-viewer presentation constants (labels, severity colors, LOD
tables) and slippy-map `.npz` pyramid builders/extractors inside `frontend/`,
while delegating core snapping and provider APIs to `openhydronet.maas`.
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
import zipfile
import zlib
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
import pyogrio
import shapely
import xarray as xr

from frontend._safety import (
    assert_no_symlink_components,
    is_link_or_junction,
    open_nofollow_regular_fd,
    validate_safe_directory,
)
from openhydronet.maas.config import (
    GLOFAS_NLAT,
    GLOFAS_NLON,
    GLOFAS_RES_DEG,
    MAX_LAT,
    MAX_LON,
    MIN_LAT,
    MIN_LON,
    PROVIDERS,
    normalize_requested_models,
    parse_finite_float,
)
from openhydronet.maas.networks import (
    as_linkno,
    glofas_cell_center,
    is_geoglows_river_id,
)
from openhydronet.utils.file_paths import atomic_write_path
from openhydronet.utils.locks import NETCDF_LOCK

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path
    from typing import BinaryIO

    from shapely.geometry.base import BaseGeometry

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# UI Display Constants (Labels, Severity Mappings & Exceedance Palette)
# ---------------------------------------------------------------------------
MODELS: tuple[str, ...] = PROVIDERS

MAAS_MODEL_NAMES: Mapping[str, str] = MappingProxyType(
    {
        'floodhub': 'Google FloodHub',
        'glofas': 'Copernicus GloFAS v4',
        'geoglows': 'GEOGLOWS ECMWF v2',
    }
)

NETWORK_LABELS: Mapping[str, str] = MappingProxyType(
    {
        'floodhub': 'HydroSHEDS HydroRIVERS reaches',
        'glofas': 'GloFAS v4 LISFLOOD 0.05° river grid',
        'geoglows': 'GEOGLOWS v2 TDX-Hydro streams',
    }
)

FH_SEVERITY_LABELS: Mapping[str, str] = MappingProxyType(
    {
        'NO_FLOODING': 'Normal (FloodHub official)',
        'WARNING': 'Warning level (FloodHub official)',
        'DANGER': 'Danger level (FloodHub official)',
        'EXTREME_DANGER': 'Extreme danger (FloodHub official)',
    }
)

FH_SEVERITY_TO_RISK: Mapping[str, str] = MappingProxyType(
    {
        'NO_FLOODING': 'NORMAL',
        'WARNING': 'WARNING',
        'DANGER': 'SEVERE',
        'EXTREME_DANGER': 'EXTREME',
    }
)

EXCEEDANCE_CLASSES: tuple[Mapping[str, Any], ...] = tuple(
    MappingProxyType(
        {
            'rank': rank,
            'label': label,
            'risk_level': risk_level,
            'return_period': return_period,
            'color': color,
        }
    )
    for rank, label, risk_level, return_period, color in (
        (0, 'Normal', 'NORMAL', '< 2-yr', '#1e8e3e'),
        (1, '2-Yr Warning', 'WARNING', '≥ 2-yr', '#f9ab00'),
        (2, '5-Yr Severe', 'SEVERE', '≥ 5-yr', '#e8710a'),
        (3, '20-Yr+ Extreme', 'EXTREME', '≥ 20-yr', '#d93025'),
        (4, '100-Yr+ Extreme', 'EXTREME', '≥ 100-yr', '#a50e0e'),
    )
)

UNASSESSED_COLOR: str = '#80868b'
RISK_RANK: Mapping[str, int] = MappingProxyType(
    {
        'UNKNOWN': -1,
        'NORMAL': 0,
        'WARNING': 1,
        'SEVERE': 2,
        'EXTREME': 3,
    }
)

# ---------------------------------------------------------------------------
# Zoom-Stratified Level-of-Detail (LOD) Pyramid Tables
# ---------------------------------------------------------------------------
GLOFAS_LOD: tuple[tuple[int, float, float], ...] = (
    (3, 25000, 0.08),
    (4, 15000, 0.04),
    (5, 10000, 0.02),
    (6, 5000, 0.01),
    (7, 2500, 0.005),
    (8, 1000, 0.0),
    (9, 500, 0.0),
    (10, 250, 0.0),
    (99, 100, 0.0),
)

GEOGLOWS_LOD: tuple[tuple[int, float, float], ...] = (
    (3, 25000, 0.08),
    (4, 15000, 0.04),
    (5, 10000, 0.02),
    (6, 5000, 0.01),
    (7, 2500, 0.005),
    (8, 1000, 0.002),
    (9, 500, 0.001),
    (10, 250, 0.0),
    (99, 100, 0.0),
)

FLOODHUB_LOD: tuple[tuple[int, int], ...] = (
    (4, 9),
    (5, 8),
    (6, 7),
    (7, 6),
    (8, 5),
    (9, 3),
    (10, 2),
    (99, 1),
)

FLOODHUB_PYRAMID_LOD: tuple[tuple[int, float, float], ...] = GEOGLOWS_LOD

CACHE_VERSION: int = 1
GLOFAS_MIN_AREA_KM2: float = 100.0
MAX_EXTRACTED_FEATURES: int = 10_000

# PCRaster LDD keypad codes (7 8 9 / 4 5 6 / 1 2 3; 5 = pit) as row/col steps.
LDD_DROW = np.array([0, 1, 1, 1, 0, 0, 0, -1, -1, -1], dtype=np.int64)
LDD_DCOL = np.array([0, -1, 0, 1, -1, 0, 1, -1, 0, 1], dtype=np.int64)
LDD_DROW.setflags(write=False)
LDD_DCOL.setflags(write=False)

_COORD0_TOL: float = 1e-4
_LDD_MIN_CODE: int = 1
_LDD_PIT_CODE: int = 5
_LDD_MAX_CODE: int = 9
_BASE_MIN_AREA_KM2: float = 100.0
_COARSE_DOWN_AREA_KM2: float = 5000.0
_FINE_KEEP_AREA_KM2: float = 500.0
_MIN_POLYLINE_VERTICES: int = 2
_MAX_ZOOM: int = 22
_MAX_PYRAMID_LEVELS: int = 32
_KM_PER_DEG: float = 111.2
_HALF_CIRCLE_DEG: float = 180.0
_FULL_CIRCLE_DEG: float = 360.0
_GEOM_LINESTRING: int = 1
_GEOM_MULTILINESTRING: int = 5
_GEOM_COLLECTION: int = 7

_REQUIRED_LEVEL_KEYS: frozenset[str] = frozenset(
    {'coords', 'offsets', 'bbox', 'amin', 'amax'}
)
_REQUIRED_LUT_KEYS: frozenset[str] = frozenset(
    {'hyriv_id', 'hybas_l12', 'has_forecast'}
)
_REQUIRED_GEOGLOWS_ATTR_KEYS: frozenset[str] = frozenset(
    {'linkno', 'area_km2', 'ds_linkno'}
)
_MODEL_CANONICAL_SUBDIR: Mapping[str, str] = MappingProxyType(
    {
        'glofas': 'glofas_v4',
        'geoglows': 'geoglows_v2',
        'floodhub': 'floodhub',
    }
)
_CORRUPT_ARCHIVE_ERRORS = (
    OSError,
    ValueError,
    EOFError,
    KeyError,
    TypeError,
    zipfile.BadZipFile,
    zlib.error,
)

_PYRAMID_CACHE_LOCK = threading.Lock()
_PYRAMID_LOAD_CACHE: dict[
    str, tuple[tuple[int, int, int], str, dict[str, Any]]
] = {}


def clear_pyramid_load_cache() -> None:
    """Clear the thread-safe in-memory cache of loaded `.npz` pyramids."""
    with _PYRAMID_CACHE_LOCK:
        _PYRAMID_LOAD_CACHE.clear()


def validate_model(model: object) -> str:
    """Validate that `model` is a canonical MaaS provider name.

    Args:
        model: Candidate model identifier.

    Returns:
        Canonical provider string (`'floodhub'`, `'glofas'`, or `'geoglows'`).

    Raises:
        ValueError: If `model` is not a recognized MaaS provider.
    """
    if not isinstance(model, str) or model not in PROVIDERS:
        raise ValueError(
            f'Unknown MaaS model {model!r}; expected one of {PROVIDERS}.'
        )
    return model


def validate_zoom(zoom: object) -> int:
    """Validate that `zoom` is a strict integer in `[0, 22]`.

    Args:
        zoom: Candidate slippy-map zoom level.

    Returns:
        Validated integer zoom level.

    Raises:
        ValueError: If `zoom` is not a strict `int` in `[0, 22]`.
    """
    if (
        isinstance(zoom, (bool, np.bool_))
        or not isinstance(zoom, int)
        or not (0 <= zoom <= _MAX_ZOOM)
    ):
        raise ValueError(
            f'zoom must be an int in [0, {_MAX_ZOOM}]; got {zoom!r}.'
        )
    return zoom


def normalize_bboxes(
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
) -> tuple[tuple[float, float, float, float], ...]:
    """Validate bbox and split across ±180° for antimeridian/unwrapped spans.

    Args:
        min_lon: Western bounding-box longitude in degrees.
        min_lat: Southern bounding-box latitude in degrees (`[-90, 90]`).
        max_lon: Eastern bounding-box longitude in degrees.
        max_lat: Northern bounding-box latitude in degrees (`[-90, 90]`).

    Returns:
        One or two normalized `(min_lon, min_lat, max_lon, max_lat)` tuples.

    Raises:
        ValueError: If coordinates are bools, non-finite, or out of range.
    """
    coords = (min_lon, min_lat, max_lon, max_lat)
    if any(isinstance(v, (bool, np.bool_)) for v in coords):
        raise ValueError('Bounding box coordinates must be numeric, not bool.')
    try:
        lon0, lat0, lon1, lat1 = (float(v) for v in coords)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'Invalid bounding box: {coords!r}.') from exc
    if not all(math.isfinite(v) for v in (lon0, lat0, lon1, lat1)):
        raise ValueError(f'Bounding box must be finite; got {coords!r}.')
    if lat0 < MIN_LAT or lat1 > MAX_LAT or lat0 > lat1:
        raise ValueError(
            f'Invalid latitude bounds [{lat0}, {lat1}]; expected [-90, 90].'
        )
    if lon0 > lon1:
        if MIN_LON <= lon0 <= MAX_LON and MIN_LON <= lon1 <= MAX_LON:
            return (
                (lon0, lat0, MAX_LON, lat1),
                (MIN_LON, lat0, lon1, lat1),
            )
        raise ValueError(f'Invalid longitude bounds [{lon0}, {lon1}].')
    if (lon1 - lon0) >= _FULL_CIRCLE_DEG:
        return ((MIN_LON, lat0, MAX_LON, lat1),)

    w_min = ((lon0 + MAX_LON) % _FULL_CIRCLE_DEG) - MAX_LON
    w_max = ((lon1 + MAX_LON) % _FULL_CIRCLE_DEG) - MAX_LON
    if w_max == MIN_LON and lon1 > lon0:
        w_max = MAX_LON
    if w_min > w_max:
        return (
            (w_min, lat0, MAX_LON, lat1),
            (MIN_LON, lat0, w_max, lat1),
        )
    return ((w_min, lat0, w_max, lat1),)


def bbox_overlap_mask(
    boxes_arr: np.ndarray,
    sub_bboxes: Sequence[tuple[float, float, float, float]],
) -> np.ndarray:
    """Return boolean mask of `(N, 4)` bboxes overlapping any box in query."""
    in_view = np.zeros(len(boxes_arr), dtype=bool)
    for x0, y0, x1, y1 in sub_bboxes:
        in_view |= (
            (boxes_arr[:, 2] >= x0)
            & (boxes_arr[:, 0] <= x1)
            & (boxes_arr[:, 3] >= y0)
            & (boxes_arr[:, 1] <= y1)
        )
    return in_view


def validate_regular_file(path: Path, *, label: str) -> Path:
    """Validate no symlink components and verify `path` is a regular file.

    Args:
        path: Local file path to check.
        label: Context label for error messages.

    Returns:
        Resolved `Path` after verifying it is a non-symlink regular file.

    Raises:
        FileNotFoundError: If `path` does not exist.
        ValueError: If `path` traverses a symlink or is a FIFO/non-regular file.
    """
    resolved = assert_no_symlink_components(path, label=label)
    fd = -1
    try:
        fd = open_nofollow_regular_fd(resolved)
    finally:
        if fd >= 0:
            os.close(fd)
    return resolved


def lod_for_zoom(
    table: Sequence[tuple[Any, ...]],
    zoom: int,
) -> tuple[Any, ...]:
    """Return the first level-of-detail row matching `zoom <= row[0]`.

    Args:
        table: Ordered LOD rows whose first element is the maximum zoom.
        zoom: Slippy-map zoom level as an integer in `[0, 22]`.

    Returns:
        Matching LOD tuple from `table`.

    Raises:
        ValueError: If `zoom` is not a strict `int` in `[0, 22]` or no row in
            `table` covers `zoom`.
    """
    validate_zoom(zoom)
    for row in table:
        if zoom <= row[0]:
            return row
    raise ValueError(f'No LOD row in table covers zoom={zoom}.')


def pyramid_signature(table: Sequence[tuple[Any, ...]]) -> str:
    """Return a versioned cache signature string for a level-of-detail table.

    Args:
        table: LOD rows of `(max_zoom, min_area_km2, simplify_tol_deg)`.

    Returns:
        Versioned signature identifying the pyramid schema.
    """
    return f'v{CACHE_VERSION}:' + ';'.join(
        f'{r[1]}/{r[2]}' for r in table if r[2] is not None
    )


def index_of_sorted(
    sorted_arr: np.ndarray,
    values: np.ndarray,
) -> np.ndarray:
    """Return index of each key in ascending `sorted_arr`, or `-1`.

    Args:
        sorted_arr: 1-D NumPy array sorted in non-decreasing order.
        values: 1-D NumPy array of lookup values.

    Returns:
        1-D `int64` array of matching indices in `sorted_arr`, with `-1` where
        a key is absent.
    """
    n_sorted = len(sorted_arr)
    if n_sorted == 0 or len(values) == 0:
        return np.full(len(values), -1, dtype=np.int64)
    pos = np.minimum(np.searchsorted(sorted_arr, values), n_sorted - 1)
    return np.where(sorted_arr[pos] == values, pos, -1).astype(np.int64)


def _normalize_lon(lon: float) -> float:
    """Wrap a finite longitude into `[-180.0, 180.0]`."""
    if MIN_LON <= lon <= MAX_LON:
        return lon
    wrapped = ((lon + _HALF_CIRCLE_DEG) % _FULL_CIRCLE_DEG) - _HALF_CIRCLE_DEG
    return MAX_LON if wrapped == MIN_LON and lon > 0.0 else wrapped


def glofas_cell_polygon(
    lat: float,
    lon: float,
    res: float = GLOFAS_RES_DEG,
) -> dict[str, Any]:
    """Build a GeoJSON Polygon Feature for the GloFAS v4 LISFLOOD grid cell.

    Args:
        lat: Probe latitude in degrees (`[-90, 90]`).
        lon: Probe longitude in degrees.
        res: Grid cell resolution in degrees (default `0.05`).

    Returns:
        GeoJSON `Feature` dictionary describing the enclosing grid cell.

    Raises:
        ValueError: If `lat`, `lon`, or `res` are invalid or non-finite.
    """
    cell_lat, cell_lon = glofas_cell_center(lat, lon, res)
    half = res / 2.0
    box_coords = [
        [round(cell_lon - half, 5), round(cell_lat - half, 5)],
        [round(cell_lon + half, 5), round(cell_lat - half, 5)],
        [round(cell_lon + half, 5), round(cell_lat + half, 5)],
        [round(cell_lon - half, 5), round(cell_lat + half, 5)],
        [round(cell_lon - half, 5), round(cell_lat - half, 5)],
    ]
    area_km2 = round(
        (res * _KM_PER_DEG)
        * (res * _KM_PER_DEG * math.cos(math.radians(cell_lat))),
        1,
    )
    return {
        'type': 'Feature',
        'geometry': {
            'type': 'Polygon',
            'coordinates': [box_coords],
        },
        'properties': {
            'fabric': 'glofas_cell',
            'fabric_name': 'Copernicus GloFAS 0.05° River Cell',
            'model': 'LISFLOOD Routing Grid',
            'cell_center_lat': round(cell_lat, 4),
            'cell_center_lon': round(cell_lon, 4),
            'area_km2': area_km2,
            'resolution': '0.05° (~5 km)',
            'bbox': {
                'min_lon': round(cell_lon - half, 5),
                'min_lat': round(cell_lat - half, 5),
                'max_lon': round(cell_lon + half, 5),
                'max_lat': round(cell_lat + half, 5),
            },
        },
    }


def _split_chains(
    down: np.ndarray,
    keep: np.ndarray,
    *,
    include_end: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split the kept part of a river tree into chains running downstream."""
    d = np.where(keep, down, -1)
    linked = d >= 0
    d[linked] = np.where(keep[d[linked]], d[linked], -1)
    indeg = np.bincount(d[d >= 0], minlength=len(d))
    heads = np.flatnonzero(keep & (indeg != 1))
    dl, il = d.tolist(), indeg.tolist()
    nodes: list[int] = []
    own: list[bool] = []
    offsets = [0]
    min_len = 2 if include_end else 1
    for h in heads.tolist():
        seq = [h]
        c = h
        extra_end = False
        while len(seq) <= len(dl):
            nxt = dl[c]
            if nxt < 0:
                break
            if il[nxt] != 1:
                if include_end:
                    seq.append(nxt)
                    extra_end = True
                break
            seq.append(nxt)
            c = nxt
        if len(seq) >= min_len:
            nodes.extend(seq)
            own.extend([True] * (len(seq) - 1))
            own.append(not extra_end)
            offsets.append(len(nodes))
    return (
        np.asarray(nodes, dtype=np.int64),
        np.asarray(offsets, dtype=np.int64),
        np.asarray(own, dtype=bool),
    )


def _gather_ranges(starts: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Concatenated index ranges `[starts[i], starts[i] + lengths[i])`."""
    total = int(lengths.sum())
    if not total:
        return np.zeros(0, dtype=np.int64)
    shift = np.repeat(
        starts - np.concatenate([[0], np.cumsum(lengths)[:-1]]),
        lengths,
    )
    return shift + np.arange(total, dtype=np.int64)


def _empty_level(
    extra: Mapping[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Build an empty pyramid level dict preserving `extra` dtypes."""
    out: dict[str, np.ndarray] = {
        'coords': np.zeros((0, 2), dtype=np.float32),
        'offsets': np.zeros(1, dtype=np.int64),
        'bbox': np.zeros((0, 4), dtype=np.float32),
        'amin': np.zeros(0, dtype=np.float32),
        'amax': np.zeros(0, dtype=np.float32),
    }
    for k, v in extra.items():
        out[k] = v[:0]
    return out


def _pack_level(  # noqa: PLR0913, PLR0917
    xy: np.ndarray,
    line_of_vertex: np.ndarray,
    n_lines: int,
    amin: np.ndarray,
    amax: np.ndarray,
    tol: float,
    **extra: np.ndarray,
) -> dict[str, np.ndarray]:
    """Build CSR polylines with bounding boxes and area ranges."""
    if n_lines <= 0 or len(xy) == 0:
        return _empty_level(extra)

    vcounts = np.bincount(line_of_vertex, minlength=n_lines)
    valid_lines = vcounts >= _MIN_POLYLINE_VERTICES
    if not valid_lines.any():
        return _empty_level(extra)
    if not valid_lines.all():
        n_valid = int(valid_lines.sum())
        remap = np.full(n_lines, -1, dtype=np.int64)
        remap[valid_lines] = np.arange(n_valid, dtype=np.int64)
        keep_v = valid_lines[line_of_vertex]
        xy = xy[keep_v]
        line_of_vertex = remap[line_of_vertex[keep_v]]
        n_lines = n_valid
        amin = amin[valid_lines]
        amax = amax[valid_lines]
        extra = {k: v[valid_lines] for k, v in extra.items()}

    lines = shapely.linestrings(xy, indices=line_of_vertex)
    if tol and tol > 0:
        lines = shapely.simplify(lines, tol, preserve_topology=False)
    coords, idx = shapely.get_coordinates(lines, return_index=True)
    counts = np.bincount(idx, minlength=n_lines)
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    starts = offsets[:-1]
    ok = counts > 0
    bbox = np.zeros((n_lines, 4), dtype=np.float32)
    if ok.any():
        s = starts[ok]
        bbox[ok, 0] = np.minimum.reduceat(coords[:, 0], s)
        bbox[ok, 1] = np.minimum.reduceat(coords[:, 1], s)
        bbox[ok, 2] = np.maximum.reduceat(coords[:, 0], s)
        bbox[ok, 3] = np.maximum.reduceat(coords[:, 1], s)
    bbox[~ok] = np.nan
    out: dict[str, np.ndarray] = {
        'coords': coords.astype(np.float32),
        'offsets': offsets,
        'bbox': bbox,
        'amin': amin.astype(np.float32),
        'amax': amax.astype(np.float32),
    }
    out.update(extra)
    return out


def _point_levels(
    node_xy: np.ndarray,
    node_area: np.ndarray,
    down: np.ndarray,
    table: Sequence[tuple[Any, ...]],
) -> list[dict[str, np.ndarray]]:
    """Build zoom-stratified levels for point-based river networks."""
    levels = []
    for _, min_area, tol in table:
        nodes, offsets, own = _split_chains(
            down, node_area >= min_area, include_end=True
        )
        n = len(offsets) - 1
        counts = np.diff(offsets)
        a = np.where(own, node_area[nodes], np.nan)
        levels.append(
            _pack_level(
                node_xy[nodes],
                np.repeat(np.arange(n, dtype=np.int64), counts),
                n,
                np.fmin.reduceat(a, offsets[:-1]) if n else a[:0],
                np.fmax.reduceat(a, offsets[:-1]) if n else a[:0],
                float(tol or 0.0),
            )
        )
    return levels


def save_network_pyramid(
    path: Path,
    levels: Sequence[Mapping[str, np.ndarray]],
    signature: str,
    **extra: np.ndarray,
) -> None:
    """Atomically save a multi-level river network pyramid to an `.npz` file.

    Args:
        path: Destination `.npz` path (parent must be a safe non-system dir).
        levels: Sequence of per-level array mappings.
        signature: Versioned LOD signature written into the archive.
        **extra: Additional top-level arrays persisted alongside level arrays.

    Raises:
        ValueError: If `path` or `path.parent` traverses a symlink or targets
            an unsafe/system directory.
    """
    validate_safe_directory(path.parent, label='pyramid output directory')
    resolved = assert_no_symlink_components(path, label='pyramid path')
    arrays: dict[str, np.ndarray] = {}
    for i, lvl in enumerate(levels):
        for k, v in lvl.items():
            arrays[f'L{i}_{k}'] = v
    with (
        atomic_write_path(resolved, suffix='.npz') as tmp_path,
        tmp_path.open('wb') as fh,
    ):
        np.savez(
            fh,
            signature=np.array(signature),
            n_levels=np.array(len(levels)),
            **arrays,
            **extra,
        )


def _parse_level_count(
    z: np.lib.npyio.NpzFile,
    path: Path,
    signature: str,
) -> int | None:
    """Validate signature and scalar `n_levels` in `[1, 32]`, or return None."""
    if 'signature' not in z.files or 'n_levels' not in z.files:
        logger.warning(
            'Pyramid archive %s missing signature or n_levels.', path
        )
        return None
    if str(z['signature']) != signature:
        return None
    raw_n = z['n_levels']
    if raw_n.ndim != 0 or isinstance(
        raw_n.item(), (bool, np.bool_, float, str, bytes)
    ):
        logger.warning('Invalid n_levels scalar in %s', path)
        return None
    n = int(raw_n.item())
    if not (1 <= n <= _MAX_PYRAMID_LEVELS):
        logger.warning(
            'Pyramid archive %s has out-of-range n_levels=%d.', path, n
        )
        return None
    return n


def _extract_pyramid_levels(
    z: np.lib.npyio.NpzFile,
    path: Path,
    signature: str,
) -> dict[str, Any] | None:
    """Validate metadata and unpack level arrays from an open `NpzFile`."""
    n = _parse_level_count(z, path, signature)
    if n is None:
        return None
    levels: list[dict[str, np.ndarray]] = [{} for _ in range(n)]
    out: dict[str, Any] = {'levels': levels}
    for k in z.files:
        if k in ('signature', 'n_levels'):
            continue
        if k.startswith('L') and '_' in k:
            prefix, subkey = k.split('_', 1)
            if prefix[1:].isascii() and prefix[1:].isdigit():
                idx = int(prefix[1:])
                if 0 <= idx < n:
                    levels[idx][subkey] = z[k]
                    continue
        out[k] = z[k]
    for i, lvl in enumerate(levels):
        if missing := _REQUIRED_LEVEL_KEYS - lvl.keys():
            logger.warning(
                'Pyramid archive %s level %d missing required arrays: %s',
                path,
                i,
                sorted(missing),
            )
            return None
    return out


def _load_npz_from_stream[T](
    fh: BinaryIO,
    *,
    path: Path,
    label: str,
    extractor: Callable[[np.lib.npyio.NpzFile], T | None],
) -> T | None:
    """Load an `.npz` stream with `allow_pickle=False` and corrupt recovery."""
    try:
        loaded = np.load(fh, allow_pickle=False)
    except _CORRUPT_ARCHIVE_ERRORS as exc:
        logger.warning('Failed to read %s %s: %s', label, path, exc)
        return None
    if not isinstance(loaded, np.lib.npyio.NpzFile):
        close_fn = getattr(loaded, 'close', None)
        if callable(close_fn):
            close_fn()
        logger.warning('Expected .npz %s, got non-NPZ file: %s', label, path)
        return None
    try:
        with loaded as z:
            return extractor(z)
    except _CORRUPT_ARCHIVE_ERRORS as exc:
        logger.warning('Corrupt %s %s: %s', label, path, exc)
        return None


def _load_npz_safe[T](
    path: Path,
    *,
    label: str,
    extractor: Callable[[np.lib.npyio.NpzFile], T | None],
    missing_ok: bool = True,
) -> T | None:
    """Open `path` without following symlinks/FIFOs and extract `.npz` data."""
    resolved = assert_no_symlink_components(path, label=label)
    fd = -1
    try:
        fd = open_nofollow_regular_fd(resolved)
    except FileNotFoundError:
        if missing_ok:
            return None
        raise
    try:
        with os.fdopen(fd, 'rb') as fh:
            fd = -1
            return _load_npz_from_stream(
                fh, path=resolved, label=label, extractor=extractor
            )
    finally:
        if fd >= 0:
            os.close(fd)


def load_floodhub_lut_arrays(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Safely load and sort `(hyriv_id, hybas_l12, has_forecast)` arrays.

    Rejects symlinks, FIFOs, and non-regular files with `ValueError`. Returns
    `None` with a warning when `path` is missing, corrupt, non-NPZ, or has
    invalid keys or array shapes.

    Args:
        path: Path to `hydrorivers_floodhub_v1.npz`.

    Returns:
        Sorted `(hyriv_id, hybas_l12, has_forecast)` tuple, or `None`.

    Raises:
        ValueError: If `path` traverses a symlink or is a non-regular file.
    """

    def _extract(
        z: np.lib.npyio.NpzFile,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        if missing := _REQUIRED_LUT_KEYS - set(z.files):
            logger.warning(
                'FloodHub LUT %s missing required keys: %s',
                path,
                sorted(missing),
            )
            return None
        hyriv_id = z['hyriv_id'].astype(np.int32)
        hybas_l12 = z['hybas_l12'].astype(np.int64)
        has_fc = z['has_forecast'].astype(np.bool_)
        if (
            hyriv_id.ndim != 1
            or hybas_l12.ndim != 1
            or has_fc.ndim != 1
            or not (len(hyriv_id) == len(hybas_l12) == len(has_fc))
        ):
            logger.warning('FloodHub LUT %s has mismatched array shapes.', path)
            return None
        if hyriv_id.size > 1 and bool(np.any(hyriv_id[1:] < hyriv_id[:-1])):
            order = np.argsort(hyriv_id)
            hyriv_id, hybas_l12, has_fc = (
                hyriv_id[order],
                hybas_l12[order],
                has_fc[order],
            )
        return hyriv_id, hybas_l12, has_fc

    return _load_npz_safe(
        path, label='FloodHub LUT', extractor=_extract, missing_ok=True
    )


def load_network_pyramid(
    path: Path,
    signature: str,
) -> dict[str, Any] | None:
    """Load a cached river network pyramid if `path` matches `signature`.

    Validates path safety (rejecting symlinks/non-regular files), uses a
    thread-safe cache keyed by resolved path and `(mtime_ns, size, ino)` so
    updated files automatically evict stale entries, and degrades gracefully
    to `None` with a warning on corrupt or incomplete archives.

    Args:
        path: Path to the `.npz` pyramid archive.
        signature: Expected LOD signature string.

    Returns:
        Loaded pyramid dict containing `'levels'` and extra arrays, or `None`
        if missing, mismatched, or corrupt.

    Raises:
        ValueError: If `path` traverses a symlink or is not a regular file.
    """
    resolved = assert_no_symlink_components(path, label='pyramid path')
    cache_key = str(resolved)
    fd = -1
    try:
        fd = open_nofollow_regular_fd(resolved)
    except FileNotFoundError:
        with _PYRAMID_CACHE_LOCK:
            _PYRAMID_LOAD_CACHE.pop(cache_key, None)
        return None

    try:
        st = os.fstat(fd)
        stamp = (st.st_mtime_ns, st.st_size, st.st_ino)
        with _PYRAMID_CACHE_LOCK:
            cached = _PYRAMID_LOAD_CACHE.get(cache_key)
            if (
                cached is not None
                and cached[0] == stamp
                and cached[1] == signature
            ):
                return cached[2]

        def _extract(z: np.lib.npyio.NpzFile) -> dict[str, Any] | None:
            return _extract_pyramid_levels(z, resolved, signature)

        with os.fdopen(fd, 'rb') as fh:
            fd = -1
            out = _load_npz_from_stream(
                fh, path=resolved, label='pyramid archive', extractor=_extract
            )
    finally:
        if fd >= 0:
            os.close(fd)

    if out is None:
        with _PYRAMID_CACHE_LOCK:
            _PYRAMID_LOAD_CACHE.pop(cache_key, None)
        return None
    with _PYRAMID_CACHE_LOCK:
        _PYRAMID_LOAD_CACHE[cache_key] = (stamp, signature, out)
    return out


def _validate_glofas_coords(
    lat_arr: np.ndarray,
    lon_arr: np.ndarray | None,
    up_path: Path,
) -> None:
    """Validate non-empty, finite, monotonic GloFAS raster coordinates."""
    if (
        lat_arr.ndim != 1
        or lat_arr.size != GLOFAS_NLAT
        or not np.all(np.isfinite(lat_arr))
    ):
        raise ValueError(
            f'Invalid GloFAS latitude coordinates in {up_path}: '
            f'shape={lat_arr.shape}'
        )
    if lat_arr.size > 1 and not bool(np.all(np.diff(lat_arr) < 0)):
        raise ValueError(
            f'GloFAS latitude coordinates in {up_path} must be strictly '
            'decreasing.'
        )
    expected_lat0 = MAX_LAT - GLOFAS_RES_DEG / 2.0
    if abs(float(lat_arr[0]) - expected_lat0) > _COORD0_TOL:
        raise ValueError(
            f'Unexpected GloFAS first latitude {float(lat_arr[0])} '
            f'(expected {expected_lat0}).'
        )
    if lon_arr is not None:
        if (
            lon_arr.ndim != 1
            or lon_arr.size != GLOFAS_NLON
            or not np.all(np.isfinite(lon_arr))
        ):
            raise ValueError(
                f'Invalid GloFAS longitude coordinates in {up_path}: '
                f'shape={lon_arr.shape}'
            )
        if lon_arr.size > 1 and not bool(np.all(np.diff(lon_arr) > 0)):
            raise ValueError(
                f'GloFAS longitude coordinates in {up_path} must be strictly '
                'increasing.'
            )
        expected_lon0 = MIN_LON + GLOFAS_RES_DEG / 2.0
        if abs(float(lon_arr[0]) - expected_lon0) > _COORD0_TOL:
            raise ValueError(
                f'Unexpected GloFAS first longitude {float(lon_arr[0])} '
                f'(expected {expected_lon0}).'
            )


def _read_glofas_rasters(glofas_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read JRC GloFAS v4 `upArea_repaired.nc` and `ldd_repaired.nc` rasters."""
    up_path = validate_regular_file(
        glofas_dir / 'upArea_repaired.nc',
        label='GloFAS upstream area raster',
    )
    ldd_path = validate_regular_file(
        glofas_dir / 'ldd_repaired.nc',
        label='GloFAS LDD raster',
    )
    with NETCDF_LOCK:
        with xr.open_dataset(up_path) as ds:
            if 'Band1' not in ds or 'lat' not in ds:
                raise KeyError(
                    f"Expected 'Band1' and 'lat' in {up_path}, "
                    f'got {list(ds.variables)}'
                )
            up = ds['Band1'].to_numpy()
            lat_arr = ds['lat'].to_numpy()
            lon_arr = ds['lon'].to_numpy() if 'lon' in ds else None
        with xr.open_dataset(ldd_path) as ds:
            if 'Band1' not in ds:
                raise KeyError(
                    f"Expected 'Band1' in {ldd_path}, got {list(ds.variables)}"
                )
            ldd = ds['Band1'].to_numpy()
            ldd_lat = ds['lat'].to_numpy() if 'lat' in ds else None
            ldd_lon = ds['lon'].to_numpy() if 'lon' in ds else None

    expected_shape = (GLOFAS_NLAT, GLOFAS_NLON)
    if up.shape != expected_shape:
        raise ValueError(
            f'Unexpected GloFAS upstream area grid {up.shape}; '
            f'expected {expected_shape}.'
        )
    if ldd.shape != expected_shape:
        raise ValueError(
            f'Unexpected GloFAS LDD grid {ldd.shape}; '
            f'expected {expected_shape}.'
        )
    _validate_glofas_coords(lat_arr, lon_arr, up_path)
    if ldd_lat is not None:
        _validate_glofas_coords(ldd_lat, ldd_lon, ldd_path)

    up_km2 = np.where(np.isfinite(up), up / 1e6, 0.0).astype(np.float32)
    ldd_arr = np.where(np.isfinite(ldd), ldd, 0).astype(np.int64)
    return up_km2, ldd_arr


def _step(
    rows: np.ndarray,
    cols: np.ndarray,
    ldd: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One step down the PCRaster drain directions; invalid/off-grid are cut."""
    nlat, nlon = ldd.shape
    code = ldd[rows, cols]
    valid_code = (
        (code >= _LDD_MIN_CODE)
        & (code <= _LDD_MAX_CODE)
        & (code != _LDD_PIT_CODE)
    )
    safe_code = np.where(valid_code, code, 0)
    r2 = rows + LDD_DROW[safe_code]
    c2 = cols + LDD_DCOL[safe_code]
    ok = valid_code & (r2 >= 0) & (r2 < nlat) & (c2 >= 0) & (c2 < nlon)
    return np.where(ok, r2, 0), np.where(ok, c2, 0), ok


def _cell_xy(
    rows: np.ndarray,
    cols: np.ndarray,
    res: float = GLOFAS_RES_DEG,
) -> np.ndarray:
    """Convert `(rows, cols)` indices to `(lon, lat)` cell-center coords."""
    return np.stack(
        [MIN_LON + (cols + 0.5) * res, MAX_LAT - (rows + 0.5) * res],
        axis=1,
    )


def _extract_single_line(geom: BaseGeometry) -> shapely.LineString | None:
    """Reduce a MultiLineString or GeometryCollection to its longest line."""
    g = (
        shapely.line_merge(geom)
        if geom.geom_type == 'MultiLineString'
        else geom
    )
    if g.geom_type == 'LineString':
        return (
            g
            if (not g.is_empty and len(g.coords) >= _MIN_POLYLINE_VERTICES)
            else None
        )
    if g.geom_type in ('MultiLineString', 'GeometryCollection'):
        lines = [
            part
            for part in g.geoms
            if part.geom_type == 'LineString'
            and not part.is_empty
            and len(part.coords) >= _MIN_POLYLINE_VERTICES
        ]
        if lines:
            return max(lines, key=lambda part: part.length)
    return None


def _trim_antimeridian_line(
    geom: shapely.LineString,
) -> shapely.LineString | None:
    """Keep the longest finite contiguous segment without `|dlon| > 180°`."""
    xy = shapely.get_coordinates(geom)
    if len(xy) < _MIN_POLYLINE_VERTICES or not np.all(np.isfinite(xy)):
        return None
    jumps = np.flatnonzero(np.abs(np.diff(xy[:, 0])) > _HALF_CIRCLE_DEG)
    if not jumps.size:
        return geom
    cuts = np.concatenate(([0], jumps + 1, [len(xy)]))
    seg_lens = np.diff(cuts)
    best = int(np.argmax(seg_lens))
    if seg_lens[best] < _MIN_POLYLINE_VERTICES:
        return None
    return shapely.linestrings(xy[cuts[best] : cuts[best + 1]])


def _trim_invalid_reach_coords(
    out: np.ndarray,
    has_geom: np.ndarray,
) -> None:
    """Drop <2-vertex reaches and trim non-finite/antimeridian jumps."""
    valid_idx = np.flatnonzero(has_geom)
    if not valid_idx.size:
        return
    too_short = (
        shapely.get_num_coordinates(out[valid_idx]) < _MIN_POLYLINE_VERTICES
    )
    if too_short.any():
        has_geom[valid_idx[too_short]] = False
        valid_idx = np.flatnonzero(has_geom)
        if not valid_idx.size:
            return

    coords, vidx = shapely.get_coordinates(out[valid_idx], return_index=True)
    bad_local: set[int] = set()
    nonfinite = ~np.all(np.isfinite(coords), axis=1)
    if nonfinite.any():
        bad_local.update(np.unique(vidx[nonfinite]).tolist())
    if len(coords) > 1:
        same_geom = vidx[:-1] == vidx[1:]
        jump = same_geom & (np.abs(np.diff(coords[:, 0])) > _HALF_CIRCLE_DEG)
        if jump.any():
            bad_local.update(np.unique(vidx[:-1][jump]).tolist())
    for local_i in bad_local:
        global_i = int(valid_idx[local_i])
        trimmed = _trim_antimeridian_line(out[global_i])
        if trimmed is None:
            has_geom[global_i] = False
        else:
            out[global_i] = trimmed


def _normalize_reach_geoms(
    geoms: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate reach geometries, reducing multi-part and wrapping lines."""
    if not len(geoms):
        return np.empty(0, dtype=object), np.zeros(0, dtype=bool)
    out = np.array(geoms, dtype=object, copy=True)
    has_geom = np.array(
        [g is not None and not g.is_empty for g in out], dtype=bool
    )
    if not has_geom.any():
        return out, has_geom

    present = np.flatnonzero(has_geom)
    type_ids = shapely.get_type_id(out[present])
    non_line = (
        (type_ids != _GEOM_LINESTRING)
        & (type_ids != _GEOM_MULTILINESTRING)
        & (type_ids != _GEOM_COLLECTION)
    )
    if non_line.any():
        has_geom[present[non_line]] = False
    multi_mask = (type_ids == _GEOM_MULTILINESTRING) | (
        type_ids == _GEOM_COLLECTION
    )
    for idx in present[multi_mask].tolist():
        reduced = _extract_single_line(out[idx])
        if reduced is None:
            has_geom[idx] = False
        else:
            out[idx] = reduced

    _trim_invalid_reach_coords(out, has_geom)
    return out, has_geom


def _wrapped_point_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return equirectangular `(dlon, dlat)` distance with wrapped longitude."""
    dlon = (
        (a[:, 0] - b[:, 0] + _HALF_CIRCLE_DEG) % _FULL_CIRCLE_DEG
    ) - _HALF_CIRCLE_DEG
    return np.hypot(dlon, a[:, 1] - b[:, 1])


def _orient_reach_vertices(
    geoms: np.ndarray,
    down: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    int,
]:
    """Extract, orient downstream, and antimeridian-cut reach polylines.

    Returns `(coords, vcount, voff, first, last, mid, down_cut, n_flipped)`.
    Two-vertex reaches compute their midpoint as `(first + last) / 2`.
    """
    n = len(geoms)
    if n == 0:
        empty_xy = np.zeros((0, 2), dtype=np.float64)
        return (
            empty_xy,
            np.zeros(0, dtype=np.int64),
            np.zeros(1, dtype=np.int64),
            empty_xy,
            empty_xy,
            empty_xy,
            np.zeros(0, dtype=np.int64),
            0,
        )

    coords, vidx = shapely.get_coordinates(geoms, return_index=True)
    vcount = np.bincount(vidx, minlength=n).astype(np.int64)
    voff = np.concatenate([[0], np.cumsum(vcount)]).astype(np.int64)
    first = coords[voff[:-1]]
    last = coords[voff[1:] - 1]
    has_down = down >= 0
    ds = down[has_down]

    def _gap(p: np.ndarray) -> np.ndarray:
        return np.minimum(
            _wrapped_point_dist(p, first[ds]),
            _wrapped_point_dist(p, last[ds]),
        )

    reversed_ = np.zeros(n, dtype=bool)
    if has_down.any():
        reversed_[has_down] = _gap(first[has_down]) + 1e-9 < _gap(
            last[has_down]
        )
        for i in np.flatnonzero(reversed_).tolist():
            coords[voff[i] : voff[i + 1]] = coords[voff[i] : voff[i + 1]][::-1]

    first = coords[voff[:-1]]
    last = coords[voff[1:] - 1]
    down_cut = down.copy()
    if has_down.any():
        jump = np.abs(last[has_down, 0] - first[ds, 0]) > _HALF_CIRCLE_DEG
        if jump.any():
            down_cut[np.flatnonzero(has_down)[jump]] = -1

    mid = coords[(voff[:-1] + voff[1:] - 1) // 2].copy()
    two_v = vcount == _MIN_POLYLINE_VERTICES
    if two_v.any():
        mid[two_v] = 0.5 * (first[two_v] + last[two_v])
    return (
        coords,
        vcount,
        voff,
        first,
        last,
        mid,
        down_cut,
        int(reversed_.sum()),
    )


def _pack_chain_level(  # noqa: PLR0913
    coords: np.ndarray,
    vcount: np.ndarray,
    voff: np.ndarray,
    area: np.ndarray,
    down: np.ndarray,
    *,
    keep: np.ndarray,
    tol: float,
    extra_fn: Callable[[np.ndarray, np.ndarray, int], dict[str, np.ndarray]],
) -> dict[str, np.ndarray]:
    """Chain reaches at one LOD and pack simplified CSR polylines."""
    nodes, offsets, _ = _split_chains(down, keep, include_end=False)
    n = len(offsets) - 1
    lengths = vcount[nodes]
    vertex = _gather_ranges(voff[nodes], lengths)
    line_of_vertex = np.repeat(
        np.repeat(np.arange(n, dtype=np.int64), np.diff(offsets)),
        lengths,
    )
    a = area[nodes]
    amin = np.minimum.reduceat(a, offsets[:-1]) if n else a[:0]
    amax = np.maximum.reduceat(a, offsets[:-1]) if n else a[:0]
    return _pack_level(
        coords[vertex],
        line_of_vertex,
        n,
        amin,
        amax,
        float(tol or 0.0),
        **extra_fn(nodes, offsets, n),
    )


def build_glofas_pyramid(
    glofas_dir: Path,
) -> dict[str, Any]:
    """Build the GloFAS 0.05° zoom-stratified river pyramid from rasters.

    Args:
        glofas_dir: Directory containing `upArea_repaired.nc` and
            `ldd_repaired.nc`.

    Returns:
        Dictionary with `'levels'`, `'cell_lin'`, and `'cell_area'`.

    Raises:
        FileNotFoundError: If required NetCDF rasters are missing.
        KeyError: If required variables are absent from the rasters.
        ValueError: If raster grid shapes or coordinates are invalid.
    """
    t0 = time.time()
    up, ldd = _read_glofas_rasters(glofas_dir)

    rows, cols = np.nonzero(up >= GLOFAS_MIN_AREA_KM2)
    lin = rows * GLOFAS_NLON + cols
    area = up[rows, cols]
    r2, c2, ok = _step(rows, cols, ldd)
    down = np.where(ok, index_of_sorted(lin, r2 * GLOFAS_NLON + c2), -1)
    glofas = {
        'levels': _point_levels(_cell_xy(rows, cols), area, down, GLOFAS_LOD),
        'cell_lin': lin.astype(np.int64),
        'cell_area': area.astype(np.float32),
    }
    logger.info(
        'Built GloFAS (%d cells) network in %.1f s',
        len(lin),
        time.time() - t0,
    )
    return glofas


def _load_geoglows_reaches(
    gpkg_path: Path,
    attrs_path: Path,
    min_area: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load, sort, and join GEOGLOWS attributes with GeoPackage geometries."""
    resolved_gpkg = validate_regular_file(
        gpkg_path, label='GEOGLOWS GeoPackage'
    )

    def _extract_attrs(
        z: np.lib.npyio.NpzFile,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        if missing := _REQUIRED_GEOGLOWS_ATTR_KEYS - set(z.files):
            logger.warning(
                'GEOGLOWS attributes archive %s missing keys: %s',
                attrs_path,
                sorted(missing),
            )
            return None
        sel = z['area_km2'] >= min_area
        return z['linkno'][sel], z['area_km2'][sel], z['ds_linkno'][sel]

    attrs = _load_npz_safe(
        attrs_path,
        label='GEOGLOWS attributes archive',
        extractor=_extract_attrs,
        missing_ok=False,
    )
    if attrs is None:
        raise ValueError(
            f'Corrupt or invalid GEOGLOWS attributes archive: {attrs_path}'
        )
    linkno, area, ds_link = attrs
    if not len(linkno):
        return linkno, area, ds_link, np.empty(0, dtype=object)

    order_attr = np.argsort(linkno)
    linkno, area, ds_link = (
        linkno[order_attr],
        area[order_attr],
        ds_link[order_attr],
    )
    ids = pyogrio.read_dataframe(
        resolved_gpkg,
        read_geometry=False,
        fid_as_index=True,
        columns=['LINKNO'],
    )
    gpkg_link = ids['LINKNO'].to_numpy()
    gpkg_fid = ids.index.to_numpy()
    o = np.argsort(gpkg_link)
    pos = index_of_sorted(gpkg_link[o], linkno)
    found = pos >= 0
    linkno, area, ds_link = linkno[found], area[found], ds_link[found]
    fids = gpkg_fid[o][pos[found]]
    if not len(fids):
        return linkno[:0], area[:0], ds_link[:0], np.empty(0, dtype=object)

    df = pyogrio.read_dataframe(resolved_gpkg, fids=fids, columns=['LINKNO'])
    where = index_of_sorted(linkno, df['LINKNO'].to_numpy())
    geoms = np.empty(len(linkno), dtype=object)
    valid_where = where >= 0
    geoms[where[valid_where]] = df.geometry.to_numpy()[valid_where]
    geoms, has_geom = _normalize_reach_geoms(geoms)
    return linkno[has_geom], area[has_geom], ds_link[has_geom], geoms[has_geom]


def build_geoglows_pyramid(geoglows_dir: Path) -> dict[str, Any]:
    """Build the zoom-stratified GEOGLOWS v2 TDX-Hydro river pyramid.

    Args:
        geoglows_dir: Directory containing `global_streams_simplified.gpkg`
            and `geoglows_attrs_v1.npz`.

    Returns:
        Dictionary containing `'levels'` and latitude-sorted reach arrays.

    Raises:
        FileNotFoundError: If required GeoPackage or attribute files are absent.
        ValueError: If source files traverse symlinks or are corrupt/non-NPZ.
    """
    resolved_dir = assert_no_symlink_components(
        geoglows_dir, label='GEOGLOWS directory'
    )
    gpkg_path = resolved_dir / 'global_streams_simplified.gpkg'
    attrs_path = resolved_dir / 'geoglows_attrs_v1.npz'

    t0 = time.time()
    table = [row for row in GEOGLOWS_LOD if row[2] is not None]
    linkno, area, ds_link, geoms = _load_geoglows_reaches(
        gpkg_path, attrs_path, min(row[1] for row in table)
    )
    down_raw = index_of_sorted(linkno, ds_link)
    coords, vcount, voff, first, last, mid, down, n_flipped = (
        _orient_reach_vertices(geoms, down_raw)
    )
    lat_order = np.argsort(mid[:, 1])

    def _gg_extra(
        nodes: np.ndarray, offsets: np.ndarray, n: int
    ) -> dict[str, np.ndarray]:
        return {
            'river_id': (
                linkno[nodes[offsets[1:] - 1]].astype(np.int32)
                if n
                else np.zeros(0, dtype=np.int32)
            )
        }

    levels = [
        _pack_chain_level(
            coords,
            vcount,
            voff,
            area,
            down,
            keep=area >= min_area,
            tol=tol,
            extra_fn=_gg_extra,
        )
        for _, min_area, tol in table
    ]
    logger.info(
        'Built GEOGLOWS pyramid (%d reaches, %d flipped) in %.1f s',
        len(linkno),
        n_flipped,
        time.time() - t0,
    )
    return {
        'levels': levels,
        'reach_lat': mid[lat_order, 1].astype(np.float32),
        'reach_lon': mid[lat_order, 0].astype(np.float32),
        'reach_lon0': first[lat_order, 0].astype(np.float32),
        'reach_lat0': first[lat_order, 1].astype(np.float32),
        'reach_lon1': last[lat_order, 0].astype(np.float32),
        'reach_lat1': last[lat_order, 1].astype(np.float32),
        'reach_linkno': linkno[lat_order].astype(np.int32),
        'reach_area': area[lat_order].astype(np.float32),
    }


def _resolve_floodhub_lut_flags(
    hyriv: np.ndarray,
    shp_hybas: np.ndarray,
    lut_path: Path | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Join sorted `hyriv` IDs against `hydrorivers_floodhub_v1.npz`."""
    if lut_path is not None:
        loaded = load_floodhub_lut_arrays(lut_path)
        if loaded is not None:
            lut_ids, lut_hb, lut_fc = loaded
            if lut_ids.size == 0 or len(hyriv) == 0:
                return np.zeros(len(hyriv), dtype=np.bool_), shp_hybas
            pos_lut = index_of_sorted(lut_ids, hyriv)
            no_fc = np.zeros(len(hyriv), dtype=np.bool_)
            has_fc = np.where(
                pos_lut >= 0, lut_fc[np.maximum(pos_lut, 0)], no_fc
            )
            hybas = np.where(
                pos_lut >= 0, lut_hb[np.maximum(pos_lut, 0)], shp_hybas
            )
            return has_fc, hybas

    logger.warning(
        'FloodHub LUT missing (%s); defaulting has_forecast=False for %d '
        'HydroRIVERS reaches.',
        lut_path,
        len(hyriv),
    )
    return np.zeros(len(hyriv), dtype=np.bool_), shp_hybas


def build_floodhub_pyramid(
    shp_path: Path,
    lut_path: Path | None = None,
) -> dict[str, Any]:
    """Build the zoom-stratified HydroRIVERS + FloodHub forecast pyramid.

    Args:
        shp_path: Path to `HydroRIVERS_v10.shp`.
        lut_path: Optional path to `hydrorivers_floodhub_v1.npz`. When absent,
            all reaches default to `has_forecast=False` with a warning.

    Returns:
        Dictionary containing `'levels'` and forecast-reach snap arrays.

    Raises:
        FileNotFoundError: If `shp_path` does not exist.
        ValueError: If `shp_path` or `lut_path` traverses a symlink or is
            not a regular file.
    """
    resolved_shp = validate_regular_file(
        shp_path, label='HydroRIVERS shapefile'
    )

    t0 = time.time()
    fields = set(pyogrio.read_info(str(resolved_shp)).get('fields', ()))
    cols = ['HYRIV_ID', 'NEXT_DOWN', 'UPLAND_SKM', 'ORD_STRA']
    has_hybas_col = 'HYBAS_L12' in fields
    if has_hybas_col:
        cols.append('HYBAS_L12')
    df = pyogrio.read_dataframe(
        str(resolved_shp),
        columns=cols,
        where='UPLAND_SKM >= 50',
    )
    hyriv = df['HYRIV_ID'].to_numpy(dtype=np.int32)
    next_d = df['NEXT_DOWN'].to_numpy(dtype=np.int32)
    area = df['UPLAND_SKM'].to_numpy(dtype=np.float32)
    order = df['ORD_STRA'].to_numpy(dtype=np.int8)
    shp_hybas = (
        df['HYBAS_L12'].to_numpy(dtype=np.int64)
        if has_hybas_col
        else np.zeros(len(hyriv), dtype=np.int64)
    )
    geoms = df.geometry.to_numpy()

    o = np.argsort(hyriv)
    hyriv, next_d, area = hyriv[o], next_d[o], area[o]
    order, shp_hybas, geoms = order[o], shp_hybas[o], geoms[o]

    has_fc, hybas = _resolve_floodhub_lut_flags(hyriv, shp_hybas, lut_path)
    geoms, has_geom = _normalize_reach_geoms(geoms)
    keep_base = has_geom & ((area >= _BASE_MIN_AREA_KM2) | has_fc)
    hyriv, next_d, area = hyriv[keep_base], next_d[keep_base], area[keep_base]
    order, has_fc, hybas = (
        order[keep_base],
        has_fc[keep_base],
        hybas[keep_base],
    )
    geoms = geoms[keep_base]

    down_raw = index_of_sorted(hyriv, next_d)
    coords, vcount, voff, _, _, mid, down_cut, n_flipped = (
        _orient_reach_vertices(geoms, down_raw)
    )
    fc_idx = np.flatnonzero(has_fc)
    fc_order = fc_idx[np.argsort(mid[fc_idx, 1])] if fc_idx.size else fc_idx

    if len(hyriv):
        safe_d = np.maximum(down_cut, 0)
        same_fc = (down_cut >= 0) & (has_fc == has_fc[safe_d])
        down_fc = np.where(same_fc, down_cut, -1)
        same_hb = same_fc & ((~has_fc) | (hybas == hybas[safe_d]))
        down_hb = np.where(same_hb, down_cut, -1)
    else:
        down_fc = down_cut
        down_hb = down_cut

    def _fh_extra(
        nodes: np.ndarray, offsets: np.ndarray, n: int
    ) -> dict[str, np.ndarray]:
        end_n = nodes[offsets[1:] - 1] if n else np.zeros(0, dtype=np.int64)
        start_n = nodes[offsets[:-1]] if n else np.zeros(0, dtype=np.int64)
        return {
            'river_id': hyriv[end_n].astype(np.int32),
            'hybas_l12': hybas[end_n].astype(np.int64),
            'has_forecast': has_fc[start_n].astype(np.uint8),
            'stream_order': order[end_n].astype(np.int8),
        }

    levels = [
        _pack_chain_level(
            coords,
            vcount,
            voff,
            area,
            down_fc if min_area >= _COARSE_DOWN_AREA_KM2 else down_hb,
            keep=(
                (area >= min_area)
                if min_area > _FINE_KEEP_AREA_KM2
                else ((area >= min_area) | has_fc)
            ),
            tol=tol,
            extra_fn=_fh_extra,
        )
        for _, min_area, tol in FLOODHUB_PYRAMID_LOD
    ]
    logger.info(
        'Built FloodHub HydroRIVERS pyramid (%d reaches, %d flipped) in %.1f s',
        len(hyriv),
        n_flipped,
        time.time() - t0,
    )
    return {
        'levels': levels,
        'reach_lat': mid[fc_order, 1].astype(np.float32),
        'reach_lon': mid[fc_order, 0].astype(np.float32),
        'reach_hyriv_id': hyriv[fc_order].astype(np.int32),
        'reach_hybas_l12': hybas[fc_order].astype(np.int64),
        'reach_area': area[fc_order].astype(np.float32),
    }


def _resolve_query_boxes(
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    sub_bboxes: Sequence[tuple[float, float, float, float]] | None,
) -> tuple[tuple[float, float, float, float], ...]:
    """Return normalized sub-bboxes, splitting antimeridian spans if needed."""
    if sub_bboxes is not None:
        return tuple(sub_bboxes)
    return normalize_bboxes(min_lon, min_lat, max_lon, max_lat)


def _in_lon_spans(
    lons: np.ndarray,
    spans: Sequence[tuple[float, float]],
) -> np.ndarray:
    """Return boolean mask of `lons` falling inside any `(lo, hi)` span."""
    mask = np.zeros(len(lons), dtype=bool)
    for lo, hi in spans:
        mask |= (lons >= lo) & (lons <= hi)
    return mask


def _select_level_indices(  # noqa: PLR0913
    level: Mapping[str, np.ndarray],
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    *,
    indices: np.ndarray | None,
    sub_bboxes: Sequence[tuple[float, float, float, float]] | None,
    max_features: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select capped `(idx, starts, lengths)` for valid >=2-vertex polylines."""
    if indices is not None:
        idx = np.asarray(indices, dtype=np.int64)
    else:
        boxes = _resolve_query_boxes(
            min_lon, min_lat, max_lon, max_lat, sub_bboxes
        )
        idx = np.flatnonzero(bbox_overlap_mask(level['bbox'], boxes))
    empty = np.zeros(0, dtype=np.int64)
    if not idx.size:
        return empty, empty, empty
    offsets = level['offsets']
    starts = offsets[idx]
    lengths = offsets[idx + 1] - starts
    keep = lengths >= _MIN_POLYLINE_VERTICES
    if not keep.all():
        idx, starts, lengths = idx[keep], starts[keep], lengths[keep]
    if len(idx) > max_features:
        idx = idx[:max_features]
        starts = starts[:max_features]
        lengths = lengths[:max_features]
    return idx, starts, lengths


def extract_level_features(  # noqa: PLR0913
    level: Mapping[str, np.ndarray],
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    *,
    hybas_to_sev: Mapping[int, int] | None = None,
    indices: np.ndarray | None = None,
    max_features: int = MAX_EXTRACTED_FEATURES,
    sub_bboxes: Sequence[tuple[float, float, float, float]] | None = None,
    extra_properties: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Extract GeoJSON LineString features from one pyramid level.

    Args:
        level: Pyramid level dictionary with CSR `coords`, `offsets`, `bbox`,
            `amin`, `amax`, and optional network metadata arrays.
        min_lon: Western bounding-box longitude in degrees.
        min_lat: Southern bounding-box latitude in degrees.
        max_lon: Eastern bounding-box longitude in degrees (may be `< min_lon`
            for antimeridian-crossing queries).
        max_lat: Northern bounding-box latitude in degrees.
        hybas_to_sev: Optional HydroBASINS-to-severity rank map for FloodHub.
        indices: Optional explicit feature indices to extract instead of bbox
            filtering (used by active-flood promotion).
        max_features: Hard upper bound on materialized features (default
            `10_000`) to protect against OOM.
        sub_bboxes: Optional pre-split `(min_lon, min_lat, max_lon, max_lat)`
            boxes overriding the scalar bbox arguments.
        extra_properties: Optional extra properties merged into every feature.

    Returns:
        List of at most `max_features` GeoJSON `Feature` dictionaries.

    Raises:
        ValueError: If `max_features` is negative or not an integer.
    """
    if (
        isinstance(max_features, (bool, np.bool_))
        or not isinstance(max_features, int)
        or max_features < 0
    ):
        raise ValueError(
            f'max_features must be a non-negative int; got {max_features!r}.'
        )
    if max_features == 0:
        return []

    idx, starts, lengths = _select_level_indices(
        level,
        min_lon,
        min_lat,
        max_lon,
        max_lat,
        indices=indices,
        sub_bboxes=sub_bboxes,
        max_features=max_features,
    )
    if not idx.size:
        return []

    v_idx = _gather_ranges(starts, lengths)
    all_xy = np.round(level['coords'][v_idx].astype(np.float64), 4).tolist()
    v_off = np.concatenate([[0], np.cumsum(lengths)]).tolist()
    amax_list = np.round(level['amax'][idx].astype(np.float64), 1).tolist()
    amin_list = np.round(level['amin'][idx].astype(np.float64), 1).tolist()

    has_fc_arr = level.get('has_forecast')
    is_floodhub = has_fc_arr is not None
    rids = (
        level['river_id'][idx].tolist()
        if level.get('river_id') is not None
        else None
    )
    fcs = has_fc_arr[idx].tolist() if is_floodhub else None
    hbs = (
        level['hybas_l12'][idx].tolist()
        if (is_floodhub and level.get('hybas_l12') is not None)
        else None
    )
    ords = (
        level['stream_order'][idx].tolist()
        if (is_floodhub and level.get('stream_order') is not None)
        else None
    )

    feats: list[dict[str, Any]] = []
    for k in range(len(idx)):
        props: dict[str, Any] = {
            'upstream_area_km2': amax_list[k],
            'area_min_km2': amin_list[k],
        }
        if is_floodhub:
            rid = rids[k] if rids is not None else 0
            has_fc = bool(fcs[k]) if fcs is not None else False
            hb_id = hbs[k] if hbs is not None else 0
            props.update(
                river_id=f'HYRIV_{rid}' if rid > 0 else None,
                has_forecast=has_fc,
                gauge_id=(f'hybas_{hb_id}' if (has_fc and hb_id > 0) else None),
                severity_rank=(
                    int(hybas_to_sev.get(hb_id, 0))
                    if (has_fc and hybas_to_sev is not None)
                    else 0
                ),
            )
            if ords is not None:
                props['stream_order'] = ords[k]
        elif rids is not None:
            props['river_id'] = rids[k]
        if extra_properties:
            props.update(extra_properties)
        feats.append(
            {
                'type': 'Feature',
                'geometry': {
                    'type': 'LineString',
                    'coordinates': all_xy[v_off[k] : v_off[k + 1]],
                },
                'properties': props,
            }
        )
    return feats


def _deduplicate_floodhub_by_hybas(
    net: Mapping[str, Any],
    idx: np.ndarray,
) -> np.ndarray:
    """Keep the reach with maximum `reach_area` per unique `reach_hybas_l12`."""
    if idx.size <= 1:
        return idx
    raw = net['reach_area'][idx].astype(np.float64)
    key = np.where(np.isfinite(raw), raw, -np.inf)
    order = np.lexsort((key, net['reach_hybas_l12'][idx]))
    sorted_idx = idx[order]
    sorted_hbs = net['reach_hybas_l12'][sorted_idx]
    keep = np.concatenate([sorted_hbs[1:] != sorted_hbs[:-1], [True]])
    return sorted_idx[keep]


def _cap_by_area(
    indices: np.ndarray,
    areas: np.ndarray,
    max_points: int,
) -> np.ndarray:
    """Return at most `max_points` indices with largest finite upstream area."""
    if len(indices) <= max_points:
        return indices
    safe = np.where(np.isfinite(areas), areas, -np.inf)
    return indices[np.argsort(-safe)[:max_points]]


def _filter_lat_sorted_reaches(  # noqa: PLR0913, PLR0917
    net: Mapping[str, Any],
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    min_area_km2: float,
    *,
    extra_mask_fn: Callable[[int, int], np.ndarray] | None = None,
    sub_bboxes: Sequence[tuple[float, float, float, float]] | None = None,
) -> np.ndarray:
    """Filter latitude-sorted `reach_*` arrays by bbox and minimum area."""
    rlat = net['reach_lat']
    i0 = int(np.searchsorted(rlat, min_lat, side='left'))
    i1 = int(np.searchsorted(rlat, max_lat, side='right'))
    if i0 >= i1:
        return np.zeros(0, dtype=np.int64)
    boxes = _resolve_query_boxes(min_lon, min_lat, max_lon, max_lat, sub_bboxes)
    lon_spans = tuple((b[0], b[2]) for b in boxes)
    mask = _in_lon_spans(net['reach_lon'][i0:i1], lon_spans) & (
        net['reach_area'][i0:i1] >= min_area_km2
    )
    if extra_mask_fn is not None:
        mask &= extra_mask_fn(i0, i1)
    return i0 + np.flatnonzero(mask)


def _floodhub_prediction_points(  # noqa: PLR0913, PLR0917
    net: Mapping[str, Any],
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    min_area_km2: float,
    max_points: int,
    *,
    sub_bboxes: Sequence[tuple[float, float, float, float]] | None = None,
) -> list[dict[str, Any]]:
    """Extract deduplicated FloodHub forecast reach points in a bbox."""
    if 'reach_lat' not in net or 'reach_hybas_l12' not in net:
        return []
    hit = _filter_lat_sorted_reaches(
        net,
        min_lon,
        min_lat,
        max_lon,
        max_lat,
        min_area_km2,
        extra_mask_fn=lambda i0, i1: net['reach_hybas_l12'][i0:i1] > 0,
        sub_bboxes=sub_bboxes,
    )
    if not hit.size:
        return []
    hit = _deduplicate_floodhub_by_hybas(net, hit)
    hit = _cap_by_area(hit, net['reach_area'][hit], max_points)
    hrids = net.get('reach_hyriv_id')
    return [
        {
            'lat': round(float(net['reach_lat'][i]), 4),
            'lon': round(float(net['reach_lon'][i]), 4),
            'gauge_id': f'hybas_{int(net["reach_hybas_l12"][i])}',
            'river_id': (
                f'HYRIV_{int(hrids[i])}'
                if hrids is not None and int(hrids[i]) > 0
                else None
            ),
            'upstream_area_km2': round(float(net['reach_area'][i]), 1),
            'has_forecast': True,
        }
        for i in hit.tolist()
    ]


def _glofas_prediction_points(  # noqa: PLR0913, PLR0917
    net: Mapping[str, Any],
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    min_area_km2: float,
    max_points: int,
    *,
    sub_bboxes: Sequence[tuple[float, float, float, float]] | None = None,
) -> list[dict[str, Any]]:
    """Extract GloFAS 0.05-deg river cell centers in a bbox."""
    if 'cell_lin' not in net or 'cell_area' not in net:
        return []
    r_min = max(0, math.floor((MAX_LAT - max_lat) / GLOFAS_RES_DEG - 0.5))
    r_max = min(
        GLOFAS_NLAT - 1,
        math.ceil((MAX_LAT - min_lat) / GLOFAS_RES_DEG - 0.5),
    )
    cell_lin = net['cell_lin']
    j0 = int(np.searchsorted(cell_lin, r_min * GLOFAS_NLON, side='left'))
    j1 = int(np.searchsorted(cell_lin, (r_max + 1) * GLOFAS_NLON, side='left'))
    if j0 >= j1:
        return []
    sub_lin = cell_lin[j0:j1]
    sub_area = net['cell_area'][j0:j1]
    rows = sub_lin // GLOFAS_NLON
    cols = sub_lin % GLOFAS_NLON
    lats = MAX_LAT - (rows + 0.5) * GLOFAS_RES_DEG
    lons = MIN_LON + (cols + 0.5) * GLOFAS_RES_DEG
    boxes = _resolve_query_boxes(min_lon, min_lat, max_lon, max_lat, sub_bboxes)
    lon_spans = tuple((b[0], b[2]) for b in boxes)
    hit = np.flatnonzero(
        (lats >= min_lat)
        & (lats <= max_lat)
        & _in_lon_spans(lons, lon_spans)
        & (sub_area >= min_area_km2)
    )
    if not hit.size:
        return []
    hit = _cap_by_area(hit, sub_area[hit], max_points)
    return [
        {
            'lat': round(float(lats[k]), 3),
            'lon': round(float(lons[k]), 3),
            'river_id': f'{float(lats[k]):.3f},{float(lons[k]):.3f}',
            'upstream_area_km2': round(float(sub_area[k]), 1),
            'has_forecast': True,
        }
        for k in hit.tolist()
    ]


def _geoglows_prediction_points(  # noqa: PLR0913, PLR0917
    net: Mapping[str, Any],
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    min_area_km2: float,
    max_points: int,
    *,
    sub_bboxes: Sequence[tuple[float, float, float, float]] | None = None,
) -> list[dict[str, Any]]:
    """Extract GEOGLOWS TDX-Hydro reach prediction points in a bbox."""
    if 'reach_lat' not in net or 'reach_linkno' not in net:
        return []
    hit = _filter_lat_sorted_reaches(
        net,
        min_lon,
        min_lat,
        max_lon,
        max_lat,
        min_area_km2,
        sub_bboxes=sub_bboxes,
    )
    if not hit.size:
        return []
    hit = _cap_by_area(hit, net['reach_area'][hit], max_points)
    return [
        {
            'lat': round(float(net['reach_lat'][i]), 4),
            'lon': round(float(net['reach_lon'][i]), 4),
            'river_id': int(net['reach_linkno'][i]),
            'upstream_area_km2': round(float(net['reach_area'][i]), 1),
            'has_forecast': True,
        }
        for i in hit.tolist()
    ]


_PREDICTION_POINT_EXTRACTORS: Mapping[
    str, Callable[..., list[dict[str, Any]]]
] = MappingProxyType(
    {
        'floodhub': _floodhub_prediction_points,
        'glofas': _glofas_prediction_points,
        'geoglows': _geoglows_prediction_points,
    }
)


def extract_prediction_points(  # noqa: PLR0913, PLR0917
    model: str,
    net: Mapping[str, Any] | None,
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    min_area_km2: float = 0.0,
    max_points: int = 600,
    *,
    sub_bboxes: Sequence[tuple[float, float, float, float]] | None = None,
) -> list[dict[str, Any]]:
    """Extract discrete model prediction points inside a bounding box.

    Args:
        model: Canonical provider key (`'floodhub'`, `'glofas'`, `'geoglows'`).
        net: Loaded pyramid dictionary, or `None`.
        min_lon: Western bounding-box longitude in degrees.
        min_lat: Southern bounding-box latitude in degrees.
        max_lon: Eastern bounding-box longitude in degrees.
        max_lat: Northern bounding-box latitude in degrees.
        min_area_km2: Minimum upstream drainage area in km².
        max_points: Maximum number of returned points (`>= 0`).
        sub_bboxes: Optional pre-split sub-bboxes for antimeridian queries.

    Returns:
        List of at most `max_points` prediction point dicts.

    Raises:
        ValueError: If `model` is unknown or `max_points` is negative or not
            an integer.
    """
    validate_model(model)
    if (
        isinstance(max_points, (bool, np.bool_))
        or not isinstance(max_points, int)
        or max_points < 0
    ):
        raise ValueError(
            f'max_points must be a non-negative int; got {max_points!r}.'
        )
    if net is None or max_points == 0:
        return []
    extractor = _PREDICTION_POINT_EXTRACTORS[model]
    return extractor(
        net,
        min_lon,
        min_lat,
        max_lon,
        max_lat,
        min_area_km2,
        max_points,
        sub_bboxes=sub_bboxes,
    )


def _anchor_or_snap(  # noqa: PLR0913, PLR0917
    anchor: dict[str, Any] | None,
    snap_fn: Callable[..., dict[str, Any] | None] | None,
    lat: float,
    lon: float,
    area: float,
    rng: tuple[float, float] | None,
    **snap_kwargs: float,
) -> tuple[dict[str, Any] | None, bool]:
    """Return `(resolved_reach, snapped_flag)` preferring direct anchor."""
    if anchor is not None and (rng is None or rng[0] >= rng[1]):
        return anchor, False
    if snap_fn is not None:
        snapped = snap_fn(lat, lon, area, area_range=rng, **snap_kwargs)
        if snapped is not None:
            return snapped, True
    return anchor, False


def _update_target_area(
    out: dict[str, Any],
    resolved: Mapping[str, Any] | None,
) -> bool:
    """Update `out['target_area_km2']` if `resolved` carries a valid area."""
    if resolved is not None and resolved.get('upstream_area_km2') is not None:
        out['target_area_km2'] = resolved['upstream_area_km2']
        return True
    return False


def resolve_cross_network_click(  # noqa: PLR0913, PLR0917
    lat: float,
    lon: float,
    upstream_area_km2: object,
    snap_glofas_fn: Callable[..., dict[str, Any] | None],
    snap_geoglows_fn: Callable[..., dict[str, Any] | None],
    area_min_km2: object = None,
    network: str | None = None,
    river_id: object = None,
    snap_floodhub_fn: Callable[..., dict[str, Any] | None] | None = None,
    gauge_id: str | None = None,
) -> dict[str, Any] | None:
    """Map a click on one river network to every model's forecast element.

    Args:
        lat: Click latitude in degrees (`[-90, 90]`).
        lon: Click longitude in degrees (wrapped into `[-180, 180]`).
        upstream_area_km2: Clicked reach upstream area in km² (`> 0`).
        snap_glofas_fn: Callable snapping to a GloFAS cell.
        snap_geoglows_fn: Callable snapping to a GEOGLOWS reach.
        area_min_km2: Optional minimum area of a merged polyline chain.
        network: Source model name (`'floodhub'`, `'glofas'`, `'geoglows'`).
        river_id: Optional reach identifier (`LINKNO` or `HYRIV_*`).
        snap_floodhub_fn: Optional callable snapping to a FloodHub reach.
        gauge_id: Optional FloodHub gauge identifier (`hybas_*`).

    Returns:
        Dictionary containing `'network'`, `'target_area_km2'`, `'floodhub'`,
        `'glofas'`, and `'geoglows'`, or `None` if coordinates or area are
        invalid.
    """
    flat = parse_finite_float(lat)
    flon = parse_finite_float(lon)
    area = parse_finite_float(upstream_area_km2)
    if (
        flat is None
        or flon is None
        or not (MIN_LAT <= flat <= MAX_LAT)
        or area is None
        or area <= 0.0
    ):
        return None

    norm_lon = _normalize_lon(flon)
    norm_net = (
        network.strip().lower() or None if isinstance(network, str) else None
    )
    clean_gid = gauge_id.strip() if isinstance(gauge_id, str) else ''
    amin = (
        parse_finite_float(area_min_km2)
        if area_min_km2 not in (None, '')
        else None
    )
    rng = (amin, area) if amin is not None and 0.0 < amin <= area else None
    base_coord = {
        'lat': round(flat, 4),
        'lon': round(norm_lon, 4),
        'upstream_area_km2': round(area, 1),
        'offset_km': 0.0,
    }
    out: dict[str, Any] = {
        'network': norm_net,
        'target_area_km2': area,
        'floodhub': None,
        'glofas': None,
        'geoglows': None,
    }

    if norm_net == 'geoglows':
        linkno = as_linkno(river_id)
        anchor = (
            {'river_id': linkno, **base_coord} if linkno is not None else None
        )
        out['geoglows'], _ = _anchor_or_snap(
            anchor, snap_geoglows_fn, flat, norm_lon, area, rng
        )
        _update_target_area(out, out['geoglows'])
        out['glofas'] = snap_glofas_fn(
            flat, norm_lon, out['target_area_km2'], radius_cells=4
        )
        if snap_floodhub_fn is not None:
            out['floodhub'] = snap_floodhub_fn(
                flat, norm_lon, out['target_area_km2'], radius_deg=0.25
            )
        return out

    if norm_net == 'glofas':
        gl = snap_glofas_fn(
            flat, norm_lon, area, area_range=rng, radius_cells=3
        )
        out['glofas'] = gl
        _update_target_area(out, gl)
        gl_lat = parse_finite_float(gl.get('lat')) if gl else None
        gl_lon = parse_finite_float(gl.get('lon')) if gl else None
        snap_lat = (
            gl_lat
            if gl_lat is not None and MIN_LAT <= gl_lat <= MAX_LAT
            else flat
        )
        snap_lon = _normalize_lon(gl_lon) if gl_lon is not None else norm_lon
        out['geoglows'] = snap_geoglows_fn(
            snap_lat, snap_lon, out['target_area_km2'], radius_deg=0.20
        )
        if snap_floodhub_fn is not None:
            out['floodhub'] = snap_floodhub_fn(
                snap_lat, snap_lon, out['target_area_km2'], radius_deg=0.25
            )
        return out

    raw_fh = (
        str(river_id).strip()
        if river_id and not is_geoglows_river_id(river_id)
        else ''
    )
    fh_reach_id = raw_fh or None
    fh_anchor = (
        {
            'gauge_id': clean_gid,
            'reach_id': fh_reach_id,
            'river_id': fh_reach_id,
            **base_coord,
        }
        if clean_gid
        else None
    )
    fh, snapped_fh = _anchor_or_snap(
        fh_anchor,
        snap_floodhub_fn,
        flat,
        norm_lon,
        area,
        rng,
        radius_deg=0.20,
    )
    out['floodhub'] = fh
    refined = snapped_fh and _update_target_area(out, fh)
    snap_rng = None if refined else rng
    target_a = out['target_area_km2']
    out['glofas'] = snap_glofas_fn(
        flat, norm_lon, target_a, area_range=snap_rng, radius_cells=4
    )
    out['geoglows'] = snap_geoglows_fn(
        flat, norm_lon, target_a, area_range=snap_rng, radius_deg=0.20
    )
    return out


def find_hydrorivers_shp(search_dirs: Sequence[Path]) -> Path | None:
    """Locate `HydroRIVERS_v10.shp` across `search_dirs`.

    Args:
        search_dirs: Candidate root directories to inspect in priority order.

    Returns:
        First existing path to `HydroRIVERS_v10.shp`, or `None`.

    Raises:
        ValueError: If a discovered shapefile traverses a symlink.
    """
    for base in search_dirs:
        for rel in (
            ('HydroRIVERS_v10_shp', 'HydroRIVERS_v10.shp'),
            ('hydrorivers', 'HydroRIVERS_v10.shp'),
            ('HydroRIVERS_v10.shp',),
        ):
            cand = base.joinpath(*rel)
            if cand.is_file() or is_link_or_junction(cand):
                assert_no_symlink_components(
                    cand, label='HydroRIVERS shapefile'
                )
                return cand
    return None


def find_floodhub_lut(search_dirs: Sequence[Path]) -> Path | None:
    """Locate `hydrorivers_floodhub_v1.npz` across `search_dirs` if present.

    Args:
        search_dirs: Candidate root directories to inspect in priority order.

    Returns:
        First existing path to `hydrorivers_floodhub_v1.npz`, or `None`.

    Raises:
        ValueError: If a discovered LUT path traverses a symlink.
    """
    for base in search_dirs:
        for rel in (
            ('hydrorivers_floodhub_v1.npz',),
            ('floodhub', 'hydrorivers_floodhub_v1.npz'),
        ):
            cand = base.joinpath(*rel)
            if cand.is_file() or is_link_or_junction(cand):
                assert_no_symlink_components(cand, label='FloodHub LUT path')
                return cand
    return None


def _save_model_pyramid(
    model: str,
    net: Mapping[str, Any],
    table: Sequence[tuple[Any, ...]],
    out_root: Path,
) -> list[int]:
    """Persist one built pyramid into its canonical subdirectory."""
    dest = (
        out_root
        / _MODEL_CANONICAL_SUBDIR[model]
        / f'{model}_network_v{CACHE_VERSION}.npz'
    )
    extra = {k: v for k, v in net.items() if k != 'levels'}
    save_network_pyramid(dest, net['levels'], pyramid_signature(table), **extra)
    return [len(lvl['offsets']) - 1 for lvl in net['levels']]


def build_all_pyramids(
    river_networks_dir: Path,
    output_dir: Path | None = None,
    models: Sequence[str] = ('glofas', 'geoglows'),
) -> dict[str, list[int]]:
    """Build and persist zoom-stratified river network pyramids for `models`.

    Writes each model's pyramid into its canonical subdirectory
    (`glofas_v4/`, `geoglows_v2/`, `floodhub/`) under `output_dir` (or under
    `river_networks_dir` when `output_dir` is `None`).

    Args:
        river_networks_dir: Directory containing `glofas_v4/`, `geoglows_v2/`,
            and/or `HydroRIVERS_v10_shp/` / `hydrorivers/`.
        output_dir: Optional output directory for `.npz` pyramids.
        models: Sequence of model identifiers (`'glofas'`, `'geoglows'`,
            `'floodhub'`).

    Returns:
        Mapping from canonical model name to polyline counts per zoom level.

    Raises:
        FileNotFoundError: If `river_networks_dir` or required source files
            do not exist.
        ValueError: If `models` contains unknown names or directories fail
            safety validation.
    """
    resolved_src = assert_no_symlink_components(
        river_networks_dir, label='river_networks_dir'
    )
    if not resolved_src.exists():
        raise FileNotFoundError(
            f'river_networks_dir does not exist: {resolved_src}'
        )
    resolved_out = (
        validate_safe_directory(output_dir, label='output_dir')
        if output_dir is not None
        else validate_safe_directory(resolved_src, label='river_networks_dir')
    )
    normalized_models = normalize_requested_models(models)

    out_counts: dict[str, list[int]] = {}
    if 'glofas' in normalized_models:
        out_counts['glofas'] = _save_model_pyramid(
            'glofas',
            build_glofas_pyramid(resolved_src / 'glofas_v4'),
            GLOFAS_LOD,
            resolved_out,
        )
    if 'geoglows' in normalized_models:
        out_counts['geoglows'] = _save_model_pyramid(
            'geoglows',
            build_geoglows_pyramid(resolved_src / 'geoglows_v2'),
            GEOGLOWS_LOD,
            resolved_out,
        )
    if 'floodhub' in normalized_models:
        search_dirs = (resolved_src, resolved_src.parent)
        shp_path = find_hydrorivers_shp(search_dirs)
        if shp_path is None:
            raise FileNotFoundError(
                f'Missing HydroRIVERS_v10.shp under {resolved_src}'
            )
        fh_net = build_floodhub_pyramid(
            shp_path, find_floodhub_lut(search_dirs)
        )
        out_counts['floodhub'] = _save_model_pyramid(
            'floodhub', fh_net, FLOODHUB_PYRAMID_LOD, resolved_out
        )
    return out_counts
