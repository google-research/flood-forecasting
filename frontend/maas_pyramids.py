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

import contextlib
import json
import logging
import math
import os
import threading
import time
import zipfile
import zlib
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import pyogrio
import shapely
import xarray as xr

from frontend._geo_utils import (
    bbox_overlap_mask,
    is_strict_int,
    normalize_bboxes,
    validate_zoom,
)
from openhydronet.maas.config import (
    GLOFAS_NLAT,
    GLOFAS_NLON,
    GLOFAS_RES_DEG,
    MAX_LAT,
    MIN_LAT,
    MIN_LON,
    PROVIDERS,
    normalize_requested_models,
    parse_finite_float,
)
from openhydronet.maas.networks import (
    deduplicate_floodhub_by_hybas,
    glofas_cell_center,
    index_of_sorted,
    resolve_cross_network_reaches,
)
from openhydronet.multimet.catchment_delineation import (
    HYDRORIVERS_FILENAME,
    PARQUET_VECTOR_SUFFIXES,
    RIVERATLAS_FILENAMES,
    RIVERATLAS_REGIONAL_GLOBS,
    is_readable_vector_source,
    list_river_layers,
)
from openhydronet.utils.file_paths import atomic_write_path
from openhydronet.utils.locks import NETCDF_LOCK
from openhydronet.utils.safety import (
    assert_no_symlink_components,
    is_link_or_junction,
    open_nofollow_regular_fd,
    validate_regular_file,
    validate_safe_directory,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence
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
MODEL_CANONICAL_SUBDIR: Mapping[str, str] = MappingProxyType(
    {
        'glofas': 'glofas_v4',
        'geoglows': 'geoglows_v2',
        'floodhub': 'floodhub',
    }
)
CORRUPT_ARCHIVE_ERRORS = (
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


def validate_model(model: object, *, label: str = 'MaaS model') -> str:
    """Validate that `model` is a canonical MaaS provider name.

    Args:
        model: Candidate model identifier.
        label: Context label for error messages.

    Returns:
        Canonical provider string (`'floodhub'`, `'glofas'`, or `'geoglows'`).

    Raises:
        ValueError: If `model` is not a recognized MaaS provider.
    """
    if not isinstance(model, str) or model not in PROVIDERS:
        raise ValueError(
            f'Unknown {label} {model!r}; expected one of {PROVIDERS}.'
        )
    return model


def _validate_nonneg_int(value: object, *, label: str) -> int:
    """Validate that `value` is a strict non-negative integer."""
    if not is_strict_int(value) or value < 0:  # type: ignore[operator]
        raise ValueError(f'{label} must be a non-negative int; got {value!r}.')
    return int(value)  # type: ignore[arg-type]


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
    except CORRUPT_ARCHIVE_ERRORS as exc:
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
    except CORRUPT_ARCHIVE_ERRORS as exc:
        logger.warning('Corrupt %s %s: %s', label, path, exc)
        return None


@contextlib.contextmanager
def _open_nofollow_fd_with_stamp(
    resolved: Path,
) -> Iterator[tuple[int, tuple[int, int, int]]]:
    """Open `resolved` without following symlinks and yield `(fd, stamp)`."""
    fd = open_nofollow_regular_fd(resolved)
    try:
        st = os.fstat(fd)
        yield fd, (st.st_mtime_ns, st.st_size, st.st_ino)
    finally:
        os.close(fd)


def _load_npz_safe[T](
    path: Path,
    *,
    label: str,
    extractor: Callable[[np.lib.npyio.NpzFile], T | None],
    missing_ok: bool = True,
) -> T | None:
    """Open `path` without following symlinks/FIFOs and extract `.npz` data."""
    resolved = assert_no_symlink_components(path, label=label)
    try:
        with (
            _open_nofollow_fd_with_stamp(resolved) as (fd, _),
            os.fdopen(fd, 'rb', closefd=False) as fh,
        ):
            return _load_npz_from_stream(
                fh, path=resolved, label=label, extractor=extractor
            )
    except FileNotFoundError:
        if missing_ok:
            return None
        raise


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
    try:
        with _open_nofollow_fd_with_stamp(resolved) as (fd, stamp):
            with _PYRAMID_CACHE_LOCK:
                cached = _PYRAMID_LOAD_CACHE.get(cache_key)
                if (
                    cached is not None
                    and cached[0] == stamp
                    and cached[1] == signature
                ):
                    return cached[2]
            with os.fdopen(fd, 'rb', closefd=False) as fh:
                out = _load_npz_from_stream(
                    fh,
                    path=resolved,
                    label='pyramid archive',
                    extractor=lambda z: _extract_pyramid_levels(
                        z, resolved, signature
                    ),
                )
    except FileNotFoundError:
        with _PYRAMID_CACHE_LOCK:
            _PYRAMID_LOAD_CACHE.pop(cache_key, None)
        return None

    if out is None:
        with _PYRAMID_CACHE_LOCK:
            _PYRAMID_LOAD_CACHE.pop(cache_key, None)
        return None
    with _PYRAMID_CACHE_LOCK:
        _PYRAMID_LOAD_CACHE[cache_key] = (stamp, signature, out)
    return out


def _validate_axis(  # noqa: PLR0913
    arr: np.ndarray,
    *,
    name: str,
    expected_size: int,
    expected_first: float,
    increasing: bool,
    path: Path,
) -> None:
    """Validate a 1-D finite, strictly monotonic GloFAS coordinate axis."""
    if (
        arr.ndim != 1
        or arr.size != expected_size
        or not np.all(np.isfinite(arr))
    ):
        raise ValueError(
            f'Invalid GloFAS {name} coordinates in {path}: shape={arr.shape}'
        )
    monotonic = np.diff(arr) > 0 if increasing else np.diff(arr) < 0
    if arr.size > 1 and not bool(np.all(monotonic)):
        order = 'increasing' if increasing else 'decreasing'
        raise ValueError(
            f'GloFAS {name} coordinates in {path} must be strictly {order}.'
        )
    if abs(float(arr[0]) - expected_first) > _COORD0_TOL:
        raise ValueError(
            f'Unexpected GloFAS first {name} {float(arr[0])} '
            f'(expected {expected_first}).'
        )


def _validate_glofas_coords(
    lat_arr: np.ndarray,
    lon_arr: np.ndarray | None,
    up_path: Path,
) -> None:
    """Validate non-empty, finite, monotonic GloFAS raster coordinates."""
    _validate_axis(
        lat_arr,
        name='latitude',
        expected_size=GLOFAS_NLAT,
        expected_first=MAX_LAT - GLOFAS_RES_DEG / 2.0,
        increasing=False,
        path=up_path,
    )
    if lon_arr is not None:
        _validate_axis(
            lon_arr,
            name='longitude',
            expected_size=GLOFAS_NLON,
            expected_first=MIN_LON + GLOFAS_RES_DEG / 2.0,
            increasing=True,
            path=up_path,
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
    for label, arr in (('upstream area', up), ('LDD', ldd)):
        if arr.shape != expected_shape:
            raise ValueError(
                f'Unexpected GloFAS {label} grid {arr.shape}; '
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


_RIVERATLAS_NESTED_GLOBS: tuple[str, ...] = (
    'RiverATLAS_v10*.gpkg',
    'RiverATLAS_v10*.geoparquet',
    'RiverATLAS_v10*.parquet',
    'RiverATLAS_v10*.gdb',
)


class _RiverAtlasColumns(NamedTuple):
    """Concatenated, sorted, and deduplicated FloodHub pyramid columns."""

    hyriv: np.ndarray
    next_down: np.ndarray
    area: np.ndarray
    order: np.ndarray
    hybas: np.ndarray
    geoms: np.ndarray


def _validate_gdb_dir(gdb_dir: Path, *, label: str) -> Path:
    """Validate an ESRI `.gdb` directory has no symlinks/FIFOs and has data."""
    resolved = assert_no_symlink_components(gdb_dir, label=label)
    for entry in resolved.rglob('*'):
        if is_link_or_junction(entry):
            raise ValueError(f'{label} contains symlink entry: {entry}')
        if not entry.is_dir():
            validate_regular_file(entry, label=label)
    if not is_readable_vector_source(resolved):
        raise FileNotFoundError(
            f'{label} does not contain any *.gdbtable files: {resolved}'
        )
    return resolved


class _RiverAtlasColumnParts(NamedTuple):
    """Per-source column array accumulators before concatenation."""

    hyriv: list[np.ndarray]
    next_down: list[np.ndarray]
    area: list[np.ndarray]
    order: list[np.ndarray]
    hybas: list[np.ndarray]
    geoms: list[np.ndarray]


def _resolve_nested_riveratlas_files(resolved: Path) -> list[Path]:
    """Return validated nested RiverATLAS files/containers under `resolved`."""
    for pattern in _RIVERATLAS_NESTED_GLOBS:
        validated_nested: list[Path] = []
        for match in sorted(resolved.rglob(pattern)):
            if is_link_or_junction(match):
                assert_no_symlink_components(
                    match, label='RiverATLAS / HydroRIVERS source'
                )
            if is_readable_vector_source(match):
                validated_nested.extend(resolve_riveratlas_vector_files(match))
        if validated_nested:
            return validated_nested
    return []


def _resolve_named_riveratlas_file(resolved: Path, name: str) -> list[Path]:
    """Resolve `resolved / name` if present, rejecting symlink traversal."""
    cand = resolved / name
    if is_link_or_junction(cand):
        assert_no_symlink_components(
            cand, label='RiverATLAS / HydroRIVERS source'
        )
    return resolve_riveratlas_vector_files(cand) if cand.exists() else []


def _resolve_riveratlas_dir_files(resolved: Path) -> list[Path]:
    """Expand a directory containing RiverATLAS or HydroRIVERS vector files."""
    for name in RIVERATLAS_FILENAMES:
        hit = _resolve_named_riveratlas_file(resolved, name)
        if hit:
            return hit
    nested = _resolve_nested_riveratlas_files(resolved)
    if nested:
        return nested
    ra_matches = sorted(resolved.glob(RIVERATLAS_REGIONAL_GLOBS[0]))
    if ra_matches:
        return [
            p for m in ra_matches for p in resolve_riveratlas_vector_files(m)
        ]
    hr_hit = _resolve_named_riveratlas_file(resolved, HYDRORIVERS_FILENAME)
    if hr_hit:
        return hr_hit
    hr_matches = sorted(resolved.glob(RIVERATLAS_REGIONAL_GLOBS[1]))
    if hr_matches:
        return [
            p for m in hr_matches for p in resolve_riveratlas_vector_files(m)
        ]
    raise FileNotFoundError(
        f'No RiverATLAS v1.0 or HydroRIVERS v1.0 files found in {resolved}'
    )


def resolve_riveratlas_vector_files(source_path: Path) -> list[Path]:
    """Validate and expand a RiverATLAS v1.0 or HydroRIVERS source path.

    Supports a single regular vector file (`.shp`, `.gpkg`, `.geoparquet`,
    `.parquet`), an ESRI File Geodatabase directory (`RiverATLAS_v10.gdb`), or
    a directory containing either a global RiverATLAS/HydroRIVERS archive or
    regional `RiverATLAS_v10_*.shp` / `HydroRIVERS_v10_*.shp` shapefiles.
    Rejects any symlink traversal or non-regular file.
    """
    resolved = assert_no_symlink_components(
        source_path, label='RiverATLAS / HydroRIVERS source'
    )
    if not resolved.exists():
        raise FileNotFoundError(
            f'RiverATLAS / HydroRIVERS source does not exist: {resolved}'
        )
    if not resolved.is_dir():
        regular = validate_regular_file(
            resolved, label='RiverATLAS / HydroRIVERS file'
        )
        if not is_readable_vector_source(regular):
            raise ValueError(
                f'Unsupported RiverATLAS / HydroRIVERS file format: {regular}'
            )
        return [regular]
    if resolved.suffix.lower() == '.gdb':
        return [
            _validate_gdb_dir(
                resolved, label='RiverATLAS / HydroRIVERS FileGDB'
            )
        ]
    return _resolve_riveratlas_dir_files(resolved)


def _read_parquet_riveratlas_df(src: Path) -> Any:  # noqa: ANN401
    """Read required FloodHub pyramid columns from a GeoParquet/Parquet file."""
    import geopandas as gpd  # noqa: PLC0415
    import pyarrow.parquet as pq  # noqa: PLC0415

    schema = pq.read_schema(src)
    schema_set = set(schema.names)
    geom_col = 'geometry'
    if schema.metadata and b'geo' in schema.metadata:
        try:
            geo_meta = json.loads(schema.metadata[b'geo'].decode('utf-8'))
            primary = geo_meta.get('primary_column')
            if isinstance(primary, str) and primary in schema_set:
                geom_col = primary
        except (ValueError, UnicodeDecodeError):
            pass
    wanted = ('HYRIV_ID', 'NEXT_DOWN', 'UPLAND_SKM', 'ORD_STRA', 'HYBAS_L12')
    cols = [c for c in wanted if c in schema_set]
    read_cols = [*cols, geom_col] if geom_col in schema_set else cols
    df = gpd.read_parquet(src, columns=read_cols)
    if len(df) == 0 or 'UPLAND_SKM' not in df.columns:
        return df.iloc[0:0]
    return df.loc[df['UPLAND_SKM'].fillna(-1.0) >= _BASE_MIN_AREA_KM2]


def _append_riveratlas_frame(
    df: Any,  # noqa: ANN401
    parts: _RiverAtlasColumnParts,
) -> None:
    """Append cleaned numpy arrays from a GeoDataFrame slice."""
    if len(df) == 0:
        return
    valid = df['HYRIV_ID'].notna()
    if not bool(valid.all()):
        df = df.loc[valid]
    if len(df) == 0:
        return
    parts.hyriv.append(df['HYRIV_ID'].to_numpy(dtype=np.int32))
    parts.next_down.append(df['NEXT_DOWN'].fillna(0).to_numpy(dtype=np.int32))
    parts.area.append(df['UPLAND_SKM'].fillna(0.0).to_numpy(dtype=np.float32))
    parts.order.append(df['ORD_STRA'].fillna(0).to_numpy(dtype=np.int8))
    parts.hybas.append(
        df['HYBAS_L12'].fillna(0).to_numpy(dtype=np.int64)
        if 'HYBAS_L12' in df.columns
        else np.zeros(len(df), dtype=np.int64)
    )
    parts.geoms.append(df.geometry.to_numpy())


def _read_riveratlas_columns(
    source_paths: Sequence[Path],
) -> _RiverAtlasColumns:
    """Read, concatenate, sort, and deduplicate FloodHub pyramid columns."""
    parts = _RiverAtlasColumnParts([], [], [], [], [], [])
    for src in source_paths:
        if src.suffix.lower() in PARQUET_VECTOR_SUFFIXES:
            df = _read_parquet_riveratlas_df(src)
            _append_riveratlas_frame(df, parts)
            continue
        layers = list_river_layers(src, required_id_col='HYRIV_ID')
        for layer_name, _ in layers:
            fields = set(
                pyogrio.read_info(str(src), layer=layer_name).get('fields', ())
            )
            cols = ['HYRIV_ID', 'NEXT_DOWN', 'UPLAND_SKM', 'ORD_STRA']
            if 'HYBAS_L12' in fields:
                cols.append('HYBAS_L12')
            df = pyogrio.read_dataframe(
                str(src),
                layer=layer_name,
                columns=cols,
                where='UPLAND_SKM >= 50',
            )
            _append_riveratlas_frame(df, parts)
    if not parts.hyriv:
        return _RiverAtlasColumns(
            hyriv=np.zeros(0, dtype=np.int32),
            next_down=np.zeros(0, dtype=np.int32),
            area=np.zeros(0, dtype=np.float32),
            order=np.zeros(0, dtype=np.int8),
            hybas=np.zeros(0, dtype=np.int64),
            geoms=np.empty(0, dtype=object),
        )
    hyriv = np.concatenate(parts.hyriv)
    _, unique_idx = np.unique(hyriv, return_index=True)
    return _RiverAtlasColumns(
        hyriv=hyriv[unique_idx],
        next_down=np.concatenate(parts.next_down)[unique_idx],
        area=np.concatenate(parts.area)[unique_idx],
        order=np.concatenate(parts.order)[unique_idx],
        hybas=np.concatenate(parts.hybas)[unique_idx],
        geoms=np.concatenate(parts.geoms)[unique_idx],
    )


def build_floodhub_pyramid(
    shp_path: Path,
    lut_path: Path | None = None,
) -> dict[str, Any]:
    """Build the zoom-stratified RiverATLAS / HydroRIVERS + FloodHub pyramid.

    Args:
        shp_path: Path to CC-BY-4.0 `RiverATLAS_v10` (`.gpkg`, `.geoparquet`,
            `.parquet`, `.shp`, `.gdb`, or regional shapefile directory) or
            `HydroRIVERS_v10.shp`.
        lut_path: Optional path to `hydrorivers_floodhub_v1.npz`. When absent,
            all reaches default to `has_forecast=False` with a warning.

    Returns:
        Dictionary containing `'levels'` and forecast-reach snap arrays.

    Raises:
        FileNotFoundError: If `shp_path` does not exist.
        ValueError: If `shp_path` or `lut_path` traverses a symlink or is
            invalid.
    """
    source_paths = resolve_riveratlas_vector_files(shp_path)

    t0 = time.time()
    hyriv, next_d, area, order, shp_hybas, geoms = _read_riveratlas_columns(
        source_paths
    )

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
    if _validate_nonneg_int(max_features, label='max_features') == 0:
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

    def _opt_col(key: str) -> list[Any] | None:
        arr = level.get(key)
        return arr[idx].tolist() if arr is not None else None

    fcs = _opt_col('has_forecast')
    is_floodhub = fcs is not None
    rids = _opt_col('river_id')
    hbs = _opt_col('hybas_l12') if is_floodhub else None
    ords = _opt_col('stream_order') if is_floodhub else None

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


def _extract_lat_sorted_points(  # noqa: PLR0913, PLR0917
    net: Mapping[str, Any],
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    min_area_km2: float,
    max_points: int,
    *,
    required_key: str,
    props_fn: Callable[[int], dict[str, Any]],
    extra_mask_fn: Callable[[int, int], np.ndarray] | None = None,
    deduplicate: bool = False,
    sub_bboxes: Sequence[tuple[float, float, float, float]] | None = None,
) -> list[dict[str, Any]]:
    """Extract capped points from latitude-sorted `reach_*` arrays."""
    if 'reach_lat' not in net or required_key not in net:
        return []
    hit = _filter_lat_sorted_reaches(
        net,
        min_lon,
        min_lat,
        max_lon,
        max_lat,
        min_area_km2,
        extra_mask_fn=extra_mask_fn,
        sub_bboxes=sub_bboxes,
    )
    if not hit.size:
        return []
    if deduplicate:
        hit = deduplicate_floodhub_by_hybas(net, hit)
    hit = _cap_by_area(hit, net['reach_area'][hit], max_points)
    return [
        {
            'lat': round(float(net['reach_lat'][i]), 4),
            'lon': round(float(net['reach_lon'][i]), 4),
            **props_fn(i),
            'upstream_area_km2': round(float(net['reach_area'][i]), 1),
            'has_forecast': True,
        }
        for i in hit.tolist()
    ]


def _floodhub_point_props(net: Mapping[str, Any], idx: int) -> dict[str, Any]:
    """Build FloodHub-specific identifier properties for reach `idx`."""
    hrids = net.get('reach_hyriv_id')
    return {
        'gauge_id': f'hybas_{int(net["reach_hybas_l12"][idx])}',
        'river_id': (
            f'HYRIV_{int(hrids[idx])}'
            if hrids is not None and int(hrids[idx]) > 0
            else None
        ),
    }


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
    _validate_nonneg_int(max_points, label='max_points')
    if net is None or max_points == 0:
        return []
    bbox_args = (min_lon, min_lat, max_lon, max_lat, min_area_km2, max_points)
    if model == 'glofas':
        return _glofas_prediction_points(net, *bbox_args, sub_bboxes=sub_bboxes)
    if model == 'floodhub':
        return _extract_lat_sorted_points(
            net,
            *bbox_args,
            required_key='reach_hybas_l12',
            extra_mask_fn=lambda i0, i1: net['reach_hybas_l12'][i0:i1] > 0,
            deduplicate=True,
            props_fn=lambda i: _floodhub_point_props(net, i),
            sub_bboxes=sub_bboxes,
        )
    return _extract_lat_sorted_points(
        net,
        *bbox_args,
        required_key='reach_linkno',
        props_fn=lambda i: {'river_id': int(net['reach_linkno'][i])},
        sub_bboxes=sub_bboxes,
    )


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

    Delegates to `openhydronet.maas.networks.resolve_cross_network_reaches`,
    rejecting out-of-range latitudes instead of clamping and populating
    `river_id` on direct FloodHub anchor entries for UI compatibility.
    """
    flat = parse_finite_float(lat)
    if flat is None or not (MIN_LAT <= flat <= MAX_LAT):
        return None
    norm_net = (
        network.strip().lower() or None if isinstance(network, str) else None
    )
    amin = (
        parse_finite_float(area_min_km2)
        if area_min_km2 not in (None, '')
        else None
    )
    fh_snapped = False

    def _wrapped_fh(
        *args: Any,  # noqa: ANN401
        **kwargs: Any,  # noqa: ANN401
    ) -> dict[str, Any] | None:
        nonlocal fh_snapped
        if snap_floodhub_fn is None:
            return None
        hit = snap_floodhub_fn(*args, **kwargs)
        fh_snapped = hit is not None
        return hit

    resolved = resolve_cross_network_reaches(
        flat,
        lon,
        upstream_area_km2,
        network=norm_net,
        river_id=river_id,
        gauge_id=gauge_id,
        area_min_km2=amin,
        snap_glofas_fn=snap_glofas_fn,
        snap_geoglows_fn=snap_geoglows_fn,
        snap_floodhub_fn=_wrapped_fh if snap_floodhub_fn is not None else None,
    )
    fh = resolved.get('floodhub') if resolved is not None else None
    if (
        isinstance(fh, dict)
        and not fh_snapped
        and 'reach_id' in fh
        and 'river_id' not in fh
    ):
        fh['river_id'] = fh['reach_id']
    return resolved


SHAPEFILE_SIDECAR_SUFFIXES: frozenset[str] = frozenset(
    {'.dbf', '.shx', '.prj', '.cpg', '.qix', '.sbn', '.sbx'}
)


def validate_shapefile_sidecars(
    path: Path, *, label: str = 'shapefile'
) -> Path:
    """Validate a `.shp` file and any case-variant sibling sidecar files."""
    if path.suffix.lower() != '.shp':
        return path
    resolved = validate_regular_file(path, label=label)
    try:
        with os.scandir(resolved.parent) as it:
            entries = sorted(it, key=lambda entry: entry.name)
    except FileNotFoundError:
        return resolved
    for entry in entries:
        entry_path = Path(entry.path)
        if (
            entry_path.stem == resolved.stem
            and entry_path.suffix.lower() in SHAPEFILE_SIDECAR_SUFFIXES
        ):
            validate_regular_file(
                entry_path,
                label=f'{label} sidecar ({entry_path.suffix})',
            )
    return resolved


def _check_single_river_candidate(cand: Path) -> Path | None:
    """Return validated `cand` if it is a readable vector source, else None."""
    if is_link_or_junction(cand):
        assert_no_symlink_components(
            cand, label='RiverATLAS / HydroRIVERS source'
        )
    if not is_readable_vector_source(cand):
        return None
    assert_no_symlink_components(cand, label='RiverATLAS / HydroRIVERS source')
    if cand.is_dir() and cand.suffix.lower() == '.gdb':
        _validate_gdb_dir(cand, label='RiverATLAS / HydroRIVERS FileGDB')
    return cand


def _check_regional_river_dir(cand_dir: Path, glob_pat: str) -> Path | None:
    """Return validated `cand_dir` if it holds matching regional shapefiles."""
    if is_link_or_junction(cand_dir):
        assert_no_symlink_components(cand_dir, label='RiverATLAS directory')
    if not cand_dir.is_dir():
        return None
    matches = sorted(cand_dir.glob(glob_pat))
    if not matches:
        return None
    assert_no_symlink_components(cand_dir, label='RiverATLAS directory')
    for match in matches:
        validate_regular_file(match, label='RiverATLAS / HydroRIVERS file')
    return cand_dir


def find_hydrorivers_shp(search_dirs: Sequence[Path]) -> Path | None:
    """Locate `RiverATLAS_v10` (CC-BY-4.0) or `HydroRIVERS_v10.shp`.

    Prefers open CC-BY-4.0 RiverATLAS v1.0 files and regional directories
    before falling back to `HydroRIVERS_v10.shp`.

    Args:
        search_dirs: Candidate root directories to inspect in priority order.

    Returns:
        First existing path to a RiverATLAS v1.0 or HydroRIVERS v1.0 source,
        or `None`.

    Raises:
        ValueError: If a discovered source path traverses a symlink.
    """
    ra_single_candidates: tuple[tuple[str, ...], ...] = tuple(
        (*sub, name)
        for sub in (
            ('riveratlas',),
            ('hydroatlas', 'riveratlas'),
            ('RiverATLAS_v10_shp',),
            (),
        )
        for name in RIVERATLAS_FILENAMES
    )
    ra_dir_candidates: tuple[tuple[str, ...], ...] = (
        ('riveratlas',),
        ('hydroatlas', 'riveratlas'),
        ('RiverATLAS_v10_shp',),
    )
    hr_single_candidates: tuple[tuple[str, ...], ...] = (
        ('HydroRIVERS_v10_shp', HYDRORIVERS_FILENAME),
        ('hydrorivers', HYDRORIVERS_FILENAME),
        (HYDRORIVERS_FILENAME,),
    )
    hr_dir_candidates: tuple[tuple[str, ...], ...] = (
        ('HydroRIVERS_v10_shp',),
        ('hydrorivers',),
    )
    for base in search_dirs:
        for rel in ra_single_candidates:
            hit = _check_single_river_candidate(base.joinpath(*rel))
            if hit is not None:
                return hit
        for rel in ra_dir_candidates:
            hit = _check_regional_river_dir(
                base.joinpath(*rel), RIVERATLAS_REGIONAL_GLOBS[0]
            )
            if hit is not None:
                return hit
        for rel in hr_single_candidates:
            hit = _check_single_river_candidate(base.joinpath(*rel))
            if hit is not None:
                return hit
        for rel in hr_dir_candidates:
            hit = _check_regional_river_dir(
                base.joinpath(*rel), RIVERATLAS_REGIONAL_GLOBS[1]
            )
            if hit is not None:
                return hit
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
        / MODEL_CANONICAL_SUBDIR[model]
        / f'{model}_network_v{CACHE_VERSION}.npz'
    )
    extra = {k: v for k, v in net.items() if k != 'levels'}
    save_network_pyramid(dest, net['levels'], pyramid_signature(table), **extra)
    return [len(lvl['offsets']) - 1 for lvl in net['levels']]


def _build_floodhub_from_root(root: Path) -> dict[str, Any]:
    """Locate HydroRIVERS sources under `root` (or parent) and build pyramid."""
    search_dirs = (root, root.parent)
    shp_path = find_hydrorivers_shp(search_dirs)
    if shp_path is None:
        raise FileNotFoundError(
            f'Missing RiverATLAS_v10 or HydroRIVERS_v10.shp under {root}'
        )
    return build_floodhub_pyramid(shp_path, find_floodhub_lut(search_dirs))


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
            and/or `riveratlas/` (`RiverATLAS_v10`) / `HydroRIVERS_v10_shp/` /
            `hydrorivers/`.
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
    resolved_out = validate_safe_directory(
        resolved_src if output_dir is None else output_dir,
        label='river_networks_dir' if output_dir is None else 'output_dir',
    )
    specs: dict[
        str, tuple[Callable[[], dict[str, Any]], Sequence[tuple[Any, ...]]]
    ] = {
        'glofas': (
            lambda: build_glofas_pyramid(
                resolved_src / MODEL_CANONICAL_SUBDIR['glofas']
            ),
            GLOFAS_LOD,
        ),
        'geoglows': (
            lambda: build_geoglows_pyramid(
                resolved_src / MODEL_CANONICAL_SUBDIR['geoglows']
            ),
            GEOGLOWS_LOD,
        ),
        'floodhub': (
            lambda: _build_floodhub_from_root(resolved_src),
            FLOODHUB_PYRAMID_LOD,
        ),
    }
    return {
        model: _save_model_pyramid(model, build_fn(), table, resolved_out)
        for model in normalize_requested_models(models)
        for build_fn, table in (specs[model],)
    }
