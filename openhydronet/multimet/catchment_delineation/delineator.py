# Copyright 2025 Google LLC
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

"""Pure DEM Flow-Direction Watershed Delineator.

Performs reverse-flow tree traversal on high-resolution (90m / 3 arc-second)
D8 flow-direction rasters (HydroSHEDS DIR / MERIT flwdir) with seamless
multi-tile boundary traversal across 5x5 degree tile boundaries and optional
expected-area-guided pour-point snapping.
"""

from __future__ import annotations

import ctypes
import gc
import logging
import math
import re
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
import rasterio.features
from rasterio.transform import from_origin
from shapely.geometry import MultiPolygon, Polygon, mapping, shape
from shapely.ops import unary_union

from openhydronet.multimet.catchment_delineation._c_bfs import get_c_bfs_lib
from openhydronet.multimet.catchment_delineation.config import (
    CELLS_PER_DEG,
    INFLOW_MAP,
    RES_DEG,
    TILE_CELLS,
    TILE_DEG,
)
from openhydronet.multimet.catchment_delineation.datasets import (
    HYDROSHEDS_90M,
    DemDataset,
    resolve_dem_dataset,
)
from openhydronet.multimet.catchment_delineation.gcs import (
    download_tile_from_gcs,
)
from openhydronet.multimet.catchment_delineation.tiles import (
    _min_tile_lat_top,
    is_coord_in_coverage,
    is_tile_in_coverage,
    latlon_to_tile_key,
    tile_key_to_filename,
)
from openhydronet.multimet.utils.gcs import is_gcs_path, normalize_gcs_path
from openhydronet.multimet.utils.storage import remove_created_cache_files

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

logger = logging.getLogger(__name__)

_SNAP_BFS_MAX_NODES: int = 5000
_SNAP_BFS_MAX_DEPTH: int = 100
_SNAP_DIST_PENALTY_WEIGHT: float = 2.0
_METERS_PER_DEGREE: float = 111000.0
_KM_PER_DEGREE: float = 111.0
_SMALL_AREA_THRESHOLD_KM2: float = 0.1
_COORD_SCALE: int = 10000
_AREA_HINT_MAX_WINDOW_CELLS: int = 80
_AREA_HINT_PROBE_CAP: int = 40000
_DOWNSTREAM_TRACE_STEPS: int = 250
_MAX_BOUNDARY_CROSSINGS: int = 200000
_TILE_STEP: int = round(TILE_DEG)
_MAX_POLEWARD_LAT: float = 85.0
_POLEWARD_LAT_MARGIN_DEG: float = 6.0
_MAX_LAT_CAP_FACTOR: float = 2.0
_COVERAGE_ABORT_CODE: int = -2
_PIXEL_INDEX_EPS: float = 1e-9
_GCS_URI_RE = re.compile(r'(?:gs|gcs)://[^\s\'",;:)\]]+')
_UNIX_PATH_RE = re.compile(
    r'(^|[\s\'",(=\[])/(?:[^\s\'",;:)\]]+/)*([^\s\'",;:)\]]+)'
)
_WIN_PATH_RE = re.compile(r'[A-Za-z]:\\(?:[^\s\'",;:)\]]+\\)*([^\s\'",;:)\]]+)')

_OUTFLOW_OFFSET: MappingProxyType[int, tuple[int, int]] = MappingProxyType(
    {
        1: (0, 1),
        2: (1, 1),
        4: (1, 0),
        8: (1, -1),
        16: (0, -1),
        32: (-1, -1),
        64: (-1, 0),
        128: (-1, 1),
    }
)

_OFFSETS_1D: tuple[tuple[int, int, int, np.uint8], ...] = tuple(
    (dr, dc, dr * TILE_CELLS + dc, np.uint8(req)) for dr, dc, req in INFLOW_MAP
)


@dataclass(frozen=True)
class _DelineationHit:
    """Resolved outlet cell and visited tile masks from DEM traversal."""

    outlet_lat: float
    outlet_lon: float
    row: int
    col: int
    start_key: tuple[int, int]
    snap_dist_m: float
    visited_tiles: dict[tuple[int, int], np.ndarray]
    total_accum: int


def _latlon_to_cell(
    lat: float, lon: float, tile_lat: float, tile_lon: float
) -> tuple[int, int]:
    """Map (lat, lon) to 0-indexed (row, col) using floor pixel indexing."""
    r = min(
        max(math.floor((tile_lat - lat) * CELLS_PER_DEG + _PIXEL_INDEX_EPS), 0),
        TILE_CELLS - 1,
    )
    c = min(
        max(math.floor((lon - tile_lon) * CELLS_PER_DEG + _PIXEL_INDEX_EPS), 0),
        TILE_CELLS - 1,
    )
    return r, c


def _cell_center_latlon(
    row: int, col: int, tile_lat: float, tile_lon: float
) -> tuple[float, float]:
    """Return the geographic center (lat, lon) of cell (row, col)."""
    return (
        tile_lat - (row + 0.5) / CELLS_PER_DEG,
        tile_lon + (col + 0.5) / CELLS_PER_DEG,
    )


def _approx_dist_m(
    lat: float, lon: float, other_lat: float, other_lon: float
) -> float:
    """Compute approximate local tangent-plane distance in meters."""
    return float(
        math.hypot(
            (other_lat - lat) * _METERS_PER_DEGREE,
            (other_lon - lon)
            * _METERS_PER_DEGREE
            * math.cos(math.radians(lat)),
        )
    )


class CatchmentCoverageError(ValueError):
    """Raised when a pour point or watershed fails coverage or area checks."""


class CatchmentAreaMismatchError(CatchmentCoverageError):
    """Raised when no channel matches a user-supplied expected_area_km2."""


def _format_delineation_method(dataset: DemDataset) -> str:
    """Return the canonical delineation_method label for a DEM dataset."""
    labels = {
        'hydrosheds_90m': (
            'DEM Digital Elevation Flow-Routing '
            '(90m HydroSHEDS Multi-Tile Seamless Grid)'
        ),
        'merit_hydro_90m': (
            'DEM Digital Elevation Flow-Routing '
            '(90m MERIT-Hydro Multi-Tile Seamless Grid)'
        ),
    }
    return labels.get(
        dataset.id, f'DEM Digital Elevation Flow-Routing ({dataset.name})'
    )


def _format_coord_tag(val: float, pos_prefix: str, neg_prefix: str) -> str:
    """Format one coordinate into a deterministic hemisphere-safe ID token."""
    if not math.isfinite(val):
        if math.isnan(val):
            return 'nan'
        return 'posinf' if val > 0 else 'neginf'
    hemi = pos_prefix if val >= 0 else neg_prefix
    return f'{hemi}{abs(round(val * _COORD_SCALE))}'


def _synthesize_catchment_id(lat: float, lon: float) -> str:
    """Synthesize a deterministic hemisphere-safe catchment ID."""
    lat_tag = _format_coord_tag(lat, 'n', 's')
    lon_tag = _format_coord_tag(lon, 'e', 'w')
    return f'catchment_dem_{lat_tag}_{lon_tag}'


def _replace_gcs_uri(match: re.Match[str]) -> str:
    """Replace a gs:// URI with its basename or a generic placeholder."""
    uri = match.group(0).rstrip('/')
    without_scheme = uri.split('://', 1)[1]
    if '/' in without_scheme:
        return without_scheme.rsplit('/', 1)[1] or '<gcs-path>'
    return '<gcs-path>'


def _sanitize_status_reason(reason: str) -> str:
    """Strip local filesystem paths and GCS bucket URIs from status strings."""
    cleaned = _GCS_URI_RE.sub(_replace_gcs_uri, reason)
    cleaned = _UNIX_PATH_RE.sub(r'\1\2', cleaned)
    return _WIN_PATH_RE.sub(r'\1', cleaned)


def build_missing_feature(  # noqa: PLR0913 - explicit public feature fields
    lat: float,
    lon: float,
    catchment_id: str | None,
    reason: str,
    *,
    dataset: DemDataset = HYDROSHEDS_90M,
    delineation_mode: str = 'dem_flow_direction',
) -> dict[str, Any]:
    """Build an explicit NaN/None Feature for missing or out-of-domain input."""
    resolved_id = (
        str(catchment_id).strip()
        if catchment_id is not None and str(catchment_id).strip()
        else _synthesize_catchment_id(lat, lon)
    )
    sanitized_reason = _sanitize_status_reason(reason)
    nan_val = float('nan')
    return {
        'type': 'Feature',
        'properties': {
            'catchment_id': resolved_id,
            'gauge_id': resolved_id,
            'area_km2': nan_val,
            'area': nan_val,
            'upstream_cells_count': None,
            'tiles_spanned_count': None,
            'grid_resolution': dataset.resolution_label,
            'dem_id': dataset.id,
            'dem_name': dataset.name,
            'outlet': {
                'input_latitude': lat,
                'input_longitude': lon,
                'latitude': nan_val,
                'longitude': nan_val,
                'reach_id': None,
                'snap_distance_m': nan_val,
            },
            'reach_attributes': None,
            'bbox': None,
            'delineation_method': _format_delineation_method(dataset),
            'delineation_mode': delineation_mode,
            'status': f'MISSING_DATA: {sanitized_reason}',
        },
        'geometry': None,
    }


def _trace_downstream_chain(
    grid: np.ndarray,
    tr: int,
    tc: int,
    max_steps: int = _DOWNSTREAM_TRACE_STEPS,
    *,
    radius_bound: tuple[int, int, float] | None = None,
) -> list[tuple[int, int]]:
    """Follow D8 flow directions downstream within the tile and radius."""
    cr, cc = tr, tc
    chain = [(cr, cc)]
    seen = {(cr, cc)}
    max_radius_sq = (
        None if radius_bound is None else float(radius_bound[2]) ** 2
    )
    for _ in range(max_steps):
        off = _OUTFLOW_OFFSET.get(int(grid[cr, cc]))
        if off is None:
            break
        nr, nc = cr + off[0], cc + off[1]
        if (
            not (0 <= nr < TILE_CELLS and 0 <= nc < TILE_CELLS)
            or (nr, nc) in seen
        ):
            break
        if radius_bound is not None and max_radius_sq is not None:
            dr = nr - radius_bound[0]
            dc = nc - radius_bound[1]
            if dr * dr + dc * dc > max_radius_sq:
                break
        seen.add((nr, nc))
        chain.append((nr, nc))
        cr, cc = nr, nc
    return chain


def _expand_wave_interior(
    grid_1d: np.ndarray, v_1d: np.ndarray, idx_arr: np.ndarray
) -> list[np.ndarray]:
    """Expand one BFS wave when all cells lie strictly inside tile interior."""
    next_parts: list[np.ndarray] = []
    for _, _, d_idx, req_val in _OFFSETS_1D:
        n_idx = idx_arr + d_idx
        hit = (grid_1d[n_idx] == req_val) & (~v_1d[n_idx])
        if np.any(hit):
            h_idx = n_idx[hit]
            v_1d[h_idx] = True
            next_parts.append(h_idx)
    return next_parts


def _expand_wave_boundary(
    grid_1d: np.ndarray,
    v_1d: np.ndarray,
    idx_arr: np.ndarray,
    crossings: list[tuple[int, int, int, int]],
) -> list[np.ndarray]:
    """Expand one BFS wave touching tile edges and record crossings."""
    r_arr = idx_arr // TILE_CELLS
    c_arr = idx_arr % TILE_CELLS
    next_parts: list[np.ndarray] = []
    for dr, dc, d_idx, req_val in _OFFSETS_1D:
        nr = r_arr + dr
        nc = c_arr + dc
        inside = (nr >= 0) & (nr < TILE_CELLS) & (nc >= 0) & (nc < TILE_CELLS)
        if np.any(inside):
            n_idx = idx_arr[inside] + d_idx
            hit = (grid_1d[n_idx] == req_val) & (~v_1d[n_idx])
            if np.any(hit):
                h_idx = n_idx[hit]
                v_1d[h_idx] = True
                next_parts.append(h_idx)
        if not np.all(inside):
            out = ~inside
            req_int = int(req_val)
            crossings.extend(
                (rr, cc, req_int, cc_src)
                for rr, cc, cc_src in zip(
                    nr[out].tolist(),
                    nc[out].tolist(),
                    c_arr[out].tolist(),
                    strict=True,
                )
            )
    return next_parts


def _expand_tile_numpy(
    grid: np.ndarray,
    v_mask: np.ndarray,
    seed_list: list[int],
    remaining_budget: int,
) -> tuple[int, list[tuple[int, int, int, int]] | None]:
    """Expand reverse-flow BFS inside one tile using NumPy wave operations."""
    grid_1d = grid.ravel()
    v_1d = v_mask.ravel()
    idx_arr = np.asarray(seed_list, dtype=np.int32)
    popped = 0
    crossings: list[tuple[int, int, int, int]] = []

    while idx_arr.size > 0:
        n_cur = int(idx_arr.size)
        if remaining_budget >= 0 and popped + n_cur > remaining_budget:
            return popped, None
        popped += n_cur

        r_arr = idx_arr // TILE_CELLS
        c_arr = idx_arr % TILE_CELLS
        all_interior = (
            int(r_arr.min()) > 0
            and int(r_arr.max()) < TILE_CELLS - 1
            and int(c_arr.min()) > 0
            and int(c_arr.max()) < TILE_CELLS - 1
        )
        next_parts = (
            _expand_wave_interior(grid_1d, v_1d, idx_arr)
            if all_interior
            else _expand_wave_boundary(grid_1d, v_1d, idx_arr, crossings)
        )
        if not next_parts:
            break
        idx_arr = (
            next_parts[0]
            if len(next_parts) == 1
            else np.concatenate(next_parts)
        )
    return popped, crossings


@dataclass(frozen=True)
class _AreaHintConfig:
    """Parameters governing area-hinted pour-point channel search."""

    expected_area_km2: float
    area_tolerance: float
    snap_window_cells: int
    max_cells: int | None


class _AreaHintSearcher:
    """Searches nearby D8 channels to match a target drainage area."""

    def __init__(
        self,
        delineator: DemDelineator,
        coord: tuple[float, float],
        config: _AreaHintConfig,
    ) -> None:
        self.delineator = delineator
        self.lat, self.lon = coord
        self.expected_area_km2 = config.expected_area_km2
        self.min_area = config.expected_area_km2 * max(
            0.05, 1.0 - config.area_tolerance
        )
        self.max_area = config.expected_area_km2 * (1.0 + config.area_tolerance)
        self.snap_window_cells = config.snap_window_cells

        abs_lat = abs(self.lat)
        cos_lat = max(0.05, math.cos(math.radians(abs_lat)))
        cell_area = (RES_DEG * _KM_PER_DEGREE) ** 2 * cos_lat
        exp_cells = config.expected_area_km2 / max(cell_area, 1e-6)
        min_cells = max(
            1,
            int(exp_cells * max(0.04, 0.95 * (1.0 - config.area_tolerance))),
        )
        poleward_lat = min(
            _MAX_POLEWARD_LAT, abs_lat + _POLEWARD_LAT_MARGIN_DEG
        )
        cos_pole = max(0.05, math.cos(math.radians(poleward_lat)))
        lat_factor = min(_MAX_LAT_CAP_FACTOR, max(1.0, cos_lat / cos_pole))
        hint_cap = (
            int(exp_cells * (1.15 + config.area_tolerance) * lat_factor) + 100
        )
        self.hint_cap = (
            min(hint_cap, config.max_cells)
            if config.max_cells is not None
            else hint_cap
        )
        self.probe_cap = min(min_cells, _AREA_HINT_PROBE_CAP)
        self.search_w = max(
            config.snap_window_cells, _AREA_HINT_MAX_WINDOW_CELLS
        )
        self.closest_area_seen = 0.0
        self.min_oversized_area_km2: float | None = None
        self.start_key: tuple[int, int] = (0, 0)
        self.lat_top: float = 0.0
        self.lon_left: float = 0.0
        self.rejected: np.ndarray = np.empty((0, 0), dtype=bool)

    def _record_oversized(self, area_km2: float) -> None:
        if (
            self.min_oversized_area_km2 is None
            or area_km2 < self.min_oversized_area_km2
        ):
            self.min_oversized_area_km2 = area_km2

    def _probe(
        self, r: int, c: int, limit: int
    ) -> tuple[dict[tuple[int, int], np.ndarray], int, float]:
        vt, cnt = self.delineator._traverse_upstream_bfs(  # noqa: SLF001
            self.start_key,
            (r, c),
            max_cells=limit,
            abort_on_limit=False,
            abort_on_coverage=False,
        )
        if cnt < 0:
            if cnt == -1 and limit >= self.hint_cap:
                self._record_oversized(self.max_area)
            return vt, cnt, -1.0
        area = _compute_visited_area_km2(vt)
        if area > self.max_area:
            self._record_oversized(area)
        if abs(area - self.expected_area_km2) < abs(
            self.closest_area_seen - self.expected_area_km2
        ):
            self.closest_area_seen = area
        return vt, cnt, area

    def _pack_hit(
        self,
        r: int,
        c: int,
        vt: dict[tuple[int, int], np.ndarray],
        cnt: int,
    ) -> _DelineationHit:
        out_lat, out_lon = _cell_center_latlon(
            r, c, self.lat_top, self.lon_left
        )
        return _DelineationHit(
            outlet_lat=out_lat,
            outlet_lon=out_lon,
            row=r,
            col=c,
            start_key=self.start_key,
            snap_dist_m=_approx_dist_m(self.lat, self.lon, out_lat, out_lon),
            visited_tiles=vt,
            total_accum=cnt,
        )

    def _bisect_chain(
        self,
        chain: list[tuple[int, int]],
        er: int,
        ec: int,
        vt_e: dict[tuple[int, int], np.ndarray],
        cnt_e: int,
    ) -> _DelineationHit:
        best = (er, ec, vt_e, cnt_e)
        lo, hi = 0, len(chain) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            mr, mc = chain[mid]
            vt_m, cnt_m, area_m = self._probe(mr, mc, self.hint_cap)
            if cnt_m < 0 or area_m > self.max_area:
                hi = mid - 1
            elif area_m >= self.min_area:
                best = (mr, mc, vt_m, cnt_m)
                hi = mid - 1
            else:
                lo = mid + 1
        return self._pack_hit(*best)

    def _mark_rejected(
        self,
        chain: list[tuple[int, int]],
        vt: dict[tuple[int, int], np.ndarray] | None = None,
    ) -> None:
        if vt is not None and self.start_key in vt:
            np.logical_or(self.rejected, vt[self.start_key], out=self.rejected)
        for rr, cc in chain:
            self.rejected[rr, cc] = True

    def _probe_chain_exit(
        self, chain: list[tuple[int, int]], er: int, ec: int
    ) -> tuple[_DelineationHit | None, bool]:
        """Probe chain exit cell; return (hit_or_None, was_resolved)."""
        skip_full = False
        if self.probe_cap > 1:
            vt_p, cnt_p, area_p = self._probe(er, ec, self.probe_cap)
            if cnt_p >= 0:
                if self.min_area <= area_p <= self.max_area:
                    return self._bisect_chain(chain, er, ec, vt_p, cnt_p), True
                if area_p < self.min_area:
                    self._mark_rejected(chain, vt_p)
                    return None, True
                skip_full = True
            elif cnt_p == _COVERAGE_ABORT_CODE:
                skip_full = True

        if not skip_full:
            vt_e, cnt_e, area_e = self._probe(er, ec, self.hint_cap)
            if cnt_e >= 0:
                if area_e < self.min_area:
                    self._mark_rejected(chain, vt_e)
                    return None, True
                if self.min_area <= area_e <= self.max_area:
                    return self._bisect_chain(chain, er, ec, vt_e, cnt_e), True
        return None, False

    def _evaluate_candidate(
        self, grid: np.ndarray, r0: int, c0: int, tr: int, tc: int
    ) -> _DelineationHit | None:
        chain = _trace_downstream_chain(
            grid, tr, tc, radius_bound=(r0, c0, float(self.search_w))
        )
        er, ec = chain[-1]
        if self.rejected[er, ec]:
            self._mark_rejected(chain)
            return None

        exit_hit, resolved = self._probe_chain_exit(chain, er, ec)
        if resolved:
            return exit_hit

        vt_t, cnt_t, area_t = self._probe(tr, tc, self.hint_cap)
        if cnt_t >= 0:
            if self.min_area <= area_t <= self.max_area:
                return self._pack_hit(tr, tc, vt_t, cnt_t)
            if area_t < self.min_area and self.start_key in vt_t:
                self.rejected |= vt_t[self.start_key]
        else:
            self._mark_rejected(chain)
        return None

    def search(self) -> _DelineationHit | None:
        """Return the closest matching _DelineationHit or None."""
        outlet_lat, outlet_lon, best_r, best_c, start_key, snap_dist_m = (
            self.delineator.snap_outlet(
                self.lat, self.lon, snap_window_cells=self.snap_window_cells
            )
        )
        self.start_key = start_key
        self.lat_top, self.lon_left = float(start_key[0]), float(start_key[1])

        vt0, cnt0, area0 = self._probe(best_r, best_c, self.hint_cap)
        if cnt0 >= 0 and self.min_area <= area0 <= self.max_area:
            return _DelineationHit(
                outlet_lat,
                outlet_lon,
                best_r,
                best_c,
                start_key,
                snap_dist_m,
                vt0,
                cnt0,
            )

        self.start_key = latlon_to_tile_key(
            self.lat, self.lon, dataset=self.delineator.dataset
        )
        self.lat_top, self.lon_left = (
            float(self.start_key[0]),
            float(self.start_key[1]),
        )
        r0, c0 = _latlon_to_cell(
            self.lat, self.lon, self.lat_top, self.lon_left
        )
        grid = self.delineator.get_tile(*self.start_key)
        r_min = max(0, r0 - self.search_w)
        r_max = min(TILE_CELLS - 1, r0 + self.search_w)
        c_min = max(0, c0 - self.search_w)
        c_max = min(TILE_CELLS - 1, c0 + self.search_w)

        rel_r, rel_c = np.nonzero(
            grid[r_min : r_max + 1, c_min : c_max + 1] > 0
        )
        cand_r, cand_c = rel_r + r_min, rel_c + c_min
        order = np.argsort(np.hypot(cand_r - r0, cand_c - c0), kind='stable')
        cand_r, cand_c = cand_r[order], cand_c[order]

        self.rejected = np.zeros((TILE_CELLS, TILE_CELLS), dtype=bool)
        if cnt0 >= 0 and 0.0 <= area0 < self.min_area and self.start_key in vt0:
            self.rejected |= vt0[self.start_key]

        for tr, tc in zip(cand_r.tolist(), cand_c.tolist(), strict=True):
            if self.rejected[tr, tc]:
                continue
            hit = self._evaluate_candidate(grid, r0, c0, tr, tc)
            if hit is not None:
                return hit
        return None


class DemDelineator:
    """Multi-tile DEM watershed delineator using D8 flow-direction rasters.

    Note:
        Instances reuse pre-allocated internal scratch buffers across BFS calls
        and are **not thread-safe**. Multi-threaded callers must guard each
        instance with a lock or use one instance per thread.
    """

    def __init__(  # noqa: PLR0913 - explicit tile source parameters
        self,
        tiles_dir: str | Path | None = None,
        *,
        dataset: DemDataset | str = HYDROSHEDS_90M,
        cache_tiles: bool = True,
        gcs_uri: str | None = None,
        cache_dir: str | Path | None = None,
        tile_fetcher: Callable[[int, int, Path], Path] | None = None,
    ) -> None:
        """Initialize the DEM delineator with explicit user-supplied paths."""
        self.dataset: DemDataset = resolve_dem_dataset(dataset)
        self.dem_id: str = self.dataset.id
        self.tile_fetcher = tile_fetcher

        if tiles_dir is not None and is_gcs_path(tiles_dir):
            if gcs_uri is not None:
                raise ValueError(
                    'Provide either a gs:// tiles_dir or gcs_uri, not both.'
                )
            gcs_uri = normalize_gcs_path(tiles_dir)
            tiles_dir = None

        if tiles_dir is not None and gcs_uri is not None:
            raise ValueError(
                'Provide either tiles_dir (local) or gcs_uri (GCS), not both.'
            )
        if tiles_dir is None and gcs_uri is None and tile_fetcher is None:
            raise ValueError(
                'An explicit tile source is required: pass tiles_dir '
                '(local directory) or gcs_uri + cache_dir (or tile_fetcher + '
                'cache_dir).'
            )

        if tiles_dir is not None:
            resolved_tiles = Path(tiles_dir).expanduser().resolve()
            if not resolved_tiles.is_dir():
                raise FileNotFoundError(
                    f'DEM tiles_dir does not exist: {resolved_tiles}'
                )
            self.tiles_dir: Path | None = resolved_tiles
            self.gcs_uri: str | None = None
            self.cache_dir: Path | None = (
                Path(cache_dir).expanduser().resolve() if cache_dir else None
            )
            self._created_cache_dir = False
        else:
            if cache_dir is None:
                raise ValueError(
                    'An explicit cache_dir is required when using gcs_uri '
                    'or tile_fetcher without tiles_dir.'
                )
            self.tiles_dir = None
            self.gcs_uri = (
                normalize_gcs_path(gcs_uri) if gcs_uri is not None else None
            )
            resolved_cache = Path(cache_dir).expanduser().resolve()
            self._created_cache_dir = not resolved_cache.exists()
            self.cache_dir = resolved_cache

        self.dataset_cache_dir: Path | None = (
            self.cache_dir / self.dataset.id
            if self.cache_dir is not None
            else None
        )
        self._created_dataset_cache_dir: bool = (
            not self.dataset_cache_dir.exists()
            if self.dataset_cache_dir is not None
            else False
        )
        self.cache_tiles = cache_tiles
        self._tile_cache: dict[tuple[int, int], np.ndarray] = {}
        self.created_cache_files: set[Path] = set()
        self._last_coverage_error: str | None = None
        self._c_buffers: (
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None
        ) = None

    def close_tile_cache(self) -> None:
        """Close all memory-mapped tile handles and clear the tile cache."""
        for arr in self._tile_cache.values():
            mmap_obj = getattr(arr, '_mmap', None)
            if mmap_obj is not None and not getattr(mmap_obj, 'closed', True):
                mmap_obj.close()
        self._tile_cache.clear()
        gc.collect()

    def clean_created_cache(self) -> None:
        """Delete only the tile files created in cache_dir by this instance."""
        self.close_tile_cache()
        remove_created_cache_files(
            self.created_cache_files,
            self.dataset_cache_dir,
            created_cache_dir=self._created_dataset_cache_dir,
        )
        if self._created_cache_dir and self.cache_dir is not None:
            remove_created_cache_files(
                set(),
                self.cache_dir,
                created_cache_dir=self._created_cache_dir,
            )

    def _fetch_missing_tile(
        self, tile_lat: int, tile_lon: int, tile_name: str
    ) -> Path | None:
        """Fetch a missing tile via ``tile_fetcher`` or ``gcs_uri``."""
        if self.tile_fetcher is not None:
            target_dir = self.dataset_cache_dir or self.tiles_dir
            if target_dir is None:
                raise RuntimeError('No target directory for tile_fetcher.')
            existed_before = (target_dir / tile_name).exists()
            fetched = self.tile_fetcher(tile_lat, tile_lon, target_dir)
            if fetched is None or not Path(fetched).is_file():
                return None
            dl_path = Path(fetched)
            resolved_dl = dl_path.resolve()
            if (
                not existed_before
                and self.dataset_cache_dir is not None
                and resolved_dl.is_relative_to(self.dataset_cache_dir)
            ):
                self.created_cache_files.add(resolved_dl)
            return dl_path

        if self.gcs_uri is not None:
            if self.dataset_cache_dir is None:
                raise RuntimeError(
                    'cache_dir must be set when gcs_uri is used.'
                )
            dl_kwargs: dict[str, Any] = {
                'created_files': self.created_cache_files,
            }
            if self.dataset.id != HYDROSHEDS_90M.id:
                dl_kwargs['dataset'] = self.dataset
            return download_tile_from_gcs(
                tile_lat,
                tile_lon,
                target_dir=self.dataset_cache_dir,
                source_uri=self.gcs_uri,
                **dl_kwargs,
            )
        return None

    def _resolve_tile_path(self, tile_lat: int, tile_lon: int) -> Path:
        """Locate an existing tile or fetch a missing tile into cache."""
        tile_name = tile_key_to_filename(tile_lat, tile_lon)
        for directory in (self.tiles_dir, self.dataset_cache_dir):
            if directory is not None:
                candidate = directory / tile_name
                if candidate.is_file():
                    return candidate

        try:
            dl_path = self._fetch_missing_tile(tile_lat, tile_lon, tile_name)
        except FileNotFoundError as exc:
            logger.warning(
                'Missing flow direction tile %s for (%s, %s): %s',
                tile_name,
                tile_lat,
                tile_lon,
                exc,
            )
            raise FileNotFoundError(
                f'Missing flow direction tile {tile_name} '
                f'for ({tile_lat}, {tile_lon}).'
            ) from exc
        if dl_path is None or not dl_path.is_file():
            raise FileNotFoundError(
                f'Missing flow direction tile {tile_name} '
                f'for ({tile_lat}, {tile_lon}).'
            )
        return dl_path

    def get_tile(self, lat_top: float, lon_left: float) -> np.ndarray:
        """Load a 5x5 degree (6000, 6000) uint8 tile array or raise."""
        tile_lat, tile_lon = round(lat_top), round(lon_left)
        key = (tile_lat, tile_lon)
        if self.cache_tiles and key in self._tile_cache:
            return self._tile_cache[key]

        tile_name = tile_key_to_filename(tile_lat, tile_lon)
        if not is_tile_in_coverage(tile_lat, tile_lon, dataset=self.dataset):
            raise CatchmentCoverageError(
                f'DEM tile {tile_name} is outside the {self.dataset.name} '
                f'coverage domain ({self.dataset.min_lat}° to '
                f'{self.dataset.max_lat}° latitude, {self.dataset.min_lon}° '
                f'to {self.dataset.max_lon}° longitude).'
            )

        tile_path = self._resolve_tile_path(tile_lat, tile_lon)
        arr = np.load(tile_path, mmap_mode='r', allow_pickle=False)
        if arr.shape != (TILE_CELLS, TILE_CELLS) or arr.dtype != np.uint8:
            logger.error(
                'Invalid DEM tile %s: expected shape (%d, %d) and dtype '
                'uint8, got shape %s and dtype %s.',
                tile_path,
                TILE_CELLS,
                TILE_CELLS,
                arr.shape,
                arr.dtype,
            )
            raise ValueError(
                f'Invalid DEM tile {tile_path.name}: expected shape '
                f'({TILE_CELLS}, {TILE_CELLS}) and dtype uint8, '
                f'got shape {arr.shape} and dtype {arr.dtype}.'
            )
        if self.cache_tiles:
            self._tile_cache[key] = arr
        return arr

    def _check_coord_coverage(self, lat: float, lon: float) -> str | None:
        """Return error message if (lat, lon) is non-finite or out of range."""
        if not (math.isfinite(lat) and math.isfinite(lon)):
            return (
                f'Pour point coordinates ({lat}, {lon}) are missing or '
                'non-finite. Catchment cannot be delineated.'
            )
        if not is_coord_in_coverage(lat, lon, dataset=self.dataset):
            return (
                f'Pour point coordinates ({lat:.4f}, {lon:.4f}) are outside '
                f'the global DEM coverage domain ({self.dataset.min_lat}° to '
                f'{self.dataset.max_lat}° latitude, {self.dataset.min_lon}° '
                f'to {self.dataset.max_lon}° longitude). Catchment cannot be '
                'delineated.'
            )
        return None

    def _build_snap_patch(
        self,
        start_key: tuple[int, int],
        start_grid: np.ndarray,
        bounds: tuple[int, int, int, int],
    ) -> tuple[np.ndarray, set[tuple[int, int]]]:
        """Stitch a local uint8 D8 patch across any adjacent tiles needed."""
        r_min, r_max, c_min, c_max = bounds
        start_lat, start_lon = start_key
        patch = np.zeros((r_max - r_min + 1, c_max - c_min + 1), dtype=np.uint8)
        loaded_tiles: set[tuple[int, int]] = {start_key}

        min_tr = math.floor(r_min / TILE_CELLS)
        max_tr = math.floor(r_max / TILE_CELLS)
        min_tc = math.floor(c_min / TILE_CELLS)
        max_tc = math.floor(c_max / TILE_CELLS)

        for dt_r in range(min_tr, max_tr + 1):
            for dt_c in range(min_tc, max_tc + 1):
                nt_lat = start_lat - dt_r * _TILE_STEP
                nt_lon = start_lon + dt_c * _TILE_STEP
                nkey = (nt_lat, nt_lon)
                if nkey == start_key:
                    tile_grid = start_grid
                else:
                    if not is_tile_in_coverage(
                        nt_lat, nt_lon, dataset=self.dataset
                    ):
                        continue
                    try:
                        tile_grid = self.get_tile(nt_lat, nt_lon)
                    except (FileNotFoundError, CatchmentCoverageError):
                        continue
                    loaded_tiles.add(nkey)

                tile_r0 = dt_r * TILE_CELLS
                tile_c0 = dt_c * TILE_CELLS
                ir0 = max(r_min, tile_r0)
                ir1 = min(r_max + 1, tile_r0 + TILE_CELLS)
                ic0 = max(c_min, tile_c0)
                ic1 = min(c_max + 1, tile_c0 + TILE_CELLS)
                patch[ir0 - r_min : ir1 - r_min, ic0 - c_min : ic1 - c_min] = (
                    tile_grid[
                        ir0 - tile_r0 : ir1 - tile_r0,
                        ic0 - tile_c0 : ic1 - tile_c0,
                    ]
                )
        return patch, loaded_tiles

    def _snap_on_stitched_patch(
        self,
        start_key: tuple[int, int],
        start_grid: np.ndarray,
        origin_cell: tuple[int, int],
        snap_window_cells: int,
    ) -> tuple[int, int, tuple[int, int]]:
        """Score snap candidates on a stitched multi-tile patch."""
        r0, c0 = origin_cell
        start_lat, start_lon = start_key
        pad = snap_window_cells + _SNAP_BFS_MAX_DEPTH
        r_min, r_max = r0 - pad, r0 + pad
        c_min, c_max = c0 - pad, c0 + pad
        patch, loaded_tiles = self._build_snap_patch(
            start_key, start_grid, (r_min, r_max, c_min, c_max)
        )

        best_tr_g, best_tc_g, best_score = r0, c0, -1.0
        for dr in range(-snap_window_cells, snap_window_cells + 1):
            for dc in range(-snap_window_cells, snap_window_cells + 1):
                tr_g, tc_g = r0 + dr, c0 + dc
                cand_dt_r, _ = divmod(tr_g, TILE_CELLS)
                cand_dt_c, _ = divmod(tc_g, TILE_CELLS)
                cand_key = (
                    start_lat - cand_dt_r * _TILE_STEP,
                    start_lon + cand_dt_c * _TILE_STEP,
                )
                if cand_key not in loaded_tiles:
                    continue
                cnt = _local_upstream_count(patch, tr_g - r_min, tc_g - c_min)
                penalty = float(math.hypot(dr, dc)) * _SNAP_DIST_PENALTY_WEIGHT
                if cnt - penalty > best_score:
                    best_score = cnt - penalty
                    best_tr_g, best_tc_g = tr_g, tc_g

        best_dt_r, best_r = divmod(best_tr_g, TILE_CELLS)
        best_dt_c, best_c = divmod(best_tc_g, TILE_CELLS)
        best_key = (
            start_lat - best_dt_r * _TILE_STEP,
            start_lon + best_dt_c * _TILE_STEP,
        )
        return best_r, best_c, best_key

    def snap_outlet(
        self, lat: float, lon: float, snap_window_cells: int = 12
    ) -> tuple[float, float, int, int, tuple[int, int], float]:
        """Snap input coordinates to the nearest channel outlet cell."""
        cov_err = self._check_coord_coverage(lat, lon)
        if cov_err is not None:
            raise CatchmentCoverageError(cov_err)

        start_key = latlon_to_tile_key(lat, lon, dataset=self.dataset)
        lat_top, lon_left = float(start_key[0]), float(start_key[1])
        r0, c0 = _latlon_to_cell(lat, lon, lat_top, lon_left)
        start_grid = self.get_tile(*start_key)

        if snap_window_cells <= 0:
            best_r, best_c, best_key = r0, c0, start_key
        else:
            pad = snap_window_cells + _SNAP_BFS_MAX_DEPTH
            fits_single_tile = (
                r0 - pad >= 0
                and r0 + pad < TILE_CELLS
                and c0 - pad >= 0
                and c0 + pad < TILE_CELLS
            )
            if fits_single_tile:
                best_r, best_c, best_score = r0, c0, -1.0
                for dr in range(-snap_window_cells, snap_window_cells + 1):
                    for dc in range(-snap_window_cells, snap_window_cells + 1):
                        tr, tc = r0 + dr, c0 + dc
                        cnt = _local_upstream_count(start_grid, tr, tc)
                        penalty = (
                            float(math.hypot(dr, dc))
                            * _SNAP_DIST_PENALTY_WEIGHT
                        )
                        if cnt - penalty > best_score:
                            best_score = cnt - penalty
                            best_r, best_c = tr, tc
                best_key = start_key
            else:
                best_r, best_c, best_key = self._snap_on_stitched_patch(
                    start_key, start_grid, (r0, c0), snap_window_cells
                )

        outlet_lat, outlet_lon = _cell_center_latlon(
            best_r, best_c, float(best_key[0]), float(best_key[1])
        )
        snap_dist_m = _approx_dist_m(lat, lon, outlet_lat, outlet_lon)
        return outlet_lat, outlet_lon, best_r, best_c, best_key, snap_dist_m

    def _format_out_of_coverage_msg(
        self, nt_lat: int, nt_lon: int, t_lon: int, cc_src: int
    ) -> str:
        min_tile_lat_top = _min_tile_lat_top(self.dataset)
        lon_str = f'{t_lon + cc_src * RES_DEG:.4f}°'
        if nt_lat > round(self.dataset.max_lat):
            return (
                'Watershed extends north past the DEM coverage boundary '
                f'({self.dataset.max_lat}°N) at longitude {lon_str}. '
                'Delineation stopped to prevent returning a partial catchment.'
            )
        if nt_lat < min_tile_lat_top:
            return (
                'Watershed extends south past the DEM coverage boundary '
                f'({abs(self.dataset.min_lat)}°S) at longitude {lon_str}. '
                'Delineation stopped to prevent returning a partial catchment.'
            )
        return (
            'Watershed extends past the longitude domain boundary into tile '
            f'({nt_lat}, {nt_lon}). Delineation stopped to prevent returning '
            'a partial catchment.'
        )

    def _expand_tile_c(
        self,
        lib: ctypes.CDLL,
        grid: np.ndarray,
        v_mask: np.ndarray,
        seed_list: list[int],
        remaining_budget: int,
    ) -> tuple[int, list[tuple[int, int, int, int]] | None]:
        """Run C BFS inside one tile and return (popped, boundary_crossings)."""
        if self._c_buffers is None:
            self._c_buffers = (
                np.empty(TILE_CELLS * TILE_CELLS, dtype=np.int32),
                np.empty(_MAX_BOUNDARY_CROSSINGS, dtype=np.int32),
                np.empty(_MAX_BOUNDARY_CROSSINGS, dtype=np.int32),
                np.empty(_MAX_BOUNDARY_CROSSINGS, dtype=np.uint8),
            )
        q_buf, b_r, b_c, b_req = self._c_buffers

        c_grid = np.ascontiguousarray(grid, dtype=np.uint8)
        q_len = len(seed_list)
        q_buf[:q_len] = seed_list
        out_b = ctypes.c_int32(0)
        u8_p = ctypes.POINTER(ctypes.c_uint8)
        i32_p = ctypes.POINTER(ctypes.c_int32)
        popped = int(
            lib.bfs_tile_c(
                c_grid.ctypes.data_as(u8_p),
                v_mask.ctypes.data_as(u8_p),
                q_buf.ctypes.data_as(i32_p),
                q_len,
                b_r.ctypes.data_as(i32_p),
                b_c.ctypes.data_as(i32_p),
                b_req.ctypes.data_as(u8_p),
                _MAX_BOUNDARY_CROSSINGS,
                ctypes.byref(out_b),
                remaining_budget,
            )
        )
        if out_b.value < 0:
            return popped, None
        n_cross = int(out_b.value)
        return popped, [
            (rr, cc, req_val, max(0, min(TILE_CELLS - 1, cc)))
            for rr, cc, req_val in zip(
                b_r[:n_cross].tolist(),
                b_c[:n_cross].tolist(),
                b_req[:n_cross].tolist(),
                strict=True,
            )
        ]

    def _enqueue_boundary_crossing(
        self,
        tile_key: tuple[int, int],
        crossing: tuple[int, int, int, int],
        visited_tiles: dict[tuple[int, int], np.ndarray],
        next_seeds: dict[tuple[int, int], list[int]],
        *,
        abort_on_coverage: bool,
    ) -> bool:
        """Translate one tile-edge crossing into the neighbor tile seed list."""
        t_lat, t_lon = tile_key
        rr, cc, req_val, cc_src = crossing
        nt_lat, nt_lon = t_lat, t_lon
        if rr < 0:
            rr, nt_lat = rr + TILE_CELLS, nt_lat + _TILE_STEP
        elif rr >= TILE_CELLS:
            rr, nt_lat = rr - TILE_CELLS, nt_lat - _TILE_STEP
        if cc < 0:
            cc, nt_lon = cc + TILE_CELLS, nt_lon - _TILE_STEP
        elif cc >= TILE_CELLS:
            cc, nt_lon = cc - TILE_CELLS, nt_lon + _TILE_STEP

        if not is_tile_in_coverage(nt_lat, nt_lon, dataset=self.dataset):
            msg = self._format_out_of_coverage_msg(
                nt_lat, nt_lon, t_lon, cc_src
            )
            self._last_coverage_error = msg
            if abort_on_coverage:
                raise CatchmentCoverageError(msg)
            return False

        nkey = (nt_lat, nt_lon)
        ngrid = self.get_tile(*nkey)
        nv_mask = visited_tiles.setdefault(
            nkey, np.zeros((TILE_CELLS, TILE_CELLS), dtype=bool)
        )
        if not nv_mask[rr, cc] and ngrid[rr, cc] == req_val:
            nv_mask[rr, cc] = True
            next_seeds.setdefault(nkey, []).append(rr * TILE_CELLS + cc)
        return True

    def _traverse_upstream_bfs(
        self,
        start_key: tuple[int, int],
        start_cell: tuple[int, int],
        *,
        max_cells: int | None = None,
        abort_on_limit: bool = True,
        abort_on_coverage: bool = True,
    ) -> tuple[dict[tuple[int, int], np.ndarray], int]:
        """Run unified multi-tile reverse-flow BFS (C or NumPy backend)."""
        if max_cells is not None and max_cells < 0:
            raise ValueError(
                f'max_cells must be non-negative or None, got {max_cells}.'
            )
        self._last_coverage_error = None
        c_lib = get_c_bfs_lib()

        best_r, best_c = start_cell
        visited_tiles: dict[tuple[int, int], np.ndarray] = {
            start_key: np.zeros((TILE_CELLS, TILE_CELLS), dtype=bool)
        }
        visited_tiles[start_key][best_r, best_c] = True
        seeds: dict[tuple[int, int], list[int]] = {
            start_key: [best_r * TILE_CELLS + best_c]
        }
        total_accum = 0

        while seeds:
            next_seeds: dict[tuple[int, int], list[int]] = {}
            for tile_key, seed_list in seeds.items():
                grid = self.get_tile(*tile_key)
                v_mask = visited_tiles[tile_key]
                rem = -1 if max_cells is None else (max_cells - total_accum)
                popped, crossings = (
                    self._expand_tile_c(c_lib, grid, v_mask, seed_list, rem)
                    if c_lib is not None
                    else _expand_tile_numpy(grid, v_mask, seed_list, rem)
                )
                total_accum += popped
                if crossings is None:
                    msg = (
                        f'Watershed exceeded max_cells={max_cells}. '
                        'Delineation aborted to prevent returning a '
                        'truncated catchment.'
                    )
                    self._last_coverage_error = msg
                    if abort_on_limit:
                        raise CatchmentCoverageError(msg)
                    return {}, -1
                for crossing in crossings:
                    if not self._enqueue_boundary_crossing(
                        tile_key,
                        crossing,
                        visited_tiles,
                        next_seeds,
                        abort_on_coverage=abort_on_coverage,
                    ):
                        return {}, _COVERAGE_ABORT_CODE
            seeds = next_seeds

        return visited_tiles, total_accum

    def _delineate_with_area_hint(  # noqa: PLR0913 - internal area-hint entry
        self,
        lat: float,
        lon: float,
        expected_area_km2: float,
        *,
        area_tolerance: float,
        snap_window_cells: int,
        max_cells: int | None,
        catchment_id: str | None,
        raise_on_mismatch: bool = True,
    ) -> _DelineationHit | None:
        """Find the nearest pour-point cell matching expected_area_km2."""
        if not math.isfinite(expected_area_km2) or expected_area_km2 <= 0.0:
            msg = (
                f'[AREA HINT FAILURE] Catchment {catchment_id or ""} at '
                f'({lat}, {lon}): expected_area_km2={expected_area_km2} must '
                'be a positive finite number.'
            )
            logger.error(msg)
            self._last_coverage_error = msg
            if raise_on_mismatch:
                raise CatchmentAreaMismatchError(msg)
            return None

        searcher = _AreaHintSearcher(
            self,
            (lat, lon),
            _AreaHintConfig(
                expected_area_km2=expected_area_km2,
                area_tolerance=area_tolerance,
                snap_window_cells=snap_window_cells,
                max_cells=max_cells,
            ),
        )
        hit = searcher.search()
        if hit is not None:
            return hit

        oversized_note = (
            f'; a larger channel (> {searcher.min_oversized_area_km2:.2f} km2) '
            'also exceeded the allowed maximum'
            if searcher.min_oversized_area_km2 is not None
            else ''
        )
        msg = (
            f'[AREA HINT FAILURE] Catchment {catchment_id or "unnamed"} at '
            f'({lat:.4f}, {lon:.4f}) failed '
            f'expected_area_km2={expected_area_km2:.2f} km2 '
            f'(allowed range [{searcher.min_area:.2f}, '
            f'{searcher.max_area:.2f}] km2; closest candidate '
            f'found={searcher.closest_area_seen:.2f} km2 within '
            f'{searcher.search_w}-cell search window{oversized_note}). '
            'Refusing to output a polygon.'
        )
        logger.error(msg)
        self._last_coverage_error = msg
        if raise_on_mismatch:
            raise CatchmentAreaMismatchError(msg)
        return None

    def _build_feature_from_hit(
        self,
        *,
        lat: float,
        lon: float,
        hit: _DelineationHit,
        simplify_tolerance: float | None,
        catchment_id: str | None,
    ) -> dict[str, Any]:
        """Vectorize visited tile masks and assemble the GeoJSON Feature."""
        total_area_km2 = _compute_visited_area_km2(hit.visited_tiles)
        tol = (
            RES_DEG * 0.4 if simplify_tolerance is None else simplify_tolerance
        )
        non_empty_tiles = [
            (t_lat, t_lon, mask)
            for (t_lat, t_lon), mask in hit.visited_tiles.items()
            if mask.any()
        ]
        if not non_empty_tiles:
            raise RuntimeError(
                'Failed to vectorize delineated catchment mask into a polygon.'
            )
        per_tile_tol = tol if len(non_empty_tiles) == 1 else 0.0
        tile_polys = [
            self._vectorize_tile_mask(
                mask, float(t_lat), float(t_lon), per_tile_tol
            )
            for t_lat, t_lon, mask in non_empty_tiles
        ]
        if len(tile_polys) == 1:
            poly: Polygon | MultiPolygon = tile_polys[0]
        else:
            unioned = unary_union(tile_polys)
            if not unioned.is_valid:
                unioned = unioned.buffer(0)
            poly = unioned.simplify(tol) if tol else unioned

        b0, b1, b2, b3 = poly.bounds
        if catchment_id is None:
            catchment_id = _synthesize_catchment_id(
                hit.outlet_lat, hit.outlet_lon
            )
        return {
            'type': 'Feature',
            'properties': {
                'catchment_id': catchment_id,
                'gauge_id': catchment_id,
                'area_km2': total_area_km2,
                'area': total_area_km2,
                'upstream_cells_count': int(hit.total_accum),
                'tiles_spanned_count': len(tile_polys),
                'grid_resolution': self.dataset.resolution_label,
                'dem_id': self.dataset.id,
                'dem_name': self.dataset.name,
                'outlet': {
                    'input_latitude': lat,
                    'input_longitude': lon,
                    'latitude': round(hit.outlet_lat, 5),
                    'longitude': round(hit.outlet_lon, 5),
                    'reach_id': f'DEM_{int(hit.row)}_{int(hit.col)}',
                    'snap_distance_m': round(hit.snap_dist_m, 1),
                },
                'reach_attributes': {
                    'reach_id': f'DEM_CELL_{int(hit.row)}_{int(hit.col)}',
                    'dataset': 'dem_flow_direction',
                    'upstream_area_km2': total_area_km2,
                },
                'bbox': {
                    'min_lon': round(float(b0), 5),
                    'min_lat': round(float(b1), 5),
                    'max_lon': round(float(b2), 5),
                    'max_lat': round(float(b3), 5),
                },
                'delineation_method': _format_delineation_method(self.dataset),
                'delineation_mode': 'dem_flow_direction',
                'status': 'SUCCESS',
            },
            'geometry': mapping(poly),
        }

    def delineate_safe(  # noqa: PLR0913, PLR0917 - mirrors delineate() API
        self,
        lat: float,
        lon: float,
        snap_window_cells: int = 12,
        max_cells: int | None = None,
        simplify_tolerance: float | None = None,
        catchment_id: str | None = None,
        expected_area_km2: float | None = None,
        area_tolerance: float = 0.50,
        *,
        strict: bool = False,
    ) -> tuple[dict[str, Any] | None, str | None]:
        """Delineate a catchment, returning ``(feature, error_message)``.

        When ``strict`` is False (default), coverage, area-hint, and
        ``max_cells`` failures return ``(None, error_message)`` instead of
        raising ``CatchmentCoverageError``. Missing tiles
        (``FileNotFoundError``) and unexpected runtime errors always propagate.
        When ``strict`` is True, coverage and area-hint errors raise directly.
        """
        if not strict:
            cov_err = self._check_coord_coverage(lat, lon)
            if cov_err is not None:
                return None, cov_err

        if expected_area_km2 is not None:
            hit = self._delineate_with_area_hint(
                lat,
                lon,
                expected_area_km2,
                area_tolerance=area_tolerance,
                snap_window_cells=snap_window_cells,
                max_cells=max_cells,
                catchment_id=catchment_id,
                raise_on_mismatch=strict,
            )
            if hit is None:
                return None, self._last_coverage_error or 'Area hint mismatch.'
        else:
            out_lat, out_lon, best_r, best_c, start_key, snap_dist_m = (
                self.snap_outlet(lat, lon, snap_window_cells=snap_window_cells)
            )
            visited_tiles, total_accum = self._traverse_upstream_bfs(
                start_key,
                (best_r, best_c),
                max_cells=max_cells,
                abort_on_limit=strict,
                abort_on_coverage=strict,
            )
            if total_accum < 0:
                return (
                    None,
                    self._last_coverage_error
                    or 'Watershed exceeded coverage or cell limit.',
                )
            hit = _DelineationHit(
                out_lat,
                out_lon,
                best_r,
                best_c,
                start_key,
                snap_dist_m,
                visited_tiles,
                total_accum,
            )

        feat = self._build_feature_from_hit(
            lat=lat,
            lon=lon,
            hit=hit,
            simplify_tolerance=simplify_tolerance,
            catchment_id=catchment_id,
        )
        return feat, None

    def delineate_or_missing(  # noqa: PLR0913, PLR0917 - mirrors delineate()
        self,
        lat: float,
        lon: float,
        snap_window_cells: int = 12,
        max_cells: int | None = None,
        simplify_tolerance: float | None = None,
        catchment_id: str | None = None,
        expected_area_km2: float | None = None,
        area_tolerance: float = 0.50,
    ) -> dict[str, Any]:
        """Delineate a catchment or return a MISSING_DATA Feature on error."""
        try:
            feat, err_msg = self.delineate_safe(
                lat=lat,
                lon=lon,
                snap_window_cells=snap_window_cells,
                max_cells=max_cells,
                simplify_tolerance=simplify_tolerance,
                catchment_id=catchment_id,
                expected_area_km2=expected_area_km2,
                area_tolerance=area_tolerance,
            )
        except (CatchmentCoverageError, FileNotFoundError) as exc:
            feat, err_msg = None, str(exc)

        if feat is not None:
            return feat
        reason = err_msg or 'Out of coverage'
        logger.warning(
            'Catchment %s at (%s, %s) failed delineation: %s',
            catchment_id or f'{lat},{lon}',
            lat,
            lon,
            reason,
        )
        return build_missing_feature(
            lat, lon, catchment_id, reason, dataset=self.dataset
        )

    def delineate(  # noqa: PLR0913, PLR0917 - explicit delineation options
        self,
        lat: float,
        lon: float,
        snap_window_cells: int = 12,
        max_cells: int | None = None,
        simplify_tolerance: float | None = None,
        catchment_id: str | None = None,
        expected_area_km2: float | None = None,
        area_tolerance: float = 0.50,
    ) -> dict[str, Any]:
        """Delineate the upstream catchment draining to ``(lat, lon)``.

        Args:
            lat: Pour-point latitude in decimal degrees (WGS84).
            lon: Pour-point longitude in decimal degrees (WGS84).
            snap_window_cells: Half-width of the local pour-point snap window
                in 3-arc-second DEM cells (0 disables snapping).
            max_cells: Optional upper bound on upstream DEM cells before
                aborting with ``CatchmentCoverageError``.
            simplify_tolerance: Optional polygon simplification tolerance in
                degrees (defaults to ``0.4 * RES_DEG``).
            catchment_id: Optional identifier stored in ``catchment_id`` and
                ``gauge_id`` properties.
            expected_area_km2: Optional target drainage area in km² used to
                guide channel selection within the search window.
            area_tolerance: Relative tolerance around ``expected_area_km2``
                (e.g. ``0.50`` allows ±50%).

        Returns:
            GeoJSON Feature dict with polygon ``geometry`` and ``properties``
            including ``catchment_id``, ``gauge_id``, ``area_km2``,
            ``upstream_cells_count``, ``tiles_spanned_count``, ``outlet``,
            ``bbox``, and ``status``.
        """
        feat, _ = self.delineate_safe(
            lat=lat,
            lon=lon,
            snap_window_cells=snap_window_cells,
            max_cells=max_cells,
            simplify_tolerance=simplify_tolerance,
            catchment_id=catchment_id,
            expected_area_km2=expected_area_km2,
            area_tolerance=area_tolerance,
            strict=True,
        )
        if feat is None:
            raise CatchmentCoverageError(
                self._last_coverage_error
                or f'Failed to delineate catchment at ({lat}, {lon}).'
            )
        return feat

    delineate_point = delineate

    def delineate_batch(  # noqa: PLR0913, PLR0917 - explicit batch options
        self,
        coords: Iterable[tuple[float, float]],
        ids: Iterable[str | None] | None = None,
        snap_window_cells: int = 12,
        max_cells: int | None = None,
        simplify_tolerance: float | None = None,
        expected_areas_km2: Iterable[float | None] | None = None,
        area_tolerance: float = 0.50,
    ) -> dict[str, Any]:
        """Delineate catchments for multiple coordinates."""
        coords_list = list(coords)
        ids_list = list(ids) if ids is not None else [None] * len(coords_list)
        areas_list = (
            list(expected_areas_km2)
            if expected_areas_km2 is not None
            else [None] * len(coords_list)
        )
        features = [
            self.delineate_or_missing(
                lat=lat,
                lon=lon,
                snap_window_cells=snap_window_cells,
                max_cells=max_cells,
                simplify_tolerance=simplify_tolerance,
                catchment_id=cid,
                expected_area_km2=exp_area,
                area_tolerance=area_tolerance,
            )
            for (lat, lon), cid, exp_area in zip(
                coords_list, ids_list, areas_list, strict=True
            )
        ]
        return {'type': 'FeatureCollection', 'features': features}

    def _vectorize_tile_mask(
        self,
        mask: np.ndarray,
        lat_top: float,
        lon_left: float,
        simplify_tolerance: float,
    ) -> Polygon | MultiPolygon:
        """Convert a 2D boolean tile mask into a simplified Shapely polygon."""
        row_indices = np.where(mask.any(axis=1))[0]
        col_indices = np.where(mask.any(axis=0))[0]
        if row_indices.size == 0 or col_indices.size == 0:
            raise ValueError('Cannot vectorize an empty tile mask.')

        min_r, max_r = int(row_indices[0]), int(row_indices[-1])
        min_c, max_c = int(col_indices[0]), int(col_indices[-1])
        sub_mask = mask[min_r : max_r + 1, min_c : max_c + 1]
        transform = from_origin(
            lon_left + min_c * RES_DEG,
            lat_top - min_r * RES_DEG,
            RES_DEG,
            RES_DEG,
        )
        polys = [
            shape(geom)
            for geom, val in rasterio.features.shapes(
                sub_mask.astype(np.uint8), mask=sub_mask, transform=transform
            )
            if val == 1
        ]
        if not polys:
            raise RuntimeError(
                'rasterio.features.shapes produced no polygons for non-empty '
                'mask.'
            )
        poly = polys[0] if len(polys) == 1 else unary_union(polys)
        if not poly.is_valid:
            poly = poly.buffer(0)
        return poly.simplify(simplify_tolerance) if simplify_tolerance else poly


def _local_upstream_count(grid: np.ndarray, tr: int, tc: int) -> int:
    """Count bounded local upstream cells for pour-point snap scoring."""
    n_rows, n_cols = grid.shape
    sq: deque[tuple[int, int, int]] = deque([(tr, tc, 0)])
    svis = {(tr, tc)}
    cnt = 0
    while sq and cnt < _SNAP_BFS_MAX_NODES:
        cr, cc, depth = sq.popleft()
        cnt += 1
        if depth >= _SNAP_BFS_MAX_DEPTH:
            continue
        for d_r, d_c, req in INFLOW_MAP:
            nr, nc = cr + d_r, cc + d_c
            if (
                0 <= nr < n_rows
                and 0 <= nc < n_cols
                and (nr, nc) not in svis
                and grid[nr, nc] == req
            ):
                svis.add((nr, nc))
                sq.append((nr, nc, depth + 1))
    return cnt


def _compute_visited_area_km2(
    visited_tiles: dict[tuple[int, int], np.ndarray],
) -> float:
    """Compute surface area in km2 using per-row latitude cosine scaling."""
    lat_scale = RES_DEG * _KM_PER_DEGREE
    row_offsets = (np.arange(TILE_CELLS, dtype=np.float64) + 0.5) * RES_DEG
    total_area_km2 = 0.0
    for (t_lat, _), mask in visited_tiles.items():
        row_counts = mask.sum(axis=1)
        if not np.any(row_counts):
            continue
        row_lats_rad = np.radians(float(t_lat) - row_offsets)
        row_lon_scales = RES_DEG * _KM_PER_DEGREE * np.cos(row_lats_rad)
        total_area_km2 += float(np.sum(row_counts * lat_scale * row_lon_scales))

    if total_area_km2 < _SMALL_AREA_THRESHOLD_KM2:
        return round(float(total_area_km2), 4)
    return round(float(total_area_km2), 1)
