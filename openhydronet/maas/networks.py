# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Spatial river-network indexing and upstream-area reach snapping.

Supports three operational river networks:
  1. HydroSHEDS HydroRIVERS (`floodhub`)
  2. LISFLOOD 0.05° river grid (`glofas`)
  3. TDX-Hydro streams (`geoglows`)
"""

from __future__ import annotations

import functools
import math
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from openhydronet.maas._io import MtimeFileCache, open_npz_archive
from openhydronet.maas.config import (
    GEOGLOWS_MIN_AREA_KM2,
    GLOFAS_NLAT,
    GLOFAS_NLON,
    GLOFAS_RES_DEG,
    MAX_LAT,
    MAX_LON,
    MIN_LAT,
    MIN_LON,
    parse_finite_float,
    parse_int,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from pyproj import CRS, Transformer

    type _Reprojector = tuple[Transformer | None, CRS | None]
    type _SnapQuery = tuple[
        float, float, float, float | None, tuple[float, float] | None
    ]

DISTANCE_WEIGHT: float = 0.35
RANGE_SLACK: float = 1.15
MAX_CORRIDOR_SNAP_KM: float = 15.0

_KM_PER_DEG: float = 111.2
_MAX_DISTANT_AREA_RATIO: float = 8.0
_MAX_CORRIDOR_AREA_RATIO: float = 50.0
_MIN_GEOGLOWS_LINKNO: int = 100_000_000
_MAX_GEOGLOWS_LINKNO: int = 999_999_999
_MIN_SEG_LEN2: float = 1e-18
_MIN_COS_LAT: float = 1e-6
_FULL_CIRCLE_DEG: float = 360.0
_DIAG_RADIUS_FACTOR: float = 1.42
_SEARCH_SCALES: tuple[float, float] = (1.0, 2.0)
_DEFAULT_GLOFAS_RADIUS_CELLS: int = 3
_DEFAULT_FLOODHUB_RADIUS_DEG: float = 0.20
_DEFAULT_GEOGLOWS_RADIUS_DEG: float = 0.15
_ENDPOINT_KEYS = frozenset(
    ('reach_lon0', 'reach_lat0', 'reach_lon1', 'reach_lat1')
)
_CROSS_SNAP_KWARGS: tuple[tuple[str, dict[str, int | float]], ...] = (
    ('glofas', {'radius_cells': 4}),
    ('geoglows', {'radius_deg': 0.20}),
    ('floodhub', {'radius_deg': 0.25}),
)
_LEVEL_KEY_RE = re.compile(r'^L\d+_')

_SNAP_INDEX_CACHE: MtimeFileCache[dict[str, Any]] = MtimeFileCache()
_GEOGLOWS_LOOKUP_CACHE: MtimeFileCache[tuple[np.ndarray, np.ndarray]] = (
    MtimeFileCache()
)
_GPKG_REPROJECTOR_CACHE: MtimeFileCache[_Reprojector] = MtimeFileCache()


def normalize_lon(lon: float) -> float:
    """Normalize longitude into `[-180.0, 180.0]`."""
    flon = float(lon)
    if MIN_LON <= flon <= MAX_LON:
        return flon
    wrapped = ((flon + MAX_LON) % _FULL_CIRCLE_DEG) - MAX_LON
    return MAX_LON if wrapped == MIN_LON and flon > 0.0 else wrapped


def _wrap_dlon(lon_arr: np.ndarray, lon: float | np.ndarray) -> np.ndarray:
    """Return signed longitude deltas `lon_arr - lon` in `[-180, 180)`."""
    return ((lon_arr - lon + MAX_LON) % _FULL_CIRCLE_DEG) - MAX_LON


def index_of_sorted(sorted_keys: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """Return index of each key in ascending `sorted_keys`, or `-1`."""
    sorted_arr = np.asarray(sorted_keys)
    key_arr = np.asarray(keys)
    if sorted_arr.size == 0 or key_arr.size == 0:
        return np.full(np.shape(key_arr), -1, dtype=np.int64)
    pos = np.minimum(np.searchsorted(sorted_arr, key_arr), sorted_arr.size - 1)
    return np.where(sorted_arr[pos] == key_arr, pos, -1).astype(np.int64)


def _ensure_sorted_pair(
    keys: np.ndarray, vals: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(keys, vals)` sorted ascending by `keys`."""
    if keys.size > 1 and bool(np.any(keys[1:] < keys[:-1])):
        order = np.argsort(keys)
        return keys[order], vals[order]
    return keys, vals


def _round_area(area: float, *, floor_one: bool = False) -> float | None:
    """Round finite upstream area to 0.1 km², or return `None` if non-finite."""
    if not math.isfinite(area):
        return None
    return round(max(area, 1.0) if floor_one else area, 1)


def clear_snap_index_cache() -> None:
    """Clear all cached snap index arrays, lookups, and GPKG metadata."""
    _SNAP_INDEX_CACHE.clear()
    _GEOGLOWS_LOOKUP_CACHE.clear()
    _GPKG_REPROJECTOR_CACHE.clear()


def load_snap_index(npz_path: str | Path) -> dict[str, Any] | None:
    """Load flat snap arrays and scalar metadata from a network `.npz`.

    Skips `n_levels` and `L<digit>_*` zoom-pyramid keys. Cached per file stat
    token; returns `None` if `npz_path` does not exist.
    """

    def _load(path: Path) -> dict[str, Any]:
        with open_npz_archive(path) as archive:
            return {
                k: (a.item() if a.ndim == 0 else a)
                for k in archive.files
                if k != 'n_levels' and not _LEVEL_KEY_RE.match(k)
                for a in (archive[k],)
            }

    return _SNAP_INDEX_CACHE.get_or_load(npz_path, _load)


def load_geoglows_lookup(
    attrs_path: str | Path, min_area_km2: float = GEOGLOWS_MIN_AREA_KM2
) -> tuple[np.ndarray, np.ndarray]:
    """Load `(sorted LINKNO, area_km2)` for reaches >= `min_area_km2`."""

    def _load_full(path: Path) -> tuple[np.ndarray, np.ndarray]:
        with open_npz_archive(path) as archive:
            return _ensure_sorted_pair(archive['linkno'], archive['area_km2'])

    loaded = _GEOGLOWS_LOOKUP_CACHE.get_or_load(attrs_path, _load_full)
    if loaded is None:
        raise FileNotFoundError(
            f'Missing GEOGLOWS attributes archive: {attrs_path}'
        )
    linkno_all, area_all = loaded
    keep = area_all >= float(min_area_km2)
    return linkno_all[keep], area_all[keep]


def _bin_center(val: float, lo: float, hi: float, res: float) -> float:
    """Return the clamped bin center for `val` inside `[lo, hi]`."""
    n = max(1, math.floor(round((hi - lo) / res, 9)))
    raw = math.floor(round((val - lo) / res, 9))
    center = lo + (min(max(raw, 0), n - 1) + 0.5) * res
    return round(min(max(center, lo), hi), 6)


def glofas_cell_center(
    lat: float,
    lon: float,
    res: float = GLOFAS_RES_DEG,
) -> tuple[float, float]:
    """Return `(cell_lat, cell_lon)` of the GloFAS grid cell for `(lat, lon)`.

    Raises:
        ValueError: If any argument is a `bool`, non-finite, or `res` is
            outside `(0, 180]`.
    """
    if any(isinstance(x, (bool, np.bool_)) for x in (lat, lon, res)):
        raise ValueError('`lat`, `lon`, and `res` must be numeric, not bool.')
    flat, flon, fres = float(lat), float(lon), float(res)
    if not (math.isfinite(flat) and math.isfinite(flon)):
        raise ValueError(f'Coordinates must be finite, got ({lat!r}, {lon!r}).')
    if not math.isfinite(fres) or fres <= 0.0 or fres > MAX_LON:
        raise ValueError(
            'Grid resolution `res` must be finite and positive (<= 180), '
            f'got {res!r}.'
        )
    return (
        _bin_center(min(max(flat, MIN_LAT), MAX_LAT), MIN_LAT, MAX_LAT, fres),
        _bin_center(normalize_lon(flon), MIN_LON, MAX_LON, fres),
    )


def as_linkno(value: object) -> int | None:
    """Parse a strictly 9-digit positive GEOGLOWS `LINKNO`, or return `None`."""
    parsed = parse_int(value)
    if (
        parsed is None
        or not _MIN_GEOGLOWS_LINKNO <= parsed <= _MAX_GEOGLOWS_LINKNO
    ):
        return None
    item_fn = getattr(value, 'item', None)
    raw = (
        item_fn()
        if getattr(value, 'ndim', None) == 0 and callable(item_fn)
        else value
    )
    if isinstance(raw, str) and raw.strip() != str(parsed):
        return None
    return parsed


def is_geoglows_river_id(value: object) -> bool:
    """Check whether `value` is a 9-digit GEOGLOWS v2 (TDX-Hydro) river ID."""
    return as_linkno(value) is not None


def _prep_snap_query(
    lat: float,
    lon: float,
    radius: float,
    target_area_km2: float | None,
    area_range: tuple[float, float] | None,
) -> _SnapQuery | None:
    """Validate query coordinates/radius and normalize area constraints."""
    flat, flon = parse_finite_float(lat), parse_finite_float(lon)
    frad = parse_finite_float(radius)
    if flat is None or flon is None or frad is None or frad <= 0.0:
        return None
    clat = min(max(flat, MIN_LAT), MAX_LAT)
    kx = max(math.cos(math.radians(clat)), _MIN_COS_LAT)
    clean: tuple[float, float] | None = None
    if area_range is not None:
        lo, hi = map(parse_finite_float, area_range[:2])
        if lo is not None and hi is not None and max(lo, hi) > 0.0:
            clean = (max(min(lo, hi), 0.0), max(lo, hi))
    target = parse_finite_float(target_area_km2)
    eff_target: float | None = None
    if target is not None and target > 0.0:
        eff_target = target
    elif clean is not None:
        eff_target = math.sqrt(max(clean[0], 1.0) * max(clean[1], 1.0))
    return clat, normalize_lon(flon), kx, eff_target, clean


def _select_compatible_candidate(  # noqa: PLR0913, PLR0917
    areas: np.ndarray,
    dist: np.ndarray,
    radius: float,
    km_per_unit: float,
    eff_target: float | None,
    clean_range: tuple[float, float] | None,
) -> tuple[int, float] | None:
    """Pick best in-radius, area-compatible `(index, offset_km)` or `None`."""
    within = np.flatnonzero(dist <= radius * _DIAG_RADIUS_FACTOR)
    if not within.size:
        return None
    w_areas, w_dist = areas[within], dist[within]
    offsets_km = w_dist * km_per_unit
    finite = np.isfinite(w_areas)
    if eff_target is None:
        pool = np.flatnonzero(finite)
        idx = pool[np.argmin(w_dist[pool])] if pool.size else np.argmin(w_dist)
        k = int(idx)
        return int(within[k]), float(offsets_km[k])

    ref = float(eff_target)
    safe = np.where(finite, w_areas, 1.0)
    ratio = np.maximum(safe, ref) / np.maximum(np.minimum(safe, ref), 1.0)
    limit = np.where(
        offsets_km <= MAX_CORRIDOR_SNAP_KM,
        _MAX_CORRIDOR_AREA_RATIO,
        _MAX_DISTANT_AREA_RATIO,
    )
    compat = finite & (ratio <= limit)
    in_range: np.ndarray | None = None
    if clean_range is not None:
        lo, hi = clean_range
        in_range = (
            finite & (safe >= lo / RANGE_SLACK) & (safe <= hi * RANGE_SLACK)
        )
        compat |= in_range
    valid = np.flatnonzero(compat)
    if not valid.size:
        return None

    safe_v, v_dist = np.maximum(w_areas[valid], 1.0), w_dist[valid]
    inside = np.flatnonzero(in_range[valid]) if in_range is not None else ()
    if len(inside):
        k = int(inside[np.lexsort((-safe_v[inside], v_dist[inside]))[0]])
    else:
        score = np.abs(np.log10(safe_v / max(ref, 1.0))) + (
            DISTANCE_WEIGHT * v_dist / max(float(radius), 1e-6)
        )
        k = int(np.argmin(score))
    chosen = int(valid[k])
    return int(within[chosen]), float(offsets_km[chosen])


def _origin_to_seg_dist(
    x1: np.ndarray, y1: np.ndarray, x2: np.ndarray, y2: np.ndarray
) -> np.ndarray:
    """Euclidean distance from `(0, 0)` to segments `(x1, y1) -> (x2, y2)`."""
    dx, dy = x2 - x1, y2 - y1
    len2 = dx * dx + dy * dy
    t = np.where(
        len2 > _MIN_SEG_LEN2,
        np.clip(
            -(x1 * dx + y1 * dy) / np.maximum(len2, _MIN_SEG_LEN2), 0.0, 1.0
        ),
        0.0,
    )
    return np.hypot(x1 + t * dx, y1 + t * dy)


def deduplicate_floodhub_by_hybas(
    net: Mapping[str, Any], idx: np.ndarray
) -> np.ndarray:
    """Keep the reach with maximum finite `reach_area` per `reach_hybas_l12`."""
    if idx.size <= 1:
        return idx
    raw = net['reach_area'][idx].astype(np.float64)
    key = np.where(np.isfinite(raw), raw, -np.inf)
    sorted_idx = idx[np.lexsort((key, net['reach_hybas_l12'][idx]))]
    hbs = net['reach_hybas_l12'][sorted_idx]
    return sorted_idx[np.concatenate([hbs[1:] != hbs[:-1], [True]])]


def _search_lat_sorted_candidates(  # noqa: PLR0913
    net: Mapping[str, Any],
    lat: float,
    lon: float,
    radius_deg: float,
    *,
    target_area_km2: float | None,
    area_range: tuple[float, float] | None,
    dist_fn: Callable[[np.ndarray, float, float, float], np.ndarray]
    | None = None,
    filter_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> tuple[int, float, float] | None:
    """Two-pass isotropic search over a latitude-sorted reach index."""
    prep = _prep_snap_query(lat, lon, radius_deg, target_area_km2, area_range)
    if prep is None:
        return None
    clat, norm_lon, kx, eff_target, clean_range = prep
    rlat, rlon_all = net['reach_lat'], net['reach_lon']
    rarea_all = net['reach_area']
    for scale in _SEARCH_SCALES:
        rad = radius_deg * scale
        lat_pad = rad + 0.05
        lon_pad = min(lat_pad / kx, MAX_LON)
        i0 = int(np.searchsorted(rlat, clat - lat_pad, side='left'))
        i1 = int(np.searchsorted(rlat, clat + lat_pad, side='right'))
        if i0 >= i1:
            continue
        rlon = rlon_all[i0:i1].astype(np.float64)
        in_box = np.flatnonzero(np.abs(_wrap_dlon(rlon, norm_lon)) <= lon_pad)
        if not in_box.size:
            continue
        cand_idx = filter_fn(i0 + in_box) if filter_fn else i0 + in_box
        if not cand_idx.size:
            continue
        if dist_fn is not None:
            cand_dist = dist_fn(cand_idx, clat, norm_lon, kx)
        else:
            dlon = _wrap_dlon(rlon_all[cand_idx].astype(np.float64), norm_lon)
            cand_dist = np.hypot(
                dlon * kx, rlat[cand_idx].astype(np.float64) - clat
            )
        cand_areas = rarea_all[cand_idx].astype(np.float64)
        picked = _select_compatible_candidate(
            cand_areas, cand_dist, rad, _KM_PER_DEG, eff_target, clean_range
        )
        if picked is not None:
            k, offset_km = picked
            return int(cand_idx[k]), float(cand_areas[k]), offset_km
    return None


def snap_glofas_cell_from_network(  # noqa: PLR0913, PLR0917
    net: Mapping[str, Any] | None,
    lat: float,
    lon: float,
    target_area_km2: float | None = None,
    area_range: tuple[float, float] | None = None,
    radius_cells: int = _DEFAULT_GLOFAS_RADIUS_CELLS,
    nlat: int | None = None,
    nlon: int | None = None,
    res: float | None = None,
) -> dict[str, Any] | None:
    """Snap `(lat, lon)` to a GloFAS river cell matching `target_area_km2`."""
    if net is None or not net.keys() >= {'cell_lin', 'cell_area'}:
        return None
    prep = _prep_snap_query(lat, lon, radius_cells, target_area_km2, area_range)
    if prep is None:
        return None
    eff_nlat = int(net.get('n_lat', GLOFAS_NLAT) if nlat is None else nlat)
    eff_nlon = int(net.get('n_lon', GLOFAS_NLON) if nlon is None else nlon)
    eff_res = parse_finite_float(
        net.get('res', GLOFAS_RES_DEG) if res is None else res
    )
    if eff_nlat <= 0 or eff_nlon <= 0 or eff_res is None or eff_res <= 0.0:
        return None

    clat, norm_lon, kx, eff_target, clean_range = prep
    fr = (MAX_LAT - clat) / eff_res - 0.5
    fc = (norm_lon - MIN_LON) / eff_res - 0.5
    row0, col0 = round(fr), round(fc)
    cell_lin, cell_area = net['cell_lin'], net['cell_area']
    half_nlon = eff_nlon / 2.0
    for scale in _SEARCH_SCALES:
        rad = max(1, round(radius_cells * scale))
        rad_col = min(math.ceil(rad / kx), eff_nlon // 2)
        rows = np.arange(
            max(0, row0 - rad), min(eff_nlat, row0 + rad + 1), dtype=np.int64
        )
        if not rows.size:
            continue
        cols = (
            np.arange(eff_nlon, dtype=np.int64)
            if 2 * rad_col + 1 >= eff_nlon
            else (col0 + np.arange(-rad_col, rad_col + 1, dtype=np.int64))
            % eff_nlon
        )
        rr, cc = np.repeat(rows, len(cols)), np.tile(cols, len(rows))
        pos = index_of_sorted(cell_lin, rr * eff_nlon + cc)
        if not (hit := pos >= 0).any():
            continue
        rr_h, cc_h = rr[hit], cc[hit]
        areas = cell_area[pos[hit]].astype(np.float64)
        dcol = ((cc_h - fc + half_nlon) % eff_nlon) - half_nlon
        dist = np.hypot(rr_h - fr, dcol * kx)
        picked = _select_compatible_candidate(
            areas, dist, rad, eff_res * _KM_PER_DEG, eff_target, clean_range
        )
        if picked is not None:
            k, offset_km = picked
            c_lat = round(MAX_LAT - (int(rr_h[k]) + 0.5) * eff_res, 6)
            c_lon = round(MIN_LON + (int(cc_h[k]) + 0.5) * eff_res, 6)
            return {
                'lat': c_lat,
                'lon': c_lon,
                'query_lat': c_lat,
                'query_lon': c_lon,
                'upstream_area_km2': _round_area(float(areas[k])),
                'offset_cells': round(float(dist[k]), 2),
                'offset_km': round(offset_km, 2),
            }
    return None


def snap_floodhub_reach_from_network(  # noqa: PLR0913, PLR0917
    net: Mapping[str, Any] | None,
    lat: float,
    lon: float,
    target_area_km2: float | None = None,
    area_range: tuple[float, float] | None = None,
    radius_deg: float = _DEFAULT_FLOODHUB_RADIUS_DEG,
) -> dict[str, Any] | None:
    """Snap `(lat, lon)` to a forecast-enabled FloodHub reach in memory."""
    if net is None or not net.keys() >= {'reach_lat', 'reach_hybas_l12'}:
        return None
    has_fc = net.get('reach_has_fc')

    def _filter_fh(idx: np.ndarray) -> np.ndarray:
        mask = net['reach_hybas_l12'][idx] > 0
        if has_fc is not None:
            mask &= has_fc[idx].astype(bool)
        return deduplicate_floodhub_by_hybas(net, idx[mask])

    found = _search_lat_sorted_candidates(
        net,
        lat,
        lon,
        radius_deg,
        target_area_km2=target_area_km2,
        area_range=area_range,
        filter_fn=_filter_fh,
    )
    if found is None:
        return None
    chosen, area, offset_km = found
    hb_id = int(net['reach_hybas_l12'][chosen])
    hyriv_id = (
        int(net['reach_hyriv_id'][chosen]) if 'reach_hyriv_id' in net else 0
    )
    return {
        'gauge_id': f'hybas_{hb_id}' if hb_id > 0 else None,
        'reach_id': f'HYRIV_{hyriv_id}' if hyriv_id > 0 else None,
        'hyriv_id': hyriv_id,
        'hybas_l12': hb_id,
        'lat': round(float(net['reach_lat'][chosen]), 4),
        'lon': round(float(net['reach_lon'][chosen]), 4),
        'upstream_area_km2': _round_area(area, floor_one=True),
        'offset_km': round(offset_km, 2),
    }


def snap_geoglows_reach_from_network(  # noqa: PLR0913, PLR0917
    net: Mapping[str, Any] | None,
    lat: float,
    lon: float,
    target_area_km2: float | None = None,
    area_range: tuple[float, float] | None = None,
    radius_deg: float = _DEFAULT_GEOGLOWS_RADIUS_DEG,
) -> dict[str, Any] | None:
    """Snap `(lat, lon)` to a GEOGLOWS TDX-Hydro reach in memory."""
    if net is None or not net.keys() >= {'reach_lat', 'reach_linkno'}:
        return None

    def _dist_gg(
        idx: np.ndarray, qlat: float, qlon: float, kx: float
    ) -> np.ndarray:
        def _f64(key: str) -> np.ndarray:
            return net[key][idx].astype(np.float64)

        lon_m = _f64('reach_lon')
        dlon_m = _wrap_dlon(lon_m, qlon)
        dxm, dym = dlon_m * kx, _f64('reach_lat') - qlat
        dx0 = (dlon_m + _wrap_dlon(_f64('reach_lon0'), lon_m)) * kx
        dx1 = (dlon_m + _wrap_dlon(_f64('reach_lon1'), lon_m)) * kx
        return np.minimum(
            _origin_to_seg_dist(dx0, _f64('reach_lat0') - qlat, dxm, dym),
            _origin_to_seg_dist(dxm, dym, dx1, _f64('reach_lat1') - qlat),
        )

    found = _search_lat_sorted_candidates(
        net,
        lat,
        lon,
        radius_deg,
        target_area_km2=target_area_km2,
        area_range=area_range,
        dist_fn=_dist_gg if net.keys() >= _ENDPOINT_KEYS else None,
    )
    if found is None:
        return None
    chosen, area, offset_km = found
    return {
        'river_id': int(net['reach_linkno'][chosen]),
        'lat': round(float(net['reach_lat'][chosen]), 4),
        'lon': round(float(net['reach_lon'][chosen]), 4),
        'upstream_area_km2': _round_area(area),
        'offset_km': round(offset_km, 2),
    }


def _wgs84_search_boxes(
    lat: float, norm_lon: float, rad: float, kx: float
) -> list[tuple[float, float, float, float]]:
    """Build 1 or 2 WGS84 `(min_lon, min_lat, max_lon, max_lat)` boxes."""
    y0, y1 = max(MIN_LAT, lat - rad), min(MAX_LAT, lat + rad)
    lon_pad = min(rad / kx, MAX_LON)
    if lon_pad >= MAX_LON:
        return [(MIN_LON, y0, MAX_LON, y1)]
    west, east = norm_lon - lon_pad, norm_lon + lon_pad
    if west < MIN_LON:
        return [
            (west + _FULL_CIRCLE_DEG, y0, MAX_LON, y1),
            (MIN_LON, y0, min(MAX_LON, east), y1),
        ]
    if east > MAX_LON:
        return [
            (max(MIN_LON, west), y0, MAX_LON, y1),
            (MIN_LON, y0, east - _FULL_CIRCLE_DEG, y1),
        ]
    return [(west, y0, east, y1)]


def _gpkg_reprojector(path: Path) -> _Reprojector:
    """Return cached `(wgs84_to_layer_transformer, wgs84_crs)` for `path`."""

    def _load(p: Path) -> _Reprojector:
        import pyogrio  # noqa: PLC0415

        if not (raw_crs := pyogrio.read_info(p).get('crs')):
            return None, None
        from pyproj import CRS, Transformer  # noqa: PLC0415

        wgs84, layer = CRS.from_epsg(4326), CRS.from_user_input(raw_crs)
        if layer == wgs84:
            return None, None
        return Transformer.from_crs(wgs84, layer, always_xy=True), wgs84

    return _GPKG_REPROJECTOR_CACHE.get_or_load(path, _load) or (None, None)


def _read_gpkg_boxes(
    path: Path,
    boxes: list[tuple[float, float, float, float]],
    to_layer: Transformer | None,
    wgs84_crs: CRS | None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Read `LINKNO` and WGS84 geometries across one or more WGS84 boxes."""
    import pyogrio  # noqa: PLC0415

    frames = []
    for box in boxes:
        qbox = to_layer.transform_bounds(*box) if to_layer is not None else box
        df = pyogrio.read_dataframe(path, bbox=qbox, columns=['LINKNO'])
        if not df.empty:
            frames.append(df.to_crs(wgs84_crs) if to_layer is not None else df)
    if not frames:
        return None
    return (
        np.concatenate([df['LINKNO'].to_numpy() for df in frames]),
        np.concatenate([df.geometry.to_numpy() for df in frames]),
    )


def _gpkg_local_distances(
    geoms: np.ndarray, clat: float, norm_lon: float, kx: float
) -> np.ndarray:
    """Compute local equirectangular distance (deg) with unwrapped parts."""
    import shapely  # noqa: PLC0415

    def _unwrap(xy: np.ndarray) -> np.ndarray:
        if not len(xy):
            return xy
        dlons = _wrap_dlon(xy[:1, 0], norm_lon) + np.unwrap(
            xy[:, 0] - xy[0, 0], period=_FULL_CIRCLE_DEG
        )
        return np.column_stack((dlons * kx, xy[:, 1] - clat))

    parts, owners = shapely.get_parts(geoms, return_index=True)
    keep = ~shapely.is_empty(parts)
    dists = np.full(len(geoms), np.inf, dtype=np.float64)
    if keep.any():
        local = np.array(
            [shapely.transform(p, _unwrap) for p in parts[keep]], dtype=object
        )
        np.minimum.at(
            dists, owners[keep], shapely.distance(local, shapely.Point(0, 0))
        )
    return dists


def snap_geoglows_reach_from_gpkg(  # noqa: PLR0913, PLR0917
    gpkg_path: str | Path,
    lookup: tuple[np.ndarray, np.ndarray],
    lat: float,
    lon: float,
    target_area_km2: float | None = None,
    area_range: tuple[float, float] | None = None,
    radius_deg: float = _DEFAULT_GEOGLOWS_RADIUS_DEG,
) -> dict[str, Any] | None:
    """Snap `(lat, lon)` to a GEOGLOWS TDX-Hydro reach via GeoPackage."""
    path = Path(gpkg_path)
    prep = _prep_snap_query(lat, lon, radius_deg, target_area_km2, area_range)
    if not path.exists() or prep is None:
        return None

    clat, norm_lon, kx, eff_target, clean_range = prep
    keys, areas = _ensure_sorted_pair(*lookup)
    to_layer, wgs84_crs = _gpkg_reprojector(path)
    for scale in _SEARCH_SCALES:
        rad = radius_deg * scale
        boxes = _wgs84_search_boxes(clat, norm_lon, rad, kx)
        loaded = _read_gpkg_boxes(path, boxes, to_layer, wgs84_crs)
        if loaded is None:
            continue
        links, geoms = loaded
        pos = index_of_sorted(keys, links)
        ok = (pos >= 0) & np.fromiter(
            (g is not None and not g.is_empty for g in geoms), bool, len(geoms)
        )
        if not ok.any():
            continue
        links, cand_areas = links[ok], areas[pos[ok]].astype(np.float64)
        dist = _gpkg_local_distances(geoms[ok], clat, norm_lon, kx)
        picked = _select_compatible_candidate(
            cand_areas, dist, rad, _KM_PER_DEG, eff_target, clean_range
        )
        if picked is not None:
            k, offset_km = picked
            return {
                'river_id': int(links[k]),
                'upstream_area_km2': _round_area(float(cand_areas[k])),
                'offset_km': round(offset_km, 2),
            }
    return None


def _extract_floodhub_reach_id(
    reach_id: str | None, river_id: object
) -> str | None:
    """Return explicit HydroRIVERS reach ID (`HYRIV_*`), excluding LINKNOs."""
    raw = reach_id or (
        river_id if river_id and not is_geoglows_river_id(river_id) else None
    )
    return str(raw).strip() or None if raw else None


def _anchor_or_snap(  # noqa: PLR0913, PLR0917
    anchor: dict[str, Any] | None,
    snap_fn: Callable[..., dict[str, Any] | None],
    lat: float,
    lon: float,
    area: float,
    rng: tuple[float, float] | None,
    **snap_kwargs: float,
) -> tuple[dict[str, Any] | None, bool]:
    """Return `(resolved_reach, snapped)` preferring an exact anchor."""
    if anchor is not None and (rng is None or rng[0] >= rng[1]):
        return anchor, False
    kw: dict[str, Any] = (
        {**snap_kwargs, 'area_range': rng} if rng is not None else snap_kwargs
    )
    snapped = snap_fn(lat, lon, area, **kw)
    return (snapped, True) if snapped is not None else (anchor, False)


def resolve_cross_network_reaches(  # noqa: PLR0913
    lat: float,
    lon: float,
    upstream_area_km2: object,
    *,
    glofas_net: Mapping[str, Any] | None = None,
    geoglows_net: Mapping[str, Any] | None = None,
    floodhub_net: Mapping[str, Any] | None = None,
    network: str | None = None,
    river_id: object = None,
    gauge_id: str | None = None,
    reach_id: str | None = None,
    area_min_km2: float | None = None,
    snap_glofas_fn: Callable[..., dict[str, Any] | None] | None = None,
    snap_geoglows_fn: Callable[..., dict[str, Any] | None] | None = None,
    snap_floodhub_fn: Callable[..., dict[str, Any] | None] | None = None,
) -> dict[str, Any] | None:
    """Resolve and snap a river coordinate across all three model networks.

    Accepts pre-loaded snap index mappings and optional per-network snapper
    overrides. Returns `None` when `upstream_area_km2` is missing/non-positive
    or coordinates are non-finite.
    """
    area = parse_finite_float(upstream_area_km2)
    flat, flon = parse_finite_float(lat), parse_finite_float(lon)
    if area is None or area <= 0.0 or flat is None or flon is None:
        return None
    clat = min(max(flat, MIN_LAT), MAX_LAT)
    norm_lon = normalize_lon(flon)
    norm_net = network.strip().lower() if isinstance(network, str) else None
    gid = gauge_id.strip() if isinstance(gauge_id, str) else ''
    amin = (
        parse_finite_float(area_min_km2)
        if area_min_km2 not in (None, '')
        else None
    )
    rng = (amin, area) if amin is not None and 0.0 < amin <= area else None
    snappers: dict[str, Callable[..., dict[str, Any] | None]] = {
        'glofas': snap_glofas_fn
        or functools.partial(snap_glofas_cell_from_network, glofas_net),
        'geoglows': snap_geoglows_fn
        or functools.partial(snap_geoglows_reach_from_network, geoglows_net),
        'floodhub': snap_floodhub_fn
        or functools.partial(snap_floodhub_reach_from_network, floodhub_net),
    }

    out: dict[str, Any] = {'network': norm_net, 'target_area_km2': area}
    base_coord = {
        'lat': round(clat, 4),
        'lon': round(norm_lon, 4),
        'upstream_area_km2': round(area, 1),
        'offset_km': 0.0,
    }
    anchor_lat, anchor_lon = clat, norm_lon
    anchor_key = norm_net if norm_net in ('geoglows', 'glofas') else 'floodhub'

    if anchor_key == 'geoglows':
        linkno = as_linkno(river_id)
        anchor = (
            {'river_id': linkno, **base_coord} if linkno is not None else None
        )
        out['geoglows'], snapped_anchor = _anchor_or_snap(
            anchor, snappers['geoglows'], clat, norm_lon, area, rng
        )
    elif anchor_key == 'glofas':
        gl_kw: dict[str, Any] = {'radius_cells': _DEFAULT_GLOFAS_RADIUS_CELLS}
        if rng is not None:
            gl_kw['area_range'] = rng
        gl = snappers['glofas'](clat, norm_lon, area, **gl_kw)
        out['glofas'], snapped_anchor = gl, gl is not None
        if gl:
            gl_lat = parse_finite_float(gl.get('lat'))
            gl_lon = parse_finite_float(gl.get('lon'))
            anchor_lat = (
                gl_lat
                if gl_lat is not None and MIN_LAT <= gl_lat <= MAX_LAT
                else anchor_lat
            )
            anchor_lon = (
                normalize_lon(gl_lon) if gl_lon is not None else anchor_lon
            )
    else:
        fh_anchor = (
            {
                'gauge_id': gid,
                'reach_id': _extract_floodhub_reach_id(reach_id, river_id),
                **base_coord,
            }
            if gid
            else None
        )
        out['floodhub'], snapped_anchor = _anchor_or_snap(
            fh_anchor,
            snappers['floodhub'],
            clat,
            norm_lon,
            area,
            rng,
            radius_deg=_DEFAULT_FLOODHUB_RADIUS_DEG,
        )

    refined = False
    if (
        out[anchor_key]
        and (
            anchor_area := parse_finite_float(
                out[anchor_key].get('upstream_area_km2')
            )
        )
        is not None
        and anchor_area > 0.0
    ):
        out['target_area_km2'] = anchor_area
        refined = snapped_anchor
    target_area = out['target_area_km2']
    cross_rng: dict[str, Any] = (
        {'area_range': rng}
        if rng is not None and anchor_key == 'floodhub' and not refined
        else {}
    )
    for key, kw in _CROSS_SNAP_KWARGS:
        if key != anchor_key:
            out[key] = snappers[key](
                anchor_lat, anchor_lon, target_area, **cross_rng, **kw
            )
    return out


__all__ = [
    'DISTANCE_WEIGHT',
    'MAX_CORRIDOR_SNAP_KM',
    'RANGE_SLACK',
    'as_linkno',
    'clear_snap_index_cache',
    'deduplicate_floodhub_by_hybas',
    'glofas_cell_center',
    'index_of_sorted',
    'is_geoglows_river_id',
    'load_geoglows_lookup',
    'load_snap_index',
    'normalize_lon',
    'resolve_cross_network_reaches',
    'snap_floodhub_reach_from_network',
    'snap_geoglows_reach_from_gpkg',
    'snap_geoglows_reach_from_network',
    'snap_glofas_cell_from_network',
]
