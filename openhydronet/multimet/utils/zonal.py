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

"""Exact geometric zonal weight computation and sparse matrix vectorization.

Computes exact area-weighted intersections between hydrological catchment
polygons and meteorological latitude/longitude grid cells using exact
spherical latitude-band scaling, and packs weights into a CSR matrix
(``ZonalWeightMatrix``) for vectorized multi-basin 2D/3D/4D reductions.
"""

from __future__ import annotations

import concurrent.futures
from typing import TYPE_CHECKING

import numpy as np
import shapely
import shapely.geometry
import shapely.prepared
from scipy import sparse

from openhydronet.multimet.utils.spatial import (
    BoundingBox,
    slice_coordinates_by_bounds,
)
from openhydronet.utils.file_paths import atomic_write_path

if TYPE_CHECKING:
    import os
    from collections.abc import Sequence

    import geopandas as gpd

MIN_VALID_COVERAGE_FRACTION: float = 0.80

_WEIGHT_EPS = 1e-12
_COVERAGE_TOL = 1e-6
_GRID_SPACING_ATOL = 1e-4
_OUTSIDE_AREA_REL_TOL = 1e-7
_DEFAULT_RES_DEG = 0.1
_MAX_LAT = 90.0
_MAX_LON = 180.0
_FULL_CIRCLE_DEG = 360.0
_WRAP_TOL = 1e-9
_MAX_LAT_STRIPS = 64
_PARALLEL_BASIN_THRESHOLD = 32
_NDIM_2D, _NDIM_3D, _NDIM_4D = 2, 3, 4


def _empty_weights() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return an empty ``(lat_idx, lon_idx, weights)`` triplet."""
    empty_i = np.array([], dtype=np.int32)
    return empty_i, empty_i.copy(), np.array([], dtype=np.float64)


def _infer_resolution(coords: np.ndarray, explicit: float | None) -> float:
    """Infer uniform grid spacing in degrees from a 1D coordinate array."""
    if explicit is not None:
        return float(explicit)
    return (
        abs(float(coords[1] - coords[0]))
        if len(coords) > 1
        else _DEFAULT_RES_DEG
    )


def _is_uniform_monotonic(coords: np.ndarray, step: float) -> bool:
    """Return True if 1D coordinates are strictly monotonic and uniform."""
    if len(coords) <= 1:
        return True
    diffs = np.diff(coords)
    return bool(
        (np.all(diffs > 0.0) or np.all(diffs < 0.0))
        and np.allclose(np.abs(diffs), step, atol=_GRID_SPACING_ATOL)
    )


def _spherical_band_mean_cos(y0: float, y1: float) -> float:
    """Compute exact mean cos(lat) over a latitude band clamped to [-90, 90]."""
    y0_c = max(-_MAX_LAT, min(_MAX_LAT, float(y0)))
    y1_c = max(-_MAX_LAT, min(_MAX_LAT, float(y1)))
    dy_rad = float(np.deg2rad(y1_c - y0_c))
    if dy_rad < _WEIGHT_EPS:
        return max(0.0, float(np.cos(np.deg2rad(0.5 * (y0_c + y1_c)))))
    return max(
        0.0,
        float((np.sin(np.deg2rad(y1_c)) - np.sin(np.deg2rad(y0_c))) / dy_rad),
    )


def _spherical_weighted_polygon_area(
    geom: shapely.geometry.base.BaseGeometry,
    strip_height: float,
) -> float:
    """Integrate spherical latitude-weighted area over an EPSG:4326 geometry."""
    if geom is None or geom.is_empty:
        return 0.0
    gx0, gy0, gx1, gy1 = geom.bounds
    gy0_c = max(-_MAX_LAT, min(_MAX_LAT, float(gy0)))
    gy1_c = max(-_MAX_LAT, min(_MAX_LAT, float(gy1)))
    span_y = gy1_c - gy0_c
    if span_y <= max(strip_height, _WRAP_TOL):
        return float(geom.area) * _spherical_band_mean_cos(gy0_c, gy1_c)

    n_strips = min(
        _MAX_LAT_STRIPS,
        max(2, int(np.ceil(span_y / max(strip_height, _COVERAGE_TOL)))),
    )
    edges = np.linspace(gy0_c, gy1_c, n_strips + 1)
    total = 0.0
    for k in range(n_strips):
        sy0, sy1 = float(edges[k]), float(edges[k + 1])
        piece_area = float(
            geom.intersection(shapely.geometry.box(gx0, sy0, gx1, sy1)).area
        )
        if piece_area > 0.0:
            total += piece_area * _spherical_band_mean_cos(sy0, sy1)
    return total


def _build_lon_intervals(
    lons: np.ndarray, dlon: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build [-180, 180] cell longitude intervals preserving column indices."""
    if len(lons) == 0:
        empty_f = np.array([], dtype=np.float64)
        return empty_f, empty_f.copy(), np.array([], dtype=np.int32)

    half = dlon / 2.0
    work_lons = (
        np.where(lons > _MAX_LON, lons - _FULL_CIRCLE_DEG, lons)
        if float(np.nanmax(lons)) > _MAX_LON + half
        else lons
    )
    has_east = float(np.nanmax(work_lons)) + half >= _MAX_LON - _COVERAGE_TOL
    has_west = float(np.nanmin(work_lons)) - half <= -_MAX_LON + _COVERAGE_TOL

    spans: list[tuple[float, float, int]] = []
    for j, lon_c in enumerate(work_lons):
        raw_x0, raw_x1 = float(lon_c) - half, float(lon_c) + half
        if (hi := min(_MAX_LON, raw_x1)) > (lo := max(-_MAX_LON, raw_x0)):
            spans.append((lo, hi, j))
        if raw_x0 < -_MAX_LON - _WRAP_TOL and not has_east:
            spans.append((raw_x0 + _FULL_CIRCLE_DEG, _MAX_LON, j))
        if raw_x1 > _MAX_LON + _WRAP_TOL and not has_west:
            spans.append((-_MAX_LON, raw_x1 - _FULL_CIRCLE_DEG, j))
    return (
        np.array([s[0] for s in spans], dtype=np.float64),
        np.array([s[1] for s in spans], dtype=np.float64),
        np.array([s[2] for s in spans], dtype=np.int32),
    )


def _merge_intervals(
    x0: np.ndarray, x1: np.ndarray
) -> list[tuple[float, float]]:
    """Merge contiguous or overlapping 1D intervals into disjoint spans."""
    if len(x0) == 0:
        return []
    order = np.argsort(x0)
    merged: list[tuple[float, float]] = [
        (float(x0[order[0]]), float(x1[order[0]]))
    ]
    for idx in order[1:]:
        lo, hi = float(x0[idx]), float(x1[idx])
        if lo <= merged[-1][1] + _GRID_SPACING_ATOL:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return merged


def _match_coord_indices(
    source: np.ndarray,
    target: np.ndarray,
    atol: float,
    name: str,
    *,
    wrap_deg: float | None = None,
) -> np.ndarray:
    """Return nearest ``source`` indices for each coordinate in ``target``."""
    if target.size == 0:
        return np.array([], dtype=np.int64)
    if source.size == 0:
        raise ValueError(
            f'Cannot match {name} against an empty ZonalWeightMatrix.'
        )
    src = source % wrap_deg if wrap_deg is not None else source
    tgt = target % wrap_deg if wrap_deg is not None else target
    order = np.argsort(src)
    sorted_src = src[order]
    pos = np.searchsorted(sorted_src, tgt)
    right = np.clip(pos, 0, len(sorted_src) - 1)
    left = np.clip(pos - 1, 0, len(sorted_src) - 1)
    d_right = np.abs(sorted_src[right] - tgt)
    d_left = np.abs(sorted_src[left] - tgt)
    if wrap_deg is not None:
        cand_idx = np.stack(
            [
                left,
                right,
                np.zeros_like(left),
                np.full_like(left, len(sorted_src) - 1),
            ],
            axis=0,
        )
        raw_d = np.abs(sorted_src[cand_idx] - tgt[None, :])
        cand_diff = np.minimum(raw_d, wrap_deg - raw_d)
        slot = np.argmin(cand_diff, axis=0)
        cols = np.arange(len(tgt))
        best_diff = cand_diff[slot, cols]
        best_pos = cand_idx[slot, cols]
    else:
        use_left = d_left < d_right
        best_diff = np.where(use_left, d_left, d_right)
        best_pos = np.where(use_left, left, right)
    if (bad := np.where(best_diff > atol)[0]).size > 0:
        raise ValueError(
            f'{name} {float(target[int(bad[0])])} not found in'
            f' ZonalWeightMatrix within atol={atol}.'
        )
    return order[best_pos].astype(np.int64)


def weighted_mean_valid_with_coverage(
    vals: np.ndarray,
    weights: np.ndarray,
    min_valid_coverage: float = MIN_VALID_COVERAGE_FRACTION,
    total_weight: float | None = None,
) -> tuple[float, float]:
    """Compute area-weighted mean and missing area fraction over finite values.

    Args:
      vals: 1D or N-D array of gridded values at basin-intersecting cells.
      weights: Corresponding non-negative finite area weights.
      min_valid_coverage: Minimum fraction of total basin weight required to be
        finite (default 0.80).
      total_weight: Optional full-basin denominator weight.

    Returns:
      Tuple ``(weighted_mean, missing_fraction)`` in ``[0.0, 1.0]``.
    """
    v = np.asarray(vals, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if v.size == 0 or w.size == 0:
        return float('nan'), 1.0
    if not np.all(np.isfinite(w)) or np.any(w < 0.0):
        raise ValueError('Weights must be finite and non-negative.')
    total_w = (
        float(total_weight) if total_weight is not None else float(np.sum(w))
    )
    if not np.isfinite(total_w) or total_w <= _WEIGHT_EPS:
        return float('nan'), 1.0
    valid = np.isfinite(v)
    if not np.any(valid):
        return float('nan'), 1.0
    valid_w = float(np.sum(w[valid]))
    missing_frac = float(np.clip(1.0 - (valid_w / total_w), 0.0, 1.0))
    if valid_w <= _WEIGHT_EPS or (valid_w / total_w) < (
        min_valid_coverage - _COVERAGE_TOL
    ):
        return float('nan'), missing_frac
    return float(np.sum(v[valid] * w[valid]) / valid_w), missing_frac


def weighted_mean_valid(
    vals: np.ndarray,
    weights: np.ndarray,
    min_valid_coverage: float = MIN_VALID_COVERAGE_FRACTION,
    total_weight: float | None = None,
) -> float:
    """Compute area-weighted mean over finite values with coverage check."""
    val, _ = weighted_mean_valid_with_coverage(
        vals,
        weights,
        min_valid_coverage=min_valid_coverage,
        total_weight=total_weight,
    )
    return val


class ZonalWeightCalculator:
    """Calculate exact fractional area weights for polygons over a 2D grid."""

    def __init__(
        self,
        lats: np.ndarray,
        lons: np.ndarray,
        cell_res_lat: float | None = None,
        cell_res_lon: float | None = None,
    ):
        """Initialize the calculator for a regular latitude/longitude grid."""
        self.lats = np.asarray(lats, dtype=np.float64)
        self.lons = np.asarray(lons, dtype=np.float64)
        self.dlat = _infer_resolution(self.lats, cell_res_lat)
        self.dlon = _infer_resolution(self.lons, cell_res_lon)
        self._lon_x0, self._lon_x1, self._lon_col_idx = _build_lon_intervals(
            self.lons, self.dlon
        )
        self._is_contiguous_grid = (
            len(self.lats) > 0
            and len(self.lons) > 0
            and _is_uniform_monotonic(self.lats, self.dlat)
            and _is_uniform_monotonic(self.lons, self.dlon)
        )
        self._domain_box: shapely.geometry.base.BaseGeometry | None = None
        if self._is_contiguous_grid:
            y_min = max(-_MAX_LAT, float(np.min(self.lats)) - self.dlat / 2.0)
            y_max = min(_MAX_LAT, float(np.max(self.lats)) + self.dlat / 2.0)
            boxes = [
                shapely.geometry.box(lo, y_min, hi, y_max)
                for lo, hi in _merge_intervals(self._lon_x0, self._lon_x1)
            ]
            self._domain_box = (
                boxes[0]
                if len(boxes) == 1
                else shapely.geometry.MultiPolygon(boxes)
            )
        self._cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def _accumulate_cell_weights(
        self,
        polygon: shapely.geometry.base.BaseGeometry,
        lat_indices: np.ndarray,
        cand_lon: np.ndarray,
    ) -> tuple[dict[tuple[int, int], float], list[shapely.Polygon], float]:
        """Compute spherical-weighted cell intersections for candidate cells."""
        half_lat = self.dlat / 2.0
        prep_poly = shapely.prepared.prep(polygon)
        cell_weights: dict[tuple[int, int], float] = {}
        hit_boxes: list[shapely.Polygon] = []
        in_grid_raw_area = 0.0

        for i in lat_indices:
            lat_c = float(self.lats[i])
            y0_c = max(-_MAX_LAT, lat_c - half_lat)
            y1_c = min(_MAX_LAT, lat_c + half_lat)
            if y1_c <= y0_c:
                continue
            band_cos = _spherical_band_mean_cos(y0_c, y1_c)
            for k in cand_lon:
                cell_box = shapely.geometry.box(
                    float(self._lon_x0[k]), y0_c, float(self._lon_x1[k]), y1_c
                )
                if prep_poly.contains(cell_box):
                    area = float(cell_box.area)
                elif prep_poly.intersects(cell_box):
                    area = float(polygon.intersection(cell_box).area)
                else:
                    continue
                if area > 0.0:
                    key = (int(i), int(self._lon_col_idx[k]))
                    cell_weights[key] = (
                        cell_weights.get(key, 0.0) + area * band_cos
                    )
                    in_grid_raw_area += area
                    if self._domain_box is None:
                        hit_boxes.append(cell_box)
        return cell_weights, hit_boxes, in_grid_raw_area

    def _zero_area_fallback(
        self,
        polygon: shapely.geometry.base.BaseGeometry,
        lat_indices: np.ndarray,
        cand_lon: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Assign weight 1.0 only if a zero-area geometry intersects a cell."""
        if polygon.area != 0.0:
            return _empty_weights()
        centroid = polygon.centroid
        half_lat = self.dlat / 2.0
        c_lat = int(
            lat_indices[np.argmin(np.abs(self.lats[lat_indices] - centroid.y))]
        )
        lon_centers = 0.5 * (self._lon_x0[cand_lon] + self._lon_x1[cand_lon])
        k_best = int(cand_lon[np.argmin(np.abs(lon_centers - centroid.x))])
        cell_box = shapely.geometry.box(
            float(self._lon_x0[k_best]),
            max(-_MAX_LAT, float(self.lats[c_lat]) - half_lat),
            float(self._lon_x1[k_best]),
            min(_MAX_LAT, float(self.lats[c_lat]) + half_lat),
        )
        if not polygon.intersects(cell_box):
            return _empty_weights()
        return (
            np.array([c_lat], dtype=np.int32),
            np.array([int(self._lon_col_idx[k_best])], dtype=np.int32),
            np.array([1.0], dtype=np.float64),
        )

    def compute_weights_uncached(
        self,
        polygon: shapely.geometry.base.BaseGeometry | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute full-basin-normalized weights without touching cache."""
        if polygon is None or polygon.is_empty:
            return _empty_weights()
        if not polygon.is_valid:
            polygon = shapely.make_valid(polygon)
            if polygon is None or polygon.is_empty:
                return _empty_weights()

        minx, miny, maxx, maxy = polygon.bounds
        half_lat = self.dlat / 2.0
        lat_indices = np.where(
            (self.lats + half_lat >= miny) & (self.lats - half_lat <= maxy)
        )[0]
        cand_lon = np.where((self._lon_x1 >= minx) & (self._lon_x0 <= maxx))[0]
        if len(lat_indices) == 0 or len(cand_lon) == 0:
            return _empty_weights()

        cell_weights, hit_boxes, in_grid_raw_area = (
            self._accumulate_cell_weights(polygon, lat_indices, cand_lon)
        )
        if not cell_weights:
            return self._zero_area_fallback(polygon, lat_indices, cand_lon)

        keys = list(cell_weights)
        out_lat_idx = np.array([k[0] for k in keys], dtype=np.int32)
        out_lon_idx = np.array([k[1] for k in keys], dtype=np.int32)
        w_arr = np.array([cell_weights[k] for k in keys], dtype=np.float64)

        in_grid_w = float(np.sum(w_arr))
        poly_area = float(polygon.area)
        total_w = in_grid_w
        if (
            poly_area > 0.0
            and (poly_area - in_grid_raw_area)
            > _OUTSIDE_AREA_REL_TOL * poly_area
        ):
            grid_cover = (
                self._domain_box
                if self._domain_box is not None
                else shapely.unary_union(hit_boxes)
            )
            total_w = in_grid_w + _spherical_weighted_polygon_area(
                polygon.difference(grid_cover), self.dlat
            )
        if total_w > 0.0:
            w_arr /= total_w
        return out_lat_idx, out_lon_idx, w_arr

    def compute_weights(
        self,
        basin_id: str,
        polygon: shapely.geometry.base.BaseGeometry,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute and cache full-basin-normalized cell weights for a basin."""
        if basin_id not in self._cache:
            self._cache[basin_id] = self.compute_weights_uncached(polygon)
        return self._cache[basin_id]

    def reduce_grid_with_coverage(
        self,
        grid_data: np.ndarray,
        basin_id: str,
        polygon: shapely.geometry.base.BaseGeometry,
    ) -> tuple[float, float]:
        """Reduce a 2D grid ``(lat, lon)`` to ``(mean, missing_fraction)``."""
        arr = np.asarray(grid_data)
        expected = (len(self.lats), len(self.lons))
        if arr.ndim != _NDIM_2D or arr.shape != expected:
            raise ValueError(
                f'Expected 2D grid with shape {expected}, got {arr.shape}.'
            )
        lat_idx, lon_idx, weights = self.compute_weights(basin_id, polygon)
        if len(weights) == 0:
            return float('nan'), 1.0
        return weighted_mean_valid_with_coverage(
            arr[lat_idx, lon_idx], weights, total_weight=1.0
        )

    def reduce_grid(
        self,
        grid_data: np.ndarray,
        basin_id: str,
        polygon: shapely.geometry.base.BaseGeometry,
    ) -> float:
        """Reduce a 2D ``(lat, lon)`` grid to a scalar for ``basin_id``."""
        val, _ = self.reduce_grid_with_coverage(grid_data, basin_id, polygon)
        return val


class ZonalWeightMatrix:
    """Sparse CSR operator for simultaneous multi-basin zonal reduction."""

    def __init__(
        self,
        basin_ids: Sequence[str],
        lats: np.ndarray,
        lons: np.ndarray,
        matrix: sparse.csr_matrix,
        total_weights: np.ndarray | None = None,
    ):
        """Initialize the sparse zonal weight operator."""
        self.basin_ids = [str(b) for b in basin_ids]
        self._basin_id_to_row = {b: i for i, b in enumerate(self.basin_ids)}
        self.lats = np.asarray(lats, dtype=np.float64)
        self.lons = np.asarray(lons, dtype=np.float64)
        self.matrix = matrix.tocsr().astype(np.float64)

        expected_cols = len(self.lats) * len(self.lons)
        if self.matrix.shape != (len(self.basin_ids), expected_cols):
            raise ValueError(
                f'Matrix shape {self.matrix.shape} does not match'
                f' (N_basins={len(self.basin_ids)},'
                f' N_lat*N_lon={expected_cols}).'
            )
        self.row_weight_sums = (
            np.asarray(self.matrix.sum(axis=1)).ravel().astype(np.float64)
        )
        if total_weights is not None:
            tw = np.asarray(total_weights, dtype=np.float64).ravel()
            if tw.shape != (len(self.basin_ids),):
                raise ValueError(
                    f'total_weights shape {tw.shape} does not match'
                    f' N_basins={len(self.basin_ids)}.'
                )
            self.total_weights = tw
        else:
            self.total_weights = self.row_weight_sums.copy()
        self.has_weights = self.row_weight_sums > _WEIGHT_EPS

    @property
    def num_basins(self) -> int:
        """Return number of basins represented by this operator."""
        return len(self.basin_ids)

    @property
    def grid_shape(self) -> tuple[int, int]:
        """Return expected 2D spatial grid shape ``(n_lat, n_lon)``."""
        return (len(self.lats), len(self.lons))

    @classmethod
    def from_geodataframe(  # noqa: PLR0913, PLR0917 - explicit grid and spatial options
        cls,
        basins_gdf: gpd.GeoDataFrame,
        lats: np.ndarray,
        lons: np.ndarray,
        cell_res_lat: float | None = None,
        cell_res_lon: float | None = None,
        num_workers: int = 1,
        bounds: (
            BoundingBox
            | gpd.GeoDataFrame
            | shapely.geometry.base.BaseGeometry
            | Sequence[float]
            | None
        ) = None,
        buffer_degrees: float = 0.0,
    ) -> ZonalWeightMatrix:
        """Build a ZonalWeightMatrix for all basins in a GeoDataFrame."""
        lats_arr = np.asarray(lats, dtype=np.float64)
        lons_arr = np.asarray(lons, dtype=np.float64)
        dlat = _infer_resolution(lats_arr, cell_res_lat)
        dlon = _infer_resolution(lons_arr, cell_res_lon)
        if bounds is not None:
            lats_arr, lons_arr, _, _ = slice_coordinates_by_bounds(
                lats_arr, lons_arr, bounds, buffer_degrees=buffer_degrees
            )

        basin_ids = [str(b) for b in basins_gdf.index]
        geoms = list(basins_gdf.geometry)
        calc = ZonalWeightCalculator(
            lats_arr, lons_arr, cell_res_lat=dlat, cell_res_lon=dlon
        )
        if num_workers > 1 and len(basin_ids) > _PARALLEL_BASIN_THRESHOLD:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=num_workers
            ) as executor:
                triples = list(
                    executor.map(calc.compute_weights_uncached, geoms)
                )
        else:
            triples = [calc.compute_weights_uncached(g) for g in geoms]

        n_lon = len(lons_arr)
        nonempty = [
            (r, lat_i, lon_i, w)
            for r, (lat_i, lon_i, w) in enumerate(triples)
            if len(w) > 0
        ]
        if nonempty:
            rows = np.concatenate(
                [np.full(len(w), r, dtype=np.int32) for r, _, _, w in nonempty]
            )
            cols = np.concatenate(
                [
                    lat_i.astype(np.int64) * n_lon + lon_i.astype(np.int64)
                    for _, lat_i, lon_i, _ in nonempty
                ]
            )
            vals = np.concatenate([w for _, _, _, w in nonempty])
        else:
            rows = np.array([], dtype=np.int32)
            cols = np.array([], dtype=np.int64)
            vals = np.array([], dtype=np.float64)

        csr = sparse.csr_matrix(
            (vals, (rows, cols)),
            shape=(len(basin_ids), len(lats_arr) * n_lon),
            dtype=np.float64,
        )
        total_weights = np.array(
            [0.0 if (g is None or g.is_empty) else 1.0 for g in geoms],
            dtype=np.float64,
        )
        return cls(
            basin_ids=basin_ids,
            lats=lats_arr,
            lons=lons_arr,
            matrix=csr,
            total_weights=total_weights,
        )

    def get_basin_weights(
        self, basin_id: str
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract ``(lat_idx, lon_idx, weights)`` for a single basin."""
        key = str(basin_id)
        if (idx := self._basin_id_to_row.get(key)) is None:
            raise ValueError(f'{key!r} is not in ZonalWeightMatrix.')
        row = self.matrix.getrow(idx)
        n_lon = len(self.lons)
        return (
            (row.indices // n_lon).astype(np.int32),
            (row.indices % n_lon).astype(np.int32),
            row.data,
        )

    def reduce_2d_with_coverage(
        self, grid_2d: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Reduce a 2D ``(lat, lon)`` array to ``(values, missing_frac)``."""
        arr = np.asarray(grid_2d)
        if arr.ndim != _NDIM_2D or arr.shape != self.grid_shape:
            raise ValueError(
                f'Expected 2D grid with shape {self.grid_shape},'
                f' got {arr.shape}.'
            )
        vals, miss = self.reduce_3d_with_coverage(arr[np.newaxis, :, :])
        return vals[:, 0], miss[:, 0]

    def reduce_2d(self, grid_2d: np.ndarray) -> np.ndarray:
        """Reduce a 2D array ``(lat, lon)`` to a 1D array ``(N_basins,)``."""
        vals, _ = self.reduce_2d_with_coverage(grid_2d)
        return vals

    def reduce_3d_with_coverage(
        self, grid_3d: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Reduce a 3D array ``(T, lat, lon)`` to ``(values, missing_frac)``."""
        arr = np.asarray(grid_3d, dtype=np.float64)
        if arr.ndim != _NDIM_3D or arr.shape[1:] != self.grid_shape:
            raise ValueError(
                f'Expected 3D grid with spatial shape {self.grid_shape},'
                f' got {arr.shape}.'
            )
        t_len = arr.shape[0]
        flat_2d = arr.reshape(t_len, -1).T
        valid_mask = np.isfinite(flat_2d)
        total_w = self.total_weights[:, np.newaxis]
        has_total = total_w > _WEIGHT_EPS
        total_safe = np.where(has_total, total_w, 1.0)

        if np.all(valid_mask):
            numer = self.matrix @ flat_2d
            valid_w = np.broadcast_to(
                self.row_weight_sums[:, np.newaxis], (self.num_basins, t_len)
            )
        else:
            numer = self.matrix @ np.where(valid_mask, flat_2d, 0.0)
            valid_w = self.matrix @ valid_mask.astype(np.float64)

        valid_ratio = np.where(has_total, valid_w / total_safe, 0.0)
        missing_frac = np.where(
            has_total, np.clip(1.0 - valid_ratio, 0.0, 1.0), 1.0
        ).astype(np.float32)
        valid_out = (
            has_total
            & (valid_w > _WEIGHT_EPS)
            & (valid_ratio >= (MIN_VALID_COVERAGE_FRACTION - _COVERAGE_TOL))
        )
        result = np.full((self.num_basins, t_len), np.nan, dtype=np.float32)
        result[valid_out] = (numer[valid_out] / valid_w[valid_out]).astype(
            np.float32
        )
        return result, missing_frac

    def reduce_3d(self, grid_3d: np.ndarray) -> np.ndarray:
        """Reduce a 3D array ``(T, lat, lon)`` to ``(N_basins, T)``."""
        vals, _ = self.reduce_3d_with_coverage(grid_3d)
        return vals

    def reduce_4d_with_coverage(
        self, grid_4d: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Reduce a 4D array ``(T, L, lat, lon)`` to ``(values, missing)``."""
        arr = np.asarray(grid_4d)
        if arr.ndim != _NDIM_4D or arr.shape[2:] != self.grid_shape:
            raise ValueError(
                f'Expected 4D grid with spatial shape {self.grid_shape},'
                f' got {arr.shape}.'
            )
        t_len, l_len, h_len, w_len = arr.shape
        red_3d, miss_3d = self.reduce_3d_with_coverage(
            arr.reshape(t_len * l_len, h_len, w_len)
        )
        return (
            red_3d.reshape(self.num_basins, t_len, l_len),
            miss_3d.reshape(self.num_basins, t_len, l_len),
        )

    def reduce_4d(self, grid_4d: np.ndarray) -> np.ndarray:
        """Reduce a 4D array ``(T, L, lat, lon)`` to ``(N_basins, T, L)``."""
        vals, _ = self.reduce_4d_with_coverage(grid_4d)
        return vals

    def subset(self, basin_ids: Sequence[str]) -> ZonalWeightMatrix:
        """Return a new ZonalWeightMatrix restricted to ``basin_ids``."""
        row_indices = [self._basin_id_to_row[str(b)] for b in basin_ids]
        return ZonalWeightMatrix(
            basin_ids=basin_ids,
            lats=self.lats,
            lons=self.lons,
            matrix=self.matrix[row_indices, :],
            total_weights=self.total_weights[row_indices].copy(),
        )

    def crop_to_coords(
        self,
        sub_lats: np.ndarray,
        sub_lons: np.ndarray,
        atol: float = _GRID_SPACING_ATOL,
        *,
        allow_dropped_weights: bool = True,
    ) -> ZonalWeightMatrix:
        """Crop this weight matrix onto ``(sub_lats, sub_lons)``.

        Preserves ``self.total_weights`` so partial-domain reductions retain
        true missing-coverage fractions. Set ``allow_dropped_weights=False`` to
        raise ``ValueError`` if any basin loses nonzero weight (for example,
        due to a grid or resolution mismatch).
        """
        sub_lats_arr = np.asarray(sub_lats, dtype=np.float64)
        sub_lons_arr = np.asarray(sub_lons, dtype=np.float64)
        lat_orig = _match_coord_indices(
            self.lats, sub_lats_arr, atol, 'sub_lat'
        )
        lon_orig = _match_coord_indices(
            self.lons,
            sub_lons_arr,
            atol,
            'sub_lon',
            wrap_deg=_FULL_CIRCLE_DEG,
        )
        selected_cols = (
            lat_orig[:, None] * len(self.lons) + lon_orig[None, :]
        ).ravel()
        cropped_matrix = self.matrix[:, selected_cols].tocsr()
        if not allow_dropped_weights:
            orig_sums = self.row_weight_sums
            cropped_sums = (
                np.asarray(cropped_matrix.sum(axis=1))
                .ravel()
                .astype(np.float64)
            )
            lost_mask = (orig_sums > _WEIGHT_EPS) & ~np.isclose(
                cropped_sums, orig_sums, rtol=_COVERAGE_TOL, atol=_WEIGHT_EPS
            )
            if np.any(lost_mask):
                dropped = np.maximum(
                    orig_sums[lost_mask] - cropped_sums[lost_mask], 0.0
                )
                n_lost = int(np.sum(lost_mask))
                max_frac = float(np.max(dropped / orig_sums[lost_mask]))
                raise ValueError(
                    'Cropping ZonalWeightMatrix dropped nonzero weights for '
                    f'{n_lost}/{self.num_basins} basin(s) '
                    f'(max dropped fraction={max_frac:.4f}); '
                    'check for a grid or resolution mismatch.'
                )
        return ZonalWeightMatrix(
            basin_ids=self.basin_ids,
            lats=sub_lats_arr,
            lons=sub_lons_arr,
            matrix=cropped_matrix,
            total_weights=self.total_weights.copy(),
        )

    def crop_to_bounds(
        self,
        bounds: (
            BoundingBox
            | gpd.GeoDataFrame
            | shapely.geometry.base.BaseGeometry
            | Sequence[float]
        ),
        buffer_degrees: float = 0.0,
    ) -> ZonalWeightMatrix:
        """Crop this ZonalWeightMatrix to a BoundingBox or GeoDataFrame."""
        sub_lats, sub_lons, _, _ = slice_coordinates_by_bounds(
            self.lats, self.lons, bounds, buffer_degrees=buffer_degrees
        )
        return self.crop_to_coords(sub_lats, sub_lons)

    def save(self, path: str | os.PathLike[str]) -> None:
        """Atomically save the sparse weight matrix to a compressed ``.npz``."""
        with atomic_write_path(path, suffix='.npz') as tmp_path:
            np.savez_compressed(
                tmp_path,
                basin_ids=np.array(self.basin_ids, dtype=str),
                lats=self.lats,
                lons=self.lons,
                data=self.matrix.data,
                indices=self.matrix.indices,
                indptr=self.matrix.indptr,
                shape=np.array(self.matrix.shape, dtype=np.int64),
                total_weights=self.total_weights,
            )

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> ZonalWeightMatrix:
        """Load a precomputed ZonalWeightMatrix from a ``.npz`` archive."""
        with np.load(path, allow_pickle=False) as npz:
            csr = sparse.csr_matrix(
                (npz['data'], npz['indices'], npz['indptr']),
                shape=tuple(npz['shape']),
                dtype=np.float64,
            )
            return cls(
                basin_ids=[str(b) for b in npz['basin_ids']],
                lats=npz['lats'],
                lons=npz['lons'],
                matrix=csr,
                total_weights=(
                    npz['total_weights']
                    if 'total_weights' in npz.files
                    else None
                ),
            )
