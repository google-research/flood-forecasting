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

"""Vector unit-catchment delineation (HydroBASINS Level 12 & MERIT-Basins)."""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import shapely
from shapely.geometry import (
    LineString,
    MultiLineString,
    MultiPolygon,
    Point,
    Polygon,
    mapping,
    shape,
)
from shapely.ops import unary_union

from openhydronet.multimet.utils.geometry import (
    extract_polygonal,
    geodesic_area_km2,
)

if TYPE_CHECKING:
    from shapely.geometry.base import BaseGeometry

    from openhydronet.multimet.catchment_delineation.hydrography import (
        UnitCatchmentLayer,
    )

_MIN_REACH_VERTICES: int = 2
_COORD_NDIM: int = 2
_SEGMENT_DISTANCE_EPSILON: float = 1e-6
_NORM_EPSILON: float = 1e-9
_MIN_HALF_PLANE_DIAG_DEG: float = 0.2
_HALF_PLANE_DIAG_MULTIPLIER: float = 4.0


def _repair_polygonal(geom: BaseGeometry) -> Polygon | MultiPolygon:
    """Repair invalid geometry and extract Polygon/MultiPolygon parts."""
    repaired = geom if geom.is_valid else shapely.make_valid(geom)
    poly = extract_polygonal(repaired)
    return poly if isinstance(poly, (Polygon, MultiPolygon)) else Polygon()


def _get_target_line(reach_line: object, snapped_pt: Point) -> LineString:
    """Validate and resolve a reach geometry to a single target LineString."""
    if isinstance(reach_line, dict):
        reach_line = shape(reach_line)
    if isinstance(reach_line, MultiLineString):
        if reach_line.is_empty:
            raise ValueError('reach_line must not be empty.')
        lines = [
            ln
            for ln in reach_line.geoms
            if not ln.is_empty and len(ln.coords) >= _MIN_REACH_VERTICES
        ]
        if not lines:
            raise ValueError(
                'MultiLineString reach_line contains no valid segments.'
            )
        return min(lines, key=lambda ln: ln.distance(snapped_pt))
    if isinstance(reach_line, LineString):
        if reach_line.is_empty:
            raise ValueError('reach_line must not be empty.')
        return reach_line
    raise TypeError(
        'Expected LineString, MultiLineString, or GeoJSON mapping, '
        f'got {type(reach_line).__name__}.'
    )


def _get_segment_pts(
    target_line: LineString, snapped_pt: Point
) -> tuple[np.ndarray, np.ndarray]:
    """Return 2D endpoints of the non-degenerate segment near ``snapped_pt``."""
    raw = np.asarray(target_line.coords, dtype=float)
    if raw.ndim != _COORD_NDIM or len(raw) < _MIN_REACH_VERTICES:
        raise ValueError('reach_line must have at least 2 vertices.')
    pts = raw[:, :2]
    diffs = np.diff(pts, axis=0)
    raw_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    keep = np.concatenate(([True], raw_lens >= _NORM_EPSILON))
    deduped = pts[keep]
    if len(deduped) < _MIN_REACH_VERTICES:
        raise ValueError('Degenerate zero-length reach segment at pour point.')

    clean_line = LineString(deduped)
    proj_dist = clean_line.project(snapped_pt)
    clean_diffs = np.diff(deduped, axis=0)
    cum_lens = np.cumsum(np.hypot(clean_diffs[:, 0], clean_diffs[:, 1]))
    matches = np.flatnonzero(cum_lens >= proj_dist - _SEGMENT_DISTANCE_EPSILON)
    seg_idx = int(matches[0]) if matches.size > 0 else len(deduped) - 2
    return deduped[seg_idx], deduped[seg_idx + 1]


def _create_half_plane(
    p1: np.ndarray,
    p2: np.ndarray,
    snapped_pt: Point,
    bounds: tuple[float, float, float, float],
    *,
    flip: bool = False,
) -> Polygon:
    """Construct the cos(lat)-scaled orthogonal upstream half-plane polygon."""
    cos_lat = max(1e-6, math.cos(math.radians(snapped_pt.y)))
    v_deg_raw = p2 - p1
    v_metric = np.array([v_deg_raw[0] * cos_lat, v_deg_raw[1]], dtype=float)
    if flip:
        v_metric = -v_metric
    v_norm_len = float(np.linalg.norm(v_metric))
    if v_norm_len < _NORM_EPSILON:
        raise ValueError('Degenerate zero-length reach segment at pour point.')

    v_unit_m = v_metric / v_norm_len
    perp_unit_m = np.array([-v_unit_m[1], v_unit_m[0]], dtype=float)
    v_deg = np.array([v_unit_m[0] / cos_lat, v_unit_m[1]], dtype=float)
    perp_deg = np.array([perp_unit_m[0] / cos_lat, perp_unit_m[1]], dtype=float)

    diag = (
        max(
            _MIN_HALF_PLANE_DIAG_DEG,
            math.hypot(
                (bounds[2] - bounds[0]) * cos_lat, bounds[3] - bounds[1]
            ),
        )
        * _HALF_PLANE_DIAG_MULTIPLIER
    )
    p0 = np.array([snapped_pt.x, snapped_pt.y], dtype=float)
    return Polygon(
        [
            p0 - diag * perp_deg,
            p0 + diag * perp_deg,
            p0 + diag * perp_deg - diag * v_deg,
            p0 - diag * perp_deg - diag * v_deg,
            p0 - diag * perp_deg,
        ]
    )


def clip_unit_catchment_to_pour_point(
    unit_polygon: Polygon | MultiPolygon,
    reach_line: LineString | MultiLineString | dict[str, object],
    pour_lat: float,
    pour_lon: float,
    *,
    flip: bool = False,
) -> Polygon | MultiPolygon:
    """Clip a unit catchment polygon to the upstream side of a pour point."""
    if not isinstance(unit_polygon, (Polygon, MultiPolygon)):
        raise TypeError(
            'unit_polygon must be a Polygon or MultiPolygon, '
            f'got {type(unit_polygon).__name__}.'
        )
    if unit_polygon.is_empty:
        raise ValueError(
            'unit_polygon must be a non-empty Polygon or MultiPolygon.'
        )

    poly = _repair_polygonal(unit_polygon)
    if poly.is_empty:
        raise ValueError(
            'unit_polygon could not be repaired into a valid polygon.'
        )

    snapped_pt = Point(pour_lon, pour_lat)
    target_line = _get_target_line(reach_line, snapped_pt)
    p1, p2 = _get_segment_pts(target_line, snapped_pt)
    half_plane = _create_half_plane(p1, p2, snapped_pt, poly.bounds, flip=flip)

    clipped = _repair_polygonal(poly.intersection(half_plane))
    if clipped.is_empty or clipped.area <= 0:
        raise ValueError(
            f'Clipping unit catchment at ({pour_lat:.5f}, {pour_lon:.5f}) '
            'produced an empty geometry.'
        )
    return clipped


@dataclass(frozen=True)
class VectorCatchment:
    """Result of a vector unit-catchment delineation."""

    geometry: Polygon | MultiPolygon
    area_km2: float
    unit_ids: list[int]
    outlet_unit_id: int
    dataset: str
    mode: str

    @property
    def bbox(self) -> dict[str, float]:
        """Return bounding box coordinates rounded to 5 decimal places."""
        bounds = self.geometry.bounds
        return {
            'min_lon': round(float(bounds[0]), 5),
            'min_lat': round(float(bounds[1]), 5),
            'max_lon': round(float(bounds[2]), 5),
            'max_lat': round(float(bounds[3]), 5),
        }

    @property
    def delineation_method(self) -> str:
        """Return human-readable label for the vector delineation mode."""
        if self.dataset == 'merit-hydro':
            if self.mode == 'exact_pour_point':
                return 'MERIT-Basins Exact Pour-Point Drainage Basin'
            if self.mode == 'unit_catchment':
                return 'MERIT-Basins Official Unit Catchment Polygon'
            return 'MERIT-Basins Official Unit Ridgeline Watershed'
        if self.mode == 'exact_pour_point':
            return 'Exact Pour-Point Drainage Basin (On-The-Fly Delineation)'
        if self.mode == 'unit_catchment':
            return 'HydroBASINS Level 12 Unit Catchment Polygon'
        return 'HydroBASINS Level 12 Official Ridgeline Polygon'

    def to_feature(
        self,
        *,
        catchment_id: str | None = None,
        outlet: dict[str, object] | None = None,
        extra_properties: dict[str, object] | None = None,
    ) -> dict[str, object]:
        """Serialize the delineated vector catchment to a GeoJSON Feature."""
        cid = catchment_id or f'catchment_{self.dataset}_{self.outlet_unit_id}'
        props: dict[str, object] = {
            'catchment_id': cid,
            'dataset': self.dataset,
            'area_km2': self.area_km2,
            'bbox': self.bbox,
            'outlet_unit_id': self.outlet_unit_id,
            'upstream_reaches_count': len(self.unit_ids),
            'delineation_method': self.delineation_method,
            'delineation_mode': self.mode,
        }
        if outlet is not None:
            props['outlet'] = outlet
        if extra_properties:
            props.update(extra_properties)
        return {
            'type': 'Feature',
            'properties': props,
            'geometry': mapping(self.geometry),
        }


class UnitCatchmentDelineator:
    """Delineates catchments from vector unit-catchment layers."""

    def __init__(self, layer: UnitCatchmentLayer) -> None:
        """Initialize the delineator with a unit-catchment topological layer."""
        self.layer = layer

    def _build_catchment(
        self,
        *,
        geometry: BaseGeometry,
        unit_ids: list[int],
        outlet_unit_id: int,
        mode: str,
        reported_area_km2: float = 0.0,
    ) -> VectorCatchment:
        """Validate polygonal geometry, compute area, and construct result."""
        poly = _repair_polygonal(geometry)
        if poly.is_empty:
            raise ValueError(
                f'Delineated catchment for unit {outlet_unit_id} is empty.'
            )
        area_km2 = (
            round(float(reported_area_km2), 1)
            if reported_area_km2 > 0
            else round(float(geodesic_area_km2(poly)), 1)
        )
        return VectorCatchment(
            geometry=poly,
            area_km2=area_km2,
            unit_ids=unit_ids,
            outlet_unit_id=int(outlet_unit_id),
            dataset=self.layer.dataset,
            mode=mode,
        )

    def delineate_ridgeline(
        self,
        unit_id: int,
        *,
        max_units: int | None = None,
    ) -> VectorCatchment:
        """Dissolve all unit catchments upstream of ``unit_id``."""
        units = self.layer.upstream_units(unit_id, max_units=max_units)
        if not units:
            raise ValueError(f'Unit catchment {unit_id} not found in layer.')
        geoms = [
            repaired
            for u in units
            if u.geometry is not None
            and not u.geometry.is_empty
            and not (repaired := _repair_polygonal(u.geometry)).is_empty
        ]
        if not geoms:
            raise ValueError(
                f'No valid geometries found upstream of unit {unit_id}.'
            )
        all_areas_valid = all(
            math.isfinite(float(u.area_km2)) and float(u.area_km2) > 0.0
            for u in units
        )
        total_sub_area = (
            sum(float(u.area_km2) for u in units) if all_areas_valid else 0.0
        )
        return self._build_catchment(
            geometry=unary_union(geoms),
            unit_ids=[u.unit_id for u in units],
            outlet_unit_id=unit_id,
            mode='official_ridgeline',
            reported_area_km2=total_sub_area,
        )

    def delineate_exact_pour_point(
        self,
        unit_id: int,
        pour_lat: float,
        pour_lon: float,
        reach_geometry: LineString | MultiLineString | dict[str, object],
        *,
        max_units: int | None = None,
    ) -> VectorCatchment:
        """Dissolve upstream tributaries and clip outlet unit at pour point."""
        units = self.layer.upstream_units(unit_id, max_units=max_units)
        if not units:
            raise ValueError(f'Unit catchment {unit_id} not found in layer.')
        outlet_unit = next((u for u in units if u.unit_id == unit_id), None)
        if outlet_unit is None or outlet_unit.geometry is None:
            raise ValueError(
                f'Outlet unit catchment {unit_id} has no geometry.'
            )

        outlet_poly = _repair_polygonal(outlet_unit.geometry)
        clipped_local = clip_unit_catchment_to_pour_point(
            outlet_poly, reach_geometry, pour_lat, pour_lon
        )
        trib_geoms = [
            repaired
            for u in units
            if u.unit_id != unit_id
            and u.geometry is not None
            and not u.geometry.is_empty
            and not (repaired := _repair_polygonal(u.geometry)).is_empty
        ]
        if trib_geoms:
            trib_union = unary_union(trib_geoms)
            if not clipped_local.intersects(trib_union):
                with contextlib.suppress(ValueError):
                    flipped = clip_unit_catchment_to_pour_point(
                        outlet_poly,
                        reach_geometry,
                        pour_lat,
                        pour_lon,
                        flip=True,
                    )
                    if flipped.intersects(trib_union):
                        clipped_local = flipped

        return self._build_catchment(
            geometry=unary_union([*trib_geoms, clipped_local]),
            unit_ids=[u.unit_id for u in units],
            outlet_unit_id=unit_id,
            mode='exact_pour_point',
        )

    def delineate_unit_catchment(self, unit_id: int) -> VectorCatchment:
        """Return the single local unit catchment polygon for ``unit_id``."""
        unit = self.layer.get_unit(unit_id)
        if unit is None or unit.geometry is None or unit.geometry.is_empty:
            raise ValueError(f'Unit catchment {unit_id} not found in layer.')
        return self._build_catchment(
            geometry=unit.geometry,
            unit_ids=[unit.unit_id],
            outlet_unit_id=unit.unit_id,
            mode='unit_catchment',
            reported_area_km2=float(unit.area_km2),
        )
