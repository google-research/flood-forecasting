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

"""Domain models for vector river networks and unit-catchment topologies."""

from __future__ import annotations

import logging
import math
import re
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np
import shapely
import shapely.affinity
from shapely.geometry import Point

from openhydronet.multimet.catchment_delineation._hydrography_io import (
    HYDRORIVERS_FILENAME,
    PARQUET_VECTOR_SUFFIXES,
    RIVERATLAS_FILENAMES,
    RIVERATLAS_NESTED_GLOBS,
    RIVERATLAS_PREFERRED_NAMES,
    RIVERATLAS_REGIONAL_GLOBS,
    SUPPORTED_VECTOR_FILE_SUFFIXES,
    VectorSource,
    discover_partitions,
    extract_parquet_geom_col,
    is_null_value,
    is_readable_vector_source,
    list_river_layers,
    merit_partition_for_comid,
    merit_partitions_for_level1,
    read_hydrorivers,
    read_merit_basins_rivers,
    read_raw_layer,
    resolve_hydrorivers_sources,
    safe_float_at,
    safe_int_at,
)
from openhydronet.multimet.catchment_delineation.delineator import (
    CatchmentCoverageError,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from shapely.geometry.base import BaseGeometry

logger = logging.getLogger(__name__)

_HYBAS_LEVEL_RE = re.compile(r'_lev(\d{2})(?:_|\.)', re.IGNORECASE)
_HYBAS_TARGET_LEVEL: str = '12'
_KM_PER_DEGREE: float = 111.0
_METERS_PER_DEGREE: float = 111000.0
_MIN_COMID_DIGITS: int = 2
_MAX_LON_DEG: float = 180.0
_MIN_LON_DEG: float = -180.0
_MAX_LAT_DEG: float = 90.0
_MIN_LAT_DEG: float = -90.0
_ANTIMERIDIAN_GUARD_LON: float = 170.0


@dataclass(frozen=True)
class Partition:
    """Spatial partition descriptor for a hydrography shapefile."""

    path: Path
    bounds: tuple[float, float, float, float]
    name: str
    pfaf_code: str | None = None


@dataclass(frozen=True)
class Reach:
    """Normalized river network reach record."""

    reach_id: int
    dataset: str
    stream_order: int
    upstream_area_km2: float
    next_down: int
    length_km: float
    geometry: BaseGeometry
    extra: Mapping[str, float | int]


@dataclass(frozen=True)
class UnitCatchment:
    """Normalized unit catchment polygon record."""

    unit_id: int
    next_down: int
    area_km2: float
    geometry: BaseGeometry
    main_basin_id: int | None = None


class RiverSnapError(ValueError):
    """Raised when no vector river reach is found within the snap tolerance."""


@dataclass(frozen=True)
class ReachSnap:
    """Result of snapping a coordinate pair onto a vector river reach."""

    reach: Reach
    lat: float
    lon: float
    distance_m: float


def _build_snap_bbox(
    lat: float, lon: float, search_radius_km: float, cos_lat: float
) -> tuple[float, float, float, float]:
    """Compute a lat/lon search bbox, wrapping across +/-180 deg if needed."""
    lat_radius = search_radius_km / _KM_PER_DEGREE
    lon_radius = search_radius_km / (_KM_PER_DEGREE * cos_lat)
    min_lat = max(_MIN_LAT_DEG, lat - lat_radius)
    max_lat = min(_MAX_LAT_DEG, lat + lat_radius)
    if lon_radius >= _MAX_LON_DEG:
        return (_MIN_LON_DEG, min_lat, _MAX_LON_DEG, max_lat)

    min_lon = lon - lon_radius
    max_lon = lon + lon_radius
    if min_lon < _MIN_LON_DEG:
        min_lon += 360.0
    elif max_lon > _MAX_LON_DEG:
        max_lon -= 360.0
    return (min_lon, min_lat, max_lon, max_lat)


def _unwrap_geom_near_lon(
    geom: shapely.Geometry, ref_lon: float
) -> shapely.Geometry:
    """Shift geometry vertex longitudes into [ref_lon - 180, ref_lon + 180]."""

    def _shift(coords: np.ndarray) -> np.ndarray:
        out = coords.copy()
        out[:, 0] = ref_lon + (((out[:, 0] - ref_lon + 180.0) % 360.0) - 180.0)
        return out

    return shapely.transform(geom, _shift)


def _normalize_lon(lon: float) -> float:
    """Wrap a longitude back into [-180.0, 180.0] only when out of range."""
    if _MIN_LON_DEG <= lon <= _MAX_LON_DEG:
        return lon
    return ((lon + _MAX_LON_DEG) % 360.0) - _MAX_LON_DEG


class RiverNetwork:
    """Vector river network supporting spatial queries and reach snapping."""

    def __init__(
        self,
        dataset: str,
        *,
        hydrorivers_shp: Path | None = None,
        hydrorivers_sources: tuple[VectorSource, ...] | None = None,
        merit_partitions: tuple[Partition, ...] | None = None,
    ) -> None:
        """Initialize the river network with dataset backing files."""
        self.dataset = dataset
        self._hydrorivers_shp = hydrorivers_shp
        self._hydrorivers_sources = hydrorivers_sources
        self._merit_partitions = merit_partitions

    @classmethod
    def from_hydrorivers(cls, shp_path: str | Path) -> RiverNetwork:
        """Construct a RiverNetwork backed by RiverATLAS v1.0 or HydroRIVERS.

        Accepts a single vector file (`.shp`, `.gpkg`, `.geoparquet`,
        `.parquet`), an ESRI `.gdb` directory (`RiverATLAS_v10.gdb`), or a
        directory of regional `RiverATLAS_v10_*.shp` / `HydroRIVERS_v10_*.shp`
        shapefiles.
        """
        resolved = Path(shp_path).expanduser().resolve()
        sources = tuple(resolve_hydrorivers_sources(resolved))
        return cls(
            'hydroatlas',
            hydrorivers_shp=resolved,
            hydrorivers_sources=sources,
        )

    @classmethod
    def from_riveratlas(cls, riveratlas_path: str | Path) -> RiverNetwork:
        """Construct a RiverNetwork backed by CC-BY-4.0 RiverATLAS v1.0."""
        return cls.from_hydrorivers(riveratlas_path)

    @classmethod
    def from_merit_basins(cls, merit_basins_dir: str | Path) -> RiverNetwork:
        """Construct a RiverNetwork backed by MERIT-Basins shapefiles."""
        partitions = discover_partitions(merit_basins_dir, 'riv_pfaf_*.shp')
        if not partitions:
            raise FileNotFoundError(
                'No MERIT-Basins river shapefiles (riv_pfaf_*.shp) found in '
                f'{merit_basins_dir}'
            )
        return cls('merit-hydro', merit_partitions=partitions)

    @property
    def partitions(self) -> tuple[Partition, ...]:
        """Return spatial partitions for partitioned networks (MERIT-Basins)."""
        return self._merit_partitions or ()

    def query_reaches(
        self,
        bbox: tuple[float, float, float, float] | None = None,
        *,
        min_stream_order: int | None = None,
        min_upstream_area_km2: float | None = None,
        simplify_tolerance_deg: float | None = None,
    ) -> list[Reach]:
        """Query reaches intersecting bbox and meeting order/area filters."""
        if self.dataset == 'hydroatlas':
            reader, source, missing_msg = (
                read_hydrorivers,
                (
                    self._hydrorivers_sources
                    if self._hydrorivers_sources is not None
                    else self._hydrorivers_shp
                ),
                'HydroRIVERS shapefile path is not set.',
            )
        elif self.dataset == 'merit-hydro':
            reader, source, missing_msg = (
                read_merit_basins_rivers,
                self._merit_partitions,
                'MERIT-Basins partitions are not set.',
            )
        else:
            raise ValueError(
                f'Unsupported river network dataset: {self.dataset}'
            )
        if source is None:
            raise RuntimeError(missing_msg)
        reaches = reader(
            source,
            bbox=bbox,
            min_stream_order=min_stream_order,
            min_upstream_area_km2=min_upstream_area_km2,
        )
        if simplify_tolerance_deg is not None and simplify_tolerance_deg > 0.0:
            reaches = [
                replace(r, geometry=r.geometry.simplify(simplify_tolerance_deg))
                for r in reaches
            ]
        return reaches

    def try_snap_to_reach(
        self,
        lat: float,
        lon: float,
        *,
        search_radius_km: float = 5.0,
        max_distance_m: float = 250.0,
        area_weight: float = 0.25,
    ) -> ReachSnap | None:
        """Snap (lat, lon) onto the nearest river reach or return None.

        Applies ``cos(lat)`` east-west scaling in both the bounding-box search
        radius and the local tangent-plane projection/distance computation so
        snapping remains isotropic at mid and high latitudes, enforces
        ``dist_m <= max_distance_m`` before scoring candidates, and handles
        antimeridian-crossing search windows and geometries.
        """
        if not (math.isfinite(lat) and math.isfinite(lon)):
            raise ValueError(
                f'Coordinates ({lat}, {lon}) must be finite numbers.'
            )
        if search_radius_km <= 0.0 or max_distance_m <= 0.0:
            raise ValueError(
                'search_radius_km and max_distance_m must be positive.'
            )

        cos_lat = max(1e-6, math.cos(math.radians(lat)))
        search_bbox = _build_snap_bbox(lat, lon, search_radius_km, cos_lat)
        candidates = self.query_reaches(bbox=search_bbox)
        if not candidates:
            return None

        unwrap_needed = (
            search_bbox[0] > search_bbox[2]
            or abs(lon) > _ANTIMERIDIAN_GUARD_LON
        )
        click_pt = Point(lon, lat)
        best_snap: ReachSnap | None = None
        min_score = float('inf')

        for reach in candidates:
            geom = reach.geometry
            if geom is None or geom.is_empty:
                continue
            work_geom = (
                _unwrap_geom_near_lon(geom, lon) if unwrap_needed else geom
            )
            scaled_geom = shapely.affinity.scale(
                work_geom, xfact=cos_lat, yfact=1.0, origin=(lon, lat)
            )
            dist_deg = float(scaled_geom.distance(click_pt))
            dist_m = dist_deg * _METERS_PER_DEGREE
            if dist_m > max_distance_m:
                continue

            score = dist_deg / (
                1.0
                + math.log10(max(1.0, float(reach.upstream_area_km2)))
                * area_weight
            )
            if score < min_score:
                proj_pt_scaled = scaled_geom.interpolate(
                    scaled_geom.project(click_pt)
                )
                proj_lat = float(proj_pt_scaled.y)
                proj_lon_unwrapped = (
                    lon + (float(proj_pt_scaled.x) - lon) / cos_lat
                )
                exact_dist_m = float(
                    math.hypot(
                        (proj_lat - lat) * _METERS_PER_DEGREE,
                        (proj_lon_unwrapped - lon)
                        * _METERS_PER_DEGREE
                        * cos_lat,
                    )
                )
                if exact_dist_m > max_distance_m:
                    continue
                min_score = score
                best_snap = ReachSnap(
                    reach=reach,
                    lat=proj_lat,
                    lon=_normalize_lon(proj_lon_unwrapped),
                    distance_m=exact_dist_m,
                )

        return best_snap

    def snap_to_reach(
        self,
        lat: float,
        lon: float,
        *,
        search_radius_km: float = 5.0,
        max_distance_m: float = 250.0,
        area_weight: float = 0.25,
    ) -> ReachSnap:
        """Snap (lat, lon) onto the nearest river reach or raise error."""
        snap = self.try_snap_to_reach(
            lat,
            lon,
            search_radius_km=search_radius_km,
            max_distance_m=max_distance_m,
            area_weight=area_weight,
        )
        if snap is None:
            raise RiverSnapError(
                f'No river reach found within {max_distance_m:.1f} m '
                f'(search_radius_km={search_radius_km:.2f}) of '
                f'({lat:.4f}, {lon:.4f}).'
            )
        return snap


@runtime_checkable
class UnitCatchmentLayer(Protocol):
    """Protocol for partitioned vector unit-catchment topologies."""

    dataset: str

    def try_locate_unit(self, lat: float, lon: float) -> int | None:
        """Return the unit_id of the polygon containing (lat, lon) or None."""
        ...

    def locate_unit(self, lat: float, lon: float) -> int:
        """Return the unit_id containing (lat, lon) or raise LookupError."""
        ...

    def get_unit(self, unit_id: int) -> UnitCatchment:
        """Return a single UnitCatchment by ID or raise LookupError."""
        ...

    def upstream_units(
        self, unit_id: int, *, max_units: int | None = None
    ) -> list[UnitCatchment]:
        """Return all upstream UnitCatchments or raise on limit."""
        ...


class BaseUnitCatchmentLayer:
    """Shared point-in-polygon lookup logic for unit-catchment layers."""

    _unit_id_col: str
    _dataset_label: str

    def _locate_partitions(self) -> tuple[Partition, ...]:
        raise NotImplementedError

    def try_locate_unit(self, lat: float, lon: float) -> int | None:
        """Return the unit_id of the polygon containing (lat, lon) or None."""
        if not (math.isfinite(lat) and math.isfinite(lon)):
            raise ValueError(
                f'Coordinates ({lat}, {lon}) must be finite numbers.'
            )
        pt = Point(lon, lat)
        point_bbox = (lon, lat, lon, lat)
        for part in self._locate_partitions():
            b0, b1, b2, b3 = part.bounds
            if lon < b0 or lon > b2 or lat < b1 or lat > b3:
                continue
            cols, wkb = read_raw_layer(
                part.path, bbox=point_bbox, columns=[self._unit_id_col]
            )
            if wkb is None:
                continue
            geoms = shapely.from_wkb(wkb)
            ids_col = cols[self._unit_id_col]
            for i, geom in enumerate(geoms):
                if (
                    geom is not None
                    and not geom.is_empty
                    and not is_null_value(ids_col[i])
                    and (geom.contains(pt) or geom.touches(pt))
                ):
                    return int(ids_col[i])
        return None

    def locate_unit(self, lat: float, lon: float) -> int:
        """Locate the unit polygon containing (lat, lon) or raise."""
        unit_id = self.try_locate_unit(lat, lon)
        if unit_id is None:
            raise LookupError(
                f'No {self._dataset_label} unit catchment polygon contains '
                f'({lat:.4f}, {lon:.4f}).'
            )
        return unit_id


def _filter_hydrobasins_level12(
    partitions: tuple[Partition, ...],
    directory: Path,
) -> tuple[Partition, ...]:
    """Select HydroBASINS Level-12 partitions or reject non-lev12 mixes."""
    lev12: list[Partition] = []
    other_levels: dict[str, list[Partition]] = {}
    untagged: list[Partition] = []
    for part in partitions:
        match = _HYBAS_LEVEL_RE.search(part.name)
        if match is None:
            untagged.append(part)
        elif match.group(1) == _HYBAS_TARGET_LEVEL:
            lev12.append(part)
        else:
            other_levels.setdefault(match.group(1), []).append(part)

    if not other_levels:
        return partitions
    if lev12 and not untagged:
        logger.warning(
            'Ignoring non-lev12 HydroBASINS shapefile(s) in %s (levels=%s); '
            'using %d lev12 file(s).',
            directory,
            sorted(other_levels),
            len(lev12),
        )
        return tuple(lev12)
    levels_found = sorted({*other_levels, *(['12'] if lev12 else [])})
    raise ValueError(
        f'HydroBasinsLayer requires Level 12 (lev12) shapefiles in '
        f'{directory}; found incompatible/mixed levels {levels_found}.'
    )


class HydroBasinsLayer(BaseUnitCatchmentLayer):
    """HydroBASINS Level-12 unit-catchment topological layer."""

    dataset: str = 'hydroatlas'
    _unit_id_col: str = 'HYBAS_ID'
    _dataset_label: str = 'HydroBASINS'

    def __init__(self, hydrobasins_dir: str | Path) -> None:
        """Initialize the HydroBASINS layer from a directory of shapefiles."""
        self.hydrobasins_dir = Path(hydrobasins_dir).expanduser().resolve()
        discovered = discover_partitions(self.hydrobasins_dir, '*.shp')
        if not discovered:
            raise FileNotFoundError(
                f'No HydroBASINS shapefiles found in {self.hydrobasins_dir}'
            )
        self.partitions: tuple[Partition, ...] = _filter_hydrobasins_level12(
            discovered, self.hydrobasins_dir
        )

    def _locate_partitions(self) -> tuple[Partition, ...]:
        return self.partitions

    def _read_units_from_partition(
        self,
        part: Partition,
        *,
        bbox: tuple[float, float, float, float] | None = None,
        where: str | None = None,
    ) -> list[UnitCatchment]:
        cols, wkb = read_raw_layer(part.path, bbox=bbox, where=where)
        if wkb is None:
            return []
        geoms = shapely.from_wkb(wkb)
        hybas_ids = cols['HYBAS_ID']
        next_downs = cols.get('NEXT_DOWN')
        sub_areas = cols.get('SUB_AREA')
        main_bas = cols.get('MAIN_BAS')

        units: list[UnitCatchment] = []
        for i, geom in enumerate(geoms):
            if geom is None or geom.is_empty or is_null_value(hybas_ids[i]):
                continue
            main_id = (
                None
                if main_bas is None or is_null_value(main_bas[i])
                else int(main_bas[i])
            )
            units.append(
                UnitCatchment(
                    unit_id=int(hybas_ids[i]),
                    next_down=safe_int_at(next_downs, i, 0),
                    area_km2=safe_float_at(sub_areas, i, 0.0),
                    geometry=geom,
                    main_basin_id=main_id,
                )
            )
        return units

    def _find_unit_and_partition(
        self,
        unit_id: int,
        *,
        hint_lat: float | None = None,
        hint_lon: float | None = None,
    ) -> tuple[UnitCatchment, Partition]:
        ordered_parts = list(self.partitions)
        if hint_lat is not None and hint_lon is not None:
            ordered_parts.sort(
                key=lambda p: (
                    not (
                        p.bounds[0] <= hint_lon <= p.bounds[2]
                        and p.bounds[1] <= hint_lat <= p.bounds[3]
                    )
                )
            )
        where_clause = f'HYBAS_ID = {int(unit_id)}'
        for part in ordered_parts:
            units = self._read_units_from_partition(part, where=where_clause)
            if units:
                return units[0], part
        raise LookupError(f'HydroBASINS unit_id {unit_id} not found.')

    def get_unit(self, unit_id: int) -> UnitCatchment:
        """Return a single HydroBASINS unit catchment by HYBAS_ID."""
        unit, _ = self._find_unit_and_partition(unit_id)
        return unit

    def upstream_units(
        self, unit_id: int, *, max_units: int | None = None
    ) -> list[UnitCatchment]:
        """Traverse upstream HydroBASINS L12 units within the same MAIN_BAS."""
        outlet_unit, part = self._find_unit_and_partition(unit_id)
        where_clause = (
            f'MAIN_BAS = {outlet_unit.main_basin_id}'
            if outlet_unit.main_basin_id is not None
            else None
        )
        basin_units = self._read_units_from_partition(part, where=where_clause)
        by_id: dict[int, UnitCatchment] = {u.unit_id: u for u in basin_units}
        if outlet_unit.unit_id not in by_id:
            by_id[outlet_unit.unit_id] = outlet_unit

        down_to_up = _build_down_to_up(
            (u.unit_id, u.next_down) for u in by_id.values()
        )

        visited = _bfs_upstream_ids(
            int(unit_id),
            down_to_up,
            max_units=max_units,
            dataset_label='HydroBASINS',
        )
        return [by_id[uid] for uid in visited if uid in by_id]


def _build_down_to_up(
    edges: Iterable[tuple[int, int]],
) -> dict[int, list[int]]:
    """Build a ``next_down -> [upstream_ids]`` adjacency mapping."""
    down_to_up: dict[int, list[int]] = {}
    for uid, nid in edges:
        down_to_up.setdefault(nid, []).append(uid)
    return down_to_up


def _bfs_upstream_ids(
    start_id: int,
    down_to_up: dict[int, list[int]],
    *,
    max_units: int | None,
    dataset_label: str,
) -> set[int]:
    """Traverse upstream unit IDs via BFS, raising on max_units overflow."""
    visited: set[int] = set()
    queue: deque[int] = deque([start_id])
    while queue:
        cur = queue.popleft()
        if cur in visited:
            continue
        if max_units is not None and len(visited) >= max_units:
            raise CatchmentCoverageError(
                f'{dataset_label} upstream traversal from {start_id} exceeded '
                f'max_units={max_units}. Delineation aborted to prevent '
                'returning a truncated catchment.'
            )
        visited.add(cur)
        for up_id in down_to_up.get(cur, ()):
            if up_id not in visited:
                queue.append(up_id)
    return visited


def _find_unitarea_column(cols: dict[str, np.ndarray]) -> np.ndarray | None:
    """Look up local unitarea column case-insensitively (never uparea)."""
    for name, arr in cols.items():
        if name.lower() == 'unitarea':
            return arr
    return None


class MeritBasinsLayer(BaseUnitCatchmentLayer):
    """MERIT-Basins unit-catchment layer with cross-partition traversal."""

    dataset: str = 'merit-hydro'
    _unit_id_col: str = 'COMID'
    _dataset_label: str = 'MERIT-Basins'

    def __init__(
        self,
        merit_basins_dir: str | Path,
        *,
        rivers_dir: str | Path | None = None,
    ) -> None:
        """Initialize MERIT-Basins from catchment and optional river dirs."""
        self.merit_basins_dir = Path(merit_basins_dir).expanduser().resolve()
        self.rivers_dir = (
            Path(rivers_dir).expanduser().resolve()
            if rivers_dir is not None
            else self.merit_basins_dir
        )
        self.cat_partitions: tuple[Partition, ...] = discover_partitions(
            self.merit_basins_dir, 'cat_pfaf_*.shp'
        )
        self.riv_partitions: tuple[Partition, ...] = discover_partitions(
            self.rivers_dir, 'riv_pfaf_*.shp'
        )
        if not self.cat_partitions:
            raise FileNotFoundError(
                'No MERIT-Basins catchment shapefiles (cat_pfaf_*.shp) found '
                f'in {self.merit_basins_dir}'
            )
        if not self.riv_partitions:
            raise FileNotFoundError(
                'No MERIT-Basins river shapefiles (riv_pfaf_*.shp) found in '
                f'{self.rivers_dir}'
            )

    def _locate_partitions(self) -> tuple[Partition, ...]:
        return self.cat_partitions

    def get_unit(self, unit_id: int) -> UnitCatchment:
        """Return a single MERIT-Basins UnitCatchment by COMID."""
        cat_part = merit_partition_for_comid(self.cat_partitions, unit_id)
        cols, wkb = read_raw_layer(
            cat_part.path, where=f'COMID = {int(unit_id)}'
        )
        if wkb is None:
            raise LookupError(
                f'MERIT-Basins COMID {unit_id} not found in '
                f'{cat_part.path.name}'
            )
        geoms = shapely.from_wkb(wkb)
        area_col = _find_unitarea_column(cols)
        return UnitCatchment(
            unit_id=int(unit_id),
            next_down=0,
            area_km2=safe_float_at(area_col, 0, 0.0),
            geometry=geoms[0],
        )

    def _resolve_river_partitions(
        self, comid_str: str
    ) -> tuple[Partition, ...]:
        """Resolve candidate river partitions for a COMID string."""
        pfaf2 = int(comid_str[:2])
        if pfaf2 % 2 == 0:
            exact = tuple(
                p for p in self.riv_partitions if p.pfaf_code == comid_str[:2]
            )
            if exact:
                return exact
        return merit_partitions_for_level1(self.riv_partitions, comid_str[0])

    def _read_units_for_comids(
        self,
        visited: set[int],
        next_down_by_id: dict[int, int],
    ) -> list[UnitCatchment]:
        """Read UnitCatchment geometries for visited COMIDs across files."""
        part_to_comids: dict[Path, set[int]] = {}
        for cid in visited:
            c_part = merit_partition_for_comid(self.cat_partitions, cid)
            part_to_comids.setdefault(c_part.path, set()).add(cid)

        units: list[UnitCatchment] = []
        for path, target_cids in part_to_comids.items():
            cols, wkb = read_raw_layer(path)
            if wkb is None:
                continue
            comids_arr = cols['COMID']
            mask = np.isin(comids_arr, list(target_cids))
            if not np.any(mask):
                continue
            idxs = np.flatnonzero(mask)
            sub_geoms = shapely.from_wkb(wkb[idxs])
            area_col = _find_unitarea_column(cols)
            for j, row_idx in enumerate(idxs):
                geom = sub_geoms[j]
                if geom is None or geom.is_empty:
                    continue
                cid = int(comids_arr[row_idx])
                units.append(
                    UnitCatchment(
                        unit_id=cid,
                        next_down=next_down_by_id.get(cid, 0),
                        area_km2=safe_float_at(area_col, int(row_idx), 0.0),
                        geometry=geom,
                    )
                )
        return units

    def upstream_units(
        self, unit_id: int, *, max_units: int | None = None
    ) -> list[UnitCatchment]:
        """Traverse upstream COMIDs across sibling Pfafstetter partitions."""
        comid_str = str(int(unit_id))
        if len(comid_str) < _MIN_COMID_DIGITS:
            raise LookupError(f'Invalid MERIT-Basins COMID: {unit_id}')
        riv_parts = self._resolve_river_partitions(comid_str)

        next_down_by_id: dict[int, int] = {}
        for r_part in riv_parts:
            cols, _ = read_raw_layer(
                r_part.path,
                columns=['COMID', 'NextDownID'],
                read_geometry=False,
            )
            comids = cols.get('COMID')
            next_downs = cols.get('NextDownID')
            if comids is None or next_downs is None:
                continue
            for i in range(len(comids)):
                if is_null_value(comids[i]):
                    continue
                next_down_by_id[int(comids[i])] = safe_int_at(next_downs, i, 0)

        if int(unit_id) not in next_down_by_id:
            raise LookupError(
                f'MERIT-Basins COMID {unit_id} not found in river topology.'
            )

        visited = _bfs_upstream_ids(
            int(unit_id),
            _build_down_to_up(next_down_by_id.items()),
            max_units=max_units,
            dataset_label='MERIT-Basins',
        )
        units = self._read_units_for_comids(visited, next_down_by_id)
        if not units:
            raise LookupError(
                'No MERIT-Basins unit catchment geometries found for COMID '
                f'{unit_id}.'
            )
        return units


__all__ = [
    'HYDRORIVERS_FILENAME',
    'PARQUET_VECTOR_SUFFIXES',
    'RIVERATLAS_FILENAMES',
    'RIVERATLAS_NESTED_GLOBS',
    'RIVERATLAS_PREFERRED_NAMES',
    'RIVERATLAS_REGIONAL_GLOBS',
    'SUPPORTED_VECTOR_FILE_SUFFIXES',
    'BaseUnitCatchmentLayer',
    'HydroBasinsLayer',
    'MeritBasinsLayer',
    'Partition',
    'Reach',
    'ReachSnap',
    'RiverNetwork',
    'RiverSnapError',
    'UnitCatchment',
    'UnitCatchmentLayer',
    'VectorSource',
    'extract_parquet_geom_col',
    'is_readable_vector_source',
    'list_river_layers',
]
