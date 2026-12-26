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

"""Spatial bounding box utilities for MultiMet meteorological forcing.

Provides coordinate-system-aware geographic subsetting for 1D coordinate
arrays, Xarray Datasets, and ZonalWeightMatrix objects across [-180, 180] and
[0, 360] longitudes, ascending/descending latitudes, and meridian crossings.
"""

from __future__ import annotations

import dataclasses
import math
from typing import TYPE_CHECKING, Any

import geopandas as gpd
import numpy as np
import shapely.geometry

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import xarray as xr

_MIN_LON = -180.0
_MAX_LON = 180.0
_MIN_LAT = -90.0
_MAX_LAT = 90.0
_FULL_CIRCLE_DEG = 360.0
_COORD_TOL = 1e-6
_LON_360_DETECT_TOL = 1e-4
_GLOBAL_LAT_LIMIT = 89.0
_BOUNDS_LEN = 4
_WGS84_EPSG = 4326
_VALID_LON_RANGES: frozenset[str] = frozenset({'auto', 'minus180_180', '0_360'})


@dataclasses.dataclass(frozen=True)
class BoundingBox:
    """Represent a geographic bounding box in WGS84 [-180, 180] degrees."""

    min_lon: float
    min_lat: float
    max_lon: float
    max_lat: float

    def __post_init__(self) -> None:
        """Validate coordinate finiteness and geographic range bounds."""
        coords = (self.min_lon, self.min_lat, self.max_lon, self.max_lat)
        if not all(math.isfinite(c) for c in coords):
            raise ValueError(
                f'BoundingBox coordinates must be finite, got {coords}.'
            )
        if self.min_lat > self.max_lat:
            raise ValueError(
                f'min_lat ({self.min_lat}) cannot be greater than max_lat'
                f' ({self.max_lat}).'
            )
        if self.min_lat < _MIN_LAT or self.max_lat > _MAX_LAT:
            raise ValueError(
                f'Latitude bounds [{self.min_lat}, {self.max_lat}] out of range'
                ' [-90, 90].'
            )
        if not (_MIN_LON <= self.min_lon <= _MAX_LON) or not (
            _MIN_LON <= self.max_lon <= _MAX_LON
        ):
            raise ValueError(
                f'Longitude bounds [{self.min_lon}, {self.max_lon}] out of'
                ' range [-180, 180].'
            )

    @property
    def crosses_antimeridian(self) -> bool:
        """Return True if box wraps across 180 / -180 (min_lon > max_lon)."""
        return self.min_lon > self.max_lon

    @property
    def crosses_prime_meridian(self) -> bool:
        """Return True if box spans 0 deg without crossing the antimeridian."""
        return (
            not self.crosses_antimeridian
            and self.min_lon < 0.0
            and self.max_lon > 0.0
        )

    @property
    def lon_span(self) -> float:
        """Return total longitudinal width in degrees."""
        if self.crosses_antimeridian:
            return (_MAX_LON - self.min_lon) + (self.max_lon + _MAX_LON)
        return self.max_lon - self.min_lon

    @property
    def lat_span(self) -> float:
        """Return total latitudinal height in degrees."""
        return self.max_lat - self.min_lat

    def is_global(
        self, threshold_lon: float = 359.0, threshold_lat: float = 179.0
    ) -> bool:
        """Return True if bounding box covers virtually the entire globe."""
        return self.lon_span >= threshold_lon and self.lat_span >= threshold_lat

    def to_tuple(self) -> tuple[float, float, float, float]:
        """Return (min_lon, min_lat, max_lon, max_lat)."""
        return (self.min_lon, self.min_lat, self.max_lon, self.max_lat)

    def as_dict(self) -> dict[str, float]:
        """Return dictionary representation of bounds."""
        return {
            'min_lon': self.min_lon,
            'min_lat': self.min_lat,
            'max_lon': self.max_lon,
            'max_lat': self.max_lat,
        }

    def buffer(self, degrees: float) -> BoundingBox:
        """Return a new BoundingBox expanded by ``degrees`` (>= 0)."""
        if not math.isfinite(degrees) or degrees < 0.0:
            raise ValueError(
                f'Buffer degrees must be finite and >= 0, got {degrees}.'
            )
        if degrees == 0.0:
            return self
        new_min_lat = max(_MIN_LAT, self.min_lat - degrees)
        new_max_lat = min(_MAX_LAT, self.max_lat + degrees)
        if self.lon_span + 2.0 * degrees >= _FULL_CIRCLE_DEG:
            return BoundingBox(_MIN_LON, new_min_lat, _MAX_LON, new_max_lat)
        if self.crosses_antimeridian:
            new_min_lon = self.min_lon - degrees
            new_max_lon = self.max_lon + degrees
            if new_min_lon <= new_max_lon:
                return BoundingBox(_MIN_LON, new_min_lat, _MAX_LON, new_max_lat)
            return BoundingBox(
                new_min_lon, new_min_lat, new_max_lon, new_max_lat
            )
        return BoundingBox(
            max(_MIN_LON, self.min_lon - degrees),
            new_min_lat,
            min(_MAX_LON, self.max_lon + degrees),
            new_max_lat,
        )

    def to_0_360_ranges(self) -> list[tuple[float, float]]:
        """Convert longitude bounds to one or two intervals in [0, 360]."""
        if self.lon_span >= _FULL_CIRCLE_DEG or (
            self.min_lon <= _MIN_LON and self.max_lon >= _MAX_LON
        ):
            return [(0.0, _FULL_CIRCLE_DEG)]
        if self.crosses_antimeridian:
            start_360 = self.min_lon % _FULL_CIRCLE_DEG
            if self.max_lon < 0.0:
                stop_360 = self.max_lon + _FULL_CIRCLE_DEG
                if start_360 <= stop_360:
                    return [(start_360, stop_360)]
                return [(start_360, _FULL_CIRCLE_DEG), (0.0, stop_360)]
            return [(start_360, _FULL_CIRCLE_DEG), (0.0, self.max_lon)]
        if self.min_lon < 0.0 and self.max_lon >= 0.0:
            return [
                (self.min_lon + _FULL_CIRCLE_DEG, _FULL_CIRCLE_DEG),
                (0.0, self.max_lon),
            ]
        shift = _FULL_CIRCLE_DEG if self.min_lon < 0.0 else 0.0
        return [(self.min_lon + shift, self.max_lon + shift)]

    @classmethod
    def _from_clamped_bounds(
        cls,
        raw_bounds: Sequence[float] | np.ndarray,
        buffer_degrees: float,
        source_label: str,
    ) -> BoundingBox:
        """Validate finite raw bounds, clamp to WGS84, and apply buffer."""
        if len(raw_bounds) != _BOUNDS_LEN:
            raise ValueError(
                f'Cannot compute BoundingBox from empty {source_label}.'
            )
        vals = [float(v) for v in raw_bounds]
        if not all(math.isfinite(v) for v in vals):
            raise ValueError(
                f'Cannot compute BoundingBox from {source_label} with'
                f' non-finite bounds: {vals}.'
            )
        minx, miny, maxx, maxy = vals
        return cls(
            min_lon=max(_MIN_LON, min(_MAX_LON, minx)),
            min_lat=max(_MIN_LAT, min(_MAX_LAT, miny)),
            max_lon=max(_MIN_LON, min(_MAX_LON, maxx)),
            max_lat=max(_MIN_LAT, min(_MAX_LAT, maxy)),
        ).buffer(buffer_degrees)

    @classmethod
    def from_geodataframe(
        cls, gdf: gpd.GeoDataFrame, buffer_degrees: float = 0.25
    ) -> BoundingBox:
        """Compute a BoundingBox from a GeoDataFrame in EPSG:4326."""
        if gdf.empty:
            raise ValueError(
                'Cannot compute BoundingBox from an empty GeoDataFrame.'
            )
        if gdf.crs is not None and gdf.crs.to_epsg() != _WGS84_EPSG:
            gdf = gdf.to_crs('EPSG:4326')
        return cls._from_clamped_bounds(
            gdf.total_bounds, buffer_degrees, 'GeoDataFrame'
        )

    @classmethod
    def from_geometry(
        cls,
        geom: shapely.geometry.base.BaseGeometry,
        buffer_degrees: float = 0.25,
    ) -> BoundingBox:
        """Compute a BoundingBox from a single Shapely geometry."""
        if geom is None or geom.is_empty:
            raise ValueError(
                'Cannot compute BoundingBox from an empty geometry.'
            )
        return cls._from_clamped_bounds(geom.bounds, buffer_degrees, 'geometry')

    @classmethod
    def from_tuple(
        cls,
        bounds: Sequence[float] | BoundingBox,
        buffer_degrees: float = 0.0,
    ) -> BoundingBox:
        """Coerce a 4-tuple (min_lon, min_lat, max_lon, max_lat) or box."""
        if isinstance(bounds, BoundingBox):
            return bounds.buffer(buffer_degrees)
        if len(bounds) != _BOUNDS_LEN:
            raise ValueError(
                'Expected 4-element bounds (min_lon, min_lat, max_lon,'
                f' max_lat), got {bounds}.'
            )
        return cls(
            float(bounds[0]),
            float(bounds[1]),
            float(bounds[2]),
            float(bounds[3]),
        ).buffer(buffer_degrees)


def coerce_bounding_box(
    bounds: (
        BoundingBox
        | gpd.GeoDataFrame
        | shapely.geometry.base.BaseGeometry
        | Sequence[float]
    ),
    buffer_degrees: float = 0.0,
) -> BoundingBox:
    """Coerce any supported spatial bounds representation into a BoundingBox."""
    if isinstance(bounds, BoundingBox):
        return bounds.buffer(buffer_degrees)
    if isinstance(bounds, gpd.GeoDataFrame):
        return BoundingBox.from_geodataframe(
            bounds, buffer_degrees=buffer_degrees
        )
    if isinstance(bounds, shapely.geometry.base.BaseGeometry):
        return BoundingBox.from_geometry(bounds, buffer_degrees=buffer_degrees)
    return BoundingBox.from_tuple(bounds, buffer_degrees=buffer_degrees)


def bboxes_intersect(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> bool:
    """Return True if two (minx, miny, maxx, maxy) bounding boxes overlap."""
    return not (a[2] < b[0] or a[0] > b[2] or a[3] < b[1] or a[1] > b[3])


def find_lat_lon_dims(
    ds: xr.Dataset | xr.DataArray | Mapping[str, Any],
    lat_dim: str | None = None,
    lon_dim: str | None = None,
) -> tuple[str, str]:
    """Detect latitude and longitude coordinate names in Xarray or Zarr."""
    coords_and_dims = (
        set(ds.coords) | set(ds.dims)
        if hasattr(ds, 'coords') and hasattr(ds, 'dims')
        else set(ds.keys())
    )
    lat_dim = lat_dim or next(
        (c for c in ('latitude', 'lat', 'y') if c in coords_and_dims), None
    )
    lon_dim = lon_dim or next(
        (c for c in ('longitude', 'lon', 'x') if c in coords_and_dims), None
    )
    if lat_dim is None or lon_dim is None:
        raise ValueError(
            'Could not automatically detect lat/lon dimensions in'
            f' {list(coords_and_dims)}.'
        )
    return lat_dim, lon_dim


def slice_coordinates_by_bounds(
    lats: np.ndarray,
    lons: np.ndarray,
    bounds: (
        BoundingBox
        | gpd.GeoDataFrame
        | shapely.geometry.base.BaseGeometry
        | Sequence[float]
    ),
    buffer_degrees: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Find 1D coordinate subsets and integer indices matching a BoundingBox.

    Handles ascending/descending latitudes and [-180, 180] or [0, 360]
    longitudes, falling back to the nearest cell only when a sub-grid basin
    lies within half a grid cell of a cell center.

    Returns:
      Tuple of ``(sub_lats, sub_lons, lat_indices, lon_indices)``.
    """
    bbox = coerce_bounding_box(bounds, buffer_degrees=buffer_degrees)
    lats = np.asarray(lats)
    lons = np.asarray(lons)
    dlat = abs(float(lats[1] - lats[0])) if len(lats) > 1 else 0.0
    dlon = abs(float(lons[1] - lons[0])) if len(lons) > 1 else 0.0

    lat_indices = np.where(
        (lats >= bbox.min_lat - _COORD_TOL)
        & (lats <= bbox.max_lat + _COORD_TOL)
    )[0]
    if len(lat_indices) == 0 and len(lats) > 0:
        mid_lat = 0.5 * (bbox.min_lat + bbox.max_lat)
        nearest_lat = int(np.argmin(np.abs(lats - mid_lat)))
        if abs(float(lats[nearest_lat]) - mid_lat) <= dlat / 2.0 + _COORD_TOL:
            lat_indices = np.array([nearest_lat])

    is_0_360 = bool(np.any(lons > _MAX_LON + _LON_360_DETECT_TOL))
    if is_0_360:
        lon_mask = np.zeros(len(lons), dtype=bool)
        for start_360, stop_360 in bbox.to_0_360_ranges():
            lon_mask |= (lons >= start_360 - _COORD_TOL) & (
                lons <= stop_360 + _COORD_TOL
            )
    elif bbox.crosses_antimeridian:
        lon_mask = (lons >= bbox.min_lon - _COORD_TOL) | (
            lons <= bbox.max_lon + _COORD_TOL
        )
    else:
        lon_mask = (lons >= bbox.min_lon - _COORD_TOL) & (
            lons <= bbox.max_lon + _COORD_TOL
        )

    lon_indices = np.where(lon_mask)[0]
    if len(lon_indices) == 0 and len(lons) > 0:
        mid_lon = (
            ((bbox.min_lon + bbox.lon_span / 2.0 + _MAX_LON) % _FULL_CIRCLE_DEG)
            - _MAX_LON
            if bbox.crosses_antimeridian
            else 0.5 * (bbox.min_lon + bbox.max_lon)
        )
        if is_0_360:
            mid_lon %= _FULL_CIRCLE_DEG
        raw_diffs = np.abs(lons - mid_lon)
        circ_diffs = np.minimum(raw_diffs, _FULL_CIRCLE_DEG - raw_diffs)
        nearest_lon = int(np.argmin(circ_diffs))
        if float(circ_diffs[nearest_lon]) <= dlon / 2.0 + _COORD_TOL:
            lon_indices = np.array([nearest_lon])

    return lats[lat_indices], lons[lon_indices], lat_indices, lon_indices


def _to_indexer(indices: np.ndarray) -> slice | np.ndarray:
    """Convert contiguous integer indices into a slice for chunk fusion."""
    if len(indices) > 1 and np.all(np.diff(indices) == 1):
        return slice(int(indices[0]), int(indices[-1]) + 1)
    return indices


def _normalize_dataset_longitudes(
    ds: xr.Dataset | xr.DataArray,
    lon_name: str,
    *,
    is_0_360: bool,
    target_lon_range: str,
    normalize_lons_to_180: bool,
) -> xr.Dataset | xr.DataArray:
    """Normalize dataset longitudes between [0, 360) and [-180, 180]."""
    if target_lon_range not in _VALID_LON_RANGES:
        raise ValueError(
            f'Unsupported target_lon_range {target_lon_range!r}; expected one'
            f' of {sorted(_VALID_LON_RANGES)}.'
        )
    should_to_180 = is_0_360 and (
        target_lon_range == 'minus180_180'
        or (target_lon_range == 'auto' and normalize_lons_to_180)
    )
    if should_to_180:
        sub_lons = ds[lon_name].to_numpy()
        lons_180 = np.where(
            sub_lons > _MAX_LON, sub_lons - _FULL_CIRCLE_DEG, sub_lons
        )
        ds = ds.assign_coords({lon_name: lons_180})
        if len(lons_180) > 1 and not np.all(np.diff(lons_180) > 0):
            ds = ds.sortby(lon_name)
    elif not is_0_360 and target_lon_range == '0_360':
        lons_360 = ds[lon_name].to_numpy() % _FULL_CIRCLE_DEG
        ds = ds.assign_coords({lon_name: lons_360}).sortby(lon_name)
    return ds


def slice_dataset_by_bounds(  # noqa: PLR0913 - explicit dimension and longitude options
    ds: xr.Dataset | xr.DataArray,
    bounds: (
        BoundingBox
        | gpd.GeoDataFrame
        | shapely.geometry.base.BaseGeometry
        | Sequence[float]
    ),
    buffer_degrees: float = 0.0,
    *,
    lat_dim: str | None = None,
    lon_dim: str | None = None,
    target_lon_range: str = 'auto',
    normalize_lons_to_180: bool = True,
) -> xr.Dataset | xr.DataArray:
    """Subset an Xarray Dataset or DataArray to a geographic BoundingBox."""
    bbox = coerce_bounding_box(bounds, buffer_degrees=buffer_degrees)
    lat_name, lon_name = find_lat_lon_dims(ds, lat_dim=lat_dim, lon_dim=lon_dim)
    lats, lons = ds[lat_name].to_numpy(), ds[lon_name].to_numpy()
    is_0_360 = bool(np.any(lons > _MAX_LON + _LON_360_DETECT_TOL))

    if (
        bbox.is_global()
        and bbox.min_lat <= -_GLOBAL_LAT_LIMIT
        and bbox.max_lat >= _GLOBAL_LAT_LIMIT
    ):
        target = ds
    else:
        _, _, lat_idx, lon_idx = slice_coordinates_by_bounds(lats, lons, bbox)
        target = ds.isel(
            {lat_name: _to_indexer(lat_idx), lon_name: _to_indexer(lon_idx)}
        )
    return _normalize_dataset_longitudes(
        target,
        lon_name,
        is_0_360=is_0_360,
        target_lon_range=target_lon_range,
        normalize_lons_to_180=normalize_lons_to_180,
    )
