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

"""Frontend river network map layer indexer.

Uses in-memory ``z2``/``z4`` simplified pyramids for global/continental
slippy-map views (``zoom <= 4``) and delegates regional/local spatial queries
(``zoom >= 5``) to ``openhydronet.multimet.catchment_delineation.RiverNetwork``.
"""

from __future__ import annotations

import itertools
import json
import logging
import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from shapely.geometry import mapping

import frontend.config as _frontend_config
from frontend.delineator import (
    format_reach_properties,
    get_river_network,
    normalize_dataset_id,
)

if TYPE_CHECKING:
    from openhydronet.multimet.catchment_delineation.hydrography import Reach

logger = logging.getLogger(__name__)

MAX_RIVER_FEATURES: int = 10_000

_MAIN_STEM_AREA_KM2: float = 50000.0
_REGIONAL_RIVER_AREA_KM2: float = 5000.0
_Z2_MAX_ZOOM: int = 2
_GLOBAL_MAX_ZOOM: int = 3
_CONTINENTAL_ZOOM: int = 4
_HIGH_ZOOM_SPAN_GUARD_MIN_ZOOM: int = 8
_MAX_ZOOM: int = 22
_MIN_HIGH_ZOOM_SPAN_DEG: float = 2.0
_MAX_LAT_DEG: float = 90.0
_MAX_LON_DEG: float = 180.0
_FULL_LON_SPAN_DEG: float = 360.0
_MIN_COORD_DIMS: int = 2
_MAX_INT16: int = 32767
_Z4_RESOLUTION_LABEL = 'Simplified z4 overview pyramid (0.008 deg tolerance)'
_ZOOM_ORDER_THRESHOLDS: tuple[tuple[int, int], ...] = (
    (5, 5),
    (7, 4),
    (9, 3),
    (11, 2),
)
# Maximum allowed bbox span (degrees) for full shapefile queries by effective
# minimum Strahler stream order; orders >= 6 are sparse enough for global views
# unless further constrained by high-zoom thresholds.
_ORDER_MAX_SPAN_DEG: dict[int, float] = {
    1: 15.0,
    2: 15.0,
    3: 35.0,
    4: 70.0,
    5: 140.0,
}


@dataclass(frozen=True)
class _RiverDatasetProfile:
    """Per-dataset zoom LOD thresholds, pyramid layout, and UI labels."""

    theme: str
    pyramid_file_prefix: str
    pyramid_search_roots: tuple[tuple[str, str], ...]
    z2_order: int
    z3_order: int
    z4_complete_min_order: int
    resolution_label: str
    source_label: str
    z4_source_label: str


_DATASET_PROFILES: dict[str, _RiverDatasetProfile] = {
    'hydroatlas': _RiverDatasetProfile(
        theme='eco-hydrology',
        pyramid_file_prefix='global_rivers_fast',
        pyramid_search_roots=(('river', 'global_pyramids'), ('cache', '')),
        z2_order=9,
        z3_order=8,
        z4_complete_min_order=7,
        resolution_label='15/30 arc-sec (~500m/1km)',
        source_label='HydroSHEDS / HydroATLAS Database',
        z4_source_label=(
            'HydroATLAS z4 pyramid (in-memory, simplified geometry)'
        ),
    ),
    'merit-hydro': _RiverDatasetProfile(
        theme='hydro-dynamics',
        pyramid_file_prefix='merit_rivers_fast',
        pyramid_search_roots=(
            ('river', 'global_pyramids'),
            ('river', ''),
            ('cache', 'merit_basins'),
        ),
        z2_order=8,
        z3_order=7,
        z4_complete_min_order=6,
        resolution_label='~90m (3 arc-sec)',
        source_label='MERIT-Basins 90m Hydrography',
        z4_source_label=(
            'MERIT-Basins z4 pyramid (in-memory, simplified geometry)'
        ),
    ),
}


@dataclass(frozen=True)
class _PyramidSnapshot:
    """Atomic snapshot of pyramid features and optional spatial index."""

    features: tuple[dict[str, Any], ...]
    boxes: np.ndarray | None = None
    orders: np.ndarray | None = None


def _feature_stream_order(feat: dict[str, Any]) -> int:
    """Extract numeric Strahler ``stream_order`` clamped to ``[0, 32767]``."""
    props = feat.get('properties')
    raw = props.get('stream_order') if isinstance(props, dict) else None
    if raw is None or isinstance(raw, bool):
        return 0
    try:
        order = int(raw)
    except (TypeError, ValueError, OverflowError):
        return 0
    return max(0, min(_MAX_INT16, order))


def _resolve_pyramid_path(dataset_id: str, level: str) -> Path | None:
    """Return the first existing GeoJSON pyramid file for ``dataset_id``."""
    profile = _DATASET_PROFILES.get(dataset_id)
    if profile is None:
        return None
    roots = {
        'river': Path(_frontend_config.RIVER_NETWORKS_DIR),
        'cache': Path(_frontend_config.CACHE_DIR),
    }
    fname = f'{profile.pyramid_file_prefix}_{level}.geojson'
    for root_key, subdir in profile.pyramid_search_roots:
        candidate = (
            roots[root_key] / subdir / fname
            if subdir
            else roots[root_key] / fname
        )
        if candidate.is_file():
            return candidate
    return None


def _extract_feature_coords(geom: dict[str, Any]) -> list[Any]:
    """Safely extract 2D coordinate points from a GeoJSON line geometry."""
    coords = geom.get('coordinates')
    if not isinstance(coords, list):
        return []
    if geom.get('type') != 'MultiLineString':
        return coords
    flattened: list[Any] = []
    for part in coords:
        if isinstance(part, list):
            flattened.extend(part)
    return flattened


def _build_pyramid_index(
    feats: tuple[dict[str, Any], ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Build bounding-box and stream-order arrays for viewport filtering."""
    boxes = np.full((len(feats), 4), np.nan)
    orders = np.zeros(len(feats), dtype=np.int16)
    for i, feat in enumerate(feats):
        geom = feat.get('geometry')
        if isinstance(geom, dict):
            coords = _extract_feature_coords(geom)
            if coords:
                try:
                    xy = np.asarray(coords, dtype=float)
                except (TypeError, ValueError, OverflowError):
                    xy = np.empty((0, 2), dtype=float)
                if (
                    xy.ndim == _MIN_COORD_DIMS
                    and xy.shape[0] > 0
                    and xy.shape[1] >= _MIN_COORD_DIMS
                    and np.all(np.isfinite(xy[:, :2]))
                ):
                    boxes[i] = (
                        xy[:, 0].min(),
                        xy[:, 1].min(),
                        xy[:, 0].max(),
                        xy[:, 1].max(),
                    )
        orders[i] = _feature_stream_order(feat)
    return boxes, orders


def _load_pyramid_features(path: Path) -> tuple[dict[str, Any], ...] | None:
    """Safely load and validate a GeoJSON FeatureCollection from ``path``."""
    try:
        with path.open('r', encoding='utf-8') as f:
            payload = json.load(f)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        logger.warning('Failed to load river pyramid %s: %s', path, exc)
        return None
    if (
        not isinstance(payload, dict)
        or payload.get('type') != 'FeatureCollection'
        or not isinstance(payload.get('features'), list)
    ):
        logger.warning('Invalid GeoJSON FeatureCollection in %s', path)
        return None
    return tuple(f for f in payload['features'] if isinstance(f, dict))


class _RiverIndexerState:
    """Thread-safe container for lazy per-dataset pyramids and indexers."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._pyramids: dict[tuple[str, str], _PyramidSnapshot] = {}
        self._indexers: dict[str, HydroRiverNetwork] = {}

    def reset(self) -> None:
        """Atomically clear all cached pyramids and indexers."""
        with self._lock:
            self._pyramids.clear()
            self._indexers.clear()

    def get_pyramid(
        self, dataset_id: str, level: str, *, indexed: bool = False
    ) -> _PyramidSnapshot | None:
        """Lazily load and return an atomic pyramid snapshot."""
        cache_key = (dataset_id, level)
        with self._lock:
            snap = self._pyramids.get(cache_key)
            if snap is None:
                path = _resolve_pyramid_path(dataset_id, level)
                if (
                    path is None
                    or (feats := _load_pyramid_features(path)) is None
                ):
                    return None
                snap = _PyramidSnapshot(features=feats)
                self._pyramids[cache_key] = snap
            if indexed and snap.boxes is None:
                boxes, orders = _build_pyramid_index(snap.features)
                snap = _PyramidSnapshot(snap.features, boxes, orders)
                self._pyramids[cache_key] = snap
            return snap

    def get_indexer(self, dataset_id: str) -> HydroRiverNetwork:
        """Return or lazily construct a cached ``HydroRiverNetwork``."""
        resolved_id = normalize_dataset_id(dataset_id)
        with self._lock:
            if resolved_id not in self._indexers:
                self._indexers[resolved_id] = HydroRiverNetwork(resolved_id)
            return self._indexers[resolved_id]


_STATE = _RiverIndexerState()


def reset_river_indexer_caches() -> None:
    """Clear in-memory pyramid caches and cached ``HydroRiverNetwork`` items."""
    _STATE.reset()


def _normalize_bboxes(
    min_lon: float, min_lat: float, max_lon: float, max_lat: float
) -> tuple[tuple[float, float, float, float], ...]:
    """Validate bbox and split across ±180° for antimeridian/unwrapped spans."""
    coords = (min_lon, min_lat, max_lon, max_lat)
    if any(isinstance(v, bool) for v in coords):
        raise ValueError('Bounding box coordinates must be numeric, not bool.')
    try:
        lon0, lat0, lon1, lat1 = (float(v) for v in coords)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'Invalid bounding box: {coords!r}.') from exc
    if not all(math.isfinite(v) for v in (lon0, lat0, lon1, lat1)):
        raise ValueError(f'Bounding box must be finite; got {coords!r}.')
    if lat0 < -_MAX_LAT_DEG or lat1 > _MAX_LAT_DEG or lat0 > lat1:
        raise ValueError(
            f'Invalid latitude bounds [{lat0}, {lat1}]; expected [-90, 90].'
        )
    if lon0 > lon1:
        if -_MAX_LON_DEG <= lon0 <= _MAX_LON_DEG and (
            -_MAX_LON_DEG <= lon1 <= _MAX_LON_DEG
        ):
            return (
                (lon0, lat0, _MAX_LON_DEG, lat1),
                (-_MAX_LON_DEG, lat0, lon1, lat1),
            )
        raise ValueError(f'Invalid longitude bounds [{lon0}, {lon1}].')
    if (lon1 - lon0) >= _FULL_LON_SPAN_DEG:
        return ((-_MAX_LON_DEG, lat0, _MAX_LON_DEG, lat1),)

    w_min = ((lon0 + _MAX_LON_DEG) % _FULL_LON_SPAN_DEG) - _MAX_LON_DEG
    w_max = ((lon1 + _MAX_LON_DEG) % _FULL_LON_SPAN_DEG) - _MAX_LON_DEG
    if w_max == -_MAX_LON_DEG and lon1 > lon0:
        w_max = _MAX_LON_DEG
    if w_min > w_max:
        return (
            (w_min, lat0, _MAX_LON_DEG, lat1),
            (-_MAX_LON_DEG, lat0, w_max, lat1),
        )
    return ((w_min, lat0, w_max, lat1),)


def _check_bbox_span(
    sub_bboxes: tuple[tuple[float, float, float, float], ...],
    zoom: int,
    effective_order: int,
) -> None:
    """Reject overly wide bboxes for low stream orders or high zoom levels."""
    caps: list[float] = []
    if (order_cap := _ORDER_MAX_SPAN_DEG.get(effective_order)) is not None:
        caps.append(order_cap)
    if zoom >= _HIGH_ZOOM_SPAN_GUARD_MIN_ZOOM:
        caps.append(
            max(
                _MIN_HIGH_ZOOM_SPAN_DEG,
                _FULL_LON_SPAN_DEG / float(1 << (zoom - _CONTINENTAL_ZOOM)),
            )
        )
    if not caps:
        return
    max_span = min(caps)
    lon_span = sum(b[2] - b[0] for b in sub_bboxes)
    lat_span = sub_bboxes[0][3] - sub_bboxes[0][1]
    if lon_span > max_span or lat_span > max_span:
        raise ValueError(
            f'Bounding box span ({lon_span:.2f}° x {lat_span:.2f}°) exceeds '
            f'maximum {max_span:.2f}° allowed at zoom {zoom} '
            f'(min_stream_order={effective_order}).'
        )


def reach_to_ui_feature(reach: Reach) -> dict[str, Any]:
    """Format a backend ``Reach`` object into a GeoJSON Feature for the map UI.

    Args:
        reach: Normalized river reach from
            ``openhydronet.multimet.catchment_delineation``.

    Returns:
        GeoJSON ``Feature`` dictionary with serialized geometry and UI
        properties including ``theme`` and formatted ``river_name``.
    """
    props = format_reach_properties(reach)
    is_merit = reach.dataset == 'merit-hydro'
    props['theme'] = 'hydro-dynamics' if is_merit else 'eco-hydrology'
    if is_merit:
        up_area = props['upstream_area_km2']
        label = (
            'Main Stem'
            if up_area > _MAIN_STEM_AREA_KM2
            else (
                'Regional River'
                if up_area > _REGIONAL_RIVER_AREA_KM2
                else 'Tributary Reach'
            )
        )
        props['river_name'] = f'MERIT {label} ({props["reach_id"]})'
    return {
        'type': 'Feature',
        'id': props['reach_id'],
        'geometry': mapping(reach.geometry),
        'properties': props,
    }


def zoom_to_min_stream_order(zoom: int) -> int:
    """Map slippy-map zoom level (``zoom >= 5``) to minimum Strahler order.

    Args:
        zoom: Slippy-map zoom level.

    Returns:
        Minimum Strahler stream order displayed at ``zoom``.
    """
    return next(
        (order for max_z, order in _ZOOM_ORDER_THRESHOLDS if zoom <= max_z), 1
    )


class HydroRiverNetwork:
    """Frontend map layer provider for MERIT-Hydro and HydroATLAS networks.

    Attributes:
        dataset_id: Canonical hydrography dataset identifier
            (``'hydroatlas'`` or ``'merit-hydro'``).
        dataset_meta: Metadata dictionary from ``HYDRO_DATASETS``.
        is_merit: Whether ``dataset_id`` is ``'merit-hydro'``.
    """

    def __init__(self, dataset_id: str = 'hydroatlas') -> None:
        """Initialize the river network indexer for ``dataset_id``.

        Args:
            dataset_id: Canonical dataset ID or DEM alias (defaults to
                ``'hydroatlas'``).

        Raises:
            ValueError: If ``dataset_id`` is unknown.
        """
        resolved_id = normalize_dataset_id(dataset_id)
        self.dataset_id = resolved_id
        self.dataset_meta = _frontend_config.HYDRO_DATASETS[resolved_id]
        self.is_merit = resolved_id == 'merit-hydro'
        self._profile = _DATASET_PROFILES[resolved_id]

    def _resolve_effective_order(
        self, zoom: int, min_stream_order: int | None
    ) -> int:
        """Return effective minimum Strahler order for ``zoom``."""
        if min_stream_order is not None:
            return min_stream_order
        if zoom <= _Z2_MAX_ZOOM:
            return self._profile.z2_order
        if zoom <= _GLOBAL_MAX_ZOOM:
            return self._profile.z3_order
        if zoom == _CONTINENTAL_ZOOM:
            return self._profile.z4_complete_min_order
        return zoom_to_min_stream_order(zoom)

    def _build_collection(
        self,
        features: list[dict[str, Any]],
        zoom: int,
        **extra_props: object,
    ) -> dict[str, Any]:
        """Build a capped, standardized GeoJSON ``FeatureCollection``."""
        truncated = len(features) > MAX_RIVER_FEATURES
        if truncated:
            features = features[:MAX_RIVER_FEATURES]
        props: dict[str, Any] = {
            'dataset': self.dataset_id,
            'dataset_name': self.dataset_meta['name'],
            'resolution': self.dataset_meta['resolution'],
            'zoom': zoom,
            'feature_count': len(features),
            'theme': self._profile.theme,
            'truncated': truncated,
        }
        if truncated:
            props['max_features'] = MAX_RIVER_FEATURES
        props.update(extra_props)
        return {
            'type': 'FeatureCollection',
            'properties': props,
            'features': features,
        }

    def _filter_cached_by_order(
        self,
        cached_features: tuple[dict[str, Any], ...] | list[dict[str, Any]],
        target_order: int,
    ) -> list[dict[str, Any]]:
        """Filter cached pyramid features by minimum Strahler stream order."""
        return [
            f
            for f in cached_features
            if _feature_stream_order(f) >= target_order
        ]

    def _query_z4_pyramid(
        self,
        sub_bboxes: tuple[tuple[float, float, float, float], ...],
        min_order: int,
    ) -> list[dict[str, Any]] | None:
        """Query the z4 in-memory pyramid atomically across ``sub_bboxes``."""
        snap = _STATE.get_pyramid(self.dataset_id, 'z4', indexed=True)
        if snap is None or snap.boxes is None or snap.orders is None:
            return None
        boxes = snap.boxes
        in_view = np.zeros(len(snap.features), dtype=bool)
        for min_lon, min_lat, max_lon, max_lat in sub_bboxes:
            in_view |= (
                (boxes[:, 2] >= min_lon)
                & (boxes[:, 0] <= max_lon)
                & (boxes[:, 3] >= min_lat)
                & (boxes[:, 1] <= max_lat)
            )
        in_view &= snap.orders >= min_order
        return [snap.features[i] for i in np.flatnonzero(in_view)]

    def _try_coarse_or_cached(
        self,
        sub_bboxes: tuple[tuple[float, float, float, float], ...],
        zoom: int,
        min_stream_order: int | None,
        *,
        prefer_cache: bool,
    ) -> dict[str, Any] | None:
        """Serve from z2/z4 pyramids when cache or coarse zoom qualifies."""
        if (
            prefer_cache
            and min_stream_order is not None
            and min_stream_order >= self._profile.z4_complete_min_order
            and (z4 := self._query_z4_pyramid(sub_bboxes, min_stream_order))
            is not None
        ):
            return self._build_collection(
                z4,
                zoom,
                resolution=_Z4_RESOLUTION_LABEL,
                min_stream_order_applied=min_stream_order,
                source=self._profile.z4_source_label,
            )

        if zoom <= _GLOBAL_MAX_ZOOM:
            if (snap := _STATE.get_pyramid(self.dataset_id, 'z2')) is None:
                return None
            order = self._resolve_effective_order(zoom, min_stream_order)
            return self._build_collection(
                self._filter_cached_by_order(snap.features, order), zoom
            )

        if zoom == _CONTINENTAL_ZOOM and min_stream_order is None:
            order = self._profile.z4_complete_min_order
            if (z4 := self._query_z4_pyramid(sub_bboxes, order)) is not None:
                return self._build_collection(z4, zoom)
            if (z2 := _STATE.get_pyramid(self.dataset_id, 'z2')) is not None:
                return self._build_collection(
                    self._filter_cached_by_order(z2.features, order), zoom
                )
        return None

    def get_rivers_in_bbox(  # noqa: PLR0913, PLR0917
        self,
        min_lon: float,
        min_lat: float,
        max_lon: float,
        max_lat: float,
        zoom: int = 2,
        min_stream_order: int | None = None,
        *,
        prefer_cache: bool = False,
    ) -> dict[str, Any]:
        """Retrieve river reaches in a bounding box filtered by zoom LOD.

        At global overview zooms (``zoom <= 3``), returns the entire in-memory
        ``z2`` global pyramid filtered by Strahler ``stream_order`` without
        viewport clipping because the overview file covers the globe compactly.
        At ``zoom == 4`` (when ``min_stream_order`` is omitted), queries the
        spatially indexed ``z4`` pyramid. Higher zooms (or uncached requests)
        validate bbox spans against the effective stream order before querying
        full-resolution shapefiles, falling back to a degraded ``z4`` overview
        if local shapefiles are absent.

        Args:
            min_lon: Western bounding-box longitude in degrees (supports
                unwrapped Leaflet longitudes and antimeridian-crossing spans).
            min_lat: Southern bounding-box latitude in degrees (``[-90, 90]``).
            max_lon: Eastern bounding-box longitude in degrees.
            max_lat: Northern bounding-box latitude in degrees (``[-90, 90]``).
            zoom: Slippy-map zoom level in ``[0, 22]``.
            min_stream_order: Optional minimum Strahler stream order
                (``>= 1``). When omitted, derived from ``zoom`` and dataset
                profile thresholds.
            prefer_cache: If ``True`` and ``min_stream_order`` is covered by
                the ``z4`` pyramid, serve directly from the in-memory ``z4``
                pyramid instead of full shapefiles.

        Returns:
            GeoJSON ``FeatureCollection`` capped at ``MAX_RIVER_FEATURES``.

        Raises:
            ValueError: If ``zoom``, ``min_stream_order``, or bbox coordinates
                are invalid, or if the bbox span exceeds the safe limit for the
                effective stream order / zoom level.
        """
        if (
            isinstance(zoom, bool)
            or not isinstance(zoom, int)
            or not (0 <= zoom <= _MAX_ZOOM)
        ):
            raise ValueError(
                f'zoom must be an int in [0, {_MAX_ZOOM}]; got {zoom!r}.'
            )
        if min_stream_order is not None and (
            isinstance(min_stream_order, bool)
            or not isinstance(min_stream_order, int)
            or min_stream_order < 1
        ):
            raise ValueError(
                'min_stream_order must be an int >= 1 or None; '
                f'got {min_stream_order!r}.'
            )

        sub_bboxes = _normalize_bboxes(min_lon, min_lat, max_lon, max_lat)
        cached_res = self._try_coarse_or_cached(
            sub_bboxes, zoom, min_stream_order, prefer_cache=prefer_cache
        )
        if cached_res is not None:
            return cached_res

        effective_order = self._resolve_effective_order(zoom, min_stream_order)
        _check_bbox_span(sub_bboxes, zoom, effective_order)

        if (network := get_river_network(self.dataset_id)) is not None:
            by_id: dict[int, Reach] = {}
            for bbox in sub_bboxes:
                for reach in network.query_reaches(
                    bbox=bbox, min_stream_order=effective_order
                ):
                    by_id[reach.reach_id] = reach
            capped_reaches = itertools.islice(
                by_id.values(), MAX_RIVER_FEATURES + 1
            )
            features = [reach_to_ui_feature(reach) for reach in capped_reaches]
            return self._build_collection(
                features,
                zoom,
                resolution=self._profile.resolution_label,
                min_stream_order_applied=effective_order,
                source=self._profile.source_label,
            )

        degraded_order = max(
            effective_order, self._profile.z4_complete_min_order
        )
        if (
            z4 := self._query_z4_pyramid(sub_bboxes, degraded_order)
        ) is not None:
            tagged: list[dict[str, Any]] = []
            for feat in z4:
                raw_props = feat.get('properties')
                props = dict(raw_props) if isinstance(raw_props, dict) else {}
                props['simplified'] = True
                tagged.append({**feat, 'properties': props})
            return self._build_collection(
                tagged,
                zoom,
                resolution=_Z4_RESOLUTION_LABEL,
                min_stream_order_applied=degraded_order,
                degraded=True,
                source=self._profile.z4_source_label,
            )

        return self._build_collection([], zoom)


def get_river_indexer(dataset_id: str = 'hydroatlas') -> HydroRiverNetwork:
    """Lazily instantiate and return a cached ``HydroRiverNetwork`` indexer.

    Args:
        dataset_id: Canonical dataset ID or DEM alias (defaults to
            ``'hydroatlas'``).

    Returns:
        Process-cached :class:`HydroRiverNetwork` for ``dataset_id``.

    Raises:
        ValueError: If ``dataset_id`` is unknown.
    """
    return _STATE.get_indexer(dataset_id)


__all__ = [
    'MAX_RIVER_FEATURES',
    'HydroRiverNetwork',
    'get_river_indexer',
    'reach_to_ui_feature',
    'reset_river_indexer_caches',
    'zoom_to_min_stream_order',
]
