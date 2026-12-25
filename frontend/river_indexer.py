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

Uses in-memory `z2`/`z4` simplified pyramids for global/continental slippy-map
views (`zoom <= 4`) and delegates regional/local spatial queries (`zoom >= 5`)
to `openhydronet.multimet.catchment_delineation.RiverNetwork`.
"""

from __future__ import annotations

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
from frontend.config import HYDRO_DATASETS, resolve_hydro_dataset_id
from frontend.delineator import get_river_network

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
_Z4_RESOLUTION_LABEL = 'Simplified z4 overview pyramid (0.008 deg tolerance)'
_ZOOM_ORDER_THRESHOLDS: tuple[tuple[int, int], ...] = (
    (5, 5),
    (7, 4),
    (9, 3),
    (11, 2),
)


@dataclass(frozen=True)
class _RiverDatasetProfile:
    """Per-dataset zoom LOD thresholds, pyramid keys, and UI labels."""

    theme: str
    z2_key: str
    z4_key: str
    z2_order: int
    z3_order: int
    z4_complete_min_order: int
    resolution_label: str
    source_label: str
    z4_source_label: str


_DATASET_PROFILES: dict[str, _RiverDatasetProfile] = {
    'hydroatlas': _RiverDatasetProfile(
        theme='eco-hydrology',
        z2_key='hydroatlas_z2',
        z4_key='hydroatlas_z4',
        z2_order=9,
        z3_order=8,
        z4_complete_min_order=7,
        resolution_label='15/30 arc-sec (~500m/1km)',
        source_label='Authentic HydroSHEDS / HydroATLAS Database',
        z4_source_label=(
            'HydroATLAS z4 pyramid (in-memory, simplified geometry)'
        ),
    ),
    'merit-hydro': _RiverDatasetProfile(
        theme='hydro-dynamics',
        z2_key='merit_z2',
        z4_key='merit_z4',
        z2_order=8,
        z3_order=7,
        z4_complete_min_order=6,
        resolution_label='~90m (3 arc-sec)',
        source_label='Authentic MERIT-Basins 90m Hydrography',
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
    """Extract numeric Strahler `stream_order` without inverted fallbacks."""
    props = feat.get('properties')
    raw = props.get('stream_order') if isinstance(props, dict) else None
    if raw is None or isinstance(raw, bool):
        return 0
    try:
        return int(raw)
    except (TypeError, ValueError):
        return 0


def _resolve_pyramid_path(key: str) -> Path | None:
    """Return the first existing GeoJSON pyramid file for `key`, or `None`."""
    river_dir = Path(_frontend_config.RIVER_NETWORKS_DIR)
    cache_dir = Path(_frontend_config.CACHE_DIR)
    prefix, level = key.rsplit('_', 1)
    if prefix == 'hydroatlas':
        fname = f'global_rivers_fast_{level}.geojson'
        candidates = (river_dir / 'global_pyramids' / fname, cache_dir / fname)
    elif prefix == 'merit':
        fname = f'merit_rivers_fast_{level}.geojson'
        candidates = (
            river_dir / 'global_pyramids' / fname,
            river_dir / fname,
            cache_dir / 'merit_basins' / fname,
        )
    else:
        return None
    return next((c for c in candidates if c.is_file()), None)


def _build_pyramid_index(
    feats: tuple[dict[str, Any], ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Build bounding-box and stream-order arrays for viewport filtering."""
    boxes = np.full((len(feats), 4), np.nan)
    orders = np.zeros(len(feats), dtype=np.int16)
    for i, feat in enumerate(feats):
        geom = feat.get('geometry')
        if isinstance(geom, dict):
            coords = geom.get('coordinates') or []
            if geom.get('type') == 'MultiLineString':
                coords = [
                    pt
                    for part in coords
                    if isinstance(part, list)
                    for pt in part
                ]
            if coords:
                try:
                    xy = np.asarray(coords, dtype=float)
                except (TypeError, ValueError):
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
    """Safely load and validate a GeoJSON FeatureCollection from `path`."""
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
        self._pyramids: dict[str, _PyramidSnapshot] = {}
        self._indexers: dict[str, HydroRiverNetwork] = {}

    def reset(self) -> None:
        """Atomically clear all cached pyramids and indexers."""
        with self._lock:
            self._pyramids.clear()
            self._indexers.clear()

    def get_pyramid(
        self, key: str, *, indexed: bool = False
    ) -> _PyramidSnapshot | None:
        """Lazily load and return an atomic snapshot for `key` only."""
        with self._lock:
            snap = self._pyramids.get(key)
            if snap is None:
                path = _resolve_pyramid_path(key)
                if (
                    path is None
                    or (feats := _load_pyramid_features(path)) is None
                ):
                    return None
                snap = _PyramidSnapshot(features=feats)
                self._pyramids[key] = snap
            if indexed and snap.boxes is None:
                boxes, orders = _build_pyramid_index(snap.features)
                snap = _PyramidSnapshot(snap.features, boxes, orders)
                self._pyramids[key] = snap
            return snap

    def get_indexer(self, dataset_id: str) -> HydroRiverNetwork:
        """Return or lazily construct a cached `HydroRiverNetwork`."""
        resolved_id = resolve_hydro_dataset_id(dataset_id)
        with self._lock:
            if resolved_id not in self._indexers:
                self._indexers[resolved_id] = HydroRiverNetwork(resolved_id)
            return self._indexers[resolved_id]


_STATE = _RiverIndexerState()


def reset_river_indexer_caches() -> None:
    """Clear in-memory pyramid caches and cached `HydroRiverNetwork` objects."""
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


def _check_high_zoom_span(
    sub_bboxes: tuple[tuple[float, float, float, float], ...], zoom: int
) -> None:
    """Reject excessively wide viewport bboxes at high zoom to prevent OOM."""
    if zoom < _HIGH_ZOOM_SPAN_GUARD_MIN_ZOOM:
        return
    max_span = max(
        _MIN_HIGH_ZOOM_SPAN_DEG,
        _FULL_LON_SPAN_DEG / float(1 << (zoom - _CONTINENTAL_ZOOM)),
    )
    lon_span = sum(b[2] - b[0] for b in sub_bboxes)
    lat_span = sub_bboxes[0][3] - sub_bboxes[0][1]
    if lon_span > max_span or lat_span > max_span:
        raise ValueError(
            f'Bounding box span ({lon_span:.2f}° x {lat_span:.2f}°) exceeds '
            f'maximum {max_span:.2f}° allowed at zoom {zoom}.'
        )


def reach_to_ui_feature(reach: Reach) -> dict[str, Any]:
    """Format a backend `Reach` object into a GeoJSON Feature for the map UI."""
    is_merit = reach.dataset == 'merit-hydro'
    reach_id = f'{"MERIT" if is_merit else "HYRIV"}_{reach.reach_id}'
    up_area = round(float(reach.upstream_area_km2), 1)
    props: dict[str, Any] = {
        'reach_id': reach_id,
        'dataset': reach.dataset,
        'stream_order': reach.stream_order,
        'upstream_area_km2': up_area,
        'length_km': round(float(reach.length_km), 2),
        'next_down': reach.next_down,
        'theme': 'hydro-dynamics' if is_merit else 'eco-hydrology',
    }
    if is_merit:
        label = (
            'Main Stem'
            if up_area > _MAIN_STEM_AREA_KM2
            else (
                'Regional River'
                if up_area > _REGIONAL_RIVER_AREA_KM2
                else 'Tributary Reach'
            )
        )
        props.update(
            {
                'river_name': f'MERIT {label} ({reach_id})',
                'sinuosity': round(float(reach.extra.get('sinuosity', 1.0)), 2),
                'slope': round(float(reach.extra.get('slope', 0.0)), 4),
            }
        )
    else:
        r_cls = int(reach.extra.get('river_class', reach.stream_order))
        hybas = int(reach.extra.get('hydrobasins_unit', 0))
        props.update(
            {
                'river_name': f'HydroATLAS Sub-Basin {hybas} (Class {r_cls})',
                'river_class': r_cls,
                'hydrobasins_unit': hybas,
                'local_catchment_km2': round(
                    float(reach.extra.get('local_catchment_km2', 0.0)), 2
                ),
                'mean_discharge_m3s': round(
                    float(reach.extra.get('mean_discharge_m3s', 0.0)), 2
                ),
                'dist_to_ocean_km': round(
                    float(reach.extra.get('dist_to_ocean_km', 0.0)), 1
                ),
                'main_river': int(reach.extra.get('main_river', 0)),
            }
        )
    return {
        'type': 'Feature',
        'id': reach_id,
        'geometry': mapping(reach.geometry),
        'properties': props,
    }


def zoom_to_min_stream_order(zoom: int) -> int:
    """Map slippy-map zoom level (`zoom >= 5`) to minimum Strahler order."""
    return next(
        (order for max_z, order in _ZOOM_ORDER_THRESHOLDS if zoom <= max_z), 1
    )


class HydroRiverNetwork:
    """Frontend map layer provider for MERIT-Hydro and HydroATLAS networks."""

    def __init__(self, dataset_id: str = 'hydroatlas') -> None:
        """Initialize the river network indexer for `dataset_id`."""
        resolved_id = resolve_hydro_dataset_id(dataset_id)
        if resolved_id not in HYDRO_DATASETS:
            raise ValueError(f"Unknown dataset '{dataset_id}'")
        self.dataset_id = resolved_id
        self.dataset_meta = HYDRO_DATASETS[resolved_id]
        self.is_merit = resolved_id == 'merit-hydro'
        self._profile = _DATASET_PROFILES[resolved_id]

    def _build_collection(
        self,
        features: list[dict[str, Any]],
        zoom: int,
        **extra_props: Any,  # noqa: ANN401
    ) -> dict[str, Any]:
        """Build a capped, standardized GeoJSON `FeatureCollection`."""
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
        """Filter cached pyramid features by minimum Strahler `stream_order`."""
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
        """Query the z4 in-memory pyramid atomically across `sub_bboxes`."""
        snap = _STATE.get_pyramid(self._profile.z4_key, indexed=True)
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
            if (snap := _STATE.get_pyramid(self._profile.z2_key)) is None:
                return None
            order = (
                min_stream_order
                if min_stream_order is not None
                else (
                    self._profile.z2_order
                    if zoom <= _Z2_MAX_ZOOM
                    else self._profile.z3_order
                )
            )
            return self._build_collection(
                self._filter_cached_by_order(snap.features, order), zoom
            )

        if zoom == _CONTINENTAL_ZOOM and min_stream_order is None:
            order = self._profile.z4_complete_min_order
            if (z4 := self._query_z4_pyramid(sub_bboxes, order)) is not None:
                return self._build_collection(z4, zoom)
            if (z2 := _STATE.get_pyramid(self._profile.z2_key)) is not None:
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
        prefer_cache: bool = False,  # noqa: FBT001, FBT002
    ) -> dict[str, Any]:
        """Retrieve river reaches in a bounding box filtered by zoom LOD."""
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
        ):
            raise ValueError(
                'min_stream_order must be int or None; '
                f'got {min_stream_order!r}.'
            )

        sub_bboxes = _normalize_bboxes(min_lon, min_lat, max_lon, max_lat)
        cached_res = self._try_coarse_or_cached(
            sub_bboxes, zoom, min_stream_order, prefer_cache=prefer_cache
        )
        if cached_res is not None:
            return cached_res

        _check_high_zoom_span(sub_bboxes, zoom)
        order = (
            min_stream_order
            if min_stream_order is not None
            else zoom_to_min_stream_order(zoom)
        )

        if (network := get_river_network(self.dataset_id)) is not None:
            by_id = {
                r.reach_id: r
                for bbox in sub_bboxes
                for r in network.query_reaches(
                    bbox=bbox, min_stream_order=int(order)
                )
            }
            features = [reach_to_ui_feature(r) for r in by_id.values()]
            return self._build_collection(
                features,
                zoom,
                resolution=self._profile.resolution_label,
                min_stream_order_applied=order,
                source=self._profile.source_label,
            )

        eff_order = max(int(order), self._profile.z4_complete_min_order)
        if (z4 := self._query_z4_pyramid(sub_bboxes, eff_order)) is not None:
            tagged = [
                {
                    **f,
                    'properties': {
                        **f.get('properties', {}),
                        'simplified': True,
                    },
                }
                for f in z4
            ]
            return self._build_collection(
                tagged,
                zoom,
                resolution=_Z4_RESOLUTION_LABEL,
                min_stream_order_applied=eff_order,
                degraded=True,
                source=self._profile.z4_source_label,
            )

        return self._build_collection([], zoom)


def get_river_indexer(dataset_id: str = 'hydroatlas') -> HydroRiverNetwork:
    """Lazily instantiate and return a cached `HydroRiverNetwork` indexer."""
    return _STATE.get_indexer(dataset_id)


__all__ = [
    'MAX_RIVER_FEATURES',
    'HydroRiverNetwork',
    'get_river_indexer',
    'reach_to_ui_feature',
    'reset_river_indexer_caches',
    'zoom_to_min_stream_order',
]
