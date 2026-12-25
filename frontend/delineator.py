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

"""Frontend UI facade for river snapping and catchment delineation.

Delegates all scientific D8 raster routing, vector reach snapping, and
unit-catchment topology traversal to
``openhydronet.multimet.catchment_delineation``, adding process-level
singleton caching, thread locking, local/cache path resolution, and UI
presentation formatting.

Environment Variables:
    OPENHYDRONET_EE_PROJECT: Optional Google Earth Engine project ID enabling
        on-demand MERIT-Hydro 90m D8 tile downloads in
        :func:`get_dem_delineator`.
"""

from __future__ import annotations

import logging
import math
import os
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from shapely.geometry import mapping

from frontend.config import (
    DEFAULT_DEM_ID,
    HYDRO_DATASETS,
    resolve_dem_tiles_dir,
    resolve_hydro_dataset_id,
    resolve_hydrography_paths,
)
from openhydronet.multimet.catchment_delineation import (
    CatchmentAreaMismatchError,
    CatchmentCoverageError,
    DemDelineator,
    HydroBasinsLayer,
    MeritBasinsLayer,
    ReachSnap,
    RiverNetwork,
    RiverSnapError,
    UnitCatchmentDelineator,
    delineate_hybrid,
    download_merit_d8_tile,
    resolve_dem_dataset,
)

if TYPE_CHECKING:
    from pathlib import Path

    from openhydronet.multimet.catchment_delineation.hydrography import Reach

logger = logging.getLogger(__name__)

DEFAULT_MAX_CELLS: int = 5_000_000
VALID_DELINEATION_MODES: frozenset[str] = frozenset(
    {
        'dem_flow_direction',
        'official_ridgeline',
        'exact_pour_point',
        'unit_catchment',
    }
)

_VALID_MERIT_SHP_PREFIXES: frozenset[str] = frozenset({'cat', 'riv'})
_MIN_PFAF_STEM_PARTS: int = 3
_MIN_COMID_LEN: int = 2
_DEFAULT_MAX_SNAP_M: float = 250.0
_MAX_SNAP_RADIUS_KM: float = 50.0
_M_PER_KM: float = 1000.0
_COORD_ID_SCALE: int = 1000
_SNAP_WINDOW_CELLS: int = 4
_MAX_LAT_DEG: float = 90.0
_MAX_LON_DEG: float = 180.0

_REGISTRY_LOCK = threading.Lock()
_DEM_DELINEATORS: dict[str, DemDelineator] = {}
# Append-only per-dataset reentrant lock table: never cleared so concurrent
# compiled flow-direction traversal callers and cache eviction always
# synchronize on the same lock instance (lock order: dem_lock ->
# _REGISTRY_LOCK).
_DEM_LOCKS: dict[str, threading.RLock] = {}
_RIVER_NETWORKS: dict[str, RiverNetwork] = {}
_VECTOR_DELINEATORS: dict[str, UnitCatchmentDelineator] = {}


@dataclass(frozen=True)
class _SnapContext:
    """Validated coordinates and river-snap metadata shared across modes."""

    lat: float
    lon: float
    snapped_lat: float
    snapped_lon: float
    snap_dist_m: float
    radius_km: float
    max_snap_m: float
    reach_id: str
    stream_order: int | None
    reach_attrs: dict[str, Any]


def normalize_dataset_id(dataset_id: str) -> str:
    """Normalize and validate a hydrography dataset or DEM alias.

    Args:
        dataset_id: Canonical dataset ID or DEM alias (for example,
            ``'hydroatlas'``, ``'merit-hydro'``, ``'hydrosheds_90m'``, or
            ``'merit_hydro_90m'``).

    Returns:
        Canonical dataset key present in ``HYDRO_DATASETS``.

    Raises:
        ValueError: If ``dataset_id`` is not a non-empty string or does not
            resolve to a supported dataset in ``HYDRO_DATASETS``.
    """
    resolved_id = (
        resolve_hydro_dataset_id(dataset_id)
        if isinstance(dataset_id, str) and dataset_id.strip()
        else ''
    )
    if resolved_id not in HYDRO_DATASETS:
        raise ValueError(
            f'Unknown dataset {dataset_id!r}. Choose: {sorted(HYDRO_DATASETS)}'
        )
    return resolved_id


def format_reach_properties(reach: Reach) -> dict[str, Any]:
    """Format a backend ``Reach`` into standardized UI reach properties.

    Args:
        reach: Normalized river reach from
            ``openhydronet.multimet.catchment_delineation``.

    Returns:
        JSON-ready dictionary of rounded reach metadata for ``'merit-hydro'``
        or ``'hydroatlas'``.
    """
    is_merit = reach.dataset == 'merit-hydro'
    reach_id = f'{"MERIT" if is_merit else "HYRIV"}_{reach.reach_id}'
    props: dict[str, Any] = {
        'reach_id': reach_id,
        'dataset': reach.dataset,
        'stream_order': reach.stream_order,
        'upstream_area_km2': round(float(reach.upstream_area_km2), 1),
        'length_km': round(float(reach.length_km), 2),
        'next_down': reach.next_down,
    }
    if is_merit:
        props.update(
            {
                'river_name': f'MERIT River Reach (COMID {reach.reach_id})',
                'sinuosity': round(float(reach.extra.get('sinuosity', 1.0)), 2),
                'slope': round(float(reach.extra.get('slope', 0.0)), 4),
            }
        )
        return props

    river_class = int(reach.extra.get('river_class', reach.stream_order))
    hybas_id = int(reach.extra.get('hydrobasins_unit', 0))
    props.update(
        {
            'river_name': (
                f'HydroATLAS Sub-Basin {hybas_id} (Class {river_class})'
            ),
            'river_class': river_class,
            'hydrobasins_unit': hybas_id,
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
    return props


def _validate_coordinates(lat: float, lon: float) -> tuple[float, float]:
    """Validate finite lat/lon and wrap longitude cleanly into [-180, 180]."""
    lat_f = math.nan if isinstance(lat, bool) else float(lat)
    lon_f = math.nan if isinstance(lon, bool) else float(lon)
    if not (math.isfinite(lat_f) and math.isfinite(lon_f)):
        raise ValueError(
            f'Coordinates ({lat!r}, {lon!r}) must be finite numbers.'
        )
    if not (-_MAX_LAT_DEG <= lat_f <= _MAX_LAT_DEG):
        raise ValueError(f'Latitude must be in [-90, 90]; got {lat_f}.')
    if lon_f < -_MAX_LON_DEG or lon_f > _MAX_LON_DEG:
        raw_lon = lon_f
        lon_f = ((lon_f + _MAX_LON_DEG) % 360.0) - _MAX_LON_DEG
        if lon_f == -_MAX_LON_DEG and raw_lon > 0.0:
            lon_f = _MAX_LON_DEG
    return lat_f, lon_f


def _format_coord_key(lat: float, lon: float) -> str:
    """Build a collision-free 4-quadrant coordinate key with hemispheres."""
    lat_h, lon_h = ('n' if lat >= 0.0 else 's'), ('e' if lon >= 0.0 else 'w')
    return (
        f'{lat_h}{round(abs(lat) * _COORD_ID_SCALE)}_'
        f'{lon_h}{round(abs(lon) * _COORD_ID_SCALE)}'
    )


def _format_coord_label(lat: float, lon: float) -> str:
    """Format a human-readable coordinate label with N/S and E/W hemispheres."""
    lat_d, lon_d = ('N' if lat >= 0.0 else 'S'), ('E' if lon >= 0.0 else 'W')
    return f'{abs(lat):.4f}°{lat_d}, {abs(lon):.4f}°{lon_d}'


def _extract_pfaf_code(stem: str) -> str | None:
    """Extract Pfafstetter code from a MERIT-Basins filename stem if present."""
    parts = stem.split('_')
    if len(parts) >= _MIN_PFAF_STEM_PARTS and parts[1].lower() == 'pfaf':
        code = parts[2].replace('MERIT', '').replace('.', '').strip()
        if code.isdigit():
            return code
    return None


def reset_delineator_caches() -> None:
    """Clear singleton caches safely without racing compiled flow traversal.

    Detaches cached DEM delineators, river networks, and vector delineators
    under the registry lock, then acquires each per-dataset DEM lock before
    closing open tile memory maps.
    """
    with _REGISTRY_LOCK:
        to_close = [
            (_DEM_LOCKS.setdefault(ds_id, threading.RLock()), delin)
            for ds_id, delin in _DEM_DELINEATORS.items()
        ]
        _DEM_DELINEATORS.clear()
        _RIVER_NETWORKS.clear()
        _VECTOR_DELINEATORS.clear()
    for dem_lock, delin in to_close:
        with dem_lock:
            delin.close_tile_cache()


def get_dem_lock(dem_id: str = DEFAULT_DEM_ID) -> threading.RLock:
    """Return the per-dataset reentrant lock protecting ``DemDelineator``.

    Args:
        dem_id: DEM dataset identifier or alias (defaults to
            ``DEFAULT_DEM_ID``).

    Returns:
        Process-wide :class:`threading.RLock` synchronizing compiled
        flow-direction traversal and tile cache eviction for ``dem_id``.
    """
    dataset = resolve_dem_dataset(dem_id)
    with _REGISTRY_LOCK:
        return _DEM_LOCKS.setdefault(dataset.id, threading.RLock())


def get_dem_delineator(dem_id: str = DEFAULT_DEM_ID) -> DemDelineator:
    """Return a cached ``DemDelineator`` for the requested DEM dataset.

    Automatically refreshes the cached instance when the resolved tile
    directory changes (for example, after tiles are downloaded) and closes the
    replaced instance's tile cache under its per-dataset ``RLock``. When
    ``dem_id`` resolves to ``'merit_hydro_90m'`` and the
    ``OPENHYDRONET_EE_PROJECT`` environment variable is set, attaches an
    Earth Engine tile fetcher.

    Args:
        dem_id: DEM dataset identifier or alias (defaults to
            ``DEFAULT_DEM_ID``).

    Returns:
        Cached :class:`DemDelineator` configured for the resolved tile
        directory.
    """
    dataset = resolve_dem_dataset(dem_id)
    stale: tuple[threading.RLock, DemDelineator] | None = None

    with _REGISTRY_LOCK:
        tiles_dir = resolve_dem_tiles_dir(dataset.id)
        resolved_tiles = tiles_dir.expanduser().resolve()
        cached = _DEM_DELINEATORS.get(dataset.id)
        if cached is not None:
            if cached.tiles_dir == resolved_tiles:
                return cached
            stale = (
                _DEM_LOCKS.setdefault(dataset.id, threading.RLock()),
                cached,
            )

        tile_fetcher = None
        if dataset.id == 'merit_hydro_90m':
            ee_project = os.environ.get('OPENHYDRONET_EE_PROJECT', '').strip()
            if ee_project:

                def tile_fetcher(lat_t: int, lon_l: int, dst: Path) -> Path:
                    return download_merit_d8_tile(
                        lat_top=lat_t,
                        lon_left=lon_l,
                        target_dir=dst,
                        ee_project=ee_project,
                    )

        delineator = DemDelineator(
            tiles_dir=tiles_dir, dataset=dataset, tile_fetcher=tile_fetcher
        )
        _DEM_DELINEATORS[dataset.id] = delineator

    if stale is not None:
        with stale[0]:
            stale[1].close_tile_cache()
    return delineator


def get_river_network(dataset_id: str) -> RiverNetwork | None:
    """Lazily initialize and cache ``RiverNetwork`` for ``dataset_id``.

    Args:
        dataset_id: Canonical dataset ID or DEM alias.

    Returns:
        Cached :class:`RiverNetwork`, or ``None`` if local shapefiles are not
        available yet.

    Raises:
        ValueError: If ``dataset_id`` is unknown.
    """
    resolved_id = normalize_dataset_id(dataset_id)
    with _REGISTRY_LOCK:
        if (cached := _RIVER_NETWORKS.get(resolved_id)) is not None:
            return cached
        paths = resolve_hydrography_paths()
        target_path = (
            paths['merit_rivers_dir']
            if resolved_id == 'merit-hydro'
            else paths['hydrorivers_shp']
        )
        try:
            net = (
                RiverNetwork.from_merit_basins(target_path)
                if resolved_id == 'merit-hydro'
                else RiverNetwork.from_hydrorivers(target_path)
            )
        except FileNotFoundError:
            logger.debug(
                'No local river network data found for %s at %s',
                resolved_id,
                target_path,
            )
            return None
        _RIVER_NETWORKS[resolved_id] = net
        return net


def get_vector_delineator(dataset_id: str) -> UnitCatchmentDelineator | None:
    """Lazily initialize and cache ``UnitCatchmentDelineator``.

    Args:
        dataset_id: Canonical dataset ID or DEM alias.

    Returns:
        Cached :class:`UnitCatchmentDelineator`, or ``None`` if local
        unit-catchment shapefiles are not available yet.

    Raises:
        ValueError: If ``dataset_id`` is unknown.
    """
    resolved_id = normalize_dataset_id(dataset_id)
    with _REGISTRY_LOCK:
        if (cached := _VECTOR_DELINEATORS.get(resolved_id)) is not None:
            return cached
        paths = resolve_hydrography_paths()
        target_dir = (
            paths['merit_catchments_dir']
            if resolved_id == 'merit-hydro'
            else paths['hydrobasins_dir']
        )
        try:
            layer: MeritBasinsLayer | HydroBasinsLayer = (
                MeritBasinsLayer(target_dir)
                if resolved_id == 'merit-hydro'
                else HydroBasinsLayer(target_dir)
            )
        except FileNotFoundError:
            logger.debug(
                'No local vector unit-catchment data found for %s at %s',
                resolved_id,
                target_dir,
            )
            return None
        delin = UnitCatchmentDelineator(layer)
        _VECTOR_DELINEATORS[resolved_id] = delin
        return delin


def _discover_merit_shapefiles(merit_dir: Path, prefix: str) -> list[Path]:
    """List candidate MERIT-Basins shapefiles without double-globbing."""
    pattern = f'{prefix}_pfaf_*.shp'
    for candidate_dir in (
        merit_dir / 'pfaf_level_02',
        merit_dir / 'pfaf_level_01',
        merit_dir,
    ):
        if candidate_dir.is_dir():
            matches = sorted(candidate_dir.glob(pattern))
            if matches:
                return matches
    all_matches = sorted(merit_dir.rglob(pattern))
    return [p for p in all_matches if 'pfaf_level_02' in p.parts] or all_matches


def find_merit_shp(comid: int, prefix: str = 'cat') -> Path | None:
    """Locate the MERIT-Basins Pfafstetter shapefile containing ``comid``.

    Args:
        comid: Positive MERIT-Basins reach or catchment COMID (at least 2
            digits).
        prefix: Shapefile prefix allowlisted to ``'cat'`` (catchments) or
            ``'riv'`` (rivers).

    Returns:
        Path to the matching level-2 or level-1 Pfafstetter shapefile, or
        ``None`` if ``comid`` is out of range or no matching file exists.

    Raises:
        ValueError: If ``prefix`` is invalid or ``comid`` is a ``bool`` or
            non-finite number.
    """
    if prefix not in _VALID_MERIT_SHP_PREFIXES:
        raise ValueError(
            f'Invalid MERIT shapefile prefix {prefix!r}; '
            f'expected one of {sorted(_VALID_MERIT_SHP_PREFIXES)}.'
        )
    if isinstance(comid, bool) or not math.isfinite(float(comid)):
        raise ValueError(f'COMID must be a finite integer; got {comid!r}.')
    comid_int = int(comid)
    comid_str = str(comid_int)
    if comid_int <= 0 or len(comid_str) < _MIN_COMID_LEN:
        return None
    merit_dir = resolve_hydrography_paths()['merit_catchments_dir']
    if not merit_dir.is_dir():
        return None

    by_code: dict[str, Path] = {}
    for path in _discover_merit_shapefiles(merit_dir, prefix):
        if (code := _extract_pfaf_code(path.stem)) is not None:
            by_code.setdefault(code, path)
    return by_code.get(comid_str[:2]) or by_code.get(comid_str[:1])


def _format_reach_attrs_for_ui(snap: ReachSnap) -> dict[str, Any]:
    """Format a backend ``ReachSnap`` into the UI ``reach_attributes`` dict."""
    attrs = format_reach_properties(snap.reach)
    attrs['reach_geometry'] = (
        mapping(snap.reach.geometry)
        if snap.reach.geometry is not None
        else None
    )
    return attrs


def _resolve_vector_unit_id(
    vec_delin: UnitCatchmentDelineator, *, is_merit: bool, ctx: _SnapContext
) -> int | None:
    """Resolve the unit catchment ID from reach metadata or spatial query."""
    if is_merit and ctx.reach_id.startswith('MERIT_'):
        suffix = ctx.reach_id.removeprefix('MERIT_')
        if suffix.isdigit():
            return int(suffix)
    elif not is_merit and ctx.reach_attrs.get('hydrobasins_unit'):
        return int(ctx.reach_attrs['hydrobasins_unit'])
    return vec_delin.layer.try_locate_unit(ctx.snapped_lat, ctx.snapped_lon)


class HydroDelineator:
    """Frontend facade for river snapping and catchment delineation.

    Attributes:
        dataset_id: Canonical hydrography dataset identifier
            (``'hydroatlas'`` or ``'merit-hydro'``).
        dataset_meta: Metadata dictionary from ``HYDRO_DATASETS``.
        dem_id: Associated 90m DEM dataset identifier.
        is_merit: Whether ``dataset_id`` is ``'merit-hydro'``.
    """

    def __init__(self, dataset_id: str = 'hydroatlas') -> None:
        """Initialize the delineator facade for the requested hydro dataset.

        Args:
            dataset_id: Canonical dataset ID or DEM alias (defaults to
                ``'hydroatlas'``).

        Raises:
            ValueError: If ``dataset_id`` is unknown.
        """
        resolved_id = normalize_dataset_id(dataset_id)
        self.dataset_id = resolved_id
        self.dataset_meta = HYDRO_DATASETS[resolved_id]
        self.dem_id = str(self.dataset_meta.get('dem_id', DEFAULT_DEM_ID))
        self.is_merit = resolved_id == 'merit-hydro'
        self._clean_dataset = resolved_id.replace('-', '_')

    def _resolve_snap_params(
        self, snap_radius_km: float | None
    ) -> tuple[float, float]:
        """Validate ``snap_radius_km`` and return ``(radius_km, max_snap_m)``.

        When ``snap_radius_km`` is ``None``, uses the dataset default search
        window paired with a 250 m maximum snap distance. An explicit value
        sets both the search window and the maximum snap distance to
        ``snap_radius_km`` (or disables snapping when ``0.0``).
        """
        if snap_radius_km is None:
            return (
                float(self.dataset_meta['default_snap_radius_km']),
                _DEFAULT_MAX_SNAP_M,
            )
        radius_f = (
            math.nan
            if isinstance(snap_radius_km, bool)
            else float(snap_radius_km)
        )
        if not math.isfinite(radius_f) or not (
            0.0 <= radius_f <= _MAX_SNAP_RADIUS_KM
        ):
            raise ValueError(
                f'snap_radius_km must be a finite number in '
                f'[0, {_MAX_SNAP_RADIUS_KM}]; got {snap_radius_km!r}.'
            )
        return radius_f, radius_f * _M_PER_KM

    def _build_catchment_id(
        self, reach_id: str, outlet_lat: float, outlet_lon: float
    ) -> str:
        return (
            f'catchment_{self._clean_dataset}_{reach_id}_'
            f'{_format_coord_key(outlet_lat, outlet_lon)}'
        )

    def _build_common_properties(
        self,
        *,
        catchment_id: str,
        mode: str,
        stream_order: int | None,
        reach_attrs: dict[str, Any],
    ) -> dict[str, Any]:
        """Build UI dataset properties shared across DEM and vector modes."""
        return {
            'catchment_id': catchment_id,
            'gauge_id': catchment_id,
            'delineation_mode': mode,
            'dataset': self.dataset_id,
            'dataset_name': self.dataset_meta['name'],
            'dem_id': self.dem_id,
            'dem_name': self.dataset_meta.get(
                'dem_name', 'HydroSHEDS 90m Conditioned DEM (3 arc-sec)'
            ),
            'river_network': self.dataset_meta.get(
                'river_network_name', self.dataset_meta['name']
            ),
            'stream_order': stream_order,
            'reach_attributes': reach_attrs,
        }

    def snap_to_river(
        self, lat: float, lon: float, snap_radius_km: float | None = None
    ) -> tuple[float, float, float, dict[str, Any]]:
        """Snap coordinates to the nearest reach or return the unsnapped point.

        Args:
            lat: Pour-point latitude in decimal degrees (``[-90, 90]``).
            lon: Pour-point longitude in decimal degrees (wrapped into
                ``[-180, 180]``).
            snap_radius_km: Optional snapping radius in kilometers. When
                ``None``, uses the dataset default search window with a 250 m
                maximum snap distance. When explicitly provided, sets both the
                search window and maximum snap distance to ``snap_radius_km``;
                ``0.0`` disables river snapping.

        Returns:
            Tuple ``(snapped_lat, snapped_lon, snap_distance_m, reach_attrs)``.

        Raises:
            ValueError: If coordinates or ``snap_radius_km`` are invalid.
        """
        lat_f, lon_f = _validate_coordinates(lat, lon)
        radius_km, max_snap_m = self._resolve_snap_params(snap_radius_km)

        if radius_km > 0.0:
            network = get_river_network(self.dataset_id)
            if network is not None:
                snap = network.try_snap_to_reach(
                    lat_f,
                    lon_f,
                    search_radius_km=radius_km,
                    max_distance_m=max_snap_m,
                )
                if snap is not None:
                    return (
                        snap.lat,
                        snap.lon,
                        snap.distance_m,
                        _format_reach_attrs_for_ui(snap),
                    )

        return (
            lat_f,
            lon_f,
            0.0,
            {
                'reach_id': f'POINT_{_format_coord_key(lat_f, lon_f)}',
                'dataset': self.dataset_id,
                'river_name': (
                    f'Selected Location ({_format_coord_label(lat_f, lon_f)})'
                ),
                'stream_order': None,
                'upstream_area_km2': None,
            },
        )

    def delineate_catchment(
        self,
        lat: float,
        lon: float,
        snap_radius_km: float | None = None,
        mode: str = 'dem_flow_direction',
    ) -> dict[str, Any]:
        """Delineate the contributing drainage polygon with UI metadata.

        Args:
            lat: Pour-point latitude in decimal degrees (``[-90, 90]``).
            lon: Pour-point longitude in decimal degrees (wrapped into
                ``[-180, 180]``).
            snap_radius_km: Optional snapping radius in kilometers. When
                ``None``, uses the dataset default search window with a 250 m
                maximum snap distance. When explicitly provided, sets both the
                search window and maximum snap distance to ``snap_radius_km``;
                ``0.0`` disables river snapping.
            mode: One of ``VALID_DELINEATION_MODES`` (defaults to
                ``'dem_flow_direction'``).

        Returns:
            GeoJSON ``Feature`` dictionary containing the delineated watershed
            geometry and UI metadata properties. If ``mode='exact_pour_point'``
            cannot clip because no reach geometry is available, falls back to
            ``'official_ridgeline'`` and records
            ``requested_delineation_mode`` and ``mode_fallback=True``.

        Raises:
            ValueError: If ``mode``, coordinates, or ``snap_radius_km`` are
                invalid, or if required vector data or geometry is unavailable.
        """
        if mode not in VALID_DELINEATION_MODES:
            raise ValueError(
                f'Unsupported delineation mode {mode!r}; expected one of '
                f'{sorted(VALID_DELINEATION_MODES)}.'
            )
        lat_f, lon_f = _validate_coordinates(lat, lon)
        radius_km, max_snap_m = self._resolve_snap_params(snap_radius_km)
        snapped_lat, snapped_lon, snap_dist_m, reach_attrs = self.snap_to_river(
            lat_f, lon_f, snap_radius_km
        )
        raw_order = reach_attrs.get('stream_order')
        ctx = _SnapContext(
            lat=lat_f,
            lon=lon_f,
            snapped_lat=snapped_lat,
            snapped_lon=snapped_lon,
            snap_dist_m=snap_dist_m,
            radius_km=radius_km,
            max_snap_m=max_snap_m,
            reach_id=str(reach_attrs.get('reach_id') or 'REACH_0'),
            stream_order=int(raw_order) if raw_order is not None else None,
            reach_attrs=reach_attrs,
        )
        if mode == 'dem_flow_direction':
            return self._delineate_dem_mode(ctx)
        return self._delineate_vector_mode(ctx, mode=mode)

    def _delineate_dem_mode(self, ctx: _SnapContext) -> dict[str, Any]:
        """Run hybrid or pure D8 flow-direction raster delineation."""
        network = (
            get_river_network(self.dataset_id) if ctx.radius_km > 0.0 else None
        )
        dem_lock = get_dem_lock(self.dem_id)

        with dem_lock:
            dem_delin = get_dem_delineator(self.dem_id)
            if network is not None:
                dem_feature = delineate_hybrid(
                    dem=dem_delin,
                    network=network,
                    lat=ctx.lat,
                    lon=ctx.lon,
                    snap_radius_km=ctx.radius_km,
                    max_snap_distance_m=ctx.max_snap_m,
                    max_cells=DEFAULT_MAX_CELLS,
                )
            else:
                dem_feature = dem_delin.delineate(
                    lat=ctx.snapped_lat,
                    lon=ctx.snapped_lon,
                    snap_window_cells=_SNAP_WINDOW_CELLS,
                    max_cells=DEFAULT_MAX_CELLS,
                )

        dem_props = dem_feature.setdefault('properties', {})
        if dem_props.get('area_km2') is None:
            raise ValueError('DEM delineation result is missing area_km2.')
        dem_area_km2 = float(dem_props['area_km2'])

        outlet = dem_props.setdefault('outlet', {})
        out_lat = float(outlet.get('latitude', ctx.snapped_lat))
        out_lon = float(outlet.get('longitude', ctx.snapped_lon))
        catchment_id = self._build_catchment_id(ctx.reach_id, out_lat, out_lon)
        dem_cell_id = outlet.get(
            'dem_cell_id', outlet.get('reach_id', 'DEM_0_0')
        )
        outlet.update(
            {
                'input_latitude': ctx.lat,
                'input_longitude': ctx.lon,
                'latitude': round(out_lat, 5),
                'longitude': round(out_lon, 5),
                'reach_id': ctx.reach_id,
                'dem_cell_id': dem_cell_id,
                'snap_distance_m': round(
                    float(ctx.snap_dist_m or outlet.get('snap_distance_m', 0)),
                    1,
                ),
            }
        )
        merged_attrs = {
            **(dem_props.get('reach_attributes') or {}),
            **ctx.reach_attrs,
            'dem_cell_id': dem_cell_id,
            'upstream_area_km2': dem_area_km2,
        }
        dem_props.update(
            self._build_common_properties(
                catchment_id=catchment_id,
                mode='dem_flow_direction',
                stream_order=ctx.stream_order,
                reach_attrs=merged_attrs,
            )
        )
        dem_props['upstream_reaches_count'] = max(
            1, int(dem_props.get('upstream_reaches_count', 1))
        )
        return dem_feature

    def _delineate_vector_mode(
        self, ctx: _SnapContext, *, mode: str
    ) -> dict[str, Any]:
        """Run vector unit-catchment delineation."""
        vec_delin = get_vector_delineator(self.dataset_id)
        if vec_delin is None:
            paths = resolve_hydrography_paths()
            searched = (
                paths['merit_catchments_dir']
                if self.is_merit
                else paths['hydrobasins_dir']
            )
            raise ValueError(
                f"Vector unit-catchment data for '{self.dataset_id}' "
                f'is not available (searched {searched}).'
            )
        unit_id = _resolve_vector_unit_id(
            vec_delin, is_merit=self.is_merit, ctx=ctx
        )
        if unit_id is None:
            raise ValueError(
                f'Failed to delineate catchment at ({ctx.lat:.4f}, '
                f"{ctx.lon:.4f}) for dataset '{self.dataset_id}' "
                f"(mode='{mode}'): no watershed geometry found."
            )

        reach_geom = ctx.reach_attrs.get('reach_geometry')
        if mode == 'unit_catchment':
            vc = vec_delin.delineate_unit_catchment(unit_id)
        elif mode == 'exact_pour_point' and reach_geom is not None:
            vc = vec_delin.delineate_exact_pour_point(
                unit_id, ctx.snapped_lat, ctx.snapped_lon, reach_geom
            )
        else:
            vc = vec_delin.delineate_ridgeline(unit_id)

        catchment_id = self._build_catchment_id(
            ctx.reach_id, ctx.snapped_lat, ctx.snapped_lon
        )
        outlet = {
            'input_latitude': ctx.lat,
            'input_longitude': ctx.lon,
            'latitude': ctx.snapped_lat,
            'longitude': ctx.snapped_lon,
            'reach_id': ctx.reach_id,
            'snap_distance_m': round(ctx.snap_dist_m, 1),
        }
        updated_attrs = dict(ctx.reach_attrs)
        if updated_attrs.get('upstream_area_km2') is None:
            updated_attrs['upstream_area_km2'] = vc.area_km2
        extra_props = self._build_common_properties(
            catchment_id=catchment_id,
            mode=vc.mode,
            stream_order=ctx.stream_order,
            reach_attrs=updated_attrs,
        )
        if vc.mode != mode:
            extra_props['requested_delineation_mode'] = mode
            extra_props['mode_fallback'] = True
        return vc.to_feature(
            catchment_id=catchment_id,
            outlet=outlet,
            extra_properties=extra_props,
        )


__all__ = [
    'DEFAULT_MAX_CELLS',
    'VALID_DELINEATION_MODES',
    'CatchmentAreaMismatchError',
    'CatchmentCoverageError',
    'HydroDelineator',
    'RiverSnapError',
    'find_merit_shp',
    'format_reach_properties',
    'get_dem_delineator',
    'get_dem_lock',
    'get_river_network',
    'get_vector_delineator',
    'normalize_dataset_id',
    'reset_delineator_caches',
]
