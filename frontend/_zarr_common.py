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
"""Shared validation, spatial, unit, and atomic Zarr v2 helpers for frontend."""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import math
import re
import unicodedata
import urllib.parse
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import fsspec
import numpy as np
import pandas as pd
import shapely
import shapely.geometry
import xarray as xr
from shapely.geometry.base import BaseGeometry

from frontend._common import (
    atomic_swap_zarr_dir,
    decode_coord,
    has_control_chars,
    probe_local_zarr,
    walk_dir_bytes,
    zarr_path_lock,
)
from frontend.profile_manager import invalidate_zarr_inspect_cache
from openhydronet.multimet.utils.spatial import (
    find_lat_lon_dims,
    slice_coordinates_by_bounds,
)
from openhydronet.utils.file_paths import (
    is_dangerous_root,
    validate_safe_path_segment,
)
from openhydronet.utils.safety import (
    assert_no_symlink_components,
    is_link_or_junction,
    safe_rmtree,
    validate_public_https_url,
    validate_safe_directory,
)

if TYPE_CHECKING:
    from pathlib import Path

    from openhydronet.multimet.utils.zonal import ZonalWeightMatrix

ALLOWED_REMOTE_SCHEMES: frozenset[str] = frozenset({'https', 'gs', 'gcs', 's3'})
MAX_POLYGON_VERTICES: int = 50_000
MAX_REPAIR_POLYGON_VERTICES: int = 5_000
ZARR_FORMAT_V2: int = 2

SECONDS_PER_DAY: float = 86400.0
KELVIN_OFFSET: float = 273.15
PA_PER_KPA: float = 1000.0
HPA_PER_KPA: float = 10.0
MM_PER_M: float = 1000.0
J_PER_MJ: float = 1_000_000.0


def _units(spec: str) -> frozenset[str]:
    """Split a ``|``-delimited unit alias string into a ``frozenset``."""
    return frozenset(spec.split('|'))


_RAD_BASE_UNITS = ('m**-2', 'm-2', '/m^2', '/m2', 'm^-2')
_RAD_DAY_UNITS = (
    'm**-2 d**-1',
    'm-2 d-1',
    'm^-2 d^-1',
    'm**-2 day**-1',
    'm-2 day-1',
    '/m^2/day',
    '/m2/day',
    '/m^2/d',
    '/m2/d',
)


def _prefixed_units(prefix: str, suffixes: tuple[str, ...]) -> frozenset[str]:
    """Build aliases prefixed by ``prefix`` (omitting space before ``/``)."""
    return frozenset(
        f'{prefix}{s}' if s.startswith('/') else f'{prefix} {s}'
        for s in suffixes
    )


KELVIN_UNITS = _units('k|kelvin|degk|deg_k|degree_kelvin|degrees_kelvin')
KPA_UNITS = _units('kpa|kilopascal|kilopascals')
PA_UNITS = _units('pa|pascal|pascals|n m**-2|n m-2|n/m^2|n/m2')
HPA_UNITS = _units('hpa|mbar|mb|hectopascal|hectopascals|millibar|millibars')
RATE_MM_S_UNITS = _units(
    'kg m**-2 s**-1|kg m-2 s-1|kg m^-2 s^-1|kg/m2/s|kg/m^2/s|kg s-1 m-2'
    '|mm/s|mm s-1|mm s**-1|mm s^-1'
)
RATE_M_S_UNITS = _units('m/s|m s-1|m s**-1|m s^-1')
DEPTH_M_UNITS = _units('m|meter|meters|metre|metres')
DEPTH_MM_UNITS = _units(
    'mm|millimeter|millimeters|millimetre|millimetres'
    '|kg m-2|kg m**-2|kg/m2|kg/m^2'
)
DAILY_M_UNITS = _units('m/day|m/d|m d-1|m day-1|m d**-1|m day**-1')
JOULE_M2_UNITS = _prefixed_units('j', _RAD_BASE_UNITS)
JOULE_M2_DAY_UNITS = _prefixed_units('j', _RAD_DAY_UNITS)
MJ_M2_UNITS = _prefixed_units('mj', _RAD_BASE_UNITS)
MJ_M2_DAY_UNITS = _prefixed_units('mj', _RAD_DAY_UNITS)

_REMOTE_CONNECT_TIMEOUT_S: float = 15.0
_REMOTE_READ_TIMEOUT_S: float = 60.0
_REMOTE_TOTAL_TIMEOUT_S: float = 120.0
_MAX_LON_DEG: float = 180.0
_MAX_LAT_DEG: float = 90.0
_AREA_PROPERTY_KEYS = ('area_km2', 'area', 'basin_area', 'SUB_AREA', 'sub_area')
_BASIN_ID_PROPERTY_KEYS = (
    'basin_id',
    'catchment_id',
    'gauge_id',
    'HYBAS_ID',
    'hybas_id',
    'id',
)
_POLY_TYPES = (shapely.geometry.Polygon, shapely.geometry.MultiPolygon)
atomic_swap_directory = atomic_swap_zarr_dir
dir_size_bytes = walk_dir_bytes


def _has_control_or_whitespace(value: str) -> bool:
    """Return True if ``value`` contains ASCII/Unicode controls or spaces."""
    return has_control_chars(value) or any(
        ch.isspace() or unicodedata.category(ch)[0] == 'C' for ch in value
    )


def validate_output_dir(output_dir: Path | str) -> Path:
    """Validate an output directory path, rejecting roots and symlinks."""
    resolved = validate_safe_directory(output_dir, label='output directory')
    if resolved.exists() and not resolved.is_dir():
        raise ValueError(
            f'Output path exists and is not a directory: {resolved}'
        )
    return resolved


def validate_positive_area_km2(
    props: Mapping[str, Any],
    geom: BaseGeometry | None = None,
    *,
    basin_id: str | None = None,
) -> float:
    """Validate and extract a finite positive catchment area in km^2.

    Falls through ``area_km2`` -> ``area`` -> ``basin_area`` -> ``SUB_AREA`` ->
    ``sub_area`` when earlier keys are absent or ``None``. Preserves small
    valid areas (< 0.005 km^2) without rounding to zero.
    """
    label = (
        basin_id
        or props.get('basin_id')
        or props.get('catchment_id')
        or 'unknown'
    )
    if geom is not None and geom.is_empty:
        raise ValueError(f'Catchment {label!r} has an empty geometry.')

    raw_area = next(
        (props.get(k) for k in _AREA_PROPERTY_KEYS if props.get(k) is not None),
        None,
    )
    if (
        raw_area is None
        or isinstance(raw_area, bool)
        or not isinstance(raw_area, (int, float, np.number))
    ):
        raise ValueError(
            f'Catchment {label!r} is missing a numeric area_km2 property;'
            ' refusing to approximate area on a planar grid.'
        )
    area_val = float(raw_area)
    if not math.isfinite(area_val) or area_val <= 0.0:
        raise ValueError(
            f'Catchment {label!r} has invalid area_km2={area_val!r};'
            ' area_km2 must be a finite positive number.'
        )
    return area_val


def _is_nonstring_sequence(value: object) -> bool:
    """Return True if ``value`` is a ``Sequence`` but not ``str``/``bytes``."""
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes))


def _count_polygon_rings(
    polygons: Sequence[Any],
    *,
    max_vertices: int,
    max_rings: int,
    bad_type_exc: type[Exception],
) -> None:
    """Validate ring sequence types and enforce ring and vertex count caps."""
    total_vertices = total_rings = 0
    for poly in polygons:
        if not _is_nonstring_sequence(poly) or not poly:
            raise bad_type_exc('Invalid GeoJSON polygon ring list.')
        for ring in poly:
            if not _is_nonstring_sequence(ring) or not ring:
                raise bad_type_exc('Invalid GeoJSON linear ring.')
            total_rings += 1
            total_vertices += len(ring)
            if total_rings > max_rings:
                raise ValueError(
                    f'Polygon geometry has more than {max_rings} rings.'
                )
            if total_vertices > max_vertices:
                raise ValueError(
                    f'Polygon vertex count ({total_vertices}) exceeds maximum'
                    f' allowed ({max_vertices}) vertices.'
                )


def _check_raw_geojson_polygon(
    raw_geom: Mapping[str, Any],
    *,
    max_vertices: int = MAX_POLYGON_VERTICES,
    max_rings: int = MAX_POLYGON_VERTICES,
    bad_type_exc: type[Exception] = TypeError,
) -> None:
    """Validate raw GeoJSON polygon type, ring structure, and size caps."""
    geom_type = raw_geom.get('type')
    if geom_type not in {'Polygon', 'MultiPolygon'}:
        raise bad_type_exc(
            f'Geometry must be Polygon or MultiPolygon, got {geom_type!r}.'
        )
    coords = raw_geom.get('coordinates')
    if not _is_nonstring_sequence(coords):
        raise bad_type_exc('GeoJSON polygon coordinates must be a sequence.')
    if not coords:
        raise ValueError('GeoJSON polygon geometry has no coordinates.')
    polygons: Sequence[Any] = [coords] if geom_type == 'Polygon' else coords
    if len(polygons) > max_rings:
        raise ValueError(
            f'Polygon geometry has {len(polygons)} polygons, exceeding maximum'
            f' {max_rings}.'
        )
    _count_polygon_rings(
        polygons,
        max_vertices=max_vertices,
        max_rings=max_rings,
        bad_type_exc=bad_type_exc,
    )


def _extract_feature_parts(
    polygon_input: Mapping[str, Any],
) -> tuple[BaseGeometry, dict[str, Any], Any]:
    """Extract ``(geometry, properties, feature_id)`` from a GeoJSON dict."""
    gtype = polygon_input.get('type')
    if gtype == 'FeatureCollection':
        feats = polygon_input.get('features')
        if not isinstance(feats, list) or not feats:
            raise ValueError('Empty FeatureCollection provided.')
        if len(feats) > 1:
            raise ValueError(
                f'Expected a single-feature FeatureCollection, got {len(feats)}'
                ' features; pass multiple catchments to the batch API instead.'
            )
        if not isinstance(feats[0], Mapping):
            raise TypeError('FeatureCollection entry must be a GeoJSON object.')
        return _extract_feature_parts(feats[0])

    if gtype == 'Feature' or 'geometry' in polygon_input:
        raw_geom = polygon_input.get('geometry')
        if not isinstance(raw_geom, Mapping) or not raw_geom:
            raise ValueError('GeoJSON Feature is missing a valid geometry.')
        raw_props = polygon_input.get('properties')
        if raw_props is None:
            feat_props: dict[str, Any] = {}
        elif isinstance(raw_props, Mapping):
            feat_props = dict(raw_props)
        else:
            raise TypeError(
                'GeoJSON properties must be a mapping or null, got'
                f' {type(raw_props).__name__}.'
            )
        _check_raw_geojson_polygon(raw_geom)
        return (
            shapely.geometry.shape(raw_geom),
            feat_props,
            polygon_input.get('id'),
        )

    if 'type' in polygon_input and (
        'coordinates' in polygon_input or gtype in {'Polygon', 'MultiPolygon'}
    ):
        _check_raw_geojson_polygon(polygon_input)
        return shapely.geometry.shape(polygon_input), {}, None

    raise ValueError('Invalid GeoJSON dictionary structure.')


_HAS_GET_COORDS_INCLUDE_M: bool = 'include_m' in inspect.signature(
    shapely.get_coordinates
).parameters and hasattr(shapely, 'has_m')


def _part_coordinates(part: BaseGeometry) -> np.ndarray:
    """Return coordinate array for ``part``, including Z/M only when present."""
    has_z = bool(shapely.has_z(part))
    if _HAS_GET_COORDS_INCLUDE_M:
        return shapely.get_coordinates(
            part, include_z=has_z, include_m=bool(shapely.has_m(part))
        )
    return shapely.get_coordinates(part, include_z=has_z)


def _part_rings(part: BaseGeometry) -> tuple[BaseGeometry, ...]:
    """Return exterior and non-empty interior rings for a polygon part."""
    if not isinstance(part, shapely.geometry.Polygon):
        return (part,)
    if part.exterior.is_empty:
        raise ValueError('Polygon geometry contains non-finite coordinates.')
    return (
        part.exterior,
        *(ring for ring in part.interiors if not ring.is_empty),
    )


def _validate_epsg4326_bounds(geom: BaseGeometry) -> None:
    """Enforce EPSG:4326 bounds and per-polygon longitude span <= 180 deg."""
    parts = (
        list(geom.geoms)
        if isinstance(geom, shapely.geometry.MultiPolygon)
        else [geom]
    )
    if not parts:
        raise ValueError('Polygon geometry contains non-finite coordinates.')
    for part in parts:
        for ring in _part_rings(part):
            ring_coords = _part_coordinates(ring)
            if ring_coords.size == 0 or not np.all(np.isfinite(ring_coords)):
                raise ValueError(
                    'Polygon geometry contains non-finite coordinates.'
                )
    coords = shapely.get_coordinates(geom)
    if coords.size == 0 or not np.all(np.isfinite(coords)):
        raise ValueError('Polygon geometry contains non-finite coordinates.')

    min_lon = float(np.min(coords[:, 0]))
    max_lon = float(np.max(coords[:, 0]))
    min_lat = float(np.min(coords[:, 1]))
    max_lat = float(np.max(coords[:, 1]))
    if (
        min_lon < -_MAX_LON_DEG
        or max_lon > _MAX_LON_DEG
        or min_lat < -_MAX_LAT_DEG
        or max_lat > _MAX_LAT_DEG
    ):
        raise ValueError(
            'Polygon coordinates must lie within EPSG:4326 bounds'
            f' (lon in [-180, 180], lat in [-90, 90]); got'
            f' lon=[{min_lon:.4f}, {max_lon:.4f}],'
            f' lat=[{min_lat:.4f}, {max_lat:.4f}].'
        )

    parts = (
        list(geom.geoms)
        if isinstance(geom, shapely.geometry.MultiPolygon)
        else [geom]
    )
    for part in parts:
        p_minx, _, p_maxx, _ = part.bounds
        span_lon = p_maxx - p_minx
        if span_lon > _MAX_LON_DEG:
            raise ValueError(
                f'Polygon longitude span ({span_lon:.4f} deg) exceeds 180'
                ' degrees; split antimeridian-crossing geometries into an'
                ' RFC 7946 MultiPolygon.'
            )


def _repair_polygon_geometry(
    geom: BaseGeometry, n_vertices: int, *, max_vertices: int, reason: str
) -> BaseGeometry:
    """Attempt ``make_valid`` repair within vertex caps and bounds."""
    if n_vertices > MAX_REPAIR_POLYGON_VERTICES:
        raise ValueError(
            f'Invalid polygon geometry with {n_vertices} vertices exceeds'
            f' repair limit ({MAX_REPAIR_POLYGON_VERTICES}): {reason}.'
        )
    repaired = shapely.make_valid(geom)
    if isinstance(repaired, shapely.geometry.GeometryCollection):
        polys = [
            g
            for g in repaired.geoms
            if isinstance(g, _POLY_TYPES) and not g.is_empty
        ]
        repaired = shapely.unary_union(polys) if polys else repaired
    if (
        not isinstance(repaired, _POLY_TYPES)
        or repaired.is_empty
        or repaired.area <= 0.0
    ):
        raise ValueError(f'Invalid polygon geometry: {reason}.')
    repaired_vertices = int(shapely.get_num_coordinates(repaired))
    if repaired_vertices > max_vertices:
        raise ValueError(
            f'Repaired polygon vertex count ({repaired_vertices}) exceeds'
            f' maximum allowed ({max_vertices}).'
        )
    _validate_epsg4326_bounds(repaired)
    return repaired


def _validate_polygon_geometry(
    geom: BaseGeometry,
    *,
    max_vertices: int = MAX_POLYGON_VERTICES,
    allow_repair: bool = True,
    bad_type_exc: type[Exception] = TypeError,
) -> BaseGeometry:
    """Validate that ``geom`` is a bounded, valid, finite polygonal geometry."""
    if not isinstance(geom, _POLY_TYPES):
        raise bad_type_exc(
            f'Geometry must be Polygon or MultiPolygon, got {geom.geom_type}.'
        )
    if geom.is_empty:
        raise ValueError('Polygon geometry must not be empty.')

    n_vertices = int(shapely.get_num_coordinates(geom))
    if n_vertices > max_vertices:
        raise ValueError(
            f'Polygon vertex count ({n_vertices}) exceeds maximum allowed'
            f' ({max_vertices}) vertices.'
        )

    _validate_epsg4326_bounds(geom)

    if not geom.is_valid:
        reason = shapely.is_valid_reason(geom)
        if not allow_repair:
            raise ValueError(f'Geometry is not a valid polygon: {reason}.')
        geom = _repair_polygon_geometry(
            geom, n_vertices, max_vertices=max_vertices, reason=reason
        )

    if geom.area <= 0.0:
        raise ValueError('Polygon geometry must have positive area.')
    return geom


def validate_geojson_polygon(
    geometry: Mapping[str, Any],
    *,
    max_vertices: int = MAX_POLYGON_VERTICES,
    max_rings: int = MAX_POLYGON_VERTICES,
    allow_repair: bool = True,
    bad_type_exc: type[Exception] = TypeError,
) -> BaseGeometry:
    """Validate a GeoJSON Polygon/MultiPolygon mapping into a Shapely shape."""
    if not isinstance(geometry, Mapping):
        raise bad_type_exc(
            'Geometry must be Polygon or MultiPolygon, '
            f'got {type(geometry).__name__}.'
        )
    _check_raw_geojson_polygon(
        geometry,
        max_vertices=max_vertices,
        max_rings=max_rings,
        bad_type_exc=bad_type_exc,
    )
    try:
        parsed_geom = shapely.geometry.shape(dict(geometry))
    except (TypeError, ValueError, shapely.errors.GEOSException) as exc:
        raise bad_type_exc(f'Invalid GeoJSON geometry: {exc}') from exc
    return _validate_polygon_geometry(
        parsed_geom,
        max_vertices=max_vertices,
        allow_repair=allow_repair,
        bad_type_exc=bad_type_exc,
    )


def parse_polygon_input(
    polygon_input: Mapping[str, Any] | BaseGeometry,
    basin_id: str | None = None,
    properties: Mapping[str, Any] | None = None,
) -> tuple[BaseGeometry, dict[str, Any], str]:
    """Normalize GeoJSON/Shapely polygon input and validate its basin ID."""
    feature_id: Any = None
    feat_props: dict[str, Any] = {}
    if isinstance(polygon_input, Mapping):
        geom, feat_props, feature_id = _extract_feature_parts(polygon_input)
    elif isinstance(polygon_input, BaseGeometry):
        geom = polygon_input
    else:
        raise TypeError(
            f'Unsupported polygon input type: {type(polygon_input).__name__}.'
        )

    geom = _validate_polygon_geometry(geom)
    props: dict[str, Any] = {**feat_props, **dict(properties or {})}

    raw_candidates = (
        basin_id,
        feature_id,
        *(props.get(k) for k in _BASIN_ID_PROPERTY_KEYS),
    )
    resolved_id = next(
        (
            str(cand).strip()
            for cand in raw_candidates
            if cand is not None
            and not isinstance(cand, bool)
            and str(cand).strip()
        ),
        None,
    )
    if resolved_id is None:
        cent = geom.centroid
        wkt_hash = hashlib.sha256(geom.wkt.encode('utf-8')).hexdigest()[:8]
        resolved_id = f'basin_{cent.y:.3f}_{cent.x:.3f}_{wkt_hash}'

    return (
        geom,
        props,
        validate_safe_path_segment(resolved_id, label='basin_id'),
    )


def normalize_basin_coords(ds: xr.Dataset) -> xr.Dataset:
    """Decode byte-valued ``basin`` and ``basin_id`` coordinates to strings."""
    updates: dict[str, Any] = {}
    if 'basin' in ds.coords:
        updates['basin'] = [decode_coord(b) for b in ds.basin.to_numpy()]
    if 'basin_id' in ds.coords:
        updates['basin_id'] = (
            ds['basin_id'].dims,
            [decode_coord(b) for b in ds['basin_id'].to_numpy()],
        )
    return ds.assign_coords(updates) if updates else ds


def validate_remote_zarr_url(uri: str) -> str:
    """Validate a remote Zarr URI against scheme allowlist and SSRF rules."""
    if not uri or _has_control_or_whitespace(uri):
        raise ValueError(f'Invalid remote Zarr URI: {uri!r}.')
    if '::' in uri:
        raise ValueError(
            'Remote Zarr URI must not contain fsspec protocol chaining ("::").'
        )
    try:
        parsed = urllib.parse.urlsplit(uri)
        _ = parsed.port
    except ValueError as exc:
        raise ValueError(f'Invalid remote Zarr URI: {uri!r}.') from exc
    scheme = parsed.scheme.lower()
    if scheme == 'http':
        raise ValueError(
            f'Plaintext http:// Zarr URLs are not permitted ({uri!r});'
            ' use https:// instead.'
        )
    if scheme not in ALLOWED_REMOTE_SCHEMES:
        raise ValueError(
            f'Unsupported remote Zarr URI scheme {scheme!r}; allowed:'
            f' {sorted(ALLOWED_REMOTE_SCHEMES)}.'
        )
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(
            'Remote Zarr URI must not contain embedded credentials.'
        )
    if not parsed.hostname:
        raise ValueError(f'Remote Zarr URI is missing host/bucket: {uri!r}.')
    if '..' in parsed.path.split('/'):
        raise ValueError(
            f'Remote Zarr URI must not contain traversal segments: {uri!r}.'
        )
    if scheme == 'https':
        return validate_public_https_url(uri, label='Remote Zarr URL')
    return uri


def _remote_storage_options(scheme: str) -> dict[str, Any]:
    """Return timeout- and redirect-safe fsspec ``storage_options``."""
    if scheme == 'https':
        try:
            import aiohttp  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                'Opening https:// remote Zarr stores requires aiohttp so'
                ' request timeouts and redirect protections can be enforced.'
            ) from exc
        return {
            'allow_redirects': False,
            'client_kwargs': {
                'timeout': aiohttp.ClientTimeout(
                    total=_REMOTE_TOTAL_TIMEOUT_S,
                    connect=_REMOTE_CONNECT_TIMEOUT_S,
                    sock_connect=_REMOTE_CONNECT_TIMEOUT_S,
                    sock_read=_REMOTE_READ_TIMEOUT_S,
                ),
            },
        }
    if scheme in {'gs', 'gcs'}:
        return {
            'timeout': _REMOTE_READ_TIMEOUT_S,
            'requests_timeout': _REMOTE_CONNECT_TIMEOUT_S,
        }
    if scheme == 's3':
        return {
            'config_kwargs': {
                'connect_timeout': _REMOTE_CONNECT_TIMEOUT_S,
                'read_timeout': _REMOTE_READ_TIMEOUT_S,
            }
        }
    return {}


_ZARR_MARKERS: tuple[tuple[str, bool], ...] = (
    ('zarr.json', False),
    ('.zmetadata', True),
    ('.zgroup', False),
)


@contextlib.contextmanager
def validate_and_open_zarr(source: str | Path) -> Iterator[xr.Dataset]:
    """Validate and open a local/remote Zarr store, always closing on exit."""
    uri = str(source)
    storage_options: dict[str, Any] | None = None
    if '://' in uri:
        validate_remote_zarr_url(uri)
        scheme = urllib.parse.urlsplit(uri).scheme.lower()
        opts = _remote_storage_options(scheme)
        fs, fs_path = fsspec.core.url_to_fs(uri, **opts)
        clean_path = fs_path.rstrip('/')
        matched = next(
            (
                cons
                for marker, cons in _ZARR_MARKERS
                if fs.exists(f'{clean_path}/{marker}')
            ),
            None,
        )
        if matched is None:
            raise FileNotFoundError(
                f'Remote Zarr archive not found at {uri!r}.'
            )
        target, is_consolidated, storage_options = uri, matched, opts or None
    else:
        local_path = assert_no_symlink_components(source, label='Zarr store')
        if not local_path.exists():
            raise FileNotFoundError(f'Local Zarr archive not found at {uri!r}.')
        exists, _, is_consolidated = probe_local_zarr(local_path)
        if not exists:
            raise FileNotFoundError(f'Path {uri!r} is not a valid Zarr store.')
        target = str(local_path)

    ds = xr.open_zarr(
        target,
        consolidated=is_consolidated,
        decode_timedelta=False,
        storage_options=storage_options,
    )
    try:
        yield ds
    finally:
        ds.close()


def _safe_rmtree_sibling(path: Path, *, parent: Path) -> None:
    """Delete a temporary sibling file or directory inside ``parent``."""
    if not path.exists() and not is_link_or_junction(path):
        return
    safe_rmtree(
        path,
        root=parent,
        direct_child_only=True,
        allow_file=True,
        label='staging dir',
    )


def _coerce_string_coords_to_object(ds: xr.Dataset) -> xr.Dataset:
    """Return ``ds`` with string-like coordinates coerced to object dtype."""
    updates: dict[str, tuple[Any, ...]] = {}
    for name, var in ds.coords.items():
        dtype = var.dtype
        if (
            dtype.kind in ('U', 'S', 'T')
            or str(dtype) in ('str', 'string')
            or isinstance(dtype, pd.StringDtype)
        ):
            arr = var.to_numpy()
            decoded = np.asarray(
                [decode_coord(v) for v in arr.ravel()], dtype=object
            ).reshape(arr.shape)
            updates[str(name)] = (
                (var.dims, decoded, dict(var.attrs))
                if var.attrs
                else (var.dims, decoded)
            )
    return ds.assign_coords(updates) if updates else ds


def _build_chunk_encoding(
    ds: xr.Dataset, chunk_spec: Mapping[str, int]
) -> tuple[xr.Dataset, dict[str, dict[str, Any]]]:
    """Clear stale encoding, rechunk, and build generic Zarr v2 chunk specs."""
    ds_out = ds.copy(deep=False)
    ds_out.encoding.clear()
    for var_key in list(ds_out.variables):
        ds_out[var_key].encoding.clear()

    effective_chunks = {
        str(dim): max(1, min(int(size), int(ds_out.sizes[dim])))
        for dim, size in chunk_spec.items()
        if dim in ds_out.dims and ds_out.sizes[dim] > 0
    }
    ds_chunked = ds_out.chunk(effective_chunks) if effective_chunks else ds_out

    encoding: dict[str, dict[str, Any]] = {}
    for var_name in ds_chunked.variables:
        var_dims = ds_chunked[var_name].dims
        if var_dims and any(str(d) in effective_chunks for d in var_dims):
            encoding[str(var_name)] = {
                'chunks': tuple(
                    effective_chunks.get(str(d), int(ds_chunked.sizes[d]))
                    for d in var_dims
                )
            }
    return ds_chunked, encoding


def atomic_write_zarr_v2(
    ds: xr.Dataset,
    target_path: Path,
    *,
    chunk_spec: Mapping[str, int],
    coerce_string_coords: bool = False,
) -> None:
    """Atomically write ``ds`` as consolidated Zarr v2 with 3-way rollback."""
    parent_dir = validate_output_dir(target_path.parent)
    parent_dir.mkdir(parents=True, exist_ok=True)
    resolved_target = assert_no_symlink_components(
        target_path, label='Zarr target'
    )
    if is_dangerous_root(target_path) or is_dangerous_root(resolved_target):
        raise ValueError(f'Refusing dangerous root Zarr target: {target_path}')

    with zarr_path_lock(resolved_target):
        if resolved_target.exists() and not resolved_target.is_dir():
            raise ValueError(
                f'Zarr target exists and is not a directory: {resolved_target}'
            )
        ds_prepared = (
            _coerce_string_coords_to_object(ds) if coerce_string_coords else ds
        )
        ds_chunked, encoding = _build_chunk_encoding(ds_prepared, chunk_spec)
        tmp_dir = resolved_target.with_name(
            f'.{resolved_target.name}.{uuid.uuid4().hex[:12]}.tmp'
        )
        try:
            ds_chunked.to_zarr(
                store=str(tmp_dir),
                mode='w',
                zarr_format=ZARR_FORMAT_V2,
                consolidated=True,
                encoding=encoding or None,
            )
            atomic_swap_zarr_dir(
                tmp_dir,
                resolved_target,
                lock_path=resolved_target,
                on_swapped=lambda: invalidate_zarr_inspect_cache(
                    resolved_target
                ),
            )
        finally:
            if tmp_dir.exists() or is_link_or_junction(tmp_dir):
                _safe_rmtree_sibling(tmp_dir, parent=parent_dir)


def sanitize_preview_list(
    values: Iterable[Any], *, decimals: int = 4
) -> list[float | None]:
    """Convert numeric values to an RFC 8259 JSON-safe list (NaN -> None)."""
    sanitized: list[float | None] = []
    for val in values:
        if val is None or isinstance(val, bool):
            sanitized.append(None)
            continue
        try:
            fval = float(val)
        except (TypeError, ValueError):
            sanitized.append(None)
            continue
        sanitized.append(round(fval, decimals) if math.isfinite(fval) else None)
    return sanitized


def to_naive_utc_timestamp(ts: Any) -> pd.Timestamp:  # noqa: ANN401
    """Normalize a tz-aware or tz-naive timestamp to tz-naive UTC."""
    parsed = pd.Timestamp(ts)
    if parsed.tzinfo is not None:
        parsed = parsed.tz_convert('UTC').tz_localize(None)
    return parsed


def to_naive_utc_index(values: Any) -> pd.DatetimeIndex:  # noqa: ANN401
    """Normalize a sequence of timestamps to a tz-naive UTC DatetimeIndex."""
    try:
        idx = pd.DatetimeIndex(pd.to_datetime(values))
    except ValueError:
        idx = pd.DatetimeIndex([to_naive_utc_timestamp(v) for v in values])
    if idx.tz is not None:
        idx = idx.tz_convert('UTC').tz_localize(None)
    return idx


def dir_size_mb(path: Path, *, decimals: int = 2) -> float:
    """Return total directory size in MiB rounded to ``decimals``."""
    return round(dir_size_bytes(path) / (1024 * 1024), decimals)


def extract_outlet_coords(
    props: Mapping[str, Any], geom: BaseGeometry
) -> tuple[float, float]:
    """Extract finite ``(lat, lon)`` from outlet metadata or centroid."""
    centroid = geom.centroid
    outlet = props.get('outlet')
    if isinstance(outlet, Mapping):
        raw_lat = outlet.get('latitude')
        raw_lon = outlet.get('longitude')
        lat = float(raw_lat) if raw_lat is not None else float(centroid.y)
        lon = float(raw_lon) if raw_lon is not None else float(centroid.x)
    else:
        lat, lon = float(centroid.y), float(centroid.x)
    if not (math.isfinite(lat) and math.isfinite(lon)):
        raise ValueError(
            f'Catchment coordinates must be finite, got ({lat!r}, {lon!r}).'
        )
    return lat, lon


def resolve_lat_lon_dims(ds: xr.Dataset) -> tuple[str, str]:
    """Resolve latitude and longitude dimension names via ``spatial`` helper."""
    lat_dim, lon_dim = find_lat_lon_dims(ds)
    if lat_dim not in ds.dims or lon_dim not in ds.dims:
        raise ValueError(
            f'Detected lat/lon coordinates ({lat_dim!r}, {lon_dim!r}) are not'
            f' dimensions of dataset with dims {list(ds.dims)}.'
        )
    return lat_dim, lon_dim


def extract_grid_axes(
    ds: xr.Dataset, *, default_step: float = 0.1
) -> tuple[str, str, np.ndarray, np.ndarray, float, float]:
    """Return ``(lat_dim, lon_dim, lats, lons, dlat, dlon)`` for ``ds``."""
    lat_dim, lon_dim = resolve_lat_lon_dims(ds)
    lats = np.asarray(ds[lat_dim].to_numpy(), dtype=np.float64)
    lons = np.asarray(ds[lon_dim].to_numpy(), dtype=np.float64)
    dlat = abs(float(lats[1] - lats[0])) if len(lats) > 1 else default_step
    dlon = abs(float(lons[1] - lons[0])) if len(lons) > 1 else default_step
    return lat_dim, lon_dim, lats, lons, dlat, dlon


def normalize_unit_str(raw_units: Any) -> str:  # noqa: ANN401
    """Normalize a CF/UDUNITS attribute string for case-insensitive matching."""
    return re.sub(r'\s+', ' ', str(raw_units or '').strip().lower())


def clamp_nonnegative_finite(arr: np.ndarray) -> np.ndarray:
    """Clamp negative finite values to ``0.0`` while preserving ``NaN``."""
    return np.where(np.isfinite(arr), np.maximum(arr, 0.0), arr)


def _convert_radiation_units(
    out: np.ndarray, unit: str, period_sec: float | np.ndarray
) -> np.ndarray:
    """Convert radiative energy/flux units to ``W/m^2``."""
    if unit in JOULE_M2_DAY_UNITS:
        return out / SECONDS_PER_DAY
    if unit in MJ_M2_DAY_UNITS:
        return out * (J_PER_MJ / SECONDS_PER_DAY)
    if unit in JOULE_M2_UNITS or unit in MJ_M2_UNITS:
        period_arr = np.asarray(period_sec, dtype=np.float64)
        safe_period = np.where(period_arr > 0.0, period_arr, np.nan)
        return (
            out / safe_period
            if unit in JOULE_M2_UNITS
            else out * J_PER_MJ / safe_period
        )
    return out


def _convert_moisture_units(
    out: np.ndarray,
    unit: str,
    period_sec: float | np.ndarray,
    *,
    clamp_nonnegative: bool,
) -> np.ndarray:
    """Convert precipitation/evaporation units over ``period_sec``."""
    if unit in DEPTH_M_UNITS or unit in DAILY_M_UNITS:
        out = out * MM_PER_M
    elif unit in RATE_MM_S_UNITS:
        out = out * period_sec
    elif unit in RATE_M_S_UNITS:
        out = out * (MM_PER_M * period_sec)
    return clamp_nonnegative_finite(out) if clamp_nonnegative else out


def _convert_pressure_units(out: np.ndarray, unit: str) -> np.ndarray:
    """Convert atmospheric pressure units to ``kPa``."""
    if unit in KPA_UNITS:
        return out
    if unit in PA_UNITS:
        return out / PA_PER_KPA
    return out / HPA_PER_KPA if unit in HPA_UNITS else out


def convert_variable_units(
    arr: np.ndarray,
    var_kind: str,
    raw_units: Any,  # noqa: ANN401
    *,
    period_sec: float | np.ndarray = SECONDS_PER_DAY,
) -> np.ndarray:
    """Convert a weather array into canonical physical units (``float64``).

    Args:
        arr: Numeric input array.
        var_kind: Physical category (``'temperature'``, ``'pressure'``,
            ``'radiation'``, ``'precipitation'``, ``'evaporation'``, or
            ``'dimensionless'``).
        raw_units: Raw CF/UDUNITS attribute string.
        period_sec: Step/integration period in seconds (scalar or array
            broadcastable to ``arr``). Defaults to ``SECONDS_PER_DAY``.

    Returns:
        Converted ``np.float64`` array.
    """
    out = np.asarray(arr, dtype=np.float64)
    unit = normalize_unit_str(raw_units)

    if var_kind == 'temperature':
        return out - KELVIN_OFFSET if unit in KELVIN_UNITS else out
    if var_kind == 'pressure':
        return _convert_pressure_units(out, unit)
    if var_kind == 'radiation':
        return _convert_radiation_units(out, unit, period_sec)
    if var_kind in {'precipitation', 'evaporation'}:
        return _convert_moisture_units(
            out,
            unit,
            period_sec,
            clamp_nonnegative=(var_kind == 'precipitation'),
        )
    return out


def variable_kind_for_name(var_name: str) -> str:
    """Classify a weather variable name into a physical unit category."""
    lower = var_name.lower()
    if 'precip' in lower or lower == 'tp':
        return 'precipitation'
    if 'evap' in lower or lower == 'pev':
        return 'evaporation'
    if 'temp' in lower or lower in {'t2m', 'd2m', '2t'}:
        return 'temperature'
    if 'pressure' in lower or lower == 'sp':
        return 'pressure'
    if (
        'radiation' in lower
        or 'solar' in lower
        or 'thermal' in lower
        or lower in {'ssr', 'str'}
    ):
        return 'radiation'
    return 'dimensionless'


def parse_and_dedupe_batch(
    features: Sequence[Mapping[str, Any] | BaseGeometry],
    *,
    empty_message: str = 'No catchment features provided.',
    set_catchment_id: bool = False,
) -> list[tuple[BaseGeometry, dict[str, Any], str, float]]:
    """Parse, validate, and deduplicate catchment features by basin ID."""
    if not features:
        raise ValueError(empty_message)
    by_id: dict[str, tuple[BaseGeometry, dict[str, Any], str, float]] = {}
    for feat in features:
        geom, props, cid = parse_polygon_input(feat)
        area_km2 = validate_positive_area_km2(props, geom, basin_id=cid)
        if set_catchment_id:
            props['catchment_id'] = cid
        by_id[cid] = (geom, props, cid, area_km2)
    return list(by_id.values())


def relative_to_parent(path: Path, output_dir: Path) -> str:
    """Return ``path`` relative to ``output_dir.parent``, or as absolute str."""
    try:
        return str(path.relative_to(output_dir.parent))
    except ValueError:
        return str(path)


def slice_and_build_zonal_matrix(  # noqa: PLR0913
    ds: xr.Dataset,
    axes: tuple[str, str, np.ndarray, np.ndarray, float, float],
    bounds: tuple[float, float, float, float],
    basin_ids: Sequence[str],
    geoms: Sequence[BaseGeometry],
    *,
    buffer_degrees: float | None = None,
) -> tuple[xr.Dataset, ZonalWeightMatrix | None]:
    """Slice ``ds`` around ``bounds`` and build a ``ZonalWeightMatrix``."""
    lat_dim, lon_dim, full_lats, full_lons, dlat, dlon = axes
    buf = max(dlat, dlon) * 2.0 if buffer_degrees is None else buffer_degrees
    sub_lats, sub_lons, lat_slice, lon_slice = slice_coordinates_by_bounds(
        full_lats, full_lons, bounds, buffer_degrees=buf
    )
    ds_sub = ds.isel({lat_dim: lat_slice, lon_dim: lon_slice})
    if len(sub_lats) == 0 or len(sub_lons) == 0:
        return ds_sub, None
    import geopandas as gpd  # noqa: PLC0415

    from openhydronet.multimet.utils.zonal import (  # noqa: PLC0415
        ZonalWeightMatrix,
    )

    basins_gdf = gpd.GeoDataFrame(
        {'geometry': list(geoms)},
        index=pd.Index(list(basin_ids), name='basin_id'),
        crs='EPSG:4326',
    )
    return ds_sub, ZonalWeightMatrix.from_geodataframe(
        basins_gdf=basins_gdf,
        lats=sub_lats,
        lons=sub_lons,
        cell_res_lat=dlat,
        cell_res_lon=dlon,
    )


def basin_metadata_vars_and_coords(  # noqa: PLR0913
    basin_id: str,
    area_km2: float,
    lat: float,
    lon: float,
    dates: pd.DatetimeIndex,
    *,
    include_basin_area: bool = False,
    round_coords: int | None = None,
    area_long_name: str = 'Contributing Drainage Area',
    lat_long_name: str = 'Catchment Outlet Latitude',
    lon_long_name: str = 'Catchment Outlet Longitude',
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build standard single-basin metadata ``data_vars`` and ``coords``."""
    area_arr = np.array([area_km2], dtype=np.float32)
    area_attrs = {'units': 'km2', 'long_name': area_long_name}
    data_vars: dict[str, Any] = {}
    if include_basin_area:
        data_vars['basin_area'] = (['basin'], area_arr, dict(area_attrs))
    data_vars['area_km2'] = (['basin'], area_arr.copy(), dict(area_attrs))
    lat_val = round(lat, round_coords) if round_coords is not None else lat
    lon_val = round(lon, round_coords) if round_coords is not None else lon
    data_vars['latitude'] = (
        ['basin'],
        np.array([lat_val], dtype=np.float32),
        {'units': 'degrees_north', 'long_name': lat_long_name},
    )
    data_vars['longitude'] = (
        ['basin'],
        np.array([lon_val], dtype=np.float32),
        {'units': 'degrees_east', 'long_name': lon_long_name},
    )
    coords: dict[str, Any] = {
        'basin': [basin_id],
        'basin_id': ('basin', [basin_id]),
        'date': dates,
        'issue_time': ('date', dates),
    }
    return data_vars, coords


def locked_merge_write_zarr(
    master_path: Path,
    incoming_batch: xr.Dataset,
    *,
    merge_fn: Callable[[xr.Dataset, xr.Dataset], xr.Dataset],
    chunk_spec_fn: Callable[[xr.Dataset], Mapping[str, int]],
    postprocess_fn: Callable[[xr.Dataset], xr.Dataset] | None = None,
) -> xr.Dataset:
    """Merge ``incoming_batch`` into ``master_path`` under lock and write."""
    with zarr_path_lock(master_path):
        if master_path.exists():
            with validate_and_open_zarr(master_path) as existing_raw:
                combined = merge_fn(existing_raw.load(), incoming_batch)
        else:
            combined = normalize_basin_coords(incoming_batch)
        if postprocess_fn is not None:
            combined = postprocess_fn(combined)
        atomic_write_zarr_v2(
            combined, master_path, chunk_spec=chunk_spec_fn(combined)
        )
        return combined


__all__ = [
    'ALLOWED_REMOTE_SCHEMES',
    'DAILY_M_UNITS',
    'DEPTH_MM_UNITS',
    'DEPTH_M_UNITS',
    'HPA_PER_KPA',
    'HPA_UNITS',
    'JOULE_M2_DAY_UNITS',
    'JOULE_M2_UNITS',
    'J_PER_MJ',
    'KELVIN_OFFSET',
    'KELVIN_UNITS',
    'KPA_UNITS',
    'MAX_POLYGON_VERTICES',
    'MAX_REPAIR_POLYGON_VERTICES',
    'MJ_M2_DAY_UNITS',
    'MJ_M2_UNITS',
    'MM_PER_M',
    'PA_PER_KPA',
    'PA_UNITS',
    'RATE_MM_S_UNITS',
    'RATE_M_S_UNITS',
    'SECONDS_PER_DAY',
    'ZARR_FORMAT_V2',
    'atomic_swap_directory',
    'atomic_write_zarr_v2',
    'basin_metadata_vars_and_coords',
    'clamp_nonnegative_finite',
    'convert_variable_units',
    'decode_coord',
    'dir_size_bytes',
    'dir_size_mb',
    'extract_grid_axes',
    'extract_outlet_coords',
    'locked_merge_write_zarr',
    'normalize_basin_coords',
    'normalize_unit_str',
    'parse_and_dedupe_batch',
    'parse_polygon_input',
    'relative_to_parent',
    'resolve_lat_lon_dims',
    'sanitize_preview_list',
    'slice_and_build_zonal_matrix',
    'to_naive_utc_index',
    'to_naive_utc_timestamp',
    'validate_and_open_zarr',
    'validate_geojson_polygon',
    'validate_output_dir',
    'validate_positive_area_km2',
    'validate_remote_zarr_url',
    'variable_kind_for_name',
    'zarr_path_lock',
]
